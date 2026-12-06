#!/usr/bin/env python3
"""Синтетичний запис у форматі receiver.py — для перевірки analyze.py без заліза.

    python3 simulate.py --out /tmp/sim --duration 30
    python3 analyze.py /tmp/sim --site site.json

Моделює: дрон (гармоніки f0, типово ≈700 Гц як у FPV, з «плаванням» обертів, + широкосмуговий шум гвинтів) летить по колу,
затримку поширення та 1/r до кожного мікрофона, власний шум мікрофонів,
різні старти та дрейф кварцу вузлів (±20 ppm), джитер позначок TSF, втрату пакетів.
Пише truth.csv зі справжньою траєкторією.

Калібрування (перевірка calibrate.py):
    python3 simulate.py --out /tmp/claps --claps 15 --colocated --offsets "0,120,-80,300"
    python3 calibrate.py /tmp/claps            # має знайти офсети 0, 120, -80, 300 мкс
--offsets: постійна затримка міток часу кожного вузла, мкс (вузол «запізнюється»
на цю величину: повідомлений час = справжній + offset).
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy import signal

from tdoa_common import BLOCK_FIELDS, FLAG_DISCONT, FLAG_ISR_TS, FLAG_TSF_VALID, WavWriter, load_json
from analyze import speed_of_sound


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--site', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site.json'))
    ap.add_argument('--duration', type=float, default=30.0)
    ap.add_argument('--fs', type=int, default=48000)
    ap.add_argument('--block', type=int, default=480)
    ap.add_argument('--radius', type=float, default=40.0)
    ap.add_argument('--alt', type=float, default=35.0)
    ap.add_argument('--speed', type=float, default=8.0)
    ap.add_argument('--level', type=float, default=0.3, help='амплітуда дрона на 1 м (повна шкала = 1)')
    ap.add_argument('--noise', type=float, default=0.002, help='шум мікрофона, RMS')
    ap.add_argument('--loss', type=float, default=0.01, help='ймовірність втрати пакету')
    ap.add_argument('--silent-start', type=float, default=4.0, help='перші N с без дрона')
    ap.add_argument('--zamp', type=float, default=5.0, help='амплітуда коливань висоти, м')
    ap.add_argument('--ppm', type=float, default=20.0, help='макс. похибка кварцу вузлів')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--f0', type=float, default=700.0, help='основна частота дрона, Гц (FPV ≈ 500–1000)')
    ap.add_argument('--f0-dev', type=float, default=30.0, help='амплітуда «плавання» f0, Гц')
    ap.add_argument('--f0-rate', type=float, default=0.2, help='частота «плавання» f0, Гц')
    ap.add_argument('--offsets', default='',
                    help='постійні затримки міток часу вузлів, мкс, через кому в порядку вузлів (напр. "0,120,-80,300")')
    ap.add_argument('--claps', type=int, default=0, help='замість дрона N оплесків (сесія калібрування)')
    ap.add_argument('--clap-interval', type=float, default=1.5, help='інтервал між оплесками, с')
    ap.add_argument('--clap-src', default='',
                    help='точка оплесків x,y,z, м (типово: 1.5 м над центром вузлів)')
    ap.add_argument('--colocated', action='store_true',
                    help='усі мікрофони разом (у межах ~10 см) — як на столі під час калібрування')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    site = load_json(args.site)
    c = speed_of_sound(site.get('temperature_c', 15.0))
    pos = {int(k): np.array(v, float) for k, v in site['nodes'].items()}
    if args.colocated:   # мікрофони на столі: у межах ±5 см по горизонталі навколо (0, 0, 0.8)
        pos = {n: np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.8]) for n in pos}
    cen = np.mean([p for p in pos.values()], axis=0)
    offs = [float(v) for v in args.offsets.split(',')] if args.offsets else []
    off_us = {n: (offs[i] if i < len(offs) else 0.0) for i, n in enumerate(sorted(pos))}
    if args.claps:
        clap_src = (np.array([float(v) for v in args.clap_src.split(',')]) if args.clap_src
                    else cen + np.array([0.0, 0.0, 1.5]))
    os.makedirs(args.out, exist_ok=True)
    fs, B, T = args.fs, args.block, args.duration
    TSF0 = 1_234_567_890_000  # довільний зсув TSF, мкс

    w = args.speed / args.radius

    def drone_pos(t):
        t = np.asarray(t)
        if args.claps:
            return np.broadcast_to(clap_src, t.shape + (3,)).copy()
        return np.stack([cen[0] + args.radius * np.cos(w * t),
                         cen[1] + args.radius * np.sin(w * t),
                         args.alt + args.zamp * np.sin(0.3 * t)], axis=-1)

    # шум гвинтів на високій частоті дискретизації (для дробових затримок)
    up = 4
    t_pad = 3.0
    n_hi = int((T + 2 * t_pad) * fs * up)
    sos = signal.butter(4, [300, 7000], btype='bandpass', fs=fs * up, output='sos')
    rotor_noise = signal.sosfilt(sos, rng.standard_normal(n_hi)).astype(np.float64)
    rotor_noise /= np.std(rotor_noise)
    harm = np.arange(1, max(3, int(9000 // args.f0)) + 1)
    amp = harm ** -0.7
    phases = rng.uniform(0, 2 * np.pi, len(harm))

    if args.claps:   # послідовність оплесків: короткі широкосмугові імпульси, що швидко згасають
        clap_track = np.zeros(n_hi)
        sos_c = signal.butter(2, [500, 9000], btype='bandpass', fs=fs * up, output='sos')
        L = int(0.03 * fs * up)
        env = np.exp(-np.arange(L) / (0.004 * fs * up))
        clap_times = args.silent_start + np.arange(args.claps) * args.clap_interval \
            + rng.uniform(-0.2, 0.2, args.claps)
        for tc_ in clap_times:
            i0 = int((tc_ + t_pad) * fs * up)
            burst = signal.sosfilt(sos_c, rng.standard_normal(L)) * env
            clap_track[i0:i0 + L] += 2.0 * burst / np.max(np.abs(burst))

    def drone_signal(tau):
        if args.claps:
            return np.interp((tau + t_pad) * fs * up, np.arange(n_hi), clap_track)
        f_a, f_m = args.f0_dev, args.f0_rate
        ph = 2 * np.pi * (args.f0 * tau - f_a / (2 * np.pi * f_m) * np.cos(2 * np.pi * f_m * tau))
        s = np.zeros_like(tau)
        for h, a, p in zip(harm, amp, phases):
            s += a * np.sin(h * ph + p)
        s = s / np.sqrt(np.sum(amp ** 2) / 2)
        s += 0.7 * np.interp((tau + t_pad) * fs * up, np.arange(n_hi), rotor_noise)
        gate = np.clip((tau - args.silent_start) / 1.0, 0, 1)
        return s * gate

    with open(os.path.join(args.out, 'truth.csv'), 'w') as f:
        f.write('tsf_us,x,y,z\n')
        for t in np.arange(-1, T + 1, 0.05):
            p = drone_pos(t)
            f.write(f'{TSF0 + t * 1e6:.0f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}\n')

    meta = {'simulated': True, 'nodes': {}, 'claps': args.claps,
            'clap_src': clap_src.tolist() if args.claps else None}
    for n, u in sorted(pos.items()):
        ppm = rng.uniform(-args.ppm, args.ppm)
        t_start = rng.uniform(0.0, 1.5)
        dur = T - t_start - rng.uniform(0, 1.0)
        fs_true = fs * (1 + ppm * 1e-6)
        nblk = int(dur * fs_true / B)
        k = np.arange(nblk * B)
        t_k = t_start + k / fs_true
        d = np.linalg.norm(drone_pos(t_k) - u, axis=1) / c
        for _ in range(4):   # час випромінювання: tau + |p(tau)-u|/c = t_k
            d = np.linalg.norm(drone_pos(t_k - d) - u, axis=1) / c
        r = np.maximum(d * c, 1.0)
        x = args.level * drone_signal(t_k - d) / r + args.noise * rng.standard_normal(len(k))
        x16 = np.clip(np.round(x * 32768), -32768, 32767).astype('<i2')

        wv = WavWriter(os.path.join(args.out, f'node{n}.wav'), fs)
        cf = open(os.path.join(args.out, f'node{n}_blocks.csv'), 'w', newline='')
        cw = csv.writer(cf)
        cw.writerow(BLOCK_FIELDS)
        lost = 0
        for b in range(nblk):
            sl = slice(b * B, (b + 1) * B)
            if b > 0 and rng.random() < args.loss:
                wv.write(b'\x00\x00' * B)
                lost += 1
                continue
            wv.write(x16[sl].tobytes())
            t_end = t_start + (b + 1) * B / fs_true
            jitter = 250 + rng.exponential(20) + (rng.exponential(1500) if rng.random() < 0.03 else 0)
            tsf_dma = int(TSF0 + t_end * 1e6 + jitter + off_us[n])
            tsf_read = tsf_dma + int(rng.exponential(300))
            flags = FLAG_TSF_VALID | FLAG_ISR_TS | (FLAG_DISCONT if b == 0 else 0)
            cw.writerow([b, b * B, B, tsf_dma, tsf_read, int(t_end * 1e6), flags, -55, 0])
        wv.close()
        cf.close()
        meta['nodes'][str(n)] = {'ppm': ppm, 't_start': t_start, 'lost_blocks': lost,
                                 'offset_us': off_us[n], 'pos': u.tolist()}
        print(f'node{n}: {nblk} blocks, ppm {ppm:+.1f}, start {t_start:.2f}s, lost {lost}, offset {off_us[n]:+.0f} us')
    with open(os.path.join(args.out, 'session.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'Simulated session in {args.out}')


if __name__ == '__main__':
    main()
