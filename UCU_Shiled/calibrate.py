#!/usr/bin/env python3
"""UCU Shield — калібрування постійних затримок вузлів за оплесками.

Навіщо: кожна плата має свою постійну затримку між справжнім моментом звуку
і міткою часу (I2S/DMA, мікрофон, обробка Wi-Fi TSF). Для TDOA важлива лише
РІЗНИЦЯ затримок між вузлами, і її можна виміряти одним звуком, який приходить
на всі мікрофони одночасно.

Як записати сесію калібрування:
  1. Усі мікрофони разом на столі (в межах ~10 см), мембранами вгору.
  2. receiver.py --tag calib --duration 60
  3. 15 оплесків (або клацань) з інтервалом ~2 с, ПРЯМО НАД центром мікрофонів
     на висоті ~1–1.5 м. Тоді шлях звуку до всіх мікрофонів однаковий
     (для 10 см між мікрофонами збоку похибка була б до ~290 мкс!).
  4. python calibrate.py <папка_сесії>              -> пише offsets_us у site.json

Якщо вузли стоять на своїх місцях, можна плескати у відомій точці:
    python calibrate.py <сесія> --source 10,5,1.5    (координати як у site.json)
тоді геометрична різниця відстаней віднімається.

Знак: offset[n] = t_n - t_ref для одночасного звуку (мкс), вузол 1 — опорний (0).
analyze.py віднімає його: t_справжній = t_вузла - offset[n].
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from scipy import signal

from analyze import Track, speed_of_sound
from tdoa_common import list_tracks, load_json

HP_HZ = 1000.0        # оплеск широкосмуговий: дивимося на енергію вище 1 кГц
MIN_GAP_S = 0.5       # мінімальний інтервал між оплесками
MATCH_S = 0.05        # максимальна розбіжність грубих моментів між вузлами
STD_WARN_US = 50.0


COARSE_TOL_US = 1000.0   # допуск грубого зіставлення оплесків, мкс
FINE_TOL_US = 300.0      # допуск між точним і грубим фронтом, мкс

def detect_claps(tr, thr_db):
    """Моменти початку оплесків (TSF, мкс) для одного запису."""
    fs = tr.fs_nom
    sos = signal.butter(4, HP_HZ, btype='highpass', fs=fs, output='sos')
    x = signal.sosfiltfilt(sos, tr.raw)
    env = np.sqrt(np.convolve(x ** 2, np.ones(int(0.001 * fs)) / int(0.001 * fs), mode='same'))
    nz = env[tr.raw != 0]
    if len(nz) == 0:
        return []
    floor = np.median(nz) + 1e-9
    thr = floor * 10 ** (thr_db / 20)
    above = env > thr
    idx = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    onsets, last = [], -1e9
    for i in idx:
        if (i - last) / fs < MIN_GAP_S:
            continue
        last = i
        k = tr.k_first + i
        for sg in tr.segs:
            if sg.k_lo <= k < sg.k_hi:
                onsets.append(float(sg.time(k)))
                break
    return onsets


def window(tr, t_us, pre_s, post_s):
    """Шматок сирого сигналу навколо моменту t_us: (дані, час першого семплу)."""
    fs = tr.fs_nom
    n = int((pre_s + post_s) * fs)
    for sg in tr.segs:
        k = int(np.floor(float(sg.sample(t_us - pre_s * 1e6))))
        if sg.k_lo <= k and k + n <= sg.k_hi:
            off = k - tr.k_first
            if off < 0 or off + n > len(tr.raw):
                return None
            seg = tr.raw[off:off + n].astype(np.float64)
            if np.count_nonzero(seg) < 0.9 * n:
                return None
            return seg, float(sg.time(k))
    return None


def precise_onset(trs, t_us, frac=0.2, smooth_s=0.0005):
    """Точний момент початку оплеску (TSF, мкс) біля грубого t_us.

    Обвідна сигналу вище 1 кГц; пік у перші 10 мс після грубого моменту; початок —
    перетин рівня frac*пік, ідучи від піку назад (з лінійною інтерполяцією).
    Відносний поріг не залежить від гучності/кліпінгу на конкретному мікрофоні.
    """
    for tr in trs:
        fs = tr.fs_nom
        w = window(tr, t_us, 0.005, 0.010)
        if w is None:
            continue
        x, _ = w
        sos = signal.butter(4, HP_HZ, btype='highpass', fs=fs, output='sos')
        y = signal.sosfiltfilt(sos, x)
        m = max(1, int(smooth_s * fs))
        e = np.convolve(np.abs(y), np.ones(m) / m, mode='same')
        i0 = int(0.005 * fs)                       # позиція грубого моменту у вікні
        i = i0 + int(np.argmax(e[i0 - int(0.002 * fs): i0 + int(0.010 * fs)])) - int(0.002 * fs)
        thr = frac * e[i]
        j = i
        while j > 0 and e[j - 1] >= thr:
            j -= 1
        if j == 0:
            return None
        f = (thr - e[j - 1]) / (e[j] - e[j - 1] + 1e-12)
        k_float = (j - 1 + f)                      # дробовий індекс у вікні
        # перерахунок у TSF через модель годинника: початок вікна + k / fs_справжня
        for sg in tr.segs:
            k0 = float(sg.sample(t_us - 0.005 * 1e6))
            kk = np.floor(k0)
            if sg.k_lo <= kk < sg.k_hi:
                return float(sg.time(kk + k_float))
        return None
    return None


def gcc_lag(x, y, fs, max_lag_s, interp=16):
    """Затримка y відносно x (с): y[k] ≈ x[k - L]. GCC-PHAT + параболічне уточнення."""
    n = len(x) + len(y)
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(x * np.hanning(len(x)), nfft)
    Y = np.fft.rfft(y * np.hanning(len(y)), nfft)
    R = Y * np.conj(X)
    R /= np.abs(R) + 1e-12
    r = np.fft.irfft(R, nfft * interp) * interp   # нормування: пік 1.0 = ідеальний збіг
    m = int(max_lag_s * fs * interp)
    r = np.concatenate([r[-m:], r[:m + 1]])
    i = int(np.argmax(r))
    d = 0.0
    if 0 < i < len(r) - 1:
        a, b, c = r[i - 1], r[i], r[i + 1]
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
    return ((i - m) + d) / (fs * interp), float(r[i])


def write_offsets(site_path, offsets):
    if os.path.exists(site_path):
        shutil.copy2(site_path, site_path + '.bak')
        with open(site_path, encoding='utf-8') as f:
            site = json.load(f)
    else:
        site = {}
    site['offsets_us'] = {str(k): round(v, 1) for k, v in sorted(offsets.items())}
    txt = json.dumps(site, ensure_ascii=False, indent=2)
    # компактні числові списки ([1, 2, 3] в один рядок)
    import re
    txt = re.sub(r'\[\s+([-0-9.,\s]+?)\s+\]', lambda m: '[' + ', '.join(v.strip() for v in m.group(1).split(',')) + ']', txt)
    with open(site_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(txt + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--site', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site.json'))
    ap.add_argument('--ref', type=int, default=None, help='опорний вузол (типово найменший номер)')
    ap.add_argument('--source', default='', help='координати точки оплесків x,y,z (якщо вузли НЕ разом)')
    ap.add_argument('--thr-db', type=float, default=20.0, help='поріг оплеску над фоном, дБ')
    ap.add_argument('--dry-run', action='store_true', help='не записувати site.json')
    ap.add_argument('--t-from', type=float, default=None,
                    help='брати лише оплески після цієї секунди запису (від початку запису опорного вузла)')
    ap.add_argument('--t-to', type=float, default=None, help='брати лише оплески до цієї секунди запису')
    ap.add_argument('--method', choices=['onset', 'gcc'], default='onset',
                    help='onset = точний початок оплеску (стійкіше до кліпінгу й відлунь кімнати), '
                         'gcc = GCC-PHAT кореляція (краще для чистих записів)')
    args = ap.parse_args()

    site = load_json(args.site, {})
    c = speed_of_sound(site.get('temperature_c', 15.0))
    pos = {int(k): np.array(v, float) for k, v in site.get('nodes', {}).items()}
    src = np.array([float(v) for v in args.source.split(',')]) if args.source else None

    tracks = {}
    for node, part, wav, csvp in list_tracks(args.session):
        tracks.setdefault(node, []).append(Track(node, part, wav, csvp, (100, 20000)))
    if len(tracks) < 2:
        sys.exit('Need at least 2 nodes in the session.')
    nodes = sorted(tracks)
    ref = args.ref if args.ref is not None else nodes[0]
    if ref not in tracks:
        sys.exit(f'Reference node {ref} not in session')
    fs = tracks[ref][0].fs_nom

    claps = {n: sorted(t for tr in tracks[n] for t in detect_claps(tr, args.thr_db)) for n in nodes}
    if args.t_from is not None or args.t_to is not None:
        t_start = min(sg.t_lo for tr in tracks[ref] for sg in tr.segs)
        lo = t_start + (args.t_from if args.t_from is not None else -1e9) * 1e6
        hi = t_start + (args.t_to if args.t_to is not None else 1e9) * 1e6
        claps[ref] = [t for t in claps[ref] if lo <= t <= hi]
        print(f'Using reference claps between {args.t_from} s and {args.t_to} s of the recording: {len(claps[ref])}')
    print(f'Session: {args.session}   reference node {ref}   c = {c:.1f} m/s')
    for n in nodes:
        print(f'  node{n}: {len(claps[n])} claps detected')
    if not claps[ref]:
        sys.exit('No claps found on the reference node (try --thr-db 12).')

    def get_win(n, t):
        for tr in tracks[n]:
            w = window(tr, t, 0.02, 0.06)
            if w is not None:
                return w
        return None

    results = {}
    print('\n== Per-node offset vs reference ==')
    for n in nodes:
        if n == ref:
            continue
        geo = 0.0
        if src is not None:
            if n not in pos or ref not in pos:
                sys.exit(f'--source needs positions of node{n} and node{ref} in site.json')
            geo = (np.linalg.norm(src - pos[n]) - np.linalg.norm(src - pos[ref])) / c * 1e6
        # грубе зіставлення: для кожного оплеску опорного вузла найближчий оплеск вузла n
        cand = np.array(claps[n])
        coarse = []
        for t in claps[ref]:
            if len(cand):
                j = int(np.argmin(np.abs(cand - (t + geo))))   # з урахуванням різниці відстаней
                if abs(cand[j] - (t + geo)) < MATCH_S * 1e6:
                    coarse.append(cand[j] - t)
        if not coarse:
            print(f'  node{n}: no matching claps')
            continue
        shift = float(np.median(coarse))
        meas = []
        for t in claps[ref]:
            if args.method == 'onset':
                # точний початок оплеску на кожному вузлі окремо (поріг від піку обвідної)
                # оплеск має бути на обох вузлах майже одночасно (±1 мс від загального зсуву),
                # інакше це шум/мова/відлуння, а не той самий оплеск
                j = int(np.argmin(np.abs(cand - (t + shift))))
                if abs(cand[j] - (t + shift)) > COARSE_TOL_US:
                    continue
                a = precise_onset(tracks[ref], t)
                b = precise_onset(tracks[n], cand[j])
                if a is None or b is None:
                    continue
                # точний фронт не має відходити від грубого більше ніж на FINE_TOL_US
                # (інакше на одному з вузлів спрацював інший пік, напр. відбиття)
                if abs((b - a) - (cand[j] - t)) > FINE_TOL_US:
                    continue
                meas.append(b - a - geo)
            else:
                wr = get_win(ref, t)
                wn = get_win(n, t + shift)
                if wr is None or wn is None:
                    continue
                (xr, tr0), (xn, tn0) = wr, wn
                lag, pk = gcc_lag(xr, xn, fs, 0.005)
                if pk < 0.1:
                    continue
                meas.append((tn0 - tr0) + lag * 1e6 - geo)
        if len(meas) < 3:
            print(f'  node{n}: only {len(meas)} usable claps — repeat the recording')
            continue
        meas = np.array(meas)
        med = float(np.median(meas))
        good = np.abs(meas - med) < max(3 * 1.4826 * np.median(np.abs(meas - med)), 20.0)
        off = float(np.mean(meas[good]))
        std = float(np.std(meas[good]))
        sem = std / np.sqrt(max(good.sum(), 1))
        results[n] = off
        flag = '   <-- std > %.0f us: check that claps were directly above the mics' % STD_WARN_US \
            if std > STD_WARN_US else ''
        print(f'  node{n}: offset {off:+8.1f} us ± {sem:5.1f} (mean err)   std {std:6.1f} us   claps {good.sum()}/{len(meas)}'
              f'{"   (geometry corr. %+.1f us)" % geo if src is not None else ""}{flag}')

    if not results:
        sys.exit('No offsets computed.')
    offsets = {ref: 0.0, **results}
    old = site.get('offsets_us')
    if old:
        print('\nPrevious offsets_us in site.json: ' + ', '.join(f'node{k} {v:+.1f}' for k, v in old.items()))
    if args.dry_run:
        print('\n--dry-run: site.json not changed')
    else:
        write_offsets(args.site, offsets)
        print(f'\nWrote offsets_us to {args.site} (backup: {args.site}.bak)')
    print('analyze.py will subtract them: t_true = t_node - offset')


if __name__ == '__main__':
    main()
