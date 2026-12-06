#!/usr/bin/env python3
"""UCU Shield — аналіз запису: синхронізація -> детекція дрона -> TDOA -> координати.

    python3 analyze.py ~/recordings/20261206_120000 --site site.json
    python3 analyze.py SESSION --win 0.5 --hop 0.25 --all      # TDOA навіть без детекції

Кроки:
  1. Годинник кожного вузла: лінійна модель TSF(мкс) = a + b * sample_index
     (нижня огинаюча позначок часу -> прибирає джитер; b дає справжню частоту
     дискретизації, тобто корекцію дрейфу кварцу). Розриви -> окремі сегменти.
     Якщо в site.json є "offsets_us" (з calibrate.py), час кожного вузла
     виправляється: t_справжній = t_вузла - offsets_us[вузол].
  2. Смуговий фільтр (band_hz із site.json, типово 200–8000 Гц).
  3. Детекція: гармонічний показник (середнє гармонік f0 над шумовою підлогою
     спектра, дБ) у кожному вікні для кожного вузла. Діапазон f0 — f0_range_hz
     із site.json (типово 400–1200 Гц, FPV-дрони) або --f0-min/--f0-max.
     Вікно вважається детекцією, якщо показник >= --det-db, щонайменше 3 гармоніки
     окремо >= 6 дБ над підлогою, і сусіднє вікно теж має детекцію з f0 у межах 6 %.
  4. GCC-PHAT для всіх пар вузлів у вікнах із детекцією (+ субсемпльна інтерполяція).
  5. Мультилатерація: нелінійні найменші квадрати по всіх парах (>=4 вузли -> 3D,
     3 вузли -> 2D із заданою висотою). Оцінка HDOP/VDOP у точці.

Результат: SESSION/analysis/  (windows.csv, tdoa.csv, positions.csv, *.png, summary.txt)
Залежності: numpy, scipy, matplotlib.
"""
import argparse
import collections
import itertools
import os
import sys

import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates, maximum_filter1d, median_filter
from scipy.optimize import least_squares, linear_sum_assignment

from tdoa_common import (FLAG_DISCONT, FLAG_ISR_TS, FLAG_TSF_VALID, list_tracks,
                         load_blocks, load_json, read_wav_int16, site_positions)


def speed_of_sound(temp_c):
    return 331.3 * np.sqrt(1.0 + temp_c / 273.15)


# ===========================================================================
# 1. Годинник
# ===========================================================================
class ClockSegment:
    """TSF_us = t0 + a + b * (k - k0) для k у [k_lo, k_hi)."""

    def __init__(self, k0, t0, a, b, k_lo, k_hi, jitter_us, n_pts):
        self.k0, self.t0, self.a, self.b = k0, t0, a, b
        self.k_lo, self.k_hi = k_lo, k_hi
        self.jitter_us, self.n_pts = jitter_us, n_pts

    def time(self, k):
        return self.t0 + self.a + self.b * (np.asarray(k, dtype=np.float64) - self.k0)

    def sample(self, t_us):
        return self.k0 + (np.asarray(t_us, dtype=np.float64) - self.t0 - self.a) / self.b

    @property
    def t_lo(self):
        return float(self.time(self.k_lo))

    @property
    def t_hi(self):
        return float(self.time(self.k_hi))

    @property
    def fs(self):
        return 1e6 / self.b


def _envelope_fit(k, t, fs_nom):
    """Лінійна апроксимація нижньої огинаючої (затримки лише додатні)."""
    b0 = 1e6 / fs_nom
    k0, t0 = k[0], t[0]
    kk = (k - k0).astype(np.float64)
    tt = (t - t0).astype(np.float64)
    if len(kk) < 3:
        return k0, t0, float(tt[0] - b0 * kk[0]) if len(kk) else 0.0, b0, np.zeros_like(tt)
    a, b = np.polyfit(kk, tt, 1)[::-1]  # перше наближення (LS)
    for _ in range(2):
        r = tt - (a + b * kk)
        chunk = np.floor(kk / fs_nom).astype(np.int64)  # ~1 с
        sel = []
        for c in np.unique(chunk):
            idx = np.nonzero(chunk == c)[0]
            sel.append(idx[np.argmin(r[idx])])
        sel = np.array(sel)
        if len(sel) >= 3:
            b, a = np.polyfit(kk[sel], tt[sel], 1)
        else:
            a = a + np.min(r)
    r = tt - (a + b * kk)
    return k0, t0, a, b, r


def fit_clock(blk, fs_nom, jump_us=20000.0):
    flags = blk['flags']
    k_end = blk['sample_index'] + blk['n']
    t = np.where(flags & FLAG_ISR_TS, blk['tsf_dma_us'], blk['tsf_read_us'])
    valid = (flags & FLAG_TSF_VALID) != 0
    if not np.any(valid):
        return [], None
    idx_all = np.nonzero(valid)[0]
    # межі сегментів: DISCONT, стрибок TSF
    b_nom = 1e6 / fs_nom
    breaks = set()
    for j in range(1, len(idx_all)):
        i0, i1 = idx_all[j - 1], idx_all[j]
        if flags[i1] & FLAG_DISCONT:
            breaks.add(j)
            continue
        dk = k_end[i1] - k_end[i0]
        dt = t[i1] - t[i0]
        if dk <= 0 or abs(dt - dk * b_nom) > jump_us + 1e-3 * dk * b_nom:
            breaks.add(j)
    segs, resid_all = [], []
    bounds = [0] + sorted(breaks) + [len(idx_all)]
    for s, e in zip(bounds[:-1], bounds[1:]):
        ii = idx_all[s:e]
        if len(ii) < 20:      # < ~0.2 с — не варто
            continue
        k0, t0, a, b, r = _envelope_fit(k_end[ii], t[ii], fs_nom)
        jitter = float(np.percentile(r, 50) - np.min(r))
        k_lo = int(blk['sample_index'][ii[0]])
        k_hi = int(k_end[ii[-1]])
        segs.append(ClockSegment(int(k0), int(t0), a, b, k_lo, k_hi, jitter, len(ii)))
        resid_all.append((k_end[ii], r))
    return segs, resid_all


# ===========================================================================
# 2–3. Фільтр і детекція
# ===========================================================================
def bandpass(x, fs, lo, hi):
    sos = signal.butter(4, [lo, hi], btype='bandpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x).astype(np.float32)


MIN_HARM_DB = 6.0     # гармоніка вважається «сильною», якщо >= 6 дБ над підлогою
MIN_STRONG_HARM = 3   # скільки сильних гармонік потрібно для детекції
HARM_TOL = 0.015      # допуск на положення гармоніки: ±1.5 % від h*f0 (f0 у FPV «плаває»)


MULTI_MIN_SEP = 0.06       # нове джерело має відрізнятися по f0 від знайдених більш ніж на 6 %
MULTI_RELATED = (1 / 3, 1 / 2, 2, 3)   # кратні/субкратні f0 уже знайденого джерела — не нове джерело
MULTI_RELATED_TOL = 0.02   # ширина заборони біля кратних (вужча за MULTI_MIN_SEP: гармоніки вже вирізані)
MULTI_CUT_EXTRA_BINS = 2   # скільки бінів додатково вирізати біля гармоніки (головна пелюстка вікна Ганна)
MULTI_MAX_SOURCES = 4      # скільки джерел (дронів) максимум шукати в одному вікні
MULTI_SUBHARM_DB = 3.0     # f0/2 або f0/3 перемагає f0, якщо його показник слабший не більш ніж на стільки дБ
MULTI_SUBHARM_TOL = 0.02   # пошук f0/k у межах ±2 %
MULTI_MIN_OBS_FRAC = 0.3   # кандидат має мати невирізаними щонайменше 30 % своїх гармонік у смузі
                           # (0.5 -> менше хибних «других» джерел, але губить другий справжній квадрокоптер)


def _max_in_tol(peaks, f, df):
    """M[k] = максимум peaks у вікні ±max(1 бін, HARM_TOL·f[k]) — допуск на положення гармоніки."""
    halfw = np.maximum(1, np.round(HARM_TOL * f / df)).astype(int)
    M = np.empty_like(peaks)
    for w in np.unique(halfw):
        sel = halfw == w
        M[sel] = maximum_filter1d(peaks, size=2 * w + 1, mode='nearest')[sel]
    return M, halfw


def harmonic_scores_multi(seg, fs, band, f0_range=(400, 1200), max_sources=MULTI_MAX_SOURCES,
                          min_score_db=0.0, min_strong=MIN_STRONG_HARM, min_sep=None,
                          prefer_subharmonic=True):
    """Пошук кількох гармонічних джерел (до MULTI_MAX_SOURCES = 4 дронів) в одному вікні одного вузла.

    Алгоритм («знайти й вирізати»):
      1. Спектр Велча, шумова підлога (медіанний фільтр ~250 Гц), peaks = спектр − підлога, дБ.
      2. Для кожного кандидата f0 показник = середнє peaks на гармоніках h·f0 у смузі band
         (допуск HARM_TOL), як у harmonic_score.
      3. Найкращий f0; якщо prefer_subharmonic і гребінка f0/3 або f0/2 пояснює спектр майже так само
         (не гірше ніж на MULTI_SUBHARM_DB), береться нижча f0 — інакше дрон на 520 Гц «знаходиться»
         як 1040 Гц (його парні гармоніки), а висока f0 має менше гармонік у смузі й вищий середній показник.
         Його гармоніки вирізаються зі спектра (peaks = 0), кандидати поблизу f0 (±min_sep) і поблизу
         кратних f0/3, f0/2, 2·f0, 3·f0 (±MULTI_RELATED_TOL) забороняються.
      4. Повтор, поки показник >= min_score_db і сильних гармонік >= min_strong, до max_sources.

    Повертає (sources, band_rms_dB). sources — список від найсильнішого, кожен елемент:
      {'f0': Гц, 'score': дБ, 'n_strong': к-сть гармонік >= MIN_HARM_DB,
       'harm_db': [дБ над підлогою для h = 1, 2, ...; None, якщо h·f0 поза смугою],
       'harm_bands_hz': [(lo, hi), ...] — смуги гармонік (для маски GCC-PHAT цього джерела)}

    Обмеження: два дрони з f0 ближче ніж min_sep (типово 6 %) зливаються в одне джерело;
    дрон на 2·f0 (або f0/2) іншого в межах ±2 % відкидається як кратна частота — спектрально
    такі джерела не розрізнити (усі гармоніки 2·f0 збігаються з парними гармоніками f0).
    Джерела з відношенням f0 близьким до 2 або 3 (напр. 610 і 1180 Гц) часто зливаються.
    Точність f0 при 4 джерелах ~±2 %.
    Увага: у справжнього квадрокоптера мотори крутяться по-різному, і на drone_bench3 (1 дрон,
    --harm-tol 0.05, f0 900–1150, поріг 4 дБ) у ~15 % вікон знаходиться «друге джерело» лише на
    ~1.6 дБ слабше за перше. Порогом це не прибрати: такі джерела треба зливати далі по конвеєру
    (однаковий TDOA/позиція, спільна динаміка f0), а нове джерело підтверджувати кількома вузлами й вікнами.
    """
    if min_sep is None:
        min_sep = MULTI_MIN_SEP
    nper = min(len(seg), 4096 if f0_range[0] >= 250 else 8192)
    f, P = signal.welch(seg, fs=fs, nperseg=nper, noverlap=nper // 2)
    logP = 10 * np.log10(P + 1e-20)
    df = f[1] - f[0]
    floor = median_filter(logP, size=max(5, int(250 / df) | 1), mode='nearest')
    peaks = np.clip(logP - floor, 0, None)
    nb = len(peaks)
    inband = (f >= band[0]) & (f <= band[1])
    rms_db = 10 * np.log10(np.sum(P[inband]) * df + 1e-20)

    # сітка кандидатів не залежить від спектра — рахуємо один раз
    f0s = np.arange(f0_range[0], f0_range[1], 1.0)
    hmax = int(band[1] // max(f0_range[0], 1.0))
    H = np.arange(1, max(hmax, 1) + 1)
    freqs = f0s[:, None] * H[None, :]                     # [n_f0, n_h]
    valid = (freqs >= band[0]) & (freqs <= band[1])
    bins = np.clip(np.round(freqs / df).astype(int), 0, nb - 1)
    nvalid = valid.sum(axis=1)
    banned = np.zeros(len(f0s), dtype=bool)

    sources = []
    work = peaks.copy()
    cut = np.zeros(nb, dtype=bool)                          # біни, вирізані попередніми джерелами
    for _ in range(max_sources):
        M, halfw = _max_in_tol(work, f, df)
        # гармоніка, що потрапила у вирізану смугу іншого джерела, — «невідома», а не «тиша»:
        # вона не входить у середнє (інакше другий дрон із ±5 % розкидом моторів губить половину гармонік)
        ok = valid & ~cut[bins]
        nok = ok.sum(axis=1)
        vals = np.where(ok, M[bins], 0.0)
        score = np.where((nok >= 3) & (nok >= MULTI_MIN_OBS_FRAC * nvalid),
                         vals.sum(axis=1) / np.maximum(nok, 1), 0.0)
        score[banned] = 0.0
        if not np.any(score > 0):
            break
        i = int(np.argmax(score))
        if prefer_subharmonic:
            for k in (3, 2):                                 # перевага найнижчій f0, що пояснює спектр
                fk = f0s[i] / k
                sel = (np.abs(f0s - fk) <= MULTI_SUBHARM_TOL * fk) & (score > 0)
                if not np.any(sel):
                    continue
                j = int(np.flatnonzero(sel)[np.argmax(score[sel])])
                if (score[j] >= score[i] - MULTI_SUBHARM_DB
                        and np.count_nonzero(vals[j] >= MIN_HARM_DB) >= min_strong):
                    i = j
                    break
        sc, f0 = float(score[i]), float(f0s[i])
        n_strong = int(np.count_nonzero(vals[i] >= MIN_HARM_DB))
        if sc < min_score_db or n_strong < min_strong:
            break

        harm_db, bands_hz = [], []
        for h_idx, h in enumerate(H):
            if not valid[i, h_idx]:
                harm_db.append(None)
                continue
            harm_db.append(round(float(vals[i, h_idx]), 2))
            b = bins[i, h_idx]
            w = int(halfw[b]) + MULTI_CUT_EXTRA_BINS
            lo, hi = max(0, b - w), min(nb - 1, b + w)
            work[lo:hi + 1] = 0.0                           # вирізати гармоніку з подальшого пошуку
            cut[lo:hi + 1] = True
            bands_hz.append((float(f[lo]), float(f[hi])))
        while harm_db and harm_db[-1] is None:
            harm_db.pop()
        sources.append({'f0': f0, 'score': sc, 'n_strong': n_strong,
                        'harm_db': harm_db, 'harm_bands_hz': bands_hz})

        banned |= np.abs(f0s - f0) <= min_sep * f0         # заборонити це ж джерело
        for r in MULTI_RELATED:                             # і його кратні/субкратні (вужче)
            fr = f0 * r
            banned |= np.abs(f0s - fr) <= MULTI_RELATED_TOL * fr
    return sources, rms_db


def harmonic_score(seg, fs, band, f0_range=(400, 1200)):
    """Повертає (score_dB, f0_Hz, band_rms_dB, n_strong_harmonics) найсильнішого джерела.

    Кількість гармонік адаптивна: усі h*f0, що потрапляють у смугу band.
    Допуск на положення гармоніки ±max(1 бін, HARM_TOL від h*f0).
    Обгортка над harmonic_scores_multi (одне джерело, без порогів) — результат як і раніше.
    """
    srcs, rms_db = harmonic_scores_multi(seg, fs, band, f0_range, max_sources=1,
                                         min_score_db=-np.inf, min_strong=0, prefer_subharmonic=False)
    if not srcs:
        return 0.0, 0.0, rms_db, 0
    s = srcs[0]
    return s['score'], s['f0'], rms_db, s['n_strong']


# ---------------------------------------------------------------------------
# Кілька джерел: зіставлення між вузлами (group_sources) і в часі (SourceTracker)
# ---------------------------------------------------------------------------
GROUP_F0_TOL = 0.04        # одне джерело на різних вузлах: f0 у межах ±4 % (розкид оцінки ~2 % + Доплер)
GROUP_MIN_NODES = 2        # джерело існує, якщо його чують щонайменше 2 вузли
SRC_GATE = 0.08            # трек і група — одне джерело, якщо f0 відрізняється <= 8 % від прогнозу або від останнього f0
SRC_CONFIRM = (2, 3)       # трек підтверджено, якщо був у M із останніх N вікон (2 із 3 ≈ поточне «сусіднє вікно»)
SRC_MAX_AGE_S = 2.0        # трек видаляється, якщо його не було довше
SRC_ALPHA, SRC_BETA = 0.5, 0.1   # α-β фільтр f0 і швидкості її зміни
SRC_MISS_RATE_DECAY = 0.5  # на кожен пропуск швидкість зміни f0 зменшується вдвічі (не екстраполювати далеко)


def group_sources(per_node, f0_tol=None, min_nodes=None):
    """Зіставляє джерела різних вузлів в одному вікні за f0.

    per_node: {вузол: [джерело, ...]} — результат harmonic_scores_multi для кожного вузла.
    Жадібно, від найсильнішого: «зерно» + з кожного іншого вузла найближче за f0 вільне джерело
    в межах ±f0_tol. З одного вузла в групу потрапляє не більше одного джерела.

    Повертає список груп від найсильнішої:
      {'f0': зважене за показником середнє, 'score': середній показник, 'n_nodes': к-сть вузлів,
       'nodes': {вузол: джерело}}
    """
    f0_tol = GROUP_F0_TOL if f0_tol is None else f0_tol
    min_nodes = GROUP_MIN_NODES if min_nodes is None else min_nodes
    dets = sorted(((s['score'], n, k) for n, lst in per_node.items() for k, s in enumerate(lst)),
                  key=lambda d: -d[0])
    used, groups = set(), []
    for _, n, k in dets:
        if (n, k) in used:
            continue
        f0 = per_node[n][k]['f0']
        members = {n: k}
        for m, lst in per_node.items():
            if m == n:
                continue
            best = None
            for kk, s in enumerate(lst):
                d = abs(s['f0'] - f0) / f0
                if (m, kk) not in used and d <= f0_tol and (best is None or d < best[0]):
                    best = (d, kk)
            if best is not None:
                members[m] = best[1]
        if len(members) < min_nodes:
            continue
        used |= set(members.items())
        srcs = {m: per_node[m][kk] for m, kk in members.items()}
        w = np.array([max(s['score'], 1e-3) for s in srcs.values()])
        fz = np.array([s['f0'] for s in srcs.values()])
        groups.append({'f0': float(np.sum(w * fz) / np.sum(w)), 'score': float(np.mean(w)),
                       'n_nodes': len(srcs), 'nodes': srcs})
    groups.sort(key=lambda g: -g['score'])
    return groups


class SourceTracker:
    """Супровід джерел у часі за f0: стабільний id для кожного дрона.

    Кожне вікно: прогноз f0 кожного треку (α-β фільтр), призначення груп трекам угорським
    алгоритмом (вартість — відносна різниця f0 до ближчого з «прогноз» і «останнє f0», ворота SRC_GATE;
    «останнє f0» рятує на розворотах, коли f0 перестала рости/падати), нові треки для непризначених груп,
    видалення треків без оновлення довше SRC_MAX_AGE_S. Трек «підтверджений», коли він був
    у M із останніх N вікон (SRC_CONFIRM); підтвердження не скидається до видалення треку.

    Це лише супровід за частотою. Злиття дублікатів (кілька «джерел» від моторів одного дрона)
    і просторовий супровід — після TDOA/координат (крок 5).
    """

    def __init__(self, gate=None, confirm=None, max_age_s=None):
        self.gate = SRC_GATE if gate is None else gate
        self.confirm = SRC_CONFIRM if confirm is None else confirm
        self.max_age_s = SRC_MAX_AGE_S if max_age_s is None else max_age_s
        self.tracks = []
        self.next_id = 1

    def _pred(self, tr, t):
        return tr['f0'] + tr['rate'] * (t - tr['t'])

    def update(self, t, groups):
        """t — час вікна, с; groups — результат group_sources.
        Повертає список {'id', 'f0', 'confirmed', 'new', 'group'} для джерел цього вікна."""
        self.tracks = [tr for tr in self.tracks if t - tr['t'] <= self.max_age_s]
        pairs = []
        if self.tracks and groups:
            C = np.full((len(self.tracks), len(groups)), 1e6)
            for a, tr in enumerate(self.tracks):
                fp = self._pred(tr, t)
                for b, g in enumerate(groups):
                    d = min(abs(g['f0'] - fp), abs(g['f0'] - tr['f0'])) / tr['f0']
                    if d <= self.gate:
                        C[a, b] = d
            ri, ci = linear_sum_assignment(C)
            pairs = [(a, b) for a, b in zip(ri, ci) if C[a, b] < 1e6]
        hit_t = {a for a, _ in pairs}
        out = []
        for a, b in pairs:
            tr, g = self.tracks[a], groups[b]
            dt = max(t - tr['t'], 1e-3)
            fp = self._pred(tr, t)
            r = g['f0'] - fp
            tr['f0'] = fp + SRC_ALPHA * r
            tr['rate'] += SRC_BETA * r / dt
            tr['t'] = t
            tr['hist'].append(1)
            tr['hits'] += 1
            if sum(tr['hist']) >= self.confirm[0]:
                tr['confirmed'] = True
            out.append({'id': tr['id'], 'f0': tr['f0'], 'confirmed': tr['confirmed'], 'new': False, 'group': g})
        for a, tr in enumerate(self.tracks):
            if a not in hit_t:
                tr['hist'].append(0)
                tr['rate'] *= SRC_MISS_RATE_DECAY
        assigned_g = {b for _, b in pairs}
        for b, g in enumerate(groups):
            if b in assigned_g:
                continue
            tr = {'id': self.next_id, 'f0': g['f0'], 'rate': 0.0, 't': t, 'hits': 1,
                  'hist': collections.deque([1], maxlen=self.confirm[1]),
                  'confirmed': self.confirm[0] <= 1}
            self.next_id += 1
            self.tracks.append(tr)
            out.append({'id': tr['id'], 'f0': tr['f0'], 'confirmed': tr['confirmed'], 'new': True, 'group': g})
        out.sort(key=lambda s: s['id'])
        return out




# ===========================================================================
# 4. GCC-PHAT
# ===========================================================================
def gcc_frames(x, y, fs, m, band, frame=2048, interp=4):
    """GCC-PHAT по кадрах. x — основне вікно вузла i, y — вікно вузла j,
    розширене на pad >= m семплів з обох боків.
    Повертає (C [кадри x лаги], lags у семплах, центри кадрів у семплах від початку x)."""
    pad = (len(y) - len(x)) // 2
    m = min(int(m), pad)
    frame = min(frame, len(x))
    hop = max(1, frame // 2)
    nfft = 1 << (2 * frame + 2 * m - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1 / fs)
    bandmask = band_mask(f, band)
    nb = max(1, np.count_nonzero(bandmask))
    w = np.hanning(frame)
    M = nfft * interp
    ks = np.arange(-2 * m * interp, 1)            # cc[k] = sum xf[n+k] yf[n]; lag = k/interp + m
    lags = ks / interp + m
    rows, centers = [], []
    for s0 in range(0, len(x) - frame + 1, hop):
        xf = x[s0:s0 + frame]
        yf = y[pad + s0 - m: pad + s0 + frame + m]
        if np.count_nonzero(xf) < 0.9 * frame or np.count_nonzero(yf) < 0.9 * len(yf):
            continue                               # втрачені пакети
        X = np.fft.rfft(xf * w, nfft)
        Y = np.fft.rfft(yf, nfft)
        R = X * np.conj(Y)
        R /= np.abs(R) + 1e-12
        R[~bandmask] = 0
        cc = np.fft.irfft(R, M) * (M / (2 * nb))   # 1.0 = повна когерентність
        rows.append(cc[ks % M])
        centers.append(s0 + frame / 2)
    if not rows:
        return None, lags, np.array([])
    return np.array(rows, dtype=np.float32), lags, np.array(centers)


def tdoa_doppler(C, lags, centers, t_c, rate_max, coarse=8.0):
    """Шукає (лаг у центрі вікна, швидкість зміни лагу), максимізуючи суму
    кореляцій кадрів уздовж прямої lag(t) = lag0 + rate*(t - t_c).
    Рух дрона робить TDOA змінним у часі — без цього довге вікно «розмазує» пік.
    Повертає (lag0 у семплах, rate [семпл/семпл], peak, ratio)."""
    nf, L = C.shape
    dlag = lags[1] - lags[0]
    dt = centers - t_c
    span = max(np.max(np.abs(dt)), 1.0)
    # --- грубо: max-pooling по лагах + сітка швидкостей ---
    pool = max(1, int(round(coarse / dlag)))
    Lp = L // pool
    Cp = C[:, :Lp * pool].reshape(nf, Lp, pool).max(axis=2)
    step = coarse / span
    nr = int(np.ceil(rate_max / step))
    rates = np.arange(-nr, nr + 1) * step
    best = (-np.inf, 0.0, 0)
    base = np.arange(Lp)
    for r in rates:
        sh = np.round(r * dt / (dlag * pool)).astype(int)
        idx = base[None, :] + sh[:, None]
        valid = (idx >= 0) & (idx < Lp)
        acc = np.where(valid, np.take_along_axis(Cp, np.clip(idx, 0, Lp - 1), axis=1), 0).sum(axis=0)
        j = int(np.argmax(acc))
        if acc[j] > best[0]:
            best = (acc[j], r, j)
    _, r0, j0 = best
    lag0 = lags[0] + (j0 * pool + pool / 2) * dlag
    # --- точно: дрібна сітка навколо ---
    fine_lags = lag0 + np.arange(-3 * coarse, 3 * coarse + dlag / 2, dlag / 2)
    fine_rates = r0 + np.linspace(-step, step, 9)
    best = (-np.inf, 0.0, 0.0, None)
    for r in fine_rates:
        acc = np.zeros(len(fine_lags))
        for k in range(nf):
            acc += np.interp(fine_lags + r * dt[k], lags, C[k], left=0, right=0)
        j = int(np.argmax(acc))
        if acc[j] > best[0]:
            best = (acc[j], r, j, acc)
    pk, r_best, j, acc = best
    delta = 0.0
    if 0 < j < len(acc) - 1:
        den = acc[j - 1] - 2 * acc[j] + acc[j + 1]
        if den != 0:
            delta = 0.5 * (acc[j - 1] - acc[j + 1]) / den
    lag_best = fine_lags[j] + delta * (dlag / 2)
    # якість: другий пік (при найкращій швидкості) поза ±1 мс
    full = np.zeros(L)
    for k in range(nf):
        full += np.interp(lags + r_best * dt[k], lags, C[k], left=0, right=0)
    excl = max(1, int(48 / dlag))                 # ~1 мс при 48 кГц
    i = int(np.argmin(np.abs(lags - lag_best)))
    f2 = full.copy()
    f2[max(0, i - excl):i + excl + 1] = -np.inf
    second = float(np.max(f2)) if np.isfinite(np.max(f2)) else 0.0
    ratio = float(pk / second) if second > 0 else 99.0
    return lag_best, r_best, float(pk / nf), ratio


def _warp(y, pad, n_c, rate):
    """y_w[q] = y[q - rate*(q - pad - n_c)] — прибирає лінійний дрейф затримки (Доплер)."""
    if rate == 0:
        return y
    q = np.arange(len(y), dtype=np.float64)
    src = q - rate * (q - pad - n_c)
    return map_coordinates(y.astype(np.float64), [src], order=3, mode='constant', cval=0.0)


def gcc_phat(x, y, fs, max_lag_s, band, rate_max=0.0, frame=2048):
    """Затримка x відносно y у центрі вікна: x(n) ≈ y(n - lag(n)), lag(n) = lag + rate*(n - n_c).

    1) GCC-PHAT по коротких кадрах + пошук прямої lag(t) (грубо, стійко до руху);
    2) уточнення: y «розтягується» на знайдений rate (компенсація Доплера) і рахується
       когерентна GCC-PHAT на всьому вікні; кілька rate навколо — береться найкращий.
    Повертає (lag_s, rate, peak, ratio)."""
    m = int(np.ceil(max_lag_s * fs))
    pad = (len(y) - len(x)) // 2
    n_c = len(x) / 2
    C, lags, centers = gcc_frames(x, y, fs, m, band, frame=frame)
    if C is None:
        return np.nan, 0.0, 0.0, 0.0
    lag0, r0, pk0, ratio0 = tdoa_doppler(C, lags, centers, n_c, rate_max)
    if np.count_nonzero(x) < 0.97 * len(x):
        return lag0 / fs, r0, pk0, ratio0           # дірки від втрачених пакетів — лишаємо грубу оцінку
    # точне уточнення навколо (lag0, r0)
    span = len(x) / 2
    step = 8.0 / span if rate_max > 0 else 0.0
    m2 = int(np.ceil(abs(lag0))) + 64
    m2 = min(m2, pad)
    best = None
    for r in (r0 + np.linspace(-step, step, 5) if step else [0.0]):
        yw = _warp(y, pad, n_c, r)
        Cf, lf, _ = gcc_frames(x, yw, fs, m2, band, frame=len(x), interp=8)
        if Cf is None:
            continue
        cc = Cf[0]
        sel = np.abs(lf - lag0) <= 32                 # лише поблизу грубої оцінки
        if not np.any(sel):
            continue
        idx = np.nonzero(sel)[0]
        i = idx[np.argmax(cc[idx])]
        if best is None or cc[i] > best[0]:
            best = (cc[i], r, i, cc, lf)
    if best is None:
        return lag0 / fs, r0, pk0, ratio0
    pk, r, i, cc, lf = best
    delta = 0.0
    if 0 < i < len(cc) - 1:
        den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        if den != 0:
            delta = 0.5 * (cc[i - 1] - cc[i + 1]) / den
    L0 = lf[i] + delta * (lf[1] - lf[0])
    lag = L0 * (1.0 - r)       # x(n) = y_w(n-L0) = y(n - L0 - r(n-L0-n_c)) -> lag(n_c) = L0(1-r)
    return lag / fs, r, float(pk), ratio0


# ===========================================================================
# 4b. TDOA для кожного джерела окремо (кілька дронів): гребінчаста маска + узгоджений пошук
# ===========================================================================
COMB_TOL = 0.02            # запас гребінки навколо f0 джерела: похибка оцінки f0 і Доплер між вузлами
COMB_MIN_BANDS = 3         # менше гармонік після вирізання чужих — TDOA цього джерела не рахуємо
SRC_N_CAND = 12            # скільки піків кореляції брати кандидатами на пару з опорним вузлом
SRC_BEAM = 64              # ширина пучка при переборі комбінацій затримок
SRC_TOP = 8                # скільки найкращих комбінацій повертати (далі їх перевіряє геометрія)
SRC_FULL_WEIGHT = 0.5      # вага кореляції по ВСІЙ смузі в оцінці комбінації (розв'язує «нічиї» між двійниками)
SRC_MOVE_FRAME = 4096      # рухоме джерело: кадр для GCC по кадрах (вікно 0.5 с -> ~10 кадрів)
SRC_MOVE_POOL = 4          # рухоме джерело: криву по лагах рахуємо з кроком 4 семпли (уточнення — потім)
SRC_R_MIN_M = 10.0         # дрон не ближче за стільки метрів -> межа швидкості зміни TDOA пари v·b/(r·c)


def band_mask(f, band):
    """Маска частот: band = (lo, hi) — одна смуга, або [(lo, hi), ...] — гребінка гармонік."""
    b = np.asarray(band, dtype=float)
    if b.size == 0:
        return np.zeros(len(f), dtype=bool)
    if b.ndim == 1:
        return (f >= b[0]) & (f <= b[1])
    m = np.zeros(len(f), dtype=bool)
    for lo, hi in b:
        m |= (f >= lo) & (f <= hi)
    return m


def comb_bands(f0_lo, f0_hi, band, tol=None):
    """Смуги гармонік джерела, f0 якого на різних вузлах лежить у [f0_lo, f0_hi]:
    h-та смуга = [h·f0_lo·(1−tol), h·f0_hi·(1+tol)] ∩ band. Ширина росте з h — як і розкид гармонік.
    Типово tol = max(COMB_TOL, HARM_TOL): у справжнього квадрокоптера мотори розходяться на ~5 %
    (--harm-tol 0.05), і вузька гребінка відрізала б частину його гармонік."""
    tol = max(COMB_TOL, HARM_TOL) if tol is None else tol
    lo0, hi0 = f0_lo * (1 - tol), f0_hi * (1 + tol)
    out, h = [], 1
    while h * lo0 <= band[1]:
        lo, hi = max(h * lo0, band[0]), min(h * hi0, band[1])
        if hi > lo:
            out.append((lo, hi))
        h += 1
    return out


def subtract_bands(bands, others, min_width_hz=1.0):
    """bands мінус об'єднання others (усе — списки (lo, hi))."""
    out = []
    for lo, hi in bands:
        segs = [(lo, hi)]
        for olo, ohi in others:
            nxt = []
            for a, b in segs:
                if ohi <= a or olo >= b:
                    nxt.append((a, b))
                    continue
                if olo > a:
                    nxt.append((a, olo))
                if ohi < b:
                    nxt.append((ohi, b))
            segs = nxt
        out += [(a, b) for a, b in segs if b - a > min_width_hz]
    return out


def source_combs(groups, band, tol=None):
    """Для кожної групи (group_sources) — її гребінка без смуг, де є гармоніки ІНШИХ груп.
    Перекриття викидаються з обох джерел: там звук змішаний і кореляція тягнула б до чужого дрона."""
    raw = []
    for g in groups:
        f0s = [s['f0'] for s in g['nodes'].values()]
        raw.append(comb_bands(min(f0s), max(f0s), band, tol))
    return [subtract_bands(raw[k], [b for m, r in enumerate(raw) if m != k for b in r])
            for k in range(len(raw))]


class WindowSpectra:
    """Спектри всіх вузлів одного вікна, порахованні ОДИН раз і спільні для всіх джерел і пар.

    segs: {вузол: (x, x_ext, t_x_us)} — як у live.Pipeline._seg і analyze.main/get_seg:
    x — основне вікно (N семплів), x_ext — те саме, розширене на pad семплів з обох боків,
    t_x_us — час першого семплу x (мкс, з поправками годинника й offsets).
    Кореляція пари (i, j) у точності як у live.gcc_fast: cc(L) = Σ x_i[n]·x_ext_j[pad + n − L],
    tdoa_ij = (t_i − t_j) + L/fs (мкс), tdoa_ij = t_i − t_j (прихід звуку на i мінус на j)."""

    def __init__(self, segs, fs):
        x0, e0, _ = next(iter(segs.values()))
        self.N, self.pad, self.fs = len(x0), (len(e0) - len(x0)) // 2, fs
        self.nfft = 1 << (len(x0) + len(e0)).bit_length()
        self.f = np.fft.rfftfreq(self.nfft, 1 / fs)
        win = np.hanning(self.N)
        self.X = {n: np.fft.rfft(x * win, self.nfft) for n, (x, _, _) in segs.items()}
        self.Z = {n: np.fft.rfft(e, self.nfft) for n, (_, e, _) in segs.items()}
        self.t = {n: float(t) for n, (_, _, t) in segs.items()}
        self.segs = segs
        self._phat = {}
        self._curves = {}
        self._full = None

    def full_mask(self, band):
        """Маска всієї смуги аналізу — один об'єкт на вікно (щоб кеш кривих працював)."""
        if self._full is None:
            self._full = band_mask(self.f, band)
        return self._full

    def phat(self, i, j):
        """Нормований (PHAT) крос-спектр пари — однаковий для всіх джерел, тому кешується."""
        G = self._phat.get((i, j))
        if G is None:
            G = np.conj(self.X[i]) * self.Z[j]
            G /= np.abs(G) + 1e-12
            self._phat[(i, j)] = G
        return G

    def curve(self, i, j, mask, max_lag_s):
        """Кореляція пари лише на частотах mask: (tdoa_us[], cc[]) на цілих лагах |L| <= max_lag.
        Нормування на кількість частот у масці: 1.0 = повна когерентність (як у gcc_fast).
        Кешується в межах вікна (той самий об'єкт mask -> той самий результат)."""
        key = (i, j, id(mask), float(max_lag_s))
        hit = self._curves.get(key)
        if hit is not None:
            return hit
        nb = max(1, int(np.count_nonzero(mask)))
        cross = np.fft.irfft(np.where(mask, self.phat(i, j), 0), self.nfft) * (self.nfft / (2 * nb))
        m = min(int(np.ceil(max_lag_s * self.fs)), self.pad)
        L = np.arange(-m, m + 1)
        res = ((self.t[i] - self.t[j]) + L / self.fs * 1e6, cross[(self.pad - L) % self.nfft])
        self._curves[key] = res
        return res

    def moving_curve(self, i, j, bands, max_lag_s, rate_max):
        """Як curve, але для РУХОМОГО джерела: затримка пари за вікно змінюється лінійно
        (tdoa(t) = tdoa0 + rate·(t − t_c)), і одна кореляція по всьому вікну «розмазала» б пік.
        GCC-PHAT по кадрах (лише смуги bands), для кожного tdoa0 — найкраща rate з |rate| <= rate_max:
        крива[tdoa0] = max_rate середнє_кадрів cc_k(tdoa0 + rate·dt_k).
        -> (tdoa_us[], cc[], rate[] (с/с) для кожного tdoa0). Крок по лагу — SRC_MOVE_POOL семплів."""
        key = ('mv', i, j, id(bands), float(max_lag_s), float(rate_max))
        hit = self._curves.get(key)
        if hit is not None:
            return hit
        x, _, _ = self.segs[i]
        _, e, _ = self.segs[j]
        m = min(int(np.ceil(max_lag_s * self.fs)), self.pad)
        C, lags, centers = gcc_frames(x, e, self.fs, m, bands, frame=min(SRC_MOVE_FRAME, self.N), interp=1)
        if C is None:
            res = (np.array([0.0]), np.array([-1.0]), np.array([0.0]))
            self._curves[key] = res
            return res
        pool = SRC_MOVE_POOL
        nf, L = C.shape
        Lp = L // pool
        Cp = C[:, :Lp * pool].reshape(nf, Lp, pool).max(axis=2)
        lp = lags[:Lp * pool].reshape(Lp, pool).mean(axis=1)
        dt = centers - self.N / 2
        span = max(float(np.max(np.abs(dt))), 1.0)
        step = pool / span                                   # зсув на краю вікна змінюється на pool семплів
        nr = int(np.ceil(rate_max / step)) if rate_max > 0 else 0
        rates = np.arange(-nr, nr + 1) * step
        sh = np.round(rates[:, None] * dt[None, :] / pool).astype(int)        # [n_r, nf]
        idx = np.arange(Lp)[None, None, :] + sh[:, :, None]                     # [n_r, nf, Lp]
        ok = (idx >= 0) & (idx < Lp)
        vals = Cp[np.arange(nf)[None, :, None], np.clip(idx, 0, Lp - 1)]
        acc = np.where(ok, vals, 0.0).sum(axis=1) / nf                          # [n_r, Lp]
        br = np.argmax(acc, axis=0)
        res = ((self.t[i] - self.t[j]) + lp / self.fs * 1e6, acc[br, np.arange(Lp)], rates[br])
        self._curves[key] = res
        return res

    def refine_moving(self, i, j, mask, tdoa_us, rate, fine=16, halfw=2.0):
        """Уточнення для рухомого джерела: сигнал вузла j «розтягується» на rate (компенсація зміни
        затримки, analyze._warp), і на всьому вікні рахується когерентна кореляція біля tdoa_us
        (±halfw семплів, крок 1/fine) — як live.gcc_tracked. -> (tdoa_us, висота піку)."""
        if abs(rate) < 1e-7:
            return self.refine(i, j, mask, tdoa_us, fine)
        x, _, _ = self.segs[i]
        _, e, _ = self.segs[j]
        q = np.arange(len(e), dtype=np.float64)          # як _warp, але лінійна інтерполяція (у ~8 разів швидше;
        yw = np.interp(q - rate * (q - self.pad - self.N / 2), q, e, left=0.0, right=0.0)   # фазу не зсуває)
        G = np.conj(self.X[i]) * np.fft.rfft(yw, self.nfft)
        G /= np.abs(G) + 1e-12
        k = np.nonzero(mask)[0]
        if len(k) == 0:
            return tdoa_us, 0.0
        Gk, w, nb = G[k], 2 * np.pi * k / self.nfft, len(k)
        L0 = (tdoa_us - (self.t[i] - self.t[j])) * self.fs / 1e6 / (1.0 - rate)   # лаг у «розтягнутому» сигналі
        Lf = L0 + np.arange(-halfw * fine, halfw * fine + 1) / fine
        ccf = (np.exp(1j * np.outer(self.pad - Lf, w)) @ Gk).real / nb
        q = int(np.argmax(ccf))
        delta = 0.0
        if 0 < q < len(ccf) - 1:
            den = ccf[q - 1] - 2 * ccf[q] + ccf[q + 1]
            if den != 0:
                delta = 0.5 * (ccf[q - 1] - ccf[q + 1]) / den
        L = (Lf[q] + delta / fine) * (1.0 - rate)            # lag(n_c) = L_w·(1 − rate), як у gcc_phat
        return (self.t[i] - self.t[j]) + L / self.fs * 1e6, float(ccf[q])

    def refine(self, i, j, mask, tdoa_us, fine=16):
        """Субсемпльне уточнення піку біля tdoa_us (±1 семпл), як друга половина live.gcc_fast:
        пряме обчислення кореляції для дробових лагів по ненульових частотах маски.
        -> (tdoa_us, висота піку)."""
        G = np.where(mask, self.phat(i, j), 0)
        k = np.nonzero(G)[0]
        if len(k) == 0:
            return tdoa_us, 0.0
        nb = len(k)
        L0 = (tdoa_us - (self.t[i] - self.t[j])) * self.fs / 1e6
        Lf = np.round(L0) + np.arange(-fine, fine + 1) / fine
        w = 2 * np.pi * k / self.nfft
        ccf = (np.exp(1j * np.outer(self.pad - Lf, w)) @ G[k]).real / nb
        q = int(np.argmax(ccf))
        delta = 0.0
        if 0 < q < len(ccf) - 1:
            den = ccf[q - 1] - 2 * ccf[q] + ccf[q + 1]
            if den != 0:
                delta = 0.5 * (ccf[q - 1] - ccf[q + 1]) / den
        L = Lf[q] + delta / fine
        return (self.t[i] - self.t[j]) + L / self.fs * 1e6, float(ccf[q])


def _local_peaks(v, n_max, rel=0.3):
    """Індекси локальних максимумів v, не нижчих за rel·max, найвищі n_max."""
    if len(v) < 3:
        return np.array([int(np.argmax(v))])
    k = np.nonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]))[0] + 1
    k = k[v[k] >= max(rel * np.max(v), 1e-3)]
    if len(k) == 0:
        return np.array([int(np.argmax(v))])
    return k[np.argsort(-v[k])][:n_max]


def source_tdoa_candidates(ws, nodes, pos, c, mask, margin_s=0.5e-3, prior=None, prior_halfw_us=300.0,
                           n_cand=None, beam=None, top=None, full=None, full_weight=None,
                           bands=None, vmax=0.0):
    """Узгоджені набори TDOA одного джерела (його гребінка mask) для всіх пар вузлів.

    Невідомі — затримки приходу d_n = t_n − t_ref відносно опорного вузла (d_ref = 0), тоді
    tdoa_ij = d_i − d_j для БУДЬ-ЯКОЇ пари. Кандидати d_n — піки кореляції пари (ref, n);
    комбінації перебираються пучком (beam search), оцінка комбінації = середнє cc_ij(d_i − d_j)
    по ВСІХ парах. Так пари з хибними піками не можуть «домовитися» між собою, а фізично
    неможливі затримки (|tdoa_ij| > |p_i − p_j|/c + margin) відкинуті одразу.

    prior: {(i, j): tdoa_us} — прогноз із супроводу цього джерела; кандидати тоді лише в
    ±prior_halfw_us навколо нього (менше за пів періоду 1/f0 — періодичні «двійники» не проходять).

    full: маска всієї смуги (ws.full_mask(band)). Сума гармонік періодична з періодом 1/f0, тож
    кореляція по гребінці має «двійників» через кожні 1/f0 з майже однаковою висотою, і якщо база
    більша за c/(2·f0) (стенд 0.7 м при 700 Гц), геометрія їх теж не відрізняє. Неперіодична частина
    звуку дрона (широкосмуговий шум гвинтів між гармоніками) дає пік лише на справжній затримці —
    тому до оцінки додається full_weight × кореляція по всій смузі.

    bands + vmax > 0 (рухоме джерело, поле): криві з компенсацією руху (WindowSpectra.moving_curve),
    межа швидкості зміни TDOA пари — vmax·|p_i − p_j| / (SRC_R_MIN_M·c); кореляція по всій смузі тоді
    не додається (геометрія з 5 вузлів і так відсіює двійників, а кадрова GCC по всій смузі — дорога).

    Повертає до top комбінацій від найкращої:
    [{'score', 'd': {n: мкс}, 'pairs': [(i, j, tdoa_us, rate_s_per_s)]}].
    TDOA тут з точністю до семпла (~21 мкс; для рухомого — до 4 семплів) — переможця уточнює
    refine_source_pairs."""
    n_cand = SRC_N_CAND if n_cand is None else n_cand
    beam = SRC_BEAM if beam is None else beam
    top = SRC_TOP if top is None else top
    nodes = sorted(n for n in nodes if n in pos and n in ws.X)
    if len(nodes) < 2 or not np.any(mask):
        return []
    moving = bands is not None and vmax > 0
    rcurves = {}
    if moving:
        curves = {}
        for i, j in itertools.combinations(nodes, 2):
            b = np.linalg.norm(pos[i] - pos[j])
            T, V, R = ws.moving_curve(i, j, bands, b / c + margin_s, min(2 * vmax / c, vmax * b / (SRC_R_MIN_M * c)))
            curves[(i, j)], rcurves[(i, j)] = (T, V), (T, R)
        full = None
    else:
        curves = {(i, j): ws.curve(i, j, mask, np.linalg.norm(pos[i] - pos[j]) / c + margin_s)
                  for i, j in itertools.combinations(nodes, 2)}

    full_weight = SRC_FULL_WEIGHT if full_weight is None else full_weight
    fcurves = ({(i, j): ws.curve(i, j, full, np.linalg.norm(pos[i] - pos[j]) / c + margin_s)
                for i, j in itertools.combinations(nodes, 2)} if full is not None and full_weight > 0 else {})

    def look(i, j, tau):
        sgn, key = (1.0, (i, j)) if (i, j) in curves else (-1.0, (j, i))
        T, V = curves[key]
        v = np.interp(sgn * tau, T, V, left=-1.0, right=-1.0)
        if fcurves:
            T, V = fcurves[key]
            v = v + full_weight * np.interp(sgn * tau, T, V, left=-1.0, right=-1.0)
        return v

    ref = nodes[0]
    cands = {}
    for n in nodes[1:]:
        T, V = curves[(ref, n)]                    # tdoa_ref,n = d_ref − d_n = −d_n
        if prior is not None and (ref, n) in prior:
            sel = np.abs(T - prior[(ref, n)]) <= prior_halfw_us
            if np.any(sel):
                idx = np.nonzero(sel)[0]
                pk = idx[_local_peaks(V[idx], 2, rel=0.0)]
            else:
                pk = _local_peaks(V, n_cand)
        else:
            pk = _local_peaks(V, n_cand)
        cands[n] = -T[pk]
    states = [(0.0, {ref: 0.0})]
    for n in nodes[1:]:
        nxt = []
        for sc, d in states:
            dn = cands[n]
            add = np.zeros(len(dn))
            for m, dm in d.items():
                add += look(m, n, dm - dn)
            for q in range(len(dn)):
                nxt.append((sc + float(add[q]), {**d, n: float(dn[q])}))
        nxt.sort(key=lambda s: -s[0])
        states = nxt[:beam]
    n_pairs = len(nodes) * (len(nodes) - 1) // 2
    out = []
    for sc, d in states[:top]:
        def rate_of(i, j):
            if not rcurves:
                return 0.0
            T, R = rcurves[(i, j)]
            return float(R[int(np.argmin(np.abs(T - (d[i] - d[j]))))])
        out.append({'score': sc / n_pairs / (1.0 + (full_weight if fcurves else 0.0)), 'd': d,
                    'pairs': [(i, j, d[i] - d[j], rate_of(i, j)) for i, j in itertools.combinations(nodes, 2)]})
    return out


def refine_source_pairs(ws, mask, cand):
    """Субсемпльне уточнення всіх пар вибраної комбінації (рухоме джерело — з «розтягуванням»
    на rate пари). -> [(i, j, tdoa_us, peak, rate)]."""
    out = []
    for i, j, tau, rate in cand['pairs']:
        if rate:
            t2, pk = ws.refine_moving(i, j, mask, tau, rate, halfw=SRC_MOVE_POOL + 1.0)
        else:
            t2, pk = ws.refine(i, j, mask, tau)
        out.append((i, j, t2, pk, rate))
    return out



SRC_MAX_SPEED_RATIO = 1.25   # азимут: |s|·c плоскої хвилі фізично <= 1; більше — «двійник» з хибних піків
SRC_MIN_SPEED_RATIO = 0.75   # (лише для об'ємної решітки, де |s|·c має бути ≈ 1)
SRC_GEO_TOP = 3              # координати: скільки найкращих комбінацій перевіряти solve_position (повільно)
SRC_PRIOR_S = 1.0            # прогноз TDOA джерела з попереднього розв'язку дійсний стільки секунд


# ===========================================================================
# Швидке уточнення координат від попереднього фіксу
# ===========================================================================
def solve_from(pairs, pos, c, search, p0, z_fixed=None, max_rms_us=60.0, jac=False):
    """Один least_squares від попередньої точки (замість 9–27 стартів analyze.solve_position).
    Повертає [(p, rms_us)] або None, якщо нев'язка завелика (тоді — повний пошук)."""
    ui = np.array([pos[p[0]] for p in pairs])
    uj = np.array([pos[p[1]] for p in pairs])
    meas = np.array([p[2] for p in pairs]) * 1e-6 * c
    w = np.array([p[3] for p in pairs])
    P = np.array([pos[u] for u in {p[0] for p in pairs} | {p[1] for p in pairs}])
    cen = P.mean(axis=0)
    m = search.get('xy_margin_m', 300)
    zl, zh = search.get('z_min_m', 0), search.get('z_max_m', 300)

    def full(q):
        return np.array([q[0], q[1], z_fixed]) if z_fixed is not None else q

    def res(q):
        p = full(q)
        return (np.linalg.norm(p - ui, axis=1) - np.linalg.norm(p - uj, axis=1) - meas) * w

    def res_jac(q):
        p = full(q)
        ei = (p - ui) / np.maximum(np.linalg.norm(p - ui, axis=1, keepdims=True), 1e-9)
        ej = (p - uj) / np.maximum(np.linalg.norm(p - uj, axis=1, keepdims=True), 1e-9)
        J = (ei - ej) * w[:, None]
        return J if z_fixed is None else J[:, :2]

    if z_fixed is None:
        lb, ub = [cen[0] - m, cen[1] - m, zl], [cen[0] + m, cen[1] + m, zh]
        s = np.array(p0, dtype=float)
    else:
        lb, ub = [cen[0] - m, cen[1] - m], [cen[0] + m, cen[1] + m]
        s = np.array(p0[:2], dtype=float)
    s = np.clip(s, np.array(lb) + 1e-3, np.array(ub) - 1e-3)
    r = least_squares(res, s, bounds=(lb, ub), loss='soft_l1', f_scale=2.0 * 1e-4 * c, jac=res_jac if jac else '2-point')
    p = full(r.x)
    d = np.linalg.norm(p - ui, axis=1) - np.linalg.norm(p - uj, axis=1)
    rms_us = float(np.sqrt(np.mean((d - meas) ** 2)) / c * 1e6)
    if rms_us > max_rms_us:
        return None
    return [(p, rms_us)]


# ===========================================================================
# Пеленг для маленької решітки (плоска хвиля)
# ===========================================================================
def solve_bearing(pairs, pos, c):
    """pairs: [(i, j, tdoa_us, w)], tdoa = t_i - t_j.
    Плоска хвиля з напрямку u (одиничний, від решітки до джерела): t_i = T - u·p_i / c,
    тож tdoa_ij = s·(p_j - p_i), s = u / c. МНК для s (2D або 3D, якщо вузли на різній висоті).
    -> (азимут° від півночі за годинниковою, кут місця°, нев'язка мкс, |s|·c)"""
    used = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    P = np.array([pos[u] for u in used])
    dim = 3 if np.ptp(P[:, 2]) > 0.2 else 2
    Am = np.array([(pos[j] - pos[i])[:dim] for i, j, _, _ in pairs])
    y = np.array([p[2] for p in pairs]) * 1e-6
    w = np.array([p[3] for p in pairs])
    if np.linalg.matrix_rank(Am) < dim:
        return None
    s, *_ = np.linalg.lstsq(Am * w[:, None], y * w, rcond=None)
    res = (Am @ s - y) * 1e6
    rms = float(np.sqrt(np.mean(res ** 2)))
    sh = np.hypot(s[0], s[1]) * c
    az = float(np.degrees(np.arctan2(s[0], s[1])) % 360)
    if dim == 3:
        el = float(np.degrees(np.arctan2(s[2] * c, sh)))          # u_z > 0 (джерело вище) -> s_z > 0
    else:
        el = float(np.degrees(np.arccos(np.clip(sh, 0.0, 1.0))))  # над площиною решітки (дзеркало не відрізнити)
    return az, el, rms, float(np.linalg.norm(s) * c)


def tdoa_closed_form(pairs, pos, c):
    """Наближена точка за TDOA без ітерацій (лінеаризація, як у методі Чана), для старту least_squares.
    Опорний вузол r; d_n = c·(t_n − t_r), R = |p − p_r|. З |p − p_n|² = (R + d_n)²:
        2(p_n − p_r)·p + 2·d_n·R = |p_n|² − |p_r|² − d_n²   (лінійно щодо x, y, z, R)
    Потрібно >= 4 невідомих рівнянь, тобто >= 5 вузлів. -> np.array(3) або None."""
    used = sorted({q[0] for q in pairs} | {q[1] for q in pairs})
    if len(used) < 5:
        return None
    r = used[0]
    d = {}
    for i, j, t, *_ in pairs:
        if i == r:
            d[j] = -t * 1e-6 * c          # tdoa_rj = t_r − t_j
        elif j == r:
            d[i] = t * 1e-6 * c
    if len(d) < 4:
        return None
    pr = pos[r]
    A_ = np.array([np.r_[2 * (pos[n] - pr), 2 * d[n]] for n in d])
    b_ = np.array([pos[n] @ pos[n] - pr @ pr - d[n] ** 2 for n in d])
    try:
        sol, *_ = np.linalg.lstsq(A_, b_, rcond=None)
    except np.linalg.LinAlgError:
        return None
    p = sol[:3]
    return p if np.all(np.isfinite(p)) else None


def pick_source_solution(cands, ws, mask, pos, c, mode, search, max_rms_us, z_fixed=None, p0=None, choose=None):
    """Перша (за узгодженістю кореляцій) комбінація TDOA джерела, яка ще й геометрично можлива.

    cands — analyze.source_tdoa_candidates. Перевірка: азимут — нев'язка плоскої хвилі і |s|·c
    (швидкість звуку вздовж решітки не може перевищувати c), координати — нев'язка solve_position.
    Переможця уточнюємо субсемпльно й перевіряємо ще раз.
    Координати: p0 — попередня точка цього джерела; тоді спершу один least_squares від неї (solve_from),
    і лише якщо не зійшлося — повний мультистарт solve_position. Уточнений розв'язок — завжди від грубого.
    choose(sols) -> ((p, rms), how): вибір серед кількох розв'язків з однаковою нев'язкою (4 вузли дають
    інколи 2 точки) — SourceLocator передає choose_candidate зі СВОЇМ попереднім фіксом цього джерела.
    -> {'score', 'rank', 'pairs': [(i, j, tdoa_us, peak)], 'bearing'| 'fix'} або None."""
    P = np.array([pos[n] for n in sorted({n for cd in cands[:1] for n in cd['d']})] or [[0, 0, 0]])
    vol = np.ptp(P[:, 2]) > 0.2

    def geo(pairs, lim, start=None, multistart=True):
        if mode == 'bearing':
            br = solve_bearing(pairs, pos, c)
            if br is None or br[2] > lim or br[3] > SRC_MAX_SPEED_RATIO or (vol and br[3] < SRC_MIN_SPEED_RATIO):
                return None
            return {'bearing': {'az': br[0], 'el': br[1], 'rms': br[2], 'speed_ratio': br[3]}}
        closed = False
        if start is None and z_fixed is None:
            start = tdoa_closed_form(pairs, pos, c)     # 5+ вузлів: старт без мультистарту
            if start is not None:
                closed = True
                start = np.clip(start, [-1e4, -1e4, search.get('z_min_m', 0) + 0.5], [1e4, 1e4, search.get('z_max_m', 300) - 0.5])
        sols = solve_from(pairs, pos, c, search, start, z_fixed, max_rms_us=lim, jac=True) if start is not None else None
        if not sols and closed and not multistart:
            return None          # груба перевірка, 5+ вузлів: двійник не сходиться і з точного старту
        if not sols:
            sols = solve_position(pairs, pos, c, search, z_fixed=z_fixed, jac=True)
        if not sols:
            return None
        if choose is not None and len(sols) > 1:
            (p, rms), how = choose(sols)
        else:
            (p, rms), how = min(sols, key=lambda q: q[1]), ('unique' if len(sols) == 1 else 'min_rms')
        if rms > lim:
            return None
        return {'fix': {'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2]), 'rms': rms,
                        'mode': '3D' if z_fixed is None else '2D', 'n_solutions': len(sols), 'how': how}}

    for rank, cd in enumerate(cands):
        if mode != 'bearing' and rank >= SRC_GEO_TOP:
            break
        coarse = [(i, j, t, 1.0) for i, j, t, _ in cd['pairs']]
        g0 = geo(coarse, max_rms_us + 30.0, p0, multistart=False)   # TDOA ще з точністю до семпла (~21 мкс)
        if g0 is None:
            continue
        fine = refine_source_pairs(ws, mask, cd)
        f0p = g0.get('fix')
        used = sorted({q[0] for q in fine} | {q[1] for q in fine})
        # рухоме джерело: усі пари -> до одного моменту випромінювання (як у старому конвеєрі)
        geo_pairs = common_emission([(i, j, t, 1.0, r) for i, j, t, _, r in fine], used)
        g = geo(geo_pairs, max_rms_us, None if f0p is None else (f0p['x'], f0p['y'], f0p['z']))
        if g is None:
            continue
        return {'score': cd['score'], 'rank': rank, 'pairs': fine, **g}
    return None


SRC_HIST_S = 60.0            # скільки секунд історії азимутів/координат тримати для кожного джерела


class SourceLocator:
    """Крок 4: азимут (мала решітка) або координати (поле) КОЖНОГО джерела окремо.

    Раніше в конвеєрі був один стан на всю систему: один попередній фікс (last_fix), один супровід
    пар (pair_trk), один трек. Тут усе це — окремо для кожного id з SourceTracker:
      * 'tdoa' — останні TDOA джерела: прогноз, навколо якого шукаються піки (крок 3, менше 1/(2·f0));
      * 'p'    — остання точка: старт для швидкого solve_from і вибір серед неоднозначних розв'язків
                 (choose_candidate: найближчий до СВОГО попереднього фіксу, далі — узгодженість гучності
                 саме цього джерела на вузлах, далі — найближчий до центру);
      * hist   — історія азимутів/координат для треку на карті.
    Гучність джерела на вузлі — енергія спектра вузла в смугах ЙОГО гармонік (не загальний рівень,
    у якому змішані всі дрони). HDOP/VDOP — у точці цього джерела.
    Один клас для live.py і analyze.py --multi."""

    def __init__(self, pos, c, band, mode, search=None, max_rms_us=300.0, margin_s=0.5e-3,
                 z_3nodes=30.0, vmax=12.0, hist_s=SRC_HIST_S):
        self.pos, self.c, self.band, self.mode = pos, c, tuple(band), mode
        self.search = search or {}
        self.max_rms_us, self.margin_s, self.z_3nodes, self.vmax, self.hist_s = \
            max_rms_us, margin_s, z_3nodes, vmax, hist_s
        self.state = {}                     # id -> {'t', 'tdoa': {(i, j): мкс}, 'p': np.array | None}
        self.hist = {}                      # id -> deque[(t, az, el, rms)] або [(t, x, y, z)]

    def reset(self):
        self.state.clear()
        self.hist.clear()

    def _solve(self, ws, segs, mask, full, prior, halfw, z_fixed, p0, choose, bands=None):
        """Спершу вузько біля прогнозу (якщо є), потім вільний пошук; вільний перемагає, лише якщо
        його кореляції помітно кращі (трек «з'їхав» на двійника) — див. крок 3."""
        sol = None
        if prior is not None:
            cands = source_tdoa_candidates(ws, segs, self.pos, self.c, mask, self.margin_s,
                                           prior=prior, prior_halfw_us=halfw, full=full,
                                           bands=bands, vmax=self.vmax if bands is not None else 0.0)
            sol = pick_source_solution(cands, ws, mask, self.pos, self.c, self.mode, self.search,
                                       self.max_rms_us, z_fixed, p0, choose)
        cands = source_tdoa_candidates(ws, segs, self.pos, self.c, mask, self.margin_s, full=full,
                                       bands=bands, vmax=self.vmax if bands is not None else 0.0)
        if sol is None or (cands and cands[0]['score'] > sol['score'] / 0.8):
            free = pick_source_solution(cands, ws, mask, self.pos, self.c, self.mode, self.search,
                                        self.max_rms_us, z_fixed, p0, choose)
            if free is not None and (sol is None or free['score'] > sol['score']):
                sol = free
        return sol

    def step(self, tc, segs, fs, tracked):
        """tc — час вікна (с); segs — {вузол: (x, x_ext, t_us)}; tracked — SourceTracker.update(...).
        -> {id: {'n_bands', 'coh', 'tdoa': {'i-j': мкс}, 'bearing' | 'fix'}} для підтверджених джерел
        ('n_bands' — і для непідтверджених; без 'coh', якщо розв'язку немає)."""
        out = {}
        segs = {n: v for n, v in segs.items() if n in self.pos}
        if len(segs) < 3 or not tracked:
            return out
        ws = None
        combs = source_combs([s['group'] for s in tracked], self.band)
        z_fixed = None if len(segs) >= 4 else self.z_3nodes
        used = sorted(segs)
        for s, comb in zip(tracked, combs):
            sid = s['id']
            out[sid] = {'n_bands': len(comb)}
            if not s['confirmed'] or len(comb) < COMB_MIN_BANDS:
                continue
            if ws is None:
                ws = WindowSpectra(segs, fs)
                full = ws.full_mask(self.band)
            mask = band_mask(ws.f, comb)
            st = self.state.get(sid)
            fresh = st is not None and 0 < tc - st['t'] <= SRC_PRIOR_S
            # прогноз TDOA: останнє значення + швидкість його зміни × час (рухомий дрон)
            prior = ({k: v + st['rate'].get(k, 0.0) * (tc - st['t']) * 1e6 for k, v in st['tdoa'].items()}
                     if fresh else None)
            p0 = st['p'] if fresh else None
            halfw = min(300.0, 0.4e6 / max(s['f0'], 1.0))      # < пів періоду 1/f0
            levels = {n: 10 * np.log10(float(np.sum(np.abs(ws.X[n][mask]) ** 2)) + 1e-30) for n in used}
            prev = ((st['t'], st['p']), tc) if st is not None and st['p'] is not None and tc - st['t'] < 2.0 else None

            def choose(sols, levels=levels, prev=prev):
                return choose_candidate(sols, self.pos, used, levels, prev, self.vmax)

            moving = self.mode == 'position' and self.vmax > 0
            sol = self._solve(ws, segs, mask, full, prior, halfw, z_fixed, p0, choose,
                              bands=comb if moving else None)
            if sol is None:
                continue
            r = out[sid]
            r['coh'] = round(float(sol['score']), 3)
            r['tdoa'] = {f'{i}-{j}': round(float(t), 1) for i, j, t, _, _ in sol['pairs']}
            p = None
            if sol.get('bearing'):
                b = sol['bearing']
                r['bearing'] = b
                self.hist.setdefault(sid, collections.deque()).append((tc, b['az'], b['el'], b['rms']))
            if sol.get('fix'):
                f = dict(sol['fix'])
                p = np.array([f['x'], f['y'], f['z']])
                hd, vd = dop_at(p, [self.pos[u] for u in used], self.c)
                f['hdop'] = None if not np.isfinite(hd) else float(hd)
                f['vdop'] = None if not np.isfinite(vd) else float(vd)
                f['n'] = len(used)
                r['fix'] = f
                self.hist.setdefault(sid, collections.deque()).append((tc, f['x'], f['y'], f['z']))
            self.state[sid] = {'t': tc, 'tdoa': {(i, j): t for i, j, t, _, _ in sol['pairs']},
                               'rate': {(i, j): rt for i, j, _, _, rt in sol['pairs']}, 'p': p}
        live_ids = {s['id'] for s in tracked}
        for sid in [k for k, v in self.state.items() if k not in live_ids and tc - v['t'] > 5 * SRC_PRIOR_S]:
            del self.state[sid]
        for sid in list(self.hist):
            dq = self.hist[sid]
            while dq and tc - dq[0][0] > self.hist_s:
                dq.popleft()
            if not dq:
                del self.hist[sid]
        return out


# ===========================================================================
# Крок 5: дрони — злиття дублікатів і фільтр Калмана для кожного дрона
# ===========================================================================
DRONE_MERGE_DEG = 8.0        # напрямок: джерела ближче за стільки градусів (кут між векторами) — один дрон
DRONE_MERGE_M = 5.0          # координати: ближче за стільки метрів (або 3σ) — один дрон
DRONE_GATE = 16.3             # ворота асоціації: χ² з 3 ступенями свободи, p = 0.999
DRONE_CONFIRM = (3, 5)       # дрон підтверджено, якщо був у 3 з останніх 5 вікон
DRONE_MAX_AGE_S = 5.0        # без вимірів довше — дрон видаляється (детекція має пропуски)
DRONE_ACC = 6.0              # м/с²: шум процесу (FPV різко маневрує)
DRONE_ANG_ACC = 60.0         # °/с²: те саме для напрямку (проліт над решіткою — швидкий поворот)
DRONE_SIG_MIN_M = 1.0        # мінімальна σ координати виміру, м
DRONE_SIG_DIR = 5.0          # σ напрямку виміру, ° (азимут ~2°, кут місця на плоскій решітці грубіший)
DRONE_VEL0_M, DRONE_VEL0_DEG = 10.0, 60.0   # σ початкової швидкості нового треку (м/с; °/с)
DRONE_SRC_BONUS = 0.5        # вимір від того ж f0-треку, що вже належить дрону, — вартість ×0.5
DRONE_PATH_S = 60.0          # скільки секунд траєкторії дрона тримати для карти
DRONE_TRACK_MERGE_D2 = 9.0   # два треки нерозрізненні: (x1−x2)ᵀ(P1+P2)⁻¹(x1−x2) по положенню менше за це...
DRONE_TRACK_MERGE_N = 4      # ...стільки вікон поспіль (1 с) -> молодший вливається в старший


def _dir_vec(az, el):
    """Азимут (від півночі за год. стрілкою) і кут місця, ° -> одиничний вектор (схід, північ, вгору)."""
    a, e = np.radians(az), np.radians(el)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


def _vec_dir(u):
    """Вектор -> (азимут°, кут місця°)."""
    u = np.asarray(u, dtype=float)
    n = np.linalg.norm(u) or 1.0
    return float(np.degrees(np.arctan2(u[0], u[1])) % 360.0), float(np.degrees(np.arcsin(np.clip(u[2] / n, -1, 1))))


class DroneTracker:
    """Супровід ДРОНІВ (а не f0-джерел): злиття дублікатів + фільтр Калмана для кожного дрона.

    Чому окремий рівень над SourceTracker/SourceLocator: один квадрокоптер дає кілька f0-джерел
    (4 мотори крутяться по-різному), і f0-трек рветься, коли f0 «стрибає» між моторами. Але всі ці
    джерела показують ОДНЕ місце. Тому дрон визначається простором, а не частотою:
      1. виміри одного вікна (азимут або точка кожного джерела), що ближчі за DRONE_MERGE_*, зливаються
         в один (зважене за точністю середнє — «злиття інформації»);
      2. кожен дрон — фільтр Калмана зі сталою швидкістю: стан (x, y, z, vx, vy, vz) у полі або
         (u, du/dt) на малій решітці, де u — одиничний вектор напрямку (схід, північ, вгору). Вектор, а не
         (азимут, кут місця): коли дрон пролітає над решіткою, азимут «стрибає» на 180°, а вектор — плавний;
      3. асоціація вимірів з дронами — угорський алгоритм за відстанню Махаланобіса d² = yᵀS⁻¹y
         (ворота χ², p = 0.999): викид (рідкісний хибний пік, точка за 300 м) у ворота не потрапляє;
         вимір від f0-треку, що вже належить цьому дрону, отримує бонус (DRONE_SRC_BONUS);
      4. невикористаний вимір -> новий (непідтверджений) дрон; підтвердження — DRONE_CONFIRM;
         видалення — DRONE_MAX_AGE_S без вимірів або 3 пропуски поспіль у непідтвердженого;
      5. злиття ТРЕКІВ: якщо два треки нерозрізненні з урахуванням обох похибок DRONE_TRACK_MERGE_N
         вікон поспіль (дублікат, що народився в іншому вікні) — молодший вливається в старший.
         «Поспіль» — щоб два справжні дрони, що на мить перетнулися, не злилися.
    Один клас для live.py і analyze.py --multi."""

    def __init__(self, mode, c=343.0, path_s=DRONE_PATH_S):
        self.mode, self.c, self.path_s = mode, c, path_s
        self.d = 3                                   # поле: x, y, z; мала решітка: вектор напрямку u
        acc = np.radians(DRONE_ANG_ACC) if mode == 'bearing' else DRONE_ACC
        self.q = acc ** 2
        self.tracks = []
        self.next_id = 1
        self.close_n = {}                        # (id_a, id_b) -> скільки вікон поспіль треки нерозрізненні

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.close_n = {}

    def _merge_tracks(self, t):
        """Крок 5 (злиття треків): нерозрізненні DRONE_TRACK_MERGE_N вікон поспіль -> один дрон."""
        d = self.d
        cur = [tr for tr in self.tracks if t - tr['t'] <= 1.0]
        states = {tr['id']: (self._predict(tr, t) if tr['t'] != t else (tr['x'], tr['P'])) for tr in cur}
        seen = set()
        for a, b in itertools.combinations(cur, 2):
            key = (min(a['id'], b['id']), max(a['id'], b['id']))
            (xa, Pa), (xb, Pb) = states[a['id']], states[b['id']]
            dx = xa[:d] - xb[:d]
            d2 = float(dx @ np.linalg.solve(Pa[:d, :d] + Pb[:d, :d], dx))
            if d2 <= DRONE_TRACK_MERGE_D2:
                self.close_n[key] = self.close_n.get(key, 0) + 1
                seen.add(key)
        self.close_n = {k: v for k, v in self.close_n.items() if k in seen}
        gone = set()
        for (ia, ib), n in sorted(self.close_n.items(), key=lambda kv: -kv[1]):
            if n < DRONE_TRACK_MERGE_N or ia in gone or ib in gone:
                continue
            ta = next(tr for tr in self.tracks if tr['id'] == ia)
            tb = next(tr for tr in self.tracks if tr['id'] == ib)
            old, new = (ta, tb) if ta['t0'] <= tb['t0'] else (tb, ta)
            (xo, Po), (xn, Pn) = states[old['id']], states[new['id']]
            Io, In = np.linalg.inv(Po), np.linalg.inv(Pn)
            P = np.linalg.inv(Io + In)
            old['x'], old['P'], old['t'] = P @ (Io @ xo + In @ xn), P, max(old['t'], new['t'])
            if self.mode == 'bearing':
                old['x'][:3] /= (np.linalg.norm(old['x'][:3]) or 1.0)
            old['src'] |= new['src']
            old['src_last'] |= new['src_last'] if new['t'] == t else set()
            old['confirmed'] = old['confirmed'] or new['confirmed']
            old['merged_ids'] = old.get('merged_ids', set()) | {new['id']} | new.get('merged_ids', set())
            gone.add(new['id'])
        if gone:
            self.tracks = [tr for tr in self.tracks if tr['id'] not in gone]
            self.close_n = {k: v for k, v in self.close_n.items() if k[0] not in gone and k[1] not in gone}

    # ---- виміри ----
    def _measurements(self, sources):
        out = []
        for s in sources:
            if not s.get('confirmed'):
                continue
            if self.mode == 'bearing' and s.get('bearing'):
                b = s['bearing']
                z = _dir_vec(b['az'], b['el'])
                R = np.eye(3) * np.radians(DRONE_SIG_DIR) ** 2
            elif self.mode != 'bearing' and s.get('fix'):
                f = s['fix']
                z = np.array([f['x'], f['y'], f['z']], dtype=float)
                st = self.c * max(f.get('rms') or 0.0, 5.0) * 1e-6           # σ різниці відстаней, м
                sh = max(DRONE_SIG_MIN_M, st * (f.get('hdop') or 3.0))
                sv = max(DRONE_SIG_MIN_M, st * (f.get('vdop') or 3.0))
                R = np.diag([sh ** 2, sh ** 2, sv ** 2])
            else:
                continue
            out.append({'z': z, 'R': R, 'src': {s['id']}, 'f0': [float(s['f0'])], 'w': float(s.get('coh') or 0.0)})
        return out

    def _close(self, a, b):
        if self.mode == 'bearing':
            cosang = float(a['z'] @ b['z']) / (np.linalg.norm(a['z']) * np.linalg.norm(b['z']) + 1e-12)
            return np.degrees(np.arccos(np.clip(cosang, -1, 1))) <= DRONE_MERGE_DEG
        lim = max(DRONE_MERGE_M, 3 * np.sqrt(a['R'][0, 0] + b['R'][0, 0]))
        return np.linalg.norm(a['z'] - b['z']) <= lim

    def _merge(self, meas):
        """Злиття дублікатів одного вікна: z = (ΣR⁻¹)⁻¹ Σ R⁻¹ z (точніший вимір важить більше)."""
        clusters = []
        for m in sorted(meas, key=lambda q: -q['w']):
            for cl in clusters:
                if self._close(cl, m):
                    z2 = m['z'].copy()
                    Ia, Ib = np.linalg.inv(cl['R']), np.linalg.inv(m['R'])
                    R = np.linalg.inv(Ia + Ib)
                    cl['z'] = R @ (Ia @ cl['z'] + Ib @ z2)
                    if self.mode == 'bearing':
                        cl['z'] = cl['z'] / (np.linalg.norm(cl['z']) or 1.0)
                    cl['R'] = R
                    cl['src'] |= m['src']
                    cl['f0'] += m['f0']
                    cl['w'] = max(cl['w'], m['w'])
                    cl['n'] += 1
                    break
            else:
                clusters.append({**m, 'src': set(m['src']), 'f0': list(m['f0']), 'n': 1})
        return clusters

    # ---- фільтр Калмана зі сталою швидкістю (d вимірів, стан 2d) ----
    def _FQ(self, dt):
        d = self.d
        I = np.eye(d)
        F = np.block([[I, dt * I], [np.zeros((d, d)), I]])
        Q = self.q * np.block([[dt ** 4 / 4 * I, dt ** 3 / 2 * I], [dt ** 3 / 2 * I, dt ** 2 * I]])
        return F, Q

    def _predict(self, tr, t):
        F, Q = self._FQ(max(t - tr['t'], 0.0))
        return F @ tr['x'], F @ tr['P'] @ F.T + Q

    def _innov(self, x, P, m):
        d = self.d
        H = np.hstack([np.eye(d), np.zeros((d, d))])
        y = m['z'] - H @ x
        S = H @ P @ H.T + m['R']
        return H, y, S

    def update(self, t, sources):
        """t — час вікна (с); sources — джерела вікна (як res['sources']: id, f0, confirmed, bearing|fix, coh).
        -> (дрони: [{'id', 'confirmed', 'updated', 'sources', 'f0', 'az','el' | 'x','y','z','vx','vy','vz', ...}],
            {id_джерела: id_дрона})"""
        meas = self._merge(self._measurements(sources))
        pred = [self._predict(tr, t) for tr in self.tracks]
        pairs = []
        if self.tracks and meas:
            C = np.full((len(self.tracks), len(meas)), 1e9)
            for a, (tr, (x, P)) in enumerate(zip(self.tracks, pred)):
                for b, m in enumerate(meas):
                    _, y, S = self._innov(x, P, m)
                    d2 = float(y @ np.linalg.solve(S, y))
                    if d2 <= DRONE_GATE:
                        bonus = DRONE_SRC_BONUS if (m['src'] & tr['src']) else 1.0
                        C[a, b] = d2 * bonus
            ri, ci = linear_sum_assignment(C)
            pairs = [(a, b) for a, b in zip(ri, ci) if C[a, b] < 1e9]
        hit_t, hit_m = {a for a, _ in pairs}, {b for _, b in pairs}
        for a, b in pairs:                                 # оновлення Калмана
            tr, m = self.tracks[a], meas[b]
            x, P = pred[a]
            H, y, S = self._innov(x, P, m)
            K = P @ H.T @ np.linalg.inv(S)
            tr['x'] = x + K @ y
            tr['P'] = (np.eye(len(x)) - K @ H) @ P
            if self.mode == 'bearing':                   # напрямок — одиничний вектор
                tr['x'][:3] /= (np.linalg.norm(tr['x'][:3]) or 1.0)
            tr['t'] = t
            tr['hist'].append(1)
            tr['misses'] = 0
            tr['src'] = (tr['src'] | m['src'])
            tr['src_last'] = set(m['src'])
            tr['f0'] = m['f0']
            tr['n_merged'] = m['n']
            if sum(tr['hist']) >= DRONE_CONFIRM[0]:
                tr['confirmed'] = True
            tr['path'].append(self._path_point(t, tr['x']))
        for a, tr in enumerate(self.tracks):
            if a not in hit_t:
                tr['hist'].append(0)
                tr['misses'] += 1
        for b, m in enumerate(meas):                       # нові дрони
            if b in hit_m:
                continue
            d = self.d
            v0 = DRONE_VEL0_DEG if self.mode == 'bearing' else DRONE_VEL0_M
            P0 = np.zeros((2 * d, 2 * d))
            P0[:d, :d] = m['R']
            P0[d:, d:] = np.eye(d) * v0 ** 2
            self.tracks.append({'id': self.next_id, 'x': np.r_[m['z'], np.zeros(d)], 'P': P0, 't': t,
                                't0': t, 'hist': collections.deque([1], maxlen=DRONE_CONFIRM[1]), 'misses': 0,
                                'confirmed': DRONE_CONFIRM[0] <= 1, 'src': set(m['src']),
                                'src_last': set(m['src']), 'f0': m['f0'], 'n_merged': m['n'],
                                'path': collections.deque([self._path_point(t, np.r_[m['z'], np.zeros(d)])])})
            self.next_id += 1
        self.tracks = [tr for tr in self.tracks
                       if t - tr['t'] <= DRONE_MAX_AGE_S and (tr['confirmed'] or tr['misses'] < 3)]
        self._merge_tracks(t)
        out, src2drone = [], {}
        for tr in self.tracks:
            while tr['path'] and t - tr['path'][0][0] > self.path_s:
                tr['path'].popleft()
            x, P = (tr['x'], tr['P']) if tr['t'] == t else self._predict(tr, t)
            r = {'id': tr['id'], 'confirmed': tr['confirmed'], 'updated': tr['t'] == t,
                 'age_s': round(t - tr['t0'], 2), 'since_update_s': round(t - tr['t'], 2),
                 'sources': sorted(tr['src_last']), 'f0': [round(f, 1) for f in tr['f0']],
                 'n_merged': tr['n_merged'], 'absorbed': sorted(tr.get('merged_ids', ()))}
            if self.mode == 'bearing':
                az, el = _vec_dir(x[:3])
                u, v = x[:3] / (np.linalg.norm(x[:3]) or 1.0), x[3:6]
                hz = u[0] ** 2 + u[1] ** 2
                az_rate = float(np.degrees((u[1] * v[0] - u[0] * v[1]) / hz)) if hz > 1e-6 else 0.0
                ang_rate = float(np.degrees(np.linalg.norm(v - (v @ u) * u)))
                r.update({'az': az, 'el': el, 'az_rate': az_rate, 'ang_rate': ang_rate,
                          'sig_deg': float(np.degrees(np.sqrt(np.trace(P[:3, :3]) / 2)))})
            else:
                r.update({'x': float(x[0]), 'y': float(x[1]), 'z': float(x[2]),
                          'vx': float(x[3]), 'vy': float(x[4]), 'vz': float(x[5]),
                          'speed': float(np.linalg.norm(x[3:6])), 'sig_h': float(np.sqrt(P[0, 0] + P[1, 1]))})
            out.append(r)
            if tr['t'] == t:
                for sid in tr['src_last']:
                    src2drone[sid] = tr['id']
        return out, src2drone

    def _path_point(self, t, x):
        if self.mode == 'bearing':
            return (t, *_vec_dir(x[:3]))
        return (t, float(x[0]), float(x[1]), float(x[2]))

    def paths(self, confirmed_only=True):
        """{id_дрона: [(t, az, el) | (t, x, y, z)]} — згладжені траєкторії для карти."""
        return {tr['id']: list(tr['path']) for tr in self.tracks if tr['confirmed'] or not confirmed_only}


# ===========================================================================
# 5. Мультилатерація
# ===========================================================================
def solve_position(pairs, pos, c, search, z_fixed=None, sigma_us=100.0, jac=False):
    """pairs: [(i, j, tdoa_us, weight)] де tdoa = t_i - t_j.
    jac=True — аналітичний якобіан (∂|p − u|/∂p = одиничний вектор): у ~2–3 рази швидше;
    типово False, щоб старий одноджерельний конвеєр рахував точно як раніше."""
    ids = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    P = np.array([pos[i] for i in ids])
    cen = P.mean(axis=0)
    R = max(10.0, np.max(np.linalg.norm(P[:, :2] - cen[:2], axis=1)))
    ui = np.array([pos[p[0]] for p in pairs])
    uj = np.array([pos[p[1]] for p in pairs])
    meas = np.array([p[2] for p in pairs]) * 1e-6 * c   # різниця відстаней, м
    w = np.array([p[3] for p in pairs])
    sig_m = sigma_us * 1e-6 * c

    def full(q):
        return np.array([q[0], q[1], z_fixed]) if z_fixed is not None else q

    def res(q):
        p = full(q)
        d = np.linalg.norm(p - ui, axis=1) - np.linalg.norm(p - uj, axis=1)
        return (d - meas) * w / sig_m

    def res_jac(q):
        p = full(q)
        ei = (p - ui) / np.maximum(np.linalg.norm(p - ui, axis=1, keepdims=True), 1e-9)
        ej = (p - uj) / np.maximum(np.linalg.norm(p - uj, axis=1, keepdims=True), 1e-9)
        J = (ei - ej) * (w / sig_m)[:, None]
        return J if z_fixed is None else J[:, :2]

    m = search.get('xy_margin_m', 300)
    zl, zh = search.get('z_min_m', 0), search.get('z_max_m', 300)
    if z_fixed is None:
        lb = [cen[0] - m, cen[1] - m, zl]
        ub = [cen[0] + m, cen[1] + m, zh]
        starts = [[cen[0] + dx, cen[1] + dy, z] for dx in (-2 * R, 0, 2 * R)
                  for dy in (-2 * R, 0, 2 * R) for z in (zl + 5, 30, 100) if zl <= z <= zh]
    else:
        lb = [cen[0] - m, cen[1] - m]
        ub = [cen[0] + m, cen[1] + m]
        starts = [[cen[0] + dx, cen[1] + dy] for dx in (-2 * R, 0, 2 * R) for dy in (-2 * R, 0, 2 * R)]
    sols = []
    for s in starts:
        s = np.clip(s, np.array(lb) + 1e-3, np.array(ub) - 1e-3)
        r = least_squares(res, s, bounds=(lb, ub), loss='soft_l1', f_scale=2.0, jac=res_jac if jac else '2-point')
        p = full(r.x)
        d = np.linalg.norm(p - ui, axis=1) - np.linalg.norm(p - uj, axis=1)
        rms_us = float(np.sqrt(np.mean((d - meas) ** 2)) / c * 1e6)
        sols.append((rms_us, p))
    sols.sort(key=lambda t: t[0])
    # різні розв'язки з близькою нев'язкою (з 4 вузлами TDOA може мати 2 розв'язки!)
    best_rms = sols[0][0]
    cands = []
    for rms_us, p in sols:
        if rms_us > max(2.0 * best_rms, best_rms + 15.0):
            continue
        if all(np.linalg.norm(p - q) > 3.0 for _, q in cands):
            cands.append((rms_us, p))
    return [(p, rms_us) for rms_us, p in cands]


def common_emission(pairs, used):
    """Зводить усі пари до одного моменту випромінювання.
    TDOA пари (i, j) виміряно для звуку, що прийшов на вузол i у центрі вікна, тобто
    випроміненого в момент tc - d_i. Для рухомого дрона це різні моменти для різних пар.
    Переводимо до моменту tc - d_ref (ref — перший вузол):  tdoa += rate * (t_i - t_ref)."""
    if not used:
        return []
    ref = used[0]
    t_rel = {ref: 0.0}
    for i, j, tdoa, w, rate in pairs:
        if i == ref:
            t_rel[j] = -tdoa
        elif j == ref:
            t_rel[i] = tdoa
    out = []
    for i, j, tdoa, w, rate in pairs:
        corr = rate * t_rel.get(i, 0.0)
        out.append((i, j, tdoa + corr, w))
    return out


def choose_candidate(cands, pos, used, levels_db, prev, vmax):
    """Вибір серед неоднозначних розв'язків: 1) найближчий до попереднього
    фіксу, якщо він недавній; 2) узгодженість гучності між вузлами (~1/r);
    3) найближчий до центру решітки."""
    if len(cands) == 1:
        return cands[0], 'unique'
    if prev is not None:
        (t_prev, p_prev), t_now = prev
        reach = vmax * abs(t_now - t_prev) + 10.0
        near = [cnd for cnd in cands if np.linalg.norm(cnd[0] - p_prev) <= reach]
        if len(near) == 1:
            return near[0], 'track'
    have = [u for u in used if np.isfinite(levels_db.get(u, np.nan))]
    if len(have) >= 3:
        def mism(p):
            v = np.array([levels_db[u] + 20 * np.log10(max(np.linalg.norm(p - pos[u]), 1.0)) for u in have])
            return float(np.std(v))
        sc = [mism(cnd[0]) for cnd in cands]
        order = np.argsort(sc)
        if sc[order[1]] - sc[order[0]] > 0.3:
            return cands[order[0]], 'level'
    cen = np.mean([pos[u] for u in used], axis=0)
    return min(cands, key=lambda cnd: np.linalg.norm(cnd[0] - cen)), 'nearest'


def dop_at(p, pos_list, c):
    """HDOP/VDOP для TDOA (незалежні похибки TOA, опорний — перший вузол).
    Повертає σ позиції в метрах на 1 м σ відстані (тобто множник до c*σ_t)."""
    U = np.array(pos_list, dtype=float)
    if len(U) < 4:
        return np.nan, np.nan
    e = (p - U) / np.maximum(np.linalg.norm(p - U, axis=1, keepdims=True), 1e-6)
    J = e[1:] - e[0]
    n = len(U) - 1
    C = np.eye(n) + np.ones((n, n))
    try:
        cov = np.linalg.inv(J.T @ np.linalg.inv(C) @ J)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    return float(np.sqrt(cov[0, 0] + cov[1, 1])), float(np.sqrt(cov[2, 2]))


# ===========================================================================
# Головна програма
# ===========================================================================
def truth_tdoa(truth, t_ref, tc, ui, uj, c):
    """Справжній TDOA (мкс) із симуляції: звук, випромінений у момент tau,
    приходить на вузол i у момент tc; TDOA = (|p(tau)-ui| - |p(tau)-uj|) / c."""
    tt = (truth[:, 0] - t_ref) / 1e6

    def p_at(t):
        return np.array([np.interp(t, tt, truth[:, k]) for k in (1, 2, 3)])
    d = 0.0
    for _ in range(4):
        d = np.linalg.norm(p_at(tc - d) - ui) / c
    p = p_at(tc - d)
    return (np.linalg.norm(p - ui) - np.linalg.norm(p - uj)) / c * 1e6


class Track:
    def __init__(self, node, part, wav, csv_path, band):
        self.node, self.part = node, part
        self.fs_nom, x = read_wav_int16(wav)
        self.blk = load_blocks(csv_path)
        self.segs, self.resid = fit_clock(self.blk, self.fs_nom)
        self.k_first = int(self.blk['sample_index'][0]) if len(self.blk['sample_index']) else 0
        self.raw = x
        self.x = bandpass(x, self.fs_nom, *band) if len(x) > 1000 else x

    def segment(self, t_start_us, n):
        """Повертає (дані, час першого семплу, мкс) або None."""
        for s in self.segs:
            k = float(s.sample(t_start_us))
            ki = int(np.floor(k))
            if s.k_lo <= ki and ki + n <= s.k_hi:
                off = ki - self.k_first
                if off < 0 or off + n > len(self.x):
                    return None
                seg = self.x[off:off + n]
                if np.count_nonzero(seg) < 0.9 * n:   # втрачені пакети
                    return None
                return seg, float(s.time(ki)), s.b
        return None


def apply_offsets(tracks, offsets):
    """Віднімає постійну затримку міток часу вузла: t_справжній = t_вузла - offset.

    offset > 0 означає, що вузол повідомляє події пізніше, ніж вони сталися
    (так його рахує calibrate.py: offset[n] = t_n - t_ref при одночасному звуку).
    """
    for n, trs in tracks.items():
        off = offsets.get(n, 0.0)
        if off:
            for tr in trs:
                for sg in tr.segs:
                    sg.t0 = sg.t0 - off


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--site', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site.json'))
    ap.add_argument('--win', type=float, default=0.5, help='довжина вікна, с')
    ap.add_argument('--hop', type=float, default=0.25, help='крок вікон, с')
    ap.add_argument('--det-db', type=float, default=7.0, help='поріг гармонічного показника, дБ')
    ap.add_argument('--harm-tol', type=float, default=None,
                    help='допуск положення гармонік, частка (типово 0.015 = ±1.5%%). Для справжніх '
                         'квадрокоптерів, де 4 мотори крутяться трохи по-різному, ~0.04-0.05')
    ap.add_argument('--f0-min', type=float, default=None,
                    help='мін. основна частота дрона, Гц (типово f0_range_hz із site.json або 400)')
    ap.add_argument('--f0-max', type=float, default=None,
                    help='макс. основна частота дрона, Гц (типово f0_range_hz із site.json або 1200)')
    ap.add_argument('--no-offsets', action='store_true',
                    help='ігнорувати offsets_us із site.json (калібрування затримок вузлів)')
    ap.add_argument('--no-consistency', action='store_true',
                    help='не вимагати підтвердження детекції сусіднім вікном')
    ap.add_argument('--min-det-nodes', type=int, default=2, help='скільки вузлів мають «чути» дрон')
    ap.add_argument('--vmax', type=float, default=12.0,
                    help='макс. швидкість дрона, м/с (компенсація руху; 0 = вимкнути, швидше)')
    ap.add_argument('--min-peak', type=float, default=0.08,
                    help='мін. когерентність GCC-PHAT пари для локалізації (0..1)')
    ap.add_argument('--all', action='store_true', help='рахувати TDOA у всіх вікнах')
    ap.add_argument('--max-rms-us', type=float, default=300.0, help='відкидати розв’язки з гіршою нев’язкою')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--multi', action='store_true',
                    help='шукати кілька джерел (до 4 дронів): harmonic_scores_multi + group_sources + '
                         'SourceTracker + SourceLocator (азимут/координати кожного джерела) -> '
                         'analysis/sources.csv, sources.png (основні детекція/TDOA/координати — як раніше)')
    ap.add_argument('--src-margin-ms', type=float, default=0.5,
                    help='з --multi: запас до фізично можливої затримки пари, мс (похибка калібрування)')
    ap.add_argument('--bearing-baseline', type=float, default=5.0,
                    help='з --multi: база менша (м) -> для джерел рахувати азимут, а не координати')
    args = ap.parse_args()
    if args.harm_tol is not None:
        global HARM_TOL
        HARM_TOL = args.harm_tol

    site = load_json(args.site, {})
    band = tuple(site.get('band_hz', [200, 8000]))
    f0_range = list(site.get('f0_range_hz', [400, 1200]))
    if args.f0_min is not None:
        f0_range[0] = args.f0_min
    if args.f0_max is not None:
        f0_range[1] = args.f0_max
    f0_range = tuple(f0_range)
    c = speed_of_sound(site.get('temperature_c', 15.0))
    pos = site_positions(site)               # без вузлів з "uncalibrated_nodes"
    search = site.get('search', {})
    out = os.path.join(args.session, 'analysis')
    os.makedirs(out, exist_ok=True)
    log_lines = []

    def log(s=''):
        print(s)
        log_lines.append(s)

    # ---- завантаження ----
    tracks = {}
    for node, part, wav, csvp in list_tracks(args.session):
        tr = Track(node, part, wav, csvp, band)
        tracks.setdefault(node, []).append(tr)
    if not tracks:
        sys.exit(f'No nodeN.wav + nodeN_blocks.csv in {args.session}')
    nodes = sorted(tracks)
    offsets = {} if args.no_offsets else {int(k): float(v) for k, v in site.get('offsets_us', {}).items()}
    apply_offsets(tracks, offsets)
    log(f'Session: {args.session}')
    log(f'Nodes: {nodes}   c = {c:.1f} m/s   band = {band} Hz   f0 = {f0_range} Hz   det >= {args.det_db} dB')
    if offsets:
        log('Node latency offsets (site.json offsets_us, subtracted): '
            + ', '.join(f'node{n} {offsets.get(n, 0.0):+.1f} us' for n in nodes))
    log('\n== Clock fit (TSF vs sample counter) ==')
    for n in nodes:
        for tr in tracks[n]:
            for s in tr.segs:
                ppm = (s.fs / tr.fs_nom - 1) * 1e6
                log(f'  node{n} p{tr.part}: {s.n_pts} blocks, {(s.k_hi - s.k_lo) / tr.fs_nom:7.1f} s,'
                    f' fs={s.fs:.3f} Hz ({ppm:+.1f} ppm), jitter(med) {s.jitter_us:.1f} us')
            if not tr.segs:
                log(f'  node{n} p{tr.part}: NO valid TSF timestamps (Wi-Fi was not connected?)')
    missing = [n for n in nodes if n not in pos]
    if missing:
        log(f'  WARNING: nodes {missing} have no position in site.json -> excluded from localization')

    segs_all = [s for n in nodes for tr in tracks[n] for s in tr.segs]
    if not segs_all:
        sys.exit('No usable clock segments.')
    t_ref = min(s.t_lo for s in segs_all)
    t_end = max(s.t_hi for s in segs_all)
    fs = tracks[nodes[0]][0].fs_nom
    N = int(args.win * fs)
    # запас з обох боків вікна під максимально можливу затримку між вузлами
    known = [n for n in nodes if n in pos]
    base = max([np.linalg.norm(pos[i] - pos[j]) for i, j in itertools.combinations(known, 2)] or [100.0])
    if len(known) < len(nodes):
        base = max(base, 100.0)
    max_lag_all = base / c * 1.1 + 2e-3
    P = int(np.ceil(max_lag_all * fs)) + 8

    def get_seg(n, t0):
        """(основне вікно, розширене вікно, час 1-го семплу основного вікна, мкс)"""
        for tr in tracks[n]:
            r = tr.segment(t0 - P * 1e6 / fs, N + 2 * P)
            if r is not None:
                xx, t_first, b = r
                return xx[P:P + N], xx, t_first + P * b
        return None

    truth = None
    tp = os.path.join(args.session, 'truth.csv')
    if os.path.exists(tp):
        truth = np.loadtxt(tp, delimiter=',', skiprows=1)

    # ---- вікна ----
    win_rows, tdoa_rows, pos_rows = [], [], []
    pairs_all = list(itertools.combinations(nodes, 2))
    t0 = t_ref + P * 1e6 / fs
    last_fix = None
    log('\n== Processing windows ==')
    # прохід 1: гармонічний показник у всіх вікнах
    wins = []
    while t0 + args.win * 1e6 + P * 1e6 / fs <= t_end:
        tc = (t0 - t_ref) / 1e6 + args.win / 2
        segs = {n: get_seg(n, t0) for n in nodes}
        segs = {n: v for n, v in segs.items() if v is not None}
        det = {n: harmonic_score(x, fs, band, f0_range) for n, (x, _, _) in segs.items()}
        multi = ({n: harmonic_scores_multi(x, fs, band, f0_range, min_score_db=args.det_db)[0]
                  for n, (x, _, _) in segs.items()} if args.multi else None)
        wins.append((tc, segs, det, multi))
        t0 += args.hop * 1e6

    src_rows, drone_rows = [], []
    src_mode = None
    if args.multi:                      # кілька джерел: між вузлами -> у часі -> місце кожного
        kn = [n for n in nodes if n in pos]
        src_base = max([np.linalg.norm(pos[i] - pos[j]) for i, j in itertools.combinations(kn, 2)] or [0.0])
        src_mode = 'bearing' if src_base < args.bearing_baseline else 'position'
        trk = SourceTracker()
        loc = SourceLocator(pos, c, band, src_mode, search, args.max_rms_us, args.src_margin_ms * 1e-3,
                            site.get('assumed_altitude_m_for_3_nodes', 30.0), max(args.vmax, 12.0))
        dtr = DroneTracker(src_mode, c)                 # крок 5: дрони = злиті джерела + Калман
        for tc, segs, _, multi in wins:
            groups = group_sources(multi, min_nodes=min(args.min_det_nodes, max(1, len(multi))))
            tracked = trk.update(tc, groups)
            res = loc.step(tc, segs, fs, tracked)
            drones, src2drone = dtr.update(tc, [{'id': s['id'], 'f0': s['f0'], 'confirmed': s['confirmed'],
                                                  **res.get(s['id'], {})} for s in tracked])
            for d in drones:
                drone_rows.append({'t': tc, 'drone': d['id'], 'confirmed': int(d['confirmed']),
                                   'updated': int(d['updated']),
                                   **{k: d.get(k, '') for k in ('az', 'el', 'az_rate', 'x', 'y', 'z',
                                                                'vx', 'vy', 'vz', 'speed')},
                                   'sources': ';'.join(map(str, d['sources'])),
                                   'f0': ';'.join(f'{f:.0f}' for f in d['f0']), 'n_merged': d['n_merged']})
            for s in tracked:
                g = s['group']
                r = res.get(s['id'], {})
                b, f = r.get('bearing') or {}, r.get('fix') or {}
                src_rows.append({'t': tc, 'id': s['id'], 'f0': s['f0'], 'f0_window': g['f0'],
                                 'confirmed': int(s['confirmed']), 'n_nodes': g['n_nodes'],
                                 'score': g['score'],
                                 'nodes': ';'.join(f'{n}:{v["f0"]:.0f}' for n, v in sorted(g['nodes'].items())),
                                 'n_bands': r.get('n_bands', ''), 'coh': r.get('coh', ''),
                                 'az': b.get('az', ''), 'el': b.get('el', ''),
                                 'x': f.get('x', ''), 'y': f.get('y', ''), 'z': f.get('z', ''),
                                 'rms_us': (b or f).get('rms', ''), 'hdop': f.get('hdop', ''),
                                 'how': f.get('how', ''),
                                 'tdoa': ';'.join(f'{k}:{v}' for k, v in (r.get('tdoa') or {}).items()),
                                 'drone': src2drone.get(s['id'], '')})
        by_id = collections.defaultdict(list)
        for r in src_rows:
            if r['confirmed']:
                by_id[r['id']].append(r)
        log(f'  sources (--multi, {src_mode}): {len(by_id)} confirmed tracks')
        for i, rs in sorted(by_id.items(), key=lambda kv: -len(kv[1]))[:10]:
            loc_rs = [r for r in rs if r['coh'] != '']
            where = ''
            if src_mode == 'bearing' and loc_rs:
                az = np.radians([r['az'] for r in loc_rs])
                where = (f', located {len(loc_rs)}: az mean {np.degrees(np.arctan2(np.mean(np.sin(az)), np.mean(np.cos(az)))) % 360:.0f}°'
                         f', rms median {np.median([r["rms_us"] for r in loc_rs]):.0f} us')
            elif loc_rs:
                where = (f', located {len(loc_rs)}: last x {loc_rs[-1]["x"]:.1f} y {loc_rs[-1]["y"]:.1f} z {loc_rs[-1]["z"]:.1f} m'
                         f', rms median {np.median([r["rms_us"] for r in loc_rs]):.0f} us')
            log(f'    #{i}: {rs[0]["t"]:.1f}-{rs[-1]["t"]:.1f} s, {len(rs)} windows, '
                f'f0 median {np.median([r["f0"] for r in rs]):.0f} Hz, nodes median {np.median([r["n_nodes"] for r in rs]):.0f}'
                + where)
        d_by = collections.defaultdict(list)
        for r in drone_rows:
            if r['confirmed'] and r['updated']:
                d_by[r['drone']].append(r)
        n_live = collections.Counter(r['t'] for r in drone_rows if r['confirmed'] and r['updated'])
        log(f'  drones (step 5: merged sources + Kalman): {len(d_by)} confirmed; '
            f'simultaneous confirmed drones per window: max {max(n_live.values()) if n_live else 0}, '
            f'windows with >=2: {sum(1 for v in n_live.values() if v >= 2)}')
        for i, rs in sorted(d_by.items(), key=lambda kv: -len(kv[1]))[:10]:
            srcs = sorted({q for r in rs for q in r['sources'].split(';') if q}, key=int)
            if src_mode == 'bearing':
                where = f'az {rs[0]["az"]:.0f}° -> {rs[-1]["az"]:.0f}°'
            else:
                where = f'({rs[0]["x"]:.0f},{rs[0]["y"]:.0f},{rs[0]["z"]:.0f}) -> ({rs[-1]["x"]:.0f},{rs[-1]["y"]:.0f},{rs[-1]["z"]:.0f}) m'
            log(f'    D{i}: {rs[0]["t"]:.1f}-{rs[-1]["t"]:.1f} s, {len(rs)} windows, {where}, '
                f'from {len(srcs)} f0-sources ({",".join("#" + q for q in srcs[:8])}{"…" if len(srcs) > 8 else ""})')

    def raw_hit(d):
        return d is not None and d[0] >= args.det_db and d[3] >= MIN_STRONG_HARM

    def node_hit(w, n):
        d = wins[w][2].get(n)
        if not raw_hit(d):
            return False
        if args.no_consistency:
            return True
        for w2 in (w - 1, w + 1):          # підтвердження сусіднім вікном, f0 у межах 6 %
            if 0 <= w2 < len(wins):
                d2 = wins[w2][2].get(n)
                if raw_hit(d2) and abs(d2[1] - d[1]) <= 0.06 * d[1]:
                    return True
        return False

    # прохід 2: детекція, TDOA, координати
    for w, (tc, segs, det, _) in enumerate(wins):
        hits = {n: node_hit(w, n) for n in det}
        n_det = sum(hits.values())
        detected = n_det >= min(args.min_det_nodes, max(1, len(segs)))
        row = {'t': tc, 'n_nodes': len(segs), 'n_det': n_det, 'detected': int(detected)}
        for n in nodes:
            sc, f0, rms, ns = det.get(n, (np.nan, np.nan, np.nan, 0))
            row[f'score{n}'], row[f'f0_{n}'], row[f'rms{n}'] = sc, f0, rms
            row[f'nharm{n}'] = ns
        win_rows.append(row)

        if (detected or args.all) and len(segs) >= 2:
            pairs = []
            for i, j in pairs_all:
                if i not in segs or j not in segs:
                    continue
                if i in pos and j in pos:
                    max_lag = np.linalg.norm(pos[i] - pos[j]) / c * 1.1 + 2e-3
                else:
                    max_lag = max_lag_all
                (xi, _, ti), (_, xj_ext, tj) = segs[i], segs[j]
                lag, rate, peak, ratio = gcc_phat(xi, xj_ext, fs, max_lag, band,
                                                  rate_max=2 * args.vmax / c)
                if not np.isfinite(lag):
                    continue
                tdoa_us = (ti - tj) + lag * 1e6
                trow = {'t': tc, 'i': i, 'j': j, 'tdoa_us': tdoa_us,
                        'rate_us_per_s': rate * 1e6, 'peak': peak, 'ratio': ratio}
                if truth is not None and i in pos and j in pos:
                    trow['tdoa_true_us'] = truth_tdoa(truth, t_ref, tc, pos[i], pos[j], c)
                tdoa_rows.append(trow)
                if i in pos and j in pos and peak >= args.min_peak:
                    pairs.append((i, j, tdoa_us, float(np.clip(ratio, 1.0, 3.0)), rate))
            used = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
            pairs = common_emission(pairs, used)
            if detected and len(used) >= 3:
                z_fixed = None if len(used) >= 4 else site.get('assumed_altitude_m_for_3_nodes', 30.0)
                cands = solve_position(pairs, pos, c, search, z_fixed=z_fixed)
                levels = {u: det[u][2] for u in used if u in det}
                prev = (last_fix, tc) if last_fix is not None else None
                (p, rms), how = choose_candidate(cands, pos, used, levels, prev, args.vmax)
                hd, vd = dop_at(p, [pos[u] for u in used], c)
                ok = rms <= args.max_rms_us
                prow = {'t': tc, 'x': p[0], 'y': p[1], 'z': p[2], 'rms_us': rms,
                        'n_nodes': len(used), 'mode': '3D' if z_fixed is None else '2D',
                        'hdop': hd, 'vdop': vd, 'ok': int(ok),
                        'n_solutions': len(cands), 'chosen_by': how}
                if ok and how != 'nearest':
                    last_fix = (tc, p)
                if truth is not None:
                    tt = (truth[:, 0] - t_ref) / 1e6
                    tru = np.array([np.interp(tc, tt, truth[:, k]) for k in (1, 2, 3)])
                    d_ref = 0.0
                    for _ in range(4):   # момент випромінювання для звуку, що прийшов на used[0] у tc
                        tru = np.array([np.interp(tc - d_ref, tt, truth[:, k]) for k in (1, 2, 3)])
                        d_ref = np.linalg.norm(tru - pos[used[0]]) / c
                    prow['err_h'] = float(np.linalg.norm(p[:2] - tru[:2]))
                    prow['err_v'] = float(p[2] - tru[2])
                pos_rows.append(prow)

    def write_csv(name, rows):
        if not rows:
            return
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(out, name), 'w') as f:
            f.write(','.join(keys) + '\n')
            for r in rows:
                f.write(','.join(f'{r.get(k, "")}' if not isinstance(r.get(k), float)
                                 else f'{r[k]:.6g}' for k in keys) + '\n')

    write_csv('windows.csv', win_rows)
    write_csv('tdoa.csv', tdoa_rows)
    write_csv('positions.csv', pos_rows)
    write_csv('sources.csv', src_rows)
    write_csv('drones.csv', drone_rows)

    n_det = sum(r['detected'] for r in win_rows)
    log(f'  windows: {len(win_rows)}, with drone detected: {n_det}')
    good = [r for r in pos_rows if r['ok']]
    log(f'  position fixes: {len(pos_rows)} (accepted, rms <= {args.max_rms_us:.0f} us: {len(good)})')
    if good:
        rms = np.array([r['rms_us'] for r in good])
        log(f'  TDOA residual rms: median {np.median(rms):.1f} us')
        hd = np.array([r['hdop'] for r in good])
        if np.any(np.isfinite(hd)):
            log(f'  median HDOP {np.nanmedian(hd):.2f}, VDOP {np.nanmedian([r["vdop"] for r in good]):.2f}'
                f'  (1 us timing error ≈ {c * 1e-6 * 100:.2f} cm × DOP)')
        if tdoa_rows and 'tdoa_true_us' in tdoa_rows[0]:
            te = np.array([r['tdoa_us'] - r['tdoa_true_us'] for r in tdoa_rows if 'tdoa_true_us' in r])
            log(f'  TDOA vs truth: median |err| {np.median(np.abs(te)):.1f} us,'
                f' within 100 us: {np.mean(np.abs(te) < 100) * 100:.0f}% of pair estimates')
        if 'err_h' in good[0]:
            eh = np.array([r['err_h'] for r in good])
            ev = np.array([r['err_v'] for r in good])
            log(f'  vs truth: horizontal error median {np.median(eh):.2f} m, p90 {np.percentile(eh, 90):.2f} m;'
                f' vertical median |err| {np.median(np.abs(ev)):.2f} m')
    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines) + '\n')

    if not args.no_plots:
        make_plots(out, tracks, nodes, pos, win_rows, tdoa_rows, pos_rows, truth, t_ref, fs, band, c, args)
        if src_rows:
            plot_sources(out, src_rows, src_mode, pos)
        if drone_rows:
            plot_drones(out, drone_rows, src_rows, src_mode, pos)
    log(f'\nResults in {out}')


# ===========================================================================
# Графіки
# ===========================================================================
def plot_sources(out, src_rows, mode, pos):
    """sources.png: f0 кожного підтвердженого джерела в часі + азимут у часі (мала решітка)
    або трек x-y (поле). Колір = id джерела."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in src_rows if r['confirmed']]
    ids = sorted({r['id'] for r in rows})
    cmap = plt.get_cmap('tab10')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for k, sid in enumerate(ids):
        rs = [r for r in rows if r['id'] == sid]
        col = cmap(k % 10)
        a1.plot([r['t'] for r in rs], [r['f0'] for r in rs], '.', ms=3, color=col, label=f'#{sid}')
        loc_rs = [r for r in rs if r['coh'] != '']
        if mode == 'bearing':
            a2.plot([r['t'] for r in loc_rs], [r['az'] for r in loc_rs], '.', ms=4, color=col)
        else:
            a2.plot([r['x'] for r in loc_rs], [r['y'] for r in loc_rs], '.-', ms=3, lw=0.6, color=col)
    a1.set_xlabel('t, с'); a1.set_ylabel('f0, Гц'); a1.set_title('f0 джерел (колір = id)')
    if len(ids) <= 12:
        a1.legend(fontsize=7, ncol=2)
    if mode == 'bearing':
        a2.set_xlabel('t, с'); a2.set_ylabel('азимут, °'); a2.set_ylim(0, 360); a2.set_title('азимут кожного джерела')
    else:
        P = np.array(list(pos.values()))
        a2.plot(P[:, 0], P[:, 1], 'k^', ms=7)
        a2.set_xlabel('x (схід), м'); a2.set_ylabel('y (північ), м'); a2.set_aspect('equal', 'datalim')
        a2.set_title('трек кожного джерела')
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'sources.png'), dpi=110)
    plt.close(fig)


def plot_drones(out, drone_rows, src_rows, mode, pos):
    """drones.png: згладжені (Калман) треки підтверджених дронів поверх сирих вимірів усіх джерел.
    Ліворуч — азимут/x у часі, праворуч — карта (поле) або азимут-кут місця (мала решітка)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('tab10')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    raw = [r for r in src_rows if r['confirmed'] and r['coh'] != '']
    key = 'az' if mode == 'bearing' else 'x'
    a1.plot([r['t'] for r in raw], [r[key] for r in raw], '.', ms=2.5, color='0.65', label='сирі виміри джерел')
    if mode != 'bearing':
        a2.plot([r['x'] for r in raw], [r['y'] for r in raw], '.', ms=2.5, color='0.75')
    ids = sorted({r['drone'] for r in drone_rows if r['confirmed']})
    for k, did in enumerate(ids):
        rs = [r for r in drone_rows if r['drone'] == did and r['confirmed'] and r['updated']]
        col = cmap(k % 10)
        a1.plot([r['t'] for r in rs], [r[key] for r in rs], '.', ms=4, color=col, label=f'D{did}')
        if mode == 'bearing':
            a2.plot([r['az'] for r in rs], [r['el'] for r in rs], '.', ms=4, color=col)
        else:
            a2.plot([r['x'] for r in rs], [r['y'] for r in rs], '-', lw=1.8, color=col)
            a2.plot(rs[-1]['x'], rs[-1]['y'], 'o', ms=7, color=col)
    a1.set_xlabel('t, с'); a1.set_ylabel('азимут, °' if mode == 'bearing' else 'x, м')
    a1.set_title('дрони (Калман, колір = D) поверх сирих вимірів (сірі)')
    if mode == 'bearing':
        a1.set_ylim(0, 360)
        a2.set_xlabel('азимут, °'); a2.set_ylabel('кут місця, °'); a2.set_xlim(0, 360); a2.set_title('напрямки дронів')
    else:
        P = np.array(list(pos.values()))
        a2.plot(P[:, 0], P[:, 1], 'k^', ms=7)
        a2.set_xlabel('x (схід), м'); a2.set_ylabel('y (північ), м'); a2.set_aspect('equal', 'datalim')
        a2.set_title('треки дронів')
    if len(ids) <= 12:
        a1.legend(fontsize=7, ncol=2, markerscale=2)
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'drones.png'), dpi=110)
    plt.close(fig)


def make_plots(out, tracks, nodes, pos, win_rows, tdoa_rows, pos_rows, truth, t_ref, fs, band, c, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tw = np.array([r['t'] for r in win_rows])
    detm = np.array([r['detected'] for r in win_rows], dtype=bool)

    # спектрограми
    fig, axs = plt.subplots(len(nodes), 1, figsize=(12, 2.4 * len(nodes)), sharex=True, squeeze=False)
    for ax, n in zip(axs[:, 0], nodes):
        for tr in tracks[n]:
            if not tr.segs:
                continue
            f, t, S = signal.spectrogram(tr.raw, fs=fs, nperseg=2048, noverlap=1024)
            t_abs = (tr.segs[0].time(tr.k_first + t * fs) - t_ref) / 1e6
            ax.pcolormesh(t_abs, f, 10 * np.log10(S + 1e-14), shading='auto', cmap='magma')
        ax.set_ylim(0, band[1])
        ax.set_ylabel(f'node{n}\nHz')
        for t in tw[detm]:
            ax.axvspan(t - args.hop / 2, t + args.hop / 2, color='cyan', alpha=0.08, lw=0)
    axs[-1, 0].set_xlabel('time, s (common TSF timeline)')
    fig.suptitle('Spectrograms (cyan = drone detected)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'spectrograms.png'), dpi=110)
    plt.close(fig)

    # детекція
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for n in nodes:
        a1.plot(tw, [r[f'score{n}'] for r in win_rows], label=f'node{n}')
        a2.plot(tw, [r[f'f0_{n}'] for r in win_rows], '.', ms=3, label=f'node{n}')
    a1.axhline(args.det_db, color='k', ls='--', lw=0.8)
    a1.set_ylabel('harmonic score, dB')
    a1.legend(loc='upper right')
    a2.set_ylabel('f0 estimate, Hz')
    a2.set_xlabel('time, s')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'detection.png'), dpi=110)
    plt.close(fig)

    # TDOA
    if tdoa_rows:
        pairs = sorted({(r['i'], r['j']) for r in tdoa_rows})
        fig, ax = plt.subplots(figsize=(12, 5))
        for k, (i, j) in enumerate(pairs):
            rr = [r for r in tdoa_rows if r['i'] == i and r['j'] == j]
            col = f'C{k % 10}'
            ax.plot([r['t'] for r in rr], [r['tdoa_us'] / 1000 for r in rr], '.', ms=4, color=col,
                    label=f'{i}-{j}')
            if truth is not None and i in pos and j in pos:
                tt = (truth[:, 0] - t_ref) / 1e6
                P = truth[:, 1:4]
                pred = (np.linalg.norm(P - pos[i], axis=1) - np.linalg.norm(P - pos[j], axis=1)) / c * 1e3
                ax.plot(tt, pred, '-', color=col, lw=0.8, alpha=0.7)
        ax.set_ylabel('TDOA t_i - t_j, ms')
        ax.set_xlabel('time, s')
        ax.legend(ncol=6, fontsize=8)
        ax.set_title('Pairwise TDOA (GCC-PHAT); lines = truth if available')
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'tdoa.png'), dpi=110)
        plt.close(fig)

    # траєкторія
    if pos_rows:
        good = [r for r in pos_rows if r['ok']]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1, 1.3]})
        for n, p in pos.items():
            if n in nodes:
                a1.plot(p[0], p[1], 'k^', ms=10)
                a1.annotate(f'{n}', p[:2], xytext=(5, 5), textcoords='offset points')
        if truth is not None:
            a1.plot(truth[:, 1], truth[:, 2], 'g-', lw=1, alpha=0.6, label='truth')
            a2.plot((truth[:, 0] - t_ref) / 1e6, truth[:, 3], 'g-', lw=1, alpha=0.6, label='truth z')
        if good:
            sc = a1.scatter([r['x'] for r in good], [r['y'] for r in good], c=[r['t'] for r in good],
                            s=12, cmap='viridis', label='estimate')
            plt.colorbar(sc, ax=a1, label='time, s')
            a2.plot([r['t'] for r in good], [r['z'] for r in good], 'b.', ms=4, label='z estimate')
        a1.set_aspect('equal')
        a1.set_xlabel('x (east), m')
        a1.set_ylabel('y (north), m')
        a1.legend()
        a1.grid(alpha=0.3)
        a2.set_xlabel('time, s')
        a2.set_ylabel('altitude, m')
        a2.legend()
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'track.png'), dpi=110)
        plt.close(fig)

    # годинник
    fig, ax = plt.subplots(figsize=(12, 4))
    for n in nodes:
        for tr in tracks[n]:
            for (k, r) in tr.resid:
                ax.plot((k - k[0]) / fs, r, '.', ms=1.5, label=f'node{n} p{tr.part}')
    ax.set_ylabel('TSF residual vs linear fit, us')
    ax.set_xlabel('time since segment start, s')
    ax.set_ylim(-50, 500)
    ax.legend(markerscale=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'clock_fit.png'), dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    main()
