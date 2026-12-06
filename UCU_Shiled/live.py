#!/usr/bin/env python3
"""UCU Shield — аналіз у реальному часі з картою в браузері.

Приймає UDP-потоки вузлів (як receiver.py, і так само пише сесію на диск, щоб потім
працював analyze.py) або відтворює записану сесію (--replay) з реальною швидкістю.
Кожні --hop секунд бере останні --win секунд звуку всіх вузлів, шукає дрон тим самим
детектором, що й analyze.py, рахує TDOA (GCC-PHAT) і:
  * маленька решітка (база < --bearing-baseline, напр. стенд 0.7 м) -> АЗИМУТ (+ кут місця),
    бо дальність з такої бази не визначається;
  * польова розстановка -> КООРДИНАТИ x, y, z з треком, HDOP.

Карта: http://localhost:8080 (і з телефона в тій самій мережі: http://<IP_ПК>:8080).
Лише стандартна бібліотека + numpy/scipy (ті самі, що для analyze.py).

  python live.py --site site.json                                   # живі вузли, запис у ~/recordings
  python live.py --site site_bench.json --replay <сесія> --speed 1  # демо з запису
  python live.py --site site_bench.json --f0-min 900 --f0-max 1150 --det-db 4 --no-consistency --harm-tol 0.05
  python live.py --site site_bench.json --replay <сесія> --multi    # кілька джерел (до 4 дронів) на сторінці

--multi: у кожному вікні harmonic_scores_multi на кожному вузлі -> group_sources (між вузлами) ->
SourceTracker (у часі, сталий id). Список джерел з id і f0 — на сторінці й у live_sources.csv.
Детекція, TDOA і координати поки рахуються як раніше (одне джерело).
"""
import argparse
import collections
import itertools
import json
import os
import signal as pysignal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A                                                          # noqa: E402
from tdoa_common import (HDR, PKT_MAGIC_DATA, PKT_MAGIC_STATUS, FLAG_TSF_VALID,  # noqa: E402
                         FLAG_ISR_TS, FLAG_DISCONT, list_tracks, load_blocks, load_json,
                         read_wav_int16, site_positions)

HERE = os.path.dirname(os.path.abspath(__file__))
FILTER_PAD_S = 0.05      # запас для смугового фільтра з обох боків вікна
RING_S = 6.0             # скільки секунд звуку тримати на вузол
CLOCK_HIST_S = 20.0      # по скількох секундах міток TSF будувати модель годинника
CLOCK_REFIT_S = 1.0      # як часто перебудовувати модель
ACTIVE_S = 2.0           # вузол без пакетів довше — неактивний
LOG_HEADER = ('t,detected,n_det,f0,level_db,az,el,x,y,z,rms_us,truth_x,truth_y,truth_z,'
              'wall,proc_ms,latency_ms,n_nodes,node_age_ms\n')
SRC_LOG_HEADER = 't,id,f0,f0_window,confirmed,new,n_nodes,score,nodes,coh,n_bands,az,el,x,y,z,rms_us,tdoa,drone\n'
DRONE_LOG_HEADER = 't,drone,confirmed,updated,az,el,az_rate,x,y,z,vx,vy,vz,speed,sources,f0,n_merged\n'
SRC_HIST_S = 60.0        # скільки секунд історії джерел віддавати сторінці


# ===========================================================================
# Буфер вузла: кільце семплів + онлайн-модель годинника TSF(sample_index)
# ===========================================================================
class NodeBuf:
    def __init__(self, nid, fs):
        self.nid, self.fs = nid, fs
        self.R = int(RING_S * fs)
        self.buf = np.zeros(self.R, dtype=np.float32)
        self.k_lo = self.k_hi = None
        self.pts = collections.deque(maxlen=int(CLOCK_HIST_S * fs / 240) + 16)
        self.model = None            # (k0, t0, a, b) з урахуванням offset
        self.jitter_us = np.nan
        self.lock = threading.Lock()
        self.pkts = self.lost = self.resets = 0
        self.rssi = 0
        self.last_seen = -1e9
        self.recent = collections.deque()   # моменти прийому (для pkt/s)
        self.status = {}

    # ---- годинник ----
    def _time(self, k):
        k0, t0, a, b = self.model
        return t0 + a + b * (k - k0)

    def _sample(self, t):
        k0, t0, a, b = self.model
        return k0 + (t - t0 - a) / b

    def _reset(self):
        self.buf[:] = 0
        self.k_lo = self.k_hi = None
        self.pts.clear()
        self.model = None
        self.resets += 1

    def push(self, sidx, n, t_us, flags, rssi, samples, now):
        with self.lock:
            if self.k_hi is not None:
                if sidx < self.k_hi:
                    if sidx + n <= self.k_hi and self.k_hi - sidx < 2 * self.fs:
                        return                       # дубль / запізнілий
                    self._reset()                    # індекс пішов назад: перезавантаження вузла
                elif sidx - self.k_hi >= self.R:
                    self._reset()                    # дуже довгий розрив
            if self.k_hi is None:
                self.k_lo = sidx
            elif sidx > self.k_hi:                   # втрачені пакети -> нулі
                gap = sidx - self.k_hi
                idx = np.arange(self.k_hi, sidx) % self.R
                self.buf[idx] = 0
                self.lost += gap // max(n, 1)
            i0 = sidx % self.R
            if i0 + n <= self.R:
                self.buf[i0:i0 + n] = samples
            else:
                m = self.R - i0
                self.buf[i0:] = samples[:m]
                self.buf[:n - m] = samples[m:]
            self.k_hi = sidx + n
            self.k_lo = max(self.k_lo, self.k_hi - self.R)
            if flags & FLAG_TSF_VALID:
                if flags & FLAG_DISCONT:
                    self.pts.clear()
                    self.model = None
                elif self.model is not None and abs(t_us - self._time(self.k_hi)) > 20000:
                    self.pts.clear()                 # стрибок TSF (перепідключення)
                    self.model = None
                self.pts.append((self.k_hi, t_us))
            self.pkts += 1
            self.rssi = rssi
            self.last_seen = now
            self.recent.append(now)
            while self.recent and now - self.recent[0] > 2.0:
                self.recent.popleft()

    def refit(self, offset_us):
        with self.lock:
            if len(self.pts) < 30:
                return
            arr = np.array(self.pts, dtype=np.int64)
        k0, t0, a, b, r = A._envelope_fit(arr[:, 0], arr[:, 1], self.fs)
        with self.lock:
            if len(self.pts) < 30:                   # скинули, поки рахували
                return
            self.model = (int(k0), int(t0) - offset_us, float(a), float(b))
            self.jitter_us = float(np.percentile(r, 50) - np.min(r))

    def t_available(self):
        with self.lock:
            if self.model is None or self.k_hi is None:
                return None
            return float(self._time(self.k_hi))

    def segment(self, t_start_us, n):
        """n семплів, перший з яких ~ t_start_us. -> (x, t першого семплу, мкс/семпл) або None."""
        with self.lock:
            if self.model is None or self.k_hi is None:
                return None
            ki = int(np.floor(self._sample(t_start_us)))
            if ki < self.k_lo or ki + n > self.k_hi:
                return None
            idx = np.arange(ki, ki + n) % self.R
            return self.buf[idx].copy(), float(self._time(ki)), self.model[3]

    def pkt_rate(self, now):
        with self.lock:
            while self.recent and now - self.recent[0] > 2.0:
                self.recent.popleft()
            return len(self.recent) / 2.0


# ===========================================================================
# Швидкий GCC-PHAT (без компенсації Доплера): одне FFT на пару + точне уточнення піку
# ===========================================================================
def gcc_fast(x, y_ext, fs, max_lag_s, band, fine=16, near=None):
    """Те саме, що analyze.gcc_phat(..., rate_max=0), але в рази дешевше:
    замість irfft з 8-кратною інтерполяцією на всю довжину — грубий пік по irfft і
    уточнення прямим обчисленням кореляції в ±1 семпл (крок 1/fine) навколо нього.
    x(n) ≈ y(n - lag). Повертає (lag_s, 0.0, peak 0..1, ratio)."""
    N = len(x)
    pad = (len(y_ext) - N) // 2
    m = min(int(np.ceil(max_lag_s * fs)), pad)
    nfft = 1 << (N + len(y_ext)).bit_length()
    X = np.fft.rfft(x * np.hanning(N), nfft)
    Z = np.fft.rfft(y_ext, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    G = np.conj(X) * Z
    G /= np.abs(G) + 1e-12
    bm = A.band_mask(f, band)                                # одна смуга або гребінка [(lo, hi), ...]
    G[~bm] = 0
    nb = max(1, int(np.count_nonzero(bm)))
    cross = np.fft.irfft(G, nfft) * (nfft / (2 * nb))       # cross[d] = sum x[n] z[n+d]
    L = np.arange(-m, m + 1)                                  # x[n] ≈ z[pad + n - L]
    cc = cross[(pad - L) % nfft]
    if near is not None:                                      # шукати пік лише біля (центр, ±півширина), семпли
        sel = np.nonzero(np.abs(L - near[0]) <= near[1])[0]
        i = int(sel[np.argmax(cc[sel])]) if len(sel) else int(np.argmax(cc))
    else:
        i = int(np.argmax(cc))
    pk0 = float(cc[i])
    excl = max(1, int(1e-3 * fs))
    c2 = cc.copy()
    c2[max(0, i - excl):i + excl + 1] = -np.inf
    second = float(np.max(c2)) if np.isfinite(np.max(c2)) else 0.0
    ratio = pk0 / second if second > 0 else 99.0
    # уточнення: cc(L) для дробових L навколо L[i]
    Lf = L[i] + np.arange(-fine, fine + 1) / fine
    k = np.nonzero(G)[0]
    Gk = G[k]
    w = 2 * np.pi * k / nfft
    cur = Gk * np.exp(1j * w * (pad - Lf[0]))          # d = pad - L, крок по L = +1/fine -> d зменшується
    step = np.exp(-1j * w / fine)
    ccf = np.empty(len(Lf))
    for q in range(len(Lf)):
        ccf[q] = cur.sum().real / nb
        cur *= step
    j = int(np.argmax(ccf))
    delta = 0.0
    if 0 < j < len(ccf) - 1:
        den = ccf[j - 1] - 2 * ccf[j] + ccf[j + 1]
        if den != 0:
            delta = 0.5 * (ccf[j - 1] - ccf[j + 1]) / den
    lag = Lf[j] + delta / fine
    return lag / fs, 0.0, float(ccf[j]), float(ratio)


def gcc_moving(x, y_ext, fs, max_lag_s, band, rate_max, frame=4096):
    """TDOA для рухомого дрона (велика база):
    1) GCC-PHAT по кадрах + пошук прямої lag(t) (analyze.tdoa_doppler) — грубо, стійко до руху;
    2) y «розтягується» на знайдений rate (компенсація Доплера) і рахується ОДНА когерентна
       GCC-PHAT на всьому вікні поблизу грубої оцінки (gcc_fast) — точність і чесний пік.
    analyze.gcc_phat робить те саме з 5 варіантами rate і 8-кратною інтерполяцією (~10× довше)."""
    m = int(np.ceil(max_lag_s * fs))
    C, lags, centers = A.gcc_frames(x, y_ext, fs, m, band, frame=frame, interp=2)
    if C is None:
        return np.nan, 0.0, 0.0, 0.0
    n_c = len(x) / 2
    lag0, r0, pk0, ratio = A.tdoa_doppler(C, lags, centers, n_c, rate_max)
    if not np.isfinite(lag0) or np.count_nonzero(x) < 0.97 * len(x):
        return lag0 / fs, r0, pk0, ratio
    pad = (len(y_ext) - len(x)) // 2
    best = None
    for r in (r0, 0.0):               # якщо rate з кадрів хибний — когерентний пік слабкий, пробуємо без руху
        yw = A._warp(y_ext, pad, n_c, r)
        L0, _, pk, _ = gcc_fast(x, yw, fs, max_lag_s, band, near=(lag0, 32))
        if best is None or pk > best[2]:
            best = (L0 * fs * (1.0 - r), r, pk)     # lag(n_c) = L0(1-r), див. analyze.gcc_phat
        if pk >= 0.15 or r0 == 0.0:
            break
    lag, r, pk = best
    return lag / fs, r, pk, ratio


def gcc_tracked(x, y_ext, fs, max_lag_s, band, lag_pred, rate_pred, halfw):
    """Супровід пари: lag і rate передбачені з попередніх вікон, тож без пошуку по кадрах —
    лише «розтягування» y і когерентна GCC-PHAT у вікні ±halfw семплів навколо прогнозу."""
    pad = (len(y_ext) - len(x)) // 2
    yw = A._warp(y_ext, pad, len(x) / 2, rate_pred)
    L0, _, pk, ratio = gcc_fast(x, yw, fs, max_lag_s, band, near=(lag_pred / (1.0 - rate_pred), halfw))
    return L0 * (1.0 - rate_pred), rate_pred, pk, ratio


# ===========================================================================
# Розв'язувачі (перенесено в analyze.py, щоб --multi працював і офлайн; тут — ті самі імена)
# ===========================================================================
solve_from = A.solve_from
solve_bearing = A.solve_bearing
pick_source_solution = A.pick_source_solution


# ===========================================================================
# Конвеєр обробки
# ===========================================================================
class Pipeline:
    def __init__(self, args, site, clock):
        self.args, self.site, self.clock = args, site, clock
        self.band = tuple(site.get('band_hz', [200, 8000]))
        f0 = list(site.get('f0_range_hz', [400, 1200]))
        if args.f0_min is not None:
            f0[0] = args.f0_min
        if args.f0_max is not None:
            f0[1] = args.f0_max
        self.f0_range = tuple(f0)
        self.c = A.speed_of_sound(site.get('temperature_c', 15.0))
        self.pos = site_positions(site)          # без вузлів з "uncalibrated_nodes"
        self.offsets = {} if args.no_offsets else {int(k): float(v) for k, v in site.get('offsets_us', {}).items()}
        self.search = site.get('search', {})
        P = np.array(list(self.pos.values())) if self.pos else np.zeros((1, 3))
        self.center = P.mean(axis=0)
        self.baseline = max([np.linalg.norm(a - b) for a, b in itertools.combinations(P, 2)] or [0.0])
        if args.mode == 'auto':
            self.mode = 'bearing' if self.baseline < args.bearing_baseline else 'position'
        else:
            self.mode = args.mode
        vmax = args.vmax if args.vmax is not None else (0.0 if self.mode == 'bearing' else 12.0)
        self.vmax = vmax
        self.nodes = {}
        self.nodes_lock = threading.Lock()
        self.prev_hit = {}
        self.pair_trk = {}                       # (i, j) -> deque[(tc, tdoa_us, rate s/s)]
        self.n_tracked = 0
        self.last_fix = None
        self.t_first = None
        self.next_end = None
        self.last_refit = -1e9
        self.proc_ms = collections.deque(maxlen=200)
        self.lat_ms = collections.deque(maxlen=200)
        self.off_b = collections.deque()          # [(секунда, min(now - tsf))] — зв'язок TSF -> годинник ПК
        self.off_lock = threading.Lock()
        self._cur = {}
        self.seq = 0                              # номер обробленого вікна (для SSE)
        self.updated = threading.Condition()
        self.skipped = 0
        self.windows = 0
        self.state_lock = threading.Lock()
        self.det_hist = collections.deque()      # (t, det, f0, level)
        self.bearing_hist = collections.deque()  # (t, az, el, rms)
        self.track = collections.deque()         # (t, x, y, z, hdop, rms)
        self.last = {}
        self.truth = None
        self.log_f = None
        self.src_log_f = None
        self.src_trk = A.SourceTracker() if args.multi else None
        self.src_hist = collections.deque()      # (t, id, f0, confirmed)
        # крок 4: стан локалізації окремо для кожного джерела (прогноз TDOA, попередня точка, історія)
        self.src_loc = (A.SourceLocator(self.pos, self.c, self.band, self.mode, self.search, args.max_rms_us,
                                        args.src_margin_ms * 1e-3,
                                        site.get('assumed_altitude_m_for_3_nodes', 30.0), max(self.vmax, 12.0))
                        if args.multi and not args.no_src_tdoa else None)
        self.src_track = {}                      # знімок src_loc.hist для сторінки (під state_lock)
        # крок 5: дрони = злиття джерел за місцем + фільтр Калмана для кожного
        self.drone_trk = A.DroneTracker(self.mode, self.c) if self.src_loc is not None else None
        self._drones_now = []
        self.drone_track = {}                    # знімок траєкторій дронів для сторінки
        self.drone_log_f = None
        self._sos = None

    # ---- приймання ----
    def node(self, nid, fs):
        with self.nodes_lock:
            nb = self.nodes.get(nid)
            if nb is None:
                nb = self.nodes[nid] = NodeBuf(nid, fs)
            return nb

    def push(self, nid, fs, sidx, n, t_us, flags, rssi, samples_i16):
        x = samples_i16.astype(np.float32) / 32768.0
        now = self.clock()
        self.node(nid, fs).push(sidx, n, t_us, flags, rssi, x, now)
        if flags & FLAG_TSF_VALID:
            off, b = now - t_us * 1e-6, int(now)
            with self.off_lock:
                if self.off_b and self.off_b[-1][0] == b:
                    self.off_b[-1][1] = min(self.off_b[-1][1], off)
                else:
                    self.off_b.append([b, off])
                    while len(self.off_b) > 10:
                        self.off_b.popleft()

    def wall_off(self):
        """Годинник ПК мінус TSF (с) за найшвидшими пакетами останніх 10 с (нижня огинаюча)."""
        with self.off_lock:
            return min(v for _, v in self.off_b) if self.off_b else None

    def to_wall(self, t_us):
        wo = self.wall_off()
        return None if wo is None else t_us * 1e-6 + wo

    def set_status(self, nid, st):
        with self.nodes_lock:
            nb = self.nodes.get(nid)
        if nb is not None:
            nb.status = st

    # ---- обробка ----
    def _active(self):
        now = self.clock()
        with self.nodes_lock:
            return {n: nb for n, nb in self.nodes.items() if now - nb.last_seen < ACTIVE_S}

    def step(self):
        """Обробляє одне вікно, якщо дані готові. Повертає True, якщо щось обробили."""
        a = self.args
        now = self.clock()
        if now - self.last_refit >= CLOCK_REFIT_S:
            self.last_refit = now
            for n, nb in list(self.nodes.items()):
                nb.refit(self.offsets.get(n, 0.0))
        act = {n: nb for n, nb in self._active().items() if n in self.pos}   # вузол без координат не чекаємо
        avail = {n: nb.t_available() for n, nb in act.items()}
        avail = {n: t for n, t in avail.items() if t is not None}
        if not avail:
            return False
        fs = next(iter(act.values())).fs
        base = max(self.baseline, 1.0) if len(self.pos) >= 2 else 100.0
        Pn = int(np.ceil((base / self.c * 1.1 + 2e-3) * fs)) + 8
        Fn = int(FILTER_PAD_S * fs)
        N = int(a.win * fs)
        b_us = 1e6 / fs
        pad_us = (Pn + Fn) * b_us
        t_max, t_min = max(avail.values()), min(avail.values())
        if self.t_first is None:
            self.t_first = t_max
        if self.next_end is None:
            self.next_end = t_max - pad_us
        # вікно рахуємо, коли (а) його покривають УСІ вузли, або (б) найсвіжіший вузол уже на --late-ms
        # далі — тоді запізнілий вузол (поганий Wi-Fi) просто не бере участі в цьому вікні
        need = self.next_end + pad_us
        if not (t_min >= need or t_max >= need + a.late_ms * 1e3):
            return False
        lag_s = (t_max - need) / 1e6
        if lag_s > a.max_lag_behind + a.late_ms * 1e-3:   # обробка не встигає — перескакуємо до свіжих даних
            n_skip = int((t_max - a.late_ms * 1e3 - need) / (a.hop * 1e6))
            self.skipped += max(n_skip, 0)
            self.next_end += max(n_skip, 0) * a.hop * 1e6
        t_end = self.next_end
        self.next_end += a.hop * 1e6
        t0 = time.perf_counter()
        wo = self.wall_off()
        self._cur = {'t_end': t_end, 't0': t0,
                     'ages': {n: (now - (t * 1e-6 + wo)) * 1e3 for n, t in avail.items()} if wo is not None else {}}
        self._process(t_end - a.win * 1e6, N, Pn, Fn, fs, list(avail))
        self.windows += 1
        return True

    def _seg(self, n, ts, N, Pn, Fn, fs):
        nb = self.nodes[n]
        r = nb.segment(ts - (Pn + Fn) * 1e6 / fs, N + 2 * (Pn + Fn))
        if r is None:
            return None
        x, t_first, b = r
        if np.count_nonzero(x) < 0.9 * len(x):
            return None
        if self._sos is None or self._sos[0] != fs:
            self._sos = (fs, signal.butter(4, list(self.band), btype='bandpass', fs=fs, output='sos'))
        y = signal.sosfiltfilt(self._sos[1], x).astype(np.float32)
        ext = y[Fn:len(y) - Fn]
        return ext[Pn:Pn + N], ext, t_first + (Fn + Pn) * b

    @staticmethod
    def _predict(h, tc):
        """Прогноз TDOA пари (мкс) і його швидкості (с/с) на момент tc з історії супроводу
        [(t, tdoa_us, rate)]: поліном 1–2 степеня по останніх точках (до 1.2 с)."""
        if not h or not 0 < tc - h[-1][0] <= 1.0:
            return None
        dt = tc - h[-1][0]
        pts = [q for q in h if tc - q[0] <= 1.5]
        if len(pts) == 1:
            t0, d0, r0 = pts[0]
            return d0 + r0 * dt * 1e6, r0, dt
        t = np.array([q[0] for q in pts]) - tc
        d = np.array([q[1] for q in pts])
        cf = np.polyfit(t, d, min(2, len(pts) - 1))
        return float(np.polyval(cf, 0.0)), float(np.polyval(np.polyder(cf), 0.0)) * 1e-6, dt

    def _process(self, ts, N, Pn, Fn, fs, nodes):
        a = self.args
        segs = {}
        for n in nodes:
            s = self._seg(n, ts, N, Pn, Fn, fs)
            if s is not None:
                segs[n] = s
        tc = (ts + a.win * 0.5e6 - self.t_first) / 1e6        # секунди від початку
        det = {n: A.harmonic_score(x, fs, self.band, self.f0_range) for n, (x, _, _) in segs.items()}
        hits = {}
        for n, d in det.items():
            raw = d[0] >= a.det_db and d[3] >= A.MIN_STRONG_HARM
            ok = raw
            if raw and not a.no_consistency:
                pv = self.prev_hit.get(n)
                ok = pv is not None and abs(pv - d[1]) <= 0.06 * d[1]
            hits[n] = ok
            self.prev_hit[n] = d[1] if raw else None
        n_det = sum(hits.values())
        detected = len(segs) > 0 and n_det >= min(a.min_det_nodes, max(1, len(segs)))
        f0s = [det[n][1] for n in det if hits[n]] or [det[n][1] for n in det]
        f0 = float(np.median(f0s)) if f0s else None
        level = float(np.mean([det[n][2] for n in det])) if det else None
        score = float(max([det[n][0] for n in det] or [0.0]))
        res = {'t': tc, 'detected': bool(detected), 'n_det': int(n_det), 'n_nodes': len(segs),
               'f0': f0, 'level_db': level, 'score': score, 'bearing': None, 'fix': None,
               'tdoa': {}}
        if self.src_trk is not None:
            res['sources'] = self._sources(tc, segs, fs)
            if self.drone_trk is not None:
                res['drones'] = self._drones_now
        if detected and len(segs) >= 2:
            pairs = []
            todo = [(i, j) for i, j in itertools.combinations(sorted(segs), 2) if i in self.pos and j in self.pos]
            good_nodes, n_good = set(), 0
            # прохід 1 — пари на супроводі (дешево); прохід 2 — повний пошук для решти,
            # але лише якщо супровід не дав достатньо пар (>= 4 пари, усі вузли)
            for pass_no in (1, 2):
                rest = []
                if pass_no == 2 and self.vmax > 0 and n_good >= 4 and good_nodes >= set(segs):
                    break
                for i, j in todo:
                    max_lag = np.linalg.norm(self.pos[i] - self.pos[j]) / self.c * 1.1 + 2e-3
                    (xi, _, ti), (_, xj_ext, tj) = segs[i], segs[j]
                    if self.vmax > 0:
                        g = None
                        trk = self.pair_trk.get((i, j))
                        if pass_no == 1:
                            pr = self._predict(trk, tc)
                            if pr is None:
                                rest.append((i, j))
                                continue
                            tdoa_pred, r_pred, dt = pr            # супровід: від прогнозу lag і rate
                            lag_pred = (tdoa_pred - (ti - tj)) * 1e-6 * fs
                            halfw = 12 + int(0.002 * dt * fs)
                            g = gcc_tracked(xi, xj_ext, fs, max_lag, self.band, lag_pred, r_pred, halfw)
                            if g[2] < 2 * a.min_peak:
                                rest.append((i, j))
                                continue
                            self.n_tracked += 1
                        else:                                     # повний пошук з Доплером
                            g = gcc_moving(xi, xj_ext, fs, max_lag, self.band, rate_max=2 * self.vmax / self.c)
                        lag, rate, peak, ratio = g
                    else:
                        lag, rate, peak, ratio = gcc_fast(xi, xj_ext, fs, max_lag, self.band)
                    if not np.isfinite(lag):
                        continue
                    tdoa_us = (ti - tj) + lag * 1e6
                    res['tdoa'][f'{i}-{j}'] = round(float(tdoa_us), 1)
                    if self.vmax > 0:
                        if peak >= 2 * a.min_peak:
                            h = self.pair_trk.setdefault((i, j), collections.deque(maxlen=4))
                            while h and tc - h[0][0] > 1.2:
                                h.popleft()
                            h.append((tc, tdoa_us, rate))
                    if peak >= a.min_peak:
                        pairs.append((i, j, tdoa_us, float(np.clip(ratio, 1.0, 3.0)), rate))
                        n_good += 1
                        good_nodes |= {i, j}
                todo = rest
                if self.vmax <= 0:
                    break
            used = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
            pairs = A.common_emission(pairs, used)
            if len(used) >= 3:
                if self.mode == 'bearing':
                    br = solve_bearing(pairs, self.pos, self.c)
                    if br is not None and br[2] <= a.max_rms_us:
                        res['bearing'] = {'az': br[0], 'el': br[1], 'rms': br[2], 'speed_ratio': br[3]}
                else:
                    z_fixed = None if len(used) >= 4 else self.site.get('assumed_altitude_m_for_3_nodes', 30.0)
                    cands = None
                    if self.last_fix is not None and tc - self.last_fix[0] < 2.0:
                        cands = solve_from(pairs, self.pos, self.c, self.search, self.last_fix[1], z_fixed)
                    if cands is None:          # немає свіжого фіксу або не зійшлося — повний пошук
                        cands = A.solve_position(pairs, self.pos, self.c, self.search, z_fixed=z_fixed)
                    levels = {u: det[u][2] for u in used if u in det}
                    prev = (self.last_fix, tc) if self.last_fix is not None else None
                    (p, rms), how = A.choose_candidate(cands, self.pos, used, levels, prev, max(self.vmax, 12.0))
                    hd, vd = A.dop_at(p, [self.pos[u] for u in used], self.c)
                    if rms <= a.max_rms_us:
                        res['fix'] = {'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2]), 'rms': rms,
                                      'hdop': None if not np.isfinite(hd) else float(hd),
                                      'vdop': None if not np.isfinite(vd) else float(vd),
                                      'n': len(used), 'how': how, 'mode': '3D' if z_fixed is None else '2D'}
                        if how != 'nearest':
                            self.last_fix = (tc, p)
        if self.truth is not None:
            tt = (self.truth[:, 0] - self.t_first) / 1e6
            if tt[0] <= tc <= tt[-1]:
                ref = self.pos[min(segs)] if segs and min(segs) in self.pos else self.center
                d_ref, tru = 0.0, None
                for _ in range(4):     # момент випромінювання звуку, що прийшов на опорний вузол у tc
                    tru = [float(np.interp(tc - d_ref, tt, self.truth[:, k])) for k in (1, 2, 3)]
                    d_ref = float(np.linalg.norm(np.array(tru) - ref)) / self.c
                res['truth'] = tru
        self._record(res)

    def _sources(self, tc, segs, fs):
        """Кілька джерел у вікні: на кожному вузлі -> між вузлами -> у часі (стабільний id)."""
        a = self.args
        per = {n: A.harmonic_scores_multi(x, fs, self.band, self.f0_range, min_score_db=a.det_db)[0]
               for n, (x, _, _) in segs.items()}
        groups = A.group_sources(per, min_nodes=min(a.min_det_nodes, max(1, len(segs))))
        tracked = self.src_trk.update(tc, groups)
        out = []
        for s in tracked:
            g = s['group']
            out.append({'id': s['id'], 'f0': round(float(s['f0']), 1), 'f0_window': round(float(g['f0']), 1),
                        'confirmed': bool(s['confirmed']), 'new': bool(s['new']), 'n_nodes': g['n_nodes'],
                        'score': round(float(g['score']), 1),
                        'nodes': {str(n): round(float(v['f0'])) for n, v in sorted(g['nodes'].items())},
                        'tdoa': None, 'coh': None, 'bearing': None, 'fix': None})
        if self.src_loc is not None and len(segs) >= 3 and any(s['confirmed'] for s in tracked):
            self._source_tdoas(tc, segs, fs, tracked, out)
        if self.drone_trk is not None:
            drones, src2drone = self.drone_trk.update(tc, out)
            for o in out:
                o['drone'] = src2drone.get(o['id'])
            self._drones_now = drones
        return out

    def _source_tdoas(self, tc, segs, fs, tracked, out):
        """Кроки 3–4: окремий TDOA і азимут/координати кожного підтвердженого джерела —
        analyze.SourceLocator (власний прогноз, попередня точка й історія для кожного id)."""
        res = self.src_loc.step(tc, segs, fs, tracked)
        for s, o in zip(tracked, out):
            r = res.get(s['id'])
            if r:
                o['n_bands'] = r.get('n_bands')
                o['coh'] = r.get('coh')
                o['tdoa'] = r.get('tdoa')
                o['bearing'], o['fix'] = r.get('bearing'), r.get('fix')

    def reset_sources(self):
        """Скинути супровід джерел (напр. при повторі запису по колу — час починається знову)."""
        if self.src_trk is not None:
            self.src_trk = A.SourceTracker()
        if self.src_loc is not None:
            self.src_loc.reset()
        if self.drone_trk is not None:
            self.drone_trk.reset()
            self._drones_now = []
        with self.state_lock:
            self.src_hist.clear()
            self.src_track = {}
            self.drone_track = {}

    def _record(self, r):
        t = r['t']
        cur = self._cur
        r['proc_ms'] = (time.perf_counter() - cur['t0']) * 1e3 if cur else None
        self.proc_ms.append(r['proc_ms'] or 0.0)
        w_end = self.to_wall(cur['t_end']) if cur else None
        r['wall'] = self.clock()
        r['latency_ms'] = (r['wall'] - w_end) * 1e3 if w_end is not None else None
        if r['latency_ms'] is not None:
            self.lat_ms.append(r['latency_ms'])
        r['node_age_ms'] = {str(k): round(v) for k, v in cur.get('ages', {}).items()}
        with self.updated:
            self.seq += 1
            self.updated.notify_all()
        with self.state_lock:
            self.last = r
            self.det_hist.append((t, int(r['detected']), r['f0'], r['level_db']))
            if r['bearing']:
                b = r['bearing']
                self.bearing_hist.append((t, b['az'], b['el'], b['rms']))
            if r['fix']:
                f = r['fix']
                self.track.append((t, f['x'], f['y'], f['z'], f['hdop'], f['rms']))
            for sr in r.get('sources') or []:
                self.src_hist.append((t, sr['id'], sr['f0'], sr['confirmed']))
            if self.src_loc is not None:
                self.src_track = {sid: [q for q in dq if t - q[0] <= self.args.track_s]
                                  for sid, dq in self.src_loc.hist.items()}
            if self.drone_trk is not None:
                self.drone_track = {did: [q for q in pts if t - q[0] <= self.args.track_s]
                                    for did, pts in self.drone_trk.paths().items()}
            for dq, keep in ((self.det_hist, 90), (self.bearing_hist, 90), (self.track, self.args.track_s),
                             (self.src_hist, SRC_HIST_S)):
                while dq and t - dq[0][0] > keep:
                    dq.popleft()
        if self.log_f:
            b, f = r['bearing'] or {}, r['fix'] or {}
            self.log_f.write(f"{t:.2f},{int(r['detected'])},{r['n_det']},{r['f0'] or ''},{r['level_db'] or ''},"
                             f"{b.get('az', '')},{b.get('el', '')},{f.get('x', '')},{f.get('y', '')},"
                             f"{f.get('z', '')},{(b or f).get('rms', '')},"
                             + (','.join(f'{v:.2f}' for v in r['truth']) if 'truth' in r else ',,')
                             + f",{r['wall']:.3f},{r['proc_ms'] or 0:.1f},"
                             + ('' if r['latency_ms'] is None else f"{r['latency_ms']:.0f}")
                             + f",{r['n_nodes']}," + ';'.join(f'{k}:{v}' for k, v in r['node_age_ms'].items()) + '\n')
            self.log_f.flush()
            if self.src_trk is not None:
                if self.src_log_f is None:
                    self.src_log_f = open(os.path.splitext(self.log_f.name)[0].replace('live_events', 'live')
                                          + '_sources.csv', 'w')
                    self.src_log_f.write(SRC_LOG_HEADER)
                for sr in r.get('sources') or []:
                    b, f = sr.get('bearing') or {}, sr.get('fix') or {}
                    self.src_log_f.write(f"{t:.2f},{sr['id']},{sr['f0']},{sr['f0_window']},{int(sr['confirmed'])},"
                                         f"{int(sr['new'])},{sr['n_nodes']},{sr['score']},"
                                         + ';'.join(f'{k}:{v}' for k, v in sr['nodes'].items())
                                         + f",{sr.get('coh') or ''},{sr.get('n_bands', '')},"
                                         + ','.join('' if q is None else f'{q:.2f}' for q in
                                                    (b.get('az'), b.get('el'), f.get('x'), f.get('y'), f.get('z'),
                                                     (b or f).get('rms')))
                                         + ',' + ';'.join(f'{k}:{v}' for k, v in (sr.get('tdoa') or {}).items())
                                         + f",{sr.get('drone') or ''}\n")
                self.src_log_f.flush()
            if self.drone_trk is not None:
                if self.drone_log_f is None:
                    self.drone_log_f = open(os.path.splitext(self.log_f.name)[0].replace('live_events', 'live')
                                            + '_drones.csv', 'w')
                    self.drone_log_f.write(DRONE_LOG_HEADER)
                for d in r.get('drones') or []:
                    self.drone_log_f.write(
                        f"{t:.2f},{d['id']},{int(d['confirmed'])},{int(d['updated'])},"
                        + ','.join('' if d.get(k) is None else f"{d[k]:.2f}"
                                   for k in ('az', 'el', 'az_rate', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'speed'))
                        + f",{';'.join(map(str, d['sources']))},{';'.join(f'{f:.0f}' for f in d['f0'])},{d['n_merged']}\n")
                self.drone_log_f.flush()

    # ---- стан для сторінки ----
    def state(self, extra):
        now = self.clock()
        wo = self.wall_off()
        with self.state_lock:
            last = dict(self.last)
            st = {
                'mode': self.mode, 'baseline_m': self.baseline,
                'center': [float(self.center[0]), float(self.center[1])],
                'last': last,
                'det_hist': [[round(t, 2), d, f, lv] for t, d, f, lv in self.det_hist],
                'bearing_hist': [[round(t, 2), round(az, 1), round(el, 1), round(rms, 1)]
                                 for t, az, el, rms in self.bearing_hist],
                'track': [[round(t, 2), round(x, 2), round(y, 2), round(z, 2)] for t, x, y, z, _, _ in self.track],
                'multi': self.src_trk is not None,
                'src_hist': [[round(t, 2), i, round(f, 1), int(c)] for t, i, f, c in self.src_hist],
                # трек кожного джерела: bearing -> [t, az, el, rms], position -> [t, x, y, z]
                'src_track': {str(sid): [[round(float(v), 2) for v in q] for q in pts]
                              for sid, pts in self.src_track.items()},
                # крок 5: згладжені (Калман) траєкторії підтверджених дронів: bearing [t, az, el], position [t, x, y, z]
                'drone_track': {str(did): [[round(float(v), 2) for v in q] for q in pts]
                                for did, pts in self.drone_track.items()},
            }
        nodes = []
        for nid in sorted(set(self.pos) | set(self.nodes)):
            p = self.pos.get(nid)
            nb = self.nodes.get(nid)
            d = {'id': nid, 'x': None if p is None else float(p[0]), 'y': None if p is None else float(p[1]),
                 'z': None if p is None else float(p[2])}
            if nb is not None:
                age = now - nb.last_seen
                d.update({'pkt_s': nb.pkt_rate(now), 'lost': nb.lost, 'rssi': nb.rssi,
                          'age': round(age, 1), 'jitter_us': None if not np.isfinite(nb.jitter_us) else round(nb.jitter_us, 1),
                          'clock': nb.model is not None, 'resets': nb.resets,
                          'peak': nb.status.get('peak'), 'tsf_bad': nb.status.get('tsf_bad'), 'txp': nb.status.get('txp')})
                if nb.model is not None:
                    d['ppm'] = round((1e6 / nb.model[3] / nb.fs - 1) * 1e6, 1)
                    ta = nb.t_available()
                    if ta is not None and wo is not None:
                        d['data_age_ms'] = round((now - (ta * 1e-6 + wo)) * 1e3)
            nodes.append(d)
        st['nodes'] = nodes
        pm = list(self.proc_ms)
        st['proc'] = {'last_ms': round(pm[-1], 1) if pm else None,
                      'mean_ms': round(float(np.mean(pm)), 1) if pm else None,
                      'max_ms': round(float(np.max(pm)), 1) if pm else None,
                      'hop_ms': self.args.hop * 1e3, 'skipped': self.skipped, 'windows': self.windows}
        lm = list(self.lat_ms)
        st['latency'] = {'last_ms': round(lm[-1]) if lm else None,
                         'median_ms': round(float(np.median(lm))) if lm else None,
                         'p95_ms': round(float(np.percentile(lm, 95))) if lm else None}
        st['settings'] = {'f0': list(self.f0_range), 'det_db': self.args.det_db, 'harm_tol': A.HARM_TOL,
                          'consistency': not self.args.no_consistency, 'vmax': self.vmax}
        st.update(extra)
        return st


# ===========================================================================
# Джерела даних
# ===========================================================================
class LiveSource:
    """UDP-приймач (логіка receiver.py) + запис сесії на диск через receiver.NodeTrack."""

    def __init__(self, args, pipe):
        import receiver
        self.receiver = receiver
        self.args, self.pipe = args, pipe
        self.stop = False
        self.fatal = False
        self.session = None
        self.tracks = {}
        self.t0 = time.time()

    def run(self):
        a = self.args
        R = self.receiver
        if not a.no_save:
            stamp = time.strftime('%Y%m%d_%H%M%S')
            self.session = os.path.join(a.out, stamp + (f'_{a.tag}' if a.tag else ''))
            os.makedirs(self.session, exist_ok=True)
            status_f = open(os.path.join(self.session, 'status.jsonl'), 'a')
            if self.pipe.log_f is None:
                self.pipe.log_f = open(os.path.join(self.session, 'live_events.csv'), 'w')
                self.pipe.log_f.write(LOG_HEADER)
        else:
            status_f = None
        meta = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'start_unix': time.time(),
                'port': a.udp_port, 'host': socket.gethostname(), 'tag': a.tag, 'live': True}
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if os.name != 'nt':
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        try:
            sock.bind(('0.0.0.0', a.udp_port))
        except OSError as e:
            print(f'\nERROR: UDP port {a.udp_port} is busy ({e}).\n'
                  f'Probably another live.py / receiver.py is still running — close it (Ctrl+C in its window) and start again.')
            self.fatal = True
            sock.close()
            return
        sock.settimeout(0.2)
        beacon = f'TDOA-SRV {a.udp_port}'.encode()
        print(f'UDP :{a.udp_port}' + (f', recording to {self.session}' if self.session else ' (no save)'))
        last_beacon = last_flush = 0.0
        while not self.stop:
            now = time.time()
            if now - last_beacon >= 1.0:
                last_beacon = now
                dsts = {a.broadcast} | {tr.addr[0] for tr in self.tracks.values() if tr.addr}
                for dst in dsts:
                    try:
                        sock.sendto(beacon, (dst, a.discovery_port))
                    except OSError:
                        pass
            try:
                data, addr = sock.recvfrom(4096)
            except (socket.timeout, OSError):
                data = None
            now = time.time()
            if data and len(data) >= 4:
                magic = int.from_bytes(data[:4], 'little')
                if magic == PKT_MAGIC_DATA and len(data) >= HDR.size:
                    h = HDR.unpack_from(data)
                    (_, _, nid, fmt, flags, seq, sr, sidx, tsf_dma, tsf_read, local_us, n, rssi, _) = h
                    payload = data[HDR.size:HDR.size + 2 * n]
                    if len(payload) != 2 * n:
                        continue
                    if self.session is not None:
                        if nid not in self.tracks:
                            self.tracks[nid] = R.NodeTrack(self.session, nid, sr)
                            print(f'[node{nid}] first packet from {addr[0]}, {sr} Hz')
                        self.tracks[nid].addr = addr
                        self.tracks[nid].add(h, data[HDR.size:], now)
                    elif nid not in self.tracks:
                        self.tracks[nid] = type('T', (), {'addr': addr})()
                        print(f'[node{nid}] first packet from {addr[0]}, {sr} Hz')
                    t_us = tsf_dma if flags & FLAG_ISR_TS else tsf_read
                    self.pipe.push(nid, sr, sidx, n, t_us, flags, rssi, np.frombuffer(payload, dtype='<i2'))
                elif magic == PKT_MAGIC_STATUS:
                    try:
                        st = json.loads(data[4:].decode(errors='replace'))
                    except ValueError:
                        st = {}
                    st['ip'], st['t'] = addr[0], now
                    if status_f:
                        status_f.write(json.dumps(st) + '\n')
                    nid = st.get('node')
                    if nid in self.tracks:
                        self.pipe.set_status(nid, st)
                    else:
                        try:
                            sock.sendto(beacon, (addr[0], a.discovery_port))
                        except OSError:
                            pass
            if now - last_flush >= 1.0 and self.session is not None:
                last_flush = now
                for tr in self.tracks.values():
                    tr.flush()
                status_f.flush()
        if self.session is not None:
            for tr in self.tracks.values():
                tr.close()
            status_f.close()
            meta['stopped'] = time.strftime('%Y-%m-%dT%H:%M:%S')
            meta['nodes'] = {str(k): {'packets': v.pkts, 'lost_blocks': v.lost_blocks, 'late': v.late,
                                      'parts': v.part} for k, v in self.tracks.items()}
            with open(os.path.join(self.session, 'session.json'), 'w') as f:
                json.dump(meta, f, indent=2)
            print(f'\nSaved session: {self.session}')
        sock.close()

    def clock(self):
        return time.time()

    def info(self):
        return {'source': 'live', 'session': self.session, 'time_s': time.time() - self.t0, 'speed': 1.0}


class ReplaySource:
    """Подає записану сесію в конвеєр у порядку TSF з реальною (або --speed) швидкістю."""

    def __init__(self, args, pipe):
        self.args, self.pipe = args, pipe
        self.stop = False
        self.done = False
        self.v0 = None
        self.w0 = None
        self.vnow = 0.0
        events = []
        self.fs = {}
        tracks = list_tracks(args.replay)
        # темп відтворення: за моментами ПРИЙОМУ пакетів (recv_time) — так відтворюються й мережеві
        # затримки, як було наживо; --pace tsf — за мітками TSF (ідеальна мережа)
        use_recv = False
        if args.pace == 'recv' and tracks:
            b0 = load_blocks(tracks[0][3])
            if 'recv_time' in b0 and len(b0['n']) > 10:      # у синтетиці recv_time порожній/сталий
                span_tsf = (b0['tsf_read_us'][-1] - b0['tsf_read_us'][0]) / 1e6
                use_recv = np.ptp(b0['recv_time']) > 0.5 * span_tsf
        self.pace = 'recv' if use_recv else 'tsf'
        for node, part, wav, csvp in tracks:
            fs, x = read_wav_int16(wav)
            blk = load_blocks(csvp)
            k_first = int(blk['sample_index'][0])
            xi = np.round(x * 32768.0).astype(np.int16)
            t = np.where(blk['flags'] & FLAG_ISR_TS, blk['tsf_dma_us'], blk['tsf_read_us'])
            for r in range(len(blk['sample_index'])):
                sidx, n = int(blk['sample_index'][r]), int(blk['n'][r])
                off = sidx - k_first
                if off < 0 or off + n > len(xi):
                    continue
                key = int(round(blk['recv_time'][r] * 1e6)) if use_recv else int(blk['tsf_read_us'][r])
                events.append((key, node, fs, sidx, n, int(t[r]), int(blk['flags'][r]),
                               int(blk['rssi'][r]) if 'rssi' in blk else 0, xi[off:off + n]))
        events.sort(key=lambda e: e[0])
        self.events = events
        self.n_events = len(events)
        self.idx = 0
        print(f'Replay {args.replay}: {len(events)} blocks, '
              f'{(events[-1][0] - events[0][0]) / 1e6 if events else 0:.1f} s, speed x{args.speed}, pace {self.pace}')
        tp = os.path.join(args.replay, 'truth.csv')
        if os.path.exists(tp):
            self.pipe.truth = np.loadtxt(tp, delimiter=',', skiprows=1)

    def clock(self):
        return self.vnow

    def run(self):
        if not self.events:
            self.done = True
            return
        sp = self.args.speed
        t_first = self.events[0][0]
        w0 = time.perf_counter()
        while not self.stop and self.idx < len(self.events):
            v = (time.perf_counter() - w0) * sp      # віртуальні секунди від початку
            self.vnow = v
            lim = t_first + v * 1e6
            while self.idx < len(self.events) and self.events[self.idx][0] <= lim:
                e = self.events[self.idx]
                self.pipe.push(e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8])
                self.idx += 1
            time.sleep(0.005)
        self.done = True

    def info(self):
        return {'source': 'replay', 'session': self.args.replay, 'time_s': self.vnow,
                'speed': self.args.speed, 'progress': self.idx / max(self.n_events, 1)}


# ===========================================================================
# Веб-сторінка
# ===========================================================================
def make_handler(get_state, pipe=None):
    html = open(os.path.join(HERE, 'live_page.html'), 'rb').read()

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def handle(self):
            try:
                super().handle()
            except (ConnectionError, OSError):     # браузер закрив вкладку / телефон пішов зі зв'язку
                pass

        def _sse(self):
            """Server-Sent Events: стан одразу після кожного обробленого вікна (без опитування)."""
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            seen = -1
            try:
                while True:
                    with pipe.updated:
                        if pipe.seq == seen:
                            pipe.updated.wait(timeout=1.0)
                        cur = pipe.seq
                    if cur == seen:
                        self.wfile.write(b': ping\n\n')          # підтримка з'єднання, коли вікон немає
                    else:
                        seen = cur
                        body = json.dumps(get_state(), allow_nan=False, default=lambda o: None)
                        self.wfile.write(b'data: ' + body.encode() + b'\n\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def do_GET(self):
            if self.path.startswith('/events') and pipe is not None:
                self._sse()
                return
            if self.path.startswith('/state.json'):
                body = json.dumps(get_state(), allow_nan=False, default=lambda o: None).encode()
                ctype = 'application/json'
            elif self.path in ('/', '/index.html'):
                body, ctype = html, 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *a):
            pass
    return H


def _clean(o):
    """NaN/inf -> None, щоб JSON був валідним."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def local_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ips)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--site', default=os.path.join(HERE, 'site.json'))
    ap.add_argument('--replay', default=None, help='папка записаної сесії для відтворення (без заліза)')
    ap.add_argument('--speed', type=float, default=1.0, help='швидкість відтворення (--replay)')
    ap.add_argument('--loop', action='store_true', help='відтворювати по колу (--replay)')
    ap.add_argument('--pace', choices=['recv', 'tsf'], default='recv',
                    help='темп відтворення: recv — як пакети реально приходили (з затримками мережі), tsf — ідеально')
    ap.add_argument('--port', type=int, default=8080, help='порт веб-сторінки')
    ap.add_argument('--udp-port', type=int, default=5005, help='UDP-порт даних вузлів')
    ap.add_argument('--discovery-port', type=int, default=5006)
    ap.add_argument('--broadcast', default='255.255.255.255')
    ap.add_argument('--out', default=os.path.expanduser('~/recordings'), help='куди писати сесію (живий режим)')
    ap.add_argument('--tag', default='live')
    ap.add_argument('--no-save', action='store_true', help='не писати сесію на диск (живий режим)')
    ap.add_argument('--mode', choices=['auto', 'bearing', 'position'], default='auto')
    ap.add_argument('--bearing-baseline', type=float, default=5.0,
                    help='якщо найбільша відстань між вузлами менша (м) — показувати азимут, а не координати')
    ap.add_argument('--win', type=float, default=0.5)
    ap.add_argument('--hop', type=float, default=0.25)
    ap.add_argument('--det-db', type=float, default=7.0)
    ap.add_argument('--harm-tol', type=float, default=None)
    ap.add_argument('--f0-min', type=float, default=None)
    ap.add_argument('--f0-max', type=float, default=None)
    ap.add_argument('--no-consistency', action='store_true')
    ap.add_argument('--min-det-nodes', type=int, default=2)
    ap.add_argument('--no-offsets', action='store_true')
    ap.add_argument('--vmax', type=float, default=None,
                    help='макс. швидкість дрона для компенсації руху у вікні, м/с (типово 0 для стенду, 12 для поля; 0 = найшвидше)')
    ap.add_argument('--min-peak', type=float, default=0.08)
    ap.add_argument('--max-rms-us', type=float, default=300.0)
    ap.add_argument('--track-s', type=float, default=20.0, help='довжина треку на карті, с')
    ap.add_argument('--max-lag-behind', type=float, default=0.3,
                    help='якщо обробка відстає більше ніж на стільки секунд — пропустити старі вікна й узяти найсвіжіше')
    ap.add_argument('--late-ms', type=float, default=150.0,
                    help='вузол, дані якого відстають від найсвіжішого більше, не чекаємо (у вікні його немає)')
    ap.add_argument('--duration', type=float, default=0, help='зупинитися через N секунд (0 = до Ctrl+C)')
    ap.add_argument('--log', default=None, help='CSV з результатами кожного вікна (живий режим: типово в папці сесії)')
    ap.add_argument('--multi', action='store_true',
                    help='кілька джерел (до 4 дронів): список з id і f0 на сторінці та в live_sources.csv '
                         '+ окремий TDOA і азимут/координати кожного джерела (гребінка гармонік)')
    ap.add_argument('--no-src-tdoa', action='store_true',
                    help='з --multi: лише список джерел, без окремого TDOA/азимуту/координат кожного')
    ap.add_argument('--src-margin-ms', type=float, default=0.5,
                    help='з --multi: запас до фізично можливої затримки пари, мс (похибка калібрування)')
    args = ap.parse_args()
    if args.harm_tol is not None:
        A.HARM_TOL = args.harm_tol

    site = load_json(args.site, {})
    if not site.get('nodes'):
        sys.exit(f'{args.site}: no "nodes" with positions')

    holder = {}
    pipe = Pipeline(args, site, clock=lambda: holder['src'].clock())
    src = ReplaySource(args, pipe) if args.replay else LiveSource(args, pipe)
    holder['src'] = src
    if args.log:
        pipe.log_f = open(args.log, 'w')
        pipe.log_f.write(LOG_HEADER)
    print(f'Site {args.site}: {len(pipe.pos)} nodes, max baseline {pipe.baseline:.2f} m -> mode {pipe.mode}; '
          f'f0 {pipe.f0_range} Hz, det >= {args.det_db} dB, harm tol {A.HARM_TOL}, vmax {pipe.vmax}'
          + (', multi-source ON' if args.multi else ''))

    def get_state():
        return _clean(pipe.state(src.info()))

    srv = ThreadingHTTPServer(('0.0.0.0', args.port), make_handler(get_state, pipe))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f'Map: http://localhost:{args.port}' + ''.join(f'   http://{ip}:{args.port}' for ip in local_ips()))

    stop = {'flag': False}
    pysignal.signal(pysignal.SIGINT, lambda *a: stop.update(flag=True))
    if hasattr(pysignal, 'SIGBREAK'):
        pysignal.signal(pysignal.SIGBREAK, lambda *a: stop.update(flag=True))
    th = threading.Thread(target=src.run, daemon=True)
    th.start()
    t_start = time.time()
    last_print = 0.0
    while not stop['flag']:
        if getattr(src, 'fatal', False):
            break
        if args.duration and time.time() - t_start >= args.duration:
            break
        if args.replay and src.done:
            # дообробити хвіст і, якщо треба, почати знову
            while pipe.step():
                pass
            if not args.loop:
                time.sleep(1.0)
                break
            pipe = pipe  # noqa
            src.idx, src.done = 0, False
            for nb in pipe.nodes.values():
                nb._reset()
            pipe.next_end = pipe.t_first = None
            pipe.reset_sources()
            th = threading.Thread(target=src.run, daemon=True)
            th.start()
        if not pipe.step():
            time.sleep(0.01)
        if time.time() - last_print >= 5.0:
            last_print = time.time()
            pm = list(pipe.proc_ms)
            L = pipe.last
            what = ''
            if L.get('bearing'):
                what = f" az {L['bearing']['az']:.0f} el {L['bearing']['el']:.0f}"
            elif L.get('fix'):
                f = L['fix']
                what = f" x {f['x']:.1f} y {f['y']:.1f} z {f['z']:.1f}"
            print(f"[{src.info()['time_s']:7.1f}s] windows {pipe.windows}  proc mean "
                  f"{np.mean(pm) if pm else 0:.0f} ms max {np.max(pm) if pm else 0:.0f} ms  skipped {pipe.skipped}"
                  f"  {'DRONE' if L.get('detected') else 'no drone'}{what}"
                  + (('  drones: ' + ', '.join(f"D{d['id']}" + (f" az {d['az']:.0f}" if 'az' in d else
                                                               f" ({d['x']:.0f},{d['y']:.0f},{d['z']:.0f})")
                                                  for d in L.get('drones') or [] if d['confirmed'])) if L.get('drones') else '')
                  + (('  sources: ' + ', '.join(f"#{q['id']} {q['f0']:.0f}Hz"
                                                 + (f" az {q['bearing']['az']:.0f}" if q.get('bearing') else '')
                                                 + (f" ({q['fix']['x']:.0f},{q['fix']['y']:.0f},{q['fix']['z']:.0f})"
                                                    if q.get('fix') else '')
                                                 for q in L['sources'] if q['confirmed']))
                     if L.get('sources') else ''))
    src.stop = True
    th.join(timeout=5)
    srv.shutdown()
    pm = list(pipe.proc_ms)
    if pm:
        print(f'Processing per window: mean {np.mean(pm):.1f} ms, p95 {np.percentile(pm, 95):.1f} ms, '
              f'max {np.max(pm):.1f} ms (hop {args.hop * 1e3:.0f} ms); windows {pipe.windows}, skipped {pipe.skipped}')


if __name__ == '__main__':
    sys.exit(main())
