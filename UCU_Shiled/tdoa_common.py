"""Спільні визначення для receiver.py / analyze.py / simulate.py.

Формат пакету має збігатися з include/packet.h у прошивці.
Залежності: лише стандартна бібліотека (numpy потрібен тільки функціям load_*).
"""
import csv
import json
import os
import struct
import sys

# Windows: консоль/перенаправлений вивід у cp1251 не знає символів на кшталт '≈' -> не падати
for _s in (sys.stdout, sys.stderr):
    if _s is not None and hasattr(_s, 'reconfigure'):
        try:
            _s.reconfigure(errors='replace')
        except (ValueError, OSError):
            pass

PKT_MAGIC_DATA = 0x414F4454    # "TDOA"
PKT_MAGIC_STATUS = 0x54534454  # "TDST"
HDR = struct.Struct('<IBBBBIIQqqqHbB')
assert HDR.size == 52

FLAG_TSF_VALID = 0x01
FLAG_ISR_TS = 0x02
FLAG_DISCONT = 0x04
FLAG_OVERFLOW = 0x08

BLOCK_FIELDS = ['seq', 'sample_index', 'n', 'tsf_dma_us', 'tsf_read_us',
                'local_us', 'flags', 'rssi', 'recv_time']


# ---------------------------------------------------------------------------
# WAV-запис, стійкий до аварійного завершення (заголовок оновлюється періодично)
# ---------------------------------------------------------------------------
class WavWriter:
    def __init__(self, path, sample_rate, channels=1, sampwidth=2):
        self.f = open(path, 'wb+')
        self.sr, self.ch, self.sw = sample_rate, channels, sampwidth
        self.data_bytes = 0
        self._write_header()

    def _write_header(self):
        self.f.seek(0)
        byte_rate = self.sr * self.ch * self.sw
        self.f.write(b'RIFF' + struct.pack('<I', 36 + self.data_bytes) + b'WAVE')
        self.f.write(b'fmt ' + struct.pack('<IHHIIHH', 16, 1, self.ch, self.sr,
                                           byte_rate, self.ch * self.sw, self.sw * 8))
        self.f.write(b'data' + struct.pack('<I', self.data_bytes))
        self.f.seek(0, 2)

    def write(self, raw_bytes):
        self.f.write(raw_bytes)
        self.data_bytes += len(raw_bytes)

    def flush(self):
        self._write_header()
        self.f.flush()

    def close(self):
        self.flush()
        self.f.close()


def read_wav_int16(path):
    """Читає mono int16 WAV; терпить пошкоджений розмір у заголовку."""
    import numpy as np
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f'{path}: not a WAV file')
    pos, sr, payload = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack('<I', data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b'fmt ':
            _, ch, sr, _, _, bits = struct.unpack('<HHIIHH', data[body:body + 16])
            if ch != 1 or bits != 16:
                raise ValueError(f'{path}: expected mono 16-bit')
        elif cid == b'data':
            end = len(data) if size == 0 or body + size > len(data) else body + size
            payload = data[body:end]
            break
        pos = body + size + (size & 1)
    if payload is None:
        raise ValueError(f'{path}: no data chunk')
    payload = payload[:len(payload) // 2 * 2]
    return sr, np.frombuffer(payload, dtype='<i2').astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Сесія запису
# ---------------------------------------------------------------------------
def list_tracks(session_dir):
    """Повертає [(node_id, part, wav_path, csv_path)] у сесії."""
    out = []
    for name in sorted(os.listdir(session_dir)):
        if name.startswith('node') and name.endswith('.wav'):
            stem = name[:-4]
            rest = stem[4:]
            if '_p' in rest:
                nid, part = rest.split('_p')
            else:
                nid, part = rest, '1'
            csv_path = os.path.join(session_dir, stem + '_blocks.csv')
            if os.path.exists(csv_path):
                out.append((int(nid), int(part), os.path.join(session_dir, name), csv_path))
    return out


def load_blocks(csv_path):
    import numpy as np
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in BLOCK_FIELDS:
        if rows and k in rows[0]:
            cols[k] = np.array([float(r[k]) for r in rows])
    # великі цілі (TSF) — окремо як int64 для точності
    for k in ('sample_index', 'tsf_dma_us', 'tsf_read_us', 'local_us', 'flags', 'n', 'seq'):
        if rows and k in rows[0]:
            cols[k] = np.array([int(r[k]) for r in rows], dtype=np.int64)
    return cols


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def site_positions(site, include_uncalibrated=False):
    """Координати вузлів {id: np.array} із site.json.

    Вузли зі списку "uncalibrated_nodes" (нова плата, позиція-заглушка, offset ще не виміряний)
    пропускаються, щоб не псувати розв'язок. Після калібрування — прибрати номер зі списку.
    """
    import numpy as np
    skip = set() if include_uncalibrated else {int(n) for n in site.get('uncalibrated_nodes', [])}
    return {int(k): np.array(v, dtype=float) for k, v in site.get('nodes', {}).items() if int(k) not in skip}
