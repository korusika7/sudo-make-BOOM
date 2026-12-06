#!/usr/bin/env python3
"""UCU Shield — приймач аудіо-потоків TDOA-вузлів (Raspberry Pi).

Працює з будь-якою кількістю вузлів (навіть з одним). Лише стандартна бібліотека.

    python3 receiver.py                      # писати, поки не Ctrl+C
    python3 receiver.py --duration 120       # 2 хвилини
    python3 receiver.py --out ~/recordings --tag test1

Результат: <out>/<YYYYmmdd_HHMMSS>[_tag]/
    nodeN.wav            — аудіо вузла N (int16, mono); втрачені пакети заповнені нулями
    nodeN_blocks.csv     — для кожного блоку: sample_index, TSF-час, прапорці, RSSI ...
    nodeN_p2.wav/.csv    — нова частина, якщо вузол перезавантажився
    status.jsonl         — статус-пакети вузлів (раз на секунду)
    session.json         — метадані сесії
"""
import argparse
import csv
import json
import os
import signal
import socket
import sys
import time

from tdoa_common import (HDR, PKT_MAGIC_DATA, PKT_MAGIC_STATUS, BLOCK_FIELDS,
                         FLAG_DISCONT, WavWriter)

MAX_ZERO_FILL_S = 3.0   # більший розрив -> нова частина файлу


class NodeTrack:
    def __init__(self, session_dir, node_id, sample_rate):
        self.dir, self.node_id, self.sr = session_dir, node_id, sample_rate
        self.part = 0
        self.wav = self.csvf = self.csvw = None
        self.next_index = None
        self.pkts = self.lost_blocks = self.late = self.bytes = 0
        self.addr = None
        self.last_rssi = 0
        self.last_seen = 0.0
        self.last_status = {}
        self._win_pkts = 0
        self._open_part()

    def _open_part(self):
        self.close()
        self.part += 1
        stem = f'node{self.node_id}' + ('' if self.part == 1 else f'_p{self.part}')
        self.wav = WavWriter(os.path.join(self.dir, stem + '.wav'), self.sr)
        self.csvf = open(os.path.join(self.dir, stem + '_blocks.csv'), 'w', newline='')
        self.csvw = csv.writer(self.csvf)
        self.csvw.writerow(BLOCK_FIELDS)
        self.next_index = None
        if self.part > 1:
            print(f'[node{self.node_id}] new part {self.part}')

    def add(self, h, payload, now):
        (_, _, node_id, fmt, flags, seq, sr, sidx, tsf_dma, tsf_read,
         local_us, n, rssi, _) = h
        samples = payload[:n * 2]
        if len(samples) != n * 2:
            return
        if self.next_index is not None:
            gap = sidx - self.next_index
            if gap < 0:
                if sidx + n <= self.next_index and -gap < self.sr * 2:
                    self.late += 1            # запізнілий/дубль — пропускаємо
                    return
                self._open_part()             # індекс пішов назад: перезавантаження
            elif gap > MAX_ZERO_FILL_S * self.sr:
                self._open_part()
            elif gap > 0:
                self.wav.write(b'\x00\x00' * gap)
                self.lost_blocks += gap // max(n, 1)
        self.wav.write(samples)
        self.csvw.writerow([seq, sidx, n, tsf_dma, tsf_read, local_us, flags, rssi,
                            f'{now:.6f}'])
        self.next_index = sidx + n
        self.pkts += 1
        self._win_pkts += 1
        self.bytes += len(samples)
        self.last_rssi = rssi
        self.last_seen = now

    def flush(self):
        if self.wav:
            self.wav.flush()
            self.csvf.flush()

    def close(self):
        if self.wav:
            self.wav.close()
            self.csvf.close()
            self.wav = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=5005, help='UDP-порт даних (DATA_PORT)')
    ap.add_argument('--discovery-port', type=int, default=5006, help='порт beacon на вузлах')
    ap.add_argument('--out', default=os.path.expanduser('~/recordings'))
    ap.add_argument('--tag', default='', help='мітка в назві папки сесії')
    ap.add_argument('--duration', type=float, default=0, help='секунд запису (0 = до Ctrl+C)')
    ap.add_argument('--broadcast', default='255.255.255.255',
                    help='адреса для beacon (напр. 192.168.43.255)')
    args = ap.parse_args()

    stamp = time.strftime('%Y%m%d_%H%M%S')
    session = os.path.join(args.out, stamp + (f'_{args.tag}' if args.tag else ''))
    os.makedirs(session, exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if os.name != 'nt':   # на Windows SO_REUSEADDR дозволяє двом приймачам тихо ділити порт
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    sock.bind(('0.0.0.0', args.port))
    sock.settimeout(0.2)

    beacon = f'TDOA-SRV {args.port}'.encode()
    tracks = {}
    status_f = open(os.path.join(session, 'status.jsonl'), 'a')
    meta = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'start_unix': time.time(),
            'port': args.port, 'host': socket.gethostname(), 'tag': args.tag}

    stop = {'flag': False}
    signal.signal(signal.SIGINT, lambda *a: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    if hasattr(signal, 'SIGBREAK'):   # Windows: Ctrl+Break / закриття вікна консолі
        signal.signal(signal.SIGBREAK, lambda *a: stop.update(flag=True))

    print(f'Recording to {session}  (UDP :{args.port}, Ctrl+C to stop)')
    t0 = time.time()
    last_beacon = last_report = last_flush = 0.0

    while not stop['flag']:
        now = time.time()
        if args.duration and now - t0 >= args.duration:
            break
        if now - last_beacon >= 1.0:
            last_beacon = now
            for dst in {args.broadcast}:
                try:
                    sock.sendto(beacon, (dst, args.discovery_port))
                except OSError:
                    pass
            for tr in tracks.values():      # unicast — на випадок, якщо broadcast фільтрується
                if tr.addr:
                    try:
                        sock.sendto(beacon, (tr.addr[0], args.discovery_port))
                    except OSError:
                        pass
        try:
            data, addr = sock.recvfrom(4096)
        except socket.timeout:
            data = None
        except OSError:
            data = None
        now = time.time()

        if data and len(data) >= 4:
            magic = int.from_bytes(data[:4], 'little')
            if magic == PKT_MAGIC_DATA and len(data) >= HDR.size:
                h = HDR.unpack_from(data)
                nid, sr = h[2], h[6]
                if nid not in tracks:
                    tracks[nid] = NodeTrack(session, nid, sr)
                    print(f'[node{nid}] first packet from {addr[0]}, {sr} Hz')
                tracks[nid].addr = addr
                tracks[nid].add(h, data[HDR.size:], now)
            elif magic == PKT_MAGIC_STATUS:
                try:
                    st = json.loads(data[4:].decode(errors='replace'))
                except ValueError:
                    st = {}
                st['ip'], st['t'] = addr[0], now
                status_f.write(json.dumps(st) + '\n')
                nid = st.get('node')
                if nid in tracks:
                    tracks[nid].last_status = st
                else:
                    # вузол ще не знає Pi -> відповідаємо beacon напряму
                    try:
                        sock.sendto(beacon, (addr[0], args.discovery_port))
                    except OSError:
                        pass
                    if nid is not None and now - last_report > 0.9:
                        print(f'[node{nid}] hello from {addr[0]} (waiting for audio)')

        if now - last_flush >= 1.0:
            last_flush = now
            for tr in tracks.values():
                tr.flush()
            status_f.flush()

        if now - last_report >= 2.0:
            dt = now - last_report if last_report else 2.0
            last_report = now
            if tracks:
                parts = []
                for nid in sorted(tracks):
                    tr = tracks[nid]
                    rate = tr._win_pkts / dt
                    tr._win_pkts = 0
                    age = now - tr.last_seen
                    st = tr.last_status
                    parts.append(f'n{nid}: {rate:5.1f}pkt/s rssi {tr.last_rssi:4d} lost {tr.lost_blocks}'
                                 f' peak {st.get("peak", "?")}' + (f' SILENT {age:.0f}s' if age > 2 else ''))
                print(f'[{now - t0:7.1f}s] ' + ' | '.join(parts))
            else:
                print(f'[{now - t0:7.1f}s] waiting for nodes...')

    for tr in tracks.values():
        tr.close()
    status_f.close()
    meta['stopped'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    meta['nodes'] = {str(k): {'packets': v.pkts, 'lost_blocks': v.lost_blocks,
                              'late': v.late, 'parts': v.part} for k, v in tracks.items()}
    with open(os.path.join(session, 'session.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'\nSaved session: {session}')
    for k, v in sorted(meta['nodes'].items()):
        print(f'  node{k}: {v}')


if __name__ == '__main__':
    sys.exit(main())
