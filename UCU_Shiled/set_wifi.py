"""Змінити потужність передавача Wi-Fi вузла без перепрошивки (прошивка з командою TDOA-SET).

  python set_wifi.py --node 1 --dbm 11        # вузол 1 -> 11 дБм
  python set_wifi.py --node 0 --dbm 19.5      # усі вузли -> максимум
  python set_wifi.py --node 2 --dbm 8.5 --ip 10.63.173.216   # ще й напряму на IP вузла

Вузол слухає UDP-порт 5006 (той самий, що для маяка live.py/receiver.py). Діє до перезавантаження.
Результат видно в статусі вузла: поле "txp" (у чвертях дБм) у status.jsonl і в таблиці вузлів live.py.
"""
import argparse
import glob
import json
import os
import socket
import time


def node_ips(node):
    """IP вузлів з останнього status.jsonl у ~/recordings (unicast надійніший за broadcast)."""
    ses = sorted(glob.glob(os.path.expanduser('~/recordings/*/status.jsonl')), key=os.path.getmtime)
    ips = {}
    if ses:
        with open(ses[-1]) as f:
            for line in f.readlines()[-400:]:
                try:
                    st = json.loads(line)
                    ips[st['node']] = st['ip']
                except (ValueError, KeyError):
                    pass
    return sorted({ip for n, ip in ips.items() if node in (0, n)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--node', type=int, required=True, help='номер вузла, 0 = усі')
    ap.add_argument('--dbm', type=float, required=True, help='потужність, дБм (2..21; 19.5 — максимум ESP32)')
    ap.add_argument('--ip', action='append', default=[], help='IP вузла (можна кілька разів); типово лише broadcast')
    ap.add_argument('--port', type=int, default=5006)
    ap.add_argument('--broadcast', default=None, help='типово x.y.z.255 мережі цього ПК')
    a = ap.parse_args()
    q = int(round(a.dbm * 4))
    q = max(8, min(84, q))
    msg = f'TDOA-SET {a.node} txp={q}'.encode()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind(('', 0))                         # Windows: без bind sendto на broadcast дає WinError 10022
    if a.broadcast is None:                 # Windows не шле на 255.255.255.255 — беремо broadcast своєї /24
        try:
            t = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            t.connect(('10.255.255.255', 1))
            a.broadcast = t.getsockname()[0].rsplit('.', 1)[0] + '.255'
            t.close()
        except OSError:
            a.broadcast = '255.255.255.255'
    dsts = [a.broadcast] + a.ip + node_ips(a.node)
    for _ in range(3):                      # UDP може загубитися — тричі
        for dst in dsts:
            try:
                s.sendto(msg, (dst, a.port))
            except OSError as e:
                print(f'  {dst}: {e}')
        time.sleep(0.2)
    print(f'sent "{msg.decode()}" ({q / 4:.2f} dBm) to {dsts}:{a.port}')


if __name__ == '__main__':
    main()
