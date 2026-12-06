"""Локалізація окремих оплесків (тест напрямку/координат без дрона).

Для кожного оплеску, знайденого на опорному вузлі, шукає той самий оплеск на інших вузлах,
визначає точний фронт (як calibrate.py), віднімає offsets_us із site.json і знаходить точку
(x, y[, z]) з найменшою нев'язкою TDOA пошуком по сітці.

  python locate_claps.py <сесія> [--site site.json] [--t-from 30] [--t-to 120] [--z 0.0]

Вивід: час оплеску, координати, нев'язка (мкс), який вузол почув першим.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tdoa_common import load_json, list_tracks, site_positions                  # noqa: E402
from analyze import Track, speed_of_sound                   # noqa: E402
import calibrate as C                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session')
    ap.add_argument('--site', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site.json'))
    ap.add_argument('--ref', type=int, default=None)
    ap.add_argument('--t-from', type=float, default=None)
    ap.add_argument('--t-to', type=float, default=None)
    ap.add_argument('--thr-db', type=float, default=20.0)
    ap.add_argument('--z', type=float, default=None, help='фіксована висота оплеску, м (типово шукати 0..1.5 м)')
    ap.add_argument('--margin', type=float, default=1.5, help='наскільки за межі вузлів шукати, м')
    ap.add_argument('--step', type=float, default=0.02, help='крок сітки, м')
    ap.add_argument('--max-res', type=float, default=100.0, help='макс. нев\'язка, мкс, щоб показати фікс')
    args = ap.parse_args()

    site = load_json(args.site, {})
    c = speed_of_sound(site.get('temperature_c', 15.0))
    pos = site_positions(site)
    offs = {int(k): float(v) for k, v in site.get('offsets_us', {}).items()}

    tracks = {}
    for node, part, wav, csvp in list_tracks(args.session):
        tracks.setdefault(node, []).append(Track(node, part, wav, csvp, (100, 20000)))
    nodes = [n for n in sorted(tracks) if n in pos]
    if len(nodes) < 3:
        sys.exit('Need >= 3 nodes with positions in site.json')
    ref = args.ref if args.ref is not None else nodes[0]
    t_start = min(sg.t_lo for tr in tracks[ref] for sg in tr.segs)

    claps = {n: np.array(sorted(t for tr in tracks[n] for t in C.detect_claps(tr, args.thr_db))) for n in nodes}
    lo = t_start + (args.t_from if args.t_from is not None else -1e9) * 1e6
    hi = t_start + (args.t_to if args.t_to is not None else 1e9) * 1e6
    ref_claps = [t for t in claps[ref] if lo <= t <= hi]

    P = np.array([pos[n] for n in nodes])
    span = np.max(np.linalg.norm(P[:, None] - P[None], axis=2))
    max_geo = span / c * 1e6 + 300.0           # допуск на геометрію + шум, мкс

    xs = np.arange(P[:, 0].min() - args.margin, P[:, 0].max() + args.margin + 1e-9, args.step)
    ys = np.arange(P[:, 1].min() - args.margin, P[:, 1].max() + args.margin + 1e-9, args.step)
    zs = [args.z] if args.z is not None else list(np.arange(0.0, 1.51, 0.1))
    G = np.array(np.meshgrid(xs, ys, zs, indexing='ij')).reshape(3, -1).T
    D = np.linalg.norm(G[:, None, :] - P[None, :, :], axis=2) / c * 1e6     # мкс, [точки, вузли]

    print(f'Session: {args.session}  ref node{ref}  c={c:.1f} m/s  offsets {offs}')
    print(f'{"t, s":>7}  {"x, m":>6} {"y, m":>6} {"z, m":>5}  {"res,us":>6}  first  TDOA vs node{ref} (us)')
    fixes = []
    for t in ref_claps:
        a = C.precise_onset(tracks[ref], t)
        if a is None:
            continue
        T = {ref: a - offs.get(ref, 0.0)}
        for n in nodes:
            if n == ref or not len(claps[n]):
                continue
            exp = t + offs.get(n, 0.0) - offs.get(ref, 0.0)
            j = int(np.argmin(np.abs(claps[n] - exp)))
            if abs(claps[n][j] - exp) > max_geo:
                continue
            b = C.precise_onset(tracks[n], claps[n][j])
            if b is None:
                continue
            tb = b - offs.get(n, 0.0)
            if abs((tb - T[ref]) - (claps[n][j] - offs.get(n, 0.0) - t + offs.get(ref, 0.0))) > C.FINE_TOL_US:
                continue
            T[n] = tb
        if len(T) < 3:
            continue
        idx = [nodes.index(n) for n in T]
        tv = np.array([T[n] for n in T]) - T[ref]
        R = tv[None, :] - D[:, idx]               # = t_emit (однаковий для всіх вузлів у правильній точці)
        R -= R.mean(axis=1, keepdims=True)
        rms = np.sqrt((R ** 2).mean(axis=1))
        k = int(np.argmin(rms))
        x, y, z = G[k]
        first = min(T, key=T.get)
        rel = '  '.join(f'n{n}{T[n] - T[ref]:+6.0f}' for n in T if n != ref)
        mark = '' if rms[k] <= args.max_res else '   (погано)'
        print(f'{(t - t_start) / 1e6:7.2f}  {x:6.2f} {y:6.2f} {z:5.2f}  {rms[k]:6.1f}  n{first}   {rel}{mark}')
        if rms[k] <= args.max_res and len(T) == len(nodes):
            fixes.append(((t - t_start) / 1e6, x, y, z, rms[k], first))
    print(f'\n{len(fixes)} good fixes (all nodes, res <= {args.max_res:.0f} us)')


if __name__ == '__main__':
    main()
