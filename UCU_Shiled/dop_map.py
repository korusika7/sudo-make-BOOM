#!/usr/bin/env python3
"""Карта очікуваної точності (HDOP/VDOP) для розстановки вузлів із site.json.

    python3 dop_map.py --alt 40 --extent 150 --sigma-us 20
    python3 dop_map.py --alt 40 --out dop.png

Показує очікувану σ горизонтальної та вертикальної похибки (м) на висоті --alt
за похибки вимірювання часу приходу --sigma-us на кожному вузлі.
Використовуйте, щоб вибрати розстановку перед виїздом: чим більша база і чим
вище піднято хоча б один вузол, тим краще VDOP.
"""
import argparse
import os

import numpy as np

from analyze import dop_at, speed_of_sound
from tdoa_common import load_json, site_positions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--site', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site.json'))
    ap.add_argument('--alt', type=float, default=40.0, help='висота дрона, м')
    ap.add_argument('--extent', type=float, default=150.0, help='напіврозмір карти від центру, м')
    ap.add_argument('--sigma-us', type=float, default=20.0, help='похибка часу приходу, мкс')
    ap.add_argument('--grid', type=int, default=121)
    ap.add_argument('--out', default='dop_map.png')
    args = ap.parse_args()

    site = load_json(args.site)
    c = speed_of_sound(site.get('temperature_c', 15.0))
    P = site_positions(site)
    pos = list(P.values())
    if len(pos) < 4:
        raise SystemExit('Потрібно щонайменше 4 вузли для 3D.')
    cen = np.mean(pos, axis=0)
    xs = cen[0] + np.linspace(-args.extent, args.extent, args.grid)
    ys = cen[1] + np.linspace(-args.extent, args.extent, args.grid)
    sig_m = args.sigma_us * 1e-6 * c
    H = np.zeros((len(ys), len(xs)))
    V = np.zeros_like(H)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            h, v = dop_at(np.array([x, y, args.alt]), pos, c)
            H[iy, ix], V[iy, ix] = h * sig_m, v * sig_m

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, M, name in ((axs[0], H, 'horizontal σ, m'), (axs[1], V, 'vertical σ, m')):
        M = np.clip(M, 0.01, 1000)
        im = ax.pcolormesh(xs, ys, M, norm=LogNorm(vmin=0.05, vmax=100), cmap='viridis_r', shading='auto')
        cs = ax.contour(xs, ys, M, levels=[0.5, 1, 2, 5, 10, 20], colors='w', linewidths=0.7)
        ax.clabel(cs, fmt='%g m', fontsize=8)
        for k, p in zip(P.keys(), pos):
            ax.plot(p[0], p[1], 'r^', ms=10)
            ax.annotate(f'{k} (z={p[2]:g})', p[:2], xytext=(5, 5), textcoords='offset points', color='r')
        ax.set_aspect('equal')
        ax.set_title(f'{name} @ alt {args.alt:g} m, σt = {args.sigma_us:g} µs')
        ax.set_xlabel('x (east), m')
        ax.set_ylabel('y (north), m')
        plt.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f'Saved {args.out}')
    print(f'At array centre: horizontal σ ≈ {H[len(ys)//2, len(xs)//2]:.2f} m, '
          f'vertical σ ≈ {V[len(ys)//2, len(xs)//2]:.2f} m')


if __name__ == '__main__':
    main()
