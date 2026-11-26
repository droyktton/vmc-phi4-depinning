#!/usr/bin/env python3
"""h_d(lambda) on Voronoi disorder against the simple models: fits of the large-lambda tail
(pure power law, A/lambda + B, power law + B), local slope dln h_d/dln lambda, and the
Larkin branches lambda^(4/3) (lambda < delta) and 1/lambda (lambda >> delta).

  python3 scripts/voronoi_hd_model.py results/voronoi_pilot/voronoi_hd_lambda.txt --out results/voronoi_pilot
"""
import argparse, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('--out', default='.')
ap.add_argument('--huncorr', type=float, default=0.01386); ap.add_argument('--lmin', type=float, default=16)
a = ap.parse_args()
d = [l.split() for l in open(a.table) if l[0] == 'v']
L = np.array([int(x[1]) for x in d]); lam = np.array([float(x[2]) for x in d])
h = np.array([float(x[4]) for x in d]); e = np.array([float(x[5]) for x in d])
delta = 2 ** 0.5
m = (lam >= a.lmin) & ~((L == 512) & np.isin(lam, lam[L == 1024]))
models = {
    'A λ^-a': (lambda x, A, p: A * x ** -p, (0.1, 0.5), lambda p: f'a={p[1]:.2f}'),
    'A/λ + B': (lambda x, A, B: A / x + B, (0.2, 0.01), lambda p: f'A={p[0]:.2f}, B={p[1]:.4f}'),
    'A λ^-a + B': (lambda x, A, p, B: A * x ** -p + B, (0.2, 1, 0.01), lambda p: f'a={p[1]:.2f}, B={p[2]:.4f}'),
}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for Lv, mk, col in ((512, 'o', '#2a5b86'), (1024, 's', '#b5651d')):
    k = L == Lv
    ax[0].errorbar(lam[k], h[k], e[k], fmt=mk, color=col, ms=5, label=f'Voronoi L={Lv}')
ax[0].axhline(a.huncorr, color='0.5', ls='--', lw=1, label='uncorrelated')
ax[0].axvline(delta, color='0.6', ls=':', lw=1); ax[0].text(delta * 1.05, 0.0105, 'δ=√2', color='0.4', fontsize=8)
xx = np.geomspace(a.lmin * 0.8, 400, 100)
lines = []
for (name, (f, p0, lab)), ls in zip(models.items(), ('-', '--', '-.')):
    p, c = curve_fit(f, lam[m], h[m], p0=p0, sigma=e[m], absolute_sigma=True, maxfev=20000)
    chi = np.sum(((h[m] - f(lam[m], *p)) / e[m]) ** 2); dof = m.sum() - len(p)
    ax[0].plot(xx, f(xx, *p), ls, color='k', lw=1, label=f'{name}: {lab(p)}  χ²/dof={chi:.0f}/{dof}')
    lines.append(f'{name}: {lab(p)} chi2={chi:.1f} dof={dof}')
# Larkin branch below the peak, anchored at lambda=1
x1 = np.geomspace(1, 1.6, 20); ax[0].plot(x1, h[(L == 512) & (lam == 1)][0] * x1 ** (4 / 3), color='#5a9e4b', lw=1.5, label='∝ λ^(4/3) (Larkin, λ<δ)')
ax[0].set_xscale('log', base=2); ax[0].set_yscale('log'); ax[0].set_xlabel('λ'); ax[0].set_ylabel('⟨h_d⟩')
ax[0].set_ylim(0.009, 0.04); ax[0].legend(fontsize=7); ax[0].set_title(f'Δ=0.3; fits over λ≥{a.lmin:g}', fontsize=9)
k = L == 512; o = np.argsort(lam[k]); x, y = lam[k][o], h[k][o]
ax[1].plot(np.sqrt(x[1:] * x[:-1]), np.log(y[1:] / y[:-1]) / np.log(x[1:] / x[:-1]), 'o-', color='#2a5b86', label='L=512')
k = L == 1024; o = np.argsort(lam[k]); x, y = lam[k][o], h[k][o]
ax[1].plot(np.sqrt(x[1:] * x[:-1]), np.log(y[1:] / y[:-1]) / np.log(x[1:] / x[:-1]), 's-', color='#b5651d', label='L=1024')
for v, lab in ((4 / 3, '+4/3'), (0, ''), (-1, '−1')):
    ax[1].axhline(v, color='0.6', ls=':', lw=1)
    if lab: ax[1].text(0.6, v + 0.04, lab, color='0.4', fontsize=8)
ax[1].axvline(delta, color='0.6', ls=':', lw=1)
ax[1].set_xscale('log', base=2); ax[1].set_xlabel('λ'); ax[1].set_ylabel('d ln h_d / d ln λ'); ax[1].legend(fontsize=8)
ax[1].set_ylim(-1.2, 1.5)
fig.tight_layout(); os.makedirs(a.out, exist_ok=True); fig.savefig(os.path.join(a.out, 'voronoi_hd_model.png'), dpi=110)
open(os.path.join(a.out, 'voronoi_hd_model.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
