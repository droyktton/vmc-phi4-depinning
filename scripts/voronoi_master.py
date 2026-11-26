#!/usr/bin/env python3
"""Master curve for h_d(Delta, lambda) on Voronoi disorder (L = 512, c = 2), after the grain-anisotropy formula
    H_d = DK/(pi mu0 Ms) min(1, delta/lambda) [kappa/(1+kappa)]^(1/3),   kappa = DK/(2K) min[(lambda/delta)^4, 1].
In phi^4 units DK -> Delta, K -> 1 (R0) and mu0 Ms -> the field coupling, so
    h_d = C Delta min(1, d/lambda) [kappa/(1+kappa)]^(1/3),   kappa = k Delta min[(lambda/d)^4, 1],
with C, k and the length d (nominally the wall width delta = sqrt(2c) = 2) fitted; also with d fixed to delta.
Master plot: y = h_d / (C Delta min(1, d/lambda)) against kappa, theory y = [kappa/(1+kappa)]^(1/3).

  python3 scripts/voronoi_master.py results/voronoi_c2/voronoi_hd_delta.txt --out results/voronoi_c2
"""
import argparse, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('--out', default='.'); ap.add_argument('--L', type=int, default=512)
ap.add_argument('--delta', type=float, default=2.0)
a = ap.parse_args()
t = np.loadtxt(a.table); t = t[(t[:, 1] == a.L) & (t[:, 2] > 0)]
D, lam, h, e = t[:, 0], t[:, 2], t[:, 4], t[:, 5]
er = np.maximum(e / h, 0.03)          # relative error, floor 3% (few seeds)

def model(p, D, lam):
    C, k, d = p
    kap = k * D * np.minimum((lam / d) ** 4, 1.0)
    return C * D * np.minimum(1.0, d / lam) * (kap / (1 + kap)) ** (1 / 3), kap

def fit(fixd=None):
    f = lambda q: (np.log(model((q[0], q[1], fixd if fixd else q[2]), D, lam)[0]) - np.log(h)) / er
    p0 = [0.3, 10.0] + ([] if fixd else [a.delta])
    r = least_squares(f, p0, bounds=([1e-4, 1e-3] + ([] if fixd else [0.1]), [10, 1e5] + ([] if fixd else [100])), x_scale='jac')
    p = list(r.x) + ([fixd] if fixd else [])
    J = r.jac; cov = np.linalg.pinv(J.T @ J); err = list(np.sqrt(np.diag(cov))) + ([0] if fixd else [])
    return np.array(p), np.array(err), np.sum(r.fun ** 2), len(h) - len(r.x)

cols = {0.8: '#c0392b', 0.5: '#e67e22', 0.3: '#2a5b86', 0.2: '#5a9e4b', 0.1: '#b5651d', 0.05: '#8e44ad'}
fits = [('d free', fit()), (f'd = δ = {a.delta:g}', fit(a.delta))]
lines = []
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
for row, (name, (p, pe, chi, dof)) in enumerate(fits):
    lines.append(f'{name}: C={p[0]:.4f}±{pe[0]:.4f} k={p[1]:.3g}±{pe[1]:.2g} d={p[2]:.3f}±{pe[2]:.3f} chi2={chi:.0f} dof={dof}')
    m, kap = model(p, D, lam)
    y = h / (p[0] * D * np.minimum(1, p[2] / lam))
    for Dv in sorted(set(D), reverse=True):
        s = (D == Dv); o = np.argsort(lam[s])
        ax[row, 0].errorbar(kap[s][o], y[s][o], (y * e / h)[s][o], fmt='o', color=cols.get(Dv, 'k'), ms=4,
                            mfc=['none' if l > p[2] else cols.get(Dv, 'k') for l in lam[s][o]][0], label=f'Δ={Dv:g}')
        # mark lambda > d with open symbols
        big = lam[s][o] > p[2]
        ax[row, 0].plot(kap[s][o][big], y[s][o][big], 'o', mfc='white', color=cols.get(Dv, 'k'), ms=4)
        ax[row, 1].plot(lam[s][o], h[s][o] / Dv ** (4 / 3), 'o', color=cols.get(Dv, 'k'), ms=4, label=f'Δ={Dv:g}')
        xx = np.geomspace(0.8, 40, 200); ax[row, 1].plot(xx, model(p, Dv, xx)[0] / Dv ** (4 / 3), '-', color=cols.get(Dv, 'k'), lw=1)
    kk = np.geomspace(kap.min() / 2, kap.max() * 2, 200)
    ax[row, 0].plot(kk, (kk / (1 + kk)) ** (1 / 3), 'k-', lw=1, label='[κ/(1+κ)]^{1/3}')
    ax[row, 0].set_xscale('log'); ax[row, 0].set_yscale('log'); ax[row, 0].set_xlabel('κ = k Δ min[(λ/d)⁴, 1]')
    ax[row, 0].set_ylabel('h_d / [C Δ min(1, d/λ)]'); ax[row, 0].legend(fontsize=7)
    ax[row, 0].set_title(f'{name}: C={p[0]:.3f}, k={p[1]:.3g}, d={p[2]:.2f}; χ²/dof={chi:.0f}/{dof}  (open: λ>d)', fontsize=9)
    ax[row, 1].set_xscale('log', base=2); ax[row, 1].set_yscale('log'); ax[row, 1].set_xlabel('λ'); ax[row, 1].set_ylabel('h_d / Δ^{4/3}')
    ax[row, 1].set_title('data (points) and the fitted formula (lines)', fontsize=9)
fig.suptitle(f'Voronoi, c=2, L={a.L}: master curve after H_d = C Δ min(1,d/λ) [κ/(1+κ)]^(1/3)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_master.png'), dpi=110)
open(os.path.join(a.out, 'voronoi_master.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
