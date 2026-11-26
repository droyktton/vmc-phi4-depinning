#!/usr/bin/env python3
"""h_d(lambda) at Delta = 0.3, L = 512 for c = 1, 2, 4 (wall width delta = sqrt(2c) = 1.41, 2, 2.83).
Left: h_d vs lambda; middle: h_d/h_d^u vs lambda/delta; right: h_d vs lambda/delta.

  python3 scripts/voronoi_c_compare.py --c1 results/voronoi_pilot/voronoi_hd_lambda.txt \
      --c2 results/voronoi_c2/voronoi_hd_delta.txt --c4 data/voronoi_c2/hdD/c4/D0.3/L512 --out results/voronoi_c2
"""
import argparse, glob, csv, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--c1'); ap.add_argument('--c2'); ap.add_argument('--c4'); ap.add_argument('--out', default='.')
ap.add_argument('--hu-c1', type=float, default=0.0135938)
a = ap.parse_args()
S = {}
c1 = [l.split() for l in open(a.c1) if l[0] == 'v']
S[1] = {float(x[2]): (float(x[4]), float(x[5])) for x in c1 if x[1] == '512'}; S[1][0.0] = (a.hu_c1, 0)
t = np.loadtxt(a.c2); t = t[(t[:, 0] == 0.3) & (t[:, 1] == 512)]
S[2] = {r[2]: (r[4], r[5]) for r in t}
S[4] = {}
for f in glob.glob(os.path.join(a.c4, '*/hd_summary.csv')):
    c = f.split('/')[-2]; v = [float(r['h_d']) for r in csv.DictReader(open(f)) if r['h_d']]
    S[4][0.0 if c == 'u' else float(c[1:])] = (np.mean(v), np.std(v, ddof=1) / len(v) ** .5)
cols = {1: '#555555', 2: '#2a5b86', 4: '#1abc9c'}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
lines = ['# Delta=0.3, L=512: c lambda h_d sem h_d/h_d^u']
for c, d in S.items():
    dl = np.sqrt(2 * c); l = np.array(sorted(k for k in d if k > 0)); h = np.array([d[k][0] for k in l]); e = np.array([d[k][1] for k in l]); hu = d[0.0][0]
    lab = f'c={c} (δ={dl:.2f})'
    ax[0].errorbar(l, h, e, fmt='o-', ms=4, color=cols[c], label=lab); ax[0].plot(0.35, hu, 'o', mfc='none', color=cols[c])
    ax[1].errorbar(l / dl, h / hu, e / hu, fmt='o-', ms=4, color=cols[c], label=lab)
    ax[2].errorbar(l / dl, h, e, fmt='o-', ms=4, color=cols[c], label=lab)
    lines += ['%d %g %.5f %.5f %.3f' % (c, x, y, z, y / hu) for x, y, z in zip(l, h, e)]
for A in ax: A.set_xscale('log', base=2); A.legend(fontsize=8)
ax[0].set_xlabel('λ  (open: uncorrelated)'); ax[0].set_ylabel('h_d'); ax[0].set_yscale('log')
ax[1].set_xlabel('λ/δ'); ax[1].set_ylabel('h_d / h_d^u(c)'); ax[2].set_xlabel('λ/δ'); ax[2].set_ylabel('h_d'); ax[2].set_yscale('log')
fig.suptitle('Voronoi, Δ = 0.3, L = 512: dependence on the elastic constant c (c = 4 with MAXSWEEPS = 2e7, 3 seeds)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_c_compare.png'), dpi=110)
open(os.path.join(a.out, 'voronoi_c_compare.txt'), 'w').write('\n'.join(lines) + '\n')
