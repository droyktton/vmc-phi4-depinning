#!/usr/bin/env python3
"""h_d(lambda) on Voronoi disorder for several Delta (c=2 sweep, data/hdD/D<Delta>/L<L>/{u,v<lambda>}/hd_summary.csv).
Left: <h_d> vs lambda, one curve per Delta (uncorrelated at the left edge, open symbol). Middle: h_d/h_d(uncorr)
vs lambda, each L normalised by h_d^u at the same L (o 512, s 1024, ^ 2048). Right: h_d/Delta^(4/3) vs lambda*Delta (the strong-pinning estimate puts the peak at lambda* ~ c/Delta).

  python3 scripts/voronoi_hd_delta.py data/voronoi_c2/hdD --out results/voronoi_c2
"""
import argparse, glob, os, re, csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('datadir'); ap.add_argument('--out', default='.'); ap.add_argument('--c', type=float, default=2.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rows = []
for f in glob.glob(os.path.join(a.datadir, 'D*/L*/*/hd_summary.csv')):
    if not re.search(r'/L\d+/', f): continue  # e.g. L512k2: reruns in a taller box, compared separately
    D = float(re.search(r'/D([0-9.]+)/', f).group(1)); L = int(re.search(r'/L(\d+)/', f).group(1)); c = f.split('/')[-2]
    hd = {}
    for r in csv.DictReader(open(f)):
        if r['h_d']: hd[r['seed']] = float(r['h_d'])
    if not hd: continue
    v = np.array(list(hd.values()))
    rows.append((D, L, 0.0 if c == 'u' else float(c[1:]), len(v), v.mean(), v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else np.nan))
rows.sort()
with open(os.path.join(a.out, 'voronoi_hd_delta.txt'), 'w') as fo:
    fo.write(f'# c={a.c}; lambda=0: uncorrelated\n# Delta L lambda nseeds <h_d> sem\n')
    for r in rows: fo.write('%g %d %g %d %.6f %.6f\n' % r)
cols = {0.8: '#c0392b', 0.5: '#e67e22', 0.3: '#2a5b86', 0.2: '#5a9e4b', 0.1: '#b5651d', 0.05: '#8e44ad'}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
delta = (2 * a.c) ** .5
for D in sorted({r[0] for r in rows}, reverse=True):
    col = cols.get(D, 'k')
    u = {r[1]: r[4] for r in rows if r[0] == D and r[2] == 0}
    for L, mk in ((512, 'o'), (1024, 's'), (2048, '^')):
        rr = [r for r in rows if r[0] == D and r[1] == L and r[2] > 0]
        if not rr: continue
        hu = u.get(L, u.get(512, np.nan))   # h_d^u at the same L (all L have it now)
        x = np.array([r[2] for r in rr]); y = np.array([r[4] for r in rr]); e = np.nan_to_num(np.array([r[5] for r in rr]))
        lab = f'Δ={D:g}' + (f' L={L}' if L != 512 else '')
        ax[0].errorbar(x, y, e, fmt=mk + '-', color=col, ms=4, lw=1, label=lab)
        ax[1].errorbar(x, y / hu, e / hu, fmt=mk + '-', color=col, ms=4, lw=1, label=lab)
        ax[2].errorbar(x * D, y / D ** (4 / 3), e / D ** (4 / 3), fmt=mk + '-', color=col, ms=4, lw=1, label=lab)
    for L, mk in ((512, 'o'), (1024, 's'), (2048, '^')):
        if L in u: ax[0].plot(0.6, u[L], mk, mfc='none', color=col, ms=4)
for k in (0, 1):
    ax[k].axvline(delta, color='0.6', ls=':', lw=1)
ax[0].text(delta * 1.05, ax[0].get_ylim()[0] * 1.1 if ax[0].get_ylim()[0] > 0 else 1e-3, f'δ={delta:.2f}', color='0.4', fontsize=8)
ax[0].set_yscale('log'); ax[0].set_xscale('log', base=2); ax[0].set_xlabel('λ  (open: uncorrelated)'); ax[0].set_ylabel('⟨h_d⟩')
ax[1].set_xscale('log', base=2); ax[1].set_xlabel('λ'); ax[1].set_ylabel('h_d / h_d(uncorrelated)'); ax[1].axhline(1, color='0.6', ls=':')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('λ Δ'); ax[2].set_ylabel('h_d / Δ^{4/3}')
for x_ in ax: x_.legend(fontsize=7)
fig.suptitle(f'Voronoi disorder, c={a.c:g} (δ={delta:.2f}); seeds per point in voronoi_hd_delta.txt', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_hd_delta.png'), dpi=110)
print(open(os.path.join(a.out, 'voronoi_hd_delta.txt')).read())
