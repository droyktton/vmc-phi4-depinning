#!/usr/bin/env python3
"""Critical walls on Voronoi (or square-block) disorder: does the wall follow
the cell edges?

Reads force-driven runs of ./phi4vmc --dump-field, one directory per
condition (u: uncorrelated, v<lambda>: Voronoi of mean spacing lambda,
b<lambda>: square blocks lambda x lambda), each with
criticafield_h*_seed<s>.bin, out_seed<s>.txt (for Ly) and, for Voronoi,
criticardis_seed<s>.bin (the disorder map). For blocks the edges are the
block boundaries; for u every bond is an "edge".

Per condition:
  - h_d (mean, sd over seeds) from hd_summary.csv;
  - edge enrichment: the fraction of wall bonds (nearest-neighbour bonds
    across which phi changes sign) that are cell edges (r differs across
    them), over the same fraction for all bonds within +-band rows of the
    wall. 1: the wall ignores the cells; >1: it runs along their edges.
And a figure: the disorder map around the wall (seed 1) for each condition.

  python3 scripts/voronoi_wall.py data/voronoi_pilot/force --out results/voronoi_pilot
"""
import argparse, glob, os, re, csv
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('datadir'); ap.add_argument('--out', default='.')
ap.add_argument('--L', type=int, default=512); ap.add_argument('--band', type=int, default=64)
ap.add_argument('--conds', default='u,v4,v8,v16,v32,b4,b8,b16,b32')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def lam(c):
    return 1 if c == 'u' else int(c[1:])


def edges(c, r, Ly):
    """(horizontal, vertical) edge masks: bond (x,y)-(x+1,y) and (x,y)-(x,y+1)"""
    L = a.L
    if c[0] == 'v':
        return r != np.roll(r, -1, axis=1), np.vstack([r[1:] != r[:-1], np.zeros((1, L), bool)])
    b = lam(c)
    x = np.arange(L); y = np.arange(Ly)
    eh = np.broadcast_to(((x + 1) % b == 0)[None, :], (Ly, L))
    ev = np.broadcast_to(((y + 1) % b == 0)[:, None], (Ly, L)).copy(); ev[-1] = False
    return eh, ev


rows = []
fig, axs = None, None
conds = [c for c in a.conds.split(',') if os.path.isdir(os.path.join(a.datadir, c))]
fig, axs = plt.subplots(2, (len(conds) + 1) // 2, figsize=(3.2 * ((len(conds) + 1) // 2), 7.5), squeeze=False)
for k, c in enumerate(conds):
    d = os.path.join(a.datadir, c)
    hd = [float(r['h_d']) for r in csv.DictReader(open(os.path.join(d, 'hd_summary.csv'))) if r['h_d']]
    ratios = []
    for f in sorted(glob.glob(os.path.join(d, 'criticafield_h*_seed*.bin'))):
        s = int(re.search(r'seed(\d+)', f).group(1))
        Ly = int(re.search(r'Ly=(\d+)', open(os.path.join(d, f'out_seed{s}.txt')).read()).group(1))
        phi = np.fromfile(f, np.float32).reshape(Ly, a.L)
        pos = phi > 0
        wh = pos != np.roll(pos, -1, axis=1)
        wv = np.vstack([pos[1:] != pos[:-1], np.zeros((1, a.L), bool)])
        yw = np.nonzero(wh.any(1) | wv.any(1))[0]
        y0, y1 = max(yw.min() - a.band, 0), min(yw.max() + a.band, Ly - 1)
        sl = slice(y0, y1 + 1)
        if c == 'u':
            ratios.append(1.0); r = None
        else:
            rf = os.path.join(d, f'criticardis_seed{s}.bin')
            r = np.fromfile(rf, np.float32).reshape(Ly, a.L) if c[0] == 'v' else None
            eh, ev = edges(c, r, Ly)
            fw = (np.sum(wh[sl] & eh[sl]) + np.sum(wv[sl] & ev[sl])) / (wh[sl].sum() + wv[sl].sum())
            fa = (eh[sl].sum() + ev[sl].sum()) / (2.0 * eh[sl].size)
            ratios.append(fw / fa)
        if s == 1:
            ax = axs[k % 2, k // 2]
            ym = int(np.median(yw)); lo, hi = max(ym - a.L // 2, 0), min(ym + a.L // 2, Ly)
            if r is not None:
                ax.imshow(r[lo:hi], origin='lower', cmap='RdBu', interpolation='nearest', extent=(0, a.L, lo, hi))
            elif c[0] == 'b':
                ax.imshow(np.zeros((1, 1)), cmap='Greys', extent=(0, a.L, lo, hi))
                b = lam(c)
                for xx in range(0, a.L, b): ax.axvline(xx, color='0.85', lw=0.3)
                for yy in range((lo // b) * b, hi, b): ax.axhline(yy, color='0.85', lw=0.3)
            ax.contour(np.arange(a.L), np.arange(lo, hi), phi[lo:hi], [0], colors='k', linewidths=0.8)
            ax.set_title(f'{c}: h_d={hd[0] if hd else float("nan"):.4f}', fontsize=9)
            ax.set_xticks([]); ax.set_aspect('equal')
    rows.append((c, lam(c), len(hd), np.mean(hd), np.std(hd), np.mean(ratios), np.std(ratios) / max(len(ratios), 1) ** 0.5))
for k in range(len(conds), axs.size):
    axs.flat[k].axis('off')
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_walls.png'), dpi=90)

with open(os.path.join(a.out, 'voronoi_force.txt'), 'w') as f:
    f.write(f'# L={a.L}; edge enrichment = (fraction of wall bonds on cell edges)/(fraction of all bonds), +-{a.band} rows\n')
    f.write('# cond lambda nseeds <h_d> sd(h_d) enrichment err\n')
    for r in rows:
        f.write('%s %d %d %.5f %.5f %.3f %.3f\n' % r)
print(open(os.path.join(a.out, 'voronoi_force.txt')).read())

# h_d against lambda
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for kind, col, lab in (('v', '#2a5b86', 'Voronoi'), ('b', '#b5651d', 'square blocks')):
    rr = [r for r in rows if r[0][0] == kind]
    if rr:
        ax[0].errorbar([r[1] for r in rr], [r[3] for r in rr], [r[4] / r[2] ** 0.5 for r in rr], fmt='o-', color=col, label=lab)
        ax[1].errorbar([r[1] for r in rr], [r[5] for r in rr], [r[6] for r in rr], fmt='o-', color=col, label=lab)
u = [r for r in rows if r[0] == 'u']
if u:
    ax[0].axhline(u[0][3], color='0.5', ls='--', label='uncorrelated')
ax[0].set_xscale('log', base=2); ax[1].set_xscale('log', base=2)
ax[0].set_xlabel('λ'); ax[0].set_ylabel('⟨h_d⟩'); ax[1].set_xlabel('λ'); ax[1].set_ylabel('edge enrichment')
ax[1].axhline(1, color='0.5', ls=':'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_hd.png'), dpi=90)
