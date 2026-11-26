#!/usr/bin/env python3
"""h_d against the Voronoi cell size lambda (force-driven bisection, flat wall).

Reads <hdlam>/L<L>/v<lambda>/hd_summary.csv (the lambda sweep) and, if given,
<force>/{u,v<lambda>,b<lambda>}/hd_summary.csv (the pilot, L = 512); duplicate
seeds are counted once. Plots <h_d> +- sem against lambda (log axis), with the
uncorrelated value and the wall width delta = sqrt(2) marked.

  python3 scripts/voronoi_hd_curve.py data/voronoi_pilot/hdlam --force data/voronoi_pilot/force --out results/voronoi_pilot
"""
import argparse, csv, glob, os, re
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('hdlam'); ap.add_argument('--force', default=None)
ap.add_argument('--out', default='.'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


def load(f):
    d = {}
    for r in csv.DictReader(open(f)):
        if r['h_d']: d[int(r['seed'])] = float(r['h_d'])
    return np.array(list(d.values()))


data = {}  # (kind, L) -> {lambda: values}
for f in glob.glob(os.path.join(a.hdlam, 'L*', 'v*', 'hd_summary.csv')):
    L = int(re.search(r'L(\d+)', f).group(1)); lam = float(re.search(r'/v([\d.]+)/', f).group(1))
    data.setdefault(('v', L), {}).setdefault(lam, []).extend(load(f))
hu = None
if a.force:
    for f in glob.glob(os.path.join(a.force, '*', 'hd_summary.csv')):
        c = os.path.basename(os.path.dirname(f))
        if c == 'u': hu = load(f); continue
        data.setdefault((c[0], 512), {}).setdefault(float(c[1:]), []).extend(load(f))

fig, ax = plt.subplots(figsize=(6.4, 4.4))
style = {('v', 512): ('#2a5b86', 'o', 'Voronoi, L = 512'), ('v', 1024): ('#2a5b86', 's', 'Voronoi, L = 1024'),
         ('b', 512): ('#b5651d', '^', 'square blocks, L = 512')}
rows = []
for key in sorted(data):
    col, mk, lab = style.get(key, ('k', 'x', str(key)))
    lams = sorted(data[key]); m = [np.mean(data[key][l]) for l in lams]
    e = [np.std(data[key][l]) / max(len(data[key][l]), 1) ** 0.5 for l in lams]
    ax.errorbar(lams, m, e, fmt=mk + ('-' if key[0] == 'v' else '--'), color=col, mfc='white' if key[1] == 1024 else col,
                label=lab, ms=6, capsize=2, alpha=0.9)
    rows += [(key[0], key[1], l, len(data[key][l]), mm, ee) for l, mm, ee in zip(lams, m, e)]
if hu is not None:
    ax.axhline(hu.mean(), color='0.5', ls=':', label='uncorrelated')
ax.axvline(np.sqrt(2), color='0.7', lw=0.8); ax.text(np.sqrt(2) * 1.05, ax.get_ylim()[0] * 1.02 + 0.0005, 'δ = √2', color='0.5', fontsize=8)
ax.set_xscale('log', base=2); ax.set_xlabel('λ (mean Voronoi cell spacing)'); ax.set_ylabel('⟨h_d⟩')
ax.set_title('Δ = 0.3, flat wall, force-driven bisection', fontsize=10); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_hd_lambda.png'), dpi=110)
with open(os.path.join(a.out, 'voronoi_hd_lambda.txt'), 'w') as f:
    f.write('# kind L lambda nseeds <h_d> sem\n')
    for r in rows: f.write('%s %d %g %d %.5f %.5f\n' % r)
print(open(os.path.join(a.out, 'voronoi_hd_lambda.txt')).read())
