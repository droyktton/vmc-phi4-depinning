#!/usr/bin/env python3
"""Empirical master curve for h_d(Delta, lambda) on Voronoi disorder.

  (a) local Delta exponent b(lambda): fit h_d = A(lambda) Delta^b at each lambda (c = 2, L = 512);
  (b) y = h_d / h_d^u(Delta) against lambda/delta (delta = sqrt(2c) the wall width), c = 2 for all Delta,
      plus the c = 1, Delta = 0.3 series as a check of the lambda/delta scaling;
  (c) tail: y / F(lambda/delta) against lambda Delta^x, with F the Delta -> 0 core, x chosen to
      minimise the spread for lambda >= lam_tail.

  python3 scripts/voronoi_master_emp.py results/voronoi_c2/voronoi_hd_delta.txt \
      --c1 results/voronoi_pilot/voronoi_hd_lambda.txt --out results/voronoi_c2
"""
import argparse, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('--c1'); ap.add_argument('--out', default='.')
ap.add_argument('--L', type=int, default=512); ap.add_argument('--hu-c1', type=float, default=0.0135938)  # c=1, D=0.3, L=512
ap.add_argument('--lam-tail', type=float, default=8)
ap.add_argument('--c4', help='dir with <u,v<lambda>>/hd_summary.csv for c = 4 (delta = 2 sqrt 2)')
a = ap.parse_args()
cols = {0.8: '#c0392b', 0.5: '#e67e22', 0.3: '#2a5b86', 0.2: '#5a9e4b', 0.1: '#b5651d', 0.05: '#8e44ad'}
T = np.loadtxt(a.table)
t = T[T[:, 1] == a.L]
Ds = sorted(set(t[:, 0]), reverse=True)
hu = {D: t[(t[:, 0] == D) & (t[:, 2] == 0), 4][0] for D in Ds}
dl2 = 2.0  # delta at c = 2
lams = sorted(set(t[t[:, 2] > 0, 2]))
out = []

# (a) local Delta exponent
b = []
for l in [0] + lams:
    s = t[:, 2] == l
    x, y, e = np.log(t[s, 0]), np.log(t[s, 4]), t[s, 5] / t[s, 4]
    w = 1 / np.maximum(e, 0.02) ** 2
    p, cov = np.polyfit(x, y, 1, w=np.sqrt(w), cov='unscaled')
    b.append((l, p[0], np.sqrt(cov[0, 0])))
    # same without Delta = 0.8
    s2 = s & (t[:, 0] < 0.7)
    p2 = np.polyfit(np.log(t[s2, 0]), np.log(t[s2, 4]), 1, w=1 / np.maximum(t[s2, 5] / t[s2, 4], 0.02))
    b[-1] = b[-1] + (p2[0],)
out.append('# (a) h_d ~ Delta^b at fixed lambda (lambda=0: uncorrelated); b(all Delta) err  b(Delta<=0.5)')
out += ['%5g %.3f %.3f %.3f' % r for r in b]

# (b) ratio and spread
out.append('# (b) y = h_d/h_d^u(Delta): lambda/delta, mean, spread (sd/mean) over Delta (all; Delta<=0.5)')
core = {}
for l in lams:
    s = t[:, 2] == l
    y = np.array([t[s & (t[:, 0] == D), 4][0] / hu[D] for D in Ds])
    out.append('%6.2f %.3f %.3f %.3f' % (l / dl2, y.mean(), y.std() / y.mean(), y[1:].std() / y[1:].mean()))
    core[l] = y[-2:].mean()   # Delta = 0.05, 0.1: the Delta -> 0 core F(lambda/delta)

# (c) tail scaling variable lambda Delta^x
def spread(x):
    pts = []
    for D in Ds:
        for l in lams:
            if l >= a.lam_tail:
                r = t[(t[:, 0] == D) & (t[:, 2] == l), 4][0] / hu[D] / core[l]
                pts.append((np.log(l * D ** x), np.log(r)))
    pts = np.array(pts[np.argsort([p[0] for p in pts])] if False else sorted(pts))
    # spread = residual of a smooth (quadratic) fit of log r vs log(lambda Delta^x)
    p = np.polyfit(pts[:, 0], pts[:, 1], 2)
    return np.sqrt(np.mean((np.polyval(p, pts[:, 0]) - pts[:, 1]) ** 2))
xs = np.linspace(-1, 3, 81); sp = [spread(x) for x in xs]; xbest = xs[int(np.argmin(sp))]
out.append(f'# (c) tail lambda>={a.lam_tail:g}: best x in lambda*Delta^x = {xbest:.2f}, rms residual {min(sp):.3f} (x=0: {spread(0):.3f}, x=1: {spread(1):.3f})')

fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
A = ax[0, 0]; bb = np.array(b)
A.errorbar(np.maximum(bb[:, 0], 0.5), bb[:, 1], bb[:, 2], fmt='o-', color='#2a5b86', label='all Δ')
A.plot(np.maximum(bb[:, 0], 0.5), bb[:, 3], 's--', color='#b5651d', ms=4, label='Δ ≤ 0.5')
A.axhline(4 / 3, color='0.5', ls=':', label='4/3 (Larkin)'); A.axhline(1, color='0.5', ls='--', lw=0.8, label='1 (strong)')
A.set_xscale('log', base=2); A.set_xlabel('λ  (0.5 = uncorrelated)'); A.set_ylabel('b:  h_d ∝ Δ^b at fixed λ'); A.legend(fontsize=8)
A.set_title('(a) local Δ exponent, c = 2, L = %d' % a.L, fontsize=9)
for D in Ds:
    s = (t[:, 0] == D) & (t[:, 2] > 0); o = np.argsort(t[s, 2])
    ax[0, 1].errorbar(t[s, 2][o] / dl2, t[s, 4][o] / hu[D], t[s, 5][o] / hu[D], fmt='o-', ms=4, lw=0.8, color=cols[D], label=f'Δ={D:g}')
    r = t[s, 4][o] / hu[D] / np.array([core[l] for l in t[s, 2][o]])
    m = t[s, 2][o] >= 2
    ax[1, 0].plot(t[s, 2][o][m] * D ** xbest, r[m], 'o-', ms=4, lw=0.8, color=cols[D], label=f'Δ={D:g}')
    ax[1, 1].plot(t[s, 2][o][m] * D, r[m], 'o-', ms=4, lw=0.8, color=cols[D], label=f'Δ={D:g}')
if a.c1:
    c1 = np.loadtxt(a.c1, dtype=str); c1 = c1[(c1[:, 0] == 'v') & (c1[:, 1] == str(a.L))].astype(object)
    l1 = c1[:, 2].astype(float); h1 = c1[:, 4].astype(float); e1 = c1[:, 5].astype(float)
    ax[0, 1].errorbar(l1 / np.sqrt(2), h1 / a.hu_c1, e1 / a.hu_c1, fmt='D--', ms=4, lw=0.8, mfc='white', color='k', label='c=1, Δ=0.3')
    k = 3.3 / (h1 / a.hu_c1).max()
    ax[0, 1].plot(l1 / np.sqrt(2), k * h1 / a.hu_c1, 'D:', ms=3, lw=0.8, color='0.5', label=f'c=1 ×{k:.2f}')
    out.append(f'# c=1, Delta=0.3: peak ratio {(h1 / a.hu_c1).max():.3f} at lambda/delta={l1[np.argmax(h1)] / np.sqrt(2):.2f}; scaled x{k:.2f} in the plot')
if a.c4:
    import glob, csv
    r4 = {}
    for f in glob.glob(os.path.join(a.c4, '*/hd_summary.csv')):
        c = f.split('/')[-2]; v = [float(r['h_d']) for r in csv.DictReader(open(f)) if r['h_d']]
        r4[0.0 if c == 'u' else float(c[1:])] = (np.mean(v), np.std(v, ddof=1) / len(v) ** .5)
    l4 = np.array(sorted(k for k in r4 if k > 0)); h4 = np.array([r4[k][0] for k in l4]); e4 = np.array([r4[k][1] for k in l4])
    ax[0, 1].errorbar(l4 / np.sqrt(8), h4 / r4[0][0], e4 / r4[0][0], fmt='^-', ms=5, lw=1, color='#1abc9c', label='c=4, Δ=0.3')
    sl = np.diff(np.log(h4)) / np.diff(np.log(l4))
    out.append('# c=4, Delta=0.3, L=512: h_d^u=%.5f; lambda/delta, h_d/h_d^u: ' % r4[0][0] + ' '.join('%.2f:%.2f' % (x / np.sqrt(8), y / r4[0][0]) for x, y in zip(l4, h4)))
    out.append('# c=4 local lambda slopes: ' + ' '.join('%g-%g:%+.2f' % (x0, x1, q) for x0, x1, q in zip(l4[:-1], l4[1:], sl)))
ax[0, 1].set_xscale('log', base=2); ax[0, 1].set_xlabel('λ/δ  (δ = √(2c))'); ax[0, 1].set_ylabel('h_d / h_d^u(Δ)')
ax[0, 1].legend(fontsize=7); ax[0, 1].set_title('(b) master curve F(λ/δ); c = 2 all Δ, c = 1 and c = 4 checks', fontsize=9)
for A, lab in ((ax[1, 0], f'λ Δ^{{{xbest:.2f}}}'), (ax[1, 1], 'λ Δ')):
    A.set_xscale('log'); A.axhline(1, color='0.5', ls=':'); A.set_xlabel(lab); A.set_ylabel('(h_d/h_d^u) / F₀(λ)')
    A.legend(fontsize=7)
ax[1, 0].set_title(f'(c) tail: ratio to the Δ→0 core F₀ (mean of Δ=0.05, 0.1); best x = {xbest:.2f}', fontsize=9)
ax[1, 1].set_title('(d) same against λΔ', fontsize=9)
fig.suptitle('Voronoi h_d: empirical master curve (c = 2, L = %d)' % a.L, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'voronoi_master_emp.png'), dpi=110)
open(os.path.join(a.out, 'voronoi_master_emp.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
