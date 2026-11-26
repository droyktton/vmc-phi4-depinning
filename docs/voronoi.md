# Voronoi-cell disorder

With `--voronoi λ`, the disorder r(x,y) is constant over the Voronoi cells of a Poisson set of nodes of
density 1/λ², and uniform in [−Δ, Δ] from cell to cell. The cells play the role of grains. This is an
isotropic correlated disorder, unlike the square blocks `AX × AY`, whose edges are aligned with the lattice.
Mean cell area is λ², the same as an `AX = AY = λ` block.

The flag works in `main.cu` (h_d by bisection), `main_vd.cu` (quasi-static) and `main_vb.cu` (bubble).
It is a runtime flag, so one binary per Δ is enough. It needs `AX = AY = 1`.

## 1. Method

**Nodes** (`voronoi_disorder` in `misistema.h`) are generated on the fly by buckets, with no stored list:
- The buckets are B × B squares, with B = Lx/nbx and nbx = round(Lx/λ). They are periodic in x with period
  Lx and open in y. Coordinates are in the lab frame (box row + `row_offset`), so the conveyor of `main_vd`
  brings in fresh cells, consistent with the old ones.
- Each bucket holds n ~ Poisson(B²/λ²) nodes. The count, the positions and the value r of each node come from
  a Philox stream keyed by the bucket and the disorder seed. A salt makes it independent of `site_disorder`.

**Nearest node.** A site takes the r of its nearest node. The search is exact:
- buckets are visited in square rings of Chebyshev radius k around the site's bucket;
- the search stops once the best distance is ≤ k·B + (distance from the site to the edge of its own bucket),
  which bounds every node not visited yet;
- empty buckets are no problem;
- distances in x use the minimum image.

**Cache.** The search runs once, not every sweep:
- `System::set_voronoi(λ)` tabulates r for the whole box into `d_rcache`;
- the kernels read r through `Drive::disorder`, which uses the cache if there is one and `site_disorder`
  otherwise;
- `shift_rows` and `set_row_offset` refill the cache.

Without the flag the pointer is null and every output is unchanged, bit for bit.

## 2. Usage and outputs

```
./phi4vmc     L h_low h_high tol seed [--ly-k 1] [--dump-field] --voronoi λ
./phi4vmc_vd  L Ly H0 h_u dW nsteps seed --reflect-y [--components] [--dump-every k] --voronoi λ
./phi4vmc_vb  L H0 h_u dA nsteps seed [...] --voronoi λ
python3 scripts/run_batch.py ... --voronoi λ
```

- **`main.cu`:** with `--dump-field` it also writes the disorder map `criticardis_seed<s>.bin` (float32,
  Lx·Ly, the same layout as `criticafield`).
- **`main_vd.cu`:** at each `--dump-every` it also writes `vddis_step<k>_seed<s>.bin`.
- `logfile.dat` records `voronoi_lambda` and the bucket side.
- `System::dump_disorder(file)` writes r of the box for any disorder; for the uncorrelated disorder it
  tabulates `site_disorder`.

**`scripts/voronoi_wall.py`.** It reads one directory per condition: `u` (uncorrelated), `v<λ>` (Voronoi) or
`b<λ>` (blocks). It gives:
- ⟨h_d⟩;
- the **edge enrichment**: the fraction of wall bonds that lie on a cell edge, divided by the fraction of all
  bonds near the wall that do. A value of 1 means the wall ignores the cells; above 1 it runs along their edges;
- maps of the disorder with the critical wall on top.

## 3. Validation

**`tests/voronoi_test.cu`** (`make voronoi_test`), at L = 256 and λ = 1, 4, 8, 32:
- the ring search with early stop gives the same node as a brute-force scan of all buckets within many rings,
  for every site: 0 differences;
- a box shifted by 96 rows holds the same disorder as the same rows of a taller box: 0 differences;
- the interior cells have ⟨A⟩/λ² = 0.96–1.00 and Var(A)/⟨A⟩² = 0.27–0.29, against 0.280 for Poisson–Voronoi
  in 2D. At λ = 32 there are too few cells to tell. At λ = 1 a quarter of the nodes own no site, so the cells
  are larger.

**Bit-exact.** Without the flag, `main` and `main_vd` give the same output as `main` a8a0fba at Δ = 0.3 and
1.0: the md5 of `vd_seed1.dat`, h_d and stdout.

**Cost.** One sweep costs the same with the cache as with `site_disorder`. At L = 256 the bisection took 5.0 s
with Voronoi and 6.1 s without.
