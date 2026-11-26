# Voronoi disorder: h_d(Δ, λ, c) — status (on stand-by since 2026-11-26)

Method and code in [docs/voronoi.md](../../docs/voronoi.md); runs in [cluster/voronoi_rocks](../../cluster/voronoi_rocks/README.md).
Force-driven bisection, `--ly-k 1`, 5 seeds (3 at c = 4). δ = √(2c) is the wall width.

| figure / table | content |
|---|---|
| `voronoi_hd_delta.*` | h_d(λ) at c = 2, Δ = 0.05–0.8, L = 512, 1024, 2048 (each L normalised by h_d^u at the same L) |
| `voronoi_master_emp.*` | local Δ exponent, h_d/h_d^u against λ/δ, tail against λΔ |
| `voronoi_master.*` | fit of the grain formula H_d ∝ ΔK min(1, δ/λ) [κ/(1+κ)]^{1/3}: it does not fit (χ²/dof ≥ 30) |
| `voronoi_c_compare.*` | Δ = 0.3, c = 1, 2, 4 |

**Findings**
- h_d has a broad peak at λ/δ ≈ 2–3, at the same λ for every Δ: it is geometric, not the Larkin → strong-pinning crossover.
- At fixed c, h_d ∝ Δ^1.25 for λ ≲ 4δ (also uncorrelated), and h_d/h_d^u collapses over Δ within 2–5 % up to the peak.
- **h_d(λ/δ) does not depend on c** (c = 1, 2, 4) for λ/δ ≳ 0.7: x → x/√c maps c to 1 in the continuum. Only the lattice breaks it, so h_d^u depends on c (0.0136, 0.0091, 0.0056 at Δ = 0.3). The master curve is Φ(Δ, λ/δ); h_d/h_d^u is fine only at fixed c.
- Rise (λ < δ): local slope ≈ 0.8 at c = 2, ≈ 1.1 at λ/δ ≈ 0.5–0.7 at c = 4. λ^{4/3} not established.
- Tail: the deviation from the Δ → 0 curve grows with λΔ (≳ 5). Δ = 0.8: plateau h_d ≈ 0.04 for λ = 32–128, the same at L = 1024 and 2048 (∝ Δ λ⁰; edge pinning ~ (σ/δ)Δ is c-independent). Δ = 0.1: still decaying, slope −0.48 (32→64), −0.67 (64→128) at L = 2048, with finite-size effects at λ = 32 of −8 % from L = 512 to 1024 and −6 % to 2048.
- The wall sits in low-r cells and runs more and more along cell edges as λ grows (edge enrichment 1 → 7 from λ = 4 to 128; `results/voronoi_pilot`).

**Open**: Δ = 0.1 tail (1/λ or plateau?): c = 1/2 is equivalent to doubling L and λ in units of δ; the quasi-static pilot; discussion with Vincent (micromagnetic Voronoi grains).
