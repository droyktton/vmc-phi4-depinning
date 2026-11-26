#!/bin/bash
# Voronoi Delta sweep binaries: c = 2 (wall width 2, negligible Peierls pinning), Delta = 0.3, 0.2, 0.1, 0.05.
# One binary for compute-6-2 (TITAN X, sm_52) and compute-6-4/6-5 (RTX 20xx, sm_75).
cd "$(dirname "$0")"
module load gcc/11.1.0-gcc-8.2.0-3lbhz3n cuda/12.2.1-gcc-11.1.0-fvljoe5
G="-gencode arch=compute_52,code=sm_52 -gencode arch=compute_75,code=sm_75"
for D in 0.3 0.2 0.1 0.05; do make -s -B AMPDIS=$D CEL=2.0 GENCODE="$G" TARGET=phi4vmc_c2_D$D; done
ls -la phi4vmc_c2_*
