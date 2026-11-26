#!/bin/bash
# c = 2 binaries for Delta = 0.5, 0.8 (see build_c2.sh)
cd "$(dirname "$0")"
module load gcc/11.1.0-gcc-8.2.0-3lbhz3n cuda/12.2.1-gcc-11.1.0-fvljoe5
G="-gencode arch=compute_52,code=sm_52 -gencode arch=compute_75,code=sm_75"
for D in 0.5 0.8; do make -s -B AMPDIS=$D CEL=2.0 GENCODE="$G" TARGET=phi4vmc_c2_D$D; done
