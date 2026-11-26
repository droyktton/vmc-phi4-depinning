#!/bin/bash
# c = 8 (wall width delta = 4) binaries for Delta = 0.1, 0.3: test of lambda << delta
cd "$(dirname "$0")"
module load gcc/11.1.0-gcc-8.2.0-3lbhz3n cuda/12.2.1-gcc-11.1.0-fvljoe5
G="-gencode arch=compute_52,code=sm_52 -gencode arch=compute_75,code=sm_75"
for D in 0.1 0.3; do make -s -B AMPDIS=$D CEL=8.0 GENCODE="$G" TARGET=phi4vmc_c8_D$D; done
