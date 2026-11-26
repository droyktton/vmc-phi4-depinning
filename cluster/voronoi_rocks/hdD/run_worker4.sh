#!/bin/bash
# run_worker4.sh <tag>: generic h_d queue. jobs4.txt lines "bin Delta L lambda seed h_high tol dir"
# (bin -> ../../phi4vmc_<bin>; lambda = u for uncorrelated; run dir = <dir>/u or <dir>/v<lambda>); claim = .claim4_<seed>.
# Force-driven bisection, --ly-k 1 --dump-field; per directory hd_summary.csv (seed,h_d), warnings.txt.
cd "$(dirname "$0")"; top=$PWD
module load gcc/11.1.0-gcc-8.2.0-3lbhz3n cuda/12.2.1-gcc-11.1.0-fvljoe5
while read b D L l s hhi tol dd; do
  [ "$l" = u ] && d=$dd/u || d=$dd/v$l
  mkdir -p $d; mkdir $d/.claim4_$s 2>/dev/null || continue
  vor=""; [ "$l" = u ] || vor="--voronoi $l"
  (cd $d && { [ -f hd_summary.csv ] || echo "seed,h_d" > hd_summary.csv; }
   s0=$(date +%s); $top/../../phi4vmc_$b $L 0.0 $hhi $tol $s --ly-k 1 --dump-field $vor > out_seed$s.txt 2>&1 || exit 1
   echo "wall $(($(date +%s)-s0)) s host $1" >> out_seed$s.txt
   hd=$(sed -n "s/.*depinning field h_d = \([-0-9.eE+]*\).*/\1/p" out_seed$s.txt | tail -1)
   echo "$s,$hd" >> hd_summary.csv
   grep "^WARNING" out_seed$s.txt | sed "s/^/seed $s: /" >> warnings.txt
   touch .done_$s)
done < jobs4.txt
echo "worker4 $1 finished $(date)" >> workers.log
