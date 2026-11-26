#!/bin/bash
# run_worker2.sh (Delta = 0.5, 0.8: h_high = 0.5) <tag>: h_d(lambda, Delta) sweep at c = 2. Takes the next unclaimed line of jobs.txt
# ("Delta L lambda seed", lambda = u for uncorrelated); claim = .claim2_<seed>.
# Force-driven bisection, --ly-k 1 --dump-field, tol = Delta/3000; per directory hd_summary.csv (seed,h_d).
cd "$(dirname "$0")"
module load gcc/11.1.0-gcc-8.2.0-3lbhz3n cuda/12.2.1-gcc-11.1.0-fvljoe5
while read D L l s; do
  [ "$l" = u ] && d=D$D/L$L/u || d=D$D/L$L/v$l
  mkdir -p $d; mkdir $d/.claim2_$s 2>/dev/null || continue
  hhi=$(awk -v D=$D "BEGIN{print (D>=0.5)?0.5:0.1}")
  tol=$(awk -v D=$D "BEGIN{printf \"%.2g\", D/3000}")
  vor=""; [ "$l" = u ] || vor="--voronoi $l"
  (cd $d && { [ -f hd_summary.csv ] || echo "seed,h_d" > hd_summary.csv; }
   s0=$(date +%s); ../../../../../phi4vmc_c2_D$D $L 0.0 $hhi $tol $s --ly-k 1 --dump-field $vor > out_seed$s.txt 2>&1 || exit 1; echo "wall $(($(date +%s)-s0)) s" >> out_seed$s.txt
   hd=$(sed -n "s/.*depinning field h_d = \([-0-9.eE+]*\).*/\1/p" out_seed$s.txt | tail -1)
   echo "$s,$hd" >> hd_summary.csv
   grep "^WARNING" out_seed$s.txt | sed "s/^/seed $s: /" >> warnings.txt
   touch .done_$s)
done < jobs2.txt
echo "worker $1 finished $(date)" >> workers.log
