#!/bin/bash
# Every 10 min: if compute-6-4 or compute-6-5 has an idle GPU (no compute process, < 100 MiB used, no LLM
# server process: ollama/vllm/llama/sglang/text-generation) and no worker of ours, start run_worker2.sh there
# (same jobs2.txt queue, atomic claims). Exits when every job of jobs2.txt is claimed.
cd "$(dirname "$0")"
left() { while read D L l s; do [ "$l" = u ] && d=D$D/L$L/u || d=D$D/L$L/v$l; [ -d $d/.claim2_$s ] || echo x; done < jobs2.txt | wc -l; }
check='a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
l=$( (ps -eo comm; ps -C python,python3,python2 -o args=) | grep -ciE "ollama|vllm|llama|sglang|text-generation")
w=$(ps -eo args | grep -c "[r]un_worker2.sh")
[ "$a" = 0 ] && [ "$m" -lt 100 ] && [ "$l" = 0 ] && [ "$w" = 0 ] && echo idle'
while [ "$(left)" -gt 0 ]; do
  for n in compute-6-4 compute-6-5; do
    if [ "$(timeout 30 ssh -o BatchMode=yes $n "$check" 2>/dev/null)" = idle ]; then
      timeout 30 ssh -o BatchMode=yes $n "setsid nohup timeout 3d $PWD/run_worker2.sh $n < /dev/null > $PWD/worker2_$n.log 2>&1 &"
      echo "$(date) started worker on $n" >> grab_gpus.log
    fi
  done
  sleep 600
done
echo "$(date) nothing left to claim, exiting" >> grab_gpus.log
