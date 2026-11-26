#!/bin/bash
# waits for the build of Delta=0.5,0.8 and for the first worker (pid $1), then runs run_worker2.sh
cd "$(dirname "$0")"
../../build_c2b.sh > build_c2b.log 2>&1
while kill -0 $1 2>/dev/null; do sleep 120; done
./run_worker2.sh c6-2
