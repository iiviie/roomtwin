#!/bin/bash
# Clean-room A/B batch (run through the lock):  python3 roomtwin/gpulock.py -- bash methods/cleanroom/ab_batch.sh
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
PY=envs/cleanroom/bin/python
MD=outputs/room1/best
AB=$MD/cleanroom/ab
W=$MD/cleanroom/work
run() { local name=$1; shift; echo "=== $name $*"; /usr/bin/time -l $PY -m roomtwin.cleanroom $MD --out $AB/$name --cache $W "$@" 2>&1 | grep -v -E "^ +[0-9]+ +(page|invol|vol|block|signal|message|swap|instr|cycles|average|socket|max|ix|id|is|cpu)" ; }
run mb_lama --blend multiband --fill lama
run mb_smooth --blend multiband --fill smooth --reuse-furniture --reuse-planes
run mb_grain --blend multiband --fill smooth_grain --reuse-furniture --reuse-planes
run soft_lama --blend softblend --fill lama --reuse-furniture
run hard_lama --blend hard --fill lama --reuse-furniture
run raw6cm_mb_lama --blend multiband --fill lama --furn raw6cm --reuse-planes
echo "=== done"
