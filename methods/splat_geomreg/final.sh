#!/bin/bash
# Final model on all 13 photos with the chosen recipe (docs/splat_geomreg.md), 900x1200, 7000 steps in 3 gpulock stages.
set -e
W=outputs/room1/best/splat_geomreg_work
D=outputs/room1/best/splat/runs/final_all13/data
out=$W/final_all13
mkdir -p $out
for stop in 2400 4800 7000; do
  python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/train.py --data $D --priors $W/priors_all \
    --masks outputs/room1/best/splat/masks_band --steps 7000 --scale 0.75 --out $out --stop-at $stop \
    --model 3dgs --init prior+shell --init-flat --l-depth 0.2 --l-normal 0.2 --l-free 1.0 --l-aniso 0.01 \
    --l-flat 0.05 --exposure >> $out/train.log 2>&1
done
tail -2 $out/train.log
