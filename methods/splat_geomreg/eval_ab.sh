#!/bin/bash
# Evaluate finished A/B runs (hold-out IMG_7285) that are not yet in metrics.json: eval_ab.sh <variant> ...
set -e
W=outputs/room1/best/splat_geomreg_work
C=outputs/room1/compare/geomreg/holdout
for v in "$@"; do
  until [ -f $W/ab/$v/scene.ply ]; do sleep 30; done
  python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/compare.py \
    --data outputs/room1/best/splat/runs/b13_band_masks/data --out $C --device cpu --no-novel \
    $v=$W/ab/$v/scene.ply 2>&1 | grep -v Warn | grep -v warn | tail -1
done
