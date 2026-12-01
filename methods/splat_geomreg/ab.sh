#!/bin/bash
# A/B runner: methods/splat_geomreg/ab.sh <variant> [<variant> ...]   (run from the repo root)
# Hold-out protocol of docs/splats.md: IMG_7285 held out, same export (cameras, photos, init cloud) and IMG_7293
# far-band mask as the Brush run b13_band_masks; 5000 steps. Each variant = one gpulock job (< ~20 min).
set -e
W=outputs/room1/best/splat_geomreg_work
D=outputs/room1/best/splat/runs/b13_band_masks/data
M=outputs/room1/best/splat/masks_band
COMMON="--data $D --priors $W/priors_ho85 --masks $M --steps 5000"
GEO="--l-depth 0.1 --l-normal 0.05 --l-free 1.0 --l-aniso 0.01"
for v in "$@"; do
  case $v in
    m3_plain)    A="--model 3dgs --init metric" ;;
    m3_geo)      A="--model 3dgs --init metric $GEO" ;;
    p3_plain)    A="--model 3dgs --init prior" ;;
    p3_geo)      A="--model 3dgs --init prior $GEO" ;;
    p3_geo_exp)  A="--model 3dgs --init prior $GEO --exposure" ;;
    p3_geo_flat) A="--model 3dgs --init prior --init-flat $GEO --l-flat 0.05" ;;
    p3_geo_shell) A="--model 3dgs --init prior+shell $GEO" ;;
    p3_geo_n2)   A="--model 3dgs --init prior --l-depth 0.2 --l-normal 0.2 --l-free 1.0 --l-aniso 0.01" ;;
    p3_geo_shell_flat) A="--model 3dgs --init prior+shell --init-flat $GEO --l-flat 0.05" ;;
    p3_geo_sh1)  A="--model 3dgs --init prior $GEO --sh 1" ;;
    p3_geo_shell2) A="--model 3dgs --init prior+shell $GEO" ;;   # shell fill without discs near cameras
    p3_flat_shell) A="--model 3dgs --init prior+shell --init-flat $GEO --l-flat 0.05" ;;
    p3_flat_n2_shell) A="--model 3dgs --init prior+shell --init-flat --l-depth 0.2 --l-normal 0.2 --l-free 1.0 --l-aniso 0.01 --l-flat 0.05" ;;
    final_ho)    A="--model 3dgs --init prior+shell --init-flat --l-depth 0.2 --l-normal 0.2 --l-free 1.0 --l-aniso 0.01 --l-flat 0.05 --exposure" ;;
    p2_geo)      A="--model 2dgs --init prior $GEO --l-dist 100 --l-nc 0.01" ;;
    p2_plain)    A="--model 2dgs --init prior" ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
  [ -n "$SCALE" ] && A="$A --scale $SCALE"
  out=$W/ab/$v
  mkdir -p $out
  # two resumable stages so no single gpulock job runs much over ~12 min
  for stop in ${STAGES:-2500 5000}; do
    python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/train.py $COMMON $A $EXTRA --out $out \
      --stop-at $stop >> $out/train.log 2>&1
  done
  tail -2 $out/train.log
done
