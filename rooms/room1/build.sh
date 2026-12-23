#!/bin/bash
# From the readings in this folder to the finished Blender file, for one photo session (default A):
#     rooms/room1/build.sh [A|B] [--looks]
# Needs the private inputs named in docs/room1.md (photos, cameras, depth, soft meshes). Writes room.json here and room.blend into work/room1/ (never in git).
# --looks: afterwards render every photo camera next to its photo, the free views and the light set-ups into work/room1/looks/, and all of them on looks/sheet.jpg.
set -e -o pipefail
cd "$(dirname "$0")/../.."
S=A; case "$1" in A|B) S=$1; shift;; esac
PY=.venv/bin/python; BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; CAMS=outputs/room1/best/cams.json; OUT=work/room1; J=rooms/room1/room.json
B=$OUT/room.blend; [ $S = A ] || B=$OUT/room_$S.blend
[ -f $OUT/meshes/chair_tufted.npz ] || $PY -m roomtwin.softmesh rooms/room1/soft_tasks.json rooms/room1/parts/soft.json
[ -f $OUT/meshes/clothes_cloth.npz -a -f $OUT/meshes/mattress_cloth.npz ] || $PY -m roomtwin.softmesh.drape rooms/room1/soft_tasks.json rooms/room1/parts/soft_cloth.json      # cloth falls over them: about five minutes, once
$PY -m roomtwin.fit rooms/room1 --no-overlays | tail -1
# upright, smaller copies of the photos, to lay over the views of their cameras
$PY - $OUT/photos <<'P'
import glob, os, sys; from PIL import Image, ImageOps
os.makedirs(sys.argv[1], exist_ok=True)
for f in glob.glob("data/room1/images/*.[Jj][Pp]*"): i = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); i.thumbnail((1600, 1600)); i.save(os.path.join(sys.argv[1], os.path.splitext(os.path.basename(f))[0] + ".jpg"), quality=85)
P
if [ $S = A ]; then $PY -m roomtwin.cli blend rooms/room1      # the room as it is now: the same command as for every room; a file somebody worked in stays as room_before.blend
else $PY roomtwin/gpulock.py -- $BLENDER -b --factory-startup --python-exit-code 3 --python roomtwin/blend/make.py -- $J $B --session $S --cams $CAMS --photos $OUT/photos 2>&1 | grep -E "^(BUILD|SAVED|METER|BLEND)|Error" | grep -v "Not freed"; fi
[ "$1" = --looks ] || exit 0
C="$PY -m roomtwin.blend.compare $J $CAMS --photos data/room1/images --session $S --samples 48 --out $OUT/compare_$S"
if [ $S = B ]; then $C --long 1100 --views 7287,7289,7291,7292,7293
else $C --long 1100 --views 7280,7281,7282,7283,7284,7285; $C --long 1100 --views none --shots; $C --long 900 --views none --shots "1 From,2 Desk" --preset all; fi
mkdir -p $OUT/looks; cp $OUT/compare_$S/*_side.jpg $OUT/looks/; [ $S = B ] || cp $OUT/compare_$S/[0-9]*.jpg $OUT/looks/
$PY -c "import glob; from roomtwin.blend.compare import sheet; d='$OUT/looks/'; sheet(sorted(glob.glob(d + 'IMG*.jpg')) + sorted(glob.glob(d + '[0-9]*.jpg'), key=lambda f: (' - ' in f.replace('_', ' '), f)), d + 'sheet.jpg')"
