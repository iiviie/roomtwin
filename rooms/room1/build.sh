#!/bin/bash
# From the readings in this folder to the finished Blender file, for one photo session (default A):
#     rooms/room1/build.sh [A|B] [--looks]
# Needs the private inputs of docs/room1.md (photos, cameras, depth, soft meshes). Writes room.json here and room.blend + looks/ into work/room1/ (never in git).
set -e
cd "$(dirname "$0")/../.."
S=A; case "$1" in A|B) S=$1; shift;; esac
PY=.venv/bin/python; BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; CAMS=outputs/room1/best/cams.json; OUT=work/room1; B=$OUT/room$([ $S = A ] || echo _$S).blend
[ -f work/room1/meshes/chair.npz ] || $PY -m roomtwin.softmesh rooms/room1/soft_tasks.json rooms/room1/parts/soft.json
$PY -m roomtwin.fit rooms/room1 --no-overlays | tail -1
$PY roomtwin/gpulock.py -- $BLENDER -b --factory-startup --python-exit-code 3 --python roomtwin/blend/make.py -- rooms/room1/room.json $B --session $S --cams $CAMS 2>&1 | grep -E "^(BUILD|SAVED|METER|BLEND|Error)|Error"
if [ "$1" = --looks ]; then
  $PY -m roomtwin.blend.compare rooms/room1/room.json $CAMS --photos data/room1/images --session $S --views $([ $S = A ] && echo 7280,7281,7282,7283,7284,7285 || echo 7287,7289,7291,7292,7293) --out $OUT/looks/$S --long 1100 --samples 48 --shots
fi
