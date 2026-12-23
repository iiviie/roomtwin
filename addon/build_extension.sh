#!/usr/bin/env bash
# Build roomtwin_panel.zip: the panel plus the parts of roomtwin it runs inside Blender. --install also installs and enables it.
#   addon/build_extension.sh [--install]        BLENDER=/path/to/Blender, OUT=folder for the zip (default work/dist)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$here/..; B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; out=${OUT:-$repo/work/dist}; st=$(mktemp -d)
mkdir -p "$out" "$st/roomtwin"; cp "$here"/roomtwin_panel/*.py "$here"/roomtwin_panel/blender_manifest.toml "$st"; cp "$repo"/roomtwin/{__init__,spec,gpulock}.py "$st/roomtwin"
(cd "$repo" && cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .)/$([ -d .git ] || [ -f .git ] && echo ..)" && pwd) > "$st/project.txt"      # where the .venv is that can search for shots; the zip stays on this computer
for part in blend compose light direct; do
  rsync -a --exclude __pycache__ --include '*/' --include '*.py' --include '*.npz' --exclude '*' "$repo/roomtwin/$part" "$st/roomtwin/"
done
"$B" --command extension build --source-dir "$st" --output-filepath "$out/roomtwin_panel.zip"
rm -rf "$st"
if [ "${1:-}" = --install ]; then "$B" --command extension install-file -r user_default --enable "$out/roomtwin_panel.zip"; fi
