#!/usr/bin/env bash
# Build roomtwin_panel.zip (panel + rtblend) and, with --install, install + enable it in one step.
#   lab/blender/build_extension.sh [--install]        BLENDER=/path/to/Blender to override
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; out=${OUT:-$here/dist}; st=$(mktemp -d)
mkdir -p "$out"; cp "$here"/roomtwin_panel/{__init__.py,blender_manifest.toml} "$st"; mkdir "$st/rtblend"; cp "$here"/rtblend/*.py "$st/rtblend"
"$B" --command extension build --source-dir "$st" --output-filepath "$out/roomtwin_panel.zip"
rm -rf "$st"
if [ "${1:-}" = --install ]; then "$B" --command extension install-file -r user_default --enable "$out/roomtwin_panel.zip"; fi
