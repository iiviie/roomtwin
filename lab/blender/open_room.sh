#!/usr/bin/env bash
# Open a room with the Roomtwin panel, whether or not the extension is installed. Starts its own Blender window.
#   lab/blender/open_room.sh work/.../room.blend
here=$(cd "$(dirname "$0")" && pwd); B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
exec "$B" "$1" --python-expr "import bpy, runpy; hasattr(bpy.types, 'ROOM_PT_shots') or runpy.run_path('$here/roomtwin_panel/__init__.py', run_name='__main__')"
