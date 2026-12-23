"""Runs inside Blender: room.json -> room.blend + room.glb.   Blender -b --factory-startup --python blend_job.py -- room.json out_dir [cams.json]

roomtwin/blend/make.py does the work (build, exposure of each light setting, pack, save); this adds the web file."""
import os
import runpy
import sys

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, root)
src, out, *cams = (os.path.abspath(p) for p in sys.argv[sys.argv.index("--") + 1:])
sys.argv = [*sys.argv[:sys.argv.index("--") + 1], src, os.path.join(out, "room.blend"), *(["--cams", *cams] if cams else [])]
runpy.run_path(os.path.join(root, "roomtwin/blend/make.py"), run_name="__main__")

from roomtwin import blend          # noqa: E402
blend.export_glb(os.path.join(out, "room.glb"))
print("ROOMTWIN saved room.glb", flush=True)
