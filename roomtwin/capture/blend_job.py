"""Runs inside Blender: room.json -> room.blend + room.glb.   Blender -b --factory-startup --python blend_job.py -- room.json out_dir

The builders are roomtwin/blend; this only calls them."""
import os
import sys

import bpy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from roomtwin import blend, spec          # noqa: E402

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
blend.build(spec.load(src))
os.makedirs(out, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.abspath(out), "room.blend"), compress=True)
print("ROOMTWIN saved room.blend", flush=True)
blend.export_glb(os.path.join(os.path.abspath(out), "room.glb"))
print("ROOMTWIN saved room.glb", flush=True)
