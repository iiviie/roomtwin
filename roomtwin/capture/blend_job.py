"""Runs inside Blender for `roomtwin blend`:   Blender -b --factory-startup --python blend_job.py -- room.json out_dir [--cams cams.json] [--photos dir] [--quick]

roomtwin/blend/make.py does the work (build, exposure, bounced light, pack, save). This adds what belongs around it: frames that somebody kept in the old file (button "Keep this frame") come along,
a file that somebody worked in stays as room_before.blend (an older one of that name gets its date; nothing is ever written over), and the room is also saved as room.glb for other programs."""
import hashlib
import json
import os
import runpy
import shutil
import sys
import time

import bpy

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, root)
from roomtwin import blend, direct          # noqa: E402

at = sys.argv.index("--") + 1
src, out, *more = sys.argv[at:]
src, out = os.path.abspath(src), os.path.abspath(out)
old, glb = os.path.join(out, "room.blend"), os.path.join(out, "room.glb")
before, built = os.path.join(out, "room_before.blend"), os.path.join(out, "log", "built.json")
os.makedirs(os.path.join(out, "log"), exist_ok=True)


def stamp(f):
    return [os.path.getsize(f), os.stat(f).st_mtime_ns]


if os.path.exists(old):
    bpy.ops.wm.open_mainfile(filepath=old)
    cams = [(o.name, json.loads(o["rt_shot"])) for o in bpy.data.objects if o.type == "CAMERA" and "rt_shot" in o]
    if any("by" in s for _, s in cams):                # a file of this version: its own frames are the ones that count, also when some were deleted
        P = json.loads(bpy.context.scene.get("rt_presets", "{}")); mine = [{**s, "name": n} for n, s in cams if s.get("by") == "me"]
        direct.keep(src, mine, {s["preset"]: P[s["preset"]] for s in mine if s.get("preset") in P})
        if mine:
            print(f"ROOMTWIN kept {len(mine)} frame{'s' * (len(mine) > 1)} of yours: {', '.join(s['name'] for s in mine)}", flush=True)
    bpy.ops.wm.read_factory_settings()
    if stamp(old) != (json.load(open(built)) if os.path.exists(built) else None):      # not the file as it was built: somebody saved it since
        if os.path.exists(before):
            os.rename(before, before[:-6] + time.strftime("_%Y-%m-%d_%H%M%S.blend", time.localtime(os.path.getmtime(before))))
        shutil.copy2(old, before); print("ROOMTWIN kept the file you worked in as room_before.blend", flush=True)

sys.argv = [*sys.argv[:at], src, old, *more, *([] if "--quick" in more else ["--write-exposure"])]
runpy.run_path(os.path.join(root, "roomtwin/blend/make.py"), run_name="__main__")
json.dump(stamp(old), open(built, "w"))
open(os.path.join(out, "log", "room.sha1"), "w").write(hashlib.sha1(open(src, "rb").read()).hexdigest())      # `roomtwin status` compares it
blend.export_glb(glb)
print("ROOMTWIN saved room.glb", flush=True)
