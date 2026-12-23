"""Does the room still travel to glTF? Exports a built .blend without baking and reads the file back.
    Blender -b --factory-startup room.blend --python-exit-code 3 --python tests/blend/check_export.py"""
import json, os, struct, sys, tempfile
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import export_web

shots = len([o for o in bpy.context.scene.objects if o.get("rt_role") == "shot"]); f = os.path.join(tempfile.mkdtemp(), "t.glb"); export_web.export(f); b = open(f, "rb").read(); J = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]]); N = {n["name"]: n for n in J["nodes"]}
assert {"Subject", "Subject head", "Desk"} <= set(N) and len(J["meshes"][N["Subject head"]["mesh"]]["primitives"]) >= 2, "face and hair"; assert not [n for n in N if " in frame " in n or n.startswith("Bounced light")]
assert len([n for n in J["nodes"] if "camera" in n]) >= shots and J["extensions"]["KHR_lights_punctual"]["lights"]; print(f"EXPORT ALL OK, {len(b) / 1e6:.1f} MB, {len(N)} things")
