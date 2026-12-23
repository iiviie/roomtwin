"""Phone-like photos of an invented room with known cameras, built by roomtwin/blend. Runs in Blender, from the repository folder:

    python3 roomtwin/gpulock.py -- /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 3 \\
        --python tests/capture/render_room.py -- tests/capture/rooms/altbau.json work/x/altbau [--samples 24] [--exposure -0.5] [--scale 1]

The room file is a room.json with "cams": [eye, target, roll in degrees, "P" or "L", focal length in mm (35 mm equivalent)]. Writes <out>/raw/IMG_52xx.png
and <out>/cams.json (the truth). Then finish_demo.py turns the renders into files a phone would write, `roomtwin new` gets only those, and compare_demo.py compares.
"""
import argparse, json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from roomtwin import blend                         # noqa: E402
from roomtwin.blend import rendering as RR         # noqa: E402

DIAG = math.hypot(36, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("room"); ap.add_argument("out"); ap.add_argument("--samples", type=int, default=24); ap.add_argument("--exposure", type=float, default=0.); ap.add_argument("--scale", type=float, default=1.)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    J = json.load(open(a.room)); blend.build({**J, "look": {"exposure": a.exposure}}, root=os.path.dirname(os.path.abspath(a.room)))
    sc = bpy.context.scene; RR.settings(sc, "CYCLES", a.samples); sc.timeline_markers.clear()
    cam = bpy.data.objects.new("Phone", bpy.data.cameras.new("Phone")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.sensor_fit = "AUTO"; cam.data.sensor_width = DIAG * .8; cam.data.clip_start = .02
    out = os.path.abspath(a.out); os.makedirs(f"{out}/raw", exist_ok=True); truth = []
    for i, (eye, target, roll, way, mm) in enumerate(J["cams"]):
        w, h = (900, 1200) if way == "P" else (1200, 900); f = mm / DIAG * 1500; cam.data.lens = mm
        z = np.subtract(target, eye); z /= np.linalg.norm(z); x = np.cross(z, [0, 1., 0]); x /= np.linalg.norm(x); y = np.cross(z, x)         # x right, y down, z forward
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); R = np.array([c * x + s * y, -s * x + c * y, z])
        truth.append(dict(name=f"IMG_{5201 + i}", K=[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], R=R.tolist(), t=(-R @ eye).tolist(), width=w, height=h, mm=mm))
        M = np.eye(4); M[:3, :3] = R.T @ np.diag([1., -1., -1.]); M[:3, 3] = eye
        cam.matrix_world = Matrix((np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]) @ M).tolist())
        r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, round(100 * a.scale)
        t0 = time.time(); RR.still(sc, f"{out}/raw/{truth[-1]['name']}.png"); print(f"PHOTO {truth[-1]['name']} {time.time() - t0:.1f} s", flush=True)
    json.dump(truth, open(f"{out}/cams.json", "w"), indent=1)


main()
