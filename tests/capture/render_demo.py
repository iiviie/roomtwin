"""Phone-like photos of the invented demo room with known cameras: the ground truth for "roomtwin new". Runs in Blender:

    python3 roomtwin/gpulock.py -- /Applications/Blender.app/Contents/MacOS/Blender -b <demo.blend> \
        --python tests/capture/render_demo.py -- --lib <folder with rtblend> --out <folder> [--only 3] [--samples 48]

Writes <out>/raw/IMG_xxxx.png and <out>/truth.json (K, R, t per photo in the frame of rooms/demo/room.json). Then
tests/capture/finish_demo.py turns the renders into files a phone would write (JPEG + HEIC, EXIF, orientation flag, noise).
"""
import argparse, json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix

# where a person would stand (x, eye height, z), what they aim at, roll in degrees, P(ortrait) / L(andscape).
# Free floor: right of the chair and between desk, chair and bed.
STOPS = [
    ((1.32, 1.53, 1.46), (-0.55, 0.98, -0.95), 0.8, "P"),      # from the door: desk, chair, window corner
    ((0.42, 1.50, 1.48), (-0.35, 1.02, -1.60), -0.6, "P"),     # desk, frontal
    ((0.30, 1.52, 1.20), (1.35, 1.08, -1.55), 0.4, "P"),       # shelf and mirror
    ((0.95, 1.46, 0.35), (-0.45, 0.84, -1.45), 1.1, "L"),      # desk, closer
    ((1.22, 1.51, -0.72), (-1.10, 0.88, 1.15), -1.2, "P"),     # bed
    ((1.28, 1.49, -1.05), (-1.95, 1.12, 0.10), 0.5, "P"),      # window, ring light
    ((0.15, 1.54, 0.42), (-2.00, 1.05, -0.55), 0.2, "P"),      # window, plant
    ((-1.25, 1.50, -0.52), (1.65, 1.08, 0.25), -0.9, "P"),     # wardrobe
    ((-1.05, 1.52, -0.75), (1.25, 1.02, 1.50), 1.0, "P"),      # door and wardrobe
    ((0.52, 1.50, -0.92), (1.05, 1.10, 1.65), -0.4, "P"),      # door
    ((-0.98, 1.48, -0.45), (1.05, 1.02, -1.62), 0.7, "L"),     # shelf, mirror from the left
    ((1.28, 1.55, 1.15), (-1.55, 0.86, 0.75), -0.7, "L"),      # bed, window from the door
    ((-0.20, 1.50, 0.38), (1.80, 1.22, 0.30), 0.3, "P"),       # wardrobe, frontal
    ((1.05, 1.66, 0.10), (-0.75, 0.55, 0.95), 0.9, "P"),       # looking down at the bed and the floor
]
MM, W, H = 26.0, 1200, 1600


def pose(eye, target, roll):
    """OpenCV world -> camera: x right, y down, z forward."""
    eye, target = np.array(eye, float), np.array(target, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1.0, 0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    R = np.array([c * x + s * y, -s * x + c * y, z])
    return R, -R @ eye


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib"); ap.add_argument("--out", required=True); ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--samples", type=int, default=48); ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if a.lib:
        sys.path.insert(0, a.lib)
    from rtblend import render as RR, scene as S
    sc = bpy.context.scene
    for o in list(bpy.data.collections["Subject"].objects):       # an empty room, as photographed
        o.hide_render = True
    S.apply_preset(sc, "Daylight")
    fx = {o["rt_id"]: o for o in sc.objects if o.get("rt_role") == "fixture"}
    S.set_light(fx["tube"], 1500, None, True); S.set_light(fx["lamp"], None, None, True)
    RR.settings(sc, "CYCLES", a.samples)
    sc.view_settings.exposure -= 0.35                             # the extra lamps
    sc.timeline_markers.clear()                                   # the file's shots are bound to frames and would win over sc.camera
    cam = bpy.data.objects.new("PhonePhoto", bpy.data.cameras.new("PhonePhoto")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.sensor_fit = "AUTO"; cam.data.sensor_width = math.hypot(36, 24) * 0.8; cam.data.lens = MM; cam.data.clip_start = .03
    out = os.path.abspath(a.out); os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    f = MM / math.hypot(36, 24) * math.hypot(W, H)
    truth = []
    for i, (eye, target, roll, o) in enumerate(STOPS):
        w, h = (W, H) if o == "P" else (H, W)
        R, t = pose(eye, target, roll)
        name = f"IMG_{4101 + i}"
        truth.append(dict(name=name, K=[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], R=R.tolist(), t=t.tolist(), width=w, height=h))
        if a.only and i not in a.only:
            continue
        M = np.eye(4); M[:3, :3] = R.T @ np.diag([1., -1., -1.]); M[:3, 3] = eye
        Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])
        cam.matrix_world = Matrix((Z @ M).tolist())
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = round(w * a.scale), round(h * a.scale), 100
        t0 = time.time(); RR.still(sc, os.path.join(out, "raw", f"{name}.png"))
        print(f"PHOTO {name} {time.time() - t0:.1f} s", flush=True)
    json.dump(truth, open(os.path.join(out, "truth.json"), "w"), indent=1)


main()
