"""Placeholder composition score: fast, rule-based, explains itself. The composition engine replaces it through
roomtwin_panel.set_scorer(fn) with fn(scene, camera) -> {"total": 0..100, "parts": {name: 0..1}, "hints": [str, ...]}."""
import math
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from . import buffers, subject


def _bell(x, ideal, tol): return math.exp(-.5 * ((x - ideal) / tol) ** 2)


def score(sc, cam, w=64):
    s = bpy.data.objects.get("Subject"); parts, hints = {}, []
    if not s: return dict(total=0, parts={}, hints=["no subject in the scene"])
    K = {k: world_to_camera_view(sc, cam, p) for k, p in subject.keypoints_world(s).items()}; e, top, chin = K["eyes"], K["head_top"], K["chin"]
    if e.z <= 0 or not (0 < e.x < 1 and 0 < e.y < 1): return dict(total=0, parts={"face in frame": 0}, hints=["your face is out of frame"])
    portrait = sc.render.resolution_y > sc.render.resolution_x; hh = max(1e-3, top.y - chin.y)
    parts["headroom"] = _bell(1 - top.y, .10, .06); parts["eye line"] = _bell(1 - e.y, .34, .08)
    face_dir = s.matrix_world.to_3x3() @ Vector((0, -1, 0)); right = cam.matrix_world.to_3x3() @ Vector((1, 0, 0)); look = face_dir.dot(right)   # > 0: looks to frame right
    want = .5 if portrait or abs(look) < .12 else (1 / 3 if look > 0 else 2 / 3)
    parts["placement"] = max(_bell(e.x, want, .07), .8 * _bell(e.x, .5, .04))
    parts["head size"] = _bell(math.log(hh / (.16 if portrait else .19)), 0, .45)
    dy = cam.matrix_world.translation.z - (s.matrix_world @ Vector(s.data["kp_eyes"])).z; dist = (cam.matrix_world.translation - s.matrix_world @ Vector(s.data["kp_eyes"])).length
    pitch = math.degrees(math.atan2(dy, dist)); parts["camera height"] = _bell(pitch, 2, 9); 
    roll = math.degrees(math.asin(max(-1, min(1, (cam.matrix_world.to_3x3() @ Vector((1, 0, 0))).z))))
    parts["level"] = _bell(roll, 0, 1.5)
    B = buffers.grid(sc, cam, w); H, W = B["id"].shape; me = B["id"] == s.pass_index; jj, ii = np.mgrid[0:H, 0:W]; asp = W / H
    r = np.hypot((ii + .5) / W - e.x, ((jj + .5) / H - (1 - e.y)) / asp); ring = (r < hh / asp * 1.9) & ~me & np.isfinite(B["depth"])
    gap = float(np.median(B["depth"][ring]) - e.z) if ring.any() else 0; parts["separation"] = min(1, max(0, gap) / 1.2)
    n = len(np.unique(B["id"][ring])) if ring.any() else 0; parts["clean behind head"] = _bell(max(0, n - 2), 0, 2.2)
    vis = me[(r < hh / asp * .5)]; parts["face visible"] = float(vis.mean()) if vis.size else 0
    big = [B["names"][k] for k, c in zip(*np.unique(B["id"][~me], return_counts=True)) if k and c > .012 * H * W]; parts["things in frame"] = _bell(max(0, len(big) - 9), 0, 5)
    say = {"headroom": "too much space above your head: tilt down or move closer" if 1 - top.y > .1 else "head is too close to the top edge: tilt up",
           "eye line": "eyes should sit about a third from the top", "placement": f"put your face near {'the middle' if want == .5 else 'the left third' if want < .5 else 'the right third'}",
           "head size": "come closer or use a longer lens" if hh < .16 else "step back or use a wider lens", "camera height": "lower the camera to eye level" if pitch > 2 else "raise the camera to eye level",
           "level": f"horizon is tilted {roll:.1f} deg", "separation": f"only {gap:.1f} m between you and what is behind you: move away from it", "clean behind head": f"{n} things touch your head's outline",
           "face visible": "something blocks your face", "things in frame": f"{len(big)} things compete for attention"}
    wt = {"headroom": 1.2, "eye line": 1, "placement": 1.2, "head size": 1.2, "camera height": 1, "level": .8, "separation": 1, "clean behind head": 1, "face visible": 2, "things in frame": .6}
    total = 100 * math.exp(sum(wt[k] * math.log(max(v, .02)) for k, v in parts.items()) / sum(wt.values()))
    hints = [say[k] for k, v in sorted(parts.items(), key=lambda kv: kv[1]) if v < .6][:3]
    return dict(total=round(total, 1), parts={k: round(v, 2) for k, v in parts.items()}, hints=hints)
