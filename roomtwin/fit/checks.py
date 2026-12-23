"""Does an object agree with evidence the fit did not use? The depth maps: how far do the measured points on a face lie from the fitted face.

The depth shares the cameras with the fit, so this tests the fit, not the cameras. Clutter on a table and things in front are left out by
direction (the surface there must face the same way as the face) and by distance (over 15 cm = something else)."""
from __future__ import annotations
import math

import numpy as np

from .. import spec

FACES = {"front": (2, 1), "back": (2, -1), "right": (0, 1), "left": (0, -1), "top": (1, 1)}          # axis, side
FAR, SHRINK, ANGLE = .15, .8, 25.


def _samples(b, axis, side, lean=0., pivot=None, n=18):
    """Grid of world points on one face of a spec.boxes row, shrunk a little, and the face's outward normal."""
    c, half = b[:3], b[3:6]; o = [k for k in range(3) if k != axis]; g = np.linspace(-SHRINK, SHRINK, n); L = np.zeros((n * n, 3))
    L[:, o[0]], L[:, o[1]] = (np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * half[o]).T; L[:, axis] = side * half[axis]
    N = np.zeros(3); N[axis] = side; R = np.array([[b[6], 0, b[7]], [0, 1, 0], [-b[7], 0, b[6]]])
    X, N = c + L @ R.T, R @ N
    if not lean:
        return X, N
    X = (X - pivot) @ R; a = math.radians(lean); Q = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])      # solve.leaned
    return pivot + X @ Q.T @ R.T, R @ Q @ R.T @ N


def face_distances(e, views, session=None, least=60):
    """[dict(photo, face, cm, spread_cm, n)] for the main box of an entry: + means the measured surface lies outside the fitted face."""
    J = spec.for_session({"objects": [{k: v for k, v in e.items() if k not in ("on", "lean_deg")}] if "lumens" not in e else [], "lights": [e] if "lumens" in e else []}, session)
    B, _ = spec.boxes(J)
    if not len(B):
        return []
    out = []
    main = [b for b in B if b[3] * b[4] * b[5] > .3 * (B[:, 3] * B[:, 4] * B[:, 5]).max()] if e["kind"] not in ("desk", "table") else B[:1]     # a table: its top
    if e["kind"] == "desk" and e.get("pedestal"):
        main = [B[0], max(B[1:], key=lambda b: b[3] * b[4] * b[5])]
    for v in views.values():
        if not v.depth_path.exists():
            continue
        d = None
        for b in main:
            for face, (axis, side) in FACES.items():
                X, N = _samples(b, axis, side, e.get("lean_deg", 0.), np.array(e["pos"] if session is None else J["objects"][0]["pos"], float))
                if (v.C - X.mean(0)) @ N < .12 * np.linalg.norm(v.C - X.mean(0)):
                    continue                                      # seen from behind or at a glancing angle
                px, z = v.project(X); ok = v.in_frame(px, z, 20)
                if ok.sum() < least:
                    continue
                d = d or v.depth(); w, h = d.size; q = (px[ok] * [w / v.width, h / v.height]).astype(int); Y = d.points[q[:, 1], q[:, 0]]; M = d.normal_world[q[:, 1], q[:, 0]]
                e_ = (Y - X[ok]) @ N; same = (np.abs(e_) < FAR) & (M @ N > math.cos(math.radians(ANGLE))) & (d.depth_m[q[:, 1], q[:, 0]] > 0)
                # points measured along the line of sight, compared along the face's normal
                if same.sum() < max(least // 2, .15 * ok.sum()):
                    continue
                m = np.median(e_[same]); out.append(dict(photo=v.name, face=face, cm=float(100 * m), spread_cm=float(100 * np.subtract(*np.percentile(e_[same], [75, 25]))), n=int(same.sum()),
                                                         at=X[ok][same].mean(0) + N * m))
    return out


def summary(rows):
    """{face: median over the photos in cm} and the overall typical distance."""
    faces = {f: round(float(np.median([r["cm"] for r in rows if r["face"] == f])), 1) for f in FACES if any(r["face"] == f for r in rows)}
    return faces, (round(float(np.median(np.abs(list(faces.values())))), 1) if faces else None)


def depth_targets(P, e, sigma=.02):
    """Faces seen in the depth maps as extra knowledge for Problem.residual: (session index, axis, side, point on the measured face, sigma)."""
    out = []
    for g, name in enumerate(P.groups):
        vs = {k: v for k, v in P.views.items() if name == "*" or "ABCDEFGH"[v.session] == name}
        for r in face_distances(e, vs, None if name == "*" else name):
            axis, side = FACES[r["face"]]; out.append((g, axis, side, r["at"], sigma))
    return out
