"""Draw what was measured over the photos, to check it by eye. All pictures go to rooms/<name>/private/.

Solid bright line = visible in this photo, thin dark line = behind something according to the depth map.
"""
from __future__ import annotations
import json
from types import SimpleNamespace

import cv2
import numpy as np

from .. import spec

LONG = 1100
COLORS = [(66, 220, 120), (255, 170, 40), (90, 180, 255), (255, 110, 170), (190, 140, 255), (250, 230, 70), (70, 230, 230), (255, 90, 70)]


class Sheet:
    """A photo to draw on, in world metres or in pixels of the full photo."""

    def __init__(self, view, long_side=LONG):
        self.v = view
        self.im = view.rgb(long_side).copy()
        self.k = self.im.shape[1] / view.width
        self.depth = view.depth() if view.depth_path.exists() else None

    def _hidden(self, px, z):
        if self.depth is None:
            return np.zeros(len(z), bool)
        w, h = self.depth.size
        x, y = (px * [w / self.v.width, h / self.v.height]).astype(int).T
        D = self.depth.depth_m[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        return (D > 0) & (D < z * 0.97 - 0.05)

    def line(self, A, B, color, width=2):
        A, B = np.asarray(A, float), np.asarray(B, float)
        X = A + np.linspace(0, 1, max(2, int(np.linalg.norm(B - A) / 0.03)))[:, None] * (B - A)
        px, z = self.v.project(X)
        ok = self.v.in_frame(px, z, -200) & (z > 0.05)
        hid = np.ones(len(z), bool); hid[ok] = self._hidden(px[ok], z[ok])
        q = np.round(np.nan_to_num(px * self.k) * 16).astype(int)
        for i in range(len(X) - 1):
            if ok[i] and ok[i + 1]:
                h = hid[i] and hid[i + 1]
                cv2.line(self.im, tuple(map(int, q[i])), tuple(map(int, q[i + 1])), tuple(int(c * (.55 if h else 1)) for c in color), 1 if h else width, cv2.LINE_AA, 4)

    def text(self, xy, s, color=(255, 255, 255), size=.45):
        """Label at full-photo pixels, kept inside the picture."""
        (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        x = int(np.clip(xy[0] * self.k, 2, self.im.shape[1] - w - 4)); y = int(np.clip(xy[1] * self.k, h + 4, self.im.shape[0] - 5))
        cv2.rectangle(self.im, (x - 2, y - h - 3), (x + w + 2, y + 4), (0, 0, 0), -1)
        cv2.putText(self.im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def label3d(self, X, s, color):
        px, z = self.v.project(X)
        if self.v.in_frame(px, z)[0]:
            self.text(px[0], s, color)

    def dot(self, xy, color, r=4):
        p = tuple(int(round(c * self.k)) for c in xy)
        cv2.circle(self.im, p, r, (0, 0, 0), 2, cv2.LINE_AA); cv2.circle(self.im, p, r, color, 1, cv2.LINE_AA)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def draw_shell(s, J, color=COLORS[0]):
    H = J["room"]["height"]
    for w in spec.walls(J):
        A, B = w["A"], w["B"]
        for a, b in (((A[0], 0, A[1]), (B[0], 0, B[1])), ((A[0], H, A[1]), (B[0], H, B[1])), ((A[0], 0, A[1]), (A[0], H, A[1]))):
            s.line(a, b, color)
        m = (A + B) / 2
        s.label3d([m[0], H - .25, m[1]], f"wall {w['i']}: {w['L']:.2f} m", color)
    for o in J["room"].get("openings", []):
        c = [spec.on_wall(J, o["wall"], x, y)[0] for x, y in ((o["s0"], o["y0"]), (o["s1"], o["y0"]), (o["s1"], o["y1"]), (o["s0"], o["y1"]))]
        for a, b in zip(c, c[1:] + c[:1]):
            s.line(a, b, COLORS[1])
        s.label3d(np.mean(c, 0), o["kind"], COLORS[1])


def area(J):
    P = np.array(J["room"]["polygon_xz"]); Q = np.roll(P, -1, 0)
    return float(abs(np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1])) / 2)


def plan(room, J):
    """plan.png once more, from room.json: with the present size and the walls moved by hand."""
    from ..shell import plan_png
    W, at = spec.walls(J), lambda p: [p[0], 0, p[1]]
    g = dict(polygon_xz=J["room"]["polygon_xz"], H=J["room"]["height"], floor_area_m2=area(J),
             walls=[dict(index=w["i"], A3=at(w["A"]), B3=at(w["B"]), n3=at(w["n"]), length_m=w["L"]) for w in W],
             openings=[dict(o, width_m=o["s1"] - o["s0"], cut=o["kind"] == "door") for o in J["room"].get("openings", [])])
    with np.load(room.recon / "points.npz") as z:
        plan_png(SimpleNamespace(P=z["xyz"], col=z["rgb"], views=list(room.views().values())), g, room.root / "private/checks/plan.png")


def shell_overlays(room):
    J = json.loads(room.room_json.read_text())
    out = room.root / "private/checks"; out.mkdir(parents=True, exist_ok=True)
    if (room.recon / "points.npz").exists():
        plan(room, J)
    for f in out.glob("walls_*.jpg"):                        # also those of photos that are no longer there, and the old overview
        f.unlink()
    for n, v in room.views().items():
        s = Sheet(v); draw_shell(s, J); s.save(out / f"walls_{n}.jpg")
    contact(sorted(out.glob("walls_*.jpg")), out / "walls_all.jpg")


def object_overlays(room, J=None):
    """Boxes of every object of room.json (spec.boxes) on every photo: what the fit part's result looks like."""
    J = J or json.loads(room.room_json.read_text())
    color = {o["id"]: COLORS[k % len(COLORS)] for k, o in enumerate(J.get("objects", []) + J.get("lights", []))}
    for n, v in room.views().items():
        s = Sheet(v)
        B, owner = spec.boxes(spec.for_session(J, chr(65 + v.session)))
        for b, o in zip(B, owner):
            P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * b[3:6]
            P = np.c_[b[0] + b[6] * P[:, 0] + b[7] * P[:, 2], b[1] + P[:, 1], b[2] - b[7] * P[:, 0] + b[6] * P[:, 2]]
            for i in range(8):
                for bit in (1, 2, 4):
                    if not i & bit:
                        s.line(P[i], P[i | bit], color[o], 1)
        for o in dict.fromkeys(owner):
            b = B[owner.index(o)]; s.label3d(b[:3] + [0, b[4], 0], o, color[o])
        s.save(room.overlays / f"objects_{n}.jpg")


def contact(files, out, cols=5, w=420):
    """All pictures small on one sheet."""
    ims = [cv2.imread(str(f)) for f in files]
    if not ims:
        return
    ims = [cv2.resize(i, (w, round(i.shape[0] * w / i.shape[1])), interpolation=cv2.INTER_AREA) for i in ims]
    h = max(i.shape[0] for i in ims); rows = -(-len(ims) // cols)
    S = np.full((rows * (h + 4), cols * (w + 4), 3), 255, np.uint8)
    for k, i in enumerate(ims):
        y, x = k // cols * (h + 4), k % cols * (w + 4); S[y:y + i.shape[0], x:x + w] = i
    cv2.imwrite(str(out), S, [cv2.IMWRITE_JPEG_QUALITY, 85])
