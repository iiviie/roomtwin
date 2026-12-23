"""Pictures to judge a fit by: the photo with every object's outline drawn on it, one colour per object, its id next to it.

    overlays(J, views, out)                 all objects on every photo, <out>/<photo>.jpg
    closeups(J, views, answers, id, out)    one object, all its photos zoomed, with the points that were read

Bright line = should be visible, thin dark line = hidden behind something or by the object itself. The pictures are 1536 px long, so
their pixels are the sheet units of the answers. They show a private home: never commit them.
"""
from __future__ import annotations
import colorsys
import zlib

import cv2
import numpy as np

from .. import spec
from ..capture import tasks as T

LONG = T.SHEET_LONG
EDGES = [(i, i | b) for i in range(8) for b in (1, 2, 4) if not i & b]


def color(name):
    """The same id always gets the same colour."""
    h = zlib.crc32(name.encode()); return tuple(int(255 * c) for c in colorsys.hsv_to_rgb((h % 997) / 997, .55 + .4 * ((h >> 10) % 5) / 4, 1.))


def box_corners(b):
    q = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * b[3:6]
    return np.c_[b[0] + b[6] * q[:, 0] + b[7] * q[:, 2], b[1] + q[:, 1], b[2] - b[7] * q[:, 0] + b[6] * q[:, 2]]


class Canvas:
    def __init__(self, view, long_side=LONG):
        self.v, self.im = view, view.rgb(long_side).copy(); self.k = self.im.shape[1] / view.width; self.labels = []
        self.d = view.depth() if view.depth_path.exists() else None

    def hidden(self, px, z):
        if self.d is None:
            return np.zeros(len(z), bool)
        w, h = self.d.size; x, y = np.clip((np.nan_to_num(px) * [w / self.v.width, h / self.v.height]).astype(int), 0, [w - 1, h - 1]).T
        D = self.d.depth_m
        near = np.max([D[np.clip(y + a, 0, h - 1), np.clip(x + b, 0, w - 1)] for a in (-3, 0, 3) for b in (-3, 0, 3)], 0)      # an edge sits on a depth jump: ask the far side
        return near < z * .97 - .04

    def line(self, A, B, c, width=2):
        A, B = np.asarray(A, float), np.asarray(B, float); n = max(2, int(np.linalg.norm(B - A) / .02)); X = A + np.linspace(0, 1, n)[:, None] * (B - A)
        px, z = self.v.project(X); ok = (z > .08) & self.v.in_frame(np.nan_to_num(px, nan=-1e9), z, -2000)
        hid = np.convolve(np.pad(self.hidden(px, z).astype(float), 3, "edge"), np.ones(7) / 7, "valid") > .5 if n > 3 else self.hidden(px, z)
        q = np.round(np.nan_to_num(px * self.k) * 16).astype(int)
        for dark in (1, 0):
            for i in range(n - 1):
                if ok[i] and ok[i + 1]:
                    h = hid[i] and hid[i + 1]
                    if dark and h: continue
                    cv2.line(self.im, tuple(map(int, q[i])), tuple(map(int, q[i + 1])), (0, 0, 0) if dark else tuple(int(v * (.55 if h else 1)) for v in c), width + 2 if dark else 1 if h else width, cv2.LINE_AA, 4)
        inside = self.v.in_frame(np.nan_to_num(px, nan=-1e9), z) & ok
        return np.c_[px[inside] * self.k, hid[inside]]

    def label(self, xy, s, c, size=.5):
        """Keep labels inside the picture and off each other."""
        (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, 1); H, W = self.im.shape[:2]; x = int(np.clip(xy[0] - w / 2, 3, W - w - 4)); y0 = y = int(np.clip(xy[1], h + 4, H - 6))
        for k in range(1, 30):
            if not any(x < b[0] + b[2] and b[0] < x + w and abs(y - b[1]) < h + 7 for b in self.labels):
                break
            y = int(np.clip(y0 + (h + 8) * (k + 1) // 2 * (-1) ** k, h + 4, H - 6))
        self.labels.append((x, y, w)); cv2.rectangle(self.im, (x - 3, y - h - 4), (x + w + 3, y + 5), (0, 0, 0), -1)
        cv2.putText(self.im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, 1, cv2.LINE_AA)

    def cross(self, px, c, r=9):
        p = tuple(int(round(v * self.k)) for v in px); cv2.drawMarker(self.im, p, (0, 0, 0), cv2.MARKER_CROSS, 2 * r + 2, 3, cv2.LINE_AA); cv2.drawMarker(self.im, p, c, cv2.MARKER_CROSS, 2 * r, 1, cv2.LINE_AA)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), self.im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def _wireframes(cv, J, only=None, width=2):
    """Boxes, wires and openings of J (already the right session)."""
    B, owner = spec.boxes(J); at = {}
    for b, o in zip(B, owner):
        if only is None or o in only:
            X = box_corners(b)
            for i, j in EDGES:
                at.setdefault(o, []).append(cv.line(X[i], X[j], color(o), width))
    for o in J.get("objects", []) + J.get("lights", []):
        if (only is None or o["id"] in only) and o["kind"] in ("cable", "string_lights", "fairy"):
            for p, q in zip(o["points"], o["points"][1:]):
                at.setdefault(o["id"], []).append(cv.line(p, q, color(o["id"]), 1))
        if (only is None or o["id"] in only) and o["kind"] in ("window", "panel"):
            w, h = o["size"][:2]; yaw = o.get("yaw_deg", 0.); c = [np.add(o["pos"], [spec.yaw_xz(yaw, x, 0)[0], y, spec.yaw_xz(yaw, x, 0)[1]]) for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
            for p, q in zip(c, c[1:] + c[:1]):
                at.setdefault(o["id"], []).append(cv.line(p, q, color(o["id"]), 1))
        if o["id"] in at and o.get("mirror") and isinstance(o["mirror"], list):
            x0, y0, x1, y1 = o["mirror"]; z = spec.size_of(o)[2] / 2 - o.get("cornice", 0); c = []
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                dx, dz = spec.yaw_xz(o.get("yaw_deg", 0.), x, z); c.append([o["pos"][0] + dx, o["pos"][1] + y, o["pos"][2] + dz])
            for p, q in zip(c, c[1:] + c[:1]):
                cv.line(p, q, color(o["id"]), 1)
    for k, o in enumerate(J["room"].get("openings", [])):
        n = o.get("id", f"{o['kind']}_{k}")
        if only is None or n in only:
            c = [spec.on_wall(J, o["wall"], s, y)[0] for s, y in ((o["s0"], o["y0"]), (o["s1"], o["y0"]), (o["s1"], o["y1"]), (o["s0"], o["y1"]))]
            for p, q in zip(c, c[1:] + c[:1]):
                at.setdefault(n, []).append(cv.line(p, q, color(n), width))
    return at


def shell(cv, J):
    H = J["room"]["height"]
    for w in spec.walls(J):
        A, B = w["A"], w["B"]
        for a, b in (((A[0], 0, A[1]), (B[0], 0, B[1])), ((A[0], H, A[1]), (B[0], H, B[1])), ((A[0], 0, A[1]), (A[0], H, A[1]))):
            cv.line(a, b, (255, 255, 255), 1)


def overlays(J, views, out, only=None, contact=True):
    """One picture per photo. Objects at their place in that photo's session."""
    for n, v in views.items():
        cv = Canvas(v); K = spec.for_session(J, "ABCDEFGH"[v.session]); shell(cv, K)
        for o, px in _wireframes(cv, K, only).items():
            px = np.vstack(px); see = px[px[:, 2] == 0]
            if len(see) >= max(4, .12 * len(px)):                 # label only what is really visible here
                cv.label((np.median(see[:, 0]), see[:, 1].min() + 14), o, color(o))
        cv.save(out / f"{n}.jpg")
    if contact:
        from ..capture.overlay import contact as sheet
        sheet([out / f"{n}.jpg" for n in views], out / "all.jpg")


def closeups(J, views, answer, out, size=760, limit=4):
    """One object in all photos it was read in, zoomed: fitted outline, crosses where the points were read, thin red line to the fitted point."""
    i = answer["id"]; tiles = []
    for n in list(answer.get("points", {})):
        v = views[n]; cv = Canvas(v, max(v.size)); pts = answer["points"][n]; k = T.unit(v); K = spec.for_session(J, "ABCDEFGH"[v.session])
        q = np.array([p[:2] for p in pts.values()]) * k
        wd = max(2, round(max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 200 * k) / 380)); px = _wireframes(cv, K, {i}, wd).get(i)
        for name, p in pts.items():
            cv.cross((p[0] * k, p[1] * k), (255, 60, 60) if len(p) < 3 else (255, 190, 60), 7 * wd)
        lo, hi = q.min(0), q.max(0)
        if px:
            see = np.vstack(px)[:, :2]; lo, hi = np.minimum(lo, np.percentile(see, 2, 0)), np.maximum(hi, np.percentile(see, 98, 0))
        m = .1 * max(hi - lo) + 20 * k; x0, y0 = np.maximum(0, lo - m).astype(int); x1, y1 = np.minimum(v.size, hi + m).astype(int)
        t = cv.im[y0:y1, x0:x1]; s = size / max(t.shape[:2]); t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        cv2.putText(t, f"{i} in {n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(t, f"{i} in {n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.pad(t, ((0, size - t.shape[0]), (0, size - t.shape[1]), (0, 0)))[:size, :size])
    files = []
    for p in range(0, len(tiles), limit):
        g = tiles[p:p + limit]; g += [np.zeros_like(g[0])] * (-len(g) % 2); S = np.vstack([np.hstack(g[r:r + 2]) for r in range(0, len(g), 2)])
        f = out / f"{i}{f'_{p // limit + 1}' if p else ''}.jpg"; f.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(f), S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); files.append(f)
    return files
