"""Pictures to judge a fit by: the photo with every object's outline drawn on it, one colour per object, its id next to it.

    overlays(J, views, out)                 all objects on every photo, <out>/<photo>.jpg
    closeups(J, views, answers, id, out)    one object, all its photos zoomed, with the points that were read

Bright line = should be visible, thin dark line = hidden behind something or by the object itself. The pictures are 1536 px long, so
their pixels are the sheet units of the answers. They show a private home: never commit them.
"""
from __future__ import annotations
import colorsys

import cv2
import numpy as np

from .. import spec
from ..capture import tasks as T
from .solve import leaned

LONG = T.SHEET_LONG
EDGES = [(i, i | b) for i in range(8) for b in (1, 2, 4) if not i & b]


def palette(J):
    """{id: colour}, neighbours in the list as different as possible."""
    ids = [o["id"] for o in J.get("objects", []) + J.get("lights", [])] + [_opening_id(k, o) for k, o in enumerate(J["room"].get("openings", []))]
    return {n: tuple(int(255 * c) for c in colorsys.hsv_to_rgb((.02 + .618034 * k) % 1, (.95, .6, .8)[k % 3], 1.)) for k, n in enumerate(ids)}


def _opening_id(k, o):
    return o.get("id", f"{o['kind']}_{k}")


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


def _wireframes(cv, J, colors, only=None, width=2):
    """Boxes, wires and openings of J (already the right session)."""
    color = colors.__getitem__
    lean = {o["id"]: o for o in J.get("objects", []) if o.get("lean_deg")}; at = {}
    B, owner = spec.boxes({**J, "objects": [{k: v for k, v in o.items() if k != "lean_deg"} for o in J.get("objects", [])]})
    for b, o in zip(B, owner):
        if only is None or o in only:
            X = box_corners(b)
            if o in lean:                                          # spec.boxes are upright: lean the outline as the builder does
                q = lean[o]; R = np.array([[b[6], 0, b[7]], [0, 1, 0], [-b[7], 0, b[6]]]); X = np.array([leaned(x, q["lean_deg"]) for x in (X - q["pos"]) @ R]) @ R.T + q["pos"]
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
        n = _opening_id(k, o)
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
    colors = palette(J)
    for n, v in views.items():
        cv = Canvas(v); K = spec.for_session(J, "ABCDEFGH"[v.session]); shell(cv, K)
        for o, px in _wireframes(cv, K, colors, only).items():
            px = np.vstack(px); see = px[px[:, 2] == 0]
            if len(see) >= max(4, .12 * len(px)):                 # label only what is really visible here
                cv.label((np.median(see[:, 0]), see[:, 1].min() + 14), o, colors[o])
        cv.save(out / f"{n}.jpg")
    if contact:
        from ..capture.overlay import contact as sheet
        sheet([out / f"{n}.jpg" for n in views], out / "all.jpg")


def closeups(J, views, answer, out, height=620, width=1540):
    """One object in all photos it was read in, zoomed: fitted outline, red crosses where the points were read (orange: hidden ones)."""
    i = answer["id"]; T_ = []
    for n, pts in answer.get("points", {}).items():
        v = views[n]; cv = Canvas(v, max(v.size)); k = T.unit(v); K = spec.for_session(J, "ABCDEFGH"[v.session])
        q = np.array([p[:2] for p in pts.values()]) * k; wd = max(2, round(max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 150 * k) / 380)); px = _wireframes(cv, K, palette(J), {i}, wd).get(i)
        for p in pts.values():
            cv.cross((p[0] * k, p[1] * k), (255, 60, 60) if len(p) < 3 else (255, 170, 40), 6 * wd)
        lo, hi = q.min(0), q.max(0)
        if px:
            see = np.vstack(px)[:, :2]; lo, hi = np.minimum(lo, np.percentile(see, 2, 0)), np.maximum(hi, np.percentile(see, 98, 0))
        m = .08 * max(hi - lo) + 20 * k; x0, y0 = np.maximum(0, lo - m).astype(int); x1, y1 = np.minimum(v.size, hi + m).astype(int)
        t = cv.im[y0:y1, x0:x1]; s = min(height / t.shape[0], .62 * width / t.shape[1]); t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        cv2.rectangle(t, (0, 0), (10 * len(i + n) + 40, 24), (0, 0, 0), -1); cv2.putText(t, f"{i} in {n}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA); T_.append(t)
    rows, files = [], []
    for t in T_:                                                  # rows of pictures, two rows per page
        if rows and sum(q.shape[1] + 6 for q in rows[-1]) + t.shape[1] <= width: rows[-1].append(t)
        else: rows.append([t])
    for p in range(0, len(rows), 2):
        R = []
        for r in rows[p:p + 2]:
            h = max(q.shape[0] for q in r); S = np.zeros((h + 6, width, 3), np.uint8); x = 0
            for q in r: S[:q.shape[0], x:x + q.shape[1]] = q; x += q.shape[1] + 6
            R.append(S)
        f = out / f"{i}{f'_{p // 2 + 1}' if p else ''}.jpg"; f.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(f), np.vstack(R)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); files.append(f)
    return files


def tiles(views, points, out, half=32, cols=4, size=380, fitted=None):
    """Very close crops to read or check single points: points = [(photo, label, x, y)] in sheet units, with a 5 or 10 unit grid.
    `half`: half the width of a crop in sheet units. fitted = {(photo, label): (x, y)} adds a green cross where the fit puts it. -> page files"""
    from ..capture.sheets import grid_sheet
    full, T_ = {}, []
    for n, label, x, y in points:
        v = views[n]; full.setdefault(n, v.rgb()); marks = [(x, y, "", (255, 60, 60))] if fitted is None or (n, label) not in fitted else [(x, y, "", (255, 60, 60)), (*fitted[n, label], "", (60, 255, 90))]
        T_.append(grid_sheet(v, (x - half, y - half, x + half, y + half), step=5 if half <= 25 else 10, marks=marks, full=full[n], size=size, title=f"{n[-4:]} {label}"))
    H, W = max(t.shape[0] for t in T_), max(t.shape[1] for t in T_); T_ = [np.pad(t, ((0, H - t.shape[0]), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in T_]; per = cols * 3; files = []
    for p in range(0, len(T_), per):
        g = T_[p:p + per]; g += [np.full_like(T_[0], 255)] * (-len(g) % cols); S = np.vstack([np.hstack(g[r:r + cols]) for r in range(0, len(g), cols)])
        f = out.with_name(f"{out.stem}{f'_{p // per + 1}' if p else ''}.jpg"); f.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(f), S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); files.append(f)
    return files


def wall_view(J, view, wall, area, out, px_per_m=None, size=1480):
    """A piece of a wall (area = s0, s1, y0, y1 in metres: along the wall and up) as if photographed straight on, with a grid in centimetres.
    What lies flat on the wall can be read in metres here: notes, pictures, hooks. Things that stand out from the wall are shifted."""
    s0, s1, y0, y1 = area; z = px_per_m or min(size / (s1 - s0), size / (y1 - y0)); W, H = round((s1 - s0) * z), round((y1 - y0) * z)
    c = np.array([spec.on_wall(J, wall, s, y)[0] for s, y in ((s0, y1), (s1, y1), (s1, y0), (s0, y0))]); flip = _seen_from_left(J, wall)
    px, d = view.project(c); M = cv2.getPerspectiveTransform(px.astype(np.float32), np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    im = cv2.warpPerspective(view.rgb(), M, (W, H), flags=cv2.INTER_AREA)
    if flip:
        im = im[:, ::-1].copy()                                   # s grows to the left when you look at this wall
    from ..capture.sheets import EDGE
    S = np.full((H + 2 * EDGE, W + 2 * EDGE, 3), 255, np.uint8); step = next(q for q in (.01, .02, .05, .1, .2, .5) if q * z >= 45)
    for k in range(int(np.ceil(s0 / step - 1e-6)), int(np.floor(s1 / step + 1e-6)) + 1):
        x = round((s1 - k * step if flip else k * step - s0) * z); x = min(x, W - 1); im[:, x] = im[:, x] * .5 + np.array([255, 40, 160]) * .5
        for y in (EDGE - 8, H + EDGE + 16): cv2.putText(S, f"{100 * k * step:.0f}", (EDGE + x - 10, y), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
    for k in range(int(np.ceil(y0 / step - 1e-6)), int(np.floor(y1 / step + 1e-6)) + 1):
        y = min(round((y1 - k * step) * z), H - 1); im[y] = im[y] * .5 + np.array([255, 40, 160]) * .5
        for x in (2, W + EDGE + 3): cv2.putText(S, f"{100 * k * step:.0f}", (x, EDGE + y + 4), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
    S[EDGE:EDGE + H, EDGE:EDGE + W] = im; out.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def _seen_from_left(J, wall):
    """Does s run from right to left for somebody in the room who looks at the wall?"""
    w = spec.walls(J)[wall]; right = np.array([w["n"][1], -w["n"][0]]); return right @ w["u"] < 0
