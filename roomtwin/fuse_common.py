"""Shared helpers for roomtwin.fuse / roomtwin.fuse_eval: metric cameras, per-view depth + images, (un)projection.

Every View is expressed in the METRIC Y-up frame of <method_dir>/metric_transform.json
(x_metric = s * R @ x_recon + t; floor y=0), at a common working resolution (portrait 3:4, e.g. 768x1024).
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .recon_format import load_recon
from .align import transform_cameras
from .images import load_photos

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class View:
    name: str
    K: np.ndarray          # 3x3 at working res (pixel-index convention)
    R: np.ndarray          # metric world->cam
    t: np.ndarray
    w: int
    h: int
    rgb: np.ndarray        # (h,w,3) uint8 at working res
    K_full: np.ndarray
    W_full: int
    H_full: int
    photo: object = None
    mv_depth: np.ndarray | None = None   # multi-view (method) depth, metric z, at working res (nearest-upsampled)
    mv_conf: np.ndarray | None = None
    session: int = 0                     # capture session (EXIF time gap > 20 min starts a new one)
    extra: dict = field(default_factory=dict)

    @property
    def C(self):
        return -self.R.T @ self.t


def scene_of(method_dir):
    p = Path(method_dir).resolve()
    # outputs/<scene>/<method>
    return p.parent.name


def K_resize(K_full, W, H, w, h):
    """Full-res K -> K for a uniform resize to (w,h) in pixel-index convention (pixel centres at integers)."""
    sx, sy = w / W, h / H
    K = K_full.astype(np.float64).copy()
    K[0, 0] *= sx; K[0, 1] *= sx
    K[1, 1] *= sy
    # same convention as geometry.depth_index: full-res coords are continuous, x_index = x_full * sx - 0.5
    K[0, 2] = K_full[0, 2] * sx - 0.5
    K[1, 2] = K_full[1, 2] * sy - 0.5
    return K


def resize_nearest(a, w, h):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)


def load_views(method_dir, work_long=1024, images_dir=None, with_mv=True):
    md = Path(method_dir)
    rec = load_recon(md)
    T = json.loads((md / "metric_transform.json").read_text())
    s, Rm, tm = float(T["scale"]), np.array(T["R"]), np.array(T["t"])
    Rc, tc = transform_cameras(s, Rm, tm, rec["R"], rec["t"])
    scene = scene_of(md)
    images_dir = Path(images_dir) if images_dir else ROOT / "data" / scene / "images"
    photos = {p.name: p for p in load_photos(images_dir)}
    views = []
    for i, n in enumerate(rec["names"]):
        n = str(n)
        Wf, Hf = int(rec["width"][i]), int(rec["height"][i])
        if Wf >= Hf:
            w, h = work_long, int(round(work_long * Hf / Wf))
        else:
            h, w = work_long, int(round(work_long * Wf / Hf))
        ph = photos[n]
        rgb = ph.load_rgb()
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        v = View(name=n, K=K_resize(rec["K"][i], Wf, Hf, w, h), R=Rc[i], t=tc[i], w=w, h=h, rgb=rgb,
                 K_full=rec["K"][i].astype(np.float64), W_full=Wf, H_full=Hf, photo=ph)
        if with_mv and f"depth_{n}" in rec:
            d = rec[f"depth_{n}"].astype(np.float32) * s
            dk = f"depthK_{n}"
            if dk in rec:
                raise NotImplementedError("cropped depth maps (depthK_) not supported yet")
            v.mv_depth = resize_nearest(d, w, h)
            c = rec.get(f"conf_{n}")
            v.mv_conf = resize_nearest(c.astype(np.float32), w, h) if c is not None else np.ones_like(v.mv_depth)
            v.extra["mv_depth_native"] = d
            v.extra["mv_conf_native"] = rec.get(f"conf_{n}")
        views.append(v)
    for v, sidx in zip(views, sessions([v.photo for v in views])):
        v.session = sidx
    return views, T, rec


def sessions(photos, gap_s=20 * 60):
    """Session index per photo from EXIF DateTimeOriginal (sorted by time; a gap > gap_s starts a new session)."""
    import exifread
    from datetime import datetime
    ts = []
    for p in photos:
        try:
            with open(p.path, "rb") as fh:
                t = exifread.process_file(fh, details=False, stop_tag="DateTimeOriginal").get("EXIF DateTimeOriginal")
            ts.append(datetime.strptime(str(t), "%Y:%m:%d %H:%M:%S").timestamp())
        except Exception:  # noqa
            ts.append(None)
    if any(t is None for t in ts):
        return [0] * len(photos)
    order = np.argsort(ts)
    out = [0] * len(photos)
    s = 0
    for a, b in zip(order[:-1], order[1:]):
        out[a] = s
        if ts[b] - ts[a] > gap_s:
            s += 1
        out[b] = s
    return out


def pixel_grid(w, h):
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return u, v


def unproject(D, K, R, t):
    """Depth map (h,w) z-depth -> world points (h,w,3)."""
    h, w = D.shape
    u, v = pixel_grid(w, h)
    x = (u - K[0, 2]) / K[0, 0] * D
    y = (v - K[1, 2]) / K[1, 1] * D
    Xc = np.stack([x, y, D], -1).astype(np.float64)
    return (Xc - t) @ R  # R^T (Xc - t)


def project(X, K, R, t):
    """World points (...,3) -> u, v, z."""
    Xc = X @ R.T + t
    z = Xc[..., 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * Xc[..., 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[..., 1] / zs + K[1, 2]
    return u, v, z


def depth_normals(D, K):
    """Camera-frame normals from a depth map (central differences), and the cosine with the view ray."""
    h, w = D.shape
    u, v = pixel_grid(w, h)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * D, (v - K[1, 2]) / K[1, 1] * D, D], -1)
    dx = np.zeros_like(X); dy = np.zeros_like(X)
    dx[:, 1:-1] = X[:, 2:] - X[:, :-2]
    dy[1:-1] = X[2:] - X[:-2]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nn, 1e-12)
    ray = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)
    cos = -(n * ray).sum(-1)
    n = np.where(cos[..., None] < 0, -n, n)
    return n, np.abs(cos)


def rel_jump(D):
    """Max relative depth difference to the 8 neighbours (per pixel)."""
    Dp = np.pad(D, 1, mode="edge")
    h, w = D.shape
    jump = np.zeros_like(D)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = Dp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            jump = np.maximum(jump, np.abs(nb - D) / np.maximum(np.minimum(nb, D), 1e-6))
    return jump


def depth_edges(D, rel_thr=0.03, dilate=1):
    """Mask of depth discontinuities (max relative jump to 8-neighbours > rel_thr), dilated."""
    Dp = np.pad(D, 1, mode="edge")
    h, w = D.shape
    jump = np.zeros_like(D)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = Dp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            jump = np.maximum(jump, np.abs(nb - D) / np.maximum(np.minimum(nb, D), 1e-6))
    m = jump > rel_thr
    if dilate:
        m = cv2.dilate(m.astype(np.uint8), np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)) > 0
    return m


def bilinear(img, u, v):
    """Sample img (h,w[,c]) at float coords (N,), border-clamped."""
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    u0 = np.floor(u).astype(np.int64); v0 = np.floor(v).astype(np.int64)
    a = (u - u0); b = (v - v0)
    if img.ndim == 3:
        a = a[:, None]; b = b[:, None]
    I = img.astype(np.float32)
    return ((1 - a) * (1 - b) * I[v0, u0] + a * (1 - b) * I[v0, u0 + 1]
            + (1 - a) * b * I[v0 + 1, u0] + a * b * I[v0 + 1, u0 + 1])


def write_ply_points(path, P, C=None):
    """Compact binary PLY: float32 x,y,z (+ uchar red,green,blue) -- what three.js PLYLoader expects."""
    P = np.asarray(P, np.float32)
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if C is not None:
        dt += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    a = np.empty(len(P), dtype=dt)
    a["x"], a["y"], a["z"] = P[:, 0], P[:, 1], P[:, 2]
    if C is not None:
        C = np.clip(np.asarray(C), 0, 255).astype(np.uint8)
        a["red"], a["green"], a["blue"] = C[:, 0], C[:, 1], C[:, 2]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(P)
    hdr += "".join("property %s %s\n" % ("float" if t == "<f4" else "uchar", n) for n, t in dt)
    hdr += "end_header\n"
    with open(path, "wb") as fh:
        fh.write(hdr.encode())
        fh.write(a.tobytes())
