"""Synthetic test room for developing the viewer before real reconstructions exist.

Writes viewer/test/room.ply (binary point cloud, metres, Y-up, floor at y=0) and
viewer/test/cams.json (+ rendered fake photos viewer/test/cam_*.jpg) in the same
format the real pipeline is expected to produce.

Room: 3.4 m (x) x 3.0 m (z) x 2.9 m (y), origin at the floor centre.
  -Z wall: light blue, with a checker poster      +Z wall: beige, door opening 0.9 x 2.1 m
  -X wall: sage green, with a window              +X wall: terracotta
  desk 1.2 x 0.6 x 0.75 m against the -Z wall, a cylindrical "purifier" in the +X/-Z corner.

Usage:  .venv/bin/python scripts/make_test_room.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer" / "test"
W, D, H = 3.4, 3.0, 2.9          # x, z, y extents in metres
X0, X1, Z0, Z1 = -W / 2, W / 2, -D / 2, D / 2
STEP = 0.012                     # sampling step (m)
NOISE = 0.002                    # gaussian surface noise (m)
DOOR = (0.45, 1.35, 2.10)        # door in +Z wall: x from, x to, height
DESK = (-1.2, 0.0, Z0, Z0 + 0.6, 0.75)   # x0, x1, z0, z1, height
PUR = (1.25, -1.05, 0.18, 0.60)  # purifier cx, cz, radius, height
rng = np.random.default_rng(0)


def grid(u0, u1, v0, v1, step=STEP):
    us = np.arange(u0, u1 + 1e-9, step)
    vs = np.arange(v0, v1 + 1e-9, step)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uu = uu + rng.uniform(-step / 3, step / 3, uu.shape)
    vv = vv + rng.uniform(-step / 3, step / 3, vv.shape)
    return np.clip(uu.ravel(), u0, u1), np.clip(vv.ravel(), v0, v1)


def shade(base, n, y, extra=None):
    base = np.asarray(base, float)
    c = np.tile(base, (n, 1))
    # soft "lighting": brighter higher up, slight random grain
    c *= (0.82 + 0.18 * np.clip(y / H, 0, 1))[:, None]
    c *= rng.normal(1.0, 0.03, (n, 1))
    if extra is not None:
        c = extra(c)
    return np.clip(c, 0, 255)


parts = []


def add(p, c):
    parts.append((np.asarray(p, np.float32), np.asarray(c, np.float32)))


# floor: wood planks along x
u, v = grid(X0, X1, Z0, Z1)
p = np.c_[u, np.zeros_like(u), v]
plank = (np.floor((v - Z0) / 0.18) % 2).astype(float)
c = shade([150, 105, 70], len(u), np.full(len(u), H * 0.4))
c *= (0.9 + 0.1 * plank)[:, None]
add(p, c)

# ceiling
u, v = grid(X0, X1, Z0, Z1)
add(np.c_[u, np.full_like(u, H), v], shade([235, 235, 228], len(u), np.full(len(u), H)))

# -Z wall (z = Z0), light blue + checker poster
u, y = grid(X0, X1, 0, H)
c = shade([150, 185, 215], len(u), y)
poster = (u > -1.0) & (u < -0.2) & (y > 1.2) & (y < 2.0)
chk = ((np.floor((u + 1.0) / 0.1) + np.floor((y - 1.2) / 0.1)) % 2).astype(bool)
c[poster & chk] = [30, 30, 35]
c[poster & ~chk] = [240, 240, 240]
add(np.c_[u, y, np.full_like(u, Z0)], c)

# +Z wall (z = Z1), beige, door opening (no points) + door frame trim
u, y = grid(X0, X1, 0, H)
keep = ~((u > DOOR[0]) & (u < DOOR[1]) & (y < DOOR[2]))
u, y = u[keep], y[keep]
c = shade([225, 205, 170], len(u), y)
trim = ((np.abs(u - DOOR[0]) < 0.05) | (np.abs(u - DOOR[1]) < 0.05) | (np.abs(y - DOOR[2]) < 0.05)) & (u > DOOR[0] - 0.05) & (u < DOOR[1] + 0.05) & (y < DOOR[2] + 0.05)
c[trim] = [250, 250, 250]
add(np.c_[u, y, np.full_like(u, Z1)], c)

# -X wall (x = X0), sage green + window
v, y = grid(Z0, Z1, 0, H)
c = shade([140, 170, 135], len(v), y)
win = (v > -0.6) & (v < 0.6) & (y > 0.9) & (y < 2.2)
c[win] = [200, 225, 245]
frame = win & ((np.abs(v) < 0.02) | (np.abs(y - 1.55) < 0.02))
c[frame] = [255, 255, 255]
add(np.c_[np.full_like(v, X0), y, v], c)

# +X wall (x = X1), terracotta
v, y = grid(Z0, Z1, 0, H)
add(np.c_[np.full_like(v, X1), y, v], shade([200, 120, 90], len(v), y))

# desk: top + front + two sides (back is against the wall)
dx0, dx1, dz0, dz1, dh = DESK
u, v = grid(dx0, dx1, dz0, dz1)
add(np.c_[u, np.full_like(u, dh), v], shade([90, 70, 55], len(u), np.full(len(u), dh)))
u, y = grid(dx0, dx1, 0, dh)
add(np.c_[u, y, np.full_like(u, dz1)], shade([75, 58, 45], len(u), y))
for xx in (dx0, dx1):
    v, y = grid(dz0, dz1, 0, dh)
    add(np.c_[np.full_like(v, xx), y, v], shade([70, 54, 42], len(v), y))

# purifier: white cylinder + dark top grille
cx, cz, r, ph = PUR
a2, y2 = np.meshgrid(np.arange(0, 2 * math.pi, STEP / r), np.arange(0, ph, STEP), indexing="ij")
a2, y2 = a2.ravel(), y2.ravel()
add(np.c_[cx + r * np.cos(a2), y2, cz + r * np.sin(a2)], shade([238, 238, 238], len(a2), y2))
rr, aa = np.meshgrid(np.arange(0, r, STEP), np.arange(0, 2 * math.pi, STEP / r), indexing="ij")
rr, aa = rr.ravel(), aa.ravel()
add(np.c_[cx + rr * np.cos(aa), np.full_like(rr, ph), cz + rr * np.sin(aa)], shade([60, 60, 65], len(rr), np.full(len(rr), ph)))

P = np.concatenate([p for p, _ in parts])
C = np.concatenate([c for _, c in parts]).astype(np.uint8)
P = P + rng.normal(0, NOISE, P.shape).astype(np.float32)


def write_ply(path, pts, cols):
    n = len(pts)
    hdr = (f"ply\nformat binary_little_endian 1.0\ncomment roomtwin synthetic test room, metres, Y-up\n"
           f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
           f"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(rec.tobytes())


# ---------------------------------------------------------------- fake photos
def look_at(C, target, roll_deg=0.0):
    """World->cam (OpenCV: x right, y down, z forward) for a camera at C looking at target, world Y-up."""
    C, target = np.asarray(C, float), np.asarray(target, float)
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross([0, -1, 0], z)     # right = down x forward
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])          # rows = cam axes in world
    if roll_deg:
        a = math.radians(roll_deg)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        R = Rz @ R
    t = -R @ C
    return R, t


def render(pts, cols, K, R, t, w, h):
    Xc = pts @ R.T + t
    z = Xc[:, 2]
    m = z > 0.05
    Xc, cz, cc = Xc[m], z[m], cols[m]
    u = K[0, 0] * Xc[:, 0] / cz + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / cz + K[1, 2]
    rad = np.clip(np.ceil(K[0, 0] * STEP * 1.1 / cz), 1, 12).astype(int)
    img = np.full((h, w, 3), 20, np.uint8)
    zbuf = np.full(h * w, np.inf)
    idx_all, z_all, c_all = [], [], []
    for r in np.unique(rad):
        sel = rad == r
        uu, vv, zz, ccs = u[sel], v[sel], cz[sel], cc[sel]
        for oy in range(-r + 1, r):
            for ox in range(-r + 1, r):
                px = np.round(uu + ox).astype(int)
                py = np.round(vv + oy).astype(int)
                ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                idx_all.append(py[ok] * w + px[ok])
                z_all.append(zz[ok])
                c_all.append(ccs[ok])
    idx = np.concatenate(idx_all)
    zz = np.concatenate(z_all)
    cc = np.concatenate(c_all)
    order = np.argsort(-zz)  # far first, near last wins
    flat = img.reshape(-1, 3)
    flat[idx[order]] = cc[order]
    return img


FULL_DIAG = math.hypot(36, 24)
cams_spec = [
    # name, centre, target, roll, f35, (w, h)
    ("cam_a_1x", (1.1, 1.45, 1.15), (-0.6, 0.9, -1.4), 2.0, 26, (1008, 756)),
    ("cam_b_portrait", (-1.25, 1.35, 1.05), (0.7, 1.1, -1.4), -1.5, 26, (756, 1008)),
    ("cam_c_0.5x", (1.45, 1.6, 1.3), (-1.0, 0.7, -1.0), 0.0, 13, (1008, 756)),
]
OUT.mkdir(parents=True, exist_ok=True)
cams = []
for name, Cw, tgt, roll, f35, (w, h) in cams_spec:
    R, t = look_at(Cw, tgt, roll)
    f = f35 / FULL_DIAG * math.hypot(w, h)
    K = np.array([[f, 0, w / 2 + 3.0], [0, f, h / 2 - 2.0], [0, 0, 1]])
    img = render(P, C, K, R, t, w, h)
    Image.fromarray(img).save(OUT / f"{name}.jpg", quality=88)
    cams.append(dict(name=name, image_url=f"{name}.jpg", K=K.round(4).tolist(), width=w, height=h,
                     R=R.round(8).tolist(), t=t.round(6).tolist()))

write_ply(OUT / "room.ply", P, C)
(OUT / "cams.json").write_text(json.dumps(cams, indent=1))
print(f"wrote {len(P)} points -> {OUT/'room.ply'}, {len(cams)} cameras -> {OUT/'cams.json'}")
