"""Head proxy (python -m roomtwin.light.head rebuilds the table in 8 s): a displaced ellipsoid with nose / brow / eye sockets, reduced to a small table.

The table T[r, d] is the mean over face region r of max(0, n.d) * selfvisible(d) for 2562 directions d.
A light sample of intensity I (cd) at distance D (m) in direction d from the region then gives E_r = I / D^2 * T[r, d] lux.
So nose shadows, shaded eye sockets and "lit from behind" are all in the table, and lighting a head costs a lookup.

Head frame: +x = the person's LEFT, +y = up, +z = where the nose points. Metres, origin between the ears at eye height.
"""
from __future__ import annotations
import os
import numpy as np

CACHE = os.path.join(os.path.dirname(__file__), "head_table.npz")
AX = np.array([0.075, 0.115, 0.098])  # half width, half height, half depth of an average adult head


def icosphere(n):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(n):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        m = v[u].mean(1)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        a, b, c = np.split(inv + len(v), 3)
        f = np.concatenate([np.c_[f[:, 0], a, c], np.c_[f[:, 1], b, a], np.c_[f[:, 2], c, b], np.c_[a, b, c]])
        v = np.concatenate([v, m])
    return v, f


def radius(d):
    """Distance from the head centre to the surface along unit direction(s) d."""
    r = 1 / np.sqrt(((d / AX) ** 2).sum(-1))
    p = d * r[..., None]
    x, y, front = p[..., 0], p[..., 1], np.clip(d[..., 2] * 4, 0, 1)
    g = lambda cx, cy, sx, sy: np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    s = np.clip((0.006 - y) / 0.046, 0, 1)                         # 0 at the nose root, 1 at the tip
    nose = (0.003 + 0.021 * s) * np.exp(-0.5 * (x / (0.007 + 0.004 * s)) ** 2)
    nose *= np.clip((0.016 - y) / 0.012, 0, 1) * np.clip((y + 0.049) / 0.007, 0, 1)
    eyes = -0.011 * (g(0.032, -0.001, 0.013, 0.009) + g(-0.032, -0.001, 0.013, 0.009))
    brow = 0.007 * np.exp(-0.5 * ((y - 0.020) / 0.007) ** 2) * np.clip((0.055 - np.abs(x)) / 0.015, 0, 1)
    cheek = 0.004 * (g(0.045, -0.030, 0.014, 0.012) + g(-0.045, -0.030, 0.014, 0.012))
    mouth = 0.004 * g(0, -0.066, 0.018, 0.007)
    chin = 0.007 * g(0, -0.098, 0.016, 0.012)
    return r + front * (nose + eyes + brow + cheek + mouth + chin)


def mesh(n=5):
    d, f = icosphere(n)
    v = d * radius(d)[:, None]
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn, area = np.zeros_like(v), np.zeros(len(v))
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
        np.add.at(area, f[:, k], np.linalg.norm(fn, axis=1) / 6)
    return v, vn / np.linalg.norm(vn, axis=1, keepdims=True), area, f


def regions(v, vn):
    x, y, z = v.T
    fr = z > 0.02
    R = {
        "forehead": fr & (y > 0.036) & (y < 0.072) & (np.abs(x) < 0.040),
        "cheek_left": fr & (x > 0.028) & (x < 0.058) & (y < -0.018) & (y > -0.055),
        "cheek_right": fr & (x < -0.028) & (x > -0.058) & (y < -0.018) & (y > -0.055),
        "eye_left": fr & (((x - 0.032) / 0.014) ** 2 + ((y + 0.001) / 0.009) ** 2 < 1),
        "eye_right": fr & (((x + 0.032) / 0.014) ** 2 + ((y + 0.001) / 0.009) ** 2 < 1),
        "nose": fr & (np.abs(x) < 0.009) & (y < 0.0) & (y > -0.045),
        "mouth_chin": fr & (np.abs(x) < 0.022) & (y < -0.056) & (y > -0.105),
        "crown": y > 0.090,
        "hair_left": (x > 0.050) & (z < 0.0) & (y > 0),
        "hair_right": (x < -0.050) & (z < 0.0) & (y > 0),
        "hair_back": (z < -0.06) & (y > 0),
    }
    return R


def self_visibility(v, vn, dirs):
    """bool (V, D): ray from vertex v along dirs leaves the head. Ray-marched against the radius map."""
    H, W = 512, 1024
    th = (np.arange(H) + .5) / H * np.pi
    ph = (np.arange(W) + .5) / W * 2 * np.pi - np.pi
    T, P = np.meshgrid(th, ph, indexing="ij")
    rmap = radius(np.stack([np.sin(T) * np.sin(P), np.cos(T), np.sin(T) * np.cos(P)], -1)).astype(np.float32)
    ts = (0.16 * np.linspace(0.02, 1, 36) ** 1.7).astype(np.float32)
    out = np.zeros((len(v), len(dirs)), bool)
    p0 = (v + 0.0012 * vn).astype(np.float32)
    dirs = dirs.astype(np.float32)
    for i in range(len(v)):
        idx = np.nonzero(dirs @ vn[i].astype(np.float32) > 0)[0]
        p = p0[i] + ts[:, None, None] * dirs[idx]                    # (T, D, 3)
        r = np.sqrt((p ** 2).sum(-1))
        a = np.clip((np.arccos(np.clip(p[..., 1] / r, -1, 1)) / np.pi * H).astype(int), 0, H - 1)
        b = np.clip(((np.arctan2(p[..., 0], p[..., 2]) + np.pi) / (2 * np.pi) * W).astype(int), 0, W - 1)
        out[i, idx] = ~(r < rmap[a, b] - 0.0004).any(0)
    return out


def build(path=CACHE):
    v, vn, area, _ = mesh(5)
    dirs, _ = icosphere(4)
    names, T, C, N = [], [], [], []
    for name, m in regions(v, vn).items():
        vis = self_visibility(v[m], vn[m], dirs)
        w = area[m] / area[m].sum()
        T.append(w @ (np.clip(vn[m] @ dirs.T, 0, None) * vis))
        C.append(w @ v[m]); N.append(w @ vn[m]); names.append(name)
    np.savez_compressed(path, names=names, T=np.array(T, np.float32), centroid=np.array(C, np.float32),
                        normal=np.array(N, np.float32), dirs=dirs.astype(np.float32))


def load():
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    import time
    t = time.time(); build(); print("built in %.1f s" % (time.time() - t), os.path.getsize(CACHE) // 1024, "kB")
    h = load(); d = h["dirs"]
    for el, az in [(0, 0), (30, 0), (30, 40), (30, -40), (45, 0), (60, 0), (80, 0), (0, 90), (-20, 0), (20, 150)]:
        e, a = np.radians([el, az]); q = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        k = np.argsort(-(d @ q))[:3]
        print("el %3d az %4d " % (el, az), " ".join("%s %.2f" % (n[:11], x) for n, x in zip(h["names"], h["T"][:, k].mean(1))))
