"""A small z-buffer renderer (numba): silhouettes, depth and face ids for fitting, and shaded previews without Blender."""
import numpy as np
from numba import njit


@njit(cache=True)
def _fill(uv, z, F, w, h):
    D = np.full((h, w), np.inf, np.float32); I = np.full((h, w), -1, np.int32)
    for i in range(len(F)):
        a, b, c = F[i, 0], F[i, 1], F[i, 2]
        if z[a] <= .05 or z[b] <= .05 or z[c] <= .05: continue
        x0, y0, x1, y1, x2, y2 = uv[a, 0], uv[a, 1], uv[b, 0], uv[b, 1], uv[c, 0], uv[c, 1]
        A = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(A) < 1e-9: continue
        ia, ib, ic = 1 / z[a], 1 / z[b], 1 / z[c]
        for y in range(max(0, int(np.ceil(min(y0, y1, y2) - .5))), min(h - 1, int(np.floor(max(y0, y1, y2) - .5))) + 1):
            for x in range(max(0, int(np.ceil(min(x0, x1, x2) - .5))), min(w - 1, int(np.floor(max(x0, x1, x2) - .5))) + 1):
                px, py = x + .5, y + .5
                l1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / A; l2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / A; l0 = 1 - l1 - l2
                if l0 < 0 or l1 < 0 or l2 < 0: continue
                d = 1 / (l0 * ia + l1 * ib + l2 * ic)
                if d < D[y, x]: D[y, x] = d; I[y, x] = i
    return D, I


def render(V, F, K, R, t, w, h):
    """World vertices -> (z-depth, inf where empty; index of the face, -1 where empty), OpenCV camera, pixel centres at .5."""
    X = np.asarray(V, float) @ np.asarray(R).T + t; z = X[:, 2]; q = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return _fill(np.c_[K[0][0] * X[:, 0] / q + K[0][2], K[1][1] * X[:, 1] / q + K[1][2]], z, np.asarray(F, np.int64), int(w), int(h))


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def look_at(eye, target, f=1.6, w=400, h=400):
    eye, target = np.asarray(eye, float), np.asarray(target, float); z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z])
    return np.array([[f * h, 0, w / 2], [0, f * h, h / 2], [0, 0, 1.]]), R, -R @ eye


def shade(V, F, cam, w, h, colors=None, bg=(225, 222, 216), smooth=True, ss=2):
    """Preview picture (uint8 RGB): two soft lights, a little gloss. colors = one linear RGB per face."""
    K, R, t = cam; K = np.diag([ss, ss, 1.]) @ K; W, H = w * ss, h * ss; D, I = render(V, F, K, R, t, W, H); m = I >= 0
    im = np.tile(np.array(bg, float) / 255, (H, W, 1)) ** 2.2; y, x = np.nonzero(m); f = I[m]; d = D[m]
    P = (np.c_[(x + .5 - K[0, 2]) / K[0, 0] * d, (y + .5 - K[1, 2]) / K[1, 1] * d, d] - t) @ R; view = -(P + R.T @ t); view /= np.linalg.norm(view, axis=1, keepdims=True)
    if smooth:
        a, b, c = (V[F[f, k]] for k in range(3)); e = np.cross(b - a, c - a); q = np.maximum((e * e).sum(1), 1e-20)
        l1 = (np.cross(P - a, c - a) * e).sum(1) / q; l2 = (np.cross(b - a, P - a) * e).sum(1) / q; N = vertex_normals(V, F)
        n = N[F[f, 0]] * (1 - l1 - l2)[:, None] + N[F[f, 1]] * l1[:, None] + N[F[f, 2]] * l2[:, None]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    else: n = face_normals(V, F)[f]
    col = np.full((len(f), 3), .45) if colors is None else np.asarray(colors)[f]; s = np.zeros(len(f)); g = np.zeros(len(f))
    for L, p in (((.5, .8, .45), .75), ((-.7, .5, .3), .3), ((0, 1, 0), .15)):
        L = np.array(L) / np.linalg.norm(L); s += p * np.clip(n @ L, 0, 1); hv = L + view; hv /= np.linalg.norm(hv, axis=1, keepdims=True); g += p * np.clip((n * hv).sum(1), 0, 1) ** 40
    im[m] = col * (.18 + s)[:, None] * 1.3 + .06 * g[:, None]
    im = np.clip(im, 0, 1).reshape(h, ss, w, ss, 3).mean((1, 3)); return (im ** (1 / 2.2) * 255).astype(np.uint8)


def four_sides(V, F, colors=None, size=420, up=25, turns=(20, 110, 200, 290), smooth=True):
    """Contact sheet: the mesh from four headings (degrees; 0 = its front), slightly from above."""
    lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; r = np.linalg.norm(hi - lo) / 2; e = np.radians(up); out = []
    for a in np.radians(turns): out.append(shade(V, F, look_at(c + 4.2 * r * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]), c, 1.9, size, size), size, size, colors, smooth=smooth))
    return np.hstack(out)
