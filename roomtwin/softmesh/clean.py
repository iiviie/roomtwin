"""Make a generated or downloaded mesh usable: no floating bits, no spikes, even triangles, feet on the ground, close to what was measured."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from .hull import fair, laplacian
from .raster import render


def pieces(V, F, keep=.02):
    """Drop pieces with less than `keep` of the biggest one's faces."""
    from scipy.sparse.csgraph import connected_components
    c = connected_components(sp.coo_matrix((np.ones(2 * len(F)), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(V), len(V))))[1][F[:, 0]]; n = np.bincount(c); F = F[n[c] > keep * n.max()]; u, i = np.unique(F, return_inverse=True); return V[u], i.reshape(-1, 3)


def despike(V, F, limit=2.2, rounds=8):
    """Pull thin spikes back: corners that stand far off the average of their neighbours, compared with the edge length around them."""
    L = laplacian(F, len(V)); E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).mean()
    for _ in range(rounds): d = L @ (L @ V); n = np.linalg.norm(d, axis=1); bad = np.clip(n / (limit * np.median(n) + .02 * e) - 1, 0, 1)[:, None]; V = V + .8 * bad * (L @ V)
    return V


def symmetric(V, F, res=160, axis=0):
    """Average of a shape and its mirror image, taken as solids on a grid: repairs waves and one-sided lumps of things that are symmetric."""
    import trimesh
    from .surfacenets import surface_nets
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    m = trimesh.Trimesh(V, F, process=False); h = float(np.ptp(V, axis=0).max() / res); g = m.voxelized(h).fill(); G = np.pad(g.matrix, 4); o = g.translation - 4 * h; M = np.flip(G, axis); s = lambda A: gaussian_filter(distance_transform_edt(~A) - distance_transform_edt(A), .8)
    X, Q = surface_nets((s(G) + s(M)) / 2); return X * h + o, Q


def load(path, faces=20000, rounds=6, sym=False):
    """File -> cleaned V, F: footprint centred, lowest point at 0, longest footprint side 1."""
    import trimesh
    from .decimate import reduce
    m = trimesh.load(str(path), force="mesh"); m.merge_vertices(); V, F = pieces(np.asarray(m.vertices, float), np.asarray(m.faces, int))
    if sym: V, F = symmetric(V, F)
    V, F = reduce(fair(despike(V, F), F, rounds), F, faces); lo, hi = V.min(0), V.max(0); return (V - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) / max(hi[0] - lo[0], hi[2] - lo[2]), F


def coarse(V, F, cell=.035):
    """A few thousand triangles for the pose search: corners merged per little cube."""
    k = np.unique(np.floor(V / cell).astype(int), axis=0, return_inverse=True)[1].ravel(); n = k.max() + 1; P = np.stack([np.bincount(k, V[:, i], n) for i in range(3)], 1) / np.bincount(k, minlength=n)[:, None]; G = k[F]; G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]; return P, np.unique(G, axis=0)


def snap(V, F, views, masks, rounds=4, stiff=3., reach=.10):
    """Bend a placed mesh onto the measured surface: seen corners move along the line of sight, hidden ones follow smoothly."""
    n = len(V); L = laplacian(F, n); H = L.T @ L
    for r in range(rounds):
        T, w = np.zeros((n, 3)), np.zeros(n)
        for v, M in masks.items():
            import cv2
            d = views[v].depth(); h, b = d.depth_m.shape; m = cv2.erode(cv2.resize(M.astype(np.uint8), (b, h), interpolation=cv2.INTER_NEAREST), np.ones((5, 5))) > 0; D, _ = render(V, F, d.K, d.R, d.t, b, h); X = V @ d.R.T + d.t; x, y = (X[:, 0] / X[:, 2] * d.K[0, 0] + d.K[0, 2]).astype(int), (X[:, 1] / X[:, 2] * d.K[1, 1] + d.K[1, 2]).astype(int)
            ok = (X[:, 2] > .1) & (x >= 0) & (y >= 0) & (x < b) & (y < h); i = np.nonzero(ok)[0]; i = i[(X[i, 2] < D[y[i], x[i]] + .01) & m[y[i], x[i]] & d.mask[y[i], x[i]]]; e = d.depth_m[y[i], x[i]] - X[i, 2]; k = np.abs(e) < reach; i, e = i[k], e[k]; T[i] += (X[i] * (e / X[i, 2])[:, None]) @ d.R; w[i] += 1
        W = sp.diags(np.minimum(w, 1.)); b = T / np.maximum(w, 1)[:, None] * (w > 0)[:, None]; A = (W + stiff * 4. ** (rounds - r) * H + 1e-6 * sp.identity(n)).tocsr(); V = V + np.stack([cg(A, W @ b[:, k], rtol=1e-4, maxiter=300, M=sp.diags(1 / A.diagonal()))[0] for k in range(3)], 1)
    return V
