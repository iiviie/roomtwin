"""Repairs the baked light picture where a surface has too few points in it. Runs when a room is packed, so nothing has to be baked again.

Every flat piece of a surface has its own patch in the picture, about 7 mm of room per point. Two kinds of patches come out badly:
  - hair-thin ones (the 1 mm bevels of a shelf or a laptop) fall between the points: they borrow the place of the larger patch they are the edge of;
  - narrow ones (the 2 cm front of a shelf, the back of a book) are two or three points wide, so the noise of the bake shows as waves: they are averaged along themselves.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse, spatial

THIN, NARROW, WIDE = 1.6, 8, 20                     # points across


def find(D, Z, N):
    """-> dict: triangles of all things in the light picture (global numbers), patch number of each vertex, and how many points wide each patch is"""
    T = [Z["tri"][p["t"][0]:sum(p["t"])] + D["things"][p["thing"]]["v"][0] for p in D["parts"] if D["things"][p["thing"]]["atlas"]]
    if not T: return None
    tri = np.concatenate(T); v = np.unique(tri); thing = np.searchsorted([t["v"][0] for t in D["things"]], v, "right") - 1; _, w = np.unique(np.column_stack([thing, np.round(Z["uv2"][v] * N * 8)]).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); at = np.zeros(len(Z["P"]), np.int64); at[v] = w; W = at[tri]; n = w.max() + 1
    m, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(W) * 2), (np.r_[W[:, 0], W[:, 1]], np.r_[W[:, 1], W[:, 2]])), (n, n)), directed=False); part = np.full(len(Z["P"]), -1); part[v] = lab[w]
    x = Z["uv2"][v] * N; lo, hi = np.full((m, 2), 1e9), np.full((m, 2), -1e9); np.minimum.at(lo, part[v], x); np.maximum.at(hi, part[v], x); owner = np.zeros(m, int); owner[part[v]] = thing
    return {"tri": tri, "part": part, "wide": (hi - lo).min(1), "owner": owner, "N": N}


def borrow(I, Z, bright=None, reach=.03):
    """New light coordinates for the hair-thin patches: those of the nearest corners of one larger patch that faces about the same way
    and is not buried against something (`bright`: mean light per patch). -> uv2, how many had to take one far away"""
    uv, P, N = Z["uv2"].copy(), Z["P"], Z["N"]; part, wide, owner = I["part"], I["wide"], I["owner"]; order = np.argsort(part, kind="stable"); start = np.searchsorted(part[order], np.arange(len(wide) + 1)); of = lambda c: order[start[c]:start[c + 1]]; lost = 0
    for t in np.unique(owner[wide < THIN]):
        big = np.flatnonzero((owner == t) & (wide >= THIN)); lit = big if bright is None else big[bright[big] > .15 * np.median(bright[big])]; big = lit if len(lit) else big; thin = np.flatnonzero((owner == t) & (wide < THIN))
        if not len(big): lost += len(thin); continue
        B = np.concatenate([of(c) for c in big]); tree = spatial.cKDTree(P[B]); k = min(16, len(B))
        for c in thin:
            q = of(c); d, i = tree.query(P[q], k); d, i = d.reshape(len(q), k), i.reshape(len(q), k); cost = d + .006 * (1 - np.einsum("ijk,ik->ij", N[B[i]], N[q])); cand, inv = np.unique(part[B[i]], return_inverse=True); C = np.full((len(q), len(cand)), .1); np.minimum.at(C, (np.repeat(np.arange(len(q)), k), inv.ravel()), cost.ravel()); best = cand[C.sum(0).argmin()]
            b = of(best); e = np.linalg.norm(P[q][:, None] - P[b][None], axis=2); j = e.argmin(1)
            if e[np.arange(len(q)), j].max() > reach: lost += 1; j[:] = np.unravel_index(e.argmin(), e.shape)[1]      # nothing at its edge: one place for all of it
            uv[q] = Z["uv2"][b[j]]
    return uv, lost


def brightness(I, Z, pictures):
    """Mean light of each patch over all baked layers, each layer counted alike. Read at the middle of every triangle."""
    N = I["N"]; u = Z["uv2"][I["tri"]]; e = np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0])) + 1e-12; c = I["part"][I["tri"][:, 0]]; x = np.clip((u.mean(1) * N).astype(int), 0, N - 1); s = np.zeros(len(I["wide"]))
    for A in pictures: v = A[x[:, 1], x[:, 0]].mean(1).astype(np.float64); s += np.bincount(c, v * e, len(s)) / max(v.mean(), 1e-9)
    return s / np.maximum(np.bincount(c, e, len(s)), 1e-12)


def outline(I, Z):
    """Which narrow patch owns each point of the picture (0 = none), and the same grown by two points: what lies just outside is read too when a surface is drawn."""
    N = I["N"]; im = Image.new("I", (N, N)); d = ImageDraw.Draw(im); c = I["part"][I["tri"][:, 0]]; w = I["wide"][c]
    for t, k in zip((Z["uv2"][I["tri"]] * N - .5)[(w >= THIN) & (w < WIDE)].tolist(), c[(w >= THIN) & (w < WIDE)].tolist()): d.polygon([tuple(p) for p in t], fill=k + 1, outline=k + 1)
    M = np.asarray(im).astype(np.int32); G = ndimage.grey_dilation(M, size=(5, 5)); return M, np.where(M > 0, M, G)


def even(A, I, M, G):
    """The light picture A (row 0 = bottom) with the noise in narrow patches averaged out, never across the border of a patch."""
    A = A.copy(); N = I["N"]; y, x = np.nonzero(G); own = G[y, x]
    for lo, hi, s in ((THIN, NARROW, 4.5), (NARROW, WIDE, 2.)):
        k = (I["wide"][own - 1] >= lo) & (I["wide"][own - 1] < hi); Y, X, O = y[k], x[k], own[k]; r = int(2.5 * s); g = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
        if not len(Y): continue
        S, W = A.astype(np.float32), (M > 0).astype(np.float32)
        for dy, dx in ((0, 1), (1, 0)):
            c, n = np.zeros((len(Y), 3), np.float32), np.zeros(len(Y), np.float32)
            for i, q in zip(range(-r, r + 1), g):
                yy, xx = np.clip(Y + dy * i, 0, N - 1), np.clip(X + dx * i, 0, N - 1); w = q * W[yy, xx] * (G[yy, xx] == O); c += S[yy, xx] * w[:, None]; n += w
            S, W = S.copy(), W.copy(); S[Y, X] = c / np.maximum(n, 1e-6)[:, None]; W[Y, X] = n > 1e-4
        A[Y, X] = np.where(W[Y, X, None] > 0, S[Y, X], A[Y, X])
    return A
