"""Give parts of a mesh their own material from masks in photos (one per garment), with clean borders, and lift parts off as objects.

Why not colours from pixels: shading splits one shirt into blotches (tried with k-means: it looked like camouflage). One flat fabric
colour per mask looks like clothes, and the folds come from the geometry.
"""
import numpy as np, cv2
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from .raster import render, vertex_normals


def label_vertices(V, F, views, masks, order, slack=.015, smooth=1.5, crease=.25, reach=.10):
    """masks = {region: {view: mask}}, order = region names, later ones win where masks overlap. -> scores (n, len(order)): the largest is the
    region. Corners that no mask covers (hidden, or between masks) take over their neighbours' region, or the first region when
    nothing known is within `reach`; borders prefer sharp folds."""
    n, k = len(V), len(order); S = np.zeros((n, k)); known = np.zeros(n, bool)
    for view in dict.fromkeys(v for r in order for v in masks[r]):
        c = views[view]; s = 1536 / max(c.size); w, h = round(c.width * s), round(c.height * s); L = np.full((h, w), -1)
        for i, r in enumerate(order):
            if view in masks[r]: L[masks[r][view]] = i
        e = cv2.morphologyEx((L + 1).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; D, _ = render(V, F, c.K_at(w, h), c.R, c.t, w, h); px, z = c.project(V); q = np.nan_to_num(px * s, nan=-1).astype(int)
        ok = (z > .05) & (q >= 0).all(1) & (q < [w, h]).all(1) & ~known; i = np.nonzero(ok)[0]; x, y = q[i].T; i = i[(z[i] < D[y, x] + slack) & (L[y, x] >= 0) & ~e[y, x]]; x, y = q[i].T
        S[i, L[y, x]] = 1; known[i] = True
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0); N = vertex_normals(V, F); g = np.exp(-(1 - (N[E[:, 0]] * N[E[:, 1]]).sum(1)) / crease) + .12
    A = sp.coo_matrix((np.r_[g, g], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); M = sp.diags(known + 1e-4) + smooth * (sp.diags(np.asarray(A.sum(1)).ravel()) - A)
    d, near = cKDTree(V[known]).query(V[~known]); x0 = S.copy(); x0[~known] = np.where(d[:, None] < reach, S[known][near], np.eye(k)[0]); far = np.zeros(n); far[np.nonzero(~known)[0][d >= reach]] = .02; M = M + sp.diags(far); b = S * known[:, None] + (1e-4 + far[:, None]) * x0
    return np.stack([cg(M, b[:, j], x0=x0[:, j], rtol=1e-4, maxiter=400, M=sp.diags(1 / M.diagonal()))[0] for j in range(k)], 1), known


def cut(V, F, S):
    """Split the triangles where the winning region changes, so that borders are smooth lines. -> V, F, label per face, border corners."""
    L = S.argmax(1); l = L[F]; same = (l[:, 0] == l[:, 1]) & (l[:, 1] == l[:, 2]); keepF, keepL = [F[same]], [l[same][:, 0]]; T, t = F[~same], l[~same]; new = {}; add = []; O, OL = [], []

    def mid(i, j):
        a, b = L[i], L[j]; key = (min(i, j), max(i, j))
        if key not in new:
            p, q = S[i, a] - S[i, b], S[j, b] - S[j, a]; u = np.clip(p / max(p + q, 1e-9), .04, .96); new[key] = len(V) + len(add); add.append(V[i] * (1 - u) + V[j] * u)
        return new[key]
    for (a, b, c), (x, y, z) in zip(T, t):
        for _ in range(3):
            if y == z: break
            a, b, c, x, y, z = b, c, a, y, z, x
        if y == z: p, q = mid(a, b), mid(a, c); O += [(a, p, q), (p, b, c), (p, c, q)]; OL += [x, y, y]
        else:
            p, q, r = mid(a, b), mid(b, c), mid(c, a); m = len(V) + len(add); add.append((V[a] + V[b] + V[c]) / 3); O += [(a, p, m), (p, b, m), (b, q, m), (q, c, m), (c, r, m), (r, a, m)]; OL += [x, y, y, z, z, x]
    W = np.r_[V, np.array(add).reshape(-1, 3)]; return W, np.r_[keepF[0], np.array(O, int).reshape(-1, 3)], np.r_[keepL[0], np.array(OL, int)], np.arange(len(V), len(W))


def relax(V, F, border, rounds=8):
    """Even out the slivers that `cut` leaves next to its lines: corners there slide along the surface, line corners along the line."""
    from .hull import laplacian
    n = len(V); on = np.zeros(n, bool); on[border] = True; A = laplacian(F, n) + sp.identity(n); near = (A @ on > 0) | on; near = (A @ near > 0) & ~on; E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0); E = E[on[E].all(1)]; deg = np.bincount(E.ravel(), minlength=n); V = V.copy()
    for _ in range(rounds):
        N = vertex_normals(V, F); d = A @ V - V; m = np.stack([np.bincount(E.ravel(), V[E[:, ::-1].ravel(), k], n) for k in range(3)], 1) / np.maximum(deg, 1)[:, None] - V; d = np.where(near[:, None], d, np.where((on & (deg == 2))[:, None], m, 0)); V += .5 * (d - N * (d * N).sum(1, keepdims=True))
    return V


def crease(V, F, border, depth=.005, width=.012):
    """Press a soft groove along the borders: one garment ends, the next lies beside or under it."""
    d = cKDTree(V[border]).query(V)[0]; return V - vertex_normals(V, F) * (depth * np.exp(-(d / width) ** 2))[:, None]


def submesh(V, F, m):
    u, i = np.unique(F[m], return_inverse=True); return V[u], i.reshape(-1, 3), u


def rim(F):
    """Directed edges that belong to one triangle only, and that triangle."""
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; _, i, c = np.unique(np.sort(E, 1), axis=0, return_index=True, return_counts=True); e = i[c == 1]; return E[e], np.tile(np.arange(len(F)), 3)[e]


def trim(V, F, L, hole=.16, rounds=25):
    """Clean edge for an open patch: no dangling triangles, small holes closed, the rim an even line instead of saw teeth."""
    for _ in range(12):
        B, f = rim(F); bad = np.bincount(f, minlength=len(F)) > 1; n = np.bincount(B[:, 0], minlength=len(V)) > 1; bad |= n[F].any(1)      # loose corners; two rims meeting in one point
        if not bad.any(): break
        F, L = F[~bad], L[~bad]
    B, f = rim(F); go = dict(zip(B[:, 0].tolist(), B[:, 1].tolist())); lab = dict(zip(B[:, 0].tolist(), L[f].tolist())); newF, newL, newV = [], [], []
    while go:
        a = next(iter(go)); loop = [a]; b = go.pop(a)
        while b != a and b in go: loop.append(b); b = go.pop(b)
        P = V[loop]; size = np.linalg.norm(P - np.roll(P, 1, 0), axis=1).sum()
        if b == a and size < hole: c = len(V) + len(newV); newV.append(P.mean(0)); newF += [(q, p, c) for p, q in zip(loop, loop[1:] + loop[:1])]; newL += [lab[p] for p in loop]
    if newV: V = np.r_[V, np.array(newV)]; F = np.r_[F, np.array(newF)]; L = np.r_[L, newL]
    V, F, _ = submesh(V, F, np.ones(len(F), bool)); B, _ = rim(F); V = V.copy(); n = len(V); prev, nxt = np.arange(n), np.arange(n); nxt[B[:, 0]] = B[:, 1]; prev[B[:, 1]] = B[:, 0]; b = np.unique(B)
    for r in range(rounds): V[b] = V[b] + (.5 if r % 2 == 0 else -.45) * ((V[prev[b]] + V[nxt[b]]) / 2 - V[b])
    return V, F, L


def lift_off(V, F, thick=.008, tuck=.012):
    """An open patch of a surface as a cloth of its own: its rim is rolled in and tucked under. -> V, F, source face of every new face"""
    B, src = rim(F); b = np.unique(B); N = vertex_normals(V, F)[b]
    out = np.zeros((len(V), 3))      # direction out of the patch at each rim corner
    for (p, q), f in zip(B, src): r = V[F[f]].mean(0); m = (V[p] + V[q]) / 2 - r; out[p] += m; out[q] += m
    o = out[b]; o -= N * (o * N).sum(1, keepdims=True); o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
    R = [V[b] + o * thick * .35 - N * thick * .35, V[b] + o * thick * .3 - N * thick * .8, V[b] - o * tuck - N * thick * 1.25]; W = np.r_[V, np.concatenate(R)]; idx = np.full(len(V), -1); idx[b] = np.arange(len(b)); rows = [b] + [len(V) + k * len(b) + np.arange(len(b)) for k in range(3)]; Q, G = [], []
    for k in range(3):
        a0, a1, b0, b1 = rows[k][idx[B[:, 0]]], rows[k][idx[B[:, 1]]], rows[k + 1][idx[B[:, 0]]], rows[k + 1][idx[B[:, 1]]]; Q += [np.c_[a1, a0, b0], np.c_[a1, b0, b1]]; G += [src, src]
    return W, np.r_[F, np.concatenate(Q)], np.r_[np.arange(len(F)), np.concatenate(G)]


def drop_small(V, F, L, area=.0012):
    """Remove loose scraps (pieces under `area` square metres)."""
    from scipy.sparse.csgraph import connected_components
    c = connected_components(sp.coo_matrix((np.ones(2 * len(F)), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(V), len(V))))[1][F[:, 0]]; a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2; m = np.bincount(c, a)[c] > area; V, F, _ = submesh(V, F, m); return V, F, L[m]


def cloth_uv(V, F, g):
    """UV in metres that runs over the folds like the threads of a cloth, per region: a check pattern bends with the blanket instead of
    being projected through it. Least squares: the UV should grow by one metre per metre along the cloth's own two directions."""
    from .kit import box_uv
    uv = np.empty((len(F), 3, 2))
    for k in np.unique(g):
        m = np.nonzero(g == k)[0]; X, Q, _ = submesh(V, F, m); e = [X[Q[:, (i + 2) % 3]] - X[Q[:, (i + 1) % 3]] for i in range(3)]; n = np.cross(e[0], e[1]); A = np.linalg.norm(n, axis=1); ok = A > 1e-10
        if ok.sum() < 20: uv[m] = box_uv(V, F[m]); continue
        n = n / np.maximum(A, 1e-12)[:, None]; mean = (n * A[:, None]).sum(0); mean /= np.linalg.norm(mean); a = np.cross([0, 1., 0], mean); a = a / np.linalg.norm(a) if np.linalg.norm(a) > .2 else np.array([1., 0, 0])
        tu = a - n * (n @ a)[:, None]; tu /= np.maximum(np.linalg.norm(tu, axis=1, keepdims=True), .15); tv = np.cross(n, tu); G = [np.cross(n, e[i]) / np.maximum(A, 1e-10)[:, None] for i in range(3)]      # gradient of each corner's hat function
        N = len(X); L = sum(sp.coo_matrix((A * (G[i] * G[j]).sum(1), (Q[:, i], Q[:, j])), (N, N)) for i in range(3) for j in range(3)).tocsr() + 1e-9 * sp.identity(N); D = sp.diags(1 / np.maximum(L.diagonal(), 1e-12))
        uv[m] = np.stack([cg(L, sum(np.bincount(Q[:, i], A * (G[i] * t).sum(1), N) for i in range(3)), rtol=1e-5, maxiter=1500, M=D)[0] for t in (tu, tv)], 1)[Q]
    return uv


def star_shape(r=.055, points=5, thick=.0045, filled=3, seed=0):
    """A printed star as small flat triangles: an outline, and one half of `filled` of its arms filled in."""
    k = np.random.default_rng(seed); a = np.arange(2 * points) * np.pi / points + k.uniform(0, 6.28); R = np.where(np.arange(2 * points) % 2 == 0, r, r * .47) * k.uniform(.88, 1.12, 2 * points); n = 8; t = np.linspace(0, 1, n, endpoint=False)[:, None]
    P = np.stack([np.cos(a), np.sin(a)], 1) * R[:, None]; O = np.concatenate([P[i] * (1 - t) + P[(i + 1) % len(P)] * t for i in range(len(P))]); m = len(O); V, F = [O, O * (1 - 1.7 * thick / np.linalg.norm(O, axis=1, keepdims=True))], []; i = np.arange(m); j = (i + 1) % m; F += [np.c_[i, j, i + m], np.c_[j, j + m, i + m]]; N = 2 * m
    for arm in k.permutation(points)[:filled]:
        i0 = 2 * arm * n; e = np.array([O[(i0 + q) % m] for q in range(n + 1)]); s = np.linspace(0, 1, 7); V.append((e[None] * s[:, None, None]).reshape(-1, 2)); w = n + 1; q = (np.arange(6)[:, None] * w + np.arange(n)).ravel() + N; F += [np.c_[q, q + w, q + w + 1], np.c_[q, q + w + 1, q + 1]]; N += 7 * w
    return np.concatenate(V), np.concatenate(F)


def scatter(V, F, g, groups, uv, on, mat, name="motif", every=.2, r=.055, lift=.0012, seed=3):
    """Lay small star prints on one region, about `every` metres apart, following the folds."""
    from .kit import box_uv
    k = [q["name"] for q in groups].index(on); m = np.nonzero(g == k)[0]; C = V[F[m]].mean(1); N = np.cross(V[F[m, 1]] - V[F[m, 0]], V[F[m, 2]] - V[F[m, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); rng = np.random.default_rng(seed); order = rng.permutation(len(m)); T = cKDTree(C); chosen = []
    VN = vertex_normals(V, F)
    for i in order:
        if all(np.linalg.norm(C[i] - C[j]) > every for j in chosen): chosen.append(i)
    AV, AF, n = [], [], len(V)
    for q, i in enumerate(chosen):
        nn = N[T.query_ball_point(C[i], r)].mean(0); nn /= np.linalg.norm(nn); a = np.cross(nn, [.3, 1, .2]); a /= np.linalg.norm(a); b = np.cross(nn, a); P, Q = star_shape(r * rng.uniform(.85, 1.1), seed=q, filled=int(rng.integers(0, 4))); X = C[i] + P[:, :1] * a + P[:, 1:] * b
        d, j = T.query(X, k=6); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)      # drop every corner onto the nearest little planes of the cloth
        h = np.einsum("nkj,nkj->nk", X[:, None] - C[j], N[j]); nv = (N[j] * w[..., None]).sum(1); X = X - nv * (h * w).sum(1, keepdims=True) + nv * lift
        if d.max() > .04 or np.linalg.norm(X - C[i], axis=1).max() > 2 * r: continue
        AV.append(X); AF.append(Q + n); n += len(X)
    if not AV: return V, F, g, groups, uv
    AF = np.concatenate(AF); W = np.r_[V, np.concatenate(AV)]; return W, np.r_[F, AF], np.r_[g, np.full(len(AF), len(groups))], groups + [{"name": name, "mat": mat}], np.r_[uv, box_uv(W, AF)]
