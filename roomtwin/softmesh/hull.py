"""A soft object straight from the measured depth: a smooth closed surface around one centre, fitted to the points seen in all photos.

It keeps what was seen (to about a centimetre, folds included) and closes the hidden sides with the smoothest continuation, flat where
the thing lies on the floor or leans on a wall. Good for bags, sacks, cushions, piles: anything you could shrink-wrap. It needs no
generator, and a generated mesh can be pulled onto the same points with `snap`.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, splu
from scipy.spatial import cKDTree


def icosphere(n):
    p = (1 + 5 ** .5) / 2; V = np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(n): V, F = subdivide(V / np.linalg.norm(V, axis=1, keepdims=True), F)
    return V / np.linalg.norm(V, axis=1, keepdims=True), F


def subdivide(V, F):
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); U, i = np.unique(E, axis=0, return_inverse=True); m = i.reshape(3, -1).T + len(V)
    return np.r_[V, (V[U[:, 0]] + V[U[:, 1]]) / 2], np.r_[np.c_[F[:, 0], m[:, 0], m[:, 2]], np.c_[F[:, 1], m[:, 1], m[:, 0]], np.c_[F[:, 2], m[:, 2], m[:, 1]], m]


def laplacian(F, n):
    """Row-normalised neighbour average minus self."""
    i = np.r_[F[:, 0], F[:, 1], F[:, 2]]; j = np.r_[F[:, 1], F[:, 2], F[:, 0]]; A = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr(); A.data[:] = 1
    return sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A - sp.identity(n)


def star(P, w, centre, n=6, smooth=1., below=None, gap=.012, rounds=5, tol=.012, detail=.15, hold=.003, radius=None, empty=None):
    """Points (N, 3) with weights -> (V, F). One radius per direction, so the surface has no overhangs as seen from the centre.

    smooth: bigger = calmer hidden sides; detail: how stiff the last, finest step is (smaller = more folds, more noise).
    below: points the surface must stay `gap` inside of (clothes that lie on a bag). hold, radius: a weak pull of sides nobody saw
    to this radius (default: the median; or a function of the directions). empty(V) -> bool: corners that stand where a photo shows only background; they shrink back.
    """
    q = P - centre; r = np.linalg.norm(q, axis=1); q = q / r[:, None]; u = w / np.median(w); w = u.copy(); x = None; radius = np.median(r) if radius is None else radius; pull = radius if callable(radius) else lambda D: np.full(len(D), radius)
    for k in range(3, n + 1):       # coarse to fine: the coarse steps decide the hidden sides, the fine ones add the folds
        D, F = icosphere(k); m = len(D); tree = cKDTree(D); d, i = tree.query(q, k=3); b = 1 / (d + 1e-4); b /= b.sum(1, keepdims=True); G = np.repeat(np.arange(len(P)), 3)
        A = sp.csr_matrix((b.ravel(), (G, i.ravel())), (len(P), m)); L = laplacian(F, m); s = len(P) / m; R = L.T @ L * (smooth * s * 4. ** (k - 3) * (1 if k < n else detail)); cap = np.full(m, np.inf)
        if below is not None:
            qb = below - centre; rb = np.linalg.norm(qb, axis=1); np.minimum.at(cap, tree.query(qb / rb[:, None])[1], rb - gap)
        r0 = pull(D); x = r0.copy() if x is None else np.r_[x, x[pairs].mean(1)]; pin = np.zeros(m)
        for _ in range(rounds + 6 * (k < 5 and empty is not None)):
            M = (A.T @ sp.diags(u) @ A + R + sp.diags(pin + hold * s)).tocsr(); y = A.T @ (u * r) + np.where(pin > 0, pin * np.where(np.isfinite(cap), cap, 0), 0) + hold * s * r0
            x = splu(M.tocsc()).solve(y) if m < 3000 else cg(M, y, x0=x, rtol=1e-5, maxiter=250, M=sp.diags(1 / M.diagonal()))[0]
            e = A @ x - r; u = w / (1 + (e / (tol * 3. ** max(0, 5 - k))) ** 2)      # far-off points lose their say (flying pixels, things in front)
            if empty is not None and k < 6: bad = empty(centre + D * x[:, None]); cap[bad] = np.minimum(cap[bad], x[bad] * .95)
            pin = np.where(x > cap, 3. * s, pin * (x > cap - .004))
        E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); pairs = np.unique(E, axis=0)                    # the next sphere's new corners sit on these edges
    return centre + D * x[:, None], F


def around(views, masks, centre, reach, margin=5):
    """Measured points of whatever else is near: floor, wall, neighbours. A line from the centre to such a point leaves the object before it."""
    import cv2
    out = []
    for n, M in masks.items():
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.dilate(cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST), np.ones((margin, margin))) > 0; ok = d.mask & ~m; P = d.points[ok]; out.append(P[np.linalg.norm(P - centre, axis=1) < reach])
    return np.concatenate(out)


def flat(centre, ground):
    """For flat heaps: put the centre well below the ground and let `star` pull everything nobody saw to just under the ground, where it is cut off."""
    def f(D): return np.where(D[:, 1] > .05, (ground - .04 - centre[1]) / np.maximum(D[:, 1], .05), .3 * (ground - centre[1]))
    return f


def free_space(views, masks, slack=3, front=.02):
    """-> f(V): distance (m) by which a point lies in space that a photo looks through: beside the outline with background behind it,
    or inside the outline but in front of the measured surface (first photo only: photos disagree by a few cm there)."""
    import cv2
    T = []
    for n, M in masks.items():
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); T.append((d, w, h, cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - slack, m > 0))

    def f(V):
        out = np.full(len(V), -1.)
        for d, w, h, D, m in T:
            X = V @ d.R.T + d.t; z = np.maximum(X[:, 2], .1); x, y = (X[:, 0] / z * d.K[0, 0] + d.K[0, 2]).astype(int), (X[:, 1] / z * d.K[1, 1] + d.K[1, 2]).astype(int); i = np.nonzero((X[:, 2] > .1) & (x >= 0) & (y >= 0) & (x < w) & (y < h))[0]
            x, y, z = x[i], y[i], z[i]; e = np.where(d.mask[y, x] & (d.depth_m[y, x] > z + .01), D[y, x] * z / d.K[0, 0], -1.); e = np.where(m[y, x] & d.mask[y, x], d.depth_m[y, x] - z - front, e) if d is T[0][0] else e; out[i] = np.maximum(out[i], e)
        return out
    return f


def outline_points(views, masks, V, centre, step=3):
    """Where the outline in the photos should touch the shape: for every outline pixel with background behind it, the point of its line of
    sight that is nearest to the shape. Depth maps are vague at outlines, so without these the shape ends a little inside its photo."""
    import cv2
    out = []; rad = np.linalg.norm(V - centre, axis=1).max()
    for n, M in masks.items():
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA); k = np.ones((3, 3), np.uint8); e = (m > 0) & (cv2.erode(m, k) == 0); y, x = np.nonzero(e); ok = (x > 4) & (y > 4) & (x < w - 5) & (y < h - 5); x, y = x[ok][::step], y[ok][::step]
        far = cv2.dilate(np.where((cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0) & d.mask, d.depth_m, 0).astype(np.float32), np.ones((9, 9), np.uint8)); zc = (d.R @ centre + d.t)[2]; z = zc + np.linspace(-1.2, 1.2, 60) * rad; r = np.stack([(x - d.K[0, 2]) / d.K[0, 0], (y - d.K[1, 2]) / d.K[1, 1], np.ones(len(x))], 1)
        P = ((r[:, None] * z[None, :, None]).reshape(-1, 3) - d.t) @ d.R; s = star_distance(P, V, centre).reshape(len(x), -1); j = s.argmin(1); i = np.arange(len(x)); q = P.reshape(len(x), -1, 3)[i, j]; out.append(q[(far[y, x] > z[j] + .04) & (np.abs(s[i, j]) < .06) & (q[:, 1] > .02)])
    return np.concatenate(out)


def outside_masks(views, masks, margin=4):
    """-> f(V): is this point drawn on background, in front of what the photo measured there? Only for photos that show the outline."""
    import cv2
    T = []
    for n, M in masks.items():
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); T.append((d.K, d.R, d.t, w, h, cv2.dilate(m, np.ones((margin, margin))) > 0, d.depth_m))

    def f(V):
        out = np.zeros(len(V), bool)
        for K, R, t, w, h, m, z in T:
            X = V @ R.T + t; x, y = (X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]).astype(int), (X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]).astype(int); ok = (X[:, 2] > .1) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
            out[ok] |= ~m[y[ok], x[ok]] & (z[y[ok], x[ok]] > X[ok, 2] + .02)
        return out
    return f


def lead(views, masks, P, I, slack=.08):
    """Which points to keep so that every surface comes from one photo: the first photo of `masks` that sees it. Two photos never agree
    to the millimetre, and two sheets of points 1 cm apart would make a torn surface."""
    import cv2
    keep = np.ones(len(P), bool)
    for j, (n, M) in enumerate(masks.items()):
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.erode(cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST), np.ones((7, 7))) > 0; k = np.nonzero(I > j)[0]
        X = P[k] @ d.R.T + d.t; x, y = (X[:, 0] / X[:, 2] * d.K[0, 0] + d.K[0, 2]).astype(int), (X[:, 1] / X[:, 2] * d.K[1, 1] + d.K[1, 2]).astype(int); ok = (X[:, 2] > .1) & (x >= 0) & (y >= 0) & (x < w) & (y < h); x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        keep[k[ok & m[y, x] & (X[:, 2] < d.depth_m[y, x] + slack)]] = False
    return keep


def thin(P, N, w, cell=.004):
    """Average the points of each little cube."""
    i = np.unique(np.floor(P / cell).astype(int), axis=0, return_inverse=True)[1].ravel(); s = np.bincount(i, w); f = lambda A: np.stack([np.bincount(i, A[:, k] * w) for k in range(3)], 1) / s[:, None]
    n = f(N); return f(P), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), s


def star_distance(G, V, centre):
    """Rough signed distance of points G to a star-shaped mesh (negative inside)."""
    D = V - centre; r = np.linalg.norm(D, axis=1); q = G - centre; s = np.linalg.norm(q, axis=1); d, i = cKDTree(D / r[:, None]).query(q / np.maximum(s, 1e-9)[:, None], k=3, workers=3); b = 1 / (d + 1e-4); return s - (r[i] * b).sum(1) / b.sum(1)


def refine(P, N, w, shapes, h=.007, reach=.011, trust=.04, band=.06, k=40, planes=(), free=None):
    """Second pass with the measured surface directions, which carry the finest folds: every grid point near the surface asks its
    nearest measured points on which side of their little planes it lies; where nobody measured, the smooth shapes [(V, centre), ...] answer.
    Give it points of one photo per surface (`lead`), evenly spaced (`thin`). planes = [(n, d)] with n.x + d >= 0 on the side to keep;
    free(G) = how far (m) a point lies in space that a photo shows to be empty."""
    from .surfacenets import surface_nets
    A = np.concatenate([V for V, _ in shapes]); lo, hi = A.min(0) - 3 * h, A.max(0) + 3 * h; n = np.ceil((hi - lo) / h).astype(int) + 1; G = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * h + lo
    f = np.min([star_distance(G, V, c) for V, c in shapes], 0); near = np.abs(f) < band; g = G[near]; d, i = cKDTree(P).query(g, k=k, workers=3, distance_upper_bound=3 * reach); ok = np.isfinite(d); i = np.where(ok, i, 0)
    W = np.where(ok, np.exp(-(d / reach) ** 2), 0); s = np.einsum("nkj,nkj->nk", N[i], g[:, None] - P[i]); f[near] = (np.sum(W * s, 1) + trust * f[near]) / (W.sum(1) + trust)
    for pn, pd in planes: f = np.maximum(f, -(G @ pn + pd))      # floor and walls cut the shape off flat
    if free is not None: k = f < 2 * h; f[k] = np.maximum(f[k], free(G[k]))
    X, Q = surface_nets(f.reshape(n)); X = X * h + lo; return largest(X, Q)


def largest(V, F):
    """Only the biggest connected piece."""
    from scipy.sparse.csgraph import connected_components
    c = connected_components(sp.coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(V), len(V))))[1]; F = F[c[F[:, 0]] == np.bincount(c[F[:, 0]]).argmax()]
    u, i = np.unique(F, return_inverse=True); return V[u], i.reshape(-1, 3)


def fair(V, F, rounds=6, a=.5, b=-.52, keep=None):
    """Taubin smoothing: takes the grid pattern out without shrinking. keep: how much of the change each corner accepts (0..1)."""
    L = laplacian(F, len(V)); k = 1. if keep is None else keep[:, None]
    for _ in range(rounds): V = V + k * a * (L @ V); V = V + k * b * (L @ V)
    return V


def settle(V, walls=(), ground=0., soft=.02):
    """Keep the shape inside the room: whatever would go through the floor or a wall is pressed flat against it (with a rounded edge)."""
    V = V.copy()
    for n, d in [(np.array([0, 1., 0]), -ground)] + list(walls):
        t = V @ n + d; V += np.outer(np.where(t > soft, t, soft * np.exp(np.minimum(t / soft - 1, 0))) - t, n)
    return V


def seen(views, masks, inset=2):
    """Depth points inside the masks: (P, N, w, view index). Surfaces seen squarely weigh more than surfaces seen edge-on."""
    import cv2
    P, N, W, I = [], [], [], []
    for i, (n, M) in enumerate(masks.items()):
        d = views[n].depth(); h, w = d.depth_m.shape; m = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); ok = (cv2.distanceTransform(m, cv2.DIST_L2, 3) > inset) & d.mask
        P.append(d.points[ok]); N.append(d.normal_world[ok]); W.append(np.clip(np.abs(d.normal_cam[ok][:, 2]), .05, 1)); I.append(np.full(ok.sum(), i))
    return tuple(np.concatenate(a) for a in (P, N, W, I))


def noise(P, scale, seed=0, n=48):
    """Smooth random values in about -1..1 at points P; features of about `scale` metres."""
    r = np.random.default_rng(seed); k = r.normal(size=(n, P.shape[1])) / scale * 1.6; return np.cos(P @ k.T + r.uniform(0, 6.283, n)).sum(1) * (2 / n) ** .5


def panels(V, centre, pole, seams=6, through=None, ring=None):
    """The panels a bag is sewn from: `seams` lines run from pole to pole like on an orange. through: a point that one seam passes.
    ring: angle (deg) from the pole of a round end panel. -> scores (n, panels) for regions.cut, and [(distance to the seam, position along it, seam number, side)]"""
    p = np.asarray(pole, float); p /= np.linalg.norm(p); a = np.asarray(through, float) - centre if through is not None else np.array([.31, .2, .93]); a -= p * (a @ p); a /= np.linalg.norm(a); b = np.cross(p, a)
    q = V - centre; R = np.linalg.norm(q, axis=1); d = q / R[:, None]; th = np.arccos(np.clip(d @ p, -1, 1)); ph = np.arctan2(d @ b, d @ a); ph = ph + .05 * np.sin(3 * th + ph) * np.sin(th); S, lines = np.zeros((len(V), 1)), []
    if seams: u = ph * seams / (2 * np.pi); f = u - np.round(u); S = np.cos(ph[:, None] - (np.arange(seams) + .5) * 2 * np.pi / seams); lines.append((np.abs(f) * 2 * np.pi / seams * R * np.sin(th), th * R, np.round(u) % seams, np.sign(f)))
    if ring: t = th - np.radians(ring); S = np.c_[S, S.max(1) - t]; lines.append((np.abs(t) * R, ph * R * np.sin(np.radians(ring)), np.zeros(len(V)), np.sign(t)))
    return S, lines, f if seams else None


def sewn(V, F, centre, puff=.008, wrinkle=.006, seed=1, **sew):
    """Turn a smooth lump into a filled bag: panels bulge a little, the cover gathers into short folds across every seam. The seams themselves
    are cut in after the triangles were reduced (`regions.cut` + `crease`), so that they stay thin clean lines."""
    N = vertex_normals_of(V, F); out = np.zeros(len(V)); _, lines, f = panels(V, centre, **sew)
    if f is not None: out += puff * (.4 - (1 - 2 * np.abs(f)) ** 2)
    for dist, along, k, side in lines:
        g = np.c_[along + .5 * dist, k * 9.1 + side * 3.3, dist * .25]; f1 = noise(g, .034, seed); f2 = noise(g, .018, seed + 1); amp = np.clip(noise(np.c_[along, k * 7., side], .16, seed + 2) * .7 + .8, .15, 1.6)
        out -= wrinkle * amp * ((f1 ** 2 + .04) ** .5 * np.exp(-(dist / .09)) + .35 * np.abs(f2) * np.exp(-(dist / .035)))
    out += .0022 * noise(V, .11, seed + 5) + .0011 * noise(V, .045, seed + 6); return V + N * out[:, None]


def vertex_normals_of(V, F):
    from .raster import vertex_normals
    return vertex_normals(V, F)


def upsample(V, F, centre, times=1):
    """Finer triangles on the same smooth star surface."""
    for _ in range(times): V, F = subdivide(V, F)
    return fair(V, F, 3 * times), F


def trusted(views, masks, I, N, edge=.16):
    """Leave out points seen edge-on: the depth there is a guess between front and back, and it draws ragged fringes."""
    ok = np.ones(len(I), bool)
    for i, n in enumerate(masks): k = I == i; ok[k] = np.abs((N[k] @ views[n].R.T)[:, 2]) > edge
    return ok
