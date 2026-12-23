"""Room-shell surfaces, texturing from the photos, glb export and a small exact ray-caster for verification.

Surfaces are planar polygons with a 2D texture frame (O, U, V): X(u, v) = O + u U + v V, u in [0, Lu], v in [0, Lv].
Texture image row 0 is v = Lv (top), so glTF uv = (u / Lu, v / Lv) with the usual bottom-left origin.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

UP = np.array([0.0, 1.0, 0.0])


# ----------------------------------------------------------------------------- surfaces
def build_surfaces(geo):
    ea, eb = np.array(geo["frame"]["ea"]), np.array(geo["frame"]["eb"])
    H = geo["H"]
    V2 = np.array(geo["polygon_ab"])
    a0, b0 = V2.min(0)
    a1, b1 = V2.max(0)
    surfs = []
    poly_uv = V2 - [a0, b0]
    O = a0 * ea + b0 * eb
    surfs.append(dict(name="floor", kind="floor", O=O, U=ea, V=eb, Lu=a1 - a0, Lv=b1 - b0, n=UP.copy(),
                      poly=poly_uv, holes=[]))
    surfs.append(dict(name="ceiling", kind="ceiling", O=O + H * UP, U=ea, V=eb, Lu=a1 - a0, Lv=b1 - b0,
                      n=-UP, poly=poly_uv, holes=[]))
    for w in geo["walls"]:
        A, B = np.array(w["A3"]), np.array(w["B3"])
        L = float(np.linalg.norm(B - A))
        holes = [(o["s0"], o["s1"], o["y0"], o["y1_model"]) for o in geo.get("openings", []) if o["wall"] == w["index"]
                 and o.get("cut", True)]
        surfs.append(dict(name=f"wall{w['index']}", kind="wall", O=A, U=(B - A) / L, V=UP.copy(), Lu=L, Lv=H,
                          n=np.array(w["n3"]), poly=np.array([[0, 0], [L, 0], [L, H], [0, H]]), holes=holes))
    for s in surfs:
        s["d"] = float(-s["n"] @ s["O"])
    return surfs


def points_in_poly(P, poly):
    """Even-odd test, vectorised. P (N,2), poly (M,2)."""
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        c = ((y1 > y) != (y2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= c & (x < xi)
    return inside


def in_surface(s, uv, eps=1e-6):
    m = points_in_poly(uv, s["poly"]) if s["kind"] != "wall" else \
        (uv[:, 0] >= -eps) & (uv[:, 0] <= s["Lu"] + eps) & (uv[:, 1] >= -eps) & (uv[:, 1] <= s["Lv"] + eps)
    for (s0, s1, y0, y1) in s["holes"]:
        m &= ~((uv[:, 0] > s0) & (uv[:, 0] < s1) & (uv[:, 1] > y0) & (uv[:, 1] < y1))
    return m


# ----------------------------------------------------------------------------- occlusion
class Occupancy:
    """Voxel occupancy of everything that is NOT the shell (furniture, fan, curtain...), from the cleaned
    metric point cloud.  Points within `margin` of a shell surface are the surface itself and are dropped.
    Used to decide whether a camera sees a texel or something in front of it (per-view depth maps are too
    unreliable on white walls for that: they place whole wall regions tens of cm off)."""

    def __init__(self, P, surfs, res=0.05, margin=0.08, margin_hor=0.06, min_pts=2, dilate=1):
        from scipy.ndimage import binary_dilation
        keep = np.ones(len(P), bool)
        for s in surfs:
            dist = P @ s["n"] + s["d"]
            near = np.abs(dist) < (margin if s["kind"] == "wall" else margin_hor)
            if s["kind"] == "wall":
                u = (P - s["O"]) @ s["U"]
                near &= (u > -margin) & (u < s["Lu"] + margin)
            keep &= ~near
        Q = P[keep] if keep.any() else np.full((1, 3), 1e3)          # an empty room: one point far away, blocks nothing
        self.lo = Q.min(0) - res
        self.res = res
        idx = np.floor((Q - self.lo) / res).astype(int)
        self.shape = tuple(idx.max(0) + 2)
        cnt = np.zeros(self.shape, np.int32)
        np.add.at(cnt, tuple(idx.T), 1)
        solid = cnt >= min_pts
        if dilate:
            solid = binary_dilation(solid, iterations=dilate)
        self.solid = solid
        self.n_points = int(len(Q))

    def blocked(self, C, X, stop_before=0.15, step=0.025):
        """For targets X (N,3) seen from C: True if a solid voxel lies on the segment before the last
        `stop_before` metres."""
        d = X - C
        L = np.linalg.norm(d, axis=1)
        out = np.zeros(len(X), bool)
        nmax = int(np.ceil(L.max() / step)) if len(L) else 0
        for k in range(1, nmax):
            t = k * step
            act = t < L - stop_before
            if not act.any():
                break
            Y = C + d[act] * (t / L[act])[:, None]
            idx = np.floor((Y - self.lo) / self.res).astype(int)
            ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
            hit = np.zeros(len(Y), bool)
            hit[ok] = self.solid[tuple(idx[ok].T)]
            out[np.where(act)[0][hit]] = True
        return out


# ----------------------------------------------------------------------------- texturing
def texel_grid(s, texel):
    W = max(int(np.ceil(s["Lu"] / texel)), 2)
    Ht = max(int(np.ceil(s["Lv"] / texel)), 2)
    u = (np.arange(W) + 0.5) * s["Lu"] / W
    v = s["Lv"] - (np.arange(Ht) + 0.5) * s["Lv"] / Ht   # row 0 = top
    uu, vv = np.meshgrid(u, v)
    X = s["O"] + uu[..., None] * s["U"] + vv[..., None] * s["V"]
    inside = in_surface(s, np.c_[uu.ravel(), vv.ravel()]).reshape(uu.shape)
    return X, inside


def sample_views(scene, s, X, inside, occ=None, max_side=2048, border_frac=0.04, vis_step=4):
    """Per-view colour, visibility and quality score for every texel of surface s.
    Visibility = in frame, camera on the inside, ray not blocked by furniture (occupancy, evaluated on a
    grid `vis_step` times coarser and upsampled)."""
    h, w = X.shape[:2]
    Xf = X.reshape(-1, 3)
    res = []
    Xc = X[::vis_step, ::vis_step]
    hc, wc = Xc.shape[:2]
    for v in scene.views:
        img, K = v.image(max_side)
        uv, z = v.project(Xf, K)
        H_, W_ = img.shape[:2]
        ok = inside.ravel() & (z > 0.15) & (uv[:, 0] >= 0) & (uv[:, 0] <= W_ - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H_ - 1)
        if ok.sum() < 50:
            res.append(None)
            continue
        ray = Xf - v.C
        dist = np.linalg.norm(ray, axis=1)
        cosang = np.abs(ray @ s["n"]) / np.maximum(dist, 1e-9)
        facing = (ray @ s["n"]) < 0  # camera on the inside of the surface
        ok &= facing & (cosang > 0.08)
        vis = ok.copy()
        if occ is not None:
            okc = ok.reshape(h, w)[::vis_step, ::vis_step].ravel()
            blk = np.zeros(hc * wc, bool)
            if okc.any():
                blk[okc] = occ.blocked(v.C, Xc.reshape(-1, 3)[okc])
            blk_full = cv2.resize(blk.reshape(hc, wc).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            # nearest upsampling shifts by up to half a coarse cell; good enough at 2 cm
            vis &= ~blk_full.ravel().astype(bool)
        f = K[0, 0]
        resol = f * cosang / np.maximum(z, 1e-3)                # image px per metre on the surface
        bx = np.minimum(uv[:, 0], W_ - 1 - uv[:, 0]) / (border_frac * W_)
        by = np.minimum(uv[:, 1], H_ - 1 - uv[:, 1]) / (border_frac * H_)
        feather = np.clip(np.minimum(bx, by), 0, 1)
        score = resol * cosang * np.maximum(feather, 1e-3)
        mx = np.where(ok, uv[:, 0], -10).astype(np.float32).reshape(h, w)
        my = np.where(ok, uv[:, 1], -10).astype(np.float32).reshape(h, w)
        col = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        res.append(dict(name=v.name, col=col, vis=vis.reshape(h, w), score=np.where(vis, score, 0).reshape(h, w),
                        feather=feather.reshape(h, w), bias=0.0, n_vis=int(vis.sum())))
    return res


def consensus_reject(samples, gains, thr=55.0, min_views=3):
    """Where >= min_views see a texel, drop views whose (gain-corrected) colour is far from the median:
    catches furniture the occupancy grid missed (holes in the points) and specular glare."""
    ks = [k for k, s in enumerate(samples) if s is not None]
    if len(ks) < min_views:
        return 0
    cols = np.stack([samples[k]["col"] * gains[k][None, None, :] for k in ks])  # (V,h,w,3)
    vis = np.stack([samples[k]["vis"] for k in ks])
    cnt = vis.sum(0)
    colm = np.where(vis[..., None], cols, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(colm, axis=0) if (cnt >= min_views).any() else None
    dropped = 0
    if med is None:
        return 0
    for i, k in enumerate(ks):
        d = np.linalg.norm(cols[i] - med, axis=-1)
        bad = vis[i] & (cnt >= min_views) & (d > thr)
        samples[k]["vis"] = vis[i] & ~bad
        samples[k]["score"] = np.where(samples[k]["vis"], samples[k]["score"], 0)
        dropped += int(bad.sum())
    return dropped


def exposure_gains(samples_per_surface, names, min_overlap=300):
    """Per-view, per-channel gains (log domain least squares on pairwise overlaps; mean log gain = 0)."""
    V = len(names)
    rows, rhs, wts = [], [], []
    pairs = {}
    for samples in samples_per_surface:
        for i in range(V):
            for j in range(i + 1, V):
                a, b = samples[i], samples[j]
                if a is None or b is None:
                    continue
                m = a["vis"] & b["vis"] & (a["feather"] > 0.5) & (b["feather"] > 0.5)
                if m.sum() < min_overlap:
                    continue
                ca, cb = a["col"][m], b["col"][m]
                good = (ca.min(1) > 8) & (cb.min(1) > 8) & (ca.max(1) < 250) & (cb.max(1) < 250)
                if good.sum() < min_overlap:
                    continue
                d = np.median(np.log(cb[good]) - np.log(ca[good]), axis=0)  # log c_j - log c_i
                pairs.setdefault((i, j), []).append((d, good.sum()))
    for (i, j), lst in pairs.items():
        n = sum(x[1] for x in lst)
        d = sum(x[0] * x[1] for x in lst) / n
        r = np.zeros(V)
        r[i], r[j] = 1, -1   # log g_i - log g_j = d   (so g_i c_i = g_j c_j)
        rows.append(r)
        rhs.append(d)
        wts.append(np.sqrt(n))
    G = np.zeros((V, 3))
    if rows:
        A = np.array(rows) * np.array(wts)[:, None]
        Bm = np.array(rhs) * np.array(wts)[:, None]
        reg = 0.05 * np.sqrt(max(wts))
        A = np.vstack([A, np.ones((1, V)) * reg * V, np.eye(V) * reg])
        Bm = np.vstack([Bm, np.zeros((1, 3)), np.zeros((V, 3))])
        G = np.linalg.lstsq(A, Bm, rcond=None)[0]
    return np.exp(G), {f"{names[i]}-{names[j]}": [round(float(x), 3) for x in np.exp(sum(y[0] * y[1] for y in lst) / sum(y[1] for y in lst))]
                       for (i, j), lst in pairs.items()}


def composite(samples, gains, inside, texel, sharp=6.0, blur_m=0.03):
    """Best-view-dominant blend: weights (score / best)^sharp, smoothed in texture space to blend seams."""
    h, w = inside.shape
    best = np.zeros((h, w), np.float32)
    for k, s in enumerate(samples):
        if s is not None:
            best = np.maximum(best, s["score"])
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)
    label = np.full((h, w), -1, np.int16)
    lab_w = np.zeros((h, w), np.float32)
    sig = max(blur_m / texel, 0.5)
    for k, s in enumerate(samples):
        if s is None:
            continue
        r = np.where(best > 0, s["score"] / np.maximum(best, 1e-9), 0) ** sharp
        r = gaussian_filter(r.astype(np.float32), sig) * s["vis"] * np.clip(s["feather"] * 4, 0, 1)
        acc += r[..., None] * s["col"] * gains[k][None, None, :]
        wsum += r
        better = s["score"] > lab_w
        label[better] = k
        lab_w[better] = s["score"][better]
    obs = (wsum > 1e-6) & inside
    tex = np.where(obs[..., None], acc / np.maximum(wsum, 1e-9)[..., None], 0)
    return np.clip(tex, 0, 255), obs, label


def fill_unobserved(tex, obs, inside, fallback=None, texel=0.005, sigma_m=0.35):
    """Unobserved texels get a plain, plausible colour: a heavily smoothed (normalised convolution,
    sigma ~35 cm) version of the observed texels of this surface, fading to their median far from any
    observation - so shading continues smoothly instead of a flat patch, but no detail is invented.
    (They stay marked 0 in the mask.)"""
    if obs.sum() > 100:
        c = np.median(tex[obs], axis=0)
    else:
        c = np.array(fallback if fallback is not None else [200, 200, 195], float)
    f = max(1, int(round(0.05 / texel)))          # work at 5 cm
    small = cv2.resize(tex.astype(np.float32), (max(tex.shape[1] // f, 1), max(tex.shape[0] // f, 1)),
                       interpolation=cv2.INTER_AREA)
    om = cv2.resize(obs.astype(np.float32), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    sg = sigma_m / (texel * f)
    num = gaussian_filter(small * om[..., None], (sg, sg, 0))
    den = gaussian_filter(om, sg)
    wgt = np.clip(den / 0.15, 0, 1)[..., None]
    smooth = np.where(den[..., None] > 1e-4, num / np.maximum(den, 1e-6)[..., None], c) * wgt + c * (1 - wgt)
    smooth = cv2.resize(smooth.astype(np.float32), (tex.shape[1], tex.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = tex.copy()
    out[~obs] = smooth[~obs]
    return np.clip(out, 0, 255).astype(np.uint8), c


# ----------------------------------------------------------------------------- mesh
def ear_clip(poly):
    """Triangulate a simple CCW polygon (indices)."""
    idx = list(range(len(poly)))
    tris = []

    def area2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if area2(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = poly[j]
                if area2(a, b, p) >= 0 and area2(b, c, p) >= 0 and area2(c, a, p) >= 0:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
    tris.append(tuple(idx))
    return tris


def wall_rects(L, H, holes):
    """Wall rectangle minus opening rectangles -> list of (u0,u1,v0,v1)."""
    xs = sorted({0.0, L, *[max(0, min(L, h[0])) for h in holes], *[max(0, min(L, h[1])) for h in holes]})
    out = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 < 1e-6:
            continue
        xm = (x0 + x1) / 2
        cuts = sorted([(h[2], h[3]) for h in holes if h[0] < xm < h[1]])
        y = 0.0
        for y0, y1 in cuts:
            if y0 > y + 1e-6:
                out.append((x0, x1, y, y0))
            y = max(y, y1)
        if H > y + 1e-6:
            out.append((x0, x1, y, H))
    return out


def surface_mesh(s):
    """Vertices (N,3), faces (F,3) with normals along s['n'], uv (N,2)."""
    if s["kind"] == "wall":
        V, F, UV = [], [], []
        for (u0, u1, v0, v1) in wall_rects(s["Lu"], s["Lv"], s["holes"]):
            base = len(V)
            for (u, v) in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]:
                V.append(s["O"] + u * s["U"] + v * s["V"])
                UV.append((u / s["Lu"], v / s["Lv"]))
            F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        V, F, UV = np.array(V), np.array(F), np.array(UV)
    else:
        P = s["poly"]
        F = np.array(ear_clip(P))
        V = s["O"] + P[:, :1] * s["U"] + P[:, 1:2] * s["V"]
        UV = np.c_[P[:, 0] / s["Lu"], P[:, 1] / s["Lv"]]
    # orient faces so the geometric normal is s['n']
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = fn @ s["n"] < 0
    F[flip] = F[flip][:, ::-1]
    return V, F, UV


def export_glb(surfs, textures, path, extra_meshes=()):
    import trimesh
    from PIL import Image
    scene = trimesh.Scene()
    for s in surfs:
        V, F, UV = surface_mesh(s)
        img = Image.fromarray(textures[s["name"]])
        img.format = "JPEG"
        mat = trimesh.visual.material.PBRMaterial(name=s["name"], baseColorTexture=img, metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=False)
        m = trimesh.Trimesh(V, F, process=False,
                            visual=trimesh.visual.TextureVisuals(uv=UV, material=mat))
        m.vertex_normals = np.tile(s["n"], (len(V), 1))
        scene.add_geometry(m, node_name=s["name"], geom_name=s["name"])
    for name, m in extra_meshes:
        scene.add_geometry(m, node_name=name, geom_name=name)
    path.write_bytes(scene.export(file_type="glb"))
    return path


# ----------------------------------------------------------------------------- ray-cast renderer
def remap_points(img, x, y, interp=cv2.INTER_LINEAR):
    """cv2.remap for a flat list of sample points (maps must stay < 32767 per side)."""
    n = len(x)
    cols = 1024
    rows = int(np.ceil(n / cols))
    mx = np.zeros(rows * cols, np.float32)
    my = np.zeros(rows * cols, np.float32)
    mx[:n], my[:n] = x, y
    out = cv2.remap(img, mx.reshape(rows, cols), my.reshape(rows, cols), interp, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(rows * cols, *img.shape[2:])[:n]


def render(view, surfs, textures, width=640, masks=None):
    """Exact ray cast of the shell into a view. Returns rgb (h,w,3) uint8, depth (z), surface id, observed mask."""
    sc = width / view.width
    w, h = width, int(round(view.height * sc))
    K = view.K.copy()
    K[:2] *= sc
    ys, xs = np.mgrid[0:h, 0:w]
    pix = np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(w * h)]
    dirs = (np.linalg.solve(K, pix.T)).T @ view.R   # world directions (camera z = 1)
    C = view.C
    best_t = np.full(w * h, np.inf)
    sid = np.full(w * h, -1)
    uvs = np.zeros((w * h, 2))
    for k, s in enumerate(surfs):
        den = dirs @ s["n"]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(s["n"] @ C + s["d"]) / den
        cand = (den < 0) & (t > 0) & (t < best_t)
        if not cand.any():
            continue
        X = C + t[cand, None] * dirs[cand]
        uv = np.c_[(X - s["O"]) @ s["U"], (X - s["O"]) @ s["V"]]
        ok = in_surface(s, uv)
        idx = np.where(cand)[0][ok]
        best_t[idx] = t[idx]
        sid[idx] = k
        uvs[idx] = uv[ok]
    rgb = np.zeros((w * h, 3), np.uint8)
    obs = np.zeros(w * h, bool)
    for k, s in enumerate(surfs):
        m = sid == k
        if not m.any():
            continue
        tex = textures[s["name"]]
        th, tw = tex.shape[:2]
        mx = (uvs[m, 0] / s["Lu"] * tw - 0.5).astype(np.float32)
        my = ((1 - uvs[m, 1] / s["Lv"]) * th - 0.5).astype(np.float32)
        rgb[m] = remap_points(tex, mx, my)
        if masks is not None:
            mk = masks[s["name"]]
            obs[m] = remap_points(mk, mx, my, cv2.INTER_NEAREST) > 127
    depth = np.where(np.isfinite(best_t), best_t, 0)  # dirs have camera-z = 1, so t is z-depth
    return rgb.reshape(h, w, 3), depth.reshape(h, w), sid.reshape(h, w), obs.reshape(h, w), K


def wire_segments(surfs):
    """3D line segments of surface outlines (+ opening outlines) for overlays."""
    segs = []
    for s in surfs:
        if s["kind"] == "wall":
            O, U, V, L, H = s["O"], s["U"], s["V"], s["Lu"], s["Lv"]
            segs += [(O, O + L * U), (O + H * V, O + L * U + H * V), (O, O + H * V)]
            for (s0, s1, y0, y1) in s["holes"]:
                c = [O + s0 * U + y0 * V, O + s1 * U + y0 * V, O + s1 * U + y1 * V, O + s0 * U + y1 * V]
                segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
    return segs


def draw_wire(img, view, K, segs, color=(255, 60, 60), thick=2, n=200):
    for A, B in segs:
        X = A[None] + np.linspace(0, 1, n)[:, None] * (B - A)[None]
        uv, z = view.project(X, K)
        ok = z > 0.05
        # split at invalid samples
        run = []
        for p, good in zip(uv, ok):
            if good and np.all(np.abs(p) < 1e5):
                run.append(p)
            elif len(run) > 1:
                cv2.polylines(img, [np.array(run, np.int32)], False, color, thick, cv2.LINE_AA)
                run = []
            else:
                run = []
        if len(run) > 1:
            cv2.polylines(img, [np.array(run, np.int32)], False, color, thick, cv2.LINE_AA)
    return img
