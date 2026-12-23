"""Room-shell geometry: floor, ceiling, Manhattan walls, room polygon and openings.

Input is a method directory (shared recon format + metric_transform.json); everything here works in the
metric frame (metres, floor y=0, +y up).  Evidence used:
  * the metric point cloud (+ open3d normals)            -> floor / ceiling / wall candidate planes
  * per-view depth maps (metric) cast as rays           -> free-space carving (which cells are inside the room)
                                                          and openings (rays that pass *through* a wall plane)
  * the photos themselves                               -> Manhattan yaw from vanishing points (LSD segments),
                                                          wall-floor / wall-ceiling junction lines (edge scans)
Nothing is tuned to expected room dimensions; thresholds are generic (cm-level tolerances, ceiling-reach test).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, label, binary_closing, map_coordinates
from scipy.signal import find_peaks

from roomtwin.align import apply_sim3, transform_cameras
from roomtwin.geometry import ransac_plane, find_ceiling, subsample
from roomtwin.recon_format import load_recon

REPO = Path(__file__).resolve().parents[1]
UP = np.array([0.0, 1.0, 0.0])


# ----------------------------------------------------------------------------- scene loading
@dataclass
class View:
    name: str
    K: np.ndarray          # full-res intrinsics
    R: np.ndarray          # world(metric)->cam
    t: np.ndarray
    width: int
    height: int
    depth: np.ndarray | None = None   # metric z-depth at working res
    conf: np.ndarray | None = None
    depthK: np.ndarray | None = None  # intrinsics of the depth map (pixel-index convention) if not a plain resize
    image_path: Path | None = None
    _img: dict = field(default_factory=dict, repr=False)

    @property
    def C(self):
        return -self.R.T @ self.t

    def image(self, max_side=2048):
        """RGB uint8 image (EXIF-oriented) resized to max_side, and the matching K."""
        if max_side not in self._img:
            im = ImageOps.exif_transpose(Image.open(self.image_path)).convert("RGB")
            if im.size != (self.width, self.height):
                raise ValueError(f"{self.name}: image size {im.size} != recon {(self.width, self.height)}")
            s = min(1.0, max_side / max(im.size))
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            K = self.K.copy()
            K[0] *= im.width / self.width
            K[1] *= im.height / self.height
            self._img[max_side] = (np.asarray(im), K)
        return self._img[max_side]

    def project(self, X, K=None):
        """World points (N,3) -> pixel (N,2) under K (default full res), camera z (N,)."""
        K = self.K if K is None else K
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        p = Xc @ K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = p[:, :2] / p[:, 2:3]
        return uv, z

    def depth_at(self, uv_full):
        """Metric depth-map value at full-res pixels (nearest), NaN outside."""
        if self.depth is None:
            return np.full(len(uv_full), np.nan)
        h, w = self.depth.shape
        if self.depthK is not None:
            q = (self.depthK @ np.linalg.solve(self.K, np.c_[uv_full, np.ones(len(uv_full))].T)).T
            xy = q[:, :2] / q[:, 2:3]
        else:
            xy = np.c_[uv_full[:, 0] * w / self.width - 0.5, uv_full[:, 1] * h / self.height - 0.5]
        xi = np.round(xy[:, 0]).astype(int)
        yi = np.round(xy[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out = np.full(len(uv_full), np.nan)
        out[ok] = self.depth[yi[ok], xi[ok]]
        return out

    def depth_points(self, stride=1, min_conf=None):
        """Back-project the depth map: world points (N,3), conf (N,)."""
        h, w = self.depth.shape
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        xs = xs.ravel().astype(float)
        ys = ys.ravel().astype(float)
        if self.depthK is not None:
            q = (self.K @ np.linalg.solve(self.depthK, np.c_[xs, ys, np.ones_like(xs)].T)).T
            uv = q[:, :2] / q[:, 2:3]
        else:
            uv = np.c_[(xs + 0.5) * self.width / w, (ys + 0.5) * self.height / h]
        z = self.depth[ys.astype(int), xs.astype(int)]
        c = self.conf[ys.astype(int), xs.astype(int)] if self.conf is not None else np.ones_like(z)
        ok = np.isfinite(z) & (z > 0.05)
        if min_conf is not None:
            ok &= c >= min_conf
        rays = np.linalg.solve(self.K, np.c_[uv, np.ones(len(uv))].T).T
        Xc = rays[ok] * z[ok, None]
        return (Xc - self.t) @ self.R, c[ok]


class Scene:
    def __init__(self, method_dir, image_dir=None, max_points=700_000):
        md = Path(method_dir)
        self.method_dir = md
        rec = load_recon(md)
        T = json.loads((md / "metric_transform.json").read_text())
        s, Rm, tm = float(T["scale"]), np.array(T["R"], float), np.array(T["t"], float)
        self.s = s
        P = rec["points"].astype(np.float64)
        ok = np.all(np.isfinite(P), 1)
        P, col = P[ok], rec["colors"][ok]
        if len(P) > max_points:
            idx = np.random.default_rng(0).choice(len(P), max_points, replace=False)
            P, col = P[idx], col[idx]
        self.P = apply_sim3(s, Rm, tm, P)
        self.col = col
        Rc, tc = transform_cameras(s, Rm, tm, rec["R"], rec["t"])
        if image_dir is None:
            parts = md.resolve().parts
            scene = parts[parts.index("outputs") + 1] if "outputs" in parts else md.parent.name
            image_dir = REPO / "data" / scene / "images"
        image_dir = Path(image_dir)
        self.views = []
        for i, n in enumerate(rec["names"]):
            name = Path(str(n)).stem
            dk = f"depth_{n}" if f"depth_{n}" in rec else next(
                (k for k in rec if k.startswith("depth_") and Path(k[6:]).stem == name), None)
            depth = conf = depthK = None
            if dk is not None:
                depth = rec[dk].astype(np.float64) * s
                ck = "conf_" + dk[6:]
                conf = rec[ck].astype(np.float64) if ck in rec else None
                kk = "depthK_" + dk[6:]
                depthK = rec[kk].astype(np.float64) if kk in rec else None
            path = next((p for p in sorted(image_dir.glob(name + ".*"))), None)
            self.views.append(View(name, rec["K"][i].astype(float), Rc[i], tc[i], int(rec["width"][i]),
                                   int(rec["height"][i]), depth, conf, depthK, path))
        self._collect()

    @classmethod
    def from_views(cls, views, points, max_points=700_000):
        """Scene from roomtwin.views photos with their metric depth maps (roomtwin.metric_depth): what new rooms use. These
        maps agree between photos to about 1 cm where MASt3R's own differ by up to 8 cm on white walls."""
        self = cls.__new__(cls)
        self.method_dir, self.s = Path("."), 1.0
        P, col = points["xyz"].astype(float), points["rgb"]
        if len(P) > max_points:
            idx = np.random.default_rng(0).choice(len(P), max_points, replace=False)
            P, col = P[idx], col[idx]
        self.P, self.col, self.views = P, col, []
        for v in views.values():
            d = v.depth()
            D = np.where(d.mask & (d.violate <= d.agree), d.depth_m, 0)[::2, ::2]           # ~512 px, like MASt3R's
            K = d.K.copy(); K[:2, 2] -= 0.5; K[:2] /= 2                                     # its pixel-index intrinsics
            self.views.append(View(v.name, v.K, v.R, v.t, v.width, v.height, D.astype(float), None, K, v.path))
        self._collect()
        return self

    def _collect(self):
        self.names = [v.name for v in self.views]
        # per-view depth points (stride 2) with their view index: tells from which side a surface was seen
        dp, dv = [], []
        for i, v in enumerate(self.views):
            if v.depth is None:
                continue
            E, _ = v.depth_points(stride=2)
            dp.append(E)
            dv.append(np.full(len(E), i))
        self.DP = np.concatenate(dp) if dp else np.zeros((0, 3))
        self.DV = np.concatenate(dv) if dv else np.zeros(0, int)
        self.CC = np.array([v.C for v in self.views])


# ----------------------------------------------------------------------------- floor / ceiling
def fit_floor(P, rng=None):
    """Refine the floor around y=0 (the metric frame was already built from a floor fit)."""
    band = P[np.abs(P[:, 1]) < 0.08]
    band = subsample(band, 200_000, rng)
    pl = ransac_plane(band, 0.012, iters=1500, normal_prior=UP, max_angle_deg=5, rng=rng)
    n, d = pl["n"], pl["d"]
    if n[1] < 0:
        n, d = -n, -d
    inl = band[np.abs(band @ n + d) < 0.012]
    return dict(n=n.tolist(), d=float(d), tilt_deg=float(np.degrees(np.arccos(min(1, n[1])))),
                offset_at_origin_m=float(-d / n[1]), rms_m=float(np.sqrt(np.mean((inl @ n + d) ** 2))),
                n_inliers=int(len(inl)))


def fit_ceiling(P, rng=None):
    c = find_ceiling(P, UP, 0.0, rng=rng)
    return c


# ----------------------------------------------------------------------------- normals / Manhattan yaw
def normals(P, voxel=0.02, radius=0.08):
    try:
        import open3d as o3d
    except ImportError:              # same thing with scipy (open3d is not in .venv)
        from roomtwin.capture.frame import local_normals, thin
        Q = thin(P, voxel)
        return Q, *local_normals(Q, 30)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=40))
    Q = np.asarray(pc.points)
    N = np.asarray(pc.normals)
    # planarity: smallest/total eigenvalue of the local covariance
    pc.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=40))
    cov = np.asarray(pc.covariances)
    ev = np.linalg.eigvalsh(cov)
    curv = ev[:, 0] / np.maximum(ev.sum(1), 1e-12)
    return Q, N, curv


def yaw_from_normals(Q, N, curv, H):
    sel = (Q[:, 1] > 0.15) & (Q[:, 1] < H - 0.15) & (np.abs(N[:, 1]) < 0.1) & (curv < 0.02)
    phi = np.arctan2(N[sel, 2], N[sel, 0])
    a4 = np.mod(4 * phi, 2 * np.pi)
    nb = 1440
    hist, _ = np.histogram(a4, bins=nb, range=(0, 2 * np.pi))
    hs = gaussian_filter1d(hist.astype(float), 4, mode="wrap")
    pk = (np.argmax(hs) + 0.5) * 2 * np.pi / nb
    dif = np.angle(np.exp(1j * (a4 - pk)))
    win = np.abs(dif) < np.radians(4 * 6)
    mean = pk + np.angle(np.mean(np.exp(1j * dif[win])))
    theta = np.angle(np.exp(1j * mean)) / 4  # in (-45, 45]
    frac = float(win.mean())
    return float(theta), dict(n_normals=int(sel.sum()), frac_within_6deg=frac)


def axes(theta):
    ea = np.array([np.cos(theta), 0.0, np.sin(theta)])
    eb = np.array([-np.sin(theta), 0.0, np.cos(theta)])
    return ea, eb


def _lsd_segments(view, max_side=1600, min_len_frac=0.03):
    img, K = view.image(max_side)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector()
    segs = lsd.detect(g)[0]
    if segs is None:
        return np.zeros((0, 4)), K
    segs = segs.reshape(-1, 4)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[L > min_len_frac * max(g.shape)], K


def yaw_from_vanishing_points(views, theta0, span_deg=4.0, step_deg=0.05, sigma_deg=0.5):
    """Score candidate yaws by how many long image segments point at the two horizontal Manhattan VPs."""
    thetas = theta0 + np.radians(np.arange(-span_deg, span_deg + 1e-9, step_deg))
    total = np.zeros(len(thetas))
    per_view = {}
    for v in views:
        segs, K = _lsd_segments(v)
        if len(segs) == 0:
            continue
        m = (segs[:, :2] + segs[:, 2:]) / 2
        u = segs[:, 2:] - segs[:, :2]
        L = np.linalg.norm(u, axis=1)
        u /= L[:, None]
        sc = np.zeros(len(thetas))
        for i, th in enumerate(thetas):
            best = np.full(len(segs), np.inf)
            for e in axes(th):
                vp = K @ v.R @ e  # homogeneous VP
                w = vp[:2][None, :] - m * vp[2]
                w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-12
                err = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
                best = np.minimum(best, err)
            sc[i] = np.sum(L * np.exp(-0.5 * (np.degrees(np.arcsin(np.clip(best, 0, 1))) / sigma_deg) ** 2))
        per_view[v.name] = float(np.degrees(thetas[np.argmax(sc)] - theta0))
        total += sc / max(sc.max(), 1e-9)
    i = int(np.argmax(total))
    # peak sharpness: score at peak vs +-2 deg
    k = int(round(2.0 / step_deg))
    side = np.mean([total[max(i - k, 0)], total[min(i + k, len(total) - 1)]])
    return float(thetas[i]), dict(per_view_offset_deg=per_view, peak_over_pm2deg=float(total[i] / max(side, 1e-9)))


# ----------------------------------------------------------------------------- wall candidates
def wall_candidates(Q, N, curv, theta, H, scene=None, min_count=150, bin_m=0.01):
    """Vertical planes along both Manhattan axes: histogram peaks of the coordinate of points whose normal
    is aligned with the axis.  Each candidate gets: coordinate, horizontal coverage, ceiling reach, interior side."""
    ea, eb = axes(theta)
    cands = []
    for ax, (e, eo) in enumerate([(ea, eb), (eb, ea)]):
        sel = (np.abs(N @ e) > 0.94) & (Q[:, 1] > 0.05) & (Q[:, 1] < H + 0.05) & (curv < 0.03)
        c = Q[sel] @ e
        lo, hi = np.percentile(Q @ e, [0.1, 99.9]) + [-0.1, 0.1]     # a wall with nothing behind it is a peak too, not the rim
        nb = int((hi - lo) / bin_m) + 1
        hist, edges = np.histogram(c, bins=nb, range=(lo, lo + nb * bin_m))
        hs = gaussian_filter1d(hist.astype(float), 1.5)
        peaks, props = find_peaks(hs, height=min_count / 4, distance=int(0.08 / bin_m), prominence=min_count / 8)
        for p in peaks:
            c0 = edges[p] + bin_m / 2
            inl = sel.copy()
            inl[sel] = np.abs(c - c0) < 0.04
            pts = Q[inl]
            if len(pts) < min_count:
                continue
            c0 = float(np.median(pts @ e))
            along = pts @ eo
            ys = pts[:, 1]
            # horizontal coverage on 10 cm bins
            b0 = np.floor(along.min() / 0.1) * 0.1
            bins = np.floor((along - b0) / 0.1).astype(int)
            cnt = np.bincount(bins)
            covered = cnt >= 3
            hi_cnt = np.bincount(bins[ys > H - 0.45], minlength=len(cnt))
            top_cov = float((hi_cnt >= 2).sum() * 0.1)
            # interior side: point mass in a 1 m slab on each side over the same along-range
            co = Q @ e
            ao = Q @ eo
            inrange = (ao > np.percentile(along, 2)) & (ao < np.percentile(along, 98)) & (Q[:, 1] > 0.02)
            n_plus = int(((co > c0 + 0.1) & (co < c0 + 1.2) & inrange).sum())
            n_minus = int(((co < c0 - 0.1) & (co > c0 - 1.2) & inrange).sum())
            side = int(np.sign(n_plus - n_minus) or 1)
            side_src = "point mass"
            if scene is not None and len(scene.DP):
                # the side the cameras saw the surface from (per-view depth points on the plane)
                dco = scene.DP @ e
                dao = scene.DP @ eo
                m = (np.abs(dco - c0) < 0.03) & (dao > along.min()) & (dao < along.max()) & \
                    (scene.DP[:, 1] > 0.05) & (scene.DP[:, 1] < H)
                if m.sum() > 50:
                    sg = np.sign(scene.CC[scene.DV[m]] @ e - c0)
                    side = int(np.sign(sg.sum()) or side)
                    side_src = f"cameras ({int((sg > 0).sum())} vs {int((sg < 0).sum())} depth px)"
            # exterior emptiness per 10 cm bin: a wall has (almost) nothing behind it; furniture faces do
            rel = (co - c0) * side
            bo = np.floor((ao - b0) / 0.1).astype(int)
            okb = (bo >= 0) & (bo < len(cnt)) & (Q[:, 1] > 0.02)
            n_in = np.bincount(bo[okb & (rel > 0.1) & (rel < 1.0)], minlength=len(cnt))[:len(cnt)]
            n_out = np.bincount(bo[okb & (rel < -0.1) & (rel > -1.0)], minlength=len(cnt))[:len(cnt)]
            empty = covered & (n_out <= 0.1 * n_in + 2)
            # what is seen behind it over its top: a wardrobe in a corner, whose own back wall nobody can see
            over = okb & (rel < -0.12) & (rel > -1.5) & (Q[:, 1] > np.percentile(ys, 98) + 0.06) & (Q[:, 1] < H - 0.05)
            n_over = np.bincount(bo[over], minlength=len(cnt))[:len(cnt)]
            cands.append(dict(axis=ax, coord=c0, n=int(len(pts)), covered_m=float(covered.sum() * 0.1),
                              along_range=[float(np.percentile(along, 1)), float(np.percentile(along, 99))],
                              y_range=[float(np.percentile(ys, 1)), float(np.percentile(ys, 99))],
                              ceiling_reach_m=top_cov, side=side, side_from=side_src, n_plus=n_plus, n_minus=n_minus,
                              exterior_empty_m=float(empty.sum() * 0.1), seen_over_m=float((covered & (n_over >= 3)).sum() * 0.1)))
    return cands


def is_structural(c, H):
    """A wall bounds the room.  Accepted if it is >=0.5 m long and either
      * over >=0.5 m of its length there is (almost) nothing behind it (furniture faces - wardrobe, desk,
        open door leaf - have the wall behind them), or
      * it is the outermost vertical plane in its direction (no candidate behind it over its extent) and it
        reaches the ceiling or is >=1 m long (a window wall has the balcony behind it, so it is never 'empty').
    Ceiling reach alone is not required: the upper parts of white walls are often missing from the points. But where the room goes on
    behind it above its top, over most of its length, it is furniture (in seven rooms: true walls up to 0.4 of it, wardrobes 0.7 to 1)."""
    if c["covered_m"] < 0.5 or c["ceiling_reach_m"] < 0.3 and c.get("seen_over_m", 0) >= 0.7 * c["covered_m"]:
        return False
    return c["exterior_empty_m"] >= 0.5 or (c.get("outermost", False) and
                                            (c["ceiling_reach_m"] >= 0.3 or c["covered_m"] >= 1.0))


def mark_outermost(cands, overlap=0.3, gap=0.05):
    for c in cands:
        c["outermost"] = True
        for o in cands:
            if o is c or o["axis"] != c["axis"]:
                continue
            if (o["coord"] - c["coord"]) * c["side"] > -gap:
                continue
            lo = max(o["along_range"][0], c["along_range"][0])
            hi = min(o["along_range"][1], c["along_range"][1])
            if hi - lo > overlap * min(np.diff(o["along_range"])[0], np.diff(c["along_range"])[0]):
                c["outermost"] = False
                break
    return cands


def dedupe_candidates(cands, sep=0.2, overlap=0.3):
    """Same-axis, same-side structural candidates closer than `sep` with overlapping along-ranges are the
    same wall seen inconsistently by different views (or a wall + something flat on it): keep the best
    supported one; its position is refined later from points + photo junction lines."""
    keep = []
    for c in sorted(cands, key=lambda c: -c["n"]):
        dup = None
        for k in keep:
            if k["axis"] != c["axis"] or k["side"] != c["side"] or abs(k["coord"] - c["coord"]) > sep:
                continue
            lo = max(k["along_range"][0], c["along_range"][0])
            hi = min(k["along_range"][1], c["along_range"][1])
            short = min(np.diff(k["along_range"])[0], np.diff(c["along_range"])[0])
            if hi - lo > overlap * short:
                dup = k
                break
        if dup is None:
            keep.append(c)
        else:
            dup.setdefault("duplicates", []).append(round(c["coord"], 3))
            c["duplicate_of"] = round(dup["coord"], 3)
    return keep


# ----------------------------------------------------------------------------- free-space carving
def carve_free_space(scene, theta, H, extent, res=0.05, stride=2, step=0.05, max_depth=8.0):
    """2D (a,b) raster of cells crossed by camera rays (free space, any height in (0.05, H-0.05)),
    plus floor / ceiling point coverage.  extent = (a0,a1,b0,b1)."""
    ea, eb = axes(theta)
    a0, a1, b0, b1 = extent
    na, nb = int(np.ceil((a1 - a0) / res)), int(np.ceil((b1 - b0) / res))
    free = np.zeros((na, nb), np.int32)   # number of views whose rays cross the cell
    for v in scene.views:
        fv = np.zeros((na, nb), np.int32)
        if v.depth is None:
            continue
        E, cf = v.depth_points(stride=stride)
        C = v.C
        dist = np.linalg.norm(E - C, axis=1)
        keep = dist < max_depth
        E, dist = E[keep], dist[keep]
        ns = np.arange(step, max_depth, step)
        for k in range(0, len(E), 20000):
            Eb, db = E[k:k + 20000], dist[k:k + 20000]
            lam = ns[None, :] / db[:, None]          # (n, s)
            m = lam < 0.97
            X = C[None, None, :] + lam[..., None] * (Eb - C)[:, None, :]
            X = X[m]
            ok = (X[:, 1] > 0.05) & (X[:, 1] < H - 0.05)
            X = X[ok]
            ia = np.floor((X @ ea - a0) / res).astype(int)
            ib = np.floor((X @ eb - b0) / res).astype(int)
            ok = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
            np.add.at(fv, (ia[ok], ib[ok]), 1)
        free += fv >= 2
    P = scene.P
    surf = np.zeros((na, nb), np.int32)
    fc = (P[:, 1] < 0.03) | (np.abs(P[:, 1] - H) < 0.06)
    ia = np.floor((P[fc] @ ea - a0) / res).astype(int)
    ib = np.floor((P[fc] @ eb - b0) / res).astype(int)
    ok = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
    np.add.at(surf, (ia[ok], ib[ok]), 1)
    return free, surf


def interior_cells(A, B, free, surf, extent, res=0.05, thr=0.35):
    """Fraction of each (A[i]..A[i+1]) x (B[j]..B[j+1]) cell that is observed free / floor / ceiling."""
    a0, _, b0, _ = extent
    obs = (free >= 2) | (surf >= 2)   # >=2 views carve it (a mirror / window can fool one)
    na, nb = len(A) - 1, len(B) - 1
    frac = np.zeros((na, nb))
    for i in range(na):
        for j in range(nb):
            i0, i1 = int(round((A[i] - a0) / res)), int(round((A[i + 1] - a0) / res))
            j0, j1 = int(round((B[j] - b0) / res)), int(round((B[j + 1] - b0) / res))
            # shrink by one raster cell to avoid bleeding from neighbours
            blk = obs[i0 + 1:max(i1 - 1, i0 + 2), j0 + 1:max(j1 - 1, j0 + 2)]
            frac[i, j] = blk.mean() if blk.size else 0
    inside = frac >= thr
    # keep the connected component with the largest area
    lab, n = label(inside)
    if n > 1:
        areas = [((lab == k) * np.outer(np.diff(A), np.diff(B))).sum() for k in range(1, n + 1)]
        inside = lab == (1 + int(np.argmax(areas)))
    return inside, frac


def trace_polygon(inside, A, B):
    """Boundary of a union of grid cells as a CCW (in a,b) list of (i,j) grid-vertex indices."""
    edges = {}
    na, nb = inside.shape
    get = lambda i, j: 0 <= i < na and 0 <= j < nb and inside[i, j]
    for i in range(na):
        for j in range(nb):
            if not inside[i, j]:
                continue
            if not get(i, j - 1):
                edges[(i, j)] = (i + 1, j)
            if not get(i + 1, j):
                edges[(i + 1, j)] = (i + 1, j + 1)
            if not get(i, j + 1):
                edges[(i + 1, j + 1)] = (i, j + 1)
            if not get(i - 1, j):
                edges[(i, j + 1)] = (i, j)
    start = min(edges)
    loop = [start]
    cur = edges[start]
    while cur != start:
        loop.append(cur)
        cur = edges[cur]
    # drop collinear vertices
    out = []
    n = len(loop)
    for k in range(n):
        p, q, r = loop[k - 1], loop[k], loop[(k + 1) % n]
        if (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]) != 0:
            out.append(q)
    return out


# ----------------------------------------------------------------------------- walls from polygon
def poly_area(V):
    x, y = V[:, 0], V[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def line_intersect(n1, d1, n2, d2):
    """2D lines n.x + d = 0."""
    M = np.array([n1, n2])
    return np.linalg.solve(M, -np.array([d1, d2]))


def per_view_wall_offsets(scene, n2, d2, s_range, H, theta, band=0.10, min_pts=300):
    """Median signed distance (inward +) of each view's depth points near the wall line: the spread across
    views is the honest uncertainty of the point-cloud wall position (views disagree by several cm)."""
    ea, eb = axes(theta)
    ab = np.c_[scene.DP @ ea, scene.DP @ eb]
    dist = ab @ n2 + d2
    tang = np.array([-n2[1], n2[0]])
    s = ab @ tang
    lo, hi = min(s_range), max(s_range)
    m = (np.abs(dist) < band) & (s > lo + 0.1) & (s < hi - 0.1) & (scene.DP[:, 1] > 0.3) & (scene.DP[:, 1] < H - 0.1)
    out = {}
    for i, v in enumerate(scene.views):
        mv = m & (scene.DV == i)
        if mv.sum() < min_pts:
            continue
        dd = dist[mv]
        # mode of the distance histogram (robust to furniture in the band)
        h, e = np.histogram(dd, bins=np.arange(-band, band + 1e-9, 0.01))
        hs = gaussian_filter1d(h.astype(float), 1)
        k = int(np.argmax(hs))
        c = e[k] + 0.005
        sel = np.abs(dd - c) < 0.03
        out[v.name] = dict(offset_m=float(np.median(dd[sel])), n=int(sel.sum()))
    return out


def fit_wall_points(Q, N, curv, n2, d2, s_range, H, theta, band=0.05):
    """Robust point evidence for one wall (2D line n2.(a,b)+d2=0 in the (a,b) frame, n2 pointing inside).
    Returns Manhattan offset estimate, its sigma and the free-yaw line fit."""
    ea, eb = axes(theta)
    ab = np.c_[Q @ ea, Q @ eb]
    nab = np.c_[N @ ea, N @ eb]
    dist = ab @ n2 + d2
    tang = np.array([-n2[1], n2[0]])
    s = ab @ tang
    lo, hi = min(s_range), max(s_range)
    sel = (np.abs(dist) < band) & (s > lo + 0.08) & (s < hi - 0.08) & (Q[:, 1] > 0.1) & (Q[:, 1] < H - 0.05) \
        & (np.abs(nab @ n2) > 0.9) & (curv < 0.03)
    if sel.sum() < 30:
        return dict(n=int(sel.sum()))
    dd = dist[sel]
    med = float(np.median(dd))
    mad = float(1.4826 * np.median(np.abs(dd - med)))
    patches = len(np.unique(np.c_[np.floor(s[sel] / 0.1), np.floor(Q[sel, 1] / 0.1)], axis=0))
    sigma = max(mad / np.sqrt(max(patches, 1)), 0.003)
    # free-yaw fit (PCA of inliers within 2.5 MAD)
    k = np.abs(dd - med) < max(2.5 * mad, 0.01)
    pts = ab[sel][k]
    cen = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - cen, full_matrices=False)
    dirv = Vt[0]
    yaw_dev = float(np.degrees(np.arcsin(np.clip(dirv[0] * tang[1] - dirv[1] * tang[0], -1, 1))))
    nfree = np.array([-dirv[1], dirv[0]])
    if nfree @ n2 < 0:
        nfree = -nfree
    res_m = np.abs((pts - med * 0 - cen) @ np.array(n2))
    res_f = np.abs((pts - cen) @ nfree)
    return dict(n=int(sel.sum()), patches=int(patches), offset_m=med, mad_m=mad, sigma_m=float(sigma),
                yaw_dev_deg=yaw_dev, rms_manhattan_m=float(np.sqrt(np.mean((dd[k] - med) ** 2))),
                rms_free_m=float(np.sqrt(np.mean(res_f ** 2))), free_n=nfree.tolist(),
                free_d=float(-nfree @ cen), extent_s=[float(s[sel].min()), float(s[sel].max())],
                y_range=[float(np.percentile(Q[sel, 1], 1)), float(np.percentile(Q[sel, 1], 99))])


# ----------------------------------------------------------------------------- photo edge scans
class Grad:
    """Cached image gradients for edge scans."""

    def __init__(self, view, max_side=1600):
        img, K = view.image(max_side)
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        g = cv2.GaussianBlur(g, (0, 0), 1.2)
        self.gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        self.K = K
        self.shape = g.shape
        self.view = view

    def sample(self, uv):
        c = np.vstack([uv[:, 1], uv[:, 0]])
        return (map_coordinates(self.gx, c, order=1, mode="nearest"),
                map_coordinates(self.gy, c, order=1, mode="nearest"))


def scan_lines(grads, make_lines, offsets, n_samples=160, occl_tol=0.12):
    """For each view, mean |gradient . line-normal| along the projected 3D segments produced by
    make_lines(offset) -> list of (A,B).  Samples occluded at offset 0 (depth map much closer than the
    segment) or outside the image are dropped for all offsets.  Returns dict view -> (profile, n_valid)."""
    out = {}
    tau = np.linspace(0.04, 0.96, n_samples)
    base = make_lines(0.0)
    for gr in grads:
        v = gr.view
        h, w = gr.shape
        valid = []
        for (A, B) in base:
            X = A[None] + tau[:, None] * (B - A)[None]
            uv, z = v.project(X, gr.K)
            uvf, _ = v.project(X)
            ok = (z > 0.1) & (uv[:, 0] > 3) & (uv[:, 0] < w - 4) & (uv[:, 1] > 3) & (uv[:, 1] < h - 4)
            D = v.depth_at(np.nan_to_num(uvf))
            ok &= ~(np.isfinite(D) & (D < z - occl_tol - 0.04 * z))
            valid.append(ok)
        nval = int(sum(m.sum() for m in valid))
        if nval < 30:
            continue
        prof = []
        for off in offsets:
            tot, cnt = 0.0, 0
            for (A, B), ok in zip(make_lines(off), valid):
                if not ok.any():
                    continue
                X = A[None] + tau[ok, None] * (B - A)[None]
                uv, z = v.project(X, gr.K)
                pa, _ = v.project(np.array([A, B]), gr.K)
                d = pa[1] - pa[0]
                d /= np.linalg.norm(d) + 1e-9
                nrm = np.array([-d[1], d[0]])
                inb = (uv[:, 0] > 1) & (uv[:, 0] < w - 2) & (uv[:, 1] > 1) & (uv[:, 1] < h - 2) & (z > 0.1)
                gx, gy = gr.sample(uv[inb])
                tot += np.abs(gx * nrm[0] + gy * nrm[1]).sum()
                cnt += inb.sum()
            prof.append(tot / max(cnt, 1))
        out[v.name] = (np.array(prof), nval)
    return out


def wall_junction_profiles(grads, p3, q3, n3, H, offsets, skirting_hs):
    """Edge-scan profiles for one wall moved by `offset` along its inward normal n3:
       floor[h]: wall-floor junction (y=0) + skirting-board top edge (y=h) - a two-line model, so the strong
                 white/brown skirting edge cannot masquerade as the junction of a wall pushed ~h*D/Hcam back;
       floor0:   y=0 line alone;  ceil: wall-ceiling junction (y=H)."""
    up = np.array([0.0, 1.0, 0.0])
    sh = lambda X, off: X + off * n3
    floor = {}
    for h in skirting_hs:
        floor[round(float(h), 3)] = scan_lines(grads, lambda off, h=h: [(sh(p3, off), sh(q3, off)),
                                                                        (sh(p3 + h * up, off), sh(q3 + h * up, off))],
                                               offsets)
    floor0 = scan_lines(grads, lambda off: [(sh(p3, off), sh(q3, off))], offsets)
    ceil = scan_lines(grads, lambda off: [(sh(p3 + H * up, off), sh(q3 + H * up, off))], offsets)
    return dict(floor=floor, floor0=floor0, ceil=ceil)


def combine_profiles(profiles, offsets):
    """Sum per-view profiles normalised by their median; return best offset, a sigma from peak width
    and a prominence score."""
    if not profiles:
        return None
    tot = np.zeros(len(offsets))
    for prof, n in profiles.values():
        p = prof / max(np.median(prof), 1e-9)
        tot += p * np.sqrt(n)
    tot /= sum(np.sqrt(n) for _, n in profiles.values())
    i = int(np.argmax(tot))
    base = np.median(tot)
    half = base + 0.5 * (tot[i] - base)
    above = np.where(tot >= half)[0]
    # contiguous run around the peak
    l = i
    while l - 1 in above:
        l -= 1
    r = i
    while r + 1 in above:
        r += 1
    width = offsets[r] - offsets[l] + (offsets[1] - offsets[0])
    per_view = {k: float(offsets[int(np.argmax(p))]) for k, (p, _) in profiles.items()}
    agree = np.array([abs(x - offsets[i]) <= max(width / 2, 0.03) for x in per_view.values()])
    sigma = max(width / 2.355 / np.sqrt(max(agree.sum(), 1)), 0.004)
    return dict(offset_m=float(offsets[i]), sigma_m=float(sigma), prominence=float(tot[i] / max(base, 1e-9)),
                fwhm_m=float(width), per_view_offset_m=per_view, n_views=len(profiles),
                n_views_agree=int(agree.sum()), profile=tot.round(4).tolist())


def fuse(est):
    """Inverse-variance fusion of (value, sigma) pairs (None entries skipped)."""
    est = [(v, s) for v, s in est if v is not None and s is not None]
    if not est:
        return None, None
    w = np.array([1 / s ** 2 for _, s in est])
    v = np.array([v for v, _ in est])
    return float((w * v).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


# ----------------------------------------------------------------------------- openings
def wall_ray_evidence(scene, wall, H, res=0.05, beyond=0.15, surf_tol=0.06, min_conf=None):
    """Raster on the wall (s along wall from vertex A, y up): rays that END on the wall (surface) and rays that
    pass THROUGH it (end > `beyond` m behind it) -> openings."""
    A, B = np.array(wall["A3"]), np.array(wall["B3"])
    n = np.array(wall["n3"])
    d = -n @ A
    L = np.linalg.norm(B - A)
    tang = (B - A) / L
    ns, ny = int(np.ceil(L / res)), int(np.ceil(H / res))
    surf = np.zeros((ns, ny), np.int32)
    thru = np.zeros((ns, ny), np.int32)
    per_view = {}
    thr_s = []
    for v in scene.views:
        if v.depth is None:
            continue
        E, cf = v.depth_points(stride=1, min_conf=min_conf)
        C = v.C
        sC = n @ C + d
        if sC <= 0.05:
            continue
        sE = E @ n + d
        # surface hits
        m = np.abs(sE) < surf_tol
        X = E[m]
        si = np.floor(((X - A) @ tang) / res).astype(int)
        yi = np.floor(X[:, 1] / res).astype(int)
        ok = (si >= 0) & (si < ns) & (yi >= 0) & (yi < ny)
        np.add.at(surf, (si[ok], yi[ok]), 1)
        # through-rays, recorded where they cross the wall's inner face.  (Oblique views see the jamb faces
        # inside the wall thickness, so this under-estimates the width by ~thickness*tan(angle); crossing
        # deeper planes instead picks up the hallway beyond the wall - tried, worse.  Sides are refined from
        # the photos' jamb edges afterwards.)
        tot = 0
        for depth in (0.0,):
            m = sE < -(beyond + depth)
            lam = (sC + depth) / (sC - sE[m])
            X = C + lam[:, None] * (E[m] - C)
            si = np.floor(((X - A) @ tang) / res).astype(int)
            yi = np.floor(X[:, 1] / res).astype(int)
            ok = (si >= 0) & (si < ns) & (yi >= 0) & (yi < ny)
            np.add.at(thru, (si[ok], yi[ok]), 1)
            tot += int(ok.sum())
        per_view[v.name] = tot
        # floor points just BEHIND the inner wall face (threshold strip inside the wall thickness / just beyond)
        m = (E[:, 1] > -0.03) & (E[:, 1] < 0.09) & (sE < -0.02) & (sE > -0.30)
        if m.any():
            thr_s.append((E[m] - A) @ tang)
    thr_s = np.concatenate(thr_s) if thr_s else np.zeros(0)
    return surf, thru, per_view, thr_s


def find_openings(surf, thru, res=0.05, H=2.8, min_w=0.4, min_h=0.6):
    """Openings = connected regions where through-rays dominate; returns list of rectangles."""
    op = (thru >= 3) & (thru > 2 * surf)
    op = binary_closing(op, np.ones((3, 3)))
    lab, n = label(op)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        si, yi = np.where(m)
        s0, s1 = si.min() * res, (si.max() + 1) * res
        y0, y1 = yi.min() * res, (yi.max() + 1) * res
        if s1 - s0 < min_w or y1 - y0 < min_h:
            continue
        # robust extents: columns / rows with substantial through-evidence
        colfrac = m.sum(1)
        rowfrac = m.sum(0)
        cols = np.where(colfrac >= 0.3 * colfrac.max())[0]
        rows = np.where(rowfrac >= 0.3 * rowfrac.max())[0]
        s0, s1 = cols.min() * res, (cols.max() + 1) * res
        y0, y1 = rows.min() * res, (rows.max() + 1) * res
        # is the top bounded by observed wall surface above it?
        above = surf[cols.min():cols.max() + 1, rows.max() + 1:]
        top_bounded = bool(above.size and (above.sum(1) > 0).mean() > 0.5 and
                           (above[:, :4].sum(1) > 0).mean() > 0.3)
        side_l = surf[max(cols.min() - 4, 0):cols.min(), rows.min():rows.max() + 1].sum() > 0
        side_r = surf[cols.max() + 1:cols.max() + 5, rows.min():rows.max() + 1].sum() > 0
        out.append(dict(s0=float(s0), s1=float(s1), y0=float(y0), y1=float(y1), n_cells=int(m.sum()),
                        thru_rays=int(thru[m].sum()), top_bounded=top_bounded,
                        sides_bounded=[bool(side_l), bool(side_r)]))
    return out


# ----------------------------------------------------------------------------- multi-view plane sweep
def _box(img, k):
    return cv2.boxFilter(img, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def plane_sweep(scene, surf, offsets, occ=None, texel=0.01, max_side=1280, win=7, min_pair_px=400,
                y_range=None):
    """Photo-consistency of a planar surface moved by `offset` along its inward normal.
    For every offset the surface grid is projected into all views; for each view pair the windowed ZNCC of
    the sampled intensities is averaged over texels both views see (visibility from the furniture occupancy
    grid at offset 0), weighted by texture strength.  Skirting boards, switch plates, stickies, cracks,
    wood grain... are exactly on the plane, so the true offset maximises agreement; clutter in front of the
    wall (mattress edges, furniture) is not consistent across views.  Returns dict with best offset, sigma,
    prominence, per-pair argmax."""
    O, U, V, Lu, Lv, n = surf["O"], surf["U"], surf["V"], surf["Lu"], surf["Lv"], surf["n"]
    W = max(int(Lu / texel), 4)
    Hh = max(int(Lv / texel), 4)
    u = (np.arange(W) + 0.5) * Lu / W
    v = (np.arange(Hh) + 0.5) * Lv / Hh
    uu, vv = np.meshgrid(u, v)
    keep = np.ones(uu.shape, bool)
    if y_range is not None and surf["kind"] == "wall":
        keep &= (vv >= y_range[0]) & (vv <= y_range[1])
    if surf["kind"] != "wall":
        from roomtwin.shell_texture import points_in_poly
        keep &= points_in_poly(np.c_[uu.ravel(), vv.ravel()], surf["poly"]).reshape(uu.shape)
    X0 = O + uu[..., None] * U + vv[..., None] * V
    grays, Ks, vis = [], [], []
    for vw in scene.views:
        img, K = vw.image(max_side)
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        uv, z = vw.project(X0.reshape(-1, 3), K)
        ray = X0.reshape(-1, 3) - vw.C
        ok = keep.ravel() & (z > 0.2) & (uv[:, 0] > 2) & (uv[:, 0] < g.shape[1] - 3) & (uv[:, 1] > 2) & \
            (uv[:, 1] < g.shape[0] - 3) & ((ray @ n) < 0)
        cosang = np.abs(ray @ n) / np.linalg.norm(ray, axis=1)
        ok &= cosang > 0.15
        if occ is not None and ok.any():
            step = 4
            okc = ok.reshape(Hh, W)[::step, ::step]
            Xc = X0[::step, ::step][okc]
            blk = np.zeros(okc.shape, bool)
            blk[okc] = occ.blocked(vw.C, Xc)
            blk = cv2.resize(blk.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST).astype(bool)
            ok &= ~blk.ravel()
        grays.append(g)
        Ks.append(K)
        vis.append(ok.reshape(Hh, W))
    idx = [i for i in range(len(scene.views)) if vis[i].sum() > min_pair_px]
    pairs = [(i, j) for a, i in enumerate(idx) for j in idx[a + 1:] if (vis[i] & vis[j]).sum() > min_pair_px]
    if not pairs:
        return None
    prof = np.zeros((len(pairs), len(offsets)))
    wts = np.zeros(len(pairs))
    for k, off in enumerate(offsets):
        X = (X0 + off * n).reshape(-1, 3)
        S = {}
        for i in idx:
            uv, _ = scene.views[i].project(X, Ks[i])
            S[i] = cv2.remap(grays[i], uv[:, 0].reshape(Hh, W).astype(np.float32),
                             uv[:, 1].reshape(Hh, W).astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        stats = {i: (_box(S[i], win), _box(S[i] * S[i], win)) for i in idx}
        for p, (i, j) in enumerate(pairs):
            m = vis[i] & vis[j]
            mi, mii = stats[i]
            mj, mjj = stats[j]
            mij = _box(S[i] * S[j], win)
            vi = np.maximum(mii - mi * mi, 0)
            vj = np.maximum(mjj - mj * mj, 0)
            zn = (mij - mi * mj) / np.sqrt(vi * vj + 1e-6)
            tex = np.clip(np.sqrt(np.sqrt(vi * vj)) / 4.0, 0, 1)   # ~4 grey levels std = textured
            w = m * tex
            prof[p, k] = (zn * w).sum() / max(w.sum(), 1e-6)
            if k == len(offsets) // 2:
                wts[p] = w.sum()
    keep_p = wts > 50
    if not keep_p.any():
        return None
    prof, wts = prof[keep_p], wts[keep_p]
    pairs = [p for p, kp in zip(pairs, keep_p) if kp]
    tot = (prof * np.sqrt(wts)[:, None]).sum(0) / np.sqrt(wts).sum()
    b = int(np.argmax(tot))
    # sub-step peak (parabola)
    off_best = float(offsets[b])
    if 0 < b < len(tot) - 1:
        den = tot[b - 1] - 2 * tot[b] + tot[b + 1]
        if den < 0:
            off_best += float(0.5 * (tot[b - 1] - tot[b + 1]) / den * (offsets[1] - offsets[0]))
    per_pair = np.array([offsets[int(np.argmax(p))] for p in prof])
    near = np.abs(per_pair - off_best) <= 0.03
    spread = float(np.sqrt(np.average((per_pair[near] - off_best) ** 2, weights=wts[near]))) if near.sum() > 1 else 0.02
    sigma = max(spread / np.sqrt(max(near.sum(), 1)), 0.005)
    base = float(np.median(tot))
    return dict(offset_m=off_best, sigma_m=sigma, peak_zncc=float(tot[b]), median_zncc=base,
                contrast=float(tot[b] - base), n_pairs=len(pairs), n_pairs_agree=int(near.sum()),
                per_pair_offset_m={f"{scene.views[i].name}-{scene.views[j].name}": float(o)
                                   for (i, j), o in zip(pairs, per_pair)},
                profile=tot.round(4).tolist())
