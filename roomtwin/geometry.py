"""Geometry helpers: triangulation, plane RANSAC (floor / ceiling / walls), ray casting, pixel lifting."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares


# ----------------------------------------------------------------------------- triangulation
def projection_matrix(K, R, t):
    return K @ np.hstack([R, np.asarray(t).reshape(3, 1)])


def triangulate_dlt(Ps, uvs):
    """Linear (normalised DLT) triangulation of one point from >=2 views."""
    A = []
    for P, (u, v) in zip(Ps, uvs):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.array(A)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def reproject(P, X):
    x = P @ np.r_[X, 1.0]
    return x[:2] / x[2], x[2]


def triangulate_refine(Ps, uvs, X0=None):
    """DLT then Levenberg-Marquardt on reprojection error. Returns X, per-view residual px."""
    X0 = triangulate_dlt(Ps, uvs) if X0 is None else X0
    uvs = np.asarray(uvs, float)

    def res(X):
        return np.concatenate([reproject(P, X)[0] - uv for P, uv in zip(Ps, uvs)])

    if len(Ps) >= 2:
        r = least_squares(res, X0, method="lm" if 2 * len(Ps) >= 3 else "trf")
        X = r.x
    else:
        X = X0
    e = np.linalg.norm(res(X).reshape(-1, 2), axis=1)
    return X, e


# ----------------------------------------------------------------------------- planes
def fit_plane_lsq(P):
    c = P.mean(0)
    _, S, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]
    return n, -n @ c, S


def ransac_plane(P, thr, iters=2000, normal_prior=None, max_angle_deg=None, rng=None,
                 vertical_to=None, score_fn=None):
    """RANSAC plane n.x + d = 0.
    normal_prior/max_angle_deg: only accept planes whose normal is within angle of +-prior.
    vertical_to=up: only planes containing the up direction (walls); sampled with 2 points."""
    rng = np.random.default_rng(0) if rng is None else rng
    P = np.asarray(P, float)
    N = len(P)
    if N < 3:
        return None
    best = (None, None, -1, None)
    cos_lim = np.cos(np.radians(max_angle_deg)) if max_angle_deg is not None else None
    for _ in range(iters):
        if vertical_to is not None:
            i, j = rng.choice(N, 2, replace=False)
            n = np.cross(P[j] - P[i], vertical_to)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            d = -n @ P[i]
        else:
            i, j, k = rng.choice(N, 3, replace=False)
            n = np.cross(P[j] - P[i], P[k] - P[i])
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if cos_lim is not None and abs(n @ normal_prior) < cos_lim:
                continue
            d = -n @ P[i]
        r = np.abs(P @ n + d)
        inl = r < thr
        sc = inl.sum() if score_fn is None else score_fn(inl, n, d)
        if sc > best[2]:
            best = (n, d, sc, inl)
    n, d, sc, inl = best
    if n is None:
        return None
    # least-squares refinement on inliers (keep constraint for walls)
    for _ in range(2):
        Q = P[inl]
        if len(Q) < 3:
            break
        if vertical_to is not None:
            u = vertical_to / np.linalg.norm(vertical_to)
            Qh = Q - np.outer(Q @ u, u)
            c = Qh.mean(0)
            _, _, Vt = np.linalg.svd(Qh - c, full_matrices=False)
            # direction of largest spread in the horizontal plane is along the wall
            along = Vt[0]
            n = np.cross(along, u)
            n /= np.linalg.norm(n)
            d = -n @ c
        else:
            n2, d2, _ = fit_plane_lsq(Q)
            if n2 @ n < 0:
                n2, d2 = -n2, -d2
            n, d = n2, d2
        inl = np.abs(P @ n + d) < thr
    return dict(n=n, d=float(d), inliers=inl, n_inliers=int(inl.sum()))


def orient_plane(n, d, p_positive):
    """Flip so that p_positive is on the positive side."""
    if n @ p_positive + d < 0:
        return -n, -d
    return n, d


def subsample(P, n, rng=None, *others):
    rng = np.random.default_rng(0) if rng is None else rng
    if len(P) <= n:
        return (P,) + others if others else P
    idx = rng.choice(len(P), n, replace=False)
    return (P[idx],) + tuple(o[idx] for o in others) if others else P[idx]


def find_floor(P, up, ref_point, min_below=0.2, thr=0.02, max_angle=12.0, rng=None):
    """Floor = dominant plane below ref_point (the lid) with normal near `up`.
    Returns dict(n,d) oriented with +n toward ref_point, plus stats."""
    up = up / np.linalg.norm(up)
    h = (P - ref_point) @ up
    cand = P[h < -min_below]
    if len(cand) < 100:
        return None
    cand = subsample(cand, 200_000, rng)
    pl = ransac_plane(cand, thr, iters=3000, normal_prior=up, max_angle_deg=max_angle, rng=rng)
    if pl is None:
        return None
    n, d = orient_plane(pl["n"], pl["d"], ref_point)
    dist_all = P @ n + d
    band = np.abs(dist_all) < 0.05
    res = dist_all[band]
    return dict(n=n, d=d, n_inliers_2cm=int((np.abs(dist_all) < thr).sum()), n_band_5cm=int(band.sum()),
                rms_band_5cm_m=float(np.sqrt(np.mean(res ** 2))) if len(res) else None,
                mad_band_5cm_m=float(np.median(np.abs(res - np.median(res))) * 1.4826) if len(res) else None,
                p05_p95_band_m=[float(np.percentile(res, 5)), float(np.percentile(res, 95))] if len(res) else None,
                tilt_vs_prior_deg=float(np.degrees(np.arccos(np.clip(abs(n @ up), -1, 1)))),
                ref_height_m=float(n @ ref_point + d))


def find_ceiling(P, floor_n, floor_d, min_height=1.8, thr=0.025, max_angle=10.0, rng=None,
                 max_frac_above=0.05, min_area_m2=1.5, cell=0.2):
    """Ceiling = horizontal plane above min_height that (a) has almost no points above it and
    (b) covers a real area (occupancy of 20 cm cells).  Otherwise returns found=False with the reason
    and the highest reconstructed point (a lower bound for the ceiling)."""
    h = P @ floor_n + floor_d
    cand = P[h > min_height]
    top = float(np.percentile(h, 99.9)) if len(h) else None
    if len(cand) < 100:
        return dict(found=False, reason="no points above %.1f m" % min_height, max_point_height_p999_m=top)
    cand = subsample(cand, 200_000, rng)
    hc = cand @ floor_n + floor_d
    # horizontal axes for occupancy
    a = np.cross(floor_n, [1.0, 0, 0] if abs(floor_n[0]) < 0.9 else [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(floor_n, a)
    rng = np.random.default_rng(2) if rng is None else rng
    remaining = np.ones(len(cand), bool)
    tried = []
    for _ in range(4):  # a few candidate horizontal planes, highest valid wins
        if remaining.sum() < 100:
            break
        pl = ransac_plane(cand[remaining], thr, iters=2000, normal_prior=floor_n, max_angle_deg=max_angle, rng=rng)
        if pl is None or pl["n_inliers"] < 50:
            break
        Q = cand[remaining][pl["inliers"]]
        hin = Q @ floor_n + floor_d
        hp = float(np.median(hin))
        n = pl["n"] if pl["n"] @ floor_n > 0 else -pl["n"]
        occ = len(set(map(tuple, np.floor(np.c_[Q @ a, Q @ b] / cell).astype(int).tolist())))
        area = occ * cell * cell
        frac_above = float((hc > hp + 0.1).mean())
        info = dict(height_m=hp, height_p10_p90=[float(np.percentile(hin, 10)), float(np.percentile(hin, 90))],
                    n_inliers=int(pl["n_inliers"]), n_candidates=int(len(cand)), area_m2=float(area),
                    frac_points_above=frac_above,
                    angle_to_floor_deg=float(np.degrees(np.arccos(np.clip(n @ floor_n, -1, 1)))))
        tried.append(info)
        idx = np.where(remaining)[0][pl["inliers"]]
        remaining[idx] = False
        if frac_above <= max_frac_above and area >= min_area_m2:
            return dict(found=True, **info, max_point_height_p999_m=top, rejected=tried[:-1])
    return dict(found=False, reason="no horizontal plane above %.1f m with <%.0f%% points above it and >%.1f m2 coverage"
                % (min_height, max_frac_above * 100, min_area_m2), max_point_height_p999_m=top, rejected=tried)


def find_walls(P, up, h, hmin=0.3, hmax=None, n_walls=5, thr=0.025, min_frac=0.02, min_extent=0.8, rng=None):
    """Sequential RANSAC of vertical planes on points with height in [hmin,hmax] (h = height above floor)."""
    rng = np.random.default_rng(1) if rng is None else rng
    sel = (h > hmin) & ((h < hmax) if hmax is not None else True)
    Q = subsample(P[sel], 150_000, rng)
    hq = None
    walls = []
    remaining = np.ones(len(Q), bool)
    total = len(Q)
    for _ in range(n_walls * 2):
        if remaining.sum() < 200 or len(walls) >= n_walls:
            break
        R = Q[remaining]
        pl = ransac_plane(R, thr, iters=1500, vertical_to=up, rng=rng)
        if pl is None or pl["n_inliers"] < min_frac * total:
            break
        inl_pts = R[pl["inliers"]]
        along = np.cross(up, pl["n"])
        ext_h = np.ptp(inl_pts @ along)
        ext_v = np.ptp(inl_pts @ up)
        idx = np.where(remaining)[0][pl["inliers"]]
        remaining[idx] = False
        walls.append(dict(n=pl["n"], d=pl["d"], n_inliers=int(pl["n_inliers"]), frac=float(pl["n_inliers"] / total),
                          extent_h_m=float(ext_h), extent_v_m=float(ext_v),
                          is_wall_like=bool(ext_h > min_extent and ext_v > min_extent)))
    return walls


def wall_angles(walls):
    """Pairwise angles between plane normals folded to [0,90]; deviation from Manhattan (0 or 90)."""
    out = []
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            a = np.degrees(np.arccos(np.clip(abs(walls[i]["n"] @ walls[j]["n"]), 0, 1)))
            dev = min(a, 90 - a)
            sep = None
            if a < 10:  # parallel: separation
                sep = float(abs(walls[i]["d"] - np.sign(walls[i]["n"] @ walls[j]["n"]) * walls[j]["d"]))
            out.append(dict(i=i, j=j, angle_deg=float(a), manhattan_dev_deg=float(dev), parallel_sep_m=sep))
    return out


# ----------------------------------------------------------------------------- rays / lifting
def pixel_ray(K, R, t, uv):
    """World-frame ray (origin C, unit dir) through pixel uv."""
    C = -R.T @ t
    d = R.T @ np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    return C, d / np.linalg.norm(d)


def ray_plane(C, d, n, dd):
    den = n @ d
    if abs(den) < 1e-9:
        return None
    lam = -(n @ C + dd) / den
    if lam <= 0:
        return None
    return C + lam * d


def depth_index(uv, K, width, height, shape, depthK=None):
    """Full-res pixel(s) (N,2) -> continuous (x,y) index into a depth map of `shape`.
    With depthK (depth-map intrinsics, pixel-index convention, e.g. after a crop) the mapping is
    depthK K^-1; otherwise the depth map is assumed to cover the full image (resize only)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    h, w = shape
    if depthK is not None:
        q = (np.asarray(depthK) @ np.linalg.solve(K, np.c_[uv, np.ones(len(uv))].T)).T
        return q[:, :2] / q[:, 2:3]
    return np.c_[(uv[:, 0]) * w / width - 0.5, (uv[:, 1]) * h / height - 0.5]


def lift_pixel(K, R, t, uv, width, height, points=None, depth=None, radius_frac=0.004, depthK=None):
    """3D point (world frame) on the visible surface at pixel uv.
    Prefers a per-view depth map (z-depth, any resolution); else projects `points` and takes the
    front-most cluster within radius. Returns (X, info) or (None, info)."""
    uv = np.asarray(uv, float)
    if depth is not None:
        h, w = depth.shape
        x, y = depth_index(uv, K, width, height, depth.shape, depthK)[0]
        x0, y0 = int(np.clip(np.round(x), 0, w - 1)), int(np.clip(np.round(y), 0, h - 1))
        win = depth[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2]
        z = float(np.median(win[np.isfinite(win) & (win > 0)])) if np.any(np.isfinite(win) & (win > 0)) else None
        if z is not None:
            Xc = z * np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
            return R.T @ (Xc - t), dict(source="depth_map", z=z)
    if points is None:
        return None, dict(source="none")
    xc = points @ R.T + t
    front = xc[:, 2] > 1e-6
    xc = xc[front]
    p = xc @ K.T
    px = p[:, :2] / p[:, 2:3]
    r = radius_frac * max(width, height)
    m = np.linalg.norm(px - uv, axis=1) < r
    if m.sum() < 3:
        return None, dict(source="points", n=int(m.sum()))
    z = xc[m, 2]
    z0 = np.percentile(z, 10)
    keep = z < z0 * 1.05
    zz = float(np.median(z[keep]))
    Xc = zz * np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    return R.T @ (Xc - t), dict(source="points", n=int(m.sum()), z=zz)
