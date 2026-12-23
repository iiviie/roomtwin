"""Floor, up and wall directions of a reconstruction that has none of them: the frame of a new room.

Result: x_metric = scale * R @ x_recon + t with the floor at y = 0, +y up, the walls along x and z, the origin on the floor
under the middle of the cameras, and most photos looking towards -z (so the most photographed wall is the far one).
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

from ..geometry import orient_plane, ransac_plane, subsample
from ..recon_format import camera_centers


def rough_up(R, iters=30):
    """People hold a phone with one edge roughly level, so 'up' is the direction most perpendicular to all the cameras' x
    axes. Robust (L1): single photos tilted by 30 degrees do not matter, a common tilt does. Good to a few degrees."""
    X, down = np.asarray(R)[:, 0], np.asarray(R)[:, 1]
    w = np.ones(len(X))
    for _ in range(iters):
        # the photos' own 'down' adds a weak vote: with cameras all facing one way the x axes alone leave a free tilt
        M = (X * w[:, None]).T @ X - 0.02 * np.outer(down.mean(0), down.mean(0))
        up = np.linalg.eigh(M)[1][:, 0]
        w = 1 / np.maximum(np.abs(X @ up), 0.02)
    return up if down.mean(0) @ up < 0 else -up


def local_normals(P, k=30):
    """Normal and flatness (smallest / all eigenvalues) of each point's neighbourhood."""
    _, idx = cKDTree(P).query(P, k=min(k, len(P)), workers=4)
    N, flat = np.empty_like(P), np.empty(len(P))
    for a in range(0, len(P), 50_000):
        Q = P[idx[a:a + 50_000]]
        Q = Q - Q.mean(1, keepdims=True)
        ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
        N[a:a + 50_000], flat[a:a + 50_000] = V[:, :, 0], ev[:, 0] / np.maximum(ev.sum(1), 1e-20)
    return N, flat


def thin(P, voxel):
    """One point (mean) per voxel."""
    q = np.floor(P / voxel).astype(np.int64)
    q -= q.min(0)
    _, inv, n = np.unique(q[:, 0] << 42 | q[:, 1] << 21 | q[:, 2], return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inv, P[:, i]) for i in range(3)], 1) / n[:, None]


def find_floor(P, N, flat, C, up, unit, max_angle=25.0):
    """Lowest large level surface under the cameras. `unit` = rough metres -> reconstruction units.

    Beds and desks are level too, so size alone does not decide: among level planes the lowest one wins that has at least
    15 % of the biggest one's points and (almost) nothing underneath."""
    rng = np.random.default_rng(0)
    level = (np.abs(N @ up) > np.cos(np.radians(max_angle))) & (flat < 0.03)
    below = (P @ up) < np.median(C @ up) - 0.5 * unit
    Q = P[level & below]
    if len(Q) < 200:
        raise ValueError("no floor found: the photos show too little of it")
    planes, rest = [], np.ones(len(Q), bool)
    for _ in range(6):
        if rest.sum() < 100:
            break
        pl = ransac_plane(Q[rest], 0.02 * unit, iters=1500, normal_prior=up, max_angle_deg=max_angle, rng=rng)
        if pl is None or pl["n_inliers"] < 100:
            break
        n, d = orient_plane(pl["n"], pl["d"], np.median(C, 0))
        under = float(((P @ n + d) < -0.10 * unit).mean())
        planes.append(dict(n=n, d=d, count=pl["n_inliers"], under=under, height=float(np.median(C @ n + d)) / unit))
        idx = np.flatnonzero(rest)
        rest[idx[pl["inliers"]]] = False
    big = max(p["count"] for p in planes)
    good = [p for p in planes if p["count"] > 0.15 * big and p["under"] < 0.05] or [min(planes, key=lambda p: p["under"])]
    return max(good, key=lambda p: p["height"]), planes


def wall_yaw(N, flat, up, a, b):
    """Angle of the walls in the plane spanned by the level axes a, b (radians, within 45 deg), and how sure (share within 4 deg)."""
    side = (np.abs(N @ up) < 0.12) & (flat < 0.02)
    phi = np.arctan2(N[side] @ b, N[side] @ a) * 4
    h = np.histogram(np.mod(phi, 2 * np.pi), 720, (0, 2 * np.pi))[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-24, 25) / 8) ** 2)
    h = np.convolve(np.r_[h[-24:], h, h[:24]], k, "valid")
    peak = (np.argmax(h) + 0.5) * np.pi / 360
    near = np.abs(np.angle(np.exp(1j * (phi - peak)))) < np.radians(16)
    peak += np.angle(np.mean(np.exp(1j * (phi[near] - peak))))
    return float(np.angle(np.exp(1j * peak)) / 4), float(near.mean())


TURNED = 10.0        # deg. In six rooms the 69 photos in their right place saw the walls up to 7 deg off, the two misplaced ones 16 and 19


def turned_photos(rec, R, normals):
    """[(photo, degrees)] of photos that see their walls in other directions than the room has them: they hang on the others by too little (a
    corner of a shelf, one of two equal pictures) and were put in the wrong place. Nothing else notices it, because where photos hardly overlap
    nothing contradicts. Independent of the cameras' own matching: `normals` {photo: H x W x 3} come from the single photos (MoGe-2).
    Blind to photos that are only shifted, and to a turn by 90 degrees."""
    out = []
    for i, n in enumerate(map(str, rec["names"])):
        N = normals[n][::6, ::6].reshape(-1, 3).astype(float); size = np.linalg.norm(N, axis=1); ok = np.isfinite(size) & (size > .5)
        W = N[ok] / size[ok, None] @ np.asarray(rec["R"][i], float) @ np.asarray(R).T
        if len(W) < 500 or (np.abs(W[:, 1]) < .12).mean() < .1:
            continue                                         # hardly a wall in it
        yaw, share = wall_yaw(W, np.zeros(len(W)), np.array([0, 1., 0]), np.array([0, 0, 1.]), np.array([1., 0, 0]))
        if share > .4 and abs(np.degrees(yaw)) > TURNED:
            out.append((n, round(float(np.degrees(yaw)), 1)))
    return out


def without(rec, lost, trust=1.5):
    """The reconstruction without some photos. Its points are stored photo after photo: the pixels with a confidence over `trust`."""
    names = list(map(str, rec["names"])); keep = np.array([n not in lost for n in names])
    of = np.repeat(np.arange(len(names)), [int((rec[f"conf_{n}"] > trust).sum()) for n in names])
    if len(of) != len(rec["points"]) or keep.all():
        return rec
    return {**rec, **{k: np.asarray(rec[k])[keep] for k in ("names", "K", "R", "t", "width", "height")}, **{k: rec[k][keep[of]] for k in ("points", "colors")}}


def find_frame(rec, unit=1.0):
    """-> dict(R, floor_n, floor_d, ...) for a reconstruction in its own units; `unit` = rough number of those per metre."""
    P = rec["points"][np.isfinite(rec["points"]).all(1)].astype(float)
    C = camera_centers(rec["R"], rec["t"])
    up0 = rough_up(rec["R"])
    Q = thin(subsample(P, 1_500_000), 0.03 * unit)
    if len(Q) > 200_000:
        Q = subsample(Q, 200_000)
    N, flat = local_normals(Q)
    floor, planes = find_floor(Q, N, flat, C, up0, unit)
    # refine on the full cloud: the floor's own points, trimmed
    n, d = floor["n"], floor["d"]
    F = subsample(P, 1_000_000)
    for band in (0.03, 0.02, 0.015):
        G = F[np.abs(F @ n + d) < band * unit]
        c = G.mean(0)
        m = np.linalg.svd(G - c, full_matrices=False)[2][2]
        n = m if m @ n > 0 else -m
        d = -n @ c
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 0, 1.0]); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    yaw, share = wall_yaw(N, flat, n, a, b)
    ex = np.cos(yaw) * a + np.sin(yaw) * b
    look = np.asarray(rec["R"])[:, 2]                          # where the cameras look
    axes = [s * v for v in (ex, np.cross(n, ex)) for s in (1, -1)]
    away = max(axes, key=lambda v: np.sum(np.maximum(look @ v, 0) ** 2))
    R = np.stack([np.cross(n, -away), n, -away])               # rows x, y, z; right-handed: x = y cross z
    tilt = np.degrees(np.arccos(np.clip(n @ up0, -1, 1)))
    o = np.median(C, 0); o = o - (n @ o + d) * n               # floor point under the middle of the cameras
    return dict(R=R, origin=o, floor_n=n, floor_d=float(d), tilt_from_phones_deg=float(tilt), wall_share=share,
                floor_rms=float(np.sqrt(np.mean((G @ n + d) ** 2))), floor_points=int(len(G)),
                level_planes=[dict(height_below_camera=round(p["height"], 3), points=p["count"], share_under=round(p["under"], 3))
                              for p in planes])


def to_metric(frame, scale):
    """(R, t) of x_metric = scale * R @ x_recon + t."""
    return frame["R"], -scale * frame["R"] @ frame["origin"]
