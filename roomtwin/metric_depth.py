"""Per-photo metric depth + normals in THE metric frame, and one clean point cloud. (Loader: roomtwin.views)

    .venv/bin/python -m roomtwin.metric_depth [--scene room1] [--check-only]

(Paths below are room1's; a room made by `roomtwin new` has the same files in rooms/<name>/, see views.scene_paths.)
Needs   work/recon/<scene>/recon.npz   MASt3R multi-view reconstruction (methods/mast3r/run.py)
        work/mono/<scene>/depths.npz   MoGe-2 depth + normals (methods/monodepth/run.py --model moge2)
Writes  work/depth/<scene>/<IMG>.npz   depth_m, normal_cam, mask, agree, violate, K, R, t  (~1024 px, see views.DepthMap)
        work/recon/<scene>/points.npz  xyz, rgb, normal, view (index into names), session, names
        outputs/<scene>/depth/stats.json   every check below (numbers only, tracked)

How: the new reconstruction is laid onto the surviving cameras (outputs/<scene>/best/cams.json) with one similarity
transform; those old cameras stay the frame. MoGe-2 gives each photo's depth its shape (sharp, complete, but up to
~10 % off in scale and warped by a few cm); its level comes from several photos:
 1. resizing blur at object borders is snapped to the nearer side, so depth edges are steps, not flying pixels;
 2. a quadratic log-scale field is fitted to the MASt3R pixels that other photos confirm;
 3. `surface_correction`: per surface (cut at depth edges) a smooth scale field, robustly fitted to MASt3R and to the
    floor plane y = 0. It can shift, scale and tilt a surface but not dent it: MASt3R's 16-px blocks and its wrong
    patches on white walls stay out (the older fuse_mono.local_correct copied them in, docs/rebuild.md);
 4. once more, now also fitted to the same surface as the session's other photos see it (`seen_by_others`).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import fuse, fuse_common as fc, fuse_mono
from .align import align_cameras
from .recon_format import camera_centers, load_recon
from .views import load_views, scene_paths

LONG = 1024
EDGE = 0.03            # relative depth jump between neighbours that counts as an object border
MIN_COS = 0.12         # points.npz drops surfaces seen at a more grazing angle than this
MAX_POINTS = 3_000_000


def camera_agreement(rec, views):
    """Similarity new reconstruction -> metric frame from the 13 cameras, and what is left per camera."""
    names = [str(n) for n in rec["names"]]
    R_old = np.array([views[n].R for n in names]); C_old = np.array([views[n].C for n in names])
    a = align_cameras(rec["R"], camera_centers(rec["R"], rec["t"]), R_old, C_old)
    K_rel = max(np.abs(rec["K"][i] / np.where(views[n].K == 0, np.inf, views[n].K) - (views[n].K != 0)).max()
                for i, n in enumerate(names))
    return a, dict(scale=a["s"], K_max_relative_difference=float(K_rel),
                   rotation_deg={n: round(float(e), 4) for n, e in zip(names, a["rot_err_deg"])},
                   position_mm={n: round(float(e) * 1000, 2) for n, e in zip(names, a["pos_err"])},
                   rotation_deg_median_max=[float(np.median(a["rot_err_deg"])), float(a["rot_err_deg"].max())],
                   position_mm_median_max=[float(np.median(a["pos_err"]) * 1000), float(a["pos_err"].max() * 1000)])


def fusion_views(views, rec, scale):
    """roomtwin.fuse's View objects on the metric cameras (its K uses pixel-index coordinates: centre of pixel 0 = 0)."""
    index = {str(n): i for i, n in enumerate(rec["names"])}
    out = []
    for v in views.values():
        w, h = (round(v.width * LONG / max(v.size)), round(v.height * LONG / max(v.size)))
        f = fc.View(name=v.name, K=fc.K_resize(v.K, v.width, v.height, w, h), R=v.R, t=v.t, w=w, h=h, rgb=v.rgb(LONG),
                    K_full=v.K, W_full=v.width, H_full=v.height, session=v.session)
        if v.name in index:
            f.mv_depth = fc.resize_nearest(rec[f"depth_{v.name}"].astype(np.float32) * scale, w, h)
            f.mv_conf = fc.resize_nearest(rec[f"conf_{v.name}"].astype(np.float32), w, h)
        out.append(f)
    return out


def snap_edges(D, M, radius=2, thr=EDGE):
    """Turn blurred depth ramps at object borders into steps: where the (2r+1)^2 window spans more than `thr`, a pixel
    that is close to neither side takes the value of the nearer one (in log depth)."""
    k = np.ones((2 * radius + 1,) * 2, np.uint8)
    L = np.log(np.where(M, D, 1.0)).astype(np.float32)
    lo = cv2.erode(np.where(M, L, 1e3).astype(np.float32), k)
    hi = cv2.dilate(np.where(M, L, -1e3).astype(np.float32), k)
    ramp = M & (hi - lo > thr) & (np.minimum(L - lo, hi - L) > thr / 4)
    nearer = np.where(L - lo < hi - L, lo, hi)
    return np.where(ramp, np.exp(nearer), np.where(M, D, 0)).astype(np.float32), float(ramp.mean())


def flying_pixels(D, M, thr=EDGE):
    """Pixels hanging between a nearer and a farther neighbour (left/right or up/down): on no surface."""
    L = np.log(np.where(M, D, 1.0))
    bad = np.zeros_like(M)
    for ax in (0, 1):
        a, b = np.roll(L, 1, ax) - L, np.roll(L, -1, ax) - L
        bad |= (np.minimum(np.abs(a), np.abs(b)) > thr / 2) & (a * b < 0) & (np.abs(a - b) > thr)
    bad[[0, -1]] = False; bad[:, [0, -1]] = False
    return bad & M


def surface_correction(D, M, targets, length=30.0, scale=0.02, start=0.04, cut=EDGE, ds=4, iters=6):
    """Depth D times exp(c), with c a smooth field per surface that brings D to the target depths.

    targets: [(depth (h,w), weight (h,w)), ...]. c minimises  sum weight * GemanMcClure((c - log(target / D)) / scale)
    + thin-plate bending energy, with the plate cut where D jumps by more than `cut`; `length` (px) is roughly the size
    of the smallest bump that survives. Solved on every ds-th pixel; `start` is the initial (annealed) outlier scale:
    at 0.15 a 200 px patch of confident but 13 % wrong MASt3R depth pulled a ceiling beam 40 cm into the room."""
    h, w = (D.shape[0] // ds, D.shape[1] // ds)
    assert D.shape == (h * ds, w * ds)
    n, idx = h * w, np.arange(h * w).reshape(h, w)
    L = np.log(np.where(M, D, 1.0)).astype(np.float32)
    Ls = L[ds // 2::ds, ds // 2::ds]
    same = M & (np.abs(L - np.kron(Ls, np.ones((ds, ds), np.float32))) < cut * 0.7)
    blocks = lambda a: a.reshape(h, ds, w, ds).sum((1, 3)).ravel()
    res, wgt = [], []
    for T, W in targets:
        W = np.where(same & (T > 0), W, 0).astype(np.float32)
        r = np.where(W > 0, np.log(np.maximum(T, 1e-3)) - L, 0)
        res.append(blocks(W * r) / np.maximum(blocks(W), 1e-9)); wgt.append(blocks(W) / ds ** 2)
    ex = np.exp(-(np.diff(Ls, axis=1) / cut) ** 4); ey = np.exp(-(np.diff(Ls, axis=0) / cut) ** 4)    # 1 inside, 0 across

    def penalty(cols, coef, weight):
        m, q = weight.size, np.sqrt(weight.ravel())
        A = sp.csr_matrix((np.concatenate([k * q for k in coef]),
                           (np.tile(np.arange(m), len(coef)), np.concatenate([c.ravel() for c in cols]))), shape=(m, n))
        return A.T @ A
    a = (length / ds) ** 4
    G = (penalty((idx[:, :-2], idx[:, 1:-1], idx[:, 2:]), (1, -2, 1), a * np.minimum(ex[:, :-1], ex[:, 1:]))
         + penalty((idx[:-2], idx[1:-1], idx[2:]), (1, -2, 1), a * np.minimum(ey[:-1], ey[1:]))
         + penalty((idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]), (1, -1, -1, 1),
                   2 * a * np.minimum(np.minimum(ex[:-1], ex[1:]), np.minimum(ey[:, :-1], ey[:, 1:])))
         # a little first-order stiffness: surfaces without any target borrow their neighbours' correction
         + penalty((idx[:, :-1], idx[:, 1:]), (1, -1), 1e-3 + 0.05 * ex) + penalty((idx[:-1], idx[1:]), (1, -1), 1e-3 + 0.05 * ey))
    c, s = np.zeros(n), start
    for _ in range(iters):
        q = [wk / (1 + ((r - c) / s) ** 2) ** 2 for r, wk in zip(res, wgt)]
        A = (G + sp.diags(sum(q) + 1e-7)).tocsc()
        c = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options=dict(SymmetricMode=True)).solve(
            sum(qk * r for qk, r in zip(q, res)))
        s = max(scale, 0.6 * s)
    c = c.reshape(h, w)
    # back to full resolution: average the 3x3 coarse neighbours that lie on the same surface
    yy, xx = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    acc = np.zeros(D.shape); tot = np.zeros(D.shape)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = np.clip(yy // ds + dy, 0, h - 1), np.clip(xx // ds + dx, 0, w - 1)
            near = np.exp(-((y * ds + ds / 2 - yy - 0.5) ** 2 + (x * ds + ds / 2 - xx - 0.5) ** 2) / (0.72 * ds ** 2))
            k = near * (np.exp(-((Ls[y, x] - L) / (cut / 3)) ** 2) + 1e-9)
            acc += k * c[y, x]; tot += k
    return np.where(M, D * np.exp(acc / tot), 0).astype(np.float32)


def floor_target(f, D, normal_world, band=0.06):
    """Depth of the floor plane y = 0 for the pixels that are already near it and face up."""
    up = normal_world[..., 1] > 0.97
    X = fc.unproject(D, f.K, f.R, f.t)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = f.C[1] / (f.C[1] - X[..., 1]) * D
    return np.where(up & (np.abs(X[..., 1]) < band) & np.isfinite(z), z, 0).astype(np.float32)


def seen_by_others(i, fv, D, normals_world, tol=0.10):
    """What the same surface's depth in photo i would be according to the session's other photos, and a 0-1 weight."""
    f = fv[i]
    Di, Ni = D[i].ravel(), normals_world[i].reshape(-1, 3)
    num, den = np.zeros(Di.size), np.zeros(Di.size)
    for j, g in enumerate(fv):
        if j == i or g.session != f.session:
            continue
        X = fc.unproject(D[j], g.K, g.R, g.t).reshape(-1, 3)
        Nj = normals_world[j].reshape(-1, 3)
        ray = X - g.C
        cos = -(Nj * ray).sum(1) / np.maximum(np.linalg.norm(ray, axis=1), 1e-9)
        u, v, z = fc.project(X, f.K, f.R, f.t)
        ok = (z > 0.05) & (u > -0.5) & (v > -0.5) & (u < f.w - 0.5) & (v < f.h - 0.5) & (D[j].ravel() > 0) & (cos > 0.15)
        k = np.round(v[ok]).astype(int) * f.w + np.round(u[ok]).astype(int)
        r = np.log(z[ok] / np.maximum(Di[k], 1e-3))
        good = (np.abs(r) < tol) & ((Nj[ok] * Ni[k]).sum(1) > 0.8) & (Di[k] > 0)         # same surface, not an occluder
        num += np.bincount(k[good], cos[ok][good] * r[good], minlength=Di.size)
        den += np.bincount(k[good], cos[ok][good], minlength=Di.size)
    T = np.where(den > 0, Di * np.exp(num / np.maximum(den, 1e-9)), 0)
    return T.reshape(f.h, f.w).astype(np.float32), np.minimum(den, 1).reshape(f.h, f.w).astype(np.float32)


def metric_depths(fv, mono_path, scene):
    """MoGe-2 depth of every photo brought to metric level. Returns depths, validity, camera-frame normals, info."""
    mono = fuse_mono.load_mono(scene, path=mono_path)
    raw_normals = np.load(mono_path)
    ok_mv = [(f.mv_conf > 1.5) & (f.mv_depth > 0.05) & (f.mv_depth < 8) & ~fc.depth_edges(f.mv_depth, EDGE, 1) for f in fv]
    counts = fuse.consistency_counts(fv, [f.mv_depth for f in fv], ok_mv, 0.03)
    trusted = [m & (ag >= 1) & (ag >= vi) & ((vl == 0) | (al > 0)) for m, (ag, vi, _, al, vl) in zip(ok_mv, counts)]
    ok_mv = [m & (ag == 0) & (vi == 0) for m, (ag, vi, *_) in zip(ok_mv, counts)]       # no other photo can judge these
    D, M, N, info = [], [], [], {}
    for f, mt in zip(fv, trusted):
        d, m = fuse_mono.mono_at(f, mono, edge_thr=np.inf)
        d, snapped = snap_edges(np.where(m, d, 0), m)
        d, ai = fuse_mono.align(f, d, m, f.mv_depth, mt, "poly2")
        n = cv2.resize(raw_normals[f"normal_{f.name}"].astype(np.float32), (f.w, f.h), interpolation=cv2.INTER_AREA)
        N.append(n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6))
        D.append(d); M.append(m)
        info[f.name] = dict(trusted_mast3r_frac=float(mt.mean()), snapped_frac=snapped,
                            quadratic_fit={k: ai[k] for k in ("val_mad_pct", "val_p90_pct", "raw_median_ratio")})
    Nw = [n @ f.R for n, f in zip(N, fv)]
    start = D
    for rnd in range(2):
        new = []
        for i, f in enumerate(fv):
            floor = floor_target(f, D[i], Nw[i])
            targets = [(f.mv_depth, np.where(trusted[i], 1.0, np.where(ok_mv[i], 0.2, 0.0))), (floor, 2.0 * (floor > 0))]
            if rnd:
                targets.append(seen_by_others(i, fv, D, Nw))
            # a photo whose quadratic fit is poor (IMG_7293: MAD 4 %, others ~1 %) needs bigger corrections let through
            spread = 3 * info[f.name]["quadratic_fit"]["val_mad_pct"] / 100
            new.append(surface_correction(D[i], M[i], targets, start=max(0.04, spread)))
        D = new
    for f, d0, d, m in zip(fv, start, D, M):
        info[f.name]["surface_correction_pct_median_p95"] = [float(x) for x in np.percentile(
            np.abs(np.log(d[m] / d0[m])) * 100, [50, 95])]
    return D, M, N, info


def same_session_support(fv, D, M):
    """agree / violate counts against the other photos of the same session (objects moved in between)."""
    agree, violate = [None] * len(fv), [None] * len(fv)
    for s in {f.session for f in fv}:
        idx = [i for i, f in enumerate(fv) if f.session == s]
        cc = fuse.consistency_counts([fv[i] for i in idx], [D[i] for i in idx], [M[i] for i in idx], tau=0.03)
        for i, (a, vi, *_) in zip(idx, cc):
            agree[i], violate[i] = a.astype(np.uint8), vi.astype(np.uint8)
    return agree, violate


def merge_points(names, maps, rgbs, sessions, voxel=0.005):
    """One point per voxel and session: the photo that sees it largest and most frontally wins."""
    P, C, N, S, V = [], [], [], [], []
    for i, (n, d) in enumerate(zip(names, maps)):
        ray = d.points - (-d.R.T @ d.t)
        cos = -(d.normal_world * ray).sum(-1) / np.maximum(np.linalg.norm(ray, axis=-1), 1e-9)
        m = d.mask & (cos > MIN_COS) & (d.violate <= d.agree)
        P.append(d.points[m].astype(np.float32)); C.append(rgbs[i][m]); N.append(d.normal_world[m].astype(np.float32))
        S.append((cos * d.K[0, 0] / np.maximum(d.depth_m, 1e-3))[m].astype(np.float32))
        V.append(np.full(m.sum(), i, np.uint8))
    P, C, N, S, V = map(np.concatenate, (P, C, N, S, V))
    order = np.argsort(-S, kind="stable")
    while True:
        q = np.floor(P[order] / voxel).astype(np.int64) + 4096                   # +-20 m at 5 mm
        key = (q[:, 0] << 40 | q[:, 1] << 20 | q[:, 2]) * (max(sessions) + 1) + np.asarray(sessions)[V[order]]
        keep = order[np.unique(key, return_index=True)[1]]
        if len(keep) <= MAX_POINTS:
            break
        voxel *= 1.15
    keep.sort()
    return dict(xyz=P[keep], rgb=C[keep], normal=N[keep].astype(np.float16), view=V[keep],
                session=np.asarray(sessions, np.uint8)[V[keep]], names=np.array(names)), voxel, len(P)


def build(scene="room1"):
    views, paths = load_views(scene), scene_paths(scene)
    recon_dir, mono = paths["recon"], paths["mono"] / "depths.npz"
    rec = load_recon(recon_dir)
    a, cam_stats = camera_agreement(rec, views)
    print("cameras vs surviving cams.json:", {k: v for k, v in cam_stats.items() if "median" in k})
    (recon_dir / "metric_transform.json").write_text(json.dumps(dict(
        scale=a["s"], R=a["R"].tolist(), t=a["t"].tolist(),
        convention="x_metric = scale * R @ x_recon + t; fitted to the cameras of cams.json"), indent=1))
    fv = fusion_views(views, rec, a["s"])
    D, M, N, info = metric_depths(fv, mono, scene)
    out = paths["depth"]
    out.mkdir(parents=True, exist_ok=True)
    flying = [flying_pixels(d, m) for d, m in zip(D, M)]
    M = [m & ~fl for m, fl in zip(M, flying)]
    agree, violate = same_session_support(fv, D, M)
    for f, d, m, n, ag, vi, fl in zip(fv, D, M, N, agree, violate, flying):
        info[f.name]["flying_frac"] = float(fl.mean())
        v = views[f.name]
        np.savez_compressed(out / f"{f.name}.npz", depth_m=d, normal_cam=n.astype(np.float16), mask=m,
                            agree=ag, violate=vi, K=v.K_at(f.w, f.h), R=v.R, t=v.t)
    pts, voxel, n_raw = merge_points(list(views), [v.depth() for v in views.values()], [f.rgb for f in fv],
                                     [v.session for v in views.values()])
    np.savez_compressed(recon_dir / "points.npz", **pts)
    stats = dict(cameras_vs_surviving=cam_stats, depth_per_view=info,
                 points=dict(n=len(pts["xyz"]), n_before_voxel=n_raw, voxel_m=voxel))
    return stats


def pair_consistency(views):
    """|z - z_other| / z of every pixel re-projected into each other photo of its session, where both see the surface
    (differences > 10 % are occlusions, not errors, and are left out)."""
    out = {}
    for n, v in views.items():
        d = v.depth()
        X = d.points[d.mask][::7]
        err = []
        for o in views.values():
            if o is v or o.session != v.session:
                continue
            px, z = o.project(X)
            ok = o.in_frame(px, z)
            D = o.depth()
            w, h = D.size
            x, y = (px[ok] * [w / o.width, h / o.height]).astype(int).T
            r = (np.abs(z[ok] - D.depth_m[y, x]) / z[ok])[D.mask[y, x]]
            err.append(r[r < 0.10])
        err = np.concatenate(err or [[]])
        if not len(err):                                     # the only photo of its session: one more taken an hour later
            out[n] = dict(n=0)
            continue
        out[n] = dict(n=int(len(err)), median_pct=float(np.median(err) * 100), p90_pct=float(np.percentile(err, 90) * 100))
    return out


def checks(scene="room1"):
    """Independent-ish checks against things the depth was not fitted to one by one: triangulated MacBook corners, the
    room planes of shell.json, and agreement between photos."""
    views, paths = load_views(scene), scene_paths(scene)
    T = json.loads(paths["transform"].read_text())
    shell = json.loads(paths["shell"].read_text()) if paths["shell"].exists() else {}
    out = dict(between_photos=pair_consistency(views))
    lids = {}
    for p, r in T.get("rulers", {}).items():        # only room1 has a hand-annotated MacBook
        c = np.array(r["corners_metric"])
        g = np.linspace(0.1, 0.9, 9)
        X = np.array([c[0] + a * (c[1] - c[0]) + b * (c[3] - c[0]) for a in g for b in g])
        per = {}
        for n in r["reproj_px"]:
            Y, N, ok = views[n].lift(views[n].project(X)[0])
            if ok.sum() > 20:
                per[n] = [round(float(np.median(Y[ok, 1] - X[ok, 1]) * 100), 2),
                          round(float(np.degrees(np.arccos(np.clip(np.median(N[ok, 1]), -1, 1)))), 1)]
        lids[p] = dict(triangulated_height_cm=float(c[:, 1].mean() * 100), offset_cm_and_normal_tilt_deg_per_photo=per,
                       median_offset_cm=float(np.median([o for o, _ in per.values()])))
    out["macbook_lid"] = lids
    with np.load(paths["recon"] / "points.npz") as z:
        P, N = z["xyz"].astype(float), z["normal"].astype(float)
    planes = {}
    def plane(name, n, d, inside=None):
        r = P @ n + d
        m = (np.abs(r) < 0.10) & (N @ n > 0.9)
        if inside is not None:
            m &= inside(P)
        if m.sum() > 500:
            q = r[m]
            mode = np.median(q[np.abs(q - np.median(q)) < 0.03])
            planes[name] = dict(n=int(m.sum()), offset_cm=round(float(mode * 100), 2),
                                mad_cm=round(float(np.median(np.abs(q - mode)) * 100), 2),
                                normal_tilt_deg_median=round(float(np.degrees(np.median(np.arccos(np.clip(N[m] @ n, -1, 1))))), 2))
    plane("floor", np.array([0, 1.0, 0]), 0.0)
    if shell:
        plane("ceiling", np.array([0, -1.0, 0]), shell["ceiling"]["height_m"])
    for w in shell.get("walls", []):
        A, B = np.array(w["A3"]), np.array(w["B3"])
        u = (B - A) / np.linalg.norm(B - A)
        plane(f"wall{w['index']}", np.array(w["n3"]), w["d3"],
              lambda Q, A=A, u=u, L=np.linalg.norm(B - A): ((Q - A) @ u > 0) & ((Q - A) @ u < L) & (Q[:, 1] > 0.15))
    out["room_planes_shell_json"] = planes
    # MoGe normals vs. normals of the depth surface itself
    ang = []
    for v in views.values():
        d = v.depth()
        n, _ = fc.depth_normals(cv2.medianBlur(d.depth_m, 5), d.K)
        c = (n * d.normal_cam).sum(-1)[d.mask & ~fc.depth_edges(d.depth_m, EDGE, 3)]
        ang.append(np.degrees(np.arccos(np.clip(c[::11], -1, 1))))
    ang = np.concatenate(ang)
    out["normal_vs_depth_surface_deg"] = dict(median=float(np.median(ang)), p90=float(np.percentile(ang, 90)))
    out["mask_frac"] = {n: round(float(v.depth().mask.mean()), 4) for n, v in views.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    f = scene_paths(a.scene)["depth_stats"]
    stats = json.loads(f.read_text()) if a.check_only else build(a.scene)
    stats["checks"] = checks(a.scene)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("points", "checks")}, indent=1))


if __name__ == "__main__":
    main()
