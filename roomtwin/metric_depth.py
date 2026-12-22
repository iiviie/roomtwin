"""Per-photo metric depth + normals in THE metric frame, and one clean point cloud. (Loader: roomtwin.views)

    .venv/bin/python -m roomtwin.metric_depth [--scene room1] [--check-only]

Needs   work/recon/<scene>/recon.npz   MASt3R multi-view reconstruction (methods/mast3r/run.py)
        work/mono/<scene>/depths.npz   MoGe-2 depth + normals (methods/monodepth/run.py --model moge2)
Writes  work/depth/<scene>/<IMG>.npz   depth_m, normal_cam, mask, agree, violate, K, R, t  (~1024 px, see views.DepthMap)
        work/recon/<scene>/points.npz  xyz, rgb, normal, view (index into names), session, names
        outputs/<scene>/depth/stats.json   every check below (numbers only, tracked)

How: the new reconstruction is laid onto the surviving cameras (outputs/<scene>/best/cams.json) with one similarity
transform; those old cameras stay the frame, nothing else is re-estimated. MoGe-2 gives the sharp, complete shape of
each depth map, MASt3R its metric level (roomtwin.fuse.prepare_depths: quadratic log-scale fit + edge-aware local
correction + floor prior, docs/fusion.md). Then the 2-3 px ramps that image resizing leaves at object borders are
snapped to the nearer side, so depth edges are steps, not flying pixels.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import fuse, fuse_common as fc
from .align import align_cameras
from .recon_format import camera_centers, load_recon
from .views import ROOT, load_views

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
        key = (q[:, 0] << 40 | q[:, 1] << 20 | q[:, 2]) * 2 + np.asarray(sessions)[V[order]]
        keep = order[np.unique(key, return_index=True)[1]]
        if len(keep) <= MAX_POINTS:
            break
        voxel *= 1.15
    keep.sort()
    return dict(xyz=P[keep], rgb=C[keep], normal=N[keep].astype(np.float16), view=V[keep],
                session=np.asarray(sessions, np.uint8)[V[keep]], names=np.array(names)), voxel, len(P)


def build(scene="room1"):
    views = load_views(scene)
    recon_dir, mono = ROOT / "work/recon" / scene, ROOT / "work/mono" / scene / "depths.npz"
    rec = load_recon(recon_dir)
    a, cam_stats = camera_agreement(rec, views)
    print("cameras vs surviving cams.json:", {k: v for k, v in cam_stats.items() if "median" in k})
    (recon_dir / "metric_transform.json").write_text(json.dumps(dict(
        scale=a["s"], R=a["R"].tolist(), t=a["t"].tolist(),
        convention="x_metric = scale * R @ x_recon + t; fitted to the 13 cameras of outputs/<scene>/best/cams.json"), indent=1))
    fv = fusion_views(views, rec, a["s"])
    D, M, info = fuse.prepare_depths(fv, dict(fuse.DEFAULT, mono_path=mono, edge_thr=1e9), scene)
    normals = np.load(mono)
    out = ROOT / "work/depth" / scene
    out.mkdir(parents=True, exist_ok=True)
    snapped, masks = [], []
    for f, d, m in zip(fv, D, M):
        before = flying_pixels(d, m).mean()
        d, frac = snap_edges(d, m)
        fly = flying_pixels(d, m)
        info["per_view"][f.name].update(flying_frac_before=float(before), flying_frac_after=float(fly.mean()),
                                        snapped_frac=frac)
        snapped.append(d); masks.append(m & ~fly)
    agree, violate = same_session_support(fv, snapped, masks)
    for f, d, m, ag, vi in zip(fv, snapped, masks, agree, violate):
        n = cv2.resize(normals[f"normal_{f.name}"].astype(np.float32), (f.w, f.h), interpolation=cv2.INTER_AREA)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        v = views[f.name]
        np.savez_compressed(out / f"{f.name}.npz", depth_m=d, normal_cam=n.astype(np.float16), mask=m,
                            agree=ag, violate=vi, K=v.K_at(f.w, f.h), R=v.R, t=v.t)
    pts, voxel, n_raw = merge_points(list(views), [v.depth() for v in views.values()], [f.rgb for f in fv],
                                     [v.session for v in views.values()])
    np.savez_compressed(recon_dir / "points.npz", **pts)
    stats = dict(cameras_vs_surviving=cam_stats, depth_per_view=info["per_view"],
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
        err = np.concatenate(err)
        out[n] = dict(n=int(len(err)), median_pct=float(np.median(err) * 100), p90_pct=float(np.percentile(err, 90) * 100))
    return out


def checks(scene="room1"):
    """Independent-ish checks against things the depth was not fitted to one by one: triangulated MacBook corners, the
    room planes of shell.json, and agreement between photos."""
    views = load_views(scene)
    best = ROOT / "outputs" / scene / "best"
    T = json.loads((best / "metric_transform.json").read_text())
    shell = json.loads((best / "shell/shell.json").read_text())
    out = dict(between_photos=pair_consistency(views))
    lids = {}
    for p, r in T["rulers"].items():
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
    with np.load(ROOT / "work/recon" / scene / "points.npz") as z:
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
    plane("ceiling", np.array([0, -1.0, 0]), shell["ceiling"]["height_m"])
    for w in shell["walls"]:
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
    f = ROOT / "outputs" / a.scene / "depth" / "stats.json"
    stats = json.loads(f.read_text()) if a.check_only else build(a.scene)
    stats["checks"] = checks(a.scene)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("points", "checks")}, indent=1))


if __name__ == "__main__":
    main()
