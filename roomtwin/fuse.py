"""Clean + fuse a reconstruction's per-view depth maps into a coloured mesh and a clean point cloud.

python -m roomtwin.fuse <method_dir> [--out <method_dir>/fused/] [--variant default] [--set key=value ...]
  -> fused/mesh.ply, fused/mesh.glb, fused/points.ply, fused/stats.json     (metric, Y-up, floor y=0)

Input: <method_dir>/recon.npz (cameras + depth_/conf_ maps, roomtwin.recon_format) and metric_transform.json.

Pipeline (each step switchable for A/B, see VARIANTS / docs/fusion.md):
 1. per-view depth source at a common working resolution (default 768x1024):
      mv     : the method's own multi-view depth (MASt3R: 16-px block artefacts, holes on white walls)
      mono   : monocular depth (MoGe-2, EXIF field of view) aligned per view to the *trusted* multi-view depth
               (confident + multi-view consistent pixels) with a robust low-order log-scale field
               (roomtwin.fuse_mono) -> smooth complete walls, sharp object edges, metric from the cameras
      hybrid : mono, but trusted multi-view depth wins where the two disagree
 2. per-pixel cleaning: depth-discontinuity (flying pixel) removal, grazing-angle removal
 3. multi-view geometric consistency: a pixel's 3D point is reprojected into every other view;
      agree   = |z - D_j| / D_j < tau           (supports the point)
      violate = z < D_j (1 - tau)               (the other view looks *through* the point -> floater / moved object)
    keep if agree >= n_agree and agree >= violate, or (allow_single) seen by no other view at all
 4. TSDF fusion (tiled Open3D UniformTSDFVolume) -> marching cubes, or screened Poisson on the filtered cloud
 5. mesh cleanup: drop small connected components
 6. colour: per-vertex blend of the views that see the vertex (visibility by ray casting the fused mesh),
    weighted by (cos * focal / depth)^p so the most frontal / highest-resolution view dominates (sharp, few seams),
    sampled from 2048-px photos, after per-view per-channel exposure gains solved on shared vertices
 7. points.ply: surviving depth pixels, one per 5 mm voxel (best-scoring view), within 3 cm of the mesh
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
try:
    import open3d as o3d
except ImportError:      # only fusion / meshing needs it; prepare_depths() works without
    o3d = None

from .fuse_common import (load_views, scene_of, unproject, project, depth_normals, depth_edges, rel_jump, bilinear,
                          write_ply_points)
from .fuse_mono import load_mono, mono_at, align, local_correct

DEFAULT = dict(
    work_long=1024,
    depth="mono",            # mv | mono | hybrid
    mono_model="moge2",
    mono_key="depth_exif",
    align_model="poly2",
    local_corr=True,         # edge-aware (bilateral-grid) spread of the residual to trusted multi-view depth
    local_sigma_px="48,12",     # spatial sigma(s) in px at 1024 px long side; "48,12" = coarse-to-fine
    local_sigma_logd=0.03,
    local_target="conf",
    floor_prior=0.03,         # >0: near-floor up-facing pixels (|y| < this, m) are pulled to the y=0 floor plane  # trusted (confident + multi-view consistent) | conf (confident only)
    edge_dilate=0,           # A/B: dilating depth-edge masks by 1 px shrank objects (lid 29.3 vs 30.6 cm) for no gain
    conf_min=1.5,            # MASt3R conf threshold for trusted multi-view pixels
    edge_thr=0.03,
    min_cos=0.12,            # grazing-angle cut (cos between surface normal and view ray)
    max_depth=8.0,
    tau=0.03,                # relative depth agreement tolerance
    n_agree=1,
    latest_session_wins=True,  # moved objects between capture sessions: keep the latest state
    allow_single=True,
    consistency=True,
    fusion="tsdf",           # tsdf | poisson | none
    voxel=0.015,
    trunc_vox=4.0,
    tile_res=160,
    holdout="",              # comma-separated view names left out of fusion (novel-view evaluation)
    poisson_depth=9,         # depth 10 on 2M points ran >12 min then aborted inside PoissonRecon (o3d 0.20)
    poisson_trim=0.02,
    min_component_tris=2000,
    color="bestview",        # bestview | tsdf
    color_power=4.0,
    colour_edge_px=3,        # colour/texture never sampled within this many px of a depth edge of that view
    color_long=2048,
    expo_norm=True,
    texture=True,            # mesh.glb = photo-textured (view selection); mesh.ply keeps vertex colours
    tex_long=3072,
    points_voxel=0.005,
    points_max_dist=0.03,
)

VARIANTS = {
    "raw_mv_tsdf": dict(depth="mv", consistency=False, min_cos=0.0, color="tsdf", expo_norm=False),
    "mv_tsdf": dict(depth="mv", allow_single=False),
    "mono_scale": dict(align_model="scale", local_corr=False),
    "mono_affine": dict(align_model="affine", local_corr=False),
    "mono_poly2": dict(local_corr=False),
    "mono_poly2_local": dict(),
    "mono_poly2_local_nodil": dict(edge_dilate=0),
    "mono_poly2_local_tau15": dict(tau=0.015),
    "mono_poly2g": dict(align_model="poly2g", local_corr=False),
    "mono_poly2_nocons": dict(consistency=False),
    "mono_poly2_strict": dict(allow_single=False),
    "hybrid_poly2": dict(depth="hybrid"),
    "mono_poly2_v1cm": dict(voxel=0.01),
    "mono_poly2_v2cm": dict(voxel=0.02),
    "mono_poly2_poisson": dict(fusion="poisson"),
    "mono_poly2_tsdfcolor": dict(color="tsdf", expo_norm=False),
    "depthpro_poly2": dict(mono_model="depthpro"),
    "default": dict(),
    "default_dil1": dict(edge_dilate=1),
    "default_nofloor": dict(floor_prior=0.0),
    "default_strict": dict(allow_single=False),
    "default_tau2": dict(tau=0.02),
    "default_trusted12": dict(local_target="trusted", local_sigma_px="12"),
    "default_nolocal": dict(local_corr=False),
    "default_nosession": dict(latest_session_wins=False),
    "default_tsdfcolor": dict(color="tsdf", expo_norm=False),
    "default_poisson": dict(fusion="poisson"),
    "default_trunc25": dict(trunc_vox=2.5),
    "default_ho82": dict(holdout="IMG_7282"),
    "default_ho84": dict(holdout="IMG_7284"),
    "raw_mv_tsdf_ho82": dict(depth="mv", consistency=False, min_cos=0.0, color="tsdf", expo_norm=False, holdout="IMG_7282"),
    "raw_mv_tsdf_ho84": dict(depth="mv", consistency=False, min_cos=0.0, color="tsdf", expo_norm=False, holdout="IMG_7284"),
}


def log(*a):
    print("[fuse]", *a, flush=True)


# ----------------------------------------------------------------------------- consistency
def consistency_counts(views, D, M, tau, step=1):
    """agree / violate counts per pixel of every view (see module doc).  The tolerance in view j is
    tau + (local relative depth step of D_j, capped at 5 %), so grazing surfaces are not penalised for the
    nearest-pixel lookup."""
    out = []
    slack = [np.minimum(rel_jump(np.where(m, d, 0) + (~m) * 1e3), 0.05) for d, m in zip(D, M)]
    for i, vi in enumerate(views):
        agree = np.zeros(D[i].shape, np.int16)
        viol = np.zeros(D[i].shape, np.int16)
        seen = np.zeros(D[i].shape, np.int16)
        agree_l = np.zeros(D[i].shape, np.int16)   # from views of a LATER capture session
        viol_l = np.zeros(D[i].shape, np.int16)
        idx = np.flatnonzero(M[i].ravel())
        X = unproject(D[i], vi.K, vi.R, vi.t).reshape(-1, 3)[idx]
        for j, vj in enumerate(views):
            if j == i:
                continue
            u, v, z = project(X, vj.K, vj.R, vj.t)
            ui, vi_ = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
            ok = (z > 0.05) & (ui >= 0) & (ui < vj.w) & (vi_ >= 0) & (vi_ < vj.h)
            k = np.flatnonzero(ok)
            dj = D[j][vi_[k], ui[k]]
            mj = M[j][vi_[k], ui[k]]
            rel = (z[k] - dj) / np.maximum(dj, 1e-6)
            tol = tau + slack[j][vi_[k], ui[k]]
            a = mj & (np.abs(rel) < tol)
            b = mj & (rel < -tol)
            s = mj
            agree.ravel()[idx[k[a]]] += 1
            viol.ravel()[idx[k[b]]] += 1
            seen.ravel()[idx[k[s]]] += 1
            if vj.session > vi.session:
                agree_l.ravel()[idx[k[a]]] += 1
                viol_l.ravel()[idx[k[b]]] += 1
        out.append((agree, viol, seen, agree_l, viol_l))
    return out


# ----------------------------------------------------------------------------- depth preparation
def prepare_depths(views, cfg, scene):
    info = dict(per_view={})
    mv_ok = [v.mv_depth is not None for v in views]
    Dmv, Mmv = [], []
    for v in views:
        if v.mv_depth is None:
            Dmv.append(np.zeros((v.h, v.w), np.float32)); Mmv.append(np.zeros((v.h, v.w), bool)); continue
        d = v.mv_depth
        m = (v.mv_conf > cfg["conf_min"]) & (d > 0.05) & (d < cfg["max_depth"]) & ~depth_edges(d, cfg["edge_thr"], 1)
        Dmv.append(d); Mmv.append(m)
    # trusted multi-view pixels: confident and consistent with >=1 other view
    cc = consistency_counts(views, Dmv, Mmv, cfg["tau"])
    Mtrust = [m & (a >= 1) & (a >= vi) & ((vl == 0) | (al > 0)) for m, (a, vi, s, al, vl) in zip(Mmv, cc)]
    for v, m, mt in zip(views, Mmv, Mtrust):
        info["per_view"][v.name] = dict(mv_conf_frac=float(m.mean()), mv_trusted_frac=float(mt.mean()))
    if cfg["depth"] == "mv":
        return Dmv, Mmv, info
    mono = load_mono(scene, cfg["mono_model"], cfg["mono_key"], cfg.get("mono_path"))
    if mono is None:
        raise SystemExit(f"monocular depth outputs/{scene}/monodepth_{cfg['mono_model']} missing")
    D, M = [], []
    for k, v in enumerate(views):
        if v.name not in mono:
            log(f"  {v.name}: no mono depth -> multi-view depth only")
            D.append(Dmv[k]); M.append(Mmv[k]); continue
        Dm, Mm = mono_at(v, mono, cfg["edge_thr"], cfg["edge_dilate"])
        Da, ai = align(v, Dm, Mm, Dmv[k], Mtrust[k], cfg["align_model"])
        info["per_view"][v.name]["align"] = ai
        if Da is None:
            D.append(Dmv[k]); M.append(Mmv[k]); continue
        if cfg["local_corr"]:
            li = []
            Dt = Dmv[k].copy()
            Mt = (Mtrust[k] if cfg["local_target"] == "trusted" else Mmv[k]).copy()
            if cfg["floor_prior"] > 0:
                # floor prior: pixels that are already near-floor (|y| < floor_prior) and face up get the
                # ray / floor-plane (y=0, from the metric frame's floor fit) depth as their correction target
                X = unproject(Da, v.K, v.R, v.t)
                n, _ = depth_normals(cv2.medianBlur(Da, 5), v.K)
                up = (n @ v.R)[..., 1]                      # world-frame normal . +y
                Fl = Mm & (np.abs(X[..., 1]) < cfg["floor_prior"]) & (np.abs(up) > 0.95)
                rd = (X - v.C) / np.maximum(Da[..., None], 1e-6)     # world ray per unit z
                with np.errstate(divide="ignore", invalid="ignore"):
                    zf = -v.C[1] / rd[..., 1]
                Fl &= np.isfinite(zf) & (zf > 0)
                Dt[Fl] = zf[Fl]; Mt |= Fl
                info["per_view"][v.name]["floor_prior_frac"] = float(Fl.mean())
            for sp in str(cfg["local_sigma_px"]).split(","):   # coarse-to-fine, e.g. "48,12"
                Da, l1 = local_correct(Da, Mm, Dt, Mt, float(sp) * max(v.w, v.h) / 1024, cfg["local_sigma_logd"])
                li.append(l1)
            info["per_view"][v.name]["local_corr"] = li
        if cfg["depth"] == "hybrid":
            dis = Mtrust[k] & (np.abs(Dmv[k] - Da) / Da > cfg["tau"])
            Da = np.where(dis, Dmv[k], Da)
            info["per_view"][v.name]["hybrid_mv_frac"] = float(dis.mean())
        D.append(Da.astype(np.float32)); M.append(Mm & (Da > 0.05) & (Da < cfg["max_depth"]))
        log(f"  {v.name}: align {cfg['align_model']} val MAD {ai['val_mad_pct']:.2f}% p90 {ai['val_p90_pct']:.2f}% "
            f"(target {ai['target_frac'] * 100:.0f}% px, raw ratio {ai['raw_median_ratio']:.3f})")
    return D, M, info


def clean_depths(views, D, M, cfg, info):
    out = []
    for v, d, m in zip(views, D, M):
        m = m & ~depth_edges(np.where(m, d, 0) + (~m) * 1e3, cfg["edge_thr"], cfg["edge_dilate"])
        if cfg["min_cos"] > 0:
            _, cos = depth_normals(cv2.medianBlur(d, 5), v.K)
            m &= cos > cfg["min_cos"]
        out.append(m)
    if cfg["consistency"]:
        cc = consistency_counts(views, D, out, cfg["tau"])
        new = []
        for v, m, (a, vi, s, al, vl) in zip(views, out, cc):
            # keep unless more views see through the point than support it; points no other view can judge
            # (out of view / occluded everywhere) are kept with allow_single
            keep = m & (vi <= a) & ((a >= cfg["n_agree"]) | (cfg["allow_single"] & (a == 0) & (vi == 0)))
            if cfg["latest_session_wins"]:
                # moved objects: a later session looking through this point (and none agreeing) removes it
                moved = m & (vl >= 1) & (al == 0)
                keep &= ~moved
                info["per_view"].setdefault(v.name, {})["moved_drop_frac"] = float(moved.mean())
            pv = info["per_view"].setdefault(v.name, {})
            pv.update(valid_frac=float(m.mean()), kept_frac=float(keep.mean()),
                      agree_frac=float((m & (a >= 1)).mean()), single_frac=float((m & (a == 0) & (vi == 0)).mean()),
                      violate_drop_frac=float((m & (vi > a)).mean()))
            new.append(keep)
        out = new
    return out


# ----------------------------------------------------------------------------- fusion
def tsdf_fuse(views, D, M, cfg, P=None):
    """TSDF fusion over tiles of Open3D UniformTSDFVolume (the hash-map ScalableTSDFVolume / VoxelBlockGrid return
    empty meshes in this Open3D 0.20 arm64 build).  Tiles share their boundary voxel plane, so marching cubes is
    seamless after merging duplicated vertices; tiles without input points are skipped."""
    vox, N = cfg["voxel"], int(cfg["tile_res"])
    step = (N - 1) * vox
    lo = np.percentile(P, 0.05, 0) - 3 * vox
    hi = np.percentile(P, 99.95, 0) + 3 * vox
    nt = np.ceil((hi - lo) / step).astype(int)
    occ = set(map(tuple, np.floor((P[::7] - lo) / step).astype(int).tolist()))
    intr, ims = [], []
    for v, d, m in zip(views, D, M):
        dd = np.where(m, d, 0).astype(np.float32)
        ims.append(o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(v.rgb)), o3d.geometry.Image(dd), depth_scale=1.0,
            depth_trunc=cfg["max_depth"], convert_rgb_to_intensity=False))
        E = np.eye(4); E[:3, :3] = v.R; E[:3, 3] = v.t
        intr.append((o3d.camera.PinholeCameraIntrinsic(v.w, v.h, v.K[0, 0], v.K[1, 1], v.K[0, 2], v.K[1, 2]), E))
    mesh = o3d.geometry.TriangleMesh()
    for ix in range(nt[0]):
        for iy in range(nt[1]):
            for iz in range(nt[2]):
                if not any((ix + a, iy + b, iz + c) in occ for a in (-1, 0) for b in (-1, 0) for c in (-1, 0)):
                    continue
                org = lo + np.array([ix, iy, iz]) * step
                vol = o3d.pipelines.integration.UniformTSDFVolume(
                    length=N * vox, resolution=N, sdf_trunc=vox * cfg["trunc_vox"],
                    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, origin=org)
                for im, (K, E) in zip(ims, intr):
                    vol.integrate(im, K, E)
                mesh += vol.extract_triangle_mesh()
                del vol
    mesh.merge_close_vertices(vox * 1e-3)
    return mesh


def gather_points(views, D, M, with_normals=True):
    P, C, N, S, V = [], [], [], [], []
    for k, (v, d, m) in enumerate(zip(views, D, M)):
        X = unproject(d, v.K, v.R, v.t)
        n, cos = depth_normals(cv2.medianBlur(d, 5), v.K)
        nw = n @ v.R  # cam -> world (R^T n)
        P.append(X[m]); C.append(v.rgb[m]); N.append(nw[m])
        sc = cos * v.K[0, 0] / np.maximum(d, 1e-3)
        near = depth_edges(np.where(m, d, 0) + (~m) * 1e3, 0.03, 3)
        sc = np.where(near, 0.05 * sc, sc)   # near-edge pixels lose voxel ties (colour bleeding at silhouettes)
        S.append(sc[m]); V.append(np.full(m.sum(), k, np.int16))
    return np.concatenate(P), np.concatenate(C), np.concatenate(N), np.concatenate(S), np.concatenate(V)


def poisson_fuse(P, C, N, cfg):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.colors = o3d.utility.Vector3dVector(C / 255.0)
    pc.normals = o3d.utility.Vector3dVector(N)
    pc = pc.voxel_down_sample(cfg["voxel"])
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=cfg["poisson_depth"])
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, cfg["poisson_trim"]))
    # Poisson closes the volume: drop surface far from any input point
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(np.asarray(pc.points)).query(np.asarray(mesh.vertices), k=1, workers=4)
    mesh.remove_vertices_by_mask(dist > 2.5 * cfg["voxel"])
    return mesh


def clean_mesh(mesh, cfg):
    mesh.remove_duplicated_vertices(); mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    cl, n, _ = mesh.cluster_connected_triangles()
    cl, n = np.asarray(cl), np.asarray(n)
    drop = n[cl] < cfg["min_component_tris"]
    st = dict(components=int(len(n)), components_kept=int((n >= cfg["min_component_tris"]).sum()),
              tris_dropped_small=int(drop.sum()))
    mesh.remove_triangles_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, st


# ----------------------------------------------------------------------------- colour
def raycast_depth(scene, v, w=None, h=None):
    w = w or v.w; h = h or v.h
    K = v.K.copy()
    if w != v.w:
        K = K.copy(); K[0] *= w / v.w; K[1] *= h / v.h
        K[0, 2] = (v.K[0, 2] + 0.5) * w / v.w - 0.5; K[1, 2] = (v.K[1, 2] + 0.5) * h / v.h - 0.5
    E = np.eye(4); E[:3, :3] = v.R; E[:3, 3] = v.t
    rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(E), w, h)
    ans = scene.cast_rays(rays)
    t = ans["t_hit"].numpy()
    r = rays.numpy()
    with np.errstate(invalid="ignore"):
        X = r[..., :3] + t[..., None] * r[..., 3:]
        z = (X @ v.R.T + v.t)[..., 2]
    z[~np.isfinite(z)] = 0
    return z, ans, K


def vertex_colors_bestview(mesh, views, cfg, info, D=None, M=None):
    Vt = np.asarray(mesh.vertices); Nv = np.asarray(mesh.vertex_normals)
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
    nV, nW = len(Vt), len(views)
    S = np.zeros((nV, nW), np.float32)
    S_strict = np.zeros((nV, nW), np.uint8)
    Cs = np.zeros((nV, nW, 3), np.float32)
    for k, v in enumerate(views):
        zr, _, _ = raycast_depth(scene, v)
        u, vv, z = project(Vt, v.K, v.R, v.t)
        ok = (z > 0.05) & (u >= 0) & (u <= v.w - 1) & (vv >= 0) & (vv <= v.h - 1)
        idx = np.flatnonzero(ok)
        ui, vi_ = np.round(u[idx]).astype(int), np.round(vv[idx]).astype(int)
        zr_s = zr[vi_, ui]
        tol = np.maximum(0.02, 0.01 * z[idx])
        vis = np.abs(z[idx] - zr_s) < tol
        if D is not None:
            # the view must itself have observed this surface (its own fused-in depth agrees): rejects occlusion
            # boundaries of the coarse mesh and objects that moved between capture sessions (ghost textures)
            if "colour_ok" not in v.extra:   # no colour from pixels near this view's own depth edges (bleeding)
                v.extra["colour_ok"] = M[k] & ~depth_edges(np.where(M[k], D[k], 0) + (~M[k]) * 1e3,
                                                           cfg["edge_thr"], cfg["colour_edge_px"])
            dk = D[k][vi_, ui]; mk = v.extra["colour_ok"][vi_, ui]
            strict = vis & mk & (np.abs(z[idx] - dk) < tol)
            S_strict[idx[strict], k] = 1
        idx = idx[vis]
        ray = Vt[idx] - v.C
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cos = np.clip(-(Nv[idx] * ray).sum(1), 0, 1)
        S[idx, k] = cos * v.K[0, 0] / z[idx]
        # colour from a higher-res copy of the photo
        img = v.extra.get("rgb_hi")
        if img is None:
            img = v.photo.load_rgb(max_side=cfg["color_long"])
            v.extra["rgb_hi"] = img
        sx = img.shape[1] / v.W_full
        uf = (u[idx] + 0.5) * (v.W_full / v.w) * sx - 0.5
        vf = (vv[idx] + 0.5) * (v.H_full / v.h) * sx - 0.5
        Cs[idx, k] = bilinear(img, uf, vf)
    if D is not None:
        has = S_strict.any(1)
        S = np.where(has[:, None], S * S_strict, S)   # vertices no view strictly sees keep the lenient set
        info["vertices_strict_visible_frac"] = float(has.mean())
    seen = S > 0
    gains = np.ones((nW, 3))
    if cfg["expo_norm"]:
        gains = solve_gains(Cs, seen, info)
        Cs = Cs * gains[None, :, :].astype(np.float32)
    Wt = np.where(seen, (S / np.maximum(S.max(1, keepdims=True), 1e-9)) ** cfg["color_power"], 0)
    wsum = Wt.sum(1)
    col = (Cs * Wt[..., None]).sum(1) / np.maximum(wsum, 1e-9)[:, None]
    unseen = wsum <= 0
    info["vertices_unseen_frac"] = float(unseen.mean())
    info["views_per_vertex_mean"] = float(seen.sum(1).mean())
    old = np.asarray(mesh.vertex_colors) * 255 if mesh.has_vertex_colors() else np.full((nV, 3), 128.0)
    col[unseen] = old[unseen]
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(col, 0, 255) / 255.0)
    return mesh, gains, S


def solve_gains(Cs, seen, info, max_pairs=400_000):
    """Per-view per-channel log gains g_k: minimise sum over vertices seen by k,l of (log c_k + g_k - log c_l - g_l)^2,
    with mean(g) = 0.  Robust: ignore near-black / saturated samples, one IRLS-Huber pass."""
    nV, nW, _ = Cs.shape
    L = np.log(np.clip(Cs, 1, 255))
    good = seen & (Cs.min(2) > 8) & (Cs.max(2) < 250)
    rows, a, b = [], [], []
    rng = np.random.default_rng(0)
    for k in range(nW):
        for l in range(k + 1, nW):
            idx = np.flatnonzero(good[:, k] & good[:, l])
            if len(idx) < 200:
                continue
            if len(idx) > max_pairs // max(nW, 1):
                idx = rng.choice(idx, max_pairs // max(nW, 1), replace=False)
            rows.append(idx); a += [k] * len(idx); b += [l] * len(idx)
    if not rows:
        return np.ones((nW, 3))
    idx = np.concatenate(rows); a = np.array(a); b = np.array(b)
    G = np.zeros((nW, 3))
    for c in range(3):
        y = L[idx, b, c] - L[idx, a, c]   # want g_a - g_b = y
        A = np.zeros((len(idx) + 1, nW))
        A[np.arange(len(idx)), a] = 1; A[np.arange(len(idx)), b] = -1
        A[-1] = 1
        yy = np.r_[y, 0]
        w = np.ones(len(yy))
        for _ in range(5):
            sw = np.sqrt(w)
            g, *_ = np.linalg.lstsq(A * sw[:, None], yy * sw, rcond=None)
            r = np.abs(A @ g - yy)
            w = np.where(r < 0.1, 1, 0.1 / np.maximum(r, 1e-9)); w[-1] = 100
        G[:, c] = g
    info["exposure_gains"] = np.exp(G).round(3).tolist()
    return np.exp(G)


# ----------------------------------------------------------------------------- clean points
def clean_points(P, C, Sc, Vi, mesh, views, gains, cfg):
    vox = np.floor(P / cfg["points_voxel"]).astype(np.int64)
    key = (vox[:, 0] * 73856093) ^ (vox[:, 1] * 19349663) ^ (vox[:, 2] * 83492791)
    order = np.lexsort((-Sc, key))
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    sel = order[first]
    P, C, Vi = P[sel], C[sel].astype(np.float32), Vi[sel]
    C = np.clip(C * gains[Vi], 0, 255)
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(tm)
    dist = scene.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    keep = dist < cfg["points_max_dist"]
    return P[keep], C[keep].astype(np.uint8), dict(points_after_voxel=int(len(P)), points_kept=int(keep.sum()))


# ----------------------------------------------------------------------------- main
def run(method_dir, out_dir=None, cfg=None, variant="default", evaluate=True, raw_baseline=True):
    t0 = time.time()
    cfg = {**DEFAULT, **VARIANTS.get(variant, {}), **(cfg or {})}
    md = Path(method_dir)
    out = Path(out_dir) if out_dir else md / "fused"
    out.mkdir(parents=True, exist_ok=True)
    scene_name = scene_of(md)
    log(f"{md} -> {out}  variant={variant}")
    views_all, T, rec = load_views(md, cfg["work_long"])
    hold = [h for h in str(cfg.get("holdout") or "").split(",") if h]
    views = [v for v in views_all if v.name not in hold]
    info = dict(method_dir=str(md), variant=variant, config=cfg, n_views=len(views), names=[v.name for v in views],
                sessions={v.name: v.session for v in views},
                holdout=hold)
    D, M, dinfo = prepare_depths(views, cfg, scene_name)
    info.update(dinfo)
    M = clean_depths(views, D, M, cfg, info)
    t1 = time.time()
    P, C, N, Sc, Vi = gather_points(views, D, M)
    info["n_filtered_pixels"] = int(len(P))
    if cfg["fusion"] == "tsdf":
        mesh = tsdf_fuse(views, D, M, cfg, P)
    elif cfg["fusion"] == "poisson":
        mesh = poisson_fuse(P, C.astype(np.float64), N, cfg)
    else:
        raise ValueError(cfg["fusion"])
    t2 = time.time()
    mesh, mst = clean_mesh(mesh, cfg)
    info["mesh_cleanup"] = mst
    gains = np.ones((len(views), 3))
    S = None
    if cfg["color"] == "bestview":
        mesh, gains, S = vertex_colors_bestview(mesh, views, cfg, info, D, M)
    t3 = time.time()
    Pc, Cc, pst = clean_points(P, C, Sc, Vi, mesh, views, gains, cfg)
    info["points"] = pst
    info["mesh"] = dict(vertices=len(mesh.vertices), triangles=len(mesh.triangles),
                        area_m2=float(mesh.get_surface_area()))
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh, write_ascii=False)
    if S is not None and cfg["texture"]:
        from .fuse_texture import textured_glb
        info["texture"] = textured_glb(mesh, views, S, gains, out / "mesh.glb", cfg["tex_long"])
    else:
        write_glb(mesh, out / "mesh.glb")
    write_ply_points(out / "points.ply", Pc, Cc)
    info["timing_s"] = dict(depth_prep=round(t1 - t0, 1), fusion=round(t2 - t1, 1), colour=round(t3 - t2, 1),
                            total=round(time.time() - t0, 1))
    log(f"mesh {info['mesh']['vertices']} v / {info['mesh']['triangles']} f, points {pst['points_kept']}, "
        f"{info['timing_s']['total']} s")
    if evaluate:
        from .fuse_eval import evaluate_dir
        raw_pts = None
        if hold:  # input baseline without the held-out view: union of the remaining views' raw depth pixels
            raw_pts = raw_union_from_depths(views, cfg)
        info["eval"] = evaluate_dir(md, out, views=views_all, T=T, raw_baseline=raw_baseline or bool(hold),
                                    raw_points=raw_pts, holdout=hold)
    (out / "stats.json").write_text(json.dumps(_clean(info), indent=1))
    return info


def raw_union_from_depths(views, cfg, min_conf=1.5):
    P, C = [], []
    for v in views:
        if v.mv_depth is None:
            continue
        d, c = v.extra["mv_depth_native"], v.extra["mv_conf_native"]
        h, w = d.shape
        K = v.K_full.copy(); K[0] *= w / v.W_full; K[1] *= h / v.H_full
        K[0, 2] = v.K_full[0, 2] * w / v.W_full - 0.5; K[1, 2] = v.K_full[1, 2] * h / v.H_full - 0.5
        m = c > min_conf
        P.append(unproject(d, K, v.R, v.t)[m])
        C.append(cv2.resize(v.rgb, (w, h), interpolation=cv2.INTER_AREA)[m])
    return np.concatenate(P), np.concatenate(C)


def write_glb(mesh, path):
    import trimesh
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8) if mesh.has_vertex_colors() else None
    tm = trimesh.Trimesh(V, F, vertex_colors=C, process=False)
    tm.export(str(path))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return round(float(o), 5)
    if isinstance(o, float):
        return round(o, 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _parse_val(s):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(s.lower(), s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variant", default="default", choices=sorted(VARIANTS))
    ap.add_argument("--set", nargs="*", default=[], help="override config: key=value")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args(argv)
    cfg = {k: _parse_val(v) for k, v in (s.split("=", 1) for s in a.set)}
    run(a.method_dir, a.out, cfg, a.variant, evaluate=not a.no_eval)


if __name__ == "__main__":
    main()
