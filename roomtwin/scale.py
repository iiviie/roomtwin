"""Metric scaling + gravity alignment of any recon.npz using the reference-object (MacBook lid).

1. Triangulate the 4 annotated lid corners from every view the recon has (DLT + LM refine) using the
   recon's OWN cameras.
2. Scale s = true / reconstructed size: per edge pair (width, depth) and a joint Sim3 (Umeyama) fit
   of the rigid lid model (the one used as `scale`).
3. Gravity alignment: RANSAC floor plane among points below the lid with normal within 12 deg of the
   lid normal ("up" prior); metric frame: floor y=0, +y up, origin on the floor below the lid centre,
   +x along the lid width (hinge-left -> hinge-right, projected on the floor), z = x cross y (toward the lid front).
4. Writes <method_dir>/metric.ply (scaled, aligned points) and metric_transform.json
   (x_metric = scale * R @ x_recon + t), also for natively metric methods (so scales can be compared).

CLI: python -m roomtwin.scale outputs/room1/<method> [--ann data/room1/annotations/macbook.json]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from .recon_format import load_recon, camera_centers
from .references import KNOWN_OBJECTS
from .geometry import projection_matrix, triangulate_refine, fit_plane_lsq, find_floor, subsample
from .align import umeyama, apply_sim3, transform_cameras
from .pnp import lid_object_points

OBJECT = "macbook_pro_14_2021"
TRUE_W = KNOWN_OBJECTS[OBJECT]["width_m"]
TRUE_D = KNOWN_OBJECTS[OBJECT]["depth_m"]


def stem(n):
    return Path(str(n)).stem


def load_ann(path):
    d = json.loads(Path(path).read_text())
    return {k: np.array(v["corners"], float) for k, v in d["images"].items()}


def recon_views(rec):
    names = [stem(n) for n in rec["names"]]
    return {n: i for i, n in enumerate(names)}


def triangulate_lid(rec, ann, exclude=(), check_baseline=True):
    """Returns X (4,3) recon frame, per-view reprojection errors {name: (4,)}, views used."""
    idx = recon_views(rec)
    use = [n for n in ann if n in idx and n not in exclude]
    if len(use) < 2:
        raise ValueError(f"need >=2 annotated views in recon, have {use}")
    Ps = {n: projection_matrix(rec["K"][idx[n]], rec["R"][idx[n]], rec["t"][idx[n]]) for n in use}
    Cs = camera_centers(np.array([rec["R"][idx[n]] for n in use]), np.array([rec["t"][idx[n]] for n in use]))
    base = max(np.linalg.norm(a - b) for a in Cs for b in Cs)
    scene_size = 1.0
    if check_baseline:
        P = rec["points"][:: max(1, len(rec["points"]) // 20000)]
        P = P[np.all(np.isfinite(P), 1)]
        scene_size = float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1))) if len(P) else 1.0
    if check_baseline and (not np.isfinite(base) or base < 1e-3 * scene_size):
        raise ValueError(f"degenerate camera baseline ({base:.3g} vs scene size {scene_size:.3g}): cannot triangulate")
    X = np.zeros((4, 3))
    err = {n: np.zeros(4) for n in use}
    for c in range(4):
        Xc, e = triangulate_refine([Ps[n] for n in use], [ann[n][c] for n in use])
        X[c] = Xc
        for n, ee in zip(use, e):
            err[n][c] = ee
    return X, err, use


def lid_metrics(X):
    """Scale-free + size metrics of the 4 triangulated corners (TL,TR,BR,BL)."""
    w1 = np.linalg.norm(X[1] - X[0])  # hinge edge
    w2 = np.linalg.norm(X[2] - X[3])  # front edge
    d1 = np.linalg.norm(X[2] - X[1])  # right side
    d2 = np.linalg.norm(X[3] - X[0])  # left side
    diag1 = np.linalg.norm(X[2] - X[0])
    diag2 = np.linalg.norm(X[3] - X[1])
    n, dd, S = fit_plane_lsq(X)
    planarity = np.abs(X @ n + dd)  # all 4 equal magnitude for 4 points
    W, D = (w1 + w2) / 2, (d1 + d2) / 2
    # corner angles
    ang = []
    for i in range(4):
        a = X[(i - 1) % 4] - X[i]
        b = X[(i + 1) % 4] - X[i]
        ang.append(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    obj = lid_object_points()
    s_sim, R_sim, t_sim = umeyama(X, obj)  # recon -> lid frame (metres)
    resid = np.linalg.norm(apply_sim3(s_sim, R_sim, t_sim, X) - obj, axis=1)
    return dict(width_hinge=w1, width_front=w2, depth_right=d1, depth_left=d2, diag1=diag1, diag2=diag2,
                aspect=W / D, aspect_err_pct=(W / D / (TRUE_W / TRUE_D) - 1) * 100,
                diag_ratio=diag1 / diag2,
                planarity_rel=float(planarity.max() / ((diag1 + diag2) / 2)), corner_angles_deg=ang,
                s_width=TRUE_W / W, s_depth=TRUE_D / D, s_sim3=s_sim,
                sim3_resid_mm=(resid * 1000).tolist(), sim3_R=R_sim, sim3_t=t_sim, normal=n)


def gravity_align(points, X_lid_scaled, cam_centres_scaled, rng=None):
    """Given scaled points + scaled lid corners (recon orientation), return R (rows = metric axes),
    origin o (scaled recon coords) and floor stats.  x_metric = R @ (x_scaled - o)."""
    n_lid, d_lid, _ = fit_plane_lsq(X_lid_scaled)
    c = X_lid_scaled.mean(0)
    if np.mean(cam_centres_scaled @ n_lid + d_lid) < 0:
        n_lid = -n_lid
    floor = find_floor(points, n_lid, c, rng=rng)
    if floor is None:
        up = n_lid
        o = c - 0.0 * up
        floor_info = dict(found=False)
        lid_h = None
    else:
        up = floor["n"]
        o = c - (up @ c + floor["d"]) * up
        lid_h = float(up @ c + floor["d"])
        floor_info = dict(found=True, **{k: v for k, v in floor.items() if k not in ("n", "d")},
                          lid_tilt_vs_floor_deg=float(np.degrees(np.arccos(np.clip(abs(n_lid @ up), -1, 1)))))
    xw = (X_lid_scaled[1] - X_lid_scaled[0]) + (X_lid_scaled[2] - X_lid_scaled[3])
    xw = xw - (xw @ up) * up
    xw /= np.linalg.norm(xw)
    z = np.cross(xw, up)
    R = np.stack([xw, up, z])
    return R, o, floor_info, lid_h


def write_ply_file(path, P, C=None):
    P = np.asarray(P, np.float32)
    n = len(P)
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
           "property float x", "property float y", "property float z"]
    if C is not None:
        hdr += ["property uchar red", "property uchar green", "property uchar blue"]
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    else:
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    hdr += ["end_header"]
    arr = np.empty(n, dt)
    arr["x"], arr["y"], arr["z"] = P[:, 0], P[:, 1], P[:, 2]
    if C is not None:
        C = np.asarray(C, np.uint8)
        arr["r"], arr["g"], arr["b"] = C[:, 0], C[:, 1], C[:, 2]
    with open(path, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode())
        f.write(arr.tobytes())


def metric_scale(rec, ann, rng=None):
    """Everything needed to bring a recon to the metric gravity frame. Returns dict incl. transform."""
    X, err, used = triangulate_lid(rec, ann)
    m = lid_metrics(X)
    s = m["s_sim3"]
    P = rec["points"].astype(np.float64)
    finite = np.all(np.isfinite(P), axis=1)
    P = P[finite]
    Cc = camera_centers(rec["R"], rec["t"])
    Psub = subsample(P, 400_000, np.random.default_rng(0))
    Rg, o, floor_info, lid_h = gravity_align(s * Psub, s * X, s * Cc, rng=rng)
    t = -Rg @ o
    return dict(X=X, reproj=err, used=used, metrics=m, scale=s, R=Rg, t=t, floor=floor_info,
                lid_height_above_floor_m=lid_h, finite_mask=finite)


def run(method_dir, ann_path="data/room1/annotations/macbook.json", write=True, write_ply=None):
    write_ply = write if write_ply is None else write_ply
    method_dir = Path(method_dir)
    rec = load_recon(method_dir)
    ann = load_ann(ann_path)
    r = metric_scale(rec, ann)
    s, R, t = r["scale"], r["R"], r["t"]
    m = r["metrics"]
    names = [stem(n) for n in rec["names"]]
    Rc, tc = transform_cameras(s, R, t, rec["R"], rec["t"])
    lidX_m = apply_sim3(s, R, t, r["X"])
    s_l, R_l, t_l = umeyama(lid_object_points(), lidX_m, with_scale=False)  # lid frame -> metric frame
    out = dict(
        method=method_dir.name, native_metric=bool(rec["metric"]),
        convention="x_metric = scale * R @ x_recon + t ; metric frame: floor y=0, +y up, origin on floor below lid centre, +x along lid width (hinge-left->hinge-right), z = x cross y (toward lid front)",
        scale=s, R=R.tolist(), t=t.tolist(),
        scale_width=m["s_width"], scale_depth=m["s_depth"], scale_sim3=m["s_sim3"],
        scale_width_vs_depth_pct=(m["s_width"] / m["s_depth"] - 1) * 100,
        lid=dict(aspect=m["aspect"], aspect_err_pct=m["aspect_err_pct"], planarity_rel=m["planarity_rel"],
                 corner_angles_deg=m["corner_angles_deg"], sim3_resid_mm=m["sim3_resid_mm"],
                 edges_metric_m=dict(width_hinge=m["width_hinge"] * s, width_front=m["width_front"] * s,
                                     depth_right=m["depth_right"] * s, depth_left=m["depth_left"] * s),
                 corners_metric=lidX_m.tolist(),
                 height_above_floor_m=r["lid_height_above_floor_m"],
                 reproj_px={k: v.round(3).tolist() for k, v in r["reproj"].items()}, views_used=r["used"]),
        floor=r["floor"],
        lid_to_metric=dict(R=R_l.tolist(), t=t_l.tolist(), note="x_metric = R @ x_lid + t (lid frame of roomtwin.pnp)"),
        cameras_metric={n: dict(R=Rc[i].tolist(), t=tc[i].tolist(), C=(-Rc[i].T @ tc[i]).tolist()) for i, n in enumerate(names)},
    )
    if write_ply:
        P = rec["points"][r["finite_mask"]].astype(np.float64)
        col = rec["colors"][r["finite_mask"]] if "colors" in rec and len(rec["colors"]) == len(rec["points"]) else None
        Pm = apply_sim3(s, R, t, P)
        write_ply_file(method_dir / "metric.ply", Pm, col)
    if write:
        (method_dir / "metric_transform.json").write_text(json.dumps(out, indent=1))
    return out, r, rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("method_dir")
    ap.add_argument("--ann", default="data/room1/annotations/macbook.json")
    a = ap.parse_args(argv)
    out, _, _ = run(a.method_dir, a.ann)
    print(json.dumps({k: out[k] for k in ("method", "native_metric", "scale", "scale_width", "scale_depth")}, indent=1))
    print("lid", json.dumps({k: out["lid"][k] for k in ("aspect_err_pct", "planarity_rel", "height_above_floor_m")}))


if __name__ == "__main__":
    main()
