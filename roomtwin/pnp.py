"""Per-image metric camera pose from the reference-object corners alone (no reconstruction).

Lid frame (right-handed, metres): origin = centre of the lid top face, +x = lid width toward the
RIGHT side (hinge-left -> hinge-right), +y = toward the HINGE (back), +z = UP (out of the lid).
Pose convention matches recon_format: x_cam = R @ x_lid + t (OpenCV camera), centre C = -R^T t.

Same frame and corner order as references.lid_corners_3d.

CLI: python -m roomtwin.pnp  -> outputs/room1/report_pnp.json (+ prints a summary)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .references import KNOWN_OBJECTS
from .images import load_photos

OBJECT = "macbook_pro_14_2021"


def lid_object_points(name=OBJECT):
    """(4,3) corners TL(hinge-left), TR(hinge-right), BR(front-right), BL(front-left) in the lid frame."""
    o = KNOWN_OBJECTS[name]
    w, d = o["width_m"] / 2, o["depth_m"] / 2
    return np.array([[-w, d, 0.0], [w, d, 0.0], [w, -d, 0.0], [-w, -d, 0.0]])


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def project(K, R, t, X):
    x = (R @ X.T).T + t
    uv = (K @ x.T).T
    return uv[:, :2] / uv[:, 2:3], x[:, 2]


def solve_pnp(corners_px, K, obj=None, refine=True):
    """Planar PnP: IPPE (general planar; IPPE_SQUARE assumes a *square* target, the lid is 1.413:1)
    + LM refinement. Returns dict(R,t,C,reproj_px(4,),rms_px, alt=second IPPE solution rms)."""
    obj = lid_object_points() if obj is None else obj
    img = np.asarray(corners_px, np.float64).reshape(-1, 1, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj.reshape(-1, 1, 3), img, K, None, flags=cv2.SOLVEPNP_IPPE)
    sols = []
    for rv, tv in zip(rvecs, tvecs):
        if refine:
            rv, tv = cv2.solvePnPRefineLM(obj.reshape(-1, 1, 3), img, K, None, rv.copy(), tv.copy())
        R, _ = cv2.Rodrigues(rv)
        t = tv.ravel()
        uv, z = project(K, R, t, obj)
        e = np.linalg.norm(uv - img.reshape(-1, 2), axis=1)
        sols.append((float(np.sqrt(np.mean(e ** 2))), R, t, e, z))
    sols.sort(key=lambda s: s[0])
    rms, R, t, e, z = sols[0]
    C = -R.T @ t
    return dict(R=R, t=t, C=C, reproj_px=e, rms_px=rms, depth_m=z,
                alt_rms_px=(sols[1][0] if len(sols) > 1 else None),
                alt_C=(-sols[1][1].T @ sols[1][2] if len(sols) > 1 else None))


def solve_pnp_free_focal(corners_px, K0, obj=None):
    """Pose + single focal length (fx=fy, principal point fixed) from the 4 corners (8 eq, 7 unknowns)."""
    obj = lid_object_points() if obj is None else obj
    img = np.asarray(corners_px, float)
    p0 = solve_pnp(img, K0, obj)
    rv0, _ = cv2.Rodrigues(p0["R"])
    x0 = np.r_[rv0.ravel(), p0["t"], np.log(K0[0, 0])]

    def res(x):
        K = K0.copy()
        K[0, 0] = K[1, 1] = np.exp(x[6])
        R, _ = cv2.Rodrigues(x[:3])
        uv, _ = project(K, R, x[3:6], obj)
        return (uv - img).ravel()

    r = least_squares(res, x0, method="lm")
    K = K0.copy()
    K[0, 0] = K[1, 1] = np.exp(r.x[6])
    R, _ = cv2.Rodrigues(r.x[:3])
    t = r.x[3:6]
    e = np.linalg.norm(res(r.x).reshape(-1, 2), axis=1)
    # 1-sigma focal uncertainty (per 1 px corner noise) from the Jacobian
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)
        f_sigma_rel_per_px = float(np.sqrt(cov[6, 6]))
    except np.linalg.LinAlgError:
        f_sigma_rel_per_px = float("nan")
    return dict(R=R, t=t, C=-R.T @ t, f=float(K[0, 0]), f_ratio=float(K[0, 0] / K0[0, 0]),
                f_sigma_rel_per_px=f_sigma_rel_per_px, reproj_px=e, rms_px=float(np.sqrt(np.mean(e ** 2))))


def monte_carlo(corners_px, K, n=500, sigma=1.0, seed=0, obj=None):
    rng = np.random.default_rng(seed)
    base = solve_pnp(corners_px, K, obj)
    dC, dR, dist = [], [], []
    for _ in range(n):
        c = np.asarray(corners_px) + rng.normal(0, sigma, (4, 2))
        p = solve_pnp(c, K, obj)
        dC.append(p["C"] - base["C"])
        dR.append(rot_angle_deg(p["R"], base["R"]))
        dist.append(np.linalg.norm(p["C"]) - np.linalg.norm(base["C"]))
    dC = np.array(dC)
    return dict(sigma_px=sigma, n=n, C_std_cm=(dC.std(0) * 100).round(3).tolist(),
                C_err_rms_cm=float(np.sqrt((dC ** 2).sum(1).mean()) * 100),
                rot_err_rms_deg=float(np.sqrt(np.mean(np.square(dR)))),
                range_std_pct=float(np.std(dist) / np.linalg.norm(base["C"]) * 100))


def run_all(scene="data/room1", ann_path=None, mc_n=500):
    from .annotate import load_all_views
    scene = Path(scene)
    # every annotated image of every placement; each PnP pose is in ITS placement's lid frame
    entries = load_all_views(ann_path or scene / "annotations" / "macbook.json")
    ann = {n: np.array(v["corners"], float) for n, v in entries.items()}
    img_dir = scene / "images"
    photos = {p.name: p for p in load_photos(img_dir)} if img_dir.exists() else {}
    out = {"frame": "lid frame (of the view's own placement): origin lid top-face centre, +x width (left->right), +y toward hinge, +z up; metres",
           "convention": "x_cam = R x_lid + t; C = -R^T t", "views": {}}
    for name, c in ann.items():
        if name in photos:
            K = photos[name].K
        elif "K" in entries[name]:  # synthetic / no images: intrinsics stored with the annotation
            K = np.array(entries[name]["K"], float)
        else:
            continue
        p = solve_pnp(c, K)
        ff = solve_pnp_free_focal(c, K)
        sens_f = {}
        for fr in (0.97, 1.03):
            Kf = K.copy()
            Kf[0, 0] *= fr
            Kf[1, 1] *= fr
            pf = solve_pnp(c, Kf)
            sens_f[f"{fr:.2f}"] = dict(dC_cm=float(np.linalg.norm(pf["C"] - p["C"]) * 100),
                                       drange_pct=float((np.linalg.norm(pf["C"]) / np.linalg.norm(p["C"]) - 1) * 100),
                                       drot_deg=rot_angle_deg(pf["R"], p["R"]), rms_px=pf["rms_px"])
        alt = entries[name].get("alt_corners_outer_edge", entries[name].get("alt_corners_max_gradient"))
        alt_d = None
        if alt is not None:
            pa = solve_pnp(np.array(alt), K)
            alt_d = dict(dC_cm=float(np.linalg.norm(pa["C"] - p["C"]) * 100), drot_deg=rot_angle_deg(pa["R"], p["R"]))
        mc = monte_carlo(c, K, n=mc_n)
        out["views"][name] = dict(
            placement=entries[name]["placement"], K=K.tolist(), R=p["R"].tolist(), t=p["t"].tolist(), C=p["C"].tolist(),
            distance_to_lid_m=float(np.linalg.norm(p["C"])), height_above_lid_m=float(p["C"][2]),
            reproj_px=p["reproj_px"].round(3).tolist(), rms_px=p["rms_px"], alt_ippe_rms_px=p["alt_rms_px"],
            corner_depth_m=p["depth_m"].round(4).tolist(),
            free_focal=dict(f_px=ff["f"], f_ratio_vs_exif=ff["f_ratio"], f_sigma_rel_per_px=ff["f_sigma_rel_per_px"],
                            rms_px=ff["rms_px"], C=ff["C"].tolist(),
                            dC_cm=float(np.linalg.norm(ff["C"] - p["C"]) * 100), drot_deg=rot_angle_deg(ff["R"], p["R"])),
            focal_pm3pct=sens_f, corner_def_alt=alt_d, monte_carlo_1px=mc)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="data/room1")
    ap.add_argument("--out", default="outputs/room1/report_pnp.json")
    ap.add_argument("--mc", type=int, default=500)
    a = ap.parse_args(argv)
    out = run_all(a.scene, mc_n=a.mc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{'view':9s} {'rms px':>7s} {'alt':>7s} {'dist m':>7s} {'h m':>6s} {'f/exif':>7s} {'±f%/px':>7s} {'MC C cm':>8s} {'MC deg':>7s} {'f±3% dC cm':>10s} {'alt-edge cm':>10s}")
    for n, v in out["views"].items():
        print(f"{n:9s} {v['rms_px']:7.3f} {v['alt_ippe_rms_px'] or 0:7.1f} {v['distance_to_lid_m']:7.3f} {v['height_above_lid_m']:6.3f} "
              f"{v['free_focal']['f_ratio_vs_exif']:7.4f} {100*v['free_focal']['f_sigma_rel_per_px']:7.2f} "
              f"{v['monte_carlo_1px']['C_err_rms_cm']:8.2f} {v['monte_carlo_1px']['rot_err_rms_deg']:7.3f} "
              f"{max(s['dC_cm'] for s in v['focal_pm3pct'].values()):10.2f} {(v['corner_def_alt'] or {}).get('dC_cm', 0):10.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
