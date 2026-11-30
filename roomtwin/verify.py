"""The judge: self-verification of every reconstruction in outputs/<scene>/<method>/recon.npz.

python -m roomtwin.verify outputs/room1 [--scene data/room1] [--no-ply]
  -> outputs/room1/report.json, outputs/room1/report.md  (+ metric.ply / metric_transform.json per method)

Per method:
  scale-free   : triangulated lid aspect vs 1.413, planarity, corner angles, corner reprojection per view
  scale        : MacBook scale from width / depth / joint Sim3 ; leave-one-view-out stability
  cameras      : Sim3-align camera centres to the independent per-image PnP poses -> rot (deg) / pos (cm) errors,
                 plus 'anchored' errors (no fitting: recon cameras expressed in the triangulated-lid frame)
  cross-scale  : native metric scale vs MacBook scale; per-view depth-map scale at lid pixels vs PnP depth
  plausibility : floor flatness, lid height, ceiling height, wall angles/room dims, door width, plank widths
                 (reported only - never used for tuning)
  ground truth : data/<scene>/measurements.yaml (tape measure) + data/<scene>/annotations/ruler_checks.yaml
                 (checks that refer to a specific reference placement, e.g. `lid_center@desk`) predicted vs true
  rulers       : multi-placement reference object (MacBook moved between sessions): every check above that
                 involves the lid is done PER PLACEMENT with that placement's own image set; scale from each
                 placement alone, their disagreement (scale-drift test, with 1-px Monte-Carlo sigma) and the joint
                 scale used for the metric frame; ground truth predicted with each ruler alone and jointly
                 (all metric lengths scale linearly with s)
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from .recon_format import load_recon, camera_centers  # noqa: F401
from .scale import (run as scale_run, triangulate_lid, lid_metrics, load_rulers, pooled_scale, stem, TRUE_W, TRUE_D)
from .align import umeyama, align_cameras, align_cameras_rot_first, apply_sim3, rot_angle_deg, transform_cameras
from .geometry import (pixel_ray, ray_plane, lift_pixel, depth_index, find_ceiling, find_walls, wall_angles, subsample,
                       projection_matrix, triangulate_refine)
from .pnp import run_all as pnp_run_all, lid_object_points, project


def _f(x, nd=3):
    if x is None:
        return None
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    return x


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return _f(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _depth_key(rec, name):
    if f"depth_{name}" in rec:
        return f"depth_{name}"
    return next((k for k in rec if k.startswith("depth_") and stem(k[6:]) == name), None)


# ----------------------------------------------------------------------------- point specs
class MetricScene:
    """A recon brought to the metric gravity frame (floor y=0, +y up)."""

    def __init__(self, rec, s, R, t, lid_X_metric, lids=None):
        self.rec = rec
        self.s, self.R, self.t = s, R, t
        self.names = [stem(n) for n in rec["names"]]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.Rc, self.tc = transform_cameras(s, R, t, rec["R"], rec["t"])
        P = rec["points"].astype(np.float64)
        P = P[np.all(np.isfinite(P), 1)]
        self.P = apply_sim3(s, R, t, subsample(P, 600_000, np.random.default_rng(0)))
        self.lid = lid_X_metric
        self.lids = {k: np.asarray(v) for k, v in (lids or {}).items()}  # {placement: (4,3) metric corners}
        self.floor_n, self.floor_d = np.array([0.0, 1.0, 0.0]), 0.0

    def cam(self, name):
        i = self.idx[name]
        return self.rec["K"][i], self.Rc[i], self.tc[i], int(self.rec["width"][i]), int(self.rec["height"][i])

    def depth(self, name):
        k = _depth_key(self.rec, name)
        if k is None:
            return None, None
        dk = "depthK_" + k[len("depth_"):]
        return self.rec[k].astype(np.float64) * self.s, (self.rec[dk] if dk in self.rec else None)

    def point(self, spec, default_image=None, default_mode="surface"):
        """Resolve a point spec to a metric 3D point. Returns (X, info)."""
        if isinstance(spec, str):
            names = ["lid_TL", "lid_TR", "lid_BR", "lid_BL"]
            base, _, pl = spec.partition("@")  # e.g. lid_center@desk = lid of placement 'desk'
            if pl:
                if pl not in self.lids:
                    return None, dict(source="lid", error=f"placement {pl} not triangulated in this recon")
                lid = self.lids[pl]
            else:
                lid = self.lid
            if base in names:
                return lid[names.index(base)], dict(source="lid", placement=pl or "frame")
            if base == "lid_center":
                return lid.mean(0), dict(source="lid", placement=pl or "frame")
            raise ValueError(f"unknown landmark {spec}")
        if isinstance(spec, (list, tuple)):
            spec = dict(px=spec)
        px = spec["px"]
        mode = spec.get("mode", default_mode)
        if isinstance(px, dict):  # multi-view triangulation
            use = [n for n in px if n in self.idx]
            if len(use) < 2:
                return None, dict(source="triangulate", error="need >=2 views present in recon")
            Ps = [projection_matrix(*self.cam(n)[:3]) for n in use]
            X, e = triangulate_refine(Ps, [px[n] for n in use])
            return X, dict(source="triangulate", reproj_px=e.round(2).tolist())
        img = spec.get("image", default_image)
        if img not in self.idx:
            return None, dict(error=f"{img} not in recon")
        K, R, t, w, h = self.cam(img)
        if mode == "floor":
            C, d = pixel_ray(K, R, t, px)
            X = ray_plane(C, d, self.floor_n, self.floor_d)
            return X, dict(source="floor_ray")
        D, DK = self.depth(img)
        X, info = lift_pixel(K, R, t, px, w, h, points=self.P, depth=D, depthK=DK)
        return X, info

    def measure(self, m):
        if "height_of" in m:
            X, info = self.point(m["height_of"], m.get("image"), m.get("mode", "surface"))
            if X is None:
                return None, info
            return float(X @ self.floor_n + self.floor_d), info
        if "a" in m:
            A, ia = self.point(m["a"], m.get("image"), m.get("mode", "surface"))
            B, ib = self.point(m["b"], m.get("image"), m.get("mode", "surface"))
        else:
            A, ia = self.point(dict(image=m["image"], px=m["p1"], mode=m.get("mode", "surface")))
            B, ib = self.point(dict(image=m["image"], px=m["p2"], mode=m.get("mode", "surface")))
        if A is None or B is None:
            return None, dict(a=ia, b=ib)
        return float(np.linalg.norm(A - B)), dict(a=ia, b=ib)


# ----------------------------------------------------------------------------- per-method checks
def camera_agreement(rec, pnp, lid_X_recon, s_lid, views=None):
    """Compare recon cameras with independent PnP poses (lid frame, metres).
    views: restrict to these images (one placement: PnP poses of different placements live in different lid frames)."""
    names = [stem(n) for n in rec["names"]]
    common = [n for n in names if n in pnp["views"] and (views is None or n in views)]
    if len(common) < 3:
        return dict(n=len(common), note="need >=3 common views")
    idx = {n: i for i, n in enumerate(names)}
    Rs = np.array([rec["R"][idx[n]] for n in common])
    Cs = camera_centers(Rs, np.array([rec["t"][idx[n]] for n in common]))
    Rd = np.array([pnp["views"][n]["R"] for n in common])
    Cd = np.array([pnp["views"][n]["C"] for n in common])
    a = align_cameras(Rs, Cs, Rd, Cd)
    b = align_cameras_rot_first(Rs, Cs, Rd, Cd)
    # anchored: map recon -> lid frame via the triangulated lid (Sim3 to the lid model), no camera fitting
    s_a, R_a, t_a = umeyama(lid_X_recon, lid_object_points())
    Ca = apply_sim3(s_a, R_a, t_a, Cs)
    anch_pos = np.linalg.norm(Ca - Cd, axis=1)
    anch_rot = np.array([rot_angle_deg(R_ @ R_a.T, Rd_) for R_, Rd_ in zip(Rs, Rd)])
    per = {n: dict(sim3_rot_deg=a["rot_err_deg"][k], sim3_pos_cm=a["pos_err"][k] * 100,
                   anchored_rot_deg=anch_rot[k], anchored_pos_cm=anch_pos[k] * 100,
                   pnp_dist_m=float(np.linalg.norm(Cd[k]))) for k, n in enumerate(common)}
    return dict(
        n=len(common), views=common,
        sim3_scale_from_cameras=a["s"], sim3_scale_vs_lid_scale_pct=(a["s"] / s_lid - 1) * 100,
        rot_err_deg_median=float(np.median(a["rot_err_deg"])), rot_err_deg_max=float(a["rot_err_deg"].max()),
        pos_err_cm_median=float(np.median(a["pos_err"]) * 100), pos_err_cm_max=float(a["pos_err"].max() * 100),
        rotfirst_scale=b["s"], rotfirst_rot_err_deg_median=float(np.median(b["rot_err_deg"])),
        rotfirst_pos_err_cm_median=float(np.median(b["pos_err"]) * 100),
        anchored_rot_err_deg_median=float(np.median(anch_rot)), anchored_rot_err_deg_max=float(anch_rot.max()),
        anchored_pos_err_cm_median=float(np.median(anch_pos) * 100), anchored_pos_err_cm_max=float(anch_pos.max() * 100),
        per_view=per)


def depth_scale_check(rec, pnp):
    """Per view: PnP metric z of interior lid points / method depth-map z at the same pixels."""
    names = [stem(n) for n in rec["names"]]
    obj = lid_object_points()
    w, d = obj[1, 0], obj[0, 1]
    # dense grid over the inner 80 % of the lid (median is robust to holes / patch artefacts)
    inner = np.array([[fx * w, fy * d, 0.0] for fx in np.linspace(-0.8, 0.8, 17) for fy in np.linspace(-0.8, 0.8, 13)])
    out = {}
    for i, n in enumerate(names):
        key = _depth_key(rec, n)
        if key is None or n not in pnp["views"]:
            continue
        D = rec[key].astype(np.float64)
        dK = rec.get("depthK_" + key[len("depth_"):])
        v = pnp["views"][n]
        K, R, t = np.array(v["K"]), np.array(v["R"]), np.array(v["t"])
        uv, z = project(K, R, t, inner)
        W, H = int(rec["width"][i]), int(rec["height"][i])
        h, wd = D.shape
        q = depth_index(uv, rec["K"][i], W, H, D.shape, dK)
        xs = np.clip(np.round(q[:, 0]).astype(int), 0, wd - 1)
        ys = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
        dz = D[ys, xs]
        ok = np.isfinite(dz) & (dz > 0)
        if ok.sum() < 3:
            continue
        ratio = z[ok] / dz[ok]
        med = float(np.median(ratio))
        out[n] = dict(pnp_over_depth=med, mad_pct=float(np.median(np.abs(ratio / med - 1)) * 148.26),
                      outlier_frac_10pct=float(np.mean(np.abs(ratio / med - 1) > 0.10)), n=int(ok.sum()))
    if not out:
        return None
    r = np.array([v["pnp_over_depth"] for v in out.values()])
    return dict(per_view=out, median=float(np.median(r)), spread_pct=float(np.std(r) / np.mean(r) * 100),
                max_outlier_frac=float(max(v["outlier_frac_10pct"] for v in out.values())))


def leave_one_out(rec, ann, s_all, aspect_all, others=None):
    """Drop one view of this ruler at a time. others: {placement: X} of the OTHER rulers -> also report the
    change of the joint (pooled) scale."""
    names = [stem(n) for n in rec["names"]]
    use = [n for n in ann if n in names]
    out = {}
    s_joint = pooled_scale({**(others or {}), "_this": triangulate_lid(rec, ann)[0]})[0] if others else None
    for n in use:
        if len(use) - 1 < 2:
            break
        try:
            X, _, _ = triangulate_lid(rec, ann, exclude=(n,))
        except Exception as e:  # noqa
            out[n] = dict(error=str(e))
            continue
        m = lid_metrics(X)
        out[n] = dict(scale=m["s_sim3"], scale_change_pct=(m["s_sim3"] / s_all - 1) * 100,
                      aspect_err_pct=m["aspect_err_pct"])
        if others:
            out[n]["joint_scale_change_pct"] = (pooled_scale({**others, "_this": X})[0] / s_joint - 1) * 100
    ch = [abs(v["scale_change_pct"]) for v in out.values() if "scale_change_pct" in v]
    return dict(per_view=out, max_abs_scale_change_pct=max(ch) if ch else None)


def plausibility(ms: MetricScene, landmarks, floor_info):
    P = ms.P
    h = P[:, 1]
    res = dict(floor=floor_info)
    res["lid_height_above_floor_m"] = float(ms.lid.mean(0)[1])
    ceil = find_ceiling(P, np.array([0, 1.0, 0]), 0.0)
    res["ceiling"] = ceil
    hmax = (ceil["height_m"] - 0.25) if ceil.get("found") else None
    walls = find_walls(P, np.array([0, 1.0, 0]), h, hmin=0.3, hmax=hmax)
    # "main walls": the 4 largest wall-like vertical planes (furniture faces are usually smaller)
    wl = [w for w in walls if w["is_wall_like"] and w["extent_h_m"] > 1.5][:4]
    res["vertical_planes"] = [dict(normal=w["n"], d=w["d"], frac=w["frac"], extent_h_m=w["extent_h_m"],
                                   extent_v_m=w["extent_v_m"], wall_like=w["is_wall_like"], main=any(w is x for x in wl))
                              for w in walls]
    ang = wall_angles(wl)
    res["wall_pair_angles"] = ang
    non_par = [a for a in ang if a["angle_deg"] > 45]
    res["main_wall_angle_deg"] = non_par[0]["angle_deg"] if non_par else None
    res["wall_manhattan_dev_deg_max"] = max([a["manhattan_dev_deg"] for a in ang], default=None)
    res["room_dims_parallel_walls_m"] = [a["parallel_sep_m"] for a in ang if a["parallel_sep_m"] and a["parallel_sep_m"] > 1.5]
    lm = {}
    for m in landmarks:
        try:
            v, info = ms.measure(m)
        except Exception as e:  # noqa
            v, info = None, dict(error=str(e))
        exp = m.get("expected_m")
        lm[m["name"]] = dict(value_m=v, expected_m=exp,
                             in_range=(None if v is None or exp is None else bool(exp[0] <= v <= exp[1])), info=info)
    res["landmarks"] = lm
    planks = [v["value_m"] for k, v in lm.items() if k.startswith("plank") and v["value_m"]]
    res["plank_width_mean_m"] = float(np.mean(planks)) if planks else None
    res["plank_width_spread_m"] = float(np.ptp(planks)) if len(planks) > 1 else None
    return res


def ground_truth(ms: MetricScene, meas):
    out = []
    for m in meas or []:
        try:
            v, info = ms.measure(m)
        except Exception as e:  # noqa
            v, info = None, dict(error=str(e))
        tm = m.get("true_m")
        out.append(dict(name=m.get("name"), pred_m=v, true_m=tm,
                        err_m=(None if v is None or tm is None else v - tm),
                        err_pct=(None if v is None or not tm else (v / tm - 1) * 100), info=info))
    return out


def verify_method(method_dir, ann_path, pnp, landmarks, meas, write_ply=True):
    t0 = time.time()
    rec = load_recon(method_dir)
    rep = dict(method=Path(method_dir).name, native_metric=bool(rec["metric"]),
               n_views=len(rec["names"]), n_points=int(len(rec["points"])))
    meta_p = Path(method_dir) / "meta.json"
    if meta_p.exists():
        try:
            rep["meta"] = json.loads(meta_p.read_text())
        except Exception:  # noqa
            pass
    try:
        out, r, rec = scale_run(method_dir, ann_path, write=True, write_ply=write_ply)
    except Exception as e:  # noqa  (e.g. single-view depth methods without a multi-view rig)
        rep["partial"] = f"no multi-view lid triangulation: {type(e).__name__}: {e}"
        ds = depth_scale_check(rec, pnp)
        rep["depth_scale_at_lid"] = ds
        if ds is not None and rec["metric"]:
            rep["scale"] = dict(native_depth_over_pnp=1.0 / ds["median"], native_metric_err_pct=(1.0 / ds["median"] - 1) * 100)
        rep["runtime_s"] = time.time() - t0
        return rep
    rulers = {p: a for p, a in load_rulers(ann_path).items() if p in r["rulers"]}
    fp = r["frame_placement"]
    ann = rulers[fp]
    m = r["metrics"]
    s = r["scale"]  # joint (== frame placement's scale when there is a single ruler)
    allerr = np.concatenate([v for rr in r["rulers"].values() for v in rr["reproj"].values()])
    rep["scale_free"] = dict(
        lid_aspect=m["aspect"], lid_aspect_true=TRUE_W / TRUE_D, lid_aspect_err_pct=m["aspect_err_pct"],
        lid_planarity_rel=m["planarity_rel"], lid_corner_angles_deg=m["corner_angles_deg"],
        lid_sim3_resid_mm=m["sim3_resid_mm"], width_hinge_vs_front_pct=(m["width_hinge"] / m["width_front"] - 1) * 100,
        corner_reproj_px={k: v for rr in r["rulers"].values() for k, v in rr["reproj"].items()},
        corner_reproj_px_median=float(np.median(allerr)), corner_reproj_px_max=float(allerr.max()),
        views_used=[v for rr in r["rulers"].values() for v in rr["used"]], frame_placement=fp)
    # native (or quasi-metric raw) units: metric flag, or a meta 'raw_scale' claim (e.g. MASt3R metric checkpoint)
    meta = rep.get("meta") or {}
    rs = json.dumps(meta.get("raw_scale", "")).lower()
    quasi = bool(rec["metric"]) or bool(meta.get("quasi_metric")) or (
        ("quasi" in rs or "metre" in rs or "meter" in rs) and "arbitrary" not in rs)
    rep["native_or_quasi_metric"] = quasi
    rep["scale"] = dict(scale=s, scale_width=m["s_width"], scale_depth=m["s_depth"],
                        width_vs_depth_pct=(m["s_width"] / m["s_depth"] - 1) * 100,
                        native_over_macbook=(1.0 / s) if quasi else None,
                        native_metric_err_pct=((1.0 / s - 1) * 100) if quasi else None)
    # scale error bars: corner noise (1 px MC) and edge-definition ambiguity (alt corners), per ruler + joint
    rng = np.random.default_rng(0)
    ss = {p: [] for p in rulers}
    ss["_joint"] = []
    for _ in range(100):
        Xs = {}
        for p, a in rulers.items():
            an = {k: v + rng.normal(0, 1.0, v.shape) for k, v in a.items()}
            Xs[p], _, _ = triangulate_lid(rec, an, check_baseline=False)
            ss[p].append(lid_metrics(Xs[p])["s_sim3"])
        ss["_joint"].append(pooled_scale(Xs)[0])
    rep["scale"]["mc_1px_std_pct"] = float(np.std(ss["_joint"]) / s * 100)
    alt_s = {}
    try:
        altr = load_rulers(ann_path, "alt_corners_outer_edge")
        if not any(altr.values()):
            altr = load_rulers(ann_path, "alt_corners_max_gradient")
        Xa = {}
        for p in rulers:
            alt = altr.get(p, {})
            if len([n for n in alt if n in rulers[p]]) >= 2:
                Xa[p], _, _ = triangulate_lid(rec, {n: alt[n] for n in alt if n in rulers[p]}, check_baseline=False)
                alt_s[p] = lid_metrics(Xa[p])["s_sim3"]
        if len(Xa) == len(rulers):
            rep["scale"]["alt_edge_definition_change_pct"] = float((pooled_scale(Xa)[0] / s - 1) * 100)
    except Exception:  # noqa
        pass
    X_by = {p: v["X"] for p, v in r["rulers"].items()}
    # ---- per-ruler (placement) checks: each with its own image set only
    rr_rep = {}
    for p, rr in r["rulers"].items():
        mp = rr["metrics"]
        sp = mp["s_sim3"]
        others = {q: X for q, X in X_by.items() if q != p}
        rr_rep[p] = dict(
            views=rr["used"], n_views=len(rr["used"]), scale=sp, scale_vs_joint_pct=(sp / s - 1) * 100,
            mc_1px_std_pct=float(np.std(ss[p]) / sp * 100),
            alt_edge_definition_change_pct=(float((alt_s[p] / sp - 1) * 100) if p in alt_s else None),
            scale_width=mp["s_width"], scale_depth=mp["s_depth"], width_vs_depth_pct=(mp["s_width"] / mp["s_depth"] - 1) * 100,
            aspect_err_pct=mp["aspect_err_pct"], planarity_rel=mp["planarity_rel"], corner_angles_deg=mp["corner_angles_deg"],
            sim3_resid_mm=mp["sim3_resid_mm"], joint_resid_mm=out["rulers"][p]["joint_resid_mm"],
            corner_reproj_px={k: v for k, v in rr["reproj"].items()},
            corner_reproj_px_median=float(np.median(np.concatenate(list(rr["reproj"].values())))),
            corner_reproj_px_max=float(np.concatenate(list(rr["reproj"].values())).max()),
            height_above_floor_m=out["rulers"][p]["height_above_floor_m"],
            leave_one_out=leave_one_out(rec, rulers[p], sp, mp["aspect_err_pct"], others=others or None),
            cameras_vs_pnp=camera_agreement(rec, pnp, rr["X"], sp, views=set(rr["used"])))
    rep["rulers"] = rr_rep
    if len(rr_rep) > 1:
        ks = list(rr_rep)
        dis = {}
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                d = (rr_rep[b]["scale"] / rr_rep[a]["scale"] - 1) * 100
                sig = math.hypot(rr_rep[a]["mc_1px_std_pct"], rr_rep[b]["mc_1px_std_pct"])
                dis[f"{b}_vs_{a}"] = dict(pct=d, sigma_1px_pct=sig, z=(d / sig if sig > 0 else None))
        rep["ruler_disagreement"] = dis
        w = {p: 1.0 / max(v["mc_1px_std_pct"], 1e-6) ** 2 for p, v in rr_rep.items()}
        rep["scale"]["inverse_variance_scale"] = float(np.exp(sum(w[p] * np.log(v["scale"]) for p, v in rr_rep.items()) / sum(w.values())))
    rep["rulers_skipped"] = r.get("rulers_skipped")
    rep["leave_one_out"] = rr_rep[fp]["leave_one_out"] if len(rr_rep) == 1 else dict(
        per_view={k: v for x in rr_rep.values() for k, v in x["leave_one_out"]["per_view"].items()},
        max_abs_scale_change_pct=max((x["leave_one_out"]["max_abs_scale_change_pct"] or 0) for x in rr_rep.values()),
        max_abs_joint_scale_change_pct=max([abs(v.get("joint_scale_change_pct", 0)) for x in rr_rep.values()
                                            for v in x["leave_one_out"]["per_view"].values()] or [0]))
    if len(rr_rep) == 1:
        rep["cameras_vs_pnp"] = rr_rep[fp]["cameras_vs_pnp"]
    else:  # pooled per-view errors over the placements (each aligned within its own placement)
        pv = {k: v for x in rr_rep.values() for k, v in (x["cameras_vs_pnp"].get("per_view") or {}).items()}
        def col(key):
            return np.array([v[key] for v in pv.values()])
        rep["cameras_vs_pnp"] = dict(
            n=len(pv), views=list(pv), per_view=pv, note="Sim3/anchored alignment done separately per placement",
            rot_err_deg_median=float(np.median(col("sim3_rot_deg"))), rot_err_deg_max=float(col("sim3_rot_deg").max()),
            pos_err_cm_median=float(np.median(col("sim3_pos_cm"))), pos_err_cm_max=float(col("sim3_pos_cm").max()),
            anchored_rot_err_deg_median=float(np.median(col("anchored_rot_deg"))), anchored_rot_err_deg_max=float(col("anchored_rot_deg").max()),
            anchored_pos_err_cm_median=float(np.median(col("anchored_pos_cm"))), anchored_pos_err_cm_max=float(col("anchored_pos_cm").max()),
            sim3_scale_vs_lid_scale_pct=float(max([x["cameras_vs_pnp"].get("sim3_scale_vs_lid_scale_pct", 0) for x in rr_rep.values()],
                                                     key=abs)),
            sim3_scale_vs_lid_scale_pct_per_placement={p: x["cameras_vs_pnp"].get("sim3_scale_vs_lid_scale_pct") for p, x in rr_rep.items()})
    ds = depth_scale_check(rec, pnp)
    if ds is not None:
        ds["vs_macbook_scale_pct"] = (ds["median"] / s - 1) * 100
        place_of = {n: p for p, a in rulers.items() for n in a}
        ds["per_placement_vs_own_ruler_pct"] = {
            p: float((np.median([v["pnp_over_depth"] for n, v in ds["per_view"].items() if place_of.get(n) == p]) / rr_rep[p]["scale"] - 1) * 100)
            for p in rr_rep if any(place_of.get(n) == p for n in ds["per_view"])}
    rep["depth_scale_at_lid"] = ds
    dk = [k for k in rec if k.startswith("depth_")]
    rep["reproj_flag_px"] = float(max(10.0, 2 * np.max(rec["width"]) / rec[dk[0]].shape[1])) if dk else 10.0
    lidX_m = np.array(out["lid"]["corners_metric"])
    ms = MetricScene(rec, s, np.array(out["R"]), np.array(out["t"]), lidX_m,
                     lids={p: v["corners_metric"] for p, v in out["rulers"].items()})
    rep["plausibility"] = plausibility(ms, landmarks, out["floor"])
    rep["ground_truth"] = ground_truth(ms, meas)
    # every metric length/height is linear in the scale (floor plane + origin are fixed in recon units), so the
    # prediction with ruler p alone = joint prediction * s_p / s
    for g in rep["ground_truth"]:
        if g["pred_m"] is None:
            continue
        g["pred_by_ruler_m"] = {p: g["pred_m"] * v["scale"] / s for p, v in rr_rep.items()}
        if g.get("true_m"):
            g["err_pct_by_ruler"] = {p: (v / g["true_m"] - 1) * 100 for p, v in g["pred_by_ruler_m"].items()}
    rep["transform"] = dict(scale=s, R=out["R"], t=out["t"])
    rep["runtime_s"] = time.time() - t0
    return rep


# ----------------------------------------------------------------------------- report
def _fmt(v, nd=2, pct=False):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    try:
        return f"{v:+.{nd}f}%" if pct else f"{v:.{nd}f}"
    except Exception:  # noqa
        return str(v)


def write_markdown(report, path):
    L = []
    L.append(f"# roomtwin verification report — {report['scene']}\n")
    L.append(f"Generated {report['generated']}. Reference: MacBook Pro 14\" lid {TRUE_W*100:.2f} x {TRUE_D*100:.2f} cm "
             f"(aspect {TRUE_W/TRUE_D:.4f}). Plausibility numbers are reported, never tuned to.\n")
    an = report.get("annotation")
    if an:
        L.append("## Lid corner annotation\n")
        L.append("Rough corners by eye, refined by straight-line fits to the 4 top-face edges (rounded corners ignored) and intersected. "
                 "'edge-def Δ' = corner shift if the strongest gradient is used instead of the first one from the lid interior "
                 "(top face vs. bright rim on near edges) – a bound on edge-definition ambiguity.\n")
        L.append("Several placements = the object was moved between capture sessions; each placement is a separate ruler, "
                 "triangulated only from its own images. 'edge-def Δ' uses the outer edge of the bright rim "
                 "(`alt_corners_outer_edge`) when available.\n")
        L.append("| view | placement | edge-fit RMS px (4 edges) | inlier frac | edge-def Δ px (4 corners) | notes |")
        L.append("|---|---|---|---|---|---|")
        groups = ({p: v["images"] for p, v in an["placements"].items()} if "placements" in an else {"default": an["images"]})
        for pl, imgs in groups.items():
            for n, v in imgs.items():
                altk = "alt_corners_outer_edge" if "alt_corners_outer_edge" in v else "alt_corners_max_gradient"
                dd = (np.linalg.norm(np.array(v["corners"]) - np.array(v[altk]), axis=1).round(1).tolist() if altk in v else "–")
                L.append(f"| {n} | {pl} | {v.get('edge_fit_rms_px')} | {v.get('edge_inlier_frac')} | {dd} | {v.get('notes', '')} |")
        L.append("")
    pn = report["pnp"]
    L.append("## Independent per-image PnP on the lid (no reconstruction)\n")
    L.append("| view | reproj RMS px | dist to lid m | cam height above lid m | free-focal f/EXIF | MC ±1px: pos cm / rot ° | f ±3%: pos cm | edge-definition alt: pos cm | placement |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for n, v in pn["views"].items():
        L.append(f"| {n} | {v['rms_px']:.2f} | {v['distance_to_lid_m']:.3f} | {v['height_above_lid_m']:.3f} | "
                 f"{v['free_focal']['f_ratio_vs_exif']:.3f} (±{100*v['free_focal']['f_sigma_rel_per_px']:.1f}%/px) | "
                 f"{v['monte_carlo_1px']['C_err_rms_cm']:.2f} / {v['monte_carlo_1px']['rot_err_rms_deg']:.2f} | "
                 f"{max(s['dC_cm'] for s in v['focal_pm3pct'].values()):.2f} | "
                 f"{(v.get('corner_def_alt') or v.get('corner_def_alt_max_gradient') or {}).get('dC_cm', float('nan')):.2f} | {v.get('placement', '')} |")
    L.append("")
    ms = report["methods"]
    if not ms:
        L.append("_No reconstructions found yet._\n")
    else:
        L.append("## Summary\n")
        cols = ["method", "native metric", "views", "MacBook scale", "s_w vs s_d", "native/MacBook", "lid aspect err",
                "scale σ 1px / edge-def", "planarity", "corner reproj med/max px", "cam rot ° med/max", "cam pos cm med/max", "anchored pos cm med",
                "cam-Sim3 vs lid scale", "LOO max Δscale", "depth-map scale vs MacBook", "lid→floor m", "ceiling m",
                "floor RMS cm", "wall Manhattan dev °", "door width m", "plank width m"]
        L.append("| " + " | ".join(cols) + " |")
        L.append("|" + "---|" * len(cols))
        for name, r in ms.items():
            if "error" in r:
                L.append(f"| {name} | ERROR: {r['error']} |")
                continue
            if "partial" in r:
                ds = r.get("depth_scale_at_lid")
                L.append(f"| {name} | {_fmt(r['native_metric'])} | {r['n_views']} | – (no rig: {r['partial'][:60]}) | – | "
                         f"{_fmt(1/ds['median'], 3) if ds else '–'} (depth@lid) |" + " – |" * (len(cols) - 6))
                continue
            sf, sc, ca, pl = r["scale_free"], r["scale"], r["cameras_vs_pnp"], r["plausibility"]
            ds = r.get("depth_scale_at_lid")
            fl = pl.get("floor") or {}
            row = [name, _fmt(r["native_metric"]) + (" (quasi)" if r.get("native_or_quasi_metric") and not r["native_metric"] else ""), str(len(sf["views_used"])), _fmt(sc["scale"], 4),
                   _fmt(sc["width_vs_depth_pct"], 2, True), _fmt(sc["native_over_macbook"], 3),
                   _fmt(sf["lid_aspect_err_pct"], 2, True),
                   f"{_fmt(sc.get('mc_1px_std_pct'),2)}% / {_fmt(sc.get('alt_edge_definition_change_pct'),2,True)}",
                   _fmt(sf["lid_planarity_rel"], 4),
                   f"{_fmt(sf['corner_reproj_px_median'],1)}/{_fmt(sf['corner_reproj_px_max'],1)}",
                   f"{_fmt(ca.get('rot_err_deg_median'),2)}/{_fmt(ca.get('rot_err_deg_max'),2)}",
                   f"{_fmt(ca.get('pos_err_cm_median'),1)}/{_fmt(ca.get('pos_err_cm_max'),1)}",
                   _fmt(ca.get("anchored_pos_err_cm_median"), 1),
                   _fmt(ca.get("sim3_scale_vs_lid_scale_pct"), 2, True),
                   _fmt(r["leave_one_out"].get("max_abs_scale_change_pct"), 2, True),
                   _fmt(ds["vs_macbook_scale_pct"], 1, True) if ds else "–",
                   _fmt(pl.get("lid_height_above_floor_m"), 3),
                   (_fmt(pl["ceiling"]["height_m"], 3) if (pl.get("ceiling") or {}).get("found") else ">" + _fmt((pl.get("ceiling") or {}).get("max_point_height_p999_m"), 2) + " (no plane)"),
                   _fmt((fl.get("rms_band_5cm_m") or 0) * 100 if fl.get("found") else None, 2),
                   _fmt(pl.get("wall_manhattan_dev_deg_max"), 1),
                   _fmt((pl["landmarks"].get("door_opening_width_floor") or {}).get("value_m"), 3),
                   _fmt(pl.get("plank_width_mean_m"), 3)]
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        L.append("Column notes: *MacBook scale* = metres per recon unit from a Sim3 fit of the rigid lid model to the "
                 "triangulated corners; *s_w vs s_d* = width-derived vs depth-derived scale; *native/MacBook* = 1/scale "
                 "for methods claiming metres (1.000 = perfect native metric); *cam rot/pos* = per-camera error after Sim3-"
                 "aligning recon camera centres to PnP centres; *anchored* = recon cameras put in the triangulated-lid frame "
                 "with no camera fitting; *depth-map scale* = PnP metric depth of lid pixels / method depth (after MacBook "
                 "scaling should be ~0%).\n")
        write_rulers_md(L, ms)
        for name, r in ms.items():
            if "error" in r:
                continue
            L.append(f"### {name}\n")
            ds = r.get("depth_scale_at_lid")
            if ds:
                L.append("- depth map vs PnP at lid pixels (PnP z / method z, per view): " + ", ".join(
                    f"{k}: {v['pnp_over_depth']:.4f} (holes/outliers {100*v['outlier_frac_10pct']:.0f}%)" for k, v in ds["per_view"].items()) +
                    (f"  -> native depth error {(1/ds['median']-1)*100:+.1f}%" if r.get("native_or_quasi_metric") else ""))
            if "partial" in r:
                L.append(f"- {r['partial']}\n")
                continue
            sf, pl = r["scale_free"], r["plausibility"]
            L.append(f"- corner reprojection px per view: " + ", ".join(f"{k}: {np.round(v,1).tolist()}" for k, v in sf["corner_reproj_px"].items()))
            L.append(f"- lid corner angles °: {np.round(sf['lid_corner_angles_deg'],2).tolist()}; Sim3 residual mm: {np.round(sf['lid_sim3_resid_mm'],1).tolist()}")
            L.append(f"- leave-one-out scale change %: " + ", ".join(f"{k}: {v.get('scale_change_pct', float('nan')):+.2f}" for k, v in r["leave_one_out"]["per_view"].items()))
            ca = r["cameras_vs_pnp"]
            if "per_view" in ca:
                L.append("- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): " + ", ".join(
                    f"{k}: {v['sim3_rot_deg']:.2f}/{v['sim3_pos_cm']:.1f} | {v['anchored_rot_deg']:.2f}/{v['anchored_pos_cm']:.1f}" for k, v in ca["per_view"].items()))
            fl = pl.get("floor") or {}
            if fl.get("found"):
                L.append(f"- floor: RMS {fl['rms_band_5cm_m']*100:.2f} cm (±5 cm band), lid tilt vs floor {fl.get('lid_tilt_vs_floor_deg', float('nan')):.2f}°")
            c = pl.get("ceiling") or {}
            if c.get("found"):
                L.append(f"- ceiling: {c['height_m']:.3f} m (p10–p90 {c['height_p10_p90'][0]:.3f}–{c['height_p10_p90'][1]:.3f}), {c['n_inliers']} inliers, {c['area_m2']:.1f} m² covered, tilt vs floor {c['angle_to_floor_deg']:.1f}°")
            else:
                L.append(f"- ceiling: NOT found ({c.get('reason')}); highest reconstructed point (p99.9) {_fmt(c.get('max_point_height_p999_m'),2)} m = lower bound")
            if pl.get("vertical_planes"):
                L.append("- vertical planes (frac, extent h×v m, wall-like): " + "; ".join(
                    f"{w['frac']:.2f}, {w['extent_h_m']:.1f}×{w['extent_v_m']:.1f}, {'MAIN' if w['main'] else ('Y' if w['wall_like'] else 'n')}" for w in pl["vertical_planes"]))
                L.append("- main-wall pair angles °: " + ", ".join(f"{a['i']}-{a['j']}: {a['angle_deg']:.1f}" + (f" (sep {a['parallel_sep_m']:.2f} m)" if a['parallel_sep_m'] else "") for a in pl["wall_pair_angles"]))
            L.append("- landmarks: " + "; ".join(f"{k} = {_fmt(v['value_m'],3)} m (expected {v['expected_m']})" for k, v in pl["landmarks"].items()))
            for pl, x in (r.get("rulers") or {}).items():
                if len(r["rulers"]) < 2:
                    break
                ca = x["cameras_vs_pnp"]
                L.append(f"- ruler **{pl}** ({x['n_views']} views): scale {x['scale']:.4f} ({x['scale_vs_joint_pct']:+.2f}% vs joint), "
                         f"aspect err {x['aspect_err_pct']:+.2f}%, corner angles {np.round(x['corner_angles_deg'],1).tolist()}, "
                         f"joint-fit resid mm {np.round(x['joint_resid_mm'],1).tolist()}, lid centre {x['height_above_floor_m']:.3f} m above floor, "
                         f"cams vs PnP rot {_fmt(ca.get('rot_err_deg_median'),2)}°/pos {_fmt(ca.get('pos_err_cm_median'),1)} cm med")
            if r["ground_truth"]:
                L.append("- **tape-measure ground truth**: " + "; ".join(
                    f"{g['name']}: pred {_fmt(g['pred_m'],3)} vs true {g['true_m']} ({_fmt(g['err_pct'],1,True)})"
                    + (" [by ruler: " + ", ".join(f"{p} {_fmt(v,1,True)}" for p, v in g["err_pct_by_ruler"].items()) + "]"
                       if len(g.get("err_pct_by_ruler") or {}) > 1 else "")
                    for g in r["ground_truth"]))
            L.append("")
    if report.get("cross_method"):
        cm = report["cross_method"]
        L.append("## Cross-method\n")
        L.append(f"- MacBook-scaled ceiling heights: {cm.get('ceiling_heights')}")
        L.append(f"- MacBook-scaled lid heights above floor: {cm.get('lid_heights')}")
        L.append(f"- camera-centre spread across methods after metric alignment (cm, per view, max pairwise): {cm.get('camera_spread_cm')}")
        L.append(f"- median distance of each method's metric cameras from the cross-method median camera (cm): {cm.get('camera_dev_from_consensus_cm_median')}")
        L.append(f"- MacBook scales (metres per recon unit): {cm.get('scales')}")
    if report.get("flags"):
        L.append("\n## Flags\n")
        for f in report["flags"]:
            L.append(f"- {f}")
    Path(path).write_text("\n".join(L) + "\n")


def write_rulers_md(L, ms):
    multi = {k: v for k, v in ms.items() if len(v.get("rulers") or {}) > 1}
    rows = {k: v for k, v in ms.items() if v.get("rulers")}
    if not rows:
        return
    L.append("## Reference placements (rulers) — scale-drift test\n")
    L.append("Each placement of the MacBook is triangulated only from the photos taken while it lay there. A recon whose "
             "scale drifts across the room gives different scales from the two placements. σ = 1-px corner-noise Monte "
             "Carlo; z = disagreement / combined σ; *joint* = one scale + one rigid pose per placement (pooled LS, "
             "used for the metric frame); *edge-def* = scale change if the outer edge of the bright rim is used.\n")
    cols = ["method", "ruler", "views", "scale (m/unit)", "σ 1px", "vs joint", "aspect err", "w vs d", "edge-def",
            "LOO max Δ", "cam rot ° med", "cam pos cm med", "cam-Sim3 vs lid", "depth-map vs own ruler", "lid centre height m"]
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "---|" * len(cols))
    for k, r in rows.items():
        ds = (r.get("depth_scale_at_lid") or {}).get("per_placement_vs_own_ruler_pct") or {}
        for p, x in r["rulers"].items():
            ca = x["cameras_vs_pnp"]
            L.append("| " + " | ".join([k, p, str(x["n_views"]), _fmt(x["scale"], 4), f"{_fmt(x['mc_1px_std_pct'],2)}%",
                                        _fmt(x["scale_vs_joint_pct"], 2, True), _fmt(x["aspect_err_pct"], 2, True),
                                        _fmt(x["width_vs_depth_pct"], 2, True), _fmt(x["alt_edge_definition_change_pct"], 2, True),
                                        _fmt(x["leave_one_out"].get("max_abs_scale_change_pct"), 2, True),
                                        _fmt(ca.get("rot_err_deg_median"), 2), _fmt(ca.get("pos_err_cm_median"), 1),
                                        _fmt(ca.get("sim3_scale_vs_lid_scale_pct"), 2, True), _fmt(ds.get(p), 1, True),
                                        _fmt(x["height_above_floor_m"], 3)]) + " |")
    L.append("")
    if multi:
        L.append("**Ruler agreement** (key scale-drift test):\n")
        for k, r in multi.items():
            for pair, d in (r.get("ruler_disagreement") or {}).items():
                L.append(f"- {k}: {pair.replace('_vs_', ' vs ')} scale {d['pct']:+.2f}% (1-px σ {d['sigma_1px_pct']:.2f}%, "
                         f"z = {_fmt(d['z'], 1)}); joint scale {r['scale']['scale']:.4f}, inverse-variance mean "
                         f"{_fmt(r['scale'].get('inverse_variance_scale'), 4)}; leave-one-view-out max joint change "
                         f"{_fmt(r['leave_one_out'].get('max_abs_joint_scale_change_pct'), 2, True)}")
        L.append("")
    gts = [(k, r) for k, r in rows.items() if r.get("ground_truth")]
    if gts:
        rulers = sorted({p for _, r in gts for p in r["rulers"]})
        L.append("**Ground truth by ruler** (error % using each placement's scale alone, then joint):\n")
        L.append("| method | measurement | true m | " + " | ".join(f"{p} only" for p in rulers) + " | joint pred m (err) |")
        L.append("|---|---|---|" + "---|" * len(rulers) + "---|")
        for k, r in gts:
            for g in r["ground_truth"]:
                e = g.get("err_pct_by_ruler") or {}
                L.append(f"| {k} | {g['name']} | {g['true_m']} | " + " | ".join(_fmt(e.get(p), 1, True) for p in rulers)
                         + f" | {_fmt(g['pred_m'], 3)} ({_fmt(g['err_pct'], 1, True)}) |")
        L.append("")


def flags_for(name, r):
    fl = []
    if "error" in r:
        return [f"{name}: failed ({r['error']})"]
    if "partial" in r:
        ds = r.get("depth_scale_at_lid")
        out = [f"{name}: {r['partial']}"]
        if ds and r["native_metric"] and abs(1 / ds["median"] - 1) > 0.05:
            out.append(f"{name}: native depth at the lid off by {(1/ds['median']-1)*100:+.1f}% vs PnP")
        return out
    sf, sc, ca = r["scale_free"], r["scale"], r["cameras_vs_pnp"]
    if abs(sf["lid_aspect_err_pct"]) > 2:
        fl.append(f"{name}: lid aspect off by {sf['lid_aspect_err_pct']:+.1f}% (>2%) -> recon distorted or intrinsics off")
    if abs(sc["width_vs_depth_pct"]) > 2:
        fl.append(f"{name}: width- vs depth-derived scale differ by {sc['width_vs_depth_pct']:+.1f}%")
    thr = r.get("reproj_flag_px", 10.0)
    if sf["corner_reproj_px_max"] > thr:
        fl.append(f"{name}: lid corner reprojection up to {sf['corner_reproj_px_max']:.1f} full-res px with the recon's cameras "
                  f"(flag threshold {thr:.0f} px = max(10, 2 working-res px))")
    if ca.get("rot_err_deg_max") is not None and ca["rot_err_deg_max"] > 3:
        fl.append(f"{name}: camera rotation disagrees with PnP by up to {ca['rot_err_deg_max']:.1f}°")
    if ca.get("pos_err_cm_max") is not None and ca["pos_err_cm_max"] > 15:
        fl.append(f"{name}: camera position disagrees with PnP by up to {ca['pos_err_cm_max']:.0f} cm")
    if ca.get("sim3_scale_vs_lid_scale_pct") is not None and abs(ca["sim3_scale_vs_lid_scale_pct"]) > 3:
        fl.append(f"{name}: camera-Sim3 scale vs lid scale differ by {ca['sim3_scale_vs_lid_scale_pct']:+.1f}%")
    ds = r.get("depth_scale_at_lid")
    if ds:
        bad = {k: v["outlier_frac_10pct"] for k, v in ds["per_view"].items() if v["outlier_frac_10pct"] > 0.05}
        if bad:
            fl.append(f"{name}: depth map on the lid has >10%-off pixels (holes / patch artefacts) in " +
                      ", ".join(f"{k} {100*v:.0f}%" for k, v in bad.items()))
        if abs(ds.get("vs_macbook_scale_pct", 0)) > 3:
            fl.append(f"{name}: depth-map scale at the lid differs from the MacBook scale by {ds['vs_macbook_scale_pct']:+.1f}%")
    loo = r["leave_one_out"].get("max_abs_scale_change_pct")
    if loo is not None and loo > 2:
        fl.append(f"{name}: leave-one-view-out scale changes up to {loo:.1f}%")
    for pair, d in (r.get("ruler_disagreement") or {}).items():
        if abs(d["pct"]) > 2 or (d.get("z") is not None and abs(d["z"]) > 3 and abs(d["pct"]) > 1):
            fl.append(f"{name}: rulers disagree ({pair.replace('_vs_', ' vs ')} {d['pct']:+.1f}%, z={d['z']:.1f}) -> scale drift across the scene")
    for p, x in (r.get("rulers") or {}).items():
        if len(r["rulers"]) > 1 and abs(x["aspect_err_pct"]) > 2:
            fl.append(f"{name}: ruler {p}: lid aspect off by {x['aspect_err_pct']:+.1f}%")
    if sc.get("native_metric_err_pct") is not None and abs(sc["native_metric_err_pct"]) > 5:
        fl.append(f"{name}: native metric scale off from MacBook scale by {sc['native_metric_err_pct']:+.1f}%")
    return fl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="outputs/room1")
    ap.add_argument("--scene", default=None, help="default: data/<basename(root)>")
    ap.add_argument("--no-ply", action="store_true")
    ap.add_argument("--mc", type=int, default=300)
    ap.add_argument("--methods", nargs="*", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    scene = Path(a.scene or f"data/{root.name}")
    ann_path = scene / "annotations" / "macbook.json"
    lm_path = scene / "annotations" / "landmarks.json"
    landmarks = json.loads(lm_path.read_text())["measurements"] if lm_path.exists() else []
    meas = []
    for mp_ in (scene / "measurements.yaml", scene / "annotations" / "ruler_checks.yaml"):
        if mp_.exists():
            meas += (yaml.safe_load(mp_.read_text()) or {}).get("measurements") or []
    pnp = pnp_run_all(scene, ann_path, mc_n=a.mc)
    report = dict(scene=str(scene), generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                  annotation=json.loads(ann_path.read_text()), pnp=pnp, methods={}, flags=[])
    # skip published aliases (e.g. outputs/<scene>/best/recon.npz -> ../<method>/recon.npz)
    dirs = sorted(p.parent for p in root.glob("*/recon.npz") if not p.is_symlink())
    if a.methods:
        dirs = [d for d in dirs if d.name in a.methods]
    for d in dirs:
        print(f"[verify] {d.name} ...", flush=True)
        try:
            r = verify_method(d, ann_path, pnp, landmarks, meas, write_ply=not a.no_ply)
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            r = dict(error=f"{type(e).__name__}: {e}")
        report["methods"][d.name] = r
        report["flags"] += flags_for(d.name, r)
    # cross-method summaries
    ok = {k: v for k, v in report["methods"].items() if "error" not in v and "partial" not in v}
    if ok:
        cm = dict(ceiling_heights={k: ((v["plausibility"].get("ceiling") or {}).get("height_m") if (v["plausibility"].get("ceiling") or {}).get("found") else None) for k, v in ok.items()},
                  lid_heights={k: v["plausibility"].get("lid_height_above_floor_m") for k, v in ok.items()},
                  scales={k: v["scale"]["scale"] for k, v in ok.items()})
        # camera centres in each method's metric frame -> spread per view
        cams = {}
        for k in ok:
            mt = json.loads((root / k / "metric_transform.json").read_text()) if (root / k / "metric_transform.json").exists() else None
            if mt:
                for n, c in mt["cameras_metric"].items():
                    cams.setdefault(n, []).append(np.array(c["C"]))
        cm["camera_spread_cm"] = {n: round(float(max(np.linalg.norm(a_ - b_) for a_ in v for b_ in v)) * 100, 1)
                                  for n, v in cams.items() if len(v) > 1}
        # per-method distance of each metric camera centre from the cross-method median (robust consensus)
        dev = {}
        for k in ok:
            mt_p = root / k / "metric_transform.json"
            if not mt_p.exists():
                continue
            mt = json.loads(mt_p.read_text())
            dd = [np.linalg.norm(np.array(c["C"]) - np.median(np.array(cams[n]), 0)) for n, c in mt["cameras_metric"].items()
                  if len(cams.get(n, [])) > 2]
            if dd:
                dev[k] = round(float(np.median(dd)) * 100, 1)
        cm["camera_dev_from_consensus_cm_median"] = dev
        report["cross_method"] = cm
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(_clean(report), indent=1))
    write_markdown(report, root / "report.md")
    print(f"wrote {root/'report.json'} and {root/'report.md'}")
    for f in report["flags"]:
        print("FLAG", f)


if __name__ == "__main__":
    main()
