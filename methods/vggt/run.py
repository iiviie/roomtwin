"""VGGT backend: feed-forward cameras + depth for all views -> recon_format.

Usage (inference must run under the GPU lock):
    python3 roomtwin/gpulock.py -- envs/vggt/bin/python methods/vggt/run.py [--stage all|infer|convert]

Stages
  infer   : run VGGT-1B, dump raw predictions + preprocessing geometry to <out>/raw_preds.npz
  convert : raw_preds.npz -> recon.npz (recon_format contract) + meta.json   (no model needed)
  all     : both (default)

Preprocessing: unlike VGGT's own loader we (a) apply EXIF orientation (roomtwin.images), and
(b) do NOT crop: each image is resized so its long side is 518 and its short side is the nearest
multiple of 14 (4284x5712 portrait -> 392x518). Since that makes x/y scale differ slightly
(0.0915 vs 0.0907) we keep sx, sy separately. If images had different shapes they would be
centre-padded (white, as VGGT does) to a common size; offsets px,py are recorded.

Pixel convention: VGGT's own unprojection uses pixel *indices* (pixel centre at integer coords)
with cx = W/2. We keep that convention at model resolution and map to full resolution with
u_full = (u_model - px + 0.5)/sx - 0.5 (pixel-centre-correct resize mapping), i.e.
  fx_full = fx'/sx,  cx_full = (cx' - px + 0.5)/sx - 0.5      (same for y)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "vggt"))

from roomtwin.images import load_photos  # noqa: E402
from roomtwin.recon_format import save_recon  # noqa: E402

PATCH = 14
TARGET = 518


# ----------------------------------------------------------------------------- preprocessing
def preprocess(photos, rotate_portrait=False):
    """rotate_portrait: portrait photos are rotated 90 deg clockwise BEFORE resizing/padding (per view), so a mixed
    portrait/landscape set becomes an all-landscape batch (rotating an image = rolling its camera by 90 deg about
    the optical axis, a perfectly valid camera). geo then refers to the rotated image; see unrotate_views."""
    sizes, rots = [], []
    for p in photos:
        rot = bool(rotate_portrait and p.height > p.width)
        rots.append(rot)
        pw, ph = (p.height, p.width) if rot else (p.width, p.height)
        if ph >= pw:
            h = TARGET
            w = int(round(pw * TARGET / ph / PATCH)) * PATCH
        else:
            w = TARGET
            h = int(round(ph * TARGET / pw / PATCH)) * PATCH
        sizes.append((w, h))
    Wp = max(s[0] for s in sizes)
    Hp = max(s[1] for s in sizes)
    imgs, geo = [], []
    for p, (w, h), rot in zip(photos, sizes, rots):
        im = p.load_rgb()
        if rot:
            im = np.ascontiguousarray(np.rot90(im, k=-1))  # clockwise
        rgb = Image.fromarray(im).resize((w, h), Image.Resampling.BICUBIC)
        a = np.asarray(rgb, np.float32) / 255.0
        canvas = np.ones((Hp, Wp, 3), np.float32)  # white pad, like VGGT "pad" mode
        px, py = (Wp - w) // 2, (Hp - h) // 2
        canvas[py:py + h, px:px + w] = a
        imgs.append(canvas.transpose(2, 0, 1))
        pw, ph = (p.height, p.width) if rot else (p.width, p.height)
        geo.append([px, py, w, h, w / pw, h / ph])  # px,py,w,h,sx,sy  (of the possibly rotated image)
    return np.stack(imgs), np.array(geo, np.float64), (Hp, Wp), np.array(rots)


# VGGT was trained on H/W in [0.33, 1] (landscape/square, width 518). Portrait input is out of
# distribution: the first run here predicted fov_w ~= fov_h, i.e. fx/fy ~= W/H = 0.75. So portrait
# canvases are rotated 90 deg clockwise for inference and every output is rotated back.
# Clockwise rotation of an (H,W) image: (u,v) -> (u',v') = (H-1-v, u), cam_rot = RZ @ cam_orig.
RZ = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rot_cw(chw):  # (C,H,W) -> (C,W,H), clockwise
    return np.ascontiguousarray(np.rot90(chw, k=-1, axes=(1, 2)))


def unrotate_views(out, rots, geo):
    """Per-view inverse of the clockwise pre-rotation (mixed orientation sets). World frame is NOT changed.
    For a rotated view: x_rot = RZ x_orig -> R = RZ^T R_rot, t = RZ^T t_rot; intrinsics/maps rotated back.
    Model-res maps of a rotated view are cropped to its content (w,h), un-rotated, and returned in a dict
    (shapes differ per view). geo is rewritten to describe the un-rotated (original orientation) image."""
    E, Kr = out["extrinsic"].astype(np.float64), out["intrinsic"].astype(np.float64)
    o = {k: [] for k in ("extrinsic", "intrinsic", "depth", "depth_conf", "world_points", "world_points_conf")}
    geo2 = geo.copy()
    for i, rot in enumerate(rots):
        px, py, w, h, sx, sy = geo[i]
        px, py, w, h = int(px), int(py), int(w), int(h)
        sl = (slice(py, py + h), slice(px, px + w))
        K = Kr[i].copy()
        K[0, 2] -= px  # intrinsics of the cropped (content-only) model-res image
        K[1, 2] -= py
        R, t = E[i, :, :3], E[i, :, 3]
        maps = {k: out[k][i][sl] for k in ("depth", "depth_conf", "world_points", "world_points_conf")}
        if rot:  # rotated image is (h,w) with h = original width; original model-res image is (w, h) -> H0 = w
            H0 = w
            R, t = RZ.T @ R, RZ.T @ t
            Ko = np.eye(3)
            Ko[0, 0], Ko[1, 1] = K[1, 1], K[0, 0]
            Ko[0, 2] = K[1, 2]
            Ko[1, 2] = (H0 - 1) - K[0, 2]
            K = Ko
            maps = {k: np.ascontiguousarray(np.rot90(v, k=1, axes=(0, 1))) for k, v in maps.items()}
            geo2[i] = [0, 0, h, w, sy, sx]
        else:
            geo2[i] = [0, 0, w, h, sx, sy]
        o["extrinsic"].append(np.concatenate([R, t[:, None]], 1).astype(np.float32))
        o["intrinsic"].append(K.astype(np.float32))
        for k, v in maps.items():
            o[k].append(v)
    res = dict(out)
    res["extrinsic"] = np.stack(o["extrinsic"])
    res["intrinsic"] = np.stack(o["intrinsic"])
    for k in ("depth", "depth_conf", "world_points", "world_points_conf"):
        res[k] = np.empty(len(o[k]), dtype=object)
        for i, v in enumerate(o[k]):
            res[k][i] = v
    return res, geo2


def unrotate_outputs(out, H):
    """Map model outputs predicted on clockwise-rotated (landscape) inputs back to the portrait
    model-res frame (height H). World frame is re-expressed so world = unrotated camera 0 frame."""
    S = out["depth"].shape[0]
    E, Kr = out["extrinsic"].astype(np.float64), out["intrinsic"].astype(np.float64)
    R = np.einsum("ij,sjk->sik", RZ.T, E[:, :, :3]) @ RZ        # Rz^T R_rot Rz  (world re-expressed)
    t = np.einsum("ij,sj->si", RZ.T, E[:, :, 3])
    K = np.zeros_like(Kr)
    K[:, 0, 0], K[:, 1, 1] = Kr[:, 1, 1], Kr[:, 0, 0]
    K[:, 0, 2] = Kr[:, 1, 2]
    K[:, 1, 2] = (H - 1) - Kr[:, 0, 2]
    K[:, 2, 2] = 1.0
    o = dict(out)
    o["extrinsic"] = np.concatenate([R, t[:, :, None]], -1).astype(np.float32)
    o["intrinsic"] = K.astype(np.float32)
    for k in ("depth", "depth_conf", "world_points_conf"):
        o[k] = np.ascontiguousarray(np.rot90(out[k], k=1, axes=(1, 2)))  # counter-clockwise = undo
    wp = np.rot90(out["world_points"], k=1, axes=(1, 2)) @ RZ  # x_new = Rz^T x_old (row-vector form)
    o["world_points"] = np.ascontiguousarray(wp.astype(np.float32))
    assert o["depth"].shape[1] == H and S == o["depth"].shape[0]
    return o


# ----------------------------------------------------------------------------- inference
def infer(image_dir: Path, out_dir: Path, device_pref: str, dtype_name: str, names=None):
    import torch
    from vggt.models.vggt import VGGT

    photos = load_photos(image_dir)
    if names:
        photos = [p for p in photos if p.name in set(names)]
    mixed = len({p.height > p.width for p in photos}) > 1
    imgs, geo, (Hp, Wp), rots = preprocess(photos, rotate_portrait=mixed)
    rotate = (not mixed) and Hp > Wp  # all-portrait set: rotate the whole batch (legacy path)
    if rotate:
        imgs = np.stack([rot_cw(x) for x in imgs])
    Hin, Win = imgs.shape[-2:]
    print(f"[vggt] {len(photos)} views, model input {Win}x{Hin} (rotated cw: {rotate})", flush=True)

    def run(device):
        t0 = time.time()
        model = VGGT.from_pretrained("facebook/VGGT-1B").eval()
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
        model = model.to(device)
        x = torch.from_numpy(imgs).to(device)
        t_load = time.time() - t0
        t1 = time.time()
        with torch.no_grad():
            if dtype != torch.float32:
                with torch.autocast(device_type=device, dtype=dtype):
                    pred = model(x)
            else:
                pred = model(x)
        if device == "mps":
            torch.mps.synchronize()
        t_inf = time.time() - t1
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (Hin, Win))
        out = dict(
            pose_enc=pred["pose_enc"][0].float().cpu().numpy(),
            extrinsic=extr[0].cpu().numpy(), intrinsic=intr[0].cpu().numpy(),
            depth=pred["depth"][0, ..., 0].float().cpu().numpy(),
            depth_conf=pred["depth_conf"][0].float().cpu().numpy(),
            world_points=pred["world_points"][0].float().cpu().numpy(),
            world_points_conf=pred["world_points_conf"][0].float().cpu().numpy(),
        )
        del model, pred, x
        if device == "mps":
            torch.mps.empty_cache()
        return out, t_load, t_inf

    device = device_pref
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    caveats = []
    try:
        out, t_load, t_inf = run(device)
    except Exception as e:  # noqa: BLE001
        if device == "cpu":
            raise
        caveats.append(f"{device} failed ({type(e).__name__}: {e}); fell back to cpu")
        print(f"[vggt] {caveats[-1]}", flush=True)
        device = "cpu"
        out, t_load, t_inf = run(device)
    print(f"[vggt] device={device} dtype={dtype_name} load={t_load:.1f}s infer={t_inf:.1f}s", flush=True)
    raw_rot = {}
    if rotate:
        raw_rot = {f"rotated_{k}": out[k] for k in ("extrinsic", "intrinsic", "pose_enc")}
        out = unrotate_outputs(out, Hp)
    if mixed:
        raw_rot = {f"rotated_{k}": out[k] for k in ("extrinsic", "intrinsic", "pose_enc")}
        out, geo = unrotate_views(out, rots, geo)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "raw_preds.npz", **out, **raw_rot, geo=geo, padded_hw=np.array([Hp, Wp]),
        names=np.array([p.name for p in photos]), per_view_rotated_cw=rots,
        run_info=np.array(json.dumps(dict(device=device, dtype=dtype_name, load_s=t_load,
                                          infer_s=t_inf, caveats=caveats, rotated_cw=bool(rotate),
                                          per_view_rotation=bool(mixed),
                                          model_input_wh=[int(Win), int(Hin)]))))


# ----------------------------------------------------------------------------- conversion
def model_to_full_K(Kp, g):
    px, py, w, h, sx, sy = g
    K = np.eye(3)
    K[0, 0] = Kp[0, 0] / sx
    K[1, 1] = Kp[1, 1] / sy
    K[0, 2] = (Kp[0, 2] - px + 0.5) / sx - 0.5
    K[1, 2] = (Kp[1, 2] - py + 0.5) / sy - 0.5
    return K


def convert(image_dir: Path, out_dir: Path, conf_pct: float, conf_min: float, total_runtime=None, names=None):
    raw = dict(np.load(out_dir / "raw_preds.npz", allow_pickle=True))
    info = json.loads(str(raw["run_info"]))
    photos = load_photos(image_dir)
    if names:
        photos = [p for p in photos if p.name in set(names)]
    names = [p.name for p in photos]
    assert names == list(raw["names"]), "image set changed since inference"
    geo = raw["geo"]
    E, Kp = raw["extrinsic"], raw["intrinsic"]
    R, t = E[:, :, :3].astype(np.float64), E[:, :, 3].astype(np.float64)

    # global confidence threshold over the (unpadded) depth-confidence maps
    crops = []
    for i, g in enumerate(geo):
        px, py, w, h = map(int, g[:4])
        crops.append((slice(py, py + h), slice(px, px + w)))
    all_conf = np.concatenate([raw["depth_conf"][i][c].ravel() for i, c in enumerate(crops)])
    thr = max(float(np.percentile(all_conf, conf_pct)), conf_min)

    pts_all, col_all, Ks, extras, per_view = [], [], [], {}, {}
    ph_err = []
    for i, (p, g) in enumerate(zip(photos, geo)):
        px, py, w, h, sx, sy = g
        px, py, w, h = int(px), int(py), int(w), int(h)
        cy_, cx_ = crops[i]
        D = raw["depth"][i][cy_, cx_].astype(np.float32)
        C = raw["depth_conf"][i][cy_, cx_].astype(np.float32)
        K_full = model_to_full_K(Kp[i], g)
        Ks.append(K_full)
        extras[f"depth_{p.name}"] = D
        extras[f"conf_{p.name}"] = C

        # unproject at model resolution with intrinsics of the cropped model-res image
        Km = Kp[i].astype(np.float64).copy()
        Km[0, 2] -= px
        Km[1, 2] -= py
        v, u = np.mgrid[0:h, 0:w].astype(np.float64)
        Xc = np.stack([(u - Km[0, 2]) / Km[0, 0] * D, (v - Km[1, 2]) / Km[1, 1] * D, D], -1)
        Xw = (Xc - t[i]) @ R[i]  # R^T (Xc - t)
        m = (C >= thr) & (D > 0)

        # point-head vs depth-unprojection consistency (sanity / caveat)
        Pw = raw["world_points"][i][cy_, cx_]
        d = np.linalg.norm(Pw - Xw, axis=-1)[m]
        ph_err.append(float(np.median(d)))

        # colours: sample full-res image at the mapped pixel centre
        img = p.load_rgb()
        uf = np.clip(np.round((u + 0.5) / sx - 0.5).astype(int), 0, p.width - 1)
        vf = np.clip(np.round((v + 0.5) / sy - 0.5).astype(int), 0, p.height - 1)
        col = img[vf, uf]
        pts_all.append(Xw[m].astype(np.float32))
        col_all.append(col[m])

        f_prior = float(p.K[0, 0])
        per_view[p.name] = dict(
            lens=p.lens, focal_35mm_exif=p.focal_35mm,
            fx_vggt_fullres=round(K_full[0, 0], 1), fy_vggt_fullres=round(K_full[1, 1], 1),
            f_exif_prior_fullres=round(f_prior, 1),
            ratio_vggt_over_exif=round(0.5 * (K_full[0, 0] + K_full[1, 1]) / f_prior, 4),
            cx_cy_fullres=[round(K_full[0, 2], 1), round(K_full[1, 2], 1)],
            n_points=int(m.sum()), depth_median=float(np.median(D)),
            pointhead_vs_depth_median_dist=ph_err[-1],
        )

    points = np.concatenate(pts_all)
    colors = np.concatenate(col_all)
    scene_scale = float(np.median(np.linalg.norm(points - np.median(points, 0), axis=1)))
    meta = dict(
        method="vggt",
        model="facebook/VGGT-1B",
        runtime_s=total_runtime,
        model_load_s=info["load_s"], inference_s=info["infer_s"],
        device=info["device"], dtype=info["dtype"],
        input_resolution_wh=info.get("model_input_wh"),
        rotated_cw_for_inference=info.get("rotated_cw", False),
        per_view_rotated_cw=({n: bool(r) for n, r in zip(names, raw["per_view_rotated_cw"])}
                             if info.get("per_view_rotation") else None),
        depth_map_resolution_wh={n: [int(g[2]), int(g[3])] for n, g in zip(names, geo)},
        preprocessing=("EXIF-oriented, resized (no crop) so long side=518, short side rounded to multiple "
                       "of 14; padded (white, centred) only if shapes differ. depth_/conf_ maps cover the "
                       "full image FOV at depth_map_resolution; pixel (u,v) centre -> full-res "
                       "((u+0.5)*W/w-0.5, (v+0.5)*H/h-0.5)."),
        points_source="depth head + predicted cameras (unprojected), NOT the point head",
        conf_filter=dict(percentile=conf_pct, min_conf=conf_min, threshold_used=thr),
        n_points=int(len(points)),
        world_frame="world = (unrotated) camera frame of first image (%s); arbitrary (non-metric) scale" % names[0],
        metric=False,
        scene_scale_median_radius=scene_scale,
        pointhead_vs_depth_median_dist_rel=float(np.median(ph_err) / scene_scale),
        per_view=per_view,
        caveats=info["caveats"] + ([
            "Portrait photos were rotated 90deg clockwise for inference (VGGT trains on H/W in [0.33,1]); "
            "outputs rotated back. A first run fed the portrait 392x518 input directly and gave fx/fy ~0.75 "
            "(~=W/H, i.e. model predicted fov_w~=fov_h) -> clearly out of distribution, discarded."]
            if info.get("rotated_cw") else []) + ([
            "Mixed portrait/landscape set: each portrait photo was rotated 90deg clockwise on its own (camera roll), "
            "so the batch is all-landscape 518x392; poses/intrinsics/maps of those views rotated back per view."]
            if info.get("per_view_rotation") else []) + [
            "VGGT predicts a centred principal point (cx=W/2, cy=H/2) and separate fov_h/fov_w; fx,fy "
            "reported independently (small anisotropy is expected from the 392/4284 vs 518/5712 resize).",
            "Scale is arbitrary (VGGT normalises scene scale); metric scaling is done elsewhere.",
            "Large textureless white wall/ceiling areas have low depth confidence and are mostly removed by the "
            "conf filter; walls in the cloud are somewhat thick/doubled where views disagree (feed-forward, no BA).",
            "IMG_7280 and IMG_7281 (0.5x) were shot from ~the same spot; VGGT puts their centres together.",
            "raw_preds.npz (same dir) holds unfiltered model-res outputs incl. point-head world_points.",
        ],
    )
    save_recon(out_dir, points=points, colors=colors, names=names, K=np.stack(Ks), R=R, t=t,
               width=[p.width for p in photos], height=[p.height for p in photos], metric=False,
               extras=extras, meta=meta)
    print(f"[vggt] saved {len(points)} points -> {out_dir}/recon.npz (conf thr {thr:.3f})")
    for n, d in per_view.items():
        print(f"  {n}: fx={d['fx_vggt_fullres']} fy={d['fy_vggt_fullres']} exif={d['f_exif_prior_fullres']} "
              f"ratio={d['ratio_vggt_over_exif']} pts={d['n_points']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(REPO / "data/room1/images"))
    ap.add_argument("--out", default=str(REPO / "outputs/room1/vggt"))
    ap.add_argument("--stage", default="all", choices=["all", "infer", "convert"])
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--conf-pct", type=float, default=40.0, help="drop lowest X%% depth-conf pixels")
    ap.add_argument("--conf-min", type=float, default=1.5, help="absolute min depth conf (expp1 => >=1)")
    ap.add_argument("--names", nargs="*", default=None, help="subset of image stems (default: all in --images)")
    a = ap.parse_args()
    t0 = time.time()
    img_dir, out_dir = Path(a.images), Path(a.out)
    if a.stage in ("all", "infer"):
        infer(img_dir, out_dir, a.device, a.dtype, a.names)
    if a.stage in ("all", "convert"):
        rt = time.time() - t0 if a.stage == "all" else None
        if rt is None and (out_dir / "meta.json").exists():
            rt = json.loads((out_dir / "meta.json").read_text()).get("runtime_s")
        convert(img_dir, out_dir, a.conf_pct, a.conf_min, rt, a.names)


if __name__ == "__main__":
    main()
