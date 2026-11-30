"""MapAnything backend (metric, feed-forward multi-view).

Usage (wrap in the GPU lock):
  python3 roomtwin/gpulock.py -- envs/mapanything/bin/python methods/mapanything/run.py --mode images
  python3 roomtwin/gpulock.py -- envs/mapanything/bin/python methods/mapanything/run.py --mode K

--mode images : images only        -> outputs/<scene>/mapanything/
--mode K      : images + EXIF K    -> outputs/<scene>/mapanything_K/

Preprocessing is done HERE (not by MapAnything) so the model-pixel <-> full-pixel mapping is explicit:
  full oriented image (W,H) --LANCZOS resize--> (rw,rh) with sx=rw/W, sy=rh/H --centre crop (ox,oy)--> (Wt,Ht)
MapAnything's preprocess_inputs then sees an image already at the target size (identity resize).
Intrinsics conventions: MapAnything uses pixel-index coords (pixel i centre at i). roomtwin's prior K uses
cx=W/2 (pixel-edge / continuous coords), so recon.npz K is written in the continuous convention:
  cx_full = (cx_model + 0.5 + ox) / sx ,  fx_full = fx_model / sx  (same for y)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roomtwin.images import load_photos  # noqa: E402
from roomtwin.recon_format import save_recon  # noqa: E402


def target_size(aspect):
    from mapanything.utils.image import find_closest_aspect_ratio
    return find_closest_aspect_ratio(aspect, 518)  # (Wt, Ht)


def prep(photo, Wt, Ht):
    W, H = photo.width, photo.height
    s = max(Wt / W, Ht / H)
    rw, rh = max(Wt, round(W * s)), max(Ht, round(H * s))
    im = Image.fromarray(photo.load_rgb()).resize((rw, rh), Image.LANCZOS)
    ox, oy = (rw - Wt) // 2, (rh - Ht) // 2
    im = np.asarray(im)[oy:oy + Ht, ox:ox + Wt]
    return im, dict(sx=rw / W, sy=rh / H, ox=ox, oy=oy, rw=rw, rh=rh)


def K_full_to_model(K, m):  # continuous full -> index-convention model
    Km = np.eye(3)
    Km[0, 0] = K[0, 0] * m["sx"]; Km[1, 1] = K[1, 1] * m["sy"]
    Km[0, 2] = K[0, 2] * m["sx"] - m["ox"] - 0.5
    Km[1, 2] = K[1, 2] * m["sy"] - m["oy"] - 0.5
    return Km


def K_model_to_full(Km, m):  # index-convention model -> continuous full
    K = np.eye(3)
    K[0, 0] = Km[0, 0] / m["sx"]; K[1, 1] = Km[1, 1] / m["sy"]
    K[0, 2] = (Km[0, 2] + 0.5 + m["ox"]) / m["sx"]
    K[1, 2] = (Km[1, 2] + 0.5 + m["oy"]) / m["sy"]
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--mode", choices=["images", "K"], default="images")
    ap.add_argument("--model", default="facebook/map-anything-apache")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--max_points", type=int, default=1_500_000)
    a = ap.parse_args()

    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    out = ROOT / "outputs" / a.scene / ("mapanything" if a.mode == "images" else "mapanything_K")
    photos = load_photos(ROOT / "data" / a.scene / "images")
    names = [p.name for p in photos]
    Wt, Ht = target_size(np.mean([p.width / p.height for p in photos]))
    print(f"[mapanything] {len(photos)} views -> model res {Wt}x{Ht}, mode={a.mode}, device={a.device}")

    views, maps, imgs = [], [], []
    for p in photos:
        im, m = prep(p, Wt, Ht)
        imgs.append(im); maps.append(m)
        v = {"img": im}
        if a.mode == "K":
            v["intrinsics"] = torch.from_numpy(K_full_to_model(p.K, m).astype(np.float32))
        views.append(v)
    pviews = preprocess_inputs(views, resize_mode="fixed_size", size=(Wt, Ht))
    for v in pviews:
        assert tuple(v["img"].shape[-2:]) == (Ht, Wt), v["img"].shape

    t0 = time.time()
    model = MapAnything.from_pretrained(a.model).to(a.device).eval()
    t_load = time.time() - t0
    t0 = time.time()
    with torch.no_grad():
        preds = model.infer(pviews, memory_efficient_inference=True, minibatch_size=1,
                            use_amp=a.amp != "fp32", amp_dtype=a.amp, apply_mask=True, mask_edges=True,
                            apply_confidence_mask=False)
    t_inf = time.time() - t0
    print(f"[mapanything] load {t_load:.1f}s, infer {t_inf:.1f}s")

    pts_all, col_all, conf_all = [], [], []
    Ks, Rs, ts, extras, Kpred_model, msf = [], [], [], {}, [], []
    for i, (p, pr, m, im) in enumerate(zip(photos, preds, maps, imgs)):
        g = lambda k: pr[k][0].float().cpu().numpy()
        pts, conf, mask = g("pts3d"), g("conf"), g("mask")[..., 0].astype(bool)
        depth = g("depth_z")[..., 0]
        Km = g("intrinsics"); Kpred_model.append(Km)
        c2w = g("camera_poses")
        R = c2w[:3, :3].T; t = -R @ c2w[:3, 3]
        Ks.append(K_model_to_full(Km, m)); Rs.append(R); ts.append(t)
        msf.append(float(pr["metric_scaling_factor"].float().reshape(-1)[0]))
        valid = mask & np.isfinite(pts).all(-1)
        pts_all.append(pts[valid]); col_all.append(im[valid]); conf_all.append(conf[valid])
        extras[f"depth_{p.name}"] = np.where(mask, depth, 0).astype(np.float32)
        extras[f"conf_{p.name}"] = conf.astype(np.float32)
        extras[f"depthK_{p.name}"] = Km.astype(np.float64)  # model-res K (index convention) for the depth map
    P = np.concatenate(pts_all); C = np.concatenate(col_all); CF = np.concatenate(conf_all)
    if len(P) > a.max_points:
        keep = np.argsort(-CF)[: a.max_points]
        P, C = P[keep], C[keep]

    Ks = np.stack(Ks)
    fx_prior = np.array([p.K[0, 0] for p in photos])
    focal_cmp = {p.name: dict(fx_pred=float(Ks[i, 0, 0]), fy_pred=float(Ks[i, 1, 1]),
                              cx_pred=float(Ks[i, 0, 2]), cy_pred=float(Ks[i, 1, 2]),
                              f_exif=float(fx_prior[i]), ratio=float(Ks[i, 0, 0] / fx_prior[i]))
                 for i, p in enumerate(photos)}
    meta = dict(method="mapanything" + ("_K" if a.mode == "K" else ""), model=a.model, device=a.device, amp=a.amp,
                runtime_s=round(t_inf, 1), load_s=round(t_load, 1), n_points=int(len(P)),
                model_res=[Wt, Ht], preprocessing=maps, metric_scaling_factor=msf,
                intrinsics_input=("EXIF prior K" if a.mode == "K" else "none (predicted)"),
                focal_vs_exif=focal_cmp,
                notes=("World frame = view 0 camera frame (MapAnything convention). Points are masked "
                       "(non-ambiguous + edge mask), from all views at model res. depth_<name>/conf_<name> are at "
                       "model res (Wt x Ht) = full image resized by (sx,sy) then cropped by (ox,oy); depthK_<name> is "
                       "the model-res K (pixel-index convention). recon K is full-res, continuous convention (cx=W/2 style)."))
    save_recon(out, points=P, colors=C, names=names, K=Ks, R=np.stack(Rs), t=np.stack(ts),
               width=[p.width for p in photos], height=[p.height for p in photos], metric=True,
               extras=extras, meta=meta)
    print(json.dumps(focal_cmp, indent=1))
    print(f"[mapanything] saved {len(P)} points -> {out}")


if __name__ == "__main__":
    main()
