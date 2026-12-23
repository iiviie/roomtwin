"""Per-image metric monocular depth: Apple Depth Pro and MoGe-2 (microsoft/moge-2-vitl-normal; the authors moved it
there from Ruicheng/ on 2026-12-11, same file by SHA-256, weights now CC BY-NC-SA 4.0 = non-commercial).

Usage (wrap in the GPU lock):
  python3 roomtwin/gpulock.py -- envs/monodepth/bin/python methods/monodepth/run.py --model depthpro
  python3 roomtwin/gpulock.py -- envs/monodepth/bin/python methods/monodepth/run.py --model moge2

Output: <--out, default outputs/<scene>/monodepth_<model>>/depths.npz + meta.json
  depth_<name>       (h,w) float32  metric z-depth [m] using the model's OWN predicted focal (pure model claim)
  depth_exif_<name>  (h,w) float32  metric z-depth [m] when the EXIF focal is imposed (Depth Pro: exact rescale
                                    depth*f_exif/f_pred; MoGe-2: second pass with fov_x from EXIF)
  focal_<name>       ()  predicted fx at FULL oriented resolution [px]
  focal_exif_<name>  ()  EXIF prior fx at full res [px]
  mask_<name>        (h,w) bool (MoGe valid mask; Depth Pro: all True)
  K_<name>           (3,3) predicted K at the depth-map resolution (continuous convention, cx=w/2 style)
  normal_<name>      (h,w,3) float16  MoGe-2 only: unit normal in the OpenCV camera frame, facing the camera
  scale_<name>       ()   full_res_px / depth_map_px  (depth map is a uniform resize of the full image, no crop)
Depth maps are at the inference resolution (long side --max_side), a uniform resize of the full oriented image.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roomtwin.images import load_photos  # noqa: E402


MOGE2 = "microsoft/moge-2-vitl-normal"


def run_depthpro(photos, device, max_side):
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    cfg = DEFAULT_MONODEPTH_CONFIG_DICT
    cfg.checkpoint_uri = str(ROOT / "third_party/ml-depth-pro/checkpoints/depth_pro.pt")
    dtype = torch.float16 if device != "cpu" else torch.float32
    model, transform = depth_pro.create_model_and_transforms(config=cfg, device=torch.device(device), precision=dtype)
    model.eval()
    res = {}
    for p in photos:
        rgb = p.load_rgb(max_side=max_side)
        h, w = rgb.shape[:2]
        x = transform(rgb)
        with torch.no_grad():
            pred = model.infer(x, f_px=None)
        depth = pred["depth"].float().cpu().numpy()
        f_pred = float(pred["focallength_px"])  # px at (w,h); horizontal fov referenced to W
        s = p.width / w
        f_exif_small = p.K[0, 0] / s
        res[p.name] = dict(depth=depth, depth_exif=depth * (f_exif_small / f_pred), f_pred_small=f_pred,
                           fy_pred_small=f_pred, mask=np.ones_like(depth, bool), s=s, w=w, h=h)
        print(f"  {p.name}: f_pred={f_pred * s:.0f}px full (exif {p.K[0, 0]:.0f}), median depth {np.median(depth):.2f} m")
    return res


def run_moge2(photos, device, max_side, num_tokens=None):
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(MOGE2).to(device).eval()
    res = {}
    for p in photos:
        rgb = p.load_rgb(max_side=max_side)
        h, w = rgb.shape[:2]
        x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        s = p.width / w
        fov_exif = math.degrees(2 * math.atan((p.width / 2) / p.K[0, 0]))
        with torch.no_grad():
            o = model.infer(x, use_fp16=False, num_tokens=num_tokens)
            o2 = model.infer(x, fov_x=fov_exif, use_fp16=False, num_tokens=num_tokens)
        Kn = o["intrinsics"].float().cpu().numpy()  # normalised (fx/w, fy/h, cx/w, cy/h)
        depth = o["depth"].float().cpu().numpy(); mask = o["mask"].cpu().numpy().astype(bool)
        d2 = o2["depth"].float().cpu().numpy(); m2 = o2["mask"].cpu().numpy().astype(bool)
        depth = np.where(mask & np.isfinite(depth), depth, 0).astype(np.float32)
        d2 = np.where(m2 & np.isfinite(d2), d2, 0).astype(np.float32)
        fx, fy = Kn[0, 0] * w, Kn[1, 1] * h
        res[p.name] = dict(depth=depth, depth_exif=d2, f_pred_small=float(fx), fy_pred_small=float(fy), mask=mask,
                           s=s, w=w, h=h, normal=o2["normal"].float().cpu().numpy().astype(np.float16))
        print(f"  {p.name}: fx_pred={fx * s:.0f}px full (exif {p.K[0, 0]:.0f}, fov_x exif {fov_exif:.1f} deg), "
              f"median depth {np.median(depth[mask]):.2f} m (exif-fov pass {np.median(d2[m2]):.2f} m)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--model", choices=["depthpro", "moge2"], required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max_side", type=int, default=1536)
    ap.add_argument("--num-tokens", type=int, default=None, help="MoGe-2 ViT tokens (default: the model's maximum, 3600)")
    ap.add_argument("--names", nargs="*", default=None, help="subset of image stems")
    ap.add_argument("--images", default=None, help="default data/<scene>/images")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    photos = [p for p in load_photos(a.images or ROOT / "data" / a.scene / "images") if a.names is None or p.name in a.names]
    out = Path(a.out) if a.out else ROOT / "outputs" / a.scene / f"monodepth_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = (run_depthpro(photos, a.device, a.max_side) if a.model == "depthpro"
           else run_moge2(photos, a.device, a.max_side, a.num_tokens))
    rt = time.time() - t0
    d, focal = {}, {}
    for p in photos:
        r = res[p.name]
        n = p.name
        d[f"depth_{n}"] = r["depth"].astype(np.float32)
        d[f"depth_exif_{n}"] = r["depth_exif"].astype(np.float32)
        d[f"mask_{n}"] = r["mask"]
        if "normal" in r:
            d[f"normal_{n}"] = r["normal"]
        d[f"focal_{n}"] = np.float64(r["f_pred_small"] * r["s"])
        d[f"focal_exif_{n}"] = np.float64(p.K[0, 0])
        d[f"scale_{n}"] = np.float64(r["s"])
        d[f"K_{n}"] = np.array([[r["f_pred_small"], 0, r["w"] / 2], [0, r["fy_pred_small"], r["h"] / 2], [0, 0, 1]])
        focal[n] = dict(fx_pred_full=r["f_pred_small"] * r["s"], fy_pred_full=r["fy_pred_small"] * r["s"],
                        f_exif_full=float(p.K[0, 0]), ratio_pred_over_exif=r["f_pred_small"] * r["s"] / p.K[0, 0],
                        lens=p.lens, depth_res=[r["w"], r["h"]],
                        median_depth_m=float(np.median(r["depth"][r["mask"] & (r["depth"] > 0)])),
                        median_depth_exif_m=float(np.median(r["depth_exif"][r["depth_exif"] > 0])))
    np.savez_compressed(out / "depths.npz", names=np.array([p.name for p in photos]), **d)
    meta = dict(method=f"monodepth_{a.model}", device=a.device, runtime_s=round(rt, 1), max_side=a.max_side,
                weights="apple depth_pro.pt" if a.model == "depthpro" else MOGE2, num_tokens=a.num_tokens,
                focal_vs_exif=focal, notes=__doc__)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(focal, indent=1))
    print(f"[monodepth] {a.model} done in {rt:.1f}s -> {out}")


if __name__ == "__main__":
    main()
