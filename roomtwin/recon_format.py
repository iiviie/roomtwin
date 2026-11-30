"""Standard reconstruction output shared by every method (so they can be A/B compared).

outputs/<scene>/<method>/recon.npz with keys:
  points   (N,3) float32  world-frame points (any scale/frame; `metric` flag says if metres)
  colors   (N,3) uint8
  names    (V,)  str      image stems, same order as cameras
  K        (V,3,3)        intrinsics at FULL oriented image resolution (rescale if you ran lower-res)
  R        (V,3,3)        world->camera rotation  (x_cam = R @ x_world + t), OpenCV convention (x right, y down, z forward)
  t        (V,3)
  width, height (V,)      full oriented image size
  metric   bool           True if the method claims metres natively
optional:
  depth_<name>  (h,w) float32  per-view depth along z (same scale as points)
  conf_<name>   (h,w) float32
plus outputs/<scene>/<method>/meta.json : {"method":..., "runtime_s":..., "notes":...}
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def save_recon(out_dir, *, points, colors, names, K, R, t, width, height, metric, extras=None, meta=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = dict(points=np.asarray(points, np.float32), colors=np.asarray(colors, np.uint8),
             names=np.asarray(names), K=np.asarray(K, np.float64), R=np.asarray(R, np.float64),
             t=np.asarray(t, np.float64), width=np.asarray(width), height=np.asarray(height),
             metric=np.asarray(bool(metric)))
    for k, v in (extras or {}).items():
        d[k] = np.asarray(v)
    np.savez_compressed(out_dir / "recon.npz", **d)
    (out_dir / "meta.json").write_text(json.dumps(meta or {}, indent=2, default=str))


def load_recon(path):
    path = Path(path)
    if path.is_dir():
        path = path / "recon.npz"
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def camera_centers(R, t):
    return np.einsum("vji,vj->vi", R, -t)  # C = -R^T t
