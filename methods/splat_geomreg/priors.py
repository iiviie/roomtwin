"""Per-view geometry priors for depth/normal-supervised splatting.

python methods/splat_geomreg/priors.py outputs/room1/best --out <dir> [--holdout IMG_7285] [--work-long 1024]

Reuses the fusion stage's depth preparation unchanged (roomtwin.fuse.prepare_depths / clean_depths, default config):
MoGe-2 monocular depth, poly2 log-scale fit + edge-aware local correction to confident MASt3R depth + floor prior
-> dense metric depth per photo. Writes <out>/<view>.npz with
  depth   (h,w) float32 metric z-depth (0 = invalid)
  valid   (h,w) bool   aligned mono depth valid (not sky / edge)
  keep    (h,w) bool   survived the fusion's multi-view consistency filter (no other view sees through it)
  normal  (h,w,3) float32 world-frame unit normal from the (median-blurred) aligned depth, facing the camera
  K, R, t at the working resolution, name
Held-out views are excluded from the alignment/consistency so the prior never sees them.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roomtwin.fuse import DEFAULT, prepare_depths, clean_depths  # noqa: E402
from roomtwin.fuse_common import load_views, scene_of, depth_normals  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", default="")
    ap.add_argument("--work-long", type=int, default=1024)
    a = ap.parse_args(argv)
    t0 = time.time()
    md, out = Path(a.method_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULT)
    hold = [h for h in a.holdout.split(",") if h]
    views, T, rec = load_views(md, a.work_long)
    views = [v for v in views if v.name not in hold]
    info = dict(per_view={})
    D, M, dinfo = prepare_depths(views, cfg, scene_of(md))
    info.update(dinfo)
    Mk = clean_depths(views, D, M, cfg, info)
    summ = {}
    for v, d, m, k in zip(views, D, M, Mk):
        n, cos = depth_normals(cv2.medianBlur(np.where(m, d, 0).astype(np.float32), 5), v.K)
        nw = (n.reshape(-1, 3) @ v.R).reshape(n.shape).astype(np.float32)   # cam -> world: R^T n
        np.savez_compressed(out / f"{v.name}.npz", depth=np.where(m, d, 0).astype(np.float32), valid=m, keep=k,
                            normal=nw, K=v.K, R=v.R, t=v.t, name=v.name)
        summ[v.name] = dict(valid=float(m.mean()), keep=float(k.mean()), session=int(v.session),
                            median_depth=float(np.median(d[m])) if m.any() else None)
        print(v.name, summ[v.name], flush=True)
    (out / "priors.json").write_text(json.dumps(dict(method_dir=str(md), holdout=hold, work_long=a.work_long,
                                                     views=summ, seconds=round(time.time() - t0, 1)), indent=1))


if __name__ == "__main__":
    main()
