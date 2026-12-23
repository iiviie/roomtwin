"""MASt3R sparse global alignment (MASt3R-SfM style) over all pairs of a scene's photos.

Run (inference holds the shared GPU lock):
  python3 roomtwin/gpulock.py -- envs/mast3r/bin/python methods/mast3r/run.py --scene room1
  # subset / other output dir (e.g. all 13 photos of both sessions):
  python3 roomtwin/gpulock.py -- envs/mast3r/bin/python methods/mast3r/run.py --out outputs/room1/mast3r_13
  # optional: --names IMG_7280 IMG_7281 ...   --variants exif   --drop-pairs-across a.txt (see --help)

New rooms (roomtwin.capture) pass --images, --out and --cache, and --max-minutes so that one run never holds the lock for
long: the pairwise passes are cached on disk, a run that runs out of time exits with code 3 and the next one goes on.

Three alignments share one cached set of pairwise forward passes:
  exif   : intrinsics initialised from EXIF, focal + principal point FROZEN   -> recon.npz (primary)
  free   : intrinsics initialised from EXIF, focal + pp optimised            -> meta.json only
  model  : no intrinsics prior (MASt3R's own focal estimate), optimised       -> meta.json only
"""
from __future__ import annotations
import argparse, inspect, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAST3R = ROOT / "third_party" / "mast3r"
sys.path.insert(0, str(MAST3R))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

import mast3r.utils.path_to_dust3r  # noqa
from mast3r.model import AsymmetricMASt3R
from mast3r.image_pairs import make_pairs
import mast3r.cloud_opt.sparse_ga as sga
from dust3r.utils.image import load_images

from roomtwin.images import load_photos
from roomtwin.recon_format import save_recon

WEIGHTS = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"

# --- allow freezing focal in the refinement stage (upstream only freezes whole cameras) -------------
_src = inspect.getsource(sga.sparse_scene_optimizer)
_patched = _src.replace("log_focals[i].requires_grad_(True)", "log_focals[i].requires_grad_(bool(opt_focal))")
_patched = _patched.replace("opt_pp=True, opt_depth=True,", "opt_pp=True, opt_depth=True, opt_focal=True,")
assert _patched.count("opt_focal") == 2, "sparse_ga source changed; focal-freeze patch failed"
exec(compile(_patched, sga.__file__, "exec"), sga.__dict__)  # rebinds sga.sparse_scene_optimizer
# stash MASt3R's own per-view focal estimate (from the canonical pointmaps, before any GA / prior)
_RAW_FOCALS = {}
_orig_condense = sga.condense_data
def _condense_spy(*a, **k):
    out = _orig_condense(*a, **k)
    _RAW_FOCALS["base_focals"] = [float(f) for f in out[2]]
    return out
sga.condense_data = _condense_spy
# newer scipy dropped the scipy.cluster.hierarchy.distance alias used by sparse_ga
import scipy.spatial.distance as _ssd
if not hasattr(sga.sch, "distance"):
    sga.sch.distance = _ssd


def run_ga(filelist, pairs, model, cache, device, init, opt_focal, opt_pp, niter1, niter2):
    t0 = time.time()
    scene = sga.sparse_global_alignment(
        filelist, [list(p) for p in pairs], cache, model, subsample=8, desc_conf="desc_conf",
        kinematic_mode="hclust-ward", device=device, dtype=torch.float32, shared_intrinsics=False,
        lr1=0.07, niter1=niter1, lr2=0.014, niter2=niter2, opt_depth=True, matching_conf_thr=5.0,
        init=init, opt_focal=opt_focal, opt_pp=opt_pp)
    return scene, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--niter1", type=int, default=500)
    ap.add_argument("--niter2", type=int, default=500)
    ap.add_argument("--min_conf", type=float, default=1.5)
    ap.add_argument("--images", default=None, help="default data/<scene>/images")
    ap.add_argument("--out", default=None, help="default outputs/<scene>/mast3r")
    ap.add_argument("--names", nargs="*", default=None, help="subset of image stems (default: all)")
    ap.add_argument("--variants", nargs="*", default=["exif", "free", "model"],
                    help="GA variants to run; 'exif' (primary, exported) is always run")
    ap.add_argument("--groups", default=None,
                    help="JSON {group: [stems]} (e.g. capture sessions). With --cross-pairs, controls pairs across groups")
    ap.add_argument("--cross-pairs", default="all", choices=["all", "none"],
                    help="'none' drops image pairs whose two views belong to different --groups (moved objects)")
    ap.add_argument("--cache", default=None, help="folder for the pairwise passes (~13 MB per photo pair)")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop the pairwise passes after this time (exit code 3)")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else ROOT / "outputs" / args.scene / "mast3r"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    # forward-pass cache is keyed by image path -> shareable across subsets of the same scene
    cache = args.cache or str(ROOT / "third_party" / "_cache" / f"mast3r_{args.scene}_{args.size}")
    photos = load_photos(Path(args.images) if args.images else ROOT / "data" / args.scene / "images")
    if args.names:
        keep = set(args.names)
        photos = [p for p in photos if p.name in keep]
        assert len(photos) == len(keep), f"missing images: {keep - {p.name for p in photos}}"
    filelist = [str(p.path) for p in photos]
    names = [p.name for p in photos]
    t_start = time.time()

    imgs = load_images(filelist, size=args.size, verbose=True)
    work_hw = [tuple(int(x) for x in im["true_shape"][0]) for im in imgs]
    for p, (h, w) in zip(photos, work_hw):
        # load_images resizes the long side to `size` then centre-crops to a multiple of 16.
        # Our 3:4 photos land exactly on 384x512, so no crop; assert so K scaling stays a pure scale.
        assert abs(w / h - p.width / p.height) < 1e-3, (p.name, w, h, p.width, p.height)
    pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    n_pairs_all = len(pairs)
    groups = json.loads(args.groups) if args.groups else None
    if groups and args.cross_pairs == "none":
        g_of = {n: g for g, ns in groups.items() for n in ns}
        pairs = [p for p in pairs if g_of.get(names[p[0]["idx"]]) == g_of.get(names[p[1]["idx"]])]
        print(f">> dropped cross-group pairs: {n_pairs_all} -> {len(pairs)}")
    print(f">> {len(imgs)} images, {len(pairs)} directed pairs, working res {work_hw[0][1]}x{work_hw[0][0]}")

    t0 = time.time()
    model = AsymmetricMASt3R.from_pretrained(WEIGHTS).to(args.device).eval()
    t_load = time.time() - t0

    # warm the forward cache once (all pairs), timing it separately; each unordered pair is one pass
    t0 = time.time()
    named = sga.convert_dust3r_pairs_naming(filelist, [list(p) for p in pairs])
    todo = [p for p in named if p[0]["idx"] < p[1]["idx"]] + [p for p in named if p[0]["idx"] > p[1]["idx"]]
    for k, p in enumerate(todo):
        if args.max_minutes and time.time() - t0 > args.max_minutes * 60 and k < len(todo) - 1:
            print(f">> {k} of {len(todo) // 2} photo pairs done, time is up", flush=True)
            sys.exit(3)
        sga.forward_mast3r([p], model, cache_path=cache, subsample=8, desc_conf="desc_conf", device=args.device)
        if k % 10 == 9 and k < len(todo) // 2:
            print(f">> {k + 1} of {len(todo) // 2} photo pairs, {time.time() - t0:.0f} s", flush=True)
    t_fwd = time.time() - t0
    del model
    if args.device == "mps":
        torch.mps.empty_cache()

    def K_work(p, hw):
        h, w = hw
        return torch.tensor(p.K_at(w, h), dtype=torch.float32, device=args.device)

    exif_init = {f: {"intrinsics": K_work(p, hw)} for f, p, hw in zip(filelist, photos, work_hw)}
    exif_focal_work = [float(p.K_at(hw[1], hw[0])[0, 0]) for p, hw in zip(photos, work_hw)]

    runs = {}
    variants = [("exif", exif_init, False, False), ("free", exif_init, True, True), ("model", {}, True, True)]
    variants = [v for v in variants if v[0] == "exif" or v[0] in args.variants]
    for tag, init, opt_f, opt_pp in variants:
        print(f"\n========== GA variant: {tag} (opt_focal={opt_f}, opt_pp={opt_pp}) ==========")
        scene, t_ga = run_ga(filelist, pairs, None, cache, args.device, init, opt_f, opt_pp, args.niter1, args.niter2)
        runs[tag] = (scene, t_ga)

    # ---------------- export primary (EXIF-frozen intrinsics) ----------------
    meta_variants = {}
    for tag, (scene, t_ga) in runs.items():
        Kw = scene.intrinsics.detach().cpu().numpy()          # (V,3,3) at working res
        cam2w = scene.cam2w.detach().cpu().numpy()             # OpenCV cam->world
        w2c = np.linalg.inv(cam2w)
        C = cam2w[:, :3, 3]
        base = np.linalg.norm(C[:, None] - C[None], axis=-1)
        sparse_depth_med = [float(torch.as_tensor(d).median()) for d in scene.depthmaps]
        meta_variants[tag] = {
            "ga_runtime_s": round(t_ga, 1),
            "focal_px_work": [float(k[0, 0]) for k in Kw],
            "pp_work": [[float(k[0, 2]), float(k[1, 2])] for k in Kw],
            "focal_ratio_vs_exif": [float(k[0, 0]) / f for k, f in zip(Kw, exif_focal_work)],
            "camera_centers_raw": C.tolist(),
            "median_baseline_raw": float(np.median(base[np.triu_indices(len(C), 1)])),
            "max_baseline_raw": float(base.max()),
            "median_depth_per_view_raw": sparse_depth_med,
        }
        if tag != "exif":
            continue
        pts3d, depthmaps, confs = scene.get_dense_pts3d(clean_depth=True)
        P, Cols, extras = [], [], {}
        for i, n in enumerate(names):
            h, w = work_hw[i]
            conf = confs[i].detach().cpu().numpy().reshape(h, w)
            dep = depthmaps[i].detach().cpu().numpy().reshape(h, w)
            pts = pts3d[i].detach().cpu().numpy().reshape(h, w, 3)
            col = (np.asarray(scene.imgs[i]).reshape(h, w, 3) * 255).clip(0, 255).astype(np.uint8)
            m = conf > args.min_conf
            P.append(pts[m]); Cols.append(col[m])
            extras[f"depth_{n}"] = dep.astype(np.float32)
            extras[f"conf_{n}"] = conf.astype(np.float32)
        P = np.concatenate(P); Cols = np.concatenate(Cols)
        K_full, Wf, Hf = [], [], []
        for p, (h, w), k in zip(photos, work_hw, Kw):
            k = k.astype(np.float64).copy()
            k[0] *= p.width / w
            k[1] *= p.height / h
            K_full.append(k); Wf.append(p.width); Hf.append(p.height)
        primary = dict(points=P, colors=Cols, names=names, K=np.stack(K_full), R=w2c[:, :3, :3], t=w2c[:, :3, 3],
                       width=Wf, height=Hf, extras=extras)

    runtime = time.time() - t_start
    # raw-network depth scale: per-view median z of the network's own pairwise pointmaps (X11 in view-1 frame),
    # averaged over all pairs, vs the median depth after GA.  ratio ~1 => GA kept the network's (metric-ish) scale.
    net_med = []
    for f in filelist:
        d = Path(cache) / "forward" / sga.hash_md5(f)
        zs = []
        for fp in sorted(d.glob("*.pth")):
            X11, C11, _, _ = torch.load(fp, map_location="cpu")
            zs.append(float(X11[..., 2].median()))
        net_med.append(float(np.median(zs)) if zs else None)
    # the same per pixel: (network depth / aligned depth), median over a photo's pairs. The network was trained on metres, so
    # this is its opinion on "metres per reconstruction unit" (roomtwin.capture.scale)
    net_scale = []
    for f, n in zip(filelist, names):
        ga, r = primary["extras"][f"depth_{n}"], []
        for fp in sorted((Path(cache) / "forward" / sga.hash_md5(f)).glob("*.pth")):
            X11, C11, _, _ = torch.load(fp, map_location="cpu")
            z, c = X11[..., 2].numpy().reshape(ga.shape), C11.numpy().reshape(ga.shape)
            ok = (c > args.min_conf) & (ga > 0) & (z > 0)
            if ok.sum() > 500:
                r.append(float(np.median(z[ok] / ga[ok])))
        net_scale.append(float(np.median(r)) if r else None)
    ga_dense_med = [float(np.median(primary["extras"][f"depth_{n}"])) for n in names]
    ex = meta_variants["exif"]
    meta = {
        "method": "mast3r",
        "weights": WEIGHTS,
        "alignment": "mast3r.cloud_opt.sparse_ga.sparse_global_alignment (MASt3R-SfM style), complete graph, symmetrized",
        "n_views": len(names), "registered_views": len(names), "names": names,
        "n_directed_pairs": len(pairs), "n_directed_pairs_complete_graph": n_pairs_all,
        "groups": groups, "cross_pairs": args.cross_pairs,
        "working_resolution_wh": [work_hw[0][1], work_hw[0][0]],
        "working_resolution_wh_per_view": {n: [hw[1], hw[0]] for n, hw in zip(names, work_hw)},
        "device": args.device,
        "runtime_s": round(runtime, 1),
        "runtime_breakdown_s": {"model_load": round(t_load, 1), "pairwise_forward": round(t_fwd, 1),
                                **{f"ga_{k}": v["ga_runtime_s"] for k, v in meta_variants.items()}},
        "niter1": args.niter1, "niter2": args.niter2, "min_conf_thr": args.min_conf,
        "n_points": int(len(primary["points"])),
        "primary_variant": "exif (focal+pp frozen at EXIF prior, scaled to working res)",
        "exif_focal_px_work": exif_focal_work,
        "exif_focal_px_full": [float(p.K[0, 0]) for p in photos],
        "focal_estimates": {
            "free_init_exif_px_work": meta_variants.get("free", {}).get("focal_px_work"),
            "free_init_exif_ratio_vs_exif": meta_variants.get("free", {}).get("focal_ratio_vs_exif"),
            "network_raw_focal_px_work_before_GA": _RAW_FOCALS.get("base_focals"),
            "network_raw_ratio_vs_exif": [f / e for f, e in zip(_RAW_FOCALS.get("base_focals", []), exif_focal_work)],
            "model_no_prior_px_work": meta_variants.get("model", {}).get("focal_px_work"),
            "model_no_prior_ratio_vs_exif": meta_variants.get("model", {}).get("focal_ratio_vs_exif"),
        },
        "variants": meta_variants,
        "raw_scale": {
            "metric_flag_in_npz": False,
            "claim": ("Checkpoint is the '_metric' MASt3R (trained with metric-scale pointmaps). Sparse GA keeps the "
                      "network's depth scale (global_scaling = 1/min(per-view size), so the smallest per-view scale "
                      "factor is pinned to 1 x network depth). Output units are therefore *quasi-metres*: treat as "
                      "an approximate metric guess, not ground truth."),
            "median_baseline_raw_units": ex["median_baseline_raw"],
            "max_baseline_raw_units": ex["max_baseline_raw"],
            "median_depth_per_view_raw_units": ex["median_depth_per_view_raw"],
            "network_pairwise_median_depth_per_view": net_med,
            "network_metres_per_unit_per_view": net_scale,
            "ga_dense_median_depth_per_view": ga_dense_med,
            "ga_over_network_depth_ratio": [g / n if n else None for g, n in zip(ga_dense_med, net_med)],
            "scene_bbox_extent_p2_p98_raw_units": (np.percentile(primary["points"], 98, 0)
                                                   - np.percentile(primary["points"], 2, 0)).tolist(),
        },
        "outputs_extra": "depth_<name>/conf_<name> are at working resolution (384x512 portrait / 512x384 landscape), not full res",
        "caveats": [
            "Pose convention: R,t world->cam OpenCV; world frame = MASt3R's arbitrary frame (not gravity-aligned).",
            "K in recon.npz is the frozen EXIF prior rescaled to full res (principal point at image centre).",
            "Dense points = per-view depthmaps densified from sparse anchors, cleaned (clean_pointcloud), conf>min_conf.",
            "Overlapping views give duplicated surfaces (no fusion/TSDF).",
        ],
    }
    save_recon(out_dir, points=primary["points"], colors=primary["colors"], names=primary["names"], K=primary["K"],
               R=primary["R"], t=primary["t"], width=primary["width"], height=primary["height"], metric=False,
               extras=primary["extras"], meta=meta)
    print(json.dumps({k: meta[k] for k in ("runtime_s", "n_points", "focal_estimates")}, indent=1))
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
