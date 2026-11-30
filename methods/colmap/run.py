"""Classic incremental SfM with pycolmap (COLMAP 4.x).

  envs/colmap/bin/python methods/colmap/run.py --scene room1 --features sift --matcher bruteforce
  python3 roomtwin/gpulock.py -- envs/colmap/bin/python methods/colmap/run.py --features aliked --matcher lightglue

Images are written EXIF-oriented at full resolution, so COLMAP cameras live directly in the contract's
full-res pixel frame. Two cameras: one SIMPLE_RADIAL shared by the 26 mm main-lens shots, one for the
0.5x ultrawide; both initialised from the EXIF 35 mm-equivalent focal (prior_focal_length=True).
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pycolmap
from PIL import Image

from roomtwin.images import load_photos
from roomtwin.recon_format import save_recon

EXT = {"sift": pycolmap.FeatureExtractorType.SIFT, "aliked": pycolmap.FeatureExtractorType.ALIKED_N16ROT}
MATCH = {("sift", "bruteforce"): pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE,
         ("sift", "lightglue"): pycolmap.FeatureMatcherType.SIFT_LIGHTGLUE,
         ("aliked", "bruteforce"): pycolmap.FeatureMatcherType.ALIKED_BRUTEFORCE,
         ("aliked", "lightglue"): pycolmap.FeatureMatcherType.ALIKED_LIGHTGLUE}


def _cam_from_world(img):
    c = img.cam_from_world
    return c() if callable(c) else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--features", choices=list(EXT), default="sift")
    ap.add_argument("--matcher", choices=["bruteforce", "lightglue"], default="bruteforce")
    ap.add_argument("--max_image_size", type=int, default=3200)
    ap.add_argument("--max_features", type=int, default=16384)
    ap.add_argument("--fix_intrinsics", action="store_true", help="keep EXIF focal/k fixed in BA")
    ap.add_argument("--tag", default=None, help="variant subfolder name (default: features_matcher)")
    ap.add_argument("--reuse_db", action="store_true", help="reuse an existing matched database.db in the run dir")
    ap.add_argument("--primary", action="store_true", help="also write outputs/<scene>/colmap/recon.npz")
    args = ap.parse_args()
    tag = args.tag or f"{args.features}_{args.matcher}" + ("_fixK" if args.fix_intrinsics else "")

    t_start = time.time()
    photos = load_photos(ROOT / "data" / args.scene / "images")
    work = ROOT / "third_party" / "_cache" / f"colmap_{args.scene}"
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for p in photos:  # EXIF-orient once, full resolution
        dst = img_dir / f"{p.name}.jpg"
        if not dst.exists():
            Image.fromarray(p.load_rgb()).save(dst, quality=95)

    run_dir = work / tag
    db = run_dir / "database.db"
    reuse = args.reuse_db and db.exists()
    if not reuse:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
    elif (run_dir / "sparse").exists():
        shutil.rmtree(run_dir / "sparse")

    ext = pycolmap.FeatureExtractionOptions()
    ext.type = EXT[args.features]
    ext.use_gpu = False
    ext.max_image_size = args.max_image_size
    if args.features == "sift":
        ext.sift.max_num_features = args.max_features
        ext.sift.estimate_affine_shape = True   # more robust to wide baselines
        ext.sift.domain_size_pooling = True     # DSP-SIFT

    # group by lens -> one camera per group, EXIF prior
    groups = {}
    for p in photos:
        groups.setdefault((p.width, p.height, round(p.focal_35mm, 1)), []).append(p)
    t0 = time.time()
    for (w, h, f35), ps in (groups.items() if not reuse else []):
        ro = pycolmap.ImageReaderOptions()
        ro.camera_model = "SIMPLE_RADIAL"
        ro.camera_params = f"{ps[0].K[0, 0]:.4f},{w / 2:.4f},{h / 2:.4f},0.0"
        pycolmap.extract_features(db, img_dir, image_names=[f"{p.name}.jpg" for p in ps],
                                  camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                                  extraction_options=ext, device=pycolmap.Device.cpu)
    t_ext = time.time() - t0

    mo = pycolmap.FeatureMatchingOptions()
    mo.type = MATCH[(args.features, args.matcher)]
    mo.use_gpu = False
    mo.guided_matching = True
    t0 = time.time()
    if not reuse:
      pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    t_match = time.time() - t0

    # pair statistics
    pair_stats = {}
    with pycolmap.Database.open(db) as d:
        id2name = {im.image_id: Path(im.name).stem for im in d.read_all_images()}
        nkp = {id2name[i]: d.num_keypoints_for_image(i) for i in id2name}
        pair_ids, tvgs = d.read_two_view_geometries()
        for pid, g in zip(pair_ids, tvgs):
            i1, i2 = pycolmap.pair_id_to_image_pair(pid) if hasattr(pycolmap, "pair_id_to_image_pair") else pid
            pair_stats[f"{id2name[i1]}-{id2name[i2]}"] = int(len(g.inlier_matches))
        cams = {c.camera_id: c for c in d.read_all_cameras()}
    print("keypoints:", nkp)
    print("verified inlier matches per pair:", json.dumps(pair_stats, indent=0))

    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 15
    opts.multiple_models = True
    opts.min_model_size = 2
    opts.ba_refine_focal_length = not args.fix_intrinsics
    opts.ba_refine_extra_params = not args.fix_intrinsics
    opts.ba_refine_principal_point = False
    opts.mapper.init_min_num_inliers = 50   # default 100 is harsh for 6 wide-baseline views
    opts.mapper.abs_pose_min_num_inliers = 15
    opts.mapper.init_min_tri_angle = 4.0
    t0 = time.time()
    (run_dir / "sparse").mkdir()
    models = pycolmap.incremental_mapping(db, img_dir, run_dir / "sparse", options=opts)
    t_map = time.time() - t0
    runtime = time.time() - t_start

    sizes = {k: r.num_reg_images() for k, r in models.items()}
    print("models (id -> #registered):", sizes)
    meta = {"method": "colmap", "variant": tag, "pycolmap_version": pycolmap.__version__,
            "features": args.features, "matcher": args.matcher, "max_image_size": args.max_image_size,
            "fix_intrinsics": args.fix_intrinsics, "runtime_s": round(runtime, 1),
            "runtime_breakdown_s": {"extract": round(t_ext, 1), "match": round(t_match, 1), "map": round(t_map, 1)},
            "keypoints": nkp, "verified_inliers_per_pair": pair_stats,
            "models_registered_counts": list(sizes.values()), "n_views": len(photos)}
    if not models:
        meta.update(registered_views=0, registered_names=[], status="FAILED: no model reconstructed")
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
        return
    rec = max(models.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))
    print(rec.summary())
    name_to_photo = {p.name: p for p in photos}
    names, K, R, t, W, H, focal = [], [], [], [], [], [], {}
    for iid in sorted(rec.reg_image_ids(), key=lambda i: rec.images[i].name):
        im = rec.images[iid]
        n = Path(im.name).stem
        cam = rec.cameras[im.camera_id]
        T = _cam_from_world(im).matrix()
        names.append(n); K.append(cam.calibration_matrix()); R.append(T[:, :3]); t.append(T[:, 3])
        W.append(cam.width); H.append(cam.height)
        focal[n] = {"colmap_f_px": float(cam.params[0]), "exif_f_px": float(name_to_photo[n].K[0, 0]),
                    "ratio": float(cam.params[0] / name_to_photo[n].K[0, 0]), "k1": float(cam.params[3]),
                    "camera_id": int(im.camera_id)}
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()], np.uint8)
    errs = np.array([p.error for p in rec.points3D.values()])
    track = np.array([p.track.length() for p in rec.points3D.values()])
    meta.update(
        status="OK" if len(names) == len(photos) else f"PARTIAL: {len(names)}/{len(photos)} views registered",
        registered_views=len(names), registered_names=names,
        unregistered_names=[p.name for p in photos if p.name not in names],
        n_points=int(len(pts)), mean_reproj_error_px=float(errs.mean()), median_track_length=float(np.median(track)),
        focal_estimates=focal,
        raw_scale="arbitrary (SfM gauge); metric=False",
        caveats=["Sparse points only (COLMAP dense MVS needs CUDA; not available on this Mac).",
                 "SIMPLE_RADIAL k1 is NOT represented in recon.npz (K only); |k1| is small for iPhone JPEGs.",
                 "Only the largest model is exported; unregistered views are omitted from names/K/R/t."])
    out = run_dir / "export"
    save_recon(out, points=pts, colors=cols, names=names, K=np.stack(K), R=np.stack(R), t=np.stack(t),
               width=W, height=H, metric=False, meta=meta)
    if args.primary:
        save_recon(ROOT / "outputs" / args.scene / "colmap", points=pts, colors=cols, names=names, K=np.stack(K),
                   R=np.stack(R), t=np.stack(t), width=W, height=H, metric=False, meta=meta)
    print(json.dumps({k: meta[k] for k in ("status", "runtime_s", "registered_names", "n_points",
                                           "mean_reproj_error_px", "focal_estimates")}, indent=1))


if __name__ == "__main__":
    main()
