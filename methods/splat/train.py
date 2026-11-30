"""Train a 3D Gaussian Splat of a roomtwin reconstruction with Brush (Rust/wgpu -> Metal on Apple Silicon).

python methods/splat/train.py outputs/room1/<method> --name <variant> [--holdout IMG_7282] [--views ...]
       [--steps 7000] [--max-side 1600] [--voxel 0.01 --max-points 400000] [--masks DIR] [--carve]
       [--timeout-min 20] [--brush-args "--max-splats 600000 ..."]

1. roomtwin.export_colmap -> <method>/splat/runs/<name>/data   (metric cameras, init cloud, held-out views, depth)
2. Brush (third_party/brush/.../brush_app, prebuilt v0.3.0 release) under roomtwin/gpulock.py, bounded by --timeout-min
3. optional depth carving (methods/splat/carve.py), then methods/splat/evaluate.py (PSNR/SSIM train + holdout,
   lid-height scale check, novel viewpoints) -> runs/<name>/stats.json
Run from the repo root.
"""
from __future__ import annotations
import argparse, json, re, shlex, subprocess, sys, time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from roomtwin.export_colmap import export  # noqa: E402
from evaluate import evaluate  # noqa: E402
from carve import carve_mask, needle_mask  # noqa: E402
from gsrender import load_ply, save_ply, subset  # noqa: E402

BRUSH = ROOT / "third_party/brush/brush-app-aarch64-apple-darwin/brush_app"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--holdout", default="")
    ap.add_argument("--views", default="")
    ap.add_argument("--masks")
    ap.add_argument("--cloud", default="metric", help="init cloud: metric | fused | auto | path")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--max-points", type=int, default=400_000)
    ap.add_argument("--timeout-min", type=float, default=20)
    ap.add_argument("--brush-args", default="")
    ap.add_argument("--post", default="needles", help="comma list of post-processes to write + evaluate: "
                    "carve (depth free-space), needles (ray-aligned streaks), carve+needles")
    ap.add_argument("--carve", action="store_true", help="shorthand: add carve and carve+needles to --post")
    ap.add_argument("--no-train", action="store_true", help="evaluate the init cloud as splats (baseline)")
    ap.add_argument("--eval-scale", type=float, default=0.5)
    ap.add_argument("--lid-views", default=",".join(f"IMG_{i}" for i in range(7280, 7286)),
                    help="views where the MacBook lies on the purifier (scale check); room1 session A")
    a = ap.parse_args(argv)
    split = lambda s: [x for x in s.split(",") if x]
    if a.carve:
        a.post = ",".join(dict.fromkeys(split(a.post) + ["carve", "carve+needles"]))

    md = Path(a.method_dir)
    run = md / "splat" / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    data = run / "data"
    _, n_init, n_train, n_hold = export(md, data, max_side=a.max_side, holdout=split(a.holdout),
                                        views=split(a.views) or None, voxel=a.voxel, max_points=a.max_points,
                                        masks=a.masks, cloud=a.cloud)
    stats = dict(name=a.name, method_dir=str(md), trainer="brush 0.3.0 (prebuilt aarch64-apple-darwin, wgpu/Metal)",
                 n_train_views=n_train, n_holdout=n_hold, holdout=split(a.holdout), init_points=n_init,
                 steps=a.steps, max_side=a.max_side, cloud=a.cloud, brush_args=a.brush_args)
    if a.no_train:
        from gsrender import SH_C0
        P = np.loadtxt(data / "sparse/0/points3D.txt", comments="#", usecols=range(7))
        N = len(P)
        g = dict(means=P[:, 1:4].astype(np.float32), sh0=((P[:, 4:7] / 255 - 0.5) / SH_C0).astype(np.float32),
                 shN=np.zeros((N, 0, 3), np.float32), opacity=np.full(N, 4.0, np.float32),
                 scales=np.full((N, 3), np.log(0.6 * max(a.voxel, 0.005)), np.float32),
                 quats=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32))
        save_ply(run / "scene.ply", g)
        stats["train_s"] = 0
    else:
        cmd = [sys.executable, str(ROOT / "roomtwin/gpulock.py"), "--", str(BRUSH), str(data),
               "--total-steps", str(a.steps), "--export-every", str(a.steps), "--eval-every", str(10 ** 9),
               "--export-path", str(run), "--export-name", "brush_{iter}.ply"] + shlex.split(a.brush_args)
        print(" ".join(cmd), flush=True)
        t0 = time.time()
        with open(run / "brush.log", "w") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                # the timeout only starts once the lock is acquired (approximation: poll the log)
                while p.poll() is None:
                    time.sleep(5)
                    txt = (run / "brush.log").read_text(errors="ignore")
                    if "[gpulock] acquired" in txt:
                        if "t_acq" not in locals():
                            t_acq = time.time()
                        if time.time() - t_acq > a.timeout_min * 60:
                            p.terminate(); p.wait(30)
                            print("timeout -> terminated", flush=True)
                            break
            except KeyboardInterrupt:
                p.terminate(); raise
        stats["train_s"] = round(time.time() - locals().get("t_acq", t0), 1)
        plys = sorted(run.glob("brush_*.ply"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
        if not plys:
            print("no ply exported; see", run / "brush.log"); sys.exit(1)
        final = plys[-1]
        stats["brush_ply"] = final.name
        (run / "scene.ply").unlink(missing_ok=True)
        (run / "scene.ply").symlink_to(final.name)

    def ev(ply, out):
        # rendering is run in-process on CPU to stay off the shared GPU (lock-free, ~3 s / view at half res)
        return evaluate(ply, data, out, scale=a.eval_scale, device="cpu", novel=True,
                        lid_views=set(split(a.lid_views)))
    stats["eval"] = ev(run / "scene.ply", run / "eval")
    g = None
    for post in split(a.post):
        g = g or load_ply(run / "scene.ply")
        keep = np.ones(len(g["means"]), bool)
        info = {}
        if "carve" in post:
            k, i = carve_mask(g["means"], data); keep &= k; info["carve"] = i["pruned"]
        if "needles" in post:
            k, i = needle_mask(g); keep &= k; info["needles"] = i["pruned"]
        info["kept"] = int(keep.sum())
        tag = post.replace("+", "_")
        save_ply(run / f"scene_{tag}.ply", subset(g, keep))
        stats.setdefault("post", {})[post] = dict(pruned=info, eval=ev(run / f"scene_{tag}.ply", run / f"eval_{tag}"))
    (run / "stats.json").write_text(json.dumps(stats, indent=1))
    s = stats["eval"]
    print(f"[{a.name}] splats {s['n_splats']} train PSNR {s['train']['psnr']:.2f} SSIM {s['train']['ssim']:.3f} | "
          f"holdout {s.get('holdout', {}).get('psnr', float('nan')):.2f} / {s.get('holdout', {}).get('ssim', float('nan')):.3f} "
          f"| lid h {s['lid_height_m_median']:.3f} m | train {stats['train_s']} s")
    for post, p in stats.get("post", {}).items():
        s = p["eval"]
        print(f"[{a.name}+{post}] pruned {p['pruned']} -> train {s['train']['psnr']:.2f}/{s['train']['ssim']:.3f} "
              f"holdout {s.get('holdout', {}).get('psnr', float('nan')):.2f}/{s.get('holdout', {}).get('ssim', float('nan')):.3f}")


if __name__ == "__main__":
    main()
