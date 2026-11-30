"""Difix3D+-style progressive pseudo-view cleanup of a Brush splat (Apple Silicon, no CUDA).

Run from the repo root with envs/difix/bin/python (torch + diffusers 0.25.1 + lpips). Every heavy step goes
through roomtwin/gpulock.py. Work dir: outputs/room1/best/splat_difix_work/<exp>/ (git-ignored).

  pipeline.py <exp> export [--holdout IMG_7285]        real photos -> COLMAP (metric cameras, band masks)
  pipeline.py <exp> base   [--steps 7000]              Brush, published recipe -> base/brush_7000.ply
  pipeline.py <exp> render --round 1 --tiers 1 [--src PLY]   pseudo poses -> render + coverage mask + ref photo
  pipeline.py <exp> fix    --round 1                   Difix (nvidia/difix_ref) on the renders -> fixed/
  pipeline.py <exp> finetune --round 1 [--steps 2000] [--real-repeat 2] [--rounds-used 1]
                                                       init.ply = previous round's splat, real photos (x repeat)
                                                       + fixed pseudo views of rounds <= round -> r1/brush_N.ply
  pipeline.py <exp> control --round 1 --steps 2000     same finetune with real photos only (more-training control)
  pipeline.py <exp> eval --ply P --tag T               PSNR/SSIM/LPIPS on all real views, novel + extra renders

The splat never leaves the metric frame: pseudo cameras are built in it and Brush does not re-centre the scene.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (ROOT, BASE_ARGS, EVAL_EXTRA, GPULOCK, run_brush, build_dataset, photo_K, pseudo_poses,  # noqa: E402
                    cam_centre)
sys.path.insert(0, str(ROOT / "methods/splat"))
from gsrender import Renderer, load_ply, look_at  # noqa: E402

METHOD = ROOT / "outputs/room1/best"
WORK = METHOD / "splat_difix_work"
MASKS = METHOD / "splat/masks_band"
LID_VIEWS = {f"IMG_{i}" for i in range(7280, 7286)}


def real_views(exp):
    meta = json.loads((WORK / exp / "data_real/cameras.json").read_text())
    return [v for v in meta["views"] if v["split"] == "train"]


def prev_ply(exp, rnd):
    if rnd <= 1:
        return WORK / exp / "base/brush_7000.ply"
    d = WORK / exp / f"r{rnd - 1}"
    return sorted(d.glob("brush_*.ply"))[-1]


def choose_ref(o, K, R, t, reals, n=3000, rng=np.random.default_rng(0)):
    """Pick the real photo that sees most of what this pseudo view sees (render depth -> 3D -> project)."""
    a, d = o["alpha"], o["depth"]
    vv, uu = np.nonzero(a > 0.5)
    if len(uu) == 0:
        return None, 0.0
    s = rng.choice(len(uu), min(n, len(uu)), replace=False)
    pix = np.stack([uu[s] + 0.5, vv[s] + 0.5, np.ones(len(s))])
    X = (np.linalg.inv(R) @ (np.linalg.inv(K) @ pix * d[vv[s], uu[s]] - t[:, None])).T
    best, bs = None, -1
    for v in reals:
        Rr, tr, Kr = np.array(v["R"]), np.array(v["t"]), np.array(v["K"])
        pc = X @ Rr.T + tr
        uv = (pc @ Kr.T)[:, :2] / np.maximum(pc[:, 2:], 1e-6)
        inb = (pc[:, 2] > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < v["width"]) & (uv[:, 1] >= 0) & (uv[:, 1] < v["height"])
        score = inb.mean() * (0.5 + 0.5 * float(R[2] @ Rr[2]))
        if score > bs:
            best, bs = v, score
    return best, float(bs)


def cmd_export(a):
    from roomtwin.export_colmap import export
    hold = [h for h in a.holdout.split(",") if h]
    out, n, nt, nh = export(METHOD, WORK / a.exp / "data_real", holdout=hold, masks=str(MASKS), cloud="metric")
    print(out, n, nt, nh)


def cmd_base(a):
    ply, s = run_brush(WORK / a.exp / "data_real", WORK / a.exp / "base", a.steps, BASE_ARGS, timeout_min=a.timeout_min)
    (WORK / a.exp / "base/train_s.json").write_text(json.dumps(dict(steps=a.steps, train_s=s, args=BASE_ARGS)))
    print(ply, s)


def cmd_render(a):
    exp, rnd = a.exp, a.round
    src = Path(a.src) if a.src else prev_ply(exp, rnd)
    out = WORK / exp / f"pseudo_r{rnd}"
    for d in ("render", "mask", "ref"):
        (out / d).mkdir(parents=True, exist_ok=True)
    reals = real_views(exp)
    poses = []
    for tier in [int(x) for x in a.tiers.split(",")]:
        poses += pseudo_poses([dict(name=v["name"], R=v["R"], t=v["t"]) for v in reals], tier)
    r = Renderer(load_ply(src), a.device)
    long = a.res
    items = []
    t0 = time.time()
    for p in poses:
        R, t = np.asarray(p["R"]), np.asarray(p["t"])
        # coverage + reference choice on a small landscape render
        Ws, Hs = 256, 192
        o = r.render(photo_K(Ws, Hs), R, t, Ws, Hs)
        cov = float((o["alpha"] > 0.5).mean())
        ref, score = choose_ref(o, photo_K(Ws, Hs), R, t, reals)
        if cov < a.min_cov or ref is None or score < a.min_ref:
            print(f"skip {p['name']}: coverage {cov:.2f} ref {score:.2f}")
            continue
        W, H = (long, long * 3 // 4) if ref["width"] >= ref["height"] else (long * 3 // 4, long)
        K = photo_K(W, H)
        o = r.render(K, R, t, W, H)
        rgb = (np.clip(o["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)
        m = binary_erosion(o["alpha"] > 0.5, iterations=3)
        Image.fromarray(rgb).save(out / "render" / f"{p['name']}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(out / "mask" / f"{p['name']}.png")
        Image.open(WORK / exp / "data_real" / ref["image"]).convert("RGB").resize((W, H), Image.LANCZOS).save(
            out / "ref" / f"{p['name']}.png")
        items.append(dict(name=p["name"], tier=p["tier"], ref=ref["name"], ref_score=round(score, 3),
                          coverage=round(float(m.mean()), 3), K=K.tolist(), R=R.tolist(), t=t.tolist(), width=W, height=H))
        print(f"{p['name']}: cov {cov:.2f} ref {ref['name']} ({score:.2f})", flush=True)
    (out / "manifest.json").write_text(json.dumps(dict(src=str(src), items=items), indent=1))
    print(f"{len(items)}/{len(poses)} pseudo views rendered in {time.time() - t0:.0f} s -> {out}")


def cmd_fix(a):
    out = WORK / a.exp / f"pseudo_r{a.round}"
    cmd = [sys.executable, str(GPULOCK), "--", sys.executable, str(HERE / "fixer.py"), str(out / "manifest.json"),
           "--in", str(out / "render"), "--ref", str(out / "ref"), "--out", str(out / "fixed"), "--dtype", a.dtype]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def pseudo_items(exp, rounds, mask_mode):
    items = []
    for k in rounds:
        d = WORK / exp / f"pseudo_r{k}"
        for it in json.loads((d / "manifest.json").read_text())["items"]:
            img = d / "fixed" / f"{it['name']}.png"
            if not img.exists():
                continue
            items.append(dict(it, name=f"ps{k}_{it['name']}", image=img,
                              mask=(d / "mask" / f"{it['name']}.png") if mask_mode == "covered" else None))
    return items


def cmd_finetune(a, control=False):
    exp, rnd = a.exp, a.round
    if a.init:
        init = Path(a.init)
    elif control and rnd > 1:
        init = sorted((WORK / exp / f"ctrl{rnd - 1}").glob("brush_*.ply"))[-1]
    else:
        init = prev_ply(exp, rnd)
    rounds = [int(x) for x in a.rounds_used.split(",")] if a.rounds_used else list(range(1, rnd + 1))
    ps = [] if control else pseudo_items(exp, rounds, a.mask_mode)
    name = (f"ctrl{rnd}" if control else f"r{rnd}") + (a.suffix or "")
    data, n = build_dataset(WORK / exp / "data_real", WORK / exp / f"data_{name}", init, ps, a.real_repeat)
    print(f"{name}: {n} training images ({len(ps)} pseudo), init {init}")
    args = ["--max-splats", "600000", "--growth-stop-iter", str(a.growth_stop if a.growth_stop is not None else a.steps // 2),
            "--growth-grad-threshold", "0.0002"]
    ply, s = run_brush(data, WORK / exp / name, a.steps, args, timeout_min=a.timeout_min)
    (WORK / exp / name / "train_s.json").write_text(json.dumps(dict(
        steps=a.steps, train_s=s, args=args, init=str(init), n_images=n, n_pseudo=len(ps), rounds=rounds,
        real_repeat=a.real_repeat, mask_mode=a.mask_mode)))
    print(ply, s)


def cmd_eval(a):
    sys.path.insert(0, str(ROOT / "methods/splat"))
    from evaluate import evaluate, lens_K, to_u8
    import torch, lpips
    exp = a.exp
    out = WORK / exp / "eval" / a.tag
    res = evaluate(a.ply, WORK / exp / "data_real", out, scale=0.5, device=a.device, novel=True, lid_views=LID_VIEWS)
    # LPIPS (AlexNet, the standard NVS setting) on the saved render|photo pairs (re-rendered, not from the jpg)
    meta = json.loads((WORK / exp / "data_real/cameras.json").read_text())
    r = Renderer(load_ply(a.ply), a.device)
    net = lpips.LPIPS(net="alex", verbose=False)
    for c in meta["views"]:
        W, H = round(c["width"] * 0.5), round(c["height"] * 0.5)
        K = np.array(c["K"]); K[0] *= W / c["width"]; K[1] *= H / c["height"]
        o = r.render(K, c["R"], c["t"], W, H, return_depth=False)
        gt = np.asarray(Image.open(WORK / exp / "data_real" / c["image"]).convert("RGB").resize((W, H), Image.LANCZOS)) / 255.0
        T = lambda x: torch.as_tensor(x, dtype=torch.float32).permute(2, 0, 1)[None] * 2 - 1
        with torch.no_grad():
            res["views"][c["name"]]["lpips"] = float(net(T(o["rgb"]), T(gt)).item())
    for split in ("train", "holdout"):
        vs = [v for v in res["views"].values() if v["split"] == split]
        if vs:
            res[split]["lpips"] = float(np.mean([v["lpips"] for v in vs]))
    W, H = 1280, 720
    K = lens_K(W, H)
    for nm, cam in EVAL_EXTRA.items():
        R, t = look_at(cam["eye"], cam["target"])
        o = r.render(K, R, t, W, H, return_depth=False)
        Image.fromarray(to_u8(o["rgb"])).save(out / f"novel_{nm}.png")
        res["novel"][nm] = dict(eye=cam["eye"], target=cam["target"], coverage=float((o["alpha"] > 0.5).mean()), extra=True)
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    h, tr = res.get("holdout", {}), res["train"]
    print(f"[{a.tag}] splats {res['n_splats']} train {tr['psnr']:.2f}/{tr['ssim']:.3f}/{tr['lpips']:.3f} "
          f"holdout {h.get('psnr', float('nan')):.2f}/{h.get('ssim', float('nan')):.3f}/{h.get('lpips', float('nan')):.3f} "
          f"lid(render) {res['lid_height_m_median']} splat-scale {res['splat_scale']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp")
    ap.add_argument("stage", choices=["export", "base", "render", "fix", "finetune", "control", "eval"])
    ap.add_argument("--holdout", default="IMG_7285")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--timeout-min", type=float, default=24)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--tiers", default="1")
    ap.add_argument("--src")
    ap.add_argument("--init")
    ap.add_argument("--res", type=int, default=768, help="long side of pseudo views (4:3)")
    ap.add_argument("--min-cov", type=float, default=0.6)
    ap.add_argument("--min-ref", type=float, default=0.3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--real-repeat", type=int, default=2)
    ap.add_argument("--rounds-used", default="")
    ap.add_argument("--mask-mode", default="covered", choices=["covered", "none"])
    ap.add_argument("--growth-stop", type=int)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--ply")
    ap.add_argument("--tag")
    a = ap.parse_args(argv)
    (WORK / a.exp).mkdir(parents=True, exist_ok=True)
    {"export": cmd_export, "base": cmd_base, "render": cmd_render, "fix": cmd_fix, "eval": cmd_eval,
     "finetune": cmd_finetune, "control": lambda a: cmd_finetune(a, control=True)}[a.stage](a)


if __name__ == "__main__":
    main()
