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
    """Runs the fixer in chunks of --chunk images, each under its own gpulock acquisition (lets other jobs
    interleave; the fixer skips outputs that already exist, so it is resumable)."""
    out = WORK / a.exp / f"pseudo_r{a.round}"
    n = len(json.loads((out / "manifest.json").read_text())["items"])
    while len(list((out / "fixed").glob("*.png"))) < n if (out / "fixed").exists() else True:
        before = len(list((out / "fixed").glob("*.png"))) if (out / "fixed").exists() else 0
        cmd = [sys.executable, str(GPULOCK), "--", sys.executable, str(HERE / "fixer.py"), str(out / "manifest.json"),
               "--in", str(out / "render"), "--ref", str(out / "ref"), "--out", str(out / "fixed"), "--dtype", a.dtype,
               "--max-items", str(a.chunk)]
        print(" ".join(cmd), flush=True)
        if subprocess.call(cmd) != 0 or len(list((out / "fixed").glob("*.png"))) == before:
            sys.exit("fixer failed / made no progress")


def cmd_postfix(a):
    """Difix as a pure 2D post-process on an eval's 8 novel 1280x720 renders (not 3D-consistent; comparison only):
    eval/<tag>/postfix/{render,ref,fixed}; the diffusion runs at --long (default 1024 -> 1024x576)."""
    from evaluate import NOVEL, lens_K
    ev = WORK / a.exp / "eval" / a.tag
    out = ev / "postfix"
    for d in ("render", "ref"):
        (out / d).mkdir(parents=True, exist_ok=True)
    reals = real_views(a.exp)
    r = Renderer(load_ply(a.ply), "cpu")
    items = []
    for nm, cam in {**NOVEL, **EVAL_EXTRA}.items():
        R, t = look_at(cam["eye"], cam["target"])
        o = r.render(lens_K(256, 144), R, t, 256, 144)
        ref, score = choose_ref(o, lens_K(256, 144), R, t, reals)
        im = Image.open(ev / f"novel_{nm}.png").convert("RGB")
        im.save(out / "render" / f"{nm}.png")
        ph = Image.open(WORK / a.exp / "data_real" / ref["image"]).convert("RGB")
        # centre-crop the photo to 16:9 so the reference is not distorted
        W, H = ph.size; h = round(W * 9 / 16)
        if h <= H:
            ph = ph.crop((0, (H - h) // 2, W, (H - h) // 2 + h))
        ph.resize(im.size, Image.LANCZOS).save(out / "ref" / f"{nm}.png")
        items.append(dict(name=nm, ref=ref["name"], ref_score=round(score, 3)))
    (out / "manifest.json").write_text(json.dumps(dict(src=str(a.ply), items=items), indent=1))
    cmd = [sys.executable, str(GPULOCK), "--", sys.executable, str(HERE / "fixer.py"), str(out / "manifest.json"),
           "--in", str(out / "render"), "--ref", str(out / "ref"), "--out", str(out / "fixed"), "--dtype", a.dtype,
           "--long", str(a.res)]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def cmd_holdfix(a):
    """Difix post-process on the held-out view(s): render at 768 px long side, fix (ref = best training photo),
    then PSNR / SSIM / LPIPS of render vs photo and fixed vs photo -> eval/<tag>/holdfix/metrics.json."""
    import torch, lpips
    from gsrender import psnr, ssim
    meta = json.loads((WORK / a.exp / "data_real/cameras.json").read_text())
    reals = [v for v in meta["views"] if v["split"] == "train"]
    out = WORK / a.exp / "eval" / a.tag / "holdfix"
    for d in ("render", "ref", "gt"):
        (out / d).mkdir(parents=True, exist_ok=True)
    r = Renderer(load_ply(a.ply), "cpu")
    items = []
    for c in [v for v in meta["views"] if v["split"] == "holdout"]:
        sc = 768 / max(c["width"], c["height"])
        W, H = round(c["width"] * sc), round(c["height"] * sc)
        K = np.array(c["K"]); K[0] *= W / c["width"]; K[1] *= H / c["height"]
        R, t = np.array(c["R"]), np.array(c["t"])
        o = r.render(K, R, t, W, H)
        ref, score = choose_ref(o, K, R, t, reals)
        Image.fromarray((np.clip(o["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / "render" / f"{c['name']}.png")
        Image.open(WORK / a.exp / "data_real" / ref["image"]).convert("RGB").resize((W, H), Image.LANCZOS).save(out / "ref" / f"{c['name']}.png")
        Image.open(WORK / a.exp / "data_real" / c["image"]).convert("RGB").resize((W, H), Image.LANCZOS).save(out / "gt" / f"{c['name']}.png")
        items.append(dict(name=c["name"], ref=ref["name"]))
    (out / "manifest.json").write_text(json.dumps(dict(src=str(a.ply), items=items), indent=1))
    cmd = [sys.executable, str(GPULOCK), "--", sys.executable, str(HERE / "fixer.py"), str(out / "manifest.json"),
           "--in", str(out / "render"), "--ref", str(out / "ref"), "--out", str(out / "fixed"), "--dtype", a.dtype]
    if subprocess.call(cmd) != 0:
        sys.exit("fixer failed")
    net = lpips.LPIPS(net="alex", verbose=False)
    T = lambda x: torch.as_tensor(x, dtype=torch.float32).permute(2, 0, 1)[None] * 2 - 1
    res = {}
    for it in items:
        n = it["name"]
        gt = np.asarray(Image.open(out / "gt" / f"{n}.png")) / 255.0
        res[n] = {}
        for k in ("render", "fixed"):
            x = np.asarray(Image.open(out / k / f"{n}.png").convert("RGB")) / 255.0
            with torch.no_grad():
                res[n][k] = dict(psnr=psnr(x, gt), ssim=ssim(x, gt), lpips=float(net(T(x), T(gt))))
        res[n]["ref"] = it["ref"]
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def score_fixed(d):
    """Per pseudo view: LPIPS(render, fixed) = how much Difix changed it, and the render's mean horizontal
    gradient (featureless renders = camera inside a floater / against a blurry blob -> Difix invents content)."""
    import torch, lpips
    sc_path = d / "scores.json"
    sc = json.loads(sc_path.read_text()) if sc_path.exists() else {}
    net = None
    T = lambda x: torch.as_tensor(x, dtype=torch.float32).permute(2, 0, 1)[None] * 2 - 1
    for it in json.loads((d / "manifest.json").read_text())["items"]:
        n = it["name"]
        if n in sc or not (d / "fixed" / f"{n}.png").exists():
            continue
        net = net or lpips.LPIPS(net="alex", verbose=False)
        a = np.asarray(Image.open(d / "render" / f"{n}.png").convert("RGB")) / 255.0
        b = np.asarray(Image.open(d / "fixed" / f"{n}.png").convert("RGB")) / 255.0
        with torch.no_grad():
            sc[n] = dict(lpips_change=round(float(net(T(a), T(b))), 4),
                         render_grad=round(float(np.abs(np.diff(a.mean(2), axis=1)).mean()), 5))
    sc_path.write_text(json.dumps(sc, indent=1))
    return sc


def pseudo_items(exp, rounds, mask_mode, max_change=0.3, min_grad=0.005):
    items = []
    for k in rounds:
        d = WORK / exp / f"pseudo_r{k}"
        sc = score_fixed(d)
        for it in json.loads((d / "manifest.json").read_text())["items"]:
            img = d / "fixed" / f"{it['name']}.png"
            if not img.exists():
                continue
            s_ = sc[it["name"]]
            if s_["lpips_change"] > max_change or s_["render_grad"] < min_grad:
                print(f"drop {it['name']}: {s_}")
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
    ps = [] if control else pseudo_items(exp, rounds, a.mask_mode, a.max_change)
    name = (f"ctrl{rnd}" if control else f"r{rnd}") + (a.suffix or "")
    data, n = build_dataset(WORK / exp / "data_real", WORK / exp / f"data_{name}", init, ps, a.real_repeat)
    print(f"{name}: {n} training images ({len(ps)} pseudo), init {init}")
    args = ["--max-splats", "600000", "--growth-stop-iter", str(a.growth_stop if a.growth_stop is not None else a.steps // 2),
            "--growth-grad-threshold", "0.0002"]
    ply, s = run_brush(data, WORK / exp / name, a.steps, args, timeout_min=a.timeout_min)
    (WORK / exp / name / "train_s.json").write_text(json.dumps(dict(
        steps=a.steps, train_s=s, args=args, init=str(init), n_images=n, n_pseudo=len(ps), rounds=rounds,
        real_repeat=a.real_repeat, mask_mode=a.mask_mode, max_change=a.max_change,
        pseudo=[p["name"] for p in ps])))
    print(ply, s)


def cmd_publish(a):
    """-> outputs/room1/best/splat_difix/ with the same layout as best/splat (methods/splat/report.py publish):
    scene.ply (needle-pruned), scene_raw.ply, scene.splat (SH0), stats.json, preview_*.png (4 named views)."""
    import shutil
    from carve import needle_mask
    from convert import to_splat
    from gsrender import save_ply, subset
    from evaluate import evaluate
    dst = METHOD / "splat_difix"
    dst.mkdir(exist_ok=True)
    g = load_ply(a.ply)
    keep, info = needle_mask(g)
    save_ply(dst / "scene.ply", subset(g, keep))
    shutil.copyfile(a.ply, dst / "scene_raw.ply")
    data, n = to_splat(load_ply(dst / "scene.ply"), min_opacity=0.02)
    (dst / "scene.splat").write_bytes(data)
    ev = evaluate(dst / "scene.ply", WORK / a.exp / "data_real", dst / "eval", device="cpu", novel=True,
                  save_imgs=False, lid_views=LID_VIEWS)
    for p in (dst / "eval").glob("novel_*.png"):
        shutil.copyfile(p, dst / f"preview_{p.stem[6:]}.png")
    hist = []
    d = Path(a.ply).parent
    while (d / "train_s.json").exists():
        t = json.loads((d / "train_s.json").read_text())
        hist.insert(0, dict(stage=d.name, **{k: t.get(k) for k in ("steps", "train_s", "args", "n_images", "n_pseudo",
                                                                    "rounds", "real_repeat", "max_change")}))
        d = Path(t["init"]).parent if t.get("init") else None
        if d is None or d == Path(a.ply).parent:
            break
    stats = dict(
        source=str(a.ply), exp=a.exp, method="Difix3D+-style pseudo-view finetuning (docs/splat_difix.md)",
        fixer="nvidia/difix_ref @ d4830559 (NVIDIA License, non-commercial) via third_party/Difix3D pipeline, fp16 MPS",
        trainer="brush 0.3.0 (prebuilt aarch64-apple-darwin, wgpu/Metal), finetuned via init.ply",
        frame="metric: metres, floor y=0, +y up (same as metric.ply / cams.json)", post="needles", needles=info,
        format=dict(ply="standard 3DGS PLY (INRIA layout: f_dc, f_rest SH3, opacity logit, log scales, rot wxyz)",
                    splat=f"antimatter15 .splat, SH0, {n} splats with opacity >= 0.02"),
        files={f.name: f.stat().st_size for f in sorted(dst.glob("scene*"))}, n_splats=ev["n_splats"],
        training=hist,
        metrics=dict(train=ev.get("train"), holdout=ev.get("holdout"),
                     per_view={k: {kk: v[kk] for kk in ("split", "psnr", "ssim")} for k, v in ev["views"].items()}),
        lid_height_m=ev["lid_height_m_median"], splat_scale=ev.get("splat_scale"), novel_views=ev.get("novel"))
    (dst / "stats.json").write_text(json.dumps(stats, indent=1))
    print(dst, json.dumps({k: stats[k] for k in ("n_splats", "lid_height_m", "files")}))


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
    ap.add_argument("stage", choices=["export", "base", "render", "fix", "finetune", "control", "eval", "postfix", "holdfix", "publish"])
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
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--chunk", type=int, default=16, help="fix: images per gpulock acquisition")
    ap.add_argument("--real-repeat", type=int, default=2)
    ap.add_argument("--rounds-used", default="")
    ap.add_argument("--mask-mode", default="covered", choices=["covered", "none"])
    ap.add_argument("--growth-stop", type=int)
    ap.add_argument("--max-change", type=float, default=0.3, help="drop pseudo views Difix changed more (LPIPS)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--ply")
    ap.add_argument("--tag")
    a = ap.parse_args(argv)
    (WORK / a.exp).mkdir(parents=True, exist_ok=True)
    {"export": cmd_export, "base": cmd_base, "render": cmd_render, "fix": cmd_fix, "eval": cmd_eval, "postfix": cmd_postfix, "holdfix": cmd_holdfix, "publish": cmd_publish,
     "finetune": cmd_finetune, "control": lambda a: cmd_finetune(a, control=True)}[a.stage](a)


if __name__ == "__main__":
    main()
