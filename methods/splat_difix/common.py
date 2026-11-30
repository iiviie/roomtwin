"""Shared helpers for the Difix3D+-style generative cleanup of a roomtwin splat (methods/splat_difix).

- run_brush(): Brush 0.3.0 (Metal) on a COLMAP dataset, under roomtwin/gpulock.py, with a wall-clock timeout.
  If the dataset contains `init.ply`, Brush starts from those splats (CHANGELOG: "Always use init.ply as the init
  for the training if it exists") -> used to finetune a trained splat with extra pseudo views.
- build_dataset(): real export (+ k duplicates of every real photo = loss weight, Brush cannot weight images)
  + pseudo views (cleaned renders, own PINHOLE camera, mask = covered pixels only) + init.ply.
- pseudo_poses() / EVAL_EXTRA: metric-frame camera poses (metres, floor y=0, +y up, OpenCV world->camera R, t).
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "methods/splat"))
from roomtwin.export_colmap import rotmat_to_qvec  # noqa: E402
from gsrender import look_at  # noqa: E402

BRUSH = ROOT / "third_party/brush/brush-app-aarch64-apple-darwin/brush_app"
GPULOCK = ROOT / "roomtwin/gpulock.py"
# the published recipe (docs/splats.md, final_all13)
BASE_ARGS = ["--max-splats", "600000", "--growth-stop-iter", "3500", "--growth-grad-threshold", "0.0002"]

# 4 extra evaluation viewpoints (NOT used as pseudo views -> they test generalisation of the cleanup)
EVAL_EXTRA = {
    "wardrobe_side_to_desk": dict(eye=(-1.40, 1.35, 0.30), target=(-0.27, 0.95, -1.75)),
    "mattress_to_wardrobe":  dict(eye=(1.70, 1.30, -0.70), target=(-2.40, 1.00, -0.10)),
    "low_centre_to_desk":    dict(eye=(0.45, 1.20, -0.05), target=(-0.50, 0.90, -1.90)),
    "high_corner_to_window": dict(eye=(1.20, 1.60, 0.70), target=(-2.40, 1.20, -1.10)),
}


def run_brush(data, out_dir, steps, args=(), timeout_min=24, log_name="brush.log"):
    """Train with Brush; returns (ply path, seconds after lock acquisition)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(GPULOCK), "--", str(BRUSH), str(data), "--total-steps", str(steps),
           "--export-every", str(steps), "--eval-every", str(10 ** 9), "--export-path", str(out_dir),
           "--export-name", "brush_{iter}.ply", *map(str, args)]
    print(" ".join(cmd), flush=True)
    log = out_dir / log_name
    t_acq = None
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(5)
            if t_acq is None and "[gpulock] acquired" in log.read_text(errors="ignore"):
                t_acq = time.time()
            if t_acq and time.time() - t_acq > timeout_min * 60:
                p.terminate(); p.wait(30); print("brush timeout -> terminated", flush=True); break
    ply = out_dir / f"brush_{steps}.ply"
    if not ply.exists():
        raise SystemExit(f"brush produced no {ply.name}; see {log}")
    return ply, round(time.time() - (t_acq or time.time()), 1)


def cam_centre(R, t):
    return -np.asarray(R).T @ np.asarray(t)


def _link(src, dst):
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.link(src, dst) if Path(src).stat().st_dev == dst.parent.stat().st_dev else shutil.copyfile(src, dst)


def build_dataset(real_export, out, init_ply=None, pseudo=(), real_repeat=1):
    """real_export: an export_colmap dir (images/, masks/, sparse/0, cameras.json). pseudo: list of dicts
    {name, image (path, RGB), mask (path, L, white=train) or None, K, R, t, width, height}."""
    real_export, out = Path(real_export), Path(out)
    if out.exists():
        shutil.rmtree(out)
    for d in ("images", "masks", "sparse/0"):
        (out / d).mkdir(parents=True)
    meta = json.loads((real_export / "cameras.json").read_text())
    cams, imgs, i = [], [], 0

    def add(name, img_src, mask_src, K, R, t, W, H):
        nonlocal i
        i += 1
        ext = Path(img_src).suffix
        _link(img_src, out / "images" / f"{name}{ext}")
        if mask_src is not None:
            _link(mask_src, out / "masks" / f"{name}.png")
        q = rotmat_to_qvec(R)
        cams.append(f"{i} PINHOLE {W} {H} {K[0][0]:.6f} {K[1][1]:.6f} {K[0][2]:.6f} {K[1][2]:.6f}")
        imgs.append(f"{i} {' '.join(f'{x:.12f}' for x in q)} {' '.join(f'{x:.12f}' for x in t)} {i} {name}{ext}\n")

    for v in meta["views"]:
        if v["split"] != "train":
            continue
        m = real_export / "masks" / f"{v['name']}.png"
        for r in range(real_repeat):
            add(v["name"] if r == 0 else f"{v['name']}_rep{r}", real_export / v["image"], m if m.exists() else None,
                v["K"], np.array(v["R"]), np.array(v["t"]), v["width"], v["height"])
    for p in pseudo:
        add(p["name"], p["image"], p.get("mask"), p["K"], np.array(p["R"]), np.array(p["t"]), p["width"], p["height"])
    if not any((out / "masks").iterdir()):
        (out / "masks").rmdir()
    (out / "sparse/0/cameras.txt").write_text("# Camera list\n" + "\n".join(cams) + "\n")
    (out / "sparse/0/images.txt").write_text("# Image list\n" + "".join(f"{l}\n" for l in imgs))
    shutil.copyfile(real_export / "sparse/0/points3D.txt", out / "sparse/0/points3D.txt")
    if init_ply is not None:
        shutil.copyfile(init_ply, out / "init.ply")
    return out, i


def photo_K(W, H):
    """iPhone 16 main lens (26 mm-equiv, 4:3) intrinsics at W x H (same f/longside as the 1x photos)."""
    f = 4291.0 / 5712.0 * max(W, H)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def slerp_R(R0, R1, s):
    """Rotation interpolation via axis-angle of R1 R0^T."""
    Rd = R1 @ R0.T
    ang = np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return R0
    ax = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / (2 * np.sin(ang))
    a = ang * s
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx) @ R0


def level(R):
    """Remove camera roll (keep forward direction, make image x horizontal) -> how a person holds a recording cam."""
    f = R[2]
    x = np.cross(f, [0, 1, 0]); x /= np.linalg.norm(x)
    y = np.cross(f, x)
    return np.stack([x, y, f])


def pseudo_poses(real_cams, tier):
    """real_cams: list of {name, R, t} (training views only). Returns list of {name, R, t, tier}.
    tier 1 (near): midpoints between pairs of photos that look at the same area (centres < 1.6 m apart, view
      directions < 60 deg apart) + each photo shifted 0.3 m sideways / lowered to 1.4 m.
    tier 2 (far): recording-camera heights (1.2-1.6 m) around the free floor in the room centre, looking at the
      walls every 30 deg, + the 4 named preview viewpoints (methods/splat/evaluate.py NOVEL)."""
    out = []
    if tier == 1:
        for a in range(len(real_cams)):
            for b in range(a + 1, len(real_cams)):
                A, B = real_cams[a], real_cams[b]
                Ra, Rb = np.array(A["R"]), np.array(B["R"])
                Ca, Cb = cam_centre(Ra, A["t"]), cam_centre(Rb, B["t"])
                ang = np.degrees(np.arccos(np.clip(Ra[2] @ Rb[2], -1, 1)))
                if np.linalg.norm(Ca - Cb) < 1.6 and ang < 60 and np.linalg.norm(Ca - Cb) > 0.15:
                    R = level(slerp_R(Ra, Rb, 0.5)); C = 0.5 * (Ca + Cb)
                    out.append(dict(name=f"mid_{A['name'][-4:]}_{B['name'][-4:]}", R=R, t=-R @ C))
        for A in real_cams:
            C = cam_centre(np.array(A["R"]), A["t"]); R = level(np.array(A["R"]))
            for k, d in (("L", -0.3), ("R", 0.3)):
                Cn = C + d * R[0]
                out.append(dict(name=f"shift{k}_{A['name'][-4:]}", R=R, t=-R @ Cn))
            if C[1] > 1.6:
                Cn = C.copy(); Cn[1] = 1.4
                out.append(dict(name=f"low_{A['name'][-4:]}", R=R, t=-R @ Cn))
    elif tier == 2:
        from evaluate import NOVEL
        for nm, c in NOVEL.items():
            R, t = look_at(c["eye"], c["target"])
            out.append(dict(name=f"prev_{nm}", R=R, t=t))
        centres = [(0.3, -0.2), (-0.4, -0.4), (0.9, 0.3)]
        for ci, (x, z) in enumerate(centres):
            for hi, h in enumerate((1.2, 1.6) if ci == 0 else (1.4,)):
                for yaw in range(0, 360, 30):
                    d = np.array([np.cos(np.radians(yaw)), -0.25, np.sin(np.radians(yaw))])
                    R, t = look_at((x, h, z), np.array((x, h, z)) + d)
                    out.append(dict(name=f"ring{ci}{hi}_{yaw:03d}", R=R, t=t))
    for o in out:
        o["tier"] = tier
    return out
