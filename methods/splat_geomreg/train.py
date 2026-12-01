"""Geometry-regularised sparse-view Gaussian splatting on Apple Silicon (PyTorch MPS, metalsplat Metal kernels).

python methods/splat_geomreg/train.py --data <colmap export dir> --priors <priors dir> --out <run dir>
       [--model 3dgs|2dgs] [--init metric|prior|prior+shell] [--steps 5000] [--scale 0.5] [--masks DIR]
       [--l-depth 0.1] [--l-normal 0.05] [--l-free 1.0] [--l-flat 0] [--l-aniso 0.01] [--l-dist 0] [--exposure]
       [--stop-at N]  (train up to step N, checkpoint, exit; re-run the same command to resume)

Data: the COLMAP-style export of roomtwin.export_colmap (cameras.json + images/ [+ holdout/]), i.e. the very same
metric cameras / photos / init cloud Brush trains on (methods/splat/train.py), so results are comparable.
Priors (methods/splat_geomreg/priors.py): per-view metric depth = MoGe-2 aligned to MASt3R by the fusion stage,
normals from that depth.  Rasteriser: metalsplat (third_party/metalsplat, MIT, Metal kernels compiled at runtime by
torch.mps.compile_shader) -- 3DGS (EWA) or 2DGS (surfels, exact ray-splat depth + normals).

Losses (all masked by the training mask, e.g. IMG_7293's far band):
  photo   (1-0.2) L1 + 0.2 D-SSIM                                         (3DGS default)
  depth   |log D_render - log D_prior|  on prior-valid px with alpha > 0.5  (D_render = expected depth)
  normal  1 - <n_render, n_prior>; 2DGS: n_render = composited surfel normal; 3DGS: normal of the rendered depth
  free    free-space carving: every gaussian whose centre lies in front of the prior surface (min-filtered prior
          depth at its projection, margin 4 % + 3 cm) pays opacity x projected area / image area
  flat    3DGS only: smallest scale / largest scale (pushes ellipsoids to discs, PGSR/2DGS-like)
  aniso   max(0, longest/middle axis - 6) (the needle criterion of methods/splat/carve.py)
  dist    2DGS depth-distortion (Mip-NeRF 360 / 2DGS)
  exposure: optional per-photo colour gain+bias (3+3 params) applied to the render before the photo loss.
Output: <out>/scene.ply (standard INRIA 3DGS PLY; 2DGS surfels get a tiny third scale), ckpt.pt, train.json.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/metalsplat/src"))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "methods/splat"))
from metalsplat import Camera, GaussianModel, Gaussian2DModel, render, render_2dgs  # noqa: E402
from metalsplat.camera import camera_extent  # noqa: E402
from metalsplat.densify import densify_and_prune, reset_opacity, prune_low_opacity  # noqa: E402
from metalsplat.densify2dgs import densify_and_prune_2dgs  # noqa: E402
from metalsplat.losses import ssim as ms_ssim, distortion_loss, normal_consistency_loss  # noqa: E402
from metalsplat.optim import SparseAdam, sh_lr_scale  # noqa: E402
from metalsplat.training import GaussianTrainingState  # noqa: E402
from gsrender import save_ply as gs_save_ply  # noqa: E402

DEV = "mps"
SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- data
def load_data(a):
    meta = json.loads((Path(a.data) / "cameras.json").read_text())
    views = []
    for c in meta["views"]:
        if c["split"] != "train":
            continue
        W, H = round(c["width"] * a.scale), round(c["height"] * a.scale)
        K = np.array(c["K"], float); K[0] *= W / c["width"]; K[1] *= H / c["height"]
        img = Image.open(Path(a.data) / c["image"]).convert("RGB").resize((W, H), Image.LANCZOS)
        rgb = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32)
        mask = torch.ones(H, W)
        if a.masks and (Path(a.masks) / f"{c['name']}.png").exists():
            m = Image.open(Path(a.masks) / f"{c['name']}.png").convert("L").resize((W, H), Image.NEAREST)
            mask = torch.tensor(np.asarray(m) > 127, dtype=torch.float32)
        R = np.array(c["R"], float); t = np.array(c["t"], float)
        v = dict(name=c["name"], W=W, H=H, K=K, R=R, t=t, rgb=rgb.to(DEV), mask=mask.to(DEV),
                 cam=Camera(torch.tensor(R, dtype=torch.float32), torch.tensor(t, dtype=torch.float32),
                            float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), W, H).to(DEV))
        pp = Path(a.priors) / f"{c['name']}.npz" if a.priors else None
        if pp is not None and pp.exists():
            z = np.load(pp)
            assert np.abs(z["R"] - R).max() < 1e-4 and np.abs(z["t"] - t).max() < 1e-3, f"prior pose mismatch {c['name']}"
            D = torch.tensor(z["depth"])[None, None]
            ok = torch.tensor(z["valid"] & z["keep"] if a.prior_keep else z["valid"], dtype=torch.float32)[None, None]
            Nw = torch.tensor(z["normal"]).permute(2, 0, 1)[None]
            D = F.interpolate(D, (H, W), mode="nearest")[0, 0]
            ok = F.interpolate(ok, (H, W), mode="nearest")[0, 0] > 0.5
            Nw = F.interpolate(Nw, (H, W), mode="nearest")
            Nw = F.avg_pool2d(Nw, 5, 1, 2)                                     # light smoothing of the prior normal
            Nw = F.normalize(Nw[0].permute(1, 2, 0), dim=-1)
            ok &= (D > 0.05)
            # min-filtered prior depth for the free-space test (thin objects at depth edges are not carved)
            Dfill = torch.where(ok, D, torch.full_like(D, 1e3))
            Dmin = -F.max_pool2d(-Dfill[None, None], 2 * a.free_win + 1, 1, a.free_win)[0, 0]
            okmin = F.max_pool2d((~ok).float()[None, None], 2 * a.free_win + 1, 1, a.free_win)[0, 0] < 0.5
            v.update(D=D.to(DEV), Dok=(ok.float() * mask).to(DEV) > 0.5, N=Nw.to(DEV),
                     Dmin=Dmin.to(DEV), Dminok=(okmin.float() * mask).to(DEV) > 0.5)
        views.append(v)
    return meta, views


# ----------------------------------------------------------------------------- init clouds
def read_points3d(path):
    P = np.loadtxt(path, comments="#", usecols=range(7))
    return P[:, 1:4].astype(np.float32), (P[:, 4:7] / 255).astype(np.float32)


def prior_points(views, voxel, max_points, rng):
    """Unproject every training view's aligned prior depth (prior-valid & mask), voxel-average at `voxel` m."""
    Ps, Cs, Ns = [], [], []
    for v in views:
        if "D" not in v:
            continue
        D, ok = v["D"].cpu().numpy(), v["Dok"].cpu().numpy()
        H, W = D.shape
        u, w_ = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        K, R, t = v["K"], v["R"], v["t"]
        x = (u - K[0, 2]) / K[0, 0] * D; y = (w_ - K[1, 2]) / K[1, 1] * D
        Xc = np.stack([x, y, D], -1)[ok]
        Ps.append((Xc - t) @ R); Cs.append(v["rgb"].cpu().numpy()[ok]); Ns.append(v["N"].cpu().numpy()[ok])
    P = np.concatenate(Ps); C = np.concatenate(Cs); Nn = np.concatenate(Ns)
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    Pm = np.zeros((cnt.size, 3)); Cm = np.zeros((cnt.size, 3)); Nm = np.zeros((cnt.size, 3))
    np.add.at(Pm, inv, P); np.add.at(Cm, inv, C); np.add.at(Nm, inv, Nn)
    Pm /= cnt[:, None]; Cm /= cnt[:, None]
    Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-8)
    if len(Pm) > max_points:
        sel = rng.choice(len(Pm), max_points, replace=False)
        Pm, Cm, Nm = Pm[sel], Cm[sel], Nm[sel]
    return Pm.astype(np.float32), Cm.astype(np.float32), Nm.astype(np.float32)


def shell_fill(views, shell_json, spacing, rng):
    """Points on the planar room shell (walls/floor/ceiling) that NO training photo observed (and none sees
    through): they fill the black holes of never-photographed surfaces with that plane's median photo colour.
    Returns P, C, N (plane normals, pointing into the room)."""
    s = json.loads(Path(shell_json).read_text())
    poly = np.array(s["polygon_xz"]); Hc = float(s["H"])
    planes = []
    # walls: polygon edges extruded floor..ceiling
    ctr = poly.mean(0)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        L = np.linalg.norm(b - a)
        ss, yy = np.meshgrid(np.arange(spacing / 2, L, spacing), np.arange(spacing / 2, Hc, spacing))
        xz = a + (b - a) * (ss.ravel() / L)[:, None]
        P = np.stack([xz[:, 0], yy.ravel(), xz[:, 1]], 1)
        d = (b - a) / L; n = np.array([-d[1], 0, d[0]])
        if np.dot(np.array([ctr[0] - a[0], 0, ctr[1] - a[1]]), n) < 0:
            n = -n
        planes.append((f"wall{i}", P, n))
    # floor + ceiling: polygon interior grid
    from matplotlib.path import Path as MPath
    lo, hi = poly.min(0), poly.max(0)
    gx, gz = np.meshgrid(np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing))
    g = np.stack([gx.ravel(), gz.ravel()], 1)
    g = g[MPath(poly).contains_points(g)]
    planes.append(("floor", np.stack([g[:, 0], np.full(len(g), 0.0), g[:, 1]], 1), np.array([0, 1.0, 0])))
    planes.append(("ceiling", np.stack([g[:, 0], np.full(len(g), Hc), g[:, 1]], 1), np.array([0, -1.0, 0])))
    outP, outC, outN, info = [], [], [], {}
    for name, P, n in planes:
        seen = np.zeros(len(P), bool); thru = np.zeros(len(P), bool)
        cols = [[] for _ in range(1)]
        colsum = np.zeros((len(P), 3)); colcnt = np.zeros(len(P))
        for v in views:
            if "D" not in v:
                continue
            D, ok = v["D"].cpu().numpy(), v["Dok"].cpu().numpy()
            H, W = D.shape
            Xc = P @ v["R"].T + v["t"]
            z = Xc[:, 2]
            zz = np.maximum(z, 1e-6)
            u = v["K"][0, 0] * Xc[:, 0] / zz + v["K"][0, 2]; w_ = v["K"][1, 1] * Xc[:, 1] / zz + v["K"][1, 2]
            inside = (z > 0.1) & (u >= 0) & (u < W) & (w_ >= 0) & (w_ < H)
            ui, vi = np.clip(u.astype(int), 0, W - 1), np.clip(w_.astype(int), 0, H - 1)
            d = D[vi, ui]; o = ok[vi, ui] & inside
            marg = 0.05 + 0.03 * z
            on = o & (np.abs(z - d) < marg)
            th = o & (d > z + marg)
            seen |= on; thru |= th
            colsum[on] += v["rgb"].cpu().numpy()[vi[on], ui[on]]; colcnt[on] += 1
        # never put a fill disc right in front of a camera (IMG_7281 stands in the door-wall line: the disc
        # sat inside the near plane during training, was never optimised and blocked the whole photo)
        cams = np.array([-v["R"].T @ v["t"] for v in views])
        near_cam = np.linalg.norm(P[:, None] - cams[None], axis=-1).min(1) < 0.6
        fill = ~seen & ~thru & ~near_cam
        med = np.median(colsum[colcnt > 0] / colcnt[colcnt > 0, None], 0) if (colcnt > 0).sum() > 50 else np.array([0.6, 0.6, 0.6])
        info[name] = dict(n=int(len(P)), seen=float(seen.mean()), thru=float(thru.mean()), fill=int(fill.sum()),
                          colour=med.round(3).tolist())
        outP.append(P[fill]); outC.append(np.tile(med, (fill.sum(), 1))); outN.append(np.tile(n, (fill.sum(), 1)))
    return (np.concatenate(outP).astype(np.float32), np.concatenate(outC).astype(np.float32),
            np.concatenate(outN).astype(np.float32), info)


def quat_from_normal(n):
    """Quaternion (w,x,y,z) whose rotation maps +z to n (so column 2 = normal)."""
    n = np.asarray(n, np.float64)
    d = n[:, 2]
    q = np.stack([1 + d, -n[:, 1], n[:, 0], np.zeros(len(n))], 1)      # w = 1 + z.n, xyz = z x n
    flip = d < -0.999999
    q[flip] = [0, 1.0, 0, 0]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def nn_spacing(P, k=4, sample=20000, rng=None):
    from scipy.spatial import cKDTree
    tr = cKDTree(P)
    idx = (rng or np.random.default_rng(0)).choice(len(P), min(sample, len(P)), replace=False)
    d, _ = tr.query(P[idx], k=k + 1)
    return float(np.median(d[:, 1:].mean(1)))


def per_point_scale(P, k=3):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P).query(P, k=k + 1)
    return np.clip(np.sqrt((d[:, 1:] ** 2).mean(1)), 5e-4, 0.05).astype(np.float32)


def build_model(a, views, rng):
    info = {}
    if a.init == "metric":
        P, C = read_points3d(Path(a.data) / "sparse/0/points3D.txt")
        Nn = None
    else:
        P, C, Nn = prior_points(views, a.voxel, a.max_init, rng)
    info["init_points"] = int(len(P))
    s = per_point_scale(P)
    if Nn is not None and (a.model == "2dgs" or a.init_flat):
        q = quat_from_normal(Nn)                       # surfels / flat discs oriented by the prior normal
    else:
        q = np.tile(np.array([1, 0, 0, 0], np.float32), (len(P), 1))
        if a.model == "2dgs":
            q = q + rng.normal(0, 0.3, q.shape).astype(np.float32)
    op = np.full(len(P), a.init_opacity, np.float32)
    if "shell" in a.init:
        Ps, Cs, Ns, sinfo = shell_fill(views, a.shell, a.shell_spacing, rng)
        info["shell_fill"] = sinfo; info["shell_points"] = int(len(Ps))
        P = np.concatenate([P, Ps]); C = np.concatenate([C, Cs])
        s = np.concatenate([s, np.full(len(Ps), a.shell_spacing * 0.75, np.float32)])
        q = np.concatenate([q, quat_from_normal(Ns)])
        op = np.concatenate([op, np.full(len(Ps), 0.95, np.float32)])
    nax = 2 if a.model == "2dgs" else 3
    sc = np.repeat(s[:, None], nax, 1)
    if a.model == "3dgs" and a.init_flat and Nn is not None:
        sc[:info["init_points"], 2] *= 0.1
    if a.model == "3dgs" and "shell" in a.init:
        sc[-info["shell_points"]:, 2] = 1e-3       # flat shell discs
    Pt = torch.tensor(P, device=DEV); Ct = torch.tensor(np.clip(C, 0.02, 0.98), device=DEV)
    kw = dict(scales=torch.tensor(sc, device=DEV), quats=F.normalize(torch.tensor(q, device=DEV), dim=-1),
              opacities=torch.tensor(op, device=DEV), colors=Ct, sh_degree=a.sh)
    model = (Gaussian2DModel if a.model == "2dgs" else GaussianModel)(Pt, **kw).to(DEV)
    model.active_sh_degree = 0
    return model, info


# ----------------------------------------------------------------------------- export
def export_ply(model, path, kind, tiny=1e-3):
    rows = model.raw_rows()
    N = model.num_points
    if model.sh_degree == 0:
        sh0 = ((model.colors.detach() - 0.5) / SH_C0).cpu().numpy(); shN = np.zeros((N, 0, 3), np.float32)
    else:
        sh = rows["raw_sh"].cpu().numpy(); sh0, shN = sh[:, 0], sh[:, 1:]
    ls = rows["raw_scales"].cpu().numpy()
    if kind == "2dgs":
        # surfel -> 3D gaussian with a tiny normal-axis scale (column 2 of the rotation = surfel normal)
        third = np.log(np.clip(0.05 * np.exp(ls.min(1)), 2e-4, tiny))[:, None]
        ls = np.concatenate([ls, third], 1)
    g = dict(means=rows["means"].cpu().numpy(), sh0=sh0, shN=shN, opacity=rows["raw_opacities"].cpu().numpy(),
             scales=ls, quats=F.normalize(rows["raw_quats"], dim=-1).cpu().numpy())
    gs_save_ply(path, {k: np.asarray(v, np.float32) for k, v in g.items()})


# ----------------------------------------------------------------------------- training
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--priors")
    ap.add_argument("--masks")
    ap.add_argument("--shell", default=str(ROOT / "outputs/room1/best/shell/shell.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="3dgs", choices=["3dgs", "2dgs"])
    ap.add_argument("--init", default="metric", choices=["metric", "prior", "prior+shell", "metric+shell"])
    ap.add_argument("--voxel", type=float, default=0.008)
    ap.add_argument("--max-init", type=int, default=450_000)
    ap.add_argument("--shell-spacing", type=float, default=0.02)
    ap.add_argument("--init-flat", action="store_true", help="3DGS: init as flat discs along the prior normal")
    ap.add_argument("--init-opacity", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--stop-at", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--sh", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=600_000)
    ap.add_argument("--densify-from", type=int, default=500)
    ap.add_argument("--densify-until", type=float, default=0.5, help="fraction of --steps")
    ap.add_argument("--densify-every", type=int, default=100)
    ap.add_argument("--densify-pct", type=float, default=0.9)
    ap.add_argument("--opacity-reset", type=int, default=0, help="reset interval (0 = never)")
    ap.add_argument("--l-dssim", type=float, default=0.2)
    ap.add_argument("--l-depth", type=float, default=0.0)
    ap.add_argument("--l-normal", type=float, default=0.0)
    ap.add_argument("--l-free", type=float, default=0.0)
    ap.add_argument("--free-win", type=int, default=3)
    ap.add_argument("--l-flat", type=float, default=0.0)
    ap.add_argument("--l-aniso", type=float, default=0.0)
    ap.add_argument("--l-dist", type=float, default=0.0)
    ap.add_argument("--l-nc", type=float, default=0.0, help="2DGS self normal-consistency (render vs own depth)")
    ap.add_argument("--l-entropy", type=float, default=0.0)
    ap.add_argument("--geo-from", type=int, default=0, help="step at which depth/normal losses start")
    ap.add_argument("--reg-from", type=int, default=1000, help="step at which dist/nc/entropy start")
    ap.add_argument("--prior-keep", action="store_true", help="only consistency-kept prior px")
    ap.add_argument("--exposure", action="store_true")
    ap.add_argument("--lr-means", type=float, default=1.6e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t_start = time.time()
    meta, views = load_data(a)
    nv = len(views)
    print(f"{nv} training views at {views[0]['W']}x{views[0]['H']} (scale {a.scale}); priors: {'D' in views[0]}",
          flush=True)
    extent = camera_extent([v["cam"] for v in views])
    ck = out / "ckpt.pt"
    log = dict(args=vars(a), extent=extent)
    if ck.exists():
        S = torch.load(ck, map_location=DEV, weights_only=False)
        cls = Gaussian2DModel if a.model == "2dgs" else GaussianModel
        tmp = cls(torch.zeros(1, 3, device=DEV), sh_degree=a.sh)
        model = tmp.with_rows({k: v.to(DEV) for k, v in S["rows"].items()})
        model.active_sh_degree = S["active_sh"]
        step0, dthr, log = S["step"], S["dthr"], S["log"]
        print(f"resumed at step {step0} with {model.num_points} splats", flush=True)
    else:
        model, info = build_model(a, views, rng)
        log.update(info); step0, dthr = 0, None
        print("init", info, flush=True)
    lr0 = a.lr_means * extent

    def make_opt(m):
        cg = {"params": [m.raw_colors], "lr": 0.0025} if m.sh_degree == 0 else \
            {"params": [m.raw_sh], "lr": 0.0025, "lr_scale": sh_lr_scale(m.raw_sh)}
        return SparseAdam([{"params": [m.means], "lr": lr0}, cg, {"params": [m.raw_scales], "lr": 0.005},
                           {"params": [m.raw_quats], "lr": 0.001}, {"params": [m.raw_opacities], "lr": 0.05}])

    state = GaussianTrainingState(model, make_opt)
    expo = torch.zeros(nv, 6, device=DEV, requires_grad=True)
    expo_opt = torch.optim.Adam([expo], lr=1e-3)
    if step0 and "opt" in S:
        try:
            state.optimizer.load_state_dict(S["opt"])
        except Exception as e:  # noqa
            print("optimizer state not restored:", e)
        with torch.no_grad():
            expo.copy_(S["expo"].to(DEV))
    bg = torch.zeros(3, device=DEV)
    stop = min(a.stop_at or a.steps, a.steps)
    densify_until = int(a.densify_until * a.steps)
    order = []
    hist = log.setdefault("hist", [])
    tl = time.time()
    acc = {}
    for step in range(step0 + 1, stop + 1):
        if not order:
            order = list(rng.permutation(nv))
        vi = order.pop(); v = views[vi]; cam = v["cam"]
        state.optimizer.param_groups[0]["lr"] = lr0 * (0.01 ** (step / a.steps))
        m = state.model
        if a.model == "2dgs":
            aux = render_2dgs(m, cam, background=bg, return_aux=True, abs_grad_accum=state.grad_accum)
            img, alpha = aux.image, (1 - aux.final_T)
            Dexp = torch.where(alpha > 1e-4, aux.depth / alpha.clamp_min(1e-4), torch.zeros_like(alpha))
        else:
            aux = render(m, cam, background=bg, return_aux=True, abs_grad_accum=state.grad_accum, antialias=False)
            img = aux.image
            need_depth = (a.l_depth > 0 or a.l_normal > 0) and step >= a.geo_from and "D" in v
            if need_depth:
                zc = m.means @ cam.R_wc[2] + cam.t_wc[2]
                cols = torch.stack([zc, torch.ones_like(zc), torch.zeros_like(zc)], -1)
                from metalsplat.ops.rasterize import rasterize_gaussians
                # second pass with the same projection: channel 0 = sum w z, channel 1 = sum w (= alpha, with grad)
                from metalsplat.ops.project import project_gaussians
                means2d, depths, conics, radii, valid, comp = project_gaussians(
                    m.means, m.scales, m.quats, cam.R_wc, cam.t_wc, cam.fx, cam.fy, cam.cx, cam.cy,
                    cam.img_width, cam.img_height, near=0.2, eps2d=0.3)
                dimg = rasterize_gaussians(means2d, depths, conics, m.opacities, cols, radii, valid,
                                           cam.img_width, cam.img_height, background=bg)
                alpha = dimg[..., 1]
                Dexp = torch.where(alpha > 1e-3, dimg[..., 0] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
            else:
                alpha = 1 - aux.final_T
        if a.exposure:
            e = expo[vi]
            img = img * (1 + e[:3]) + e[3:]
        mask = v["mask"][..., None]
        pred = img * mask + v["rgb"] * (1 - mask)
        l1 = (pred - v["rgb"]).abs().mean()
        loss = (1 - a.l_dssim) * l1 + a.l_dssim * (1 - ms_ssim(pred, v["rgb"])) / 2
        terms = {"l1": l1.detach()}
        geo = step >= a.geo_from and "D" in v
        if geo and a.l_depth > 0 and (a.model == "2dgs" or need_depth):
            ok = v["Dok"] & (alpha.detach() > 0.5) & (Dexp > 0.05)
            if ok.any():
                ld = (torch.log(Dexp[ok]) - torch.log(v["D"][ok])).abs().mean()
                loss = loss + a.l_depth * ld; terms["depth"] = ld.detach()
        if geo and a.l_normal > 0:
            Rwc = cam.R_wc
            if a.model == "2dgs":
                nr = F.normalize(aux.normal, dim=-1)                       # world, camera-facing
                ok = v["Dok"] & (alpha.detach() > 0.5)
                cosv = (nr * v["N"]).sum(-1)
            elif need_depth:
                H, W = Dexp.shape
                ys, xs = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5,
                                        indexing="ij")
                X = torch.stack([(xs - cam.cx) / cam.fx * Dexp, (ys - cam.cy) / cam.fy * Dexp, Dexp], -1)
                dr = X[2:, 1:-1] - X[:-2, 1:-1]; dc = X[1:-1, 2:] - X[1:-1, :-2]
                nc = F.normalize(torch.linalg.cross(dr, dc, dim=-1), dim=-1)      # camera frame, faces camera
                nr = F.pad((nc @ Rwc).permute(2, 0, 1), (1, 1, 1, 1)).permute(1, 2, 0)   # -> world
                ok = v["Dok"] & (alpha.detach() > 0.5)
                ok[0] = ok[-1] = False; ok[:, 0] = ok[:, -1] = False
                cosv = (nr * v["N"]).sum(-1)
            if ok.any():
                ln = (1 - cosv[ok]).mean()
                loss = loss + a.l_normal * ln; terms["normal"] = ln.detach()
        if a.l_free > 0 and "D" in v:
            # free-space: gaussians in front of the (min-filtered) prior surface of this photo lose opacity
            with torch.no_grad():
                Xc = m.means @ cam.R_wc.T + cam.t_wc
                z = Xc[:, 2]
                u = cam.fx * Xc[:, 0] / z.clamp_min(1e-3) + cam.cx
                w_ = cam.fy * Xc[:, 1] / z.clamp_min(1e-3) + cam.cy
                ins = (z > 0.2) & (u >= 0) & (u < v["W"]) & (w_ >= 0) & (w_ < v["H"])
                ui = u.clamp(0, v["W"] - 1).long(); vv = w_.clamp(0, v["H"] - 1).long()
                dm = v["Dmin"][vv, ui]; okm = v["Dminok"][vv, ui] & ins
                fr = okm & (z < dm - (0.04 * dm + 0.03))
                if a.model == "2dgs":
                    ext = m.scales.max(-1).values
                else:
                    ext = m.scales.max(-1).values
                area = (math.pi * (3 * ext * cam.fx / z.clamp_min(0.2)) ** 2).clamp(max=v["W"] * v["H"])
                wgt = (fr.float() * area / (v["W"] * v["H"]))
            if fr.any():
                lf = (wgt * m.opacities).sum()
                loss = loss + a.l_free * lf; terms["free"] = lf.detach(); terms["free_n"] = fr.sum().float()
        if a.l_flat > 0 and a.model == "3dgs":
            sc = m.scales
            lfl = (sc.min(-1).values / sc.max(-1).values.clamp_min(1e-8)).mean()
            loss = loss + a.l_flat * lfl; terms["flat"] = lfl.detach()
        if a.l_aniso > 0:
            sc = m.scales.sort(-1, descending=True).values
            la = F.relu(sc[:, 0] / sc[:, 1].clamp_min(1e-8) - 6.0).mean()
            loss = loss + a.l_aniso * la; terms["aniso"] = la.detach()
        if a.model == "2dgs" and step >= a.reg_from:
            if a.l_dist > 0:
                ldd = distortion_loss(aux.distortion); loss = loss + a.l_dist * ldd; terms["dist"] = ldd.detach()
            if a.l_nc > 0:
                lnc = normal_consistency_loss(aux.normal, aux.depth, alpha, cam)
                loss = loss + a.l_nc * lnc; terms["nc"] = lnc.detach()
        if a.l_entropy > 0 and step >= a.reg_from:
            o = m.opacities.clamp(1e-4, 1 - 1e-4)
            le = (-(o * o.log() + (1 - o) * (1 - o).log())).mean()
            loss = loss + a.l_entropy * le; terms["entropy"] = le.detach()
        state.optimizer.zero_grad()
        expo_opt.zero_grad()
        loss.backward()
        visible = aux.valid > 0.5
        state.optimizer.step(visible)
        state.record_visibility(visible)
        if a.exposure:
            expo_opt.step()
        for k, val in terms.items():
            acc[k] = acc.get(k, 0.0) + float(val)
        acc["n"] = acc.get("n", 0) + 1
        # ---- density control
        if a.densify_from <= step <= densify_until and step % a.densify_every == 0:
            if a.model == "2dgs":
                newm, st = densify_and_prune_2dgs(state.model, state.grad_accum, state.grad_count,
                                                  grad_percentile=a.densify_pct, grad_threshold=dthr,
                                                  prune_opacity_thresh=0.005, max_points=a.max_points,
                                                  max_world_size=0.1 * extent * 3)
            else:
                newm, st = densify_and_prune(state.model, state.grad_accum, state.grad_count,
                                             scene_scale=0.01 * extent, grad_percentile=a.densify_pct,
                                             grad_threshold=dthr, prune_opacity_thresh=0.005,
                                             max_points=a.max_points, max_world_size=0.1 * extent * 3)
            if dthr is None and st.grad_threshold is not None:
                dthr = st.grad_threshold
            state.replace_model(newm, st.source_index, st.parent_index)
            state.reset_accumulators()
        if a.opacity_reset and step % a.opacity_reset == 0 and step < densify_until - 500:
            reset_opacity(state.model, optimizer=state.optimizer)
        if step % 1000 == 0:
            state.model.increase_sh_degree()
        if step % 100 == 0 or step == stop:
            torch.mps.synchronize()
            el = time.time() - tl
            rec = {k: round(acc[k] / acc["n"], 5) for k in acc if k != "n"}
            rec.update(step=step, n=state.model.num_points, s_per_step=round(el / acc["n"], 3))
            hist.append(rec)
            if step % 500 == 0 or step == stop:
                print(rec, flush=True)
            acc = {}; tl = time.time()
    # final prune of dead splats + save
    m = state.model
    if stop == a.steps:
        keep = m.opacities.detach() > 0.005
        m = m.select(keep)
        export_ply(m, out / "scene.ply", a.model)
        log["n_splats"] = m.num_points
        log["exposure"] = expo.detach().cpu().numpy().round(4).tolist()
        if ck.exists():
            ck.unlink()
    else:
        log["train_s"] = log.get("train_s", 0) + round(time.time() - t_start, 1)
        torch.save(dict(rows={k: v.cpu() for k, v in m.raw_rows().items()}, active_sh=m.active_sh_degree,
                        step=stop, dthr=dthr, log=log, opt=state.optimizer.state_dict(),
                        expo=expo.detach().cpu()), ck)
    if stop == a.steps:
        log["train_s"] = log.get("train_s", 0) + round(time.time() - t_start, 1)
    (out / "train.json").write_text(json.dumps(log, indent=1, default=float))
    print(f"done: step {stop}/{a.steps}, {m.num_points} splats, {log['train_s']} s total", flush=True)


if __name__ == "__main__":
    main()
