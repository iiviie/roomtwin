"""Clean-room texturing: seamless photo textures for the room planes and a baked atlas for the furniture.

Visibility is decided against the *model itself* (room planes + cleaned furniture mesh): every photo gets a
z-buffer by ray casting that geometry; a texel is seen by a photo when its depth matches the z-buffer. Texels
close (in the image) to a furniture silhouette are down-weighted, because the fused silhouettes are only good to
~1-2 cm and the colour of the object would otherwise bleed onto the wall/floor behind it.

Planes (walls / floor / ceiling, 4 mm texels):
  per-view gains (log-space LSQ on overlaps, as roomtwin/shell_texture) -> per-texel candidate views with a
  quality score (px per metre x obliqueness x image-border feather x silhouette feather x view prior) ->
  consensus rejection (>= 3 views: drop views far from the median colour: thin occluders the mesh lacks) ->
  specular penalty on the floor (views much brighter than the others at a texel: the tube light's reflection) ->
  a label per texel by alpha-expansion graph cut (Potts, on a 2 cm grid; PyMaxflow) -> Laplacian multi-band
  blending of the labelled views (low frequencies blended over tens of cm, so exposure / white-balance jumps
  between photos disappear; high frequencies come from one photo, so it stays sharp) -> unobserved texels filled
  (smooth fill or LaMa inpainting, A/B) and recorded in a mask.
Furniture: xatlas UV atlas, every atlas texel -> 3D point (ray cast in UV space), the same per-view scoring with
sharp best-view weights (p = 6) + consensus, gains applied; texels no photo sees get the colour of the nearest
seen texel of the same chart (no black).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from roomtwin.cleanroom_common import VIEW_PRIOR, SESSION_B


def log(*a):
    print("[cleanroom.tex]", *a, flush=True)


# ----------------------------------------------------------------------------- z-buffers
class ZBuffers:
    """Per-view z-buffer (and distance to depth discontinuities) of the model, at `long` px on the long side."""

    def __init__(self, cams, shell_parts, furn_VF, long=1536, sil_px=14):
        import open3d as o3d
        rs = o3d.t.geometry.RaycastingScene()
        ids = {}
        for name, V, F in shell_parts:
            ids[rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))] = name
        rs.add_triangles(o3d.core.Tensor(furn_VF[0].astype(np.float32)), o3d.core.Tensor(furn_VF[1].astype(np.uint32)))
        self.rs = rs
        self.maps = {}
        for c in cams:
            s = long / max(c.width, c.height)
            w, h = round(c.width * s), round(c.height * s)
            K = c.K_at(w, h)
            ys, xs = np.mgrid[0:h, 0:w]
            pix = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(w * h)], 1)
            d = np.linalg.solve(K, pix.T).T @ c.R
            rays = np.concatenate([np.broadcast_to(c.C, d.shape), d], 1).astype(np.float32)
            r = rs.cast_rays(o3d.core.Tensor(rays))
            z = r["t_hit"].numpy().reshape(h, w)
            z = np.where(np.isfinite(z), z, 1e3).astype(np.float32)
            # depth discontinuities (object silhouettes against what is behind them): texels seen close to one
            # are down-weighted in that view - the fused silhouettes are only good to ~1-2 cm
            zp = np.pad(z, 1, mode="edge")
            jump = np.zeros_like(z)
            for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
                jump = np.maximum(jump, np.abs(zp[dy:dy + h, dx:dx + w] - z) / z)
            edges = jump > 0.03
            dist = distance_transform_edt(~edges).astype(np.float32) if edges.any() else np.full((h, w), 1e4, np.float32)
            self.maps[c.name] = dict(z=z, K=K, w=w, h=h, sil=dist, sil_px=sil_px * long / 1536)

    def visibility(self, cam, X, tol_abs=0.02, tol_rel=0.01):
        """For world points X (N,3): visible (N,), silhouette feather (N,), uv in z-buffer pixels."""
        m = self.maps[cam.name]
        uv, z = cam.project(X, m["K"])
        x, y = uv[:, 0] - 0.5, uv[:, 1] - 0.5
        inb = (z > 0.1) & (x >= 0) & (x <= m["w"] - 1) & (y >= 0) & (y <= m["h"] - 1)
        vis = np.zeros(len(X), bool)
        feat = np.zeros(len(X), np.float32)
        if inb.any():
            xi = np.clip(np.round(x[inb]).astype(int), 0, m["w"] - 1)
            yi = np.clip(np.round(y[inb]).astype(int), 0, m["h"] - 1)
            zb = m["z"][yi, xi]
            vis[inb] = np.abs(z[inb] - zb) < tol_abs + tol_rel * z[inb]
            feat[inb] = np.clip(m["sil"][yi, xi] / m["sil_px"], 0, 1)
        return vis, feat, z


# ----------------------------------------------------------------------------- per-view sampling
def sample_points(cams, zb, X, N, max_side=3072, border_frac=0.03, valid=None, power_cos=1.0, moved=None):
    """Colour + score of world points X (N,3) with outward normals N (N,3) in every photo.
    moved: optional bool (N,) - points on objects that moved between sessions: only session-A views may colour them.
    Returns list (per cam) of dict(col (n,3) float32, vis (n,) bool, score (n,), feather (n,)) or None."""
    out = []
    for c in cams:
        img, K = c.image(max_side)
        H_, W_ = img.shape[:2]
        vis, sil, _ = zb.visibility(c, X)
        uv, z = c.project(X, K)
        ray = X - c.C
        dist = np.linalg.norm(ray, axis=1)
        cosang = -(ray * N).sum(1) / np.maximum(dist, 1e-9)       # > 0: camera on the normal side
        ok = vis & (cosang > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] <= W_ - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H_ - 1)
        if valid is None or valid:
            vm = c.valid_mask(H_, W_)
            if not vm.all():
                xi = np.clip(uv[:, 0].astype(int), 0, W_ - 1)
                yi = np.clip(uv[:, 1].astype(int), 0, H_ - 1)
                ok &= vm[yi, xi]
        if moved is not None and c.name in SESSION_B:
            ok &= ~moved
        if ok.sum() < 20:
            out.append(None)
            continue
        col = np.zeros((len(X), 3), np.float32)
        col[ok] = _sample_u8(img, uv[ok, 0] - 0.5, uv[ok, 1] - 0.5)
        resol = K[0, 0] * np.clip(cosang, 0, 1) / np.maximum(z, 1e-3)
        bx = np.minimum(uv[:, 0], W_ - 1 - uv[:, 0]) / (border_frac * W_)
        by = np.minimum(uv[:, 1], H_ - 1 - uv[:, 1]) / (border_frac * H_)
        feather = np.clip(np.minimum(bx, by), 0, 1)
        score = resol * np.clip(cosang, 0, 1) ** power_cos * np.maximum(feather, 0.02) * np.maximum(sil, 0.05) \
            * VIEW_PRIOR.get(c.name, 1.0)
        out.append(dict(name=c.name, col=col, vis=ok, score=np.where(ok, score, 0).astype(np.float32),
                        feather=np.where(ok, np.minimum(feather, sil), 0).astype(np.float32)))
    return out


def _sample_u8(img, x, y):
    """Bilinear sample of a uint8 image at float pixel coords via cv2.remap (chunks of 1024 columns)."""
    n = len(x)
    cols = 1024
    rows = int(np.ceil(n / cols))
    mx = np.zeros(rows * cols, np.float32)
    my = np.zeros(rows * cols, np.float32)
    mx[:n], my[:n] = x, y
    res = np.zeros((rows * cols, 3), np.float32)
    step = 30000  # cv2.remap map size limit (rows < 32767)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        o = cv2.remap(img, mx.reshape(rows, cols)[r0:r1], my.reshape(rows, cols)[r0:r1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        res[r0 * cols:r1 * cols] = o.reshape(-1, 3)
    return res[:n]


def solve_gains(samples_list, names, min_overlap=200, reg=0.05):
    """Per-view per-channel gains: log c_i + log g_i = log c_j + log g_j on shared points (median per pair)."""
    V = len(names)
    pairs = {}
    for smp in samples_list:
        for i in range(V):
            for j in range(i + 1, V):
                a, b = smp[i], smp[j]
                if a is None or b is None:
                    continue
                m = a["vis"] & b["vis"] & (a["feather"] > 0.5) & (b["feather"] > 0.5)
                if m.sum() < min_overlap:
                    continue
                ca, cb = a["col"][m], b["col"][m]
                good = (ca.min(1) > 10) & (cb.min(1) > 10) & (ca.max(1) < 245) & (cb.max(1) < 245)
                if good.sum() < min_overlap:
                    continue
                d = np.median(np.log(cb[good]) - np.log(ca[good]), axis=0)
                pairs.setdefault((i, j), []).append((d, int(good.sum())))
    rows, rhs, wts = [], [], []
    for (i, j), lst in pairs.items():
        n = sum(x[1] for x in lst)
        d = sum(x[0] * x[1] for x in lst) / n
        r = np.zeros(V)
        r[i], r[j] = 1, -1
        rows.append(r)
        rhs.append(d)
        wts.append(np.sqrt(n))
    G = np.zeros((V, 3))
    if rows:
        A = np.array(rows) * np.array(wts)[:, None]
        B = np.array(rhs) * np.array(wts)[:, None]
        rw = reg * np.sqrt(max(wts))
        A = np.vstack([A, np.ones((1, V)) * rw * V, np.eye(V) * rw])
        B = np.vstack([B, np.zeros((1, 3)), np.zeros((V, 3))])
        G = np.linalg.lstsq(A, B, rcond=None)[0]
    return np.exp(G).astype(np.float32), {f"{names[i]}-{names[j]}": len(l) for (i, j), l in pairs.items()}


def consensus(samples, gains, thr=50.0, min_views=3):
    """Where >= min_views see a point, drop views whose gain-corrected colour is far from the median."""
    ks = [k for k, s in enumerate(samples) if s is not None]
    if len(ks) < min_views:
        return 0
    vis = np.stack([samples[k]["vis"] for k in ks])
    cnt = vis.sum(0)
    sel = cnt >= min_views
    if not sel.any():
        return 0
    cols = np.stack([samples[k]["col"][sel] * gains[k] for k in ks])
    cm = np.where(vis[:, sel, None], cols, np.nan)
    med = np.nanmedian(cm, axis=0)
    dropped = 0
    for i, k in enumerate(ks):
        d = np.linalg.norm(cols[i] - med, axis=-1)
        bad = np.zeros(len(cnt), bool)
        bad[sel] = vis[i, sel] & (d > thr)
        samples[k]["vis"] = samples[k]["vis"] & ~bad
        samples[k]["score"] = np.where(samples[k]["vis"], samples[k]["score"], 0)
        dropped += int(bad.sum())
    return dropped


# ----------------------------------------------------------------------------- plane compositing
def specular_penalty(samples, gains, shape, rel=0.12):
    """Per view: how much brighter than the darkest-but-one / median view it is at each texel (0 = not)."""
    ks = [k for k, s in enumerate(samples) if s is not None]
    L = np.stack([(samples[k]["col"] * gains[k]).mean(1) for k in ks])
    vis = np.stack([samples[k]["vis"] for k in ks])
    Lm = np.where(vis, L, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(Lm, 0)
            mn = np.nanmin(Lm, 0)
    cnt = vis.sum(0)
    ref = np.where(cnt >= 3, ref, mn)
    pen = {}
    for i, k in enumerate(ks):
        p = np.clip((L[i] - ref) / np.maximum(ref, 1) - rel, 0, None)
        pen[k] = np.where(vis[i], p, 0).reshape(shape).astype(np.float32)
    return pen


def median_deviation(samples, gains, shape, scale=60.0, min_views=3):
    """Per view: distance of its (gain-corrected) colour to the per-texel median of all views, / scale, where
    >= min_views see the texel (else 0). Lets the label choice prefer photo-consistent views (thin occluders that
    the mesh lacks - ring light, tripod, cables - are seen in only some views)."""
    ks = [k for k, s in enumerate(samples) if s is not None]
    vis = np.stack([samples[k]["vis"] for k in ks])
    cnt = vis.sum(0)
    sel = cnt >= min_views
    dev = {k: np.zeros(shape, np.float32) for k in ks}
    if not sel.any():
        return dev
    cols = np.stack([samples[k]["col"][sel] * gains[k] for k in ks])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(vis[:, sel, None], cols, np.nan), axis=0)
    for i, k in enumerate(ks):
        d = np.zeros(len(cnt), np.float32)
        d[sel] = np.where(vis[i, sel], np.linalg.norm(cols[i] - med, axis=-1) / scale, 0)
        dev[k] = np.clip(d, 0, 2).reshape(shape)
    return dev


def graphcut_labels(samples, shape, pen=None, coarse=5, lam=0.35, pen_w=3.0, dev=None, dev_w=1.0):
    """Alpha-expansion (PyMaxflow) on a coarse grid; returns full-res labels (-1 = unseen)."""
    import maxflow
    h, w = shape
    ks = [k for k, s in enumerate(samples) if s is not None]
    hc, wc = int(np.ceil(h / coarse)), int(np.ceil(w / coarse))
    D = np.full((hc, wc, len(ks)), 50.0, np.float64)
    best = np.zeros((h, w), np.float32)
    for k in ks:
        best = np.maximum(best, samples[k]["score"].reshape(h, w))
    for i, k in enumerate(ks):
        s = samples[k]["score"].reshape(h, w)
        v = samples[k]["vis"].reshape(h, w)
        cost = np.where(v, 1.0 - s / np.maximum(best, 1e-9), 50.0)
        if pen is not None and k in pen:
            cost = cost + pen_w * pen[k]
        if dev is not None and k in dev:
            cost = cost + dev_w * dev[k]
        pad = np.pad(cost, ((0, hc * coarse - h), (0, wc * coarse - w)), mode="edge")
        # coarse cell cost = mean (a view invisible in part of the cell pays for that part)
        D[:, :, i] = pad.reshape(hc, coarse, wc, coarse).mean((1, 3))
    Vm = lam * (1 - np.eye(len(ks)))
    lab0 = D.argmin(2).astype(np.int32)
    try:
        lab = maxflow.fastmin.aexpansion_grid(D, Vm, max_cycles=4, labels=lab0.copy())
    except Exception as e:   # pragma: no cover
        log("graph cut failed, using argmin:", e)
        lab = lab0
    full = np.repeat(np.repeat(lab, coarse, 0), coarse, 1)[:h, :w]
    labels = np.array(ks)[full]
    # keep the label only where that view really sees the texel; else best visible view
    vis_lab = np.zeros((h, w), bool)
    bestk = np.full((h, w), -1, np.int64)
    bests = np.zeros((h, w), np.float32)
    for k in ks:
        s = samples[k]["score"].reshape(h, w)
        v = samples[k]["vis"].reshape(h, w)
        vis_lab |= (labels == k) & v
        b = v & (s > bests)
        bestk[b] = k
        bests[b] = s[b]
    labels = np.where(vis_lab, labels, bestk)
    return labels


def _pyr_levels(h, w, max_levels=7):
    return int(max(1, min(max_levels, np.floor(np.log2(min(h, w) / 8)))))


def multiband(images, masks, levels):
    """Laplacian-pyramid blend of float images (h,w,3) with soft masks (h,w); masks need not sum to 1."""
    h, w = images[0].shape[:2]
    acc = None
    wacc = None
    for img, m in zip(images, masks):
        gp = [img.astype(np.float32)]
        mp = [m.astype(np.float32)]
        for _ in range(levels):
            gp.append(cv2.pyrDown(gp[-1]))
            mp.append(cv2.pyrDown(mp[-1]))
        lp = [gp[i] - cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0])) for i in range(levels)] + [gp[-1]]
        if acc is None:
            acc = [np.zeros_like(x) for x in lp]
            wacc = [np.zeros(x.shape[:2], np.float32) for x in lp]
        for i in range(levels + 1):
            acc[i] += lp[i] * mp[i][..., None]
            wacc[i] += mp[i]
    lev = [a / np.maximum(wa, 1e-6)[..., None] for a, wa in zip(acc, wacc)]
    out = lev[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(lev[i].shape[1], lev[i].shape[0])) + lev[i]
    return out


def composite_plane(samples, gains, inside, labels, texel, mode="multiband", sharp=6.0):
    """Blend the labelled views. Returns float texture (h,w,3) (unobserved = smooth fill) and observed mask."""
    from roomtwin import shell_texture as st
    h, w = inside.shape
    ks = [k for k, s in enumerate(samples) if s is not None]
    # soft best-view blend: used as the context for the pyramid and as the 'softblend' A/B mode
    best = np.zeros(h * w, np.float32)
    for k in ks:
        best = np.maximum(best, samples[k]["score"])
    acc = np.zeros((h * w, 3), np.float32)
    ws = np.zeros(h * w, np.float32)
    for k in ks:
        s = samples[k]
        r = np.where(s["vis"], (s["score"] / np.maximum(best, 1e-9)) ** sharp, 0) * np.clip(s["feather"] * 3, 0, 1)
        acc += r[:, None] * s["col"] * gains[k]
        ws += r
    obs = (labels >= 0) & inside
    soft = np.where(ws[:, None] > 1e-6, acc / np.maximum(ws, 1e-9)[:, None], 0).reshape(h, w, 3)
    filled, _ = st.fill_unobserved(np.clip(soft, 0, 255), obs, inside, None, texel)
    filled = filled.astype(np.float32)
    if mode == "softblend":
        return np.where(obs[..., None], soft, filled), obs
    if mode == "hard":
        out = filled.copy()
        for k in ks:
            m = labels == k
            out[m] = (samples[k]["col"].reshape(h, w, 3) * gains[k])[m]
        return out, obs
    levels = _pyr_levels(h, w)
    images, masks = [], []
    for k in ks:
        m = labels == k
        if not m.any():
            continue
        img = samples[k]["col"].reshape(h, w, 3) * gains[k]
        v = samples[k]["vis"].reshape(h, w)
        images.append(np.where(v[..., None], img, filled))
        masks.append(m.astype(np.float32))
    images.append(filled)
    masks.append((~obs).astype(np.float32))
    out = multiband(images, masks, levels)
    return out, obs


# ----------------------------------------------------------------------------- hole filling
_LAMA = None


def lama_model(path):
    global _LAMA
    if _LAMA is None:
        import os
        import torch
        # CPU by default: on the shared 16 GB machine the MPS run aborted the process twice (no Python error,
        # presumably GPU memory pressure from other jobs); CPU is ~3x slower but cannot take the process down.
        want = os.environ.get("CLEANROOM_LAMA_DEVICE", "cpu")
        dev = torch.device("mps" if want == "mps" and torch.backends.mps.is_available() else "cpu")
        try:
            m = torch.jit.load(str(path), map_location="cpu").eval().to(dev)
            _LAMA = (m, dev)
        except Exception as e:   # pragma: no cover
            log("LaMa on MPS failed, CPU:", e)
            m = torch.jit.load(str(path), map_location="cpu").eval()
            _LAMA = (m, torch.device("cpu"))
    return _LAMA


def lama_inpaint(img, hole, model_path, max_side=1024):
    """LaMa (big-lama torchscript) at <= max_side, result pasted back into `hole` only (upsampled; the hole
    borders are feathered over 2 texels). img uint8/float (h,w,3), hole bool. Runs in a child process
    (roomtwin/cleanroom_lama.py)."""
    import os
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.npz"), os.path.join(td, "out.npz")
        np.savez(fi, img=np.asarray(img, np.float32), hole=np.asarray(hole, bool), model=str(model_path),
                 max_side=max_side)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run([sys.executable, "-m", "roomtwin.cleanroom_lama", fi, fo], env=env,
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(fo):
            raise RuntimeError(f"LaMa child failed ({r.returncode}): {r.stderr[-500:]}")
        return np.load(fo)["img"]


def lama_inpaint_inproc(img, hole, model_path, max_side=1024):
    import torch
    m, dev = lama_model(model_path)
    h, w = hole.shape
    s = min(1.0, max_side / max(h, w))
    hs, ws_ = int(round(h * s)), int(round(w * s))
    H8, W8 = int(np.ceil(hs / 8) * 8), int(np.ceil(ws_ / 8) * 8)
    im = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (ws_, hs), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(hole.astype(np.uint8), (ws_, hs), interpolation=cv2.INTER_NEAREST)
    mk = cv2.dilate(mk, np.ones((3, 3), np.uint8))
    im = np.pad(im, ((0, H8 - hs), (0, W8 - ws_), (0, 0)), mode="reflect")
    mk = np.pad(mk, ((0, H8 - hs), (0, W8 - ws_)), mode="reflect")
    ti = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
    tm = torch.from_numpy(mk)[None, None].float().to(dev)
    with torch.inference_mode():
        try:
            o = m(ti, tm)
        except Exception as e:   # MPS op gaps -> CPU
            log("LaMa MPS run failed, retrying on CPU:", str(e)[:120])
            m_cpu = m.to("cpu")
            o = m_cpu(ti.cpu(), tm.cpu())
    o = o[0].permute(1, 2, 0).float().cpu().numpy()[:hs, :ws_] * 255
    o = cv2.resize(o, (w, h), interpolation=cv2.INTER_CUBIC)
    a = gaussian_filter(hole.astype(np.float32), 1.0)
    a = np.where(hole, np.maximum(a, 0.5), a)
    a = np.clip(a * 1.0, 0, 1)[..., None]
    return np.clip(img * (1 - a) + o * a, 0, 255)


def grain_like(tex, obs, hole, sigma_hp=3.0, seed=0):
    """Add fine grain to filled regions with the observed texture's high-pass statistics (per channel std)."""
    hp = tex - gaussian_filter(tex, (sigma_hp, sigma_hp, 0))
    sd = hp[obs].std(0) if obs.sum() > 100 else np.array([2.0, 2.0, 2.0])
    rng = np.random.default_rng(seed)
    n = gaussian_filter(rng.standard_normal(tex.shape[:2]).astype(np.float32), 0.7)
    n /= n.std() + 1e-6
    return np.where(hole[..., None], tex + n[..., None] * sd[None, None] * 0.8, tex)


# ----------------------------------------------------------------------------- furniture atlas
def uv_atlas(V, F, resolution=4096, padding=2):
    import xatlas
    t0 = time.time()
    atlas = xatlas.Atlas()
    atlas.add_mesh(V.astype(np.float32), F.astype(np.uint32))
    co = xatlas.ChartOptions()
    co.max_iterations = 1
    co.max_cost = 6.0            # fewer, larger charts (default 2) -> fewer seams
    po = xatlas.PackOptions()
    po.resolution = resolution
    po.padding = padding
    po.bilinear = True
    po.blockAlign = False
    atlas.generate(co, po)
    assert atlas.atlas_count == 1, atlas.atlas_count
    vmap, F2, UV = atlas[0]
    log(f"xatlas: {len(F)} faces -> {len(vmap)} verts, {atlas.chart_count} charts, utilisation "
        f"{np.mean(atlas.utilization):.2f} ({time.time() - t0:.0f} s)")
    return vmap.astype(np.int64), F2.astype(np.int64), UV.astype(np.float64), atlas.chart_count


def atlas_texels(V, F, UV, res):
    """For every atlas texel centre: face id (-1 empty) and barycentrics, by ray casting the UV-space mesh."""
    import open3d as o3d
    P = np.c_[UV * res, np.zeros(len(UV))]
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.core.Tensor(P.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ys, xs = np.mgrid[0:res, 0:res]
    # glTF uv: v up; image row 0 = v 1
    u = xs.ravel() + 0.5
    v = (res - (ys.ravel() + 0.5))
    rays = np.stack([u, v, np.full_like(u, 1.0), np.zeros_like(u), np.zeros_like(u), np.full_like(u, -1.0)], 1)
    fid = np.full(res * res, -1, np.int64)
    bary = np.zeros((res * res, 2), np.float32)
    step = 4_000_000
    for i in range(0, len(rays), step):
        r = rs.cast_rays(o3d.core.Tensor(rays[i:i + step].astype(np.float32)))
        t = r["t_hit"].numpy()
        ok = np.isfinite(t)
        fid[i:i + step][ok] = r["primitive_ids"].numpy()[ok].astype(np.int64)
        bary[i:i + step][ok] = r["primitive_uvs"].numpy()[ok]
    return fid, bary


def bake_furniture(cams, zb, V, F, UV, gains, res=4096, max_side=3072, sharp=6.0, chunk=1_500_000, moved_fn=None):
    """Texture atlas (res x res uint8) for mesh (V,F,UV per-vertex). Returns tex, observed mask, info."""
    t0 = time.time()
    fid, bary = atlas_texels(V, F, UV, res)
    used = np.where(fid >= 0)[0]
    log(f"atlas texels used: {len(used)} ({len(used) / res ** 2:.1%}), {time.time() - t0:.0f} s")
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    tex = np.zeros((res * res, 3), np.float32)
    obs = np.zeros(res * res, bool)
    nview = np.zeros(len(cams), np.int64)
    for i0 in range(0, len(used), chunk):
        idx = used[i0:i0 + chunk]
        f = fid[idx]
        b = bary[idx]
        tri = F[f]
        X = V[tri[:, 0]] * (1 - b[:, :1] - b[:, 1:]) + V[tri[:, 1]] * b[:, :1] + V[tri[:, 2]] * b[:, 1:]
        N = fn[f]
        # nudge off the surface so the z-buffer test is not decided by the texel's own triangle edge
        mv = moved_fn(X) if moved_fn is not None else None
        smp = sample_points(cams, zb, X + N * 0.002, N, max_side=max_side, moved=mv)
        # faces of the mesh are single-sided in the TSDF sense but thin parts are seen from both sides:
        # also accept views from behind (flipped normal), scored the same way
        smp_b = sample_points(cams, zb, X - N * 0.002, -N, max_side=max_side, moved=mv)
        for k in range(len(cams)):
            a, bb = smp[k], smp_b[k]
            if a is None and bb is None:
                continue
            if a is None:
                smp[k] = bb
            elif bb is not None:
                use_b = bb["score"] > a["score"]
                for key in ("col", "vis", "score", "feather"):
                    a[key] = np.where(use_b[:, None] if a[key].ndim == 2 else use_b, bb[key], a[key])
        consensus(smp, gains, thr=60.0)
        best = np.zeros(len(idx), np.float32)
        for s in smp:
            if s is not None:
                best = np.maximum(best, s["score"])
        acc = np.zeros((len(idx), 3), np.float32)
        ws = np.zeros(len(idx), np.float32)
        for k, s in enumerate(smp):
            if s is None:
                continue
            r = np.where(s["vis"], (s["score"] / np.maximum(best, 1e-9)) ** sharp, 0) * np.clip(s["feather"] * 3, 0.05, 1)
            acc += r[:, None] * s["col"] * gains[k]
            ws += r
            nview[k] += int((r > 0.5).sum())
        ok = ws > 1e-6
        tex[idx[ok]] = acc[ok] / ws[ok, None]
        obs[idx[ok]] = True
        log(f"  baked {min(i0 + chunk, len(used))}/{len(used)} texels ({time.time() - t0:.0f} s)")
    tex = tex.reshape(res, res, 3)
    obs = obs.reshape(res, res)
    usedm = (fid >= 0).reshape(res, res)
    tex = fill_atlas(tex, obs, usedm)
    info = dict(res=res, used_frac=round(float(usedm.mean()), 3), observed_frac_of_used=round(float(obs[usedm].mean()), 3),
                dominant_texels_per_view={c.name: int(n) for c, n in zip(cams, nview)}, seconds=round(time.time() - t0, 1))
    return np.clip(tex + 0.5, 0, 255).astype(np.uint8), obs, usedm, info


def fill_atlas(tex, obs, used, iters=12):
    """Unobserved-but-used texels and the gutter around charts: push-pull fill from observed texels (no black
    seams under mip-mapping, no black for unseen surfaces)."""
    out = tex.copy()
    known = obs.copy()
    # push-pull pyramid
    pyr = [(np.where(known[..., None], out, 0), known.astype(np.float32))]
    while min(pyr[-1][1].shape) > 4:
        c, w = pyr[-1]
        c2 = cv2.resize(c * w[..., None], (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        w2 = cv2.resize(w, (w.shape[1] // 2, w.shape[0] // 2), interpolation=cv2.INTER_AREA)
        c2 = np.where(w2[..., None] > 1e-6, c2 / np.maximum(w2, 1e-6)[..., None], 0)
        pyr.append((c2, np.clip(w2 * 4, 0, 1)))
    fillc = pyr[-1][0]
    for c, w in reversed(pyr[:-1]):
        up = cv2.resize(fillc, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        fillc = c * w[..., None] + up * (1 - w[..., None])
    out = np.where(known[..., None], out, fillc)
    return out
