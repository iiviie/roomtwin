"""Monocular depth completion for fusion: align a per-view monocular depth map (MoGe-2 / Depth Pro, from
outputs/<scene>/monodepth_<model>/depths.npz) to the multi-view metric depth of the same view.

The multi-view depth (e.g. MASt3R) is metrically right but blocky / holey on textureless walls; the monocular
depth is smooth, complete and sharp-edged but its scale (and a low-frequency warp) is only approximately right.
We fit   log d_mv = f(u, v) + g * log d_mono   robustly (IRLS, Huber) on confident, multi-view-consistent pixels
and apply it everywhere.  Models:
  scale   : f = const, g = 1                  (global scale)
  affine  : d_mv = a * d_mono + b             (scale + shift in depth, relative weights)
  poly1   : f = 1st-order polynomial in (u,v), g = 1
  poly2   : f = 2nd-order polynomial in (u,v), g = 1
  poly2g  : poly2 plus a free exponent g (depth-dependent scale)
"""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from .fuse_common import ROOT, depth_edges


def load_mono(scene, model="moge2", key="depth_exif", path=None):
    p = Path(path) if path else ROOT / "outputs" / scene / f"monodepth_{model}" / "depths.npz"
    if not p.exists():
        return None
    z = np.load(p)
    out = {}
    for n in z["names"]:
        n = str(n)
        k = f"{key}_{n}" if f"{key}_{n}" in z else f"depth_{n}"
        d = z[k].astype(np.float32)
        m = z[f"mask_{n}"] if f"mask_{n}" in z else np.ones_like(d, bool)
        out[n] = (d, m & np.isfinite(d) & (d > 0))
    return out


def mono_at(view, mono, edge_thr=0.03, dilate=1):
    d, m = mono[view.name]
    D = cv2.resize(d, (view.w, view.h), interpolation=cv2.INTER_NEAREST)
    M = cv2.resize(m.astype(np.uint8), (view.w, view.h), interpolation=cv2.INTER_NEAREST) > 0
    M &= ~depth_edges(np.where(M, D, 0) + (~M) * 1e3, edge_thr, dilate=dilate)
    return D, M


def _features(u, v, logm, model):
    one = np.ones_like(u)
    if model == "scale":
        return np.stack([one], 1)
    if model == "poly1":
        return np.stack([one, u, v], 1)
    if model == "poly2":
        return np.stack([one, u, v, u * u, u * v, v * v], 1)
    if model == "poly2g":
        return np.stack([one, u, v, u * u, u * v, v * v, logm], 1)
    raise ValueError(model)


def _irls(A, y, w0=None, delta=0.02, iters=15):
    w = np.ones(len(y)) if w0 is None else w0.copy()
    x = None
    for _ in range(iters):
        sw = np.sqrt(w)
        x, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ x
        a = np.abs(r)
        w = np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12)) * (1.0 if w0 is None else w0)
    return x


def align(view, Dm, Mm, Dt, Mt, model="poly2", rng=None, max_samples=80_000):
    """Return aligned mono depth (h,w) and fit info.  Dt/Mt: multi-view target depth and its trusted mask."""
    rng = np.random.default_rng(0) if rng is None else rng
    h, w = Dm.shape
    sel = np.flatnonzero((Mm & Mt).ravel())
    info = dict(model=model, n_target=int(len(sel)), target_frac=float(len(sel) / (h * w)))
    if len(sel) < 500:
        info["error"] = "too few target pixels"
        return None, info
    rng.shuffle(sel)
    sel = sel[:max_samples]
    nval = max(len(sel) // 5, 1)
    val, fit = sel[:nval], sel[nval:]
    uu, vv = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    U, V = uu.ravel(), vv.ravel()
    dm, dt = Dm.ravel().astype(np.float64), Dt.ravel().astype(np.float64)
    if model == "affine":
        A = np.stack([dm[fit], np.ones(len(fit))], 1) / dt[fit, None]
        x = _irls(A, np.ones(len(fit)))

        def pred(idx, x=x):
            return x[0] * dm[idx] + x[1]
        full = (x[0] * Dm + x[1]).astype(np.float32)
        params = dict(a=float(x[0]), b=float(x[1]))
    else:
        lm = np.log(dm)
        A = _features(U[fit], V[fit], lm[fit], model)
        y = np.log(dt[fit]) - (0 if model == "poly2g" else lm[fit])
        x = _irls(A, y)

        def pred(idx, x=x):
            f = _features(U[idx], V[idx], lm[idx], model) @ x
            return np.exp(f + (0 if model == "poly2g" else lm[idx]))
        Af = _features(U, V, lm, model) @ x
        full = np.exp(Af + (0 if model == "poly2g" else lm)).reshape(h, w).astype(np.float32)
        params = dict(coef=[float(c) for c in x])
    for tag, idx in (("fit", fit), ("val", val)):
        r = np.log(pred(idx) / dt[idx])
        info[f"{tag}_mad_pct"] = float(np.median(np.abs(r)) * 100)
        info[f"{tag}_p90_pct"] = float(np.percentile(np.abs(r), 90) * 100)
        info[f"{tag}_bias_pct"] = float(np.median(r) * 100)
    # raw (scale-only) disagreement for reference
    r0 = np.log(dm[val] / dt[val])
    info["raw_median_ratio"] = float(np.exp(-np.median(r0)))
    info["params"] = params
    full = np.where(Mm, full, 0).astype(np.float32)
    return full, info


def local_correct(D, M, Dt, Mt, sigma_px=12.0, sigma_logd=0.03, shrink=0.5, clip=0.1):
    """Edge-aware residual correction after the global fit: the log-ratio between the trusted multi-view depth and
    the aligned mono depth is spread with a cross-bilateral filter (spatial Gaussian sigma_px, range Gaussian on
    log mono depth sigma_logd, implemented as a bilateral grid of depth layers), so a local monocular bias (e.g. an
    object placed too far relative to the floor) is corrected also where the multi-view depth has holes, without
    leaking across depth discontinuities.  Where no trusted pixels are near, the correction fades to 0."""
    w = (M & Mt & (Dt > 0) & (D > 0)).astype(np.float32)
    g = np.log(np.maximum(D, 1e-3)).astype(np.float32)
    r = np.zeros_like(D, dtype=np.float32)
    ok = w > 0
    r[ok] = np.clip(np.log(Dt[ok] / D[ok]), -clip, clip)
    lo, hi = np.percentile(g[M], [0.1, 99.9]) if M.any() else (0, 1)
    centres = np.arange(lo - sigma_logd, hi + 2 * sigma_logd, sigma_logd)
    num = np.zeros_like(r); den = np.zeros_like(r)
    k = int(3 * sigma_px) * 2 + 1
    for c in centres:
        wl = np.exp(-0.5 * ((g - c) / sigma_logd) ** 2).astype(np.float32)
        if wl[M].max(initial=0) < 1e-3:
            continue
        nl = cv2.GaussianBlur(w * wl * r, (k, k), sigma_px)
        dl = cv2.GaussianBlur(w * wl, (k, k), sigma_px)
        num += wl * nl; den += wl * dl
    corr = num / np.maximum(den, 1e-6)
    # den ~ local density of trusted px at this depth; fade the correction where support is low
    alpha = den / (den + shrink * 0.05)
    corr *= alpha
    out = np.where(M, D * np.exp(corr), 0).astype(np.float32)
    info = dict(corr_abs_median_pct=float(np.median(np.abs(corr[M])) * 100) if M.any() else None,
                corr_abs_p95_pct=float(np.percentile(np.abs(corr[M]), 95) * 100) if M.any() else None,
                support_frac=float((alpha[M] > 0.5).mean()) if M.any() else None)
    return out, info
