"""Estimate the lighting of a reconstructed room from its photos: light-source inventory (metric 3D positions),
colour temperature, intensity / illuminance, with A/B-tested methods and a re-render check.

    python -m roomtwin.lighting outputs/room1/best --out outputs/room1/best/lighting/

Inputs: <method_dir>/{recon.npz, metric_transform.json} (+ <method_dir>/fused/mesh.ply if present), the photos
(data/<scene>/images, EXIF intact). Photos that are not in the recon (e.g. a second session) are registered into the
metric frame by SIFT + PnP against the recon's depth maps when possible.

Outputs (in --out):
  lights.json        self-describing light model (units, frame, per-session on/off, CCT, intensity, illuminance)
  results.json       every number behind lights.json (calibration spreads, fits, LOO, A/B tables)
  report.md          auto-generated tables
  *.jpg              side-by-side re-render checks, overlays (photos: not committed)
  room_mesh.ply      Poisson mesh used for ray casting (if no fused mesh was given)

Pipeline and methods are documented in docs/lighting.md.
"""
from __future__ import annotations
import argparse, json, math, time
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import nnls

from roomtwin.lighting_photometry import (read_exposure, load_linear, luminance_Y, xyz_from_lin, xy_from_xyz,
                                          unwhitebalance_xyz, cct_duv, planck_xy, K_METER, mired)
from roomtwin.lighting_geom import Cam, load_metric, register_photos, build_mesh, Tracer, triangulate
from roomtwin.lighting_annotations import ROOM1, POI

SESSION_GAP_MIN = 20.0
RHO_WALL = 0.75          # assumed diffuse reflectance (albedo) of the off-white wall paint / ceiling
RHO_WALL_RANGE = (0.6, 0.85)


def log(*a):
    print("[lighting]", *a, flush=True)


# ----------------------------------------------------------------------------------------------- loading
class View:
    def __init__(self, name, path, exp, cam, reduce):
        self.name, self.path, self.exp, self.cam = name, path, exp, cam
        lin, clip, full = load_linear(path, reduce)
        self.lin, self.clip = lin, clip
        self.h, self.w = lin.shape[:2]
        self.Y = luminance_Y(lin)
        self.session = None
        self.P = self.N = self.hit = None

    def lum(self, method="exif", Y=None):
        """Scene luminance (cd/m^2) of linear Y values under calibration `method`."""
        Y = self.Y if Y is None else Y
        if method == "exif":
            return Y * self.exp.lum_scale_exif()
        if method == "bv":
            return Y * (0.3 * K_METER * 2.0 ** self.exp.bv) / max(float(self.Y.mean()), 1e-6)
        raise ValueError(method)

    def scene_xyz(self, lin):
        """Linear P3 (AWB'd) -> XYZ with the camera AWB undone (approximate scene chromaticity)."""
        return unwhitebalance_xyz(xyz_from_lin(lin), self.exp.awb_cct or 6504.0)


def split_sessions(exps):
    t = {n: datetime.strptime(e.datetime, "%Y:%m:%d %H:%M:%S") for n, e in exps.items()}
    order = sorted(t, key=t.get)
    sess, label = {}, 0
    for i, n in enumerate(order):
        if i and (t[n] - t[order[i - 1]]).total_seconds() / 60 > SESSION_GAP_MIN:
            label += 1
        sess[n] = "ABCDEFG"[label]
    return sess, t


def render_gbuffer(tracer, cam, w, h):
    o, d = cam.rays(w, h)
    tt, n = tracer.cast(o, d)
    hit = np.isfinite(tt)
    P = (o.reshape(-1, 3) + d.reshape(-1, 3) * np.where(hit, tt, 0)[:, None]).reshape(h, w, 3)
    n = n.reshape(h, w, 3)
    flip = (n * d).sum(-1) > 0
    n[flip] *= -1  # normals face the camera
    return P.astype(np.float32), n.astype(np.float32), hit.reshape(h, w), tt.reshape(h, w)


# ----------------------------------------------------------------------------------------------- room planes
def find_planes(mesh, log=log):
    """Dominant wall / ceiling planes of the (gravity-aligned) mesh: Manhattan directions from the histogram of
    horizontal triangle normals, offsets from histogram peaks of n.p (area-weighted)."""
    V = np.asarray(mesh.vertices); T = np.asarray(mesh.triangles)
    mesh.compute_triangle_normals()
    Nt = np.asarray(mesh.triangle_normals)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ctr = (a + b + c) / 3
    horiz = np.abs(Nt[:, 1]) < 0.15
    ang = np.mod(np.arctan2(Nt[horiz, 2], Nt[horiz, 0]), np.pi / 2)
    hist, edges = np.histogram(ang, bins=180, range=(0, np.pi / 2), weights=area[horiz])
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(5) / 5, "same")[3:-3]
    th0 = edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2
    planes = []
    for k in range(2):
        th = th0 + k * np.pi / 2
        n = np.array([math.cos(th), 0.0, math.sin(th)])
        sel = horiz & (np.abs(Nt @ n) > 0.95)
        dist = ctr[sel] @ n
        h, e = np.histogram(dist, bins=np.arange(dist.min() - 0.05, dist.max() + 0.05, 0.02), weights=area[sel])
        hs = np.convolve(h, np.ones(3) / 3, "same")
        for _ in range(4):
            i = int(np.argmax(hs))
            if hs[i] < 0.25:  # m^2 of supporting area (smoothed)
                break
            d0 = (e[i] + e[i + 1]) / 2
            m = sel.copy(); m[sel] = np.abs(dist - d0) < 0.04
            # refine offset with area-weighted median
            dd = ctr[m] @ n
            d0 = float(np.median(dd))
            supp = float(area[m].sum())
            if supp > 0.6:
                # normal pointing into the room (towards the mesh centroid)
                c0 = np.median(ctr, axis=0)
                nn = n if (c0 @ n - d0) > 0 else -n
                off = d0 if nn is n else -d0
                behind = float(np.mean((V @ nn - off) < -0.15))
                # a room boundary has (almost) nothing behind it; furniture fronts (wardrobe) do
                kind = "wall" if behind < 0.03 else "interior_plane"
                planes.append(dict(kind=kind, n=nn, d=off, support_m2=supp, frac_behind=behind))
            hs[max(0, i - 4):i + 5] = 0
    # ceiling
    up = Nt[:, 1] < -0.9
    if up.any():
        ys = ctr[up, 1]
        h, e = np.histogram(ys, bins=np.arange(1.8, ys.max() + 0.05, 0.02), weights=area[up])
        if h.size and h.max() > 0.3:
            i = int(np.argmax(h)); y0 = float(np.median(ys[np.abs(ys - (e[i] + e[i + 1]) / 2) < 0.04]))
            planes.append(dict(kind="ceiling", n=np.array([0, -1.0, 0]), d=-y0, support_m2=float(h[i])))
    planes.append(dict(kind="floor", n=np.array([0, 1.0, 0]), d=0.0, support_m2=None))
    for p in planes:
        log(f"plane {p['kind']}: n={np.round(p['n'], 3).tolist()} d={p['d']:.3f} (n.x = d)  support={p['support_m2']} behind={p.get('frac_behind')}")
    return planes


def plane_label(P, N, planes, tol=0.03):
    """Index of the wall/ceiling plane each point lies on (-1 none). n.x = d with n pointing into the room."""
    lab = np.full(P.shape[:-1], -1, int)
    for i, p in enumerate(planes):
        if p["kind"] not in ("wall", "ceiling"):
            continue
        on = (np.abs(P @ p["n"] - p["d"]) < tol) & ((N @ p["n"]) > 0.85)
        lab[on & (lab < 0)] = i
    return lab


# ----------------------------------------------------------------------------------------------- source geometry
def _blob_axis(view_lin, clip, bbox, scale):
    """Saturated pixels inside bbox (full-res px) of a reduced image -> (pts full-res, centroid, axis dir, ends, cut flags)."""
    x0, y0, x1, y1 = [int(round(v / scale)) for v in bbox]
    sub = clip[y0:y1, x0:x1] & (view_lin[y0:y1, x0:x1].min(-1) > 0.9)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, 4]))
    ys, xs = np.nonzero(lab == k)
    pts = (np.stack([xs + x0, ys + y0], 1) + 0.5) * scale
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]
    proj = (pts - c) @ ax
    ends = [c + ax * np.percentile(proj, 0.5), c + ax * np.percentile(proj, 99.5)]
    H, W = clip.shape
    cut = [bool(e[0] < 2 * scale or e[1] < 2 * scale or e[0] > (W - 2) * scale or e[1] > (H - 2) * scale) for e in ends]
    return dict(pts=pts, c=c, axis=ax, ends=ends, cut=cut, width_px=float(2 * np.sqrt(s[1] ** 2 / len(pts)) * 2))


def triangulate_line(cams, obs):
    """3D line from 2D line observations: each view gives the plane through its camera centre and the image line;
    the 3D line is the least-squares intersection. obs: {name: (c, axis)} full-res px. Returns (point, dir)."""
    planes = []
    for n, (c, ax) in obs.items():
        cam = cams[n]
        p1 = np.array([*c, 1.0]); p2 = np.array([*(c + 100 * ax), 1.0])
        l = np.cross(p1, p2)                    # image line
        P = cam.K @ np.hstack([cam.R, cam.t[:, None]])
        pi = P.T @ l                            # plane (4,)
        pi /= np.linalg.norm(pi[:3])
        planes.append(pi)
    A = np.array(planes)
    d = np.linalg.svd(A[:, :3])[2][-1]          # direction: orthogonal to all plane normals
    # point: least-squares closest to all planes, with min-norm along d
    x0 = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]
    return x0, d / np.linalg.norm(d), A


def closest_on_line_to_ray(x0, d, C, r):
    """Point on line x0 + s d closest to the ray C + u r."""
    w = x0 - C
    a, b, c = d @ d, d @ r, r @ r
    dd, e = d @ w, r @ w
    den = a * c - b * b
    s = (b * e - c * dd) / den
    u = (a * e - b * dd) / den
    return x0 + s * d, float(np.linalg.norm(x0 + s * d - (C + u * r)))


def pixel_ray(cam, uv):
    Kinv = np.linalg.inv(cam.K)
    r = cam.R.T @ (Kinv @ np.array([uv[0], uv[1], 1.0]))
    return cam.C, r / np.linalg.norm(r)


def lift_pixel(tracer, cam, uv):
    C, r = pixel_ray(cam, uv)
    t, n = tracer.cast(C[None].astype(np.float32), r[None].astype(np.float32))
    return (C + r * t[0]) if np.isfinite(t[0]) else None


def nearest_plane(planes, X, kinds=("wall",)):
    best = None
    for p in planes:
        if p["kind"] not in kinds:
            continue
        dist = abs(X @ p["n"] - p["d"])
        if best is None or dist < best[0]:
            best = (dist, p)
    return best


def locate_sources(views, cams, tracer, planes, reduce, ann=ROOM1):
    out = {}
    V = {v.name: v for v in views}
    # --- tube light: 3D line from blob axes, ends from un-cut views; A/B: line-triangulation vs ray->wall lift
    tube = ann["tube_light"]; obs, ends_obs = {}, []
    for n, b in tube["blobs"].items():
        if n not in V or n not in cams:
            continue
        r = _blob_axis(V[n].lin, V[n].clip, b["bbox"], cams[n].width / V[n].w)
        if r is None:
            continue
        obs[n] = (r["c"], r["axis"])
        for e, cut in zip(r["ends"], r["cut"]):
            if not cut:
                ends_obs.append((n, e))
    x0, d, Apl = triangulate_line(cams, obs)
    if d[0] < 0:
        d = -d
    pts, miss = [], []
    for n, e in ends_obs:
        C, r = pixel_ray(cams[n], e)
        p, m = closest_on_line_to_ray(x0, d, C, r)
        pts.append(((p - x0) @ d, n, m))
    s_vals = np.array([s for s, _, _ in pts])
    s_mid = (s_vals.min() + s_vals.max()) / 2
    lo = [s for s in s_vals if s < s_mid]; hi = [s for s in s_vals if s >= s_mid]
    T0, T1 = x0 + d * np.mean(lo), x0 + d * np.mean(hi)          # (B) free 3D line triangulation
    # (A) primary: the batten sits on the wall -> intersect end rays with the wall plane, 4 cm proud of it
    wp = nearest_plane(planes, (T0 + T1) / 2)
    nW, dW = wp[1]["n"], wp[1]["d"] + 0.04
    ends3 = []
    for n, e in ends_obs:
        C, r = pixel_ray(cams[n], e)
        X = C + (dW - nW @ C) / (nW @ r) * r
        ends3.append((n, X))
    ref_dir = T1 - T0
    sv = np.array([(X - T0) @ ref_dir for _, X in ends3])
    mid = (sv.min() + sv.max()) / 2
    E0 = np.array([X for (_, X), s_ in zip(ends3, sv) if s_ < mid]); E1 = np.array([X for (_, X), s_ in zip(ends3, sv) if s_ >= mid])
    P0, P1 = E0.mean(0), E1.mean(0)
    out["tube_light"] = dict(
        type=tube["type"], kind="segment", p0=P0, p1=P1, centre=(P0 + P1) / 2, length=float(np.linalg.norm(P1 - P0)),
        wall_normal=nW, method="end rays ∩ wall plane (+4 cm)",
        end_spread_m=dict(p0=float(np.linalg.norm(E0 - P0, axis=1).max()), p1=float(np.linalg.norm(E1 - P1, axis=1).max()),
                          n_obs=[len(E0), len(E1)]),
        check_free_line_triangulation=dict(p0=T0, p1=T1, length=float(np.linalg.norm(T1 - T0)),
                                           dist_to_wall=[float(T0 @ nW - wp[1]["d"]), float(T1 @ nW - wp[1]["d"])],
                                           ray_line_miss_m=[float(m) for _, _, m in pts]),
        views=list(obs), end_obs=[(n, e.tolist()) for n, e in ends_obs])
    # --- point-like sources: DLT triangulation; A/B vs mesh lift from each view
    for key in ("desk_lamp", "ring_light", "monitor"):
        a = ann[key]
        uvs = {n: uv for n, uv in a["points"].items() if n in cams}
        uvsB = {n: uv for n, uv in a.get("points_B", {}).items() if n in cams}
        res = dict(type=a["type"], kind="point")
        if len(uvs) >= 2:
            X, err = triangulate(cams, uvs)
            res.update(position=X, reproj_px=err, views=list(uvs))
            res["mesh_lift"] = {n: (lambda q: None if q is None else q.tolist())(lift_pixel(tracer, cams[n], uv)) for n, uv in uvs.items()}
        lifts = [lift_pixel(tracer, cams[n], uv) for n, uv in uvs.items()]
        lifts = [x for x in lifts if x is not None]
        if lifts:
            res["position_mesh_lift_median"] = np.median(np.array(lifts), 0)
        if len(uvsB) >= 2:
            XB, errB = triangulate(cams, uvsB)
            res.update(position_B=XB, reproj_px_B=errB)
        out[key] = res
    # --- window: plane from mesh-lifted points along the clicked frame (mode of the offset along the Manhattan wall
    #     normal closest to the viewing direction; the curtain in front of it is a minority), corners = rays ∩ plane
    w = ann["window"]; n0 = next(iter(w["corners"]))
    if n0 in cams:
        q = np.array(w["corners"][n0], float)
        lifted, edge_pts = [], []
        for i in range(4):
            a_, b_ = q[i], q[(i + 1) % 4]
            for f_ in np.linspace(0.05, 0.95, 12):
                X = lift_pixel(tracer, cams[n0], a_ + f_ * (b_ - a_))
                if X is not None:
                    edge_pts.append(X)
        lifted = [lift_pixel(tracer, cams[n0], uv) for uv in q]
        edge_pts = np.array(edge_pts)
        view_dir = cams[n0].R[2]
        walls = [p for p in planes if p["kind"] == "wall"]
        nrm = max((p["n"] for p in walls), key=lambda n: abs(n @ view_dir))
        nrm = nrm if nrm @ view_dir < 0 else -nrm          # pointing back into the room (towards the camera)
        off = edge_pts @ nrm
        h_, e_ = np.histogram(off, bins=np.arange(off.min() - 0.03, off.max() + 0.06, 0.03))
        k_ = int(np.argmax(h_)); d0 = float(np.median(off[(off >= e_[k_] - 0.03) & (off <= e_[k_ + 1] + 0.03)]))
        corners = []
        for uv in q:
            C, r = pixel_ray(cams[n0], uv)
            corners.append(C + (d0 - nrm @ C) / (nrm @ r) * r)
        corners = np.array(corners)
        out["window"] = dict(type=w["type"], kind="rect", corners=corners, centre=corners.mean(0), normal_into_room=nrm,
                             plane_offset=d0, plane_support_frac=float(np.mean(np.abs(off - d0) < 0.05)),
                             width=float((np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2),
                             height=float((np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2),
                             mesh_lift_corners=[None if x is None else x.tolist() for x in lifted])
    # --- fairy lights: small saturated blobs in the bboxes, lifted onto the mesh
    f = ann["fairy_lights"]; pts3 = []
    for n, bb in f["bbox"].items():
        if n not in V or n not in cams:
            continue
        v = V[n]; s = cams[n].width / v.w
        x0_, y0_, x1_, y1_ = [int(round(q / s)) for q in bb]
        sub = v.clip[y0_:y1_, x0_:x1_] & (v.lin[y0_:y1_, x0_:x1_].min(-1) > 0.85)
        nb, lab, st, cen = cv2.connectedComponentsWithStats(sub.astype(np.uint8), 8)
        for i in range(1, nb):
            if 1 <= st[i, 4] <= 60:
                uv = (cen[i] + [x0_, y0_] + 0.5) * s
                X = lift_pixel(tracer, cams[n], uv)
                if X is not None:
                    pts3.append(X)
    if pts3:
        pts3 = np.array(pts3)
        out["fairy_lights"] = dict(type=f["type"], kind="point_cluster", points=pts3, centre=np.median(pts3, 0),
                                   extent=np.percentile(pts3, 95, 0) - np.percentile(pts3, 5, 0), n_points=len(pts3))
    return out


def overlay_sources(views, geo, out):
    """Draw every located source re-projected into every registered photo (visual check of the 3D positions)."""
    for v in views:
        if v.cam is None:
            continue
        img = (np.clip(v.lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
        sc = v.w / v.cam.width
        def P2(X):
            uv, z = v.cam.project(np.atleast_2d(np.asarray(X, float)))
            return [(int(a * sc), int(b * sc)) if zz > 0 else None for (a, b), zz in zip(uv, z)]
        t = geo["tube_light"]; a, b = P2([t["p0"], t["p1"]])
        if a and b:
            cv2.line(img, a, b, (255, 255, 0), 2)
        for key, col in (("desk_lamp", (0, 165, 255)), ("ring_light", (255, 0, 255)), ("monitor", (0, 255, 0))):
            g = geo.get(key, {})
            for pk, mark in (("position", cv2.MARKER_CROSS), ("position_B", cv2.MARKER_TILTED_CROSS)):
                if g.get(pk) is not None:
                    p = P2(g[pk])[0]
                    if p:
                        cv2.drawMarker(img, p, col, mark, 18, 2)
        if "window" in geo:
            c = [p for p in P2(geo["window"]["corners"])]
            if all(c):
                cv2.polylines(img, [np.array(c, np.int32)], True, (255, 200, 0), 2)
        if "fairy_lights" in geo:
            for p in P2(geo["fairy_lights"]["points"]):
                if p:
                    cv2.circle(img, p, 4, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"sources_{v.name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ----------------------------------------------------------------------------------------------- light transport
def fibonacci_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)


class SourceModel:
    """Emitter as point samples with an angular lobe. Each sample radiates (I0 / M) * lobe(w) cd toward w.
    g(P, n) = sum_k lobe(w_k) cos(theta_k) / r_k^2 / M * V_k   =>  E (lux) = I0 * g."""

    def __init__(self, name, samples, lobe, flux_per_cd, note=""):
        self.name, self.samples, self.lobe, self.flux_per_cd, self.note = name, np.asarray(samples, float), lobe, flux_per_cd, note

    def g(self, P, Nrm, tracer=None, eps=0.02, vis_cache=None):
        g = np.zeros(len(P))
        M = len(self.samples)
        for k, s in enumerate(self.samples):
            v = P - s
            r2 = (v * v).sum(1)
            w = v / np.sqrt(r2)[:, None]
            cos_r = np.clip(-(Nrm * w).sum(1), 0, None)
            val = self.lobe(w) * cos_r / np.maximum(r2, 1e-4) / M
            if tracer is not None:
                m = val > 0
                vis = np.zeros(len(P), bool)
                if m.any():
                    vis[m] = tracer.visible(P[m] + Nrm[m] * 0.01, np.broadcast_to(s, (m.sum(), 3)), eps=eps)
                val = val * vis
            g += val
        return g


def lobe_flux(lobe, n=20000):
    d = fibonacci_dirs(n)
    return float(lobe(d).mean() * 4 * np.pi)  # lm per cd of peak intensity


def make_sources(geo, lamp_axis=np.array([0, -1.0, 0]), n_tube=16, which="A"):
    srcs = {}
    t = geo["tube_light"]
    ax = (t["p1"] - t["p0"]) / t["length"]
    nw = t["wall_normal"] if t["wall_normal"] is not None else np.array([0, -1.0, 0])
    off = nw * 0.04
    S = t["p0"] + np.outer((np.arange(n_tube) + 0.5) / n_tube, t["p1"] - t["p0"]) + off

    def tube_lobe(w, ax=ax, nw=nw):
        sin_ax = np.sqrt(np.clip(1 - (w @ ax) ** 2, 0, 1))
        return sin_ax * np.clip(((w @ nw) + 0.2) / 0.4, 0, 1)
    srcs["tube_light"] = SourceModel("tube_light", S, tube_lobe, lobe_flux(tube_lobe),
                                     "line source: I(w) = I0 sin(angle to tube axis), back half-space (into the wall) blocked")

    def tube_iso(w, nw=nw):
        return np.clip(((w @ nw) + 0.2) / 0.4, 0, 1)
    srcs["tube_light_iso"] = SourceModel("tube_light_iso", S, tube_iso, lobe_flux(tube_iso),
                                         "same samples, half-space isotropic part (light along the tube axis: end caps, diffuser scatter)")
    L = geo["desk_lamp"]
    pos = L.get("position_B") if (which == "B" and L.get("position_B") is not None) else L["position"]
    a = lamp_axis / np.linalg.norm(lamp_axis)
    u = np.cross(a, [1, 0, 0]); u = u if np.linalg.norm(u) > 0.1 else np.cross(a, [0, 0, 1]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    ring = [pos + 0.065 * (math.cos(th) * u + math.sin(th) * v) + 0.02 * a for th in np.linspace(0, 2 * np.pi, 8, endpoint=False)]

    def lamp_lobe(w, a=a):
        return np.clip(w @ a, 0, None)
    srcs["desk_lamp"] = SourceModel("desk_lamp", ring, lamp_lobe, lobe_flux(lamp_lobe),
                                    "ring head (r=6.5 cm, 8 samples), Lambertian lobe about the head axis")
    if "fairy_lights" in geo:
        fp = geo["fairy_lights"]["points"]
        if len(fp) > 12:
            fp = fp[np.linspace(0, len(fp) - 1, 12).astype(int)]
        iso = lambda w: np.ones(len(w))
        srcs["fairy_lights"] = SourceModel("fairy_lights", fp + np.array([0, 0.02, 0]), iso, 4 * np.pi, "isotropic points along the string")
    return srcs


def make_bounce(geo, tracer, r=0.15):
    """Virtual upward Lambertian disk where the lamp's down-light lands (white lamp base + tray under the head)."""
    L = geo["desk_lamp"]["position"]
    t, n = tracer.cast(np.array([L + [0, -0.05, 0]], np.float32), np.array([[0, -1.0, 0]], np.float32))
    if not np.isfinite(t[0]):
        return None
    c = L + np.array([0, -0.05 - t[0] + 0.02, 0])
    S = [c] + [c + r * np.array([math.cos(a), 0, math.sin(a)]) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    geo["desk_lamp"]["bounce_centre"] = c
    up = lambda w: np.clip(w[:, 1], 0, None)
    return SourceModel("lamp_bounce", S, up, math.pi, "upward Lambertian disk under the lamp (r=15 cm)")


def window_g(geo, P, Nrm, tracer=None, n=6):
    """Irradiance per unit window luminance: E = L_w * sum_k A_k cos(th_w) cos(th_r) / r^2 * V."""
    w = geo["window"]; c = w["corners"]; nw = w["normal_into_room"]
    g = np.zeros(len(P))
    A = w["width"] * w["height"] / (n * n)
    for i in range(n):
        for j in range(n):
            a_, b_ = (i + 0.5) / n, (j + 0.5) / n
            s = (1 - b_) * ((1 - a_) * c[0] + a_ * c[1]) + b_ * ((1 - a_) * c[3] + a_ * c[2]) + nw * 0.03
            v = P - s; r2 = (v * v).sum(1); wv = v / np.sqrt(r2)[:, None]
            val = A * np.clip(wv @ nw, 0, None) * np.clip(-(Nrm * wv).sum(1), 0, None) / np.maximum(r2, 1e-3)
            if tracer is not None:
                m = val > 0
                vis = np.zeros(len(P), bool)
                if m.any():
                    vis[m] = tracer.visible(P[m] + Nrm[m] * 0.01, np.broadcast_to(s, (m.sum(), 3)), eps=0.03)
                val = val * vis
            g += val
    return g


class Gather:
    """Measured indirect light: every mesh vertex gets the median luminance it shows in the session's photos
    (visibility-checked); irradiance at x is gathered over the hemisphere by ray casting:
        E_ind(x) = pi * mean_{cosine-weighted rays} L(hit)
    Vertices on the emitters (tube, lamp head) are zeroed - their light is the direct terms. Unseen surfaces get the
    median luminance of the seen ones (flagged by the coverage figure)."""

    def __init__(self, mesh, tracer, vs, geo, cal, ref=None, log=log):
        V = np.asarray(mesh.vertices); self.T = np.asarray(mesh.triangles); self.tracer = tracer
        vals = np.full((len(vs), len(V)), np.nan, np.float32)
        for i, v in enumerate(vs):
            uv, z = v.cam.project(V, v.w, v.h)
            ui, vi = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            ok = (z > 0.1) & (ui >= 0) & (ui < v.w) & (vi >= 0) & (vi < v.h)
            ii = np.flatnonzero(ok)
            d = np.linalg.norm(v.P[vi[ii], ui[ii]] - V[ii], axis=1)
            ii = ii[(d < 0.03 + 0.01 * z[ii]) & v.hit[vi[ii], ui[ii]]]
            vals[i, ii] = v.lum(cal)[vi[ii], ui[ii]]
        with np.errstate(all="ignore"):
            Lv = np.nanmedian(vals, 0)
        seen = np.isfinite(Lv)
        self.raw, self.seen = Lv.copy(), seen.copy()
        self.ref_ratio = None
        if ref is not None:  # fill surfaces unseen in this session from the other session, scaled by the common ratio
            both = seen & ref.seen & (Lv > 0) & (ref.raw > 0)
            if both.sum() > 1000:
                self.ref_ratio = float(np.median(Lv[both] / ref.raw[both]))
                use = ~seen & ref.seen
                Lv[use] = ref.raw[use] * self.ref_ratio
                seen = np.isfinite(Lv)
        t = geo["tube_light"]; ab = t["p1"] - t["p0"]
        s_ = np.clip(((V - t["p0"]) @ ab) / (ab @ ab), 0, 1)
        emit = (np.linalg.norm(V - (t["p0"] + s_[:, None] * ab), axis=1) < 0.12) | (np.linalg.norm(V - geo["desk_lamp"]["position"], axis=1) < 0.10)
        self.fill = float(np.median(Lv[seen & ~emit]))
        Lv[~seen] = self.fill
        Lv[emit] = 0.0
        self.Lv = Lv
        self.coverage = float(seen.mean())
        self.coverage_own = float(self.seen.mean())
        log(f"gather: vertex luminance coverage own {self.coverage_own:.2f} / with other session {self.coverage:.2f} "
            f"(ratio {self.ref_ratio}), fill {self.fill:.2f} cd/m2, emitter verts {int(emit.sum())}")

    def E(self, P, N, n=48, seed=0, chunk=20000):
        rng = np.random.default_rng(seed)
        out = np.zeros(len(P)); unseen_w = np.zeros(len(P))
        u1, u2 = rng.random(n), rng.random(n)
        r, phi = np.sqrt(u1), 2 * np.pi * u2
        loc = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u1)], 1)  # cosine-weighted, z = normal
        for a in range(0, len(P), chunk):
            p, nn = P[a:a + chunk], N[a:a + chunk]
            t1 = np.cross(nn, np.where(np.abs(nn[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]))
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(nn, t1)
            d = loc[None, :, 0:1] * t1[:, None] + loc[None, :, 1:2] * t2[:, None] + loc[None, :, 2:3] * nn[:, None]
            o = np.repeat(p + nn * 0.01, n, 0)
            th, _, pid = self.tracer.cast(o.astype(np.float32), d.reshape(-1, 3).astype(np.float32), prim=True)
            hit = np.isfinite(th)
            Lh = np.full(len(th), self.fill)
            Lh[hit] = self.Lv[self.T[pid[hit]]].mean(1)
            out[a:a + chunk] = np.pi * Lh.reshape(-1, n).mean(1)
        return out


# ----------------------------------------------------------------------------------------------- fitting
def robust_nnls(G, y, w=None, iters=4, k=2.5, cens=None, offset=None):
    """NNLS in luminance with iterative trimming on the log residual. Returns coef, inlier mask, stats.
    cens: boolean mask of right-censored samples (clipped pixels: y is a lower bound, L >= y). They are fitted
    EM-style: their target is max(y, prediction), so they can only push the model up, never down."""
    cens = np.zeros(len(y), bool) if cens is None else cens
    off = np.zeros(len(y)) if offset is None else offset
    m = np.ones(len(y), bool)
    w = np.ones(len(y)) if w is None else w
    yt = y.copy()
    for it in range(iters + 4 * cens.any()):
        sw = np.sqrt(w[m] / np.maximum(y[m], 1e-3))  # ~ relative error weighting
        coef, _ = nnls(G[m] * sw[:, None], (yt[m] - off[m]) * sw)
        pred = G @ coef + off
        yt = np.where(cens, np.maximum(y, pred), y)
        lr = np.log2(np.maximum(pred, 1e-6) / np.maximum(yt, 1e-6))
        med = np.median(lr[m & ~cens]); mad = 1.4826 * np.median(np.abs(lr[m & ~cens] - med)) + 1e-3
        m_new = (np.abs(lr - med) < k * mad) | cens
        if (m_new == m).all() and it >= iters:
            break
        m = m_new
    y = np.where(cens, yt, y)
    m = m & ~cens
    pred = G @ coef + off
    lr = np.log2(np.maximum(pred, 1e-6) / np.maximum(y, 1e-6))
    return coef, m, dict(rms_log2=float(np.sqrt(np.mean(lr[m] ** 2))), mad_log2=float(1.4826 * np.median(np.abs(lr[m]))),
                         bias_log2=float(np.median(lr[m])), inlier_frac=float(m.mean()), n=int(len(y)),
                         r2_lin=float(1 - np.sum((pred[m] - y[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)))


def lamp_axis_candidates(n=64):
    """Head-axis hypotheses over the whole sphere (the head can be tilted towards the wall or the desk)."""
    return [np.array([0, -1.0, 0])] + list(fibonacci_dirs(n))


# ----------------------------------------------------------------------------------------------- main pipeline
def run(method_dir, out_dir, images="data/room1/images", reduce=8, render_reduce=4, cal="exif", mesh_path=None,
        render_views=("IMG_7280", "IMG_7285")):
    t0 = time.time()
    md, out = Path(method_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    R = dict(method_dir=str(md), generated=datetime.now().isoformat(timespec="seconds"))

    # ---- exposures, sessions
    paths = {p.stem: p for p in sorted(Path(images).glob("*")) if p.suffix.lower() in (".jpg", ".jpeg")}
    exps = {n: read_exposure(p) for n, p in paths.items()}
    sess, ts = split_sessions(exps)
    R["exposures"] = {n: dict(e.as_dict(), session=sess[n]) for n, e in exps.items()}
    log("sessions:", {s: [n for n in sess if sess[n] == s] for s in sorted(set(sess.values()))})

    # ---- cameras
    cams, depths, confs, pts, cols = load_metric(md)
    missing = [n for n in paths if n not in cams]
    reg = {}
    if missing:
        log(f"{len(missing)} photos not in the recon -> trying SIFT+PnP registration: {missing}")
        reg = register_photos(missing, images, cams, depths, confs, log=log)
        cams.update(reg)
    R["cameras"] = {n: dict(source=c.source, C=c.C.tolist(), info=c.info) for n, c in cams.items()}
    R["unregistered"] = [n for n in paths if n not in cams]

    # ---- mesh
    import open3d as o3d
    fused = md / "fused" / "mesh.ply"
    if mesh_path is None and fused.exists():
        mesh_path = fused
    if mesh_path:
        mesh = o3d.io.read_triangle_mesh(str(mesh_path)); mesh.compute_vertex_normals()
        R["mesh"] = dict(source=str(mesh_path))
    else:
        mesh = build_mesh(pts, cols, log=log)
        o3d.io.write_triangle_mesh(str(out / "room_mesh.ply"), mesh)
        R["mesh"] = dict(source="poisson(metric.ply points, voxel 2 cm, depth 9)", path=str(out / "room_mesh.ply"))
    R["mesh"].update(n_vertices=len(mesh.vertices), n_triangles=len(mesh.triangles))
    tracer = Tracer(mesh)
    planes = find_planes(mesh)
    R["planes"] = [dict(kind=p["kind"], n=np.round(p["n"], 4).tolist(), d=round(p["d"], 4), support_m2=p["support_m2"],
                        frac_mesh_behind=p.get("frac_behind")) for p in planes]
    del pts, cols

    # ---- views + g-buffers
    views = []
    for n in sorted(paths):
        v = View(n, paths[n], exps[n], cams.get(n), reduce)
        v.session = sess[n]
        if v.cam is not None:
            v.P, v.N, v.hit, _ = render_gbuffer(tracer, v.cam, v.w, v.h)
            # geometry check vs the recon's own depth (where available): reject pixels where the mesh disagrees
            v.geo_ok = v.hit.copy()
            if n in depths:
                D = cv2.resize(depths[n], (v.w, v.h), interpolation=cv2.INTER_NEAREST)
                z = ((v.P - v.cam.C) @ v.cam.R[2])
                v.geo_ok &= np.abs(z - D) < 0.03 * D
            v.label = plane_label(v.P, v.N, planes)
        views.append(v)
    V = {v.name: v for v in views}
    for v in views:
        e = v.exp
        log(f"{v.name} [{v.session}] t=1/{1 / e.t:.0f} N={e.N} ISO={e.S:.0f} Bv={e.bv:+.2f} (expo-implied {e.bv_from_exposure:+.2f}) "
            f"AWB={e.awb_cct} K  meanY={v.Y.mean():.3f} cam={'yes' if v.cam is not None else 'NO'}")

    # ---- light-source geometry (session A cams)
    geo = locate_sources(views, cams, tracer, planes, reduce)
    R["sources_geometry"] = _jsonable(geo)
    overlay_sources(views, geo, out)
    for k, g in geo.items():
        log(k, {kk: (np.round(vv, 3).tolist() if isinstance(vv, np.ndarray) and vv.size <= 12 else vv)
                for kk, vv in g.items() if kk in ("p0", "p1", "length", "position", "reproj_px", "centre", "width", "height", "position_B", "reproj_px_B", "n_points", "end_spread_m", "check_free_line_triangulation")})

    # ---- matte-surface samples (walls + ceiling), with exclusions near emitters / window
    tube = geo["tube_light"]; lamp = geo["desk_lamp"]["position"]
    mon = geo.get("monitor", {}).get("position_mesh_lift_median")
    win = geo.get("window")

    def matte_mask(v):
        m = v.geo_ok & (v.label >= 0) & ~cv2.dilate(v.clip.astype(np.uint8), np.ones((3, 3))).astype(bool)
        P = v.P
        # distance to tube segment
        a, b = tube["p0"], tube["p1"]; ab = b - a
        s = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        dt = np.linalg.norm(P - (a + s[..., None] * ab), axis=-1)
        m &= dt > 0.15
        m &= np.linalg.norm(P - lamp, axis=-1) > 0.12
        if mon is not None:  # glossy black monitor leaning on the wall reflects the bright wall -> not paint
            m &= ~((np.abs(P[..., 0] - mon[0]) < 0.6) & (np.abs(P[..., 1] - mon[1]) < 0.45) & (np.abs(P[..., 2] - mon[2]) < 0.6))
        if win is not None:
            c = win["corners"]; nw = win["normal_into_room"]
            e1, e2 = c[1] - c[0], c[3] - c[0]
            q = P - c[0]
            u_, w_ = (q @ e1) / (e1 @ e1), (q @ e2) / (e2 @ e2)
            inwin = (u_ > -0.03) & (u_ < 1.03) & (w_ > -0.03) & (w_ < 1.03) & (np.abs(q @ nw) < 0.3)
            m &= ~inwin
        # low local texture (log-Y gradient), removes edges of notes, cracks, cables
        lY = np.log(np.maximum(v.Y, 1e-4))
        gx = cv2.Sobel(lY, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lY, cv2.CV_32F, 0, 1, ksize=3)
        m &= cv2.blur(np.hypot(gx, gy), (5, 5)) < 0.6
        # white-paint brightness gate: dark objects that sit on a wall plane (monitor leaning on the wall, black
        # frames, wardrobe side) are not paint. Delivered-image luma > ~64/255 (linear Y > 0.05).
        m &= v.Y > 0.05
        return m

    # desk-top plane: mode of the height of up-facing surfaces 0.6-0.9 m within 1.6 m (horizontally) of the lamp
    hs = np.concatenate([v.P[(v.N[..., 1] > 0.95) & v.geo_ok & (v.P[..., 1] > 0.6) & (v.P[..., 1] < 0.9) &
                             (np.linalg.norm((v.P - lamp)[..., [0, 2]], axis=-1) < 1.6)][:, 1] for v in views if v.cam is not None])
    hh, he = np.histogram(hs, bins=np.arange(0.6, 0.9, 0.01)); desk_y = float(he[np.argmax(hh)] + 0.005)
    R["desk_top_height_m"] = desk_y
    log(f"desk top plane y = {desk_y:.3f} m")

    def desk_mask(v):
        m = v.geo_ok & (v.N[..., 1] > 0.95) & (np.abs(v.P[..., 1] - desk_y) < 0.02)
        m &= np.linalg.norm((v.P - lamp)[..., [0, 2]], axis=-1) < 1.6
        m &= ~cv2.dilate(v.clip.astype(np.uint8), np.ones((3, 3))).astype(bool)
        lY = np.log(np.maximum(v.Y, 1e-4))
        gx = cv2.Sobel(lY, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lY, cv2.CV_32F, 0, 1, ksize=3)
        m &= cv2.blur(np.hypot(gx, gy), (5, 5)) < 0.6
        return m

    def censored_mask(v):
        """Clipped wall/ceiling pixels (L >= L_sat), away from the tube itself (an emitter on the wall)."""
        P = v.P
        a, b = tube["p0"], tube["p1"]; ab = b - a
        s_ = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        m = v.clip & v.geo_ok & (v.label >= 0) & (np.linalg.norm(P - (a + s_[..., None] * ab), axis=-1) > 0.3)
        m &= np.linalg.norm(P - lamp, axis=-1) > 0.08
        if mon is not None:
            m &= ~((np.abs(P[..., 0] - mon[0]) < 0.6) & (np.abs(P[..., 1] - mon[1]) < 0.45) & (np.abs(P[..., 2] - mon[2]) < 0.6))
        return cv2.erode(m.astype(np.uint8), np.ones((3, 3))).astype(bool)

    for v in views:
        v.matte = matte_mask(v) if v.cam is not None else None
        v.desk = desk_mask(v) if v.cam is not None else None
        v.censored = censored_mask(v) if v.cam is not None else None
        if v.matte is not None:
            img = (np.clip(v.lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy()
            img[v.matte] = (0.5 * img[v.matte] + [0, 90, 0]).astype(np.uint8)
            img[v.desk] = (0.5 * img[v.desk] + [90, 0, 90]).astype(np.uint8)
            img[v.censored] = [255, 0, 0]
            cv2.imwrite(str(out / f"matte_{v.name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])

    # ---- (1) photometric calibration check: same 3D wall/ceiling cell, different photos
    R["calibration"] = calibration_check(views, cell=0.10)
    for meth, c in R["calibration"].items():
        log(f"calibration [{meth}]: within-session spread {c['within_session']}")

    # ---- window luminance / colour (photometric, no geometry needed beyond the box)
    R["window_photometry"] = window_photometry(V, ROOM1["window"], cal)

    # ---- (2) inverse rendering fits per session
    fits, gathers, fits_gather = {}, {}, {}
    for s in sorted(set(sess.values())):
        vs = [v for v in views if v.session == s and v.cam is not None and v.matte is not None and v.matte.sum() > 500]
        if len(vs) < 2:
            log(f"session {s}: {len(vs)} registered views -> no 3D fit")
            continue
        gth = Gather(mesh, tracer, vs, geo, cal, ref=next(iter(gathers.values()), None))
        gathers[s] = gth
        Lw = R["window_photometry"].get("L_cd_m2") if s == "A" else 0.0
        # primary: constant-ambient model (best fit + LOO); A/B: measured-indirect (gather) model
        fits[s] = fit_session(s, vs, geo, tracer, cal, Lw, model="const")
        fg = fit_session(s, vs, geo, tracer, cal, Lw, model="gather", gather=gth)
        fg["gather_info"] = dict(coverage_own=gth.coverage_own, coverage=gth.coverage, ratio_to_other_session=gth.ref_ratio, fill_cd_m2=gth.fill)
        fits_gather[s] = fg
    for s_, f in fits.items():
        f["clip_check"] = clip_check([v for v in views if v.session == s_ and v.cam is not None], f, geo, tracer, planes, cal)
        log(f"clip check {s_}: {f['clip_check']}")
    R["fits"] = {s: {k: v for k, v in f.items() if not k.startswith("_")} for s, f in fits.items()}
    R["fits_gather_model"] = {s: {k: v for k, v in f.items() if not k.startswith("_") and k != "alternatives"} for s, f in fits_gather.items()}

    # ---- (3) colour per source + ambient WB A/B
    R["colour"] = colour_analysis(views, fits, geo, sess)

    # ---- (4) illuminance at points of interest, two methods
    R["illuminance"] = illuminance_report(fits, geo, tracer, planes, cams, views, cal)
    R["illuminance_gather_model"] = illuminance_report(fits_gather, geo, tracer, planes, cams, views, cal)

    # ---- (4b) coarse illuminance grid at subject height (for framing decisions / a viewer overlay)
    R["grid_1p2m"] = {s_: illuminance_grid(f, geo, tracer, planes, out, s_) for s_, f in fits.items()}

    # ---- (5) re-render check images
    R["render_check"] = {}
    for s, f in fits.items():
        for n in render_views:
            if n in V and V[n].session == s:
                R["render_check"][n] = render_check(V[n], [v for v in views if v.session == s and v is not V[n] and v.cam is not None],
                                                    f, geo, tracer, cal, out, render_reduce)
    # ---- outputs
    lights = build_lights_json(R, geo, fits, sess)
    (out / "lights.json").write_text(json.dumps(_jsonable(lights), indent=1))
    (out / "results.json").write_text(json.dumps(_jsonable(R), indent=1))
    (out / "report.md").write_text(make_report(R, lights))
    log(f"done in {time.time() - t0:.0f} s -> {out}")
    return R, lights


# ----------------------------------------------------------------------------------------------- pieces
def calibration_check(views, cell=0.10):
    """Average luminance of matte wall/ceiling pixels per 3D cell (10 cm) per photo; compare photos seeing the same
    cell. Spread is reported in EV (log2). Matte paint => view-independent luminance, so any spread within a session is
    calibration error (exposure metadata vs Apple's tone mapping / local HDR) + residual geometry error."""
    res = {}
    for meth in ("exif", "bv"):
        cells = {}
        for v in views:
            if v.cam is None or v.matte is None:
                continue
            m = v.matte
            L = v.lum(meth)[m]
            key = np.floor(v.P[m] / cell).astype(int)
            k1 = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
            uk, inv, cnt = np.unique(k1, return_inverse=True, return_counts=True)
            sumL = np.bincount(inv, np.log2(np.maximum(L, 1e-4)))
            for k, sL, c in zip(uk, sumL, cnt):
                if c >= 4:
                    cells.setdefault(int(k), {})[v.name] = (sL / c, v.session)
        per_view_dev = {}
        within, across = [], []
        for k, d in cells.items():
            for s in set(x[1] for x in d.values()):
                vals = {n: x[0] for n, x in d.items() if x[1] == s}
                if len(vals) >= 2:
                    mu = np.mean(list(vals.values()))
                    for n, x in vals.items():
                        per_view_dev.setdefault(n, []).append(x - mu)
                        within.append(abs(x - mu))
            sA = [x[0] for x in d.values() if x[1] == "A"]; sB = [x[0] for x in d.values() if x[1] == "B"]
            if sA and sB:
                across.append(np.mean(sB) - np.mean(sA))
        pv = {n: dict(median_dev_ev=float(np.median(x)), n_cells=len(x)) for n, x in per_view_dev.items()}
        within = np.array(within)
        res[meth] = dict(
            within_session=dict(n_cell_obs=int(len(within)), median_abs_dev_ev=float(np.median(within)) if len(within) else None,
                                p90_abs_dev_ev=float(np.percentile(within, 90)) if len(within) else None,
                                median_abs_dev_pct=float((2 ** np.median(within) - 1) * 100) if len(within) else None),
            per_view_offset_ev=pv,
            across_sessions_B_minus_A_ev=dict(n_cells=len(across), median=float(np.median(across)) if across else None,
                                              p10=float(np.percentile(across, 10)) if across else None,
                                              p90=float(np.percentile(across, 90)) if across else None))
    return res


def window_photometry(V, wann, cal):
    out = {}
    for n, boxes in wann["sky_boxes"].items():
        if n not in V:
            continue
        v = V[n]; s = v.exp and (4284 if v.w < v.h else 5712)
        sc = (v.cam.width if v.cam is not None else 4284) / v.w
        Ls, xyz = [], []
        for x0, y0, x1, y1 in boxes:
            sl = (slice(int(y0 / sc), int(y1 / sc)), slice(int(x0 / sc), int(x1 / sc)))
            Ls.append(np.median(v.lum(cal)[sl]))
            xyz.append(v.scene_xyz(v.lin[sl].reshape(-1, 3)).mean(0))
        xy = xy_from_xyz(np.mean(xyz, 0))
        cct, duv = cct_duv(xy)
        out = dict(view=n, L_cd_m2=float(np.mean(Ls)), L_boxes=[float(x) for x in Ls], xy=xy.tolist(), cct_K=cct, duv=duv,
                   time=v.exp.datetime, note="luminance of the outdoor view through the glass (sky + buildings), photometric")
    return out


def ambient_E(f, P, N, n=48):
    """Indirect ('ambient') illuminance of fit f at points P with normals N: constant, or measured gather."""
    if f.get("model") == "gather":
        return f["_gather"].E(np.atleast_2d(P).astype(float), np.atleast_2d(N).astype(float), n=n) * f.get("gather_scale", 1.0)
    return np.full(len(np.atleast_2d(P)), f["E_ambient_lux"])


def fit_session(s, vs, geo, tracer, cal, L_window, n_per_view=6000, seed=0, use_censored=True, use_desk=False,
                model="gather", gather=None, rho_fixed=RHO_WALL):
    """model='const': L = rho/pi (sum_j I_j g_j + E_amb), E_amb a free constant, rho assumed (RHO_WALL).
       model='gather': L = sum_j a_j g_j + c * E_ind(x), E_ind measured from the photos (Gather); c = rho/pi, so the
       wall albedo is *estimated* (rho = pi c) and I_j = pi a_j / rho."""
    rng = np.random.default_rng(seed)
    data = []
    for v in vs:
        parts = []
        for c_, mask, nmax in ((0, v.matte, n_per_view), (1, getattr(v, "desk", None), n_per_view // 2),
                               (2, getattr(v, "censored", None), n_per_view // 3)):
            if mask is None or mask.sum() < 30 or (c_ == 1 and not use_desk):
                continue
            idx = np.flatnonzero(mask.ravel())
            if len(idx) > nmax:
                idx = rng.choice(idx, nmax, replace=False)
            parts.append((c_, idx))
        idx = np.concatenate([i for _, i in parts]); cl = np.concatenate([np.full(len(i), c_) for c_, i in parts])
        P = v.P.reshape(-1, 3)[idx].astype(float); Nn = v.N.reshape(-1, 3)[idx].astype(float)
        L = v.lum(cal).ravel()[idx]
        Lsat = 0.955 * float(v.lum(cal, Y=np.array([1.0]))[0])
        L = np.where(cl == 2, Lsat, L)
        xyz = v.scene_xyz(v.lin.reshape(-1, 3)[idx])
        data.append(dict(name=v.name, P=P, N=Nn, L=L, XYZ=xyz * (L / np.maximum(xyz[:, 1], 1e-6))[:, None], idx=idx, cls=cl,
                         lab=v.label.ravel()[idx]))
    cls = np.concatenate([d["cls"] for d in data])
    cens = cls == 2
    if not use_censored:
        keep = ~cens
        for d in data:
            kk = d["cls"] != 2
            for key in ("P", "N", "L", "XYZ", "idx", "cls", "lab"):
                d[key] = d[key][kk]
        cls = cls[keep]; cens = cens[keep]
    P = np.concatenate([d["P"] for d in data]); Nn = np.concatenate([d["N"] for d in data])
    L = np.concatenate([d["L"] for d in data]); XYZ = np.concatenate([d["XYZ"] for d in data])
    vid = np.concatenate([np.full(len(d["L"]), i) for i, d in enumerate(data)])
    g_ind = gather.E(P, Nn) if (model == "gather" and gather is not None) else None
    # gather model: the measured indirect enters with its physical coefficient rho/pi (fixed); column 4 unused
    OFF = (rho_fixed / np.pi) * g_ind if g_ind is not None else np.zeros(len(P))
    g_amb = np.zeros(len(P)) if g_ind is not None else np.ones(len(P))

    def rn(G_, y_, cens=None, sel=None):
        return robust_nnls(G_, y_, cens=cens, offset=OFF if sel is None else OFF[sel])
    # geometry terms; the lamp axis is chosen by grid search (visibility is lobe-independent, so cache it)
    cand = lamp_axis_candidates()
    base = make_sources(geo, which=s)
    g_tube = base["tube_light"].g(P, Nn, tracer)
    g_tube_iso = base["tube_light_iso"].g(P, Nn, tracer)
    g_fairy_real = base["fairy_lights"].g(P, Nn, tracer) if "fairy_lights" in base else np.zeros(len(P))
    g_fairy = np.zeros(len(P))  # primary fit: fairy lights not fitted (too weak / degenerate with the lamp, see alt fit)
    g_win = window_g(geo, P, Nn, tracer) if "window" in geo else np.zeros(len(P))
    bounce = make_bounce(geo, tracer)
    g_bounce = bounce.g(P, Nn, tracer) if bounce is not None else np.zeros(len(P))
    # lamp visibility per ring sample (lobe-free)
    lampS = make_sources(geo, lamp_axis=np.array([0, -1.0, 0]), which=s)["desk_lamp"]
    vis_l, geom_l = [], []
    for smp in lampS.samples:
        v_ = P - smp; r2 = (v_ * v_).sum(1); w = v_ / np.sqrt(r2)[:, None]
        cos_r = np.clip(-(Nn * w).sum(1), 0, None)
        vis = np.zeros(len(P), bool); m = cos_r > 0
        vis[m] = tracer.visible(P[m] + Nn[m] * 0.01, np.broadcast_to(smp, (m.sum(), 3)), eps=0.02)
        vis_l.append(vis); geom_l.append((w, cos_r / np.maximum(r2, 1e-4)))
    def g_lamp_of(ax, k=1.0):
        g = np.zeros(len(P))
        for vis, (w, gg) in zip(vis_l, geom_l):
            g += np.clip(w @ ax, 0, None) ** k * gg * vis / len(vis_l)
        return g

    # desk top (class 1) has its own unknown albedo: rows scaled by r = rho_desk / rho_wall (grid search)
    r_grid = np.exp(np.linspace(np.log(0.05), np.log(1.2), 15)) if (cls == 1).any() else np.array([1.0])
    best_r = {}

    def search(cands, k=1.0):
        best = None
        for ax in cands:
            G0 = np.stack([g_tube, g_lamp_of(ax, k), g_fairy, g_win, g_amb, g_bounce, g_tube_iso], 1)
            for r in r_grid:
                G = G0 * np.where(cls == 1, r, 1.0)[:, None]
                coef, inl, st = rn(G, L, cens=cens)
                if best is None or st["rms_log2"] < best[2]["rms_log2"]:
                    best = (ax, coef, st, inl, G)
                    best_r[id(cands)] = r
        return best
    allc = lamp_axis_candidates()
    # primary: the photos (IMG_7287/7290/7291) show the ring head roughly horizontal, facing down -> tilt <= 30 deg
    cons = [a for a in allc if -a[1] >= math.cos(math.radians(30))]
    best = search(cons)
    rho_ratio = float(best_r[id(cons)])
    best_free = search(allc)
    best_wide = search([a for a in allc if -a[1] >= math.cos(math.radians(30))], k=0.5)
    ax, coef, st, inl, G = best
    names = ["tube_light", "desk_lamp", "fairy_lights", "window", "ambient", "lamp_bounce", "tube_light_iso"]
    rho_used = rho_fixed if model == "gather" else RHO_WALL
    rho = None
    # alternative fits (A/B of model terms)
    alt = {}
    alt["lamp_axis_free_sphere"] = dict(axis=best_free[0].tolist(), tilt_deg=float(math.degrees(math.acos(-best_free[0][1]))),
                                        coef=dict(zip(names, map(float, best_free[1]))), fit=best_free[2])
    alt["lamp_lobe_cos^0.5"] = dict(axis=best_wide[0].tolist(), coef=dict(zip(names, map(float, best_wide[1]))), fit=best_wide[2])
    Gf = G.copy(); Gf[:, 2] = g_fairy_real
    c_, _, st_ = rn(Gf, L, cens=cens)
    alt["with_fairy_term"] = dict(coef=dict(zip(names, map(float, c_))), fit=st_,
                                  fairy_flux_lm_if_isotropic=float(math.pi * c_[2] / rho_used * 4 * math.pi))
    Gw = G.copy(); Gw[:, 3] = 0
    c_, _, st_ = rn(Gw, L, cens=cens)
    alt["without_window_term"] = dict(coef=dict(zip(names, map(float, c_))), fit=st_)
    Gd = G.copy(); Gd[:, 1] = 0
    for vis, (w, gg) in zip(vis_l, geom_l):
        Gd[:, 1] += gg * vis / len(vis_l)  # isotropic-ish lamp (cos at receiver only)
    c_, _, st_ = rn(Gd, L, cens=cens)
    alt["lamp_isotropic"] = dict(coef=dict(zip(names, map(float, c_))), fit=st_)
    Gb = G.copy(); Gb[:, 5] = 0
    c_, _, st_ = rn(Gb, L, cens=cens)
    alt["without_lamp_bounce"] = dict(coef=dict(zip(names, map(float, c_))), fit=st_)
    Gt = G.copy(); Gt[:, 6] = 0
    c_, _, st_ = rn(Gt, L, cens=cens)
    alt["tube_sin_lobe_only"] = dict(coef=dict(zip(names, map(float, c_))), fit=st_)
    G0 = np.ones((len(L), 1))
    c_, _, st_ = robust_nnls(G0, L, cens=cens)
    if model == "gather":
        Gr = G.copy(); Gr[:, 4] = g_ind
        c3, _, st3 = robust_nnls(Gr, L, cens=cens)
        alt["gather_free_rho"] = dict(rho_wall_estimated=float(np.pi * c3[4]), coef=dict(zip(names, map(float, c3))), fit=st3,
                                      note="wall albedo left free: >1 means the direct terms are under-fitted / the gathered "
                                           "indirect is under-estimated (unseen surfaces, emitter exclusion, tone mapping)")
        Gc = G.copy(); Gc[:, 4] = 1.0
        c2, _, st2 = robust_nnls(Gc, L, cens=cens)
        alt["constant_ambient_instead_of_gather"] = dict(coef=dict(zip(names, map(float, c2))), fit=st2,
                                                         I0_cd_at_rho_assumed={n: float(np.pi * c2[i] / rho_used) for i, n in enumerate(names) if i in (0, 1, 5)},
                                                         E_amb_lux_at_rho_assumed=float(np.pi * c2[4] / rho_used))
    alt["ambient_only_baseline"] = dict(coef=float(c_[0]), fit=st_)
    # leave-one-view-out
    loo = {}
    for i, d in enumerate(data):
        tr, te = vid != i, vid == i
        c_, m_, _ = rn(G[tr], L[tr], cens=cens[tr], sel=tr)
        te = te & ~cens
        pred = G[te] @ c_ + OFF[te]
        lr = np.log2(np.maximum(pred, 1e-6) / np.maximum(L[te], 1e-6))
        c0 = np.median(L[tr & ~cens])  # baseline: constant luminance (no light model)
        lr0 = np.log2(c0 / np.maximum(L[te], 1e-6))
        good = np.abs(lr - np.median(lr)) < 2.5 * 1.4826 * np.median(np.abs(lr - np.median(lr))) + 1e-3
        cc = np.corrcoef(np.log(pred[good] + 1e-6), np.log(L[te][good] + 1e-6))[0, 1]
        loo[d["name"]] = dict(rms_log2=float(np.sqrt(np.mean(lr[good] ** 2))), bias_log2=float(np.median(lr)),
                              rms_log2_const_baseline=float(np.sqrt(np.mean(lr0[good] ** 2))), corr_log=float(cc),
                              n=int(te.sum()), coef=dict(zip(names, map(float, c_))))
    # (a) photometric E = pi L / rho vs (b) model E, per plane, on held-out views (LOO predictions)
    lab_all = np.concatenate([d["lab"] for d in data])
    pred_loo = np.full(len(L), np.nan)
    for i, d in enumerate(data):
        tr, te = vid != i, (vid == i) & ~cens
        c_, _, _ = rn(G[tr], L[tr], cens=cens[tr], sel=tr)
        pred_loo[te] = G[te] @ c_ + OFF[te]
    per_plane = {}
    for lb in np.unique(lab_all[~cens]):
        mm = (lab_all == lb) & ~cens & np.isfinite(pred_loo)
        if mm.sum() < 50:
            continue
        r_ = np.log2(pred_loo[mm] / np.maximum(L[mm], 1e-6))
        per_plane[int(lb)] = dict(n=int(mm.sum()), E_photometric_median_lux=float(np.pi * np.median(L[mm]) / (rho_fixed if model == "gather" else RHO_WALL)),
                                  ratio_model_over_photometric_median=float(2 ** np.median(r_)),
                                  ratio_p25=float(2 ** np.percentile(r_, 25)), ratio_p75=float(2 ** np.percentile(r_, 75)))
    # colour: unmix into 3 groups with the luminance fit fixed inside each group (stable): tube (sin+iso),
    # lamp (direct+bounce), indirect/ambient (free constant colour). Per-channel NNLS on scene XYZ (AWB undone).
    gt = G[:, 0] * coef[0] + G[:, 6] * coef[6]
    gl = G[:, 1] * coef[1] + G[:, 5] * coef[5]
    cols3 = [gt / max(gt.max(), 1e-9), gl / max(gl.max(), 1e-9), np.ones(len(L))]
    G3 = np.stack(cols3, 1)
    col = {}
    for ci, ch in enumerate("XYZ"):
        c_, _, _ = robust_nnls(G3[~cens], np.maximum(XYZ[~cens, ci], 1e-4))
        col[ch] = np.array([c_[0], c_[1], 0, 0, c_[2], 0, 0])
    src_xyz = np.stack([col["X"], col["Y"], col["Z"]], 1)
    # contributions on the fitted surfaces
    contrib = (G * coef)[inl].mean(0)
    contrib[4] += OFF[inl].mean()
    res = dict(
        session=s, views=[d["name"] for d in data], calibration=cal, n_samples=int(len(L)),
        lamp_axis=ax.tolist(), lamp_axis_tilt_deg=float(math.degrees(math.acos(-ax[1]))),
        coef_L=dict(zip(names, map(float, coef))),
        # coef = rho/pi * I0 (cd) for point-like sources, rho/pi * L_window for the window, rho/pi * E_amb for ambient
        I0_cd=dict(tube_light=float(math.pi * coef[0] / rho_used), desk_lamp=float(math.pi * coef[1] / rho_used),
                   fairy_lights=float(math.pi * coef[2] / rho_used), lamp_bounce=float(math.pi * coef[5] / rho_used),
                   tube_light_iso=float(math.pi * coef[6] / rho_used)),
        flux_lm=dict(tube_light=float(math.pi * coef[0] / rho_used * base["tube_light"].flux_per_cd
                                      + math.pi * coef[6] / rho_used * base["tube_light_iso"].flux_per_cd),
                     tube_light_sin_part=float(math.pi * coef[0] / rho_used * base["tube_light"].flux_per_cd),
                     tube_light_iso_part=float(math.pi * coef[6] / rho_used * base["tube_light_iso"].flux_per_cd),
                     desk_lamp=float(math.pi * coef[1] / rho_used * base["desk_lamp"].flux_per_cd),
                     fairy_lights=float(math.pi * coef[2] / rho_used * 4 * math.pi)),
        window_L_fit_cd_m2=float(math.pi * coef[3] / rho_used),
        gather_scale=(1.0 if model == "gather" else None), window_L_measured_cd_m2=L_window,
        model=model, rho_wall_used=rho_used,
        E_ambient_lux=(float(np.median(g_ind[inl])) if model == "gather" else float(math.pi * coef[4] / rho_used)),
        E_ambient_note=("median measured indirect irradiance on the fitted wall/ceiling samples (gather)" if model == "gather"
                        else "fitted constant indirect irradiance"),
        lamp_bounce=dict(I0_cd=float(math.pi * coef[5] / rho_used), flux_lm=float(math.pi * coef[5] / rho_used * math.pi),
                         flux_ratio_to_lamp=float(coef[5] * math.pi / max(coef[1] * base["desk_lamp"].flux_per_cd, 1e-9)),
                         note="upward Lambertian disk on the desk under the lamp = lamp light bounced off the white base/tray/desk"),
        fit=st, loo=loo, alternatives=alt, photometric_vs_model_by_plane_heldout=per_plane, desk_albedo_ratio_to_wall=rho_ratio,
        n_samples_by_class=dict(wall_ceiling=int((cls == 0).sum()), desk_top=int((cls == 1).sum()), clipped_censored=int((cls == 2).sum())),
        fit_by_class={c_: dict(rms_log2=float(np.sqrt(np.mean(np.log2(np.maximum(G @ coef + OFF, 1e-6) / np.maximum(L, 1e-6))[inl & (cls == ci)] ** 2)))
                               if (inl & (cls == ci)).any() else None) for ci, c_ in ((0, "wall_ceiling"), (1, "desk_top"))}, mean_contribution_on_fit_surfaces_cd_m2=dict(zip(names, map(float, contrib))),
        source_xyz_coef={n: src_xyz[i].tolist() for i, n in enumerate(names) if n in ("tube_light", "desk_lamp", "ambient")},
        lobe_flux_lm_per_cd={k: m.flux_per_cd for k, m in base.items()},
    )
    res["_gather"] = gather
    res["_OFF"] = OFF
    res["_G"], res["_L"], res["_XYZ"], res["_inl"], res["_vid"], res["_data"] = G, L, XYZ, inl, vid, data
    log(f"fit {s}: coef(cd/m2 units)={np.round(coef, 4).tolist()} lamp tilt={res['lamp_axis_tilt_deg']:.0f}° "
        f"rms={st['rms_log2']:.3f} EV inl={st['inlier_frac']:.2f}  I0={ {k: round(v, 1) for k, v in res['I0_cd'].items()} } "
        f"E_amb={res['E_ambient_lux']:.1f} lx  model={model} rho={rho_used}")
    for n, l in loo.items():
        log(f"   LOO {n}: rms {l['rms_log2']:.3f} EV (const baseline {l['rms_log2_const_baseline']:.3f}), corr {l['corr_log']:.2f}, bias {l['bias_log2']:+.2f}")
    return res


def clip_check(vs, f, geo, tracer, planes, cal, radius=0.6, nmax=3000, seed=1):
    """Clipped (saturated) wall pixels near the lamp only tell us L >= L_sat. Compare with the fitted model there:
    the factor by which the lamp-related terms (direct + bounce) would have to grow to reach saturation."""
    rng = np.random.default_rng(seed)
    lamp = geo["desk_lamp"]["position"]
    srcs = make_sources(geo, lamp_axis=np.array(f["lamp_axis"]), which=f["session"])
    srcs["lamp_bounce"] = make_bounce(geo, tracer)
    req, n_tot = [], 0
    for v in vs:
        m = v.clip & v.geo_ok & (v.label >= 0) & (np.linalg.norm(v.P - lamp, axis=-1) < radius) & (v.P[..., 1] > 0.8)
        idx = np.flatnonzero(m.ravel())
        if len(idx) == 0:
            continue
        idx = rng.choice(idx, min(len(idx), nmax), replace=False)
        P = v.P.reshape(-1, 3)[idx].astype(float); Nn = v.N.reshape(-1, 3)[idx].astype(float)
        Lsat = 0.955 * (v.exp.lum_scale_exif() if cal == "exif" else (0.3 * K_METER * 2.0 ** v.exp.bv) / max(float(v.Y.mean()), 1e-6))
        k = RHO_WALL / np.pi
        k = f["rho_wall_used"] / np.pi
        other = k * (srcs["tube_light"].g(P, Nn, tracer) * f["I0_cd"]["tube_light"]
                     + srcs["tube_light_iso"].g(P, Nn, tracer) * f["I0_cd"]["tube_light_iso"] + ambient_E(f, P, Nn))
        lampL = k * (srcs["desk_lamp"].g(P, Nn, tracer) * f["I0_cd"]["desk_lamp"] +
                     (srcs["lamp_bounce"].g(P, Nn, tracer) * f["I0_cd"]["lamp_bounce"] if srcs["lamp_bounce"] is not None else 0))
        req.append((Lsat - other) / np.maximum(lampL, 1e-3)); n_tot += len(idx)
    if not req:
        return dict(n=0)
    r = np.concatenate(req)
    return dict(n=int(n_tot), required_lamp_scale_median=float(np.median(r)), p25=float(np.percentile(r, 25)),
                p75=float(np.percentile(r, 75)), frac_already_consistent=float(np.mean(r <= 1)),
                note="factor the fitted lamp terms must be multiplied by so clipped wall pixels near the lamp reach saturation (lower bound)")


def colour_analysis(views, fits, geo, sess):
    out = dict(per_image={}, per_source={}, notes=[])
    for v in views:
        e = v.exp
        ok = ~v.clip & (v.Y > 0.02)
        lin = v.lin[ok]
        # grey world (in the AWB'd image, then undone)
        gw = v.scene_xyz(lin.mean(0)[None])[0]
        # white patch: brightest unclipped 2 % (excl. clipped neighbourhood)
        Yv = v.Y[ok]; thr = np.percentile(Yv, 98)
        wp = v.scene_xyz(lin[Yv >= thr].mean(0)[None])[0]
        # matte wall pixels only (needs geometry)
        wall = None
        if v.matte is not None and v.matte.sum() > 200:
            wall = v.scene_xyz(v.lin[v.matte].mean(0)[None])[0]
        rec = dict(session=v.session, apple_awb_cct=e.awb_cct)
        for k, X in (("grey_world", gw), ("white_patch", wp), ("matte_wall_mean", wall)):
            if X is None:
                continue
            xy = xy_from_xyz(X); c, d = cct_duv(xy)
            # same estimate *in the delivered (AWB'd) image*: how warm/cool the photo still looks
            rec[k] = dict(cct_K=c, duv=round(d, 4), xy=np.round(xy, 4).tolist())
        imgxy = xy_from_xyz(xyz_from_lin(lin.mean(0)))
        rec["grey_world_in_delivered_image"] = dict(zip(("cct_K", "duv"), cct_duv(imgxy)))
        out["per_image"][v.name] = rec
    # (ii) halo patches: unclipped wall pixels close to each emitter (dominated by it), per photo, AWB undone
    t = geo["tube_light"]; ab = t["p1"] - t["p0"]; lampP = geo["desk_lamp"]["position"]
    halo = {}
    for v in views:
        if v.cam is None:
            continue
        P = v.P
        s_ = np.clip(((P - t["p0"]) @ ab) / (ab @ ab), 0, 1)
        dt = np.linalg.norm(P - (t["p0"] + s_[..., None] * ab), axis=-1)
        dl = np.linalg.norm(P - lampP, axis=-1)
        base = v.geo_ok & (v.label >= 0) & ~cv2.dilate(v.clip.astype(np.uint8), np.ones((3, 3))).astype(bool) & (v.Y > 0.05)
        rec = {}
        for key, m in (("tube_halo", base & (dt > 0.05) & (dt < 0.35) & (dl > 0.8)),
                       ("lamp_halo", base & (dl > 0.10) & (dl < 0.45) & (dt > 1.0) & (P[..., 1] > lampP[1] - 0.3)),
                       ("far_wall", base & (dt > 1.5) & (dl > 1.5))):
            if m.sum() >= 30:
                X = v.scene_xyz(v.lin[m].mean(0)[None])[0]
                xy = xy_from_xyz(X); c, du = cct_duv(xy)
                Xi = xyz_from_lin(v.lin[m].mean(0)); ci_, _ = cct_duv(xy_from_xyz(Xi))
                rec[key] = dict(cct_K=c, duv=round(du, 4), n_px=int(m.sum()), cct_in_delivered_image_K=ci_)
        if "tube_halo" in rec and "lamp_halo" in rec:
            rec["mired_lamp_minus_tube_same_photo"] = round(mired(rec["lamp_halo"]["cct_K"]) - mired(rec["tube_halo"]["cct_K"]), 1)
        halo[v.name] = rec
    out["halo_patches"] = halo
    for s, f in fits.items():
        X = f["source_xyz_coef"]; d = {}
        for n, xyz in X.items():
            xyz = np.array(xyz)
            if xyz[1] <= 1e-6 or (xyz <= 0).any():
                d[n] = dict(cct_K=None, note="not resolved (zero/negative channel)")
                continue
            xy = xy_from_xyz(xyz); c, du = cct_duv(xy)
            d[n] = dict(cct_K=c, duv=round(du, 4), xy=np.round(xy, 4).tolist(), mired=round(mired(c), 1))
        # dominance patches: matte pixels where one source gives >80 % of the modelled luminance
        G, XYZ, inl = f["_G"], f["_XYZ"], f["_inl"]
        coef = np.array(list(f["coef_L"].values()))
        part = G * coef; part[:, 4] += f["_OFF"]; tot = part.sum(1)
        for j, n in enumerate(f["coef_L"]):
            if n not in d:
                continue
            m = inl & (part[:, j] > 0.75 * tot)
            if m.sum() >= 50:
                xy = xy_from_xyz(XYZ[m].mean(0)); c, du = cct_duv(xy)
                d[n]["dominance_patch"] = dict(cct_K=c, duv=round(du, 4), n_px=int(m.sum()), share_thr=0.75)
        out["per_source"][s] = d
    return out


def _irr_point(srcs, geo, tracer, P, n, coefs, L_win):
    """Illuminance (lux) at point P on a surface with normal n, per source, given fitted coefs (rho-free I0)."""
    P = np.asarray(P, float)[None]; n = np.asarray(n, float)[None]
    E = {}
    for k in ("tube_light", "tube_light_iso", "desk_lamp", "fairy_lights", "lamp_bounce"):
        if k in srcs and srcs[k] is not None:
            E[k] = float(srcs[k].g(P, n, tracer)[0] * coefs.get(k, 0.0))
    if "tube_light_iso" in E:
        E["tube_light"] += E.pop("tube_light_iso")
    E["window"] = float(window_g(geo, P, n, tracer)[0] * L_win) if "window" in geo else 0.0
    return E


def illuminance_report(fits, geo, tracer, planes, cams, views, cal):
    out = {}
    # points of interest
    poi = {}
    for k, d in POI.items():
        if k == "wall_behind_desk":
            continue
        n, uv = next(iter(d.items()))
        if n in cams:
            X = lift_pixel(tracer, cams[n], uv)
            if X is not None:
                poi[k] = X
    lampP = geo["desk_lamp"]["position"]
    wall = nearest_plane(planes, lampP)
    nw = wall[1]["n"]
    on_wall = lambda X: X - (X @ nw - wall[1]["d"]) * nw
    desk_y = poi["desk_top"][1] if "desk_top" in poi else lampP[1] - 0.29
    if "desk_top" in poi:
        poi["desk_top_centre"] = poi.pop("desk_top")
    under = lampP.copy(); under[1] = desk_y
    poi["desk_top_under_lamp"] = under
    poi["desk_top_30cm_right_of_lamp"] = under + 0.30 * np.cross([0, 1.0, 0], nw)
    # subject: seated person at the desk, head/chest at 1.2 m, ~0.95 m in front of the desk wall,
    # centred between the lamp and the desk centre (where the chair is)
    cx = (lampP + poi.get("desk_top_centre", lampP)) / 2
    subj = on_wall(cx) + 0.95 * nw; subj[1] = 1.2
    poi["subject_1.2m"] = subj
    wb = on_wall(lampP + 0.35 * np.cross([0, 1.0, 0], nw)); wb[1] = 1.2
    poi["wall_behind_desk"] = wb + 0.01 * nw
    up = np.array([0, 1.0, 0])
    side = np.cross(up, nw)
    out["points"] = {k: np.round(v, 3).tolist() for k, v in poi.items()}
    out["directions"] = dict(toward_desk_wall=(-nw).round(3).tolist(), toward_room=nw.round(3).tolist(),
                             side_plus=side.round(3).tolist(), note="side_plus = up x toward_room")
    for s, f in fits.items():
        srcs = make_sources(geo, lamp_axis=np.array(f["lamp_axis"]), which=s)
        srcs["lamp_bounce"] = make_bounce(geo, tracer)
        co = f["I0_cd"]; L_win = f["window_L_fit_cd_m2"]
        E_amb = f["E_ambient_lux"]
        tab = {}
        for name, (P, normals) in {
            "desk_top_under_lamp (horizontal)": (poi.get("desk_top_under_lamp"), {"up": up}),
            "desk_top_30cm_right_of_lamp (horizontal)": (poi.get("desk_top_30cm_right_of_lamp"), {"up": up}),
            "desk_top_centre (horizontal)": (poi.get("desk_top_centre"), {"up": up}),
            "wall_behind_desk @1.2m (vertical)": (poi["wall_behind_desk"], {"wall": nw}),
            "subject @1.2m": (subj, {"face_toward_desk_wall": -nw, "face_toward_room": nw, "face_side_plus": side,
                                     "face_side_minus": -side, "up": up}),
        }.items():
            if P is None:
                continue
            for dn, nrm in normals.items():
                E = _irr_point(srcs, geo, tracer, P, nrm, co, L_win)
                E["ambient"] = float(ambient_E(f, P, nrm, n=256)[0])
                tot = sum(E.values())
                tab[f"{name} / {dn}"] = dict(total_lux=round(tot, 1), **{k: round(v, 1) for k, v in E.items()})
        # A/B at surface points: (a) photometric E = pi * L / rho from the photos (median over matte pixels within
        # 25 cm, per view), (b) the fitted light model. Points: every wall/ceiling plane at the subject's position
        # (projected), 1.2 m high (walls) - i.e. the backgrounds a camera would see behind the subject.
        chk = {}
        for i, pl in enumerate(planes):
            if pl["kind"] not in ("wall", "ceiling"):
                continue
            X = subj - (subj @ pl["n"] - pl["d"]) * pl["n"] + 0.01 * pl["n"]
            if pl["kind"] == "wall":
                X[1] = 1.2
            a_ = []
            for v in views:
                if v.session != s or v.cam is None or v.matte is None:
                    continue
                m = v.matte & (v.label == i) & (np.linalg.norm(v.P - X, axis=-1) < 0.25)
                if m.sum() > 10:
                    a_.append(dict(view=v.name, L_cd_m2=round(float(np.median(v.lum(cal)[m])), 2),
                                   E_lux=round(float(np.pi * np.median(v.lum(cal)[m]) / f["rho_wall_used"]), 1), n_px=int(m.sum())))
            Eb = _irr_point(srcs, geo, tracer, X, pl["n"], co, L_win)
            Eb["ambient"] = float(ambient_E(f, X, pl["n"], n=256)[0])
            Ea = float(np.median([q["E_lux"] for q in a_])) if a_ else None
            Etot = sum(Eb.values())
            chk[f"{pl['kind']}{i} n={np.round(pl['n'], 2).tolist()} @ {np.round(X, 2).tolist()}"] = dict(
                photometric_E_lux=Ea, photometric_per_view=a_, model_E_lux=round(Etot, 1),
                model_parts={k: round(v, 1) for k, v in Eb.items()},
                ratio_model_over_photometric=(round(Etot / Ea, 3) if Ea else None))
        tab["surface_checks_A_vs_B"] = chk
        out[s] = tab
    return out


def illuminance_grid(f, geo, tracer, planes, out, s, step=0.3, y=1.2):
    """Illuminance on the 4 vertical faces of a small cube at height y on a horizontal grid inside the room walls
    (+ the direct-light 'key' direction). Ambient (const model) is added to every face."""
    walls = [p for p in planes if p["kind"] == "wall"]
    xs = [p["d"] * p["n"][0] for p in walls if abs(p["n"][0]) > 0.9]
    zs = [p["d"] * p["n"][2] for p in walls if abs(p["n"][2]) > 0.9]
    # wall n.x = d with n pointing into the room: x >= d (n=+x) or x <= -d (n=-x)
    xlo = max([p["d"] for p in walls if p["n"][0] > 0.9], default=-3.0)
    xhi = min([-p["d"] for p in walls if p["n"][0] < -0.9], default=3.0)
    zlo = max([p["d"] for p in walls if p["n"][2] > 0.9], default=-3.0)
    zhi = min([-p["d"] for p in walls if p["n"][2] < -0.9], default=3.0)
    gx = np.arange(xlo + step / 2, xhi, step); gz = np.arange(zlo + step / 2, zhi, step)
    X, Z = np.meshgrid(gx, gz)
    P = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
    srcs = make_sources(geo, lamp_axis=np.array(f["lamp_axis"]), which=s)
    srcs["lamp_bounce"] = make_bounce(geo, tracer)
    dirs = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+z": [0, 0, 1], "-z": [0, 0, -1], "up": [0, 1, 0]}
    E = {}
    for k_, d_ in dirs.items():
        Nn = np.broadcast_to(np.array(d_, float), P.shape)
        e = np.zeros(len(P))
        for k in ("tube_light", "tube_light_iso", "desk_lamp", "lamp_bounce"):
            if srcs.get(k) is not None and f["I0_cd"].get(k, 0) > 0:
                e += srcs[k].g(P, Nn, tracer, eps=0.0) * f["I0_cd"][k]
        E[k_] = e
    key = np.stack([E["+x"] - E["-x"], np.zeros(len(P)), E["+z"] - E["-z"]], 1)  # horizontal direct-light vector
    amb = f["E_ambient_lux"]
    # figure
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for a_, (lab, val) in zip(ax, (("max vertical illuminance (lux), direct + ambient", np.max([E[k] for k in ("+x", "-x", "+z", "-z")], 0) + amb),
                                       ("contrast: brightest / darkest vertical face", (np.max([E[k] for k in ("+x", "-x", "+z", "-z")], 0) + amb) /
                                        (np.min([E[k] for k in ("+x", "-x", "+z", "-z")], 0) + amb)))):
            im = a_.imshow(val.reshape(X.shape), origin="lower", extent=[gx[0] - step / 2, gx[-1] + step / 2, gz[0] - step / 2, gz[-1] + step / 2], cmap="magma")
            a_.quiver(X.ravel(), Z.ravel(), -key[:, 0], -key[:, 2], color="cyan", scale=None, width=0.004)
            t = geo["tube_light"]; a_.plot([t["p0"][0], t["p1"][0]], [t["p0"][2], t["p1"][2]], "y-", lw=4, label="tube")
            lp = geo["desk_lamp"]["position"]; a_.plot(lp[0], lp[2], "o", color="orange", label="desk lamp")
            if geo.get("ring_light", {}).get("position") is not None:
                rp = geo["ring_light"]["position"]; a_.plot(rp[0], rp[2], "s", color="magenta", mfc="none", label="ring light (off)")
            if "window" in geo:
                c = geo["window"]["corners"]; a_.plot(c[:2, 0], c[:2, 2], "c-", lw=4, label="window")
            a_.set_title(f"session {s}: {lab}", fontsize=9); a_.set_xlabel("x (m)"); a_.set_ylabel("z (m)"); a_.set_aspect("equal")
            plt.colorbar(im, ax=a_, fraction=0.04)
        ax[0].legend(fontsize=7, loc="lower right")
        fig.suptitle("top view at 1.2 m (desk wall at the bottom, window on the left); arrows = direction the direct light travels (away from its source)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"illuminance_map_1p2m_{s}.png", dpi=110); plt.close(fig)
    except Exception as e:  # pragma: no cover
        log("grid figure failed:", e)
    return dict(y_m=y, step_m=step, x_m=np.round(gx, 3), z_m=np.round(gz, 3), ambient_lux=round(amb, 1),
                direct_lux_by_face={k: np.round(v.reshape(X.shape), 1) for k, v in E.items()},
                note="direct only per face (+x,-x,+z,-z vertical faces, up = horizontal); add ambient_lux for the total. "
                     "Grid ignores furniture occupying the point.")


def render_view(v, f, geo, tracer, cal, reduce_img, alb_views):
    """Lambertian re-render of view v with fitted lights. Returns photo L, render L (albedo from OTHER views),
    shading-only render (constant wall albedo), masks."""
    lin, clip, _ = load_linear(v.path, reduce_img)
    h, w = lin.shape[:2]
    P, Nn, hit, _ = render_gbuffer(tracer, v.cam, w, h)
    Pf, Nf = P.reshape(-1, 3).astype(float), Nn.reshape(-1, 3).astype(float)
    hf = hit.ravel()
    srcs = make_sources(geo, lamp_axis=np.array(f["lamp_axis"]), which=f["session"])
    E = np.zeros(len(Pf))
    srcs["lamp_bounce"] = make_bounce(geo, tracer)
    for k in ("tube_light", "tube_light_iso", "desk_lamp", "fairy_lights", "lamp_bounce"):
        if k in srcs and srcs[k] is not None and f["I0_cd"].get(k, 0) > 0:
            E[hf] += srcs[k].g(Pf[hf], Nf[hf], tracer) * f["I0_cd"][k]
    if "window" in geo:
        E[hf] += window_g(geo, Pf[hf], Nf[hf], tracer) * f["window_L_fit_cd_m2"]
    E[hf] += ambient_E(f, Pf[hf], Nf[hf], n=16)
    Lphoto = luminance_Y(lin) * (v.exp.lum_scale_exif() if cal == "exif" else
                                 (0.3 * K_METER * 2.0 ** v.exp.bv) / max(float(luminance_Y(load_linear(v.path, 8)[0]).mean()), 1e-6))
    # albedo per pixel from the other views of the same session (median over views that see the point)
    rhos = []
    for o in alb_views:
        uv, z = o.cam.project(Pf, o.w, o.h)
        ui, vi = np.round(uv[:, 0] - 0.5).astype(int), np.round(uv[:, 1] - 0.5).astype(int)
        ok = hf & (z > 0.1) & (ui >= 0) & (ui < o.w) & (vi >= 0) & (vi < o.h)
        r = np.full(len(Pf), np.nan)
        ii = np.flatnonzero(ok)
        Po = o.P[vi[ii], ui[ii]]
        vis = np.linalg.norm(Po - Pf[ii], axis=1) < 0.03 + 0.01 * z[ii]
        ii = ii[vis & ~o.clip[vi[ii], ui[ii]]]
        r[ii] = np.pi * o.lum(cal)[vi[ii], ui[ii]] / np.maximum(E[ii], 1e-3)
        rhos.append(r)
    rho = np.nanmedian(np.stack(rhos), 0) if rhos else np.full(len(Pf), np.nan)
    Lr = (rho * E / np.pi).reshape(h, w)
    Ls = (f["rho_wall_used"] * E / np.pi).reshape(h, w)
    return Lphoto, Lr, Ls, clip, hit, rho.reshape(h, w)


def render_check(v, others, f, geo, tracer, cal, out, reduce_img):
    Lp, Lr, Ls, clip, hit, rho = render_view(v, f, geo, tracer, cal, reduce_img, others)
    scale = v.exp.lum_scale_exif()
    enc = lambda L: (np.clip(np.nan_to_num(L / scale, nan=0.0), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    ok = hit & ~clip & np.isfinite(Lr) & (Lp > 0)
    lr = np.log2(np.maximum(Lr, 1e-4) / np.maximum(Lp, 1e-4))
    # matte (wall/ceiling) subset in the full-res g-buffer
    h, w = Lp.shape
    lab_ok = cv2.resize(v.matte.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    lrs = np.log2(np.maximum(Ls, 1e-4) / np.maximum(Lp, 1e-4))
    stats = dict(
        all_pixels_albedo_from_other_views=dict(median_abs_log2=float(np.nanmedian(np.abs(lr[ok]))), frac_within_0p5ev=float(np.nanmean(np.abs(lr[ok]) < 0.5)),
                                                coverage=float(ok.mean())),
        matte_pixels_shading_only=dict(median_abs_log2=float(np.median(np.abs(lrs[lab_ok & ~clip]))),
                                       bias_log2=float(np.median(lrs[lab_ok & ~clip]))))
    # side-by-side: photo | render (albedo from other views) | shading-only (wall albedo) | log2 error
    err = np.clip((lr + 1) / 2, 0, 1); err[~ok] = np.nan
    cmap = cv2.applyColorMap((np.nan_to_num(err, nan=0.5) * 255).astype(np.uint8), cv2.COLORMAP_COOLWARM if hasattr(cv2, "COLORMAP_COOLWARM") else cv2.COLORMAP_JET)[..., ::-1].copy()
    cmap[~ok] = 40
    gray = lambda L: np.repeat(enc(L)[..., None], 3, -1)
    photoY = gray(Lp)
    lin, _, _ = load_linear(v.path, reduce_img)
    photo_rgb = (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    tiles = [photo_rgb, photoY, gray(Lr), gray(Ls), cmap]
    labels = ["photo", "photo luminance", "render (albedo from other views)", "render, shading only (wall albedo)", "log2 render/photo  [-1..+1 EV]"]
    canvas = np.concatenate(tiles, 1)
    for i, t in enumerate(labels):
        cv2.putText(canvas, t, (i * w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imwrite(str(out / f"rerender_{v.name}.jpg"), cv2.resize(canvas[..., ::-1], (canvas.shape[1] // 2, canvas.shape[0] // 2)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    log(f"render check {v.name}: {stats}")
    return stats


def _rng(vals, nd=0):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return [round(min(v), nd), round(max(v), nd)] if v else None


def build_lights_json(R, geo, fits, sess):
    """Self-describing light model. Every number has units in its key; ranges are [min, max] over the A/B methods."""
    FG = R.get("fits_gather_model", {})
    col = R["colour"]; halo = col.get("halo_patches", {})
    sessions = {}
    for s in sorted(set(sess.values())):
        names = [n for n in sess if sess[n] == s]
        ex = [R["exposures"][n] for n in names]
        d = dict(images=names, time_local=f"{min(e['datetime'] for e in ex)} .. {max(e['datetime'] for e in ex)}",
                 apple_awb_cct_K=[e["apple_awb_cct_K"] for e in ex], ev100=[e["ev100"] for e in ex])
        if s in fits:
            f = fits[s]
            d["indirect_ambient_lux"] = dict(const_model=round(f["E_ambient_lux"], 1),
                                             gather_model_median=round(FG[s]["E_ambient_lux"], 1) if s in FG else None,
                                             note="share of light that is not direct from a source (bounced off walls/ceiling)")
            d["fit_rms_ev"] = round(f["fit"]["rms_log2"], 3)
            d["mixed_ambient_cct_K"] = col["per_source"].get(s, {}).get("ambient", {}).get("cct_K")
        if s in R.get("illuminance", {}):
            ill = {}
            for k, v in R["illuminance"][s].items():
                if isinstance(v, dict) and "total_lux" in v:
                    g = R.get("illuminance_gather_model", {}).get(s, {}).get(k, {})
                    ill[k] = dict(lux_const_model=v["total_lux"], lux_gather_model=g.get("total_lux"),
                                  lux_range=_rng([v["total_lux"], g.get("total_lux")]),
                                  parts_const_model={kk: vv for kk, vv in v.items() if kk != "total_lux" and vv >= 0.5})
            d["illuminance"] = ill
        sessions[s] = d
    t = geo["tube_light"]; L = geo["desk_lamp"]

    def halo_cct(key):
        return [h[key]["cct_K"] for h in halo.values() if key in h]

    def unmix(key):
        return [col["per_source"].get(s, {}).get(key, {}).get("cct_K") for s in fits]
    tube_cct = dict(halo_patch_K=_rng(halo_cct("tube_halo")), unmixed_fit_K=unmix("tube_light"),
                    estimate_K=5500, range_K=[4700, 6700],
                    note="halo patches are tube+ambient mixtures (lower bound); fit unmixing is noisy (session A unresolved/greenish). "
                         "AWB undone with Apple's MakerNote ColorTemperature; off-white paint biases all values a little warm")
    lamp_cct = dict(halo_patch_K=_rng(halo_cct("lamp_halo")), unmixed_fit_K=unmix("desk_lamp"),
                    estimate_K=2700, range_K=[2100, 3300])
    gap = [h["mired_lamp_minus_tube_same_photo"] for h in halo.values() if "mired_lamp_minus_tube_same_photo" in h]

    def per_session_int(keys, flux_key):
        out = {}
        for s, f in fits.items():
            g = FG.get(s, {})
            fl = [f["flux_lm"].get(flux_key), g.get("flux_lm", {}).get(flux_key)]
            out[s] = dict(on=True, flux_lm_const_model=round(fl[0], 0) if fl[0] is not None else None,
                          flux_lm_gather_model=round(fl[1], 0) if fl[1] is not None else None,
                          flux_lm_range=_rng(fl), I0_cd_const_model={k: round(f["I0_cd"].get(k, 0), 1) for k in keys})
        return out
    src = []
    src.append(dict(
        id="tube_light", type=t["type"], on={s: True for s in sessions},
        geometry=dict(kind="segment", p0_m=t["p0"], p1_m=t["p1"], length_m=round(t["length"], 3), wall_normal=t["wall_normal"],
                      end_spread_m=t.get("end_spread_m")),
        position_m=t["centre"], height_m=round(float(t["centre"][1]), 3),
        emission=dict(model="line source: I0*sin(angle to tube axis) + I0_iso*halfspace (wall side blocked)"),
        cct=tube_cct, per_session=per_session_int(("tube_light", "tube_light_iso"), "tube_light"),
        evidence="saturated in IMG_7280/7281/7285 (session A); not in frame in session B, ON in B inferred from the fitted wall shading "
                 "(LOO-validated) and from Apple AWB ~5070 K in B photos that face away from the lamp"))
    src.append(dict(
        id="desk_lamp", type=L["type"], on={s: True for s in sessions},
        geometry=dict(kind="disk", radius_m=0.065, head_axis="down (head roughly horizontal in IMG_7287/7290/7291)"),
        position_m=L["position"], height_m=round(float(L["position"][1]), 3),
        position_check="triangulated from session A (reproj <3 px); re-projects onto the ring head in all session-B photos -> not moved",
        cct=lamp_cct, per_session=per_session_int(("desk_lamp", "lamp_bounce"), "desk_lamp"),
        intensity_caveat="poorly constrained: the wall right behind the lamp is clipped in every photo and the desk (where the "
                         "down-light lands) is glossy and cluttered; the fitted flux is what reaches the walls (a lower bound). "
                         "Typical lamps of this kind are 200-500 lm.",
        bounce=dict(note="light bounced up from the white lamp base/tray, modelled as an upward disk on the desk",
                    position_m=L.get("bounce_centre"),
                    per_session={s: f["lamp_bounce"] for s, f in fits.items()})))
    if "fairy_lights" in geo:
        fl = geo["fairy_lights"]
        src.append(dict(id="fairy_lights", type=fl["type"], on={s: True for s in sessions},
                        geometry=dict(kind="point_cluster", n_points=fl["n_points"], extent_m=fl["extent"], points_m=fl["points"]),
                        position_m=fl["centre"], cct=dict(estimate_K=2700, note="warm white by eye; too small to measure"),
                        per_session={s: dict(on=True, flux_lm=None,
                                             note="not measurable: a free fairy term is degenerate with lamp/ambient "
                                                  f"(alt fit gives {f['alternatives']['with_fairy_term']['fairy_flux_lm_if_isotropic']:.0f} lm, not physical)")
                                     for s, f in fits.items()},
                        note="visible as point sources on the floor under the desk in both sessions; contributes ~0 to wall/face illuminance"))
    rl = geo["ring_light"]
    src.append(dict(id="ring_light", type=rl["type"], on={s: False for s in sessions}, geometry=dict(kind="ring", radius_m=0.15),
                    position_m=rl.get("position"), reproj_px=rl.get("reproj_px"),
                    note="OFF in every photo (unsaturated grey diffuser). It is the obvious key light for recording."))
    mo = geo["monitor"]
    src.append(dict(id="monitor", type=mo["type"], on={s: False for s in sessions}, geometry=dict(kind="point"),
                    position_m=mo.get("position_mesh_lift_median"), note="screen black in all photos"))
    win = geo.get("window"); wp = R["window_photometry"]
    if win is not None:
        src.append(dict(id="window", type=win["type"], geometry=dict(kind="rect", corners_m=win["corners"], width_m=round(win["width"], 3),
                                                                      height_m=round(win["height"], 3)),
                        position_m=win["centre"], normal_into_room=win["normal_into_room"],
                        on={"A": "dusk (17:44, sky glow)", "B": "night (19:03, dark)"},
                        per_session={"A": dict(luminance_cd_m2=round(wp.get("L_cd_m2", float("nan")), 2), cct_K=wp.get("cct_K"), duv=wp.get("duv"),
                                               note="photometric, through the glass; ~10x darker than the lit walls -> negligible"),
                                     "B": dict(luminance_cd_m2=None, note="not photographed; after dusk")}))
    return dict(
        schema="roomtwin.lights/1",
        frame=dict(units="metres", convention="metric frame of <method_dir>/metric_transform.json, cams.json and metric.ply: floor y=0, +y up, "
                                              "origin on the floor below the session-A MacBook-lid centre", method_dir=R["method_dir"]),
        units=dict(position="m", flux="lm", intensity="cd", illuminance="lux", luminance="cd/m^2", cct="K", mired="1e6/K"),
        assumptions=dict(wall_albedo=RHO_WALL, wall_albedo_range=list(RHO_WALL_RANGE), meter_K=K_METER, calibration=R.get("fits", {}).get("A", {}).get("calibration"),
                         note="absolute lux/lm scale with 1/wall_albedo and the exposure calibration (+-0.1 EV within a session, "
                              "~0.4 EV between sessions); relative numbers (which source dominates, ratios between positions) are more reliable"),
        sessions=sessions, sources=src,
        grid_1p2m=R.get("grid_1p2m"),
        colour_summary=dict(mired_gap_lamp_minus_tube_same_photo_halo=gap,
                            note="WB-independent: measured inside one photo. Halo patches are mixtures, so the true gap is larger (fit unmixing: ~330 mired)"),
        validation=dict(calibration_within_session_ev=R["calibration"]["exif"]["within_session"],
                        calibration_B_minus_A_ev=R["calibration"]["exif"]["across_sessions_B_minus_A_ev"],
                        loo_rms_ev={s: {n: round(l["rms_log2"], 3) for n, l in f["loo"].items()} for s, f in fits.items()},
                        rerender=R.get("render_check")),
        generated=R["generated"])


def make_report(R, lights):
    L = ["# Lighting estimate — auto report", "", f"method dir: `{R['method_dir']}`; generated {R['generated']}", ""]
    L += ["## Exposures", "", "| image | session | t | N | ISO | Bv (Apple) | Bv from exposure | AWB K |", "|---|---|---|---|---|---|---|---|"]
    for n, e in R["exposures"].items():
        L.append(f"| {n} | {e['session']} | 1/{1 / e['exposure_time_s']:.0f} | {e['f_number']} | {e['iso']:.0f} | {e['brightness_value_apex']:+.2f} | {e['bv_implied_by_exposure']:+.2f} | {e['apple_awb_cct_K']} |")
    L += ["", "## Calibration check (same wall cell in different photos)", "", "```", json.dumps(R["calibration"], indent=1), "```"]
    L += ["", "## Fits", "", "```", json.dumps(R["fits"], indent=1, default=str), "```"]
    L += ["", "## Colour", "", "```", json.dumps(R["colour"], indent=1), "```"]
    L += ["", "## Illuminance", "", "```", json.dumps(R["illuminance"], indent=1), "```"]
    L += ["", "## Re-render", "", "```", json.dumps(R["render_check"], indent=1), "```"]
    return "\n".join(L) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o, 4).tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--images", default="data/room1/images")
    ap.add_argument("--reduce", type=int, default=8, help="JPEG decode reduction for fitting (1,2,4,8)")
    ap.add_argument("--render-reduce", type=int, default=4)
    ap.add_argument("--cal", default="exif", choices=["exif", "bv"], help="pixel->cd/m^2 calibration used for the fits")
    ap.add_argument("--mesh", default=None)
    a = ap.parse_args(argv)
    run(a.method_dir, a.out or str(Path(a.method_dir) / "lighting"), a.images, a.reduce, a.render_reduce, a.cal, a.mesh)


if __name__ == "__main__":
    main()
