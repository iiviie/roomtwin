"""Room shell: structural planes (floor, ceiling, Manhattan walls, openings) -> textured watertight-ish mesh.

    python -m roomtwin.shell [outputs/room1/best] [--out <method_dir>/shell/] [--combine-only]

Writes into --out:
  shell.json        plane equations, room polygon, wall lengths, ceiling height, openings, evidence + checks
  shell.glb         textured shell (metres, Y-up, same frame as metric.ply / cams.json); faces point INTO the room
                    (seen from outside the walls are see-through: dollhouse view for free)
  textures/*.jpg    per-plane textures, textures/*_mask.png  (255 = observed in a photo, 0 = filled plain colour)
  scene.glb         shell + <method_dir>/fused/mesh.ply (furniture), if that exists
  check/*.png       verification: top-down plan, per-view overlays of the rendered shell on the photos
See docs/shell.md for the method and the current numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from roomtwin import shell_planes as sp

UP = np.array([0.0, 1.0, 0.0])


def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return _round(o.tolist(), nd)
    if isinstance(o, (np.floating, float)):
        return round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- geometry stage
def detect_structure(scene, photo_refine=True, nonmanhattan_deg=3.0, assume_height=None):
    """assume_height: with a number, a room whose ceiling or one of whose walls no photo shows is completed instead of
    refused: the ceiling at that height, the wall where the photographed things end. Both are listed in out["assumed"]."""
    rng = np.random.default_rng(0)
    P = scene.P
    out = dict(method_dir=str(scene.method_dir), views=scene.names)

    floor = sp.fit_floor(P, rng)
    out["floor_fit"] = floor
    ceil = sp.fit_ceiling(P, rng)
    out["ceiling_points"] = ceil
    out["assumed"] = []
    if not ceil.get("found"):
        if assume_height is None:
            raise SystemExit("no ceiling plane in the points: " + str(ceil.get("reason")))
        h = max(assume_height, float(np.percentile(P[:, 1], 99.5)))
        ceil.update(height_m=h, height_p10_p90=[h - .13, h + .13], area_m2=.04)
        out["assumed"].append("ceiling")
    H_pts = float(ceil["height_m"])
    log(f"floor tilt {floor['tilt_deg']:.2f} deg, offset {floor['offset_at_origin_m'] * 100:.1f} cm; ceiling (points) {H_pts:.3f} m")

    Q, N, curv = sp.normals(P)
    th_pts, th_info = sp.yaw_from_normals(Q, N, curv, H_pts)
    th_img, vp_info = sp.yaw_from_vanishing_points(scene.views, th_pts)
    d = np.degrees(th_img - th_pts)
    # both are estimates of the same thing; average when they agree (they do when cameras are good)
    theta = (th_pts + th_img) / 2 if abs(d) < 1.5 and vp_info["peak_over_pm2deg"] > 1.05 else th_pts
    out["manhattan"] = dict(yaw_points_deg=np.degrees(th_pts), yaw_vanishing_points_deg=np.degrees(th_img),
                            yaw_used_deg=np.degrees(theta), points=th_info, vanishing_points=vp_info,
                            note="yaw of the first Manhattan axis 'a' = (cos, 0, sin) in metric x-z; b = (-sin, 0, cos)")
    log(f"Manhattan yaw: normals {np.degrees(th_pts):.2f}, VPs {np.degrees(th_img):.2f} -> {np.degrees(theta):.2f} deg")
    ea, eb = sp.axes(theta)

    cands = sp.mark_outermost(sp.wall_candidates(Q, N, curv, theta, H_pts, scene))
    for c in cands:
        c["structural"] = sp.is_structural(c, H_pts)
    out["wall_candidates"] = cands
    struct = sp.dedupe_candidates([c for c in cands if c["structural"]])
    log("wall candidates (axis, coord, covered, ceiling-reach, side, structural):")
    for c in cands:
        log(f"   {'ab'[c['axis']]} {c['coord']:+.3f} cov {c['covered_m']:.1f} top {c['ceiling_reach_m']:.1f} "
            f"side {c['side']:+d} n {c['n']} ext-empty {c['exterior_empty_m']:.1f} seen-over {c['seen_over_m']:.1f} {'outer ' if c['outermost'] else ''}{'WALL' if c['structural'] else ''}"
            + (f" dup of {c['duplicate_of']}" if 'duplicate_of' in c else ''))

    def merged(vals):
        vals = sorted(vals)
        outv = []
        for v in vals:
            if outv and v - outv[-1][-1] < 0.1:
                outv[-1].append(v)
            else:
                outv.append([v])
        return [float(np.mean(g)) for g in outv]

    unseen = []
    if assume_height is not None:                # a side of the room without any wall: close it where the seen things end
        low = P[(P[:, 1] > -.1) & (P[:, 1] < 2.0)]
        for ax, (e, o) in enumerate(((ea, eb), (eb, ea))):
            c = low @ e
            for side in (1, -1):
                if any(s["axis"] == ax and s["side"] == side for s in struct):
                    continue
                at = float(np.percentile(c, 1 if side > 0 else 99)) - .05 * side
                struct.append(dict(axis=ax, side=side, coord=at))
                out["assumed"].append(f"wall at the {'low' if side > 0 else 'high'} end of {'ab'[ax]}"); unseen.append((ax, at))
                log(f"no wall seen at the {'low' if side > 0 else 'high'} end of axis {'ab'[ax]}: closed at {at:.2f} m where the seen things end")
    A = merged([c["coord"] for c in struct if c["axis"] == 0])
    B = merged([c["coord"] for c in struct if c["axis"] == 1])
    if len(A) < 2 or len(B) < 2:
        raise SystemExit(f"need >=2 structural walls per axis, got a={A} b={B}")
    pad = 0.3
    extent = (A[0] - pad, A[-1] + pad, B[0] - pad, B[-1] + pad)
    free, surf = sp.carve_free_space(scene, theta, H_pts, extent)
    inside, frac = sp.interior_cells(np.array(A), np.array(B), free, surf, extent)
    out["cells"] = dict(A=A, B=B, inside=inside.astype(int).tolist(), observed_frac=frac.round(3).tolist())
    log(f"grid a={np.round(A, 3).tolist()} b={np.round(B, 3).tolist()}\n inside=\n{inside.astype(int).T[::-1]}\n frac=\n{frac.T[::-1].round(2)}")
    loop = sp.trace_polygon(inside, A, B)
    V = np.array([[A[i], B[j]] for i, j in loop])
    if sp.poly_area(V) < 0:
        V = V[::-1]
        loop = loop[::-1]

    # ---- walls: one per polygon edge, initial Manhattan line, then refine with points + photo junctions
    n = len(V)
    lines = []
    for k in range(n):
        p, q = V[k], V[(k + 1) % n]
        dvec = (q - p) / np.linalg.norm(q - p)
        n2 = np.array([-dvec[1], dvec[0]])  # left normal = inside for CCW
        lines.append(dict(n2=n2, d2=float(-n2 @ p)))

    def to3(p2, y):
        return p2[0] * ea + p2[1] * eb + y * UP

    def verts_from_lines(lines):
        return np.array([sp.line_intersect(lines[k - 1]["n2"], lines[k - 1]["d2"], lines[k]["n2"], lines[k]["d2"])
                         for k in range(len(lines))])

    H = H_pts
    walls = []
    # ---- 1) point evidence: one robust vote per view (views disagree by several cm on white walls)
    for k in range(n):
        p, q = V[k], V[(k + 1) % n]
        L = lines[k]
        tang = np.array([-L["n2"][1], L["n2"][0]])
        s_rng = [float(p @ tang), float(q @ tang)]
        pts = sp.fit_wall_points(Q, N, curv, L["n2"], L["d2"], s_rng, H, theta)
        pv = sp.per_view_wall_offsets(scene, L["n2"], L["d2"], s_rng, H, theta)
        pts["per_view"] = pv
        if pts.get("n", 0) >= 30:
            vals = np.array([x["offset_m"] for x in pv.values()])
            spread = float(np.std(vals)) if len(vals) >= 2 else 0.03
            pts["view_spread_m"] = spread
            pts["offset_merged_cloud_m"] = pts["offset_m"]
            if len(vals) >= 2:
                pts["offset_m"] = float(np.median(vals))
            pts["sigma_m"] = max(spread / np.sqrt(max(len(vals), 1)), pts["sigma_m"], 0.01)
        else:
            pts = dict(n=pts.get("n", 0), per_view=pv)
        walls.append(dict(index=k, points=pts))
        if pts.get("offset_m") is not None:
            L["d2"] -= pts["offset_m"]
    # ---- 2) photo evidence: multi-view plane sweep of each wall (cameras are far more consistent than the
    #         per-view depth maps); furniture occlusion from a provisional shell + point occupancy
    from roomtwin import shell_texture as st

    def provisional(lines, H):
        V2 = verts_from_lines(lines)
        g = dict(frame=dict(ea=ea.tolist(), eb=eb.tolist()), H=H, polygon_ab=V2.tolist(), walls=[], openings=[])
        for k in range(len(lines)):
            n3 = lines[k]["n2"][0] * ea + lines[k]["n2"][1] * eb
            g["walls"].append(dict(index=k, A3=to3(V2[k], 0).tolist(), B3=to3(V2[(k + 1) % len(lines)], 0).tolist(),
                                   n3=n3.tolist()))
        return st.build_surfaces(g)

    surfs = provisional(lines, H)
    occ = st.Occupancy(scene.P, surfs)
    offsets = np.round(np.arange(-0.2, 0.2001, 0.01), 3)
    for k, w in enumerate(walls):
        L = lines[k]
        pts = w["points"]
        ph = sp.plane_sweep(scene, surfs[2 + k], offsets, occ) if photo_refine else None
        if ph is not None:
            ph.pop("profile", None)
        w["photo"] = ph
        use_photo = ph is not None and ph["contrast"] > 0.03 and ph["n_pairs_agree"] >= 2 and \
            abs(ph["offset_m"]) < offsets[-1] - 0.015
        off, sig = sp.fuse([(0.0, pts.get("sigma_m")) if pts.get("offset_m") is not None else (None, None),
                            (ph["offset_m"], ph["sigma_m"]) if use_photo else (None, None)])
        w["photo_used"] = bool(use_photo)
        w["offset_photo_vs_points_m"] = ph["offset_m"] if ph else None
        w["sigma_fused_m"] = sig
        if off is not None:
            L["d2"] -= off
        w["offset_fused_m"] = (pts.get("offset_m") or 0.0) + (off or 0.0)
        # non-Manhattan wall only with strong evidence
        if pts.get("n", 0) > 500 and abs(pts.get("yaw_dev_deg", 0)) > nonmanhattan_deg and \
                pts["rms_free_m"] < 0.6 * pts["rms_manhattan_m"] and pts["patches"] > 40:
            L["n2"], L["d2"] = np.array(pts["free_n"]), pts["free_d"]
            w["non_manhattan"] = True
        else:
            w["non_manhattan"] = False
        log(f"wall {k}: points {(pts.get('offset_m') or float('nan')) * 100:+.1f}±{(pts.get('sigma_m') or 0) * 100:.1f} cm "
            f"views {[round(x['offset_m'] * 100, 1) for x in pts.get('per_view', {}).values()]} "
            f"(yaw dev {pts.get('yaw_dev_deg', float('nan')):+.2f}°) | plane-sweep "
            + (f"{ph['offset_m'] * 100:+.1f}±{ph['sigma_m'] * 100:.1f} cm (zncc {ph['peak_zncc']:.2f} vs median "
               f"{ph['median_zncc']:.2f}, pairs agree {ph['n_pairs_agree']}/{ph['n_pairs']})" if ph else "-")
            + f" {'USED' if use_photo else 'not used'} -> total {w['offset_fused_m'] * 100:+.1f} cm")

    # ---- 3) ceiling: points + plane sweep of the ceiling
    surfs = provisional(lines, H)
    sig_pts = max(float(np.diff(ceil["height_p10_p90"])[0]) / 2.56 / np.sqrt(max(ceil["area_m2"] / 0.04, 1)), 0.005)
    cp = sp.plane_sweep(scene, surfs[1], offsets, occ) if photo_refine else None
    if cp is not None:
        cp.pop("profile", None)
    out["ceiling_photo"] = cp
    use = cp is not None and cp["contrast"] > 0.03 and cp["n_pairs_agree"] >= 2 and abs(cp["offset_m"]) < offsets[-1] - 0.015
    # ceiling normal points down (into the room): +offset = lower ceiling
    Hf, Hs = sp.fuse([(H_pts, sig_pts), (H_pts - cp["offset_m"], cp["sigma_m"]) if use else (None, None)])
    out["ceiling"] = dict(height_m=Hf, sigma_m=Hs, points_m=H_pts, points_sigma_m=sig_pts,
                          photo_m=(H_pts - cp["offset_m"]) if cp else None, photo_used=bool(use))
    log(f"ceiling: points {H_pts:.3f}±{sig_pts:.3f} | plane-sweep " +
        (f"{H_pts - cp['offset_m']:.3f}±{cp['sigma_m']:.3f} (zncc {cp['peak_zncc']:.2f}/{cp['median_zncc']:.2f}, "
         f"pairs {cp['n_pairs_agree']}/{cp['n_pairs']})" if cp else "-") + f" {'USED' if use else 'not used'} -> {Hf:.3f} m")
    H = Hf
    # floor: same sweep as a sanity check of the frame (floor y=0 came from the points)
    fp = sp.plane_sweep(scene, surfs[0], offsets, occ) if photo_refine else None
    if fp is not None:
        fp.pop("profile", None)
        log(f"floor plane-sweep check: {fp['offset_m'] * 100:+.1f} cm (pairs {fp['n_pairs_agree']}/{fp['n_pairs']}) "
            f"-- not applied, reported")
    out["floor_photo_check"] = fp

    V2 = verts_from_lines(lines)
    out["frame"] = dict(ea=ea.tolist(), eb=eb.tolist(), theta_deg=float(np.degrees(theta)))
    out["H"] = H
    # ---- assemble walls in 3D
    for k, w in enumerate(walls):
        p, q = V2[k], V2[(k + 1) % n]
        L = lines[k]
        n3 = L["n2"][0] * ea + L["n2"][1] * eb
        A3, B3 = to3(p, 0.0), to3(q, 0.0)
        w.update(A3=A3.tolist(), B3=B3.tolist(), n3=n3.tolist(), d3=float(-n3 @ A3),
                 length_m=float(np.linalg.norm(B3 - A3)), height_m=H,
                 plane=dict(n=n3.tolist(), d=float(-n3 @ A3), note="n.x + d = 0, n points into the room"))
        ax = int(abs(L["n2"][1]) > .7)
        if any(a == ax and abs(V[k][ax] - at) < .1 for a, at in unseen):
            w["assumed"] = True                  # no photo shows it: lengths that end here mean nothing
    out["walls"] = walls
    out["polygon_xz"] = [[float(to3(p, 0)[0]), float(to3(p, 0)[2])] for p in V2]
    out["polygon_ab"] = V2.tolist()
    out["floor_area_m2"] = abs(sp.poly_area(V2))
    return out


def detect_openings(scene, geo, door_height_assumed=2.03):
    """Openings = regions of a wall that camera rays pass THROUGH (depth beyond the wall plane).
    Door sides are then refined by scanning the photos for the vertical jamb edges."""
    H = geo["H"]
    ops = []
    grads = None
    for w in geo["walls"]:
        surf, thru, pv, thr_s = sp.wall_ray_evidence(scene, w, H)
        found = sp.find_openings(surf, thru, H=H)
        w["opening_evidence"] = dict(through_rays_per_view=pv)
        A, B, n3 = np.array(w["A3"]), np.array(w["B3"]), np.array(w["n3"])
        tang = (B - A) / np.linalg.norm(B - A)
        for o in found:
            o["wall"] = w["index"]
            o["kind"] = "door" if o["y0"] < 0.12 else "window"
            o["width_rays_m"] = o["s1"] - o["s0"]
            # photo refinement of the two vertical sides (jamb / wall-edge lines)
            if grads is None:
                grads = [sp.Grad(v) for v in scene.views]
            offs = np.arange(-0.15, 0.1501, 0.005)
            ytop = min(o["y1"], 1.9)
            sides = {}
            for key in ("s0", "s1"):
                s0 = o[key]
                mk = lambda off, s0=s0: [(A + (s0 + off) * tang + max(o["y0"], 0.05) * UP,
                                          A + (s0 + off) * tang + ytop * UP)]
                c = sp.combine_profiles(sp.scan_lines(grads, mk, offs), offs)
                sides[key] = c
                if c and ((c["prominence"] > 1.15 and c["n_views_agree"] >= 2) or
                          (c["n_views"] == 1 and c["prominence"] > 3)):
                    o[key + "_photo"] = s0 + c["offset_m"]
                    o[key + "_photo_views"] = c["n_views_agree"]
            o["side_scans"] = {k: (None if c is None else {kk: c[kk] for kk in ("offset_m", "prominence", "n_views",
                                                                              "n_views_agree", "per_view_offset_m")})
                               for k, c in sides.items()}
            if "s0_photo" in o and "s1_photo" in o:
                o["s0"], o["s1"] = o["s0_photo"], o["s1_photo"]
                o["sides_from"] = "photo jamb edges"
            else:
                o["sides_from"] = "through-ray raster (5 cm)"
            if o["kind"] == "door":
                # threshold: floor visible between the jambs behind the inner wall face.  Oblique views see the
                # jamb faces at the inner face (narrowing the through-ray opening by ~thickness*tan(angle)),
                # but the threshold floor between the jambs is seen right up to them.
                t = thr_s[(thr_s > o["s0"] - 0.3) & (thr_s < o["s1"] + 0.3)]
                if len(t) > 200:
                    h, e = np.histogram(t, bins=np.arange(o["s0"] - 0.3, o["s1"] + 0.3001, 0.01))
                    occ_bins = np.where(h >= max(3, 0.1 * np.median(h[h > 0])))[0]
                    # contiguous run that overlaps the opening centre
                    cbin = int((((o["s0"] + o["s1"]) / 2) - e[0]) / 0.01)
                    if cbin in occ_bins:
                        lo = hi = cbin
                        while lo - 1 in occ_bins:
                            lo -= 1
                        while hi + 1 in occ_bins:
                            hi += 1
                        t0, t1 = e[lo], e[hi + 1]
                        o["threshold_extent"] = [float(t0), float(t1)]
                        o["width_threshold_m"] = float(t1 - t0)
                        ov = min(t1, o["s1"]) - max(t0, o["s0"])
                        if ov > 0.5 * (o["s1"] - o["s0"]) and t1 - t0 < o["s1"] - o["s0"] + 0.35:
                            o["s0"], o["s1"] = float(t0), float(t1)
                            o["sides_from"] = "threshold floor points between the jambs"
            o["width_m"] = o["s1"] - o["s0"]
            o["height_observed_m"] = o["y1"] - o["y0"]
            if o["kind"] == "door":
                o["cut"] = True
                if o["top_bounded"]:
                    o["y1_model"] = o["y1"]
                    o["height_note"] = "top observed"
                else:
                    o["y1_model"] = max(o["y1"], min(door_height_assumed, H - 0.05))
                    o["height_note"] = (f"top of the opening not visible in any photo (observed up to {o['y1']:.2f} m); "
                                        f"modelled with an ASSUMED {o['y1_model']:.2f} m")
            else:
                # windows here are mostly hidden by curtains: the visible glass is a lower bound on the opening,
                # so it is reported but not cut (the photo of curtain + glass is textured onto the wall instead)
                o["cut"] = False
                o["y1_model"] = o["y1"]
                o["height_note"] = "partial view (curtain); reported, not cut"
            c = A + (o["s0"] + o["s1"]) / 2 * tang
            o["center_xz"] = [float(c[0]), float(c[2])]
            ops.append(o)
    return ops


def texture_shell(scene, geo, texel, out_dir):
    from roomtwin import shell_texture as st
    surfs = st.build_surfaces(geo)
    names = scene.names
    occ = st.Occupancy(scene.P, surfs)
    log(f"occupancy: {occ.n_points} non-shell points, {int(occ.solid.sum())} solid 5 cm voxels")
    # pass 1 (coarse) for exposure gains
    coarse = []
    for s in surfs:
        X, inside = st.texel_grid(s, max(texel * 4, 0.02))
        coarse.append(st.sample_views(scene, s, X, inside, occ, vis_step=1))
    gains, pair_ratios = st.exposure_gains(coarse, names)
    log("exposure gains (R,G,B per view): " + ", ".join(f"{n} {np.round(g, 3).tolist()}" for n, g in zip(names, gains)))
    textures, masks, info = {}, {}, {}
    (out_dir / "textures").mkdir(exist_ok=True)
    from PIL import Image
    fallback = None
    for s in sorted(surfs, key=lambda s: s["kind"] != "wall"):
        X, inside = st.texel_grid(s, texel)
        smp = st.sample_views(scene, s, X, inside, occ)
        nrej = st.consensus_reject(smp, gains)
        tex, obs, label = st.composite(smp, gains, inside, texel)
        fill_from = None
        if obs[inside].mean() < 0.05 and fallback is not None:
            fill_from = fallback
        img, fillc = st.fill_unobserved(tex, obs, inside, fill_from, texel)
        if s["kind"] == "wall" and obs.sum() > 1000 and fallback is None:
            fallback = fillc
        textures[s["name"]] = img
        masks[s["name"]] = np.where(obs, 255, 0).astype(np.uint8)
        Image.fromarray(img).save(out_dir / "textures" / f"{s['name']}.jpg", quality=90)
        Image.fromarray(masks[s["name"]]).save(out_dir / "textures" / f"{s['name']}_mask.png")
        cnt = {names[k]: int((label[inside] == k).sum()) for k in range(len(names))}
        info[s["name"]] = dict(texels=list(inside.shape[::-1]), observed_frac=float(obs[inside].mean()),
                               fill_rgb=[int(x) for x in fillc], best_view_texels=cnt,
                               consensus_rejected_texel_views=nrej)
        log(f"texture {s['name']}: {inside.shape[1]}x{inside.shape[0]} texels, observed {obs[inside].mean() * 100:.0f}%")
    return surfs, textures, masks, dict(gains={n: g.tolist() for n, g in zip(names, gains)},
                                        pairwise_ratio=pair_ratios, surfaces=info, texel_m=texel)


def verify_render(scene, geo, surfs, textures, masks, out_dir, width=720):
    """Render the textured shell from every input camera, overlay on the photo, and compare shell depth with
    the reconstruction's depth map (structure pixels should agree; depth far BEHIND a wall = opening/mirror/
    misplaced wall)."""
    import cv2
    from roomtwin import shell_texture as st
    chk = out_dir / "check"
    chk.mkdir(exist_ok=True)
    segs = st.wire_segments(surfs)
    res = {}
    for v in scene.views:
        rgb, depth, sid, obs, K = st.render(v, surfs, textures, width, masks)
        photo, _ = v.image(2048)
        photo = cv2.resize(photo, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        blend = (0.5 * photo + 0.5 * rgb).astype(np.uint8)
        wire = st.draw_wire(photo.copy(), v, K, segs, (255, 40, 40), 2)
        rnd = st.draw_wire(rgb.copy(), v, K, segs, (255, 40, 40), 1)
        # depth comparison with the depth map (full-res pixel of each render pixel)
        h, w = depth.shape
        ys, xs = np.mgrid[0:h, 0:w]
        uvf = np.c_[(xs.ravel() + 0.5) / w * v.width, (ys.ravel() + 0.5) / h * v.height]
        D = v.depth_at(uvf).reshape(h, w)
        valid = (sid >= 0) & np.isfinite(D) & (D > 0)
        if v.conf is not None:
            cf = v.conf
            ch, cw = cf.shape
            cfi = cf[np.clip((ys * ch / h).astype(int), 0, ch - 1), np.clip((xs * cw / w).astype(int), 0, cw - 1)]
            valid &= cfi > 1.0
        dz = D - depth
        tol = 0.10 + 0.03 * depth
        struct = valid & (np.abs(dz) < tol)
        behind = valid & (dz > tol)
        stats = dict(pixels=int(valid.sum()), frac_on_shell=float(struct.sum() / max(valid.sum(), 1)),
                     frac_in_front=float((valid & (dz < -tol)).sum() / max(valid.sum(), 1)),
                     frac_behind_shell=float(behind.sum() / max(valid.sum(), 1)),
                     median_dz_on_shell_m=float(np.median(dz[struct])) if struct.any() else None,
                     mad_dz_on_shell_m=float(np.median(np.abs(dz[struct] - np.median(dz[struct])))) if struct.any() else None,
                     frac_render_observed=float(obs[sid >= 0].mean()) if (sid >= 0).any() else None)
        res[v.name] = stats
        dimg = np.zeros((h, w, 3), np.uint8)
        dimg[valid] = (90, 90, 90)
        dimg[struct] = (60, 200, 60)
        dimg[behind] = (230, 40, 40)
        dimg[valid & (dz < -tol)] = (60, 120, 230)
        top = np.concatenate([photo, rnd], 1)
        bot = np.concatenate([wire, cv2.addWeighted(blend, 0.6, dimg, 0.4, 0)], 1)
        panel = np.concatenate([top, bot], 0)
        for (txt, xy) in [("photo", (0, 0)), ("rendered shell (texture from all views)", (w, 0)),
                          ("shell edges on photo", (0, h)),
                          ("depth map vs shell: green on shell, blue in front, red BEHIND", (w, h))]:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(panel, xy, (xy[0] + tw + 8, xy[1] + th + 10), (0, 0, 0), -1)
            cv2.putText(panel, txt, (xy[0] + 4, xy[1] + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
                        cv2.LINE_AA)
        cv2.imwrite(str(chk / f"overlay_{v.name}.jpg"), panel[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        log(f"check {v.name}: on-shell {stats['frac_on_shell'] * 100:.0f}%  in-front {stats['frac_in_front'] * 100:.0f}%  "
            f"BEHIND {stats['frac_behind_shell'] * 100:.1f}%  median dz {stats['median_dz_on_shell_m'] or 0:+.3f} m")
    return res


def plan_png(scene, geo, path, res=0.01):
    """Top-down plan: points (coloured), room polygon, openings, cameras, dimensions."""
    import cv2
    P, col = scene.P, scene.col
    V = np.array(geo["polygon_xz"])
    lo = V.min(0) - 0.6
    hi = V.max(0) + 0.6
    hi[0] = max(hi[0], lo[0] + 6.2)                          # room for the caption above a small room
    W, Hh = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
    img = np.full((Hh, W, 3), 255, np.uint8)
    sel = (P[:, 1] > 0.05) & (P[:, 1] < geo["H"] - 0.1)
    o = np.argsort(P[sel, 1])
    Q, c = P[sel][o], col[sel][o]
    ix = ((Q[:, 0] - lo[0]) / res).astype(int)
    iz = ((Q[:, 2] - lo[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < W) & (iz >= 0) & (iz < Hh)
    img[iz[ok], ix[ok]] = (0.35 * c[ok] + 0.65 * 255).astype(np.uint8)
    pts = ((V - lo) / res).astype(np.int32)
    cv2.polylines(img, [pts], True, (20, 20, 20), 3, cv2.LINE_AA)
    for w in geo["walls"]:
        A, B = np.array(w["A3"])[[0, 2]], np.array(w["B3"])[[0, 2]]
        m = (A + B) / 2
        n = np.array(w["n3"])[[0, 2]]
        p = ((m + n * 0.25 - lo) / res).astype(int)
        cv2.putText(img, f"W{w['index']} {w['length_m']:.2f}m", tuple(p - [40, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 160), 1, cv2.LINE_AA)
    for op in geo["openings"]:
        w = geo["walls"][op["wall"]]
        A, B = np.array(w["A3"]), np.array(w["B3"])
        t = (B - A) / np.linalg.norm(B - A)
        a, b = A + op["s0"] * t, A + op["s1"] * t
        pa, pb = ((a[[0, 2]] - lo) / res).astype(int), ((b[[0, 2]] - lo) / res).astype(int)
        cv2.line(img, tuple(pa), tuple(pb), (0, 170, 0) if op["cut"] else (0, 140, 255), 7)
        cv2.putText(img, f"{op['kind']} {op['width_m']:.2f}m", tuple(((pa + pb) // 2) + [5, -10]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1, cv2.LINE_AA)
    for v in scene.views:
        Cc = v.C[[0, 2]]
        f = v.R[2][[0, 2]]
        p = ((Cc - lo) / res).astype(int)
        q = ((Cc + 0.3 * f / max(np.linalg.norm(f), 1e-6) - lo) / res).astype(int)
        cv2.arrowedLine(img, tuple(p), tuple(q), (200, 0, 200), 2)
        cv2.putText(img, v.name[-2:], tuple(p + [4, 14]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 200), 1)
    cv2.putText(img, f"ceiling {geo['H']:.3f} m, floor {geo['floor_area_m2']:.1f} m2, 1 px = {res * 100:.0f} cm (x right, z down)",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img[..., ::-1])


def room_measures(geo):
    """Wall-to-wall distances (parallel pairs facing each other), adjacent wall angles, ceiling height."""
    walls = geo["walls"]
    n = len(walls)
    adj = []
    for k in range(n):
        w1, w2 = walls[k], walls[(k + 1) % n]
        a = np.degrees(np.arccos(np.clip(np.dot(w1["n3"], w2["n3"]), -1, 1)))
        f1, f2 = w1["points"].get("free_n"), w2["points"].get("free_n")
        free = None
        if f1 and f2:
            free = float(np.degrees(np.arccos(np.clip(abs(np.dot(f1, f2)), -1, 1))))
        V2 = np.array(geo["polygon_ab"])
        d1 = V2[(k + 1) % n] - V2[k]
        d2 = V2[(k + 2) % n] - V2[(k + 1) % n]
        turn = d1[0] * d2[1] - d1[1] * d2[0]
        adj.append(dict(walls=[k, (k + 1) % n], model_angle_deg=float(180 - a), free_fit_angle_deg=free,
                        corner="convex (inside corner of the room)" if turn > 0 else "reflex (protruding corner)"))
    par = []
    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = np.array(walls[i]["n3"]), np.array(walls[j]["n3"])
            if ni @ nj > -0.99:
                continue
            Ai, Bi = np.array(walls[i]["A3"]), np.array(walls[i]["B3"])
            Aj, Bj = np.array(walls[j]["A3"]), np.array(walls[j]["B3"])
            t = (Bi - Ai) / np.linalg.norm(Bi - Ai)
            si = sorted([0, np.linalg.norm(Bi - Ai)])
            sj = sorted([(Aj - Ai) @ t, (Bj - Ai) @ t])
            ov = min(si[1], sj[1]) - max(si[0], sj[0])
            if ov <= 0.05:
                continue
            dist = float(abs((Aj - Ai) @ ni))
            sig = float(np.hypot(walls[i].get("sigma_fused_m") or 0.03, walls[j].get("sigma_fused_m") or 0.03))
            par.append(dict(walls=[i, j], distance_m=dist, sigma_m=sig, overlap_m=float(ov)))
    return dict(adjacent_angles=adj, parallel_distances=par, ceiling_height_m=geo["H"],
                wall_lengths_m={w["index"]: w["length_m"] for w in walls})


def crop_furniture(mesh, surfs, geo, margin=0.06):
    """Keep the parts of a fused room mesh that are furniture: drop faces within `margin` of a shell surface
    (walls / floor / ceiling are the shell's job), outside the room polygon or above the ceiling."""
    from roomtwin import shell_texture as st
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    c = V[F].mean(1)
    keep = np.ones(len(F), bool)
    for s in surfs:
        dist = c @ s["n"] + s["d"]
        near = np.abs(dist) < margin
        if s["kind"] == "wall":
            u = (c - s["O"]) @ s["U"]
            near &= (u > -margin) & (u < s["Lu"] + margin)
        keep &= ~near
    ea, eb = np.array(geo["frame"]["ea"]), np.array(geo["frame"]["eb"])
    inside = st.points_in_poly(np.c_[c @ ea, c @ eb], np.array(geo["polygon_ab"]))
    keep &= inside & (c[:, 1] > 0) & (c[:, 1] < geo["H"])
    sub = mesh.submesh([np.where(keep)[0]], append=True)
    return sub, dict(faces_in=int(len(F)), faces_kept=int(keep.sum()), margin_m=margin)


def combined_scene(md, out_dir, surfs, textures, geo):
    fused = md / "fused" / "mesh.ply"
    if not fused.exists():
        return None
    import trimesh
    from roomtwin import shell_texture as st
    m = trimesh.load(fused, process=False)
    furn, info = crop_furniture(m, surfs, geo)
    furn.export(out_dir / "furniture.ply")
    path = st.export_glb(surfs, textures, out_dir / "scene.glb", extra_meshes=[("furniture", furn)])
    log(f"scene.glb = shell + furniture from {fused} ({info['faces_kept']}/{info['faces_in']} faces kept)")
    return dict(path=str(path), fused_mesh=str(fused), **info,
                note="furniture = fused mesh minus everything within 6 cm of the shell or outside the room")


def load_shell(out_dir):
    """Surfaces + textures of an existing shell (for re-combining with a newer fused mesh)."""
    from PIL import Image
    from roomtwin import shell_texture as st
    geo = json.loads((out_dir / "shell.json").read_text())
    for o in geo.get("openings", []):
        o.setdefault("y1_model", o["y1"])
    surfs = st.build_surfaces(geo)
    textures = {s["name"]: np.asarray(Image.open(out_dir / "textures" / f"{s['name']}.jpg").convert("RGB"))
                for s in surfs}
    return geo, surfs, textures


def dollhouse(surfs, textures, geo, path, width=1400):
    """Render from outside/above: ceiling and near walls are back-facing and culled -> cut-away view."""
    import cv2
    from roomtwin import shell_texture as st
    from roomtwin.shell_planes import View
    V = np.array(geo["polygon_xz"])
    ctr = np.array([V[:, 0].mean(), 0.0, V[:, 1].mean()])
    span = float(np.ptp(V, axis=0).max())
    eye = ctr + np.array([0.35 * span, 1.9 * span, 1.25 * span])
    fwd = ctr + np.array([0, 0.6, 0]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    h = int(width * 0.75)
    f = width * 0.9
    K = np.array([[f, 0, width / 2], [0, f, h / 2], [0, 0, 1.0]])
    view = View("dollhouse", K, R, -R @ eye, width, h)
    rgb, depth, sid, obs, _ = st.render(view, surfs, textures, width)
    rgb[sid < 0] = 255
    cv2.imwrite(str(path), rgb[..., ::-1])


def room_shell(room, photo_refine=True):
    """Shell of a new room from its metric depth maps. Writes rooms/<name>/shell.json and a plan picture (private)."""
    from roomtwin.views import load_views, scene_paths
    t0, paths = time.time(), scene_paths(room)
    report = paths["root"] / "capture.json"
    lost = [n for n, _ in json.loads(report.read_text()).get("misplaced", [])] if report.exists() else []          # photos in a wrong place would bend the walls
    with np.load(paths["recon"] / "points.npz") as z:
        keep = ~np.isin(z["names"].astype(str)[z["view"]], lost)
        scene = sp.Scene.from_views({n: v for n, v in load_views(room).items() if n not in lost}, {k: z[k][keep] for k in ("xyz", "rgb")})
    geo = detect_structure(scene, photo_refine=photo_refine, assume_height=2.6)
    geo["openings"] = detect_openings(scene, geo)
    for o in geo["openings"]:
        log(f"opening on wall {o['wall']}: {o['kind']} {o['width_m']:.2f} m wide, y {o['y0']:.2f}-{o['y1']:.2f}; {o['height_note']}")
    geo["measures"] = room_measures(geo)
    check = paths["root"] / "private/checks"
    check.mkdir(parents=True, exist_ok=True)
    plan_png(scene, geo, check / "plan.png")
    geo.pop("cells", None); geo.pop("method_dir", None)
    geo["runtime_s"] = time.time() - t0
    paths["shell"].write_text(json.dumps(_round(geo), indent=1))
    log("wrote", paths["shell"], f"({geo['runtime_s']:.0f} s)")
    return geo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir", nargs="?", default="outputs/room1/best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--images", default=None)
    ap.add_argument("--texel", type=float, default=0.005, help="texture resolution, metres per texel")
    ap.add_argument("--no-photo-refine", action="store_true")
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--room", default=None, help="a room made by `roomtwin new` (rooms/<name>): photos + metric depth maps in, "
                    "shell.json next to cams.json out; no textures")
    ap.add_argument("--combine-only", action="store_true",
                    help="only (re)build scene.glb from an existing shell + <method_dir>/fused/mesh.ply")
    a = ap.parse_args(argv)
    if a.room:
        return room_shell(a.room, photo_refine=not a.no_photo_refine)
    md = Path(a.method_dir)
    out_dir = Path(a.out) if a.out else md / "shell"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check").mkdir(exist_ok=True)
    if a.combine_only:
        geo, surfs, textures = load_shell(out_dir)
        info = combined_scene(md, out_dir, surfs, textures, geo)
        if info is None:
            raise SystemExit(f"no {md / 'fused' / 'mesh.ply'}")
        geo["combined_scene"] = info
        (out_dir / "shell.json").write_text(json.dumps(_round(geo), indent=1))
        return geo
    t0 = time.time()
    log("loading", md)
    scene = sp.Scene(md, a.images)
    geo = detect_structure(scene, photo_refine=not a.no_photo_refine)
    geo["openings"] = detect_openings(scene, geo)
    for o in geo["openings"]:
        log(f"opening on wall {o['wall']}: {o['kind']} s {o['s0']:.3f}-{o['s1']:.3f} (rays {o['width_rays_m']:.2f} m, "
            f"sides from {o['sides_from']}) width {o['width_m']:.3f} m, y {o['y0']:.2f}-{o['y1']:.2f}; {o['height_note']}")
    geo["measures"] = room_measures(geo)
    if not a.no_texture:
        surfs, textures, masks, tinfo = texture_shell(scene, geo, a.texel, out_dir)
        geo["texture"] = tinfo
        from roomtwin import shell_texture as st
        st.export_glb(surfs, textures, out_dir / "shell.glb")
        log("wrote", out_dir / "shell.glb")
        geo["combined_scene"] = combined_scene(md, out_dir, surfs, textures, geo)
        dollhouse(surfs, textures, geo, out_dir / "check" / "dollhouse.png")
        geo["check"] = dict(render_vs_depth=verify_render(scene, geo, surfs, textures, masks, out_dir))
    (out_dir / "check").mkdir(exist_ok=True)
    plan_png(scene, geo, out_dir / "check" / "plan.png")
    geo["runtime_s"] = time.time() - t0
    # slim JSON: drop bulky evidence arrays
    for w in geo["walls"]:
        for k in ("photo", "photo_floor_only", "photo_ceiling_only"):
            if w.get(k):
                w[k].pop("profile", None)
    if geo.get("ceiling_photo"):
        geo["ceiling_photo"].pop("profile", None)
    geo.pop("cells", None)
    (out_dir / "shell.json").write_text(json.dumps(_round(geo), indent=1))
    log("wrote", out_dir / "shell.json", f"({geo['runtime_s']:.0f} s)")
    return geo


if __name__ == "__main__":
    main()
