"""Reference-object (closed MacBook lid) corner annotation with automatic sub-pixel refinement.

Workflow
--------
1. ROUGH corners were picked by eye from zoomed crops (~5-10 px accuracy at full resolution) and put
   in the physical order of `references.KNOWN_OBJECTS[...]["corner_order"]`:
       0 TL = hinge-left, 1 TR = hinge-right, 2 BR = front-right, 3 BL = front-left
   ("as seen from above, hinge = back edge"; left/right as for a person sitting at the laptop).
   Disambiguation used per view (see ROUGH_NOTES): the long (31.26 cm) edges are hinge/front; the
   Apple-logo leaf points toward the FRONT edge on a closed lid; the right side carries the
   SDXC/HDMI ports, the left side the headphone jack.  All six views agree with the room layout
   (desk = hinge-left direction, mattress = hinge-right, door = front-right, window = left side).
2. `refine_corners` fits a straight line to each of the 4 top-face edges (gradient search along the
   edge normal, middle 76 % of each edge so the rounded corners are ignored, RANSAC + least squares,
   2 passes) and intersects adjacent lines -> corners of the bounding rectangle, sub-pixel.

Multiple placements ("rulers")
------------------------------
The object may be MOVED between capture sessions. Each placement is a separate rigid ruler that is
valid only in its own image set (corners of different placements must never be triangulated together):
    purifier : session A (IMG_7280-7285), MacBook lying on the air purifier mid-room
    desk     : session B (IMG_7287-7293, ~1.5 h later), MacBook on the desk; purifier moved too
macbook.json layout (backward compatible):
    "images"            : the PRIMARY placement only (legacy readers keep working and only see session A)
    "placements"        : {placement: {"session", "description", "images": {name: {...}}}}
    "primary_placement" : name of the placement mirrored in "images" (defines the metric frame origin)
Readers: load_annotations (legacy, primary only), load_placements ({placement: {name: corners}}),
load_all_views (flat {name: corners} over all placements; for per-image PnP only).

CLI:  python -m roomtwin.annotate [--scene data/room1] [--debug-dir outputs/room1/report_assets]
writes data/<scene>/annotations/macbook.json and diagnostic overlays.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .images import load_photos
from .references import KNOWN_OBJECTS

OBJECT = "macbook_pro_14_2021"
CORNER_NAMES = ["TL_hinge_left", "TR_hinge_right", "BR_front_right", "BL_front_left"]

# Rough corners (full-res, EXIF-oriented px), order TL(hinge-left), TR(hinge-right), BR(front-right), BL(front-left)
ROUGH = {
    "IMG_7280": [[1873, 3773], [2269, 3935], [1968, 4099], [1578, 3913]],
    "IMG_7281": [[1367, 2404], [1515, 2462], [1404, 2531], [1257, 2456]],
    "IMG_7282": [[3145, 4080], [3368, 4580], [2705, 4630], [2585, 4115]],
    "IMG_7283": [[2032, 3935], [1391, 3252], [2011, 3012], [2701, 3576]],
    "IMG_7284": [[1707, 4645], [2315, 3842], [3057, 4060], [2600, 5050]],
    "IMG_7285": [[2300, 4780], [2935, 4960], [2750, 5450], [2078, 5200]],
    # session B: MacBook on the desk (right part), rough corners read off gridded full-res crops
    "IMG_7287": [[3623, 2527], [4670, 2541], [4838, 3192], [3669, 3192]],
    "IMG_7288": [[3671, 2553], [4707, 2571], [4882, 3211], [3720, 3208]],
    "IMG_7289": [[2498, 3494], [3162, 4222], [2218, 4542], [1762, 3670]],
    "IMG_7290": [[2922, 1370], [3090, 850], [3770, 697], [3688, 1265]],
    "IMG_7291": [[3578, 2070], [4634, 2119], [4783, 2502], [3561, 2419]],
    "IMG_7292": [[2468, 4712], [2681, 3671], [3760, 3521], [4033, 4589]],
    "IMG_7293": [[3621, 3396], [1551, 3599], [1544, 2458], [3250, 2413]],
}
PLACEMENTS = {
    "purifier": dict(session="A", images=["IMG_7280", "IMG_7281", "IMG_7282", "IMG_7283", "IMG_7284", "IMG_7285"],
                     description="session A: closed MacBook lying on the air purifier mid-room"),
    "desk": dict(session="B", images=["IMG_7287", "IMG_7288", "IMG_7289", "IMG_7290", "IMG_7291", "IMG_7292", "IMG_7293"],
                 description="session B (~1.5 h after A): closed MacBook on the desk (right part); the purifier was moved too"),
}
PRIMARY_PLACEMENT = "purifier"
ROUGH_NOTES = {
    "IMG_7280": "leaf (blurry) points to near-left edge => front; ports (SD/TB/HDMI) on near-right edge => right side. Camera at front-right.",
    "IMG_7281": "ultrawide, logo unresolvable (lid ~250 px); same viewpoint family as IMG_7280 (desk behind lid), assigned identically.",
    "IMG_7282": "leaf points image-left => front = left edge; SD/TB/HDMI ports visible on near (bottom) edge => right side. Camera on the right side.",
    "IMG_7283": "leaf clearly points image-right => front = far-right edge; round headphone jack on near edge => left side. Camera at hinge-left.",
    "IMG_7284": "leaf clearly points down-right => front = right edge. Camera at front-left (looks at mattress = hinge-right).",
    "IMG_7285": "leaf clearly points down => front = bottom (near) edge. Camera at front-right, above.",
    "IMG_7287": "desk, camera in front of the desk above the chair: logo upside-down, leaf points down => front = near edge; front lid notch visible on the near edge. TL = far-left.",
    "IMG_7288": "same viewpoint family as IMG_7287 (slightly right): leaf points down => front = near edge. TL = far-left.",
    "IMG_7289": "camera at the desk's front-right, looking down: leaf points image-left => front = left long edge (toward the chair); SD/HDMI/TB ports on the near short edge => right side (consistent). TL = far (top) corner.",
    "IMG_7290": "camera at the left end of the desk looking along it: leaf points image-right => front = right edge (toward the chair); MagSafe/TB/TB/headphone jack on the near edge => left side (consistent). TL = near-left corner.",
    "IMG_7291": "camera in front of the desk, low: leaf points down => front = near edge (lid notch visible). TL = far-left.",
    "IMG_7292": "close, from the desk's left: leaf points image-right => front = right edge; MagSafe/TB/TB/headphone jack on the near edge => left side (consistent). TL = near-left corner.",
    "IMG_7293": "camera behind the monitor looking into the room (purifier now by the suitcase): logo upright, leaf points up => front = far edge; hinge = near edge. TL = near-right.",
}


def _sample_profiles(img, pts, nrm, s):
    """img (H,W,C) float32; pts (M,2); nrm (2,); s (S,) offsets -> (M,S,C) bilinear samples."""
    xy = pts[:, None, :] + s[None, :, None] * nrm[None, None, :]
    mx = xy[..., 0].astype(np.float32)
    my = xy[..., 1].astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _fit_line(pts, thr=1.5, iters=300, rng=None):
    """RANSAC + total-least-squares line. Returns (point, unit dir, inlier mask)."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(pts)
    best = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        if np.linalg.norm(d) < 1e-6:
            continue
        nn = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        r = np.abs((pts - pts[i]) @ nn)
        inl = r < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(3):  # refine with TLS on inliers
        q = pts[best]
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c)
        u = vt[0]
        nn = np.array([-u[1], u[0]])
        r = np.abs((pts - c) @ nn)
        best = r < thr
    q = pts[best]
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c)
    return c, vt[0], best


def _intersect(c1, u1, c2, u2):
    A = np.array([u1, -u2]).T
    t = np.linalg.solve(A, c2 - c1)
    return c1 + t[0] * u1


def refine_corners(rgb, rough, *, mode="first", frac=(0.12, 0.88), n_samples=160, passes=2,
                   rel_thresh=0.4):
    """Refine 4 rough lid corners to the intersection of 4 fitted straight edge lines.

    mode 'first': first strong gradient going outward from the lid interior (top-face boundary);
    mode 'max'  : strongest gradient in the window (sensitivity check; can jump to background texture,
                  e.g. wood grain next to a far edge).
    mode 'outer': the strongest gradient peak just OUTSIDE the first one, within the rim width
                  (<= max(3 px, 1.5 % of the lid size)); falls back to the first peak. This is the
                  'top face vs. outer edge of the bright rim' ambiguity only (preferred sensitivity check).
    Returns corners (4,2) and per-edge diagnostics.
    """
    rough = np.asarray(rough, float)
    ctr = rough.mean(0)
    size = np.mean([np.linalg.norm(rough[i] - rough[(i + 1) % 4]) for i in range(4)])
    img = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), max(0.7, size / 900))
    lines = []
    diag = []
    for e in range(4):
        p0, p1 = rough[e], rough[(e + 1) % 4]
        search = max(8.0, 0.05 * size)
        cur_p0, cur_p1 = p0.copy(), p1.copy()
        for ps in range(passes):
            d = cur_p1 - cur_p0
            L = np.linalg.norm(d)
            u = d / L
            nrm = np.array([-u[1], u[0]])
            if (0.5 * (cur_p0 + cur_p1) - ctr) @ nrm < 0:
                nrm = -nrm  # outward
            ts = np.linspace(frac[0], frac[1], n_samples)
            pts = cur_p0[None] + ts[:, None] * d[None]
            step = 0.25
            s = np.arange(-search, search + step, step)
            prof = _sample_profiles(img, pts, nrm, s)  # (M,S,C)
            g = np.gradient(prof, step, axis=1)
            mag = np.sqrt((g ** 2).sum(-1))  # (M,S)
            found = []
            for m in range(len(pts)):
                gm = mag[m]
                mx = gm.max()
                if mx < 4.0:  # no edge (very flat profile)
                    continue
                if mode == "max":
                    k = int(np.argmax(gm))
                elif mode == "outer":
                    pk = np.where((gm[1:-1] >= gm[:-2]) & (gm[1:-1] >= gm[2:]) & (gm[1:-1] >= rel_thresh * mx))[0] + 1
                    if len(pk) == 0:
                        continue
                    k = int(pk[0])
                    rim = int(round(max(3.0, 0.015 * size) / step))
                    later = [q for q in pk[1:] if q - k <= rim]
                    if later:
                        k = int(max(later, key=lambda q: gm[q]))
                else:
                    pk = np.where((gm[1:-1] >= gm[:-2]) & (gm[1:-1] >= gm[2:]) & (gm[1:-1] >= rel_thresh * mx))[0] + 1
                    if len(pk) == 0:
                        continue
                    k = int(pk[0])
                # parabolic sub-sample peak
                if 0 < k < len(gm) - 1:
                    a, b, c = gm[k - 1], gm[k], gm[k + 1]
                    den = a - 2 * b + c
                    off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
                else:
                    off = 0.0
                found.append(pts[m] + (s[k] + off * step) * nrm)
            found = np.array(found)
            c, uu, inl = _fit_line(found, thr=max(1.0, size / 600))
            # re-centre on the fitted line for the next pass, narrower window
            t0 = (cur_p0 - c) @ uu
            t1 = (cur_p1 - c) @ uu
            cur_p0, cur_p1 = c + t0 * uu, c + t1 * uu
            search = max(4.0, 0.012 * size)
        nn = np.array([-uu[1], uu[0]])
        res = (found[inl] - c) @ nn
        lines.append((c, uu))
        diag.append(dict(edge=f"{CORNER_NAMES[e]}->{CORNER_NAMES[(e + 1) % 4]}", n_points=int(len(found)),
                         n_inliers=int(inl.sum()), rms_px=float(np.sqrt(np.mean(res ** 2))),
                         points=found, inliers=inl))
    corners = np.array([_intersect(*lines[(i - 1) % 4], *lines[i]) for i in range(4)])
    return corners, diag


def draw_overlay(rgb, corners, diag, rough=None, title=""):
    """Composite: whole-lid view + 4 corner zooms."""
    corners = np.asarray(corners)
    ctr = corners.mean(0)
    size = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)])
    pad = 0.35 * size
    x0, y0 = np.floor(corners.min(0) - pad).astype(int)
    x1, y1 = np.ceil(corners.max(0) + pad).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, rgb.shape[1]), min(y1, rgb.shape[0])
    crop = rgb[y0:y1, x0:x1].copy()
    S = 900 / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    big = cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
    def P(p):
        return (int(round((p[0] - x0) * S)), int(round((p[1] - y0) * S)))
    cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for d in diag:
        for q, ok in zip(d["points"], d["inliers"]):
            cv2.circle(big, P(q), 1, (0, 200, 0) if ok else (0, 0, 255), -1)
    for i in range(4):
        cv2.line(big, P(corners[i]), P(corners[(i + 1) % 4]), (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(big, P(corners[i]), 5, cols[i], 2)
        cv2.putText(big, CORNER_NAMES[i].split("_", 1)[1], P(corners[i] + (corners[i] - ctr) * 0.08),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cols[i], 1, cv2.LINE_AA)
    if rough is not None:
        for q in np.asarray(rough):
            cv2.drawMarker(big, P(q), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
    cv2.putText(big, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    # corner zooms
    zs = []
    r = max(12, int(0.06 * size))
    for i in range(4):
        cx, cy = corners[i]
        xa, ya = int(cx) - r, int(cy) - r
        z = rgb[max(ya, 0):ya + 2 * r, max(xa, 0):xa + 2 * r].copy()
        Z = 300 / (2 * r)
        z = cv2.resize(z, (300, 300), interpolation=cv2.INTER_CUBIC) if z.shape[0] == 2 * r and z.shape[1] == 2 * r else np.zeros((300, 300, 3), np.uint8)
        z = cv2.cvtColor(z, cv2.COLOR_RGB2BGR)
        def Q(p):
            return (int(round((p[0] - xa) * Z)), int(round((p[1] - ya) * Z)))
        for j in (i - 1, i):
            a, b = corners[j % 4], corners[(j + 1) % 4]
            cv2.line(z, Q(a), Q(b), (255, 0, 255), 1, cv2.LINE_AA)
        for d in diag:
            for q, ok in zip(d["points"], d["inliers"]):
                if abs(q[0] - cx) < r and abs(q[1] - cy) < r:
                    cv2.circle(z, Q(q), 2, (0, 200, 0) if ok else (0, 0, 255), -1)
        cv2.circle(z, Q(corners[i]), 4, cols[i], 1)
        cv2.putText(z, CORNER_NAMES[i], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cols[i], 1, cv2.LINE_AA)
        zs.append(z)
    col = np.vstack(zs)
    h = max(big.shape[0], col.shape[0])
    out = np.zeros((h, big.shape[1] + col.shape[1], 3), np.uint8)
    out[:big.shape[0], :big.shape[1]] = big
    out[:col.shape[0], big.shape[1]:] = col
    return out


def load_annotations(path):
    """Legacy reader: corners of the PRIMARY placement only ({name: (4,2)})."""
    d = json.loads(Path(path).read_text())
    return {k: np.array(v["corners"], float) for k, v in d["images"].items()}


def placement_entries(d):
    """{placement: {name: entry-dict}} from a parsed macbook.json (legacy file -> one 'default' placement)."""
    if "placements" in d:
        return {p: v["images"] for p, v in d["placements"].items()}
    return {"default": d["images"]}


def load_placements(path, key="corners"):
    """{placement: {name: (4,2) corners}}; key='alt_corners_max_gradient' for the edge-definition alternative."""
    d = json.loads(Path(path).read_text())
    return {p: {n: np.array(v[key], float) for n, v in imgs.items() if key in v}
            for p, imgs in placement_entries(d).items()}


def load_all_views(path):
    """Flat {name: entry-dict} over all placements (each image belongs to exactly one placement)."""
    d = json.loads(Path(path).read_text())
    out = {}
    for p, imgs in placement_entries(d).items():
        for n, v in imgs.items():
            assert n not in out, f"{n} annotated in two placements"
            out[n] = dict(v, placement=p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="data/room1")
    ap.add_argument("--debug-dir", default="outputs/room1/report_assets")
    args = ap.parse_args(argv)
    scene = Path(args.scene)
    dbg = Path(args.debug_dir)
    dbg.mkdir(parents=True, exist_ok=True)
    out = {"object": OBJECT, "corner_order": CORNER_NAMES,
           "corner_order_definition": KNOWN_OBJECTS[OBJECT]["corner_order"],
           "coords": "full-resolution EXIF-oriented pixels (x right, y down), OpenCV pixel-centre convention",
           "method": "rough corners by eye, refined: straight-line fits to the 4 top-face edges (middle 76% of each edge), intersected",
           "primary_placement": PRIMARY_PLACEMENT,
           "placements_note": "each placement is a separate rigid ruler, valid only within its own image set; 'images' mirrors the primary placement for legacy readers",
           "images": {},
           "placements": {p: dict(session=v["session"], description=v["description"], images={}) for p, v in PLACEMENTS.items()}}
    place_of = {n: p for p, v in PLACEMENTS.items() for n in v["images"]}
    for ph in load_photos(scene / "images"):
        if ph.name not in ROUGH:
            continue
        rgb = ph.load_rgb()
        c, diag = refine_corners(rgb, ROUGH[ph.name], mode="first")
        cmax, _ = refine_corners(rgb, ROUGH[ph.name], mode="max")
        cout, _ = refine_corners(rgb, ROUGH[ph.name], mode="outer")
        entry = {
            "corners": np.round(c, 2).tolist(),
            "rough": ROUGH[ph.name],
            "alt_corners_max_gradient": np.round(cmax, 2).tolist(),
            "alt_corners_outer_edge": np.round(cout, 2).tolist(),
            "edge_fit_rms_px": [round(d["rms_px"], 3) for d in diag],
            "edge_inlier_frac": [round(d["n_inliers"] / max(d["n_points"], 1), 3) for d in diag],
            "rough_to_refined_px": np.round(np.linalg.norm(c - np.array(ROUGH[ph.name]), axis=1), 1).tolist(),
            "width": ph.width, "height": ph.height,
            "notes": ROUGH_NOTES.get(ph.name, ""),
        }
        pl = place_of[ph.name]
        out["placements"][pl]["images"][ph.name] = entry
        if pl == PRIMARY_PLACEMENT:
            out["images"][ph.name] = entry
        ov = draw_overlay(rgb, c, diag, ROUGH[ph.name], ph.name)
        cv2.imwrite(str(dbg / f"annot_{ph.name}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(ph.name, "rms", [round(d["rms_px"], 2) for d in diag], "moved", entry["rough_to_refined_px"],
              "max-vs-first", np.round(np.linalg.norm(c - cmax, axis=1), 2).tolist(),
              "outer-vs-first", np.round(np.linalg.norm(c - cout, axis=1), 2).tolist())
    ann = scene / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    (ann / "macbook.json").write_text(json.dumps(out, indent=1))
    print("wrote", ann / "macbook.json")


if __name__ == "__main__":
    main()
