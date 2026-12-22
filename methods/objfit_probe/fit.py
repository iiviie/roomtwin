"""Research probe: fit parametric furniture to named keypoints + image edges with known metric cameras.

    .venv/bin/python methods/objfit_probe/fit.py [--overlay DIR]

Prints parameters +- 1 sigma, residuals, the effect of edge refinement and leave-one-view-out keypoint error.
Pixels in keypoints_pass1.json are for photos resized to max side 1536 (EXIF-oriented). See docs/research/clean-objects.md.
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
CAMS = {c["name"][4:]: c for c in json.load(open(ROOT / "outputs/room1/best/cams.json"))}
SHELL = json.load(open(ROOT / "outputs/room1/best/shell/shell.json"))
KP = json.load(open(Path(__file__).with_name("keypoints_pass1.json")))
if "--pass2" in sys.argv: KP |= json.load(open(Path(__file__).with_name("keypoints_pass2_desk.json")))   # zoomed re-reading of the desk
YAW = np.radians(SHELL["manhattan"]["yaw_used_deg"])   # a = (cos,0,sin), b = (-sin,0,cos)
SIG_PX, SIG_YAW, WORK = 4.0, np.radians(2.0), 1536


def cam(n, side=WORK):
    c = CAMS[n]; s = side / max(c["width"], c["height"])
    return np.diag([s, s, 1]) @ np.array(c["K"]), np.array(c["R"]), np.array(c["t"])


def proj(n, X):
    K, R, t = cam(n); q = (np.atleast_2d(X) @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2:3]


def centre(n):
    _, R, t = cam(n); return -R.T @ t


# --- models: params -> named points, faces (quads). Local frame: x = width (left->right seen from the front),
#     y up, z = towards the front. yaw rotates local z to the facing direction (0 = +metric z).
def place(p, L):
    c, s = np.cos(p["yaw"]), np.sin(p["yaw"])
    L = np.atleast_2d(L).astype(float)
    return np.c_[p["x"] + c * L[:, 0] + s * L[:, 2], p["y"] + L[:, 1], p["z"] - s * L[:, 0] + c * L[:, 2]]


def box(p, w, h, d, y0=0.0):
    """8 corners b/t (bottom/top) x l/r x k/f (back/front); origin = bottom centre of the footprint."""
    n, L = [], []
    for ny, y in (("bottom", y0), ("top", y0 + h)):
        for nz, z in (("back", -d / 2), ("front", d / 2)):
            for nx, x in (("left", -w / 2), ("right", w / 2)):
                n.append(f"{ny}_{nz}_{nx}"); L.append([x, y, z])
    return dict(zip(n, place(p, L)))


FACES = [("bottom_front_left", "bottom_front_right", "top_front_right", "top_front_left"),
         ("bottom_back_right", "bottom_back_left", "top_back_left", "top_back_right"),
         ("bottom_back_left", "bottom_front_left", "top_front_left", "top_back_left"),
         ("bottom_front_right", "bottom_back_right", "top_back_right", "top_front_right"),
         ("top_front_left", "top_front_right", "top_back_right", "top_back_left")]


def m_wardrobe(p):
    pts = box(p, p["w"], p["h"], p["d"]); f = [[pts[k] for k in q] for q in FACES]
    L = lambda u, v: place(p, [[u - p["w"] / 2, v, p["d"] / 2]])[0]
    m = {"mirror_tl": L(p["mx0"], p["my1"]), "mirror_tr": L(p["mx1"], p["my1"]), "mirror_bl": L(p["mx0"], p["my0"]), "mirror_br": L(p["mx1"], p["my0"])}
    return {**pts, **m}, f + [[m["mirror_bl"], m["mirror_br"], m["mirror_tr"], m["mirror_tl"]]]


def m_desk(p):
    top = box(p, p["w"], p["t"], p["d"], p["h"] - p["t"])
    q = dict(p, x=p["x"] + np.cos(p["yaw"]) * (p["w"] - p["pw"]) / 2 - np.cos(p["yaw"]) * p["in"],
             z=p["z"] - np.sin(p["yaw"]) * (p["w"] - p["pw"]) / 2 + np.sin(p["yaw"]) * p["in"])
    ped = box(q, p["pw"], p["h"] - p["t"], p["d"] - 2 * p["in"])
    return {**top, "pedestal_bottom_front_right": ped["bottom_front_right"]}, [[top[k] for k in f] for f in FACES] + [[ped[k] for k in f] for f in FACES[:1] + FACES[3:4]]


def m_box(names):
    def f(p):
        pts = box(p, p["w"], p["h"], p["d"], 0.0)
        return {k: pts[v] for k, v in names.items()} | pts, [[pts[k] for k in q] for q in FACES]
    return f


# name: (model, init, free params, gaussian priors {param: (mean, sigma)})
MAN_X, MAN_Z = np.pi / 2 - YAW, -YAW     # facing +a, facing +b
MODELS = {
    "wardrobe": (m_wardrobe, dict(x=-1.4, y=0, z=-.45, yaw=MAN_X, w=.9, h=2., d=.45, mx0=.1, mx1=.35, my0=.6, my1=1.8),
                 "x z yaw w h d mx0 mx1 my0 my1", {"yaw": (MAN_X, SIG_YAW)}),
    "desk": (m_desk, dict(x=-.4, y=0, z=-1.45, yaw=MAN_Z, w=1.2, h=.775, d=.6, t=.035, pw=.42, **{"in": .03}), "x z yaw w h d pw",
             {"yaw": (MAN_Z, SIG_YAW), "pw": (.42, .08), "w": (1.2, .3)}),
    "monitor": (m_box({"tl": "top_front_left", "tr": "top_front_right", "br": "bottom_front_right", "bl": "bottom_front_left"}),
                dict(x=-.15, y=.8, z=-1.7, yaw=MAN_Z, w=.73, h=.42, d=.02), "x y z yaw w h", {"yaw": (MAN_Z, np.radians(8))}),
    "suitcase": (m_box({"top_S": "top_front_left", "top_P": "top_front_right"}),
                 dict(x=.3, y=0, z=1.05, yaw=np.pi - YAW, w=.7, h=.28, d=.48), "x z yaw w h d", {"yaw": (np.pi - YAW, np.radians(8)), "d": (.48, .05)}),
    "floor_table": (m_box({"T1": "top_front_left", "T2": "top_back_left", "T3": "top_front_right"}),
                    dict(x=.85, y=0, z=-.6, yaw=-.1, w=.4, h=.25, d=.55), "x z yaw w h d", {}),
}
OBS = {"suitcase": {}, }
RENAME = {"suitcase": {"top_S": "top_front_right", "top_P": "top_front_left"}}   # facing the room (-b): S is on its right


def solve(name, views=None, edges=None, p0=None, w_edge=0.5):
    f, init, free, prior = MODELS[name]; free = free.split(); p0 = dict(p0 or init)
    ren = RENAME.get(name, {}); obs = [(v, ren.get(k, k), np.array(uv, float)) for k, o in KP[name].items() for v, uv in o.items() if views is None or v in views]
    unpack = lambda x: p0 | dict(zip(free, x))

    def res(x):
        p = unpack(x); pts, faces = f(p)
        r = [np.clip((proj(v, pts[k])[0] - uv) / SIG_PX, -50, 50) for v, k, uv in obs] + [np.array([(p[k] - m) / s]) for k, (m, s) in prior.items()]
        for v, fi, ei, a, target, nrm in (edges or []):
            q = faces[fi]; X = q[ei] + a[:, None] * (np.subtract(q[(ei + 1) % 4], q[ei]))
            r.append(w_edge * ((proj(v, X) - target) * nrm).sum(1) / 1.5)
        return np.concatenate(r)
    s = least_squares(res, [p0[k] for k in free], loss="soft_l1", x_scale=[.05] * len(free))
    cov = np.linalg.pinv(s.jac.T @ s.jac); p = unpack(s.x); pts, _ = f(p)
    kp = {(v, k): float(np.hypot(*(proj(v, pts[k])[0] - uv))) for v, k, uv in obs}
    return p, dict(zip(free, np.sqrt(np.diag(cov)))), kp


GRAD = {}
def grad(n):
    if n not in GRAD:
        im = cv2.imread(str(ROOT / f"data/room1/images/IMG_{n}.JPG")); s = WORK / max(im.shape[:2])
        im = cv2.GaussianBlur(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.0).astype(np.float32)
        gx = np.stack([cv2.Scharr(im[..., c], cv2.CV_32F, 1, 0) for c in range(3)], -1); gy = np.stack([cv2.Scharr(im[..., c], cv2.CV_32F, 0, 1) for c in range(3)], -1)
        GRAD[n] = gx / 16, gy / 16
    return GRAD[n]


def match_edges(name, p, radius, step=8, min_grad=4.0):
    """For each model edge of a camera-facing quad, look along its image normal for the strongest gradient aligned with it."""
    faces = MODELS[name][0](p)[1]; views = sorted({v for o in KP[name].values() for v in o}); out = []; dist = []
    for v in views:
        gx, gy = grad(v); H, W = gx.shape[:2]; C = centre(v)
        for fi, q in enumerate(faces):
            q = np.array(q); n = np.cross(q[1] - q[0], q[3] - q[0])
            if n @ (C - q.mean(0)) <= 0: continue
            for ei in range(4):
                a, b = proj(v, q[ei])[0], proj(v, q[(ei + 1) % 4])[0]; L = np.hypot(*(b - a))
                if L < 25: continue
                al = np.linspace(.06, .94, max(4, int(L / step))); X = q[ei] + al[:, None] * (q[(ei + 1) % 4] - q[ei]); uv = proj(v, X)
                d = (b - a) / L; nr = np.array([-d[1], d[0]]); off = np.arange(-radius, radius + .5, .5)
                S = uv[:, None] + off[None, :, None] * nr; ok = ((S > 2) & (S < [W - 3, H - 3])).all(-1).all(-1)
                if ok.sum() < 4: continue
                S, al = S[ok], al[ok]; mx, my = S[..., 0].astype(np.float32), S[..., 1].astype(np.float32)
                g = np.abs(cv2.remap(gx, mx, my, 1) * nr[0] + cv2.remap(gy, mx, my, 1) * nr[1]).max(-1) if mx.size else None
                g = g * np.exp(-.5 * (off / (radius * .6)) ** 2); j = g.argmax(1); good = g.max(1) > min_grad
                if good.sum() < 4: continue
                # keep only samples that agree on one offset line (the edge is straight)
                o = off[j]; med = np.median(o[good]); good &= np.abs(o - med) < max(2.0, radius * .3)
                if good.sum() < max(4, .35 * len(al)): continue
                out.append((v, fi, ei, al[good], S[np.arange(len(j)), j][good], nr)); dist += list(np.abs(o[good]))
    return out, np.array(dist)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--overlay"); ap.add_argument("--pass2", action="store_true"); a = ap.parse_args(); result = {}
    for name in MODELS:
        p, sd, kp = solve(name); e = np.array(list(kp.values()))
        print(f"\n== {name}: keypoints only: resid px median {np.median(e):.1f} max {e.max():.1f} (n={len(e)})")
        print("   " + "  ".join(f"{k}={np.degrees(p[k]) if k == 'yaw' else p[k]:.3f}±{(np.degrees(s) if k == 'yaw' else s):.3f}" for k, s in sd.items()))
        q = p; ed = None
        for rad in (14, 10, 6, 4, 4):
            ed, dist = match_edges(name, q, rad); q, sq, kq = solve(name, edges=ed, p0=q)
        _, dist0 = match_edges(name, p, 10); _, dist1 = match_edges(name, q, 10); eq = np.array(list(kq.values()))
        print(f"   + edges ({len(ed)} edge pieces, {sum(len(x[3]) for x in ed)} samples): keypoint resid median {np.median(eq):.1f}; edge distance px {np.median(dist0):.1f} -> {np.median(dist1):.1f}")
        print("   " + "  ".join(f"{k}={np.degrees(q[k]) if k == 'yaw' else q[k]:.3f}±{(np.degrees(s) if k == 'yaw' else s):.3f}" for k, s in sq.items()))
        views = sorted({v for o in KP[name].values() for v in o})
        if len(views) > 2:
            loo = [];
            for v in views:
                try: pv, _, _ = solve(name, [w for w in views if w != v])
                except Exception: continue
                pts = MODELS[name][0](pv)[0]; ren = RENAME.get(name, {})
                loo += [float(np.hypot(*(proj(v, pts[ren.get(k, k)])[0] - np.array(o[v])))) for k, o in KP[name].items() if v in o]
            print(f"   leave-one-view-out keypoint error px: median {np.median(loo):.1f} p90 {np.percentile(loo, 90):.1f}")
        result[name] = {"params": {k: round(float(v), 4) for k, v in q.items()}, "params_keypoints_only": {k: round(float(v), 4) for k, v in p.items()},
                        "sigma": {k: round(float(v), 4) for k, v in sq.items()}, "kp_resid_px_median": round(float(np.median(eq)), 2), "edge_dist_px_median": round(float(np.median(dist1)), 2)}
        if a.overlay:
            Path(a.overlay).mkdir(parents=True, exist_ok=True)
            for v in views:
                f = Path(a.overlay) / f"IMG_{v}.jpg"; im = cv2.imread(str(f if f.exists() else ROOT / f"data/room1/images/IMG_{v}.JPG"))
                s = WORK / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
                for pp, col in ((p, (0, 200, 255)), (q, (0, 255, 0))):
                    for quad in MODELS[name][0](pp)[1]:
                        cv2.polylines(im, [proj(v, np.array(quad)).round().astype(np.int32)], True, col, 2, cv2.LINE_AA)
                cv2.imwrite(str(f), im)
    json.dump(result, open(Path(__file__).with_name("fit_result_pass2.json" if a.pass2 else "fit_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
