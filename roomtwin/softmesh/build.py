"""The recipes behind `python -m roomtwin.softmesh`: one function per "method" of a task. See docs/soft-objects.md."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, cv2
from ..views import load_views
from . import chair, clean, decimate, hull, kit, place, regions
from .raster import render, vertex_normals


GENERATOR = Path(__file__).resolve().parents[2] / "envs/objgen/bin/python"      # MIDI-3D and SAM, see methods/midi/setup.sh


def grabcut(rgb, p):
    """Mask from a box and points without a network: OpenCV's GrabCut."""
    m = np.full(rgb.shape[:2], cv2.GC_BGD, np.uint8); x0, y0, x1, y1 = [int(v) for v in p["box"]]; m[max(0, y0):y1, max(0, x0):x1] = cv2.GC_PR_FGD; r = max(4, (x1 - x0) // 40)
    for q, v in [(q, cv2.GC_FGD) for q in p.get("pos", [])] + [(q, cv2.GC_BGD) for q in p.get("neg", [])]: cv2.circle(m, tuple(int(c) for c in q), r, v, -1)
    cv2.grabCut(rgb[..., ::-1].copy(), m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK); k = ((m == 1) | (m == 3)).astype(np.uint8); return cv2.morphologyEx(k, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def by_hand(rgb, prompts):
    """Union of prompts without SAM: polygons as drawn, boxes with points through GrabCut."""
    out = np.zeros(rgb.shape[:2], np.uint8)
    for p in prompts: out |= cv2.fillPoly(np.zeros_like(out), [np.array(p["poly"], np.int32)], 1) if "poly" in p else grabcut(rgb, p)
    return out


def boxes_of(V, layers=3, keep=2.):
    """A few boxes that fill the shape, for collision and for the composition search: the mesh cut into horizontal layers."""
    h = V[:, 1].max(); e = np.linspace(0, h, layers + 1); out = []
    for a, b in zip(e, e[1:]):
        q = V[(V[:, 1] >= a - .02) & (V[:, 1] <= b + .02)]
        if len(q) < 10: continue
        (x0, z0), (x1, z1) = np.percentile(q[:, [0, 2]], [keep, 100 - keep], axis=0); out.append([round(float(v), 3) for v in ((x0 + x1) / 2, a, (z0 + z1) / 2, x1 - x0, b - a, z1 - z0)])
    return out


def soft_edge(m, px=4):
    """Rounder mask edge: a blur of `px` pixels, cut at one half."""
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), px) > .5


class Room:
    def __init__(self, tasks, root, mask_dir, meshes):
        self.T, self.root, self.md, self.meshes = tasks, Path(root), Path(mask_dir), Path(meshes); self.views = load_views(Path(tasks["photos"]).parent.name)
        self.walls = place.walls_of(self.root / tasks["shell"]) if tasks.get("shell") else []; self.tasks = {t["id"]: t for t in tasks["objects"]}; self.report = {}

    def mask(self, name, region, view, holes=True):
        m = (cv2.imread(str(self.md / f"{name}.{region}.{view}.png"), 0) > 127).astype(np.uint8)      # small holes and specks are mistakes of the mask, not of the object
        for v in (0, 1) if holes else ():
            n, L, S, _ = cv2.connectedComponentsWithStats((m == v).astype(np.uint8)); small = np.nonzero(S[:, 4] < 120)[0]; m[np.isin(L, small[small > 0])] = 1 - v
        return m > 0

    def outline(self, t):
        """{view: whole-object mask}: the task's own mask united with all its regions."""
        out = {v: self.mask(t["id"], "all", v) for v in t["views"]}
        for r, q in t.get("regions", {}).items():
            for v in q["views"]: out[v] = out[v] | self.mask(t["id"], r, v) if v in out else self.mask(t["id"], r, v)
        return {v: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0 for v, m in out.items()}

    def make(self, t):
        res = getattr(self, "do_" + t["method"])(t); return res if isinstance(res, list) else [res]

    # ---------------------------------------------------------------------------------------- output

    def write(self, t, name, W, F, g, groups, yaw=0., uv=None, target=None, whole=None, **extra):
        """Room coordinates -> file in the object's own frame + its room.json entry + how well it agrees with the photos."""
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); L = np.c_[c * W[:, 0] - s * W[:, 2], W[:, 1], s * W[:, 0] + c * W[:, 2]]; lo, hi = L.min(0), L.max(0); m = (lo + hi) / 2; L = L - [m[0], lo[1], m[2]]; pos = [c * m[0] + s * m[2], lo[1], -s * m[0] + c * m[2]]
        file = t.get("files", {}).get(name, name); kit.save(self.meshes / f"{file}.npz", L, F, g, groups, uv); o = {"id": name, "kind": "mesh", "pos": [round(float(v), 4) for v in pos], "yaw_deg": round(float(yaw), 2), "size": [round(float(v), 4) for v in hi - lo], "mesh": f"{file}.npz",
             "parts": [{"group": i, "name": q["name"], "mat": q["mat"]} for i, q in enumerate(groups)], "mat": groups[0]["mat"], "boxes": extra.pop("boxes", None) or boxes_of(L), "source": extra.pop("source", "fit")}
        for k in ("name", "on", "tidy", "tags", "movable"):
            if t.get(k) not in (None, []): o[k] = t[k]
        o.update(extra)
        if target:
            c = target.compare(*(whole or (W, F))); o["evidence"] = {v: {"outline_overlap": round(a, 3), "depth_diff_m": round(b, 3), "depth_bias_m": round(e, 3)} for v, (a, b, e) in c.items()}
        print(f"{name}: {len(F)} faces, size {o['size']}, " + "; ".join(f"{v[-4:]} overlap {q['outline_overlap']:.2f} depth {q['depth_diff_m'] * 100:.1f} cm" for v, q in o.get("evidence", {}).items()), flush=True)
        return o

    # ---------------------------------------------------------------------------------------- recipes

    def do_chair(self, t):
        """Parametric armchair (chair.py) with fitted sizes; body and pads are two files so that the pads can be taken off."""
        body, pads = chair.build(**t["params"], **({"plastic": t["mats"]["plastic"], "fabric": t["mats"]["cushion"]} if "mats" in t else {})); a, b = body.arrays(), pads.arrays(); x, z, yaw = t["poses"][t["session"]]
        T = place.Target(self.views, {v: self.mask(t["id"], "all", v) for v in t["views"]}, 512, {v: cv2.fillPoly(np.zeros((1536, 1152), np.uint8), [np.array(p, np.int32)], 1) > 0 for v, p in t.get("skip", {}).items()})
        w = lambda V, p: place.move(V, [p[0], p[1], np.radians(p[2]), 1, 1, 1]); A, B = w(a[0], (x, z, yaw)), w(b[0], (x, z, yaw)); whole = (np.r_[A, B], np.r_[a[1], b[1] + len(A)]); s = t["params"].get("seat_h", chair.P0["seat_h"])
        out = [self.write(t, t["id"], A, a[1], a[2], a[4], yaw, a[3], T, whole, seat_h=round(float(b[0][:, 1].max()) - .03, 3), boxes=chair_boxes(a[0], b[0], s), source="fit"), self.write({**t, "on": t["id"], "name": "Seat pads"}, "seat_pads", B, b[1], b[2], b[4], yaw, b[3], boxes=[])]
        for name, P in t["poses"].items():      # the same shift for both parts, in every session
            if name == t["session"]: continue
            for o, V in zip(out, (a[0], b[0])):
                q = w(V, P); c, s = np.cos(np.radians(P[2])), np.sin(np.radians(P[2])); L = np.c_[c * q[:, 0] - s * q[:, 2], s * q[:, 0] + c * q[:, 2]]; m = (L.min(0) + L.max(0)) / 2
                o.setdefault("sessions", {})[name] = {"pos": [round(float(c * m[0] + s * m[1]), 4), o["pos"][1], round(float(-s * m[0] + c * m[1]), 4)], "yaw_deg": P[2]}
        return out

    def points(self, t, M):
        """Measured points under the masks, a centre and a radius (from the task, else from the points)."""
        P, N, w, i = hull.seen(self.views, M); lo, hi = np.percentile(P, [2, 98], axis=0); g = t.get("ground", 0.); c = np.array(t["centre"] if t.get("centre") else [(lo[0] + hi[0]) / 2, g + .3 * (hi[1] - g), (lo[2] + hi[2]) / 2]); r = t.get("radius") or float(np.sort(hi - lo)[1:].mean()) * .55
        return P, N, w, i, c, r

    def do_bag(self, t):
        """Smooth closed lump through the measured points, then seams and gathers: bean bags, sacks, poufs."""
        M = {v: self.mask(t["id"], "all", v) for v in t["views"]}; P, N, w, i, c, r = self.points(t, M); below = None; full = dict(M)
        if "under" in t:      # something lies on it: stay below that, and follow it loosely where nothing else is known
            u = self.tasks[t["under"]]; full = self.outline(u); mine = cv2.dilate(M[next(iter(u["views"]))].astype(np.uint8), np.ones((5, 5))) > 0; cover = {v: m & ~mine for v, m in full.items() if v == next(iter(u["views"]))}
            Q, _, wq, _ = hull.seen(self.views, cover); k = np.random.default_rng(0).permutation(len(Q))[:len(P) // 2]; d = Q[k] - c; below = Q; P = np.r_[P, c + d * (1 - .035 / np.linalg.norm(d, axis=1, keepdims=True))]; w = np.r_[w, .02 * wq[k]]
        clear = {v: m for v, m in full.items() if v in t.get("clear", full)}      # photos where nothing hides the object: there its outline is the limit
        near = hull.around(self.views, {v: m for v, m in full.items()}, c, 2.5 * r); below = near if below is None else np.r_[below, near]
        X, F = hull.star(P, w, c, n=5, detail=1., tol=.03, empty=hull.outside_masks(self.views, clear), radius=r, below=below, gap=t.get("gap", .02), smooth=t.get("smooth", 40))
        if t.get("fit_outline", True):
            O = hull.outline_points(self.views, clear, X, c); X, F = hull.star(np.r_[P, O], np.r_[w, np.full(len(O), .3 * w.sum() / max(len(O), 1))], c, n=5, detail=1., tol=.03, empty=hull.outside_masks(self.views, clear), radius=r, below=below, gap=t.get("gap", .02), smooth=t.get("smooth", 40))
        X, F = hull.upsample(X, F, c, 2)
        if "sew" in t: X = hull.sewn(X, F, c, **t["sew"])
        X, F = decimate.reduce(hull.settle(X, self.walls, t.get("ground", 0.)), F, t.get("faces", 20000))
        if "sew" in t: X, F, _, b = regions.cut(X, F, hull.panels(X, c, **{k: v for k, v in t["sew"].items() if k in ("pole", "seams", "through", "ring")})[0]); X = regions.crease(regions.relax(X, F, b), F, b, t.get("seam", .0035), .004)
        T = place.Target(self.views, M, 400, {v: full[v] & ~m for v, m in M.items() if v in full} if "under" in t else {})
        X[:, 1] = np.maximum(X[:, 1], t.get("ground", 0.)); o = self.write(t, t["id"], X, F, np.zeros(len(F), int), [{"name": "cover", "mat": t["mat"]}], target=T); self.sessions(t, o, X); return o

    def sessions(self, t, o, W):
        """Where the object stood in other photo sessions: its shape is slid over the floor until it meets the points measured there."""
        from scipy.spatial import cKDTree
        for name, q in t.get("moved_views", {}).items():
            Q = hull.seen(self.views, {v: self.mask(t["id"], name, v) for v in q})[0]; lo, hi = np.percentile(Q, [2, 98], axis=0); d = np.zeros(3); d[[0, 2]] = (lo + hi)[[0, 2]] / 2 - (W.min(0) + W.max(0))[[0, 2]] / 2; T = cKDTree(W)
            for _ in range(40): e = Q - d; r = e - W[T.query(e)[1]]; k = np.linalg.norm(r, axis=1); s = (r / (1 + (k / .02) ** 2)[:, None]).sum(0) / (1 / (1 + (k / .02) ** 2)).sum(); s[1] = 0; d += s
            print(f"{t['id']}: in session {name} moved by {d[0]:+.2f}, {d[2]:+.2f} m, median distance to the points there {np.median(k) * 100:.1f} cm"); o.setdefault("sessions", {})[name] = {"pos": [round(o["pos"][0] + d[0], 4), o["pos"][1], round(o["pos"][2] + d[2], 4)], "yaw_deg": o["yaw_deg"]}

    def do_pile(self, t):
        """The measured surface with all its folds, cut into regions of one material each: clothes, blankets."""
        M = self.outline(t); P, N, w, i, c, r = self.points(t, M); G = t.get("ground", 0.); low = c[1] < G; clear = {v: M[v] for v in t.get("clear", M)}; near = hull.around(self.views, M, c, 2.5 * r); out = hull.outside_masks(self.views, clear); shapes = []; Q, q = P, w
        for _ in range(3):      # one star shape reaches what can be seen from its centre; what it missed gets another
            X, F = hull.star(Q, q, c, n=5, detail=1., tol=.03, empty=out, radius=hull.flat(c, G) if low else r, smooth=t.get("smooth", 1.), below=near, gap=.004); shapes.append((X, c)); k = np.min([hull.star_distance(Q, *s) for s in shapes], 0) > .05
            if k.mean() * len(Q) < .02 * len(P): break
            Q, q = Q[k], q[k]; m = np.median(Q, axis=0); c = np.array([m[0], c[1] if low else (m[1] + G) / 2, m[2]]); r *= .5
        k = hull.lead(self.views, M, P, i) & hull.trusted(self.views, M, i, N); Y, E = hull.refine(*hull.thin(P[k], N[k], w[k]), shapes, h=t.get("grid", .007), planes=[(np.array([0, 1., 0]), -G - (.018 if low else 0))] + self.walls, free=hull.free_space(self.views, clear)); Y = hull.fair(Y, E)
        if low: Y[:, 1] -= .022 * np.exp(-((Y[:, 1] - Y[:, 1].min()) / .02) ** 2)      # cut a little above the ground, then let the hem down: no paper-thin skirt around the heap
        Y, E = decimate.reduce(Y, E, t.get("faces", 30000)); base = t.get("base")
        R = t["regions"]; order = ([base] if base else []) + [r for r in R if r != base]; S, known = regions.label_vertices(Y, E, self.views, {r: {v: soft_edge(self.mask(t["id"], r, v)) for v in R[r]["views"]} for r in order}, order); Y, E, L, b = regions.cut(Y, E, S)
        Y = regions.crease(regions.relax(Y, E, b), E, b, t.get("crease", .005)); whole = (Y, E)
        if base:
            Y, E, _ = regions.submesh(Y, E, L != 0); L = L[L != 0]; Y, E, L = regions.drop_small(Y, E, L); Y, E, L = regions.trim(Y, E, L); Y, E, src = regions.lift_off(Y, E); L = L[src]
        used = np.unique(L); groups = [{"name": order[j], "mat": R[order[j]]["mat"]} for j in used]; g = np.searchsorted(used, L); uv = regions.cloth_uv(Y, E, g)
        for d in t.get("decals", []): Y, E, g, groups, uv = regions.scatter(Y, E, g, groups, uv, **d)
        o = self.write(t, t["id"], Y, E, g, groups, uv=uv, target=place.Target(self.views, M, 400), whole=whole); self.sessions(t, o, Y); return o

    def do_generate(self, t):
        """One generated (or CC0: "model") mesh, cleaned, placed by outline + depth + walls, then pulled onto the measured surface."""
        M = {v: self.mask(t["id"], "all", v) for v in t["views"]}; src = Path(t["model"]) if "model" in t else self.meshes / "generated" / f"{t['id']}.ply"; v = t.get("generate_from") or next(iter(M)); py = GENERATOR
        if not src.exists():
            if not py.exists(): print(f"{t['id']}: no generator installed, using the measured shape instead"); return self.do_bag({"mat": {"kind": "fabric", "color": "#77787c"}, **t})
            src.parent.mkdir(exist_ok=True); subprocess.run([sys.executable, str(self.root / "roomtwin/gpulock.py"), "--", str(py), str(self.root / "methods/midi/run.py"), str(self.views[v].path), str(self.md / f"{t['id']}.all.{v}.png"), str(src)], check=True)
        V, F = clean.load(src, t.get("faces", 20000), t.get("smooth_rounds", 6)); P, N, w, i, c, r = self.points(t, M); T = place.Target(self.views, M); p, cost = place.fit(*clean.coarse(V, F), T, (c[0], c[2]), 2 * r, self.walls, t.get("ground", 0.), depth_w=1.5)
        W = place.move(V, p, t.get("ground", 0.)); W = hull.settle(clean.snap(W, F, self.views, M), self.walls, t.get("ground", 0.)); return self.write(t, t["id"], W, F, np.zeros(len(F), int), [{"name": "all", "mat": t["mat"]}], target=T, source="generated" if "model" not in t else "library")

    # ---------------------------------------------------------------------------------------- pictures

    def look(self, objects, out, only=None):
        """Four sides of every mesh and the mesh in its photos. Shows the real room: keep these pictures private."""
        from PIL import Image
        from .look import over_photo
        from .raster import four_sides
        out.mkdir(parents=True, exist_ok=True)
        for o in objects:
            if only and o["id"] not in only and o["id"].split("_")[0] not in only: continue
            V, F, g, uv, groups = kit.load(self.meshes / Path(o["mesh"]).name); C = np.clip(kit.face_colors(g, groups) * 1.6, 0, 1); Image.fromarray(np.vstack([four_sides(V, F, C, 560, 20), four_sides(V, F, C, 560, 55, (65, 155, 245, 335))])).save(out / f"{o['id']}.png")
            W = place.move(V, [o["pos"][0], o["pos"][2], np.radians(o["yaw_deg"]), 1, 1, 1], o["pos"][1])
            for v in o.get("evidence", {}): Image.fromarray(over_photo(self.views[v], W, F, C, None, 700)).save(out / f"{o['id']}_{v[-4:]}.jpg", quality=88)


def chair_boxes(body, pads, seat_h):
    """Seat with pads, back, two arms, four legs: enough to keep a camera or a knee out of the chair."""
    lo, hi = body.min(0), body.max(0); c = (lo + hi) / 2; w = hi - lo; top = pads[:, 1].max(); b = body[body[:, 1] > .72]; q = lambda x, y, z, a, h, d: [round(float(v), 3) for v in (x - c[0], y, z - c[2], a, h, d)]; arm = body[(body[:, 1] > .55) & (body[:, 2] > -.1)]; ax, az = np.abs(arm[:, 0]).max(), arm[:, 2].max()
    return [q(0, seat_h - .05, (pads[:, 2].min() + pads[:, 2].max()) / 2, np.ptp(pads[pads[:, 1] > seat_h + .05][:, 0]), top - seat_h + .05, np.ptp(pads[:, 2])), q(0, seat_h, (b[:, 2].min() - .12) / 2, np.ptp(b[:, 0]), hi[1] - seat_h, .12)] + \
           [q(s * (ax - .03), .58, (az - .12) / 2, .06, .07, az + .12) for s in (-1, 1)] + [q(sx * (w[0] / 2 - .06), 0, z, .07, .58 if z > 0 else seat_h, .07) for sx in (-1, 1) for z in (az, -.15)]
