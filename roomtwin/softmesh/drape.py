"""Clothes, sheets and pillows by letting real cloth fall: every piece is cut from a flat pattern in true size, laid loosely over what is already there
and simulated by Blender (own folds, own thickness, no two pieces run through each other). Works for things no scan can give: thin, folded, overlapping.

    .venv/bin/python -m roomtwin.softmesh.drape rooms/room1/soft_tasks.json rooms/room1/parts/cloth.json [--only id,id] [--look DIR]

Reads the list "cloth" of the task file (docs/soft-objects.md). The first half runs in .venv and cuts the patterns; the second half is this same file
inside Blender. Random numbers are seeded: the same task gives the same folds."""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
FABRIC = {"thin": (.10, 20, .03), "cotton": (.2, 25, .12), "knit": (.3, 18, .2), "denim": (.4, 40, .8), "velvet": (.4, 30, .5)}      # kg per m2, stiffness against stretch, against bending (the last two in Blender's own numbers)


# ------------------------------------------------------------------------------------------------ inside Blender

def simulate(job):
    import bpy
    from mathutils import Vector, noise
    from mathutils.bvhtree import BVHTree
    J = json.load(open(job + ".json")); Z = np.load(job + ".npz"); sc = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; sc.gravity = (0, 0, -9.81); out = {}; B = lambda v: np.asarray(v, float)[:, [0, 2, 1]] * [1, -1, 1]

    def solid(name, v, f, thick=.003, sheet=False):
        me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist()); me.update(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
        o.modifiers.new("Collision", "COLLISION"); c = o.collision; c.thickness_outer = thick; c.thickness_inner = .02; c.cloth_friction = J.get("friction", 15); c.damping = .5; c.use_culling = not sheet; return o      # a sheet stops things on both sides; with culling its underside sucks the next cloth through
    parts = [(B(Z[f"cv{i}"]), Z[f"cf{i}"]) for i in range(J["colliders"])]
    for i, (v, f) in enumerate(parts): solid(f"collider {i}", v, f)

    def surface(lo, hi, slope=1.3, smooth=6):
        """What lies highest at each place of a floor area, falling off with `slope` beyond edges: where a loosely thrown cloth starts. -> function of x, y"""
        V = np.vstack([p[0] for p in parts]); n = np.cumsum([0] + [len(p[0]) for p in parts]); T = BVHTree.FromPolygons([Vector(p) for p in V], [tuple(int(k) for k in q + a) for (v, f), a in zip(parts, n) for q in f]); lo = np.asarray(lo) - .25; nx, ny = ((np.asarray(hi) + .25 - lo) // .02 + 2).astype(int); H = np.zeros((nx, ny))
        for i in range(nx):
            for j in range(ny):
                h = T.ray_cast(Vector((lo[0] + .02 * i, lo[1] + .02 * j, J.get("top", 1.2))), Vector((0, 0, -1)))[0]; H[i, j] = max(h.z, 0) if h else 0
        for _ in range(60):
            K = H.copy()
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)): K = np.maximum(K, np.roll(H, (a, b), (0, 1)) - .02 * slope)
            if np.abs(K - H).max() < 1e-5: break
            H = K
        blur = lambda K, n: K if not n else blur((K + np.roll(K, 1, 0) + np.roll(K, -1, 0) + np.roll(K, 1, 1) + np.roll(K, -1, 1)) / 5, n - 1); S = blur(H, smooth); U = np.maximum(H - S, 0)      # smooth, or the cloth starts stretched over every fold below and snaps away
        for _ in range(4): U = np.maximum.reduce([U] + [np.roll(U, k, a) for k in (1, -1) for a in (0, 1)])
        H = S + blur(U, 8)      # and lifted where that would run into something: it would be thrown out

        def at(x, y):
            i, j = np.clip((np.c_[x, y] - lo) / .02, 0, [nx - 1.001, ny - 1.001]).T; a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; return H[a, b] * (1 - u) * (1 - v) + H[a + 1, b] * u * (1 - v) + H[a, b + 1] * (1 - u) * v + H[a + 1, b + 1] * u * v
        return at

    def walk(at, p, d, L, ds=.01):
        """Go from the places p in direction d until the way over the surface (not over the plan) is L long -> places."""
        p, L = p.copy(), np.abs(L)
        for i in range(int(math.ceil(L.max() / ds))): g = (at(*(p + .01 * d).T) - at(*p.T)) / .01; p = p + d * (np.clip(L - i * ds, 0, ds) / np.sqrt(1 + g * g))[:, None]
        return p
    for k, q in enumerate(J["pieces"]):
        if k < J.get("done", 0):
            co = B(Z[f"d{k}"]); out[f"v{k}"] = Z[f"d{k}"]
            if q.get("solid", True): solid(q["name"] + " done", co, Z[f"f{k}"], .004, sheet=not q.get("pressure")); parts.append((co, Z[f"f{k}"]))
            continue
        import time; t0 = time.time(); P, F, layer, rest = Z[f"p{k}"], Z[f"f{k}"], Z[f"l{k}"], Z[f"r{k}"]; w, h = P.max(0); u, v = P[:, 0] / w, P[:, 1] / h; sd = q.get("seed", k) * 7.31; nz = lambda a, b, s: np.array([noise.noise((x * s + sd, y * s, 0)) for x, y in zip(a, b)])
        if "quad" in q:      # laid over the heap: its four pattern corners go to four places on the floor plan; what is too long for that becomes waves
            Q = B(np.array([[x, 0, z] for x, z in q["quad"]]))[:, :2]; X = (Q[0] * ((1 - u) * (1 - v))[:, None] + Q[1] * (u * (1 - v))[:, None] + Q[2] * (u * v)[:, None] + Q[3] * ((1 - u) * v)[:, None]); base = surface(X.min(0), X.max(0))(*X.T); lam = q.get("waves", .16); up = np.zeros(len(P)); D = lambda a, b: np.linalg.norm(b - a)
            for t, o, L, size, ph in ((u, v, (D(Q[0], Q[1]) + D(Q[3], Q[2])) / 2, w, .7), (v, u, (D(Q[0], Q[3]) + D(Q[1], Q[2])) / 2, h, 2.1)):
                c = min(1, L / size * (1.12 if "drop" not in q else q["drop"])); A = min(.04, lam * c / (2 * math.pi) * 2 * math.sqrt(max(0, 1 / c - 1))); up += A * (1 + np.sin(2 * math.pi * (t * size / lam) + ph + 6 * nz(P[:, 0], P[:, 1], 3.5) + 3 * o))
            X = np.c_[X, base + .012 + up + .01 * nz(P[:, 0], P[:, 1], 6) + layer * .012]
        elif "lay" in q:     # laid down without stretching: middle of the pattern's top edge at `at`, its length running `toward` a place, over edges and down the sides; squeeze = [across, along] shares left as plan length, the rest becomes waves
            y = q["lay"]; o, e = B(np.array([[y["at"][0], 0, y["at"][1]], [y["toward"][0], 0, y["toward"][1]]]))[:, :2]; e = (e - o) / np.linalg.norm(e - o); c = np.array([-e[1], e[0]]); at = surface(o - max(w, h), o + max(w, h), y.get("slope", 2.5), y.get("smooth", 16)); sq = y.get("squeeze", [1, 1]); X = np.tile(o, (len(P), 1)); s = (P[:, 0] - w / 2) * sq[0]
            X = walk(at, X, c * np.sign(s)[:, None], s); X = walk(at, X, np.tile(e, (len(P), 1)), P[:, 1] * sq[1]); lam = q.get("waves", .12); up = .004 * (1 + nz(P[:, 0], P[:, 1], 7))
            for t, r, k1, ph in ((P[:, 0], P[:, 1], sq[0], .7), (P[:, 1], P[:, 0], sq[1], 2.1)): up += np.clip(.6 + 1.2 * nz(P[:, 0], P[:, 1] + ph, 5), .05, 1.3) * min(.035, lam * k1 / math.pi * math.sqrt(max(0, 1 / k1 - 1))) * (1 + np.sin(2 * math.pi * (t / lam + 1.3 * nz(P[:, 0], P[:, 1], 3.2) + .5 * nz(P[:, 0] + ph, P[:, 1], 9) + .8 * r) + ph))
            X = np.c_[X, at(*X.T) + y.get("lift", .016) + up + layer * .012]
        elif "at" in q:      # a pillow or a flat thing at a pose: at = middle, yaw, tilt (90 = stands on its long edge)
            a, b = math.radians(q.get("yaw_deg", 0)), math.radians(q.get("tilt_deg", 0)); x, y = P[:, 0] - w / 2, h / 2 - P[:, 1]; z = np.where(layer > 0, .5, -.5) * .02 * np.minimum(1, 8 * np.minimum.reduce([u, 1 - u, v, 1 - v])); L = np.c_[x, y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)]; at = B(np.array([q["at"]]))[0]
            X = np.c_[L[:, 0] * math.cos(a) - L[:, 1] * math.sin(a), L[:, 0] * math.sin(a) + L[:, 1] * math.cos(a), L[:, 2]] + at
        if f"x{k}" in Z:     # a sheet pulled over something: what is too long starts as wandering folds across its length, otherwise the cloth would just get shorter
            X = B(Z[f"x{k}"]); free = ~Z[f"pin{k}"] & (X[:, 2] > X[:, 2].max() - .02); z = P[:, 1] / P[:, 1].max(); lo = np.interp(z, *zip(*q.get("loose", [[0, .05], [1, .05]]))); lam = q.get("waves", .075); ph = P[:, 1] / lam + 1.7 * nz(P[:, 0], P[:, 1], 2.6) + .5 * nz(P[:, 0], P[:, 1], 8); X[:, 2] += free * (2.2 * lam / math.pi * np.sqrt(lo) * (.5 + .5 * np.sin(2 * math.pi * ph)) ** 2 * np.clip(.7 + 1.3 * nz(P[:, 1], P[:, 0], 5), .05, 1.4) + .002 * (1 + nz(P[:, 0], P[:, 1], 18)))
        me = bpy.data.meshes.new(q["name"]); me.from_pydata(X.tolist(), [], F.tolist()); me.update(); o = bpy.data.objects.new(q["name"], me); sc.collection.objects.link(o); o.shape_key_add(name="Basis"); s = o.shape_key_add(name="pattern"); s.data.foreach_set("co", np.c_[rest, np.zeros(len(rest))].ravel() if rest.shape[1] == 2 else B(rest).ravel()); s.value = 0
        m = o.modifiers.new("Cloth", "CLOTH"); c = m.settings; mass, stretch, bend = FABRIC[q.get("fabric", "cotton")]; area = w * h / max(1, len(P)) * (2 if layer.any() else 1); c.quality = q.get("quality", 7); c.mass = .015 * mass * (area / 1e-4); c.tension_stiffness = c.compression_stiffness = stretch; c.shear_stiffness = stretch * .4; c.bending_stiffness = q.get("bend", bend); c.tension_damping = c.compression_damping = 5; c.shear_damping = 5; c.bending_damping = .5; c.air_damping = q.get("air", 0); c.rest_shape_key = s
        if q.get("pressure"): c.use_pressure = True; c.uniform_pressure_force = q["pressure"]
        if q.get("hold"):    # the first share of its length stays where it was laid (it lies under something, or a hook holds it), the next tenth gives way more and more
            g = o.vertex_groups.new(name="pin"); [g.add([i], float(a), "REPLACE") for i, a in enumerate(np.clip((q["hold"] + .1 - v) / .1, 0, 1)) if a > 0]; c.vertex_group_mass = "pin"; c.pin_stiffness = 1
        if f"pin{k}" in Z: g = o.vertex_groups.new(name="pin"); g.add([int(i) for i in np.flatnonzero(Z[f"pin{k}"])], 1.0, "REPLACE"); c.vertex_group_mass = "pin"; c.pin_stiffness = 1
        e = m.collision_settings; e.use_collision = True; e.distance_min = q.get("gap", .004); e.collision_quality = 3; e.use_self_collision = q.get("self", True); e.self_distance_min = q.get("self_gap", .0025); e.self_friction = 5; e.friction = q.get("friction", 15); n = q.get("frames", 70); part = q.get("calm", 12); m.point_cache.frame_start = 1; m.point_cache.frame_end = part + 1
        m.settings.effector_weights.gravity = q.get("gravity", 1)
        for _ in range(math.ceil(n / part)):      # stopped every quarter second and let go again from where it is: it settles instead of bouncing off or swinging
            for fr in range(1, part + 2): sc.frame_set(fr)
            ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); r = ev.to_mesh(); co = np.empty(3 * len(r.vertices)); r.vertices.foreach_get("co", co); ev.to_mesh_clear(); o.data.shape_keys.key_blocks["Basis"].data.foreach_set("co", co); o.data.vertices.foreach_set("co", co); o.data.update(); o.update_tag()
        co = co.reshape(-1, 3).copy(); bpy.data.objects.remove(o); sc.frame_set(1)
        e = np.linalg.norm(co[F[:, 0]] - co[F[:, 1]], axis=1) / np.maximum(np.linalg.norm(rest[F[:, 0]] - rest[F[:, 1]], axis=1), 1e-9); print(f"DRAPE {q['name']}: {len(P)} points, {time.time() - t0:.0f} s, stretch median {np.median(e):.2f} 98 % {np.percentile(e, 98):.2f}, height {co[:, 2].min():.3f} to {co[:, 2].max():.3f}" + (f"  THROWN UP {co[:, 2].max() - X[:, 2].max():.2f} m: start it higher or drop it later" if co[:, 2].max() > X[:, 2].max() + .06 and not q.get("pressure") else ""), flush=True)
        out[f"v{k}"] = co[:, [0, 2, 1]] * [1, 1, -1]
        if q.get("solid", True): solid(q["name"] + " done", co, F, .004, sheet=not q.get("pressure")); parts.append((co, F))
    np.savez(job + "_out.npz", **out)


# ------------------------------------------------------------------------------------------------ in .venv

def placed(o, base, shrink=0.0, without=()):
    """A mesh object of a room fragment -> vertices in room coordinates, triangles. shrink = metres taken off all round, without = names of groups to leave out."""
    from . import cloth, kit
    v, f, g, _, groups = kit.load(os.path.normpath(base / o["mesh"])); f = f[~np.isin(g, [i for i, q in enumerate(groups) if q["name"] in without])] if without else f; v = v - cloth.normals(v, f) * shrink; a = math.radians(o.get("yaw_deg", 0)); x, y, z = v.T; return np.c_[math.cos(a) * x + math.sin(a) * z, y, -math.sin(a) * x + math.cos(a) * z] + o["pos"], f


def block(w, h, d, r=.05, at=(0, 0, 0), yaw=0, n=5):
    """Rounded slab (a mattress) as vertices, triangles; at = middle of the underside."""
    from . import kit
    q = np.linspace(0, math.pi / 2, n); prof = [(r - r * math.sin(a), r - r * math.cos(a)) for a in q] + [(r - r * math.cos(a), h - r + r * math.sin(a)) for a in q]; R = []
    for i, y in prof: p = kit.rounded([(-w / 2 + i, -d / 2 + i), (-w / 2 + i, d / 2 - i), (w / 2 - i, d / 2 - i), (w / 2 - i, -d / 2 + i)], .09 - .5 * i, 8); R.append(np.c_[p[:, 0], np.full(len(p), y), p[:, 1]])
    v, f = kit.loft(np.array(R)); a = math.radians(yaw); return np.c_[math.cos(a) * v[:, 0] + math.sin(a) * v[:, 2], v[:, 1], -math.sin(a) * v[:, 0] + math.cos(a) * v[:, 2]] + at, f


def sheet(q, step):
    """A sheet pulled over a block and tucked in: start position over the edges, a pattern that is `loose` longer than that (more at the head end), rim held under the block."""
    b = q["over"]; w, h, d = b["size"]; r = b.get("r", .05); e = h - r + math.pi / 2 * r + .03; W, D = w - 2 * r + 2 * (r * math.pi / 2 + e - r), d - 2 * r + 2 * (r * math.pi / 2 + e - r); nx, nz = round(W / step), round(D / step); s, t = np.meshgrid((np.arange(nx + 1) / nx - .5) * W, (np.arange(nz + 1) / nz - .5) * D, indexing="ij"); s, t = s.ravel(), t.ravel(); g = .004
    cx, cz = np.clip(s, -w / 2 + r, w / 2 - r), np.clip(t, -d / 2 + r, d / 2 - r); ox, oz = s - cx, t - cz; L = np.minimum(np.hypot(ox, oz), W); ux, uz = ox / np.maximum(L, 1e-9), oz / np.maximum(L, 1e-9); R = r + g; a = np.minimum(L / R, math.pi / 2); out = R * np.sin(a); down = R * (1 - np.cos(a)) + np.maximum(0, L - R * math.pi / 2); y = np.maximum(h + g - down, .004); deep = np.maximum(0, down - (h + g - .004)); out = out - deep
    x, z = cx + ux * out, cz + uz * out; y0 = math.radians(b.get("yaw_deg", 0)); at = b["at"]; X = np.c_[math.cos(y0) * x + math.sin(y0) * z + at[0], y + at[1], -math.sin(y0) * x + math.cos(y0) * z + at[2]]
    i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij"); k = (i * (nz + 1) + j).ravel(); m = nz + 1; F = np.r_[np.c_[k, k + 1, k + m + 1], np.c_[k, k + m + 1, k + m]]; flip = ((i + j) % 2).ravel().astype(bool); F = np.where(np.r_[flip, flip][:, None], np.r_[np.c_[k, k + 1, k + m], np.c_[k + 1, k + m + 1, k + m]], F)
    z01 = (t + D / 2) / D; loose = np.interp(z01, *zip(*q.get("loose", [[0, .05], [1, .05]]))); rest = np.c_[s * (1 + loose), np.cumsum(np.r_[0, np.diff(np.unique(t))] * (1 + np.interp((np.unique(t) + D / 2) / D, *zip(*q.get("loose", [[0, .05], [1, .05]])))))[np.unique(t, return_inverse=True)[1]]]
    return np.c_[s + W / 2, t + D / 2], F, rest, X, deep > 0


def make(t, base, fragments, tmp):
    """One task -> (id, vertices relative to pos, triangles, group, uv, groups, pos)."""
    from . import cloth, kit
    A, J = {}, {"pieces": [], "friction": t.get("friction", 15), "top": t.get("top", 1.2)}; C = [placed(fragments[i], base) for i in t.get("colliders", [])] + ([placed(fragments[t["core"]["id"]], base, t["core"].get("shrink", .01), t["core"].get("free", ()))] if "core" in t else []) + [block(*b["size"], b.get("r", .05), b["at"], b.get("yaw_deg", 0)) for b in t.get("blocks", [])]; C.append((np.array([[-9, 0, -9], [9, 0, -9], [9, 0, 9], [-9, 0, 9.]]), np.array([[0, 2, 1], [0, 3, 2]])))
    for (x0, z0), (x1, z1) in t.get("walls", []): C.append((np.array([[x0, -.1, z0], [x1, -.1, z1], [x1, 3, z1], [x0, 3, z0]], float), np.array([[0, 1, 2], [0, 2, 3]])))
    for i, (v, f) in enumerate(C): A[f"cv{i}"], A[f"cf{i}"] = v, f
    J["colliders"] = len(C); step = t.get("step", .011)
    for k, q in enumerate(t["pieces"]):
        if "over" in q: P, F, rest, X, pin = sheet(q, q.get("step", step)); A |= {f"x{k}": X, f"pin{k}": pin}; layer = np.zeros(len(P))
        else:
            w, h = q["size"]; poly, op = (q["outline"], set(range(len(q["outline"])))) if "outline" in q else cloth.PATTERNS[q.get("pattern", "rect")](w, h, **q.get("cut", {})); P, F, side = cloth.triangles(poly, q.get("step", step), op); layer = np.zeros(len(P)); P = P - P.min(0)
            if q.get("layers", 1) == 2 or q.get("pattern") == "pillow": P, F, layer, _ = cloth.two_layers(P, F, side, op)
            rest = P
        A |= {f"p{k}": P, f"f{k}": F, f"l{k}": layer, f"r{k}": rest}; J["pieces"].append(q)
    job = str(tmp / t["id"]); J["done"] = 0
    if os.path.exists(job + "_out.npz"):      # pieces before the first change fall as they did last time: take those over
        form = lambda q: {k: v for k, v in q.items() if k not in ("mat", "hem_mat", "piping", "thick", "hem", "smooth", "hidden")}      # looks do not change how it falls
        old, was, got = json.load(open(job + ".json")), np.load(job + ".npz"), np.load(job + "_out.npz"); same = lambda k: k in was and was[k].shape == np.shape(A[k]) and np.array_equal(was[k], A[k])
        if {k: v for k, v in old.items() if k not in ("pieces", "done")} == {k: v for k, v in J.items() if k not in ("pieces", "done")} and all(same(f"c{x}{i}") for i in range(len(C)) for x in "vf"):
            for k, q in enumerate(J["pieces"]):
                if k >= len(old["pieces"]) or form(old["pieces"][k]) != form(json.loads(json.dumps(q))) or f"v{k}" not in got or not same(f"p{k}"): break
                A[f"d{k}"] = got[f"v{k}"]; J["done"] = k + 1
        os.remove(job + "_out.npz")
    np.savez(job + ".npz", **A); json.dump(J, open(job + ".json", "w")); r = subprocess.Popen([BLENDER, "-b", "-t", "3", "--factory-startup", "--python-exit-code", "3", "--python", os.path.abspath(__file__), "--", job], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); log = []
    for l in r.stdout: log.append(l); l.startswith("DRAPE") and print(l.rstrip(), flush=True)
    if r.wait(): raise SystemExit("".join(log[-30:]))
    Z = np.load(job + "_out.npz"); M = kit.Mesh()
    for k, q in enumerate(t["pieces"]):
        if q.get("hidden"): continue
        V, F, P = Z[f"v{k}"], A[f"f{k}"], A[f"p{k}"]; V = smooth(V, F, q.get("smooth", 4)); th = q.get("thick", .002); W, G, U, H = cloth.finish(V, F, P, th, q.get("hem", 0)) if q.get("pattern") != "pillow" and "over" not in q else (V, F, P[F], np.zeros(len(F), int))
        for g, mat in ((0, q["mat"]), (1, q.get("hem_mat") or q["mat"])):
            if (H == g).any(): M.add(W, G[H == g], q["name"] + (" hem" if g else ""), mat, U[H == g])
        if q.get("piping"):
            for L in cloth.rims(F):
                if len(L) > 8: v, f, u = cloth.tube(V[L], q["piping"].get("r", .0016)); M.add(v, f, q["name"] + " edge", q["piping"]["mat"], u)
    if t.get("core", {}).get("keep"):      # the measured heap stays inside: where the new cloths leave a gap, cloth shows and not a hole
        o = fragments[t["core"]["id"]]; v, f, g, uv, groups = kit.load(os.path.normpath(base / o["mesh"])); v = placed(o, base, t["core"].get("shrink", .01))[0]; look = {p["name"]: p["mat"] for p in o["parts"]}
        for i, q in enumerate(groups):
            if (g == i).any() and q["name"] not in t["core"].get("drop", []): M.add(smooth(v, f[g == i], 10), f[g == i], "core " + q["name"], look.get(q["name"], q["mat"]), uv[g == i])
    for e in t.get("extra", []): v, f = globals()[e["make"]](**e.get("with", {})); M.add(v, f, e["name"], e["mat"])
    V, F, g, uv, groups = M.arrays(); lo, hi = V.min(0), V.max(0); pos = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]); u, inv = np.unique(F, return_inverse=True); return V[u] - pos, inv.reshape(-1, 3), g, uv, groups, pos, hi - lo


def smooth(V, F, n):
    """A few rounds of light smoothing that keep the size: takes out the jitter of single triangles. Points on an open edge follow only their neighbours along that edge, so hems run in clean lines."""
    from . import cloth
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]; L = cloth.rims(F); rim = np.zeros(len(V), bool); rim[[i for q in L for i in q]] = True; q = np.array([(a, b) for l in L for a, b in zip(l, l[1:] + l[:1])]).reshape(-1, 2).astype(int); e = np.r_[e[~rim[e[:, 0]]], q, q[:, ::-1]]; k = np.maximum(np.bincount(e[:, 0], minlength=len(V)), 1)[:, None]
    step = lambda V, f: V + f * (np.stack([np.bincount(e[:, 0], V[e[:, 1], i], len(V)) for i in range(3)], 1) / k - V)
    for f in (.45, -.40) * n: V = step(V, f)
    for i in range(n): V = np.where(rim[:, None], step(V, .5), V)      # saw teeth along the edge
    return step(V, .3)


def wire(points, r=.0026, seg=8):
    """Round wire through points (a coat hanger) -> vertices, triangles."""
    from . import cloth, kit
    return cloth.tube(kit.spline(points, max(24, 8 * len(points))), r, seg, closed=False)[:2]


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="roomtwin.softmesh.drape"); ap.add_argument("tasks"); ap.add_argument("fragment"); ap.add_argument("--only"); ap.add_argument("--look"); ap.add_argument("--step", type=float, help="point distance for a quick try, e.g. .02"); a = ap.parse_args(); from . import kit, raster
    T = json.load(open(a.tasks)); here = Path(a.tasks).resolve().parent; meshes = ROOT / T["meshes"]; tmp = meshes / "drape"; tmp.mkdir(parents=True, exist_ok=True); frags = {o["id"]: o for p in sorted((here / "parts").glob("*.json")) if p.resolve() != Path(a.fragment).resolve() for o in json.load(open(p)).get("objects", []) if o.get("source") != "generated"}; old = json.load(open(a.fragment))["objects"] if os.path.exists(a.fragment) else []; out = {o["id"]: o for o in old}; frags |= {i: o for i, o in out.items() if any(t["id"] == i for t in T["cloth"]) and i not in {t["core"]["id"] for t in T["cloth"] if "core" in t}}
    for t in T["cloth"]:
        if a.only and t["id"] not in a.only.split(","): continue
        V, F, g, uv, groups, pos, size = make({**t, "step": a.step} if a.step else t, here, frags, tmp); f = meshes / f"{t.get('file', t['id'] + '_cloth')}.npz"; kit.save(f, V, F, g, groups, uv)
        n = 3; ys = np.linspace(0, size[1], n + 1); boxes = [[*np.round([(p[:, 0].min() + p[:, 0].max()) / 2, y0, (p[:, 2].min() + p[:, 2].max()) / 2, np.ptp(p[:, 0]), y1 - y0, np.ptp(p[:, 2])], 3).tolist()] for y0, y1 in zip(ys, ys[1:]) for p in [V[(V[:, 1] >= y0 - .01) & (V[:, 1] <= y1 + .01)]] if len(p) > 3]
        out[t["id"]] = {"id": t["id"], "kind": "mesh", "pos": np.round(pos, 4).tolist(), "yaw_deg": 0.0, "size": np.round(size, 4).tolist(), "mesh": os.path.relpath(f, here), "parts": [{"group": i, "name": q["name"], "mat": q["mat"]} for i, q in enumerate(groups)], "boxes": boxes, "source": "generated", **{k: t[k] for k in ("name", "on", "tidy", "tags", "movable") if k in t}}; frags[t["id"]] = out[t["id"]]; print(f"{t['id']}: {len(F)} triangles, {f.stat().st_size / 1e6:.1f} MB")
        if a.look: import cv2; os.makedirs(a.look, exist_ok=True); col = np.where(True, kit.face_colors(g, groups), 0); im = raster.four_sides(V, F, col, size=760, turns=t.get("turns", (60, 140)), up=35); cv2.imwrite(os.path.join(a.look, t["id"] + "_cloth.jpg"), im[..., ::-1])
    json.dump({"note": "Written by roomtwin.softmesh.drape from the list \"cloth\" of soft_tasks.json; do not edit.", "objects": list(out.values())}, open(a.fragment, "w")); text = kit.dumps(json.load(open(a.fragment))); open(a.fragment, "w").write(text + "\n")


if __name__ == "__main__":
    if "bpy" in sys.modules or os.path.basename(sys.executable).lower().startswith("blender"): simulate(sys.argv[sys.argv.index("--") + 1])
    else: main()
