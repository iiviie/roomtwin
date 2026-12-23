"""Run by Blender (viewer/prepare.py starts it): turns a room into plain arrays, small textures and baked light.

    Blender -b --factory-startup --python viewer/bake.py -- job.json

job: {"do": "geometry" | "light", "room": J, "root": folder of room.json, "cache": folder, "layers": {key: what}, "persons": {key: ..}, "atlas": 2048, "minutes": 6}
geometry -> geo.npz, geo.json, tex/*.png          light -> <light_dir>/<key>.npz for every layer that is not there yet, until the minutes are over.

Light lands on two kinds of surface. Large plain ones (walls, desk) get a place in one big picture, the atlas. Finely modelled or small ones (clothes, bottles) have
corners every few millimetres, so one value per corner is enough: no seams, no wasted picture. Both are the same quantity: brightness of a white matt surface.
Room coordinates everywhere (metres, y up); Blender's are (x, -z, y).
"""
import hashlib, inspect, json, math, os, sys, time
import bmesh, bpy
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import states
from roomtwin.blend import export_web, materials, phone, rendering, scene as S, subject, units

Q = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # Blender -> room


# ------------------------------------------------------------------------------------------------ geometry

def evaluated(o):
    """Final mesh of an object as triangle corners: (T, 3) vertex numbers, positions, corner normals, uvs, material slot. World space, Blender axes."""
    dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(preserve_all_data_layers=True, depsgraph=dg); me.calc_loop_triangles(); n = len(me.loop_triangles); g = lambda c, a, k, t: (lambda b: (c.foreach_get(a, b), b.reshape(-1, k) if k > 1 else b)[1])(np.empty(len(c) * k, t))
    tri, mi = g(me.loop_triangles, "loops", 3, np.int32), g(me.loop_triangles, "material_index", 1, np.int32); co, lv = g(me.vertices, "co", 3, np.float32), g(me.loops, "vertex_index", 1, np.int32); nor = g(me.corner_normals, "vector", 3, np.float32)
    uv = {u.name: g(u.uv, "vector", 2, np.float32) for u in me.uv_layers}; M = np.array(o.matrix_world); e.to_mesh_clear(); tri = tri[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else tri      # a mirrored object is wound the wrong way round
    N = nor @ np.linalg.inv(M[:3, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return dict(tri=tri, mi=mi, v=lv, P=co @ M[:3, :3].T + M[:3, 3], N=N, uv=uv.get("UVMap"), uv2=uv.get("light"), n=n)


def strands(o, r=.00035):
    """Hairs (eyebrows, lashes) as thin three-sided rods, in the form of evaluated(). A little thicker than real ones: in the browser anything thinner than a pixel flickers."""
    c = o.data; n = len(c.curves); X = np.empty(len(c.points) * 3, np.float32); c.attributes["position"].data.foreach_get("vector", X); M = np.array(o.matrix_world); X = (X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).reshape(n, -1, 3); m = X.shape[1]
    d = X[:, -1:] - X[:, :1]; d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); a = np.cross(d, [0, 1, .3]); a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9); b = np.cross(d, a); w = np.linspace(1, .4, m)[None, :, None, None] * r
    N = np.stack([a * np.cos(t) + b * np.sin(t) for t in (0, 2.094, 4.189)], 2).repeat(m, 1); P = X[:, :, None] + N * w; i = (np.arange(n)[:, None, None] * m + np.arange(m - 1)[None, :, None]) * 3 + np.arange(3); j = i - np.arange(3) + (np.arange(3) + 1) % 3
    T = np.concatenate([np.stack([i, j, j + 3], -1).reshape(-1, 3), np.stack([i, j + 3, i + 3], -1).reshape(-1, 3)]).astype(np.int32); return dict(tri=T, mi=np.zeros(len(T), np.int32), v=np.arange(n * m * 3, dtype=np.int32), P=P.reshape(-1, 3), N=N.reshape(-1, 3), uv=None, uv2=None, n=n * m * 3)


def sides(g, room):
    """Makes sure that light is measured on the side people see. Closed parts must face outwards; open sheets (curtains, paper, a blanket) have two sides that are lit
    differently, so they get a second layer that faces the other way. Walls stay as they are: from behind one looks through them."""
    g["sheet"] = np.zeros(len(g["tri"]), bool)
    if room: return g
    P = g["P"][g["v"]]; _, first, w = np.unique(np.round(P * 5000).astype(np.int64), axis=0, return_index=True, return_inverse=True); W = w.ravel()[g["tri"]]; n = W.max() + 1; lab = np.arange(n)
    while True:      # parts that hang together: every corner takes the smallest number of its triangle until nothing changes
        m = lab[W].min(1); new = lab.copy(); [np.minimum.at(new, W[:, i], m) for i in range(3)]; new = new[new]
        if (new == lab).all(): break
        lab = new
    # neighbours must agree on which side is out: some models are sewn together from pieces that do not (a pillow whose top and bottom both look down)
    bm = bmesh.new(); vs = [bm.verts.new(q) for q in P[first]]; was = {}
    for i, t in enumerate(W.tolist()):
        if len(set(t)) == 3:
            try: was[bm.faces.new([vs[j] for j in t])] = (i, t)
            except ValueError: pass      # two faces in the same place
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces)); wrong = np.zeros(len(W), bool)
    for f, (i, t) in was.items(): L = list(f.verts); wrong[i] = L[(L.index(vs[t[0]]) + 1) % 3] is not vs[t[1]]
    bm.free()
    if wrong.any(): k = np.unique(g["tri"][wrong]); g["N"][k] *= -1; g["tri"][wrong] = g["tri"][wrong][:, ::-1]; W = w.ravel()[g["tri"]]
    part = lab[W[:, 0]]; E = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1).astype(np.int64); _, inv, cnt = np.unique(E[:, 0] * n + E[:, 1], return_inverse=True, return_counts=True); edge = (cnt[inv.ravel()] == 1).reshape(3, -1).any(0); a, b, c = (P[g["tri"][:, i]].astype(float) for i in range(3)); mid = P[g["tri"]].mean((0, 1)); V = np.einsum("ij,ij->i", a - mid, np.cross(b - mid, c - mid))
    open_, vol = np.zeros(n, bool), np.bincount(part, V, n); open_[part[edge]] = True; out = np.einsum("ij,ij->i", np.cross(b - a, c - a), g["N"][g["tri"]].sum(1)) < 0      # normals against the winding
    g["tri"] = np.where(out[:, None], g["tri"][:, ::-1], g["tri"]); V = np.where(out, -V, V); vol = np.bincount(part, V, n); flip = (~open_ & (vol < 0))[part]
    if flip.any(): k = np.unique(g["tri"][flip]); g["N"][k] *= -1; g["tri"][flip] = g["tri"][flip][:, ::-1]
    two = open_[part]
    if two.any():
        k = np.unique(g["tri"][two]); at = np.zeros(len(g["v"]), np.int64); at[k] = len(g["v"]) + np.arange(len(k)); g["tri"] = np.concatenate([g["tri"], at[g["tri"][two]][:, ::-1].astype(np.int32)]); g["mi"] = np.concatenate([g["mi"], g["mi"][two]]); g["sheet"] = np.concatenate([two, np.ones(two.sum(), bool)])
        g["v"], g["N"] = np.concatenate([g["v"], g["v"][k]]), np.concatenate([g["N"], -g["N"][k]]); g["uv"] = None if g["uv"] is None else np.concatenate([g["uv"], g["uv"][k]])
    return g


def rebuilt(o, g):
    """The object as exactly these triangles, ready to be unwrapped. Every corner is its own vertex number + side, so that the two sides of a sheet come apart."""
    key = np.stack([g["v"], np.zeros(len(g["v"]), np.int32)], 1); key[np.unique(g["tri"][g["sheet"] & (np.arange(len(g["tri"])) >= len(g["tri"]) - g["sheet"].sum() // 2)]) if g["sheet"].any() else [], 1] = 1; u, inv = np.unique(key, axis=0, return_inverse=True); T = inv.ravel()[g["tri"]]
    me = bpy.data.meshes.new(o.name); me.vertices.add(len(u)); me.loops.add(T.size); me.polygons.add(len(T)); me.vertices.foreach_set("co", g["P"][u[:, 0]].astype(np.float32).ravel()); me.loops.foreach_set("vertex_index", T.ravel().astype(np.int32)); me.polygons.foreach_set("loop_start", np.arange(0, T.size, 3, dtype=np.int32)); [me.materials.append(m) for m in o.data.materials]
    me.polygons.foreach_set("material_index", g["mi"].astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(T), bool)); me.update(calc_edges=True); l = me.uv_layers.new(name="UVMap"); g["uv"] is not None and l.uv.foreach_set("vector", g["uv"][g["tri"].ravel()].astype(np.float32).ravel()); me.normals_split_custom_set(g["N"][g["tri"].ravel()].tolist())
    o.modifiers.clear(); o.data = me; o.parent = None; o.matrix_world = S.Matrix(); g["done"] = me; return me


def area2(u): a, b = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; return float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)


def wants_atlas(g):
    """Is a value per corner too coarse for this thing? Yes when much of it is made of triangles larger than a hand."""
    a, b, c = (g["P"][g["v"][g["tri"][:, i]]] for i in range(3)); A = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; return A.sum() > .12 and A[A > .003].sum() > .15 * A.sum()


def unwrap(objs, dim):
    """A second UV layer that gives every surface of these objects its own place in one square picture. dim(o) = 0..1: how much detail compared with the rest."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        if o.data.users > 1: o.data = o.data.copy()
        u = o.data.uv_layers.get("light") or o.data.uv_layers.new(name="light"); o.data.uv_layers.active = u; o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]; edit = lambda *ops: (bpy.ops.object.mode_set(mode="EDIT"), bpy.ops.mesh.select_all(action="SELECT"), [f() for f in ops], bpy.ops.object.mode_set(mode="OBJECT")); sel = lambda: bpy.ops.uv.select_all(action="SELECT")
    edit(lambda: bpy.ops.uv.smart_project(angle_limit=math.radians(75), island_margin=0, area_weight=0, correct_aspect=False), sel, lambda: bpy.ops.uv.average_islands_scale())
    for o in objs:
        k = dim(o)
        if k != 1: u = o.data.uv_layers["light"]; a = np.empty(len(u.uv) * 2, np.float32); u.uv.foreach_get("vector", a); u.uv.foreach_set("vector", a * k)
    edit(sel, lambda: bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=.0022, shape_method="AABB"))


def join_corners(g, use_uv, use_uv2):
    """Corners that agree in place, normal, uv and material become one vertex. -> index (T, 3), and which corner each vertex came from"""
    K = [g["v"][:, None], np.round(g["N"] * 60).astype(np.int32)]; mat = np.zeros(len(g["v"]), np.int32); mat[g["tri"].ravel()] = np.repeat(g["mi"], 3); K.append(mat[:, None])
    if use_uv: K.append(np.round(g["uv"] * 4000).astype(np.int32))
    if use_uv2: K.append(np.round(g["uv2"] * 16000).astype(np.int32))
    K = np.ascontiguousarray(np.concatenate(K, 1).astype(np.int32)); used = np.unique(g["tri"]); _, first, inv = np.unique(K[used].view([("", np.int32)] * K.shape[1]).ravel(), return_index=True, return_inverse=True)
    m = np.zeros(len(K), np.int32); m[used] = inv.ravel(); return m[g["tri"]], used[first], mat


def of_room(things, parts):
    """The room and its furniture come first in every list, then lamps, then people. -> (corners, triangles, things, parts) that belong to the room"""
    base = [t for t in things if t["role"] in ("room", "object")]; own = [p for p in parts if p["thing"] < len(base)]; return sum(base[-1]["v"]), max(sum(p["t"]) for p in own), base, own


def same_room(d, things, parts, mats, Z, texel):
    """Blender lays out the light picture and the bevels a little differently every time, and then all light would have to be baked again, an hour for a full room, only because a shot has a new
    lamp place or somebody sits higher. So when the room of an earlier run (folder d) has the same things with the same materials, triangles, areas and middles, it is used again, with the lamps and people of now."""
    try: D, Y = json.load(open(os.path.join(d, "geo.json"))), np.load(os.path.join(d, "geo.npz")); Y = {k: Y[k] for k in Z}
    except (OSError, KeyError, ValueError): return None
    (nv, nt, base, own), (mv, mt, old, their) = of_room(things, parts), of_room(D["things"], D["parts"]); light = lambda t: sum(q["v"][1] for q in t if not q["atlas"])

    def middles(z, L, T):
        i = np.concatenate([z["tri"][p["t"][0]:sum(p["t"])] + T[p["thing"]]["v"][0] for p in L]); a, b, c = (z["P"][i[:, j]].astype(float) for j in range(3)); w = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; o = np.repeat([p["thing"] for p in L], [p["t"][1] for p in L]); q = (a + b + c) / 3
        return np.stack([np.bincount(o, w * x) for x in (1, *q.T, *(q ** 2).T)], 1) / np.maximum(np.bincount(o, w), 1e-9)[:, None] ** np.array([0] + [1] * 6)
    what = lambda L, T, M: [(T[p["thing"]]["name"], T[p["thing"]]["atlas"], p["t"][1], p["sheet"], json.dumps(M[p["mat"]], sort_keys=True)) for p in L]
    if what(own, things, mats) != what(their, old, D["mats"]) or np.abs(middles(Z, own, things) - middles(Y, their, old)).max() > 2e-4: return None
    M = D["mats"][:max(p["mat"] for p in their) + 1]; new = []
    for p in parts[len(own):]:
        q = mats[p["mat"]]; M += [q] if q not in M else []; new.append({**p, "thing": p["thing"] - len(base) + len(old), "mat": M.index(q), "t": [p["t"][0] - nt + mt, p["t"][1]]})
    more = [{**t, "v": [t["v"][0] - nv + mv, t["v"][1]], "texel": t["texel"] - light(base) + light(old) if t["role"] == "lamp" else t["texel"]} for t in things[len(base):]]
    return old + more, their + new, M, {k: np.concatenate([Y[k][:mt if k == "tri" else mv], Z[k][nt if k == "tri" else nv:]]) for k in Z}, texel - light(base) + light(old), D["base"]


FLAT = {"mirror": .02, "glass": .02, "screen": .15}


def material(m, cache, done):
    """What the browser needs to know about a Blender material; bakes its pattern to a small tile once."""
    if m is None or "rt_spec" not in m: return {"k": "plain", "color": [.6, .6, .6], "rough": .6}
    if m["rt_spec"] in done: return done[m["rt_spec"]]
    s = json.loads(m["rt_spec"]); k = s["kind"]; P = {n: q.default for n, q in inspect.signature(materials.KINDS[k]).parameters.items()}; P.update(s); base = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    col = "#0a0a0b" if k == "screen" else P.get("color") or P.get("a") or (P["bands"][0][0] if P.get("bands") else "#dddddd"); col = col if k != "emitter" else (P["base"],) * 3
    q = {"k": k if k in ("glass", "sheer", "mirror", "screen", "emitter", "outside") else "plain", "name": P.get("name") if k == "outside" else k, "color": [round(c, 4) for c in (col if k == "emitter" else materials.srgb(col))], "rough": round(float(FLAT.get(k, P.get("rough", .5))), 3)}
    if k in ("brushed_metal", "metal", "mirror"): q["metal"] = 1
    if k in ("fabric", "fabric_check", "quilt", "plaster", "paper"): q["spec"] = .3
    elif P.get("spec") is not None: q["spec"] = P["spec"]
    if k == "sheer": q["opacity"] = P["opacity"]
    if k == "emitter": q["dim"] = P.get("dim", 1)
    if k == "skin": q["rough"] = .5
    size = export_web.tile(k, P) if k not in export_web.PICTURE else (P["w"], P["h"], 512); chans = export_web.PICTURE.get(k, ("Base Color", "Roughness"))
    if k == "screen" and P["nits"] <= 0: size = None
    if size:
        w, h, px = size; imgs = export_web.bake_tile(m, w, h, px, chans, k in export_web.PICTURE); q["tile"] = [round(w, 5), round(h, 5)]; q["centred"] = k in export_web.PICTURE
        for im, ch in zip(imgs, chans):
            f = f"{len(done):03d}_{'rough' if ch == 'Roughness' else 'colour'}.png"; im.filepath_raw = os.path.join(cache, "tex", f); im.file_format = "PNG"; im.save(); q["rmap" if ch == "Roughness" else "map"] = f; bpy.data.images.remove(im)
        if k == "screen": q["nits"] = P["nits"]
    done[m["rt_spec"]] = q; return q


def views_outside(cache):
    """The painted views behind the windows depend on the direction you look in, so each is kept as a panorama: 160 degrees across, 120 up and down, in the window's own axes."""
    out, sc = [], bpy.context.scene; keep = {o: o.hide_render for o in sc.objects}; sc.render.engine = "CYCLES"; sc.cycles.samples = 16; sc.cycles.device = "CPU"; sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 960, 720, 100; sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0; sc.view_settings.use_white_balance = False; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"; sc.render.image_settings.color_depth = "8"
    for o in [o for o in sc.objects if "rt_view_nits" in o]:
        for q in keep: q.hide_render = q is not o
        c = bpy.data.cameras.new("pano"); co = bpy.data.objects.new("pano", c); sc.collection.objects.link(co); c.clip_start = 1e-4; c.clip_end = 1e4; c.type = "PANO"; c.panorama_type = "EQUIRECTANGULAR"; c.longitude_min, c.longitude_max, c.latitude_min, c.latitude_max = [math.radians(a) for a in (-80, 80, -60, 60)]
        In = (o.matrix_world.to_3x3() @ o.data.polygons[0].normal).normalized(); up = S.Vector((0, 0, 1)); right = up.cross(In).normalized(); mid = sum((o.matrix_world @ v.co for v in o.data.vertices), S.Vector()) / 4; co.matrix_world = S.Matrix.Translation(mid + In * .004) @ S.Matrix((right, up, In)).transposed().to_4x4()      # looks out of the room; `right` = to the right of somebody who looks out
        big = o.data.copy(); [setattr(v, "co", v.co + (v.co - sum((w.co for w in o.data.vertices), S.Vector()) / 4) * 400) for v in big.vertices]; old = o.data; o.data = big; files = []
        for i, m in enumerate(big.materials):
            big.polygons[0].material_index = i; e = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); was = e.inputs["Emission Strength"].default_value; e.inputs["Emission Strength"].default_value = .5; f = f"view{len(out)}_{'ba'[i == 0]}.png"; sc.camera = co; sc.render.filepath = os.path.join(cache, "tex", f); bpy.ops.render.render(write_still=True); e.inputs["Emission Strength"].default_value = was; files.append(f)
        o.data = old; bpy.data.objects.remove(co); out.append({"name": o.name, "dusk": files[0], "day": files[-1], "nits": o["rt_view_nits"], "area": o["rt_area"], "quad": [(Q @ np.array(o.matrix_world @ o.data.vertices[i].co)).round(4).tolist() for i in o.data.polygons[0].vertices], "right": (Q @ np.array(right)).round(5).tolist(), "in": (Q @ np.array(In)).round(5).tolist()})
    for o, h in keep.items(): o.hide_render = h
    return out


def film(J, wbs, cache):
    """Blender's film look as a table the browser can use: colour cube (33 steps, logarithmic from -10 to +6.5 stops around white) and one 3 x 3 matrix per white balance."""
    sc = bpy.context.scene; S.setup_scene(sc, J); v = sc.view_settings; v.exposure = 0; v.use_white_balance = False; n = 33; ax = 2. ** np.linspace(-10, 6.5, n); st = sc.render.image_settings; st.file_format = "PNG"; st.color_depth = "16"; st.color_mode = "RGB"

    def through(rgb, w, h):
        im = bpy.data.images.new("lut", w, h, float_buffer=True, alpha=False); a = np.ones((w * h, 4), np.float32); a[:, :3] = rgb; im.pixels.foreach_set(a.ravel()); im.update(); f = os.path.join(cache, "_lut.png"); im.save_render(f, scene=sc); bpy.data.images.remove(im)
        q = bpy.data.images.load(f); q.colorspace_settings.name = "Non-Color"; b = np.empty(w * h * 4, np.float32); q.pixels.foreach_get(b); bpy.data.images.remove(q); os.remove(f); return b.reshape(-1, 4)[:, :3]
    b, g, r = np.meshgrid(ax, ax, ax, indexing="ij"); lut = through(np.stack([r, g, b], -1).reshape(-1, 3), n * n, n); W = {}
    v.view_transform = "Standard"; v.look = "None"; v.use_white_balance = True; inv = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4); X = np.array([[.3, .3, .3], [.4, .3, .3], [.3, .4, .3], [.3, .3, .4]])
    for k in wbs: v.white_balance_temperature = k; v.white_balance_tint = 0 if k < 5000 else 5; Y = inv(through(np.repeat(X, 4, 0), 4, 4)[::4]); W[str(k)] = np.linalg.lstsq(X, Y, rcond=None)[0].T.round(5).ravel().tolist()
    return {"n": n, "lo": -10, "hi": 6.5, "lut": (lut * 255).round().astype(np.uint8)}, W


def geometry(job):
    J, cache, t0 = job["room"], job["cache"], time.time(); os.makedirs(os.path.join(cache, "tex"), exist_ok=True); S.build({k: v for k, v in J.items() if k not in ("shots", "light_presets", "subject")}, root=job["root"]); sc = bpy.context.scene
    S.find_layer(bpy.context.view_layer.layer_collection, S.CLUTTER).exclude = False
    for o in [o for o in sc.objects if o.type == "MESH" and (o.get("rt_role") in ("subject", "fixture") or o.type == "LIGHT_PROBE")]: bpy.data.objects.remove(o)
    # the bodies of the lamps, one for every shape they take in a set-up
    C = S.coll("Lamp bodies"); lamps = {}
    for k, l in job["bodies"].items(): o = S.build_light({**{q: v for q, v in l.items() if q != "stands_on"}, "on": True}, C, {}, [o for o in sc.objects if o.get("rt_role") == "outside"], [sum(t) / len(t) for t in zip(*J["room"]["polygon_xz"])]); lamps[o] = k
    bpy.context.view_layer.update(); objs = sorted((o for o in sc.objects if o.type == "MESH" and "rt_view_nits" not in o), key=lambda o: (o in lamps, o.name)); G, big = {}, []
    for o in objs:
        g = G[o] = sides(evaluated(o), o.get("rt_role") in ("wall", "floor", "ceiling", "outside")); g["atlas"] = o not in lamps and wants_atlas(g)
        if g["atlas"]: big.append(o)
    for o in big: rebuilt(o, G[o])
    bpy.context.view_layer.update()
    hall = lambda o: o.get("rt_role") == "outside"; unwrap(big, lambda o: .25 if hall(o) else .7 if o.get("rt_role") == "ceiling" else 1); print(f"GEOMETRY {len(objs)} things, {len(big)} in the atlas, unwrapped after {time.time() - t0:.0f} s")
    sc.render.engine = "CYCLES"; sc.cycles.samples = 4; sc.cycles.device = "CPU"; done, mats, parts, things, A = {}, [], [], [], {k: [] for k in ("P", "N", "uv", "uv2", "tri", "col")}; nv = nt = 0; texel = 0
    for o in objs:
        g = {**evaluated(o), "sheet": G[o]["sheet"]} if G[o]["atlas"] else G[o]; g["atlas"] = G[o]["atlas"]; slots = [material(m, cache, done) for m in o.data.materials] or [material(None, cache, done)]; textured = np.array([("map" in q or "rmap" in q) for q in slots]); tri, frm, mat = join_corners(g, bool(textured.any() and g["uv"] is not None), g["atlas"])
        sp = [m["rt_spec"] if m and "rt_spec" in m else "" for m in o.data.materials] or [""]; me = mat[frm]; n = len(frm); P, N = g["P"][g["v"][frm]] @ Q.T, g["N"][frm] @ Q.T; kid = o.get("rt_id"); thing = {"id": kid or o.name, "name": o.name, "role": "lamp" if o in lamps else "object" if o.get("rt_role") == "object" else "room", "what": o.get("rt_role"), "atlas": bool(g["atlas"]), "v": [nv, n], "texel": texel, "lo": P.min(0).round(4).tolist(), "hi": P.max(0).round(4).tolist()}
        if o in lamps: thing["body"] = lamps[o]; thing["glow"] = o["rt_glow_m2"]
        if o in lamps or o.get("rt_role") == "object": q = job["bodies"][lamps[o]] if o in lamps else next(q for q in J["objects"] if q["id"] == kid); thing["pos"] = q["pos"]; thing["yaw_deg"] = q.get("yaw_deg", 0)
        for m, sheet in sorted(set(zip(g["mi"].tolist(), g["sheet"].tolist()))):
            q = slots[min(m, len(slots) - 1)]; t = tri[(g["mi"] == m) & (g["sheet"] == sheet)]; q = dict(q, spec_=sp[min(m, len(sp) - 1)])
            if q not in mats: mats.append(q)
            parts.append({"thing": len(things), "mat": mats.index(q), "t": [nt, len(t)], "sheet": bool(sheet)}); A["tri"].append(t); nt += len(t)
        A["P"].append(P); A["N"].append(N); A["uv"].append(g["uv"][frm] if g["uv"] is not None else np.zeros((n, 2))); A["uv2"].append(g["uv2"][frm] if g["atlas"] else np.zeros((n, 2))); things.append(thing); nv += n; texel += 0 if g["atlas"] else n
    # the person, in every pose the shots need: the body, and the head on its neck, which the page turns to the phone. Lighter than in Blender: half the triangles, no single hairs on the skull. sides(): Blender does not mind which way a surface looks, a browser shows nothing of those that look inwards
    for k, q in job["persons"].items():
        o = subject.add_subject(q["height"], q["pose"], q["seat_h"], sc.collection); me = o.data; o.modifiers.new("d", "DECIMATE").ratio = .42; H = next(c for c in o.children if c.get("rt_part") == "head"); H.modifiers.new("d", "DECIMATE").ratio = .4; bpy.context.view_layer.update(); neck = np.array(H.matrix_world.translation)
        for part, L in (("body", [(sides(evaluated(o), False), me.materials)]), ("head", [(sides(evaluated(c), False), c.data.materials) if c.type == "MESH" else (strands(c), c.data.materials) for c in [H, *H.children] if c.type == "MESH" or "brows" in c.name])):
            at = neck if part == "head" else np.zeros(3); first = nv; lo, hi = [], []
            for g, own in L:
                slots = [material(m, cache, done) for m in own]; tri, frm, mat = join_corners(g, False, False); n = len(frm)
                for m in sorted(set(g["mi"].tolist())):
                    q_ = slots[min(m, len(slots) - 1)]
                    if q_ not in mats: mats.append(q_)
                    t = tri[g["mi"] == m] + nv - first; parts.append({"thing": len(things), "mat": mats.index(q_), "t": [nt, len(t)]}); A["tri"].append(t); nt += len(t)
                P = (g["P"][g["v"][frm]] - at) @ Q.T; lo.append(P.min(0)); hi.append(P.max(0)); A["P"].append(P); A["N"].append(g["N"][frm] @ Q.T); A["uv"].append(np.zeros((n, 2))); A["uv2"].append(np.zeros((n, 2))); nv += n
            things.append({"id": "person", "name": k, "role": "person", "part": part, "atlas": False, "v": [first, nv - first], "texel": 0, "lo": np.min(lo, 0).round(4).tolist(), "hi": np.max(hi, 0).round(4).tolist(), "neck": (Q @ neck).round(4).tolist(), **{n: (Q @ np.array(me["kp_" + n])).round(4).tolist() for n in ("eyes", "head", "head_top")}})
        [bpy.data.objects.remove(c) for c in [*H.children, H, o]]
    views = views_outside(cache); look, wb = film(J, job["wb"], cache); lut = look.pop("lut")
    Z = {"tri": np.concatenate(A["tri"]).astype(np.int32), **{k: np.concatenate(A[k]).astype(np.float32) for k in ("P", "N", "uv", "uv2")}}; again = next((r for d in job.get("earlier", []) if (r := same_room(d, things, parts, mats, Z, texel))), None)
    if again: things, parts, mats, Z, texel, name = again; nv, nt = len(Z["P"]), len(Z["tri"]); print("GEOMETRY the room itself is taken from an earlier run, and with it all light that is there")
    np.savez(os.path.join(cache, "geo.npz"), lut=lut, **Z); nb, tb, base, _ = of_room(things, parts); h = hashlib.sha1(json.dumps([[t["v"], t["atlas"]] for t in base] + [q.get("spec_") for q in mats[:max(p["mat"] for p in parts if p["t"][0] < tb) + 1]]).encode())
    for k, n in (("P", nb), ("uv2", nb), ("tri", tb)): h.update(np.round(Z[k][:n] * (1 if k == "tri" else 4000)).astype(np.int32).tobytes())
    json.dump({"base": name if again else h.hexdigest()[:10], "things": things, "parts": parts, "mats": mats, "views": views, "film": look, "wb": wb, "cct": {str(k): [round(c, 5) for c in materials.cct(k)] for k in range(1000, 12001, 250)}, "texels": texel, "atlas_used": round(float(sum(area2(Z["uv2"][Z["tri"][p["t"][0]:sum(p["t"])] + th["v"][0]]) for p in parts for th in [things[p["thing"]]] if th["atlas"])), 3)}, open(os.path.join(cache, "geo.json"), "w"))
    print(f"GEOMETRY {nv} vertices, {nt} triangles, {len(mats)} materials, {len(things)} things, {texel} lit by corner, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ light

def plain_receiver(m):
    """For the light bake: no bumps (they are finer than the picture and only add noise), no pure metal (it has no matt part to measure), nothing glows."""
    nt = m.node_tree
    for n in nt.nodes:
        if "Normal" in n.inputs and n.type.startswith("BSDF"):
            for l in list(n.inputs["Normal"].links): nt.links.remove(l)
        if n.type == "BSDF_PRINCIPLED":
            n.inputs["Emission Strength"].default_value = 0
            if n.inputs["Metallic"].default_value > .5: n.inputs["Metallic"].default_value = .5


class Studio:
    """The room rebuilt from geo.npz as three objects: atlas things, corner-lit things, lamp bodies (they catch light, but are too thin to matter for anything else)."""

    def __init__(self, job):
        c = job["cache"]; self.job, self.Z, self.D = job, np.load(os.path.join(c, "geo.npz")), json.load(open(os.path.join(c, "geo.json"))); D, Z = self.D, self.Z; bpy.ops.wm.read_factory_settings(use_empty=True); materials._cache.clear(); self.sc = sc = bpy.context.scene
        sc.world = bpy.data.worlds.new("w"); sc.render.engine = "CYCLES"; rendering.gpu_cycles(); y = sc.cycles; y.device = "GPU"; y.use_adaptive_sampling = False; y.max_bounces = 6; y.diffuse_bounces = 5; y.glossy_bounces = 2; y.transmission_bounces = 4; y.transparent_max_bounces = 8; y.caustics_reflective = y.caustics_refractive = False; y.sample_clamp_indirect = 6; y.blur_glossy = 1.
        self.im = bpy.data.images.new("atlas", job["atlas"], job["atlas"], float_buffer=True, alpha=False); self.P = Z["P"] @ Q; self.glow = {}; mats = []      # (P Q) = back to Blender axes
        for i, q in enumerate(D["mats"]):
            m = materials.make(json.loads(q["spec_"])).copy() if q.get("spec_") else bpy.data.materials.new("plain"); plain_receiver(m); n = m.node_tree.nodes.new("ShaderNodeTexImage"); n.image = self.im; m.node_tree.nodes.active = n; mats.append(m)
        two = np.unique(np.concatenate([Z["tri"][p["t"][0]:sum(p["t"])].ravel() + D["things"][p["thing"]]["v"][0] for p in D["parts"] if p.get("sheet")] or [np.zeros(0, int)])).astype(int); self.P[two] += (Z["N"] @ Q)[two] * .0004      # the two sides of a sheet lie in the same place: a hair apart, or each keeps the light from the other
        self.obj, self.ranges = {}, {}
        for name, pick in (("atlas", lambda t: t["atlas"]), ("corner", lambda t: not t["atlas"] and t["role"] in ("object", "room")), ("lamps", lambda t: t["role"] == "lamp")):
            T = [i for i, t in enumerate(D["things"]) if pick(t)]
            if not T: continue
            at, n, idx, mi, own = {}, 0, [], [], []
            for i in T: at[i] = n; n += D["things"][i]["v"][1]
            use, slot = [], {}
            for p in D["parts"]:
                if p["thing"] not in at: continue
                q = D["mats"][p["mat"]]; m = mats[p["mat"]]
                if q["k"] == "screen": m = m.copy(); self.glow.setdefault(D["things"][p["thing"]]["id"], []).append(m); use.append(m); s = len(use) - 1      # every screen glows on its own
                else:
                    if p["mat"] not in slot: slot[p["mat"]] = len(use); use.append(m)
                    s = slot[p["mat"]]
                t = Z["tri"][p["t"][0]:sum(p["t"])]; idx.append(t + at[p["thing"]]); mi.append(np.full(len(t), s))
            V = np.concatenate([np.arange(D["things"][i]["v"][0], sum(D["things"][i]["v"])) for i in T]); tri, mi = np.concatenate(idx), np.concatenate(mi); me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.loops.add(tri.size); me.polygons.add(len(tri))
            me.vertices.foreach_set("co", self.P[V].astype(np.float32).ravel()); me.loops.foreach_set("vertex_index", tri.ravel().astype(np.int32)); me.polygons.foreach_set("loop_start", np.arange(0, tri.size, 3, dtype=np.int32))
            for m in use: me.materials.append(m)
            me.polygons.foreach_set("material_index", mi.astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(tri), bool)); me.update(calc_edges=True)
            for u, a in (("UVMap", "uv"), ("light", "uv2")): l = me.uv_layers.new(name=u); l.uv.foreach_set("vector", Z[a][V][tri.ravel()].astype(np.float32).ravel())
            me.uv_layers["UVMap"].active_render = True; me.uv_layers.active = me.uv_layers["light"]; me.normals_split_custom_set_from_vertices((Z["N"][V] @ Q).tolist())
            if name != "atlas": c = me.color_attributes.new("lit", "FLOAT_COLOR", "POINT"); me.color_attributes.active_color = c
            o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.visible_diffuse = o.visible_shadow = name != "lamps"; self.obj[name] = o; self.ranges[name] = (T, at, V)
        for m in bpy.data.materials:      # the tile materials read the metre UVs, not the atlas
            for n in m.node_tree.nodes if m.node_tree else ():
                if n.type == "TEX_COORD" and n.outputs["UV"].links:
                    u = m.node_tree.nodes.new("ShaderNodeUVMap"); u.uv_map = "UVMap"; [m.node_tree.links.new(u.outputs[0], l.to_socket) for l in list(n.outputs["UV"].links)]
        self.home = {n: self.P[r[2]].astype(np.float32).copy() for n, r in self.ranges.items()}; self.denoiser()

    def denoiser(self):
        sc = self.sc; g = bpy.data.node_groups.new("clean", "CompositorNodeTree"); g.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"); a = g.nodes.new("CompositorNodeImage"); d = g.nodes.new("CompositorNodeDenoise"); o = g.nodes.new("NodeGroupOutput"); self.src = bpy.data.images.new("noisy", self.job["atlas"], self.job["atlas"], float_buffer=True, alpha=False); a.image = self.src
        g.links.new(a.outputs["Image"], d.inputs["Image"]); g.links.new(d.outputs[0], o.inputs[0]); sc.compositing_node_group = g; self.graph = g

    def clean(self, A):
        """Path tracing noise out of the atlas picture (Open Image Denoise, through the compositor)."""
        sc, r = self.sc, self.sc.render; n = self.job["atlas"]; self.src.pixels.foreach_set(np.concatenate([A, np.ones_like(A[..., :1])], -1).astype(np.float32).ravel()); self.src.update(); f = os.path.join(self.job["cache"], f"_clean{os.getpid()}.exr")
        r.use_compositing = True; r.resolution_x = r.resolution_y = n; r.resolution_percentage = 100; r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "32"; r.filepath = f; e, r.engine = r.engine, "BLENDER_WORKBENCH"; cam = bpy.data.objects.get("_c") or bpy.data.objects.new("_c", bpy.data.cameras.new("_c")); sc.camera = cam
        if cam.name not in sc.collection.objects: sc.collection.objects.link(cam)
        bpy.ops.render.render(write_still=True); r.engine = e; im = bpy.data.images.load(f); b = np.empty(n * n * 4, np.float32); im.pixels.foreach_get(b); bpy.data.images.remove(im); os.remove(f); return np.maximum(b.reshape(n, n, 4)[..., :3], 0)

    def arrange(self, moves, bodies):
        """Everything at home, then `moves` {id: ..} and `bodies` {body key: lamp}. Nothing is lit by a lamp body, so all of them may stand around at once."""
        things = self.D["things"]
        for n, (T, at, V) in self.ranges.items():
            X = self.home[n].copy(); far = np.array([0, 0, -80.])
            for i in T:
                t = things[i]; s = slice(at[i], at[i] + t["v"][1]); m = moves.get(t["id"]) if t["role"] == "object" else None if t["role"] == "room" else bodies.get(t["body"])
                if not m: continue
                if m.get("absent"): X[s] += far; continue
                a = math.radians(m["yaw_deg"] - t["yaw_deg"]); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); X[s] = (X[s] - np.array(S.p_z(t["pos"]))) @ R.T + np.array(S.p_z(m["pos"]))
            me = self.obj[n].data; me.vertices.foreach_set("co", X.astype(np.float32).ravel()); me.update()

    def lamps(self, L, white):
        C = S.coll("Lights of this layer")
        for o in list(C.objects): bpy.data.objects.remove(o)
        for l in L:
            o = S.build_light({k: v for k, v in l.items() if k != "stands_on"}, C, {}, [], [sum(t) / len(t) for t in zip(*self.job["room"]["room"]["polygon_xz"])]); o.hide_render = True
            if white:
                for c in o.children: c.data.use_temperature = False; c.data.color = (1, 1, 1)

    def bake(self, what, spp, spp_corner):
        t = time.time(); L = what.get("lamps") or ([what["lamp"]] if "lamp" in what else []); self.lamps(L, "lamp" in what); self.arrange(what.get("moves", {}), {states.body(l): {"yaw_deg": 0, **l} for l in L if "points" not in l})
        for k, ms in self.glow.items():
            for m in ms: n = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); n.inputs["Emission Strength"].default_value = units.radiance(what.get("screens", {}).get(k, 0)); 
            if k in what.get("screens", {}) and not n.inputs["Emission Color"].links: n.inputs["Emission Color"].default_value = (.35, .35, .42, 1)
        b = self.sc.render.bake; b.use_pass_direct = b.use_pass_indirect = True; b.use_pass_color = False; b.margin = 8; b.margin_type = "EXTEND"; N = self.job["atlas"]; out = {}
        for name, o in self.obj.items():
            bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o; b.target = "IMAGE_TEXTURES" if name == "atlas" else "VERTEX_COLORS"; self.sc.cycles.samples = spp if name == "atlas" else spp_corner; bpy.ops.object.bake(type="DIFFUSE")
            if name == "atlas": a = np.empty(N * N * self.im.channels, np.float32); self.im.pixels.foreach_get(a); out["atlas"] = self.clean(a.reshape(N, N, -1)[..., :3]).astype(np.float16)
            else: c = o.data.color_attributes["lit"].data; a = np.empty(len(c) * 4, np.float32); c.foreach_get("color", a); out[name] = self.smooth(name, a.reshape(-1, 4)[:, :3]).astype(np.float16)
        R = lambda n, i: out[n][self.ranges[n][1][i]:self.ranges[n][1][i] + self.D["things"][i]["v"][1]]
        return {"atlas": out.get("atlas"), "corner": out.get("corner", np.zeros((0, 3), np.float16)), **{"lamp_" + self.D["things"][i]["body"]: R("lamps", i) for i in (self.ranges["lamps"][0] if "lamps" in out else ())}}, time.time() - t

    def smooth(self, name, C, rounds=2):
        """A little averaging along the edges of the mesh, only between corners that face the same way."""
        if not hasattr(self, "edges"): self.edges = {}
        if name not in self.edges: me = self.obj[name].data; e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e); e = e.reshape(-1, 2); N = self.Z["N"][self.ranges[name][2]]; self.edges[name] = e, np.maximum((N[e[:, 0]] * N[e[:, 1]]).sum(1) - .7, 0) / .3
        e, w = self.edges[name]
        for _ in range(rounds):
            s, q = C.copy(), np.ones(len(C), np.float32)
            for a, b in ((0, 1), (1, 0)): np.add.at(s, e[:, a], C[e[:, b]] * w[:, None]); np.add.at(q, e[:, a], w)
            C = s / q[:, None]
        return C


def light(job):
    t0 = time.time(); d = job["light_dir"]; os.makedirs(d, exist_ok=True); todo = [k for k in job["layers"] if not os.path.exists(os.path.join(d, k + ".npz"))]
    if not todo: return
    st = Studio(job); print(f"LIGHT studio ready in {time.time() - t0:.1f} s, {len(todo)} layers to bake", flush=True); last = 0
    for i, k in enumerate(todo):
        if time.time() - t0 + last > job["minutes"] * 60: print(f"LIGHT {len(todo) - i} layers left for the next round"); break
        a, last = st.bake(job["layers"][k], job["spp"], job["spp_corner"]); f = os.path.join(d, k); np.savez(f + ".part.npz", **a); os.replace(f + ".part.npz", f + ".npz"); w = job["layers"][k]; print(f"LIGHT {k} {w.get('lamp', {}).get('id') or ', '.join(w.get('screens', {})) or ''} {'moved: ' + ', '.join(w['moves']) if 'moves' in w else ''} {last:.1f} s", flush=True)


if __name__ == "__main__":
    job = json.load(open(sys.argv[sys.argv.index("--") + 1])); {"geometry": geometry, "light": light}[job["do"]](job)
