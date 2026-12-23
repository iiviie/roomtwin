"""The room itself: walls with openings, floor, ceiling, skirting, doors, glazing and what is seen behind them.

room.openings[] options (besides wall, s0, s1, y0, y1; s runs along the wall from its corner i, seen from inside it runs to the left or right
depending on the direction of the polygon):
  kind "window"  any glazed frame, also a balcony door (y0 = 0): panes or mullions [metres from s0], transoms [heights in metres above the floor],
                 leaves [bay numbers that are opening doors], frame_w, frame_mat, glass_tint, sill
  kind "door"    frame + leaf: open_deg (0 closed, 90 square into the room, negative = outwards) or open true (= 75), hinge "left" | "right" seen from inside, recess = how deep a closed leaf sits, style "flat" | "panels", mat, frame_mat, handle_mat
  kind "opening" a passage without a leaf; casing true draws the frame
  outside        "dusk" | "night" | "day" | "white" | "hall" | null, or {"look": .., "nits": .., "horizon": .., "depth": .. (hall), "mat": .. (hall walls)}"""
import math
import bpy, bmesh
from mathutils import Matrix, Vector
from . import materials
from .mesh import Mesh, curve, mat as M, rx
from .furniture import BLACK, STEEL, bar_handle

DEPTH = .12                  # how thick the walls look in an opening
CREAM = {"kind": "paint", "color": "#e9e5dc", "rough": .4}


def add(name, bm, mats, C):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); C.objects.link(o)
    for q in mats: me.materials.append(materials.make(q))
    return o


def wall_mesh(name, A, B, inward, H, openings, mat, C):
    """One wall as a single inside face with holes; reveals go outwards. UV = metres along the wall / height."""
    u = (B - A); L = u.length; u.normalize(); out = -inward
    S = sorted({0, L, *[x for o in openings for x in (o["s0"], o["s1"])]}); Z = sorted({0, H, *[x for o in openings for x in (o["y0"], o["y1"])]}); b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap")

    def quad(ps, uv, want):
        f = b.faces.new([b.verts.new(p) for p in ps]); f.normal_update()
        for l, t in zip(f.loops, uv): l[lay].uv = t
        if f.normal.dot(want) < 0: f.normal_flip()
    P = lambda s, z, d=0.0: A + u * s + Vector((0, 0, z)) + out * d
    for s0, s1 in zip(S, S[1:]):
        for z0, z1 in zip(Z, Z[1:]):
            if s1 - s0 < 1e-4 or z1 - z0 < 1e-4 or any(o["s0"] <= (s0 + s1) / 2 <= o["s1"] and o["y0"] <= (z0 + z1) / 2 <= o["y1"] for o in openings): continue
            quad([P(s0, z0), P(s1, z0), P(s1, z1), P(s0, z1)], [(s0, z0), (s1, z0), (s1, z1), (s0, z1)], inward)
    for o in openings:
        a, c, z0, z1 = o["s0"], o["s1"], o["y0"], o["y1"]
        for s, w in ((a, u), (c, -u)): quad([P(s, z0), P(s, z0, DEPTH), P(s, z1, DEPTH), P(s, z1)], [(0, z0), (DEPTH, z0), (DEPTH, z1), (0, z1)], w)
        for z, w in ((z0, 1), (z1, -1)):
            if z > 0: quad([P(a, z), P(c, z), P(c, z, DEPTH), P(a, z, DEPTH)], [(a, 0), (c, 0), (c, DEPTH), (a, DEPTH)], Vector((0, 0, w)))
    bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-5); return add(name, b, [mat], C)


def flat_mesh(name, poly, z, up, mat, C, uv_dir_deg=0.0, extra=()):
    """Floor or ceiling; `extra` = more polygons in the same plane (door sills)."""
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); c, s = math.cos(math.radians(uv_dir_deg)), math.sin(math.radians(uv_dir_deg))
    for P in (poly, *extra):
        f = b.faces.new([b.verts.new((p.x, p.y, z)) for p in P]); f.normal_update()
        if (f.normal.z > 0) != up: f.normal_flip()
        for l in f.loops: x, y = l.vert.co.x, l.vert.co.y; l[lay].uv = (c * x + s * y, -s * x + c * y)
    return add(name, b, [mat], C)


def see_through_from_outside(mat):
    """Camera rays that hit the BACK of a wall pass through (doll-house view, camera behind a wall); light does not."""
    nt = mat.node_tree
    if nt.nodes.get("rt_cull"): return
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); sh = out.inputs[0].links[0].from_socket
    g = nt.nodes.new("ShaderNodeNewGeometry"); lp = nt.nodes.new("ShaderNodeLightPath"); m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
    x = nt.nodes.new("ShaderNodeMixShader"); x.name = "rt_cull"; t = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(g.outputs["Backfacing"], m.inputs[0]); nt.links.new(lp.outputs["Is Camera Ray"], m.inputs[1]); nt.links.new(m.outputs[0], x.inputs[0])
    nt.links.new(sh, x.inputs[1]); nt.links.new(t.outputs[0], x.inputs[2]); nt.links.new(x.outputs[0], out.inputs[0])


def build(R, C):
    P = R["polygon_xz"]; poly = [Vector((x, -z, 0)) for x, z in P]; H = R["height"]; n = len(poly); area = sum(poly[i].x * poly[(i + 1) % n].y - poly[(i + 1) % n].x * poly[i].y for i in range(n)) / 2
    wm = R.get("wall_mat", {"kind": "plaster"}); white = {"kind": "paint", "color": "#f1efe9", "rough": .4}; objs = []; shells = []; sills = []; sk = R.get("skirting", .07); skm = M(R.get("skirting_mat"), white)
    for i in range(n):
        A, B = poly[i], poly[(i + 1) % n]; u = (B - A).normalized(); inward = Vector((-u.y, u.x, 0)) * (1 if area > 0 else -1); L = (B - A).length; ops = [o for o in R.get("openings", []) if o["wall"] == i]
        w = wall_mesh(f"Wall {i}", A, B, inward, H, ops, M(R.get("wall_mats", {}).get(str(i)), wm), C); w["rt_role"] = "wall"; shells.append(w)
        F = Matrix(((u.x, inward.x, 0, A.x), (u.y, inward.y, 0, A.y), (0, 0, 1, 0), (0, 0, 0, 1)))      # local: x along the wall, y into the room
        if sk:
            m = Mesh(f"Skirting {i}"); cuts = sorted((o["s0"] - .05 * (o.get("kind") == "door"), o["s1"] + .05 * (o.get("kind") == "door")) for o in ops if o["y0"] <= .01); s = 0
            for a, c in cuts + [(L, L)]:
                if a - s > .02: m.box((a - s, .012, sk), ((a + s) / 2, .006, 0), skm, bevel=.003)
                s = max(s, c)
            if m.mats: o = m.finish(C); o.matrix_world = F; o["rt_role"] = "skirting"; objs.append(o)
            else: m.bm.free()
        for j, op in enumerate(ops):
            objs += opening({**op, "hinge": hinge(op, u, inward), "open_deg": op.get("open_deg", 75 if op.get("open") else 0)}, F, C, op.get("name") or f"{op.get('kind', 'window').title()} {i}.{j}", white, wm)
            if op["y0"] <= .01: q = [A + u * s - inward * d for s, d in ((op["s0"], 0), (op["s1"], 0), (op["s1"], DEPTH), (op["s0"], DEPTH))]; sills.append(q)
    f = flat_mesh("Floor", poly, 0, True, R.get("floor_mat", {"kind": "wood_planks"}), C, R.get("floor_dir_deg", 0), sills); f["rt_role"] = "floor"
    c = flat_mesh("Ceiling", poly, H, False, R.get("ceiling_mat", {"kind": "plaster", "color": "#efede7"}), C); c["rt_role"] = "ceiling"
    for o in shells + [f, c]: see_through_from_outside(o.data.materials[0])
    return shells + objs + [f, c]


def hinge(op, u, inward):
    """"left" / "right" as seen from inside -> the end of the opening it is at: "s0" or "s1"."""
    q = op.get("hinge", "left"); right = Vector((-inward.y, inward.x, 0)); s0 = "left" if u.dot(right) > 0 else "right"; return q if q in ("s0", "s1") else "s0" if q == s0 else "s1"


def opening(op, F, C, name, white, wall_mat):
    a, c, z0, z1 = op["s0"], op["s1"], op["y0"], op["y1"]; w, h = c - a, z1 - z0; mid = (a + c) / 2; kind = op.get("kind", "window"); out = []; m = Mesh(name); fr = M(op.get("frame_mat"), white); fw = op.get("frame_w", .05)
    if kind == "door" or op.get("casing"):
        if op.get("casing", True):
            for s in (a - .03, c + .03): m.box((.06, .018, h + .06), (s, .009, z0), fr, bevel=.003)
            m.box((w, .018, .06), (mid, .009, z1), fr, bevel=.003)
        b = .004 if op.get("casing", True) else .012      # without casing the frame sits a little inside the plastered reveal
        for s, k in ((a, 1), (c, -1)): m.box((.03, DEPTH - b, h), (s + k * .015, -(DEPTH + b) / 2, z0), fr, bevel=.002)      # lining of the reveal
        m.box((w - .06, DEPTH - b, .03), (mid, -(DEPTH + b) / 2, z1 - .03), fr, bevel=.002)
    if kind == "door": out.append(leaf(op, F, C, name + " leaf", w - .066, h - .042, a + .033, c - .033, z0))
    if kind == "window":
        n = op.get("panes", 2); mull = op.get("mullions"); xs = [0, *(sorted(mull) if mull is not None else [w * k / n for k in range(1, n)]), w]; tr = sorted(t for t in op.get("transoms", [z0 + b for b in op.get("bars", [])]) if z0 < t < z1); y = -.055; t = .05
        for s in (a + fw / 2, c - fw / 2): m.box((fw, t + .01, h), (s, y, z0), fr, bevel=.004)
        for z in (z0, z1 - fw): m.box((w - 2 * fw, t + .01, fw), (mid, y, z), fr, bevel=.004)
        for x in xs[1:-1]: m.box((fw, t, h - 2 * fw), (a + x, y, z0 + fw), fr, bevel=.004)
        for z in tr: m.box((w - 2 * fw, t - .004, fw), (mid, y, z - fw / 2), fr, bevel=.004)
        for k in op.get("leaves", []):                              # an opening sash: a second frame inside its bay, under the top transom, with a handle
            x0, x1 = a + xs[k] + fw * (1 if k == 0 else .5), a + xs[k + 1] - fw * (1 if k == len(xs) - 2 else .5); zt = (max(tr) - fw / 2) if tr and max(tr) > z0 + h * .7 else z1 - fw; zb = z0 + (fw if z0 > .01 else fw); s = .055
            for x in (x0 + s / 2, x1 - s / 2): m.box((s, t, zt - zb), (x, y + .018, zb), fr, bevel=.005)
            for z in (zb, zt - s): m.box((x1 - x0 - 2 * s, t, s), ((x0 + x1) / 2, y + .018, z), fr, bevel=.005)
            hx = (x1 - s / 2) if op.get("hinge", "s0") == "s0" else (x0 + s / 2); q = Mesh("_"); bar_handle(q, 0, 0, 0, .13, M(op.get("handle_mat"), STEEL), out=.03); m.join(q, Matrix.Translation((hx, y + .018 + t / 2, zb + (zt - zb) * .48)) @ Matrix.Rotation(math.pi, 4, "Z"))
        p = Mesh(name + " glass"); p.box((w - .02, .005, h - .02), (mid, y - .003, z0 + .01), {"kind": "glass", "tint": op.get("glass_tint", "#f4faf8")}, bevel=0); p = p.finish(C, weighted=False)
        p.matrix_world = F; p["rt_role"] = "opening"; p.visible_shadow = False; out.append(p)      # EEVEE would treat the pane as a solid shutter
        if op.get("sill", z0 > .3): m.box((w + .1, .16, .025), (mid, -.03, z0 - .025), fr, bevel=.005)
    if m.mats: o = m.finish(C); o.matrix_world = F; o["rt_role"] = "opening"; out.append(o)
    else: m.bm.free()
    view = op.get("outside", {"window": "dusk", "opening": "hall"}.get(kind, "hall" if op.get("open_deg") else None))
    if view: out += outside({"look": view} if isinstance(view, str) else view, a, c, z0, z1, F, C, name, wall_mat)
    return out


def leaf(op, F, C, name, w, h, a, c, z0):
    """Door leaf as its own object, turning on its hinge: rotate it about z to open it further."""
    m = Mesh(name); t = .038; mt = M(op.get("mat"), {"kind": "paint", "color": "#e9e5dc", "rough": .35}); s = 1 if op.get("hinge", "s0") == "s0" else -1; hm = M(op.get("handle_mat"), STEEL); hz = min(1.02, h * .5)
    m.box((w, t, h), (s * w / 2, -t / 2, .006), mt, bevel=.002)
    if op.get("style", "panels") == "panels":
        for y in (.0025, -t - .0025):
            for k in range(2): m.box((w * .62, .006, h * .36), (s * w / 2, y - .0, h * (.09 + .47 * k)), mt, bevel=.0045)
    for k, y in ((1, 0), (-1, -t)):                                 # lever on a long plate, both sides
        x = s * (w - .055); m.box((.036, .005, .19), (x, y + k * .0025, hz - .11), hm, bevel=.002); m.tube(curve([(x, y, hz), (x, y + k * .042, hz), (x - s * .012, y + k * .05, hz), (x - s * .115, y + k * .05, hz)], 5), .0075, hm, seg=12); m.cyl(.005, .006, (x, y + k * .004, hz - .07), BLACK, seg=14, rot=rx(90))
    for z in (h * .12, h * .5, h * .88): m.cyl(.007, .09, (0, .006, z), hm, seg=14)
    if op.get("bolt"):                                              # small tower bolt low on both sides
        for k, y in ((1, 0), (-1, -t)): x = s * (w - .09); m.box((.028, .003, .10), (x, y + k * .0015, .10), hm, bevel=.001); m.tube([(x, y + k * .008, .045), (x, y + k * .008, .21)], .0045, hm, seg=10); m.blob((.009,) * 3, (x, y + k * .012, .20), hm, seg=12)
    o = m.finish(C); swing = math.radians(op.get("open_deg", 0)) * s; o.matrix_world = F @ Matrix.Translation((a if s > 0 else c, -.004 if swing * s > 0 else -op.get("recess", .03) if swing == 0 else -DEPTH + t, z0)) @ Matrix.Rotation(swing, 4, "Z"); o["rt_role"] = "opening"; o["rt_id"] = name; return o


def outside(v, a, c, z0, z1, F, C, name, wall_mat):
    look = v.get("look", "dusk")
    if look == "hall":                                              # a bare, dim corridor: three walls, floor, ceiling
        D = v.get("depth", 1.8); W = v.get("width", max(2.2, c - a + .8)); H = max(z1 + .25, 2.4); mid = (a + c) / 2; x0, x1, y0, y1 = mid - W / 2, mid + W / 2, -DEPTH, -DEPTH - D; wm = M(v.get("mat"), {**wall_mat}); b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); centre = Vector((mid, (y0 + y1) / 2, H / 2))
        P = lambda x, y, z: Vector((x, y, z))
        for ps, k in (([P(x0, y1, 0), P(x1, y1, 0), P(x1, y1, H), P(x0, y1, H)], 0), ([P(x0, y0, 0), P(x0, y1, 0), P(x0, y1, H), P(x0, y0, H)], 0), ([P(x1, y0, 0), P(x1, y1, 0), P(x1, y1, H), P(x1, y0, H)], 0), ([P(x0, y0, H), P(x1, y0, H), P(x1, y1, H), P(x0, y1, H)], 0), ([P(x0, y0, 0), P(x1, y0, 0), P(x1, y1, 0), P(x0, y1, 0)], 1)):
            f = b.faces.new([b.verts.new(p) for p in ps]); f.normal_update(); f.material_index = k
            if f.normal.dot(centre - f.calc_center_median()) < 0: f.normal_flip()
            for l in f.loops: q = l.vert.co; l[lay].uv = (q.x, q.y) if abs(f.normal.z) > .5 else (q.x + q.y, q.z)
        o = add(name + " hall", b, [{**wm, "name": "hall wall"}, M(v.get("floor_mat"), {"kind": "tiles"})], C); o.matrix_world = F; o["rt_role"] = "outside"; [see_through_from_outside(q) for q in o.data.materials]; return [o]
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); f = b.faces.new([b.verts.new((x, -DEPTH - .001, z)) for x, z in ((a - .01, z0 - .01), (c + .01, z0 - .01), (c + .01, z1 + .01), (a - .01, z1 + .01))]); f.normal_update()
    if f.normal.y < 0: f.normal_flip()
    base = {**{k: v[k] for k in ("side_deg", "side") if k in v}, "kind": "outside", "look": look, "nits": v.get("nits", {"dusk": 7.0, "night": 1.5}.get(look, 60.0)), "horizon_deg": v.get("horizon_deg", 0), "seed": v.get("seed", 1), "name": name}
    o = add(name + " view", b, [base, {**base, "look": "white" if look == "white" else "day", "nits": 100.0}], C); o.matrix_world = F; o["rt_role"] = "outside"; o["rt_view_nits"] = base["nits"]; o["rt_area"] = (c - a) * (z1 - z0); o.visible_diffuse = o.visible_shadow = False; return [o]
