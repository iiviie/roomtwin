"""room.json (y up, metres, the roomtwin metric frame) -> Blender scene (z up). The format is defined in roomtwin/spec.py; rooms/demo/room.json is an example.

    (x, y, z) -> (x, -z, y);  yaw about +y stays the same angle about +z;  size [w, h, d] stays width, height, depth.
    An object with yaw 0 faces +z in the room frame = -y in Blender = towards a front view, the convention of both.
"""
import json, math
import bpy, bmesh
from mathutils import Matrix, Vector
from . import geometry, materials, phone, subject, units
from .. import spec as spec_

SCHEMA = spec_.SCHEMA


def p_z(p): return Vector((p[0], -p[2], p[1]))
def p_y(v): return [round(v[0], 4), round(v[2], 4), round(-v[1], 4)]


def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c)
    return c


def move_to(o, c):
    for k in list(o.users_collection): k.objects.unlink(o)
    c.objects.link(o)


# ------------------------------------------------------------------------------------------------ room shell

def wall_mesh(name, A, B, inward, H, openings, mat, reveal=.12):
    """One wall as a single inside face with holes; reveals go outwards. UV = metres along the wall / height."""
    u = (B - A); L = u.length; u.normalize(); out = -inward
    S = sorted({0, L, *[x for o in openings for x in (o["s0"], o["s1"])]}); Z = sorted({0, H, *[x for o in openings for x in (o["y0"], o["y1"])]})
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap")

    def quad(ps, uv, want):
        f = b.faces.new([b.verts.new(p) for p in ps]); f.normal_update()
        for l, t in zip(f.loops, uv): l[lay].uv = t
        if f.normal.dot(want) < 0: f.normal_flip()
    P = lambda s, z, d=0.0: A + u * s + Vector((0, 0, z)) + out * d
    for s0, s1 in zip(S, S[1:]):
        for z0, z1 in zip(Z, Z[1:]):
            if any(o["s0"] <= (s0 + s1) / 2 <= o["s1"] and o["y0"] <= (z0 + z1) / 2 <= o["y1"] for o in openings): continue
            quad([P(s0, z0), P(s1, z0), P(s1, z1), P(s0, z1)], [(s0, z0), (s1, z0), (s1, z1), (s0, z1)], inward)
    for o in openings:
        a, c, z0, z1 = o["s0"], o["s1"], o["y0"], o["y1"]
        for s, w in ((a, u), (c, -u)): quad([P(s, z0), P(s, z0, reveal), P(s, z1, reveal), P(s, z1)], [(0, z0), (reveal, z0), (reveal, z1), (0, z1)], w)
        for z, w in ((z0, 1), (z1, -1)):
            if z > 0: quad([P(a, z), P(c, z), P(c, z, reveal), P(a, z, reveal)], [(a, 0), (c, 0), (c, reveal), (a, reveal)], Vector((0, 0, w)))
    bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-5)
    me = bpy.data.meshes.new(name); b.to_mesh(me); b.free(); me.materials.append(materials.make(mat))
    return bpy.data.objects.new(name, me)


def flat_mesh(name, poly, z, up, mat, uv_dir_deg=0.0):
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); f = b.faces.new([b.verts.new((p.x, p.y, z)) for p in poly]); f.normal_update()
    if (f.normal.z > 0) != up: f.normal_flip()
    c, s = math.cos(math.radians(uv_dir_deg)), math.sin(math.radians(uv_dir_deg))
    for l in f.loops: x, y = l.vert.co.x, l.vert.co.y; l[lay].uv = (c * x + s * y, -s * x + c * y)
    me = bpy.data.meshes.new(name); b.to_mesh(me); b.free(); me.materials.append(materials.make(mat))
    return bpy.data.objects.new(name, me)


def see_through_from_outside(mat):
    """Camera rays that hit the BACK of a wall pass through (doll-house view, camera behind a wall); light does not."""
    nt = mat.node_tree
    if nt.nodes.get("rt_cull"): return
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); sh = out.inputs[0].links[0].from_socket
    g = nt.nodes.new("ShaderNodeNewGeometry"); lp = nt.nodes.new("ShaderNodeLightPath"); m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
    x = nt.nodes.new("ShaderNodeMixShader"); x.name = "rt_cull"; t = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(g.outputs["Backfacing"], m.inputs[0]); nt.links.new(lp.outputs["Is Camera Ray"], m.inputs[1]); nt.links.new(m.outputs[0], x.inputs[0])
    nt.links.new(sh, x.inputs[1]); nt.links.new(t.outputs[0], x.inputs[2]); nt.links.new(x.outputs[0], out.inputs[0])


def build_shell(R, C):
    poly = [p_z((x, 0, z)) for x, z in R["polygon_xz"]]; H = R["height"]; n = len(poly)
    area = sum(poly[i].x * poly[(i + 1) % n].y - poly[(i + 1) % n].x * poly[i].y for i in range(n)) / 2
    wm = R.get("wall_mat", {"kind": "plaster"}); white = {"kind": "paint", "color": "#f1efe9", "rough": .4}; objs = []
    for i in range(n):
        A, B = poly[i], poly[(i + 1) % n]; u = (B - A).normalized(); inward = Vector((-u.y, u.x, 0)) * (1 if area > 0 else -1)
        ops = [o for o in R.get("openings", []) if o["wall"] == i]
        w = wall_mesh(f"Wall {i}", A, B, inward, H, ops, R.get("wall_mats", {}).get(str(i), wm)); C.objects.link(w); objs.append(w); w["rt_role"] = "wall"
        M = Matrix((( u.x, inward.x, 0, A.x), (u.y, inward.y, 0, A.y), (0, 0, 1, 0), (0, 0, 0, 1)))   # local: x along, y into the room
        L = (B - A).length
        sk = R.get("skirting", .07)
        if sk:
            m = geometry.Mesh(f"Skirting {i}"); cuts = sorted((o["s0"], o["s1"]) for o in ops if o["y0"] <= .01); s = 0
            for a, c in cuts + [(L, L)]:
                if a - s > .02: m.box((a - s, .012, sk), ((a + s) / 2, .006, 0), white, bevel=.003)
                s = c
            o = m.finish(C); o.matrix_world = M; objs.append(o)
        for j, op in enumerate(ops): objs += build_opening(op, M, C, f"{op.get('kind', 'window').title()} {i}.{j}", white)
    f = flat_mesh("Floor", poly, 0, True, R.get("floor_mat", {"kind": "wood_planks"}), R.get("floor_dir_deg", 0)); C.objects.link(f); f["rt_role"] = "floor"
    c = flat_mesh("Ceiling", poly, H, False, R.get("ceiling_mat", {"kind": "plaster", "color": "#efede7"})); C.objects.link(c); c["rt_role"] = "ceiling"
    for o in [w for w in objs if w.name.startswith("Wall")] + [f, c]: see_through_from_outside(o.data.materials[0])
    return objs + [f, c]


def build_opening(op, M, C, name, white):
    a, c, z0, z1 = op["s0"], op["s1"], op["y0"], op["y1"]; w, h = c - a, z1 - z0; mid = (a + c) / 2; out = []
    m = geometry.Mesh(name); fr = {**white, **op.get("frame_mat", {})}
    if op.get("kind") == "door":
        for s in (a - .03, c + .03): m.box((.06, .018, h + .06), (s, .009, z0), fr, bevel=.003)
        m.box((w, .018, .06), (mid, .009, z1), fr, bevel=.003)
        if op.get("closed", True):
            leaf = op.get("mat", {"kind": "paint", "color": "#e9e5dc", "rough": .35}); m.box((w - .008, .04, h - .012), (mid, -.05, z0 + .008), leaf, bevel=.002)
            for k in range(2): m.box((w * .62, .006, h * .36), (mid, -.028, z0 + h * (.09 + .47 * k)), leaf, bevel=.004)
            m.tube(geometry.curve([(c - .06, -.03, 1.0), (c - .06, .015, 1.0), (c - .075, .02, 1.0), (c - .17, .02, 1.0)], 5), .008, geometry.STEEL)
    else:
        n = op.get("panes", 2); t = .045
        for z in (z0, z1 - t): m.box((w, .05, t), (mid, -.06, z), fr, bevel=.004)
        for k in range(n + 1): m.box((t, .05, h - 2 * t), (a + t / 2 + (w - t) * k / n, -.06, z0 + t), fr, bevel=.004)
        for z in op.get("bars", []): m.box((w - 2 * t, .045, t * .8), (mid, -.06, z0 + z), fr, bevel=.004)
        p = geometry.Mesh(name + " glass"); p.box((w - .02, .005, h - .02), (mid, -.063, z0 + .01), {"kind": "glass"}, bevel=0); p = p.finish(C, weighted=False)
        p.matrix_world = M; p["rt_role"] = "opening"; p.visible_shadow = False; out.append(p)      # EEVEE would treat the pane as a solid shutter
        if z0 > .3: m.box((w + .1, .16, .025), (mid, -.03, z0 - .025), fr, bevel=.005)
    o = m.finish(C); o.matrix_world = M; o["rt_role"] = "opening"; out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ objects

def place(o, spec, by_id):
    o.location = p_z(spec["pos"]); o.rotation_euler = (0, 0, math.radians(spec.get("yaw_deg", 0)))
    if spec.get("lean_deg"): o.rotation_euler.x = math.radians(-spec["lean_deg"])
    par = by_id.get(spec.get("on"))
    if par:   # keep the world position, but follow the parent when it is moved
        bpy.context.view_layer.update(); mw = o.matrix_world.copy(); o.parent = par; o.matrix_parent_inverse = par.matrix_world.inverted(); o.matrix_world = mw


def build_object(spec, C, by_id):
    kw = {k: v for k, v in spec.items() if k not in ("id", "name", "kind", "pos", "yaw_deg", "lean_deg", "on")}
    if "points" in spec:                    # room coordinates; the object's origin goes to the middle of them, so it can be turned and moved
        P = [p_z(p) for p in spec["points"]]; c = sum(P, Vector()) / len(P); kw["points"] = [p - c for p in P]; spec = {**spec, "pos": p_y(c), "yaw_deg": 0}
    o = geometry.BUILDERS[spec["kind"]](spec.get("name", spec["id"]), **kw)
    move_to(o, C); place(o, spec, by_id); o["rt_id"] = spec["id"]; o["rt_kind"] = spec["kind"]; o["rt_role"] = "object"
    by_id[spec["id"]] = o; return o


# ------------------------------------------------------------------------------------------------ lights

def _light(name, parent, loc, rot, C, share, kind="AREA", spot_deg=None, **props):
    L = bpy.data.lights.new(name, kind)
    for k, v in props.items(): setattr(L, k, v)
    if spot_deg: L.spot_size = math.radians(spot_deg); L.spot_blend = .6
    L.use_temperature = True; L["rt_share"] = share
    o = bpy.data.objects.new(name, L); C.objects.link(o); o.parent = parent; o.location = loc; o.rotation_euler = rot; o["rt_role"] = "light"
    return o


def set_light(fix, lumens=None, cct=None, on=None):
    """The one place that turns lumens / kelvin / on-off into Blender numbers. Same function in the add-on."""
    if lumens is not None: fix["rt_lumens"] = float(lumens)
    if cct is not None: fix["rt_cct"] = float(cct)
    if on is not None: fix["rt_on"] = bool(on)
    lm = fix["rt_lumens"] if fix["rt_on"] else 0.0
    for c in fix.children:
        if c.type != "LIGHT" or "rt_share" not in c.data: continue
        L = c.data; L.temperature = fix["rt_cct"]
        L.energy = units.spot_watts(lm * L["rt_share"], math.degrees(L.spot_size)) if L.type == "SPOT" else units.watts(lm * L["rt_share"])
        c.hide_render = c.hide_viewport = lm <= 0
    if fix.type == "MESH":
        nits = max(lm / (math.pi * fix.get("rt_glow_m2", 1)), .3 if lm else 0)
        for m in fix.data.materials:
            if json.loads(m.get("rt_spec", "{}")).get("kind") != "emitter": continue
            e = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); e.inputs["Emission Color"].default_value = (*materials.cct(fix["rt_cct"]), 1); e.inputs["Emission Strength"].default_value = units.radiance(nits) if lm else 0


def build_light(spec, C, by_id):
    k = spec["kind"]; n = spec.get("name", spec["id"]); D = -math.pi / 2     # rotates a light (shines along -z) to shine along -y
    uniq = lambda **q: {"nits": 1000 + len(by_id) * .001, "kelvin": spec.get("cct", 5000), **q}    # own emitter material per lamp
    if k == "tube":
        L = spec.get("length", 1.2); o = geometry.tube_light(n, L, **uniq()); glow = math.pi * .028 * L
        # a bare tube lights the wall behind it too: one face into the room, one tilted up, one down
        for s, a, i in ((.44, 0, "out"), (.28, -72, "up"), (.28, 72, "down")):
            _light(f"{n} {i}", o, (0, -.03, .012 * (a < 0) - .012 * (a > 0)), (D + math.radians(a), 0, 0), C, s, shape="RECTANGLE", size=L, size_y=.026)
    elif k == "ring":
        s = spec.get("size", [.32, 1.6, .32]); o = geometry.ring_light(n, s, tilt=spec.get("tilt_deg", 0), **uniq()); glow = math.pi * (s[0] - .05) * .034 * 1.2
        l = _light(f"{n} disc", o, (0, -.03, s[1]), (D + math.radians(spec.get("tilt_deg", 0)), 0, 0), C, 1.0, shape="DISK", size=s[0]); l.visible_glossy = False
    elif k == "lamp":
        w, h, d = s = spec.get("size", [.16, .42, .3]); o = geometry.desk_lamp(n, s, **uniq()); glow = math.pi * (w * .44) ** 2
        _light(f"{n} head", o, (0, -d * .32, h * .97 - .036), (0, 0, 0), C, 1.0, shape="DISK", size=w * .88)
    elif k == "pendant":
        w, h, d = s = spec.get("size", [.3, .9, .3]); o = geometry.pendant(n, s, **uniq()); glow = math.pi * w * w; o.visible_shadow = False
        _light(f"{n} bulb", o, (0, 0, -h + w / 2), (0, 0, 0), C, 1.0, "POINT", shadow_soft_size=w / 2)
    elif k in ("panel", "window"):
        w, h = spec["size"][:2]; m = geometry.Mesh(n)
        if k == "panel": m.box((w + .02, .02, h + .02), (0, .012, -h / 2 - .01), geometry.DARK)
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); q = [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)]
        g = 1.0 if k == "panel" else 3.0
        f = b.faces.new([b.verts.new((x * g, y + (.0 if k == "panel" else .9), z * g)) for x, y, z in q]); [setattr(l[lay], "uv", (l.vert.co.x, l.vert.co.z)) for l in f.loops]
        m._add(b, {"kind": "emitter", **uniq(**({} if k == "panel" else {"base": .02}))}, None, uv="keep", smooth=False); o = m.finish(weighted=False); glow = w * h
        # window: on the ROOM side of the frame. EEVEE draws a lamp's shadow map from its centre, so a bar right in front blacks it out
        _light(f"{n} light", o, (0, -.012 if k == "panel" else -.10, 0), (D, 0, 0), C, 1.0, shape="RECTANGLE", size=w, size_y=h)
    elif k == "fairy":
        pts = [p_z(p) for p in spec["points"]]; o = geometry.fairy_lights(n, pts, spec.get("spacing", .09), **uniq()); q = geometry.curve(pts, 16); N = 5
        glow = 4 * math.pi * .005 ** 2 * 40
        for i in range(N): _light(f"{n} {i}", o, q[int((i + .5) / N * len(q))] + Vector((0, 0, .03)), (0, 0, 0), C, 1 / N, "POINT", shadow_soft_size=.08)
    else: raise ValueError(k)
    move_to(o, C); o.visible_diffuse = False     # the lamp body is only for looks: its light is the Blender light
    if k != "fairy": place(o, spec, by_id)
    o["rt_id"] = spec["id"]; o["rt_kind"] = k; o["rt_role"] = "fixture"; o["rt_glow_m2"] = glow; o["rt_movable"] = spec.get("movable", k in ("ring", "lamp", "panel"))
    set_light(o, spec.get("lumens", 800), spec.get("cct", 5000), spec.get("on", True)); by_id[spec["id"]] = o; return o


def bounce_nits(scene, albedo=.48):
    """Light that has bounced around the room, from the integrating-sphere formula E = flux * rho / (A (1 - rho)).
    EEVEE has no off-screen bounces, so this becomes its ambient (world) light; Cycles does not need it. -> (nits, rgb)"""
    R = json.loads(scene.get("rt_room", "null") or "null")
    if not R: return 0.0, (1, 1, 1)
    P = R["polygon_xz"]; n = len(P); area = abs(sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n)) / 2); per = sum(math.dist(P[i], P[(i + 1) % n]) for i in range(n))
    A = 2 * area + per * R["height"]; F = [(o["rt_lumens"], materials.cct(o["rt_cct"])) for o in scene.objects if o.get("rt_role") == "fixture" and o["rt_on"]]; flux = sum(f for f, _ in F)
    if not flux: return 0.0, (1, 1, 1)
    tint = (1.0, .94, .84)      # off-white walls and a wooden floor warm the bounced light a little
    c = [sum(f * q[k] for f, q in F) / flux * tint[k] for k in range(3)]
    return flux * albedo / (A * (1 - albedo)) / math.pi, c


def set_ambient(scene, on=True):
    bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"); L, c = bounce_nits(scene); bg.inputs[0].default_value = (*c, 1); bg.inputs[1].default_value = units.radiance(L) if on else 0.0


def apply_preset(scene, name):
    P = json.loads(scene["rt_presets"])[name]; fx = {o["rt_id"]: o for o in scene.objects if o.get("rt_role") == "fixture"}
    for i, f in fx.items():
        q = P.get("lights", {}).get(i, {}); set_light(f, q.get("lumens"), q.get("cct"), q.get("on", False))
        if "pos" in q and f["rt_movable"]: f.location = p_z(q["pos"]); f.rotation_euler.z = math.radians(q.get("yaw_deg", 0))
    v = scene.view_settings; v.exposure = P.get("exposure", v.exposure)
    if "wb" in P: v.use_white_balance = True; v.white_balance_temperature = P["wb"]; v.white_balance_tint = P.get("tint", 0 if P["wb"] < 5000 else 5)
    scene["rt_preset"] = name; set_ambient(scene, scene.render.engine != "CYCLES")


# ------------------------------------------------------------------------------------------------ shots

def bring_chair(scene):
    """Seated: the chair belongs under the subject."""
    p = bpy.data.objects.get("Subject"); ch = next((o for o in scene.objects if o.get("rt_kind") == "office_chair"), None)
    if p and ch and p.data.get("rt_pose") != "standing": ch.location = p.location; ch.rotation_euler.z = p.rotation_euler.z


def aim(o, target, roll=0.0):
    q = (Vector(target) - o.location).to_track_quat("-Z", "Y"); o.rotation_mode = "XYZ"; o.rotation_euler = q.to_euler()
    if roll: o.rotation_euler.rotate_axis("Z", math.radians(roll))


def build_shot(spec, C, i):
    c = bpy.data.cameras.new(spec["name"]); o = bpy.data.objects.new(spec["name"], c); C.objects.link(o)
    phone.apply(c, spec.get("lens", "1x"), spec.get("mode", "video"), spec.get("aspect", "16:9"))
    o.location = p_z(spec["pos"]); aim(o, p_z(spec["look_at"]), spec.get("roll_deg", 0))
    c.show_passepartout = True; c.passepartout_alpha = .85; c.show_composition_thirds = True; c.composition_guide_color = (1, 1, 1, .55); c.show_name = True; c.display_size = .18
    c.dof.use_dof = spec.get("dof", True)
    s = bpy.data.objects.get("Subject")
    c.dof.focus_distance = (p_z(spec["look_at"]) - o.location).length
    o["rt_role"] = "shot"; o["rt_preset"] = spec.get("preset", ""); o["rt_note"] = spec.get("note", ""); o["rt_score"] = float(spec.get("score", -1))
    if spec.get("subject"): o["rt_subject"] = json.dumps(spec["subject"])
    m = bpy.context.scene.timeline_markers.new(spec["name"], frame=i + 1); m.camera = o      # arrow keys flick through shots, no add-on
    return o


def setup_scene(scene, J):
    scene.unit_settings.system = "METRIC"; scene.unit_settings.length_unit = "METERS"
    r = scene.render; r.engine = "BLENDER_EEVEE"; r.film_transparent = False
    v = scene.view_settings; scene.display_settings.display_device = "sRGB"; v.view_transform = J.get("look", {}).get("view_transform", "AgX")
    try: v.look = J.get("look", {}).get("look", "AgX - Medium High Contrast")
    except TypeError: v.look = "None"
    v.exposure = J.get("look", {}).get("exposure", 0.0)
    w = scene.world or bpy.data.worlds.new("World"); scene.world = w
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = J.get("look", {}).get("ambient_nits", 0) / units.LM_PER_W


def build(J):
    """J: dict or path. Clears the file and builds everything. Returns {id: object}."""
    if isinstance(J, str): J = json.load(open(J))
    assert J["schema"] == SCHEMA and J.get("up", "y") == "y"
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    materials._cache.clear(); s = bpy.context.scene; s.name = "Room"; setup_scene(s, J); ids = {}
    room, furn, lights, subj, shots = (coll(n) for n in ("Room", "Furniture", "Lights", "Subject", "Shots"))
    build_shell(J["room"], room)
    for q in J.get("objects", []): build_object(q, furn, ids)
    for q in J.get("lights", []): build_light(q, lights, ids)
    if J.get("subject"):
        q = J["subject"]; o = subject.add_subject(q.get("height", 1.75), q.get("pose", "talking"), q.get("seat_h", .47), subj); place(o, q, {}); ids["subject"] = o
    for i, q in enumerate(J.get("shots", [])): ids["shot:" + q["name"]] = build_shot({"subject": J.get("subject"), **q}, shots, i)
    s.frame_start = 1; s.frame_end = max(1, len(J.get("shots", []))); s["rt_presets"] = json.dumps(J.get("light_presets", {})); s["rt_schema"] = SCHEMA; s["rt_room"] = json.dumps(J["room"])
    k = 0
    for o in s.objects:                      # one stable id per real thing for the object-index pass
        if o.type == "MESH": k += 1; o.pass_index = k
    cam = next((o for o in shots.objects), None)
    if cam: s.camera = cam; phone.apply_aspect(s, cam.data["rt_aspect"], 1920)
    if J.get("light_presets"): apply_preset(s, J.get("start_preset", next(iter(J["light_presets"]))))
    bpy.context.view_layer.update(); return ids
