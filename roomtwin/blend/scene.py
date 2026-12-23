"""room.json (y up, metres, the roomtwin metric frame) -> Blender scene (z up). The format is defined in roomtwin/spec.py; rooms/demo/room.json is an example.

    (x, y, z) -> (x, -z, y);  yaw about +y stays the same angle about +z;  size [w, h, d] stays width, height, depth.
    An object with yaw 0 faces +z in the room frame = -y in Blender = towards a front view, the convention of both.
"""
import inspect, json, math, os
import bpy
from mathutils import Matrix, Vector
from . import furniture, lamps, materials, phone, shell, subject, things, units
from .. import spec as spec_

SCHEMA = spec_.SCHEMA
MIRRORS = "Mirrors in the live view (untick for speed)"
CLUTTER = "Clutter (untick to tidy up)"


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


# ------------------------------------------------------------------------------------------------ objects

BUILDERS = {**furniture.BUILDERS, **things.BUILDERS}
COMMON = {"id", "name", "kind", "pos", "yaw_deg", "lean_deg", "roll_deg", "on", "stands_on", "points", "size", "sessions", "movable", "tidy", "tags", "boxes", "source", "sigma", "evidence", "note", "lumens", "cct", "owned", "desc", "seat_h", "model", "rows", "cols", "screen", "open", "absent", "sigma_lumens"}


def place(o, spec, by_id):
    """yaw as in room.json; lean_deg tips the top backwards (a board against a wall), roll_deg turns it to its right side (a tilted box)."""
    o.location = p_z(spec["pos"]); o.rotation_euler = (math.radians(-spec.get("lean_deg", 0)), math.radians(spec.get("roll_deg", 0)), math.radians(spec.get("yaw_deg", 0)))
    par = by_id.get(spec_.support(spec))
    if par:   # keep the world position, but follow the parent when it is moved
        bpy.context.view_layer.update(); mw = o.matrix_world.copy(); o.parent = par; o.matrix_parent_inverse = par.matrix_world.inverted(); o.matrix_world = mw
    o["rt_set"] = [*o.location, *o.rotation_euler]      # as it was measured: state.py sees by this what somebody has moved by hand


def local_points(spec):
    """Room-coordinate points -> (points around their middle, spec placed at that middle), so the object can be turned and moved."""
    P = [p_z(p) for p in spec.get("points", [])]; Q = P + [p_z(h["pos"]) for h in spec.get("heaps", [])]; c = sum(Q, Vector()) / len(Q); c.z = min(p.z for p in Q)
    return [p - c for p in P], c, {**spec, "pos": p_y(c), "yaw_deg": 0}


def build_object(spec, C, by_id, root=".", wall_mat=None):
    kind = spec["kind"]; fn = BUILDERS["mesh" if spec.get("mesh") else kind];      # "kind" says what it is; a measured "mesh" replaces the shape we would model for it
    known = inspect.signature(fn).parameters; kw = {k: v for k, v in spec.items() if k not in COMMON or k in known and k != "name"}
    for k in kw:
        if k not in known and k not in ("doors", "drawers"): print(f"BLEND {spec['id']}: {kind} has no option {k!r}; it knows {', '.join(q for q in known if q not in ('name', '_'))}")
    if "points" in spec or "heaps" in spec:
        kw["points"], c, spec = local_points(spec)
        if "heaps" in spec: kw["heaps"] = [(p_z(h["pos"]) - c, h.get("size", [.5, .06, .4]), h.get("bulbs", 45)) for h in spec["heaps"]]
    if "size" in known: kw["size"] = spec_.size_of(spec)
    if "root" in known: kw["root"] = root
    if "lean_deg" in known and "lean_deg" in spec: kw["lean_deg"] = spec["lean_deg"]; spec = {**spec, "lean_deg": 0}
    if kind in ("beam", "column") and "mat" not in kw: kw["mat"] = wall_mat
    o = fn(spec.get("name", spec["id"]), **kw)
    move_to(o, C); place(o, spec, by_id); o["rt_id"] = spec["id"]; o["rt_kind"] = kind; o["rt_role"] = "object"; o["rt_nits"] = float(spec.get("nits", 0))
    if kind in ("office_chair", "chair") or "chair" in spec["id"].lower() or "seat" in spec.get("tags", []): o["rt_seat"] = True
    mirror_probe(o)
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
    view = bpy.data.objects.get(fix.get("rt_outside", ""))
    if view:      # what is behind the glass is as bright as the light that comes through it; below dusk level the dark view shows instead
        nits = lm / math.pi / view["rt_area"]; day = nits > 3 * view["rt_view_nits"]; view.data.polygons[0].material_index = int(day); view.data.update()
        if day: m = view.data.materials[1]; next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = units.radiance(nits)
    if fix.type == "MESH":
        nits = max(lm / (math.pi * fix.get("rt_glow_m2", 1)), .3 if lm else 0)
        for m in fix.data.materials:
            if '"emitter"' not in m.get("rt_spec", "") or '"rt"' in m["rt_spec"]: continue
            e = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); e.inputs["Emission Color"].default_value = (*materials.cct(fix["rt_cct"]), 1); e.inputs["Emission Strength"].default_value = units.radiance(nits) * json.loads(m["rt_spec"]).get("dim", 1) if lm else 0


def mirror_probe(o):
    """EEVEE only reflects what the camera sees anyway, so a mirror stays blank in the live view. A plane probe on the glass renders the room once more from behind it.
    Cycles does not need it and ignores it. The probe must stand at least its clip distance (1 cm) in front of the glass, closer it silently does nothing."""
    slots = {i for i, m in enumerate(o.data.materials) if m and m.get("rt_spec", "").startswith('{"kind": "mirror"')}; P = [p for p in o.data.polygons if p.material_index in slots]
    if not P: return
    big = max(P, key=lambda p: (round(p.area, 4), -p.normal.y)); n = big.normal.copy()      # front and back of the glass are equally big: take the front
    if big.area < .02: return      # hand mirrors are not worth another render of the room
    V = [o.data.vertices[i].co for p in P if p.normal.dot(n) > .99 for i in p.vertices]; R = n.to_track_quat("Z", "Y").to_matrix(); Q = [R.transposed() @ v for v in V]; lo, hi = ([f(q[i] for q in Q) for i in range(3)] for f in (min, max))
    C = coll(MIRRORS); d = bpy.data.lightprobes.new(o.name + " reflection", "PLANE"); d.influence_distance = .05; d.clip_start = .01; q = bpy.data.objects.new(d.name, d); C.objects.link(q); q.parent = o
    q.matrix_local = Matrix.Translation(R @ Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + .012))) @ R.to_4x4() @ Matrix.Diagonal(((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, 1, 1)); q["rt_role"] = "helper"; q.hide_select = True


def twins(specs):
    """Pairs that are the same thing described twice: same place, same size. Their faces would flicker into each other."""
    L = [(o["id"], o["pos"], spec_.size_of(o)) for o in specs if o["kind"] not in ("cable", "string_lights", "note_grid") and not o.get("mesh")]
    return [(a, b) for i, (a, p, s) in enumerate(L) for b, q, t in L[i + 1:] if math.dist(p, q) < .03 and all(abs(x - y) < .15 * max(x, y) + .003 for x, y in zip(s, t))]


def middle(room): return [sum(t) / len(t) for t in zip(*room["polygon_xz"])]


def model_lamp(spec, n, s, k):
    """The body of a lamp with everything its shape decides noted on the mesh. -> (object, glowing m2, Blender lights)"""
    em = lambda **q: {"kind": "emitter", "nits": 1000 + k * .001, "kelvin": spec.get("cct", 5000), **q}    # its own material, so it can glow alone
    o, glow, L = lamps.BUILDERS[spec["kind"]](n, s, em)
    if spec["kind"] == "lamp" and "tilt_deg" in spec and spec.get("style", "disc") in ("disc", "arm"):      # its head is turned: the light leaves 4 cm in front of it
        a = math.radians(spec["tilt_deg"]); L = [(i, (loc[0], loc[1] - .04 * math.cos(a), loc[2] - .04 * math.sin(a)), (lamps.OUT[0] + a, 0, 0), *r) for i, loc, _, *r in L]
    m = o.data; m["rt_lamp"] = spec["id"]; m["rt_shape"] = _shape(spec); m["rt_glow_m2"] = glow; m["rt_lights"] = json.dumps([(tuple(loc), tuple(rot), props) for _, loc, rot, _, _, props in L]); m.use_fake_user = True
    return o, glow, L


def build_light(spec, C, by_id, views=(), middle=(0, 0)):
    k = spec["kind"]; n = spec.get("name", spec["id"]); s = dict(spec)
    if k == "fairy":
        s["_pts"], c, spec = local_points(spec); s["heaps"] = [{**h, "_at": p_z(h["pos"]) - c} for h in s.get("heaps", [])]; s["_middle"] = p_z((middle[0], 0, middle[1])) - c
    if k == "window":      # the opening this light shines through: the nearest view within 60 cm
        near = [(((o.matrix_world @ (sum((Vector(q) for q in o.bound_box), Vector()) / 8)) - p_z(spec["pos"])).length, o) for o in views if o.get("rt_role") == "outside" and "rt_area" in o]; d, view = min(near, key=lambda t: t[0], default=(9, None)); s["_outside"] = view = view if d < .6 else None
    o, glow, L = model_lamp(spec, n, s, len(bpy.data.materials))
    for name, loc, rot, share, typ, props in L: l = _light(f"{n} {name}", o, loc, rot, C, share, typ, **props); l.visible_glossy = k not in ("ring", "fairy")      # mirrors show the lamp itself, not the soft helper light around it: the catch-light in the eyes is a ring, a string of bulbs stays a string
    move_to(o, C); o.visible_diffuse = False     # the lamp body is only for looks: its light is the Blender light
    place(o, spec, by_id)
    if k == "window" and s["_outside"]: o["rt_outside"] = s["_outside"].name
    o["rt_id"] = spec["id"]; o["rt_kind"] = k; o["rt_role"] = "fixture"; o["rt_glow_m2"] = glow; o["rt_movable"] = spec.get("movable", k in ("ring", "lamp", "panel"))
    set_light(o, spec.get("lumens", 800), spec.get("cct", 5000), spec_.lit(spec)); by_id[spec["id"]] = o; return o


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


def glow(scene, on):
    """Even light from everywhere, as bright as the average bounce."""
    bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"); L, c = bounce_nits(scene); bg.inputs[0].default_value = (*c, 1); bg.inputs[1].default_value = units.radiance(L) if on else 0.0


def set_ambient(scene, on=True):
    """Bounced light for EEVEE: what was measured for this light set-up (bounce.py), else an even glow. Cycles works it out by itself (on = False)."""
    from . import bounce
    glow(scene, not bounce.use(scene, on) and on)
    for o in scene.objects:      # the bulbs of fairy lights: their shadows cost the live view a tenth of its speed and nobody can see them
        if o.type == "LIGHT" and o.data.type == "POINT" and o.data.energy * units.LM_PER_W < 15: o.data.use_shadow = not on


# ------------------------------------------------------------------------------------------------ moving things for a while

def world(o):
    """Where an object stands, worked out from its own numbers: right at once, also for hidden things and before Blender has updated the scene."""
    return (world(o.parent) @ o.matrix_parent_inverse if o.parent else Matrix()) @ o.matrix_basis


def move(o, pos=None, yaw_deg=None, by="shot", upright=False):
    """Stand somewhere else until put_back. pos and yaw_deg as in room.json; what stands on it comes along. upright: a lean or a slant that was measured at the old place is gone."""
    if "rt_home" not in o: o["rt_home"] = [*o.location, *o.rotation_euler]; o["rt_by"] = by
    M = world(o); e = M.to_euler(); at = p_z(pos) if pos is not None else M.translation; e.z = math.radians(yaw_deg) if yaw_deg is not None else e.z; e.x, e.y = (0, 0) if upright else e[:2]
    if o.parent: M = (world(o.parent) @ o.matrix_parent_inverse).inverted() @ Matrix.LocRotScale(at, e, None); at, e = M.translation, M.to_euler()
    o.location = at; o.rotation_euler = e


def gone(o): return o.get("rt_gone", False) or bool(o.parent) and gone(o.parent)


def hide(o, on):
    """Carry a thing out of the room with everything that stands on it, or bring it back. Lights that are switched off stay dark."""
    for q in (o, *o.children_recursive): q.hide_render = q.hide_viewport = on or gone(q) or q.type == "LIGHT" and q.data.energy <= 0


def take_away(o): o["rt_gone"] = True; hide(o, True)


def put_back(scene, by=None):
    """Everything back to where it was before a shot or a light set-up moved it. What the owner moved by hand stays: it was never noted as moved."""
    for o in scene.objects:
        if "rt_home" in o and by in (None, o["rt_by"]): h = o["rt_home"]; o.location = h[:3]; o.rotation_euler = h[3:]; del o["rt_home"], o["rt_by"]
        if by is None and o.get("rt_gone"): del o["rt_gone"]; hide(o, False)


# ------------------------------------------------------------------------------------------------ light set-ups

def _shape(s): return json.dumps([s.get("size"), s.get("tilt_deg")])      # what a preset can change that a lamp is modelled from: height of the stand, tilt


def shape_lamp(o, s):
    """Height of the stand and tilt of lamp `o` as in the spec `s`. Each shape is modelled once and kept as a mesh in the file, so that switching costs nothing."""
    if o.data.get("rt_shape") == _shape(s) or s["kind"] not in ("ring", "lamp", "panel"): return
    me = next((m for m in bpy.data.meshes if m.get("rt_lamp") == s["id"] and m.get("rt_shape") == _shape(s)), None)
    if not me: t, glow, L = model_lamp(s, s.get("name", s["id"]), dict(s), len(bpy.data.materials)); me = t.data; bpy.data.objects.remove(t)
    o.data = me; o["rt_glow_m2"] = me["rt_glow_m2"]
    for c, (loc, rot, props) in zip([c for c in o.children if c.type == "LIGHT"], json.loads(me["rt_lights"])):
        c.location = loc; c.rotation_euler = rot; [setattr(c.data, k, v) for k, v in props.items()]


def set_screen(o, nits):
    """Brightness of a monitor or laptop. The screen is one material slot; a dark one and a lit one are different materials."""
    for i, m in enumerate(o.data.materials):
        q = json.loads(m.get("rt_spec", "{}")) if m else {}
        if q.get("kind") == "screen" and q.get("nits", 0) != nits: o.data.materials[i] = materials.make({**q, "nits": nits})


def fixtures(scene): return {(o["rt_id"], o["rt_kind"]): o for o in scene.objects if o.get("rt_role") == "fixture"}


def apply_preset(scene, name):
    """Bring lamps and screens into the state spec.with_preset describes. A lamp that exists in this preset only is built when it is first needed (build() does that ahead)."""
    P = json.loads(scene["rt_presets"])[name]; q = P.get("lights", {}); put_back(scene, "light"); fx = fixtures(scene); ob = {o["rt_id"]: o for o in scene.objects if o.get("rt_role") == "object"}
    K = spec_.with_preset({"lights": json.loads(scene["rt_lights"]), "objects": [{"id": i} for i in ob]}, P)
    for s in K["lights"]:
        o = fx.pop((s["id"], s["kind"]), None) or build_light(s, coll("Lights"), {}, [v for v in scene.objects if v.get("rt_role") == "outside"], middle(json.loads(scene["rt_room"])))
        shape_lamp(o, s); set_light(o, s.get("lumens", 800), s.get("cct", 5000), s["on"]); hide(o, False)
        if "pos" in q.get(s["id"], {}) or any(a["id"] == s["id"] for a in P.get("add", [])): move(o, s["pos"], s.get("yaw_deg", 0), "light", True)
    for o in fx.values(): set_light(o, on=False); hide(o, True)
    for i, o in ob.items():
        if o["rt_kind"] in ("monitor", "laptop"): set_screen(o, next(k for k in K["objects"] if k["id"] == i)["nits"] if i in q else o.get("rt_nits", 0.))
    v = scene.view_settings; v.exposure = P.get("exposure", v.exposure)
    if "wb" in P: v.use_white_balance = True; v.white_balance_temperature = P["wb"]; v.white_balance_tint = P.get("tint", 0 if P["wb"] < 5000 else 5)
    scene["rt_preset"] = name; set_ambient(scene, scene.render.engine != "CYCLES")


# ------------------------------------------------------------------------------------------------ shots

def person(): return bpy.data.objects.get("Subject")


def show_person(scene, on):
    """The person in the room, or the room as it is. A hidden one moves nothing: the chair stays where it was measured."""
    p = person()
    if p: hide(p, not on); bring_chair(scene)


def bring_chair(scene, seat=None):
    """Seated: the chair belongs under the person, unless they sit much lower than a chair (bean bag, mattress). seat = what they sit on, when known: an id, or "desk" for whatever chair stands there."""
    p = person(); chairs = [o for o in scene.objects if o.get("rt_seat") and (seat in (None, "desk") or o["rt_id"] == seat)]
    if p and not p.hide_render and chairs and p.data.get("rt_pose") != "standing" and p.data.get("rt_seat_h", .45) > .36:
        if chairs[0].get("rt_gone"): del chairs[0]["rt_gone"]; hide(chairs[0], False)      # the shot had carried it out, but nobody sits on air
        move(chairs[0], p_y(world(p).translation), math.degrees(p.rotation_euler.z))


def leave_chair(scene):
    """Somebody stands up: the chair goes back to its place."""
    for o in scene.objects:
        if o.get("rt_seat") and "rt_home" in o: h = o["rt_home"]; o.location = h[:3]; o.rotation_euler = h[3:]; del o["rt_home"], o["rt_by"]


def aim(o, target, roll=0.0):
    q = (Vector(target) - o.location).to_track_quat("-Z", "Y"); o.rotation_mode = "XYZ"; o.rotation_euler = q.to_euler()
    if roll: o.rotation_euler.rotate_axis("Z", math.radians(roll))


NOTES = ("rt_preset", "rt_exposure", "rt_subject", "rt_changes", "rt_shot", "rt_score", "rt_why", "rt_note")      # what a shot keeps on its camera


def changes(q):
    """What has to be moved or carried out for a shot: its "moves" (the chair) and its "dress" (everything else) as one list."""
    return [{"id": i, "do": "take_away"} if m.get("absent") else {"id": i, "do": "move", **m} for i, m in (q.get("moves") or {}).items()] + list(q.get("dress") or [])


def place_shot(o, spec):
    """The camera where the shot wants it, whoever has moved it since."""
    lens = spec.get("lens", "1x"); phone.apply(o.data, lens if isinstance(lens, str) else "1x", spec.get("mode", "video"), spec.get("aspect", "16:9")); o.location = p_z(spec["pos"]); aim(o, p_z(spec["look_at"]), spec.get("roll_deg", 0)); o.data.dof.focus_distance = (p_z(spec["look_at"]) - o.location).length
    if not isinstance(lens, str): o.data.lens = lens


def build_shot(spec, C, i):
    """A camera that knows its shot. rt_shot is the entry of room.json as it came (idea, steps, dress, scores ...); the other notes are what stage.show needs."""
    c = bpy.data.cameras.new(spec["name"]); o = bpy.data.objects.new(spec["name"], c); C.objects.link(o); place_shot(o, spec); c.show_passepartout = True; c.passepartout_alpha = .85; c.show_composition_thirds = True; c.composition_guide_color = (1, 1, 1, .55); c.show_name = True; c.display_size = .18
    c.dof.use_dof = spec.get("dof", True); o["rt_role"] = "shot"; o["rt_preset"] = spec.get("preset") or ""; o["rt_note"] = spec.get("note", ""); o["rt_score"] = float(spec.get("score", -1)); o["rt_subject"] = json.dumps(spec.get("subject"))
    if spec.get("exposure") is not None: o["rt_exposure"] = float(spec["exposure"])
    if changes(spec): o["rt_changes"] = json.dumps(changes(spec))
    o["rt_shot"] = json.dumps(spec); o["rt_why"] = "\n".join(spec.get("why", []) + [f"Better: {t}" for t in spec.get("fix", [])] + [t for t in [spec.get("but")] if t])
    m = bpy.context.scene.timeline_markers.new(spec["name"], frame=i + 1); m.camera = o      # arrow keys flick through shots, no add-on
    return o


def overview(J):
    """A first view for rooms that have no shots yet: from the farthest corner across the room."""
    P = J["room"]["polygon_xz"]; c = [sum(p[i] for p in P) / len(P) for i in (0, 1)]; v = max(P, key=lambda p: math.dist(p, c)); at = lambda k, y: [c[0] + k * (v[0] - c[0]), y, c[1] + k * (v[1] - c[1])]
    return {"name": "Overview", "pos": at(.8, 1.6), "look_at": at(-.4, .8), "lens": "0.5x", "aspect": "16:9"}


def build_photo_cameras(cams, C):
    """The calibrated phone photos as cameras (cams.json: OpenCV, metric, y up; X_cam = R X + t), to lay a render over each photo."""
    for q in json.load(open(cams)) if isinstance(cams, str) else cams:
        c = bpy.data.cameras.new(q["name"]); o = bpy.data.objects.new(q["name"], c); C.objects.link(o); K, w, h = q["K"], q["width"], q["height"]; long = max(w, h)
        R = Matrix(q["R"]); eye = -(R.transposed() @ Vector(q["t"])); B = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))                    # room -> Blender axes
        o.matrix_world = Matrix.Translation(B @ eye) @ (B @ R.transposed() @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))).to_4x4()      # OpenCV looks along +z with y down, Blender along -z with y up
        c.sensor_fit = "AUTO"; c.sensor_width = 36; c.lens = K[0][0] * 36 / long; c.shift_x = (w / 2 - K[0][2]) / long; c.shift_y = (K[1][2] - h / 2) / long; c.clip_start = .05; c.display_size = .12; o["rt_role"] = "photo"; o["rt_w"] = w; o["rt_h"] = h


def find_layer(q, name):
    if q.name == name: return q
    return next((r for r in (find_layer(c, name) for c in q.children) if r), None)


def set_tidy(scene, tidy=True):
    """Hide (or show again) everything that ten minutes of tidying would remove. The same as the tick box of the collection "Clutter" in the outliner."""
    q = find_layer(scene.view_layers[0].layer_collection, CLUTTER)
    if q: q.exclude = tidy; scene.view_layers[0].update()
    scene["rt_tidy"] = bool(tidy)


def setup_scene(scene, J):
    scene.unit_settings.system = "METRIC"; scene.unit_settings.length_unit = "METERS"
    r = scene.render; r.engine = "BLENDER_EEVEE"; r.film_transparent = False; r.hair_type = "STRIP"      # hairs as thin as they are; the default draws each at least a pixel wide
    v = scene.view_settings; scene.display_settings.display_device = "sRGB"; v.view_transform = J.get("look", {}).get("view_transform", "Filmic")      # closer to this project's phone photos than AgX on every photo tried: AgX turns wood salmon and yellow paper white
    try: v.look = J.get("look", {}).get("look", "Medium High Contrast")
    except TypeError: v.look = "None"
    v.exposure = J.get("look", {}).get("exposure", 0.0)
    w = scene.world or bpy.data.worlds.new("World"); scene.world = w
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = J.get("look", {}).get("ambient_nits", 0) / units.LM_PER_W


def build(J, session=None, tidy=False, cams=None, root=None):
    """J: dict or path. Clears the file and builds everything. Returns {id: object}.

    session  "A" / "B": movable things where they stood in that photo session (spec.for_session)
    tidy     hide what is marked "tidy": "remove"; it stays in the collection "Clutter", one click away
    cams     cams.json (path or list): adds the hidden collection "Photo cameras"
    root     folder that mesh paths are relative to (default: where room.json lies)"""
    if isinstance(J, str): root = root or os.path.dirname(os.path.abspath(J)); J = json.load(open(J))
    bad = spec_.validate(J)
    if bad: raise ValueError("; ".join(bad[:8]))
    J = spec_.for_session(J, session); bpy.ops.wm.read_factory_settings(use_empty=False)
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    materials._cache.clear(); s = bpy.context.scene; s.name = "Room"; setup_scene(s, J); ids = {}
    room, furn, mess, lights, subj, shots = (coll(n) for n in ("Room", "Furniture", CLUTTER, "Lights", "Subject", "Shots"))
    views = shell.build(J["room"], room); by = {q["id"]: q for q in J["objects"] + J["lights"]}; bpy.context.view_layer.update()

    def goes(q): return q.get("tidy") == "remove" or spec_.support(q) in by and goes(by[spec_.support(q)])      # things on a removed thing go with it
    for a, b in twins(J["objects"]): print(f"BLEND {a} and {b} have the same size and place: the same thing twice?")
    # what stands on something is placed after it
    todo = list(J["objects"]) + list(J["lights"]); done = set()
    while todo:
        ready = [q for q in todo if spec_.support(q) is None or spec_.support(q) in done]
        for q in ready or todo:
            if "lumens" in q: build_light(q, mess if goes(q) else lights, ids, views, middle(J["room"]))
            else: build_object(q, mess if goes(q) else furn, ids, root or ".", J["room"].get("wall_mat"))
            done.add(q["id"])
        todo = [q for q in todo if q["id"] not in done]
    if J.get("subject"):
        q = J["subject"]; o = subject.add_subject(q.get("height", 1.75), q.get("pose", "talking"), q.get("seat_h", .47), subj); place(o, q, {}); ids["subject"] = o
        if q.get("hidden"): show_person(s, False)
    J["shots"] = spec_.in_order(J.get("shots") or [overview(J)])
    for i, q in enumerate(J["shots"]): ids["shot:" + q["name"]] = build_shot({"subject": None if (J.get("subject") or {}).get("hidden") else J.get("subject"), **q}, shots, i)
    if cams: c = coll("Photo cameras"); build_photo_cameras(cams, c); find_layer(bpy.context.view_layer.layer_collection, c.name).hide_viewport = True
    s.frame_start = 1; s.frame_end = len(J["shots"]); s["rt_presets"] = json.dumps(J.get("light_presets", {})); s["rt_lights"] = json.dumps(J["lights"]); s["rt_json"] = json.dumps({k: v for k, v in J.items() if k not in ("shots", "light_presets")}); s["rt_schema"] = SCHEMA; s["rt_room"] = json.dumps(J["room"])
    cam = next((o for o in shots.objects), None)
    if cam: s.camera = cam; phone.apply_aspect(s, cam.data["rt_aspect"], 1920)
    first = J.get("start_preset") if J.get("start_preset") in J.get("light_presets", {}) else next(iter(J.get("light_presets", {})), None)
    for n in [n for n in J.get("light_presets", {}) if n != first] + [first] * bool(first): apply_preset(s, n)      # going through all of them models every lamp any of them needs
    if not first: set_ambient(s)
    k = 0
    for o in s.objects:                      # one stable id per real thing for the object-index pass
        if o.type == "MESH" and not o.get("rt_part"): k += 1; o.pass_index = k
    for o in person().children_recursive if person() else (): o.pass_index = person().pass_index
    set_tidy(s, tidy); bpy.context.view_layer.update(); return ids
