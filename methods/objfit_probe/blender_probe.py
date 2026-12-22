"""Research probe (not the product builder): assemble fitted boxes + CC0 chair/fan + cloth-simulated clothes and render from photo poses.

    Blender -b --factory-startup -P methods/objfit_probe/blender_probe.py -- --out DIR [--ph DIR_WITH_POLYHAVEN_GLTF] [--gen chair.glb] [--views 7281,7282] [--norender]
"""
import argparse, json, math, sys, time
from pathlib import Path
import bpy, bmesh
from mathutils import Matrix, Vector
import random

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--ph"); ap.add_argument("--views", default="7281,7282")
ap.add_argument("--norender", action="store_true"); ap.add_argument("--samples", type=int, default=48); ap.add_argument("--size", type=int, default=1024)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:]); ROOT = Path(__file__).resolve().parents[2]; OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
FIT = {k: v["params"] for k, v in json.load(open(ROOT / "methods/objfit_probe/fit_result.json")).items()}
SHELL = json.load(open(ROOT / "outputs/room1/best/shell/shell.json")); CAMS = {c["name"][4:]: c for c in json.load(open(ROOT / "outputs/room1/best/cams.json"))}
M = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))            # metric (y up) -> Blender (z up)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; T0 = time.time()


def mat(name, rgb, rough=.6, metal=0, bump=0, bscale=60, noise=0, nscale=8, emit=0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*rgb, 1); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal
    if emit: p.inputs["Emission Color"].default_value = (*rgb, 1); p.inputs["Emission Strength"].default_value = emit
    if noise:
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = nscale; r = nt.nodes.new("ShaderNodeMix"); r.data_type = "RGBA"
        c = [s for s in r.inputs if s.type == "RGBA"]; c[0].default_value = (*[x * (1 - noise) for x in rgb], 1); c[1].default_value = (*[min(1, x * (1 + noise)) for x in rgb], 1)
        nt.links.new(n.outputs[0], r.inputs[0]); nt.links.new(next(o for o in r.outputs if o.type == "RGBA"), p.inputs["Base Color"])
    if bump:
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = bscale; b = nt.nodes.new("ShaderNodeBump"); b.inputs["Strength"].default_value = bump; b.inputs["Distance"].default_value = .01
        nt.links.new(n.outputs[0], b.inputs["Height"]); nt.links.new(b.outputs[0], p.inputs["Normal"])
    return m


def wood(name, dark, light, plank=None, rough=.35):
    """Procedural wood: stretched noise grain in object space, optional brick-texture planks (length along object x)."""
    m = mat(name, light, rough); nt = m.node_tree; p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); L = nt.links.new
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.2, 14, 14); L(tc.outputs["Object"], mp.inputs[0])
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 2.2; n.inputs["Detail"].default_value = 8; n.inputs["Distortion"].default_value = .6
    r = nt.nodes.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].color = (*dark, 1); r.color_ramp.elements[1].color = (*light, 1); r.color_ramp.elements[0].position = .32; r.color_ramp.elements[1].position = .68
    L(n.outputs[0], r.inputs[0]); col = r.outputs[0]
    if plank:
        b = nt.nodes.new("ShaderNodeTexBrick"); b.inputs["Scale"].default_value = 1; b.inputs["Brick Width"].default_value = plank[0]; b.inputs["Row Height"].default_value = plank[1]; b.inputs["Mortar Size"].default_value = .0015
        b.inputs["Color1"].default_value = (.75, .75, .75, 1); b.inputs["Color2"].default_value = (1.15, 1.1, 1.05, 1); b.inputs["Mortar"].default_value = (.12, .1, .08, 1); L(tc.outputs["Object"], b.inputs["Vector"])
        x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1; c = [s for s in x.inputs if s.type == "RGBA"]
        L(col, c[0]); L(b.outputs[0], c[1]); col = next(o for o in x.outputs if o.type == "RGBA")
        sep = nt.nodes.new("ShaderNodeVectorMath"); sep.operation = "ADD"; L(mp.outputs[0], sep.inputs[0]); L(b.outputs[0], sep.inputs[1]); L(sep.outputs[0], n.inputs["Vector"])
    else: L(mp.outputs[0], n.inputs["Vector"])
    L(col, p.inputs["Base Color"]); return m


def link(o, m=None, smooth=False):
    if o.name not in sc.collection.objects: sc.collection.objects.link(o)
    if m: o.data.materials.clear(); o.data.materials.append(m)
    if smooth: o.data.shade_smooth()
    return o


def frame(p):   # object frame: local x = width, local -y = front, z up
    return Matrix.Translation((p["x"], -p["z"], p.get("y", 0))) @ Matrix.Rotation(p["yaw"], 4, "Z")


def boxm(name, F, lo, hi, m, bevel=.004, seg=2):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = link(bpy.data.objects.new(name, me), m)
    s = [h - l for l, h in zip(lo, hi)]; me.transform(Matrix.Diagonal((*s, 1))); me.transform(Matrix.Translation([(l + h) / 2 for l, h in zip(lo, hi)])); o.matrix_world = F
    if bevel: b = o.modifiers.new("bevel", "BEVEL"); b.width = min(bevel, min(s) * .45); b.segments = seg; b.limit_method = "ANGLE"; o.data.shade_smooth(); o.modifiers.new("wn", "WEIGHTED_NORMAL")
    return o


def tube(name, pts, r, m, cyclic=False):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 4; s = cu.splines.new("POLY"); s.points.add(len(pts) - 1)
    for q, x in zip(s.points, pts): q.co = (*x, 1)
    s.use_cyclic_u = cyclic; o = bpy.data.objects.new(name, cu); sc.collection.objects.link(o); cu.materials.append(m); return o


B = lambda v: M @ Vector(v)
wall, ceil = mat("wall_paint", (.78, .74, .67), .85, bump=.12, bscale=25), mat("ceiling_paint", (.8, .78, .74), .9)
floor = wood("floor_laminate", (.10, .035, .012), (.36, .15, .05), plank=(1.2, .19), rough=.28); desk_w = wood("walnut_laminate", (.045, .018, .010), (.17, .075, .04), rough=.35)
black = mat("black_laminate", (.012, .011, .011), .38, bump=.05); blackp = mat("black_plastic", (.012, .012, .013), .35); metal = mat("brushed_steel", (.6, .6, .6), .3, 1); glass = mat("mirror", (.9, .9, .9), .02, 1)
teal = mat("teal_abs", (.012, .115, .15), .35, bump=.15, bscale=120); skirt = wood("skirting", (.06, .025, .012), (.16, .07, .035)); stripes = mat("striped_laminate", (.05, .05, .055), .5)
# --- shell
poly = [B((x, 0, z)) for x, z in SHELL["polygon_xz"]]; H = SHELL["H"]; C = sum(poly, Vector()) / len(poly)
for nm, z, m in (("floor", 0, floor), ("ceiling", H, ceil)):
    me = bpy.data.meshes.new(nm); me.from_pydata([(p.x, p.y, z) for p in poly], [], [list(range(len(poly)))]); link(bpy.data.objects.new(nm, me), m)
door = SHELL["openings"][0]
for i, w in enumerate(SHELL["walls"]):
    A3, B3, n3 = B(w["A3"]), B(w["B3"]), B(w["n3"]); L = w["length_m"]; F = Matrix.Translation(A3) @ Matrix((( *((B3 - A3).normalized()), ), (*n3,), (0, 0, 1))).transposed().to_4x4()
    spans = [(0, L, 0, H)] if i != door["wall"] else [(0, door["s0"], 0, H), (door["s1"], L, 0, H), (door["s0"], door["s1"], door["y1_model"], H)]
    if i == 5: spans = [(0, .08, 0, H), (1.17, L, 0, H), (.08, 1.17, 2.46, H)]
    for j, (s0, s1, y0, y1) in enumerate(spans):
        boxm(f"wall{i}_{j}", F, (s0, -.1, y0), (s1, 0, y1), wall, 0)
        if y0 == 0: boxm(f"skirting{i}_{j}", F, (s0, 0, 0), (s1, .012, .09), skirt, .003)
    if i == 2: boxm("beam", F, (0, 0, 2.475), (L, .09, H), wall, .004)
    if i == 5:   # glazed balcony door: frame + night glass + rod + curtain
        fr = mat("cream_paint", (.62, .57, .47), .45); g = mat("night_glass", (.02, .02, .03), .05)
        boxm("window_glass", F, (.08, -.06, 0), (1.17, -.05, 2.46), g, 0)
        for x0, x1, y0, y1 in ((.08, .15, 0, 2.46), (1.10, 1.17, 0, 2.46), (.08, 1.17, 2.39, 2.46), (.08, 1.17, 2.0, 2.07), (.08, 1.17, .93, 1.0), (.08, 1.17, 0, .08), (.78, .85, 0, 2.0)): boxm("window_frame", F, (x0, -.05, y0), (x1, .0, y1), fr, .004)
        tube("curtain_rod", [F @ Vector((.05, .07, 2.595)), F @ Vector((1.33, .07, 2.595))], .012, metal)
        for k, (x0, x1, col) in enumerate(((.62, .82, (.16, .008, .018)), (.82, 1.0, (.018, .012, .010)))):
            bm = bmesh.new(); nx, nz = 90, 30; vs = [[bm.verts.new(((x0 + (x1 - x0) * u / nx) , .07 + .035 * math.sin(u / nx * math.pi * 7 + k) * (.75 + .25 * math.sin(v / nz * 3 + u * .05)), .47 + 2.13 * v / nz)) for u in range(nx + 1)] for v in range(nz + 1)]
            for v in range(nz):
                for u in range(nx): bm.faces.new((vs[v][u], vs[v][u + 1], vs[v + 1][u + 1], vs[v + 1][u]))
            me = bpy.data.meshes.new("curtain"); bm.to_mesh(me); bm.free(); o = link(bpy.data.objects.new("curtain", me), mat("curtain", col, .75, bump=.1, bscale=400), True); o.matrix_world = F
# --- wardrobe
p = FIT["wardrobe"]; F = frame(p); w, d, h = p["w"], p["d"], p["h"]; hw, f = w / 2, -d / 2
boxm("wardrobe_carcass", F, (-hw + .01, f + .02, .05), (hw - .01, d / 2, h - .04), black); boxm("wardrobe_top", F, (-hw, f - .012, h - .04), (hw, d / 2, h), black, .006); boxm("wardrobe_plinth", F, (-hw + .02, f + .03, 0), (hw - .02, d / 2, .05), black)
boxm("door_L", F, (-hw + .012, f, .25), (-.004, f + .02, h - .045), black); boxm("door_R", F, (.004, f, .25), (hw - .012, f + .02, h - .045), black); boxm("drawer", F, (-hw + .012, f, .055), (hw - .012, f + .02, .243), black)
boxm("mirror", F, (p["mx0"] - hw, f - .004, p["my0"]), (p["mx1"] - hw, f + .001, p["my1"]), glass, .001)
for x in (-.045, .045): tube("handle", [F @ Vector((x, f - .03, z)) for z in (1.0, 1.17)], .006, metal)
tube("handle", [F @ Vector((x, f - .03, .17)) for x in (-.05, .05)], .006, metal)
# --- desk + folding side table
p = FIT["desk"]; F = frame(p); hw, f, h, t, iw = p["w"] / 2, -p["d"] / 2, p["h"], p["t"], p["in"]
boxm("desk_top", F, (-hw, f, h - t), (hw, -f, h), desk_w, .012, 3); x0 = hw - iw - p["pw"]; boxm("desk_pedestal", F, (x0, f + iw + .02, .04), (hw - iw, -f - iw, h - t), desk_w)
boxm("desk_drawer", F, (x0 + .006, f + iw, h - t - .19), (hw - iw - .006, f + iw + .02, h - t - .02), desk_w); boxm("desk_door", F, (x0 + .006, f + iw, .06), (hw - iw - .006, f + iw + .02, h - t - .2), desk_w); boxm("desk_side", F, (-hw + .02, f + iw + .1, 0), (-hw + .045, -f - iw, h - t), desk_w)
tube("desk_handle", [F @ Vector((x0 + p["pw"] / 2 + x, f + iw - .025, h - t - .1)) for x in (-.05, .05)], .005, metal)
F2 = Matrix.Translation((-1.31, 1.33, 0)); boxm("side_table_top", F2, (-.27, -.4, .715), (.28, .42, .745), desk_w, .006)
for y in (-.3, .3): tube("side_leg", [F2 @ Vector((-.22, y, 0)), F2 @ Vector((.22, y, .715))], .011, metal); tube("side_leg", [F2 @ Vector((.22, y, 0)), F2 @ Vector((-.22, y, .715))], .011, metal)
# --- monitor, suitcase, floor table, mattress
p = FIT["monitor"]; F = frame(p); boxm("monitor", F, (-p["w"] / 2, -.01, 0), (p["w"] / 2, .025, p["h"]), blackp, .004); boxm("monitor_screen", F, (-p["w"] / 2 + .008, -.0115, .018), (p["w"] / 2 - .008, -.009, p["h"] - .008), mat("screen", (.004, .004, .005), .12), 0)
p = FIT["suitcase"]; F = frame(p); boxm("suitcase_lower", F, (-p["w"] / 2, -p["d"] / 2, .02), (p["w"] / 2, p["d"] / 2, .13), teal, .045, 5); boxm("suitcase_upper", F, (-p["w"] / 2, -p["d"] / 2, .145), (p["w"] / 2, p["d"] / 2, p["h"]), teal, .045, 5); boxm("suitcase_zip", F, (-p["w"] / 2 + .02, -p["d"] / 2 + .02, .12), (p["w"] / 2 - .02, p["d"] / 2 - .02, .16), blackp)
p = FIT["floor_table"]; F = frame(p); boxm("floor_table_top", F, (-p["w"] / 2, -p["d"] / 2, p["h"] - .015), (p["w"] / 2, p["d"] / 2, p["h"]), stripes, .007); pink = mat("lilac_paint", (.55, .42, .55), .4)
for s in (-1, 1): e = s * p["d"] / 2 * .7; tube("floor_table_leg", [F @ Vector(v) for v in ((-.15, e * .8, p["h"] - .015), (-.15, e * 1.2, .01), (.15, e * 1.2, .01), (.15, e * .8, p["h"] - .015))], .008, pink)
boxm("mattress", Matrix.Translation((1.69, .72, 0)), (-.48, -.98, 0), (.49, .98, .09), mat("mattress_check", (.05, .08, .17), .9, bump=.2), .04, 5)
# --- ring light (triangulated: ring centre, pole top, hub)
rc, hub = B((.33, 1.60, -1.40)), B((.31, .36, -1.54)); tube("stand_pole", [hub, B((.34, 1.48, -1.5))], .011, blackp)
R = Matrix.Translation(rc) @ Matrix.Rotation(math.radians(28), 4, "X"); tube("ring_light", [R @ Vector((.15 * math.cos(t / 48 * math.tau), .15 * math.sin(t / 48 * math.tau), 0)) for t in range(48)], .02, mat("diffuser", (.7, .7, .7), .5), True)
for k in range(3): an = k / 3 * math.tau + .5; tube("stand_leg", [hub, Vector((hub.x + .3 * math.cos(an), hub.y + .3 * math.sin(an), .01))], .009, blackp)
# --- CC0 models scaled to measurements
def load_ph(name, F, scale, m=None):
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=str(Path(a.ph) / name / f"{name}.gltf")); new = [o for o in bpy.data.objects if o not in before]
    e = bpy.data.objects.new(name, None); sc.collection.objects.link(e)
    for o in new:
        if not o.parent: o.parent = e
        if m and o.type == "MESH": o.data.materials.clear(); o.data.materials.append(m)
    e.matrix_world = F @ Matrix.Diagonal((*scale, 1)); return e
if a.ph:
    cushion = mat("cushion", (.05, .085, .105), .9, bump=.3, bscale=90)
    yaw = math.atan2(.16, .386)         # sitter faces the desk, turned ~22 deg (back feet -> front feet)
    F = Matrix.Translation((-.50, .95, 0)) @ Matrix.Rotation(math.pi - yaw, 4, "Z"); load_ph("plastic_monobloc_chair_01", F, (.95, .9, .995), mat("brown_plastic", (.032, .020, .015), .38, bump=.05))
    for k in (0, 1): boxm("cushion", F, (-.2, -.2, .43 + k * .045), (.2, .2, .475 + k * .045), cushion, .02, 4)
    load_ph("ceiling_fan", Matrix.Translation((.45, .15, H)) @ Matrix.Rotation(.6, 4, "Z"), (.75, .75, .9))
# --- bean bag: squashed blob fitted to contact points; clothes = cloth sheets dropped on it
bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1); me = bpy.data.meshes.new("beanbag"); 
for v in bm.verts:
    z = v.co.z; r = 1 if z > 0 else (1 - (-z) ** 3 * .25); v.co = Vector((v.co.x * r * .55, v.co.y * r * .46, max(-.24, z * (.30 if z > 0 else .30))))
bm.to_mesh(me); bm.free(); bean = link(bpy.data.objects.new("beanbag", me), mat("black_leatherette", (.008, .008, .009), .28, bump=.25, bscale=14), True); bean.location = (-1.36, -.80, .24); bean.rotation_euler = (0, 0, .1)
col = bean.modifiers.new("Collision", "COLLISION"); bean.collision.thickness_outer = .012; bean.collision.cloth_friction = 25
fl = bpy.data.objects["floor"]; fl.modifiers.new("Collision", "COLLISION"); fl.collision.thickness_outer = .01; fl.collision.cloth_friction = 25
for i in (4,):
    o = bpy.data.objects[f"wall{i}_1"]; o.modifiers.new("Collision", "COLLISION")
random.seed(3); cols = [("denim", (.10, .15, .24)), ("royal_blue", (.01, .03, .30)), ("teal_cloth", (.02, .10, .14)), ("grey_tee", (.05, .05, .055)), ("black_tee", (.01, .01, .011)), ("yellow_cloth", (.55, .42, .13)), ("orange_cloth", (.55, .22, .02)), ("cream_cloth", (.5, .42, .33))]
# One joined mesh + self-collision: separate cloth objects that also collide with each other make a dependency cycle.
bm = bmesh.new(); mats = []
for i, (nm, c) in enumerate(cols):
    s = (.62, .5) if i < 5 else (.38, .3); mats.append(mat(nm, c, .9, bump=.15, bscale=500)); X = Matrix.Translation((-1.36 + random.uniform(-.28, .3), -.80 + random.uniform(-.2, .16), .66 + i * .06)) @ Matrix.Rotation(random.uniform(0, 6), 4, "Z") @ Matrix.Rotation(random.uniform(-.25, .25), 4, "X")
    nx, ny = 40, 32; V = [[bm.verts.new(X @ Vector((s[0] * (u / nx - .5), s[1] * (v / ny - .5), .012 * math.sin(u * .45 + i) * math.cos(v * .4 + 2 * i)))) for u in range(nx + 1)] for v in range(ny + 1)]
    for v in range(ny):
        for u in range(nx): bm.faces.new((V[v][u], V[v][u + 1], V[v + 1][u + 1], V[v + 1][u])).material_index = i
me = bpy.data.meshes.new("clothes_pile"); bm.to_mesh(me); bm.free(); pile = bpy.data.objects.new("clothes_pile", me); sc.collection.objects.link(pile); [me.materials.append(m) for m in mats]; me.shade_smooth()
k = pile.modifiers.new("Cloth", "CLOTH"); k.settings.quality = 7; k.settings.mass = .2; k.settings.bending_stiffness = .15; k.settings.tension_stiffness = k.settings.compression_stiffness = 10
k.collision_settings.use_self_collision = True; k.collision_settings.distance_min = .008; k.collision_settings.self_distance_min = .006; k.collision_settings.collision_quality = 3; k.settings.shrink_min = -.12; k.point_cache.frame_end = 70
sc.frame_end = 70; t = time.time()
for fr in range(1, 71): sc.frame_set(fr)
me = bpy.data.meshes.new_from_object(pile.evaluated_get(bpy.context.evaluated_depsgraph_get())); pile.modifiers.clear(); pile.data = me
x = pile.modifiers.new("solid", "SOLIDIFY"); x.thickness = .003; pile.modifiers.new("sub", "SUBSURF").render_levels = 1
zs = [v.co.z for v in me.vertices]; print(f"cloth sim {time.time() - t:.1f} s, {len(me.vertices)} verts, z {min(zs):.2f}..{max(zs):.2f}; build total {time.time() - T0:.1f} s", flush=True)
# --- lights (from lights.json): tube light, desk lamp, dim dusk window
def area(name, loc, rot, sx, sy, W, K):
    l = bpy.data.lights.new(name, "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y, l.energy = sx, sy, W; l.color = K; o = bpy.data.objects.new(name, l); o.location = loc; o.rotation_euler = rot; sc.collection.objects.link(o); return o
tl = B((.346, 2.183, -1.70)); tube("tube_light", [tl + Vector((x, .02, 0)) for x in (-.6, .6)], .014, mat("tube_emit", (.9, .95, 1), .5, emit=14)); area("tube_key", tl + Vector((0, -.02, 0)), (math.radians(80), 0, 0), 1.2, .04, 26, (.93, .97, 1))
area("tube_up", tl + Vector((0, -.02, .02)), (math.radians(150), 0, 0), 1.2, .04, 9, (.93, .97, 1)); dl = B((-.89, 1.05, -1.653)); area("desk_lamp", dl, (0, 0, 0), .12, .12, 2.2, (1, .62, .3))
sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True; next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (.02, .02, .03, 1)
# --- render from photo poses
sc.render.engine = "CYCLES"; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True; sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = 1.1
try: pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "METAL"; pr.get_devices(); [setattr(x, "use", x.type != "CPU") for x in pr.devices]; sc.cycles.device = "GPU"
except Exception as e: print("CPU render:", e)
for v in a.views.split(","):
    c = CAMS[v]; Rm, t = Matrix(c["R"]), Vector(c["t"]); cam = bpy.data.cameras.new(v); o = bpy.data.objects.new(f"cam_{v}", cam); sc.collection.objects.link(o)
    o.matrix_world = Matrix.Translation(M @ (-(Rm.transposed() @ t))) @ (M @ Rm.transposed() @ Matrix.Diagonal((1, -1, -1))).to_4x4()
    cam.sensor_fit = "HORIZONTAL"; cam.sensor_width = 36; cam.lens = c["K"][0][0] / c["width"] * 36; cam.clip_start = .02
    s = a.size / max(c["width"], c["height"]); sc.render.resolution_x, sc.render.resolution_y = round(c["width"] * s), round(c["height"] * s); sc.camera = o; sc.render.filepath = str(OUT / f"probe_{v}.png")
    if not a.norender: t = time.time(); bpy.ops.render.render(write_still=True); print(f"render {v}: {time.time() - t:.1f} s", flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "probe.blend"), compress=True); print("saved", round(time.time() - T0, 1), "s")
