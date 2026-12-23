"""Ground truth for roomtwin.light: the same boxes, heads and lamps in Blender 5.2 Cycles, baked to vertices, one lamp at a time.
Blender -b --factory-startup -P cycles_check.py -- in.npz out.npz        (1 W in Blender = 1 lm here, so baked value * pi = lux)
Also renders one frame with a light group per lamp and checks that the groups add up to the full picture.
in.npz comes from compare_cycles.py: poly (n, 2), H, rho_wall (n,), rho_floor, rho_ceil, boxes (m, 8) as in spec.boxes, rho_box, quads (openings), lamps, heads."""
import bpy, sys, time
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
Z = dict(np.load(a[0], allow_pickle=True)); out = {}
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; S.render.engine = "CYCLES"; C = S.cycles; S.render.threads_mode = "FIXED"; S.render.threads = 6
C.device = "CPU"; C.samples = 256; C.use_denoising = False; C.max_bounces = 12; C.diffuse_bounces = 12
C.sample_clamp_indirect = 0; C.caustics_reflective = False
zup = lambda p: (p[0], -p[2], p[1])                             # y-up (x, y, z) -> Blender z-up (x, -z, y)


def mat(rho=None, lm=None, area=1.):
    """Matt surface; or (lm) a glowing strip that is equally strong in every direction of its half space: radiance = lm / (2 pi area cos)"""
    m = bpy.data.materials.new("d"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial")
    if lm is None:
        b = nt.nodes.new("ShaderNodeBsdfDiffuse"); b.inputs["Color"].default_value = (rho, rho, rho, 1); nt.links.new(b.outputs[0], o.inputs[0]); return m
    g, dot, low, div, side, e = [nt.nodes.new("ShaderNode" + k) for k in ("NewGeometry", "VectorMath", "Math", "Math", "Math", "Emission")]
    dot.operation = "DOT_PRODUCT"; low.operation = "MAXIMUM"; low.inputs[1].default_value = .01; div.operation = "DIVIDE"; div.inputs[0].default_value = lm / (2 * np.pi * area); side.operation = "MULTIPLY_ADD"
    nt.links.new(g.outputs["Incoming"], dot.inputs[0]); nt.links.new(g.outputs["Normal"], dot.inputs[1]); nt.links.new(dot.outputs["Value"], low.inputs[0]); nt.links.new(low.outputs[0], div.inputs[1])
    nt.links.new(g.outputs["Backfacing"], side.inputs[0]); nt.links.new(div.outputs[0], side.inputs[2]); side.inputs[1].default_value = -1e9; side.use_clamp = False      # nothing leaves the back
    pos = nt.nodes.new("ShaderNodeMath"); pos.operation = "MAXIMUM"; pos.inputs[1].default_value = 0; nt.links.new(side.outputs[0], pos.inputs[0]); nt.links.new(pos.outputs[0], e.inputs["Strength"]); nt.links.new(e.outputs[0], o.inputs[0]); return m


def obj(name, v, f, m):
    me = bpy.data.meshes.new(name); me.from_pydata([zup(p) for p in np.array(v, float)], [], [list(map(int, q)) for q in f]); me.materials.append(m)
    o = bpy.data.objects.new(name, me); S.collection.objects.link(o); return o


P, H = Z["poly"], float(Z["H"]); n = len(P); ring = list(range(n))
obj("floor", [(x, 0, z) for x, z in P], [ring], mat(float(Z["rho_floor"]))); obj("ceiling", [(x, H, z) for x, z in P], [ring], mat(float(Z["rho_ceil"])))
for i in range(n):
    (x0, z0), (x1, z1) = P[i], P[(i + 1) % n]; obj("wall%d" % i, [(x0, 0, z0), (x1, 0, z1), (x1, H, z1), (x0, H, z0)], [(0, 1, 2, 3)], mat(float(Z["rho_wall"][i])))
for i, q in enumerate(Z["quads"]):
    obj("opening%d" % i, q[:4], [(0, 1, 2, 3)], mat(float(q[4, 0])))
F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
for i, (b, rho) in enumerate(zip(Z["boxes"], Z["rho_box"])):
    c, s = b[6], b[7]; obj("b%d" % i, [(b[0] + c * x + s * z, b[1] + y, b[2] - s * x + c * z) for x in (-b[3], b[3]) for y in (-b[4], b[4]) for z in (-b[5], b[5])], F, mat(float(rho)))
probe = obj("probe", Z["probe"], Z["probe_f"], mat(.7)); heads = [obj("head%d" % i, v, Z["hf"], mat(.25)) for i, v in enumerate(Z["heads"])]
for h in heads:
    h.data.polygons.foreach_set("use_smooth", [True] * len(Z["hf"]))
lamps = []
for name, shape, p, ax, w, h, lm in zip(Z["ln"], Z["ls"], Z["lp"], Z["la"], Z["lw"], Z["lh"], Z["llm"]):
    M = Matrix.Translation(zup(p)) @ Vector(zup(ax)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    if shape == "HALF":                                         # strip, w along the horizontal, front towards ax
        o = obj(str(name), [(0, 0, 0)] * 4, [(0, 1, 2, 3)], mat(lm=float(lm), area=float(w * h))); [setattr(v, "co", (x, y, 0)) for v, (x, y) in zip(o.data.vertices, ((-w / 2, -h / 2), (-w / 2, h / 2), (w / 2, h / 2), (w / 2, -h / 2)))]
    else:
        L = bpy.data.lights.new(str(name), "AREA"); L.shape = str(shape); L.size, L.energy = float(w), float(lm); o = bpy.data.objects.new(str(name), L); S.collection.objects.link(o)
        if shape == "RECTANGLE": L.size_y = float(h)
    o.matrix_world = M; lamps.append(o)


def bake(o):
    ca = o.data.color_attributes.get("bk") or o.data.color_attributes.new("bk", "FLOAT_COLOR", "POINT"); o.data.color_attributes.active_color = ca
    for q in S.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, target="VERTEX_COLORS")
    x = np.zeros(len(ca.data) * 4, np.float32); ca.data.foreach_get("color", x); return x.reshape(-1, 4)[:, 0] * np.pi


for o in lamps:
    for q in lamps: q.hide_render = q is not o
    t = time.time()
    for i, h in enumerate(heads):
        for q in heads: q.hide_render = q is not h
        out["head%d_%s" % (i, o.name)] = bake(h)
    for q in heads: q.hide_render = True
    out["probe_" + o.name] = bake(probe); print("bake", o.name, "%.1f s" % (time.time() - t))
np.savez(a[1], **out)
if "--groups" not in a: sys.exit()
# light groups: one render, one picture per light
for q in lamps + heads[:1]: q.hide_render = False
vl = S.view_layers[0]
for o in lamps: vl.lightgroups.add(name=o.name); o.lightgroup = o.name
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); S.collection.objects.link(cam); S.camera = cam; at = Vector(zup(Z["heads"][0].mean(0)))
cam.location = zup(Z["cam"]); cam.rotation_euler = (at - cam.location).to_track_quat("-Z", "Y").to_euler()
S.render.resolution_x, S.render.resolution_y, C.samples = 320, 180, 64
IS = S.render.image_settings; IS.media_type = "MULTI_LAYER_IMAGE"        # Blender 5: choose this before the multilayer format
IS.file_format = "OPEN_EXR_MULTILAYER"; S.render.filepath = a[1].replace(".npz", ".exr")
t = time.time(); bpy.ops.render.render(write_still=True); print("light group render %.1f s" % (time.time() - t))
import OpenImageIO as oiio                                              # ships with Blender
im = oiio.ImageInput.open(S.render.filepath); L = {}; i = 0            # Blender 5.2 writes one EXR part per pass
while im.seek_subimage(i, 0): L[im.spec().getattribute("name")] = im.read_image(i, 0, 0, im.spec().nchannels, "float")[:, :, :3]; i += 1
full = L.pop("ViewLayer.Combined"); part = sum(L.values())
print("light groups:", list(L), "sum vs full picture: max |difference| %.1e, mean of picture %.2f" % (np.abs(part - full).max(), full.mean()))
