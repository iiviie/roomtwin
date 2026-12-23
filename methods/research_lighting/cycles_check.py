"""Ground truth for lightlab: the same boxes, head and lights in Blender 5.2 Cycles, baked to vertices, one light at a time.
Blender -b --factory-startup -P cycles_check.py -- in.npz out.npz        (1 W in Blender = 1 lm here, so baked value * pi = lux)
Also renders one frame with 3 light groups and checks that the groups add up to the full picture."""
import bpy, sys, time
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
Z = dict(np.load(a[0], allow_pickle=True)); out = {}
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; S.render.engine = "CYCLES"; C = S.cycles
C.device = "CPU"; C.samples = 256; C.use_denoising = False; C.max_bounces = 12; C.diffuse_bounces = 12
C.sample_clamp_indirect = 0; C.caustics_reflective = False


def mat(rho):
    m = bpy.data.materials.new("d"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    b = nt.nodes.new("ShaderNodeBsdfDiffuse"); o = nt.nodes.new("ShaderNodeOutputMaterial")
    b.inputs["Color"].default_value = (rho, rho, rho, 1); nt.links.new(b.outputs[0], o.inputs[0]); return m


def obj(name, v, f, rho):                                       # y-up (x, y, z) -> Blender z-up (x, -z, y)
    v = np.array(v, float); v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], [list(map(int, q)) for q in f]); me.materials.append(mat(float(rho)))
    o = bpy.data.objects.new(name, me); S.collection.objects.link(o); return o


Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
def box(name, lo, hi, rho):
    return obj(name, [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], Q, rho)


lo, hi = Z["lo"], Z["hi"]
def quad(name, p, rho): return obj(name, p, [(0, 1, 2, 3)], rho)
x0, y0, z0 = lo; x1, y1, z1 = hi
quad("floor", [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], Z["rho"][1])
quad("ceil", [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], Z["rho"][2])
quad("w-z", [(x0, 0, z0), (x1, 0, z0), (x1, y1, z0), (x0, y1, z0)], Z["rho"][0])
quad("w-x", [(x0, 0, z0), (x0, 0, z1), (x0, y1, z1), (x0, y1, z0)], Z["rho"][0])
quad("w+x", [(x1, 0, z0), (x1, 0, z1), (x1, y1, z1), (x1, y1, z0)], Z["rho"][0])
gx, gy = np.linspace(x0 + .15, x1 - .15, 20), np.linspace(.15, y1 - .15, 12)   # +z wall as a grid, to bake vertices
quad("w+z", [(x0, 0, z1), (x1, 0, z1), (x1, y1, z1), (x0, y1, z1)], Z["rho"][0])
gv = [(x, y, z1 - .004) for y in gy for x in gx]
gf = [(j * 20 + i, j * 20 + i + 20, j * 20 + i + 21, j * 20 + i + 1) for j in range(11) for i in range(19)]
wall = obj("grid", gv, gf, Z["rho"][0])
for i in range(len(Z["blo"])): box("b%d" % i, Z["blo"][i], Z["bhi"][i], Z["brho"][i])
head = obj("head", Z["hv"], Z["hf"], .25); head.data.polygons.foreach_set("use_smooth", [True] * len(Z["hf"]))
lamps = []
for n, p, ax, w, h, lm in zip(Z["ln"], Z["lp"], Z["la"], Z["lw"], Z["lh"], Z["llm"]):
    L = bpy.data.lights.new(str(n), "AREA"); L.shape = "RECTANGLE"; L.size, L.size_y, L.energy = float(w), float(h), float(lm)
    o = bpy.data.objects.new(str(n), L); S.collection.objects.link(o)
    d = Vector((ax[0], -ax[2], ax[1])); o.matrix_world = Matrix.Translation((p[0], -p[2], p[1])) @ d.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    lamps.append(o)


def bake(o):
    ca = o.data.color_attributes.get("bk") or o.data.color_attributes.new("bk", "FLOAT_COLOR", "POINT"); o.data.color_attributes.active_color = ca
    for q in S.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, target="VERTEX_COLORS")
    x = np.zeros(len(ca.data) * 4, np.float32); ca.data.foreach_get("color", x); return x.reshape(-1, 4)[:, 0] * np.pi


for o in lamps:
    for q in lamps: q.hide_render = q is not o
    t = time.time(); out["head_" + o.name] = bake(head); out["wall_" + o.name] = bake(wall); print("bake", o.name, "%.1f s" % (time.time() - t))
np.savez(a[1], gridv=np.array(gv), **out)
for q in lamps: q.hide_render = False
# light groups: one render, one picture per light
vl = S.view_layers[0]
for o in lamps: vl.lightgroups.add(name=o.name); o.lightgroup = o.name
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); S.collection.objects.link(cam); S.camera = cam
cam.location = (0.2, -(-1.5), 1.3); cam.rotation_euler = (Vector((-.5, .77, 1.2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
S.render.resolution_x, S.render.resolution_y, C.samples = 320, 180, 64
IS = S.render.image_settings
if hasattr(IS, "media_type"): IS.media_type = "MULTI_LAYER_IMAGE"        # Blender 5: choose this before the multilayer format
IS.file_format = "OPEN_EXR_MULTILAYER"; S.render.filepath = a[1].replace(".npz", ".exr")
t = time.time(); bpy.ops.render.render(write_still=True); print("light group render %.1f s" % (time.time() - t))
import OpenImageIO as oiio                                              # ships with Blender
im = oiio.ImageInput.open(S.render.filepath); P = {}; i = 0            # Blender 5.2 writes one EXR part per pass
while im.seek_subimage(i, 0): P[im.spec().getattribute("name")] = im.read_image(i, 0, 0, im.spec().nchannels, "float")[:, :, :3]; i += 1
full = P.pop("ViewLayer.Combined"); part = sum(P.values())
print("light groups:", list(P), "sum vs full picture: max |difference| %.1e, mean of picture %.2f" % (np.abs(part - full).max(), full.mean()))
