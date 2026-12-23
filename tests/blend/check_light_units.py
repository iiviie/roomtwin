"""Measure what a Blender watt is, headless.  Blender -b --factory-startup --python tests/blend/check_light_units.py
A camera looks straight down at a white (0.8) Lambertian plane; the light is 2 m above it. Prints radiance vs theory."""
import bpy, math, sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import units


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=0.2)
    m = bpy.data.materials.new("lambert"); nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    nt.nodes.remove(b)
    d = nt.nodes.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (0.8, 0.8, 0.8, 1)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); nt.links.new(d.outputs[0], out.inputs[0])
    bpy.context.object.data.materials.append(m)
    c = bpy.data.cameras.new("c"); o = bpy.data.objects.new("c", c); s.collection.objects.link(o)
    o.location = (0, 0, 1); c.type = "ORTHO"; c.ortho_scale = 0.02; s.camera = o
    s.render.resolution_x = s.render.resolution_y = 16
    s.view_settings.view_transform = "Raw"
    s.render.image_settings.file_format = "OPEN_EXR"
    return s


def measure(s, engine):
    s.render.engine = engine
    if engine == "CYCLES":
        s.cycles.samples = 256; s.cycles.use_denoising = False
    s.render.filepath = os.path.join(tempfile.gettempdir(), "rt_units.exr")
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(s.render.filepath, check_existing=False)
    px = list(im.pixels); bpy.data.images.remove(im)
    return sum(px[0::4]) / (len(px) // 4), sum(px[1::4]) / (len(px) // 4), sum(px[2::4]) / (len(px) // 4)


rows = []
D, P, RHO = 2.0, 100.0, 0.8
cases = [("POINT", {}, P / (4 * math.pi * D ** 2)),
         ("SPOT", dict(spot_size=math.radians(60), spot_blend=0), P / (4 * math.pi * D ** 2)),
         ("AREA", dict(shape="SQUARE", size=0.05), P / (math.pi * D ** 2)),
         ("AREA", dict(shape="RECTANGLE", size=1.2, size_y=0.03), None),
         ("AREA", dict(shape="DISK", size=0.3), P / (math.pi * (D ** 2 + 0.15 ** 2)))]
for engine in ("CYCLES", "BLENDER_EEVEE"):
    for kind, props, E in cases:
        s = reset()
        L = bpy.data.lights.new("l", kind); L.energy = P
        for k, v in props.items(): setattr(L, k, v)
        o = bpy.data.objects.new("l", L); o.location = (0, 0, D); s.collection.objects.link(o)
        if E is None:   # line source: integrate numerically
            n = 400; E = sum(P / (math.pi * n) * D ** 2 / (D ** 2 + ((i + .5) / n * 1.2 - .6) ** 2) ** 2 for i in range(n))
        r, g, b = measure(s, engine)
        rows.append((engine, kind, props.get("shape", ""), g, RHO * E / math.pi, g / (RHO * E / math.pi)))
for K in (2700, 5500):
    s = reset()
    L = bpy.data.lights.new("l", "POINT"); L.energy = P; L.use_temperature = True; L.temperature = K
    o = bpy.data.objects.new("l", L); o.location = (0, 0, D); s.collection.objects.link(o)
    r, g, b = measure(s, "CYCLES")
    rows.append(("CYCLES", f"POINT {K}K luminance", "", .2126 * r + .7152 * g + .0722 * b, RHO * P / (4 * math.pi * D ** 2) / math.pi, 0))
for r in rows:
    print("UNITS %-14s %-24s %-10s measured %.4f theory %.4f ratio %.3f" % (*r[:3], r[3], r[4], r[3] / r[4]))
# a phone check: 100 lux on a 0.8 wall photographed at the EV100 a phone meters for it
Lum = 100 * 0.8 / math.pi
print("UNITS 100 lx on 0.8 wall = %.1f cd/m2 -> scene-linear %.3f, EV100 %.2f, exposure %.2f, pixel %.3f (should be 0.18)" % (
    Lum, units.radiance(Lum), math.log2(Lum * 100 / 12.5), units.exposure(math.log2(Lum * 100 / 12.5)),
    units.radiance(Lum) * 2 ** units.exposure(math.log2(Lum * 100 / 12.5))))
