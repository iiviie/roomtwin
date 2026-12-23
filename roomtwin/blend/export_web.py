"""Blender -b room.blend --python roomtwin/blend/export_web.py -- out.glb [--bake]   the same room for the three.js viewer.
Procedural materials cannot travel in glTF: only plain Principled values can. So each material becomes
  default: a flat Principled with the material's average colour / roughness (tiny file, "clean clay" look), or
  --bake : colour + roughness of the big surfaces (floor, walls, wood, cloth) baked to small images on a metric atlas tile.
Lights go out as KHR_lights_punctual: only point / spot / sun exist there, so area lights are replaced by a spot."""
import inspect, json, math, os, sys, time
import bpy
import numpy as np
if __package__: from . import materials, phone, units
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
    from roomtwin.blend import materials, phone, units

# tile = metres of material that one baked square covers; it repeats, so a floor needs a multiple of the plank pattern
TILE = {"wood_planks": (2.56, 1024), "laminate": (1.0, 512), "fabric_check": (.44, 256), "fabric": (.32, 256), "plaster": (2.0, 256)}
PICTURE = {"art": ("Base Color",), "screen": ("Emission Color",)}      # not a pattern: one image, centred on the UV origin, w x h metres


def bake_tile(m, w, h, px, chans=("Base Color", "Roughness"), centred=False):
    """Render the material's albedo and roughness on a 1-tile plane with Cycles' EMIT bake -> two packed images."""
    me = bpy.data.meshes.new("tile"); me.from_pydata([(0, 0, 0), (w, 0, 0), (w, h, 0), (0, h, 0)], [], [(0, 1, 2, 3)]); uv = me.uv_layers.new(name="UVMap"); uv2 = me.uv_layers.new(name="bake")
    for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[i].uv = ((x - .5 * centred) * w, (y - .5 * centred) * h); uv2.data[i].uv = (x, y)
    uv2.active = True; uv.active_render = True; o = bpy.data.objects.new("tile", me); bpy.context.scene.collection.objects.link(o); c = m.copy(); me.materials.append(c); nt = c.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); ot = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(em.outputs[0], ot.inputs[0]); imgs = []
    # plain UV-map node instead of 'active render' ambiguity
    um = nt.nodes.new("ShaderNodeUVMap"); um.uv_map = "UVMap"; tc = next((n for n in nt.nodes if n.type == "TEX_COORD"), None)
    if tc:
        for l in list(tc.outputs["UV"].links): nt.links.new(um.outputs[0], l.to_socket)
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    for ch in chans:
        s = b.inputs[ch]; im = bpy.data.images.new(f"{m.name} {ch}", px, max(8, round(px * h / w))); im.colorspace_settings.name = "Non-Color" if ch == "Roughness" else "sRGB"
        if s.links: nt.links.new(s.links[0].from_socket, em.inputs[0])
        else:
            for l in list(em.inputs[0].links): nt.links.remove(l)
            em.inputs[0].default_value = tuple(s.default_value) if ch != "Roughness" else (s.default_value,) * 3 + (1,)
        n = nt.nodes.new("ShaderNodeTexImage"); n.image = im; nt.nodes.active = n; bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True); im.pack(); imgs.append(im)
    bpy.data.objects.remove(o); bpy.data.materials.remove(c); return imgs


def export(out, bake=False):
    """Changes the open scene (materials become plain ones): use it on a file you do not save afterwards."""
    sc = bpy.context.scene; t0 = time.time(); out = os.path.abspath(out)
    if bake: sc.render.engine = "CYCLES"; sc.cycles.samples = 4; sc.cycles.device = "CPU"
    nbaked = 0
    for m in list(bpy.data.materials):
        if "rt_spec" not in m or not m.users: continue
        spec = json.loads(m["rt_spec"]); k = spec["kind"]; tile = TILE.get(k) if bake else None; imgs = None; P = {n: q.default for n, q in inspect.signature(materials.KINDS[k]).parameters.items()}; P.update(spec); chans = PICTURE.get(k, ("Base Color", "Roughness"))
        if tile: size = (tile[0], tile[0], tile[1])
        elif bake and k in PICTURE and (k == "art" or P["nits"] > 0): size = (P["w"], P["h"], 512)
        else: size = None
        if size: imgs = bake_tile(m, *size, chans, k in PICTURE); nbaked += 1
        col = materials.srgb("#0a0a0b" if k == "screen" else P.get("color") or P.get("a") or "#dddddd"); em = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None); e = tuple(em.inputs["Emission Color"].default_value)[:3] + (em.inputs["Emission Strength"].default_value,) if em and em.inputs["Emission Strength"].default_value > 0 else None
        nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], o.inputs[0])
        b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = {"mirror": .02, "glass": .02, "screen": .15}.get(k, P.get("rough", .5)); b.inputs["Metallic"].default_value = float(k in ("brushed_metal", "mirror"))
        if k == "glass": b.inputs["Alpha"].default_value = .12
        if k == "sheer": b.inputs["Alpha"].default_value = spec.get("opacity", .55)
        if e: b.inputs["Emission Color"].default_value = (*e[:3], 1); b.inputs["Emission Strength"].default_value = min(e[3], 20)
        if imgs:
            mp = nt.nodes.new("ShaderNodeMapping"); uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UVMap"; mp.inputs["Scale"].default_value = (1 / size[0], 1 / size[1], 1); mp.inputs["Location"].default_value = (.5, .5, 0) if k in PICTURE else (0, 0, 0); nt.links.new(uv.outputs[0], mp.inputs[0])
            for im, ch in zip(imgs, chans):
                n = nt.nodes.new("ShaderNodeTexImage"); n.image = im; nt.links.new(mp.outputs[0], n.inputs[0])
                if ch == "Roughness": q = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(n.outputs[0], q.inputs[0]); nt.links.new(q.outputs[1], b.inputs[ch])
                else: nt.links.new(n.outputs[0], b.inputs[ch])
    # lights: the exporter writes candela = 683 * P / 4 pi for point / spot in SPEC mode; undo our lm-per-watt choice and swap areas for spots
    for o in [o for o in sc.objects if o.type == "LIGHT"]:
        L = o.data; lm = L.energy * units.LM_PER_W
        if L.type == "AREA":      # Lambertian flux lm -> on-axis candela lm / pi -> a wide spot of that intensity
            N = bpy.data.lights.new(L.name, "SPOT"); N.spot_size = math.radians(170); N.spot_blend = 1.0; N.use_temperature = True; N.temperature = L.temperature; N.energy = lm / math.pi * 4 * math.pi / 683; o.data = N
        elif L.type in ("POINT", "SPOT"): L.energy = lm / 683
        c = o.data.temperature_color; o.data.color = [x / max(c) for x in c]; o.data.use_temperature = False; o.data.energy *= max(c)     # glTF has no kelvin
    for o in sc.objects:
        if o.type == "CAMERA":    # glTF export gives every camera the scene's frame shape: the viewer must use these instead
            phone.apply_aspect(sc, o.data.get("rt_aspect", "16:9")); f = o.data.view_frame(scene=sc)[0]
            o["aspect"] = o.data.get("rt_aspect", "16:9"); o["lens"] = o.data.get("rt_lens", "1x"); o["vfov_deg"] = round(math.degrees(2 * math.atan(f.y / -f.z)), 3)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True, export_apply=True, export_cameras=True, export_lights=True, export_import_convert_lighting_mode="SPEC", export_extras=True, export_image_format="JPEG", export_jpeg_quality=80, export_animations=False, use_visible=False)
    print(f"GLB {out} {os.path.getsize(out) / 1e6:.1f} MB, {nbaked} materials baked, {time.time() - t0:.0f} s")
    return out


if __name__ == "__main__":
    A = sys.argv[sys.argv.index("--") + 1:]; export(A[0], "--bake" in A)
