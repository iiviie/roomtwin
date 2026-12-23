"""Low-res data passes for scoring, rendered (no compositor needed): the view layer writes them into one multi-layer EXR,
which Blender's bundled OpenImageIO reads back into numpy. For interactive scoring use buffers.grid(), which needs no render."""
import os, tempfile
import bpy
import numpy as np


def _read(path):
    import OpenImageIO as oiio
    f = oiio.ImageInput.open(path); out = {}; k = 0
    while f.seek_subimage(k, 0):
        s = f.spec(); a = f.read_image(k, 0, 0, s.nchannels, "float").reshape(s.height, s.width, s.nchannels)
        for i, n in enumerate(s.channelnames): out[n if "." in n else f"{s.getattribute('name') or ''}.{n}"] = a[..., i]
        k += 1
    f.close(); return out


def render(sc, w=160, engine="CYCLES", cryptomatte=False):
    """-> dict(id, depth, normal, rgb[, crypto channels]) as numpy, top row first. rgb is scene-linear."""
    r, vl, im = sc.render, bpy.context.view_layer, sc.render.image_settings
    keep = (r.engine, r.resolution_x, r.resolution_y, r.filepath, im.media_type, im.file_format, sc.cycles.samples, sc.cycles.use_denoising, sc.eevee.taa_render_samples, r.filter_size)
    k = w / max(r.resolution_x, r.resolution_y); r.resolution_x, r.resolution_y = round(r.resolution_x * k), round(r.resolution_y * k); r.use_persistent_data = True
    if engine == "WORKBENCH":        # flat, unlit, one colour per object: the cheapest id picture Blender can draw
        r.engine = "BLENDER_WORKBENCH"; sh = sc.display.shading; sh.light = "FLAT"; sh.color_type = "OBJECT"; sh.show_object_outline = sh.show_shadows = sh.show_cavity = False; sc.display.render_aa = "OFF"; old = {}
        for o in sc.objects:
            if o.type == "MESH": old[o] = tuple(o.color); i = o.pass_index; o.color = ((i % 16) / 15, (i // 16) / 15, 0, 1)
        im.media_type = "IMAGE"; im.file_format = "OPEN_EXR"
    else:
        if engine == "CYCLES":
            from .rendering import gpu_cycles
            r.engine = "CYCLES"; gpu_cycles(); sc.cycles.device = "GPU"; sc.cycles.samples = 1; sc.cycles.use_denoising = False
        else: r.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 1          # no object-index pass in EEVEE: ask for cryptomatte
        vl.use_pass_z = vl.use_pass_normal = vl.use_pass_object_index = True; vl.use_pass_cryptomatte_object = cryptomatte; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"
    f = r.filepath = os.path.join(tempfile.gettempdir(), f"rt_pass_{os.getpid()}.exr"); bpy.ops.render.render(write_still=True); C = _read(f); os.remove(f)
    r.engine, r.resolution_x, r.resolution_y, r.filepath, im.media_type, im.file_format, sc.cycles.samples, sc.cycles.use_denoising, sc.eevee.taa_render_samples, r.filter_size = keep
    find = lambda *ends: next((v for n, v in C.items() if any(n.endswith(e) for e in ends)), None); out = {}
    if engine == "WORKBENCH":
        for o, c in old.items(): o.color = c
        out["id"] = np.rint(find(".R") * 15).astype(int) + 16 * np.rint(find(".G") * 15).astype(int); return out
    for k, v in (("id", find("IndexOB.X", "Object Index.X", "Object Index.V")), ("depth", find("Depth.Z", "Depth.V", "Z.Z"))):
        if v is not None: out[k] = np.rint(v).astype(int) if k == "id" else v
    for k, s in (("normal", "Normal.%s"), ("rgb", "Combined.%s")):
        q = [find(s % c) for c in ("XYZ" if k == "normal" else "RGB")]
        if all(x is not None for x in q): out[k] = np.stack(q, -1)
    if cryptomatte: out["crypto"] = {n: v for n, v in C.items() if "Crypto" in n}
    if "id" not in out: out["channels"] = sorted(C)
    return out
