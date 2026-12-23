"""What does this camera see? Object id / depth / normal grids WITHOUT rendering, by ray casting Blender's own BVH.
64x36 rays take a few tens of milliseconds (measured in bench.py), so a score can follow the owner while they fly around."""
import math
import bpy
import numpy as np
from mathutils import Vector


def view_rays(sc, cam, w, h):
    """Origin, unit directions (h, w, 3) top row first, and the camera's forward axis."""
    m = cam.matrix_world.normalized(); fr = cam.data.view_frame(scene=sc)      # corners at z = -1 .. any depth: tr, br, bl, tl
    tr, br, bl, tl = [np.array(m.to_3x3() @ v) for v in fr]
    s = ((np.arange(w) + .5) / w)[None, :, None]; t = ((np.arange(h) + .5) / h)[:, None, None]
    d = (tl * (1 - s) + tr * s) * (1 - t) + (bl * (1 - s) + br * s) * t
    return np.array(m.translation), d / np.linalg.norm(d, axis=2, keepdims=True), np.array(m.to_3x3() @ Vector((0, 0, -1)))


def grid(sc, cam, w=64, h=None, max_dist=20.0):
    """dict(id=(h,w) int pass_index, 0 = nothing; depth=(h,w) metres along the view axis; normal=(h,w,3); names={id: name})."""
    h = h or max(2, round(w * sc.render.resolution_y / sc.render.resolution_x)); dg = bpy.context.evaluated_depsgraph_get(); o, D, fwd = view_rays(sc, cam, w, h)
    ids = np.zeros((h, w), int); dep = np.full((h, w), np.inf); nor = np.zeros((h, w, 3)); names = {}; org = Vector(o); cast = sc.ray_cast
    for j in range(h):
        for i in range(w):
            d = Vector(D[j, i]); start = org; gone = 0.0
            for _ in range(4):                                 # step through glass, curtains' fronts and the backs of walls
                ok, p, n, _f, ob, _m = cast(dg, start, d, distance=max_dist)
                if not ok: break
                if n.dot(d) > 0 and ob.get("rt_role") in ("wall", "ceiling", "floor"): start = p + d * 1e-3; continue
                ids[j, i] = ob.pass_index; dep[j, i] = (p - org).dot(Vector(fwd)); nor[j, i] = n; names[ob.pass_index] = ob.name; break
    return dict(id=ids, depth=dep, normal=nor, names=names)


def sketch(sc, cam, w=640, h=None, sun=(-.35, -.75, .9), shadows=True):
    """A quick shaded picture without rendering: ray casts, each material's viewport colour, one sun with hard shadows. (h, w, 3) floats, top row first.
    About 8 microseconds per ray on one core: to look at shapes while the GPU is busy with something else."""
    h = h or round(w * sc.render.resolution_y / sc.render.resolution_x); dg = bpy.context.evaluated_depsgraph_get(); o, D, _ = view_rays(sc, cam, w, h); out = np.full((h, w, 3), .8, np.float32); org = Vector(o); sun = Vector(sun).normalized(); cast = sc.ray_cast; col = {}
    for j in range(h):
        for i in range(w):
            d = Vector(D[j, i]); start = org
            for _ in range(5):
                ok, p, n, f, ob, _m = cast(dg, start, d, distance=60)
                if not ok or not (n.dot(d) > 0 and ob.get("rt_role") in ("wall", "ceiling", "floor")): break
                start = p + d * 1e-3
            if not ok: continue
            if n.dot(d) > 0: n = -n
            k = (ob.name, ob.evaluated_get(dg).data.polygons[f].material_index if ob.type == "MESH" else 0)
            if k not in col: m = ob.material_slots[k[1]].material if ob.material_slots else None; col[k] = np.array(m.diffuse_color[:3]) if m else np.array((.02, .02, .02))
            s = max(0, n.dot(sun)); s = s if s and not (shadows and cast(dg, p + n * 2e-3, sun, distance=3)[0]) else 0; out[j, i] = col[k] * (.42 + .10 * n.z + .16 * abs(n.x) + .75 * s)
    return np.clip(out, 0, 1) ** (1 / 2.2)


def save(rgb, path):
    """Write a picture from numpy (top row first) without touching the scene's render settings."""
    h, w = rgb.shape[:2]; a = np.ones((h, w, 4), np.float32); a[..., :3] = rgb[::-1]; im = bpy.data.images.new("_", w, h); im.pixels.foreach_set(a.ravel()); im.filepath_raw = path; im.file_format = "PNG" if path.endswith("png") else "JPEG"; im.save(); bpy.data.images.remove(im); return path
