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
