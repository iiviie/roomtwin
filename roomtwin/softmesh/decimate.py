"""Fewer triangles, same shape: Blender's edge-collapse. Run through `reduce`, or: Blender -b --factory-startup -P decimate.py -- in.npz out.npz 25000"""
import os, subprocess, sys, tempfile
import numpy as np

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def reduce(V, F, faces):
    """-> V, F with about `faces` triangles (unchanged if there are fewer already)."""
    if len(F) <= faces: return V, F
    if not os.path.exists(BLENDER): print(f"no Blender at {BLENDER}: keeping all {len(F)} triangles"); return V, F
    with tempfile.TemporaryDirectory() as d:
        a, b = f"{d}/a.npz", f"{d}/b.npz"; np.savez(a, v=V, f=F)
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--", a, b, str(faces)], check=True, stdout=subprocess.DEVNULL)
        z = np.load(b); return z["v"].astype(float), z["f"].astype(int)


if __name__ == "__main__" and "bpy" in sys.modules:
    import bpy
    a, b, n = sys.argv[sys.argv.index("--") + 1:]; z = np.load(a); me = bpy.data.meshes.new("m"); me.from_pydata(z["v"].tolist(), [], z["f"].tolist()); o = bpy.data.objects.new("m", me); bpy.context.collection.objects.link(o)
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = int(n) / len(z["f"]); m.use_collapse_triangulate = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles()
    v = np.empty(len(e.vertices) * 3); e.vertices.foreach_get("co", v); f = np.empty(len(e.loop_triangles) * 3, np.int32); e.loop_triangles.foreach_get("vertices", f); np.savez(b, v=v.reshape(-1, 3), f=f.reshape(-1, 3))
