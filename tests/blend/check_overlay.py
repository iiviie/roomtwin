"""Draw our framing guides on top of a rendered still, off screen (gpu.init() makes the GPU usable in background mode).
Blender -b --python tests/blend/check_overlay.py -- still.jpg out.png [spiral]"""
import bpy, gpu, sys, os
import numpy as np
from mathutils import Matrix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import overlay
A = sys.argv[sys.argv.index("--") + 1:]; gpu.init(); im = bpy.data.images.load(os.path.abspath(A[0])); w, h = im.size
base = np.array(im.pixels, np.float32).reshape(h, w, 4); o = gpu.types.GPUOffScreen(w, h)
with o.bind():
    fb = gpu.state.active_framebuffer_get(); fb.clear(color=(0, 0, 0, 0)); gpu.state.viewport_set(0, 0, w, h)
    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
        gpu.matrix.load_matrix(Matrix.Identity(4)); gpu.matrix.load_projection_matrix(Matrix(((2 / w, 0, 0, -1), (0, 2 / h, 0, -1), (0, 0, -1, 0), (0, 0, 0, 1))))
        overlay.draw(overlay.shapes(h > w, golden_spiral="spiral" in A), lambda x, y: (x * w, y * h), width=3)
        thirds = [("line", p, (1, 1, 1, .7)) for p in ([(1 / 3, 0), (1 / 3, 1)], [(2 / 3, 0), (2 / 3, 1)], [(0, 1 / 3), (1, 1 / 3)], [(0, 2 / 3), (1, 2 / 3)])]; overlay.draw(thirds, lambda x, y: (x * w, y * h), width=1.5)
    b = fb.read_color(0, 0, w, h, 4, 0, "FLOAT"); b.dimensions = w * h * 4; g = np.array(b, np.float32).reshape(h, w, 4)
o.free(); a = np.clip(g[..., 3:4], 0, 1); out = base.copy(); out[..., :3] = base[..., :3] * (1 - a) + np.clip(g[..., :3] / np.maximum(a, 1e-4), 0, 1) * a; im2 = bpy.data.images.new("o", w, h); im2.pixels.foreach_set(out.ravel()); im2.filepath_raw = os.path.abspath(A[1]); im2.file_format = "PNG"; im2.save()
print("OVERLAY drawn pixels", int((a > .01).sum()), "of", w * h)
