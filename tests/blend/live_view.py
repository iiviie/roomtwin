"""How close is the live view (EEVEE) to the honest picture (Cycles)? For some shots of a finished .blend: difference in stops and in 8-bit steps, with the baked bounce light and with the even
glow used before, and milliseconds per redraw while the camera moves.
    python3 roomtwin/gpulock.py -- Blender -b --factory-startup room.blend --python tests/blend/live_view.py -- outdir 1,4,5,7 [--long 640] [--no-pictures]"""
import argparse, os, sys, time
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import bounce, rendering as RR, scene as S

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("shots"); ap.add_argument("--long", type=int, default=640); ap.add_argument("--no-pictures", action="store_true"); a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:]); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
sc = bpy.context.scene; L = [o for o in bpy.data.collections["Shots"].objects]; pick = [L[int(i) - 1] for i in a.shots.split(",")]; W = np.array((.2126, .7152, .0722))


def load(f): i = bpy.data.images.load(f); w, h = i.size; p = np.empty(w * h * 4, np.float32); i.pixels.foreach_get(p); bpy.data.images.remove(i); return p.reshape(h, w, 4)[::-1, :, :3]


def picture(o, engine, n, name, use=True):
    keep = bounce.use
    if not use: bounce.use = lambda sc, on=True: keep(sc, False) and False
    try:
        RR.goto(sc, o, a.long); RR.settings(sc, engine, n); sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.filepath = os.path.join(out, "x.exr"); RR.render(sc); x = load(sc.render.filepath); f = os.path.join(out, f"{o.name[:2].strip()}_{name}.jpg")
        im = bpy.data.images.new("v", x.shape[1], x.shape[0], float_buffer=True); q = np.ones((*x.shape[:2], 4), np.float32); q[..., :3] = x[::-1]; im.pixels.foreach_set(q.ravel()); sc.render.image_settings.file_format = "JPEG"; im.save_render(f, scene=sc); bpy.data.images.remove(im); return x, load(f) * 255
    finally: bounce.use = keep


if not a.no_pictures:
    R = {}
    for o in pick:
        x0, y0 = picture(o, "CYCLES", 64, "0_cycles")
        for name, use in (("1_baked", True), ("2_glow", False)):
            x, y = picture(o, "EEVEE", 48, name, use); d = np.log2(np.clip(x @ W, 1e-3, 50) / np.clip(x0 @ W, 1e-3, 50)); m = x0 @ W > .01; R.setdefault(name, []).append((np.median(d[m]), np.sqrt((d[m] ** 2).mean()), np.sqrt(((y - y0) ** 2).mean()))); print("LIVE %-9s %-40s middle %+.2f stop, spread %.2f stop, %.1f of 255" % (name[2:], o.name[:40], *R[name][-1]), flush=True)
    for n, r in R.items(): print("LIVE %-9s mean: middle %+.2f stop, spread %.2f stop, %.1f of 255" % (n[2:], *np.mean(r, 0)))
# redraws while the camera turns, one sample each, like the window does it
import gpu
gpu.init(); e = sc.eevee; RR.settings(sc, "EEVEE"); e.taa_samples = e.taa_render_samples = 1; ar = next(x for s in bpy.data.screens for x in s.areas if x.type == "VIEW_3D"); reg = next(x for x in ar.regions if x.type == "WINDOW"); sp = ar.spaces[0]; sp.shading.type = "RENDERED"; sp.overlay.show_overlays = False
for w, h in ((960, 540), (1280, 720), (1600, 900)):
    b = gpu.types.GPUOffScreen(w, h, format="RGBA16F"); T = []
    for o in pick:
        RR.goto(sc, o, 1280); cam = o; r0 = cam.rotation_euler.copy()
        for i in range(8):
            cam.rotation_euler.z += .004 * (1 if i % 2 else -1); bpy.context.view_layer.update(); t = time.time(); b.draw_view3d(sc, bpy.context.view_layer, sp, reg, cam.matrix_world.inverted(), cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=w, y=h), do_color_management=True); b.texture_color.read(); T += [1000 * (time.time() - t)] * (i > 2)
        cam.rotation_euler = r0
    print(f"LIVE {w} x {h}: {np.median(T):.0f} ms per redraw, {1000 / np.median(T):.0f} per second")
# stepping to the next shot
T = []
for o in L * 2: t = time.time(); RR.goto(sc, o); t1 = time.time(); b.draw_view3d(sc, bpy.context.view_layer, sp, reg, o.matrix_world.inverted(), o.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=w, y=h), do_color_management=True); b.texture_color.read(); T.append((1000 * (t1 - t), 1000 * (time.time() - t1)))
print("LIVE step to a shot: %.0f ms, then its first picture %.0f ms (first time round %.0f)" % (np.median([x[0] for x in T[len(L):]]), np.median([x[1] for x in T[len(L):]]), np.median([x[1] for x in T[:len(L)]])))
