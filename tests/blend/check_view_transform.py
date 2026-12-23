"""Which view transform behaves like a phone picture? Pushes a scene-linear ramp and a few colours through every one
(no rendering).  Blender -b --factory-startup --python tests/blend/check_view_transform.py"""
import bpy, os, tempfile, math, colorsys
sc = bpy.context.scene; v = sc.view_settings; F = os.path.join(tempfile.gettempdir(), "rt_vt.png")
stops = list(range(-6, 7)); cols = {"skin": (.40, .20, .125), "wall warm": (.62, .52, .38), "red cloth": (.5, .03, .03), "blue cloth": (.03, .08, .4), "wood": (.35, .18, .08)}
px = [(.18 * 2 ** s,) * 3 for s in stops] + [c for c in cols.values()] + [tuple(4 * x for x in c) for c in cols.values()]
im = bpy.data.images.new("ramp", len(px), 1, float_buffer=True, alpha=False); im.colorspace_settings.name = "Linear Rec.709"; im.pixels = [x for p in px for x in (*p, 1)]
sc.render.image_settings.file_format = "PNG"; sc.render.dither_intensity = 0
lin = lambda x: x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4
for vt, looks in (("Standard", ["None"]), ("Khronos PBR Neutral", ["None"]), ("Filmic", ["None", "Medium High Contrast"]), ("AgX", ["None", "AgX - Medium High Contrast", "AgX - High Contrast", "AgX - Punchy"]), ("ACES 2.0", ["None"])):
    for lk in looks:
        v.view_transform = vt
        try: v.look = lk
        except TypeError as e: print("VT no look", lk, str(e)[-200:]); continue
        im.save_render(F, scene=sc); o = bpy.data.images.load(F, check_existing=False); o.colorspace_settings.name = "Non-Color"; q = list(o.pixels); bpy.data.images.remove(o)
        g = [q[4 * i + 1] for i in range(len(stops))]; n = len(stops)
        sat = lambda i: colorsys.rgb_to_hsv(*[lin(q[4 * i + k]) for k in range(3)])[1]
        sat0 = [colorsys.rgb_to_hsv(*c)[1] for c in cols.values()]
        print(f"VT {vt + ' / ' + lk:44s} 8-bit grey by stop {[round(255 * x) for x in g]} mid-grey {255 * g[6]:.0f} slope {(g[7] - g[5]) / 2:.3f}/stop | saturation kept " + ", ".join(f"{k} {sat(n + i) / sat0[i]:.2f}/{sat(n + len(cols) + i) / sat0[i]:.2f}" for i, k in enumerate(cols)))
