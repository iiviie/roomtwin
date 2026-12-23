"""Light that comes back from walls and floor, for the live view (EEVEE).

EEVEE itself only knows bounces it can see on the screen. So for every light set-up the bounced light is measured once on a 25 cm grid through the room (a light probe volume, about 1.5 s) and kept
in the .blend; the volume of the light set-up that is on is the one that shows. EEVEE catches about half of what Cycles finds after several bounces, so each volume gets a strength that brings the
picture to the brightness of a tiny Cycles render of the same view (calibrate). One sphere probe in the middle of the room gives glossy things something to mirror that is not in the picture.
Without a baked volume (somebody made a new light set-up) the old average comes back: scene.bounce_nits as an even glow."""
import json, time
import bpy
import numpy as np
from . import scene as S

STEP = .25      # metres between two measuring points


def volumes(sc): return {o["rt_preset"]: o for o in sc.objects if o.type == "LIGHT_PROBE" and o.data.type == "VOLUME" and "rt_preset" in o}


def _box(sc):
    R = json.loads(sc["rt_room"]); x, y = [p[0] for p in R["polygon_xz"]], [-p[1] for p in R["polygon_xz"]]; return np.array((min(x), min(y), 0.)), np.array((max(x), max(y), R["height"]))


def _probe(sc, name, kind, C):
    d = bpy.data.lightprobes.new(name, kind); o = bpy.data.objects.new(name, d); C.objects.link(o); o.hide_select = True; o["rt_role"] = "helper"; o.display_type = "BOUNDS"; o.show_in_front = False; return o


def flux(sc): return sum(o["rt_lumens"] for o in sc.objects if o.get("rt_role") == "fixture" and o["rt_on"] and not o.hide_render)


def use(sc, on=True):
    """Show the bounced light of the current light set-up. Lamps dimmed by hand dim it too. -> False when there is none for it."""
    V = volumes(sc); me = V.get(sc.get("rt_preset"))
    for v in V.values(): v.hide_viewport = v.hide_render = not (on and v == me)
    if me and on: me.data.intensity = me["rt_strength"] * flux(sc) / max(1., me["rt_flux"])
    return bool(me)


def bake(sc, names=None):
    """Measure the bounced light of these light set-ups (default: all). Whoever sits in the room is left out: they move from shot to shot."""
    names = [n for n in json.loads(sc.get("rt_presets", "{}")) if names is None or n in names]; V = volumes(sc); C = S.coll("Bounced light"); now = sc.get("rt_preset"); p = S.person(); seen = p and not p.hide_render; t = time.time(); lo, hi = _box(sc); m = STEP * 1.4; vl = bpy.context.view_layer      # the grid reaches past the walls: EEVEE fades a volume out at its edge
    if p: S.hide(p, True)
    for o in sc.objects:      # the bodies of lamps glow for the eye only, their light is counted already; so is the view behind the glass
        if o.get("rt_role") in ("fixture", "outside"): o.hide_probe_volume = True
    if not any(o.type == "LIGHT_PROBE" and o.data.type == "SPHERE" for o in sc.objects):
        q = _probe(sc, "Reflections", "SPHERE", C); c, h = (lo + hi) / 2, (hi - lo) / 2; q.location = (c[0], c[1], 1.7); q.scale = (h[0], h[1], max(1.7, hi[2] - 1.7)); d = q.data; d.influence_type = d.parallax_type = "BOX"; d.influence_distance = 1.05; d.falloff = .05; d.use_custom_parallax = True; d.parallax_distance = 1.; d.clip_start = .05
        for o in (p, *p.children_recursive) if p else (): o.hide_probe_sphere = True
    for n in names:
        S.apply_preset(sc, n); v = V.get(n)
        if v: bpy.data.objects.remove(v)
        v = _probe(sc, f"Bounced light: {n}"[:60], "VOLUME", C); v["rt_preset"] = n; v["rt_flux"] = max(1., flux(sc)); v["rt_strength"] = 2.; v.location = (lo + hi) / 2; v.scale = (hi - lo) / 2 + m; d = v.data; d.validity_threshold, d.dilation_threshold, d.dilation_radius = .8, .95, 5.      # points inside walls and furniture see nothing: they take the light of their neighbours, else the walls get dark grain
        d.resolution_x, d.resolution_y, d.resolution_z = (int(max(4, round(e / STEP))) for e in hi - lo + 2 * m)
        for w in volumes(sc).values(): w.hide_viewport = w.hide_render = w != v
        S.glow(sc, False); vl.update(); vl.objects.active = v; v.select_set(True); bpy.ops.object.lightprobe_cache_bake(subset="ACTIVE"); v.select_set(False)
    if p: S.hide(p, not seen)
    if now: S.apply_preset(sc, now)
    vl.update(); print(f"BOUNCE {len(names)} light set-ups measured in {time.time() - t:.1f} s")


def strength(dark, lit, true):
    """How strong a volume must be so that dark + strength * (lit - dark) comes closest to the Cycles picture, in stops, over the pixels that matter."""
    L = np.array((.2126, .7152, .0722)); d, l, t = (np.concatenate([(p @ L).ravel() for p in q]) for q in (dark, lit, true)); m = (t > np.quantile(t, .10)) & (t < 3.); K = np.arange(.4, 5., .05); return float(K[np.argmin([np.abs(np.log2(np.maximum(d + k * (l - d), 1e-4) / np.maximum(t, 1e-4)))[m].mean() for k in K])])
