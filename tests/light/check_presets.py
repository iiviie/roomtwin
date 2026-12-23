"""Does one click on a light preset show in Blender what spec.with_preset says (and roomtwin.light scored)? Builds the room once, walks through every preset
in both directions and reads the lamps back: place, height, tilt, brightness, on or off, in the room or not, brightness of the screens.
    Blender -b --factory-startup --python-exit-code 3 --python tests/light/check_presets.py -- room.json [folder that holds roomtwin/]"""
import json, math, os, sys
import bpy
from mathutils import Euler, Vector

room, *more = sys.argv[sys.argv.index("--") + 1:]; sys.path.insert(0, more[0] if more else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from roomtwin import spec
from roomtwin.blend import scene as S, units

J = json.load(open(room)); S.build(J); sc = bpy.context.scene; bad = []; near = lambda a, b, tol: abs(a - b) <= tol


def leaning(w):
    """How far a stand leans and slants (lean_deg, roll_deg), as a rotation that can be taken out again."""
    e = [math.radians(a) for a in (-w.get("lean_deg", 0), w.get("roll_deg", 0), w.get("yaw_deg", 0))]; return Euler(e).to_matrix() @ Euler((0, 0, e[2])).to_matrix().inverted()


def seen(o):
    return not o.hide_render


def screen_nits(o):
    """Emission of the brightest material that calls itself a screen, in cd/m2."""
    for m in o.data.materials:
        if '"screen"' in m.get("rt_spec", ""):
            e = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value; return e * units.LM_PER_W if json.loads(m["rt_spec"]).get("nits", 0) > 0 else 0.
    return 0.


names = list(J["light_presets"])
for name in names + names[::-1]:                                    # both ways: nothing may stay behind from the preset before
    S.apply_preset(sc, name); bpy.context.view_layer.update(); K = spec.with_preset(J, name); want = {o["id"]: o for o in K["lights"]}; have = {o["rt_id"]: o for o in sc.objects if o.get("rt_role") == "fixture"}

    def ask(ok, what):
        if not ok: bad.append(f"{name}: {what}")
    for i, o in have.items():
        if i not in want: ask(not seen(o), f"{i} belongs to another preset (or was carried out) and still stands in the room")
    for i, w in want.items():
        o = have.get(i); ask(o is not None and seen(o), f"{i} is missing")
        if o is None: continue
        p = S.p_y(o.matrix_world.translation); ask(math.dist(p, w["pos"]) < .02 or w["kind"] == "fairy", f"{i} stands at {p}, not at {w['pos']}")
        lights = [c for c in o.children if c.type == "LIGHT"]; lm = sum(c.data.energy for c in lights if seen(c)) * units.LM_PER_W; ask(near(lm, w["lumens"] if w["on"] else 0, .02 * w["lumens"] + 1), f"{i} gives {lm:.0f} lm, not {w['lumens'] if w['on'] else 0}")
        if w["kind"] in ("ring", "panel") or w["kind"] == "lamp" and "tilt_deg" in w and w.get("style", "disc") in ("disc", "arm"):                              # Blender does not update the place of a hidden light: work it out
            c = lights[0]; M = o.matrix_world @ c.matrix_parent_inverse @ c.matrix_basis; f = M.to_3x3() @ Vector((0, 0, -1))
            if "pos" not in J["light_presets"][name].get("lights", {}).get(i, {}): f = leaning(w).inverted() @ f      # a stand that leans where it was measured: tilt_deg is the tilt of the head on the stand
            t = math.degrees(math.asin(max(-1, min(1, -f.normalized().z)))); yaw = math.degrees(math.atan2(f.x, -f.y)); ask(near(t, w.get("tilt_deg", 0), 1.5), f"{i} is tilted by {t:.0f} degrees, not {w.get('tilt_deg', 0)}")
            ask(abs(t) > 80 or near((yaw - w.get("yaw_deg", 0) + 180) % 360 - 180, 0, 2), f"{i} faces {yaw:.0f}, not {w.get('yaw_deg', 0)}")
            if w["kind"] == "ring": h = M.translation.z; ask(near(h, w["pos"][1] + spec.size_of(w)[1] if "size" in w else h, .06), f"the ring of {i} hangs at {h:.2f} m, not {w['pos'][1] + spec.size_of(w)[1]:.2f}")
    for q in K["objects"]:
        if q["kind"] in ("monitor", "laptop"):
            o = next(o for o in sc.objects if o.get("rt_id") == q["id"]); n = screen_nits(o); ask(near(n, float(q.get("nits", 0)), 1), f"{q['id']} shows {n:.0f} cd/m2, not {q.get('nits', 0)}")
for t in dict.fromkeys(bad): print("PRESET WRONG", t)
print("PRESETS", len(names), "ALL OK" if not bad else f"{len(set(bad))} WRONG"); assert not bad
