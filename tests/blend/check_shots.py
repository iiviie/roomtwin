"""Does every shot show what was planned, whatever was shown before it, with our code and with the keyframes alone?
    Blender -b --factory-startup --python-exit-code 3 --python tests/blend/check_shots.py"""
import copy, json, math, os, sys, tempfile, time
import bpy
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin import spec
from roomtwin.blend import scene as S, stage, subject, timeline as T, units, rendering as RR

J = {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]], "height": 2.6, "openings": [{"wall": 0, "kind": "window", "s0": 1., "s1": 2.2, "y0": .9, "y1": 2.1}]},
     "objects": [{"id": "desk", "kind": "desk", "pos": [0, 0, -1.2], "size": [1.4, .75, .6]}, {"id": "screen", "kind": "monitor", "pos": [.4, .75, -1.3], "on": "desk", "tags": ["screen_on"], "nits": 120}, {"id": "chair", "kind": "chair", "pos": [0, 0, -.5], "yaw_deg": 180},
                 {"id": "bag", "kind": "blob", "pos": [1.4, 0, 1.]}, {"id": "shirt", "kind": "box", "size": [.3, .1, .3], "pos": [1.4, .5, 1.], "on": "bag"}],
     "lights": [{"id": "tube", "kind": "tube", "pos": [0, 2.2, -1.45], "lumens": 1500, "cct": 5000}, {"id": "ring", "kind": "ring", "pos": [-1.5, 0, 1.], "yaw_deg": 120, "size": [.3, 1.5, .3], "tilt_deg": 0, "lumens": 900, "cct": 4500, "on": False},
                {"id": "lamp", "kind": "lamp", "pos": [-.5, .75, -1.3], "stands_on": "desk", "lumens": 200, "cct": 2700}, {"id": "sun", "kind": "window", "pos": [-.4, 1.5, -1.45], "size": [1.1, 1.1], "lumens": 5000, "cct": 6500, "on": False}],
     "light_presets": {"Evening": {"lights": {"tube": {"on": True}, "lamp": {"on": True}}, "wb": 4000, "exposure": .5}, "Day": {"lights": {"sun": {"on": True}}, "wb": 6000, "exposure": -.5},
                       "Ring near": {"lights": {"ring": {"on": True, "pos": [.6, 0, .2], "yaw_deg": 200, "size": [.3, 1.2, .3], "tilt_deg": 15}, "lamp": {"hide": True}, "screen": {"on": False}}, "add": [{"id": "sheet", "kind": "panel", "pos": [-1., 1.1, 0], "yaw_deg": 90, "size": [1., 1.4], "lumens": 80, "cct": 4500, "on": True}], "wb": 4500}},
     "subject": {"pos": [0, 0, .4], "yaw_deg": 0, "pose": "talking", "height": 1.75, "seat_h": .45},
     "shots": [{"name": "1 talk", "pos": [.5, 1.2, 1.4], "look_at": [0, 1.1, 0], "preset": "Evening", "exposure": .25, "subject": {"pos": [0, 0, -.2], "yaw_deg": -30, "pose": "talking", "seat_h": .45}, "score": 80, "scores": {"frame": 85, "light": 75}, "idea": {"name": "one third"}, "steps": ["Sit."], "group": "talk"},
               {"name": "2 desk", "pos": [1.6, 1.4, .4], "look_at": [0, .9, -.8], "preset": "Ring near", "exposure": -.75, "subject": {"pos": [0, 0, -.62], "yaw_deg": 180, "pose": "seated", "seat_h": .45, "seat": "desk"}, "dress": [{"id": "bag", "do": "take_away"}, {"id": "lamp", "do": "take_away"}]},
               {"name": "3 stand", "pos": [0, 1.5, 1.3], "look_at": [0, 1.4, 0], "aspect": "9:16", "preset": "Day", "exposure": -1.5, "subject": {"pos": [0, 0, -.3], "yaw_deg": 45, "pose": "standing"}, "moves": {"chair": {"pos": [-1.5, 0, 0], "yaw_deg": 90}}, "dress": [{"id": "bag", "do": "move", "pos": [-1.5, 0, -1], "yaw_deg": 90}]},
               {"name": "4 desk top", "pos": [0, 1.6, -.2], "look_at": [0, .75, -1.2], "preset": "Evening", "exposure": .1, "subject": None, "moves": {"chair": {"absent": True}}}]}
ids = S.build(copy.deepcopy(J)); sc = bpy.context.scene; shots = {o.name[0]: o for o in bpy.data.collections["Shots"].objects}; p = bpy.data.objects["Subject"]; near = lambda a, b, t=.01: (Vector(a) - Vector(b)).length < t
seen = lambda o: not o.hide_render and not o.hide_viewport; where = lambda i: S.p_y((ids[i].matrix_world if seen(ids[i]) else S.world(ids[i])).translation)      # Blender does not update the place of what is hidden


def look(k):
    """What a shot promises, read back from the scene after Blender has evaluated it."""
    head = next(c for c in p.children if c.get("rt_part") == "head"); ring = ids["ring"]; q = next(s for s in J["shots"] if s["name"][0] == k)
    assert sc.camera == shots[k] and abs(sc.view_settings.exposure - q["exposure"]) < 1e-4 and abs(sc.view_settings.white_balance_temperature - J["light_presets"][q["preset"]]["wb"]) < 1, (k, sc.view_settings.exposure)
    assert seen(ids["bag"]) == (k != "2") == seen(ids["shirt"]) and seen(ids["chair"]) == (k != "4"), k
    assert near(where("bag"), [-1.5, 0, -1] if k == "3" else [1.4, 0, 1.]) and abs(where("shirt")[1] - .5) < .01 and near(where("shirt"), [-1.5, .5, -1] if k == "3" else [1.4, .5, 1.]), (k, where("shirt"))
    assert near(where("chair"), {"1": [0, 0, -.2], "2": [0, 0, -.62], "3": [-1.5, 0, 0], "4": [0, 0, -.5]}[k]) or k == "4", (k, where("chair"))
    assert near(where("ring"), [.6, 0, .2] if k == "2" else [-1.5, 0, 1.]) and seen(ids["lamp"]) == (k != "2"), k
    body = [o for o in sc.objects if o.type == "MESH" and seen(o) and o.visible_get() and "Subject" in o.name and o.get("rt_part") is None]; assert len(body) == (k != "4"), (k, [o.name for o in body])
    if k == "4": return
    b = body[0]; assert b.data["rt_pose"] == q["subject"]["pose"] and near(S.p_y(b.matrix_world.translation), q["subject"]["pos"]), (k, b.data["rt_pose"])
    f = head.matrix_world.to_3x3() @ Vector((0, -1, 0)); to = (sc.camera.matrix_world.translation - head.matrix_world.translation).normalized(); a = math.degrees(f.normalized().angle(to)); assert (a < 14) if k != "2" else a > 20, f"{k}: the face looks {a:.0f} degrees past the camera"
    if k == "2": assert abs(Vector(b.data["kp_hand_l"]).z - .77) < .02 and (b.matrix_world @ Vector(b.data["kp_hand_l"])).y > .85, "hands lie on the desk"


for k in "1234" "4321" "1324" "11": RR.goto(sc, shots[k]); look(k)
print("SHOTS shown in any order")
d = {o.get("rt_id"): o for o in sc.objects if o.get("rt_role") == "fixture"}; RR.goto(sc, shots["2"]); assert seen(d["sheet"]); RR.goto(sc, shots["1"]); assert not seen(d["sheet"]); print("SHOTS a lamp that belongs to one light set-up leaves with it")
ids["bag"].location.x += .3; RR.goto(sc, shots["3"]); RR.goto(sc, shots["1"]); assert near(where("bag"), [1.7, 0, 1.]); ids["bag"].location.x -= .3; print("SHOTS what somebody moved by hand stays moved")

T.register(); RR.goto(sc, shots["1"]); sc.view_settings.exposure = 2.
sc.frame_set(1); assert sc.view_settings.exposure == 2.                                                     # the same frame again (a render does that): nothing changes
for f in (2, 3, 4, 3, 1): sc.frame_set(f); look(str(f))
T.unregister(); print("SHOTS the arrow keys show whole shots (add-on)")

J2 = copy.deepcopy(J); t = time.time(); T.write(sc); print(f"SHOTS keyframes written in {time.time() - t:.2f} s"); T.wake(sc)
f = os.path.join(tempfile.mkdtemp(), "t.blend"); bpy.ops.wm.save_as_mainfile(filepath=f); bpy.ops.wm.open_mainfile(filepath=f); sc = bpy.context.scene; shots = {o.name[0]: o for o in bpy.data.collections["Shots"].objects}; p = bpy.data.objects["Subject"]; ids = {o["rt_id"]: o for o in sc.objects if "rt_id" in o}
for f in (2, 3, 4, 1, 3, 2, 4): sc.frame_set(f); look(str(f))
print("SHOTS the arrow keys show whole shots without the add-on")
T.on_load(); sc.view_settings.exposure = 2.; sc.frame_set(sc.frame_current); assert sc.view_settings.exposure == 2.; T.before_save(); assert sc["rt_keys"] == "awake"; T.after_save(); assert sc["rt_keys"] == "asleep"; print("SHOTS the keyframes sleep while the add-on drives")
Q = [(q, bpy.data.objects[q["rt_for"]]) for q in bpy.data.collections[T.STAND_INS].objects]; assert Q
for f in (1, 2, 3, 4):
    T.wake(sc); sc.frame_set(f); here = {o.name for q, o in Q if not (q.hide_render and o.hide_render)}; T.sleep(sc); assert all(o.hide_render == (o.name not in here) for _, o in Q), (f, here)
print("SHOTS a file opened or saved at any shot keeps its things, not only their stand-ins"); print("SHOTS ALL OK")
