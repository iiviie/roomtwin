"""What scene.build promises besides nice objects: sessions, tidy, calibrated photo cameras, own meshes, doors that open the right way,
people on low seats, day and dusk behind the window.    Blender -b --factory-startup --python-exit-code 3 --python tests/blend/check_scene.py"""
import json, math, os, sys, tempfile
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin import spec
from roomtwin.blend import scene as S, subject, units

tmp = tempfile.mkdtemp(); v = np.array([[-.3, 0, -.2], [.3, 0, -.2], [.3, 0, .2], [-.3, 0, .2], [0, .5, 0]], np.float32); f = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]])
np.savez(os.path.join(tmp, "tent.npz"), v=v, f=f, g=np.array([0, 0, 1, 1, 1, 1]), groups=json.dumps([{"name": "floor", "mat": {"kind": "plastic"}}, {"name": "cloth", "mat": {"kind": "fabric", "color": "#aa3322"}}]))
wall = lambda w, s, y, off=0.: dict(zip(("pos", "yaw_deg"), spec.on_wall({"room": ROOM}, w, s, y, off)))
ROOM = {"polygon_xz": [[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]], "height": 2.6, "openings": [{"wall": 0, "kind": "window", "s0": 1., "s1": 2.2, "y0": .9, "y1": 2.1, "transoms": [1.8], "mullions": [.4], "leaves": [1]},
        {"wall": 1, "kind": "door", "s0": 1., "s1": 1.8, "y0": 0, "y1": 2.05, "hinge": "left", "open_deg": 80}, {"wall": 2, "kind": "door", "s0": 1., "s1": 1.8, "y0": 0, "y1": 2.05, "hinge": "right", "open": True}]}
J = {"schema": spec.SCHEMA, "room": ROOM, "objects": [
        {"id": "table", "kind": "table", "pos": [0, 0, 0], "size": [.8, .5, .5], "sessions": {"B": {"pos": [1, 0, .5], "yaw_deg": 90}}}, {"id": "mug", "kind": "mug", "pos": [.1, .5, 0], "on": "table"},
        {"id": "heap", "kind": "blob", "pos": [-1, 0, .5], "size": [.6, .3, .5], "tidy": "remove"}, {"id": "sock", "kind": "clutter", "proxy": "box", "pos": [-1, .3, .5], "on": "heap"},
        {"id": "tent", "kind": "mesh", "mesh": "tent.npz", "pos": [1, 0, -1], "yaw_deg": 90, "parts": [{"group": "floor", "mat": "#00ff00"}]}, {"id": "gone", "kind": "mesh", "mesh": "not_there.npz", "pos": [-1, 0, -1], "size": [.5, .4, .3]},
        {"id": "chair", "kind": "chair", "pos": [0, 0, 1]}],
     "lights": [{"id": "sun", "kind": "window", "size": [1.2, 1.2], "lumens": 6000, "cct": 6500, "on": False, **wall(0, 1.6, 1.5)}, {"id": "lamp", "kind": "lamp", "pos": [.2, .5, .1], "stands_on": "table", "lumens": 300, "cct": 2700}],
     "light_presets": {"Evening": {"lights": {"lamp": {"on": True}}, "wb": 4000}, "Day": {"lights": {"sun": {"on": True}}, "wb": 6000}}, "subject": {"pos": [0, 0, .5], "yaw_deg": 0, "pose": "seated", "seat_h": .12},
     "shots": [{"name": "low", "pos": [0, 1, 1.4], "look_at": [0, .6, 0], "preset": "Evening", "why": ["because"], "fix": ["tidy"]}, {"name": "on a chair", "pos": [0, 1, 1.4], "look_at": [0, .6, 0], "preset": "Day", "subject": {"pos": [.3, 0, .2], "yaw_deg": 0, "pose": "talking", "seat_h": .45}}]}
json.dump(J, open(os.path.join(tmp, "room.json"), "w"))


def box(o): c = [o.matrix_world @ Vector(q) for q in o.bound_box]; return np.array([[min(p[i] for p in c) for i in range(3)], [max(p[i] for p in c) for i in range(3)]])
def near(a, b, tol=.01): return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)


# a photo camera must project like the calibrated one
K = [[900., 0, 410.], [0, 900., 520.], [0, 0, 1]]; a, b = .5, -.2; Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
R = Rx @ Ry @ np.diag([1., -1, -1]); eye = np.array([.7, 1.4, 1.2]); cam = {"name": "IMG_1", "K": K, "R": R.tolist(), "t": (-R @ eye).tolist(), "width": 768, "height": 1024}
ids = S.build(os.path.join(tmp, "room.json"), session="B", cams=[cam]); sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = 768, 1024; o = bpy.data.objects["IMG_1"]
for p in ([.0, .5, .0], [-.8, 1.2, -.9]):
    q = np.array(K) @ (R @ np.array(p) + np.array(cam["t"])); w = world_to_camera_view(sc, o, S.p_z(p)); assert near([w.x * 768, (1 - w.y) * 1024], q[:2] / q[2], .05), (w, q)
assert S.find_layer(bpy.context.view_layer.layer_collection, "Photo cameras").hide_viewport; print("SCENE photo camera projects like K, R, t")

assert S.twins([{"id": "a", "kind": "laptop", "pos": [0, .7, 0]}, {"id": "b", "kind": "laptop", "pos": [.01, .7, 0]}, {"id": "c", "kind": "laptop", "pos": [.4, .7, 0]}]) == [("a", "b")]

# session B, and what stands on the table goes along only when room.json says so
assert near(S.p_y(ids["table"].matrix_world.translation), [1, 0, .5]) and ids["mug"].parent == ids["table"] and ids["lamp"].parent == ids["table"]; print("SCENE session B places the table; mug and lamp follow it when it is moved")

# tidy: one switch for the heap and what lies on it
seen = lambda n: n in bpy.context.view_layer.objects
assert seen(ids["heap"].name) and seen(ids["sock"].name); S.set_tidy(sc, True); assert not seen(ids["heap"].name) and not seen(ids["sock"].name) and seen(ids["table"].name); S.set_tidy(sc, False); assert seen(ids["heap"].name); print("SCENE tidy hides the heap and the thing on it")

# meshes: our own file with named groups, turned by 90 degrees; a missing one becomes a lump of the right size
t = ids["tent"]; assert near(box(t)[1] - box(t)[0], [.4, .6, .5]) and [json.loads(m["rt_spec"]).get("color") for m in t.data.materials if m.users][-1] == "#00ff00", [m["rt_spec"] for m in t.data.materials]
g = ids["gone"]; assert g["rt_missing_mesh"] and near(box(g)[1] - box(g)[0], [.5, .3, .4], .02); print("SCENE own mesh with named parts; a missing mesh is a lump of the right size")

# the live view needs a probe in front of every mirror, looking out of it
m = S.build_object({"id": "m", "kind": "frame", "mirror": True, "size": [.4, 1.2, .03], "pos": [-1.9, .5, 0], "yaw_deg": 90}, bpy.data.collections["Furniture"], {}); bpy.context.view_layer.update(); q = next(o for o in sc.objects if o.type == "LIGHT_PROBE"); z = q.matrix_world.to_3x3() @ Vector((0, 0, 1)); assert z.normalized().x > .99 and -1.95 < q.matrix_world.translation.x < -1.8, (z, q.matrix_world.translation); bpy.data.objects.remove(q); bpy.data.objects.remove(m); print("SCENE mirrors get a reflection probe")

# doors: hinge left / right as seen from inside, the leaf swings into the room
for i, n in ((1, "left"), (2, "right")):
    leaf = next(o for o in sc.objects if o.name.startswith(f"Door {i}.0 leaf")); W = spec.walls(J)[i]; hinge = leaf.matrix_world.translation; tip = leaf.matrix_world @ Vector(((.7 if leaf.bound_box[6][0] > .3 else -.7), 0, 0)); mid = W["A"] + W["u"] * 1.4; into = lambda p: (np.array([p.x, -p.y]) - W["A"]) @ W["n"]
    right_of_viewer = np.cross([-W["n"][0], 0, -W["n"][1]], [0, 1, 0])[[0, 2]]; side = (np.array([hinge.x, -hinge.y]) - mid) @ right_of_viewer; assert into(tip) > .6 and (side > 0) == (n == "right"), (n, into(tip), side)
print("SCENE doors open into the room from the right hinge")

# light: dusk behind the window in the evening, bright day when the window light is on
view = next(o for o in sc.objects if "rt_area" in o); S.apply_preset(sc, "Evening"); assert view.data.polygons[0].material_index == 0; S.apply_preset(sc, "Day"); assert view.data.polygons[0].material_index == 1; S.apply_preset(sc, "Evening")
assert ids["sun"]["rt_outside"] == view.name and not ids["sun"]["rt_on"]; print("SCENE the view outside follows the window light")

# people: feet on the floor and hips on the seat at any seat height, the chair only comes along to chair height
from roomtwin.blend import rendering as RR
for h in (.12, .30, .45, .6):
    p = subject.set_pose(bpy.data.objects["Subject"], "seated", h); z = [q.co.z for q in p.data.vertices]; P = subject.keypoints_world(p); assert -.005 < min(z) < .004 and .05 < p.data["kp_hips"][2] - h < .13, (h, min(z)); assert all(.38 < (Vector(p.data["kp_hip_" + s]) - Vector(p.data["kp_knee_" + s])).length < .47 for s in "lr"), h
shots = {o.name: o for o in bpy.data.collections["Shots"].objects}; c0 = ids["chair"].location.copy(); RR.goto(sc, shots["low"]); p = bpy.data.objects["Subject"]; assert abs(p.data["rt_seat_h"] - .12) < .01 and near(ids["chair"].location, c0); RR.goto(sc, shots["on a chair"]); assert p.data["rt_pose"] == "talking" and near(ids["chair"].location, p.location) and "Better: tidy" in shots["low"]["rt_why"]
print("SCENE seat heights from mattress to bar stool; shots restore them")
sc.camera = o = bpy.data.objects["IMG_1"]; n = len(sc.timeline_markers); sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = sc.render.resolution_y = 16; sc.render.filepath = os.path.join(tmp, "t.png"); RR.render(sc); assert sc.camera == o and len(sc.timeline_markers) == n > 0 and all(m.camera for m in sc.timeline_markers); print("SCENE a picture through a photo camera is not switched to the first shot")
S.build({k: v for k, v in J.items() if k not in ("shots", "objects", "lights", "light_presets")} | {"objects": [], "lights": []}); assert bpy.context.scene.camera.name == "Overview" and S.spec_.inside(J, bpy.context.scene.camera.location.x, -bpy.context.scene.camera.location.y) if hasattr(S.spec_, "inside") else bpy.context.scene.camera.name == "Overview"; print("SCENE a room without shots opens on an overview"); print("SCENE ALL OK")

# a wardrobe door that stands ajar turns its front, mirror included, about the hinge on the outside
J["objects"] = [{"id": "w", "kind": "wardrobe", "pos": [0, 0, 0], "size": [1, 2, .5], "doors": 2, "mirror": [-.4, .5, -.1, 1.7], "ajar": {"0": 10}}]; J["lights"] = []; J.pop("shots"); J.pop("light_presets"); me = S.build(J)["w"].data
k = next(i for i, m in enumerate(me.materials) if json.loads(m["rt_spec"])["kind"] == "mirror"); nn = max((p for p in me.polygons if p.material_index == k), key=lambda p: (round(p.area, 4), -p.normal.y)).normal; assert abs(math.degrees(math.atan2(nn.x, -nn.y)) + 10) < .5, nn[:]; print("SCENE a door ajar turns its mirror towards its hinge")

# a person who starts hidden leaves the chair where it was measured until somebody shows them
J["objects"] = [{"id": "chair", "kind": "chair", "pos": [0, 0, 1]}]; J["subject"]["hidden"] = True; J["subject"]["seat_h"] = .45; J["shots"] = [{"name": "a", "pos": [0, 1, 1.4], "look_at": [0, .6, 0]}]; ids = S.build(J); sc = bpy.context.scene; ch = ids["chair"]; RR.goto(sc, bpy.data.objects["a"])
assert near(S.p_y(ch.location), [0, 0, 1]) and ids["subject"].hide_render; S.show_person(sc, True); assert near(S.p_y(ch.location), [0, 0, .5]) and not ids["subject"].hide_render; print("SCENE a hidden person moves no chair")

# the browser's baker builds the room without its light set-ups, but the room still names the one it starts with
S.build({**{k: v for k, v in J.items() if k != "shots"}, "light_presets": {}, "start_preset": "Daylight"}); print("SCENE a start preset that is not there does no harm")
