"""Headless check of the "Room" panel: does everything it draws exist, do the buttons do what they say, does the live number agree with the plan?
    Blender -b room.blend --python-exit-code 3 --python tests/blend/check_panel.py
What this cannot check is how it looks: tests/blend/see_panel.py opens a window for that."""
import json, math, os, sys, time
import bpy
from bpy_extras.object_utils import world_to_camera_view as wv
from mathutils import Vector
if not hasattr(bpy.types, "ROOM_PT_shots"):
    import runpy; runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../addon/roomtwin_panel/__init__.py"), run_name="__main__")
M = lambda n: sys.modules[bpy.types.ROOM_PT_shots.__module__.rsplit(".", 1)[0] + "." + n]; core, live, ops, ui = (M(n) for n in ("core", "live", "ops", "ui")); S, state = core.S, core.state
sc = bpy.context.scene; ICONS = {i.identifier for i in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items}; print("TEST panel from", bpy.types.ROOM_PT_shots.__module__); R = bpy.ops.room


class Fake:
    """Stands in for a panel's layout: notes every text, fails on anything that does not exist."""
    texts = []; tips = {}
    def __init__(self): self.__dict__["ok"] = True
    def _sub(self, *a, **k): return Fake()
    row = column = box = grid_flow = split = _sub
    def icon(self, k): assert k.get("icon", "NONE") in ICONS, k["icon"]
    def label(self, text="", **k): self.icon(k); Fake.texts.append(text)
    def separator(self, **k): pass
    def progress(self, factor=0, text="", **k): assert 0 <= factor <= 1, factor; Fake.texts.append(text)
    def prop(self, d, p, **k):
        self.icon(k); q = d.bl_rna.properties[p]; getattr(d, p); Fake.texts.append(k.get("text", q.name)); Fake.tips[p] = q.description
        if q.type == "ENUM": Fake.tips[p] = min((i.description for i in q.enum_items), key=len)      # Blender shows the text of the choice under the mouse: the shortest one counts
    def operator(self, i, **k):
        self.icon(k); a, b = i.split("."); t = getattr(getattr(bpy.ops, a), b).get_rna_type(); c = next(c for c in ops.CLASSES if c.bl_idname == i); Fake.tips[i] = getattr(c, "bl_description", "") or c.description(None, type("P", (), {"i": 0, "everything": False})); Fake.texts.append(k.get("text", t.name))
        class O:
            def __setattr__(s, n, v): assert n in t.properties, (i, n)
        return O()
    def template_list(self, ul, _id, d, p, ad, ap, **k): assert hasattr(bpy.types, ul); getattr(d, p); getattr(ad, ap)


class Ctx:
    """Blender without a window has no region: 300 pixels wide."""
    region = type("R", (), {"width": 300}); region_data = None; scene = sc; preferences = bpy.context.preferences; screen = bpy.context.screen


def draw_all():
    Fake.texts = []
    for c in ui.CLASSES[2:]:
        if c.poll(Ctx): c.draw(type("P", (), {"layout": Fake()})(), Ctx)
    return " ".join(Fake.texts)


def clock(until, most=60):
    """What the timer does in a window."""
    t = time.time()
    while not until():
        assert time.time() - t < most, (live.job, live.now, live.notes); live._tick(); time.sleep(.02)


def show(o): R.step(d=0) if sc.camera == o else core.RR.goto(sc, o)


live.scene = lambda: sc; t = draw_all(); print("TEST draws", len(Fake.texts), "texts"); assert all(len(v) > 15 for v in Fake.tips.values()), {k: v for k, v in Fake.tips.items() if len(v) <= 15}
jargon = ("preset", "MCU", "BROLL", "cct", "lumens", "EEVEE", "Cycles", "subject"); assert not [w for w in jargon if w in t + " ".join(Fake.tips.values())], [w for w in jargon if w in t + " ".join(Fake.tips.values())]

L = ops.listed(sc); assert len(L) >= 4 and [o.name for o in L] == [s["name"] for s in core.direct().spec.in_order([ops.full(o) for o in core.shots()]) if s.get("by") == "direct" and s["when"] == "night" and s["aspect"] == "16:9"] and all(ops.full(o)["when"] == "night" and ops.full(o)["aspect"] == "16:9" for o in L); assert sc.camera == L[0], "opens on the first planned shot"
R.step(d=1); assert sc.camera == L[1]; R.step(d=-1); assert sc.camera == L[0]; sc.rt_shape = "9:16"; assert sc.camera == ops.listed(sc)[0] and sc.render.resolution_y > sc.render.resolution_x; sc.rt_when = "day"; assert ops.full(sc.camera)["when"] == "day"; sc.rt_kind = "look"; assert ops.listed(sc) and not ops.full(sc.camera).get("by"); print("TEST the lists: evening and day, sideways and upright, looking around")
sc.rt_kind = "all"; sc.rt_when, sc.rt_shape = "night", "16:9"; draw_all()

for o in ops.listed(sc)[:3]:
    show(o); live.now["of"] = None; clock(lambda: live.now["score"] and live.now["exact"] and live.now["of"] == state.key(sc)); q, s = ops.full(o), live.now["score"]; assert abs(s["score"] - q["score"]) <= 1.6, (o.name, s, q["scores"])
v = next(o for o in core.shots() if not ops.full(o).get("by")); n = v.get("rt_preset"); v["rt_preset"] = ""; show(ops.listed(sc)[1]); show(v); assert sc["rt_preset"] == core.stage.at_home(sc), "a view that says nothing about its light shows the room as it is, not the lamps of the shot before"; v["rt_preset"] = n or ""; show(ops.listed(sc)[0])
print("TEST the live number is the number of the plan"); t = time.perf_counter(); [state.key(sc) for _ in range(50)]; t = 20 * (time.perf_counter() - t); assert t < 3, t; print(f"TEST a look at the scene takes {t:.2f} ms")
show(ops.listed(sc)[0]); clock(lambda: live.now["score"] and live.now["exact"] and live.now["of"] == state.key(sc)); o = sc.camera; was = o.location.copy(); before = live.now["score"]["score"]; o.location.z += .5; clock(lambda: live.now["score"] and live.now["of"] == state.key(sc) and live.now["exact"]); after = live.now["score"]["score"]; assert live.changed() and after < before - 5 and "You changed this frame" in draw_all(), (o.name, before, after, live.changed()); R.back(); assert (o.location - was).length < 1e-5; live._tick(); assert not live.changed(); print("TEST moving the camera changes the points, going back undoes it")

eyes = lambda: S.person().matrix_world @ Vector(S.person().data["kp_eyes"]); show(next(o for o in core.shots() if ops.full(o).get("group") == "talk" and ops.full(o)["aspect"] == "16:9"))
for w, x in (("L", 1 / 3), ("C", .5), ("R", 2 / 3)): R.aim(where=w); v = wv(sc, sc.camera, eyes()); assert abs(v.x - x) < .003 and abs(v.y - .66) < .003
S.person().rt_pose_ui = "talking"; R.here(x=.4, y=.6); bpy.context.view_layer.update(); p = S.person(); assert (p.location - Vector((.4, .6, 0))).length < 1e-5; ch = next(o for o in sc.objects if o.get("rt_seat")); assert (ch.location - p.location).to_2d().length < 1e-4; assert state.view(sc)["subject"]["seat"] == ch["rt_id"]; p.rt_pose_ui = "standing"; assert (ch.location - p.location).length > .1; print("TEST the chair comes along, and goes home when I stand up")
R.face(angle=0); bpy.context.view_layer.update(); f = p.matrix_world.to_3x3() @ Vector((0, -1, 0)); d = sc.camera.location - p.location; d.z = 0; assert f.dot(d.normalized()) > .999; h = p.data["rt_height"]; p.rt_tall_ui = 168; assert abs(p.data["rt_height"] - 1.68) < .01 and abs(state.view(sc)["subject"]["height"] - 1.68) < .01; p.rt_tall_ui = 100 * h
c = sc.camera.data
for k in ("0.5x", "1x", "2x", "front"): c.rt_lens_ui = k; assert c["rt_lens"] == k
c.rt_lens_ui = "1x"; c.rt_aspect_ui = "9:16"; assert sc.render.resolution_y > sc.render.resolution_x; c.rt_aspect_ui = "16:9"; sc.camera.rt_cm = 131; assert abs(sc.camera.location.z - 1.31) < 1e-5

R.back(); ring = next(o for o in core.lamps(sc) if o["rt_kind"] == "ring"); ring.rt_on_ui = True; ring.rt_dim_ui = 50; full = next(l["lumens"] for l in json.loads(sc["rt_lights"]) if l["id"] == ring["rt_id"]); assert abs(ring["rt_lumens"] - full / 2) < 1; sc.camera.location.x += .05; n = len(core.shots()); name = sc.camera.name; R.keep(); k = sc.camera; q = ops.full(k); assert len(core.shots()) == n + 1 and q["by"] == "me" and k in ops.listed(sc) and len(sc.timeline_markers) == n + 1 and "rt_new" not in k
ring.rt_on_ui = False; R.step(d=1); show(k); assert ring["rt_on"] and abs(ring["rt_lumens"] - full / 2) < 1; show(bpy.data.objects[name]); print("TEST a kept frame comes back with its light"); show(k); R.delete(); assert len(core.shots()) == n and len(sc.timeline_markers) == n
for i in (-2, -1): R.setup(i=i); draw_all(); assert any(o["rt_on"] for o in core.lamps(sc)) and -8 <= sc.view_settings.exposure <= 8, "today must not be a dark room"
tube = next(o for o in core.lamps(sc) if o["rt_kind"] == "tube"); tube.rt_on_ui = not tube["rt_on"]; want = tube["rt_on"]; o = sc.camera; R.keep_light(); assert ops.full(o)["preset"] == o["rt_preset"]; R.step(d=1); show(o); assert tube["rt_on"] == want; print("TEST the light is kept with the shot")
w = next(q for q in sc.objects if q.get("rt_kind") == "wardrobe"); at = w.location.copy(); w.location.x += .2; J = state.room(sc); assert abs(next(q for q in J["objects"] if q["id"] == w["rt_id"])["pos"][0] - at.x - .2) < 1e-3; w.location = at; sc.rt_tidy_ui = True; n = len(state.room(sc)["objects"]); sc.rt_tidy_ui = False; assert n <= len(state.room(sc)["objects"]); print("TEST furniture moved by hand reaches the scorers")

if core.project_python():
    show(L[0]); v = sc.camera; v.location.x += .35; v.rotation_euler.z += .12; bpy.context.view_layer.update(); live._tick(); R.improve(); assert live.job; draw_all(); clock(lambda: not live.job, 200); a = live.better["answer"]; assert a["shots"], live.better; draw_all(); n = len(core.shots()); R.better(); assert len(core.shots()) == n + 1 and ops.full(sc.camera)["score"] == a["shots"][0]["score"]; print("TEST improve:", a["note"], [c["say"] for c in a["changes"]])
    show(L[0]); R.advise(); clock(lambda: not live.job, 100); t = draw_all(); A = json.loads(L[0]["rt_advice"])["ladder"]; assert A and A[0]["title"] in t
    for i, r in enumerate(A): R.setup(i=i); draw_all(); live.now["of"] = None; clock(lambda: live.now["exact"] and live.now["of"] == state.key(sc)); assert abs(live.now["score"]["score"] - r["points"]) < 2, (r["title"], r["points"], live.now["score"])
    print("TEST advice, shown and rated again:", [(r["title"], r["points"]) for r in A])
    mine = {o.name for o in core.shots() if ops.full(o).get("by") != "direct"}; R.find("EXEC_DEFAULT", when="night", shape="16:9", kind="detail", seat="any"); clock(lambda: not live.job, 200); new = [o for o in core.shots() if ops.full(o).get("by") == "direct" and (ops.full(o)["group"], ops.full(o)["when"], ops.full(o)["aspect"]) == ("detail", "night", "16:9")]; assert len(new) >= 2 and sc.camera in new and all(ops.full(o)["group"] == "detail" for o in new) and mine <= {o.name for o in core.shots()}, live.notes; draw_all(); print("TEST found", [o.name for o in new], live.notes["find"])
if not bpy.data.collections.get("Photo cameras"): C = bpy.data.collections.new("Photo cameras"); sc.collection.children.link(C); S.build_photo_cameras([{"name": "IMG_1", "K": [[900, 0, 380], [0, 900, 510], [0, 0, 1]], "R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "t": [0, 1.4, 2], "width": 768, "height": 1024}], C)
first = sorted(o.name for o in bpy.data.collections["Photo cameras"].objects)[0]
sc.rt_kind = "all"; R.photo(); assert sc.camera.name == first and (sc.render.resolution_x, sc.render.resolution_y) == (1440, 1920) and first in draw_all(); R.step(d=1); assert sc.camera in core.shots(); print("TEST look from a photo and back")
sc.frame_set(2); assert sc.camera == next(m.camera for m in sc.timeline_markers if m.frame == 2); live.unregister(); print("TEST ALL OK")
