"""Headless check of the installed panel: is it registered with auto-run OFF, does every button / property it draws exist,
do the operators do what they say?   Blender -b room.blend --python-exit-code 3 --python tests/blend/check_panel.py   (after build_extension.sh --install)
What this cannot check: how it looks. No window is opened."""
import bpy, math, sys, json, time
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view as wv
sc = bpy.context.scene
print("TEST auto-run scripts allowed:", bpy.app.autoexec_fail is not None and bpy.context.preferences.filepaths.use_scripts_auto_execute, "| scripts blocked in file:", bpy.app.autoexec_fail)
if not hasattr(bpy.types, "ROOM_PT_shots"):          # not installed: run from the repo like `--python __init__.py` does
    import importlib.util, os; p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon", "roomtwin_panel", "__init__.py"); sp = importlib.util.spec_from_file_location("roomtwin_panel", p); M = importlib.util.module_from_spec(sp); sys.modules["roomtwin_panel"] = M; sp.loader.exec_module(M); M.register(); print("TEST registered from the repo")
else: print("TEST registered by the extension:", bpy.types.ROOM_PT_shots.__module__); M = sys.modules[bpy.types.ROOM_PT_shots.__module__]


class Fake:      # records what a panel draws and fails on anything that does not exist
    n = 0
    def __init__(self): self.__dict__["scale_y"] = 1
    def _sub(self, *a, **k): return Fake()
    row = column = box = grid_flow = split = _sub
    def label(self, **k): Fake.n += 1
    def separator(self, **k): pass
    def progress(self, **k): Fake.n += 1; assert 0 <= k["factor"] <= 1
    def prop(self, d, p, **k):
        Fake.n += 1; q = p.strip('[]"'); assert p in d.bl_rna.properties or q in d, (d, p); getattr(d, p)
        ic = k.get("icon"); assert ic is None or ic in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items, ic
    def operator(self, i, **k):
        Fake.n += 1; a, b = i.split("."); t = getattr(getattr(bpy.ops, a), b).get_rna_type(); ic = k.get("icon"); assert ic is None or ic in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items, ic
        class O: 
            def __setattr__(s, n, v): assert n in t.properties, (i, n)
        return O()
    def template_list(self, ul, _id, d, p, ad, ap, **k): Fake.n += 1; assert hasattr(bpy.types, ul); getattr(d, p); getattr(ad, ap)


def draw_all():
    for n in ("shots", "frame", "me", "light", "check"): c = getattr(bpy.types, "ROOM_PT_" + n); c.draw(type("P", (), {"layout": Fake()})(), bpy.context)


draw_all(); print("TEST panels draw,", Fake.n, "widgets")
S0 = M.shots(sc); eyes = lambda: M.person().matrix_world @ Vector(M.person().data["kp_eyes"])
bpy.ops.room.step(d=1); assert sc.camera == S0[1], sc.camera; print("TEST next ->", sc.camera.name, sc.render.resolution_x, "x", sc.render.resolution_y, "| light:", sc["rt_preset"])
assert sc.render.resolution_y > sc.render.resolution_x; bpy.ops.room.step(d=-1); assert sc.camera == S0[0]
for w, x in (("L", 1 / 3), ("C", .5), ("R", 2 / 3)):
    bpy.ops.room.aim(where=w); v = wv(sc, sc.camera, eyes()); print("TEST frame me", w, round(v.x, 3), round(v.y, 3)); assert abs(v.x - x) < .003 and abs(v.y - .66) < .003
sc.cursor.location = (.4, .6, 0); bpy.ops.room.here(); bpy.context.view_layer.update(); assert (M.person().location - Vector((.4, .6, 0))).length < 1e-5
bpy.ops.room.face(angle=0); bpy.context.view_layer.update(); p = M.person(); f = p.matrix_world.to_3x3() @ Vector((0, -1, 0)); d = (sc.camera.location - p.location); d.z = 0; print("TEST facing the camera, dot", round(f.dot(d.normalized()), 4)); assert f.dot(d.normalized()) > .999
ch = next(o for o in sc.objects if o.get("rt_kind") == "office_chair"); assert (ch.location - p.location).length < 1e-5; print("TEST chair came along")
for n in json.loads(sc["rt_presets"]):
    bpy.ops.room.light(name=n); print("TEST light", n, {f.name: f.rt_lumens_ui for f in M.fixtures(sc) if f.rt_on_ui}, "exposure", round(sc.view_settings.exposure, 2), "WB", sc.view_settings.white_balance_temperature)
r = M.fixtures(sc)[0]; r.rt_on_ui = True; r.rt_lumens_ui = 500; r.rt_cct_ui = 3000; k = [c.data for c in r.children if c.type == "LIGHT"][0]; assert abs(k.energy - 500 / 22.2222) < .01 and k.temperature == 3000
c = sc.camera.data
for L in ("0.5x", "1x", "2x", "front"): c.rt_lens_ui = L; assert c["rt_lens"] == L; print("TEST lens", L, "hfov", round(math.degrees(c.angle_x), 1), "f/", round(c.dof.aperture_fstop, 1))
c.rt_lens_ui = "1x"; c.rt_aspect_ui = "9:16"; assert sc.render.resolution_y > sc.render.resolution_x; print("TEST 9:16 vfov", round(math.degrees(2 * math.atan(c.view_frame(scene=sc)[0].y / -c.view_frame(scene=sc)[0].z)), 1)); c.rt_aspect_ui = "16:9"
n = len(S0); bpy.ops.room.save_shot(); assert len(M.shots(sc)) == n + 1 and sc.camera not in S0; print("TEST saved", sc.camera.name, sc.camera["rt_subject"], "| markers", len(sc.timeline_markers))
p.location.x += .3; bpy.ops.room.step(d=1); bpy.ops.room.step(d=-1); assert abs(M.person().location.x - .4) < 1e-3; print("TEST the shot restores my position"); bpy.ops.room.delete_shot(); assert len(M.shots(sc)) == n
for i, o in enumerate(S0): sc.rt_shot_i = list(bpy.data.collections["Shots"].objects).index(o); t = time.time(); bpy.ops.room.score(); r = M._last[o.name]; print("TEST score", o.name, r["total"], f"{1000 * (time.time() - t):.0f} ms", r["hints"])
assert M._last["1 Desk talk"]["total"] > 0, "a shot must put me back where it was made"
from roomtwin.blend import scene as SB      # photo cameras: one button, and back again
C = bpy.data.collections.new("Photo cameras"); sc.collection.children.link(C); SB.build_photo_cameras([{"name": "IMG_1", "K": [[900, 0, 380], [0, 900, 510], [0, 0, 1]], "R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "t": [0, 1.4, 2], "width": 768, "height": 1024}], C)
bpy.ops.room.photo(); assert sc.camera.name == "IMG_1" and sc.render.resolution_y == 1920 and sc.render.resolution_x == 1440; draw_all(); bpy.ops.room.step(d=1); assert sc.camera in S0; print("TEST look from a photo and back")
sc.rt_tidy_ui = True; assert sc["rt_tidy"]; sc.rt_tidy_ui = False
draw_all(); sc.frame_set(2); print("TEST arrow keys without the panel: frame 2 ->", sc.camera.name); assert sc.camera == S0[1]
print("TEST ALL OK")
