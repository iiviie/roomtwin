"""What does somebody see who double-clicks room.blend? And do measured exposures get into the room.json without touching anything else?
    Blender -b --factory-startup --python-exit-code 3 --python tests/blend/check_opens.py -- room.blend"""
import json, os, sys, tempfile, time
import bpy
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
from roomtwin.blend import make

t = time.time(); bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[-1]), load_ui=True); t = time.time() - t; sc = bpy.context.scene; A = list(bpy.context.window_manager.windows[0].screen.areas); s = A[0].spaces[0]; r3 = s.region_3d; first = min((m for m in sc.timeline_markers if m.camera), key=lambda m: m.frame)
assert [a.type for a in A] == ["VIEW_3D"], [a.type for a in A]; assert sc.camera == first.camera and sc.frame_current == first.frame and r3.view_perspective == "CAMERA"
assert s.shading.type == "MATERIAL" and s.shading.use_scene_lights and s.shading.use_scene_world, "Material Preview with the lamps of the room (Blender does not keep Rendered)"
assert s.show_region_ui and not s.show_region_toolbar and not s.overlay.show_overlays and 5 < r3.view_camera_zoom < 29 and r3.view_camera_offset[0] > .02, (r3.view_camera_zoom, r3.view_camera_offset[:])
assert sc["rt_keys"] == "awake" and not bpy.context.selected_objects and sc.render.engine == "BLENDER_EEVEE"; print(f"OPENS in {t:.2f} s on {sc.camera.name}")
with bpy.context.temp_override(window=bpy.context.window_manager.windows[0], screen=bpy.context.window_manager.windows[0].screen, area=A[0]): bpy.ops.screen.back_to_previous()
assert {a.type for a in bpy.context.window_manager.windows[0].screen.areas} >= {"VIEW_3D", "OUTLINER", "PROPERTIES"}; print("OPENS Blender's usual panels are one click away")

d = tempfile.mkdtemp(); os.mkdir(os.path.join(d, "parts")); f, p = os.path.join(d, "room.json"), os.path.join(d, "parts", "zz.json"); J = {"note": "Büro", "shots": [{"name": "a", "pos": [0, 1, 2], "exposure": 9.}, {"name": "b", "pos": [0, 1, 2]}]}
open(f, "w", encoding="utf-8").write(json.dumps(J, indent=1) + "\n"); open(p, "w", encoding="utf-8").write(json.dumps({"note": "é", "shots": J["shots"][1:]}, indent=1, ensure_ascii=False)); make.write_exposure(f, {"a": -1.25, "b": .5})
J["shots"][0]["exposure"], J["shots"][1]["exposure"] = -1.25, .5; assert open(f, encoding="utf-8").read() == json.dumps(J, indent=1) + "\n" and open(p, encoding="utf-8").read() == json.dumps({"note": "é", "shots": J["shots"][1:]}, indent=1, ensure_ascii=False); print("OPENS ALL OK")
