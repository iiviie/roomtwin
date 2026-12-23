"""Roomtwin sidebar (3D view > N > Room): shots, frame, you, light, check. Everything it stores lives in the .blend as
plain custom properties on cameras / lamps, so the file still makes sense without this add-on."""
import json, math, os, sys
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator, Panel, UIList
from mathutils import Vector

if __package__ and os.path.isdir(os.path.join(os.path.dirname(__file__), "roomtwin")):
    from .roomtwin.blend import overlay, phone, quickscore, rendering as RR, scene as S, stage, subject, timeline   # installed as an extension (build_extension.sh copies roomtwin/ in)
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from roomtwin.blend import overlay, phone, quickscore, rendering as RR, scene as S, stage, subject, timeline    # run from the repo: blender x.blend --python __init__.py

_scorer = quickscore.score
_last = {}            # camera name -> last score result
_draw = None


def set_scorer(fn):
    """Plug in the composition engine: fn(scene, camera) -> {"total", "parts", "hints"}."""
    global _scorer; _scorer = fn


def shots(sc):
    c = bpy.data.collections.get("Shots"); return [o for o in c.objects if o.type == "CAMERA"] if c else []


def fixtures(sc): return sorted((o for o in sc.objects if o.get("rt_role") == "fixture"), key=lambda o: o.name)
def person(): return bpy.data.objects.get("Subject")


def through_camera(ctx):
    a = next((a for a in ctx.window.screen.areas if a.type == "VIEW_3D"), None) if ctx.window else None
    if a: a.spaces[0].region_3d.view_perspective = "CAMERA"


# ------------------------------------------------------------------------------------- properties backed by the .blend

def _index_set(self, i):
    self["rt_shot_index"] = i; c = bpy.data.collections.get("Shots")
    if c and 0 <= i < len(c.objects) and c.objects[i].type == "CAMERA": RR.goto(self, c.objects[i]); through_camera(bpy.context)


LENS = [(k, k if k != "front" else "Selfie", v["label"] + f", {v['mm']} mm equivalent") for k, v in phone.LENSES.items()]
ASPECT = [(k, k, f"{k} frame") for k in ("16:9", "9:16", "4:5", "1:1", "4:3")]
MODE = [("video", "Video", "16:9 crop plus stabilisation margin"), ("photo", "Photo", "full sensor"), ("action", "Action", "action mode crop (approximate)")]
POSE = [("standing", "Standing", ""), ("seated", "Seated", "hands in lap"), ("talking", "Talking", "seated, one hand up")]


def _enum(key, items, default, setter):
    ids = [i[0] for i in items]
    return EnumProperty(items=items, get=lambda s: ids.index(s.get(key, default)) if s.get(key, default) in ids else 0, set=lambda s, v: setter(s, ids[v]))


def _set_cam(cam, **kw):
    q = dict(lens=cam.get("rt_lens", "1x"), mode=cam.get("rt_mode", "video"), aspect=cam.get("rt_aspect", "16:9")); q.update(kw); dof = cam.dof.focus_distance; phone.apply(cam, **q); cam.dof.focus_distance = dof
    sc = bpy.context.scene
    if sc.camera and sc.camera.data == cam: phone.apply_aspect(sc, q["aspect"], max(sc.render.resolution_x, sc.render.resolution_y))


def _set_pose(o, p):
    stage.settle(bpy.context.scene, p); S.bring_chair(bpy.context.scene)


def _lamp(key, default, **kw):
    P = BoolProperty if isinstance(default, bool) else FloatProperty

    def put(s, v): S.set_light(s, **{key[3:]: v}); S.set_ambient(bpy.context.scene, bpy.context.scene.render.engine != "CYCLES")
    return P(get=lambda s: s.get(key, default), set=put, **kw)


PROPS = [
    (bpy.types.Scene, "rt_shot_i", IntProperty(name="Shot", get=lambda s: s.get("rt_shot_index", 0), set=_index_set)),
    (bpy.types.Scene, "rt_eye_line", BoolProperty(name="Eye line + headroom", default=True)),
    (bpy.types.Scene, "rt_app_zones", BoolProperty(name="App buttons (9:16)", default=True)),
    (bpy.types.Scene, "rt_spiral", BoolProperty(name="Golden spiral", default=False)),
    (bpy.types.Scene, "rt_spiral_flip", IntProperty(name="Turn", min=0, max=3, default=0)),
    (bpy.types.Camera, "rt_lens_ui", _enum("rt_lens", LENS, "1x", lambda c, v: _set_cam(c, lens=v))),
    (bpy.types.Camera, "rt_aspect_ui", _enum("rt_aspect", ASPECT, "16:9", lambda c, v: _set_cam(c, aspect=v))),
    (bpy.types.Camera, "rt_mode_ui", _enum("rt_mode", MODE, "video", lambda c, v: _set_cam(c, mode=v))),
    (bpy.types.Object, "rt_pose_ui", EnumProperty(items=POSE, get=lambda o: max(0, [p[0] for p in POSE].index(o.data.get("rt_pose", "standing")) if o.data else 0), set=lambda o, v: _set_pose(o, POSE[v][0]))),
    (bpy.types.Object, "rt_seat_ui", FloatProperty(name="Seat height", unit="LENGTH", min=.05, max=.8, step=1, precision=2, description="Chair 0.45 m, bean bag 0.30 m, edge of a mattress on the floor 0.12 m", get=lambda o: o.data.get("rt_seat_h", .45), set=lambda o, v: stage.settle(bpy.context.scene, None, v))),
    (bpy.types.Scene, "rt_tidy_ui", BoolProperty(name="Tidy room", description="Hide clothes and clutter: what the room looks like after ten minutes of tidying", get=lambda s: s.get("rt_tidy", False), set=lambda s, v: S.set_tidy(s, v))),
    (bpy.types.Scene, "rt_person_ui", BoolProperty(name="Me in the picture", description="Show the stand-in person. Hidden, the room is exactly as measured; shown and seated, the chair comes along", get=lambda s: bool(person()) and not person().hide_render, set=lambda s, v: S.show_person(s, v))),
    (bpy.types.Object, "rt_lumens_ui", _lamp("rt_lumens", 800.0, name="lm", min=0, soft_max=4000, step=5000, precision=0, description="Brightness in lumens (on the lamp's box)")),
    (bpy.types.Object, "rt_cct_ui", _lamp("rt_cct", 5000.0, name="K", min=1500, max=12000, step=10000, precision=0, description="Colour: 2700 warm, 4000 neutral, 6500 daylight")),
    (bpy.types.Object, "rt_on_ui", _lamp("rt_on", True, name="On")),
]


# ------------------------------------------------------------------------------------------------ operators

class Op:
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, ctx): return ctx.scene.camera is not None


class ROOM_OT_step(Op, Operator):
    bl_idname = "room.step"; bl_label = "Next shot"; bl_description = "Jump to the next / previous shot, with its light and position"; d: IntProperty(default=1)
    def execute(self, ctx):
        L = shots(ctx.scene)
        if not L: return {"CANCELLED"}
        i = L.index(ctx.scene.camera) if ctx.scene.camera in L else -1; ctx.scene.rt_shot_i = list(bpy.data.collections["Shots"].objects).index(L[(i + self.d) % len(L)]); return {"FINISHED"}


class ROOM_OT_save_shot(Op, Operator):
    bl_idname = "room.save_shot"; bl_label = "Save view as new shot"; bl_description = "Keep this exact view, light and position as a new entry in the shot list"
    def execute(self, ctx):
        sc = ctx.scene; old = sc.camera; n = f"{len(shots(sc)) + 1} My shot"; c = old.data.copy(); c.name = n; o = bpy.data.objects.new(n, c)
        o["rt_role"] = "shot"
        if "rt_changes" in old: o["rt_changes"] = old["rt_changes"]      # what was moved or carried out for the shot it started from
        bpy.data.collections["Shots"].objects.link(o); o.matrix_world = old.matrix_world; r3 = getattr(ctx.space_data, "region_3d", None)
        if r3 and r3.view_perspective != "CAMERA": o.matrix_world = r3.view_matrix.inverted(); S.aim(o, o.location + (o.matrix_world.to_3x3() @ Vector((0, 0, -1))))
        self.stamp(sc, o); m = sc.timeline_markers.new(n, frame=max([m.frame for m in sc.timeline_markers] + [0]) + 1); m.camera = o; sc.frame_end = m.frame
        sc.rt_shot_i = list(bpy.data.collections["Shots"].objects).index(o); return {"FINISHED"}

    @staticmethod
    def stamp(sc, o):
        o["rt_preset"] = sc.get("rt_preset", ""); o["rt_exposure"] = round(sc.view_settings.exposure, 2); p = person()
        if p: o["rt_subject"] = json.dumps(dict(pos=S.p_y(p.matrix_world.translation), yaw_deg=round(math.degrees(p.matrix_world.to_euler().z), 1), pose=p.data.get("rt_pose"), seat_h=p.data.get("rt_seat_h", .45)))


class ROOM_OT_update_shot(Op, Operator):
    bl_idname = "room.update_shot"; bl_label = "Update this shot"; bl_description = "Overwrite the current shot with the light and position you see now"
    def execute(self, ctx): ROOM_OT_save_shot.stamp(ctx.scene, ctx.scene.camera); return {"FINISHED"}


class ROOM_OT_delete_shot(Op, Operator):
    bl_idname = "room.delete_shot"; bl_label = "Delete shot"
    def execute(self, ctx):
        sc = ctx.scene; o = sc.camera; L = shots(sc)
        if o not in L or len(L) < 2: self.report({"INFO"}, "keep at least one shot"); return {"CANCELLED"}
        for m in [m for m in sc.timeline_markers if m.camera == o]: sc.timeline_markers.remove(m)
        bpy.data.objects.remove(o); sc.rt_shot_i = 0; return {"FINISHED"}


class ROOM_OT_photo(Op, Operator):
    bl_idname = "room.photo"; bl_label = "Look from a photo"; bl_description = "Stand exactly where one of the measured photos was taken, to compare the model with the photo. Previous / next shot brings you back"; name: StringProperty(default="")
    def execute(self, ctx):
        C = bpy.data.collections.get("Photo cameras"); L = sorted(C.objects, key=lambda o: o.name) if C else []
        if not L: self.report({"WARNING"}, "This file has no photo cameras (make.py --cams)"); return {"CANCELLED"}
        now = ctx.scene.camera; o = bpy.data.objects.get(self.name) or L[(L.index(now) + 1) % len(L) if now in L else 0]; r = ctx.scene.render; k = 1920 / max(o["rt_w"], o["rt_h"])
        ctx.scene.camera = o; r.resolution_x, r.resolution_y = round(o["rt_w"] * k), round(o["rt_h"] * k); return {"FINISHED"}


class ROOM_OT_walk(Op, Operator):
    bl_idname = "room.walk"; bl_label = "Walk with the camera"; bl_description = "WASD to move, mouse to look, Q/E down/up, scroll = speed, click to keep, right-click to cancel"
    def execute(self, ctx):
        through_camera(ctx); ctx.space_data.lock_camera = True; return bpy.ops.view3d.walk("INVOKE_DEFAULT")


class ROOM_OT_level(Op, Operator):
    bl_idname = "room.level"; bl_label = "Level the phone"; bl_description = "Remove the tilt to the side"
    def execute(self, ctx): o = ctx.scene.camera; S.aim(o, o.location + (o.matrix_world.to_3x3() @ Vector((0, 0, -1)))); return {"FINISHED"}


class ROOM_OT_aim(Op, Operator):
    bl_idname = "room.aim"; bl_label = "Frame me"; bl_description = "Turn the camera so your eyes land on a guide line"
    where: EnumProperty(items=[("L", "Left third", ""), ("C", "Centre", ""), ("R", "Right third", "")], default="C")
    def execute(self, ctx):
        sc, o, p = ctx.scene, ctx.scene.camera, person()
        if not p: return {"CANCELLED"}
        S.show_person(sc, True); ctx.view_layer.update()
        e = p.matrix_world @ Vector(p.data["kp_eyes"]); fx = {"L": 1 / 3, "C": .5, "R": 2 / 3}[self.where]; S.aim(o, e); ctx.view_layer.update()
        from bpy_extras.object_utils import world_to_camera_view as wv
        tr = o.data.view_frame(scene=sc)[0]; kx, ky = 2 * tr.x / abs(tr.z), 2 * tr.y / abs(tr.z)      # frame size at distance 1
        for _ in range(6):       # Newton steps on pan and tilt
            v = wv(sc, o, e); o.rotation_euler.z -= (v.x - fx) * kx; o.rotation_euler.x += (v.y - .66) * ky; ctx.view_layer.update()
        o.data.dof.focus_distance = (e - o.location).length; return {"FINISHED"}


class ROOM_OT_face(Op, Operator):
    bl_idname = "room.face"; bl_label = "Face the camera"; angle: FloatProperty(default=0.0, description="0 = straight at the lens, 30 = three-quarter view")
    def execute(self, ctx):
        p = person(); d = ctx.scene.camera.matrix_world.translation - p.matrix_world.translation; p.rotation_euler.z = math.atan2(d.x, -d.y) + math.radians(self.angle); S.show_person(ctx.scene, True); stage.settle(ctx.scene); return {"FINISHED"}


class ROOM_OT_here(Op, Operator):
    bl_idname = "room.here"; bl_label = "Put me at the 3D cursor"; bl_description = "Shift + right-click on the floor to set the 3D cursor, then press this"
    def execute(self, ctx): p = person(); c = ctx.scene.cursor.location; p.location = (c.x, c.y, 0); S.show_person(ctx.scene, True); stage.settle(ctx.scene); return {"FINISHED"}


class ROOM_OT_light(Op, Operator):
    bl_idname = "room.light"; bl_label = "Use this light set-up"; name: StringProperty()
    def execute(self, ctx): S.apply_preset(ctx.scene, self.name); ctx.scene.view_settings.exposure = RR.meter(ctx.scene); return {"FINISHED"}


class ROOM_OT_meter(Op, Operator):
    bl_idname = "room.meter"; bl_label = "Auto exposure"; bl_description = "Expose like the phone would: half for your face, half for the whole frame"
    def execute(self, ctx): ctx.scene.view_settings.exposure = RR.meter(ctx.scene); return {"FINISHED"}


class ROOM_OT_score(Op, Operator):
    bl_idname = "room.score"; bl_label = "Score this view"
    def execute(self, ctx):
        o = ctx.scene.camera; r = _scorer(ctx.scene, o); _last[o.name] = r; o["rt_score"] = float(r["total"]); return {"FINISHED"}


class ROOM_OT_still(Op, Operator):
    bl_idname = "room.still"; bl_label = "Take the picture"; engine: EnumProperty(items=[("EEVEE", "Fast", ""), ("CYCLES", "Honest light", "")]); everything: BoolProperty(default=False)
    def execute(self, ctx):
        sc = ctx.scene; d = bpy.path.abspath("//shots") if bpy.data.filepath else bpy.app.tempdir; os.makedirs(d, exist_ok=True); keep = sc.camera
        for o in (shots(sc) if self.everything else [sc.camera]):
            RR.goto(sc, o, 1920) if self.everything else None; RR.settings(sc, self.engine); f = os.path.join(d, bpy.path.clean_name(o.name) + ".jpg"); RR.still(sc, f)
        if self.everything: RR.goto(sc, keep, 1920)
        RR.settings(sc, "EEVEE"); self.report({"INFO"}, f"saved in {d}")
        if not self.everything and not bpy.app.background: bpy.ops.wm.path_open(filepath=f)
        return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ panels

class ROOM_UL_shots(UIList):
    def draw_item(self, ctx, layout, data, o, icon, active_data, active_prop, index=0, flt_flag=0):
        r = layout.row(); r.prop(o, "name", text="", emboss=False, icon="OUTLINER_OB_CAMERA" if ctx.scene.camera == o else "CAMERA_DATA"); r.label(text=o.data.get("rt_aspect", "")); s = o.get("rt_score", -1)
        r.label(text=f"{s:.0f}" if s >= 0 else "-")

    def filter_items(self, ctx, data, prop):
        L = getattr(data, prop); return [self.bitflag_filter_item if o.type == "CAMERA" else 0 for o in L], []


class P_:
    bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "Room"


class ROOM_PT_shots(P_, Panel):
    bl_label = "Shots"; bl_idname = "ROOM_PT_shots"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; c = bpy.data.collections.get("Shots")
        if not c: l.label(text="Open a roomtwin .blend first", icon="INFO"); return
        l.template_list("ROOM_UL_shots", "", c, "objects", sc, "rt_shot_i", rows=4)
        r = l.row(align=True); r.operator("room.step", text="Previous", icon="TRIA_LEFT").d = -1; r.operator("room.step", text="Next", icon="TRIA_RIGHT").d = 1
        l.operator("room.save_shot", icon="ADD"); r = l.row(align=True); r.operator("room.update_shot", text="Update"); r.operator("room.delete_shot", text="Delete", icon="TRASH")
        l.prop(sc, "rt_tidy_ui", toggle=True, icon="BRUSH_DATA")
        if bpy.data.collections.get("Photo cameras"): l.operator("room.photo", text=f"From photo {sc.camera.name}" if sc.camera and sc.camera.get("rt_role") == "photo" else None, icon="IMAGE_DATA")
        if sc.camera and sc.camera.data.background_images: l.prop(sc.camera.data, "show_background_images", text="Photo over the view", toggle=True)
        why = sc.camera.get("rt_why", "") if sc.camera else ""
        for t in why.splitlines()[:6]: l.label(text=t, icon="DOT")


class ROOM_PT_frame(P_, Panel):
    bl_label = "Frame"; bl_idname = "ROOM_PT_frame"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; o = sc.camera
        if not o: return
        c = o.data; l.row(align=True).prop(c, "rt_lens_ui", expand=True); l.row(align=True).prop(c, "rt_aspect_ui", expand=True); l.row(align=True).prop(c, "rt_mode_ui", expand=True)
        r = l.row(align=True); r.scale_y = 1.4; r.operator("room.walk", icon="VIEW_CAMERA"); r = l.row(align=True)
        for k, t in (("L", "Me left"), ("C", "Me centre"), ("R", "Me right")): r.operator("room.aim", text=t).where = k
        l.prop(o, "location", index=2, text="Phone height"); r = l.row(align=True); r.operator("room.level"); r.prop(c.dof, "use_dof", text="Blur"); l.separator(); l.label(text="Guides")
        g = l.grid_flow(columns=2, align=True)
        for p, t in (("show_composition_thirds", "Thirds"), ("show_composition_golden", "Golden ratio"), ("show_composition_center", "Centre"), ("show_composition_center_diagonal", "Diagonals"), ("show_composition_golden_tria_a", "Triangle A"), ("show_composition_golden_tria_b", "Triangle B")): g.prop(c, p, text=t, toggle=True)
        g.prop(sc, "rt_eye_line", toggle=True); g.prop(sc, "rt_app_zones", toggle=True); g.prop(sc, "rt_spiral", toggle=True); g.prop(sc, "rt_spiral_flip")


class ROOM_PT_me(P_, Panel):
    bl_label = "Me"; bl_idname = "ROOM_PT_me"
    def draw(self, ctx):
        l = self.layout; p = person()
        if not p: l.label(text="No subject in this file"); return
        l.prop(ctx.scene, "rt_person_ui", toggle=True, icon="USER")
        l.row(align=True).prop(p, "rt_pose_ui", expand=True); r = l.row(align=True)
        for a, t in ((-35, "3/4 left"), (0, "Straight"), (35, "3/4 right")): r.operator("room.face", text=t).angle = a
        if p.data.get("rt_pose") != "standing": l.prop(p, "rt_seat_ui")
        l.operator("room.here", icon="CURSOR"); c = l.column(align=True); c.prop(p, "location", index=0, text="Left / right"); c.prop(p, "location", index=1, text="Forward / back")


class ROOM_PT_light(P_, Panel):
    bl_label = "Light"; bl_idname = "ROOM_PT_light"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; cur = sc.get("rt_preset")
        for n in json.loads(sc.get("rt_presets", "{}")): l.operator("room.light", text=n, depress=n == cur).name = n
        for f in fixtures(sc):
            b = l.box(); r = b.row(); r.prop(f, "rt_on_ui", text=f.name, icon="LIGHT", toggle=True)
            if f.rt_on_ui: r = b.row(align=True); r.prop(f, "rt_lumens_ui"); r.prop(f, "rt_cct_ui")
        r = l.row(align=True); r.operator("room.meter", icon="LIGHT_SUN"); r.prop(sc.view_settings, "exposure", text=""); l.prop(sc.view_settings, "white_balance_temperature", text="White balance")


class ROOM_PT_check(P_, Panel):
    bl_label = "Check and shoot"; bl_idname = "ROOM_PT_check"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; o = sc.camera
        if not o: return
        l.operator("room.score", icon="CHECKMARK"); r = _last.get(o.name)
        if r:
            l.label(text=f"{r['total']:.0f} / 100")
            for h in r["hints"]: l.label(text=h, icon="DOT")
            c = l.column(align=True)
            for k, v in r["parts"].items(): c.progress(text=k, factor=v)
        r = l.row(align=True); r.operator("room.still", text="Fast still", icon="RENDER_STILL").engine = "EEVEE"; r.operator("room.still", text="Honest light").engine = "CYCLES"
        q = l.operator("room.still", text="All shots", icon="RENDERLAYERS"); q.engine = "EEVEE"; q.everything = True


# ------------------------------------------------------------------------------------------------ viewport overlay

def frame_px(ctx):
    """Pixel rectangle of the camera frame in this viewport, or None when not looking through the camera."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d as to2
    r3 = ctx.region_data; o = ctx.scene.camera
    if not o or not r3 or r3.view_perspective != "CAMERA": return None
    q = [to2(ctx.region, r3, o.matrix_world.normalized() @ v) for v in o.data.view_frame(scene=ctx.scene)]
    return None if any(p is None for p in q) else (q[2].x, q[2].y, q[0].x, q[0].y)


def draw_overlay():
    ctx = bpy.context; sc = ctx.scene
    if not ctx.space_data.overlay.show_overlays: return
    R = frame_px(ctx)
    if not R: return
    fl = sc.rt_spiral_flip
    sh = overlay.shapes(sc.render.resolution_y > sc.render.resolution_x, sc.rt_eye_line, sc.rt_app_zones, sc.rt_spiral, (bool(fl & 1), bool(fl & 2)))
    overlay.draw(sh, lambda x, y: (R[0] + x * (R[2] - R[0]), R[1] + y * (R[3] - R[1])))


CLASSES = [ROOM_OT_step, ROOM_OT_save_shot, ROOM_OT_update_shot, ROOM_OT_delete_shot, ROOM_OT_photo, ROOM_OT_walk, ROOM_OT_level, ROOM_OT_aim, ROOM_OT_face, ROOM_OT_here, ROOM_OT_light, ROOM_OT_meter,
           ROOM_OT_score, ROOM_OT_still, ROOM_UL_shots, ROOM_PT_shots, ROOM_PT_frame, ROOM_PT_me, ROOM_PT_light, ROOM_PT_check]


def register():
    global _draw
    for c in CLASSES: bpy.utils.register_class(c)
    for t, n, p in PROPS: setattr(t, n, p)
    timeline.register()      # arrow keys show whole shots: light, exposure, person, moved things
    if not bpy.app.background: _draw = bpy.types.SpaceView3D.draw_handler_add(draw_overlay, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _draw
    timeline.unregister()
    if _draw: bpy.types.SpaceView3D.draw_handler_remove(_draw, "WINDOW"); _draw = None
    for t, n, p in PROPS: delattr(t, n)
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)


if __name__ == "__main__": register()
