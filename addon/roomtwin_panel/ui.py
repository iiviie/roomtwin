"""What the "Room" tab shows, from what everybody needs at the top to what few need at the bottom, and what is drawn over the picture."""
import json, math, re
import blf, bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
from bpy.types import Panel, UIList
from mathutils import Vector
from . import core, live, ops
from .core import S, overlay, phone, stage
from .ops import KIND, SHAPE, WHEN, full, kind_of

_draw = None; _wrapped = {}
GOOD, SO_SO, POOR = (.36, .82, .45), (.98, .78, .25), (.98, .50, .32)


def colour(v): return GOOD if v >= 85 else SO_SO if v >= 65 else POOR


# ------------------------------------------------------------------------------------------------ settings, kept in the .blend

def _pick(sc, i):
    c = bpy.data.collections.get("Shots")
    if c and 0 <= i < len(c.objects) and c.objects[i].type == "CAMERA": ops.show(bpy.context, c.objects[i])


def _choose(key, items):
    ids = [i[0] for i in items]

    def put(sc, v):
        if sc.get(key) == ids[v]: return
        sc[key] = ids[v]; L = ops.listed(sc)
        if L and sc.camera not in L: ops.show(bpy.context, L[0])      # the picture follows the list
    return EnumProperty(items=items, get=lambda sc: ids.index(sc.get(key, ids[0])) if sc.get(key, ids[0]) in ids else 0, set=put)


LENS = [("0.5x", "0.5x", "Ultra wide. Shows the whole room, but stretches what is near the edge"), ("1x", "1x", "The main camera: the best picture quality"), ("2x", "2x", "Closer. Flatters a face and shows less of the room. Stand further away"), ("front", "Selfie", "The camera on the side of the screen: you can see yourself while you film")]
MORE_SHAPES = SHAPE + [("4:5", "Portrait 4:5", "The upright shape of the Instagram feed"), ("1:1", "Square", "As wide as it is high, for profile pictures"), ("4:3", "Photo 4:3", "The shape of a normal phone photo")]
POSE = [("standing", "Standing", "You stand on your feet, arms relaxed"), ("seated", "Sitting", "You sit, hands in your lap or on the table"), ("talking", "Talking", "You sit and talk with one hand")]


def _enum(key, items, default, put, **kw):
    ids = [i[0] for i in items]; return EnumProperty(items=items, get=lambda s: ids.index(s.get(key, default)) if s.get(key, default) in ids else 0, set=lambda s, v: put(s, ids[v]), **kw)


def _set_cam(cam, **kw):
    q = {"lens": cam.get("rt_lens", "1x"), "mode": cam.get("rt_mode", "video"), "aspect": cam.get("rt_aspect", "16:9"), **kw}; d = cam.dof.focus_distance; phone.apply(cam, **q); cam.dof.focus_distance = d; sc = bpy.context.scene
    if sc.camera and sc.camera.data == cam: phone.apply_aspect(sc, q["aspect"], max(sc.render.resolution_x, sc.render.resolution_y)); core.window.fit(sc)


def _set_pose(o, p): sc = bpy.context.scene; stage.settle(sc, p); S.leave_chair(sc) if p == "standing" else S.bring_chair(sc)


def _full_power(o): return max(1., next((float(l.get("lumens", 800)) for l in json.loads(bpy.context.scene.get("rt_lights", "[]")) if l["id"] == o.get("rt_id")), o.get("rt_lumens", 800.)))
def _lamp(o, **kw): sc = bpy.context.scene; S.set_light(o, **kw); S.set_ambient(sc, sc.render.engine != "CYCLES")


def _through(sc): return next((a.spaces[0] for w in bpy.context.window_manager.windows for a in w.screen.areas if a.type == "VIEW_3D"), None)


def _follow(sc, v):
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D": a.spaces[0].lock_camera = v


PROPS = [
    (bpy.types.Scene, "rt_shot_i", IntProperty(name="Shot", get=lambda s: s.get("rt_shot_index", 0), set=_pick, description="Click a shot to see it")),
    (bpy.types.Scene, "rt_when", _choose("rt_when_", WHEN)), (bpy.types.Scene, "rt_shape", _choose("rt_shape_", SHAPE)), (bpy.types.Scene, "rt_kind", _choose("rt_kind_", KIND)),
    (bpy.types.Scene, "rt_thirds", BoolProperty(name="Thirds", default=False, description="Lines that divide the picture in three. Eyes on the upper line are a safe start")),
    (bpy.types.Scene, "rt_idea", BoolProperty(name="The idea of this shot", default=False, description="Draws what carries this picture, for example the door that frames you")),
    (bpy.types.Scene, "rt_spiral", BoolProperty(name="Golden spiral", default=False, description="Pretty to look at. In studies people did not prefer pictures that follow it")), (bpy.types.Scene, "rt_spiral_flip", IntProperty(name="Turn it", min=0, max=3, default=0, description="Which corner the spiral winds into")),
    (bpy.types.Scene, "rt_app_zones", BoolProperty(name="What the app covers", default=False, description="Upright only: the parts of the picture that an app covers with its buttons and texts")),
    (bpy.types.Scene, "rt_points", BoolProperty(name="Points on the picture", default=True, description="The points of what you see, in the corner of the picture")),
    (bpy.types.Scene, "rt_bright", FloatProperty(name="Brightness of the picture", min=-8, max=8, step=10, precision=1, description="Like sliding the little sun on the phone up or down. One step doubles or halves the light", get=lambda s: s.view_settings.exposure, set=lambda s, v: setattr(s.view_settings, "exposure", v))),
    (bpy.types.Scene, "rt_tools", BoolProperty(name="Blender's own buttons", description="Shows or hides Blender's two bars of buttons above the picture. You do not need them for this panel", get=lambda s: core.window.tools(), set=lambda s, v: core.window.tools(v) and None)),
    (bpy.types.Scene, "rt_follow", BoolProperty(name="Mouse moves the phone", description="On: turning and zooming the view moves the phone. Off: you fly beside it and the phone stays where it is", get=lambda s: bool(getattr(_through(s), "lock_camera", False)), set=_follow)),
    (bpy.types.Camera, "rt_lens_ui", _enum("rt_lens", LENS, "1x", lambda c, v: _set_cam(c, lens=v), name="Lens")), (bpy.types.Camera, "rt_aspect_ui", _enum("rt_aspect", MORE_SHAPES, "16:9", lambda c, v: _set_cam(c, aspect=v), name="Shape")),
    (bpy.types.Object, "rt_cm", FloatProperty(name="Height", description="How high the lens is above the floor, in centimetres. Eye height is a good start: about 115 to 125 when you sit, 160 when you stand", min=5, max=280, step=100, precision=0, get=lambda o: 100 * o.location.z, set=lambda o, v: setattr(o.location, "z", v / 100))),
    (bpy.types.Object, "rt_pose_ui", EnumProperty(name="You", items=POSE, get=lambda o: max(0, [p[0] for p in POSE].index(o.data.get("rt_pose", "standing")) if o.data else 0), set=lambda o, v: _set_pose(o, POSE[v][0]))),
    (bpy.types.Object, "rt_seat_ui", FloatProperty(name="Seat height (cm)", min=5, max=80, step=100, precision=0, description="Chair about 45 to 50, bean bag 30, edge of a mattress on the floor 12", get=lambda o: 100 * o.data.get("rt_seat_h", .45), set=lambda o, v: stage.settle(bpy.context.scene, None, v / 100))),
    (bpy.types.Object, "rt_tall_ui", FloatProperty(name="Your height (cm)", min=140, max=205, step=100, precision=0, description="Your height with shoes on. The figure is built anew, which takes a few seconds", get=lambda o: 100 * o.data.get("rt_height", 1.75), set=lambda o, v: stage.settle(bpy.context.scene, height=round(v / 100, 2)))),
    (bpy.types.Scene, "rt_tidy_ui", BoolProperty(name="Tidy up", description="Hides clothes and small things: the room after ten minutes of tidying", get=lambda s: s.get("rt_tidy", False), set=lambda s, v: S.set_tidy(s, v))),
    (bpy.types.Scene, "rt_person_ui", BoolProperty(name="Me in the picture", description="Shows a stand-in for you. It has your height, not your looks", get=lambda s: bool(S.person()) and not S.person().hide_render, set=lambda s, v: S.show_person(s, v))),
    (bpy.types.Object, "rt_on_ui", BoolProperty(name="On", description="Switch this lamp on or off", get=lambda o: o.get("rt_on", True), set=lambda o, v: _lamp(o, on=v))),
    (bpy.types.Object, "rt_dim_ui", FloatProperty(name="Brightness", subtype="PERCENTAGE", min=0, max=300, soft_max=100, precision=0, step=500, description="100 % is what this lamp gives when it is all the way up", get=lambda o: 100 * o.get("rt_lumens", 800.) / _full_power(o), set=lambda o, v: _lamp(o, lumens=v / 100 * _full_power(o)))),
    (bpy.types.Object, "rt_lumens_ui", FloatProperty(name="Lumens", min=0, soft_max=4000, step=5000, precision=0, description="Brightness as it is printed on the box of a lamp", get=lambda o: o.get("rt_lumens", 800.), set=lambda o, v: _lamp(o, lumens=v))),
    (bpy.types.Object, "rt_cct_ui", FloatProperty(name="Colour", min=1500, max=12000, step=10000, precision=0, description="In Kelvin: 2700 is warm like a candle-lit room, 4000 neutral, 6500 bluish like daylight", get=lambda o: o.get("rt_cct", 5000.), set=lambda o, v: _lamp(o, cct=v))),
]


# ------------------------------------------------------------------------------------------------ helpers for drawing

def scale(ctx): return ctx.preferences.system.ui_scale


def wrap(ctx, text, less=0.):
    """Blender cuts long lines off, so sentences are broken into lines that fit the sidebar. less: how much is taken by icons and indents, in units of a button's height."""
    k = scale(ctx); room = (ctx.region.width if ctx.region else 300) - (3.2 + less) * 20 * k; size = 11 * k; key = text, int(room), size
    if key not in _wrapped:
        if len(_wrapped) > 600: _wrapped.clear()
        blf.size(0, size); out = [""]
        for w in str(text).split():
            t = f"{out[-1]} {w}".strip()
            if out[-1] and blf.dimensions(0, t)[0] > room: out.append(w)
            else: out[-1] = t
        _wrapped[key] = out
    return _wrapped[key]


def say(ctx, layout, text, icon=None, less=0.):
    """A sentence over as many lines as it needs."""
    c = layout.column(align=True); c.scale_y = .8
    for i, t in enumerate(wrap(ctx, text, less + (1.1 if icon else 0))): c.label(text=t, icon=icon if icon and i == 0 else "BLANK1" if icon else "NONE")


def note(ctx, layout, where):
    if live.notes.get(where): say(ctx, layout, live.notes[where], "INFO")


def working(ctx, layout, *what):
    """The bar of the long job that runs, in the part of the panel that started it."""
    j = live.job
    if not j or j["what"] not in what: return False
    r = layout.row(align=True); r.progress(factor=j["part"], text=j["say"]); r.operator("room.cancel", text="", icon="X"); return True


def short(name):
    """A planned name without what the buttons above the list say already."""
    t = re.sub(r"( behind)?(, upright)?(, by day)?(?=$| \([^)]*\)( \d+)?$)", "", re.sub(r"^(\d+ |Detail: (the )?)", "", name), count=1).replace(" standing by ", " by ").strip(); t = t[:1].upper() + t[1:]; return re.sub(r",[^,(]*(?= \(better)| and [^,(]*$", "", t) if len(t) > 34 else t      # what does not fit would be cut out of the middle


class ROOM_UL_shots(UIList):
    def draw_item(self, ctx, layout, data, o, icon, active_data, active_prop, index=0, flt_flag=0):
        s = full(o).get("score"); r = layout.row(align=True); q = r.row(); q.scale_x = .32; q.label(text=f"{s:.0f}" if s is not None else "–"); r.label(text=short(o.name))

    def draw_filter(self, ctx, layout): pass

    def filter_items(self, ctx, data, prop):
        L = list(getattr(data, prop)); sc = ctx.scene; order = sorted(range(len(L)), key=lambda i: ops.place(L[i], i)); at = [0] * len(L)
        for new, i in enumerate(order): at[i] = new
        return [self.bitflag_filter_item if o.type == "CAMERA" and ops.fits(o, sc) else 0 for o in L], at


class P_:
    bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "Room"
    @classmethod
    def poll(cls, ctx): return "rt_room" in ctx.scene and ctx.scene.camera is not None


# ------------------------------------------------------------------------------------------------ the panel, top to bottom

class ROOM_PT_empty(Panel):
    bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "Room"; bl_label = "Room"; bl_idname = "ROOM_PT_empty"
    @classmethod
    def poll(cls, ctx): return "rt_room" not in ctx.scene
    def draw(self, ctx): say(ctx, self.layout, "This file was not made by roomtwin. Open the room.blend of your room: File, Open.", "INFO")


class ROOM_PT_shots(P_, Panel):
    bl_label = "Shots"; bl_idname = "ROOM_PT_shots"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; c = l.column(align=True); c.row(align=True).prop(sc, "rt_when", expand=True); c.row(align=True).prop(sc, "rt_shape", expand=True); c.prop(sc, "rt_kind", text="")
        l.template_list("ROOM_UL_shots", "", bpy.data.collections["Shots"], "objects", sc, "rt_shot_i", rows=6, maxrows=6, sort_lock=True)
        if not ops.listed(sc): say(ctx, l, "No shots of this kind yet. Press “Find new shots”.", "INFO")
        r = l.row(align=True); r.scale_y = 1.2; r.operator("room.step", text="Previous", icon="TRIA_LEFT").d = -1; r.operator("room.step", text="Next", icon="TRIA_RIGHT").d = 1
        if not working(ctx, l, "find"): l.operator("room.find", text="Find new shots …", icon="VIEWZOOM")
        note(ctx, l, "find")


class ROOM_PT_frame(P_, Panel):
    bl_label = "This frame"; bl_idname = "ROOM_PT_frame"
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; o = sc.camera; q = full(o); r = live.now["score"]; plan = q.get("scores") if not live.changed() else None
        if o.get("rt_role") == "photo": say(ctx, l, f"You stand where photo {o.name} was taken.", "IMAGE_DATA"); l.operator("room.step", text="Back to the shots", icon="LOOP_BACK").d = 1; return
        if q.get("by") == "me": l.prop(o, "name", text="")
        else: say(ctx, l, o.name + ".")
        if getattr(ctx.region_data, "view_perspective", "CAMERA") != "CAMERA": say(ctx, l, "You are looking from beside the phone.", "INFO"); l.operator("room.through", icon="VIEW_CAMERA")
        if plan: r = {**(r or {"good": q.get("why", []), "fix": "", "bad": [], "rejected": None}), "score": q["score"], "scores": plan, **({"good": q["why"]} if q.get("why") else {})}
        if not r: say(ctx, l, "No points: nobody and nothing special is in this picture. Put yourself in it with “You”, “Me in the picture”." if not S.person() or S.person().hide_render else live.now["error"] or "Counting …"); l.operator("room.keep", icon="ADD"); return
        c = l.column(align=True); c.scale_y = 1.25; c.progress(factor=r["score"] / 100, text=f"{r['score']:.0f} of 100 points"); c = l.row(align=True)
        for k, t in (("frame", "Frame"), ("light", "Light")): c.progress(factor=r["scores"][k] / 100, text=f"{t} {r['scores'][k]:.0f}")
        if plan and q.get("idea"): say(ctx, l, f"The idea: {q['idea']['name']}.", "LIGHT")
        for t in r["good"][:3]: say(ctx, l, t, "CHECKMARK")
        fix = r["rejected"] and r["fix"] or r["fix"] or (r["bad"] or [""])[0]; fix = q["but"] if plan and q.get("but") else fix
        if fix and (r["score"] < 97 or q.get("but")): say(ctx, l, fix, "ERROR" if r["score"] < 65 else "DOT")
        if live.changed(): b = l.box(); say(ctx, b, "You changed this frame. Keep it, or it goes back when you leave.", less=1.); r_ = b.row(align=True); r_.operator("room.keep", text="Keep it", icon="ADD"); r_.operator("room.back", text="Go back", icon="LOOP_BACK")
        B = live.better if live.better.get("of") == o.name else {}
        if not working(ctx, l, "improve"): x = l.row(); x.scale_y = 1.2; x.operator("room.improve", icon="SHADERFX")
        if B.get("error"): say(ctx, l, f"That did not work: {B['error']}", "INFO")
        elif B.get("answer"):
            a = B["answer"]; b = l.box()
            if not a["shots"]: say(ctx, b, a["note"], "CHECKMARK", 1.)
            else:
                say(ctx, b, f"From {a['now']['score']} to {a['shots'][0]['score']} points:", less=1.)
                for x in a["changes"]: say(ctx, b, f"{x['say']} (+{x['gain']})", "DOT", 1.)
                b.operator("room.better", icon="HIDE_OFF")
        if not live.changed() and q.get("by") == "direct": l.operator("room.keep", text="Keep this shot", icon="ADD")
        if not live.changed() and not B: say(ctx, l, "Move the phone and the points follow: turn the view with the mouse, or see “Camera”.")


class ROOM_PT_steps(P_, Panel):
    bl_label = "Set it up"; bl_idname = "ROOM_PT_steps"; bl_options = {"DEFAULT_CLOSED"}
    @classmethod
    def poll(cls, ctx): return P_.poll.__func__(cls, ctx) and bool(full(ctx.scene.camera).get("steps"))
    def draw(self, ctx):
        l = self.layout; say(ctx, l, "What to do in the real room, in this order:")
        if live.changed(): say(ctx, l, "This list is for the shot as it was planned, not for what you changed.", "INFO")
        for i, t in enumerate(full(ctx.scene.camera)["steps"]):
            r = l.row(align=True); n = r.column(); n.scale_x = .22; n.alignment = "RIGHT"; n.scale_y = .8; n.label(text=f"{i + 1}."); say(ctx, r, t, less=1.6)


class ROOM_PT_camera(P_, Panel):
    bl_label = "Camera"; bl_idname = "ROOM_PT_camera"; bl_options = {"DEFAULT_CLOSED"}
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; o = sc.camera; c = o.data
        if "rt_lens" not in c: say(ctx, l, "This is the camera of a photo. Go to a shot first.", "INFO"); return
        l.row(align=True).prop(c, "rt_lens_ui", expand=True); l.prop(c, "rt_aspect_ui"); l.prop(o, "rt_cm", text="Height in cm"); p = S.person()
        if p and not p.hide_render: d = (S.world(o).translation - S.world(p) @ Vector(p.data["kp_eyes"])).length; l.label(text=f"{d:.1f} m from your eyes", icon="DRIVER_DISTANCE")
        l.label(text="Turn it so that I am"); r = l.row(align=True)
        for k, t in (("L", "Left"), ("C", "Middle"), ("R", "Right")): r.operator("room.aim", text=t).where = k
        l.operator("room.level", icon="CON_TRACKTO"); l.operator("room.walk", icon="VIEW_PAN"); l.prop(sc, "rt_follow"); l.prop(c.dof, "use_dof", text="Blur what is far away")


class ROOM_PT_me(P_, Panel):
    bl_label = "You"; bl_idname = "ROOM_PT_me"; bl_options = {"DEFAULT_CLOSED"}
    def draw(self, ctx):
        l = self.layout; p = S.person()
        if not p: l.label(text="There is nobody in this file"); return
        l.prop(ctx.scene, "rt_person_ui", toggle=True, icon="USER"); c = l.column(); c.enabled = not p.hide_render; c.row(align=True).prop(p, "rt_pose_ui", expand=True); c.operator("room.here", icon="RESTRICT_SELECT_OFF"); note(ctx, c, "here"); c.label(text="Turn my body to the phone"); r = c.row(align=True)
        for a, t in ((-30, "A bit left"), (0, "Straight"), (30, "A bit right")): r.operator("room.face", text=t).angle = a
        if p.data.get("rt_pose") != "standing": c.prop(p, "rt_seat_ui")
        c.prop(p, "rt_tall_ui")


class ROOM_PT_light(P_, Panel):
    bl_label = "Light"; bl_idname = "ROOM_PT_light"; bl_options = {"DEFAULT_CLOSED"}
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; o = sc.camera; A = json.loads(o.get("rt_advice", "{}")); cur = sc.get("rt_preset", ""); mine = cur.startswith(f"{o.name}: "); i = sc.get("rt_setup", -1) if mine else -1
        def line(k, t, s=None): r = l.row(align=True); r.operator("room.setup", text=t, depress=i == k).i = k; q = r.row(); q.scale_x = .3; q.label(text=f"{s:.0f}" if s is not None else "")
        if "rt_shot" in o: line(-1, "As planned" if full(o).get("by") == "direct" else "As you kept it" if full(o).get("by") == "me" else "As set for this view", full(o).get("score")); line(-2, "As it is today", A["now"]["points"] if A else None)
        for k, r in enumerate(A.get("ladder", [])): line(k, r["title"] if r["step"] != 4 else "With one purchase", r["points"])
        if i >= 0 and i < len(A.get("ladder", [])):
            b = l.box()
            for t in A["ladder"][i]["what_to_do"]: say(ctx, b, t, "DOT", 1.)
            for t in A["ladder"][i].get("watch_out", [])[:1]: say(ctx, b, t, "ERROR", 1.)
        if not working(ctx, l, "advise"): l.operator("room.advise", text="Try the lamps again" if A else "What light would help here?", icon="LIGHT")
        if A and not A["ladder"]: say(ctx, l, "Nothing else you own makes this picture better than the lamps as they are today.", "INFO")
        note(ctx, l, "light"); l.label(text="Lamps")
        for f in core.lamps(sc):
            if f.hide_render and not any(q["id"] == f["rt_id"] for q in json.loads(sc["rt_lights"])): continue      # belongs to another set-up
            r = l.split(factor=.55, align=True); r.prop(f, "rt_on_ui", text=f.name, icon="OUTLINER_OB_LIGHT" if f.rt_on_ui else "LIGHT", toggle=True); q = r.row(align=True); q.enabled = f.rt_on_ui; q.prop(f, "rt_dim_ui", text="", slider=True)
            if f.rt_on_ui and f["rt_kind"] in ("ring", "panel"): l.prop(f, "rt_cct_ui", text="Its colour (Kelvin)")
        if live.changed_light() or mine: l.operator("room.keep_light", icon="PINNED")
        r = l.row(align=True); r.operator("room.meter", text="Auto brightness", icon="LIGHT_SUN"); r.prop(sc, "rt_bright", text="")


class ROOM_PT_show(P_, Panel):
    bl_label = "Show"; bl_idname = "ROOM_PT_show"; bl_options = {"DEFAULT_CLOSED"}
    def draw(self, ctx):
        l, sc = self.layout, ctx.scene; g = l.column(align=True); g.prop(sc, "rt_points"); g.prop(sc, "rt_thirds"); idea = full(sc.camera).get("idea"); r = g.row(); r.enabled = bool(idea and idea.get("guides")); r.prop(sc, "rt_idea")
        if sc.rt_idea and idea: say(ctx, g, idea["why"], "BLANK1")
        g.prop(sc, "rt_app_zones"); r = g.row(); r.prop(sc, "rt_spiral")
        if sc.rt_spiral: r.prop(sc, "rt_spiral_flip")
        l.prop(sc, "rt_tidy_ui", toggle=True, icon="BRUSH_DATA"); l.prop(sc, "rt_tools")
        if core.has_photos():
            l.operator("room.photo", icon="IMAGE_DATA")
            if sc.camera.data.background_images: l.prop(sc.camera.data, "show_background_images", text="Photo over the view", toggle=True)
            if sc.camera.data.background_images and sc.camera.data.show_background_images: l.prop(sc.camera.data.background_images[0], "alpha", text="Strength", slider=True)


class ROOM_PT_picture(P_, Panel):
    bl_label = "Picture"; bl_idname = "ROOM_PT_picture"; bl_options = {"DEFAULT_CLOSED"}
    def draw(self, ctx):
        l = self.layout
        if not working(ctx, l, "picture"): r = l.row(); r.scale_y = 1.3; r.operator("room.picture", icon="RENDER_STILL").everything = False; l.operator("room.picture", text="All shots as pictures", icon="RENDERLAYERS").everything = True
        note(ctx, l, "picture"); l.operator("room.folder", icon="FILE_FOLDER"); L = core.shots()
        if ctx.scene.camera in L and len(L) > 1: l.separator(); l.operator("room.delete", icon="TRASH")


# ------------------------------------------------------------------------------------------------ over the picture

def frame_px(ctx):
    """Pixel rectangle of the phone's picture in this view, or None when somebody looks from elsewhere."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d as to2
    r3 = ctx.region_data; o = ctx.scene.camera
    if not o or not r3 or r3.view_perspective != "CAMERA": return None
    q = [to2(ctx.region, r3, o.matrix_world.normalized() @ v) for v in o.data.view_frame(scene=ctx.scene)]; return None if any(p is None for p in q) else (q[2].x, q[2].y, q[0].x, q[0].y)


def shapes(sc):
    """The lines to draw, in the picture's own coordinates (0..1 from the bottom left)."""
    n = sc.rt_spiral_flip; out = overlay.shapes(sc.render.resolution_y > sc.render.resolution_x, False, sc.rt_app_zones, sc.rt_spiral, (bool(n & 1), bool(n & 2)))
    if sc.rt_thirds: out += [("line", p, (1, 1, 1, .6)) for k in (1 / 3, 2 / 3) for p in ([(k, 0), (k, 1)], [(0, k), (1, k)])]
    if sc.rt_idea and not live.changed_place():
        for g in (full(sc.camera).get("idea") or {}).get("guides", []):
            P = [(x, 1 - y) for x, y in g["xy"]]; c = (1, .84, .35, .95)
            if g["kind"] == "rect": P = [P[0], (P[1][0], P[0][1]), P[1], (P[0][0], P[1][1])] if len(P) == 2 else P; P = P + P[:1]
            if g["kind"] == "point": k = sc.render.resolution_x / sc.render.resolution_y; P = [(P[0][0] + .012 * math.cos(a / 8 * math.pi), P[0][1] + .012 * k * math.sin(a / 8 * math.pi)) for a in range(17)]
            out.append(("line", P, c))
    return out


def text(x, y, t, size, c): blf.position(0, x, y, 0); blf.size(0, size); blf.color(0, *c, 1.); blf.draw(0, t); return blf.dimensions(0, t)[0]


def photo_over(ctx, cam, R):
    """The photo on top of the view. Blender does this as well, but only together with all its own overlays (outlines of lamps and cameras), which are off here."""
    b = cam.data.background_images[0] if cam.data.background_images and cam.data.show_background_images else None
    if not b or not b.image or ctx.space_data.overlay.show_overlays: return
    import gpu; from gpu_extras.batch import batch_for_shader
    s = gpu.shader.from_builtin("IMAGE_COLOR_SCENE_LINEAR_TO_REC709_SRGB"); x0, y0, x1, y1 = R; gpu.state.blend_set("ALPHA"); s.bind(); s.uniform_sampler("image", gpu.texture.from_image(b.image)); s.uniform_float("color", (1, 1, 1, b.alpha))
    batch_for_shader(s, "TRI_FAN", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "texCoord": [(0, 0), (1, 0), (1, 1), (0, 1)]}).draw(s); gpu.state.blend_set("NONE")


def draw_over():
    ctx = bpy.context; sc = ctx.scene
    if "rt_room" not in sc: return
    R = frame_px(ctx)
    if not R: return
    photo_over(ctx, sc.camera, R); at = lambda x, y: (R[0] + x * (R[2] - R[0]), R[1] + y * (R[3] - R[1])); overlay.draw(shapes(sc), at); k = scale(ctx)
    if sc.rt_idea and not live.changed_place():
        for g in (full(sc.camera).get("idea") or {}).get("guides", []):
            if g.get("label"): x, y = at(g["xy"][0][0], 1 - g["xy"][0][1]); blf.enable(0, blf.SHADOW); blf.shadow(0, 5, 0, 0, 0, .9); text(x + 6 * k, y - 16 * k, g["label"], 12 * k, (1, .84, .35)); blf.disable(0, blf.SHADOW)
    if sc.rt_app_zones and sc.render.resolution_y > sc.render.resolution_x: text(at(0, .02)[0] + 12 * k, at(0, .02)[1], "covered by the app", 11 * k, (.8, .8, .8))
    r = live.now["score"]; q = full(sc.camera)
    if not sc.rt_points or sc.camera.get("rt_role") == "photo" or ctx.screen.is_animation_playing: return
    if not live.changed() and q.get("scores"): r = {"score": q["score"], "scores": q["scores"]}
    if not r: return
    x, y = R[0] + 12 * k, R[3] + 8 * k if ctx.region.height - R[3] > 62 * k else R[1] + 12 * k      # above the picture; where there is no room, in its lower corner
    overlay.draw([("rect", (0, 0, 1, 1), (0, 0, 0, .86))], lambda u, v: (x + u * 128 * k, y + v * 46 * k)); w = text(x + 9 * k, y + 13 * k, f"{r['score']:.0f}", 30 * k, colour(r["score"]))
    for j, n in enumerate(("frame", "light")): text(x + 18 * k + w, y + (26 - 15 * j) * k, f"{n} {r['scores'][n]:.0f}", 11 * k, colour(r["scores"][n]))


CLASSES = [ROOM_UL_shots, ROOM_PT_empty, ROOM_PT_shots, ROOM_PT_frame, ROOM_PT_steps, ROOM_PT_camera, ROOM_PT_me, ROOM_PT_light, ROOM_PT_show, ROOM_PT_picture]


def register():
    global _draw
    for c in CLASSES: bpy.utils.register_class(c)
    for t, n, p in PROPS: setattr(t, n, p)
    if not bpy.app.background: _draw = bpy.types.SpaceView3D.draw_handler_add(draw_over, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _draw
    if _draw: bpy.types.SpaceView3D.draw_handler_remove(_draw, "WINDOW"); _draw = None
    for t, n, _ in PROPS: delattr(t, n)
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
