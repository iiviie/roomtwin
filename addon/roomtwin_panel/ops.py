"""What the buttons of the "Room" tab do."""
import json, math, os, pathlib, re, subprocess, threading, time, queue
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator
from mathutils import Vector
from . import core, live
from .core import RR, S, phone, spec, stage, state, timeline

WHEN = [("night", "Evening", "Dark outside: only your lamps"), ("day", "Day", "Daylight through the window helps")]
SHAPE = [("16:9", "Sideways", "Phone held sideways, 16:9: YouTube, laptop, TV"), ("9:16", "Upright", "Phone held upright, 9:16: Reels, Shorts, stories")]
KIND = [("all", "All kinds", "Everything there is for this time of day and this shape"), ("talk", "Talking", "You talk to the camera"), ("desk", "At the desk", "You work or explain something at the desk"),
        ("wide", "You in the room", "You are small, the room is part of the picture"), ("detail", "Things", "Close pictures of things, nobody in them"), ("look", "Looking around", "Views of the room that are no planned shots")]
SEAT = [("any", "Anywhere", "Whatever gives the best picture"), ("chair", "On the chair", "You sit on your chair, wherever it is best"), ("desk", "At the desk", "You sit at the desk"), ("standing", "Standing", "You stand")]


def full(o): return json.loads(o.get("rt_shot", "{}"))
def kind_of(q): return q.get("group") or "look"


def fits(o, sc):
    """Does this shot belong in the list as it is filtered now? Views without a time of day or a shape of their own always do."""
    q = full(o); k = sc.rt_kind; g = kind_of(q)
    return (g == k if k != "all" else g != "look") and (q.get("when") in (None, sc.rt_when)) and (g == "look" or q.get("aspect", "16:9") == sc.rt_shape or q.get("aspect") not in ("16:9", "9:16"))


def place(o, i):
    """Where a shot stands in the list: what you kept, then the plan in its own order (best first; an idea counts there, so the points may go up and down by a few)."""
    return o.type != "CAMERA", full(o).get("by") != "me", i


def listed(sc): return [o for i, o in sorted(enumerate(core.shots()), key=lambda q: place(q[1], q[0])) if fits(o, sc)]


def show(ctx, o):
    """Go to a shot, and see it through the phone."""
    sc = ctx.scene; RR.goto(sc, o); through(ctx)
    if o.get("rt_new"): live.later(lambda n=o.name: measure(n))


def measure(name):
    """A shot that was found or kept in the open file gets its bounced light and its exposure when it is first shown (two or three seconds)."""
    o = bpy.data.objects.get(name); sc = live.scene()
    if not o or not o.get("rt_new") or sc.camera != o: return
    w = bpy.context.window_manager.windows[0]; a = next(a for a in w.screen.areas if a.type == "VIEW_3D"); del o["rt_new"]
    with bpy.context.temp_override(window=w, screen=w.screen, area=a, region=next(r for r in a.regions if r.type == "WINDOW"), scene=sc): RR.ready(sc, [name])


def through(ctx):
    for w in ctx.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D": a.spaces[0].region_3d.view_perspective = "CAMERA"


def renumber(sc):
    """One frame per shot, in the order of the list: the arrow keys."""
    now = sc.camera; sc.timeline_markers.clear()
    for i, o in enumerate(core.shots()): sc.timeline_markers.new(o.name, frame=i + 1).camera = o
    sc.frame_end = max(1, len(core.shots())); sc.camera = now; timeline.jump(sc, now)


def adopt(sc, plan):
    """Put planned (or improved) shots into the open file, by the same rules as into room.json: older planned ones of the same kind make room, kept ones stay. -> the new cameras"""
    C = bpy.data.collections["Shots"]; J = {"shots": [{**full(o), "name": o.name} for o in core.shots()], "light_presets": json.loads(sc.get("rt_presets", "{}"))}; had = {s["name"] for s in J["shots"]}; plan = {**plan, "shots": [{k: v for k, v in s.items() if k != "exposure"} for s in plan["shots"]]}
    core.direct().write(J, plan); new = J["shots"][len(J["shots"]) - len(plan["shots"]):]; names = {s["name"] for s in new}; stay = {s["name"] for s in J["shots"]} - names; sc["rt_presets"] = json.dumps(J["light_presets"])
    for o in core.shots():
        if o.name not in stay: bpy.data.objects.remove(o)
    out = []
    for s in new: o = S.build_shot(s, C, 0); o["rt_new"] = True; out.append(o)
    renumber(sc); return out


def free_name(base):
    n, i = base, 2
    while bpy.data.objects.get(n): n = f"{base} {i}"; i += 1
    return n


class Room:
    """For every operator: only in a file that roomtwin made."""
    bl_options = {"REGISTER", "UNDO"}
    @classmethod
    def poll(cls, ctx): return ctx.scene.camera is not None and "rt_room" in ctx.scene


class Idle(Room):
    @classmethod
    def poll(cls, ctx):
        if live.job: cls.poll_message_set("Wait until the work that is running has finished"); return False
        return super().poll(ctx)


# ------------------------------------------------------------------------------------------------ shots

class ROOM_OT_step(Room, Operator):
    bl_idname = "room.step"; bl_label = "Next shot"; bl_description = "Go to the next or previous shot of the list, with its light, your place and everything that has to be cleared away"; bl_options = {"REGISTER"}; d: IntProperty(default=1)
    def execute(self, ctx):
        L = listed(ctx.scene) or core.shots(); now = ctx.scene.camera
        if not L: return {"CANCELLED"}
        show(ctx, L[(L.index(now) + self.d) % len(L)] if now in L else L[0]); return {"FINISHED"}


class ROOM_OT_find(Idle, Operator):
    bl_idname = "room.find"; bl_label = "Find new shots"; bl_description = "Searches the whole room for the best frames together with the best use of your lamps. Takes about half a minute; you can go on working. Older planned shots of the same kind are replaced, frames you kept stay"
    when: EnumProperty(name="When", items=WHEN); shape: EnumProperty(name="Phone", items=SHAPE); kind: EnumProperty(name="What for", items=[("all", "A mix", "Three to talk to the camera, one at the desk, one of you in the room, one of a thing")] + KIND[1:5]); seat: EnumProperty(name="You", items=SEAT)

    def invoke(self, ctx, event): sc = ctx.scene; self.when, self.shape = sc.rt_when, sc.rt_shape; return ctx.window_manager.invoke_props_dialog(self, width=360, confirm_text="Search")

    def draw(self, ctx):
        c = self.layout.column()
        for p, t in (("when", "When"), ("shape", "Phone")): r = c.split(factor=.25); r.label(text=t); r.row(align=True).prop(self, p, expand=True)
        for p, t in (("kind", "What for"), ("seat", "You")): r = c.split(factor=.25); r.label(text=t); r.prop(self, p, text="")

    def execute(self, ctx):
        h = live.slow(); sc = ctx.scene
        if not h: self.report({"ERROR"}, "Searching needs the project's own Python, the folder .venv inside roomtwin, and it is not there. Its README says how to make it. Everything else in this panel works without it"); return {"CANCELLED"}
        wish = {} if self.seat == "any" or self.kind in ("detail", "desk") else {"seat": self.seat}; when, shape, kind = self.when, self.shape, self.kind

        def then(r):
            if "error" in r: live.note("find", f"The search did not work: {r['error']}"); return
            p = r["answer"]
            if not p["shots"]: live.note("find", p["note"]); return
            new = adopt(live.scene(), p); s = live.scene(); s.rt_when, s.rt_shape, s.rt_kind = when, shape, kind; show(bpy.context, max(new, key=lambda o: o["rt_score"])); live.note("find", f"{len(new)} new shot{'s' * (len(new) > 1)} in the list."); bpy.ops.ed.undo_push(message="Find new shots")
        live.note("find", ""); live.start("find", "Looking for good places in the whole room", then); h.ask(live.progress, sc, do="plan", when=when, aspect=shape, group=None if kind == "all" else kind, wish=wish or None); return {"FINISHED"}


class ROOM_OT_cancel(Operator):
    bl_idname = "room.cancel"; bl_label = "Stop"; bl_description = "Stop the work that is running"; bl_options = {"INTERNAL"}
    def execute(self, ctx): live.cancel(); return {"FINISHED"}


class ROOM_OT_keep(Room, Operator):
    bl_idname = "room.keep"; bl_label = "Keep this frame"; bl_description = "Put exactly what you see now, with this light and your place, into the list as a shot of your own: a new search never replaces it. Save the file (Cmd or Ctrl + S) to have it tomorrow"
    def execute(self, ctx):
        sc = ctx.scene; q = state.view(sc)
        if not q: self.report({"INFO"}, "This is the place of a photo. Go to a shot first"); return {"CANCELLED"}
        old = full(sc.camera); r = live.now["score"] or {}; same = not live.changed(); L = state.light(sc); name = free_name(f"{sc.camera.name} (kept)" if same and old.get("by") == "direct" else "My frame"); size = r.get("shot")
        group = "detail" if q.get("hero") else {"WS": "wide", "BROLL": "detail"}.get(size, "desk" if old.get("group") == "desk" else "talk") if q.get("subject") else None
        s = {**q, "name": name, "preset": name, "by": "me", "group": group, "when": moment(sc), "shot": size, "why": r.get("good", []), "fix": [t for t in [r.get("fix")] if t], **{k: old[k] for k in ("steps", "idea", "but") if same and k in old}}
        if r: s.update(score=round(r["score"]), scores={k: round(v) for k, v in r["scores"].items()})
        s = {k: v for k, v in s.items() if v is not None or k == "subject"}; s["exposure"] = round(sc.view_settings.exposure, 2); P = json.loads(sc.get("rt_presets", "{}")); P[name] = {**L, "name": name, "by": "me"}; sc["rt_presets"] = json.dumps(P)
        o = S.build_shot(s, bpy.data.collections["Shots"], 0); renumber(sc); sc.rt_when = s["when"]; sc.rt_kind = "all" if group else "look"
        if q["aspect"] in ("16:9", "9:16"): sc.rt_shape = q["aspect"]
        show(ctx, o); self.report({"INFO"}, f"Kept as “{name}”. Its name is at the top of “This frame”: click it to call it something else"); return {"FINISHED"}


class ROOM_OT_back(Room, Operator):
    bl_idname = "room.back"; bl_label = "Back to the shot"; bl_description = "Undo what you changed: the camera, you and the lamps go back to how this shot was planned"
    def execute(self, ctx): show(ctx, ctx.scene.camera); return {"FINISHED"}


class ROOM_OT_delete(Room, Operator):
    bl_idname = "room.delete"; bl_label = "Remove this shot"; bl_description = "Take this shot out of the list (Cmd or Ctrl + Z brings it back)"
    def execute(self, ctx):
        sc = ctx.scene; o = sc.camera; L = listed(sc)
        if o not in core.shots() or len(core.shots()) < 2: self.report({"INFO"}, "Keep at least one shot"); return {"CANCELLED"}
        i = L.index(o) if o in L else 0; rest = [q for q in L if q != o] or [q for q in core.shots() if q != o]; show(ctx, rest[min(i, len(rest) - 1)]); bpy.data.objects.remove(o); renumber(sc); return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ this frame

def moment(sc):
    """Is it day in the picture?"""
    return "day" if any(o["rt_on"] for o in core.lamps(sc) if o["rt_kind"] == "window") else "night"


class ROOM_OT_improve(Idle, Operator):
    bl_idname = "room.improve"; bl_label = "Improve this frame"; bl_description = "Looks for the one to three small changes that help most: turn or move the phone a little, move yourself, set the lamps, clear something away. Takes 5 to 20 seconds"
    def execute(self, ctx):
        sc = ctx.scene; v = state.view(sc); h = live.slow()
        if not h: self.report({"ERROR"}, "This needs the project's own Python, the folder .venv inside roomtwin, and it is not there. Its README says how to make it"); return {"CANCELLED"}
        if not v or not (v.get("subject") or v.get("hero")): self.report({"INFO"}, "Put yourself in the picture first: “You”, then “Me in the picture”"); return {"CANCELLED"}
        name = sc.camera.name; k = state.key(sc)
        def then(r): live.better.update(of=name, at=k, **({"error": r["error"]} if "error" in r else {"answer": r["answer"], "error": None}))
        live.better.clear(); live.start("improve", "Trying what helps", then); h.ask(live.progress, sc, do="improve", view={**v, "name": name}, light=state.light(sc), when=moment(sc)); return {"FINISHED"}


class ROOM_OT_better(Room, Operator):
    bl_idname = "room.better"; bl_label = "Show me"; bl_description = "Shows the improved frame. It becomes a new shot in the list, the one you had stays"
    def execute(self, ctx):
        r = live.better.get("answer")
        if not r or not r["shots"]: return {"CANCELLED"}
        sc = ctx.scene; s = {**r["shots"][0], "by": "me", "name": free_name(re.sub(r"( \(better\)( \d+)?)+$", "", live.better["of"]) + " (better)")}; P = {s["name"]: {**r["light_presets"][r["shots"][0]["preset"]], "by": "me"}}; s["preset"] = s["name"]
        o = adopt(sc, {**r, "shots": [s], "light_presets": P, "aspect": "", "group": "none"})[0]; live.better.clear(); sc.rt_kind = "all"; sc.rt_when = s["when"]; show(ctx, o); return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ the phone

class ROOM_OT_through(Room, Operator):
    bl_idname = "room.through"; bl_label = "Look through the phone"; bl_description = "Back to the picture the phone takes"; bl_options = {"REGISTER"}
    def execute(self, ctx): through(ctx); return {"FINISHED"}


class ROOM_OT_walk(Room, Operator):
    bl_idname = "room.walk"; bl_label = "Walk around with the phone"; bl_description = "Move the mouse to look around. W A S D walk, E and Q raise and lower the phone, the wheel changes the speed. Click to stay there, right-click to go back"
    def execute(self, ctx): through(ctx); ctx.space_data.lock_camera = True; return bpy.ops.view3d.walk("INVOKE_DEFAULT")


class ROOM_OT_level(Room, Operator):
    bl_idname = "room.level"; bl_label = "Hold it level"; bl_description = "Take out the tilt to the side, so that walls and doors stand upright"
    def execute(self, ctx): o = ctx.scene.camera; S.aim(o, o.location + (o.matrix_world.to_3x3() @ Vector((0, 0, -1)))); return {"FINISHED"}


class ROOM_OT_aim(Room, Operator):
    bl_idname = "room.aim"; bl_label = "Turn the phone to me"; bl_description = "Turns the phone until your eyes are a third from the top, and left, in the middle or right"; where: EnumProperty(items=[("L", "Left", ""), ("C", "Middle", ""), ("R", "Right", "")], default="C")
    def execute(self, ctx):
        from bpy_extras.object_utils import world_to_camera_view as wv
        sc, o, p = ctx.scene, ctx.scene.camera, S.person()
        if not p: return {"CANCELLED"}
        if p.hide_render: S.show_person(sc, True)
        ctx.view_layer.update(); e = p.matrix_world @ Vector(p.data["kp_eyes"]); fx = {"L": 1 / 3, "C": .5, "R": 2 / 3}[self.where]; S.aim(o, e); ctx.view_layer.update(); tr = o.data.view_frame(scene=sc)[0]; kx, ky = 2 * tr.x / abs(tr.z), 2 * tr.y / abs(tr.z)      # frame size at distance 1
        for _ in range(6): v = wv(sc, o, e); o.rotation_euler.z -= (v.x - fx) * kx; o.rotation_euler.x += (v.y - .66) * ky; ctx.view_layer.update()      # Newton steps on pan and tilt
        o.data.dof.focus_distance = (e - o.location).length; return {"FINISHED"}


class ROOM_OT_photo(Room, Operator):
    bl_idname = "room.photo"; bl_label = "Stand where a photo was taken"; bl_description = "To compare the model with your own photos: “Photo over the view” lays the photo on top. Next or previous shot brings you back"; bl_options = {"REGISTER"}; name: StringProperty(default="")
    def execute(self, ctx):
        C = bpy.data.collections.get("Photo cameras"); L = sorted(C.objects, key=lambda o: o.name) if C else []
        if not L: self.report({"INFO"}, "This file has no photos in it"); return {"CANCELLED"}
        sc = ctx.scene; o = bpy.data.objects.get(self.name) or L[(L.index(sc.camera) + 1) % len(L) if sc.camera in L else 0]; r = sc.render; k = 1920 / max(o["rt_w"], o["rt_h"]); stage.show(sc, o)
        r.resolution_x, r.resolution_y = round(o["rt_w"] * k), round(o["rt_h"] * k); first = json.loads(sc["rt_json"]).get("start_preset")
        if first in json.loads(sc.get("rt_presets", "{}")): S.apply_preset(sc, first)
        if "rt_exposure" in o: sc.view_settings.exposure = o["rt_exposure"]
        S.show_person(sc, False); through(ctx); core.window.fit(sc); return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ you

class ROOM_OT_face(Room, Operator):
    bl_idname = "room.face"; bl_label = "Turn to the phone"; bl_description = "Turn your body towards the phone. A little to the side looks less like a passport photo; the eyes stay on the phone"; angle: FloatProperty(default=0.)
    def execute(self, ctx):
        p = S.person(); d = ctx.scene.camera.matrix_world.translation - p.matrix_world.translation; p.rotation_euler.z = math.atan2(d.x, -d.y) + math.radians(self.angle)
        if p.hide_render: S.show_person(ctx.scene, True)
        S.bring_chair(ctx.scene); stage.settle(ctx.scene); return {"FINISHED"}


def put_me(sc, x, y):
    p = S.person(); p.location = (x, y, 0)
    if p.hide_render: S.show_person(sc, True)
    S.bring_chair(sc); stage.settle(sc); bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view as wv
    v = wv(sc, sc.camera, p.matrix_world @ Vector(p.data["kp_eyes"]))
    if not (v.z > .2 and .05 < v.x < .95 and .05 < v.y < .97): bpy.ops.room.aim(where="C")      # the phone stays where it is, but looks at you


class ROOM_OT_here(Room, Operator):
    bl_idname = "room.here"; bl_label = "Put me where I click"; bl_description = "Shows the room from above. Click on the floor where you want to be. If you sit, your chair comes along; the phone turns to you if you would be out of the picture"
    x: FloatProperty(options={"HIDDEN"}); y: FloatProperty(options={"HIDDEN"})
    def execute(self, ctx): put_me(ctx.scene, self.x, self.y); return {"FINISHED"}

    def invoke(self, ctx, event):
        r = json.loads(ctx.scene["rt_room"]); self.back = core.window.above(ctx.area, [(x, -z) for x, z in r["polygon_xz"]]); ctx.window_manager.modal_handler_add(self); ctx.window.cursor_modal_set("CROSSHAIR"); ctx.workspace.status_text_set("Click on the floor where you want to be. Right-click or Esc: leave everything as it is"); live.note("here", "This is your room from above. Click where you want to be. Esc stops."); return {"RUNNING_MODAL"}

    def end(self, ctx, r): self.back(); ctx.window.cursor_modal_restore(); ctx.workspace.status_text_set(None); live.note("here", ""); return r

    def modal(self, ctx, event):
        from bpy_extras import view3d_utils as vu
        if event.type in ("RIGHTMOUSE", "ESC"): return self.end(ctx, {"CANCELLED"})
        if event.type != "LEFTMOUSE" or event.value != "PRESS": return {"PASS_THROUGH"} if event.type in ("MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM") else {"RUNNING_MODAL"}
        a = ctx.area; r = next(r for r in a.regions if r.type == "WINDOW"); u = next((r for r in a.regions if r.type == "UI"), None); over = lambda q: q and q.width > 40 and q.x <= event.mouse_x < q.x + q.width and q.y <= event.mouse_y < q.y + q.height
        if not over(r) or over(u): self.end(ctx, {"CANCELLED"}); return {"CANCELLED", "PASS_THROUGH"}      # another button was meant
        at = event.mouse_x - r.x, event.mouse_y - r.y; o, d = vu.region_2d_to_origin_3d(r, a.spaces[0].region_3d, at), vu.region_2d_to_vector_3d(r, a.spaces[0].region_3d, at)
        q = o + d * (-o.z / d.z)
        if not spec.inside({"room": json.loads(ctx.scene["rt_room"])}, q.x, -q.y, .2): live.note("here", "That is too close to a wall, or outside. Click on free floor, or press Esc."); return {"RUNNING_MODAL"}
        self.x, self.y = q.x, q.y; self.end(ctx, {"FINISHED"}); put_me(ctx.scene, q.x, q.y); return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ light

def expose(sc): sc.view_settings.exposure = max(-8., min(8., RR.meter(sc)))      # in a dark room a phone gives up as well


def today(sc):
    """The lamps as they are in the room today, at the time of day this shot is for: the set-up the room starts with, or, when that leaves you in the dark, every lamp as room.json has it."""
    L = json.loads(sc["rt_lights"]); day = full(sc.camera).get("when") == "day"; p = json.loads(sc.get("rt_presets", "{}")).get(json.loads(sc["rt_json"]).get("start_preset")) or {}
    if not any(p.get("lights", {}).get(l["id"], {}).get("on") for l in L if l["kind"] != "window"): p = {"wb": 4500, "lights": {l["id"]: {"on": spec.lit(l)} for l in L}}
    return {**{k: v for k, v in p.items() if k in ("wb", "add")}, "lights": {**p["lights"], **{l["id"]: {"on": day} for l in L if l["kind"] == "window"}}}


class ROOM_OT_setup(Room, Operator):
    bl_idname = "room.setup"; bl_label = "Use this light"; i: IntProperty(default=-1, options={"HIDDEN"})
    @classmethod
    def description(cls, ctx, p): return "The lamps as this shot was planned" if p.i == -1 else "The lamps as they are in your room today" if p.i == -2 else "Shows this advice in the picture. “Keep this light” makes it the light of the shot"
    def execute(self, ctx):
        sc = ctx.scene; o = sc.camera; P = json.loads(sc.get("rt_presets", "{}")); A = json.loads(o.get("rt_advice", "{}")); own = o.get("rt_preset")
        if self.i == -1: return bpy.ops.room.back()
        r = A["ladder"][self.i] if self.i >= 0 else {"title": "as it is today", "preset": today(sc)}; n = f"{o.name}: {r['title']}"; P[n] = {**r["preset"], "name": n, "by": "light"}; sc["rt_presets"] = json.dumps(P); S.apply_preset(sc, n)
        was = sc.get("rt_setup", -1); moved = 0 <= was < len(A.get("ladder", [])) and "view" in A["ladder"][was]; v = r.get("view") or (A.get("from") if moved else None)      # advice may move the phone and you; the next one is meant for where it was asked
        if v: S.place_shot(o, {**full(o), **{k: v[k] for k in ("pos", "look_at", "roll_deg", "lens", "aspect") if k in v}}); stage.pose(sc, v.get("subject"), o)
        expose(sc); sc["rt_setup"] = self.i; return {"FINISHED"}


class ROOM_OT_advise(Idle, Operator):
    bl_idname = "room.advise"; bl_label = "What light would help here?"; bl_description = "Tries every switch, every place for the lamps you own, a white sheet as a reflector and one soft light you could buy, for exactly this picture. The points are for the whole picture, frame and light. Takes a few seconds"
    def execute(self, ctx):
        sc = ctx.scene; v = state.view(sc); h = live.slow() or live.quick()
        if not h: self.report({"ERROR"}, "No Python was found to work this out"); return {"CANCELLED"}
        if not v or not (v.get("subject") or v.get("hero")): self.report({"INFO"}, "Put yourself in the picture first: “You”, then “Me in the picture”"); return {"CANCELLED"}
        name = sc.camera.name
        def then(r):
            o = bpy.data.objects.get(name)
            if "error" in r: live.note("light", f"That did not work: {r['error']}"); return
            a = r["answer"]
            if o: o["rt_advice"] = json.dumps({**{k: a[k] for k in ("ladder", "now")}, "from": {k: v[k] for k in ("pos", "look_at", "roll_deg", "lens", "aspect", "subject") if k in v}}, default=str); sc["rt_setup"] = -1
        live.note("light", ""); live.start("advise", "Trying the lamps", then); h.ask(live.progress, sc, do="advise", view={**v, "name": name}, light=today(sc), when=moment(sc)); return {"FINISHED"}


class ROOM_OT_keep_light(Room, Operator):
    bl_idname = "room.keep_light"; bl_label = "Keep this light"; bl_description = "From now on this shot has the light you see. The camera stays as it was planned; to keep a moved camera as well use “Keep this frame”"
    def execute(self, ctx):
        sc = ctx.scene; o = sc.camera
        if "rt_shot" not in o: return {"CANCELLED"}
        P = json.loads(sc.get("rt_presets", "{}")); n = o.name if o.name not in P or o.get("rt_preset") == o.name else free_light(P, o.name); P[n] = {**state.light(sc), "name": n, "by": "me"}; sc["rt_presets"] = json.dumps(P); q = full(o); q["preset"] = n; r = live.now["score"]
        for v in bpy.data.objects:      # its bounced light was measured for the old lamps
            if v.type == "LIGHT_PROBE" and v.get("rt_preset") == n: bpy.data.objects.remove(v); break
        if r and not live.changed_place(): q["score"], q["scores"] = round(r["score"]), {k: round(x) for k, x in r["scores"].items()}; o["rt_score"] = float(q["score"])
        q["exposure"] = o["rt_exposure"] = round(sc.view_settings.exposure, 2); o["rt_shot"] = json.dumps(q); o["rt_preset"] = n; show(ctx, o); return {"FINISHED"}


def free_light(P, base):
    i = 2
    while f"{base} {i}" in P: i += 1
    return f"{base} {i}"


class ROOM_OT_meter(Room, Operator):
    bl_idname = "room.meter"; bl_label = "Set the brightness like a phone"; bl_description = "The phone looks half at your face and half at the whole picture. Press this after you have moved the camera or a lamp"
    def execute(self, ctx): expose(ctx.scene); return {"FINISHED"}


# ------------------------------------------------------------------------------------------------ pictures

def open_file(f): bpy.ops.wm.path_open(filepath=str(f)) if f.exists() else None


def folder(): return pathlib.Path(bpy.path.abspath("//shots") if bpy.data.filepath else os.path.join(bpy.app.tempdir, "shots"))


class ROOM_OT_picture(Idle, Operator):
    bl_idname = "room.picture"; bl_label = "Take a picture"; everything: BoolProperty(default=False, options={"HIDDEN"})
    @classmethod
    def description(cls, ctx, p): return "Every shot of the file as a finished picture, and a sheet with all of them. About a minute per picture, in the background: you can go on working" if p.everything else "What you see now as a finished picture with real light. Takes about a minute, in the background: you can go on working"
    def execute(self, ctx):
        sc = ctx.scene; d = folder(); d.mkdir(parents=True, exist_ok=True); py = core.project_python() or core.blender_python(); copy = os.path.join(bpy.app.tempdir, "picture.blend"); timeline.as_it_is = True; dirty = bpy.data.is_dirty or not bpy.data.filepath
        try: bpy.ops.wm.save_as_mainfile(filepath=copy, copy=True, compress=False)
        finally: timeline.as_it_is = False
        if not dirty: t = os.path.getmtime(bpy.data.filepath); os.utime(copy, (t, t))      # pictures that are newer than the file are kept
        f = d / f"{bpy.path.clean_name(sc.camera.name)[:60]} {time.strftime('%Y-%m-%d %H.%M.%S')}.jpg"; n = len(core.shots()); cmd = [py, str(core.CODE / "roomtwin/blend/finals.py"), copy, str(d)] + ([] if self.everything else ["--this", str(f)])
        end = d / "sheet.jpg" if self.everything else f; live.note("picture", "")

        def line(t):
            if t.startswith("FINAL ") and self_all: live.job.update(part=min(1, live.job.get("done", 0) / n + 1 / n), done=live.job.get("done", 0) + 1, say=f"{live.job.get('done', 0) + 1} of {n} pictures")
            elif t.startswith("SAMPLE ") and not self_all: a, b = t.split()[1].split("/"); live.job.update(part=int(a) / int(b), say="Taking the picture")
            elif t == "KERNELS": live.job["say"] = "Blender gets your graphics card ready"      # the very first time this takes minutes
            elif "waiting for" in t: live.job["say"] = "Waiting for another heavy job on this computer"
        def then(r):
            if "error" in r: live.note("picture", f"The picture was not made: {r['error']}"); return
            live.note("picture", f"Saved: {end.name}"); open_file(end)
        self_all = self.everything; j = live.Program(cmd, line, {**os.environ, "BLENDER": bpy.app.binary_path}); live.start("picture", f"0 of {n} pictures" if self_all else "Getting ready", then, j.stop); return {"FINISHED"}


class ROOM_OT_folder(Room, Operator):
    bl_idname = "room.folder"; bl_label = "Open the folder"; bl_description = "Where the finished pictures are"; bl_options = {"REGISTER"}
    def execute(self, ctx): d = folder(); d.mkdir(parents=True, exist_ok=True); open_file(d); return {"FINISHED"}


CLASSES = [c for c in list(globals().values()) if isinstance(c, type) and issubclass(c, Operator) and c is not Operator]


def register(): [bpy.utils.register_class(c) for c in CLASSES]
def unregister(): [bpy.utils.unregister_class(c) for c in reversed(CLASSES)]
