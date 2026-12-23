"""The timeline as a list of shots: frame 1 = shot 1, the arrow keys step through them.

With the "Room" add-on, on_frame() shows each shot (stage.show) when the timeline gets there; what somebody changes by hand stays until the next step.
Without it the same states are in the file as keyframes (write), so the arrow keys still switch camera, light, exposure, person and moved things. The keyframes sleep while
our own code drives the scene (sleep / wake): an animated value jumps back at every render, and a lamp moved by hand would too.
What Blender cannot keyframe is the shape of the frame: without the add-on a 9:16 shot shows in the 16:9 frame of the first shot."""
import bpy
from . import scene as S, stage, window

STAND_INS = "Without the Room add-on"      # Blender cannot keyframe a mesh: copies of what changes its shape (the person's pose, a lamp's stand) that show in their own frames
_at = {}      # scene -> the frame that was handled last
as_it_is = False      # True while a copy of the file is written that has to show what the window shows now: its keyframes stay asleep


def shot_at(sc, frame): return next((m.camera for m in sc.timeline_markers if m.frame == frame and m.camera), None)


def jump(sc, cam):
    """Move the timeline to the frame of this shot, if it has one."""
    f = next((m.frame for m in sc.timeline_markers if m.camera == cam), None)
    if f is not None: _at[sc.name] = f
    if f is not None and sc.frame_current != f: sc.frame_set(f)


@bpy.app.handlers.persistent
def on_frame(sc, _dg=None):
    """Blender calls this before it draws a new frame, and also when a render of the same frame starts: then nothing may change."""
    if _at.get(sc.name) == sc.frame_current: return
    _at[sc.name] = sc.frame_current; cam = shot_at(sc, sc.frame_current)
    if cam and cam.name != sc.get("rt_shown"): stage.show(sc, cam); window.fit(sc)


@bpy.app.handlers.persistent
def on_load(_=None):
    for sc in bpy.data.scenes: sleep(sc); _at[sc.name] = sc.frame_current
    if any("rt_room" in sc for sc in bpy.data.scenes): window.first_look()


@bpy.app.handlers.persistent
def before_save(_=None): [wake(sc) for sc in bpy.data.scenes if not as_it_is]


@bpy.app.handlers.persistent
def after_save(_=None): [sleep(sc) for sc in bpy.data.scenes]


HOOKS = (("frame_change_pre", on_frame), ("load_post", on_load), ("save_pre", before_save), ("save_post", after_save))


def register():
    for n, f in HOOKS: getattr(bpy.app.handlers, n).append(f)
    if hasattr(bpy.data, "scenes"): on_load()      # while add-ons load at start-up there is no file yet; load_post follows


def unregister():
    for n, f in HOOKS:
        L = getattr(bpy.app.handlers, n)
        if f in L: L.remove(f)


# ------------------------------------------------------------------------------------------------ the same as keyframes

def _values(sc):
    """Everything a shot can change, as {(owner of the property, name): value}."""
    out = {}
    for o in sc.objects:
        if o.get("rt_role") in ("shot", "photo", "wall", "floor", "ceiling"): continue
        out |= {(o, n): tuple(getattr(o, n)) for n in ("location", "rotation_euler")} | {(o, n): getattr(o, n) for n in ("hide_viewport", "hide_render")}
        if o.type == "LIGHT": out |= {(o.data, n): getattr(o.data, n) for n in ("energy", "temperature", "size", "size_y") if hasattr(o.data, n)}
        if o.type == "LIGHT_PROBE" and o.data.type == "VOLUME": out[o.data, "intensity"] = o.data.intensity
    for m in bpy.data.materials:
        if '"emitter"' in m.get("rt_spec", "") or '"outside"' in m.get("rt_spec", ""): b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); out |= {(b.inputs[n], "default_value"): v if isinstance(v, float) else tuple(v) for n in ("Emission Color", "Emission Strength") for v in [b.inputs[n].default_value]}
    b = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"); out |= {(b.inputs[0], "default_value"): tuple(b.inputs[0].default_value), (b.inputs[1], "default_value"): b.inputs[1].default_value}
    return out | {(sc.view_settings, n): getattr(sc.view_settings, n) for n in ("exposure", "white_balance_temperature", "white_balance_tint")}


def _look(o): return (o.data.name, *(m.name if m else "" for m in o.data.materials), *(p.material_index for p in list(o.data.polygons)[:1]))


def _curves():
    """(id, its curves) of every action write() made."""
    for a in bpy.data.actions:
        if a.get("rt_shots"):
            for l in a.layers:
                for s in l.strips:
                    for b in s.channelbags: yield from b.fcurves


def write(sc):
    """Write every shot into the keyframes of its frame. Call it last, when lamps, shots and exposures are final."""
    clear(sc); cam = sc.camera; marks = sorted((m for m in sc.timeline_markers if m.camera), key=lambda m: m.frame); V, L = {}, {}; body = [o for o in sc.objects if o.type == "MESH" and o.get("rt_role") in ("subject", "fixture", "outside") or o.get("rt_kind") in ("monitor", "laptop")]
    if len(marks) < 2: return
    for m in marks: stage.show(sc, m.camera); V[m.frame] = _values(sc); L[m.frame] = {o: _look(o) for o in body if not o.hide_render}
    stage.show(sc, marks[0].camera); C = S.coll(STAND_INS); first = {o: _look(o) for o in body}
    for o in body:
        for look in {L[f][o] for f in L if o in L[f]} - {first[o]}:
            frames = {f for f in L if L[f].get(o) == look}; stage.show(sc, next(m.camera for m in marks if m.frame in frames)); q = o.copy(); q.data = o.data.copy() if o.data.name == first[o][0] else o.data      # the same screen with another picture on it needs a mesh of its own
            for k in ("rt_role", "rt_id", "rt_kind", "rt_seat"):
                if k in q: del q[k]
            q.name = f"{o.name} in frame {min(frames)}"; q["rt_for"] = o.name; C.objects.link(q)
            for f in V: V[f] |= {(q, n): f not in frames for n in ("hide_viewport", "hide_render")} | {(o, n): V[f][o, n] or f in frames for n in ("hide_viewport", "hide_render")}
    stage.show(sc, marks[0].camera); ids = set()
    for k in V[marks[0].frame]:
        v = [V[m.frame].get(k, V[marks[0].frame][k]) for m in marks]
        if all(x == v[0] for x in v): continue
        (q, n) = k; now = getattr(q, n)
        for m, x in zip(marks, v): setattr(q, n, x); q.keyframe_insert(n, frame=m.frame)
        setattr(q, n, now); ids.add(q.id_data)
    for i in ids: i.animation_data.action["rt_shots"] = True
    for c in _curves():
        for p in c.keyframe_points: p.interpolation = "CONSTANT"
    sc["rt_keys"] = "awake"; sleep(sc); stage.show(sc, cam or marks[0].camera)


def _awake(sc, on):
    for c in _curves(): c.mute = not on
    q = S.find_layer(sc.view_layers[0].layer_collection, STAND_INS)
    if q: q.exclude = not on
    if q and not on:      # in the frames of a stand-in the thing itself is hidden, and Blender leaves it like that: a file opened or saved there would have lost its screen
        for o in {bpy.data.objects.get(c.get("rt_for") or c.name.rsplit(" in frame ", 1)[0]) for c in q.collection.objects if not c.hide_render} - {None}: o.hide_render = o.hide_viewport = S.gone(o)
    sc["rt_keys"] = "awake" if on else "asleep"


def sleep(sc):
    if sc.get("rt_keys") == "awake": _awake(sc, False)


def wake(sc):
    if sc.get("rt_keys") == "asleep": _awake(sc, True)


def clear(sc):
    for a in [a for a in bpy.data.actions if a.get("rt_shots")]: bpy.data.actions.remove(a)
    c = bpy.data.collections.get(STAND_INS)
    if c: [bpy.data.objects.remove(o) for o in list(c.objects)]; bpy.data.collections.remove(c)
    if "rt_keys" in sc: del sc["rt_keys"]
