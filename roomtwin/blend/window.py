"""How the Blender window looks when the room opens, for somebody who hardly knows Blender: one big picture through the phone, the "Room" sidebar beside it, nothing else.
"Back to Previous" at the top of the window brings Blender's usual panels back."""
import math
import bpy
from mathutils import Quaternion

SIDEBAR = .16      # share of the width the sidebar takes before Blender has drawn it once
_aspect = {}       # scene -> frame shape the views were fitted to last


def views(screens=None):
    """(area, size of its picture, width of the sidebar over it) of every 3D view that looks through the camera."""
    for s in screens or [w.screen for w in bpy.context.window_manager.windows]:
        for a in s.areas:
            if a.type != "VIEW_3D" or a.spaces[0].region_3d.view_perspective != "CAMERA": continue
            r = {r.type: r for r in a.regions}; W, H = (r["WINDOW"].width, r["WINDOW"].height) if r["WINDOW"].width > 50 else (a.width, a.height); u = r["UI"].width if "UI" in r else 0; yield a, (W, H), 0 if not a.spaces[0].show_region_ui else u if u > 40 else SIDEBAR * W


def fit(sc, screens=None, force=False):
    """Make the frame as big as it can be beside the sidebar. Only when its shape has changed, so a zoom made by hand stays."""
    k = sc.render.resolution_x / max(1, sc.render.resolution_y)
    if _aspect.get(sc.name) == k and not force: return
    _aspect[sc.name] = k
    for a, (W, H), side in views(screens):
        if W < 100 or H < 100: continue
        w = min((W - side) * .97, H * .94 * k); f = max(w, w / k) / max(W, H); r3 = a.spaces[0].region_3d; r3.view_camera_zoom = 50 * (2 * math.sqrt(f) - math.sqrt(2)); r3.view_camera_offset = (side / (4 * f * W), 0)      # Blender: the frame's long side is f x the view's long side, and an offset of 1 moves it by 2 f widths


def layout(sc):
    """What is stored in the file: Blender's usual layout, looking through the phone. Three things cannot be stored from here; the add-on does them in the first real window (first_look).
    The big single view: a Blender without a window is 0 pixels wide, and "maximised" then stays 0 pixels wide for ever, an empty grey window. The tab of the sidebar: Blender only knows the tabs once it
    has drawn them. And "Rendered": Blender opens every file in "Solid" instead, so the file says "Material Preview" with the lamps and the world of the room, which is the same picture."""
    for scr in bpy.data.screens:
        for a in scr.areas:
            if a.type != "VIEW_3D": continue
            s = a.spaces[0]; s.region_3d.view_perspective = "CAMERA"; h = s.shading; h.type = "MATERIAL"; h.use_scene_lights = h.use_scene_world = h.use_scene_lights_render = h.use_scene_world_render = True; s.lens = 30; s.clip_start = .02; s.lock_camera = True      # turning the view with the mouse moves the phone, not the eye of Blender beside it
            s.show_region_ui = True; s.show_region_toolbar = False; o = s.overlay; o.show_overlays = False; o.show_floor = o.show_axis_x = o.show_axis_y = o.show_relationship_lines = o.show_cursor = o.show_object_origins = False; o.show_extras = True; s.show_gizmo = False
    sc["rt_first_look"] = True; fit(sc, bpy.data.screens, True)


def above(area, poly, cut=2.1):
    """Show the room as a plan, seen from above, and return the function that goes back. poly: the corners of the floor (x, y) in metres. Whatever is higher than `cut` (ceiling, fan, lamps up there)
    lies before the near limit of the view, so nothing in the file has to be hidden."""
    s = area.spaces[0]; r3 = s.region_3d; keep = {(o, k): getattr(o, k).copy() if hasattr(getattr(o, k), "copy") else getattr(o, k) for o, K in ((r3, ("view_perspective", "view_location", "view_rotation", "view_distance")), (s, ("lens", "clip_start"))) for k in K}
    r = {r.type: r for r in area.regions}; W, H = max(r["WINDOW"].width, 1), max(r["WINDOW"].height, 1); side = r["UI"].width if s.show_region_ui and r["UI"].width > 40 else 0
    X, Y = zip(*poly); w, h = max(X) - min(X) + 1.5, max(Y) - min(Y) + 1.5; m = max(w / max(W - side, 1), h / H)      # metres per pixel on the floor; the tops of the walls are nearer and need more room
    lens = 50.; far = m * max(W, H) * lens / 72; s.lens = lens; r3.view_perspective = "PERSP"; r3.view_rotation = Quaternion((1, 0, 0, 0)); r3.view_distance = far      # Blender: the long side of a view is 72 mm wide
    r3.view_location = ((max(X) + min(X)) / 2 + m * side / 2, (max(Y) + min(Y)) / 2, 0); s.clip_start = max(.02, far - cut)

    def back():
        for (o, k), v in keep.items(): setattr(o, k, v)
    return back


def tools(on=None, win=None):
    """Blender's own two bars of buttons above the view: shown? With on = True or False: show or hide them."""
    L = [a.spaces[0] for w in ([win] if win else bpy.context.window_manager.windows) for a in w.screen.areas if a.type == "VIEW_3D"]
    if on is not None:
        for s in L: s.show_region_header = s.show_region_tool_header = on
    return any(s.show_region_header for s in L)


def maximise(w):
    """One big 3D view without Blender's own buttons. "Back to Previous" at the top of the window brings the other panels back."""
    a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height, default=None)
    if a and len(w.screen.areas) > 1:
        with bpy.context.temp_override(window=w, screen=w.screen, area=a): bpy.ops.screen.screen_full_area(use_hide_panels=False)
    tools(False, w)


def first_look(tries=40):
    """When a room opens in a window: one big view (only the first time, afterwards the file keeps what people like), the sidebar on "Room", the frame as big as it can be."""
    if bpy.app.background: return

    def go(left=[tries]):
        left[0] -= 1; ok = False; sc = bpy.context.scene; W = list(bpy.context.window_manager.windows)
        if not W or W[0].width < 200: return .1 if left[0] > 0 else None                      # no window yet
        if W[0].screen.show_fullscreen and max(a.height for a in W[0].screen.areas) < 50:      # a file from before this was known: its big view is 0 pixels high
            with bpy.context.temp_override(window=W[0], screen=W[0].screen, area=W[0].screen.areas[0]): bpy.ops.screen.back_to_previous()
            sc["rt_first_look"] = True; return .1
        if sc.get("rt_first_look"): sc["rt_first_look"] = False; maximise(W[0]); return .1
        for a, _, side in views():
            r = next(r for r in a.regions if r.type == "UI")
            try: r.active_panel_category = "Room"; ok = r.active_panel_category == "Room"; a.tag_redraw()
            except (TypeError, AttributeError): pass      # not drawn yet
        if ok: fit(sc, force=True)
        return None if ok or left[0] <= 0 else .1
    bpy.app.timers.register(go, first_interval=.1)
