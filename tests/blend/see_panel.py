"""Look at the "Room" panel the way the owner sees it: opens a second Blender WITH a window, clicks through the panel, saves pictures of the window and closes it again. Not a test for pytest: a tool for eyes.

    .venv/bin/python tests/blend/see_panel.py room.blend out_folder [scene ...] [--size max]        scenes: SCENES below; default: first

It has its own settings folder (out_folder/user) and never touches the Blender that is installed or open. The window does not take the keyboard. Every run ends by itself after at most 100 s."""
import argparse, math, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"); LONGEST = 100


def outside():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("blend"); ap.add_argument("out"); ap.add_argument("scenes", nargs="*", default=["first"]); ap.add_argument("--size", default="max", help="max, or for example 1400x850"); ap.add_argument("--no-lock", action="store_true"); a = ap.parse_args(); out = os.path.abspath(a.out); os.makedirs(out + "/user", exist_ok=True); env = {**os.environ, "BLENDER_USER_RESOURCES": out + "/user", "OUT": out + "/dist"}
    r = subprocess.run(["bash", REPO + "/addon/build_extension.sh", "--install"], env=env, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout[-1500:] + r.stderr[-1500:])
    size = ["--window-maximized"] if a.size == "max" else ["--window-geometry", "100", "100", *a.size.split("x")]; cmd = [BLENDER, "--no-window-focus", *size, "--enable-event-simulate", os.path.abspath(a.blend), "--python", os.path.abspath(__file__), "--", out, *a.scenes]; lock = [] if a.no_lock else [sys.executable, REPO + "/roomtwin/gpulock.py", "--"]
    p = subprocess.Popen(lock + cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for t in p.stdout:
        if t.startswith(("SEE", "Traceback", "  File", "[gpulock]")) or "rror" in t: print(t.rstrip(), flush=True)
    sys.exit(p.wait())


# ------------------------------------------------------------------------------------------------ inside Blender

def inside():
    import bpy
    out, *scenes = sys.argv[sys.argv.index("--") + 1:]; born = time.time(); home = bpy.types.ROOM_PT_shots.__module__.rsplit(".", 1)[0]; M = lambda n: sys.modules[f"{home}.{n}"]; n = [0, 0]; dog = threading.Timer(LONGEST + 5, os._exit, (4,)); dog.daemon = True; dog.start()      # the window closes, whatever goes wrong
    os.environ["ROOMTWIN_GPU_LOCK"] = out + "/lock"      # this window holds the real place in the queue already: a picture taken from here must not wait for it
    win = lambda: bpy.context.window_manager.windows[0]; area = lambda: next(a for a in win().screen.areas if a.type == "VIEW_3D"); region = lambda t="WINDOW": next(r for r in area().regions if r.type == t)

    def ctx(): return bpy.context.temp_override(window=win(), screen=win().screen, area=area(), region=region())
    def shot(name):
        n[0] += 1; f = f"{out}/{n[0]:02d}_{name}.png"
        with ctx(): bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1); bpy.ops.screen.screenshot(filepath=f)
        print(f"SEE {f}  ({time.time() - born:.0f} s)", flush=True)
    def op(name, **k):
        with ctx(): r = getattr(bpy.ops.room, name)(**k); print("SEE", name, k, r, flush=True)
    real, open_ = M("ui").CLASSES[2:], []

    def clean():
        for c in open_: bpy.utils.unregister_class(c)
        open_.clear()

    def only(*names):
        """Show just these parts of the panel, open: a sidebar cannot be scrolled from here. Blender remembers by name what is folded, so these are copies with another name."""
        for c in real:
            if hasattr(bpy.types, c.__name__): bpy.utils.unregister_class(c)
        clean(); n[1] += 1
        for c in real:
            if c.bl_idname[8:] in names:
                q = type(f"{c.__name__}_{n[1]}", c.__bases__, {k: v for k, v in c.__dict__.items() if k not in ("bl_rna", "bl_options", "__dict__", "__weakref__")} | {"bl_idname": f"{c.bl_idname}_{n[1]}"}); bpy.utils.register_class(q); open_.append(q)
        area().tag_redraw()
        with ctx(): bpy.ops.ed.undo_push(message="look")      # an operator makes Blender lay the sidebar out anew

    def everything():
        clean()
        for c in real:
            if not hasattr(bpy.types, c.__name__): bpy.utils.register_class(c)
        area().tag_redraw()

    def click(x, y, kind="LEFTMOUSE"):
        """At a place of the window in pixels from the lower left corner."""
        w = win(); w.event_simulate(type="MOUSEMOVE", value="NOTHING", x=int(x), y=int(y)); w.event_simulate(type=kind, value="PRESS", x=int(x), y=int(y)); w.event_simulate(type=kind, value="RELEASE", x=int(x), y=int(y))
    def state(): s = M("live").now["score"]; return (round(s["score"], 1), s["scores"], M("live").now["exact"]) if s else M("live").now["error"]
    def wait_job():
        while M("live").job and time.time() - born < LONGEST - 8: yield .3
    cam = lambda: bpy.context.scene.camera

    def first():
        yield 3.; shot("opens"); print("SEE points", state(), "tab", region("UI").active_panel_category, "window", win().width, win().height, "ui scale", bpy.context.preferences.system.ui_scale, "sidebar", region("UI").width, flush=True)
        op("step", d=1); yield 1.5; shot("next"); bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1); yield 1.5; shot("arrow_key")
        bpy.context.scene.rt_shape = "9:16"; yield 1.8; shot("upright"); print("SEE shot", cam().name, flush=True)

    def moving():
        """The camera travels for four seconds: does the number follow, how long does the clock take, how smooth is it?"""
        yield 2.5; o = cam(); home = o.location.copy(); L = M("live"); real, took = L._tick, []
        def timed(): t = time.perf_counter(); r = real(); took.append(1000 * (time.perf_counter() - t)); return r
        L._tick = timed; asked = L.Helper.ask; lag = []
        def ask(self, then, sc, **q): t = time.perf_counter(); asked(self, lambda r: (lag.append(1000 * (time.perf_counter() - t)), then(r)), sc, **q)
        L.Helper.ask = ask; t0 = time.time(); seen = []; frames = [0]; h = bpy.types.SpaceView3D.draw_handler_add(lambda: frames.__setitem__(0, frames[0] + 1), (), "WINDOW", "POST_PIXEL")
        while time.time() - t0 < 4: a = (time.time() - t0) * 1.6; o.location = home + M("core").S.Vector((.35 * math.sin(a), 0, .25 * math.sin(a / 2))); seen.append(state()[0] if state() else None); yield .01
        bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW"); q = sorted(took); g = sorted(lag); print(f"SEE while moving: {frames[0] / 4:.0f} pictures a second; clock {q[len(q) // 2]:.1f} ms middle, {q[-1]:.1f} ms worst; answer after {g[len(g) // 2]:.0f} ms middle, {g[-1]:.0f} worst; {len(g)} answers, points {min(v for v in seen if v)} to {max(v for v in seen if v)}", flush=True); shot("moving")
        L._tick = real; L.Helper.ask = asked; o.location.x += .3; o.rotation_euler.z += .15; yield 1.6; shot("changed"); print("SEE rest", state(), flush=True); op("improve"); yield .8; shot("improving"); yield from wait_job(); yield 1.; shot("improved"); op("better"); yield 3.5; shot("better"); op("keep"); yield 1.5; shot("kept"); op("delete"); yield 1.; shot("deleted")

    def parts():
        yield 2.5
        for p in ("steps", "camera", "me", "light", "show", "picture"):
            only(p); v = area().spaces[0]; v.show_region_ui = False; yield .4; v.show_region_ui = True; yield .9; shot(p)      # closed and opened: only then Blender lays it out anew
        only("light"); op("advise"); yield from wait_job(); yield .6; shot("advice"); op("setup", i=0); yield 1.5; shot("advice_1"); op("setup", i=-2); yield 1.5; shot("today"); op("setup", i=-1); yield 1.
        s = bpy.context.scene; s.rt_thirds = s.rt_idea = True; only("show"); yield 1.; shot("lines"); s.rt_thirds = s.rt_idea = False; everything(); yield 1.; shot("all")

    def find():
        yield 2.
        with ctx(): bpy.ops.room.find("INVOKE_DEFAULT")
        yield .8; shot("dialog"); win().event_simulate(type="RET", value="PRESS", x=0, y=0); win().event_simulate(type="RET", value="RELEASE", x=0, y=0); yield 6.; shot("searching"); yield from wait_job(); yield 4.; shot("found"); print("SEE shots", len(M("core").shots()), M("live").notes, flush=True)

    def place():
        yield 2.; only("me"); yield .5
        with ctx(): bpy.ops.room.here("INVOKE_DEFAULT")
        yield .6; shot("where"); r = region(); w = win(); x, y = int(r.x + r.width * .40), int(r.y + r.height * .42)
        for k, v in (("MOUSEMOVE", "NOTHING"), ("LEFTMOUSE", "PRESS"), ("LEFTMOUSE", "RELEASE")): w.event_simulate(type=k, value=v, x=x, y=y); yield .15
        yield 1.; print("SEE person at", tuple(round(v, 2) for v in M("core").S.person().location), M("live").notes, flush=True); shot("placed"); s = bpy.context.scene; M("core").S.person().rt_pose_ui = "standing"; yield 1.2; op("aim", where="L"); yield 1.; shot("standing"); op("back"); yield 1.; shot("back")

    def photos():
        yield 2.; only("shots", "frame", "show"); op("photo"); yield 1.5; shot("photo"); cam().data.show_background_images = True; yield 1.; shot("photo_over"); op("step", d=1); yield 1.; shot("away")

    def picture():
        yield 2.; only("picture"); M("ops").open_file = lambda f: print("SEE would open", f, flush=True); op("picture", everything=False); yield 3.; shot("taking"); yield from wait_job(); yield 1.; shot("taken"); print("SEE", M("live").notes, flush=True)

    SC = dict(first=first, moving=moving, parts=parts, find=find, place=place, photos=photos, picture=picture)

    def play():
        for s in scenes: print("SEE scene", s, flush=True); yield from SC[s]()
    g = play()

    def clock():
        try:
            if time.time() - born > LONGEST: raise StopIteration
            return next(g)
        except StopIteration: pass
        except Exception: import traceback; traceback.print_exc()
        print("SEE done", flush=True)
        try: M("live").unregister()
        finally: os._exit(0)
    bpy.app.timers.register(clock, first_interval=1.)


if __name__ == "__main__": inside() if "bpy" in sys.modules else outside()
