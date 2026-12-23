"""Two helpers beside Blender (roomtwin/direct/helper.py): "quick" gives the points of what the camera shows, "slow" searches for shots. A clock asks and collects a few times a second and
takes well under a millisecond when nothing has changed, so moving the camera stays as smooth as without it."""
import json, os, queue, subprocess, threading, time, traceback
import bpy
from . import core
from .core import S, stage, state

FAST, REST = .04, .35      # seconds between two looks of the clock while things move; how long everything has to rest before the exact number is asked for
now = {"score": None, "of": None, "exact": False, "error": None}      # the last points and what they belong to
notes, better = {}, {}      # one sentence per part of the panel; the last answer to "Improve this frame": {"of": shot, "at": key, "answer" | "error"}
programs = []
job = None                 # the long job that runs: {"what", "say", "part", "stop": function}
_quick = _slow = None; _k = _base = _shown = _room = None; _moved = 0.; _asked = _size = None; _late = []


class Helper:
    """One process. ask() returns at once, poll() hands the answers to whoever asked."""

    def __init__(self, python, nice=False):
        env = {**os.environ, "PYTHONPATH": str(core.CODE), "PYTHONDONTWRITEBYTECODE": "1"}; env.pop("PYTHONHOME", None); self.n, self.wait, self.got, self.room = 0, {}, queue.Queue(), None
        self.p = subprocess.Popen([python, "-m", "roomtwin.direct.helper"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=str(core.CODE), env=env, preexec_fn=(lambda: os.nice(5)) if nice and hasattr(os, "nice") else None); threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout: self.got.put(json.loads(line))
        self.got.put(None)

    def ask(self, then, sc, **q):
        self.n += 1; self.wait[self.n] = then; k = state.room_key(sc), sc.get("rt_presets"); q = {"n": self.n, **q}
        if k != self.room: q["room"] = full_room(sc); self.room = k
        try: self.p.stdin.write(json.dumps(q) + "\n"); self.p.stdin.flush()
        except OSError: self.got.put(None)

    def poll(self):
        while not self.got.empty():
            r = self.got.get()
            if r is None: L, self.wait = list(self.wait.values()), {}; [f({"error": "the helper program stopped"}) for f in L]; return
            (self.wait.get if "part" in r else self.wait.pop)(r["n"], lambda r: None)(r)

    def alive(self): return self.p.poll() is None
    def stop(self): self.wait = {}; self.p.kill()


class Program:
    """A program that runs beside Blender and says how far it is, line by line."""

    def __init__(self, cmd, line, env=None):
        self.line, self.got, self.tail = line, queue.Queue(), []; self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace", env=env, start_new_session=True); threading.Thread(target=self._read, daemon=True).start(); programs.append(self)

    def _read(self):
        for t in self.p.stdout: self.got.put(t.rstrip())
        self.p.wait(); self.got.put(None)

    def poll(self):
        while not self.got.empty():
            t = self.got.get()
            if t is None:
                programs.remove(self)
                if job: progress({"answer": None} if self.p.returncode == 0 else {"error": next((x for x in reversed(self.tail) if "rror" in x or "only" in x), "Blender stopped early")[:160]})
                return
            self.tail = self.tail[-30:] + [t]
            if job: self.line(t); redraw()

    def stop(self):
        import signal
        if self in programs: programs.remove(self)
        try: os.killpg(self.p.pid, signal.SIGTERM)      # with everything it has started: the queue, and Blender behind it
        except (OSError, AttributeError): self.p.kill()


def quick():
    global _quick
    if not _quick or not _quick.alive():
        py = core.project_python() or core.blender_python()
        if not py: return None
        _quick = Helper(py)
    return _quick


def slow():
    """The searching helper, or None when the project's Python is missing."""
    global _slow
    if not _slow or not _slow.alive(): py = core.project_python(); _slow = Helper(py, nice=True) if py else None
    return _slow


def scene():
    w = bpy.context.window_manager.windows; return w[0].scene if len(w) else bpy.context.scene


def redraw(picture=False):
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D": [r.tag_redraw() for r in a.regions if r.type == "UI" or picture and r.type == "WINDOW"]


def full_room(sc):
    """The room at rest with the light set-ups people made: what a search starts from."""
    P = json.loads(sc.get("rt_presets", "{}")); return {**state.room(sc), "shots": [], "light_presets": {n: p for n, p in P.items() if p.get("by") not in ("direct", "light", "me")}}


def changed(): return _k is not None and _base is not None and _k != _base
def changed_place(): return changed() and _k[0] != _base[0]
def changed_light(): return changed() and _k[1] != _base[1]
def note(where, text): notes[where] = text; redraw()


# ------------------------------------------------------------------------------------------------ long jobs, one at a time

def start(what, say, then, stop=None):
    global job
    job = {"what": what, "say": say, "part": 0., "since": time.time(), "stop": stop or (lambda: _slow and _slow.stop()), "then": then}; redraw()


def progress(r):
    """What a long job says on the way, or its answer."""
    global job
    if not job: return
    if "part" in r: job.update(part=r["part"], say=r["say"])
    else: j, job = job, None; j["then"](r)
    redraw()


def cancel():
    global job
    if job: j, job = job, None; j["stop"](); redraw()


def later(f):
    """Something that must not run inside a button or a frame change: the clock does it next."""
    _late.append(f)


# ------------------------------------------------------------------------------------------------ the clock

def tick():
    try: return _tick()
    except ReferenceError: return .2                      # a file is being loaded
    except Exception: traceback.print_exc(); return 2.


def _tick():
    global _k, _base, _shown, _moved, _asked, _size
    for h in (_quick, _slow):
        if h: h.poll()
    for p in list(programs): p.poll()
    sc = scene()
    if "rt_json" not in sc or bpy.app.is_job_running("RENDER"): return .5
    if _late: _late.pop(0)()
    size = tuple((a.width, a.height, r.width) for a in w.screen.areas if a.type == "VIEW_3D" for r in a.regions if r.type == "UI") if (w := next(iter(bpy.context.window_manager.windows), None)) else None
    if size != _size:      # the window or the sidebar has another size: the phone's picture is made to fit again, once it stays so
        if _size: core.window.fit(sc, force=True)
        _size = size
    k = state.key(sc); t = time.time()
    if sc.get("rt_shows") != _shown: _shown = sc.get("rt_shows"); _base = k; now["of"] = None
    if k != _k: _k = k; _moved = t; redraw()
    rest = t - _moved > REST
    if rest and changed() and _asked != ("rest", k) and now["of"] == k: _asked = ("rest", k); settle(sc)
    if now["of"] == k and (now["exact"] or not rest) or _quick and _quick.wait: return FAST if not rest else .1
    v = state.view(sc); h = quick() if v and (v.get("subject") or v.get("hero")) else None
    if not h: now.update(score=None, of=k, exact=True, error=None if v is None or not core.blender_python() else "nobody"); redraw(); return .2
    then = lambda r, k=k, exact=rest: arrived(r, k, exact); h.ask(then, sc, do="rate", view=v, light=state.light(sc), fast=not rest); return FAST


def arrived(r, k, exact):
    now.update(score=r.get("answer", now["score"]), of=k, exact=exact, error=r.get("error")); redraw(True)


def settle(sc):
    """The camera or the person came to rest: eyes to the phone, hands on the table, and mirrors work where one looks into them."""
    global _k, _base
    was = changed(); p = S.person(); shot = json.loads(sc.camera.get("rt_shot", "{}"))
    if p and not p.hide_render: stage.settle(sc, away=shot.get("look") == "away") if shot.get("look") else stage.settle(sc)
    stage.mirrors(sc, sc.camera); _k = k = state.key(sc); now["of"] = k
    if not was: _base = k


@bpy.app.handlers.persistent
def _loaded(_=None):
    global _k, _base, _shown, _room
    _k = _base = _shown = None; now.update(score=None, of=None, exact=False, error=None); notes.clear(); better.clear(); cancel()


def register():
    if bpy.app.background: return
    bpy.app.timers.register(tick, first_interval=.3, persistent=True); bpy.app.handlers.load_post.append(_loaded)


def unregister():
    global _quick, _slow
    if bpy.app.timers.is_registered(tick): bpy.app.timers.unregister(tick)
    if _loaded in bpy.app.handlers.load_post: bpy.app.handlers.load_post.remove(_loaded)
    for h in [_quick, _slow, *programs]:
        if h: h.stop()
    _quick = _slow = None
