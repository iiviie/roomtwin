#!/usr/bin/env python3
"""Open the rooms in the browser, with live scores:

    .venv/bin/python viewer/serve.py              # only this computer can open it: http://localhost:8770
    .venv/bin/python viewer/serve.py --phone      # also phones in the same Wi-Fi; prints the address to type

The page itself is plain files. The server adds what only Python can do: score a frame (compose), its light (light), and improve a frame (direct).
The pictures show somebody's home: --phone lets everybody in the same network see them while it runs. Stop it with Ctrl-C.
"""
import argparse, gzip, http.server, json, math, mimetypes, pathlib, socket, sys, threading, time, urllib.parse
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent), str(HERE)]
import states
from roomtwin import spec

ROOMS, LOCK, ZIPPED = {}, threading.Lock(), {}      # one score at a time: the scorers keep prepared rooms in memory
VIEW = ("pos", "look_at", "yaw_deg", "pitch_deg", "lens", "aspect", "subject", "preset", "moves", "hero", "shot", "look")
PUBLIC = {"index.html", "app.js", "gl.js", "style.css", "vendor/three.module.js", "icon.svg"}


def room(name):
    f = HERE / "scenes" / name / "room.json"
    if "/" in name or name.startswith(".") or not f.is_file(): raise ValueError(f"no room {name!r}; made ready with viewer/prepare.py: {', '.join(rooms()) or 'none'}")
    t = f.stat().st_mtime
    if ROOMS.get(name, (0,))[0] != t: ROOMS[name] = (t, json.loads(f.read_text()), {})
    return ROOMS[name][1:]


def rooms(): return sorted(p.parent.name for p in (HERE / "scenes").glob("[!.]*/scene.json"))


def dressed(J, kept, moves):
    """The room with things moved or carried away for a shot. Kept, because the scorers need one to three seconds to get to know a room."""
    k = states.key(json.loads(json.dumps(moves, sort_keys=True), parse_int=float))      # the page writes 1 where Python writes 1.0
    if k not in kept:
        if len(kept) > 24: kept.clear()
        kept[k] = {**J, "objects": [{**o, **{q: v for q, v in moves.get(o["id"], {}).items() if q != "absent"}} for o in J["objects"] if not moves.get(o["id"], {}).get("absent")]}
    return kept[k]


def view_of(J, kept, v):
    """The chair under the person moves with every step of theirs, so it must not make a new room each time: the scorer brings a chair it knows along by itself. One that
    it does not know (a scanned one) and what lies on a chair are left out: they are under the person."""
    v = {k: v[k] for k in VIEW if v.get(k) is not None}; m = dict(v.get("moves") or {}); p = v.get("subject") or {}; by = {o["id"]: o for o in J["objects"]}; v["moves"] = {}
    if p.get("pose", "standing") != "standing":
        for c in [i for i, q in m.items() if i in by and states.is_seat(by[i]) and q.get("pos") and math.dist(q["pos"][::2], p["pos"][::2]) < .35]:
            q = m.pop(c); m.update({i: {"absent": True} for i, o in by.items() if spec.support(o) == c})
            if getattr(spec, "is_seat", lambda o: o["kind"] in states.SEATS)(by[c]): v["moves"][c] = q
            else: m[c] = {"absent": True}
    return dressed(J, kept, m) if m else J, v


FAST, FINE = 90, 180                             # rows of the little picture the frame is judged on; 180 is what the planner uses


def score(J, kept, v, height=FINE):
    """Frame and light of one view. FAST takes a third of the time and is mostly within one point, at worst seven: good while something moves, not as the last word."""
    from roomtwin import light
    from roomtwin.compose import score_view
    K, v = view_of(J, kept, v); t = time.perf_counter(); f = score_view(K, v, height=height); r = {"frame": {k: f[k] for k in ("total", "terms", "why", "fix", "rejected", "shot")}, "light": None}
    if height == FAST and f["rejected"]: r["later"] = True      # the head is out of the frame: its light takes ten times as long to judge and can wait until things rest
    elif v.get("subject") or v.get("hero"): q = light.score_light(K, v); r["light"] = {"total": q["total"], "why": q["why"], "fix": q["fix"], "lux": q["lux"]}
    return {**r, "ms": round((time.perf_counter() - t) * 1000)}


def improve(J, kept, v):
    """The same idea of a picture, but better: the director's search when it is installed, else a plain local one that only nudges the phone."""
    K, v = view_of(J, kept, v)
    try: from roomtwin.direct import improve as f
    except ImportError: f = nudge
    q = f(K, v); pts = lambda x: score(J, kept, x)["frame"]["total"]; new = {**v, **(q.get("view") or q)}; return {"view": new, "before": pts(v), "after": pts(new), "what": q.get("what", []), "by": "director" if f is not nudge else "nudge"}      # both numbers as the page shows them


def nudge(J, view, rounds=5, tries=14):
    """Stub until roomtwin.direct exists: shake the phone (at most 60 cm and 20 degrees), keep what scores better."""
    import numpy as np
    from roomtwin.compose import framing, score_view
    import math
    r = np.random.default_rng(0); y, p = framing.look(view["pos"], view["look_at"]) if "look_at" in view else (math.radians(view["yaw_deg"]), math.radians(view["pitch_deg"])); home = np.array([*view["pos"], y, p]); s0 = np.array([.3, .2, .3, .17, .1])
    as_view = lambda x: {**{k: q for k, q in view.items() if k != "look_at"}, "pos": [round(float(q), 3) for q in x[:3]], "yaw_deg": math.degrees(x[3]), "pitch_deg": math.degrees(x[4])}; pts = lambda x: score_view(J, as_view(x), height=60)["total"]; best, top = home, pts(home); start = top
    for i in range(rounds):
        X = best + r.normal(size=(tries, 5)) * s0 * .6 ** i; X[:, :3] = np.clip(X[:, :3], home[:3] - .6, home[:3] + .6)
        for x in X:
            t = pts(x)
            if t > top: best, top = x, t
    return {"view": as_view(best), "before": round(start, 1), "after": round(top, 1), "what": []}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send(self, code, body, kind="application/json", cache="no-cache", squeeze=True):
        body = body if isinstance(body, bytes) else json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Cache-Control", cache); self.send_header("X-Content-Type-Options", "nosniff")
        if squeeze and len(body) > 2000 and "gzip" in self.headers.get("Accept-Encoding", ""):
            k = hash(body); body = ZIPPED.get(k) or ZIPPED.setdefault(k, gzip.compress(body, 5)); self.send_header("Content-Encoding", "gzip")
            if len(ZIPPED) > 40: ZIPPED.clear()
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def ours(self):
        """A web page elsewhere must not be able to read this server through a name that points to it."""
        h = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]"); o = self.headers.get("Origin"); return (h in ("localhost", "127.0.0.1", "::1") or self.server.lan and (h == self.server.lan or h.endswith(".local"))) and (not o or urllib.parse.urlparse(o).netloc == self.headers.get("Host"))

    def do_GET(self):
        if not self.ours(): return self.send(403, {"error": "wrong address"})
        p = urllib.parse.unquote(urllib.parse.urlparse(self.path).path).lstrip("/") or "index.html"
        if p == "api/rooms": return self.send(200, {"rooms": rooms()})
        f = (HERE / p).resolve(); inside = f.is_relative_to(HERE / "scenes") and not any(q.startswith(".") for q in pathlib.PurePath(p).parts)
        if not (p in PUBLIC or inside) or not f.is_file(): return self.send(404, {"error": f"no {p}"})
        kind = "application/octet-stream" if f.suffix in (".bin", ".gz") else mimetypes.guess_type(f.name)[0] or "application/octet-stream"; tag = f'"{f.stat().st_mtime_ns:x}-{f.stat().st_size:x}"'
        if self.headers.get("If-None-Match") == tag: self.send_response(304); self.send_header("ETag", tag); self.send_header("Content-Length", "0"); return self.end_headers()
        self._tag = tag; self.send(200, f.read_bytes(), "text/javascript" if f.suffix == ".js" else kind, "no-cache", f.suffix in (".js", ".css", ".html", ".json", ".svg"))
    do_HEAD = do_GET

    def end_headers(self):
        if getattr(self, "_tag", None): self.send_header("ETag", self._tag); self._tag = None
        super().end_headers()

    def do_POST(self):
        if not self.ours(): return self.send(403, {"error": "wrong address"})
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(min(n, 200_000))
        try:
            q = json.loads(body); do = {"/api/score": score, "/api/improve": improve}[self.path]; J, kept = room(q["room"])
            with LOCK: r = do(J, kept, q["view"], **({"height": FAST} if q.get("fast") and do is score else {}))
            self.send(200, r)
        except (KeyError, ValueError, TypeError) as e: self.send(400, {"error": str(e)})
        except Exception as e: import traceback; traceback.print_exc(); self.send(500, {"error": f"{type(e).__name__}: {e}"})


def warm(names):
    """The first score of a room, and of a room rearranged for a shot, takes one to three seconds; do that before anybody asks."""
    for n in names:
        try:
            J, kept = room(n); seen = set()
            for s in J.get("shots", []):
                q = states.moves(J, s); k = (states.key(view_of(J, kept, {**s, "moves": q})[0]["objects"]), s.get("preset"))
                if k in seen or not (s.get("subject") or s.get("hero")): continue
                seen.add(k)
                with LOCK: score(J, kept, {**s, "moves": q})
        except Exception as e: print(f"{n}: no live score ({type(e).__name__}: {e})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--port", type=int, default=8770); ap.add_argument("--phone", action="store_true", help="let phones in the same Wi-Fi open it"); a = ap.parse_args(); lan = None
    if a.phone:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("192.0.2.1", 9)); lan = s.getsockname()[0]; s.close()      # asks the system which address it would use; sends nothing
    class Server(http.server.ThreadingHTTPServer): daemon_threads = True; allow_reuse_address = True
    srv = Server(("0.0.0.0" if a.phone else "127.0.0.1", a.port), Handler); srv.lan = lan; print(f"on this computer: http://localhost:{a.port}" + (f"\non the phone (same Wi-Fi): http://{lan}:{a.port}\neverybody in this network can see the room while this runs" if lan else "") + f"\nrooms: {', '.join(rooms()) or 'none yet, run viewer/prepare.py'}", flush=True)
    threading.Thread(target=warm, args=(rooms(),), daemon=True).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
