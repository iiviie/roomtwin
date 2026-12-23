"""Measurements behind docs/compose.md, too slow or too statistical for pytest. Results go to work/compose/validate.json.

    python tests/compose/validate.py faults | stability | brute 0 1 2 | speed       (brute: random room numbers, or "demo"; takes minutes, use gpulock)
"""
import copy, json, math, pathlib, subprocess, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(pathlib.Path(__file__).parent)]
from random_rooms import make_room
from roomtwin import spec
from roomtwin.compose import fast, find_shots, framing, score_view, search, spots, terms, view

OUT = ROOT / "work/compose/validate.json"
demo = lambda: spec.load(ROOT / "rooms/demo/room.json")
room = lambda n: demo() if n == "demo" else make_room(int(n), 0 if int(n) % 2 else 13)


def keep(name, value):
    if __name__ != "__main__": return
    D = json.load(open(OUT)) if OUT.exists() else {}
    D.setdefault(name, {}).update(value) if isinstance(value, dict) else D.update({name: value}); json.dump(D, open(OUT, "w"), indent=1)


def eyes_of(J, s):
    S = view.scene_for(J, s["preset"], view.chair_at(J, s["subject"])); V = view.to_numbers(S, s); e = S.A.marks[int(V[view.POSE]), 1]; return np.array([V[view.PX] + math.sin(V[view.PYAW]) * e[2], e[1], V[view.PZ] + math.cos(V[view.PYAW]) * e[2]]), V


def faults():
    """Plant a fault in good shots of the demo room: the score must fall by 10 or more and one of the first two fixes must name it."""
    J = demo(); shots = find_shots(J, 6, ("MCU", "MS")) + find_shots(J, 4, ("MCU", "MS"), "9:16"); rows = []

    def add(kind, size, at, yaw, color="#3a3a3a", **k):
        K = copy.deepcopy(J); K["objects"].append({"id": "fault", "name": k.pop("name", kind), "kind": kind, "pos": [float(v) for v in at], "yaw_deg": yaw, "size": size, "mat": {"kind": "paint", "color": color}, **k}); return K
    for s in shots:
        e, V = eyes_of(J, s); C = np.array(s["pos"]); d = (e - C) * [1, 0, 1]; d /= np.linalg.norm(d); yaw = math.degrees(math.atan2(-d[0], -d[2])); lens, crop = framing.lenses(J); tans = framing.half_tans(lens[s["lens"]], s["aspect"], crop)
        head = np.array([s["subject"]["pos"][0], 0, s["subject"]["pos"][2]]); u, v, _ = framing.project(*C, V[view.YAW], V[view.PITCH], *tans, *e)

        def low():
            c = C.copy(); c[1] = max(.35, C[1] - .42 * math.dist(C, e)); a, b, _, _ = framing.aim(*c, *e, u, v, *tans); return dict(s, pos=[float(q) for q in c], look_at=framing.look_at(c, a, b, math.dist(c, e)))
        right = np.array([-d[2], 0, d[0]]); wall = "#e3ddd0"; behind = head + .9 * d + (e - head) * [1, 0, 1]; near = C + .4 * (e - C) + (e[1] - C[1] - .3) * np.array([0, 1., 0]) * .4; K = add("box", [3., 2.6, .1], head + .33 * d, yaw, wall, name="wall right behind"); yield_ = [("back against the wall", K, s, ("between you and what is behind",)),
            ("pole behind the head", add("box", [.05, 2.3, .05], head + .9 * d + (e - head - (e - head) * [0, 1, 0]), yaw, "#111111", name="pole"), s, ("pole seems to grow",)),
            ("screen in front of the face", add("monitor", [.6, .4, .2], C + .55 * (e - C) - [0, .22, 0], yaw, name="screen"), s, ("blocks your face", "near the phone covers")), ("camera too low", J, low(), ("looks up at you",)),
            # what an independent review found missing: outlines in the colour of the wall, the back of the head, things near the lens, the dark
            ("pole in the colour of the wall", add("box", [.05, 2.3, .05], behind, yaw, J["room"]["wall_mat"].get("color", wall), name="pole"), s, ("pole seems to grow", "pole touches")),
            ("door edge behind the head", add("box", [.8, 2.05, .04], behind + .4 * right, yaw, "#e9e5dc", name="door slab"), s, ("door slab seems to grow", "door slab touches")),
            ("mirror right behind the head", add("frame", [.5, 1.2, .03], behind + [0, e[1] - 1.12, 0], yaw, "#8f9698", name="mirror", tags=["mirror"], mirror=True), s, ("mirror touches", "mirror draws", "mirror seems", "shows in the mirror")),
            ("back to the phone", J, dict(s, subject=dict(s["subject"], yaw_deg=s["subject"]["yaw_deg"] + 180)), ("back of your head",)),
            ("looking past the phone", J, dict(s, subject=dict(s["subject"], yaw_deg=s["subject"]["yaw_deg"] + 75)), ("look past the phone", "covers")),
            ("lamp before the belly", add("box", [.16, .6, .16], C + .5 * (e - C) + [0, -.17 - .6 - .1 * (s["shot"] == "MS"), 0], yaw, "#caa650", name="lamp"), s, ("lamp covers", "lamp is large")),
            ("plant close to the lens", add("plant", [.3, .5, .3], C + .4 * d + .16 * right - [0, .3, 0], yaw, name="plant", tags=["plant"]), s, ("plant is large", "plant covers", "near the phone covers", "plant blocks")),
            ("all lights off", {**J, "light_presets": {**J["light_presets"], s["preset"]: {"lights": {}}}}, s, ("too dark",))]
        base = score_view(J, s)["total"]
        for name, K, q, words in yield_:
            r = score_view(K, q); ok = any(w in f for f in r["fix"][:2] for w in words); rows.append((name, s["name"], base, r["total"], ok)); print(f"{base:5.1f} -> {r['total']:5.1f}  {'named' if ok else 'NOT NAMED'}  {name:28s} {s['name'][:45]:45s} {r['fix'][:2] if not ok or base - r['total'] < 10 else ''}")
    for n in dict.fromkeys(r[0] for r in rows): q = [r for r in rows if r[0] == n]; res = dict(n=len(q), smallest_drop=round(min(r[2] - r[3] for r in q), 1), median_drop=round(float(np.median([r[2] - r[3] for r in q])), 1), named=sum(r[4] for r in q)); print(n, res); keep("faults", {n: res})
    return rows


def stability(n=250, rooms=("demo", 0, 1, 2, 3)):
    """1 cm and 0.5 degrees of shake on good frames: how far does the score move?"""
    r = np.random.default_rng(0); D = []; which = []
    for name in rooms:
        J = room(name)
        for aspect in ("16:9", "9:16"):
            F = search.Search(J, aspect); F.warm(); a = search.candidates(F, ("MCU", "MS", "WS"), search.PLANS["quick"]); a = a[search.pick(a, n, .25)]; F.allowed = np.ones(4, bool); b, _ = search.evaluate(F.A, a.P, F.allowed, *F.big); g = b[:, 0] > 75; P, base, T0 = a.P[g], b[g, 0], b[g, fast.OUT_T:]
            for _ in range(4):
                Q = P.copy(); d = r.standard_normal((len(P), 3)); Q[:, [view.CX, view.CY, view.CZ]] += .01 * d / np.linalg.norm(d, axis=1, keepdims=True); Q[:, [view.YAW, view.PITCH]] += np.radians(.5) * r.choice([-1, 1], (len(P), 2)) / 2 ** .5
                o, _ = search.evaluate(F.A, Q, F.allowed, *F.big); D += list(o[:, 0] - base); w = np.abs(o[:, fast.OUT_T:] - T0) * terms.CRITICAL.any(0); which += [terms.NAMES[i] for i, q in zip(w.argmax(1), np.abs(o[:, 0] - base)) if q > 3]
    D = np.abs(D); res = dict(n=len(D), under_3=round(float((D < 3).mean()), 4), p50=round(float(np.median(D)), 2), p95=round(float(np.percentile(D, 95)), 2), p99=round(float(np.percentile(D, 99)), 2)); print(res, {k: which.count(k) for k in set(which)}); keep("stability", res); return res


def brute(names):
    """Dense grid (every 25 cm, 10 degrees, 4 sizes, 5 camera heights, 7 places across, all lenses; at most 1.2 million of them per kind, drawn at random),
    without polish and with ten times the normal polish, against find_shots."""
    for name in names:
        J = room(name); shots = ("MCU", "MS", "WS"); F = search.Search(J); F.warm(); rng = np.random.default_rng(1); t = time.perf_counter(); keep_ = []; seen = {}
        F.places = spots.Spots(F.S, step=.25); F.A, F.G, F.stands = F.S.A, F.places.G, F.places.stands; az = search.AZ
        for col, s in enumerate(terms.SHOTS[:4]):
            if s not in shots: continue
            Q = dense(F, col, rng); seen[s] = len(Q)
            for i in range(0, len(Q), 50000): a = F.score(Q[i:i + 50000]); a = a[a.score > 0]; keep_.append(a[search.pick(a, 1500, .1, 12000)]) if len(a) else None
        a = search.Pool.cat(keep_); sec = time.perf_counter() - t; big = ((400, 200, 100), search.PLANS["slow"]); plan = search.PLANS["slow"]; F.L = F.L._replace(turn=1.1, busy=1)
        g, gs = search.choose(F, a, 6, shots, plan); bag = [a]
        for col in (1, 2, 3):
            F.allowed = np.array([k == col for k in range(4)]); F.L = F.L._replace(turn=search.MAX_TURN[terms.SHOTS[col]], busy=int(col > 1)); c = a[a.col == col]
            for seeds, tau, rounds, lam in ((400, .3, 6, 32), (200, .4, 6, 32), (64, .5, 10, 48)): b_ = [c]; F.polish(c, seeds, tau, rounds, lam, rng, b_); c = search.Pool.cat(b_)
            bag.append(c)
        ref, rs = search.choose(F, search.Pool.cat(bag), 6, shots, plan); row = dict(views=int(sum(seen.values())), seconds=round(sec), grid=summary(F, g, gs), reference=summary(F, ref, rs))
        for label, b in (("find_shots", 10), ("quick", 2)):
            info = {}; S = find_shots(J, 6, shots, budget_s=b, info=info); f = info["F"]; row[label] = dict(best=round(max(s["score"] for s in S), 1), mean=round(float(np.mean([s["score"] for s in S])), 1), steady=round(float(np.mean([s["steady"] for s in S])), 1), n=len(S), seconds=round(info["total"], 1), views=info["renders"])
        print(name, json.dumps(row)); keep("brute", {str(name): row})


def dense(F, col, rng, cap=1200000):
    s = terms.SHOT[col]; sizes = np.linspace(s[1], s[2], 4); U = np.linspace(.32, .68, 7); above = np.tile([[-6., -2., 2., 6., 10.]], (len(F.tans), 1)); turns = np.array([0., .1, -.1] if col == 1 else np.linspace(-.8, .8, 9)); F.allowed = np.array([k == col for k in range(4)]); F.L = F.L._replace(turn=search.MAX_TURN[terms.SHOTS[col]], busy=int(col > 1)); out = []
    for z in sizes:                                # solve_all keeps the best variant only, so call it once per variant
        for u in U:
            for e in range(5):
                b, Q = search.solve_all(F.A, F.G, F.L, F.stands, F.tans, F.places.S_, F.places.C if e == 0 and z == sizes[0] else F.places.C[:0], col, F.allowed, np.array([z]), np.array([u]), turns, above[:, e:e + 1], float(terms.EYES[col, 1:3].mean())); out.append(Q[b > 0])
    Q = np.concatenate(out); return Q[rng.permutation(len(Q))[:cap]]


def summary(F, b, steady):
    o, _ = search.evaluate(F.A, b.P, np.array([0, 1, 1, 1], bool), *F.big); return dict(best=round(float(o[:, 0].max()), 1), mean=round(float(o[:, 0].mean()), 1), steady=round(float(steady.mean()), 1), n=len(b))


def speed():
    """Seconds from a new process, and warm, on 4 and 6 threads."""
    code = "import time; t = time.perf_counter(); from roomtwin import spec; from roomtwin.compose import find_shots; J = spec.load('rooms/demo/room.json'); find_shots(J); a = time.perf_counter() - t; b = []\nfor i in range(3):\n    t = time.perf_counter(); find_shots(J, threads=%d); b.append(time.perf_counter() - t)\nprint(round(a, 2), round(min(b), 2), round(max(b), 2))"
    for n in (4, 6):
        a = subprocess.run([sys.executable, "-c", code % n], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split(); res = dict(new_process=float(a[0]), warm_best=float(a[1]), warm_worst=float(a[2])); print(n, "threads", res); keep("speed", {f"{n} threads": res})


if __name__ == "__main__":
    what = sys.argv[1]; brute(sys.argv[2:]) if what == "brute" else globals()[what]()
