"""A planned shot in words: the idea that carries it, why it is good, the one thing against it, and one list of steps for camera, light and clearing up together."""
import math
import numpy as np
from .. import spec
from ..compose import framing, terms, words as cw
from ..compose.terms import BROLL, IDEA, IDEA0
from ..compose.view import CHAIR, CX, CY, CZ, PITCH, PX, PYAW, PZ, TU, TV, YAW
from ..light import words as lw
from ..light.advise import recipe, watch_out

NAMES = dict(setting="a background that tells something", lamps="small lamps glow behind you", layers="depth in three layers", lines="lines lead to you", frame_in="a frame in a frame", third="one third", calm="centred and calm")
WHY = {
    "setting": lambda r, h: f"{the(r.get('nice', 'things in the background'))} behind {'it' if h else 'you'} {verb(r.get('nice', 's'), 'gives', 'give')} the picture some character" + ("." if h else " before you say a word."),
    "lamps": lambda r, h: f"{the(r.get('lamp_names', 'small lamp'))} {verb(r.get('lamp_names', ''), 'is', 'are')} on in the background: a warm bright spot in a darker room gives depth and a mood.",
    "layers": lambda r, h: "Something is near the lens, " + ("the thing" if h else "you") + " in the middle and the room behind: three distances make a flat picture look deep.",
    "lines": lambda r, h: "The edges of the furniture and the room run towards " + ("it" if h else "you") + ", and the eye follows lines.",
    "frame_in": lambda r, h: f"{the(r.get('frame_name', 'edge'))} at the {'side' if r.get('frame_side') else 'back'} {verb(r.get('frame_name', ''), 'closes', 'close')} the picture like a second frame, which holds the eye on you.",
    "third": lambda r, h: f"{'It sits' if h else 'You are'} a third from the side and {the(r['nice']) if r.get('nice') else 'the room'} {verb(r.get('nice', ''), 'fills', 'fill')} the other side, so both parts of the picture have something to look at.",
    "calm": lambda r, h: f"{'It is' if h else 'You are'} in the middle of a quiet background: nothing pulls the eye away."}
CONSTANT = "Tap and hold on {of} on the phone's screen until it says that focus and exposure are locked; else the brightness jumps while you film."


def the(n): L = [p if p.startswith(("the ", "your ")) else "the " + p for p in n.split(" and ")]; return " and ".join([", ".join(L[:-1])] * (len(L) > 1) + L[-1:])
def verb(n, one, many): return many if " and " in n or terms.many(n) else one
def cap(t): return t[:1].upper() + t[1:]


def ideas(f):
    """[(how much it carries, its key)] strongest first."""
    T, col = f["R"]["terms"], f["b"].col[0]; return sorted(((IDEA[col, i - IDEA0] * T.get(terms.NAMES[i], 0.), terms.NAMES[i]) for i in range(IDEA0, terms.NT)), reverse=True)


def idea(f):
    """-> (name, why, guides) of the idea that carries the picture."""
    if "idea" in f: return f["idea"]
    v, k = ideas(f)[0]; r = f["R"]["buffers"]["said"]; h = f["b"].col[0] == BROLL
    out = (NAMES[k].replace(" you", " it") if h else NAMES[k], cap(WHY[k](r, h)), guides(f, k)) if v > .12 else ("plain and clear", "Nothing disturbs and nothing decorates: all attention is on " + ("it" if h else "you") + ".", guides(f, None)); f["idea"] = out; return out


# ------------------------------------------------------------------------------------------------ what can be drawn over the picture

def box_of(m, H, W):
    """Outline of the marked pixels without the stray ones, in 0..1."""
    r, c = np.nonzero(m); q = lambda v, n: (float(np.quantile(v, .02) / n), float((np.quantile(v, .98) + 1) / n)); (x0, x1), (y0, y1) = q(c, W), q(r, H); return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]


def guides(f, k):
    B = f["R"]["buffers"]; S, V, X, raw = B["scene"], B["V"], B["words"], B["raw"]; ids = B["ids"]; H, W = ids.shape; g = S.A.group[ids]; hero = f["b"].col[0] == BROLL; out = []; line = lambda *p, label=None: out.append({"kind": "line", "xy": [[round(float(x), 3), round(float(y), 3)] for x, y in p], **({"label": label} if label else {})})
    rect = lambda m, label: out.append({"kind": "rect", "xy": box_of(m, H, W), "label": label}) if m.sum() > 30 else None; u = float(raw[terms.PLACE_X]); nm = lambda i: S.name(int(i))
    if k in ("setting", "third") and "nice_group" in X: rect(np.isin(g, [i for i in range(len(S.groups)) if nm(i) == nm(X["nice_group"])]), nm(X["nice_group"]))
    if k == "third": x = 1 / 3 if u < .5 else 2 / 3; line((x, 0), (x, 1), label="one third")
    if k == "calm": line((.5, 0), (.5, 1), label="middle")
    if k == "lamps":
        for i in X.get("lamps", []): p = np.array([(x, y) for x, y, j in X["lamps_at"] if j == i]); out.append({"kind": "point", "xy": [[round(float(v), 3) for v in p.mean(0)]], "label": nm(S.gid[S.prac_ids[i]]) if S.prac_ids[i] in S.gid else "small lamp"})
    if k == "frame_in":
        if "frame_group" in X: rect(g == X["frame_group"], nm(X["frame_group"]))
        for side, i in zip((0, 1), X.get("frame_sides", ())):
            if i is None or i >= len(S.groups): continue
            m = S.A.tall[g].astype(bool); m = m if not side else m[:, ::-1]; w = np.where(m.all(1), W, m.argmin(1)); x = float(np.median(w[w > 0])) / W; x = 1 - x if side else x; line((x, 0), (x, 1), label=nm(i))
    if k == "layers":
        z = 1 / np.maximum(B["iz"], 1e-6); ze = float(np.median(z[ids >= len(S.A.lum) - 7])) if (ids >= len(S.A.lum) - 7).any() else float(np.median(z)); near = (z < .75 * ze) & (ids < len(S.A.lum) - 7) & (S.A.fore[g] > 0)
        if near.any(): i = int(np.bincount(g[near]).argmax()); rect(near & (g == i), "near: " + nm(i))
        far = (z > ze + 1) & (ids < len(S.A.lum) - 7)
        if far.any():
            w = np.bincount(g[far], minlength=len(S.notice)).astype(float) * (.05 + S.notice[:len(np.bincount(g[far], minlength=len(S.notice)))]); w[:2 + S.n_walls] = 0; i = int(w.argmax()); rect(far & (g == i), "far: " + nm(i)) if w[i] > 0 else None
    if k == "lines": out.extend(leading(S, V, g, B["iz"], f))
    if not hero:
        v = float(raw[terms.EYELINE]) if 0 < raw[terms.EYELINE] < 1 else .35; line((0, v), (1, v), label="your eyes")
    return out


def leading(S, V, g, iz, f, most=3):
    """Edges of the room and of the large furniture that, drawn on, run past the head: what "lines lead to you" means in this picture."""
    A = S.A; H, W = g.shape; E = []; P = A.poly
    for i in range(len(P)):
        for y in (0., A.height): E.append((np.r_[P[i, 0], y, P[i, 1]], np.r_[P[(i + 1) % len(P), 0], y, P[(i + 1) % len(P), 1]], -1))
    for b, o in zip(A.boxes, S.owner):
        if max(b[3], b[5]) < .25 or b[1] < 0: continue
        for sx, sz, ax in ((1, 0, 1), (-1, 0, 1), (0, 1, 0), (0, -1, 0)):
            p = [np.array([sx * b[3] if sx else t * b[3], b[4], sz * b[5] if sz else t * b[5]]) for t in (-1, 1)]; E.append((*[b[:3] + np.array([b[6] * q[0] + b[7] * q[2], q[1], -b[7] * q[0] + b[6] * q[2]]) for q in p], S.gid[o]))
    ext = f["R"]["buffers"]["ext"]; asp = V[TU] / V[TV]; hx, hy, hh = ext[0], ext[1], ext[2]; out = []
    from ..compose.view import HH, HX, HY
    hx, hy, hh = ext[HX], ext[HY], ext[HH]
    for a, b, own in E:
        t = np.linspace(0, 1, 40); q = [framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], *(a + (b - a) * s)) for s in t]; ok = [d > .1 and 0 <= u < 1 and 0 <= v < 1 and iz[int(v * H), int(u * W)] * (d - .12) < 1 and (g[int(v * H), int(u * W)] < len(S.groups)) for u, v, d in q]
        if sum(ok) < 6: continue
        i = np.flatnonzero(ok); (u0, v0, _), (u1, v1, _) = q[i[0]], q[i[-1]]; d = np.array([(u1 - u0) * asp, v1 - v0]); n = np.linalg.norm(d)
        if n < .18: continue
        off = abs(d[0] * (hy - v0) - d[1] * (hx - u0 * asp)) / n; inside = min(u0, u1) * asp < hx < max(u0, u1) * asp and min(v0, v1) < hy < max(v0, v1)
        if off < .6 * hh and not inside: out.append((-n, {"kind": "line", "xy": [[round(float(u0), 3), round(float(v0), 3)], [round(float(u1), 3), round(float(v1), 3)]]}))
    return [q for _, q in sorted(out, key=lambda q: q[0])[:most]]


# ------------------------------------------------------------------------------------------------ steps

def steps(D, f):
    """What to do, camera and light in one list, in the order somebody alone does it: clear, chair, phone, lamps, sit, check. Each thing is touched once and left as the shot needs it."""
    F, S, shot, b = D.F, D.S, f["shot"], f["setup"]; V = f["b"].P[0]; J = D.J; name = {o["id"]: o for o in J["objects"] + J["lights"]}; out, done = [], set(); gone = {i for d in shot["dress"] for i in spec.riders(J, d["id"])}; keep = S.J, S.A, F.A; S.A = F.A = f["A"]; S.J = {**S.J, "objects": [o for o in S.J["objects"] if o["id"] not in gone]}
    try:
        for d in shot["dress"]:
            c = next(c for j, c in enumerate(D.chores) if j in f["do"] and d["id"] in c["ids"])
            if id(c) in done: continue
            done.add(id(c)); x, z = back(D, d["pos"][0], d["pos"][2]) if d["do"] == "move" else (0, 0); out.append((c["say"].rstrip(".") + (f" to where the picture does not show it, for example {cw.where(S, x, z, 1)}." if d["do"] == "move" else " out of the room, or behind the phone." if c["do"] == "move" else ".")))
        hero = shot.get("hero"); m = (shot.get("moves") or {}).get(S.seat, {}); chair = the(S.name(S.gid[S.seat])) if S.seat else "the chair"; seat = None
        if m.get("absent") and (hero is None or chair_shows(S, V)): out.append(f"Put {chair} out of the picture, behind the phone.")
        if hero is None: seat = cw.person_place(F, f["lab"], V)[1]
        how = cw.directions(F, V, {**shot, "preset": None}, None if hero else (f["lab"], seat), f["dist"], hero); how = [t for t in how if not t.endswith("in the way.")]
        sit = how.pop(0) if hero is None else None; aim = how[2] if len(how) > 2 else None
        if m.get("pos"): out.append(f"Move {chair}: {cw.where(S, V[PX], V[PZ])}, and turn it {facing(S, V)}.")
        out += [how[0], how[1]] + lamp_steps(f["q"].now, b)
        of = "your face" if hero is None else S.hero_name(hero)
        if sit: t = sit.split(", ")[-1] if "body turned" in sit else "facing the phone."; up = f["lab"]["pose"] == "standing"; out.append((seat if up else ("Sit down on " + (chair if V[CHAIR] == 1 else the(S.name(S.gid[f["lab"]["id"]])) if f["lab"].get("id") in S.gid else "the seat"))) + (", " + sit.split(", ", sit.count(", ") - 1)[-1] if "body turned" in sit else ", facing the phone.") + (" Put a strip of tape on the floor where your feet are." if up else ""))
        if aim: out.append(aim.replace("Turn it", "Film three seconds, look at them, and turn the phone"))
        out.append(CONSTANT.format(of=of))
    finally: S.J, S.A, F.A = keep
    return out


def lamp_steps(now, b):
    """What to do with the lamps to get from one set-up to another, off first."""
    return [t for _, t in sorted(recipe(now, b), key=lambda t: order(t[0]))]


def title(D, f):
    """The name of the shot: how much of you, where, and the one or two things behind you that make the picture."""
    S, R, shot = D.S, f["R"], f["shot"]; X, r = R["buffers"]["words"], R["buffers"]["said"]; hero = shot.get("hero"); keep = S.A, D.F.A; S.A = D.F.A = f["A"]
    try:
        behind = cw.seen_behind(S, R["buffers"], R["buffers"]["V"]); name, _ = cw.title(D.F, f["b"].P[0], shot["shot"], f["lab"], hero, behind)
    finally: S.A, D.F.A = keep
    T = R["terms"]; own = S.hero_name(hero) if hero else ""; back = [r["nice"]] if "nice" in r and T["setting"] > .3 else []; back += [r["lamp_names"].split(" and the ")[0]] if "lamp_names" in r and T["lamps"] > .25 else []; back = [n for n in dict.fromkeys(back) if n not in own][:2]
    return name.rsplit(", ", 1)[0] + f", {' and '.join(back)} behind" if back else name


def order(t):
    return 0 if t.startswith("turn") and t.endswith("off") else 1 if t.startswith(("switch", "put", "take", "close")) and "aside" in t + " aside" and not t.startswith("move") else 2 if t.startswith(("turn", "show")) else 3


def back(D, x, z):
    """Room coordinates -> those of the search, which has turned the room."""
    return spec.yaw_xz(-D.F.turned, x, z)


def chair_shows(S, V):
    h = S.A.chair_home; return any(-.05 < u < 1.05 and -.05 < v < 1.05 and d > .1 for u, v, d in [framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], h[0], y, h[1]) for y in (.05, .45, .85)]) or math.hypot(h[0] - V[CX], h[1] - V[CZ]) < .5


def facing(S, V):
    a = math.degrees(math.remainder(V[PYAW] - math.atan2(V[CX] - V[PX], V[CZ] - V[PZ]), math.tau)); return "towards the phone" if abs(a) < 12 else f"about {5 * round(abs(a) / 5)} degrees to the {'right' if a < 0 else 'left'} of the phone, as seen by who sits on it"


# ------------------------------------------------------------------------------------------------ reasons

def reasons(D, f):
    """(up to three good reasons, the one drawback or "")"""
    S, shot, R, b = D.S, f["shot"], f["R"], f["setup"]; V = R["buffers"]["V"]; hero = shot.get("hero"); behind = cw.seen_behind(S, R["buffers"], V); r = R["buffers"]["said"]; I = ideas(f); s = {**shot, "steady": f["steady"], "score": R["total"]}
    light = b.strengths(); why = [idea(f)[1]] + [cap(WHY[k](r, bool(hero))) for v, k in I[1:2] if v > .2 and v > .5 * I[0][0]]; why += [good_light(f, light)]
    if hero: bad = [(.5, t.split(":")[0]) for t in R["fix"][:1]]; good = []
    else:
        good, bad = cw.facts(D.F, S, V, R, s, behind, f["lab"]); bad = [q for q in bad if not q[1].startswith(("nothing behind you says", "the light", "no lamp shines", "it is a simple", "it is dim", "light from", "the wall behind you is plain")) and " has to move first" not in q[1] and "behind you, so your face" not in q[1]]; why += [cap(t) + "." for k, _, t in good if k in ("depth", "use")]
    dark = b.faults(); bad += [(1.1 * (1 - b.total / 100), low(t)) for t in dark[:1] if b.total < 85]; bad += [(.3 if "glasses" in t else .6, low(t.rstrip("."))) for t in watch_out(b) if "glasses" in t or ("in the picture. Cover" in t or "in the picture. Close" in t) and not only_small(D, t)][:1]
    cast = float(np.ravel(b.m.get("cast", 0))[0])
    if cast > .04: bad.append((2.5 * cast, "your shadow shows on the wall behind you: one step further away from the wall makes it softer"))
    if D.lights.mirrored(b): bad.append((2., "the ring light shows as a white circle in a mirror or a dark screen: move it sideways, or cover the mirror"))      # the first thing anybody sees
    top = max(bad, default=(0, "")); return why[:3], cap(top[1].rstrip(".")) + "." if top[0] > .12 else ""


def only_small(D, t):
    """Is it only small lamps that show in a mirror? A desk lamp seen twice is no fault."""
    t = t.split(" shows ")[-1].split(" in the picture")[0]; L = {lw.the(o): o["kind"] for o in D.J["lights"]}; on = [k for n, k in L.items() if n in t]; return bool(on) and not {"tube", "ring", "panel", "window"} & set(on)


def low(t): return t[:1].lower() + t[1:] if t[1:2].islower() or t[1:2] == " " else t


def good_light(f, light):
    """What lights the face, in one sentence."""
    b = f["setup"]; w = b.w * b.S["main"] if "main" in b.S else b.w; k = int(np.argmax(w)); e = b.entries[k]
    if not b.face: return cap(light[0].rstrip(".")) + "." if light else f"{cap(lw.the(e))} lights it."
    q = b.head.M @ (np.array(b.lab.lamps([e])[0].pos.mean(0)) - b.head.pos); az = math.degrees(math.atan2(q[0], q[2])); return f"{cap(lw.the(e))} lights your face {lw.where(az)}, about {lw.num(float(b.terms()[1]['lux']))} lux" + (", which gives it shape." if 20 < abs(az) < 75 else ".")
