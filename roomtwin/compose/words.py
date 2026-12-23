"""A found shot as people need it: a short name, reasons, and directions they can follow with a tape measure."""
import math
import numpy as np
from .. import spec
from . import framing, terms, view
from .scene import person_light
from .view import CHAIR, CX, CY, CZ, HERO, PITCH, POSE, PX, PYAW, PZ, TU, YAW

SIZE_WORD = {"CU": "Close-up", "MCU": "Chest-up", "MS": "Waist-up", "WS": "Wide", "BROLL": "Detail"}
LANDMARKS = ("desk", "table", "bed", "mattress", "sofa", "wardrobe", "cabinet", "shelf", "plant", "suitcase", "box", "rounded_box", "purifier", "mesh")
QUIET = ("wall", "floor", "ceiling", "rug", "cable", "wall_plate", "beam", "column", "curtain", "blob", "clutter", "chair", "office_chair", "stool", "pillow", "blanket", "string_lights")


def metres(x):
    return f"{x:.1f} m" if x >= .95 else f"{5 * round(20 * x)} cm"


def side_of(o, x, z):
    """(distance to the outline on the floor, "in front of" | "behind" | "left of" | "right of") of a point, left and right as seen when you stand in front."""
    w, _, d = spec.size_of(o); lx, lz = spec.yaw_xz(-o.get("yaw_deg", 0.), x - o["pos"][0], z - o["pos"][2]); ox, oz = max(abs(lx) - w / 2, 0), max(abs(lz) - d / 2, 0)
    if o["kind"] in ("bed", "mattress"): return math.hypot(ox, oz), "beside" if ox > oz else "from the foot of" if lz > 0 else "from the head of"
    if o["kind"] in ("plant", "box", "rounded_box", "purifier", "suitcase", "mesh"): return math.hypot(ox, oz), "from"
    return math.hypot(ox, oz), ("in front of" if lz > 0 else "behind") if oz >= ox else ("right of" if lx > 0 else "left of")


def where(S, x, z, n=2, skip=()):
    """"60 cm in front of the desk, 90 cm left of the bed": the nearest big things, or the nearest wall."""
    near = sorted((side_of(o, x, z) + (o["id"],) for o in S.J["objects"] if o["kind"] in LANDMARKS and not spec.is_seat(o) and o.get("tidy") != "remove" and o["id"] not in skip and o["pos"][1] < .3 and max(spec.size_of(o)) > .35), key=lambda t: t[0])
    say = [f"{metres(d)} {s} the {S.name(S.groups.index((S.by_id[i]['kind'], i)))}" for d, s, i in near[:n] if .04 < d < 2.5]
    if len(say) < n: d, w = min((float(abs((np.array([x, z]) - w["A"]) @ w["n"])), w["i"]) for w in S.walls); say.append(f"{metres(d)} from {wall_name(S, w)}")
    return ", ".join(say)


def on_wall(S, i, reach=.45):
    """Names of what stands at or hangs on wall i, most noticeable first."""
    w = S.walls[i]; out = []
    for g, (kind, k) in enumerate(S.groups):
        if kind in ("wall", "floor", "ceiling") or kind in ("rug", "cable", "wall_plate", "curtain", "beam", "column", "ring", "string_lights"): continue
        if isinstance(k, str):
            o = S.by_id[k]
            if spec.support(o) or o["kind"] == "window": continue
            p = np.array([o["pos"][0], o["pos"][2]]) - w["A"]; along, off = p @ w["u"], p @ w["n"]; sx, _, sz = spec.size_of(o) if "size" in o or o["kind"] in spec.KINDS else (.2, .2, .2)
            half = max(sx, sz) / 2 if abs(np.dot(w["n"], [math.sin(math.radians(o.get("yaw_deg", 0))), math.cos(math.radians(o.get("yaw_deg", 0)))])) < .5 else sz / 2
            if -.05 < along < w["L"] + .05 and off - half < reach * .5: out.append((-S.notice[g] - .1 * max(sx, sz), S.name(g)))
        elif k == i: out.append((-.55 if kind != "door" else -.3, kind))
    seen = []; [seen.append(n) for _, n in sorted(out) if n not in seen]; return seen


def wall_name(S, i):
    names = on_wall(S, i)[:3]
    if not names: return f"the bare wall {i}"
    return "the wall with the " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


def seen_behind(S, buf, V):
    """The most noticeable thing near and behind the head, None when there is only wall."""
    ids, iz, ext = buf["ids"], buf["iz"], buf["ext"]; A = S.A; H, W = ids.shape; g = A.group[ids]; y, x = np.mgrid[:H, :W]; d = np.hypot((x + .5) / H - ext[view.HX], (y + .5) / H - ext[view.HY])
    ok = (iz < 1 / (ext[view.ZE] + .15)) & (g < len(S.groups)); w = np.bincount(g[ok], np.exp(-(d[ok] / .45) ** 2), len(S.groups)) * S.notice / (H * W); best = None; own = S.A.member[int(V[HERO])].copy() if V[HERO] >= 0 else np.zeros(len(S.groups) + 1, bool)
    if V[HERO] >= 0: own[[g[1] for g in S.groups].index(S.heroes[int(V[HERO])].replace("on:", ""))] = True
    for i in np.argsort(-w):
        if w[i] < .004: break
        if "door" in S.name(i) and np.mean(ok & (g == i)) < .15: continue      # the edge of a door at the border of the picture: whoever looks at it sees a wall
        if S.groups[i][0] not in QUIET and not own[i] and S.gid.get(S.seat) != i: best = int(i); break
    return best


def light_words(F, V):
    """Where the strongest light on the face comes from: ("front" | "side" | "edge" | "behind" | None, sentence)."""
    A = F.A; h = A.marks[int(V[POSE]), 4]; x, y, z = V[PX] + math.sin(V[PYAW]) * h[2], h[1], V[PZ] + math.cos(V[PYAW]) * h[2]; lit = np.empty((len(A.lamps), 4)); person_light(A, A.chair0 if V[CHAIR] > 0 else len(A.boxes), x, y, z, lit); ids = [o["id"] for o in F.S.J["lights"]]; per = {}
    for j, l in enumerate(lit):
        e = per.setdefault(ids[A.lamp_id[j]], np.zeros(4)); e[0] += l[0]; e[1:] += l[0] * l[1:]
    if not per or max(v[0] for v in per.values()) < .3 * F.S.bounce: return None, "no lamp shines at you there directly, so the light is flat"
    k = max(per, key=lambda k: per[k][0]); d = per[k][1:]; a = abs(math.degrees(math.remainder(math.atan2(d[0], d[2]) - V[PYAW], math.tau))); n = F.S.by_id[k].get("name", k).lower().removesuffix(" light").removeprefix("light from the ")
    side = "front" if a < 35 else "side" if a < 80 else "edge" if a < 110 else "behind"
    return side, {"front": f"light from the {n} reaches your face from the front", "side": f"light from the {n} reaches your face from the side, which gives it shape", "edge": f"light from the {n} only grazes your face from the side",
                  "behind": f"the {n} is behind you, so your face is on the dark side"}[side]


USE = {"CU": "very close: for one strong sentence", "MCU": "the usual frame for talking to the camera", "MS": "your hands are in the picture, so gestures show", "WS": "shows the room and all of you: for an opening, or for scenes of you at work"}


def facts(F, S, V, R, s, behind, lab):
    """What can be said for this shot, and against it. -> [(what it is about, its value, sentence)], [(how much it matters 0..1, sentence)]"""
    b, raw, T = R["buffers"], R["buffers"]["raw"], R["terms"]; col = terms.SHOTS.index(s["shot"]); r = b["said"]; good, bad = [], []; ids = b["ids"]; g = S.A.group[ids]; H, W = ids.shape; m = g == behind if behind is not None else np.zeros((H, W), bool)
    if m.any():
        x = np.nonzero(m)[1].mean() / W - raw[terms.PLACE_X]; at = "right behind you" if abs(x) < .10 else f"behind you, on the {'left' if x < 0 else 'right'} of the picture"; n = S.name(behind)
        good.append(("behind", n, f"the {n} {'are' if terms.many(n) else 'is'} {at}" + (f": {'they say' if terms.many(n) else 'it says'} something about you" if S.A.nice[behind] >= .5 else "")))
    if T.get("setting", 1) < .45 and (behind is None or S.A.nice[behind] < .35): bad.append((.42, "the wall behind you is plain: calm, but nothing in it says anything about you" if behind is None else f"nothing behind you says anything about you, it is just the {S.name(behind)}"))
    gap = raw[terms.GAP]
    if T.get("gap", 1) > .93: good.append(("depth", round(gap / .7), f"{gap:.1f} m of air behind you, " + ("so the room falls away and you stand free" if gap > 1.7 else "enough to stand free of the background")))
    elif T["gap"] < .85: bad.append((1.3 * (1 - T["gap"]), f"only {max(gap, 0):.1f} m of air behind you, so the picture has little depth"))
    side, t = light_words(F, V); (good if side in ("front", "side") else bad).append(("light", t.split(" reaches")[0] + side, t) if side in ("front", "side") else ({"behind": .8, "edge": .4, None: .25}[side], t))
    desk = max([(g == i).mean() for i, q in enumerate(S.groups) if q[0] in ("desk", "table")], default=0.)
    good.append(("use", s["shot"] + str(desk > .04), "hands and desk are in the picture: made for tutorials" if s["shot"] == "MS" and desk > .04 else "shows you with the room around you" if s["shot"] == "WS" and raw[terms.CROP] > 0 else USE[s["shot"]]))
    for k, lim in (("lamps", .4), ("frame_in", .6), ("third", .5), ("lines", .7), ("layers", .7)):
        if T.get(k, 0) > lim: good.append((k, "", terms.GOOD[k](r)))
    if s["steady"] >= 94 and "moves" not in s: good.append(("ease", "", "quick to set up: nothing has to move, and a few centimetres more or less do not matter"))
    if s["steady"] < s["score"] - 6: bad.append((min(.6, (s["score"] - s["steady"]) / 25), f"set it up with care: a few centimetres off cost about {s['score'] - s['steady']:.0f} points"))
    if T["light"] < .97: bad.append((1.2 * (1 - T["light"]) + .3, f"it is dim there: about {max(1, round(raw[terms.LIGHT]))} lux on your face"))
    if T["tidy"] < .9: bad.append((1.2 * (1 - T["tidy"]) + .1, terms.BAD["tidy"](r).split(":")[0]))
    if T["merger"] < .97: bad.append((1.5 * (1 - T["merger"]) + .1, terms.BAD["merger"](r).split(":")[0]))
    if T["clear"] < .97: bad.append((1 - T["clear"] + .15, f"{r.get('in_front', 'something')} covers a part of you"))
    if T["front"] < .97: bad.append((1 - T["front"] + .15, f"{r.get('near_lens', 'something')} is close to the lens and will be blurred"))
    if T["rivals"] < .95: bad.append((1.4 * (1 - T["rivals"]) + .1, f"the phone shows in the {r['mirror']}" if r.get("mirror") else f"{r.get('rival', 'something bright')} also draws the eye"))
    if T["separation"] < .92: bad.append((1.5 * (1 - T["separation"]), "your outline comes close to the colours behind you"))
    if T["verticals"] < .9: bad.append((.9 * (1 - T["verticals"]) + .1, f"walls lean by {raw[terms.VERTICALS]:.0f} degrees at the edges"))
    if T["distance"] < .97: bad.append((1.2 * (1 - T["distance"]) + .1, f"{raw[terms.DISTANCE]:.1f} m is close for a face: the nose looks a little larger"))
    if T.get("balance", 1) < .6: bad.append((.4 * (1 - T["balance"]), "one side of the picture is much heavier than the other"))
    if (s.get("moves") or {}).get(S.seat, {}).get("pos"): bad.append((.2, f"the {S.name([q[1] for q in S.groups].index(S.seat))} has to move first"))
    if framing.lenses(S.J)[0].get(s["lens"], 26) < 20: bad.append((.22, f"it needs the {s['lens']} lens, the weakest one of a phone when the light is low"))
    bad.append((.05, "it is a simple picture: no lines or frame that lead to you")); return good, bad


def shots(F, rows):
    """Search results [(q, V, kind, steady)] -> shot dicts, best first, each with the reasons that set it apart from the others and one honest "but"."""
    L = sorted((shot(F, *r) for r in rows), key=lambda t: -t[0]["score"]); seen = {}
    for _, good, _ in L:
        for a, v, _ in good: seen[a, v] = seen.get((a, v), 0) + 1
    for s, good, bad in L:
        if not good: continue
        order = sorted(good, key=lambda t: (t[0] != "behind", seen[t[0], t[1]])); s["why"] = [t[2] for t in order[:3]]; s["why"] += s.pop("_why")[:3 - len(s["why"])]
        if not s["fix"]: s["why"].append("but " + max(bad)[1])
    for s, *_ in L: s.pop("_why", None)
    return [s for s, *_ in L]


def bare(F, q, V, kind):
    """One search result -> (the camera, person and chair of docs/design.md in the frame of the original room.json, no words yet; its place: a row of Spots.labels, None for a thing; metres
    between lens and face or thing)."""
    S = F.S; t = int(q[2]); r3 = lambda p: [round(float(v), 3) for v in p]; turn = lambda x, y, z: (lambda a: (a[0], y, a[1]))(F.back(x, z)); pos = V[[CX, CY, CZ]]; lab = hero = subj = None
    if t < 0: hero = S.heroes[-1 - t]; from .spots import hero_centre; mid = hero_centre(S.A, -1 - t)[0]
    else:
        lab = F.places.labels[t]; e = S.A.marks[int(V[POSE]), 1]; mid = [V[PX] + math.sin(V[PYAW]) * e[2], e[1], V[PZ] + math.cos(V[PYAW]) * e[2]]
        subj = {"pos": r3(turn(V[PX], 0., V[PZ])), "yaw_deg": round((math.degrees(V[PYAW]) + F.back.yaw(0) + 180) % 360 - 180, 1), "pose": lab["pose"], "height": S.height}
        if lab["pose"] != "standing": subj["seat_h"] = round(lab["seat_h"], 3)
        if V[CHAIR] == 1: subj["seat"] = S.seat
        elif lab["id"]: subj["seat"] = lab["id"]
    dist = math.dist(pos, mid); out = {"name": "", "pos": r3(turn(*pos)), "look_at": r3(turn(*framing.look_at(pos, V[YAW], V[PITCH], dist))), "lens": F.lens[int(q[9])], "aspect": F.aspect, "preset": S.preset, "subject": subj, "shot": kind}
    if hero: out["hero"] = hero
    elif V[view.LOOK] > 0: out["look"] = "away"
    if V[CHAIR] == 2: out["moves"] = {S.seat: {"absent": True}}                 # rolled out of the picture
    if V[CHAIR] == 1 and math.hypot(V[PX] - S.A.chair_home[0], V[PZ] - S.A.chair_home[1]) + abs(math.remainder(V[PYAW] - S.A.chair_home[2], math.tau)) > .02:
        out["moves"] = {S.seat: {"pos": subj["pos"], "yaw_deg": subj["yaw_deg"]}}            # where the chair has to go for this shot
    support = S.by_id[S.owner[i]]["id"] if (i := support_of(F, V)) >= 0 else "tripod"
    out["phone"] = {"height_cm": round(100 * out["pos"][1]), "distance_m": round(dist, 2), "tilt_deg": round(math.degrees(V[PITCH]), 1), "support": support}; return out, lab, dist


def title(F, V, kind, lab, hero, behind):
    """-> (name of the shot, how to take the place)"""
    S = F.S; back = S.name(behind) if behind is not None else "plain wall"
    if hero: return f"{SIZE_WORD[kind]}: {S.hero_name(hero)}" + (f", {back} behind" if behind is not None else ""), None
    place, seat = person_place(F, lab, V); return f"{SIZE_WORD[kind]} {place}, {back} behind", seat


def shot(F, q, V, kind, steady):
    """One search result -> (the dict of docs/design.md in the frame of the original room.json, what speaks for it, what against). Score and words come from score_view on exactly these
    rounded numbers."""
    S, J = F.S, F.J; out, lab, dist = bare(F, q, V, kind); hero = out.get("hero")
    R = view.score_view(J, out, parts=True); buf = R["buffers"]; behind = seen_behind(S, buf, V) if F.must is None or hero else F.must[0]; name, seat = title(F, V, kind, lab, hero, behind)
    out.update(name=name, score=R["total"], steady=round(steady, 1), why=R["why"], fix=R["fix"], terms=R["terms"], how=directions(F, V, out, None if hero else (lab, seat), dist, hero))
    if hero: return out, [], []                          # a thing: the sentences of terms.HERO_GOOD stay as they are
    out["_why"] = R["why"]; return out, *facts(F, S, V, R, out, seen_behind(S, buf, V), lab)


def support_of(F, V):
    from .spots import standing_on, tripod_fits
    A = F.A; n = A.chair0 if V[CHAIR] > 0 else len(A.boxes)
    return -1 if tripod_fits(A, n, V[CX], V[CY], V[CZ]) else standing_on(A, F.stands, V[CX], V[CY], V[CZ])


def desk_near(S, x, z):
    from .spots import at_front, worktop
    return next((o for o in S.J["objects"] if worktop(o) and at_front(o, x, z)), None)


def person_place(F, lab, V):
    """("at the desk", full sentence)"""
    S, x, z = F.S, V[PX], V[PZ]; what = lab["what"]
    if what == "fixed": return "where you are", "Stay where you are"
    if what == "standing":
        near = sorted((side_of(o, x, z)[0], o["id"]) for o in S.J["objects"] if o["kind"] in LANDMARKS and not spec.is_seat(o) and o.get("tidy") != "remove" and o["pos"][1] < .3 and max(spec.size_of(o)) > .35)
        return f"standing by the {S.name(S.groups.index((S.by_id[near[0][1]]['kind'], near[0][1])))}" if near and near[0][0] < .75 else "standing in the middle", f"Stand {where(S, x, z)}"
    if what in ("bed", "mattress", "sofa"): n = S.name(S.groups.index((S.by_id[lab["id"]]["kind"], lab["id"]))); return f"on the edge of the {n}", f"Sit on the edge of the {n}, {where(S, x, z, 1, (lab['id'],))}"
    chair = f"the {S.name(S.groups.index((S.by_id[S.seat]['kind'], S.seat)))}" if S.seat else "a chair"; d = desk_near(S, x, z); home = math.hypot(x - S.A.chair_home[0], z - S.A.chair_home[1]) < .12
    if d: n = S.name(S.groups.index((d["kind"], d["id"]))); return f"at the {n}", f"Sit on {chair} at the {n}" + ("" if home else f", {where(S, x, z)}")
    return "on the chair", f"Sit on {chair}" + (" where it stands now" if home else f" and move it: {where(S, x, z)}")


def directions(F, V, s, who, dist, hero):
    """Steps to set the shot up."""
    S = F.S; x, y, z = V[[CX, CY, CZ]]; out = []; i = support_of(F, V); cm = round(100 * s["pos"][1])
    if who:
        lab, seat = who; turn = math.degrees(math.remainder(V[PYAW] - math.atan2(V[CX] - V[PX], V[CZ] - V[PZ]), math.tau)); side = "right" if turn < 0 else "left"
        look = "facing the phone" if abs(turn) < 8 else f"body turned about {5 * round(abs(turn) / 5)} degrees to your {side}, eyes to the phone"; out.append(f"{seat}, {look}.")
    of = "your face" if who else S.hero_name(hero)
    if i >= 0: o = S.by_id[S.owner[i]]; up = y - S.A.boxes[i, 1] - S.A.boxes[i, 4]; raise_ = "" if up < .16 else f", raised {5 * round(20 * (up - .08))} cm with books or a table tripod"; put = f"Stand the phone on the {S.name(S.groups.index((o['kind'], o['id'])))}{raise_}: lens {cm} cm above the floor, {dist:.1f} m from {of}."
    else: put = f"Put the tripod {where(S, x, z)}: lens {cm} cm above the floor, {dist:.1f} m from {of}."
    out.append(put); tilt = math.degrees(V[PITCH]); hold = "sideways" if V[TU] > V[view.TV] else "upright"
    out.append(f"Use the {s['lens']} lens, phone {hold}" + (", level." if abs(tilt) < 1.5 else f", tilted {abs(tilt):.0f} degrees {'down' if tilt < 0 else 'up'}."))
    if who: u = R_u(V, S); out.append("Turn it until your eyes are a third from the top and " + ("in the middle." if abs(u - .5) < .035 else f"{'left' if u < .5 else 'right'} of the middle, at {round(100 * u)} % of the width."))
    if s["preset"]: out.append(f"Lights: {s['preset']}.")
    for o in S.stowed + ([S.by_id[S.seat]] if V[CHAIR] == 2 else []):
        u, v, d = framing.project(x, y, z, V[YAW], V[PITCH], V[TU], V[view.TV], o["pos"][0], 1.2 if o["kind"] == "ring" else .7, o["pos"][2])
        if (d > .1 and -.1 < u < 1.1) or math.hypot(o["pos"][0] - x, o["pos"][2] - z) < .3: out.insert(0, f"Put the {o.get('name', o['kind']).lower()} away: it would be in the picture or in the way.")
    return out


def R_u(V, S):
    e = S.A.marks[int(V[POSE]), 1]
    return framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[view.TV], V[PX] + math.sin(V[PYAW]) * e[2], e[1], V[PZ] + math.cos(V[PYAW]) * e[2])[0]
