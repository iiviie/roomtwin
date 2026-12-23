"""How big is the room? Everything that finds a length in it, corrects its size, or moves one of its walls by hand.

A room on disk is one size: cameras, depth maps, points, walls and furniture are always changed together or not at all
(`Room.write_together`), so an interrupted correction can simply be repeated. room.json is what counts for walls and openings, also
after somebody corrected it by hand; shell.json next to it is the evidence of the wall search and is multiplied along.
"""
from __future__ import annotations
import difflib
import json
import re

import numpy as np

from .. import spec
from . import scale as sc, tasks as T
from .rooms import say

ALSO = {"bookshelf": "shelf", "bookcase": "shelf", "closet": "wardrobe", "cupboard": "cabinet", "dresser": "cabinet", "couch": "sofa", "screen": "monitor", "tv": "monitor",
        "picture": "frame", "poster": "frame", "mirror": "frame", "carpet": "rug", "macbook": "laptop"}         # what people say: the kind it is
DIMS = dict(width=0, height=1, depth=2, length=2)
DOUBT = 0.2                    # a "known" length this far from all other hints is more likely a slip than a surprise


class Doubtful(SystemExit):
    """A given length that contradicts everything else: nothing was changed."""


# ------------------------------------------------------------------------------------------------ lengths in the room

def facing(J):
    """Pairs of walls that look at each other: [(distance, i, j)], longest first."""
    W, out = spec.walls(J), []
    for a in W:
        for b in W[a["i"] + 1:]:
            d, lo, hi = (b["A"] - a["A"]) @ a["n"], *sorted(((b["A"] - a["A"]) @ a["u"], (b["B"] - a["A"]) @ a["u"]))
            if a["n"] @ b["n"] < -.99 and d > 0 and min(hi, a["L"]) - max(lo, 0) > .05:
                out.append((float(d), a["i"], b["i"]))
    return sorted(out, reverse=True)


def room_length(room, what):
    """A length of the room itself in its present size -> (metres, "") or (None, why it cannot be used)."""
    J, g = room.scene(), room.shell() or {}
    W = spec.walls(J); unseen = {w["index"] for w in g.get("walls", []) if w.get("assumed")}
    if what == "ceiling":
        return (None, "no photo shows the ceiling") if "ceiling" in g.get("assumed", []) else (J["room"]["height"], "")
    if m := re.fullmatch(r"wall (\d+)", what):
        i = int(m[1])
        if i >= len(W):
            return None, f"there are walls 0 to {len(W) - 1}, see private/checks/plan.png"
        return (None, f"no photo shows where wall {i} ends") if {(i - 1) % len(W), (i + 1) % len(W)} & unseen else (W[i]["L"], "")
    if what in ("room length", "room width"):
        # the width is the longest way across, not just any pair: an L-shaped room also has short ones
        F = facing(J); along = W[F[0][1]]["n"]
        d, i, j = F[0] if what == "room length" else next((f for f in F if abs(W[f[1]]["n"] @ along) < .7), F[0])
        return (None, f"wall {i if i in unseen else j} is in no photo") if {i, j} & unseen else (d, "")
    if m := re.fullmatch(r"(door|window) (width|height)", what):
        ops = [o for o in J["room"].get("openings", []) if o["kind"] == m[1] and not (m[2] == "height" and o.get("source") == "prior")]
        if len(ops) == 1:
            return (ops[0]["s1"] - ops[0]["s0"] if m[2] == "width" else ops[0]["y1"] - ops[0]["y0"]), ""
        return None, f"{len(ops)} {m[1]}s are known so far"
    return None, ""


def measured(answers, views, what):
    """"desk width" -> metres in the present size from the corner points, or None. Names: id, name or kind + width, height or depth."""
    who, _, dim = what.rpartition(" ")
    axis = DIMS.get(dim); who = who.replace("_", " ")
    named = lambda o: who in (o["id"].replace("_", " "), str(o.get("name") or "").lower())
    kind = [o for o in answers["objects"] if o["kind"].replace("_", " ") == ALSO.get(who, who)]
    o = next((o for o in answers["objects"] if named(o)), kind[0] if len(kind) == 1 else None)
    if axis is None or o is None:
        return None
    pts, P = T.triangulated(answers, views, {o["id"]}).get(o["id"], {}), T.KINDS[o["kind"]].points
    at = {n: P[n].at for n in pts if P[n].at}
    full = [n for n in at if None not in at[n]]
    d = [np.linalg.norm(pts[a]["xyz"] - pts[b]["xyz"]) for a in full for b in full
         if at[b][axis] - at[a][axis] == 1 and all(at[a][k] == at[b][k] for k in range(3) if k != axis)]
    if not d and axis == 1 and (o.get("on") == "floor" or o["kind"] == "door"):
        d = [pts[n]["xyz"][1] for n in at if at[n][1] == 1]
    return float(np.median(d)) if d else None


def check_name(what, answers=None):
    """Stop when a length has a name nobody will ever find: better now than after a quarter of an hour."""
    room = ["ceiling", "room length", "room width"]
    if what in room or re.fullmatch(r"wall \d+", what):
        return
    own = [str(v).lower().replace("_", " ") for o in (answers or {}).get("objects", []) for v in (o.get("id"), o.get("name")) if v]
    things = sorted({k.replace("_", " ") for k in T.KINDS} | set(ALSO) | set(own))
    who, _, dim = what.rpartition(" ")
    if dim in DIMS and (who in things or re.sub(r" \d+$", "", who) in things):
        return
    near = difflib.get_close_matches(what, room + [f"{t} {d}" for t in things for d in ("width", "height", "depth")], 1, .7)
    raise SystemExit(f"--known \"{what}=...\": I do not know what that is." + (f" Did you mean \"{near[0]}\"?" if near else "")
                     + " Possible: ceiling, room length, room width, wall 0 (1, 2, ... see private/checks/plan.png), door width, "
                       "or a piece of furniture with width, height or depth, e.g. \"desk width\".")


# ------------------------------------------------------------------------------------------------ correcting the size

def rescale(room, k, **note):
    """Everything in metres times k, together with the new entries of capture.json: all of it or nothing."""
    def text(J):
        s = json.dumps(J, indent=1, default=float) + "\n"
        return lambda f: f.write(s.encode())

    def arrays(p):
        def write(f):
            with np.load(p) as z:
                d = {n: z[n] for n in z.files}
            np.savez_compressed(f, **{n: (v * k).astype(v.dtype) if n in ("depth_m", "t", "xyz") else v for n, v in d.items()})
        return write
    cams, tr = json.loads(room.cams.read_text()), json.loads(room.transform.read_text())
    jobs = [(room.cams, text([{**c, "t": [v * k for v in c["t"]]} for c in cams])),
            (room.transform, text({**tr, "scale": tr["scale"] * k, "t": [v * k for v in tr["t"]]}))]
    jobs += [(p, arrays(p)) for p in [*sorted(room.depth.glob("*.npz")), room.recon / "points.npz"] if p.exists()]
    if room.shell_path.exists():
        jobs.append((room.shell_path, text(scale_shell(room.shell(), k))))
    if room.room_json.exists():
        J = scale_scene(room.scene(), k)
        if room.report().get("ceiling_m"):                  # given by the owner for a ceiling in no photo: not ours to change
            J["room"]["height"] = room.report()["ceiling_m"]
        jobs.append((room.room_json, text(J)))
    room.write_together(jobs + [(room.capture_json, text({**room.report(), **note}))])


LENGTHS = {"pos", "size", "points", "boxes", "look_at", "height", "seat_h", "mattress_h", "s0", "s1", "y0", "y1", "length", "top", "w", "width", "depth", "panel_h",
           "polygon_xz", "skirting", "r", "cornice", "foot", "inset", "back_panel", "mirror"}


def _times(v, k):
    if isinstance(v, (list, tuple)):
        return [_times(x, k) for x in v]
    if isinstance(v, dict):
        return {n: _times(x, k) for n, x in v.items()}
    return v * k if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def scale_scene(J, k):
    """A room.json times k: positions, sizes, points, openings. Light output, angles and people keep theirs."""
    def walk(q, name=""):
        if isinstance(q, list):
            return [walk(x) for x in q]
        if name == "subject" and isinstance(q, dict):
            return {n: _times(v, k) if n == "pos" else v for n, v in q.items()}         # stands elsewhere, but does not grow
        if isinstance(q, dict):
            return {n: _times(v, k) if n in LENGTHS and isinstance(v, (int, float, list)) else walk(v, n) for n, v in q.items()}
        return q
    return walk(J)


SHELL_LENGTHS = {"H", "d", "d3", "free_d", "A3", "B3", "polygon_xz", "polygon_ab", "extent_s", "y_range", "along_range", "coord", "s0", "s1", "y0", "y1", "y1_model",
                 "s0_photo", "s1_photo", "threshold_extent", "center_xz", "height_p10_p90", "max_point_height_p999_m"}


def scale_shell(g, k):
    """A shell.json times k: by name, and everything that ends in _m (lengths) or _m2 (areas)."""
    def walk(q):
        if isinstance(q, list):
            return [walk(x) for x in q]
        if isinstance(q, dict):
            return {n: _times(v, k * k) if n.endswith("_m2") else _times(v, k) if n.endswith("_m") or n in SHELL_LENGTHS and not isinstance(v, dict) else walk(v) for n, v in q.items()}
        return q
    return walk(g)


def apply_known(room, known, sizes=None, sure=False):
    """Correct the size with lengths the owner measured: [(name, metres)], or [(name, metres, sigma, length now)] when the length was
    marked in the photos. `sizes(name)` looks up furniture. Earlier known lengths stay in force; the same name replaces the old one.
    What cannot be measured yet (furniture before its corners are read) is kept for later. Raises Doubtful for an unlikely one."""
    rep = room.report(); c, later = rep["scale"], {n: m for n, m in rep.get("known_later", [])}
    old, new, height = c["metres_per_unit"], [], None
    for what, m, *mark in known:
        now, why = (mark[1], "") if mark else room_length(room, what)
        now = now or (sizes(what) if sizes else None)
        if now is None and what == "ceiling":
            height = m; continue
        if now is None and (what in ("room length", "room width") or what.startswith("wall ")):
            raise SystemExit(f"\"{what}\" cannot be used: {why}. Measure something else.")
        if now is None:
            later[what] = m
            say(f"      {what} = {m:.2f} m is noted and will be used once its corners are read (roomtwin objects)."
                if not sizes else f"      {what} = {m:.2f} m is noted, but the answers do not show it in two photos yet.")
            continue
        h = sc.Hint(f"known {what}", old * m / now, mark[0] if mark else sc.known_sigma(m), f"was {now:.3f} m, is {m:.3f} m")
        off = h.metres_per_unit / c["guess"]["metres_per_unit"] - 1 if c.get("guess") else 0
        if abs(np.log(1 + off)) > DOUBT and not sure:
            raise Doubtful(f"\"{what} = {m:.2f} m\" would make the room {abs(100 * off):.0f} % {'larger' if off > 0 else 'smaller'} than every other hint says (it is {now:.2f} m now). "
                           "Nothing was changed. Check the number, its unit, and which two points it was measured between (private/checks/plan.png). "
                           "If it is right all the same, repeat the command with --sure.")
        new.append(h); later.pop(what, None)
    note = dict(known_later=[list(q) for q in later.items()], given={**rep.get("given", {}), **{q[0]: q[1] for q in known if len(q) == 2}})
    if height:
        J = room.scene(); J["room"]["height"] = height
        for o in J["room"].get("openings", []):
            o["y1"] = min(o["y1"], height)
        spec.save(J, room.room_json); room.note(ceiling_m=height)
        say(f"      The ceiling is in no photo: it is set to {height:.2f} m. That says nothing about the size of the rest.")
    if not new:
        room.note(**note)
        return 1.0
    names = {h.name for h in new}
    c = sc.combine([h for h in (sc.Hint(**h) for h in c["hints"]) if h.name not in names] + new)
    k = c["metres_per_unit"] / old
    rescale(room, k, scale=c, **note)
    say(f"      Size corrected by {100 * (k - 1):+.1f} %"); say(sc.describe(c))
    return k


def forget(room, what):
    """Take a known length back."""
    rep = room.report(); hints = [sc.Hint(**h) for h in rep["scale"]["hints"]]
    keep = [h for h in hints if h.name != f"known {what}"]; later = [q for q in rep.get("known_later", []) if q[0] != what]
    if len(keep) == len(hints) and len(later) == len(rep.get("known_later", [])):
        raise SystemExit(f"no known length is called \"{what}\". Given so far: " + (", ".join([h.name[6:] for h in hints if h.name.startswith("known ")] + [q[0] for q in rep.get("known_later", [])]) or "none"))
    c = sc.combine(keep); rescale(room, c["metres_per_unit"] / rep["scale"]["metres_per_unit"], scale=c, known_later=later, given={n: m for n, m in rep.get("given", {}).items() if n != what})
    say(f"      \"{what}\" no longer counts."); say(sc.describe(c))


# ------------------------------------------------------------------------------------------------ walls by hand

def move_wall(J, i, out_m):
    """Wall i of J moved `out_m` metres outwards (negative: into the room). Its neighbours get longer or shorter, openings stay where they are."""
    W = spec.walls(J); n = len(W)
    if not 0 <= i < n:
        raise SystemExit(f"there are walls 0 to {n - 1}")
    J = json.loads(json.dumps(J)); P = J["room"]["polygon_xz"]
    for c in (i, (i + 1) % n):
        P[c] = [round(float(P[c][a] - out_m * W[i]["n"][a]), 4) for a in (0, 1)]
    for w in spec.walls(J):
        if w["L"] < .05 or w["u"] @ W[w["i"]]["u"] < 0:
            raise SystemExit(f"wall {w['i']} would vanish: {out_m} m is too far")
    start = float((spec.walls(J)[i]["A"] - W[i]["A"]) @ W[i]["u"]), float((np.array(P[(i + 1) % n]) - W[(i + 1) % n]["A"]) @ W[(i + 1) % n]["u"])
    for o in J["room"].get("openings", []):
        for wall, s in ((i, start[0]), ((i + 1) % n, start[1])):            # s counts from the wall's first corner, which has moved
            if o["wall"] == wall:
                o["s0"], o["s1"] = o["s0"] - s, o["s1"] - s
        L = spec.walls(J)[o["wall"]]["L"]; o["s0"], o["s1"] = round(max(0, o["s0"]), 4), round(min(L, o["s1"]), 4)
        if o["s1"] - o["s0"] < .05:
            raise SystemExit(f"the {o['kind']} in wall {o['wall']} would no longer fit")
    return J
