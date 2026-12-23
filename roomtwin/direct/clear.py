"""What one person can clear up in a few minutes before filming. room.json marks things as "movable" and small ones as "tidy": "remove"; here they become chores: one sentence of work each."""
import math
import numpy as np
from .. import spec
from ..compose import spots

MOST = 3                                           # chores for one picture: more and nobody does it
GAIN = 1.5                                         # points a chore must bring per unit of work, or it is not asked for
BIG = ("suitcase", "mesh", "table", "purifier", "box", "rounded_box", "clutter", "plant", "stool", "chair", "office_chair")      # stands on the floor and one person can carry it to the other side of the room
FURNITURE = ("desk", "table", "wardrobe", "cabinet", "shelf", "bed", "mattress", "sofa")
SOFT = {"laundry", "unmade_bed"}


def chores(J):
    """-> [{"ids": things that go together, "do": "take_away" | "move", "what": words, "work": 1..2, "say": the sentence for the list of steps}]"""
    by = {o["id"]: o for o in J.get("objects", []) + J.get("lights", [])}; seats = {i for o in J.get("objects", []) if spec.is_seat(o) for i in spec.riders(J, o["id"])}; out, piles, floor = [], {}, []
    name = lambda o: (o.get("name") or o["kind"].replace("_", " ")).split(",")[0]; low = lambda t: t if t[1:2].isupper() else t[0].lower() + t[1:]

    def upon(o):                                   # the piece of furniture something lies on in the end
        while (s := spec.support(o)) in by:
            o = by[s]
            if o["kind"] in FURNITURE: return o["id"]
        return None
    big = [o for o in J.get("objects", []) if o.get("movable") and o["kind"] in BIG and o.get("tidy") != "remove" and not spec.support(o) and o["pos"][1] < .1 and o["id"] not in seats and max(spec.size_of(o)[:1] + spec.size_of(o)[2:]) > .12]
    hangs = {}                                     # clothes that hang out of a suitcase go where it goes
    for o in J.get("objects", []):
        if o.get("tidy") == "remove" and "laundry" in o.get("tags", []) and not spec.support(o) and big:
            d, k = min((math.dist(np.array(o["pos"])[[0, 2]], np.array(b["pos"])[[0, 2]]), b["id"]) for b in big)
            if d < .45: hangs.setdefault(k, []).append(o["id"])
    mine = {i for v in hangs.values() for i in v}
    for o in J.get("objects", []):
        if o.get("tidy") != "remove" or o["id"] in seats | mine: continue
        n = low(name(o)); tags = SOFT & set(o.get("tags", []))
        if tags: out.append(dict(ids=[o["id"]], do="take_away", what=n, work=1., say=f"Fold {the(n)} and put {it(n)} out of sight." if "unmade_bed" in tags else f"Put {the(n)} away."))
        elif u := upon(o): piles.setdefault(u, []).append(o["id"])
        elif o["pos"][1] < .1 and not spec.support(o) and max(spec.size_of(o)) > .35 and o["kind"] != "cable": out.append(dict(ids=[o["id"]], do="take_away", what=n, work=1., say=f"Take {the(n)} away."))
        elif o["pos"][1] < .1 and not spec.support(o): floor.append(o["id"])
    for u, ids in piles.items(): n = low(name(by[u])); on = "from the top of" if by[u]["pos"][1] + spec.size_of(by[u])[1] > 1.5 else "off"; out.append(dict(ids=ids, do="take_away", what=f"small things on the {n}", work=1.5 if len(ids) > 6 else 1., say=f"Take the {low(name(by[ids[0]]))} {on} the {n}." if len(ids) == 1 else f"Clear the small things {on} the {n} (a box is enough)."))
    if floor: out.append(dict(ids=floor, do="take_away", what="small things on the floor", work=1., say="Pick up the small things from the floor."))
    for o in big: n = low(name(o)); more = [low(name(by[i])) for i in hangs.get(o["id"], [])]; out.append(dict(ids=[o["id"], *hangs.get(o["id"], [])], do="move", what=n, work=1.5 if spec.size_of(o)[0] < .5 else 2., say=f"Move {the(n)}" + (f" with {the(more[0])}" if more else "")))
    return out


def the(n): return n if n.startswith(("the ", "your ")) else "the " + n


def it(n): return "them" if n.endswith("s") and not n.endswith("ss") else "it"


def boxes_of(S, c):
    """Which boxes of the arrays belong to a chore."""
    gone = {k for i in c["ids"] for k in spec.riders(S.J0, i)}; return np.array([o in gone for o in S.owner], bool)


def in_the_way(F, C, q):
    """Chores without which nobody can sit, stand or put the phone where candidate q wants it. None when even all of them do not help."""
    S = F.S; L = F.L._replace(turn=1.6, busy=1); ok = lambda A: bool(spots.feasible_many(A, F.G, L, F.stands, q[None].copy())[0]); every = [i for c in C for i in c["ids"]]
    if ok(S.without(())): return []
    if not ok(S.without(every)): return None
    return [k for k, c in enumerate(C) if not ok(S.without([i for j, d in enumerate(C) if j != k for i in d["ids"]]))]


def free_spot(J, o, away, seen):
    """Nearest place on the floor for thing o where nothing stands, that keeps clear of the points `away` [(x, z, metres)] and of which seen(points) says that it is not in the picture. -> (x, z) or None"""
    P = np.array(J["room"]["polygon_xz"]); w, h, d = spec.size_of(o); r = max(w, d) / 2; ids = set(spec.riders(J, o["id"])); x, z = (np.arange(P[:, i].min() + r, P[:, i].max() - r + .01, .15) for i in (0, 1)); q = np.stack(np.meshgrid(x, z), -1).reshape(-1, 2)
    q = q[spec.inside(J, q[:, 0], q[:, 1], .85 * r)]; B, own = spec.boxes(J); B = B[[o_ not in ids and B[i, 1] - B[i, 4] < max(h, .3) and B[i, 1] + B[i, 4] > .03 for i, o_ in enumerate(own)]]
    if not len(q): return None
    dx, dz = q[:, :1] - B[:, 0], q[:, 1:] - B[:, 2]; hit = np.hypot(np.maximum(np.abs(B[:, 6] * dx - B[:, 7] * dz) - B[:, 3], 0), np.maximum(np.abs(B[:, 7] * dx + B[:, 6] * dz) - B[:, 5], 0)) < .8 * r
    q = q[~hit.any(1)]
    for x, z, m in away: q = q[np.hypot(q[:, 0] - x, q[:, 1] - z) > m + r]
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False); ring = np.stack([np.cos(a), np.sin(a)], 1) * r
    for p in q[np.argsort(np.linalg.norm(q - np.array(o["pos"])[[0, 2]], axis=1), kind="stable")]:
        if not seen(np.array([[p[0] + i, y, p[1] + j] for i, j in ring for y in (.02, h)])).any(): return float(p[0]), float(p[1])
    return None
