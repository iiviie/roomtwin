"""Clean-up after the single fits: nothing through a wall, nothing solid inside something else, almost straight becomes straight.

Every move is small and written down (evidence.moved_cm). The photos have the last word: an overlap that would need a larger move, or that
involves something soft or spindly whose boxes are only a rough stand-in (chairs, heaps, tripods), is reported and left alone."""
from __future__ import annotations
import math

import numpy as np

from .. import spec

SOLID = {"box", "rounded_box", "purifier", "suitcase", "wardrobe", "cabinet", "shelf", "desk", "table", "bed", "mattress", "monitor", "laptop", "clutter", "mug", "frame", "wall_plate"}
BUILT_IN = {"beam", "column"}
MOST = .06                  # metres an object may be moved
ALLOWED = .01               # overlap that nobody sees


def parent(o):
    return o.get("stands_on") or (o["on"] if isinstance(o.get("on"), str) else None)


def children(J, name):
    out = []; todo = [name]
    while todo:
        n = todo.pop(); kids = [o["id"] for o in J["objects"] + J["lights"] if parent(o) == n and o["id"] not in out]; out += kids; todo += kids
    return out


def penetration(a, b):
    """Two rows of spec.boxes -> (depth, direction x z in which to push `a` out of `b`), or (0, None) when they do not touch."""
    dy = min(a[1] + a[4], b[1] + b[4]) - max(a[1] - a[4], b[1] - b[4])
    if dy <= 0:
        return 0., None
    d = np.array([a[0] - b[0], a[2] - b[2]]); best = np.inf, None
    ax = [np.array([a[6], -a[7]]), np.array([a[7], a[6]]), np.array([b[6], -b[7]]), np.array([b[7], b[6]])]
    for n in ax:
        r = sum(q[3] * abs(n @ [q[6], -q[7]]) + q[5] * abs(n @ [q[7], q[6]]) for q in (a, b)); g = r - abs(n @ d)
        if g <= 0:
            return 0., None
        if g < best[0]:
            best = g, n * (1 if n @ d >= 0 else -1)
    return (dy, None) if dy < best[0] else best                    # only touching in height: standing on it, a few mm deep


def _move(J, o, dx, dz, moved):
    for n in [o["id"], *children(J, o["id"])]:
        q = next(q for q in J["objects"] + J["lights"] if q["id"] == n); q["pos"] = [q["pos"][0] + dx, q["pos"][1], q["pos"][2] + dz]
        moved[n] = moved.get(n, np.zeros(2)) + [dx, dz]


def _walls(J, o, moved):
    """Push a solid thing out of the walls, 3 mm in front of them."""
    B, _ = spec.boxes({"objects": [o]}); c = np.array([o["pos"][0], o["pos"][2]])
    for w in spec.walls(J):
        X = np.array([[b[0] + b[6] * x + b[7] * z, b[2] - b[7] * x + b[6] * z] for b in B for x in (-b[3], b[3]) for z in (-b[5], b[5])]) - w["A"]
        s, g = X @ w["u"], X @ w["n"]
        if s.max() < .02 or s.min() > w["L"] - .02 or (c - w["A"]) @ w["n"] < 0 or not -.02 < (c - w["A"]) @ w["u"] < w["L"] + .02:
            continue
        if g.min() < -.002:
            _move(J, o, *(w["n"] * (.003 - g.min())), moved)


def _straighten(J, o, turned):
    """Turn furniture onto the nearest wall direction when the photos cannot tell the difference."""
    main = spec.main_yaw(J); d = math.remainder(o.get("yaw_deg", 0.) - main, 90.); s = o.get("sigma", {}).get("yaw_deg", 0.)
    if 0 < abs(d) <= min(1.5, max(.4, 1.5 * s)):
        o["yaw_deg"] = round(o.get("yaw_deg", 0.) - d, 2); turned[o["id"]] = -d


def settle_one(J):
    """One variant of the scene (one session), changed in place. -> moved {id: metres}, turned {id: degrees}, notes."""
    moved, turned, notes = {}, {}, []; J.setdefault("lights", [])
    solid = [o for o in J["objects"] if o["kind"] in SOLID and o.get("source") == "fit"]
    for o in solid:
        _straighten(J, o, turned)
    for _ in range(15):
        for o in solid:
            if parent(o) is None:
                _walls(J, o, moved)
        B, owner = spec.boxes({"objects": [o for o in J["objects"] if o["kind"] in SOLID | BUILT_IN]}); by = {o["id"]: o for o in J["objects"]}; worst = ALLOWED, None
        rel = {n: {n, *children(J, n)} for n in dict.fromkeys(owner)}; notes = []
        for i in range(len(B)):
            for j in range(i):
                a, b = owner[i], owner[j]
                if a == b or b in rel[a] or a in rel[b] or {by[a]["kind"], by[b]["kind"]} <= BUILT_IN:
                    continue
                g, n = penetration(B[i], B[j])
                if g <= ALLOWED:
                    continue
                fixed = lambda q: by[q]["kind"] in BUILT_IN or by[q].get("source") != "fit"
                sa, sb = (np.inf if by[q].get("movable") else by[q].get("sigma", {}).get("pos", 0.) for q in (a, b))
                who, way = (a, 1) if fixed(b) or not fixed(a) and sa >= sb else (b, -1)
                far = np.linalg.norm(moved.get(who, np.zeros(2)) + (n * way * (g - ALLOWED / 2) if n is not None else 0))
                if n is None or fixed(who) or far > MOST:
                    notes.append(f"{a} and {b} overlap by {100 * g:.1f} cm" + (" in height" if n is None else ""))
                elif g > worst[0]:
                    worst = g, (by[who], n * way * (g - ALLOWED / 2))
        if worst[1] is None:
            break
        _move(J, worst[1][0], *worst[1][1], moved)
    return moved, turned, sorted(set(notes))


def settle(J, sessions=()):
    """The whole scene, and every session's own version of it. Poses in `sessions` are kept in step. -> notes for the report."""
    J.setdefault("lights", []); by = {o["id"]: o for o in J["objects"] + J["lights"]}; notes, total = [], {}
    for g in [None, *sessions]:
        K = spec.for_session(J, g); moved, turned, n = settle_one(K); notes += [f"session {g}: {q}" if g else q for q in n]
        for o in K["objects"] + K["lights"]:
            i = o["id"]
            if i not in moved and i not in turned:
                continue
            t = {"pos": [round(float(v), 4) for v in o["pos"]], **({"yaw_deg": o["yaw_deg"]} if "yaw_deg" in o else {})}
            if g is None or g not in by[i].get("sessions", {}):
                if g is None: by[i].update(t)
            else:
                by[i]["sessions"][g].update(t)
            total[i] = max(total.get(i, 0.), 100 * float(np.linalg.norm(moved.get(i, [0, 0])))) if g is None or g in by[i].get("sessions", {}) else total.get(i, 0.)
    for i, cm in total.items():
        if cm >= .1:
            by[i].setdefault("evidence", {})["moved_cm"] = round(cm, 1)
    return list(dict.fromkeys(notes))
