"""Invented rooms with known cameras (render_demo.py), corner readings computed from both, and rooms on disk as `roomtwin new` leaves them."""
import json
from pathlib import Path

import numpy as np
import pytest

from roomtwin import spec
from roomtwin.capture import scale as sc, size, tasks as T
from roomtwin.capture.rooms import Room
from roomtwin.views import ROOT, View

HERE = Path(__file__).parent


def demo_views(session=lambda i: 0, cams=HERE / "demo_cams.json"):
    return {c["name"]: View(c["name"], Path("none"), np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["width"], c["height"], session(i), Path("none"))
            for i, c in enumerate(json.loads(cams.read_text()))}


def invented(name):
    """Rooms by an independent tester: "altbau" (L-shaped, 3.10 m high, tall door), "tiny" (2.0 x 2.6 m, low, no window); and "studio" (standing desk, low),
    "flat" (3.1 x 3.8 m, two equal pictures, photos that hardly overlap). -> room.json, views"""
    return spec.load(HERE / f"rooms/{name}.json"), demo_views(cams=HERE / f"rooms/{name}_cams.json")


# what the hints said in rooms whose size is known, as reality / hint: networks from complete runs (true metres per unit over the network's), heights in metres
SEEN = {"room1": dict(mast3r=1.029, moge=1.031, ceiling=2.858, door=2.09, desk=.773), "demo": dict(mast3r=.926, moge=.968, ceiling=2.60, door=2.03, desk=.74),
        "altbau": dict(mast3r=.888, moge=.956, ceiling=3.10, door=2.20, desk=.76), "tiny": dict(mast3r=1.026, moge=1.066, ceiling=2.35, door=1.95, desk=.72),
        "studio": dict(mast3r=.916, moge=1.012, ceiling=2.48, door=2.00, desk=1.08), "flat": dict(mast3r=.930, moge=.979, ceiling=2.95, door=2.10, desk=.76)}    # rendered after the uncertainties were chosen


def hints_for(q, read=False, true=1.0):
    """The hints a run would have, when the true size is `true` metres per unit."""
    H = [sc.Hint("MASt3R", true * q["mast3r"], sc.SIGMA["MASt3R"]), sc.Hint("MoGe-2", true * q["moge"], sc.SIGMA["MoGe-2"]), sc.Hint("ceiling", true * sc.CEILING_M / q["ceiling"], sc.SIGMA["ceiling"])]
    return H + [sc.Hint("door", true * sc.DOOR_M / q["door"], sc.SIGMA["door"]), sc.Hint("desk", true * sc.DESK_M / q["desk"], sc.SIGMA["desk"])] * read


@pytest.fixture
def made(tmp_path, monkeypatch):
    """made("altbau") -> a Room on disk as `roomtwin new` leaves it, too large or small by what the hints get wrong. No pictures. unit = 1 true metre."""
    from roomtwin.capture import overlay
    monkeypatch.setattr(overlay, "shell_overlays", lambda room: (room.root / "private/checks/walls_all.jpg").write_text("x"))

    def make(name, assumed=(), unseen=()):
        J, V = invented(name) if name != "demo" else (spec.load(ROOT / "rooms/demo/room.json"), demo_views())
        c = sc.combine(hints_for(SEEN[name])); k = c["metres_per_unit"]; r = Room(tmp_path / name)
        for d in (r.images, r.recon, r.mono, r.depth, r.root / "private/checks"):
            d.mkdir(parents=True)
        room = {**J["room"], "openings": [{**o, "source": "fit"} for o in J["room"]["openings"] if o["kind"] == "window"]}
        J = size.scale_scene({"schema": spec.SCHEMA, "units": "m", "up": "y", "room": room, "objects": [], "lights": [], "phone": {}}, k); spec.save(J, r.room_json)
        (r.root / "true.json").write_text(json.dumps(k))
        W = [dict(index=w["i"], length_m=w["L"], d3=1.0 * k, n3=[w["n"][0], 0, w["n"][1]], **({"assumed": True} if w["i"] in unseen else {})) for w in spec.walls(J)]
        r.shell_path.write_text(json.dumps(dict(H=J["room"]["height"], polygon_xz=J["room"]["polygon_xz"], walls=W, assumed=list(assumed), floor_area_m2=10 * k * k, openings=[])))
        r.cams.write_text(json.dumps([dict(name=v.name, K=v.K.tolist(), R=v.R.tolist(), t=(v.t * k).tolist(), width=v.width, height=v.height, session=0) for v in V.values()]))
        r.transform.write_text(json.dumps(dict(scale=k, R=np.eye(3).tolist(), t=[k, 0, 0])))
        for v in V.values():
            np.savez_compressed(r.depth / f"{v.name}.npz", depth_m=np.full((4, 3), k, np.float32), t=v.t * k, R=v.R)
        np.savez_compressed(r.recon / "points.npz", xyz=np.full((5, 3), k, np.float32), rgb=np.zeros((5, 3), np.uint8))
        for f in (r.recon / "recon.npz", r.mono / "depths.npz", r.depth / "stats.json", r.root / "private/checks/walls_all.jpg"):
            f.write_text("{}")
        (r.images / "photos.json").write_text(json.dumps([dict(name=n, source=f"{n}.JPG", bytes=9, session=0) for n in V]))
        r.note(scale=c, known_later=[], unfinished=[])
        return r
    return make


def sizes_of(r):
    """How large every file says the room is, against the truth (1.0 = true size)."""
    T, first = r.scene(), r.views()[next(iter(r.views()))]
    n = r.root.name; J, V = invented(n) if n != "demo" else (spec.load(ROOT / "rooms/demo/room.json"), demo_views())
    P = lambda q: float(np.linalg.norm(np.ptp(np.array(q), 0))); true = P(J["room"]["polygon_xz"])
    with np.load(first.depth_path) as z, np.load(r.recon / "points.npz") as p:
        return dict(cams=float(np.linalg.norm(first.t) / np.linalg.norm(V[first.name].t)), depth=float(z["depth_m"][0, 0]), depth_t=float(np.linalg.norm(z["t"]) / np.linalg.norm(V[first.name].t)), points=float(p["xyz"][0, 0]),
                    transform=json.loads(r.transform.read_text())["scale"], shell=P(r.shell()["polygon_xz"]) / true, wall=r.shell()["walls"][0]["length_m"] / spec.walls(J)[0]["L"], area=(r.shell()["floor_area_m2"] / 10) ** .5,
                    room=P(T["room"]["polygon_xz"]) / true, report=r.report()["scale"]["metres_per_unit"])


def true_point(o, at):
    """Room position of a point given as fractions of the object's size."""
    w, h, d = spec.size_of(o)
    dx, dz = spec.yaw_xz(o.get("yaw_deg", 0), at[0] * w, at[2] * d)
    return np.array(o["pos"]) + [dx, at[1] * h, dz]


def true_at(kind, name):
    """`at` of a point, with the free coordinates filled in for the two kinds whose real shape we know (legs 3 % inside, plinth 4 %)."""
    at = T.KINDS[kind].points[name].at
    if kind == "desk" and name.startswith("foot_"):
        return (-.47 if name.endswith("left") else .47, 0, .47 if "front" in name else -.47)
    if kind == "wardrobe" and name.startswith("bottom_"):
        return (at[0], .04, at[2])
    return None if at is None or None in at else at


def perfect_answers(J, views, noise=0.0, seed=0, openings=False):
    """What a reader with perfect eyes (plus noise, sheet units) would write. Covered corners are given too."""
    rng, out = np.random.default_rng(seed), []
    for o in J["objects"]:
        if o["kind"] in ("cable", "mug"):
            continue
        K, boxes, points = T.KINDS[o["kind"]], {}, {}
        for n, v in views.items():
            named = {}
            for name, p in K.points.items():
                if (at := true_at(o["kind"], name)) is None:
                    continue
                px, z = v.project(true_point(o, at))
                if z[0] > .1 and v.in_frame(px, z)[0]:
                    named[name] = [round(float(q), 1) for q in px[0] / T.unit(v) + rng.normal(0, noise, 2)]
            if len(named) >= 3:
                xy = np.array(list(named.values()))
                w, h = (s / T.unit(v) for s in v.size)
                boxes[n] = [float(max(0, xy[:, 0].min() - 10)), float(max(0, xy[:, 1].min() - 10)), float(min(w, xy[:, 0].max() + 10)), float(min(h, xy[:, 1].max() + 10))]
                points[n] = named
        if boxes:
            out.append(dict(id=o["id"], kind=o["kind"], name=o.get("name", o["id"]), on=o.get("on") or ("wall" if o["kind"] in ("frame", "curtain") else "floor"), movable=False, tags=[], attrs={}, boxes=boxes, points=points))
    for q in J["room"]["openings"] if openings else ():
        (a, face), (b, _) = (spec.on_wall(J, q["wall"], q[s]) for s in ("s0", "s1")); boxes, points = {}, {}
        if np.cross([np.sin(np.radians(face)), 0, np.cos(np.radians(face))], np.subtract(b, a))[1] < 0:      # who looks at the wall from inside has s0 on the right
            a, b = b, a
        for n, v in views.items():
            named = {}
            for s, e in (("left", a), ("right", b)):
                for l, y in (("top", q["y1"]), ("bottom", q["y0"])):
                    px, z = v.project([e[0], y, e[2]])
                    if z[0] > .1 and v.in_frame(px, z)[0]:
                        named[f"{l}_{s}"] = [round(float(c), 1) for c in px[0] / T.unit(v) + rng.normal(0, noise, 2)]
            if len(named) >= 2:
                xy = np.array(list(named.values())); boxes[n], points[n] = [float(c) for c in (*np.maximum(xy.min(0) - 10, 0), *(xy.max(0) + 10))], named
        out.append(dict(id=q["kind"], kind=q["kind"], name=q["kind"], on="wall", movable=False, tags=[], attrs={}, boxes=boxes, points=points))
    ids = {o["id"] for o in out} | {"wall", "floor"}
    out = [o for o in out if o["on"] in ids]                # what stands on something without named corners (a mug) is left out
    return {"schema": T.SCHEMA, "read_by": "test", "objects": out}


@pytest.fixture(scope="session")
def demo():
    return spec.load(ROOT / "rooms/demo/room.json")


@pytest.fixture
def views():
    return demo_views()
