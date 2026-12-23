"""Random furnished rooms as room.json dicts, for tests and for the comparison with brute force. Not anybody's real room."""
import math
import numpy as np
from roomtwin import spec


def make_room(seed, turn_deg=0.):
    """A room of 3.2-4.6 x 3.0-4.2 m, half of them with an alcove (concave), with bed, desk, chair, shelf, plant, pictures, lamps and clutter."""
    r = np.random.default_rng(seed); W, D, H = r.uniform(3.2, 4.6), r.uniform(3., 4.2), round(r.uniform(2.5, 2.9), 2); P = [[0, 0], [W, 0], [W, D], [0, D]]
    if r.random() < .5:                            # an alcove in the x = W side
        a, d = r.uniform(.9, 1.4), r.uniform(1.2, 1.7); P = [[0, 0], [W + a, 0], [W + a, d], [W, d], [W, D], [0, D]] if r.random() < .5 else [[0, 0], [W, 0], [W, D - d], [W + a, D - d], [W + a, D], [0, D]]
    J = {"schema": spec.SCHEMA, "note": f"random test room {seed}", "room": {"polygon_xz": [[round(float(v), 3) for v in p] for p in P], "height": H, "openings": [],
         "wall_mat": {"kind": "plaster", "color": ["#e3ddd0", "#d8dcd6", "#e9e6df", "#c9b9a6"][r.integers(4)]}, "floor_mat": {"kind": "wood_planks", "color": ["#b48c60", "#8a6a4a", "#a9a39a"][r.integers(3)]}},
         "objects": [], "lights": [], "light_presets": {}, "phone": {"lenses": {"0.5x": 14, "1x": 26, "2x": 52}, "video_crop": 1.1}}
    walls = spec.walls(J); taken = {w["i"]: [] for w in walls}; O = J["objects"]; boxes = []
    crosses = lambda b: any(abs(b[0] - q[0]) < (b[2] + q[2]) / 2 + .03 and abs(b[1] - q[1]) < (b[3] + q[3]) / 2 + .03 for q in boxes)

    def against(kind, size, y=0., floor=True, off=0., **k):
        """Put it with its back to a random wall where it fits."""
        for _ in range(80):
            w = walls[r.integers(len(walls))]; sw, _, sd = size
            if w["L"] < sw + .1: continue
            s = r.uniform(sw / 2 + .02, w["L"] - sw / 2 - .02); (x, _, z), yaw = spec.on_wall(J, w["i"], s, y, sd / 2 + .01 + off); b = (x, z, sd if abs(w["n"][0]) > .5 else sw, sw if abs(w["n"][0]) > .5 else sd)
            if floor and (crosses(b) or not all(spec.inside(J, x + i * (b[2] / 2 - .02), z + k * (b[3] / 2 - .02)) for i in (-1, 1) for k in (-1, 1))): continue
            if not floor and any(abs(s - q[0]) < (sw + q[1]) / 2 + .05 for q in taken[w["i"]]): continue
            if floor: boxes.append(b)
            if not floor or size[1] > 1.2: taken[w["i"]].append((s, sw))
            o = {"id": f"{kind}{len(O)}", "kind": kind, "pos": [round(x, 3), y, round(z, 3)], "yaw_deg": round(yaw, 2), "size": [round(float(v), 3) for v in size], **k}; O.append(o); return o, w, s
        return None, None, None
    # window and door first: they need free wall
    w = max(walls, key=lambda w: w["L"] * r.uniform(.6, 1)); a = r.uniform(.9, 1.4); s = r.uniform(.3, w["L"] - a - .3); J["room"]["openings"].append({"wall": w["i"], "kind": "window", "s0": round(s, 3), "s1": round(s + a, 3), "y0": .9, "y1": 2.1}); taken[w["i"]].append((s + a / 2, a))
    p, yaw = spec.on_wall(J, w["i"], s + a / 2, 1.5, .02); J["lights"].append({"id": "window", "kind": "window", "pos": [round(v, 3) for v in p], "yaw_deg": yaw, "size": [round(a, 3), 1.2], "lumens": 6000, "cct": 6500})
    d = next(v for v in sorted(walls, key=lambda _: r.random()) if v is not w and v["L"] > 1.4); s = r.uniform(.15, d["L"] - 1.); J["room"]["openings"].append({"wall": d["i"], "kind": "door", "s0": round(s, 3), "s1": round(s + .8, 3), "y0": 0, "y1": 2.}); taken[d["i"]].append((s + .4, .9))
    q = spec.on_wall(J, d["i"], s + .4, 0, .45)[0]; boxes.append((q[0], q[2], .9, .9))
    against("bed", (r.uniform(.9, 1.4), .8, 2.)); against("wardrobe", (r.uniform(1., 1.6), 2.1, .6))
    desk, w, _ = against("desk", (r.uniform(1., 1.4), .75, .6))
    if desk:
        dx, dz = spec.yaw_xz(desk["yaw_deg"], r.uniform(-.2, .2), -.12); O.append({"id": "monitor", "kind": "monitor", "pos": [round(desk["pos"][0] + dx, 3), .75, round(desk["pos"][2] + dz, 3)], "yaw_deg": desk["yaw_deg"], "nits": 120, "tags": ["screen_on"], "on": desk["id"]})
        dx, dz = spec.yaw_xz(desk["yaw_deg"], .42 * desk["size"][0] - .05, -.1); J["lights"].append({"id": "lamp", "kind": "lamp", "pos": [round(desk["pos"][0] + dx, 3), .75, round(desk["pos"][2] + dz, 3)], "yaw_deg": desk["yaw_deg"], "lumens": 350, "cct": 2700, "on": desk["id"]})
        dx, dz = spec.yaw_xz(desk["yaw_deg"], 0, .75); O.append({"id": "chair", "kind": "office_chair", "pos": [round(desk["pos"][0] + dx, 3), 0, round(desk["pos"][2] + dz, 3)], "yaw_deg": desk["yaw_deg"] + 180}); boxes.append((*[desk["pos"][0] + dx, desk["pos"][2] + dz], .6, .6))
    against("shelf", (r.uniform(.6, .9), 1.8, .3), tags=["books"]); against("cabinet", (r.uniform(.5, .9), .8, .45)); against("plant", (.4, r.uniform(.9, 1.4), .4), tags=["plant"])
    for n, (sw, sh) in (("a", (.6, .8)), ("b", (.4, .5))): against("frame", (sw, sh, .025), 1.3, False, -.005, tags=["frame"])
    w = walls[r.integers(len(walls))]; p, yaw = spec.on_wall(J, w["i"], w["L"] / 2, 2.25, .03); J["lights"].append({"id": "tube", "kind": "tube", "pos": [round(v, 3) for v in p], "yaw_deg": yaw, "length": 1.2, "lumens": 1800, "cct": 5000})
    for i in range(r.integers(3, 8)):              # things on the floor near the walls, any direction
        sw, sh, sd = r.uniform(.25, .5), r.uniform(.2, .8), r.uniform(.25, .5)
        for _ in range(40):
            x, z = r.uniform(.3, W - .3), r.uniform(.3, D - .3)
            if min(x, W - x, z, D - z) < .5 and not crosses((x, z, sw * 1.3, sd * 1.3)): boxes.append((x, z, sw * 1.3, sd * 1.3)); O.append({"id": f"item{i}", "kind": ["box", "suitcase", "clutter", "stool"][r.integers(4)], "pos": [round(x, 3), 0, round(z, 3)], "yaw_deg": round(r.uniform(0, 90), 1), "size": [round(v, 3) for v in (sw, sh, sd)]}); break
    J["light_presets"] = {"Daylight": {"lights": {"window": {"on": True}}}, "Evening": {"lights": {k["id"]: {"on": True} for k in J["lights"] if k["id"] != "window"}}}; J["start_preset"] = "Daylight" if r.random() < .5 else "Evening"
    return turned(J, turn_deg) if turn_deg else J


def turned(J, deg):
    """The same room turned about the vertical axis."""
    import copy
    K = copy.deepcopy(J); K["room"]["polygon_xz"] = [list(spec.yaw_xz(deg, *p)) for p in J["room"]["polygon_xz"]]
    for o in K["objects"] + K["lights"]:
        x, z = spec.yaw_xz(deg, o["pos"][0], o["pos"][2]); o["pos"] = [x, o["pos"][1], z]; o["yaw_deg"] = o.get("yaw_deg", 0.) + deg
        if "points" in o: o["points"] = [[*spec.yaw_xz(deg, p[0], p[2])][:1] + [p[1]] + [*spec.yaw_xz(deg, p[0], p[2])][1:] for p in o["points"]]
    return K
