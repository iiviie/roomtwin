"""The light numbers themselves: against closed forms, against the research code on room 1's boxes, in turned and concave rooms."""
import copy, json, math, pathlib, subprocess, sys
import numpy as np, pytest
from roomtwin import spec
from roomtwin.light.engine import HEAD, REG, Head, Light, Room, features, line, lux_on, nearest_dir, rect, rect_irradiance, reflectance, ring
from roomtwin.light.lamps import Lab, direction, head_of, make, screens

ROOT = pathlib.Path(__file__).parents[2]; DEMO = json.load(open(ROOT / "rooms/demo/room.json"))
box = lambda lo, hi: [*(np.add(lo, hi) / 2), *(np.subtract(hi, lo) / 2), 1, 0]
SQUARE = [(0, 0), (4, 0), (4, 3), (0, 3)]


def setup():
    room = Room(SQUARE, 2.8, [box((3.5, 0, 0), (4, 1, 1))], [.3], None, .7, .3, .7, step=.5); return room, Head((2, 1.2, 1.5), (0, 0, 1), room)


def test_closed_form_matches_samples_and_light_adds_up():
    room, head = setup(); a = Light("a", rect((2, 1.5, 2.9), (0, 0, -1), .6, .4), 500, 5000, axis=(0, 0, -1))
    c = np.array([[1.7, 1.3, 2.9], [2.3, 1.3, 2.9], [2.3, 1.7, 2.9], [1.7, 1.7, 2.9]]); p, n = np.array([2, 1.2, 1.5]), np.array([0, 0, 1.])
    assert abs(rect_irradiance(c, 500 / np.pi / .24, p, n) / lux_on(a, p, n, room)[0] - 1) < .01
    b = Light("b", a.pos, 1000, 5000, axis=(0, 0, -1)); F = features([a, b], head, room); assert np.allclose(F["face"][1], 2 * F["face"][0], rtol=1e-6)


def test_ceiling_light_leaves_eyes_dark_and_room_conserves_light():
    room, head = setup(); top = Light("t", [[2, 2.7, 1.55]], 1000, 4000, axis=(0, -1, 0)); d = dict(zip(REG, features([top], head, room)["direct"][0]))
    assert d["eye_left"] < .05 * d["forehead"]
    B = room.bounce(np.ones(len(room.C)) * 1000 / room.A.sum())           # leaving = absorbed + ... : sum((1-rho)/rho * B * A) = lamp flux
    assert abs(((1 - room.rho) / room.rho * B * room.A).sum() / 1000 - 1) < .05


def test_same_numbers_as_the_research_code_on_room1_boxes():
    """Output of the research code at commit 34ddc34 for these boxes and lamps; that code agreed with Cycles to 0.04 stop."""
    B = [box((-2.80, 0, -1.80), (-1.658, 2.86, -.032)), box((-1.658, 0, -.98), (-1.22, 1.90, -.06)), box((-1.15, .74, -1.793), (.25, .78, -1.17)), box((-.45, .85, -1.78), (.15, 1.20, -1.75)), box((1.25, 0, -1.), (2.189, .15, 1.))]
    rm = Room([(-2.791, -1.793), (2.189, -1.793), (2.189, 1.333), (-2.791, 1.333)], 2.858, B, [.75, .05, .15, .05, .3], None, .75, .25, .75)
    rm.rho[(np.abs(rm.C[:, 0] + 2.791) < .01) & (rm.C[:, 1] < 2.48) & (rm.C[:, 2] > .08)] = .12; rm.solve(); assert len(rm.C) == 1263
    h = Head((-.5, 1.2, -.77), (0, 0, -1), rm); mon = Light("monitor", rect((-.15, 1.02, -1.74), (0, 0, 1), .60, .34, 6), np.pi * 250 * .204, 6500, axis=(0, 0, 1))
    lamp = Light("lamp", ring((-.89, 1.06, -1.65), (0, -1, 0), .065, 8), 300, 2700, axis=(0, -1, 0)); tube = Light("tube", line((-.19, 2.18, -1.74), (.89, 2.18, -1.74), 12), 1350, 5500, axis=(0, 0, 1), lobe="half")
    assert np.allclose(features([mon, lamp, tube], h, rm)["face"], [[32.24, 20.69, 44.29, 26.58, 43.58, 39.83, 37.59, 5.84, 2.17, 5.4, 3.11], [14.57, 21.08, 9.86, 19.76, 11.38, 16.25, 18.27, 3.87, 4.87, 1.96, 2.05],
                                                                    [106.87, 24.45, 71.58, 30.83, 84.28, 86.64, 24.66, 87.88, 21.02, 71.75, 28.96]], rtol=.002, atol=.01)


L_ROOM = {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -1], [-1, -1], [-1, -2], [2, -2], [2, 2], [-2, 2]], "height": 2.6, "wall_mat": {"color": "#e3ddd0"}, "floor_mat": {"color": "#b48c60"}, "ceiling_mat": {"color": "#efede7"},
                                          "openings": [{"wall": 4, "kind": "door", "s0": .3, "s1": 1.1, "y0": 0, "y1": 2.}]},
          "objects": [{"id": "desk", "kind": "desk", "pos": [.5, 0, -1.65], "size": [1.2, .75, .6]}, {"id": "screen", "kind": "monitor", "pos": [.5, .75, -1.75], "nits": 150, "tags": ["screen_on"]},
                      {"id": "bed", "kind": "bed", "pos": [1.4, 0, .9], "yaw_deg": 12}],
          "lights": [{"id": "tube", "kind": "tube", "pos": [.5, 2.1, -1.97], "lumens": 1500, "cct": 5500, "on": True}, {"id": "ring", "kind": "ring", "pos": [-.6, 0, .6], "yaw_deg": 130, "size": [.32, 1.4, .32], "lumens": 900, "cct": 4800, "on": False}],
          "subject": {"pos": [.4, 0, -.6], "yaw_deg": 200, "pose": "seated"}}


def turned(J, a):
    K = copy.deepcopy(J); t = lambda p: [*spec.yaw_xz(a, p[0], p[1])]; K["room"]["polygon_xz"] = [t(p) for p in J["room"]["polygon_xz"]]
    for o in K["objects"] + K["lights"] + [K["subject"]]:
        o["pos"][0], o["pos"][2] = t((o["pos"][0], o["pos"][2])); o["yaw_deg"] = o.get("yaw_deg", 0) + a
    return K


@pytest.mark.parametrize("a", [1.85, 37])
def test_turning_the_whole_room_changes_nothing(a):
    from roomtwin import light
    v = {"pos": [.2, 1.3, -1.5], "look_at": [.4, 1.2, -.6]}; K = turned(L_ROOM, a); w = {k: [spec.yaw_xz(a, p[0], p[2])[0], p[1], spec.yaw_xz(a, p[0], p[2])[1]] for k, p in v.items()}
    x, y = light.luminance(L_ROOM, [v])[0], light.luminance(K, [w])[0]
    assert abs(x["lux"] / y["lux"] - 1) < .02 and abs(x["bg_ev"] - y["bg_ev"]) < .1 and abs(x["light"] - y["light"]) < 2


def test_inner_corner_hides_a_lamp():
    R = Room.from_spec(L_ROOM); assert not R.convex
    assert R.blocked((-1.8, 1, -.8), (1.5, 1, -1.8))[0, 0] and not R.blocked((-1.8, 1, .5), (1.5, 1, .5))[0, 0]
    assert abs(R.A[R.tag == "floor"].sum() - (15 - 1.2 * .6 - 1.05 * 2.)) < 1.                                    # floor area of the L minus what stands on it


@pytest.mark.parametrize("o", DEMO["lights"] + [{"id": "p", "kind": "pendant", "pos": [0, 2.6, 0], "lumens": 800}, {"id": "q", "kind": "panel", "pos": [1, 1.5, 1], "yaw_deg": 200, "tilt_deg": 15, "size": [.6, .6], "round": True, "lumens": 2800},
                                                {"id": "f", "kind": "fairy", "pos": [0, 0, 0], "points": [[-1, 2, -1.6], [0, 1.9, -1.6], [1, 2, -1.6]], "lumens": 40}, {"id": "h", "kind": "fairy", "pos": [0, 0, 0], "lumens": 40, "heaps": [{"pos": [.5, .75, .3], "bulbs": 30}]},
                                                {"id": "s", "kind": "lamp", "style": "shade", "pos": [0, .8, 0], "lumens": 400}, {"id": "m", "kind": "lamp", "style": "mushroom", "pos": [0, .8, 0], "lumens": 400},
                                                {"id": "d", "kind": "pendant", "style": "shade", "pos": [0, 2.6, 0], "size": [.35, .7, .35], "lumens": 700}] + screens(DEMO), ids=lambda o: o["id"])
def test_every_kind_of_lamp_puts_its_lumens_into_the_room(o):
    R = _demo().room; L = make(o, R); R.respond([L]); assert .75 < L.landed < (2.1 if o["id"] == "laptop" else 1.3) and np.isfinite(L.B).all() and R.in_box(L.pos).sum() == 0 and spec.inside(DEMO, L.pos[:, 0], L.pos[:, 2]).all()


_lab = []


def _demo():
    if not _lab: _lab.append(Lab(DEMO))
    return _lab[0]


def test_lamps_point_where_room_json_says():
    ring_ = make(DEMO["lights"][2]); assert np.allclose(ring_.pos.mean(0)[1], 1.45, atol=.01) and ring_.axis[1] < 0            # tilt_deg > 0 looks down
    lamp = make(DEMO["lights"][1]); assert np.allclose(lamp.axis, [0, -1, 0], atol=1e-9)
    assert np.allclose(direction(90, 0), [1, 0, 0], atol=1e-9)
    p, yaw = head_of({"pos": [1, 0, 1], "yaw_deg": 90, "pose": "standing", "height": 1.75}); assert abs(p[1] - 1.64) < .01 and p[0] > 1


def test_fast_direction_lookup_is_exact():
    d = np.random.default_rng(0).normal(size=(20000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); D = HEAD["dirs"]; k = nearest_dir(d); best = (d @ D.T).max(1)
    assert np.mean(np.einsum("ij,ij->i", d, D[k]) < best - 1e-6) < .001


def test_reflectance():
    assert reflectance({"color": "#ffffff"}) == .9 and abs(reflectance({"color": "#bcbcbc"}) - .5) < .01 and reflectance({"kind": "glass"}) < .1 and reflectance(None, .4) == .4


def test_only_numpy_is_needed():
    """Blender's Python has numpy and nothing else of ours."""
    code = "import sys; import roomtwin.light; bad = [m for m in ('scipy', 'cv2', 'PIL', 'numba', 'torch', 'trimesh') if m in sys.modules]; sys.exit(str(bad) if bad else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
