"""Own colours from photos, tried on a small room painted here pixel by pixel: known colours, one warm lamp, a gain and a white balance that differ from photo to photo,
a phone's contrast curve. No renderer and no real photo needed. How large the errors are on full renders: docs/capture.md."""
import copy
import json
import numpy as np
import pytest
from PIL import Image

from roomtwin import spec
from roomtwin.fit import colours as K
from .conftest import camera

TRUE = {"wall 0": "#e2ddd0", "wall 1": "#e2ddd0", "wall 2": "#2f5f8f", "wall 3": "#e2ddd0", "floor": "#7d5a3c", "ceiling": "#eeeeea", ("box", "mat"): "#a83a2c", ("chest", "mat"): "#5c7f52", ("case", "mat"): "#232427"}
WARM, COLD = np.array([1.25, 1., .62]), np.array([.85, 1., 1.25])


def off(a, b): return float(np.linalg.norm(K.lab(a) - K.lab(K.unhex(b))))


def scene():
    box = lambda i, pos, size, kind="box": {"id": i, "kind": kind, "pos": pos, "size": size, "yaw_deg": 0.}
    return {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]], "height": 2.6},
            "objects": [box("box", [-.9, 0, -.9], [.7, .8, .6]), box("chest", [.9, 0, -1.1], [.9, 1., .5], "cabinet"), box("case", [.1, 0, -.2], [.6, .45, .4], "suitcase"), box("away", [0, 0, 1.4], [.2, .2, .1])],
            "lights": [{"id": "bulb", "kind": "pendant", "style": "bulb", "pos": [.2, 2.6, .2], "size": [.1, .5, .1], "on": True}]}


def shoot(J, folder, tints=(WARM,), true=TRUE, pattern=None, wash=1.):
    """Photos of the scene as a phone would write them. tints: colour of the lamp, one per visit."""
    rng = np.random.default_rng(3); V = {}; C = [((1.5, 1.6, 1.2), (-.6, .8, -1.)), ((-1.5, 1.5, 1.1), (.8, .8, -1.)), ((.2, 1.7, 1.35), (0, .5, -1.2)), ((-.3, 1.2, -.9), (1.9, 1.3, .9)), ((.6, 1.3, -.7), (-1.9, 1.2, .8)), ((1.2, 1.2, .9), (-.4, 2.5, -1.2))]
    ids = [o["id"] for o in J["objects"]]
    for i, (c, at) in enumerate(C):
        s = i % len(tints); v = camera(f"P{i}", c, at, s, f=2300.); d = K.rays(v, 480, 640); t, n, k, _ = K._shell(J, v.C, d); own = np.zeros(d.shape)
        for j in range(4): own[k == j] = K.unhex(true[f"wall {j}"])
        own[k == 4] = K.unhex(true["floor"]); own[k == 5] = K.unhex(true["ceiling"])
        for b, o in zip(*spec.boxes(J)):
            tt, nn = K._slabs(b, v.C, d); m = tt < t; t[m], n[m] = tt[m], nn[m]; own[m] = K.unhex(true.get((o, "mat"), "#888888"))
            if pattern and o == pattern[0]:
                X = v.C + t[..., None] * d; own[m & ((np.floor(X[..., 0] / .12) + np.floor(X[..., 1] / .12) + np.floor(X[..., 2] / .12)) % 2 > 0)] = K.unhex(pattern[1])
        X = v.C + t[..., None] * d; q = np.array([.2, 2.1, .2]) - X; r2 = (q ** 2).sum(-1); e = 1.2 * np.clip((q * n).sum(-1), 0, None) / np.sqrt(r2) / r2 + .35
        light = own * e[..., None] * tints[s] * np.exp(rng.normal(0, .35)) * np.exp(rng.normal(0, .12, 3)) * .45 * wash
        im = np.interp(np.log(np.maximum(light, 1e-4)), np.log(K.FILM[0]), K.FILM[1]) + rng.normal(0, .006, d.shape); p = folder / f"P{i}.png"; Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(p); v.path = p; V[v.name] = v
    return V


@pytest.fixture(scope="module")
def J0(): return scene()


@pytest.fixture(scope="module")
def shots(J0, tmp_path_factory): return shoot(J0, tmp_path_factory.mktemp("shots"))


@pytest.fixture(scope="module")
def found(J0, shots): return K.measure(J0, shots)


def test_picked_pixels_show_what_they_are_said_to_show(J0, shots):
    P = K.pick(J0, shots); assert {"wall 0", "floor", "ceiling", ("box", "mat"), ("case", "mat")} <= set(P.keys) and ("away", "mat") not in P.keys
    red = P.rgb[P.k == P.keys.index(("box", "mat"))]; assert (red[:, 0] > 1.3 * red[:, 2]).mean() > .99
    v = K.linear(P.rgb).max(1); assert v.max() < K.linear(250 / 255) and P.rgb.max(1).min() >= 5 / 255


def test_own_colours_come_back_without_the_light(J0, shots, found):
    P = K.pick(J0, shots); mine, naive = [], []
    for k, c in found.items(): mine.append(off(c.rgb, TRUE[k])); naive.append(off(K.linear(np.median(P.rgb[P.k == P.keys.index(k)], 0)), TRUE[k]))
    assert np.median(mine) < 8 and np.mean(mine) < .6 * np.mean(naive), (mine, naive)
    assert off(found["wall 2"].rgb, TRUE["wall 2"]) < 20          # one blue wall stays blue though walls are usually white


def test_every_visit_has_its_own_lamps(J0, tmp_path):
    c = K.measure(J0, shoot(J0, tmp_path, (WARM, COLD))); assert np.median([off(q.rgb, TRUE[k]) for k, q in c.items()]) < 10


def test_a_reader_helps_and_is_not_followed_blindly(J0, shots, found):
    J = copy.deepcopy(J0); J["objects"][0]["mat"] = {"color": "#a8402f"}; J["objects"][1]["mat"] = {"color": "#5c5fa0"}          # right; quite wrong
    c = K.measure(J, shots); assert off(c["box", "mat"].rgb, TRUE["box", "mat"]) < 14 and c["box", "mat"].sure > found["box", "mat"].sure
    assert off(c["chest", "mat"].rgb, TRUE["chest", "mat"]) < off(K.unhex("#5c5fa0"), TRUE["chest", "mat"])


def test_two_clear_colours(J0, tmp_path):
    J = copy.deepcopy(J0); J["objects"][0]["kind"] = "blob"; c = K.measure(J, shoot(J, tmp_path, pattern=("box", "#e8e4da")))["box", "mat"]
    assert len(c.more) == 1 and .3 < c.share < .75; a, b = sorted((c.rgb, c.more[0][0]), key=lambda x: x @ K.LUMA); assert a[0] > 2 * a[2] and b @ K.LUMA > 2.5 * (a @ K.LUMA)
    K.paint(J, {("box", "mat"): c}); assert set(J["objects"][0]["mat"]) >= {"color", "second", "share", "source", "confidence"}


def test_one_photo_no_photo_and_burnt_photos(J0, shots, tmp_path):
    one = dict([next(iter(shots.items()))]); c = K.measure(J0, one); assert c and all(np.isfinite(q.rgb).all() and 0 <= q.sure <= 1 for q in c.values())
    assert K.measure(J0, {}) == {} and K.measure(J0, shoot(J0, tmp_path, wash=1e4)) == {} and K.paint(copy.deepcopy(J0), {}) == {}


def colour(hexa, sure=.8, **kw): return K.Colour(K.unhex(hexa), sure, 3, kw.pop("pixels", 1000), kw.pop("more", []), 1., K.unhex(hexa), kw.pop("weave", None))


def test_what_is_certain_stays(J0):
    J = copy.deepcopy(J0); a, b, c, d = J["objects"]; a["mat"] = {"color": "#112233", "sure": True}; b["mat"] = {"color": "#808000", "kind": "paint"}
    done = K.paint(J, {("box", "mat"): colour("#e0e0e0"), ("chest", "mat"): colour("#6a6a20", .3), ("case", "mat"): colour("#3333aa", .02), ("away", "mat"): colour("#3333aa")})
    assert a["mat"] == {"color": "#112233", "sure": True} and "mat" not in c and d["mat"] == {"color": "#3333aa", "source": "photo", "confidence": .8}
    assert b["mat"] == {"kind": "paint", "color": "#6a6a20", "source": "photo", "confidence": .3, "reader": "#808000"} and list(done.values()) == ["kept", "measured", "kept", "measured"]


def test_what_a_reader_calls_white_does_not_turn_grey(J0, tmp_path):
    """Phones lift black things. What a reader calls black then looks three times too bright, and that must not make all white things in the room grey."""
    lifted = {**TRUE, ("case", "mat"): "#4a4a4c", ("chest", "mat"): "#4c4a48"}; J = copy.deepcopy(J0); R = J["room"]; R["wall_mat"], R["ceiling_mat"], R["wall_mats"], R["floor_mat"] = {"color": "#e4dfd4"}, {"color": "#ecebe8"}, {"2": {"color": "#2f5f8f"}}, {"color": "#33241a"}
    for o in J["objects"][1:3]: o["mat"] = {"color": "#121213"}
    c = K.measure(J, shoot(J, tmp_path, true=lifted)); assert off(c["ceiling"].rgb, TRUE["ceiling"]) < 5 and max(off(c[f"wall {i}"].rgb, TRUE[f"wall {i}"]) for i in (0, 1, 3)) < 7


def test_how_far_a_guess_is_trusted_depends_on_what_it_says(J0):
    J = copy.deepcopy(J0); J["objects"][0]["mat"], J["objects"][1]["mat"], J["objects"][2]["mat"] = "#eeeeec", "#b02020", "#101010"; J["objects"][3]["desc"] = "dark red"
    w, r, b, d = (K.opinions(J, [(i, "mat")])[i, "mat"] for i in ("box", "chest", "case", "away")); assert w[1] < .2 < .4 < b[1] and w[2] < .08 < .25 < r[2] < d[2]
    x = K.T3 @ np.log(r[0]); y = K.T3 @ np.log(K.unhex("#b02020")); assert x[1] == pytest.approx(K.PALER * y[1]) and x[0] == pytest.approx(y[0])          # pictures exaggerate tints


def test_one_photo_convinces_less_than_five():
    see = lambda n: K._doubt("floor", None, "floor", K.unhex("#8a6a4a"), 0., np.zeros(3), n)
    assert (see(1) > 1.5 * see(5)).all() and (see(2) < see(1)).all()


def test_one_slip_in_a_colour_or_a_lost_photo_costs_only_itself(J0, shots, tmp_path):
    J = copy.deepcopy(J0); a, b, c, d = J["objects"]; a["mat"], b["mat"], c["mat"], d["mat"] = "#a83", {"color": "dark green"}, {"color": "??"}, None; V = copy.deepcopy(shots); V["P1"].path = tmp_path / "gone.jpg"
    c = K.colour(J, V)[0]; assert len(c) >= 8 and a["mat"]["reader"] == "#aa8833" and b["mat"]["reader"] == K.WORDS["green"] and "reader" not in J["objects"][2]["mat"]


def test_a_corridor_without_a_known_lamp(J0, shots):
    for lights in ([], [{"id": "w", "kind": "window", "pos": [0, 1.5, -1.48], "size": [.5, 1.], "lumens": 500}]):
        J = {**J0, "lights": lights, "room": {"polygon_xz": [[-.28, -1.5], [.28, -1.5], [.28, 1.5], [-.28, 1.5]], "height": 2.6}}; assert all(np.isfinite(c.rgb).all() for c in K.measure(J, shots).values())


def test_a_lamp_of_unknown_style_may_shine_down_or_all_around(J0):
    """The furniture step never says which. Taken for a bare globe, a lamp with a metal shade lit the walls from a wrong side: a real run on an invented room had a chair 40 off."""
    from roomtwin.light.engine import Room
    n = lambda **kw: sum(l.id == "bulb" for l in K.sources({**J0, "lights": [{**{k: v for k, v in J0["lights"][0].items() if k != "style"}, **kw}]}, Room(J0["room"]["polygon_xz"], J0["room"]["height"])))
    assert n() == 2 and n(style="globe") == 1


def test_stripes_and_check_are_told_apart_and_measured(J0):
    rng = np.random.default_rng(1); q = np.c_[rng.uniform(-.5, .5, 4000), np.full(4000, .1), rng.uniform(-.9, .9, 4000)]; bed = {"id": "m", "kind": "mattress", "pos": [.4, 0, -.2], "size": [1., .12, 1.9], "yaw_deg": 30.}; y = np.radians(30)
    X = np.c_[np.cos(y) * q[:, 0] + np.sin(y) * q[:, 2], q[:, 1], -np.sin(y) * q[:, 0] + np.cos(y) * q[:, 2]] + bed["pos"]; N = np.tile([0., 1, 0], (4000, 1)); row = lambda v, w: np.floor(v / w).astype(int) % 2
    f = lambda n: K._weave(bed, X, N, np.where(rng.random(4000) < .1, 2, n)); a, b, c = f(row(q[:, 2] + .03, .11)), f(row(q[:, 0], .08)), f(np.where(row(q[:, 0], .06) == row(q[:, 2], .06), row(q[:, 0], .06), 2))
    assert a["along"] == "u" and a["unit_m"] == pytest.approx(.11, abs=.005) and b["along"] == "v" and b["unit_m"] == pytest.approx(.08, abs=.005) and set(c) == {"check_m"} and c["check_m"] == pytest.approx(.06, abs=.005) and f(rng.integers(0, 2, 4000)) is None
    with np.errstate(all="raise"): assert K._weave(bed, X, N, np.zeros(4000, int)) is None          # only one of its tones on top
    J = {**copy.deepcopy(J0), "objects": [bed]}; K.paint(J, {("m", "mat"): colour("#eeeeee", more=[(K.unhex("#803070"), .5)], weave=a)}); m = bed["mat"]; assert m["kind"] == "stripes" and m["along"] == "u" and [c for c, _ in m["bands"]] == ["#eeeeee", "#803070"]


def test_stripes_too_little_of_is_seen_stay_stripes():
    bed = lambda **kw: {"objects": [{"id": "bed", "kind": "bed", **kw}], "room": {}}; c = {("bed", "blanket"): colour("#f0f0f0", more=[(K.unhex("#702868"), .4)])}
    for J, kind in ((bed(blanket={"kind": "stripes", "color": "#eeeeee", "unit_m": .2, "along": "v"}), "stripes"), (bed(desc="white and purple striped cover"), "stripes"), (bed(desc="striped pillow", blanket={"kind": "fabric_check", "color": "#eeeeee"}), "fabric_check"), (bed(), "fabric_check")):
        told = J["objects"][0].get("blanket", {}); K.paint(J, c); m = J["objects"][0]["blanket"]; assert m["kind"] == kind and m.get("unit_m") == told.get("unit_m", .05 if kind == "stripes" else None) and ("bands" in m) == (kind == "stripes")


def test_boards_with_grain_look_like_the_measured_colour_on_average():
    m = K.material(K.unhex("#8a6242"), None, "laminate"); assert (K.unhex(m["color"]) * (1 - .42 * .55) == pytest.approx(K.unhex("#8a6242"), rel=.03)) and "contrast" not in m
    assert K.material(K.unhex("#e8e8e8"), None, "laminate") == {"color": "#e8e8e8", "contrast": 0}          # white boards have no grain
    assert K.material(K.unhex("#e8e8e8"), {"kind": "paint", "rough": .2}, "laminate") == {"kind": "paint", "rough": .2, "color": "#e8e8e8"}


def test_walls_share_a_paint_and_the_odd_one_gets_its_own(J0):
    J = copy.deepcopy(J0); J["room"]["wall_mat"] = {"kind": "plaster", "color": K.STOCK[0]}; c = {"wall 0": colour("#e4dfd4"), "wall 1": colour("#dcdad2"), "wall 2": colour("#2f5f8f", pixels=5000), "wall 3": colour("#e0ddd8")}
    K.paint(J, {**c, "wall 2": colour("#2f5f8f", pixels=500)}); R = J["room"]; assert set(R["wall_mats"]) == {"2"} and R["wall_mats"]["2"]["color"] == "#2f5f8f" and off(K.unhex(R["wall_mat"]["color"]), "#e0ddd4") < 3 and "reader" not in R["wall_mat"]
    K.paint(J, {k: colour("#e4dfd4") for k in c}); assert "wall_mats" not in J["room"]          # measured again, no longer odd


def test_a_second_run_gives_the_same_room(J0, shots):
    J = copy.deepcopy(J0); J["objects"][0]["mat"] = "#a8402f"; K.colour(J, shots); once = copy.deepcopy(J); K.colour(J, shots); assert J == once


def test_a_seat_of_the_same_colour_gets_no_cushion(J0):
    J = copy.deepcopy(J0); J["objects"] = [{"id": "c", "kind": "chair", "pos": [0, 0, 0], "size": [.45, .9, .5]}]; K.paint(J, {("c", "mat"): colour("#6b4a33"), ("c", "seat_mat"): colour("#735238")}); assert "seat_mat" not in J["objects"][0]
    K.paint(J, {("c", "mat"): colour("#6b4a33"), ("c", "seat_mat"): colour("#2f5f8f")}); assert J["objects"][0]["seat_mat"]["color"] == "#2f5f8f"


def test_colour_words():
    w = K.words("light wood top, black metal legs", "desk"); assert w["mat"] @ K.LUMA > .25 > .02 > w["leg_mat"] @ K.LUMA
    assert K.words("black wood", "wardrobe")["mat"] == pytest.approx(K.unhex(K.WORDS["black"])) and set(K.words("dark wood frame, blue and white checked blanket", "bed")) == {"wood", "blanket"} and K.words(None, "desk") == K.words("old", "desk") == {}


def test_the_furniture_step_goes_on_without_colours(J0, capsys):
    from roomtwin.capture import objects

    class Room:
        notes = {}
        def note(self, **kw): self.notes.update(kw)
    J = copy.deepcopy(J0); objects.colours(Room(), J, {"P0": object()}); assert J == J0 and "could not be measured" in capsys.readouterr().out
