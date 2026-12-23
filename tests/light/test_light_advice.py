"""Scores, advice and words: bad light loses, presets reproduce what was promised, stands stand where a stand can stand."""
import copy, functools, json, math, pathlib, re, time
import numpy as np, pytest
from roomtwin import light, spec
from roomtwin.light import words
from roomtwin.light.advise import Search, shown
from roomtwin.light.engine import rect_irradiance
from roomtwin.light.lamps import body
from roomtwin.light.score import Camera

ROOT = pathlib.Path(__file__).parents[2]; DEMO = spec.by_hand(spec.load(ROOT / "rooms/demo/room.json")); DESK, REEL, WIDE = DEMO["shots"]
SEAT = {"pos": [.3, 0, .1], "yaw_deg": 0, "pose": "seated", "height": 1.75, "seat_h": .47}
FRONT = {"pos": [.3, 1.3, 1.6], "look_at": [.3, 1.2, .1], "subject": SEAT}                          # facing the door wall, desk wall behind


def room(*lamps, **more):
    J = copy.deepcopy(DEMO); J["lights"] = [dict(l) for l in lamps]; J["light_presets"] = {}; J.pop("start_preset"); J["objects"] = [o for o in J["objects"] if o["id"] not in ("monitor", "laptop")]; J.update(more); return J


SOFT = {"id": "soft", "kind": "panel", "pos": [.95, 1.65, .95], "yaw_deg": 217, "tilt_deg": 20, "size": [.6, .6], "round": True, "lumens": 1500, "cct": 5000}
FURNITURE = [b for b, o in zip(*spec.boxes(DEMO)) if o in {o["id"] for o in DEMO["objects"] if o["kind"] in ("desk", "bed", "wardrobe", "shelf", "plant")}]
on = lambda *ids: {"lights": {i: {"on": True} for i in ids}}
advice = functools.lru_cache(None)(lambda shot, when: light.advise(DEMO, DEMO["shots"][shot], when))
total = lambda J, v, p: light.score_light(J, v, p)["total"]


def test_bad_light_loses():
    J = room(SOFT, {"id": "behind", "kind": "tube", "pos": [.3, 2.1, -1.67], "lumens": 1800, "cct": 5000}, {"id": "ceiling", "kind": "pendant", "pos": [.3, 2.6, .15], "size": [.3, .35, .3], "lumens": 1500, "cct": 5000})
    good, behind, above = (light.score_light(J, FRONT, on(i)) for i in ("soft", "behind", "ceiling"))
    assert good["total"] > 85 and behind["total"] < 30 and above["total"] < good["total"] - 25, (good["total"], behind["total"], above["total"])
    assert any("behind" in t for t in behind["why"]) and any("above" in t or "shadow" in t for t in above["why"])


def test_mixed_colours_lose_and_the_culprit_is_named():
    a = {"id": "cold", "name": "Tube", "kind": "panel", "pos": [1.1, 1.6, .9], "yaw_deg": 225, "size": [.5, .5], "lumens": 900, "cct": 6000}; b = {**a, "id": "warm", "name": "Desk lamp", "pos": [-.5, 1.6, .9], "yaw_deg": 135, "lumens": 700, "cct": 2700}
    J = room(a, b); same = room(a, {**b, "cct": 6000}); mixed = light.score_light(J, FRONT, on("cold", "warm"))
    assert mixed["total"] < total(same, FRONT, on("cold", "warm")) - 5 and any("desk lamp is orange" in t and "tube is bluish" in t for t in mixed["why"])


def test_window_behind_loses_against_window_in_front():
    s = {**SEAT, "pos": [-.4, 0, -.2]}; towards = {"pos": [-1.7, 1.3, .1], "look_at": [-.4, 1.2, -.2], "subject": {**s, "yaw_deg": -75}}; away = {"pos": [1.2, 1.3, -.2], "look_at": [-.4, 1.2, -.2], "subject": {**s, "yaw_deg": 90}}
    a, b = (light.score_light(DEMO, v, {"lights": {"window": {"on": True}, "monitor": {"on": False}}}) for v in (towards, away))
    assert a["total"] > 80 and b["total"] < 25 and any("window" in t for t in b["why"])


@pytest.mark.parametrize("change", ["lumens", "size", "distance"])
def test_more_or_closer_soft_light_never_lowers_the_level(change):
    last = -1
    for k in (.3, .5, .8, 1.2, 1.8, 2.5):
        p = dict(SOFT)
        if change == "lumens": p["lumens"] = 1500 * k
        if change == "size": p.update(size=[.4 * k, .4 * k], lumens=1500 * k ** 2)                    # same brightness of the cloth, more of it
        if change == "distance": d = np.array([.52, .3, .68]) / np.linalg.norm([.52, .3, .68]) * (2.4 - .7 * k); p["pos"] = [.3 + d[0], 1.28 + d[1], .1 + d[2]]
        t = light.score_light(room(p), FRONT, on("soft")); assert t["terms"]["level"] >= last - .005; last = t["terms"]["level"]


@pytest.mark.parametrize("shot,when", [(s, w) for s in (0, 1, 2) for w in ("day", "night")])
def test_each_step_is_a_preset_that_keeps_its_promise(shot, when):
    v = DEMO["shots"][shot]; A = advice(shot, when); J = light.apply(DEMO, A); names = [n for n in J["light_presets"] if n not in DEMO["light_presets"]]; own = {s["name"]: s for s in J["shots"] if s.get("by") == "light"}
    assert spec.validate(J) == [] and len(names) == len(A["ladder"]) > 0 and A["when"] == when
    best = A["now"]["score"]
    for n, r in zip(names, A["ladder"]):
        assert abs(light.score_light(J, r.get("view", v), n)["total"] - r["score"]) <= 1.5, n                      # what Blender shows is what was scored
        assert n.startswith(f"{v['name']}, {when}: ") and (n in own) == ("view" in r) and (n not in own or abs(light.score_light(J, own[n])["total"] - r["score"]) <= 1.5)      # a turned set-up is a shot of its own
        assert r["score"] - best >= 2 and r["what_to_do"] and r["why"]; best = best if r.get("changes_shot") else r["score"]
        assert r["preset"]["lights"].get("window", {"on": False})["on"] == (when == "day") and 2000 < r["preset"]["wb"] < 10000


def test_stands_are_not_in_furniture_nor_in_the_picture():
    lab = light.prepare(DEMO)
    for v in DEMO["shots"][:2]:
        q = Search(lab, v, "night"); S = q.stands(q.now, lab.by_id["ring"]); assert len(S) > 20
        for e in S:
            p = np.array(e["pos"]); assert spec.inside(DEMO, p[0], p[2], .1) and not any(abs(b[6] * (p[0] - b[0]) - b[7] * (p[2] - b[2])) < b[3] + .1 and abs(b[7] * (p[0] - b[0]) + b[6] * (p[2] - b[2])) < b[5] + .1 for b in FURNITURE)
            pole = np.c_[np.full(20, p[0]), np.linspace(.05, e["size"][1] + .1, 20), np.full(20, p[2])]; assert e["in_ring"] or not (q.now.cam.sees(pole, 1) & ~q.room.blocked(q.now.cam.pos, pole)[0]).sum() > 1


def test_unknown_lamps_are_named_and_measured_ones_are_not():
    step = advice(0, "night")["ladder"][2]; assert step["step"] == 2 and "ring" in step["sure"]["depends_on"] and "nobody measured" in step["sure"]["note"] and step["sure"]["good"] < .9
    J = copy.deepcopy(DEMO)
    for l in J["lights"]: l["sigma_lumens"] = .05 * l["lumens"]
    step = light.advise(J, REEL, "day")["ladder"][0]; assert step["sure"]["depends_on"] == [] and step["sure"]["better_than_previous"] > .95


def test_words_are_plain_and_complete():
    bad = re.compile(r"nan|inf\b|None|mired|stops|\bEV\b|candela|luminance|  |\{|\}", re.I)
    for v in range(3):
        for w in ("day", "night"):
            A = advice(v, w)
            for t in [A["verdict"], *A["now"]["why"], *A["now"]["fix"], *A["now"]["watch_out"], *[t for r in A["ladder"] for t in [*r["what_to_do"], *r["why"], *r["watch_out"], r["sure"]["note"]]]]:
                assert not bad.search(t) and t[0].isupper() and t.rstrip(")").endswith((".", "%", "→")), t
    assert words.num(1234) == "1200" and words.num(.347) == "0.35" and words.aside(60).endswith("(10 o'clock if you face 12)") and words.aside(-90).startswith("90 degrees to your right (3 o'clock")


def test_a_dark_room_and_a_room_with_one_lamp_still_get_an_answer():
    J = room(); A = light.advise(J, FRONT); r = A["ladder"][-1]; assert A["now"]["score"] < 10 and r["step"] == 4 and r["score"] > 85 and r["preset"]["add"][0]["id"] == "soft_light" and "buy" in A["verdict"].lower() + " ".join(r["what_to_do"]).lower()
    assert light.luminance(J, [FRONT])[0]["face_nits"] < .01 and light.score_light(J, FRONT)["total"] < 10
    B = light.advise(room({"id": "lamp", "kind": "lamp", "pos": [.4, .74, -1.4], "lumens": 400, "cct": 2700}), FRONT, buy=False); assert all(r["step"] < 4 for r in B["ladder"])


def test_no_window_no_day():
    J = room({**SOFT, "on": True}); J["room"]["openings"] = [o for o in J["room"]["openings"] if o["kind"] != "window"]; assert light.advise(J, FRONT)["when"] == "night"
    with pytest.raises(ValueError): light.advise(J, FRONT, "day")


def test_a_photo_of_a_white_sheet_measures_a_lamp():
    """The brightness of the sheet comes from the closed form of a glowing square, in a room painted black: no code shared with what is tested."""
    J = room({**SOFT, "round": False, "pos": [.3, 1.4, 1.2], "yaw_deg": 180, "tilt_deg": 0, "lumens": 999}); J["objects"] = []; R = J["room"]; R["wall_mats"] = {}; R["openings"] = []
    for k in ("wall_mat", "floor_mat", "ceiling_mat"): R[k] = {"color": "#000000"}
    true = 1730.; c = np.array([[0, 1.1, 1.2], [.6, 1.1, 1.2], [.6, 1.7, 1.2], [0, 1.7, 1.2]]); E = rect_irradiance(c, true / math.pi / .36, np.array([.3, 1.4, 0]), np.array([0, 0, 1.])); nits = .8 * E / math.pi
    N, t, iso = 1.6, 1 / 120, 125; Y = nits / (12.5 / .18 * N ** 2 / (t * iso)); assert 0 < Y < 1
    got = light.lumens_from_sheet(J, "soft", {"pos": [.3, 1.4, 0], "yaw_deg": 0, "size": [.1, .1]}, light.nits_from_pixels(np.full((9, 9), Y), N, t, iso)); assert abs(got["lumens"] / true - 1) < .06
    with pytest.raises(ValueError): light.lumens_from_sheet(J, "soft", {"pos": [.3, 1.4, 0], "yaw_deg": 180}, nits)           # white side turned away


def test_fast_enough_for_the_shot_search():
    r = np.random.default_rng(0); light.prepare(DEMO); V = [{"pos": [float(r.uniform(-1, 1.2)), 1.3, 1.5], "look_at": [-.25, 1.2, -.42], "subject": {**DEMO["subject"], "yaw_deg": float(r.uniform(-20, 40))}} for _ in range(100)]
    t = time.time(); L = light.luminance(DEMO, V, "Evening, existing lights"); dt = time.time() - t; assert len(L) == 100 and all(q["face_nits"] > 0 and q["back_nits"] > 0 for q in L) and dt < 6, dt
    t = time.time(); P = light.joint(DEMO, [{**v, "score": 50.} for v in V[:20]], "night", 4); assert len(P) == 4 and P[0]["score"] >= P[-1]["score"] and time.time() - t < 8
    s = light.surfaces(DEMO, "Daylight"); assert s["window"] > s["wall 1"] > 0 and {"desk", "floor", "ceiling", "wall 0"} <= set(s)


@pytest.mark.parametrize("when", ["day", "night"])
@pytest.mark.parametrize("i", range(3))
def test_no_lamp_stands_in_a_new_picture(i, when):
    """Seen in renders: after turning the whole set-up the ring light, switched off, stood right in front of the phone."""
    for q in light.advise(DEMO, DEMO["shots"][i], when)["ladder"]:
        cam = Camera.from_view(q.get("view", DEMO["shots"][i])); new = {e["id"]: e for e in q["new_lights"]}; room = light.prepare(DEMO).room
        for e in [*DEMO["lights"], *new.values()]:
            p = q["preset"]["lights"].get(e["id"], {})
            if e["kind"] in ("ring", "panel") and (q.get("changes_shot") or "pos" in p) and not p.get("hide"):
                assert not shown(room, cam, body({**e, **{k: p[k] for k in ("pos", "yaw_deg", "tilt_deg", "size") if k in p}})), (q["title"], e["id"])
            if q.get("changes_shot") and not p.get("on") and ("pos" in p or "hide" in p):
                assert any("or it stands in the picture" in x for x in q["what_to_do"])
