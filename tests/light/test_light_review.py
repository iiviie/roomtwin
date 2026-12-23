"""One test for each mistake an independent reviewer found in the first version of the advisor (and a few found while fixing them)."""
import copy, functools, math, os, pathlib, re, subprocess
import numpy as np, pytest
from roomtwin import light, spec
from roomtwin.light import words
from roomtwin.light.advise import Search, recipe, shown
from roomtwin.light.engine import UP, lux_on
from roomtwin.light.lamps import body, centre, tabletop
from roomtwin.light.score import Camera, sees_face, seen_side
from roomtwin.light.things import Thing

ROOT = pathlib.Path(__file__).parents[2]; DEMO = spec.by_hand(spec.load(ROOT / "rooms/demo/room.json")); DESK, REEL, WIDE = DEMO["shots"]; EVENING = {"lights": {"tube": {"on": True}, "lamp": {"on": True}, "monitor": {"on": True, "nits": 120}}}
advise = functools.lru_cache(None)(lambda i, when: light.advise(DEMO, DEMO["shots"][i], when)); total = lambda J, v, p=None: light.score_light(J, v, p)["total"]


@functools.lru_cache(None)
def no_ring():
    """The demo without its ring light: the advice for it ends in a purchase."""
    J = copy.deepcopy(DEMO); J["lights"] = [q for q in J["lights"] if q["id"] != "ring"]; J["light_presets"].pop("Warm key + cool back"); J["shots"][1]["preset"] = "Daylight"; return J


# ---- presets: what is not owned stays inside its preset, one click shows what was scored

def test_advice_changes_nothing_that_was_in_the_room():
    J = no_ring(); K = J
    for v in J["shots"][:2]: K = light.apply(K, light.advise(K, v, "night"))
    assert any("add" in p for p in K["light_presets"].values()) and K["lights"] == J["lights"] and K["objects"] == J["objects"] and K["shots"][:3] == J["shots"]
    for n in J["light_presets"]:
        assert K["light_presets"][n] == J["light_presets"][n] and spec.with_preset(K, n)["lights"] == spec.with_preset(J, n)["lights"]
        for v in J["shots"]: assert total(K, v, n) == total(J, v, n)


def test_each_shot_keeps_its_own_advice_and_new_advice_replaces_the_old():
    J = no_ring(); A, B = (light.advise(J, v, "night") for v in J["shots"][:2]); K = light.apply(light.apply(J, A), B); one = light.apply(J, A)["light_presets"]
    assert all(K["light_presets"][n] == p for n, p in one.items()) and len(K["light_presets"]) == len(J["light_presets"]) + len(A["ladder"]) + len(B["ladder"])
    assert light.apply(K, B) == K                                                                             # a second time: nothing doubled


@pytest.mark.parametrize("i,when", [(i, w) for i in range(3) for w in ("day", "night")])
def test_the_score_reads_a_preset_as_the_format_says(i, when):
    """spec.with_preset is what Blender and the viewer show: same lamps, places, sizes, brightness and screens as those that were scored."""
    J = light.apply(DEMO, advise(i, when)); lab = light.prepare(J)
    for n in J["light_presets"]:
        E, w = lab.applied(n); K = {o["id"]: o for o in spec.with_preset(J, n)["lights"] if o["on"]}; mine = {e["id"]: (e, x) for e, x in zip(E, w) if e["kind"] != "screen"}; assert set(K) == set(mine)
        for k, o in K.items():
            e, x = mine[k]; assert e["pos"] == o["pos"] and e.get("yaw_deg", 0) == o.get("yaw_deg", 0) and e.get("tilt_deg") == o.get("tilt_deg") and abs(x * e["lumens"] - o["lumens"]) < 1e-6 and ("size" not in o or [float(v) for v in o["size"]] == e["size"])
        nits = {o["id"]: spec.screen_in(o) for o in spec.with_preset(J, n)["objects"] if o["kind"] in ("monitor", "laptop")}; assert all(abs(x * e["white_nits"] - nits[e["id"]]) < 1e-6 for e, x in zip(E, w) if e["kind"] == "screen")


BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"); BLEND = pathlib.Path(os.environ.get("ROOMTWIN_BLEND", ROOT))      # a folder with roomtwin/blend in it


@pytest.mark.skipif(not os.path.exists(BLENDER) or not (BLEND / "roomtwin/blend/scene.py").exists(), reason="needs Blender and roomtwin/blend")
def test_one_click_in_blender_shows_what_was_scored(tmp_path):
    J = DEMO
    for i, w in ((0, "night"), (2, "day"), (1, "day")): J = light.apply(J, advise(i, w))
    f = tmp_path / "room.json"; spec.save(J, f)
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(ROOT / "tests/light/check_presets.py"), "--", str(f), str(BLEND)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ALL OK" in r.stdout, "\n".join(x for x in (r.stdout + r.stderr).splitlines() if "PRESET" in x or "Error" in x)[-3000:]


# ---- pictures without a face

AT_DESK = {**DEMO["subject"], "yaw_deg": 170}
NO_FACE = {"desk from above": (dict(pos=[-.35, 2., -1.3], look_at=[-.35, .74, -1.34], subject=AT_DESK), "desk"), "shelf": (dict(pos=[.4, 1.2, -.3], look_at=[1.02, 1., -1.55], subject=AT_DESK), "shelf"), "over the shoulder": (dict(pos=[.1, 1.6, .9], look_at=[-.4, .95, -1.4], subject=AT_DESK), "desk"),
           "from the side": (dict(pos=[1.2, 1.2, -.5], look_at=[-.25, 1.05, -.6], subject=AT_DESK), "desk"), "a mug, nobody there": (dict(pos=[.35, .95, -.75], look_at=[-.02, .8, -1.12], subject=None, hero="mug"), "mug"), "things on the desk": (dict(pos=[.3, 1.2, -.2], look_at=[-.3, .85, -1.3], hero="on:desk"), "desk")}


@pytest.mark.parametrize("name", NO_FACE)
def test_a_picture_without_a_face_gets_advice_about_the_thing(name):
    v, thing = NO_FACE[name]; v = {"aspect": "16:9", "preset": EVENING, **v}; J = copy.deepcopy(DEMO)
    if v["subject" if "subject" in v else "hero"] is None: J.pop("subject")
    A = light.advise(J, v, "night"); text = [A["verdict"], *A["now"]["why"], *A["now"]["fix"], *[t for r in A["ladder"] for t in r["what_to_do"] + r["why"]]]
    assert A["about"] == thing and re.match("Your face is not in this|The phone sees|Nobody is in this", A["verdict"]) and A["ladder"] and "view" not in A["ladder"][-1]
    assert not any(re.search(r"your (face|chair|eyes|hair)|behind you|to your|interview", t) for t in text[1:]), text
    assert any("lower edge" in t for t in text) == (name == "desk from above" and any(r["step"] in (2, 4) for r in A["ladder"]))
    assert light.luminance(J, [v])[0]["about"] == thing and light.score_light(J, v)["total"] == A["now"]["score"]
    assert abs(light.score_light(light.apply(J, A), v, list(light.apply(J, A)["light_presets"])[-1])["total"] - A["ladder"][-1]["score"]) <= 1.5


def test_a_face_counts_as_one_up_to_70_degrees_and_the_far_cheek_counts_less():
    lab = light.prepare(DEMO); s = {**DEMO["subject"], "pos": [0, 0, 0], "yaw_deg": 0}; h = lab.head(s); see = lambda a, look=0.: sees_face(h, Camera(h.pos + 1.4 * np.array([math.sin(math.radians(a)), 0, math.cos(math.radians(a))]), h.pos + [look, 0, 0]))
    assert see(0)[0] and see(60)[0] and see(-60)[0] and see(80)[2] == "side" and see(180)[2] == "away" and see(0, 3.)[2] == "out"
    w = [seen_side(h, Camera(h.pos + 1.4 * np.array([math.sin(math.radians(a)), 0, math.cos(math.radians(a))]), h.pos)) for a in (0, 60)]; assert np.allclose(w[0], 1 / 7, atol=.02) and w[1][1] > 5 * w[1][2]      # cheek_left, cheek_right
    lit = [light.score_light(DEMO, {"pos": list(h.pos + 1.4 * np.array([math.sin(math.radians(a)), 0, math.cos(math.radians(a))])), "look_at": list(h.pos), "subject": s}, {"lights": {"ring": {"on": True, "pos": [.9, 0, .7], "yaw_deg": 232}, "monitor": {"on": False}}})["lux"] for a in (50, -50)]
    assert lit[0] > 1.5 * lit[1]                                                                              # the same face and lamp: bright from the lamp's side, dark from the other


def test_only_a_look_past_the_phone_up_to_45_degrees_is_an_interview():
    lab = light.prepare(DEMO); r = np.random.default_rng(2)
    for _ in range(25):
        a = float(r.uniform(-69, 69)); s = {**DEMO["subject"], "pos": [-.2, 0, .1], "yaw_deg": float(r.uniform(0, 360))}; b = math.radians(s["yaw_deg"] + a); q = Search(lab, {"pos": [-.2 + 1.2 * math.sin(b), 1.25, .1 + 1.2 * math.cos(b)], "look_at": [-.2, 1.2, .1], "subject": s, "preset": EVENING})
        for c in q.seats():
            for t in [x[1] for x in recipe(q.now, c)] if c else []:
                m = re.search(r"look (\d+) degrees past it", t); assert not m or (int(m[1]) <= 45) == ("interview" in t) and int(m[1]) <= 70, t


def black_box(**lamp):
    """A desk in a room painted black: only direct light, which the closed forms know."""
    J = {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -2], [2, -2], [2, 2], [-2, 2]], "height": 2.6, **{k: {"color": "#000000"} for k in ("wall_mat", "floor_mat", "ceiling_mat")}}, "objects": [{"id": "desk", "kind": "desk", "pos": [0, 0, 0], "size": [1.4, .74, .7], "mat": {"kind": "laminate", "color": "#808080"}}], "lights": [lamp]}; return J


FROM_ABOVE = {"pos": [0, 2., .3], "look_at": [0, .74, 0], "subject": None}


def test_light_on_a_thing_against_closed_forms():
    J = black_box(id="a", kind="panel", pos=[.8, 1.6, 0], yaw_deg=-90, tilt_deg=45, size=[.3, .3], lumens=1500, cct=5000); lab = light.prepare(J); t, cam = lab.target(FROM_ABOVE); L = lab.lamps(lab.entries); S = t.stack(L); top = (t.tag == "desk") & (t.N[:, 1] > .9); assert top.sum() > 40 and t.name == "the desk"
    assert np.allclose(S["E"][0][top], lux_on(L[0], t.P[top], UP, lab.room), rtol=.04, atol=1.)
    # the lens is 1.26 m above the top and 0.3 m in front of the middle: a lamp 1.56 m above it and 0.37 m behind is mirrored in the middle, one low at the side is not
    at = lambda **q: light.score_light(J | {"lights": [{**J["lights"][0], **q}]}, FROM_ABOVE); bad, good = at(pos=[0, 2.3, -.37], yaw_deg=0, tilt_deg=80), at(pos=[1.6, 1.2, 0], tilt_deg=15); assert bad["facts"]["glare"] > .03 > 3 * good["facts"]["glare"] and any("mirrors in the desk" in x for x in bad["why"])


def test_bounced_light_is_not_read_from_inside_the_furniture():
    """The desk is several boxes and a laptop stands on it: a point beside the laptop or over the apron must not take the light of a patch nothing reaches. Cycles showed it."""
    lab = light.prepare(DEMO); t, _ = lab.target({"pos": [-.35, 2., -1.3], "look_at": [-.35, .74, -1.34], "subject": AT_DESK}); on = t.tag == "desk"
    assert lab.room.buried.sum() > 10 and on.sum() > 100 and not lab.room.buried[t.patch].any() and set(lab.room.tag[t.patch[on]]) == {"desk"}


def test_known_bad_light_on_a_desk_loses():
    lamp = dict(kind="panel", size=[.6, .6], lumens=2500, cct=5000, tilt_deg=40); left, right = dict(lamp, id="l", pos=[-1.1, 1.7, .1], yaw_deg=90), dict(lamp, id="r", pos=[1.1, 1.7, .1], yaw_deg=-90); on = {"lights": {"l": {"on": True}, "r": {"on": True}}}
    J = black_box(**left); J["room"].pop("wall_mat"); J["room"].pop("ceiling_mat"); K = lambda *q: {**J, "lights": list(q)}; good = light.score_light(K(left, right), FROM_ABOVE, on); assert good["total"] > 90
    mixed = light.score_light(K({**left, "name": "Desk lamp", "cct": 2700}, {**right, "name": "Tube light", "cct": 6000}), FROM_ABOVE, on); assert mixed["total"] < good["total"] - 5 and any("desk lamp is orange" in t for t in mixed["why"])
    near = light.score_light(K({**left, "pos": [-.75, 1., 0], "tilt_deg": 10, "size": [.1, .1], "lumens": 900}), FROM_ABOVE, on); assert near["total"] < good["total"] - 15 and any("uneven" in t for t in near["why"])
    dim = light.score_light(K({**left, "lumens": 60}), FROM_ABOVE, on); assert dim["total"] < 60 and any("lux" in t for t in dim["why"])


# ---- what the owner can do with their lamps

STRIP = [("size",), ("cct",), ("yaw_deg",), ("size", "cct", "yaw_deg", "tilt_deg", "name", "owned", "length")]


@pytest.mark.parametrize("keys", STRIP, ids=lambda k: "+".join(k))
def test_every_optional_field_may_be_missing(keys):
    J = copy.deepcopy(DEMO)
    for o in J["lights"] + J["objects"] * (len(keys) > 1):
        for k in keys: o.pop(k, None)
    assert spec.validate(J) == []
    for v in J["shots"]:
        for w in ("day", "night"): A = light.advise(J, v, w); spec.validate(light.apply(J, A)); assert A["verdict"]


def small_ring(**more):
    J = copy.deepcopy(DEMO); r = next(o for o in J["lights"] if o["id"] == "ring"); r.update({"name": "Small ring light", "pos": [.2, .74, -1.2], "size": [.2, .4, .2], "stands_on": "desk", **more}); return J


def test_a_ring_light_that_stands_on_a_desk_stays_on_furniture_at_its_own_height():
    for J in (small_ring(), small_ring(size=[.2, .4, .2], stands_on=None)):
        [o.pop("stands_on", None) for o in J["lights"] if o.get("stands_on") is None]; lab = light.prepare(J); assert tabletop(lab.by_id["ring"]); tops = {round(b[1] + b[4], 2) for b in spec.boxes(J)[0]}; n = 0
        for v in [*J["shots"][:2], {"pos": [.3, 1.15, -1.45], "look_at": [-.25, 1.2, -.5], "aspect": "16:9", "subject": {**AT_DESK, "yaw_deg": 150}}]:
            q = Search(lab, v, "night"); P = q.perches(q.now, lab.by_id["ring"]); n += len(P); assert all(round(e["pos"][1], 2) in tops and e["pos"][1] > .3 and e["size"] == lab.by_id["ring"]["size"] for e in P)
            for r in light.advise(J, v, "night")["ladder"]:
                p = r["preset"]["lights"].get("ring", {}); assert p.get("size", [.2, .4, .2]) == [.2, .4, .2] and p.get("pos", [0, 1, 0])[1] > .3 and not any("ring" in t and "above the floor" in t for t in r["what_to_do"])
        assert n
    assert not tabletop(DEMO["lights"][2])


def test_a_stand_goes_no_higher_than_it_can_and_a_guess_is_called_one():
    lab = light.prepare(DEMO); q = Search(lab, DESK, "night"); o = lab.by_id["ring"]; assert max(centre(e)[1] for e in q.stands(q.now, o)) <= 1.61
    H = [centre(e)[1] for e in q.stands(q.now, {**o, "height_range": [1.2, 1.3]})]; assert H and 1.19 <= min(H) and max(H) <= 1.31
    step = next(r for r in advise(0, "night")["ladder"] if r["step"] == 2); assert any("I assume its stand goes from 0.8 to 1.6 m" in t for t in step["what_to_do"])
    J = copy.deepcopy(DEMO); J["lights"][2]["height_range"] = [.6, 2.]; assert not any("I assume" in t for r in light.advise(J, DESK, "night")["ladder"] for t in r["what_to_do"])


def test_no_stand_between_the_feet():
    lab = light.prepare(DEMO); r = np.random.default_rng(5); n = 0
    for _ in range(12):
        s = {**DEMO["subject"], "pos": [float(r.uniform(-.4, .3)), 0, float(r.uniform(-.4, 0))], "yaw_deg": float(r.uniform(-40, 60))}; a = math.radians(s["yaw_deg"]); q = Search(lab, {"pos": [s["pos"][0] + 1.3 * math.sin(a), 1.25, s["pos"][2] + 1.3 * math.cos(a)], "look_at": [s["pos"][0], 1.2, s["pos"][2]], "aspect": "9:16", "subject": s}, "night")
        for e in q.stands(q.now, lab.by_id["ring"]):
            x, z = spec.yaw_xz(-s["yaw_deg"], e["pos"][0] - s["pos"][0], e["pos"][2] - s["pos"][2]); n += 1; assert math.hypot(max(abs(x) - .25, 0), max(-.25 - z, z - .65, 0)) > .3, (x, z)
    assert n > 100


def test_a_laptop_lid_mirrors_as_it_leans():
    """The lid leans back 15 degrees, so a level look at it goes up by 30: a lamp there shows, one at the height of the lens does not. Seen in Blender before the advice said it."""
    J = black_box(id="a", kind="panel", pos=[0, 2., 1.8], yaw_deg=180, size=[.2, .2], lumens=1000, cct=5000); J["objects"].append({"id": "laptop", "kind": "laptop", "pos": [0, .74, 0], "nits": 0}); s = next(e for e in light.prepare(J).entries if e["id"] == "laptop"); c = np.array(s["pos"]); cam = {"pos": (c + [0, 0, 1.]).tolist(), "look_at": c.tolist(), "subject": None}
    says = lambda up, open_deg: any("aptop shows" in t for t in light.advise({**J, "lights": [{**J["lights"][0], "on": True, "pos": [0, c[1] + 1.6 * math.tan(math.radians(up)), c[2] + 1.6]}], "objects": [J["objects"][0], {**J["objects"][1], "open_deg": open_deg}]}, cam, "night")["now"]["watch_out"])
    assert says(30, 105) and not says(12, 105) and not says(30, 90.01) and not says(48, 105)
    night = {r["title"]: r["watch_out"] for r in advise(0, "night")["ladder"]}; assert all(any("laptop shows the ring light" in t for t in night[k]) == (k in ("Switches only", "Turn the whole set-up", "One purchase")) for k in night)                       # as rendered


def test_an_abbreviation_keeps_its_capitals():
    assert words.the({"kind": "panel", "name": "LED panel"}) == "the LED panel" and words.the({"kind": "ring", "name": "Ring light"}) == "the ring light"


def test_a_lamp_that_is_on_is_turned_up_not_on():
    A = advise(1, "day"); lines = A["now"]["fix"] + [t for r in A["ladder"] for t in r["what_to_do"]]; assert any(t.startswith("Turn the ring light up, from 70% to full power.") for t in lines) and not any(re.match(r"Turn .*ring light.* on\.", t) for t in lines)


# ---- windows

def two_windows():
    J = copy.deepcopy(DEMO); J["objects"] = [o for o in J["objects"] if o["id"] not in ("poster", "poster2", "curtain_l", "curtain_r", "rod", "plant")] + [{"id": "cur", "kind": "curtain", "pos": [-1., .02, -1.62], "size": [.5, 2.3, .1]}]
    J["room"]["openings"].append({"wall": 0, "kind": "window", "s0": 1.2, "s1": 2.4, "y0": 1., "y1": 2.2}); J["lights"][-1]["name"] = "Left window"; J["lights"].append({"id": "window2", "name": "Back window", "kind": "window", "pos": [-.3, 1.6, -1.72], "yaw_deg": 0, "size": [1.15, 1.15], "lumens": 6000, "cct": 6500})
    J["light_presets"] = {"Day": {"lights": {"window": {"on": True}, "window2": {"on": True}}}}; J["start_preset"] = "Day"; return J, {"pos": [-1.3, 1.25, 1.], "look_at": [-.25, 1.15, -.42], "lens": "1x", "aspect": "16:9", "subject": {**DEMO["subject"], "yaw_deg": -35}}


def test_with_two_windows_the_one_behind_you_is_closed():
    J, v = two_windows(); A = light.advise(J, v, "day"); r = A["ladder"][0]; L = r["preset"]["lights"]
    assert r["step"] == 1 and r["title"] == "Close one curtain" and r["score"] > 90 and L["window2"]["lumens"] < 400 and L["window2"]["covered"] == "curtain" and L["window"]["lumens"] == 6000 and "covered" not in L["window"]
    assert any("curtain of the back window (behind you)" in t and "Leave the other window open" in t for t in r["what_to_do"]) and any("The back window (behind you)" in t for t in A["now"]["why"]) and "back window" in A["verdict"]


def test_by_day_facing_the_window_comes_first():
    t = advise(0, "day")["verdict"]; assert re.search(r"Turn the whole set-up \d+ degrees to your right, so that you face the window: \d+, no lamp needed", t) and "Or keep this background" in t and t.index("face the window") < t.index("keep this background")


def test_a_window_in_the_wall_is_daylight_even_when_no_lamp_says_so():
    J = copy.deepcopy(DEMO); J["lights"] = [o for o in J["lights"] if o["kind"] != "window"]; J["light_presets"] = {}; J.pop("start_preset"); [s.pop("preset") for s in J["shots"]]
    A = light.advise(J, DESK | {"preset": None}, "day"); K = light.apply(J, A); b = max(A["ladder"], key=lambda r: r["score"]); assert b["score"] > 95 and b["preset"]["add"][0]["kind"] == "window" and K["lights"] == J["lights"] and spec.validate(K) == []
    assert light.advise(J, DESK | {"preset": None})["when"] == "night" and [e["id"] for e in light.prepare(DEMO).entries].count("window") == 1 and "daylight" not in light.prepare(DEMO).by_id


def test_the_direction_of_a_view_may_come_as_angles_but_must_come():
    p = np.subtract(DESK["look_at"], DESK["pos"]); yaw, pitch = math.degrees(math.atan2(p[0], p[2])), math.degrees(math.asin(p[1] / np.linalg.norm(p))); v = {k: x for k, x in DESK.items() if k != "look_at"}
    assert total(DEMO, DESK, EVENING) == total(DEMO, {**v, "yaw": yaw, "pitch": pitch}, EVENING) == total(DEMO, {**v, "yaw_deg": yaw, "pitch_deg": pitch}, EVENING)
    with pytest.raises(ValueError, match="no direction"): light.score_light(DEMO, v)


# ---- how sure, and what is worth saying

def test_enough_is_only_said_when_it_holds_for_lamps_nobody_measured():
    seen = set()
    for i in range(3):
        for w in ("day", "night"):
            A = advise(i, w)
            for r in A["ladder"]:
                u = r["sure"]; assert u["score_range"][0] <= r["score"] <= u["score_range"][1] and ("drops below 85 if" in u["note"]) == (r["score"] >= 85 and u["good"] < .9)
            for r in A["ladder"]:
                if r["in_short"].lower() in A["verdict"].lower() and r["score"] >= 85 and "view" not in r: seen.add(r["sure"]["good"] >= .9); assert ("probably" in A["verdict"] or "only if" in A["verdict"]) == (r["sure"]["good"] < .9), A["verdict"]
    assert False in seen
    J = copy.deepcopy(DEMO)
    for o in J["lights"]: o["sigma_lumens"] = .05 * o["lumens"]
    A = light.advise(J, DESK, "night"); assert "that is enough" in A["verdict"] and "measured" not in A["verdict"]


def test_the_lamp_named_as_the_risk_is_the_one_that_decides():
    r = next(r for r in advise(0, "night")["ladder"] if r["score"] >= 85 and r["sure"]["good"] < .9 and "view" not in r); lm = float(re.search(r"ring light gives less than about (\d+) lumens", r["sure"]["note"])[1]); J = light.apply(DEMO, advise(0, "night")); n = f"1 Desk talk, night: {r['title']}"
    for f, good in ((1.15, True), (.8, False)):
        K = copy.deepcopy(J); p = K["light_presets"][n]; p["lights"]["ring"]["lumens"] *= f * lm / 1000
        for a in p.get("add", []): p["lights"][a["id"]]["lumens"] *= f * lm / 1000                             # what the sheet sends back comes from the ring light
        assert (total(K, DESK, n) >= 85) == good


def test_no_poor_step_beside_a_good_one_and_no_empty_sentence():
    r = np.random.default_rng(1); n = 0
    for k in range(40):
        x, z, yaw = float(r.uniform(-1.2, 1.)), float(r.uniform(-.6, .6)), float(r.uniform(0, 360)); a = math.radians(yaw + r.uniform(-60, 60)); d = float(r.uniform(1., 1.9)); c = [x + d * math.sin(a), 1.25, z + d * math.cos(a)]
        if not spec.inside(DEMO, c[0], c[2], .1): continue
        A = light.advise(DEMO, {"pos": c, "look_at": [x, 1.15, z], "aspect": ["16:9", "9:16"][k % 2], "subject": {**DEMO["subject"], "pos": [x, 0, z], "yaw_deg": yaw}, "preset": list(DEMO["light_presets"])[k % 3]}); S = [q["score"] for q in A["ladder"]]; n += 1; assert not S or min(S) >= 50 or max(S) < min(85, 2 * min(S)), S
        for t in [t for q in A["ladder"] for t in q["why"]]:
            m = re.match(r"What is behind you was (.*?)(?: than)? your face\. Now it is (.*?)(?: than)? it", t); assert not m or m[1] != m[2], t
    assert n > 15


def test_nothing_is_bought_once_the_light_is_good():
    for i, w in ((1, "day"), (1, "night")): assert max(q["step"] for q in advise(i, w)["ladder"]) < 4 and "do not need to buy" in advise(i, w)["verdict"]


def test_a_hung_sheet_is_never_in_the_picture():
    lab = light.prepare(DEMO); q = Search(lab, DESK, "night"); s = [c for c in (q.sheet(q.now), q.sheet(q.switches())) if c]; assert s and all(not shown(lab.room, b.cam, body(b.entries[-1])) for b in s)


def test_your_own_shadow_on_the_wall_costs_points():
    """A lamp beside the phone throws your shadow onto the wall next to you. It does not show when the lamp stands above the phone, when the wall is far behind you or black, or in a close picture where its edge is a wide blur."""
    def cast(gap=.7, az=40, wall="#EFE9DC", lens="0.5x", far=1.6):
        me = [0, 1.6, -2 + gap]; a = np.radians(az); J = {"units": "m", "room": {"polygon_xz": [[-3, -2], [3, -2], [3, 4], [-3, 4]], "height": 2.7, "wall_mat": {"kind": "plaster", "color": wall}}, "objects": [], "light_presets": {}, "shots": [],
            "lights": [{"id": "ring", "kind": "ring", "pos": [1.3 * np.sin(a), 0, me[2] + 1.3 * np.cos(a)], "size": [.45, 1.65, .45], "yaw_deg": 180 + az, "lumens": 2000, "cct": 4500, "on": True}]}
        v = {"name": "v", "pos": [0, 1.6, me[2] + far], "look_at": me, "lens": lens, "aspect": "16:9", "subject": {"pos": [0, 0, me[2]], "yaw_deg": 0, "pose": "standing", "height": 1.75}}
        b = Search(light.prepare(J), v, "night").now; return float(np.ravel(b.m["cast"])[0]), b.total
    (seen, low), (none, high) = cast(), cast(az=5); assert seen > .05 and none < .25 * seen and high > low
    assert cast(gap=3)[0] < .3 * seen and cast(wall="#0A0A0A")[0] < .01 and cast(lens="2x", far=1.2)[0] < .5 * seen
