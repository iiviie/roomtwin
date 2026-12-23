"""The numbers people see while they move things: one number for a view everywhere, quick enough, and the helper process behind the Blender panel."""
import copy, json, os, pathlib, subprocess, sys, time
import pytest
from roomtwin import direct, spec
from roomtwin.direct import rate

REPO = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def J(): return spec.load(REPO / "rooms/demo/room.json")


@pytest.mark.parametrize("room", ["demo", "room1"])
def test_the_plan_says_what_the_live_number_says(room):
    K = spec.load(REPO / "rooms" / room / "room.json"); L = [s for s in K["shots"] if s.get("by") == "direct"]; assert len(L) >= 12
    off = {s["name"]: (s["scores"], r["scores"]) for s in L for r in [rate(K, s)] if max(abs(r["scores"][k] - s["scores"][k]) for k in ("frame", "light")) > 1.1}; assert not off


def test_lists_begin_with_the_planned_shots(J):
    L = spec.in_order([{"name": "a"}, {"name": "b", "by": "direct"}, {"name": "c", "by": "me"}, {"name": "d", "by": "direct"}]); assert [s["name"] for s in L] == ["b", "d", "a", "c"]


def test_the_light_stays_quick_while_the_seated_person_moves(J):
    """The chair and what lies on it move along with the person: that must not make a new room for the light every time (that took 0.7 s a step)."""
    s = next(s for s in J["shots"] if s.get("subject") and s["subject"].get("pose") != "standing"); chair = next(o for o in J["objects"] if spec.is_seat(o)); ms = []; rate(J, s, 90)
    for i in range(6):
        K = copy.deepcopy(J); v = copy.deepcopy(s); v["subject"]["pos"][0] += .02 * i; next(o for o in K["objects"] if o["id"] == chair["id"])["pos"][0] = v["subject"]["pos"][0]
        t = time.perf_counter(); direct.rate(K, v, 90); ms.append(1000 * (time.perf_counter() - t))
    assert sorted(ms)[2] < 400, ms


def test_improve_leaves_alone_what_it_is_told_to(J):
    s = next(s for s in J["shots"] if s.get("by") == "direct" and s["group"] == "talk" and s["when"] == "night"); v = {**s, "pos": [s["pos"][0] + .3, s["pos"][1] + .15, s["pos"][2]]}
    a = direct.improve(J, v, "night", leave=("light", "clear")); assert not {c["kind"] for c in a["changes"]} & {"light", "clear"}
    if a["shots"]: p = a["light_presets"][a["shots"][0]["preset"]]["lights"]; was = J["light_presets"][s["preset"]]["lights"]; assert all(p[i]["on"] == was[i]["on"] for i in was if i in p)


def test_the_helper_answers_line_by_line(J):
    p = subprocess.Popen([sys.executable, "-m", "roomtwin.direct.helper"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}); s = J["shots"][0]

    def ask(**q): p.stdin.write(json.dumps(q) + "\n"); p.stdin.flush(); return json.loads(p.stdout.readline())
    try:
        a = ask(n=1, do="rate", room=J, view=s); assert a["n"] == 1 and abs(a["answer"]["score"] - rate(J, s)["score"]) < .11
        light = copy.deepcopy(J["light_presets"][s["preset"]]); [l.update(on=False) for l in light["lights"].values()]; b = ask(n=2, do="rate", view={**s, "preset": "now"}, light=light, fast=True); assert b["answer"]["scores"]["light"] < a["answer"]["scores"]["light"] - 20      # the room is remembered, the lamps are the ones sent along
        assert "cannot" in ask(n=3, do="dance", view=s)["error"]; assert "answer" in ask(n=4, do="rate", view=s)      # a bad question does not end it
    finally: p.kill()


def test_light_advice_is_judged_as_a_whole_picture(J):
    """Turning the whole set-up once put the phone behind the ring light: 85 points for the light, and a lamp in front of the lens."""
    for s in [s for s in J["shots"] if s.get("by") == "direct" and s["group"] == "talk" and s["when"] == "night"][:2]:
        v = {k: x for k, x in s.items() if k != "preset"}; a = direct.advise(J, v, "night"); assert a["ladder"] and a["now"]["points"] == rate(J, v)["score"]
        for r in a["ladder"]:
            q = rate({**J, "light_presets": {**J["light_presets"], "_": r["preset"]}}, {**v, **r.get("view", {}), "preset": "_", **({"moves": {}} if "view" in r else {})}); assert not q["rejected"] and abs(q["score"] - r["points"]) < .11 and r["points"] > a["now"]["points"]
