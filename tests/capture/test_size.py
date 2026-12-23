"""The size of the room: how sure it is, measured lengths, corrections by hand, and that a stop in the middle leaves nothing half done."""
import json
import os

import numpy as np
import pytest

from roomtwin import cli, spec
from roomtwin.capture import new as N, objects as O, scale as sc, size, tasks as T
from roomtwin.capture.rooms import Room
from tests.capture.conftest import SEEN, hints_for, invented, perfect_answers, sizes_of


# --------------------------------------------------------------------------------------------------- how sure

@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("name", SEEN)
def test_the_printed_range_holds_in_every_room_of_known_size(name, read):
    c = sc.combine(hints_for(SEEN[name], read)); e = sc.RANGE * c["sigma"]
    assert abs(c["metres_per_unit"] - 1) < e and .05 < e < (.09 if read else .14)         # wider where the guesses contradict each other
    assert not sc.is_known(c) and "9 times out of 10" in sc.describe(c) and "One length measured" in sc.describe(c)


def test_guesses_of_one_kind_are_not_independent():
    H = hints_for(SEEN["demo"], True)
    alone = [sc.combine([h])["sigma"] for h in H]
    assert sc.combine(H)["sigma"] > 1.25 * np.sum(np.array(alone) ** -2.) ** -.5
    apart = hints_for(dict(mast3r=1.3, moge=1.3, ceiling=3.0, door=2, desk=.7))
    assert sc.combine(apart)["sigma"] > 1.3 * sc.combine(hints_for(SEEN["demo"]))["sigma"]            # opinions that contradict each other: less certain


def test_a_standing_desk_does_not_shrink_the_room():
    q = {**SEEN["demo"], "desk": 1.08}
    c = sc.combine(hints_for(q, True))
    assert c["left_out"] == ["desk"] and c["metres_per_unit"] == pytest.approx(sc.combine(hints_for(q, True)[:4])["metres_per_unit"]) and "LEFT OUT" in sc.describe(c)


# --------------------------------------------------------------------------------------------------- measured lengths

def test_width_of_an_l_shaped_room_is_the_longest_way_across(made):
    r = made("altbau"); k = sizes_of(r)["room"]
    assert size.room_length(r, "room length")[0] == pytest.approx(4.6 * k) and size.room_length(r, "room width")[0] == pytest.approx(4.0 * k)
    size.apply_known(r, [("room width", 4.0)])
    assert all(v == pytest.approx(1, abs=1e-4) for v in sizes_of(r).values()), sizes_of(r)
    assert sc.is_known(r.report()["scale"]) and r.report()["given"] == {"room width": 4.0}


def test_a_length_that_contradicts_everything_is_refused_and_can_be_forced(made):
    r = made("altbau"); before = sizes_of(r)
    with pytest.raises(size.Doubtful, match="Nothing was changed(.|\n)*--sure"):
        size.apply_known(r, [("ceiling", 4.8)])
    assert sizes_of(r) == before and not sc.is_known(r.report()["scale"])
    size.apply_known(r, [("ceiling", 4.8)], sure=True)
    assert sizes_of(r)["room"] == pytest.approx(4.8 / 3.1, rel=1e-4) and "Check the number" in r.report()["scale"]["warning"] and "WARNING" in N.summary(r)


def test_a_second_length_is_averaged_and_the_same_name_replaces(made, capsys):
    r = made("tiny"); size.apply_known(r, [("ceiling", 2.35)]); size.apply_known(r, [("room length", 2.65)])            # the second one is 2 % too long
    known = [h["name"] for h in r.report()["scale"]["hints"] if h["name"].startswith("known")]
    assert known == ["known ceiling", "known room length"] and 1.005 < sizes_of(r)["room"] < 1.015
    size.apply_known(r, [("room length", 2.60)])
    assert sizes_of(r)["room"] == pytest.approx(1, abs=1e-4)
    size.apply_known(r, [("room length", 2.80)])                                                  # 8 % too long: say which two do not fit
    assert '"ceiling" and "room length" contradict each other by 7 %' in r.report()["scale"]["warning"]
    size.forget(r, "room length"); assert sizes_of(r)["room"] == pytest.approx(1, abs=1e-4)
    size.forget(r, "ceiling"); assert sizes_of(r)["room"] == pytest.approx(sc.combine(hints_for(SEEN["tiny"]))["metres_per_unit"], rel=1e-4)
    with pytest.raises(SystemExit, match="no known length"):
        size.forget(r, "ceiling")


def test_what_no_photo_shows_is_no_measure(made, capsys):
    r = made("tiny", assumed=["ceiling", "wall at the high end of a"], unseen=[1]); k = sizes_of(r)["room"]
    size.apply_known(r, [("ceiling", 2.35)])
    assert r.scene()["room"]["height"] == 2.35 and sizes_of(r)["room"] == pytest.approx(k) and not sc.is_known(r.report()["scale"])
    with pytest.raises(SystemExit, match="wall 1 is in no photo"):
        size.apply_known(r, [("room width", 2.0)])
    with pytest.raises(SystemExit, match="no photo shows where wall 0 ends"):
        size.apply_known(r, [("wall 0", 2.0)])
    size.apply_known(r, [("room length", 2.6)])                                                   # walls 0 and 2 were seen
    assert sizes_of(r)["room"] == pytest.approx(1, abs=1e-4) and r.scene()["room"]["height"] == 2.35


def test_names_are_checked_before_anything_runs(made, capsys):
    for text, near in (("celing=2.6", "ceiling"), ("desk widht=1.2", "desk width"), ("rom length=4", "room length")):
        with pytest.raises(SystemExit, match=f'Did you mean "{near}"'):
            size.check_name(sc.parse_known(text)[0])
    for good in ("desk width", "bookshelf height", "wall 3", "office chair height", "desk 2 width", "door width"):
        size.check_name(good)
    assert sc.parse_known("ceiling height=2.6")[0] == "ceiling"
    r = made("tiny"); size.apply_known(r, [("desk width", 1.2)])
    assert "noted and will be used once its corners are read" in capsys.readouterr().out and r.report()["known_later"] == [["desk width", 1.2]] and "Noted, not used yet: desk width" in N.summary(r)


def test_guesses_never_print_less_than_five_percent():
    """On room1 a recognised laptop brought the guess to 4 %; only a tape measure may do that."""
    H = [sc.Hint(f"size of thing {i}", 1.0, .02) for i in range(9)] + hints_for(SEEN["room1"], True); c = sc.combine(H)
    assert 2 * c["sigma"] >= .05 and "within +-5 %" in sc.describe(c)
    assert 2 * sc.combine([*H, sc.Hint("known ceiling", 1.0, .007)])["sigma"] < .02


@pytest.mark.parametrize("name", ["altbau", "tiny"])
def test_corners_of_door_and_desk_sharpen_the_size_and_a_noted_length_decides_it(made, name, capsys):
    r = made(name); J, V = invented(name); A = perfect_answers(J, V, noise=1.0, openings=True); err, _ = T.check(A, V, scene=J); assert not err, err[:2]
    before = sizes_of(r)["room"]; r.answers_path.write_text(json.dumps(A)); O.refine_scale(r, A)
    c, k = r.report()["scale"], sizes_of(r); assert max(k.values()) - min(k.values()) < 1e-3
    assert {"door", "desk"} <= {h["name"] for h in c["hints"]} and abs(k["room"] - 1) < abs(before - 1) and abs(k["room"] - 1) < 2 * c["sigma"] < .09
    O.refine_scale(r, A); assert sizes_of(r)["room"] == pytest.approx(k["room"], rel=1e-5) and "by +0.0 %" in capsys.readouterr().out        # again: nothing more to correct
    size.apply_known(r, [("desk width", 1.4 if name == "altbau" else 1.2)], lambda w: size.measured(A, r.views(), w))
    assert sizes_of(r)["room"] == pytest.approx(1, abs=.01) and sc.is_known(r.report()["scale"])


# --------------------------------------------------------------------------------------------------- all or nothing

def furnish(r):
    """A fitted door, a desk, a shot and a person, as after `roomtwin objects` and `shots`."""
    J = r.scene(); k = sizes_of(r)["room"]
    J["room"]["openings"].append(dict(wall=4 if len(J["room"]["polygon_xz"]) > 4 else 2, kind="door", s0=.25 * k, s1=1.0 * k, y0=0, y1=1.95 * k, source="fit"))
    J["objects"] = [dict(id="desk", kind="desk", pos=[.3, 0, .2], yaw_deg=10, size=[1.2, .72, .6], pedestal=dict(side="left", w=.4, inset=[.04, .03]), drawers=3, evidence=dict(px=1.5, moved_cm=2))]
    J["lights"] = [dict(id="lamp", kind="lamp", pos=[.3, .72, .2], lumens=350, cct=2700, points=[[1, 2, 3]])]
    J["subject"] = dict(pos=[.5, 0, .5], height=1.75); J["shots"] = [dict(name="a", pos=[1, 1.5, 1], look_at=[0, 1, 0], lens="1x", score=70, subject=dict(pos=[.5, 0, .5], height=1.75))]
    spec.save(J, r.room_json); return J


def test_correcting_the_size_keeps_doors_furniture_and_walls_moved_by_hand(made):
    r = made("altbau"); furnish(r)
    assert cli.main(["wall", str(r.root), "0", "--move", "0.3"]) == 0                             # as the skill says: by eye, then the ruler
    J = r.scene(); assert cli.main(["scale", str(r.root), "--known", "ceiling=3.10"]) == 0
    K = r.scene(); k = r.scene()["room"]["height"] / J["room"]["height"]
    assert K["room"]["height"] == pytest.approx(3.10) and np.allclose(K["room"]["polygon_xz"], np.array(J["room"]["polygon_xz"]) * k)
    assert [o["kind"] for o in K["room"]["openings"]] == ["window", "door"] and K["room"]["openings"][1]["s1"] == pytest.approx(J["room"]["openings"][1]["s1"] * k)
    a, b = J["objects"][0], K["objects"][0]
    assert b["size"][0] == pytest.approx(1.2 * k) and b["pedestal"] == dict(side="left", w=pytest.approx(.4 * k), inset=[pytest.approx(.04 * k), pytest.approx(.03 * k)])
    assert (b["yaw_deg"], b["drawers"], b["evidence"]) == (a["yaw_deg"], a["drawers"], a["evidence"]) and K["lights"][0]["lumens"] == 350
    for q in (K["subject"], K["shots"][0]["subject"]):
        assert q["height"] == 1.75 and q["pos"][0] == pytest.approx(.5 * k)                       # people stand elsewhere but do not grow
    assert "wall 0 +30 cm" in N.summary(r)


@pytest.mark.parametrize("stop", range(0, 60, 4))
def test_a_stop_at_any_moment_leaves_one_size(made, monkeypatch, stop):
    r = made("tiny"); furnish(r); count = [0]; real = os.replace, np.savez_compressed

    def tick(f):
        def g(*a, **k):
            count[0] += 1
            if count[0] > stop:
                raise KeyboardInterrupt
            return f(*a, **k)
        return g
    monkeypatch.setattr(os, "replace", tick(real[0])); monkeypatch.setattr(np, "savez_compressed", tick(real[1]))
    try:
        size.apply_known(r, [("ceiling", 2.35)]); finished = True
    except KeyboardInterrupt:
        finished = False
    monkeypatch.setattr(os, "replace", real[0]); monkeypatch.setattr(np, "savez_compressed", real[1])
    r = Room(r.root); S = sizes_of(r)
    assert not list(r.root.rglob("*.next"))
    assert max(S.values()) - min(S.values()) < 1e-3, S                                            # all old or all new
    size.apply_known(r, [("ceiling", 2.35)])                                                      # and the same command again does it once
    assert all(v == pytest.approx(1, abs=1e-3) for v in sizes_of(r).values()) and r.scene()["room"]["height"] == pytest.approx(2.35)
    assert finished == (stop >= count[0]) or finished


def test_a_wall_moves_and_openings_stay_where_they_are():
    J, _ = invented("altbau"); at = lambda J, o, s: np.array(spec.on_wall(J, o["wall"], o[s])[0])
    for i in range(6):
        K = size.move_wall(J, i, .2); W, V = spec.walls(J), spec.walls(K)
        assert (V[i]["A"] - W[i]["A"]) @ W[i]["n"] == pytest.approx(-.2, abs=1e-3) and not spec.validate(K)
        for a, b in zip(J["room"]["openings"], K["room"]["openings"]):
            d = at(K, b, "s0") - at(J, a, "s0")
            assert np.linalg.norm(d) == pytest.approx(.2 if a["wall"] == i else 0, abs=2e-3)
    with pytest.raises(SystemExit, match="too far"):
        size.move_wall(J, 0, -2.7)


def test_only_lengths_of_the_evidence_grow():
    g = dict(H=2.5, floor_area_m2=10, walls=[dict(index=1, n3=[1, 0, 0], A3=[1, 0, 2], length_m=3, photo=dict(peak_zncc=.5, per_pair_offset_m={"a-b": .1}))],
             openings=[dict(s0=1, side_scans=dict(s0=dict(offset_m=.1, n_views=3)))])
    assert size.scale_shell(g, 2) == dict(H=5, floor_area_m2=40, walls=[dict(index=1, n3=[1, 0, 0], A3=[2, 0, 4], length_m=6, photo=dict(peak_zncc=.5, per_pair_offset_m={"a-b": .2}))],
                                          openings=[dict(s0=2, side_scans=dict(s0=dict(offset_m=.2, n_views=3)))])
