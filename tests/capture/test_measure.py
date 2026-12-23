"""Photo intake, floor and wall directions, scale arithmetic: small and synthetic."""
import datetime as dt
import json

import numpy as np
import pytest
from PIL import Image

from roomtwin import spec
from roomtwin.align import transform_cameras
from roomtwin.capture import new as N, photos as ph, scale as sc
from roomtwin.capture.frame import find_frame, rough_up, to_metric, turned_photos, without
from roomtwin.capture.known import marked_lengths
from roomtwin.images import load_photos
from roomtwin.views import load_views, scene_paths
from tests.capture.conftest import invented


# --------------------------------------------------------------------------------------------------- photos

def phone_photo(path, size=(400, 300), when=None, turned=False, f35=26):
    ex = Image.Exif(); sub = ex.get_ifd(0x8769)
    if turned:
        ex[274] = 6
    if when:
        sub[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    if f35:
        sub[41989] = f35
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)).save(path, exif=ex)


def test_ingest_orientation_lens_sessions(tmp_path):
    src = tmp_path / "in"; src.mkdir(); t = dt.datetime(2026, 5, 1, 10)
    phone_photo(src / "b.jpg", when=t, turned=True)
    phone_photo(src / "a.jpg", when=t + dt.timedelta(minutes=90))
    phone_photo(src / "c.JPG", when=t + dt.timedelta(minutes=3), size=(2000, 1130), f35=14)
    phone_photo(src / "d.jpg", when=None, f35=None)
    (src / "notes.txt").write_text("not a photo")
    said = []
    items = ph.ingest(src, tmp_path / "out", log=said.append)
    by = {i["name"]: i for i in items}
    assert by["d"]["f35_assumed"] and by["d"]["f35"] == 26
    assert (by["b"]["width"], by["b"]["height"]) == (300, 400) and by["b"]["session"] == by["c"]["session"] == 0 and by["a"]["session"] == 1
    assert by["b"]["f_px"] == pytest.approx(26 / 43.2666 * 500, rel=1e-4)
    assert by["c"]["height"] < 1130 and round(512 * by["c"]["height"] / 2000) % 16 == 0            # what MASt3R's loader needs
    assert any("no lens information" in s for s in said)
    P = {p.name: p for p in load_photos(tmp_path / "out")}
    assert P["b"].load_rgb().shape == (400, 300, 3) and P["b"].K[0, 0] == by["b"]["f_px"] and P["c"].load_rgb().shape[0] == by["c"]["height"]


@pytest.mark.parametrize("angle", [0, 25, 90, 130])
def test_a_shaken_photo_is_noticed_whatever_it_shows(tmp_path, angle):
    """Few or many edges, a soft lampshade in it: only the shake counts."""
    import cv2
    rng = np.random.default_rng(angle)
    for busy in (6, 60):
        a = np.full((1600, 1200), 205, np.uint8)
        for _ in range(busy):
            box = cv2.boxPoints((tuple(map(float, rng.uniform(100, 1100, 2))), tuple(map(float, rng.uniform(60, 500, 2))), float(rng.uniform(0, 90)))).astype(int)
            cv2.fillPoly(a, [box], int(rng.integers(20, 240)))
        lamp = np.zeros_like(a); cv2.circle(lamp, (800, 1350), 130, 255, -1); w = cv2.GaussianBlur(lamp, (0, 0), 14) / 255.; a = a * (1 - w) + 250 * w
        t = np.radians(angle); K = np.zeros((21, 21)); [K.__setitem__((round(10 + s * np.sin(t)), round(10 + s * np.cos(t))), 1) for s in np.linspace(-8.5, 8.5, 90)]
        seen = lambda a: (Image.fromarray(np.clip(a + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)).save(tmp_path / "a.jpg", quality=92), ph.sharpness(tmp_path / "a.jpg"))[1]
        assert seen(cv2.GaussianBlur(a, (0, 0), .7)) > ph.BLURRED > seen(cv2.filter2D(a, -1, K / K.sum()))
    Image.new("L", (800, 600), 220).save(tmp_path / "b.jpg"); assert ph.sharpness(tmp_path / "b.jpg") == float("inf")       # a bare wall: nothing to say


def test_too_few_photos_and_missing_folder(tmp_path):
    with pytest.raises(SystemExit, match="at least 3"):
        ph.ingest(tmp_path, tmp_path / "o")
    with pytest.raises(SystemExit, match="not a folder"):
        ph.ingest(tmp_path / "nope", tmp_path / "o")


def test_sessions_follow_time_not_names():
    t = lambda m: dt.datetime(2026, 1, 1) + dt.timedelta(minutes=m)
    assert ph.split_sessions([t(0), t(100), t(5), None, t(103)]) == [0, 1, 0, 0, 1]
    assert ph.split_sessions([None, None]) == [0, 0]


# --------------------------------------------------------------------------------------------------- frame

def room_cloud(J, n=120_000, noise=.006, seed=0):
    """Points on the walls, floor, ceiling and furniture boxes of a room."""
    rng = np.random.default_rng(seed); H = J["room"]["height"]; P = np.array(J["room"]["polygon_xz"]); lo, hi = P.min(0), P.max(0)
    u = lambda k: rng.uniform(size=k)
    out = [np.c_[lo[0] + u(n // 5) * (hi - lo)[0], np.zeros(n // 5), lo[1] + u(n // 5) * (hi - lo)[1]]]
    out.append(np.c_[lo[0] + u(n // 8) * (hi - lo)[0], np.full(n // 8, H), lo[1] + u(n // 8) * (hi - lo)[1]])
    for w in spec.walls(J):
        s = u(n // 10) * w["L"]; q = w["A"] + s[:, None] * w["u"]; out.append(np.c_[q[:, 0], u(n // 10) * H, q[:, 1]])
    B, _ = spec.boxes(J)
    for b in B:
        k = max(60, int(n * .3 / len(B))); q = rng.uniform(-1, 1, (k, 3)); a = rng.integers(0, 3, k); q[np.arange(k), a] = np.sign(q[np.arange(k), a]); q *= b[3:6]
        out.append(np.c_[b[0] + b[6] * q[:, 0] + b[7] * q[:, 2], b[1] + q[:, 1], b[2] - b[7] * q[:, 0] + b[6] * q[:, 2]])
    X = np.concatenate(out); X = X[X[:, 1] > -.001]
    return X + rng.normal(0, noise, X.shape)


def random_rotation(rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return q * np.sign(np.linalg.det(q))


@pytest.fixture
def recon(demo, views):
    """The demo room in a random frame and unit, as a reconstruction would deliver it. -> rec, metres per unit"""
    rng = np.random.default_rng(3); k, Q, o = 1 / 1.27, random_rotation(rng), np.array([3., -2, 5])     # x_rec = k Q x + o
    R, t = transform_cameras(k, Q, o, [v.R for v in views.values()], [v.t for v in views.values()])
    V = list(views.values())
    return dict(points=k * room_cloud(demo) @ Q.T + o, R=R, t=t, names=np.array(list(views)), K=np.array([v.K for v in V]), width=np.array([v.width for v in V]),
                height=np.array([v.height for v in V])), 1.27, (Q, o)


def test_floor_up_and_walls_are_found_in_a_random_frame(recon):
    rec, s, (Q, o) = recon
    up = rough_up(rec["R"])
    assert np.degrees(np.arccos(up @ Q[:, 1])) < 3
    f = find_frame(rec, unit=1 / (s * 1.08))                         # with a scale guess that is 8 % off
    R, t = to_metric(f, s)
    M = R @ Q                                                       # demo room -> found frame
    assert np.degrees(np.arccos(M[1, 1])) < .1
    yaw = np.degrees(np.arctan2(M[0, 2], M[0, 0]))
    assert abs(yaw - 90 * round(yaw / 90)) < .3                     # walls along the axes
    floor = s * (R @ (np.array([.3, 0, .2]) @ Q.T / s + o)) + t
    assert abs(floor[1]) < .004


def test_scale_from_marked_points(recon, demo, views):
    rec, s, _ = recon
    ends = [[-1.1, .74, -1.0], [.4, .74, -1.0]]                      # front edge of the desk, 1.5 m
    seen = {}
    for n, v in views.items():
        px, z = v.project(ends)
        if v.in_frame(px, z).all():
            seen[n] = px.tolist()
    (_, u, m, _), = marked_lengths(rec, {"lengths": [{"name": "desk width", "metres": 1.5, "points": seen}]})
    assert m / u == pytest.approx(s, rel=1e-3)
    first = list(seen)[0]; bad = {**seen, first: [[seen[first][0][0] + 90, seen[first][0][1]], seen[first][1]]}
    with pytest.raises(SystemExit, match="does not fit between the photos"):
        marked_lengths(rec, {"lengths": [{"name": "desk width", "metres": 1.5, "points": bad}]})


# --------------------------------------------------------------------------------------------------- scale

def test_parse_known():
    assert sc.parse_known("desk width=1.22") == ("desk width", 1.22) and sc.parse_known("Ceiling = 260 cm") == ("ceiling", 2.6)
    assert sc.parse_known("wall 2=3,4m") == ("wall 2", 3.4)
    for bad in ("desk width", "desk width=wide", "desk width=122"):
        with pytest.raises(SystemExit):
            sc.parse_known(bad)


# --------------------------------------------------------------------------------------------------- rooms on disk

def test_views_of_a_new_room(tmp_path, views):
    r = tmp_path / "rooms" / "x"; r.mkdir(parents=True)
    (r / "cams.json").write_text(json.dumps([dict(name=n, K=v.K.tolist(), R=v.R.tolist(), t=v.t.tolist(), width=v.width, height=v.height, session=i % 2)
                                             for i, (n, v) in enumerate(views.items())]))
    V = load_views(r)
    assert list(V) == list(views) and V["IMG_4102"].session == 1 and np.allclose(V["IMG_4102"].C, views["IMG_4102"].C)
    assert V["IMG_4102"].depth_path == r.resolve() / "work/depth/IMG_4102.npz"


def test_room1_keeps_its_old_places():
    for name in ("room1", "rooms/room1"):
        p = scene_paths(name)
        assert p["legacy"] and p["cams"].parts[-4:] == ("outputs", "room1", "best", "cams.json") and p["name"] == "room1"


def test_photos_that_see_the_walls_turned_are_named():
    """An invented room with two pictures of the same print: MASt3R hung the two photos of the door on the wrong one, 18 degrees turned, and nothing said so."""
    J, V = invented("flat"); names = list(V); turn = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    A, B = (np.array(p) for p in J["room"]["polygon_xz"][:2]); x = np.r_[(B - A)[0], 0, (B - A)[1]] / np.linalg.norm(B - A); R = np.array([x, [0, 1, 0], np.cross(x, [0, 1, 0])])
    rng = np.random.default_rng(0); normals = {}
    for n, v in V.items():                                   # what a network says about single photos: two walls and the floor, 5 degrees of noise, a chair at an angle
        W = np.repeat([R[0], R[2], [0, 1, 0], turn(.6) @ R[0]], [300, 200, 300, 80], 0) + rng.normal(0, .09, (880, 3))
        normals[n] = np.kron((W @ v.R.T).reshape(22, 40, 3), np.ones((6, 6, 1)))
    rec = dict(names=names, R=np.array([v.R for v in V.values()])); assert turned_photos(rec, R, normals) == []
    for i in (4, 5):
        rec["R"][i] = rec["R"][i] @ turn(np.radians(18))
    bad = turned_photos(rec, R, normals); assert [n for n, _ in bad] == names[4:6] and all(abs(abs(d) - 18) < 3 for _, d in bad)
    assert names[4] in N.misplaced(bad) and "run the same command again" in N.misplaced(bad)
    normals[names[4]][:] = 0; assert [n for n, _ in turned_photos(rec, R, normals)] == names[5:6]                 # no surface recognised: no verdict


def test_the_points_of_a_misplaced_photo_can_be_taken_out():
    conf = [np.array([[1., 2, 9]]), np.array([[1.6, 1.4, 1.2]]), np.array([[3., 3, 1.5]])]; names = np.array(["a", "b", "c"])
    P = np.array([[0, 1], [0, 2], [1, 0], [2, 0], [2, 1]], float)              # photo, pixel: those over 1.5, as run.py stores them
    rec = dict(names=names, K=np.zeros((3, 3, 3)), R=np.zeros((3, 3, 3)), t=np.arange(9).reshape(3, 3), width=np.ones(3), height=np.ones(3), points=P, colors=P * 2, **{f"conf_{n}": c for n, c in zip(names, conf)})
    q = without(rec, {"b"}); assert list(q["names"]) == ["a", "c"] and q["t"].tolist() == [[0, 1, 2], [6, 7, 8]] and set(q["points"][:, 0]) == {0, 2} and len(q["points"]) == len(q["colors"]) == 4
    assert without({**rec, "points": P[:-1]}, {"b"})["points"] is not q["points"] and len(without({**rec, "points": P[:-1]}, {"b"})["names"]) == 3    # stored otherwise: hands off
