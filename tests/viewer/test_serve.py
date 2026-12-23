"""The small server: hands out only the page and the prepared rooms, answers score questions, refuses other addresses."""
import http.client, json, pathlib, sys, threading, types, http.server
import pytest
REPO = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO), str(REPO / "viewer")]
import serve


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    d = tmp_path_factory.mktemp("viewer"); (d / "scenes/demo").mkdir(parents=True); (d / "scenes/.new-x").mkdir(); (d / "scenes/.new-x/scene.json").write_text("{}"); (d / "index.html").write_text("<p>page"); (d / "secret.txt").write_text("no"); J = json.loads((REPO / "rooms/demo/room.json").read_text())
    (d / "scenes/demo/room.json").write_text(json.dumps(J)); (d / "scenes/demo/scene.json").write_text("{" + " " * 5000 + "}"); keep, serve.HERE = serve.HERE, d; s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler); s.lan = None; threading.Thread(target=s.serve_forever, daemon=True).start()

    def ask(path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port); c.request("POST" if body is not None else "GET", path, None if body is None else json.dumps(body), {"Host": f"localhost:{s.server_port}", **head}); r = c.getresponse(); return r.status, r.read(), r.headers
    yield ask, J; s.shutdown(); serve.HERE = keep


def test_files(web):
    ask, _ = web; assert ask("/")[:2] == (200, b"<p>page"); assert json.loads(ask("/api/rooms")[1]) == {"rooms": ["demo"]}
    for bad in ("/secret.txt", "/../serve.py", "/scenes/../secret.txt", "/scenes/%2e%2e/secret.txt", "/scenes/.new-x/scene.json", "/serve.py"): assert ask(bad)[0] == 404, bad
    _, body, h = ask("/scenes/demo/scene.json", **{"Accept-Encoding": "gzip"}); assert h["Content-Encoding"] == "gzip" and len(body) < 200; assert ask("/scenes/demo/scene.json", **{"If-None-Match": h["ETag"]})[0] == 304


def test_other_names_for_this_computer_are_refused(web):
    ask, _ = web; assert ask("/", Host="evil.example")[0] == 403; assert ask("/api/score", {"room": "demo", "view": {}}, Origin="https://evil.example")[0] == 403


def test_the_phone_gets_in_only_when_asked_for():
    ok = lambda host, lan, origin=None: bool(serve.Handler.ours(types.SimpleNamespace(headers={"Host": host, **({"Origin": origin} if origin else {})}, server=types.SimpleNamespace(lan=lan))))
    assert not ok("192.168.1.5:8770", None) and ok("192.168.1.5:8770", "192.168.1.5") and ok("my-mac.local:8770", "192.168.1.5"); assert not ok("evil.example:8770", "192.168.1.5") and not ok("192.168.1.5:8770", "192.168.1.5", "http://evil.example")


def test_score(web):
    ask, J = web; s = J["shots"][0]; v = {**{k: s[k] for k in ("pos", "look_at", "lens", "aspect", "preset")}, "subject": J["subject"]}; code, body, _ = ask("/api/score", {"room": "demo", "view": v}); r = json.loads(body); assert code == 200 and 0 < r["frame"]["total"] <= 100 and 0 <= r["light"]["total"] <= 100
    from roomtwin.compose import score_view
    assert abs(r["frame"]["total"] - score_view(J, v)["total"]) < .01      # at rest: exactly what the planner says
    q = [json.loads(ask("/api/score", {"room": "demo", "view": v, "fast": True})[1]) for _ in range(3)]; assert min(x["ms"] for x in q) < 150 and abs(q[0]["frame"]["total"] - r["frame"]["total"]) < 3
    assert ask("/api/score", {"room": "nope", "view": v})[0] == 400; assert ask("/api/score", {"room": "demo", "view": {**v, "preset": "nope"}})[0] == 400


def test_carried_away_things_are_gone_for_the_score(web):
    _, J = web; K, v = serve.view_of(J, {}, {"moves": {"desk": {"absent": True}}, "pos": [0, 1, 0]}); assert "desk" not in [o["id"] for o in K["objects"]] and "desk" in [o["id"] for o in J["objects"]] and v["moves"] == {}


def test_improve_reports_the_points_the_page_shows(web):
    ask, J = web; s = J["shots"][1]; v = {**{k: s[k] for k in ("pos", "look_at", "lens", "aspect", "preset")}, "subject": J["subject"]}; code, body, _ = ask("/api/improve", {"room": "demo", "view": v}); q = json.loads(body); assert code == 200
    if not q["view"]: assert q["note"]; return
    both = lambda p: (p["frame"] * p["light"]) ** .5; assert both(q["after"]) > both(q["before"]) and q["what"] and q["view"]["preset"] == v["preset"]
    r = json.loads(ask("/api/score", {"room": "demo", "view": q["view"]})[1]); assert abs(r["frame"]["total"] - q["after"]["frame"]) < .5 and abs(r["light"]["total"] - q["after"]["light"]) < .5


def test_a_scanned_chair_does_not_make_a_new_room_at_every_step(web):
    _, J = web; J = {**J, "objects": [{**o, "kind": "mesh", "id": "chair", "seat_h": .5} if o["kind"] == "office_chair" else o for o in J["objects"]] + [{"id": "pad", "kind": "box", "pos": [0, .5, 0], "size": [.3, .1, .3], "on": "chair"}]}; kept = {}
    at = lambda x: {"pos": [0, 1, 2], "subject": {"pos": [x, 0, 1], "pose": "talking", "yaw_deg": 0}, "moves": {"chair": {"pos": [x, 0, 1], "yaw_deg": x}, "rug": {"pos": [1, 0, 0], "yaw_deg": 0}}}
    a, b = serve.view_of(J, kept, at(.5))[0], serve.view_of(J, kept, at(.75))[0]; assert a is b and "pad" not in [o["id"] for o in a["objects"]]; assert serve.view_of(J, kept, {**at(.5), "moves": {"rug": {"pos": [1.0, 0.0, 0.0], "yaw_deg": 0.0}, "chair": at(.5)["moves"]["chair"]}})[0] is a
    c = serve.view_of(J, kept, {**at(.5), "moves": {"chair": {"pos": [2, 0, -1], "yaw_deg": 0}}})[0]; assert next(o for o in c["objects"] if o["id"] == "chair")["pos"] == [2, 0, -1]      # not the one sat on: it stands there
