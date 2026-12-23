"""roomtwin/softmesh on invented shapes: no photos, no networks, no downloads. The last test runs the whole command on a drawn scene."""
import json, sys
from pathlib import Path
import cv2, numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roomtwin import spec
from roomtwin.softmesh import build, chair, clean, hull, kit, place, regions
from roomtwin.softmesh.raster import face_normals, look_at, render
from roomtwin.softmesh.surfacenets import surface_nets
from roomtwin.views import DepthMap, View


def volume(V, F): return np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
def open_edges(F): return len(regions.rim(F)[0])


def ball(r=1., n=4): V, F = hull.icosphere(n); return V * r, F


def test_surface_nets_is_closed_and_right_size():
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 41)] * 3, indexing="ij"), -1); V, F = surface_nets(np.linalg.norm(g, axis=-1) - .7)
    assert open_edges(F) == 0 and abs(volume(V, F)) * .05 ** 3 == pytest.approx(4 / 3 * np.pi * .343, rel=.02)


def test_star_fills_the_side_nobody_saw():
    V, _ = ball(.3, 5); P = V[V[:, 2] > 0]; X, F = hull.star(P, np.ones(len(P)), np.zeros(3), n=4); r = np.linalg.norm(X, axis=1)
    assert open_edges(F) == 0 and np.abs(r[X[:, 2] > .05] - .3).max() < .004 and np.abs(r - .3).max() < .03


def test_cut_gives_a_straight_border_and_keeps_the_area():
    V, F = ball(.2, 4); S = np.stack([V[:, 0] - .03, .03 - V[:, 0]], 1); W, Q, L, b = regions.cut(V, F, S); area = lambda V, F: np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2
    assert np.abs(W[b, 0] - .03).max() < 1e-3 and area(W, Q) == pytest.approx(area(V, F), rel=1e-3) and open_edges(Q) == 0 and (W[Q[L == 0]].mean(1)[:, 0] > .029).all()
    A, B, u = regions.submesh(W, Q, L == 0); A, B, g = regions.trim(A, B, np.zeros(len(B), int)); X, Y, src = regions.lift_off(A, B)
    assert src.max() < len(B) and np.ptp(X[:, 0]) > np.ptp(A[:, 0]) and (np.einsum("ij,ij->i", face_normals(X, Y)[:len(B)], X[Y[:len(B)]].mean(1)) > 0).all()


def test_cloth_uv_is_in_metres():
    n = 30; x, z = np.meshgrid(np.linspace(0, .5, n), np.linspace(0, .5, n)); V = np.c_[x.ravel(), .03 * np.sin(14 * x.ravel()), z.ravel()]; a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel(); F = np.r_[np.c_[a, a + n, a + 1], np.c_[a + 1, a + n, a + n + 1]]
    uv = regions.cloth_uv(V, F, np.zeros(len(F), int)); d = np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1) / np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1); assert .85 < np.percentile(d, 3) and np.percentile(d, 97) < 1.15


def test_chair_is_symmetric_and_stands():
    body, pads = chair.build(); V, F, g, uv, groups = body.arrays(); assert 10000 < len(F) < 35000 and np.isfinite(V).all() and abs(V[:, 1].min()) < 1e-6 and V[:, 1].max() == pytest.approx(chair.P0["h"], abs=.012)
    from scipy.spatial import cKDTree
    assert np.percentile(cKDTree(V).query(V * [-1, 1, 1])[0], 99) < .004      # left = right
    feet = V[V[:, 1] < .002]; assert {(x > 0, z > 0) for x, z in feet[:, [0, 2]]} == {(a, b) for a in (True, False) for b in (True, False)}      # four of them, all on the floor
    P = pads.arrays(); assert volume(P[0], P[1]) > 0 and P[0][:, 1].min() > .3 and len(P[1]) < 30000


def test_spikes_and_crumbs_go():
    V, F = ball(.2, 4); W = V.copy(); W[7] *= 1.6; W = clean.despike(W, F); assert np.linalg.norm(W[7]) < .24 and np.abs(np.linalg.norm(np.delete(W, 7, 0), axis=1) - .2).max() < .03
    a, b = ball(.01, 0); X, Q = clean.pieces(np.r_[V, a + 1], np.r_[F, b + len(V)]); assert len(Q) == len(F)


def test_files_and_json_survive(tmp_path):
    V, F = ball(.2, 2); kit.save(tmp_path / "a.npz", V, F, np.zeros(len(F), int), [{"name": "x", "mat": {"kind": "fabric", "color": "#112233"}}]); W, Q, g, uv, G = kit.load(tmp_path / "a.npz"); assert np.allclose(V, W, atol=1e-5) and (Q == F).all() and G[0]["mat"]["color"] == "#112233"
    o = {"a": [[1, 2.5], [3, 4]], "b": [{"c": [], "d": "x, [y]"}], "e": [1, [2, {"f": None}]]}; assert json.loads(kit.dumps(o)) == o


# ------------------------------------------------------------------------------------------------ the whole command on a drawn scene

def photo(folder, name, eye, target, meshes, colors, w=576, h=768):
    """Draw a scene with exact depth, as the photo + depth map + camera that the real pipeline would hand over."""
    from PIL import Image
    K, R, t = look_at(np.array(eye, float), np.array(target, float), 1.3, w, h); V = np.concatenate([v for v, _ in meshes]); n = np.cumsum([0] + [len(v) for v, _ in meshes]); F = np.concatenate([f + k for (_, f), k in zip(meshes, n)]); own = np.concatenate([np.full(len(f), i) for i, (_, f) in enumerate(meshes)])
    D, I = render(V, F, K, R, t, w, h); ok = np.isfinite(D); N = face_normals(V, F)[I] @ R.T; N = np.where(N[..., 2:] > 0, -N, N); rgb = np.array(colors, float)[own[I]] * (.55 + .45 * np.abs(N[..., 2:])); Image.fromarray(np.where(ok[..., None], rgb, 200).astype(np.uint8)).save(folder / f"{name}.png")
    z = lambda: np.zeros((h, w), np.float32); return View(name, folder / f"{name}.png", K, R, t, w, h, 0, folder / "none.npz", DepthMap(np.where(ok, D, 0).astype(np.float32), N.astype(np.float32), ok, z(), z(), K, R, t)), np.where(ok, own[I], -1)


def test_whole_command_without_any_network(tmp_path, monkeypatch):
    from roomtwin.softmesh import __main__ as cli
    img = tmp_path / "demo" / "images"; img.mkdir(parents=True); s = np.array([.42, .24, .32]); B, F = ball(1., 5); B = np.sign(B) * np.abs(B) ** .9 * s + [.1, .23, -.2]; B[:, 1] = np.maximum(B[:, 1], 0); top = B[F].mean(1)[:, 1] > .36
    fl = np.array([[-3, 0, -3], [-3, 0, 3], [3, 0, 3], [3, 0, -3.]]), np.array([[0, 1, 2], [0, 2, 3]]); parts = [fl, (B, F[~top]), (B, F[top])]; views, tasks = {}, {}
    for n, eye in (("one", (.3, 1.25, 1.5)), ("two", (1.6, 1.1, .2))):
        views[n], own = photo(img, n, eye, (.1, .2, -.2), parts, [(150, 110, 70), (35, 40, 46), (40, 80, 200)]); k = 1536 / 768
        box = lambda m: [float(v) * k for v in (np.nonzero(m.any(0))[0][0] - 6, np.nonzero(m.any(1))[0][0] - 6, np.nonzero(m.any(0))[0][-1] + 6, np.nonzero(m.any(1))[0][-1] + 6)]; mid = lambda m: [[float(np.median(np.nonzero(m)[1])) * k, float(np.median(np.nonzero(m)[0])) * k]]
        poly = lambda m: {"poly": (max(cv2.findContours(m.astype(np.uint8), 0, 2)[0], key=cv2.contourArea)[:, 0] * k).tolist()}
        tasks[n] = {"bag": {"box": box(own == 1), "pos": mid(own == 1), "neg": mid(own == 2)}, "all": poly(own > 0), "bagp": poly(own == 1), "top": poly(own == 2)}
    T = {"photos": str(img), "meshes": str(tmp_path / "meshes"), "objects": [
        {"id": "pouf", "method": "bag", "views": {n: q["bag"] for n, q in tasks.items()}, "under": "cloth", "sew": {"pole": [0, 1, 0], "seams": 6}, "faces": 9000, "mat": {"kind": "leatherette", "color": "#141416"}},
        {"id": "cloth", "method": "pile", "views": {n: q["all"] for n, q in tasks.items()}, "base": "pouf", "grid": .012, "faces": 9000, "tidy": "remove", "tags": ["laundry"],
         "regions": {"pouf": {"views": {n: q["bagp"] for n, q in tasks.items()}, "mat": {"kind": "fabric"}}, "shirt": {"views": {n: q["top"] for n, q in tasks.items()}, "mat": {"kind": "fabric", "color": "#2850c8"}}}},
        {"id": "gone", "method": "generate", "views": {n: q["all"] for n, q in tasks.items()}, "faces": 6000}]}
    (tmp_path / "tasks.json").write_text(json.dumps(T)); monkeypatch.setenv("ROOMTWIN_NO_SAM", "1"); monkeypatch.setattr(build, "load_views", lambda s: views); monkeypatch.setattr(build, "GENERATOR", tmp_path / "not-installed"); f = tmp_path / "room" / "parts" / "soft.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "tasks.json"), str(f)]); cli.main(); O = {o["id"]: o for o in json.loads(f.read_text())["objects"]}; assert set(O) == {"pouf", "cloth", "gone"}
    p = O["pouf"]; assert np.allclose(p["size"], np.ptp(B, axis=0), atol=.05) and np.allclose(p["pos"], [.1, 0, -.2], atol=.03); assert min(v["outline_overlap"] for v in p["evidence"].values()) > .85 and max(v["depth_diff_m"] for v in p["evidence"].values()) < .02
    V, Q, *_ = kit.load(f.parent.parent / p["mesh"]); assert open_edges(Q) == 0 and volume(V, Q) > 0 and abs(V[:, 1].min()) < 1e-3
    c = O["cloth"]; V, Q, *_ = kit.load(f.parent.parent / c["mesh"]); assert c["parts"][0]["name"] == "shirt" and c["pos"][1] > .2 and np.ptp(V[:, 0]) < np.ptp(B[:, 0])
    room = {"schema": spec.SCHEMA, "units": "m", "name": "t", "room": {"polygon_xz": [[-3, -3], [-3, 3], [3, 3], [3, -3]], "height": 2.6}, "objects": list(O.values()), "lights": []}; assert not [e for e in spec.validate(room) if any(i in e for i in O)]
    t = (tmp_path / "meshes" / "pouf.npz").stat().st_mtime_ns; cli.main(); assert (tmp_path / "meshes" / "pouf.npz").stat().st_mtime_ns == t      # nothing changed: nothing rebuilt


def test_chair_fit_finds_size_and_place(tmp_path):
    """Corners of an invented chair, clicked in two views with 1 px of error: the fit gets its sizes back."""
    from roomtwin.softmesh import fit_chair
    rng = np.random.default_rng(0); true = {**chair.P0, "h": .90, "arm_h": .655, "front_x": .262, "rear_z": -.175}; pose = [.4, -.3, 200.]; K = chair.keypoints(true); W = place.move(np.array(list(K.values())), [pose[0], pose[1], np.radians(pose[2]), 1, 1, 1]); V, clicks = {}, {}
    for n, eye in (("a", (1.9, 1.5, .8)), ("b", (-.9, 1.6, 1.)), ("c", (.5, 1.7, -2.1))): k, R, t = look_at(np.array(eye), np.array([.4, .45, -.3]), 1.2, 1152, 1536); V[n] = View(n, None, k, R, t, 1152, 1536, 0, None); clicks[n] = dict(zip(K, (V[n].project(W)[0] + rng.normal(size=(len(K), 2))).tolist()))
    p, w, I, e = fit_chair.fit({"session": "A", "poses": {"A": [.45, -.36, 190.]}, "clicks": {"A": clicks}}, V, {}, rounds=0)
    assert np.median(e) < 2 and all(abs(p[k] - true[k]) < .006 for k in ("h", "arm_h", "front_x", "rear_z")) and np.allclose(w["A"][:2], pose[:2], atol=.006) and abs(w["A"][2] - 200) < .6


def test_cloth_patterns_and_thickness():
    """Cut a pattern, sew two layers, give it thickness: right size, even triangles, closed surface, hem where asked."""
    from roomtwin.softmesh import cloth
    for name, w, h, rims in (("rect", .4, .3, 1), ("trousers", .5, .9, 1), ("shirt", .6, .6, 1)):
        poly, op = cloth.PATTERNS[name](w, h); P, F, side = cloth.triangles(poly, .02, op); assert np.allclose(np.ptp(P, axis=0), [w, h], atol=.002); assert len(cloth.rims(F)) == rims and len(np.unique(F)) == len(P)
        e = np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1); assert np.median(e) == pytest.approx(.02, rel=.15) and np.percentile(e, 99) < .035
        V = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]; W, G, U, H = cloth.finish(V, F, P, .003, .03); assert open_edges(G) == 0 and np.ptp(W[:, 1]) == pytest.approx(.003 * 1.6, rel=.05) and 0 < H.mean() < .6 and len(U) == len(G)
    poly, op = cloth.PATTERNS["pillow"](.5, .4); P, F, side = cloth.triangles(poly, .02, op); P2, F2, layer, sewn = cloth.two_layers(P, F, side, op); assert open_edges(F2) == 0 and layer.sum() == (~sewn).sum()      # sewn all round: closed
    poly, op = cloth.PATTERNS["trousers"](.5, .9); P, F, side = cloth.triangles(poly, .02, op); P2, F2, layer, sewn = cloth.two_layers(P, F, side, op); assert len(cloth.rims(F2)) == 3      # waist and two hems stay open


def test_cloth_smoothing_takes_out_saw_teeth():
    from roomtwin.softmesh import cloth, drape
    P, F, side = cloth.triangles([(0, 0), (.4, 0), (.4, .3), (0, .3)], .02, {0, 1, 2, 3}); V = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]; rng = np.random.default_rng(0); R = V + rng.normal(0, .003, V.shape); S = drape.smooth(R, F, 4)
    inner = (P[:, 0] > .03) & (P[:, 0] < .37) & (P[:, 1] > .03) & (P[:, 1] < .27); assert np.abs(S[inner, 1]).mean() < .55 * np.abs(R[inner, 1]).mean(); edge = np.flatnonzero((P[:, 1] == 0) & (P[:, 0] > .04) & (P[:, 0] < .36)); assert np.abs(S[edge, 2]).std() < .6 * R[edge, 2].std() and np.allclose(np.ptp(S, axis=0)[[0, 2]], [.4, .3], atol=.012)


def test_sheet_starts_around_its_mattress():
    from roomtwin.softmesh import drape
    P, F, rest, X, held = drape.sheet({"over": {"size": [.9, .06, 1.9], "r": .025, "at": [1, 0, 2], "yaw_deg": 0}, "loose": [[0, .1], [1, 0]]}, .03); assert X[:, 1].max() == pytest.approx(.064, abs=.002) and X[:, 1].min() > 0 and np.allclose((X.max(0) + X.min(0))[[0, 2]] / 2, [1, 2], atol=.002)
    assert np.allclose(np.ptp(X, axis=0)[[0, 2]], [.908, 1.908], atol=.004) and .02 < held.mean() < .3; assert np.ptp(rest[:, 0]) > np.ptp(P[:, 0]) and np.ptp(rest[:, 1]) > np.ptp(P[:, 1])
