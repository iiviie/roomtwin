"""roomtwin.views on the real room1 cameras (tracked JSON). Tests that need photos or depth maps skip without them."""
import json

import numpy as np
import pytest

from roomtwin.views import ROOT, YUP_TO_ZUP, load_views

VIEWS = load_views("room1")
BEST = ROOT / "outputs/room1/best"
T = json.loads((BEST / "metric_transform.json").read_text())
ANN = json.loads((ROOT / "data/room1/annotations/macbook.json").read_text())
needs_depth = pytest.mark.skipif(not all(v.depth_path.exists() for v in VIEWS.values()), reason="depth maps not built")


def test_all_photos_and_sessions():
    assert len(VIEWS) == 13
    assert [n for n, v in VIEWS.items() if v.session == 0] == [f"IMG_{i}" for i in range(7280, 7286)]
    for v in VIEWS.values():
        assert np.allclose(v.R @ v.R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(v.R), 1)
        assert 0.3 < v.C[1] < 2.7                      # camera between floor and ceiling


@pytest.mark.parametrize("name", list(VIEWS))
def test_project_backproject_roundtrip(name):
    v = VIEWS[name]
    rng = np.random.default_rng(0)
    px = rng.uniform([0, 0], v.size, (200, 2))
    z = rng.uniform(0.3, 6, 200)
    X = v.backproject(px, z)
    px2, z2 = v.project(X)
    assert np.allclose(px2, px, atol=1e-6) and np.allclose(z2, z) and v.in_frame(px2, z2).all()
    behind, zb = v.project(v.C - v.R[2])               # one metre behind the camera
    assert zb[0] < 0 and np.isnan(behind).all()


def test_lid_corners_reproject_onto_the_annotated_pixels():
    """Independent of views.py: triangulated MacBook corners must land on the hand-annotated corners."""
    for p, ruler in T["rulers"].items():
        for name, a in ANN["placements"][p]["images"].items():
            px, _ = VIEWS[name].project(np.array(ruler["corners_metric"]))
            err = np.linalg.norm(px - np.array(a["corners"]), axis=1)
            assert np.allclose(err, ruler["reproj_px"][name], atol=0.01), name
            assert err.max() < 15, name                # full-res pixels of a 4284 x 5712 photo


def test_gl_camera_matches_projection():
    v = VIEWS["IMG_7289"]
    X = v.backproject([[100.0, 200.0]], 2.0)
    Xgl = np.linalg.inv(v.cam_to_world_gl()) @ np.r_[X[0], 1]
    assert np.isclose(Xgl[2], -2.0) and Xgl[0] < 0 and Xgl[1] > 0        # in front (-z), left of centre, above centre
    assert np.allclose(YUP_TO_ZUP @ [0, 1, 0, 0], [0, 0, 1, 0]) and np.isclose(np.linalg.det(YUP_TO_ZUP), 1)


@needs_depth
@pytest.mark.parametrize("name", list(VIEWS))
def test_depth_maps(name):
    v = VIEWS[name]
    d = v.depth()
    assert max(d.size) == 1024 and np.allclose(d.K, v.K_at(*d.size)) and np.allclose(d.R, v.R)
    assert d.mask.mean() > 0.8 and (d.depth_m[d.mask] > 0.1).all()
    assert np.allclose(np.linalg.norm(d.normal_cam[d.mask], axis=1), 1, atol=1e-2)
    ray = (d.points[d.mask] - v.C) / np.linalg.norm(d.points[d.mask] - v.C, axis=1, keepdims=True)
    assert ((d.normal_world[d.mask] * ray).sum(1) < 0.1).mean() > 0.99   # normals face the camera
    ys, xs = np.nonzero(d.mask)
    X, _, ok = v.lift(np.c_[xs + 0.5, ys + 0.5][::997] * v.width / d.size[0])
    assert ok.all() and np.allclose(X, d.points[ys, xs][::997], atol=1e-6)


@needs_depth
def test_depth_puts_the_macbook_at_its_triangulated_height():
    for p, ruler in T["rulers"].items():
        c = np.array(ruler["corners_metric"])
        inner = np.array([c.mean(0) + a * (c[1] - c[0]) + b * (c[3] - c[0]) for a in (-.3, 0, .3) for b in (-.3, 0, .3)])
        ys = []
        for name in ruler["reproj_px"]:
            px, _ = VIEWS[name].project(inner)
            X, _, ok = VIEWS[name].lift(px)
            ys.append(np.median(X[ok, 1]))
        assert abs(np.median(ys) - c[:, 1].mean()) < 0.01, (p, ys)
