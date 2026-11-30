import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402

from roomtwin.pnp import solve_pnp, solve_pnp_free_focal, rot_angle_deg  # noqa: E402
from roomtwin.align import umeyama, apply_sim3, align_cameras, transform_cameras  # noqa: E402
from roomtwin.scale import triangulate_lid, lid_metrics, run as scale_run, TRUE_W, TRUE_D  # noqa: E402
from roomtwin.recon_format import load_recon, camera_centers  # noqa: E402
from roomtwin.geometry import ransac_plane, find_floor  # noqa: E402
from roomtwin.annotate import refine_corners  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return synth.make_scene(seed=0)


def test_pnp_recovers_pose(scene):
    corners = synth.project_corners(scene, noise_px=0.3)
    R_gt, t_gt = synth.world_to_lid(scene)
    for i, n in enumerate(scene["names"]):
        p = solve_pnp(corners[n], scene["K"])
        C_gt = -R_gt[i].T @ t_gt[i]
        assert np.linalg.norm(p["C"] - C_gt) < 0.02, n
        assert rot_angle_deg(p["R"], R_gt[i]) < 0.3
        assert p["rms_px"] < 1.0
        assert p["C"][2] > 0  # camera above the lid


def test_pnp_free_focal_recovers_focal(scene):
    K_true = scene["K"].copy()
    K_true[0, 0] *= 1.03
    K_true[1, 1] *= 1.03
    corners = synth.project_corners(scene, noise_px=0.0, K=K_true)
    for n in scene["names"]:
        ff = solve_pnp_free_focal(corners[n], scene["K"])
        assert abs(ff["f_ratio"] - 1.03) < 0.003, (n, ff["f_ratio"])
        assert ff["rms_px"] < 1e-3


def test_umeyama_exact():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 3))
    s, R, t = synth.random_sim3(7)
    Y = apply_sim3(s, R, t, X)
    s2, R2, t2 = umeyama(X, Y)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, R) and np.allclose(t2, t)


def test_camera_transform_and_alignment(scene):
    sim = synth.random_sim3(4)
    Rr, tr = transform_cameras(*sim, scene["R"], scene["t"])
    Cr = camera_centers(Rr, tr)
    assert np.allclose(Cr, apply_sim3(*sim, scene["C"]))
    a = align_cameras(Rr, Cr, scene["R"], scene["C"])
    assert abs(a["s"] * sim[0] - 1) < 1e-9
    assert a["rot_err_deg"].max() < 1e-5 and a["pos_err"].max() < 1e-9


def test_triangulation_scale_and_aspect(scene, tmp_path):
    sim = synth.random_sim3(3)
    synth.write_recon(scene, tmp_path / "m", sim)
    rec = load_recon(tmp_path / "m")
    corners = synth.project_corners(scene, noise_px=0.5)
    X, err, used = triangulate_lid(rec, corners)
    m = lid_metrics(X)
    assert len(used) == 6
    assert abs(m["s_sim3"] * sim[0] - 1) < 0.005  # 0.5 %
    assert abs(m["s_width"] * sim[0] - 1) < 0.01 and abs(m["s_depth"] * sim[0] - 1) < 0.01
    assert abs(m["aspect_err_pct"]) < 0.8
    assert m["planarity_rel"] < 0.005
    assert max(e.max() for e in err.values()) < 2.5


def test_metric_alignment_floor_lid_height(scene, tmp_path):
    sim = synth.random_sim3(3)
    synth.write_recon(scene, tmp_path / "m", sim)
    ann = tmp_path / "ann.json"
    synth.write_annotations(scene, ann, synth.project_corners(scene, noise_px=0.5))
    out, r, rec = scale_run(tmp_path / "m", ann)
    assert abs(out["scale"] * sim[0] - 1) < 0.005
    assert out["floor"]["found"]
    # lid height above the floor (lid centre 0.62 m in the synthetic world)
    assert abs(out["lid"]["height_above_floor_m"] - synth.LID_HEIGHT) < 0.01
    # metric frame: +y up; transformed floor points sit at y ~ 0
    Pm = apply_sim3(out["scale"], np.array(out["R"]), np.array(out["t"]), apply_sim3(*sim, scene["P"][:1000]))
    assert np.median(np.abs(Pm[:, 1])) < 0.01  # first points are floor points
    # origin under the lid centre, x along lid width
    lidm = np.array(out["lid"]["corners_metric"])
    assert np.linalg.norm(lidm.mean(0)[[0, 2]]) < 1e-6
    xw = (lidm[1] - lidm[0]) / np.linalg.norm(lidm[1] - lidm[0])
    assert xw[0] > 0.999
    assert (tmp_path / "m" / "metric.ply").exists()


def test_verify_end_to_end(scene, tmp_path):
    from roomtwin import verify
    sim = synth.random_sim3(3)
    root = tmp_path / "outputs" / "syn"
    synth.write_recon(scene, root / "fake_method", sim, with_depth=True)
    scn = tmp_path / "data" / "syn"
    synth.write_annotations(scene, scn / "annotations" / "macbook.json", synth.project_corners(scene, noise_px=0.5))
    (scn / "measurements.yaml").write_text(
        "measurements:\n  - {name: lid_height, height_of: lid_center, true_m: 0.62}\n  - {name: lid_diag, a: lid_TL, b: lid_BR, true_m: %.5f}\n"
        % np.hypot(TRUE_W, TRUE_D))
    verify.main([str(root), "--scene", str(scn), "--mc", "20"])
    rep = json.loads((root / "report.json").read_text())
    r = rep["methods"]["fake_method"]
    assert abs(r["scale"]["scale"] * sim[0] - 1) < 0.005
    assert r["cameras_vs_pnp"]["rot_err_deg_max"] < 0.5
    assert r["cameras_vs_pnp"]["pos_err_cm_max"] < 3
    assert abs(r["cameras_vs_pnp"]["sim3_scale_vs_lid_scale_pct"]) < 1
    assert abs(r["depth_scale_at_lid"]["vs_macbook_scale_pct"]) < 1
    assert abs(r["plausibility"]["ceiling"]["height_m"] - synth.ROOM["ceiling"]) < 0.03
    assert r["plausibility"]["wall_manhattan_dev_deg_max"] < 2
    assert r["leave_one_out"]["max_abs_scale_change_pct"] < 1.5
    gt = {g["name"]: g for g in r["ground_truth"]}
    assert abs(gt["lid_height"]["err_m"]) < 0.01
    assert abs(gt["lid_diag"]["err_pct"]) < 1
    assert (root / "report.md").exists()


def test_corner_refinement_on_rendered_rectangle():
    """Render a grey quad with soft (rounded) corners on a textured background; refine from 6px-off rough corners."""
    import cv2
    rng = np.random.default_rng(0)
    H, W = 900, 1200
    img = (rng.normal(110, 12, (H, W, 3))).clip(0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    quad = np.array([[300.3, 250.7], [880.2, 310.4], [840.6, 690.1], [260.9, 610.8]])
    mask = np.zeros((H * 4, W * 4), np.uint8)
    cv2.fillPoly(mask, [np.round(quad * 4).astype(np.int32)], 255)
    # round the corners a bit (like the MacBook lid)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lid = np.full((H, W, 3), 175.0)
    img = (img * (1 - mask[..., None]) + lid * mask[..., None]).astype(np.uint8)
    rough = quad + rng.uniform(-6, 6, quad.shape)
    c, diag = refine_corners(img, rough)
    assert np.abs(c - quad).max() < 0.7, np.abs(c - quad).max()


def test_mislabelled_view_is_caught(scene, tmp_path):
    """A 180-deg corner-order flip in one view is invisible to that view's PnP but shows up as a huge
    camera disagreement; a 90-deg flip shows up directly as PnP reprojection error."""
    from roomtwin.verify import camera_agreement
    from roomtwin.pnp import run_all
    sim = synth.random_sim3(3)
    synth.write_recon(scene, tmp_path / "m", sim)
    rec = load_recon(tmp_path / "m")
    corners = synth.project_corners(scene, noise_px=0.3)
    bad = dict(corners)
    bad["SYN_02"] = np.roll(corners["SYN_02"], 2, axis=0)
    ann = tmp_path / "ann.json"
    synth.write_annotations(scene, ann, bad)
    pnp = run_all(tmp_path, ann, mc_n=5)
    assert pnp["views"]["SYN_02"]["rms_px"] < 1.0  # PnP alone cannot see a 180 flip
    X, _, _ = triangulate_lid(rec, corners)  # lid from the correct labels
    ca = camera_agreement(rec, pnp, X, lid_metrics(X)["s_sim3"])
    assert ca["per_view"]["SYN_02"]["anchored_rot_deg"] > 90
    p90 = solve_pnp(np.roll(corners["SYN_01"], 1, axis=0), scene["K"])
    assert p90["rms_px"] > 10


def test_verify_depth_only_method(scene, tmp_path):
    """Per-view metric depth with no multi-view rig (all cameras identity): verify must still report the
    native depth scale at the lid pixels vs PnP."""
    from roomtwin import verify
    from roomtwin.recon_format import save_recon
    root = tmp_path / "outputs" / "syn"
    synth.write_recon(scene, tmp_path / "tmp_full", (1.08, np.eye(3), np.zeros(3)), metric=True)  # depth 8% too big
    full = load_recon(tmp_path / "tmp_full")
    V = len(scene["names"])
    save_recon(root / "mono", points=full["points"], colors=full["colors"], names=full["names"], K=full["K"],
               R=np.repeat(np.eye(3)[None], V, 0), t=np.zeros((V, 3)), width=full["width"], height=full["height"],
               metric=True, extras={k: v for k, v in full.items() if k.startswith("depth_")})
    scn = tmp_path / "data" / "syn"
    synth.write_annotations(scene, scn / "annotations" / "macbook.json", synth.project_corners(scene, noise_px=0.3))
    verify.main([str(root), "--scene", str(scn), "--mc", "5"])
    r = json.loads((root / "report.json").read_text())["methods"]["mono"]
    assert "partial" in r
    assert abs(r["scale"]["native_metric_err_pct"] - 8.0) < 0.5


# ----------------------------------------------------------------------------- multi-placement rulers
def _two_placement(tmp_path, drift_b=1.0):
    comb, a, b, ca, cb = synth.two_placement_scene(drift_b=drift_b)
    sim = synth.random_sim3(3)
    synth.write_recon(comb, tmp_path / "m", sim, with_depth=False)
    ann = tmp_path / "ann.json"
    synth.write_placement_annotations(ann, {"purifier": ca, "desk": cb}, a["K"], primary="purifier")
    return comb, a, b, sim, ann


def test_annotation_readers_legacy_and_placements(scene, tmp_path):
    from roomtwin.annotate import load_annotations, load_placements, load_all_views
    from roomtwin.scale import load_rulers, load_ann, primary_placement
    legacy = tmp_path / "legacy.json"
    synth.write_annotations(scene, legacy, synth.project_corners(scene))
    assert list(load_rulers(legacy)) == ["default"] and primary_placement(legacy) == "default"
    assert set(load_ann(legacy)) == set(scene["names"])
    _, a, b, _, ann = _two_placement(tmp_path)
    assert set(load_annotations(ann)) == set(a["names"])  # legacy readers only see the primary placement
    pl = load_placements(ann)
    assert set(pl) == {"purifier", "desk"} and set(pl["desk"]) == set(b["names"])
    allv = load_all_views(ann)
    assert len(allv) == 12 and allv[b["names"][0]]["placement"] == "desk"


def test_two_placements_scale_agree_and_frame(tmp_path):
    comb, a, b, sim, ann = _two_placement(tmp_path)
    out, r, rec = scale_run(tmp_path / "m", ann)
    assert set(out["rulers"]) == {"purifier", "desk"}
    assert out["frame_placement"] == "purifier"
    for p in ("purifier", "desk"):
        assert abs(out["rulers"][p]["scale"] * sim[0] - 1) < 0.005, p
        assert len(out["rulers"][p]["views_used"]) == 6
    assert abs(out["scale"] * sim[0] - 1) < 0.004
    assert abs(out["ruler_disagreement_pct"]["desk_vs_purifier"]) < 0.8
    # metric frame from the primary (purifier) lid; heights of both lids above the floor
    assert abs(out["rulers"]["purifier"]["height_above_floor_m"] - synth.LID_HEIGHT) < 0.01
    assert abs(out["rulers"]["desk"]["height_above_floor_m"] - 0.75) < 0.01
    lidm = np.array(out["lid"]["corners_metric"])
    assert np.linalg.norm(lidm.mean(0)[[0, 2]]) < 1e-6


def test_two_placements_detect_scale_drift(tmp_path):
    """B half of the recon 5 % too big -> desk ruler scale ~4.8 % smaller than the purifier ruler; joint in between."""
    comb, a, b, sim, ann = _two_placement(tmp_path, drift_b=1.05)
    out, r, rec = scale_run(tmp_path / "m", ann, write_ply=False)
    d = out["ruler_disagreement_pct"]["desk_vs_purifier"]
    assert abs(d - (1 / 1.05 - 1) * 100) < 0.8, d
    sA, sB = out["rulers"]["purifier"]["scale"], out["rulers"]["desk"]["scale"]
    assert min(sA, sB) < out["scale"] < max(sA, sB)


def test_verify_two_placements(tmp_path):
    from roomtwin import verify
    comb, a, b, sim, _ = _two_placement(tmp_path)
    root = tmp_path / "outputs" / "syn"
    synth.write_recon(comb, root / "two", sim, with_depth=False)
    scn = tmp_path / "data" / "syn"
    synth.write_placement_annotations(scn / "annotations" / "macbook.json",
                                      {"purifier": synth.project_corners(a, 0.3), "desk": synth.project_corners(b, 0.3)},
                                      a["K"], primary="purifier")
    (scn / "annotations" / "ruler_checks.yaml").write_text(
        "measurements:\n  - {name: desk_lid, height_of: lid_center@desk, true_m: 0.75}\n")
    (scn / "measurements.yaml").write_text("measurements:\n  - {name: lid_height, height_of: lid_center, true_m: 0.62}\n")
    verify.main([str(root), "--scene", str(scn), "--mc", "5"])
    r = json.loads((root / "report.json").read_text())["methods"]["two"]
    assert set(r["rulers"]) == {"purifier", "desk"}
    d = r["ruler_disagreement"]["desk_vs_purifier"]
    assert abs(d["pct"]) < 1 and d["sigma_1px_pct"] > 0
    for p in ("purifier", "desk"):
        ca = r["rulers"][p]["cameras_vs_pnp"]
        assert ca["n"] == 6 and ca["rot_err_deg_max"] < 0.5 and ca["pos_err_cm_max"] < 3, (p, ca)
    assert r["cameras_vs_pnp"]["n"] == 12
    gt = {g["name"]: g for g in r["ground_truth"]}
    assert abs(gt["desk_lid"]["err_m"]) < 0.01 and abs(gt["lid_height"]["err_m"]) < 0.01
    assert set(gt["desk_lid"]["err_pct_by_ruler"]) == {"purifier", "desk"}
    md = (root / "report.md").read_text()
    assert "scale-drift test" in md and "desk vs purifier" in md
