"""Edge handling and point merging of roomtwin.metric_depth on synthetic depth maps."""
import cv2
import numpy as np

from roomtwin.align import rot_angle_deg
from roomtwin.metric_depth import flying_pixels, merge_points, pair_consistency, snap_edges, surface_correction
from roomtwin.views import DepthMap, View


def test_blurred_edge_becomes_a_step_and_slopes_survive():
    h, w = 120, 160
    D = np.tile(np.linspace(2.0, 3.0, w), (h, 1)).astype(np.float32)          # slanted wall (0.25 % per px)
    D[30:90, 60:100] = 1.0                                                      # box in front of it
    sharp = D.copy()
    D = cv2.resize(cv2.resize(D, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    M = np.ones((h, w), bool)
    out, frac = snap_edges(D, M)
    away = cv2.dilate((np.abs(sharp - 1.0) < 1e-6).astype(np.uint8), np.ones((9, 9))) == 0
    assert flying_pixels(D, M).sum() > 100 and flying_pixels(out, M).sum() < 0.05 * flying_pixels(D, M).sum()
    assert np.abs(out - D)[away].max() == 0                                     # no change away from the edge
    near_one_side = np.minimum(np.abs(out - 1.0), np.abs(out - sharp.max(0)[None])) / out
    assert np.percentile(near_one_side[25:95, 55:105], 99) < 0.03 and 0 < frac < 0.1


def test_merge_points_keeps_sessions_apart_and_prefers_the_closer_photo():
    def flat(z):                                                                # camera above a floor, looking down
        n = np.zeros((20, 20, 3), np.float32); n[..., 2] = -1
        one = np.ones((20, 20))
        return DepthMap(depth_m=np.full((20, 20), z, np.float32), normal_cam=n, mask=one > 0, agree=one, violate=0 * one,
                        K=np.array([[100.0 * z, 0, 10], [0, 100.0 * z, 10], [0, 0, 1]]),
                        R=np.diag([1.0, -1, -1]), t=np.array([0.0, 0, z]))
    maps = [flat(1.0), flat(2.0), flat(1.0)]
    maps[1].K[0, 0] = maps[1].K[1, 1] = 50.0                                    # farther and coarser
    rgbs = [np.full((20, 20, 3), i, np.uint8) for i in range(3)]
    pts, voxel, n = merge_points(["a", "b", "c"], maps, rgbs, [0, 0, 1])
    assert n == 1200 and voxel == 0.005 and np.allclose(pts["xyz"][:, 2], 0, atol=1e-6)
    a = pts["view"] == 0
    assert a.sum() == 400 and (pts["view"] == 2).sum() == 400                   # same voxels, other session: both kept
    assert (pts["rgb"][a] == 0).all() and np.allclose(pts["normal"], [0, 0, 1])


def test_rotation_angle_has_no_float32_floor():
    for deg in (0.0, 0.001, 1.0, 90.0, 180.0):
        R = cv2.Rodrigues(np.radians(deg) * np.array([0.6, 0.0, 0.8]))[0]
        assert abs(rot_angle_deg(R.astype(np.float32), np.eye(3)) - deg) < (1e-4 if deg < 100 else 0.1)


def test_surface_correction_shifts_and_tilts_surfaces_but_does_not_copy_noise():
    h, w = 256, 320
    yy, xx = np.mgrid[0:h, 0:w]
    true = (3.0 + 0.001 * xx).astype(np.float32)                                # wall
    box = (yy > 90) & (yy < 180) & (xx > 100) & (xx < 220)
    true[box] = 1.5
    D = (true * np.where(box, 0.95, 1.04 + 0.0001 * yy)).astype(np.float32)     # each surface off in its own way
    rng = np.random.default_rng(0)
    noise = np.kron(rng.normal(0, 0.02, (h // 32, w // 32)), np.ones((32, 32)))   # MASt3R-like blocks
    T = (true * np.exp(noise)).astype(np.float32)
    T[:64, :96] *= 0.8                                                           # and one confidently wrong patch
    W = np.where((xx > 240) & (yy > 150), 0, 1.0)                                # and a hole
    out = surface_correction(D, np.ones((h, w), bool), [(T, W)])
    err = np.abs(np.log(out / true))
    assert np.median(err) < 0.008 and np.percentile(err, 99) < 0.04              # target noise is 0.02, D was 0.05 off
    assert np.abs(np.diff(np.log(out / true), axis=1))[:, :98].max() < 0.002     # no steps inside a surface


def test_one_photo_taken_later_has_nobody_to_agree_with_and_that_is_no_crash():
    one, K = np.ones((20, 20)), np.array([[20., 0, 10], [0, 20., 10], [0, 0, 1]]); R, t = np.eye(3), np.zeros(3)

    class Wall(View):                                                            # all look at a wall 2 m away
        def depth(self):
            return DepthMap(depth_m=2 * one, normal_cam=np.dstack([0 * one, 0 * one, -one]), mask=one > 0, agree=one, violate=0 * one, K=K, R=R, t=t)
    c = pair_consistency({n: Wall(n, None, K, R, t, 20, 20, s, None) for n, s in (("a", 0), ("b", 0), ("later", 1))})
    assert c["later"] == {"n": 0} and c["a"]["n"] > 0 and c["a"]["median_pct"] < 1e-6
