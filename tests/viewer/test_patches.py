"""Repairs of the baked light: thin edges take the light of the surface beside them, noise in narrow patches is averaged, wide ones stay untouched."""
import pathlib, sys
import numpy as np
import pytest
REPO = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO), str(REPO / "viewer")]
patches = pytest.importorskip("patches"); N = 256


def quads(L):
    """L: (corners in the room, normal, box in the picture in points) -> a thing made of flat pieces"""
    P, n, uv, tri = [], [], [], []
    for c, m, (x0, y0, x1, y1) in L: k = len(P); P += c; n += [m] * 4; uv += [[x0 / N, y0 / N], [x1 / N, y0 / N], [x1 / N, y1 / N], [x0 / N, y1 / N]]; tri += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    return {"things": [{"atlas": True, "v": [0, len(P)]}], "parts": [{"thing": 0, "t": [0, len(tri)]}]}, {k: np.array(v, t) for k, v, t in (("P", P, float), ("N", n, float), ("uv2", uv, float), ("tri", tri, int))}


def test_repairs():
    s = .7071; D, Z = quads([([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 0, 1], (10, 10, 150, 150)),                       # a front, lit
                             ([[0, 1, -.001], [1, 1, -.001], [1, 1, 0], [0, 1, 0]], [0, s, s], (10, 170, 150, 170.2)),              # its bevel, thinner than a point
                             ([[0, 0, -.02], [1, 0, -.02], [1, 1, -.02], [0, 1, -.02]], [0, 0, -1], (160, 10, 250, 100)),            # the back, against a wall: dark
                             ([[0, 0, .1], [1, 0, .1], [1, .02, .1], [0, .02, .1]], [0, 0, 1], (10, 200, 150, 203))])               # a narrow strip
    I = patches.find(D, Z, N); w = I["wide"][I["part"][[0, 4, 8, 12]]]; assert np.allclose(w, [140, .2, 90, 3], atol=.02)
    r = np.random.default_rng(0); A = np.zeros((N, N, 3), np.float32); A[8:152, 8:152] = .5; A[8:102, 158:252] = .001; A[199:205, 8:152] = 1 + r.normal(0, .3, (6, 144, 1)); b = patches.brightness(I, Z, [A]); uv, far = patches.borrow(I, Z, b); at = lambda u: A[(u[:, 1] * N).astype(int), (u[:, 0] * N).astype(int), 0]
    assert far == 0 and np.allclose(at(uv[4:8]), .5) and np.array_equal(uv[:4], Z["uv2"][:4]); M, G = patches.outline(I, Z); B = patches.even(A, I, M, G)
    assert B[201, 20:140].std() < .4 * A[201, 20:140].std() and abs(B[201, 20:140].mean() - 1) < .1 and np.array_equal(B[:190], A[:190])
