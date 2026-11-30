import numpy as np
from roomtwin.export_colmap import rotmat_to_qvec


def qvec_to_rotmat(q):  # COLMAP's qvec2rotmat
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def test_qvec_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        q = rotmat_to_qvec(Q)
        assert q[0] >= 0
        assert np.allclose(qvec_to_rotmat(q), Q, atol=1e-6)
