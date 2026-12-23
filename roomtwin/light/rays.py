"""The one inner loop of the light engine that takes most of its time: does furniture stand between two points? Compiled when numba is loaded anyway (the shot search needs it);
the light alone stays with numpy, like in Blender. engine.py has the same test in numpy."""
import functools, os, sys
import numpy as np


def hit_boxes(p, d, B, eps):
    """bool per ray p + t d, 0 < t < 1: does it pass through one of the boxes (x y z half-sizes cos sin)? None: nobody has loaded numba."""
    return None if "numba" not in sys.modules or os.environ.get("ROOMTWIN_NO_NUMBA") else _compiled()(*(np.ascontiguousarray(a) for a in (p, d, B)), eps)


@functools.cache
def _compiled():
    import numba as nb
    nb.set_num_threads(min(4, nb.config.NUMBA_NUM_THREADS))

    @nb.njit(cache=True, parallel=True, fastmath=True)
    def run(p, d, B, eps):
        out = np.zeros(len(p), np.bool_)
        for i in nb.prange(len(p)):
            for j in range(len(B)):
                b = B[j]; x, y, z = p[i, 0] - b[0], p[i, 1] - b[1], p[i, 2] - b[2]; t0, t1 = 0., 1.
                for a, v, h in ((y, d[i, 1], b[4]), (b[6] * x - b[7] * z, b[6] * d[i, 0] - b[7] * d[i, 2], b[3]), (b[7] * x + b[6] * z, b[7] * d[i, 0] + b[6] * d[i, 2], b[5])):
                    if abs(v) < 1e-9: v = 1e-9
                    v = 1 / v; m = -a * v; r = (h - eps) * abs(v); t0, t1 = max(t0, m - r), min(t1, m + r)
                    if t0 >= t1: break
                if t0 < t1: out[i] = True; break
        return out
    return run
