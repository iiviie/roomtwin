"""jit: numba's compiler when it is installed, else nothing. The small formulas marked @jit are therefore ONE piece of code
that runs compiled in the search and as plain Python inside Blender (which has numpy but no numba)."""
import os

try:
    if os.environ.get("ROOMTWIN_NO_NUMBA"):
        raise ImportError
    from numba import njit
    HAVE_NUMBA = True
    jit = njit(cache=True)
except ImportError:
    HAVE_NUMBA = False

    def jit(f):
        return f
