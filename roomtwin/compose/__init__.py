"""compose: what is a good frame in this room, and why. See docs/compose.md.

    score_view(J, view)      one frame: points, reasons, fixes        (numpy only: also inside Blender)
    find_shots(J, k=6, ...)  the best different shots of a room       (needs numba)
    backdrops(J)             which wall or corner to sit in front of  (needs numba)
"""
from .view import score_view


def find_shots(J, *a, **k):
    from .search import find_shots as f
    return f(J, *a, **k)


def backdrops(J, *a, **k):
    from .backdrop import backdrops as f
    return f(J, *a, **k)
