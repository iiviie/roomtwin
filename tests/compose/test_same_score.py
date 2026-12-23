"""One score, two implementations: numpy (explains) and numba (searches) must agree within 0.5 points on random views; and the numpy one must
run without numba, as in Blender."""
import math, os, pathlib, subprocess, sys
import numpy as np, pytest
from roomtwin import spec
from roomtwin.compose import framing, terms, view
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from random_rooms import make_room

ROOT = pathlib.Path(__file__).resolve().parents[2]
fast = pytest.importorskip("roomtwin.compose.fast")


def random_views(S, n, aspect, r):
    """Roughly aimed random views: person standing or on the chair, chair at home or away, or a thing."""
    lens, crop = framing.lenses(S.J); lo, hi = S.poly.min(0) + .3, S.poly.max(0) - .3; out = []; kinds = [S.pose("standing"), S.pose("talking", .47), S.pose("seated", .3)]
    while len(out) < n:
        x, z, cx, cz = *r.uniform(lo, hi), *r.uniform(lo, hi); cy = r.uniform(.5, 2.)
        if math.hypot(x - cx, z - cz) < .5 or not (spec.inside(S.J, x, z) and spec.inside(S.J, cx, cz)): continue
        V = np.full(view.NV, -1.); V[view.TU], V[view.TV] = framing.half_tans(r.choice(list(lens.values())), aspect, crop); V[[view.CX, view.CY, view.CZ]] = cx, cy, cz; u, v = r.uniform(.3, .7), r.uniform(.25, .5)
        if r.random() < .2 and S.heroes:
            h = r.integers(len(S.heroes)); b = S.A.boxes[S.A.hero_box[h]].mean(0); V[view.HERO], V[view.CHAIR] = h, 2; at = b[:3]
        else:
            k = r.integers(3); V[[view.PX, view.PZ, view.PYAW, view.POSE, view.CHAIR]] = x, z, math.atan2(cx - x, cz - z) + r.uniform(-1, 1), kinds[k], [2 * r.integers(2), 1, 0][k]; e = S.A.marks[kinds[k], 1]
            at = x + math.sin(V[view.PYAW]) * e[2], e[1], z + math.cos(V[view.PYAW]) * e[2]
        V[view.YAW], V[view.PITCH], _, ok = framing.aim(cx, cy, cz, *at, u, v, V[view.TU], V[view.TV])
        if ok: out.append(V)
    return np.array(out)


@pytest.mark.parametrize("aspect,height", [("16:9", 54), ("9:16", 54), ("16:9", 180)])
def test_numpy_and_numba_agree(aspect, height):
    r = np.random.default_rng(height); worst = 0; shown = 0
    for J in (spec.load(ROOT / "rooms/demo/room.json"), make_room(3), make_room(6, 17)):
        for preset in list(J["light_presets"])[:2]:
            S = view.Scene(J, preset); P = random_views(S, 60 if height < 100 else 25, aspect, r); A = S.A; allowed = np.ones(4, bool); W, H = view.frame_size(*P[0, [view.TU, view.TV]], height); out, _ = fast.evaluate(A, P, allowed, W, H)
            for V, o in zip(P, out):
                raw, ext, T = np.zeros(terms.NT), np.zeros(view.NX), np.zeros(terms.NT); W1, H1 = view.frame_size(V[view.TU], V[view.TV], height); col, bits = view.arithmetic(A, V, allowed, raw, ext)
                if col < 0 or bits: assert o[0] == 0; continue
                ids, iz, hidden, _ = view.render(A, V, W1, H1); notes = {}; lab = view.shade(A, V, ids, notes); words = view.measure(view.buffers(A, ids, iz, lab, hidden, col, V, notes), ext, col, raw)
                bits |= view.picture_bits(hidden[0], words["foreground"], col); terms.grade(raw, col, W1 < H1, T, terms.NT); mine = 0. if bits else terms.total(T, raw, col, False); assert bits == o[2]; shown += 1
                worst = max(worst, abs(mine - o[0])); assert abs(mine - o[0]) < .5, (J.get("note"), V, dict(zip(terms.NAMES, zip(T.round(3), o[fast.OUT_T:].round(3)))))
    print("largest difference", worst, "points over", shown, "views"); assert shown > 60


def test_runs_without_numba():
    code = ("import sys; from roomtwin import spec; from roomtwin.compose import score_view; J = spec.load('rooms/demo/room.json');"
            "r = score_view(J, dict(J['shots'][0], subject=J['subject'])); assert 'numba' not in sys.modules and 'cv2' not in sys.modules and 'scipy' not in sys.modules; print(r['total'])")
    env = {**os.environ, "ROOMTWIN_NO_NUMBA": "1", "PYTHONPATH": str(ROOT)}; a = float(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout)
    J = spec.load(ROOT / "rooms/demo/room.json"); assert abs(a - view.score_view(J, dict(J["shots"][0], subject=J["subject"]))["total"]) < .11


def test_a_turned_room_has_the_same_light():
    """The search works in a frame along the walls, score_view in the frame of the file: both must see the same brightness, or a shot is found for one reason and explained by another."""
    for n in (2, 3):
        a, b = (view.Scene(J) for J in (make_room(n), make_room(n, 23))); assert np.allclose(a.A.lum, b.A.lum, rtol=1e-3) and np.isclose(a.A.bounce, b.A.bounce)
