"""The research's hand-made frames (docs/research/composition_checks/sanity.py: its own ray caster, its own room) judged by the engine's
terms: every good frame must beat every bad one, and the planted fault must be among the first two fixes."""
import importlib.util, pathlib, sys
import numpy as np
from roomtwin.compose import terms, view
from roomtwin.compose.scene import OUTLINE

HERE = pathlib.Path(__file__).resolve().parents[2] / "docs/research/composition_checks"
FAULT = {"turned 30 deg, facing out": ("face the near edge",), "0.75 m on the 1x": ("the phone is only", "closer than"), "eyes at 58%": ("your eyes sit",), "head cut off": ("cut off",),
         "off at the edge": ("too close to the", "edge"), "camera low": ("looks up at",), "camera high": ("looks down on",), "rolled": ("not level",), "lamp pole": ("grow out of your head",),
         "shelf edge": ("line through your head",), "against the wall": ("between you and what is behind",), "dark shirt and hair": ("blend into",), "colour of the skin": ("blend into",),
         "60 small things": ("busy", "grow out of", "line through"), "bright window": ("bright", "blend into"), "monitor in front": ("blocks your face", "covers")}


def frames():
    sys.path.insert(0, str(HERE))
    try:
        import sanity
    finally:
        sys.path.pop(0)
    yield from sanity.cases()


def judge(v, shot):
    """The engine's score of ready-made buffers, the way real render passes would be fed in."""
    s, cam = v["subj"], v["cam"]; H, W = v["ids"].shape; asp = W / H; col = terms.SHOTS.index(shot); raw, ext, T = np.zeros(terms.NT), np.zeros(view.NX), np.zeros(terms.NT)
    hh = s["chin"][1] - s["crown"][1]; ids = v["ids"]; n = ids.max() + 1; meta = v["meta"]
    raw[terms.VERTICALS] = np.degrees(np.arctan(W / 2 / cam["fx"] * np.tan(np.radians(abs(cam["pitch"]))))); raw[terms.CROP] = 9; raw[terms.FACING] = abs(s["yaw"]); raw[terms.LOOKROOM] = -1 if abs(s["yaw"]) <= 12 else (1 - s["eyes"][0] if s["yaw"] > 0 else s["eyes"][0])
    raw[terms.SIZE], raw[terms.EYELINE], raw[terms.PLACE_X], raw[terms.DISTANCE], raw[terms.ELEVATION], raw[terms.STRETCH] = hh, s["eyes"][1], s["eyes"][0], s["D"], s["elev"], 1 / np.cos(np.radians(s["theta"])) - 1
    ext[view.HH], ext[view.HX], ext[view.HY], ext[view.VE], ext[view.VCROWN], ext[view.VCHIN], ext[view.VNECK] = hh, s["eyes"][0] * asp, (s["crown"][1] + s["chin"][1]) / 2, s["eyes"][1], s["crown"][1], s["chin"][1], s["neck"][1]
    ext[view.ZE], ext[view.RISE] = s["D"] * np.cos(np.radians(s["theta"])), s["D"] * np.sin(np.radians(s["elev"])); hw = .72 * hh / asp / 2
    bits = terms.arithmetic(raw, col, W < H, s["crown"][1], s["chin"][1], s["eyes"][0] - hw, s["eyes"][0] + hw) | (terms.ROLLED if abs(cam["roll"]) > 1.5 else 0)
    subj = np.isin(ids, [i for i, m in meta.items() if m.get("subject")]); face = ids == 100; tab = lambda k: np.array([float(meta.get(i, {}).get(k, 0)) for i in range(n)])
    buf = dict(lab=v["lab"], subj=subj, z=np.where(v["depth"] > 0, v["depth"], 50.), group=ids, detail=np.zeros(ids.shape), rival=tab("rival"), frame=tab("opening"), nice=np.array([float(meta.get(i, {}).get("cls") in ("shelf", "plant")) for i in range(n)]), hidden=(1 - s["vis"], 0., 0.), quiet=np.zeros(ids.shape, bool), cover=np.ones(n), lux=200.,
               outline=np.array([0. if meta.get(i, {}).get("cls", "wall") in ("wall", "floor", "ceiling") else OUTLINE for i in range(n)]),
               face_L=float(np.median(v["lab"][..., 0][face])) if face.any() else 60.)
    words = view.measure(buf, ext, col, raw); bits |= view.picture_bits(1 - s["vis"], words["foreground"], col); terms.grade(raw, col, W < H, T, terms.NT)

    class N:
        groups = [None] * n
        def name(self, g): return meta.get(int(g), {}).get("cls", "thing")
    return view.result(T, raw, words, bits, col, None, N().name, ext)


def test_bad_frames_lose_and_name_their_fault():
    good, bad, missed = [], [], []
    for name, v, shot in frames():
        r = judge(v, shot); print(f"{r['total']:5.1f} {name}  {r['fix'][:2]}"); (good if name.startswith("GOOD") else bad).append(r["total"])
        if name.startswith("bad"):
            want = next(w for k, w in FAULT.items() if k in name)
            if not any(w in f for f in r["fix"][:2] for w in want): missed.append((name, r["fix"], r["terms"]))
    print("lowest good", min(good), "highest bad", max(bad)); assert min(good) > max(bad) + 3
    assert not missed, missed
