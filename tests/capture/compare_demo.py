"""How far is a room made by `roomtwin new` from the truth? For the invented rooms, whose cameras and walls are known.

    .venv/bin/python tests/capture/compare_demo.py work/capture/rooms/demo14
    .venv/bin/python tests/capture/compare_demo.py work/capture/rooms/x altbau          # a room of tests/capture/rooms/

cameras  after the best similarity transform: errors of the shape, independent of scale
scale    size of our room / true size
walls    each true wall against the nearest found one, once as delivered, once with the scale error taken out
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roomtwin import spec                                      # noqa: E402
from roomtwin.align import align_cameras                       # noqa: E402
from roomtwin.capture.rooms import Room                        # noqa: E402

HERE = Path(__file__).resolve().parent


def compare(path, truth=HERE / "demo_cams.json", scene=HERE.parents[1] / "rooms/demo/room.json"):
    room, T = Room(path), {c["name"]: c for c in json.loads(Path(truth).read_text())}
    V, J, S = room.views(), json.loads(Path(scene).read_text()), room.shell()
    C = lambda c: -np.array(c["R"]).T @ np.array(c["t"])
    a = align_cameras(np.array([T[n]["R"] for n in V]), np.array([C(T[n]) for n in V]), np.array([v.R for v in V.values()]), np.array([v.C for v in V.values()]))
    s, R, t = a["s"], a["R"], a["t"]                           # true room -> our frame: x = s R X + t
    out = dict(scale_error_pct=100 * (s - 1), camera_mm_median_max=[float(np.median(a["pos_err"]) * 1000 / s), float(a["pos_err"].max() * 1000 / s)],
               rotation_deg_median_max=[float(np.median(a["rot_err_deg"])), float(a["rot_err_deg"].max())],
               floor_tilt_deg=float(np.degrees(np.arccos(np.clip(R[1, 1], -1, 1)))), floor_height_cm=float(100 * t[1]),
               camera_heights_m=[round(float(v.C[1]), 2) for v in V.values()])
    if not S:
        return out
    out["ceiling_m"] = dict(ours=S["H"], true=J["room"]["height"], ours_without_scale_error=S["H"] / s)
    W = []
    ours = [dict(n=np.array(w["n3"]), d=w["d3"], L=w["length_m"], i=w["index"], sigma=w.get("sigma_fused_m")) for w in S["walls"]]
    for w in spec.walls(J):
        n = R @ np.array([w["n"][0], 0, w["n"][1]]); m = np.array([*((w["A"] + w["B"]) / 2)]); M = s * R @ np.array([m[0], 1.0, m[1]]) + t
        near = [(abs(o["n"] @ M + o["d"]), o) for o in ours if o["n"] @ n > .9]
        if not near:
            W.append(dict(wall=w["i"], found=False)); continue
        o = min(near, key=lambda q: q[0])[1]
        W.append(dict(wall=w["i"], ours=o["i"], offset_cm=round(float(-(o["n"] @ M + o["d"]) / s * 100), 1), angle_deg=round(float(np.degrees(np.arccos(np.clip(o["n"] @ n, -1, 1)))), 2),
                      length_true=round(w["L"], 3), length_ours=round(o["L"], 3), sigma_cm=round(100 * (o["sigma"] or 0), 1)))
    out["walls"] = W
    p = np.array(J["room"]["polygon_xz"]); q = np.roll(p, -1, 0)
    out["area_m2"] = dict(ours=S["floor_area_m2"], true=float(abs(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])) / 2))
    out["openings"] = [dict(kind=o["kind"], wall=o["wall"], width=round(o["width_m"], 2), y=[round(o["y0"], 2), round(o["y1"], 2)]) for o in S["openings"]]
    return out


if __name__ == "__main__":
    names = [HERE / f"rooms/{sys.argv[2]}{e}.json" for e in ("_cams", "")] if len(sys.argv) > 2 else []
    print(json.dumps(compare(sys.argv[1], *names), indent=1))
