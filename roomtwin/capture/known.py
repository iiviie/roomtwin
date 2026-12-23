"""Lengths the owner measured, marked in the photos: a JSON file for `--known-file`, or the "lengths" of answers.json.

    {"units": "pixels",                                   # full photo pixels; "sheet" = the grid numbers of the task sheets
     "lengths": [{"name": "desk width", "metres": 1.22,
                  "points": {"IMG_1": [[812, 1490], [2110, 1523]], "IMG_4": [[...], [...]]}}],
     "objects": [{"kind": "macbook_pro_14_2021", "corners": {"IMG_1": [[x, y] x 4], ...}}]}      # see roomtwin.references

Each end must be marked in at least two photos taken from different places. room1's own annotation file (macbook.json,
with "placements") works too.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

from ..geometry import projection_matrix, triangulate_refine
from ..recon_format import camera_centers
from .scale import KNOWN_SIGMA, known_sigma

SHEET_LONG = 1536


def triangulate(rec, points):
    """{photo: (x, y) full pixels} -> 3D point in the frame of rec, worst pixel error, largest angle between rays (deg)."""
    names = [str(n) for n in rec["names"]]
    use = [names.index(n) for n in points if n in names]
    if len(use) < 2:
        raise ValueError(f"marked in {len(use)} of the room's photos, 2 are needed")
    px = [np.asarray(points[names[i]], float)[:2] for i in use]
    X, err = triangulate_refine([projection_matrix(rec["K"][i], rec["R"][i], rec["t"][i]) for i in use], px)
    rays = X - camera_centers(np.asarray(rec["R"])[use], np.asarray(rec["t"])[use])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return X, float(err.max()), float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))


def marked_lengths(rec, source):
    """-> [(name, length in the units of rec, metres, relative sigma)]"""
    J = json.loads(Path(source).read_text()) if not isinstance(source, dict) else source
    if "placements" in J or "images" in J:
        from ..scale import load_rulers, metric_scale
        r = metric_scale(rec, load_rulers(source))
        return [("MacBook lid", 1.0, r["scale"], KNOWN_SIGMA)]
    size = {str(n): max(w, h) for n, w, h in zip(rec["names"], rec["width"], rec["height"])}
    k = {n: s / SHEET_LONG if J.get("units") == "sheet" else 1.0 for n, s in size.items()}
    out = []

    def corners(marks, count, what):
        X = []
        for i in range(count):
            try:
                x, err, angle = triangulate(rec, {n: np.asarray(p[i], float)[:2] * k[n] for n, p in marks.items() if n in k})
            except ValueError as e:
                raise SystemExit(f"{what}: {e}")
            worst = err / max(size.values()) * SHEET_LONG
            if worst > 12:
                raise SystemExit(f"{what}: end {i + 1} does not fit between the photos ({worst:.0f} px off on a {SHEET_LONG} px photo). "
                                 "Was the same point marked in each?")
            if angle < 3:
                raise SystemExit(f"{what}: the photos it is marked in were taken from nearly the same place. Mark it in another one.")
            X.append(x)
        return np.array(X)
    for q in J.get("lengths", []):
        X = corners(q["points"], 2, q["name"])
        out.append((q["name"], float(np.linalg.norm(X[1] - X[0])), float(q["metres"]), known_sigma(q["metres"])))
    for q in J.get("objects", []):
        from ..references import KNOWN_OBJECTS
        if q["kind"] not in KNOWN_OBJECTS:
            raise SystemExit(f"unknown reference object {q['kind']!r}. Known: {', '.join(KNOWN_OBJECTS)}")
        o, X = KNOWN_OBJECTS[q["kind"]], corners(q["corners"], 4, q["kind"])
        w = (np.linalg.norm(X[1] - X[0]) + np.linalg.norm(X[2] - X[3])) / 2; d = (np.linalg.norm(X[2] - X[1]) + np.linalg.norm(X[3] - X[0])) / 2
        ratio = w / d / (o["width_m"] / o["depth_m"]) - 1
        if abs(ratio) > 0.05:
            raise SystemExit(f"{q['kind']}: its sides come out {100 * ratio:+.0f} % off in proportion. Corner order is {o['corner_order']}")
        out.append((q["kind"], float(w + d), o["width_m"] + o["depth_m"], KNOWN_SIGMA))
    if not out:
        raise SystemExit("the file with known lengths has no \"lengths\" and no \"objects\"")
    return out
