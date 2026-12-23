"""python -m roomtwin.fit rooms/room1            fit everything, write room.json, print the table, draw the outlines on every photo
python -m roomtwin.fit rooms/room1 --only desk    the same, and close-ups of these objects (a second or two with --no-overlays)

    sheet rooms/room1 desk [IMG_7280 ...]           gridded close-up of an object in its photos, to read points from (needs its `boxes`)
    sheet rooms/room1 IMG_7280 x0 y0 x1 y1 [...]    the same for any part of a photo, in sheet units
    points rooms/room1 desk                         every point that was read, very close, with a green cross where the fit puts it
    wall rooms/room1 1 IMG_7289 s0 s1 y0 y1         a wall seen straight on with a grid in centimetres: read flat things in metres directly
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


def out_dir(room, out=None):
    """Pictures go to work/<room>/. In a git worktree `work` is shared with everybody, so there they go to work/<worktree>/<room>/."""
    from ..views import ROOT
    if out:
        return Path(out)
    if not room.legacy:
        return room.root / "work"
    return ROOT / "work" / (f"{ROOT.name}/{room.name}" if ROOT.parent.name == "worktrees" else room.name)


def run(argv):
    ap = argparse.ArgumentParser(prog="python -m roomtwin.fit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("room"); ap.add_argument("--only", help="ids, comma separated: draw close-ups of these, and check only these"); ap.add_argument("--depth", action="store_true", help="also use the depth maps in the fit")
    ap.add_argument("--out", help="folder for the pictures"); ap.add_argument("--no-overlays", action="store_true"); a = ap.parse_args(argv)
    from . import draw
    from .assemble import assemble
    from ..capture.rooms import Room
    only = a.only.split(",") if a.only else []; J, answers, views = assemble(a.room, only, a.depth); out = out_dir(Room(a.room), a.out)
    for o in answers["objects"]:
        if o.get("points") and o["id"] in only:
            print("look at", *draw.closeups(J, views, o, out / "closeups"))
    if not a.no_overlays:
        draw.overlays(J, views, out / "overlays"); print(f"look at {out / 'overlays'}/<photo>.jpg and all.jpg")


def sheet(argv):
    import cv2
    from ..capture import sheets
    from ..capture.rooms import Room
    from .assemble import read_answers
    room = Room(argv[0]); views = room.views(); out = out_dir(room) / "sheets"; out.mkdir(parents=True, exist_ok=True)
    if argv[1] in views:
        jobs = [(argv[1], [float(v) for v in argv[k:k + 4]]) for k in range(2, len(argv), 4)]; name = argv[1]
    else:
        o = next(o for o in read_answers(room.root)[0]["objects"] if o["id"] == argv[1]); name = o["id"]; want = argv[2:] or sheets.best_photos(o, views)
        jobs = [(n, [b[0] - 18, b[1] - 18, b[2] + 18, b[3] + 18]) for n, b in o["boxes"].items() if n in want]
    for k, (n, b) in enumerate(jobs):
        f = out / (f"{name}_{n}.jpg" if name != n else f"{n}_{b[0]:.0f}_{b[1]:.0f}.jpg"); sheets.grid_sheet(views[n], b, path=f, title=f"{name} in {n}" if name != n else n); print(f)


def points(argv):
    from ..capture import tasks as T
    from ..capture.rooms import Room
    from . import draw
    from .assemble import read_answers
    from .solve import fit_object
    room = Room(argv[0]); views = room.views(); A, _ = read_answers(room.root); o = next(o for o in A["objects"] if o["id"] == argv[1])
    J = json.loads((room.root / "room.json").read_text()); done = {q["id"]: q for q in J["objects"] + J["lights"]}
    e, P = fit_object(o, J, views, done); at = {}
    if P is not None:
        r, _ = P.predict(P.x); at = {(ob.photo, n): tuple((P.uv[i] + r[i]) / P.unit[i]) for i, (n, ob) in enumerate(P.obs)}
    print(*draw.tiles(views, [(n, k, q[0], q[1]) for n, pts in o["points"].items() for k, q in pts.items()], out_dir(room) / "points" / f"{o['id']}.jpg", fitted=at), sep="\n")


def wall(argv):
    from ..capture.rooms import Room
    from . import draw
    room = Room(argv[0]); J = json.loads((room.root / "base.json").read_text()); f = out_dir(room) / "walls" / f"wall{argv[1]}_{argv[2]}.jpg"
    draw.wall_view(J, room.views()[argv[2]], int(argv[1]), [float(v) for v in argv[3:7]], f); print(f)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
    else:
        {"sheet": sheet, "points": points, "wall": wall}.get(sys.argv[1], lambda a: run(sys.argv[1:]))(sys.argv[2:])
