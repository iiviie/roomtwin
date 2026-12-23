"""python -m roomtwin.direct rooms/demo/room.json                        plans for the evening and the day, sideways and upright, and prints them
   ... --write                                                         puts them into room.json (and into parts/, when the room is built from parts)
   ... --improve "1 Desk talk"                                         what would make this shot better (a shot of room.json, or a file with one)"""
import argparse, json, pathlib, sys
from . import GROUPS, improve, plan, save


def show(s, p=None):
    print(f"\n{s['score']:3d}  {s['name']}   [{s['lens']}, {s['aspect']}; frame {s['scores']['frame']}, light {s['scores']['light']}]\n     idea: {s['idea']['name']}. {s['idea']['why']}")
    for w in s["why"][1:]: print("     +", w)
    if s["but"]: print("     -", s["but"])
    for i, w in enumerate(s["steps"]): print(f"     {i + 1}. {w}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roomtwin.direct", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("room"); ap.add_argument("--when", default="night,day"); ap.add_argument("--aspect", default="16:9,9:16"); ap.add_argument("--group", choices=GROUPS); ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--improve", metavar="SHOT"); ap.add_argument("--out", help="write the answer as a file instead"); a = ap.parse_args(argv); J = json.loads(pathlib.Path(a.room).read_text()); out = []
    if a.improve:
        v = next((s for s in J["shots"] if s["name"] == a.improve), None) or json.loads(pathlib.Path(a.improve).read_text()); r = improve(J, v, a.when.split(",")[0]); n = r["now"]; print(f"Now {n['score']} points (frame {n['scores']['frame']}, light {n['scores']['light']})"); [print("  +", t) for t in n["good"]]; [print("  -", t) for t in n["bad"]]
        for c in r["changes"]: print(f"  {c['gain']:+d} -> {c['score']}: {c['say']}")
        print(r["note"]); [show(s) for s in r["shots"]]; out = [r]
    else:
        for w in a.when.split(","):
            for f in a.aspect.split(","):
                p = plan(J, a.group, w, f, a.k); out.append(p); print(f"\n=== {'by day' if w == 'day' else 'in the evening'}, {f}: {p['note']}"); [show(s) for s in p["shots"]]
    if a.out: pathlib.Path(a.out).write_text(json.dumps(out[0] if len(out) == 1 else out, indent=1, ensure_ascii=False))
    if a.write: save(a.room, out); print(f"\nwritten into {a.room}")


if __name__ == "__main__": sys.exit(main())
