"""Photo + box + points -> mask -> mesh -> cleaned -> placed in the room.

    .venv/bin/python -m roomtwin.softmesh rooms/room1/soft_tasks.json rooms/room1/parts/soft.json [--only id,id] [--look DIR] [--force]

Reads what to do from the task file (docs/soft-objects.md), writes one .npz per object into its "meshes" folder and the room.json
fragment. Every object is rebuilt only when its settings, its masks or this package changed.
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from . import build, kit

ROOT = Path(__file__).resolve().parents[2]


def masks(tasks, path, out, only):
    """SAM when it is installed, else GrabCut from the same box and points (rougher, but no download)."""
    from .masks import jobs, key
    names = [(n, v, p) for i, n, v, p in jobs(tasks) if not only or i in only]; stamp = out / "prompts.json"; done = json.loads(stamp.read_text()) if stamp.exists() else {}
    todo = [t for t in names if done.get(t[0]) != key(t[2]) or not (out / f"{t[0]}.png").exists()]
    if not todo: return
    py = ROOT / "envs/objgen/bin/python"
    if py.exists() and any("poly" not in q for _, _, p in todo for q in p) and not os.environ.get("ROOMTWIN_NO_SAM"):
        subprocess.run([sys.executable, str(ROOT / "roomtwin/gpulock.py"), "--", str(py), str(ROOT / "roomtwin/softmesh/masks.py"), str(path), str(out)] + (["--only", ",".join(only)] if only else []), check=True)
    else:
        import cv2
        from .masks import photo
        out.mkdir(parents=True, exist_ok=True)
        for n, v, p in todo: cv2.imwrite(str(out / f"{n}.png"), build.by_hand(np.asarray(photo(next((ROOT / tasks["photos"]).glob(v + ".*")))), p) * 255); done[n] = key(p)
        stamp.write_text(json.dumps(done, indent=0)); print("masks: GrabCut (SAM 2.1 is not installed, see methods/midi/setup.sh)")


def main():
    ap = argparse.ArgumentParser(prog="roomtwin.softmesh"); ap.add_argument("tasks"); ap.add_argument("fragment"); ap.add_argument("--only"); ap.add_argument("--look"); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    T = json.load(open(a.tasks)); only = a.only.split(",") if a.only else None; meshes = ROOT / T["meshes"]; meshes.mkdir(parents=True, exist_ok=True); mdir = meshes / "masks"; masks(T, a.tasks, mdir, only)
    code = b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")) if p.name not in ("__main__.py", "look.py", "drape.py", "cloth.py")); R = build.Room(T, ROOT, mdir, meshes); old = json.load(open(a.fragment)) if Path(a.fragment).exists() else {"objects": []}
    out = {o["id"]: o for o in old["objects"]}; cache = meshes / "cache.json"; C = json.loads(cache.read_text()) if cache.exists() else {}
    for t in T["objects"]:
        if only and t["id"] not in only: continue
        files = sorted(mdir.glob(f"{t['id']}.*.png")) + (sorted(mdir.glob(f"{t['under']}.*.png")) if "under" in t else [])
        h = hashlib.sha1(json.dumps(t, sort_keys=True).encode() + code + b"".join(f.read_bytes() for f in files)).hexdigest()
        if not a.force and C.get(t["id"], {}).get("hash") == h and all(i in out for i in C[t["id"]]["ids"]): print(f"{t['id']}: cached"); continue
        res = R.make(t); C[t["id"]] = {"hash": h, "ids": [o["id"] for o in res]}; out |= {o["id"]: o for o in res}; cache.write_text(json.dumps(C))
    rel = os.path.relpath(meshes, Path(a.fragment).resolve().parent.parent); L = list(out.values())
    for o in L: o["mesh"] = f"{rel}/{Path(o['mesh']).name}"
    Path(a.fragment).parent.mkdir(parents=True, exist_ok=True)
    text = kit.dumps({"objects": L}); Path(a.fragment).write_text(text + "\n"); print(f"{a.fragment}: {len(L)} objects")
    if a.look: R.look(L, Path(a.look), only)


if __name__ == "__main__":
    main()
