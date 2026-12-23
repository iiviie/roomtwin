#!/usr/bin/env python3
"""Get a room ready for the browser:

    .venv/bin/python viewer/prepare.py rooms/demo                                         # -> viewer/scenes/demo/
    .venv/bin/python viewer/prepare.py rooms/room1 --shots work/first/shots_16x9.json     # shots from elsewhere, also several files

Starts Blender for the geometry (about a minute) and for the light (half a minute per lamp, and per shot that moves furniture), through the waiting line of
gpulock. Everything is kept in work/viewer/cache: run it again after new shots or light set-ups, and only what is new gets baked. Never edit the result.
"""
import argparse, gzip, hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent; REPO = HERE.parent; sys.path[:0] = [str(REPO), str(HERE)]
import patches, states
from roomtwin import spec

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
STOPS = 13.                                     # brightness range of a light picture: from white down to white / 2^13
SHOT_KEYS = ("name", "pos", "look_at", "yaw_deg", "pitch_deg", "lens", "aspect", "preset", "subject", "shot", "score", "scores", "steady", "why", "but", "fix", "how", "steps", "phone", "moves", "dress", "idea", "guides", "group", "hero", "look", "exposure", "note", "light_why", "by")


def blender(job, cache, lock=True):
    f = cache / f"job_{job['do']}.json"; f.write_text(json.dumps(job)); cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(HERE / "bake.py"), "--", str(f)]
    p = subprocess.Popen(([sys.executable, str(REPO / "roomtwin/gpulock.py"), "--"] if lock else []) + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); log = []
    for line in p.stdout:
        log.append(line)
        if line.startswith(("GEOMETRY", "LIGHT", "[gpulock] wait", "BLEND")): print("  " + line.rstrip(), flush=True)
    if p.wait(): sys.exit("".join(log[-30:]) + f"\nBlender failed ({' '.join(cmd)})")


def encode(A, dither=True):
    """Brightness -> 8 bits per colour on a logarithmic scale. A regular 2 x 2 pattern hides the steps: the page averages 3 x 3 points, which removes it again, and unlike
    noise it packs well. -> picture values, brightness of 255"""
    top = float(np.percentile(A, 99.98)) * 1.05 + 1e-9; v = (1 + np.log2(np.maximum(A, 1e-12) / top) / STOPS) * 255
    if dither: v += np.array([[-3, 1], [3, -1]])[np.indices(A.shape[:2])[0] % 2, np.indices(A.shape[:2])[1] % 2][..., None] / 8
    return np.clip(np.round(v), 0, 255).astype(np.uint8), top


def webp(a, path, **kw):
    Image.fromarray(a).save(path, "WEBP", method=4, **kw); return path.stat().st_size


def pack(D, Z, out):
    """The geometry as one compressed block of bytes and the table that says what is where. Positions are 16 bit inside each thing's own box (a hundredth of a millimetre)."""
    B, at = [], 0

    def put(a):
        nonlocal at
        b = a.tobytes(); b += b"\0" * (-len(b) % 4); B.append(b); at += len(b); return at - len(b)
    parts = {}
    for p in D["parts"]: parts.setdefault(p["thing"], []).append(p)
    for i, t in enumerate(D["things"]):
        s = slice(t["v"][0], sum(t["v"])); P, n = Z["P"][s], t["v"][1]; lo, hi = P.min(0), P.max(0); e = np.maximum(hi - lo, 1e-6); t["at"], t["ext"] = lo.round(5).tolist(), e.round(5).tolist(); q = np.zeros((n, 4), np.uint16); q[:, :3] = np.round((P - lo) / e * 65535); t["n"] = n; t["p"] = put(q)
        q = np.zeros((n, 4), np.int8); q[:, :3] = np.round(np.clip(Z["N"][s], -1, 1) * 127); t["nor"] = put(q)
        if any("map" in D["mats"][p["mat"]] or "rmap" in D["mats"][p["mat"]] for p in parts[i]): t["uv"] = put(Z["uv"][s].astype(np.float32))
        if t["atlas"]: t["uv2"] = put(np.round(np.clip(Z["uv2"][s], 0, 1) * 65535).astype(np.uint16))
        # plain-coloured parts of one thing are drawn together, each corner brings its colour and roughness
        tint = np.zeros((n, 4), np.uint8); groups = {}
        for p in parts[i]:
            m = D["mats"][p["mat"]]; tri = Z["tri"][p["t"][0]:sum(p["t"])]; plain = m["k"] == "plain" and "map" not in m and "rmap" not in m and not m.get("metal"); c = np.clip(m["color"], 0, 1)
            tint[np.unique(tri)] = [*np.round(np.sqrt(c) * 255), round(m["rough"] * 255)]; groups.setdefault((("plain", m.get("spec", .5)) if plain else p["mat"], p.get("sheet", False)), []).append(tri)
        t["tint"] = put(tint); t["draw"] = []
        for (k, sheet), tri in groups.items():
            tri = np.concatenate(tri); small = n < 65536; t["draw"].append({"mat": -1 if isinstance(k, tuple) else k, **({"spec": k[1]} if isinstance(k, tuple) else {}), "i": put(tri.astype(np.uint16 if small else np.uint32).ravel()), "count": int(tri.size), "wide": not small, **({"sheet": 1} if sheet else {})})
        t.pop("v")
    raw = b"".join(B); (out / "room.bin.gz").write_bytes(gzip.compress(raw, 6)); return len(raw)


def judge(J, shots, of, S):
    """Points and reasons for shots that came without them, from the same functions that score live."""
    import serve
    for s, n in zip(shots, of):
        q = s.setdefault("scores", {}); q.setdefault("frame", s.get("score"))
        if not (s.get("subject") or s.get("hero")) or (q["frame"] is not None and q.get("light") is not None and s.get("why")): continue
        try: r = serve.score(J, {}, {**s, "preset": S[n]["preset"], "moves": S[n]["moves"]}, 180)
        except Exception as e: print(f"  {s['name']}: no score ({type(e).__name__}: {e})"); continue
        if q["frame"] is None: q["frame"] = r["frame"]["total"]; s.setdefault("why", r["frame"]["why"]); s.setdefault("fix", r["frame"]["fix"])
        if q.get("light") is None and r["light"]: q["light"] = r["light"]["total"]; s["light_why"] = r["light"]["why"]
        s.setdefault("shot", r["frame"]["shot"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("room", help="folder with room.json, or the file"); ap.add_argument("--shots", nargs="*", default=[], help="JSON files with shots (a list, or a room.json); default: the shots in room.json"); ap.add_argument("--out"); ap.add_argument("--name")
    ap.add_argument("--session"); ap.add_argument("--atlas", type=int, default=2048); ap.add_argument("--spp", type=int, default=20, help="light samples per point of the atlas"); ap.add_argument("--spp-corner", type=int, default=96); ap.add_argument("--no-lock", action="store_true"); ap.add_argument("--cache", default=str(REPO / "work/viewer/cache")); a = ap.parse_args(argv); t0 = time.time()
    f = pathlib.Path(a.room); f = f / "room.json" if f.is_dir() else f; name = a.name or f.resolve().parent.name; J = spec.for_session(spec.load(f), a.session); root = str(f.resolve().parent); out = pathlib.Path(a.out or HERE / "scenes" / name); shots = list(J.get("shots") or []) if not a.shots else []
    for s in a.shots: q = json.loads(pathlib.Path(s).read_text()); J.setdefault("light_presets", {}).update(q.get("light_presets") or {} if isinstance(q, dict) else {}); shots += q["shots"] if isinstance(q, dict) else q
    people = [s for s in shots if not s.get("hero") and s.get("group") != "detail"]; base = J.get("subject") or {}
    if base and not base.get("hidden"): [s.setdefault("subject", {k: v for k, v in base.items() if k != "hidden"}) for s in people]      # as the Blender side does: a shot without its own person shows the room's
    shots = spec.in_order(shots); S, L, of, bodies = states.plan(J, shots); persons = states.persons(J, shots); wbs = sorted({p["wb"] for p in (J.get("light_presets") or {}).values() if p.get("wb")} | {5000})
    files = {o["mesh"]: os.path.getmtime(q) for o in J["objects"] if o.get("mesh") and os.path.exists(q := os.path.join(root, os.path.expanduser(o["mesh"])))}; code = hashlib.sha1((HERE / "bake.py").read_bytes().split(b"# ---- light")[0]).hexdigest()
    cache = pathlib.Path(a.cache) / f"{name}-{states.key(J['room'], J['objects'], J.get('look'), bodies, persons, wbs, files, a.atlas, code)}"; cache.mkdir(parents=True, exist_ok=True); job = {"earlier": [str(p.parent) for p in sorted(pathlib.Path(a.cache).glob(f"{name}-*/geo.npz"), key=os.path.getmtime, reverse=True)], "room": J, "root": root, "cache": str(cache), "bodies": bodies, "persons": persons, "wb": wbs, "atlas": a.atlas}
    print(f"{name}: {len(shots)} shots, {len(S)} light set-ups, {len(L)} light layers", flush=True)
    if not (cache / "geo.json").exists(): blender({**job, "do": "geometry"}, cache, not a.no_lock)
    D, Z = json.loads((cache / "geo.json").read_text()), np.load(cache / "geo.npz"); ld = pathlib.Path(a.cache) / f"light-{name}-{states.key(D['base'], a.atlas, a.spp, a.spp_corner, states.BAKE)}"
    while any(not (ld / f"{k}.npz").exists() for k in L): blender({**job, "do": "light", "layers": L, "light_dir": str(ld), "spp": a.spp, "spp_corner": a.spp_corner, "minutes": 6}, cache, not a.no_lock)

    # ---- write everything for the browser into a fresh folder, then swap it in
    out.parent.mkdir(parents=True, exist_ok=True); tmp = pathlib.Path(tempfile.mkdtemp(prefix=".new-", dir=out.parent)); [(tmp / d).mkdir() for d in ("tex", "light")]; size = {}
    Z = dict(Z); I = patches.find(D, Z, a.atlas); lost = 0
    if I: M, G = patches.outline(I, Z); uv2, lost = patches.borrow(I, Z, patches.brightness(I, Z, (np.load(ld / f"{k}.npz")["atlas"] for k in L))); w = I["wide"]; print(f"  light picture: {len(w)} patches, {(w < patches.THIN).sum()} hair-thin ones borrow from a neighbour ({lost} of them from further away), {((w >= patches.THIN) & (w < patches.WIDE)).sum()} narrow ones evened out", flush=True); Z["uv2"] = uv2
    raw = pack(D, Z, tmp); size["geometry"] = (tmp / "room.bin.gz").stat().st_size; (tmp / "film.bin").write_bytes(Z["lut"].tobytes()); size["textures"] = 0
    for q in D["mats"] + D["views"]:
        for k in ("map", "rmap", "dusk", "day"):
            if q.get(k): g = q[k].replace(".png", ".webp"); im = Image.open(cache / "tex" / q[k]); size["textures"] += webp(np.asarray(im.convert("L" if k == "rmap" else "RGB")), tmp / "tex" / g, quality=82); q[k] = g
        q.pop("spec_", None)
    n_corner = sum(t["n"] for t in D["things"] if not t["atlas"] and t["role"] in ("room", "object")); W = 1024; H = -(-D["texels"] // W); layers = {}; size["light"] = 0; by_id = {t["body"]: t["id"] for t in D["things"] if t["role"] == "lamp"}
    for k in sorted(L, key=lambda k: "moves" in L[k]):      # lamps first, then what serves a single shot
        q = np.load(ld / f"{k}.npz"); C = np.zeros((D["texels"], 3), np.float32); C[:n_corner] = q["corner"]
        for t in D["things"]:
            if t["role"] != "lamp": continue
            v = q["lamp_" + t["body"]] if "lamp_" + t["body"] in q else next((q["lamp_" + b].mean(0, keepdims=True) for b, l in by_id.items() if l == t["id"] and "lamp_" + b in q), 0); C[t["texel"]:t["texel"] + t["n"]] = v      # a body made after this layer was baked: near enough
        A = q["atlas"].astype(np.float32); A, ta = encode((patches.even(A, I, M, G) if I else A)[::-1]); C, tc = encode(np.concatenate([C, np.zeros((H * W - len(C), 3), np.float32)]).reshape(H, W, 3), dither=False); size["light"] += webp(A, tmp / "light" / f"{k}.webp", **(dict(lossless=True, quality=60) if size["light"] < 20e6 else dict(quality=86)))      # small and lossy leaves faint blocks on plain walls: only when there are very many
        size["light"] += webp(C, tmp / "light" / f"{k}_c.webp", lossless=True); layers[k] = {"top": ta, "top_c": tc, "mean": float(np.mean(q["atlas"][q["atlas"].max(-1) > 0].astype(np.float32)))}
    judge(J, shots, of, S); keep = lambda s: {k: s[k] for k in SHOT_KEYS if k in s}; walls = [{"a": w["A"].tolist(), "b": w["B"].tolist(), "n": w["n"].tolist()} for w in spec.walls(J)]
    scene = {"schema": "roomtwin.viewer/1", "name": name, "stops": STOPS, "corner_w": W, "corner_h": H, "atlas": a.atlas, "room": {"polygon": J["room"]["polygon_xz"], "height": J["room"]["height"], "main_yaw": round(spec.main_yaw(J), 3), "openings": [{k: o[k] for k in ("wall", "kind", "s0", "s1", "y0", "y1") if k in o} for o in J["room"].get("openings", [])], "walls": walls},
             "objects": [{"id": o["id"], "name": o.get("name", o["id"].replace("_", " ")), "kind": o["kind"], "pos": o["pos"], "yaw_deg": o.get("yaw_deg", 0), "size": spec.size_of(o), "seat": states.is_seat(o), "on": spec.support(o), "mirror": bool(o.get("mirror"))} for o in J["objects"]],
             "phone": J.get("phone", {}), "start": states.start(J), "presets": {n: {k: p[k] for k in ("wb", "exposure", "score", "why", "what_to_do") if k in p} for n, p in (J.get("light_presets") or {}).items()}, "states": S, "layers": layers, "shots": [{**keep(s), "state": n} for s, n in zip(shots, of)], "subject": base or None, "raw_bytes": raw, **{k: D[k] for k in ("things", "mats", "views", "film", "wb", "cct")}}
    (tmp / "scene.json").write_text(json.dumps(scene, separators=(",", ":"))); (tmp / "room.json").write_text(json.dumps({**J, "shots": shots}))
    if out.exists(): old = pathlib.Path(tempfile.mkdtemp(prefix=".old-", dir=out.parent)); out.rename(old / "x"); tmp.rename(out); shutil.rmtree(old)
    else: tmp.rename(out)
    os.chmod(out, 0o755); print(f"{out}: {sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} MB ({', '.join(f'{k} {v / 1e6:.1f}' for k, v in size.items())}), atlas {D['atlas_used'] * 100:.0f} % used, {time.time() - t0:.0f} s\nnow: .venv/bin/python viewer/serve.py")


if __name__ == "__main__": main()
