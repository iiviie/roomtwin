"""Every shot of a finished room.blend as a final picture (Cycles, noise removed), and one sheet with all of them: name, points, and the lines of the idea behind the frame.

    .venv/bin/python -m roomtwin.blend.finals work/x/room.blend work/x/finals [--this picture.jpg] [--samples 64] [--long 1440] [--only words] [--again] [--sheet-only] [--private]

Pictures that are there already and newer than the .blend are kept, so it can be stopped and started. Blender works in turns of a few minutes through the gpulock queue, so others get their turn too.
Pictures of a real room show a private home: keep the folder git-ignored."""
import argparse, json, math, os, re, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"); TURN = 390      # seconds after which Blender starts no further picture


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("blend"); ap.add_argument("out"); ap.add_argument("--samples", type=int, default=64, help="64: 2 of 255 away from 128 samples in half the time"); ap.add_argument("--long", type=int, help="pixels of the long side: 1440 for all shots, 1920 for one picture"); ap.add_argument("--only", help="only shots with this in their name"); ap.add_argument("--this", help="one picture of what the file shows when it opens, instead of its shots"); ap.add_argument("--again", action="store_true", help="render pictures that exist already once more"); ap.add_argument("--sheet-only", action="store_true"); ap.add_argument("--columns", type=int, default=3)
    a = ap.parse_args(argv); a.long = a.long or (1920 if a.this else 1440); a.blend, a.out = os.path.abspath(a.blend), os.path.abspath(a.out); return a


def file_of(i, name): return f"{i + 1:02d}_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] + ".jpg"


def in_blender(a):
    import bpy
    sys.path.insert(0, REPO)
    from roomtwin.blend import rendering as RR
    t0 = time.time(); sc = bpy.context.scene; said = [""]

    def stats(text, *_):                           # Blender 5 is silent about this when it has no window
        q = re.search(r"Sample (\d+/\d+)|(kernels)", str(text)); t = q and ("SAMPLE " + q[1] if q[1] else "KERNELS")
        if t and t != said[0]: said[0] = t; print(t, flush=True)
    if a.this: bpy.app.handlers.render_stats.append(stats)
    if a.this:
        k = a.long / max(sc.render.resolution_x, sc.render.resolution_y); sc.render.resolution_x, sc.render.resolution_y = (2 * round(v * k / 2) for v in (sc.render.resolution_x, sc.render.resolution_y)); RR.settings(sc, "CYCLES", a.samples); RR.still(sc, os.path.abspath(a.this)); print(f"FINAL {a.this}\nFINALS LEFT 0", flush=True); return
    L = [(i, o) for i, o in enumerate(o for o in sc.objects if o.get("rt_role") == "shot")]; L = sorted(L, key=lambda q: next((m.frame for m in sc.timeline_markers if m.camera == q[1]), 999)); L = [(i, o) for i, (_, o) in enumerate(L)]; note = []; todo = 0
    for i, o in L:
        q = json.loads(o.get("rt_shot", "{}")); f = file_of(i, o.name); note.append({"file": f, "name": o.name, "aspect": o.data.get("rt_aspect", "16:9"), "score": o.get("rt_score", -1), "exposure": o.get("rt_exposure"), **{k: q.get(k) for k in ("scores", "idea", "group", "preset", "steps")}}); p = os.path.join(a.out, f)
        if a.only and a.only.lower() not in o.name.lower() or a.sheet_only or not a.again and os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(a.blend): continue
        if time.time() - t0 > TURN: todo += 1; continue
        t = time.time(); RR.picture(p, o, "CYCLES", a.samples, a.long); print(f"FINAL {f} {sc.render.resolution_x} x {sc.render.resolution_y}, {time.time() - t:.1f} s", flush=True)
    f = os.path.join(a.out, "shots.json"); old = {n["file"] for n in json.load(open(f))} if os.path.exists(f) else set()
    for n in old - {n["file"] for n in note}:      # its own pictures of shots that are no longer in the file
        if os.path.exists(os.path.join(a.out, n)): os.remove(os.path.join(a.out, n))
    json.dump(note, open(f, "w"), indent=1); print(f"FINALS LEFT {todo}")


def font(size):
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try: return ImageFont.truetype(f, size)
        except OSError: pass
    return ImageFont.load_default(size)


def wrap(d, text, f, width, lines):
    out = [""]
    for w in text.split():
        if d.textlength(f"{out[-1]} {w}", font=f) <= width or not out[-1]: out[-1] = f"{out[-1]} {w}".strip()
        else: out.append(w)
    return out[:lines - 1] + [out[lines - 1] + " ..."] if len(out) > lines else out


def guides(im, G):
    """The lines, boxes and points an idea is made of, thin over the picture. xy: 0..1 from the top left."""
    from PIL import Image, ImageDraw
    k = 2; o = Image.new("RGBA", (im.width * k, im.height * k)); d = ImageDraw.Draw(o); f = font(13 * k); c = (255, 214, 90, 235)
    for g in G or ():
        P = [(x * o.width, y * o.height) for x, y in g["xy"]]
        if not P: continue
        if g["kind"] == "rect": P = [P[0], (P[1][0], P[0][1]), P[1], (P[0][0], P[1][1])] if len(P) == 2 else P; d.line(P + P[:1], fill=c, width=2 * k, joint="curve")
        elif g["kind"] == "point": [d.ellipse((x - 5 * k, y - 5 * k, x + 5 * k, y + 5 * k), outline=c, width=2 * k) for x, y in P]
        else: d.line(P, fill=c, width=2 * k, joint="curve")
        if g.get("label"):
            w = d.textlength(g["label"], font=f); x = min(max(4 * k, P[0][0] + 6 * k), o.width - w - 6 * k); y = min(max(3 * k, P[0][1] + 4 * k), o.height - 20 * k); d.rectangle((x - 3 * k, y - 1 * k, x + w + 3 * k, y + 16 * k), fill=(0, 0, 0, 140)); d.text((x, y), g["label"], font=f, fill=c)
    return Image.alpha_composite(im.convert("RGBA"), o.resize(im.size, Image.LANCZOS)).convert("RGB")


def sheet(a):
    try: from PIL import Image, ImageDraw
    except ImportError: return print("FINALS no sheet: this Python has no Pillow")
    N = [n for n in json.load(open(os.path.join(a.out, "shots.json"))) if os.path.exists(os.path.join(a.out, n["file"]))]; W, H, pad, text = 620, 349, 18, 82; C = min(a.columns, max(1, len(N)))
    if not N: return print("FINALS nothing rendered yet")
    s = Image.new("RGB", (C * (W + pad) + pad, math.ceil(len(N) / C) * (H + text + pad) + pad), "#17181a"); d = ImageDraw.Draw(s); big, small = font(17), font(13)
    for i, n in enumerate(N):
        x, y = pad + i % C * (W + pad), pad + i // C * (H + text + pad); im = Image.open(os.path.join(a.out, n["file"])); im.thumbnail((W, H), Image.LANCZOS); im = guides(im, (n.get("idea") or {}).get("guides")); d.rectangle((x, y, x + W, y + H), fill="#0e0f10"); s.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2))
        q = n.get("scores") or {}; p = [f"{n['score']:.0f}"] if (n.get("score") or -1) >= 0 else []; p += [f"{k} {v:.0f}" for k, v in q.items()]; right = "   ".join(p); w = d.textlength(right, font=big); d.text((x + W - w, y + H + 8), right, font=big, fill="#ffd65a")
        for j, t in enumerate(wrap(d, f"{i + 1}  " + re.sub(r"^\d+\s+", "", n["name"]), big, W - w - 24, 2)): d.text((x, y + H + 8 + 20 * j), t, font=big, fill="#f2f2f2")
        idea = n.get("idea") or {}; d.text((x, y + H + 52), wrap(d, ": ".join(t for t in (idea.get("name"), idea.get("why")) if t) or n.get("preset") or "", small, W - 24, 1)[0], font=small, fill="#a8adb3")
    f = os.path.join(a.out, "sheet.jpg"); s.save(f, quality=90); print(f"FINALS {len(N)} pictures, sheet {f} {s.width} x {s.height}")


def main(argv=None):
    a = arguments(argv); os.makedirs(a.out, exist_ok=True); here = [x for x in (argv if argv is not None else sys.argv[1:]) if x != "--again"]; here[:2] = [a.blend, a.out]
    if a.again: [os.remove(os.path.join(a.out, f)) for f in os.listdir(a.out) if re.match(r"\d\d_.*\.jpg$", f)]
    while True:
        cmd = [BLENDER, "-b", "--factory-startup", a.blend, "--python-exit-code", "3", "--python", os.path.abspath(__file__), "--", *here]; p = subprocess.Popen(cmd if a.sheet_only else [sys.executable, os.path.join(REPO, "roomtwin", "gpulock.py"), "--", *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", cwd=REPO); L, tail = [], []
        for t in p.stdout:                         # said at once: the panel shows how far it is
            t = t.rstrip(); tail = tail[-60:] + [t]
            if t.startswith(("FINAL", "SAMPLE", "KERNELS", "[gpulock] waiting", "[gpulock] only")): print(t, flush=True); L += [t] if t.startswith("FINAL") else []
        if p.wait() or not L: sys.exit("\n".join(tail)[-3000:])
        if L[-1] == "FINALS LEFT 0": return None if a.this else sheet(a)


if __name__ == "__main__":
    if "bpy" in sys.modules or "--python" in sys.argv: in_blender(arguments(sys.argv[sys.argv.index("--") + 1:]))
    else: main()
