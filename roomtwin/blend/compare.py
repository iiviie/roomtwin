"""Lay renders of the room over the photos: the honest test of "does it look like the room".

    .venv/bin/python -m roomtwin.blend.compare rooms/x/room.json cams.json --photos data/x/images --views 7280,7282 --out work/x/compare [--session A] [--engine CYCLES] [--long 640]

Per photo it writes  <name>_side.jpg   photo | render
                     <name>_blink.gif  the two in turn: what jumps is wrong
                     <name>_diff.jpg   edges of the render in red over the grey photo, then the brightness difference
and prints how far the average brightness and colour of the two are apart. The render is developed like the .blend itself (Filmic) and
exposed so that its median brightness equals the photo's; so a difference left over is one of materials or lamps, not of exposure.

The first half runs in .venv, renders through the gpulock queue with this same file inside Blender, then puts the pictures together.
Everything it writes shows the real room: keep `--out` in a git-ignored folder."""
import argparse, json, math, os, subprocess, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("room"); ap.add_argument("cams"); ap.add_argument("--photos", required=True); ap.add_argument("--views", help="parts of photo names, comma separated; default all"); ap.add_argument("--out", required=True)
    ap.add_argument("--session", help="A or B: the photo session the views are from"); ap.add_argument("--preset", help="light set-up; all = render the shots in every one of them"); ap.add_argument("--engine", default="CYCLES"); ap.add_argument("--samples", type=int, default=16); ap.add_argument("--long", type=int, default=640); ap.add_argument("--subject", action="store_true", help="leave the person in"); ap.add_argument("--no-queue", action="store_true", help="already inside a gpulock job"); ap.add_argument("--exr", action="store_true", help="keep the linear renders, to try other film curves on them"); ap.add_argument("--sheet", metavar="FILE", help="also put all pairs and shots of this run on one small picture"); ap.add_argument("--blend", help="also save the .blend here"); ap.add_argument("--shots", nargs="?", const="", metavar="TEXT", help="also render the shots of room.json (whose name contains TEXT) into <out>/<shot>.jpg, exposed like a phone would")
    return ap.parse_args(argv)


def pick(a):
    cams = json.load(open(a.cams)); return [c for c in cams if not a.views or any(v in c["name"] for v in a.views.split(","))]      # --views none = only the shots


def in_blender(a):
    """Render every view once, linear, then develop it with the exposure that matches the photo."""
    import bpy
    sys.path.insert(0, REPO)
    from roomtwin.blend import rendering as RR, scene as S
    S.build(a.room, session=a.session, cams=pick(a)); shots = [o for o in bpy.data.collections["Shots"].objects if a.shots is not None and any(t in o.name.lower() for t in a.shots.lower().split(","))]; sc = bpy.context.scene; r = sc.render; im = r.image_settings
    every = a.preset == "all"; first = sc.get("rt_preset") if every else a.preset or sc.get("rt_preset"); first and S.apply_preset(sc, first)
    if a.blend: RR.default_view(sc); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend), compress=True)
    p = bpy.data.objects.get("Subject")
    if p and not a.subject: p.hide_render = True
    RR.settings(sc, a.engine, a.samples); v = sc.view_settings; r.film_transparent = False
    for c in pick(a):
        o = bpy.data.objects[c["name"]]; k = a.long / max(c["width"], c["height"]); sc.camera = o; r.resolution_x, r.resolution_y = round(c["width"] * k), round(c["height"] * k); target = np.load(os.path.join(a.out, c["name"] + "_target.npy")); f = os.path.join(a.out, c["name"] + "_linear.exr")
        im.media_type = "IMAGE"; im.file_format = "OPEN_EXR"; im.color_depth = "16"; r.filepath = f; RR.render(sc); i = bpy.data.images.load(f, check_existing=False); px = np.empty(len(i.pixels), np.float32); i.pixels.foreach_get(px); rgb = px.reshape(-1, i.channels)[:, :3]
        out = os.path.join(a.out, c["name"] + "_render.png"); v.exposure = math.log2(float(target) / max(np.median(rgb @ [.2126, .7152, .0722]), 1e-6)); im.file_format = "PNG"; im.color_depth = "8"
        for _ in range(4):      # the film curve is not linear: develop, look, correct
            i.save_render(out, scene=sc); q = bpy.data.images.load(out, check_existing=False); q.colorspace_settings.name = "Non-Color"; px = np.empty(len(q.pixels), np.float32); q.pixels.foreach_get(px); now = np.median(lin(px.reshape(-1, q.channels)[:, :3]) @ [.2126, .7152, .0722]); bpy.data.images.remove(q); step = math.log2(float(target) / max(now, 1e-4))
            if abs(step) < .03: break
            v.exposure += 1.2 * step
        bpy.data.images.remove(i); a.exr or os.remove(f); print(f"COMPARE {c['name']} exposure {v.exposure:.2f}", flush=True)
    for o, n in ((o, n) for n in (json.loads(sc["rt_presets"]) if every else [None]) for o in shots):
        sc.camera = o; n and S.apply_preset(sc, n); RR.phone.apply_aspect(sc, o.data["rt_aspect"], a.long); p and setattr(p, "hide_render", not a.subject); v.exposure = RR.meter(sc, engine=a.engine, samples=8, face_weight=.5 if a.subject else 0); RR.settings(sc, a.engine, a.samples)
        RR.still(sc, os.path.join(a.out, (o.name + (f" - {n}" if n else "")).replace(" ", "_") + ".jpg")); print(f"COMPARE {o.name} {n or ''} exposure {v.exposure:.2f}", flush=True)


def lin(x): return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def main(argv=None):
    from PIL import Image, ImageOps, ImageFilter
    a = arguments(argv); os.makedirs(a.out, exist_ok=True); a.room, a.cams, a.out = (os.path.abspath(p) for p in (a.room, a.cams, a.out)); V = pick(a); photos = {}
    for c in V:
        f = next(os.path.join(a.photos, n) for n in sorted(os.listdir(a.photos)) if os.path.splitext(n)[0] == c["name"]); k = a.long / max(c["width"], c["height"]); im = ImageOps.exif_transpose(Image.open(f)).convert("RGB").resize((round(c["width"] * k), round(c["height"] * k)), Image.LANCZOS); photos[c["name"]] = im
        np.save(os.path.join(a.out, c["name"] + "_target.npy"), np.median(lin(np.asarray(im) / 255.) @ [.2126, .7152, .0722]))
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", os.path.abspath(__file__), "--", a.room, a.cams, "--photos", a.photos, "--out", a.out, "--engine", a.engine, "--samples", str(a.samples), "--long", str(a.long)]
    for k in ("views", "session", "preset", "blend", "shots"): cmd += [f"--{k}", getattr(a, k)] if getattr(a, k) is not None else []
    cmd += [f"--{k}" for k in ("subject", "exr") if getattr(a, k)]
    q = subprocess.run(([] if a.no_queue else [sys.executable, os.path.join(REPO, "roomtwin/gpulock.py"), "--"]) + cmd, capture_output=True, text=True); log = q.stdout + q.stderr; print("\n".join(l for l in log.splitlines() if l.startswith(("COMPARE", "BLEND", "Error", "Traceback")) or "Error" in l))
    if q.returncode: raise SystemExit(log[-2000:])
    for n, P in photos.items():
        R = Image.open(os.path.join(a.out, n + "_render.png")).convert("RGB"); w, h = P.size; S = Image.new("RGB", (2 * w + 6, h), "white"); S.paste(P, (0, 0)); S.paste(R, (w + 6, 0)); S.save(os.path.join(a.out, n + "_side.jpg"), quality=92); P.save(os.path.join(a.out, n + "_blink.gif"), save_all=True, append_images=[R], duration=700, loop=0)
        p, r = np.asarray(P) / 255., np.asarray(R) / 255.; e = np.asarray(R.convert("L").filter(ImageFilter.FIND_EDGES)) / 255.; g = np.asarray(P.convert("L").convert("RGB")) / 255. * .8 + .1; m = np.clip(e * 4 - .3, 0, 1)[..., None]; m[[0, -1]] = 0; m[:, [0, -1]] = 0; over = g * (1 - m) + np.array([1, .1, .1]) * m
        d = np.clip(.5 + (np.asarray(R.convert("L").filter(ImageFilter.GaussianBlur(4)), float) - np.asarray(P.convert("L").filter(ImageFilter.GaussianBlur(4)), float)) / 255., 0, 1); Image.fromarray((np.concatenate([over, np.repeat(d[..., None], 3, 2)], 1) * 255).astype(np.uint8)).save(os.path.join(a.out, n + "_diff.jpg"), quality=90)
        mp, mr = lin(p).reshape(-1, 3).mean(0), lin(r).reshape(-1, 3).mean(0); print(f"{n}: mean colour photo {np.round(mp / mp.sum(), 3)} render {np.round(mr / mr.sum(), 3)}, |brightness difference| {np.abs(d - .5).mean() * 255:.0f} of 255"); os.remove(os.path.join(a.out, n + "_target.npy"))
    if a.sheet: sheet([os.path.join(a.out, f) for f in [n + "_side.jpg" for n in photos] + sorted(f for f in os.listdir(a.out) if f.endswith(".jpg") and f[0].isdigit())], a.sheet)


def sheet(files, out, width=2400, row=430, gap=8, cap=22):
    """All pictures in rows of equal height, each with its name under it."""
    from PIL import Image, ImageDraw, ImageFont
    T = [(os.path.basename(f)[:-4].replace("_side", ": photo | model").replace("_", " "), Image.open(f).convert("RGB")) for f in files]; rows, cur, w = [], [], 0
    for t in T:
        k = row * t[1].width / t[1].height
        if cur and w + k > width * 1.08: rows.append(cur); cur, w = [], 0
        cur.append(t); w += k + gap
    rows.append(cur); done = []
    for r in rows:
        h = min(row * 1.25, (width - gap * (len(r) - 1)) / sum(i.width / i.height for _, i in r)); R = Image.new("RGB", (width, round(h) + cap + gap), "white"); x = 0
        for name, i in r: q = i.resize((round(h * i.width / i.height), round(h)), Image.LANCZOS); R.paste(q, (x, 0)); ImageDraw.Draw(R).text((x + 4, round(h) + 3), name, fill="black", font=ImageFont.load_default(15)); x += q.width + gap
        done.append(R)
    S = Image.new("RGB", (width, sum(r.height for r in done)), "white"); y = 0
    for r in done: S.paste(r, (0, y)); y += r.height
    S.save(out, quality=85)


if __name__ == "__main__":
    if "bpy" in sys.modules or os.path.basename(sys.executable).lower().startswith("blender"): in_blender(arguments(sys.argv[sys.argv.index("--") + 1:]))
    else: main()
