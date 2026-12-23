"""Take in a folder of phone photos: HEIC and JPEG, lens from EXIF, upright size, capture time -> sessions.

    photos = ingest("~/Desktop/my room", room.images)

Writes upright-readable JPEG copies plus photos.json: name, size, focal length, time and session of each photo.
roomtwin.images.load_photos reads that file, so every later step (also the model runners) sees the same cameras.
Sessions: photos taken with a long pause in between belong to different sessions, because furniture may have moved.
"""
from __future__ import annotations
import datetime as dt
import json
import math
import shutil
import subprocess
from pathlib import Path

import exifread
import numpy as np
from PIL import Image, ImageOps

from ..images import FULL_FRAME_DIAG_MM

SUFFIXES = {".jpg", ".jpeg", ".heic", ".heif", ".png"}
GAP_MIN = 20                 # a pause longer than this starts a new session
DEFAULT_F35 = 26.0           # main camera of nearly every phone
MODEL_LONG, PATCH = 512, 16  # MASt3R's working size: the short side must land on a multiple of 16 there


def read_exif(path):
    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)
    get = lambda k: str(tags[k]) if k in tags else None
    f35 = get("EXIF FocalLengthIn35mmFilm")
    when = get("EXIF DateTimeOriginal") or get("Image DateTime")
    try:
        when = dt.datetime.strptime(when, "%Y:%m:%d %H:%M:%S") if when else None
    except ValueError:
        when = None
    return dict(f35=float(f35) if f35 and float(f35) > 0 else None, time=when, lens=get("EXIF LensModel"))


def to_jpeg(src, dst):
    """HEIC -> JPEG with its EXIF. macOS does it without extra packages; elsewhere the pillow-heif package is needed."""
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        im = Image.open(src)
        im.convert("RGB").save(dst, quality=95, exif=im.getexif())
    except ImportError:
        if not shutil.which("sips"):
            raise SystemExit(f"{src.name} is a HEIC photo. Install the reader:  uv pip install --python .venv pillow-heif")
        r = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", str(src), "--out", str(dst)],
                           capture_output=True, text=True)
        if r.returncode or not dst.exists():
            raise SystemExit(f"could not convert {src.name}: {r.stderr.strip()[:200]}")


def split_sessions(times, gap_min=GAP_MIN):
    """Session index per photo. Photos without a time go with the photo before them (they are in name order)."""
    order = sorted(range(len(times)), key=lambda i: (times[i] is None, times[i] or dt.datetime.max, i))
    out, s, last = [0] * len(times), 0, None
    for i in order:
        if times[i] is None:
            continue
        if last is not None and (times[i] - last).total_seconds() > gap_min * 60:
            s += 1
        out[i], last = s, times[i]
    for i, t in enumerate(times):
        if t is None:
            out[i] = out[i - 1] if i else 0
    return out


def model_crop(w, h):
    """Size to crop to (centred) so that the photo scaled to 512 px has both sides on multiples of 16. (w, h) when it fits."""
    long, short = max(w, h), min(w, h)
    if w == h:                                       # MASt3R cannot take square photos
        return w, int(w * 3 / 8) * 2
    k = MODEL_LONG * short / long
    if abs(k - round(k / PATCH) * PATCH) / k < 1e-3:
        return w, h
    s = int(k // PATCH) * PATCH / MODEL_LONG * long
    s = max(2, int(round(s / 2)) * 2)
    return (w, s) if w >= h else (s, h)


def photo_files(folder, log=lambda m: None):
    """The photos in a folder, one per name."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder of photos")
    seen = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in SUFFIXES and not p.name.startswith("."):
            if p.stem in seen:
                log(f"  {p.name}: skipped, same name as {seen[p.stem].name}")
            seen.setdefault(p.stem, p)
    if len(seen) < 3:
        raise SystemExit(f"{len(seen)} photos in {folder}: at least 3 are needed, 12 or more give a complete room")
    return list(seen.values())


def changes(folder, items, out):
    """What is different in the folder since `items` were read from it: names that are (new, gone, changed)."""
    now, was = {p.name: p.stat().st_size for p in photo_files(folder)}, {i["source"]: i.get("bytes") for i in items}
    if Path(folder).expanduser().resolve() == Path(out).resolve():         # our own copies: HEIC is JPEG there, some are cropped
        return [], [], []
    return sorted(set(now) - set(was)), sorted(set(was) - set(now)), sorted(n for n in set(now) & set(was) if was[n] not in (None, now[n]))


def ingest(folder, out, gap_min=GAP_MIN, log=print):
    """Copy the photos of `folder` into `out` and describe them in out/photos.json. Returns the list of descriptions."""
    files, out = photo_files(folder, log), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for p in files:
        dst, size = out / f"{p.stem}.jpg", p.stat().st_size
        if p.suffix.lower() in (".heic", ".heif"):
            to_jpeg(p, dst)
            ex = read_exif(dst)
            ex = ex if ex["f35"] else read_exif(p)
        else:
            ex = read_exif(p)
            if p.suffix.lower() == ".png":
                Image.open(p).convert("RGB").save(dst, quality=95)
            elif p.resolve() != dst.resolve():
                shutil.copyfile(p, dst)
        with Image.open(dst) as im:
            raw_w, raw_h = im.size
            turned = im.getexif().get(274, 1) >= 5
        w, h = (raw_h, raw_w) if turned else (raw_w, raw_h)
        f_px = (ex["f35"] or DEFAULT_F35) / FULL_FRAME_DIAG_MM * math.hypot(w, h)
        cw, ch = model_crop(w, h)
        if (cw, ch) != (w, h):                       # keeps the optical centre in the middle, so only the size changes
            im = ImageOps.exif_transpose(Image.open(dst)).convert("RGB")
            x, y = (w - cw) // 2, (h - ch) // 2
            im.crop((x, y, x + cw, y + ch)).save(dst, quality=95)
        items.append(dict(name=p.stem, source=p.name, bytes=size, width=cw, height=ch, f_px=round(f_px, 3), f35=ex["f35"] or DEFAULT_F35,
                          lens=ex["lens"], time=ex["time"], cropped_from=None if (cw, ch) == (w, h) else [w, h],
                          f35_assumed=ex["f35"] is None))
    for it, s in zip(items, split_sessions([i["time"] for i in items], gap_min)):
        it["session"] = s
        it["time"] = it["time"].isoformat() if it["time"] else None
    items.sort(key=lambda i: (i["session"], i["time"] or "", i["name"]))
    n_guess = sum(i["f35_assumed"] for i in items)
    if n_guess:
        log(f"  {n_guess} photos carry no lens information (sent through a chat app?). Assumed {DEFAULT_F35:.0f} mm: sizes get worse. "
            "Use the original files if you can.")
    (out / "photos.json").write_text(json.dumps(items, indent=1))
    return items


def session_names(items):
    return {s: [i["name"] for i in items if i["session"] == s] for s in sorted({i["session"] for i in items})}


BLURRED = 2.05               # below this the camera has moved by about 10 px of 1600 or more, or missed the focus


def sharpness(path, long_side=1024):
    """How sharp the strongest edges are: 2.7 to 3.9 in 48 sharp photos, 1.3 to 1.8 after a hand shake of 17 px (of 1600), 1 at worst.

    Compares every edge with itself: its steepness now against its steepness after a blur of 3 px. So it does not matter how much there is to
    see in a photo. Shake only blurs the edges across its direction, hence the worst of eight directions counts, and
    there the sharpest quarter of the edges: shake spares none of them, a soft lampshade or shadow is one of many. inf when there are too few edges to tell."""
    import cv2
    g = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("L"), np.float32)
    s = long_side / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    grad = lambda sigma: [cv2.Sobel(cv2.GaussianBlur(g, (0, 0), sigma), cv2.CV_32F, *d) for d in ((1, 0), (0, 1))]
    (fx, fy), (cx, cy) = grad(.8), grad(3.)
    fine, coarse = np.sqrt(cv2.dilate(fx * fx + fy * fy, np.ones((3, 3)))), np.hypot(cx, cy)
    top = (coarse > .98 * cv2.dilate(coarse, np.ones((5, 5)))) & (coarse > 12) & (coarse < 400)           # the ridges of the edges
    ratio, way = fine[top] / coarse[top], np.round(np.arctan2(cy, cx)[top] / np.pi * 8).astype(int) % 8
    fans = [ratio[np.isin(way, [(i - 1) % 8, i, (i + 1) % 8])] for i in range(8)]
    return min((float(np.percentile(q, 75)) for q in fans if len(q) >= max(150, .06 * len(ratio))), default=float("inf"))
