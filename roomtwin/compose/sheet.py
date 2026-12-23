"""Contact sheet: the found shots as the score sees them, with third lines, score, reasons, and a floor plan. No Blender needed.

    python -m roomtwin.compose.sheet rooms/demo/room.json out.png [--aspect 9:16] [--shots MCU MS WS] [--k 6] [--preset NAME] [--wish '{"seat": "bed"}']
"""
import argparse, json, math, textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .. import spec
from . import terms, view

FONT = next((p for p in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if __import__("os").path.exists(p)), None)
font = lambda s: ImageFont.truetype(FONT, s) if FONT else ImageFont.load_default()


def to_rgb(lab):
    f = (lab[..., 0] + 16) / 116; f = np.stack([f + lab[..., 1] / 500, f, f - lab[..., 2] / 200], -1); xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * [.9505, 1, 1.089]
    rgb = np.clip(xyz @ np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]).T, 0, 1); return np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)


def picture(J, shot, long_side=480, guides=True):
    """The view as an image, straight from the colours the score used; a soft shadow by depth makes boxes readable."""
    tall = shot["aspect"] in ("9:16", "3:4", "4:5"); S = 2; h = round(long_side * 9 / 16) * S if not tall else long_side * S
    r = view.score_view(J, shot, height=(round(long_side * 9 / 16) if not tall else round(long_side * 9 / 16)) * S, parts=True); b = r["buffers"]; rgb = to_rgb(b["lab"]); ids, iz = b["ids"], b["iz"]; sc = b["scene"]
    e = np.zeros(ids.shape, bool); e[:, 1:] |= ids[:, 1:] != ids[:, :-1]; e[1:] |= ids[1:] != ids[:-1]; rgb[e] *= .82
    detail = sc.A.detail[sc.A.group[ids]]; y, x = np.mgrid[:ids.shape[0], :ids.shape[1]]
    if (detail > 5).any():                         # hint at small detail that the boxes hide (books, leaves): stripes as fine as the score assumes
        px = 2 * b["V"][view.TV] / ids.shape[0] / np.maximum(iz, 1e-6); d = b["V"][view.CX] * 0 + (x * px); k = ((d * detail * .9).astype(int) * 7919 % 13) / 13 - .5; rgb = np.where((detail > 5)[..., None], np.clip(rgb * (1 + .35 * k[..., None]), 0, 1), rgb)
    if shot.get("subject"):                        # two dots for the eyes, to see where the person looks
        from .framing import project; from .person import place; V, A = b["V"], sc.A; e = A.marks[int(V[view.POSE]), 1]; D = ImageDraw.Draw(mask := Image.new("L", ids.shape[::-1]))
        for sx in (-.0315, .0315):
            u, v, z = project(*V[view.CX:view.CZ + 1], *V[view.YAW:view.TV + 1], *place(e + [sx, -.01, -.012], V[view.PX], V[view.PZ], V[view.PYAW])); r = .008 / z / 2 / V[view.TV] * ids.shape[0]; D.ellipse([u * ids.shape[1] - r, v * ids.shape[0] - r, u * ids.shape[1] + r, v * ids.shape[0] + r], fill=255)
        rgb[(np.array(mask) > 0) & (ids == len(A.lum) - 5)] *= .15
    im = Image.fromarray((rgb * 255).astype(np.uint8)); im = im.resize((im.width // S, im.height // S), Image.LANCZOS)
    if guides:
        d = ImageDraw.Draw(im, "RGBA"); W, H = im.size
        for t in (1 / 3, 2 / 3): d.line([(W * t, 0), (W * t, H)], fill=(255, 255, 255, 90)); d.line([(0, H * t), (W, H * t)], fill=(255, 255, 255, 90))
        if shot.get("subject"): d.line([(0, H * b["raw"][terms.EYELINE]), (10, H * b["raw"][terms.EYELINE])], fill=(255, 210, 60, 255), width=3)
    return im, r


def plan(J, shots, size=520):
    """Floor plan with every phone (number, view cone) and person."""
    P = np.array(J["room"]["polygon_xz"]); lo, hi = P.min(0), P.max(0); s = (size - 40) / max(hi - lo); X = lambda p: (20 + (p[0] - lo[0]) * s, 20 + (p[1] - lo[1]) * s)
    im = Image.new("RGB", (size, int((hi - lo)[1] * s) + 40), "white"); d = ImageDraw.Draw(im, "RGBA"); d.polygon([X(p) for p in P], fill=(246, 241, 232), outline=(60, 60, 60)); B, owner = spec.boxes(view.scene_for(J).J); done = set()
    for b, o in zip(B, owner):
        c = [(b[0] + b[6] * i * b[3] + b[7] * j * b[5], b[2] - b[7] * i * b[3] + b[6] * j * b[5]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; d.polygon([X(v) for v in c], fill=(200, 200, 200, 130), outline=(150, 150, 150))
        if o not in done and max(b[3], b[5]) > .2: d.text(X((b[0], b[2])), o[:9], fill=(110, 110, 110), font=font(11), anchor="mm")
        done.add(o)
    for w in spec.walls(J): d.text(X((w["A"] + w["B"]) / 2 + .12 * w["n"]), f"wall {w['i']}", fill=(150, 110, 80), font=font(11), anchor="mm")
    from .framing import half_tans, lenses
    L, crop = lenses(J)
    for i, v in enumerate(shots):
        c = X((v["pos"][0], v["pos"][2])); yaw = math.atan2(v["look_at"][0] - v["pos"][0], v["look_at"][2] - v["pos"][2]); a = math.atan(half_tans(L[v["lens"]], v["aspect"], crop)[0]); col = [(214, 60, 50), (40, 110, 200), (40, 150, 80), (190, 120, 20), (140, 70, 170), (20, 150, 160), (120, 120, 40), (90, 90, 90)][i % 8]
        d.polygon([c] + [(c[0] + 90 * math.sin(yaw + t), c[1] + 90 * math.cos(yaw + t)) for t in (-a, a)], fill=(*col, 38))
        if v.get("subject"): p = X((v["subject"]["pos"][0], v["subject"]["pos"][2])); y = math.radians(v["subject"]["yaw_deg"]); d.line([c, p], fill=(*col, 150)); d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=col); d.line([p, (p[0] + 14 * math.sin(y), p[1] + 14 * math.cos(y))], fill=col, width=3)
        d.ellipse([c[0] - 8, c[1] - 8, c[0] + 8, c[1] + 8], fill="white", outline=col, width=2); d.text(c, str(i + 1), fill=col, font=font(12), anchor="mm")
    return im


def sheet(J, shots, path=None, long_side=480, title=""):
    """All shots on one page. -> PIL image (saved when a path is given)"""
    tall = bool(shots) and shots[0]["aspect"] == "9:16"; w, h = (round(long_side * 9 / 16), long_side) if tall else (long_side, round(long_side * 9 / 16)); w_cell = max(w, 300) + 16; text = 150; cols = min(len(shots), 6 if tall else 3) or 1; rows = math.ceil(len(shots) / cols)
    pl = plan(J, shots); out = Image.new("RGB", (cols * w_cell + pl.width + 16, max(rows * (h + text) + 30, pl.height + 60)), "white"); d = ImageDraw.Draw(out); d.text((8, 6), title, fill="black", font=font(15))
    for i, s in enumerate(shots):
        x, y = 8 + (i % cols) * w_cell, 30 + (i // cols) * (h + text); im, r = picture(J, s, long_side); out.paste(im, (x, y)); c = max(28, w_cell // 6 - 2)
        ty = y + h + 3; p = s.get("phone")
        for line in textwrap.wrap(f"{i + 1}  {s['score']:.0f}  {s['name']}", max(24, c - 10)): d.text((x, ty), line, fill="black", font=font(14)); ty += 17
        if p: d.text((x, ty), f"{s['shot']}, {s['lens']}, {p['distance_m']} m, lens {p['height_cm']} cm, {p['support']}, steady {s['steady']:.0f}", fill=(90, 90, 90), font=font(11)); ty += 14
        for sign, L, col in (("+", [t for t in s["why"] if not t.startswith("but ")], (30, 110, 50)), ("-", [t for t in s["why"] if t.startswith("but ")] + s["fix"], (170, 50, 40))):
            for t in L:
                for line in textwrap.wrap(f"{sign} {t}", c)[:2]:
                    if ty < y + h + text - 12: d.text((x, ty), line, fill=col, font=font(11)); ty += 13
    out.paste(pl, (cols * w_cell + 8, 30))
    if path: out.save(path)
    return out


def main():
    from .search import find_shots
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("room"); ap.add_argument("out"); ap.add_argument("--aspect", default="16:9"); ap.add_argument("--shots", nargs="+", default=["MCU", "MS", "WS"])
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--preset"); ap.add_argument("--wish", type=json.loads); ap.add_argument("--budget", type=float, default=10); ap.add_argument("--json", help="also write the shots here"); a = ap.parse_args(); J = spec.load(a.room); info = {}
    S = find_shots(J, a.k, a.shots, a.aspect, wish=a.wish, budget_s=a.budget, preset=a.preset, info=info); sheet(J, S, a.out, title=f"{a.aspect}, {a.preset or J.get('start_preset', '')}, wish {a.wish}")
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in info.items() if k != "F"})
    for s in S: print(f"{s['score']:5.1f} ({s['steady']:.0f})  {s['name']}\n        " + "\n        ".join(s["how"]))
    if a.json: json.dump(S, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
