"""Contact sheet of planned shots: python tests/direct/sheet.py plan.json folder-of-renders out.jpg [--small]. Draws the idea's guides over each picture."""
import json, pathlib, sys
from PIL import Image, ImageDraw, ImageFont
P = json.load(open(sys.argv[1])); files = sorted(pathlib.Path(sys.argv[2]).glob("*.jpg")); font = lambda n: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n); cells = []
for f in files:
    s = P["shots"][int(f.name[:2]) - 1]; im = Image.open(f).convert("RGB"); g = im.copy(); d = ImageDraw.Draw(g); W, H = im.size
    for q in (s.get("idea") or {}).get("guides", []):
        xy = [(x * W, y * H) for x, y in q["xy"]]
        if q["kind"] == "point": d.ellipse([xy[0][0] - 12, xy[0][1] - 12, xy[0][0] + 12, xy[0][1] + 12], outline=(255, 220, 0), width=2)
        else: d.line(xy + ([xy[0]] if q["kind"] == "rect" else []), fill=(255, 220, 0), width=2)
        if q.get("label"): d.text((min(max(xy[0][0] + 4, 2), W - 90), min(max(xy[0][1] + 3, 2), H - 16)), q["label"], fill=(255, 220, 0), font=font(13))
    c = Image.new("RGB", (W * 2 + 6, H + 66), "white"); c.paste(im, (0, 0)); c.paste(g, (W + 6, 0)); t = ImageDraw.Draw(c); k = s.get("scores", {})
    t.text((4, H + 3), f"{f.name[:2]}  {s.get('score', '?')} (frame {k.get('frame', '?')}, light {k.get('light', '?')})  {s['name']}"[:int(W / 4.2)], fill="black", font=font(17)); t.text((4, H + 26), f"{s.get('lens')}  idea: {(s.get('idea') or {}).get('name', '-')}"[:int(W / 3.6)], fill=(90, 90, 90), font=font(15)); t.text((4, H + 45), ("but: " + s["but"] if s.get("but") else "")[:int(W / 3.4)], fill=(150, 60, 40), font=font(14)); cells.append(c)
if "--small" in sys.argv: cells = [c.crop((0, 0, (c.size[0] - 6) // 2, c.size[1])).resize((420, round(840 * c.size[1] / (c.size[0] - 6)))) for c in cells]
n = 3 if "--small" in sys.argv else 1 if cells[0].size[0] > 1000 else 2; w, h = max(c.size[0] for c in cells), max(c.size[1] for c in cells); S = Image.new("RGB", (n * (w + 10), (len(cells) + n - 1) // n * (h + 8)), "white")
for i, c in enumerate(cells): S.paste(c, (i % n * (w + 10), i // n * (h + 8)))
S.save(sys.argv[3], quality=88); print(sys.argv[3], S.size)
