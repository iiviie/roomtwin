"""Contact sheet of the picked shots of a synthetic room (flat-shaded boxes) plus a floor plan.  python contact.py SEED OUT.png"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from rooms import make_room
from search import *


def shade(room, p, npx=480):
    ctx = Ctx(room)
    o = ctx.score(p[None], 96).o[0]
    k = int(p[10]); tu, tv = TANS[int(p[9]), k]
    W, H = size_for(npx, k, tu, tv)
    cam = np.array([p[3], p[4], p[5], o[13], o[14], tu, tv], np.float32)
    ids, iz = np.empty((H, W), np.int32), np.empty((H, W), np.float32)
    raster_into(room.boxes, cam, ids, iz)
    draw_subject(p, EYE, cam, ids, iz, np.empty((8, 3), np.float32))
    rng = np.random.default_rng(3)
    pal = np.full((256, 3), 190.); pal[2:room.n] = rng.uniform(70, 210, (room.n - 2, 3))
    for i, nm in enumerate(room.names):
        if nm.startswith("wall"): pal[i] = [205, 200, 190] if "x" in nm else [188, 184, 176]
    pal[0], pal[1] = [150, 115, 85], [235, 235, 235]
    if "window" in room.names: pal[room.names.index("window")] = [250, 250, 215]
    pal[200], pal[201], pal[202] = [235, 175, 140], [40, 70, 160], [40, 40, 60]
    im = pal[ids] * np.clip(.62 + .5 * np.minimum(iz, 1.)[..., None], 0, 1.05)
    e = np.zeros_like(ids, bool); e[:, 1:] |= ids[:, 1:] != ids[:, :-1]; e[1:] |= ids[1:] != ids[:-1]
    im[e] *= .5
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), o


def plan(room, P, s=90):
    x1, z1 = room.rects[:, 2].max(), room.rects[:, 3].max()
    im = Image.new("RGB", (int(x1 * s) + 20, int(z1 * s) + 20), "white"); d = ImageDraw.Draw(im)
    X = lambda x, z: (10 + x * s, 10 + z * s)
    for q in room.rects: d.rectangle([X(q[0], q[1]), X(q[2], q[3])], outline="black", fill=(245, 240, 230))
    for k in range(5, room.n):
        b = room.boxes[k]
        if room.names[k].startswith("wall"): continue
        c = [(b[0] + b[6] * i * b[3] + b[7] * j * b[5], b[2] - b[7] * i * b[3] + b[6] * j * b[5]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        d.polygon([X(*v) for v in c], outline="gray", fill=(215, 215, 215)); d.text(X(b[0], b[2]), room.names[k][:6], fill=(120, 120, 120))
    for i, p in enumerate(P):
        a, b = X(p[3], p[5]), X(p[0], p[1])
        d.line([a, b], fill="red"); d.ellipse([b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6], fill="blue"); d.rectangle([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill="red"); d.text((a[0] + 6, a[1] - 6), str(i + 1), fill="black")
    return im


if __name__ == "__main__":
    room = make_room(int(sys.argv[1])); R = search(room, robust=True)
    ims = []
    for i, p in enumerate(R["shots"].P):
        im, o = shade(room, p)
        c = Image.new("RGB", (490, 520), "white"); c.paste(im.resize((im.width * 480 // max(im.size), im.height * 480 // max(im.size))), (5, 25))
        ImageDraw.Draw(c).text((5, 5), f"{i + 1}: {o[0]:.3f} A {o[1]:.2f} R {o[2]:.2f} clean {o[6]:.2f} busy {o[7]:.2f} bal {o[8]:.2f} edge {o[9]:.2f} layer {o[10]:.2f} fr {o[12]:.1f}", fill="black")
        ims.append(c)
    sheet = Image.new("RGB", (490 * 3 + 520, 1040), "white")
    for i, c in enumerate(ims): sheet.paste(c, (490 * (i % 3), 520 * (i // 3)))
    sheet.paste(plan(room, R["shots"].P), (1475, 20)); sheet.save(sys.argv[2])
    print(R["shots"].score, R["T"]["total"])
