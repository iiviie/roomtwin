"""Task sheets: photos and zoomed crops with a numbered grid, plus task.json and a README saying exactly what to fill in.

    private/tasks/1_inventory/  README.md  task.json  IMG_1.jpg ...
    private/tasks/2_points/     README.md  task.json  desk_1.jpg ...     one object, its best photos side by side
    private/tasks/3_recheck/    README.md  task.json  desk__top_front_left__IMG_1.jpg ...

The numbers on every grid are sheet units (roomtwin.capture.tasks): the same corner has the same numbers on the whole photo and
on any crop of it.
"""
from __future__ import annotations
import json
import shutil

import cv2
import numpy as np

from . import tasks as T

EDGE = 34                # white margin for the numbers
VIEW = 1480              # longest picture side; with the margins just under what assistants see without shrinking (~1568)


def grid_sheet(view, box=None, step=None, marks=(), path=None, full=None, size=VIEW, title=None):
    """The part `box` (sheet units) of a photo with a numbered grid around it, `size` px long. marks: [(x, y, label, color)]."""
    im = full if full is not None else view.rgb()
    k = T.unit(view)
    W, H = view.width / k, view.height / k
    x0, y0, x1, y1 = box if box is not None else (0, 0, W, H)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    a, b, c, d = (int(round(v * k)) for v in (x0, y0, x1, y1))
    crop = im[b:max(d, b + 2), a:max(c, a + 2)]
    x0, y0, x1, y1 = a / k, b / k, (a + crop.shape[1]) / k, (b + crop.shape[0]) / k        # what was really cut out
    z = min(size / (x1 - x0), size / (y1 - y0))                                            # screen pixels per unit
    w, h = round((x1 - x0) * z), round((y1 - y0) * z)
    pic = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if z < k else cv2.INTER_CUBIC)
    step = step or next(s for s in (5, 10, 20, 25, 50, 100) if s * z >= 60 or s == 100)
    S = np.full((h + 2 * EDGE, w + 2 * EDGE, 3), 255, np.uint8)
    for horizontal in (False, True):
        lo, hi, n = (y0, y1, h) if horizontal else (x0, x1, w)
        for v in np.arange(np.ceil(lo / step) * step, hi + 1e-6, step):
            p = int(round((v - lo) * z))
            if p >= n:
                continue
            strong = round(v / step) % 5 == 0
            line = pic[p:p + 1] if horizontal else pic[:, p:p + 1]
            line[:] = (line * (.45 if strong else .68) + np.array([255, 40, 160]) * (.55 if strong else .32)).astype(np.uint8)
            s = f"{v:.0f}"; (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)
            for far in (0, 1):
                at = ((w + EDGE + 3 if far else EDGE - tw - 3), EDGE + p + th // 2) if horizontal else (EDGE + p - tw // 2, (h + EDGE + th + 6 if far else EDGE - 6))
                cv2.putText(S, s, at, cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
    for x, y, label, color in marks:
        p = (int(round((x - x0) * z)), int(round((y - y0) * z)))
        cv2.drawMarker(pic, p, (0, 0, 0), cv2.MARKER_CROSS, 25, 3, cv2.LINE_AA); cv2.drawMarker(pic, p, color, cv2.MARKER_CROSS, 23, 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        q = (int(np.clip(p[0] + 9, 2, max(2, w - tw - 2))), int(np.clip(p[1] - 9, th + 2, h - 4)))
        cv2.putText(pic, label, q, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(pic, label, q, cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    S[EDGE:EDGE + h, EDGE:EDGE + w] = pic
    if title:
        S = np.vstack([np.full((30, S.shape[1], 3), 255, np.uint8), S])
        cv2.putText(S, title, (EDGE, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (200, 0, 90), 2, cv2.LINE_AA)
    if path:
        cv2.imwrite(str(path), S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return S


def _fresh(folder):
    if folder.exists():
        shutil.rmtree(folder)                  # only ever holds sheets written by this module
    folder.mkdir(parents=True)
    return folder


def inventory(room, views):
    d = _fresh(room.tasks / "1_inventory")
    photos = []
    for n, v in views.items():
        grid_sheet(v, step=100, path=d / f"{n}.jpg")
        k = T.unit(v)
        photos.append(dict(photo=n, sheet=f"{n}.jpg", session=chr(65 + v.session), size=[round(v.width / k), round(v.height / k)]))
    template = {"schema": T.SCHEMA, "read_by": "", "objects": [
        {"id": "desk", "kind": "desk", "name": "Desk", "on": "floor", "against_wall": True, "movable": False, "look": "oak top, black metal legs",
         "tags": [], "attrs": {}, "boxes": {list(views)[0]: [410, 770, 905, 1180]}}]}
    task = dict(schema="roomtwin.tasks/1", round="inventory", fill_in=str(room.answers_path), photos=photos, rules=T.RULES[:1] + T.RULES[-1:],
                kinds={k: dict(use=q.what or k.replace("_", " "), attrs=q.attrs) for k, q in T.KINDS.items()}, tags=T.TAGS, template=template)
    (d / "task.json").write_text(json.dumps(task, indent=1))
    many = len({v.session for v in views.values()}) > 1
    (d / "README.md").write_text(f"""# Round 1 of 2: what is in the room, and where in each photo

Look at every sheet in this folder ({len(photos)} photos with a grid). Write `{room.answers_path}` in the form of `template` in task.json.

1. List every piece of furniture, lamp, curtain, picture and rug, and the bigger loose things. Skip what is under about 4 cm.
   **Every door, also a closed one, and every window**, bare, bright or behind a curtain: the program cannot find them on its own (walls and glass look the
   same to it), and windows are the main light when filming. Before you finish, go round the walls once more and ask for each: door? window?
   Choose `kind` from `kinds` in task.json. One entry per real thing, also when it is in many photos. Two curtain panels are two entries.
2. For each, `boxes`: in EVERY photo that shows at least a third of it, [left, top, right, bottom] around the visible part, in grid numbers. Leave some air, 10 to 20 units.
3. `on`: "floor", "wall", "ceiling", or the id of what it stands on. `against_wall`: true when its back is within a hand's width of a wall.
4. `movable`: true for what people move around (chair, lamp, bag, laptop).{" The photos were taken in more than one session (see `session`); movable things may stand elsewhere in the other one. Still one entry." if many else ""}
5. `look`: colours and materials in a few general words. `tags`: see `tags` in task.json. `attrs`: only what you can see.
6. `"tidy": "remove"` for clothes, bags and clutter that one would clear away before filming.

{_rules(task['rules'])}
Then run the same command again:  roomtwin objects {room.root}
""")
    return d


def best_photos(o, views, count=4):
    """The photos to read an object from: large, not cut off by the picture's edge, taken from different directions. Movable
    things: per session."""
    out = []

    def cut(n):
        b, v = o["boxes"][n], views[n]; w, h = v.width / T.unit(v), v.height / T.unit(v)
        return .45 ** ((b[0] < 4) + (b[1] < 4) + (b[2] > w - 4) + (b[3] > h - 4))
    for ses in sorted({views[n].session for n in o["boxes"]}) if o.get("movable") else [None]:
        have = [n for n in o["boxes"] if ses is None or views[n].session == ses]
        area = {n: ((b := o["boxes"][n])[2] - b[0]) * (b[3] - b[1]) for n in have}

        def ray(n):
            b, v = o["boxes"][n], views[n]
            X = v.backproject([[(b[0] + b[2]) / 2 * T.unit(v), (b[1] + b[3]) / 2 * T.unit(v)]], 2.0)[0] - v.C
            return X / np.linalg.norm(X)
        rays, big, pick = {n: ray(n) for n in have}, max(area.values()), []
        while have and len(pick) < count:
            gain = lambda n: min(1, area[n] / big) ** .5 * cut(n) * (1 if not pick else .25 + min(1, min(np.degrees(np.arccos(np.clip(rays[n] @ rays[m], -1, 1))) for m in pick) / 35))
            n = max(have, key=gain); pick.append(n); have.remove(n)
        out += pick
    return [n for n in views if n in out]


def points(room, views, answers, ids=None):
    """Zoomed crops for the objects that have no points yet: several photos of one object per sheet while they stay readable."""
    d = _fresh(room.tasks / "2_points")
    todo, panels = [], {}
    objs = [o for o in T.unread(answers) if not ids or o["id"] in ids]
    want = {o["id"]: best_photos(o, views) for o in objs}
    for n, v in views.items():                      # photo by photo, so that each is opened once
        here = [o for o in objs if n in want[o["id"]]]
        im = v.rgb() if here else None
        for o in here:
            x0, y0, x1, y1 = o["boxes"][n]; m = max(.12 * max(x1 - x0, y1 - y0), 18)
            small = max(x1 - x0, y1 - y0) + 2 * m < 560                    # half a sheet still shows 1.3 px per unit
            panels.setdefault(o["id"], []).append((n, grid_sheet(v, (x0 - m, y0 - m, x1 + m, y1 + m), full=im, size=700 if small else VIEW, title=f"{o['id']} in {n}")))
    for o in objs:
        K, sheets = T.KINDS[o["kind"]], {}
        for k, page in enumerate(_pages(panels[o["id"]]), 1):
            f = f"{o['id']}_{k}.jpg"
            cv2.imwrite(str(d / f), page["image"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            sheets.update({n: f for n in page["names"]})
        todo.append(dict(id=o["id"], kind=o["kind"], front=K.front, need=list(K.need), points={n: p.text for n, p in K.points.items()}, sheets=sheets))
    task = dict(schema="roomtwin.tasks/1", round="points", fill_in=str(room.answers_path), rules=T.RULES, objects=todo,
                example={"id": "desk", "points": {list(views)[0]: {"top_front_left": [452, 803], "top_back_left": [470, 790, "hidden"]}}})
    (d / "task.json").write_text(json.dumps(task, indent=1))
    lines = []
    for t in todo:
        lines.append(f"## {t['id']} ({t['kind']})\n\nFront: {t['front']}.\nSheets: {', '.join(dict.fromkeys(t['sheets'].values()))} (photos {', '.join(t['sheets'])})\n")
        lines += [f"- `{n}`{' **(important)**' if n in t['need'] else ''}: {s}" for n, s in t["points"].items()] + [""]
    (d / "README.md").write_text(f"""# Round 2 of 2: name the corners

A sheet shows one object in up to four photos; the photo's name stands above each picture. For each object below, look at its sheets and add `points` to its entry in `{room.answers_path}`:

    "points": {{"IMG_1": {{"top_front_left": [452, 803], "top_back_left": [470, 790, "hidden"]}}, "IMG_2": {{...}}}}

{_rules(T.RULES)}
Do one object at a time, all its photos together: that is how mix-ups of left and right are avoided. Leave a corner out when you cannot see it (no null).
Nothing readable in any photo: `"points": {{}}`, it is then listed as not placed. Then run again:  roomtwin objects {room.root}
It checks that each corner is one point in space and that nothing stands with its front to the wall, and says which numbers do not fit.

""" + "\n".join(lines))
    return d


def _pages(panels, limit=1580):
    """Put named pictures in rows on as few pages of limit x limit px as fit: [dict(names, image)]."""
    rows = []                                                   # each: [names, pictures, width, height]
    for n, im in sorted(panels, key=lambda p: -p[1].shape[0]):
        h, w = im.shape[:2]
        r = next((r for r in rows if r[2] + 12 + w <= limit and h <= r[3]), None)
        if r is None:
            r = [[], [], -12, h]; rows.append(r)
        r[0].append(n); r[1].append(im); r[2] += w + 12
    pages = []
    for r in rows:
        p = next((p for p in pages if sum(q[3] + 8 for q in p) + r[3] <= limit), None)
        if p is None:
            p = []; pages.append(p)
        p.append(r)
    out = []
    for p in pages:
        S = np.full((sum(r[3] + 8 for r in p), max(r[2] for r in p), 3), 255, np.uint8); y = 0
        for names, ims, _, h in p:
            x = 0
            for im in ims:
                S[y:y + im.shape[0], x:x + im.shape[1]] = im; x += im.shape[1] + 12
            y += h + 8
        out.append(dict(names=[n for r in p for n in r[0]], image=S))
    return out


def recheck(room, views, answers, problems):
    """Close-ups of the points that do not fit, with the present reading and where the other photos say it should be."""
    d = _fresh(room.tasks / "3_recheck")
    tri, items = T.triangulated(answers, views), []
    by_id = {o["id"]: o for o in answers["objects"]}
    # a point known from two photos only: nobody can say which one is wrong, so both are shown
    for p in problems + [{**p, "photo": q} for p in problems if p.get("point") for r in [tri.get(p["object"], {}).get(p["point"])]
                         if r and len(r["photos"]) == 2 for q in r["photos"] if q != p["photo"]]:
        i, photo, name = p.get("object"), p.get("photo"), p.get("point")
        if not photo or i not in by_id or photo not in views:
            continue
        o = by_id[i]; marks = [(q[0], q[1], n, (60, 230, 90)) for n, q in o["points"].get(photo, {}).items()]
        f = f"{i}__{name or 'all'}__{photo}.jpg"
        if name and name in o["points"].get(photo, {}):
            q, m = o["points"][photo][name], 70
            r = tri.get(i, {}).get(name)
            if r is not None and len(r["photos"]) > 2:
                others = [ob for ob in T.observations({"objects": [o]}, views)[i][name] if ob.photo != photo and ob.session == (views[photo].session if o.get("movable") else ob.session)]
                if len(others) >= 2:
                    px, _ = views[photo].project(T._fit_point(others, views)["xyz"]); px = px[0] / T.unit(views[photo])
                    if np.isfinite(px).all():
                        marks.append((*px, "the other photos say here", (255, 170, 40))); m = max(m, 1.3 * np.abs(px - q[:2]).max())
            box = (q[0] - m, q[1] - m, q[0] + m, q[1] + m)
        else:
            x0, y0, x1, y1 = o["boxes"][photo]; box = (x0 - 30, y0 - 30, x1 + 30, y1 + 30)
        marks = [k for k in marks if box[0] <= k[0] <= box[2] and box[1] <= k[1] <= box[3]]
        grid_sheet(views[photo], box, marks=marks, path=d / f)
        items.append(dict(id=i, photo=photo, point=name, sheet=f, problem=p["text"]))
    task = dict(schema="roomtwin.tasks/1", round="recheck", fill_in=str(room.answers_path), rules=T.RULES, items=items)
    (d / "task.json").write_text(json.dumps(task, indent=1))
    (d / "README.md").write_text(f"""# Points that do not fit

Green crosses: what `{room.answers_path}` says now. Orange: where the other photos put the same corner. Orange is only right if the other
photos were read correctly, so look at the picture first: is the named corner really there? Correct the numbers, exchange swapped names, or delete
a point you cannot place. Do not move a point onto the orange cross just to make the message go away. Then run again:  roomtwin objects {room.root}

""" + "\n".join(f"- `{q['sheet']}`: {q['id']}{' ' + q['point'] if q['point'] else ''}: {q['problem']}" for q in items) + "\n")
    return d


def answers_overlay(room, views, answers):
    """All answers drawn on the photos: the picture to look at before trusting them."""
    from .overlay import COLORS, contact, Sheet
    color = {o["id"]: COLORS[k % len(COLORS)] for k, o in enumerate(answers["objects"])}
    for n, v in views.items():
        s, k = Sheet(v), T.unit(v)
        for o in answers["objects"]:
            c, b, pts = color[o["id"]], o["boxes"].get(n), o.get("points", {}).get(n, {})
            if b:
                x0, y0, x1, y1 = (int(q * k * s.k) for q in b)
                cv2.rectangle(s.im, (x0, y0), (x1, y1), c, 1, cv2.LINE_AA); s.text((b[0] * k, b[1] * k), o["id"], c)
            for name, q in pts.items():
                s.dot((q[0] * k, q[1] * k), c)
            for p, q in ((pts.get(a), pts.get(b2)) for a, b2 in _EDGES):          # join corners that share an edge
                if p and q:
                    cv2.line(s.im, *[tuple(int(x * k * s.k) for x in r[:2]) for r in (p, q)], c, 1, cv2.LINE_AA)
        s.save(room.overlays / f"answers_{n}.jpg")
    contact(sorted(room.overlays.glob("answers_*.jpg")), room.overlays / "all_answers.jpg")


def _edges():
    E = []
    for p in ("top_{}", "mattress_{}", "base_{}", "foot_{}", "{}"):
        c = [p.format(s) for s in ("front_left", "front_right", "back_right", "back_left")]; E += zip(c, c[1:] + c[:1])
    E += [(f"top_{f}_{s}", f"{b}_{f}_{s}") for f in ("front", "back") for s in ("left", "right") for b in ("bottom", "foot")]
    E += [("bottom_front_left", "bottom_front_right"), ("end_left", "end_right"), ("headboard_left", "headboard_right"), ("seat_front_left", "seat_front_right"), ("back_top_left", "back_top_right")]
    for p in ("{}", "panel_{}", "mirror_{}"):
        c = [p.format(s) for s in ("top_left", "top_right", "bottom_right", "bottom_left")]; E += zip(c, c[1:] + c[:1])
    return E


_EDGES = _edges()


def _rules(rules):
    return "Rules:\n" + "\n".join(f"- {r}" for r in rules) + "\n"
