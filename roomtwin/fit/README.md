# roomtwin.fit: from points read off the photos to placed, sized objects

Somebody with eyes (a person or an assistant) names the corners of an object in a few photos. This package turns those pixels into metres:
where the thing stands, how it is turned, how big it is, how sure that is, and pictures to check it by.

```
rooms/room1/base.json         the empty room: walls, height, openings, beam, lights, phone. Hand-made once
rooms/room1/answers/*.json    points read off the photos (format: roomtwin/capture/tasks.py). ONE FILE PER PERSON
rooms/room1/parts/*.json      finished pieces: {"objects": [...], "lights": [...], "room": {...}}. ONE FILE PER PERSON
        │  python -m roomtwin.fit rooms/room1
        ▼
rooms/room1/room.json         generated. Never edit it; when branches meet, run the command again instead of merging it
```

## Add an object, step by step

1. **Look.** `python -m roomtwin.fit sheet rooms/room1 IMG_7280 x0 y0 x1 y1` cuts a gridded, zoomed crop. The numbers on every grid are *sheet units*
   (long side of the photo = 1536), the same on every crop, and they are what you write down. Read from crops at most 200 units wide: that gives
   1-2 units of error instead of 5. Pictures go to `work/<worktree>/room1/` (never in git: they show a private home).
2. **Write** the object into your own `answers/<name>.json`: `id`, `kind`, `on`, `boxes`, `points` (names per kind: `KINDS` in `capture/tasks.py`,
   where "front" is defined for each kind; left and right are seen by somebody who faces that front).
   Two photos from clearly different places are best. One is enough when it stands on or hangs on something known, and most of its corners show.
3. **Run** `python -m roomtwin.fit rooms/room1 --only my_id --no-overlays` (about 5 s).
4. **Judge the picture**, not only the numbers: `closeups/my_id.jpg` shows the fitted outline and your readings (red; orange = "hidden").
   `python -m roomtwin.fit points rooms/room1 my_id` shows every reading very close, with a green cross where the fit puts it: it finds the wrong one.
5. Before you commit: the full run (`python -m roomtwin.fit rooms/room1`), then look at `overlays/<photo>.jpg`. Commit your answers and parts files.

Table columns: `px` typical distance between reading and model in sheet units (good: under 3; look again: over 6), `max` the worst point,
`without` how well a photo is predicted that was left out, `depth` how far the measured depth lies outside each face in cm (clutter on a table
top shows as +1 to +3), `guessed` sizes nobody could see.

## Fields that help the fit

| field of an answer | meaning |
|---|---|
| `"on": "desk"` / `"floor"` / `"wall"` / `"ceiling"` | fixes its height or its distance from the wall. Stacks work: the panda is on `screen`, the screen on `desk` |
| `"against_wall": true` | its **back** is within a hand's width of a wall: gives direction and hidden depth. Not for things that stand askew |
| `"movable": true` | one place per photo session. If all photos agree on one place anyway, that is used and noted |
| `"sessions": {"B": {"on": "desk"}}` | it stood on something else in session B |
| `"height": "free"` | it lies on something uneven (a heap, a shelf inside): its height comes from the points; needs two photos |
| `"size_guess": [0.9, null, 0.02]` | width, height, depth in metres where you know better than the usual size, e.g. a thickness. Counts as +-10 % |
| `"leans": true` | it leans back (a picture on the floor); result: `lean_deg`. Screens always may |
| `"wall": 2`, `"off": 0.045` | only if the wall is chosen wrongly, or the thing hangs on something flat in front of the wall (here: the beam) |
| `"on": "wardrobe", "face": "front"` | it hangs on an upright side of another object (front, back, left, right) |
| `"yaw_deg": 90` | start direction, when the fit picks a wrong one |

Round things (`clutter`, `mug`, `plant`, `blob`, ...) are read by outline: `base_center`, `top`, and in every photo the outermost points
`left_most` and `right_most`. `clutter` with `attrs.shape` `"box"` or `"book"` may be turned; a real box is better as kind `box`.
Wires: `p1`, `p2`, ... in order; a point seen in one photo takes the surface under it from the depth map.

**Flat things on walls** (sticky notes, switches, pictures) are faster to read in metres:
`python -m roomtwin.fit wall rooms/room1 1 IMG_7289 0.9 1.76 0.7 1.75` shows that piece of wall 1 straight on with a centimetre grid.
Horizontal numbers are `s` along the wall, vertical ones the height. Put the result into a parts file; `spec.on_wall(J, wall, s, y, off)` gives `pos` and `yaw_deg`.

## Parts

`{"id": "wardrobe", "mat": {...}}` adds fields to a fitted object. A new id is a new object. `pos` or `size` in a part win over the fit (and are
reported). Lamps the base knows (`tube`, `lamp`, `fairy`, `ring`, `window_light`) keep their measured brightness when their place is fitted under the
same id. `"on"` of a light means lit; what it stands on is `stands_on`. A door or window read as an answer replaces the base's one in the same place.

## What comes out

`pos`, `yaw_deg`, `size`, options for the builder (`mirror: [x0, y0, x1, y1]` in the front's own axes from the middle of the underside, `cornice`, `foot`,
`pedestal: {side, w, inset: [side, front]}`, `back_panel` (0 = open under the desk), `panel_h`, `lean_deg`, `seat_h`, `mattress_h`, `tilt_deg`, `open_deg`), `sessions`, `source: "fit"`, one `sigma`
for place, sizes and direction, and `evidence`. Doors and windows become `room.openings`.

Layout clean-up (`layout.py`): out of the walls, solid things apart when they overlap by more than 1 cm, direction snapped to the walls when the photos
cannot tell the difference. No move is over 6 cm, each is written down (`evidence.moved_cm`), anything bigger is only reported.

## How well it works (room1, unless it says demo)

| check | result |
|---|---|
| the invented demo room, 18 things read by eye from its photos, truth known (`tests/fit/test_demo_reading.py`) | typically 0.5 cm off in place (worst: plant 6, bed and ring light 3) and under 0.5 cm in width and height; doors and windows within 3 cm |
| screen against its data sheet (730 x 432 mm, not given to the fit) | 731 x 443 mm including its feet |
| desk height against the laptop lying on it (773 mm) | 771 mm |
| drawer block, wardrobe and screen faces against the depth maps | 0.0 to 0.8 cm |
| typical distance of the outline from the readings | 1.1 to 2.6 units of 1536 |
| the same objects from one photo only | typically 1 cm in place, 1 to 2 cm in size, when their feet or support are visible |

The depth maps are used in two ways: as a check, and as a rough distance (+-5 cm) for things seen from one spot, which turned hopeless
one-photo screens (off by 10-50 cm) into usable ones (1-3 cm). Fitting to the depth of whole faces (`--depth`) changed sizes by under 4 mm when two or
more photos were read and pulled table tops towards the clutter, so it is off.
