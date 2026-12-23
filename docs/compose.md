# compose: finding good shots in a room, and saying why

Give it a `room.json`; it returns a handful of clearly different shots with a score, reasons in plain words, and steps to set each one up.
Why the score looks the way it does: [research/composition-math.md](research/composition-math.md). Why the search works the way it does:
[research/fast-view-search.md](research/fast-view-search.md). This page describes what was built and what was measured on it.

![Six shots the tool found in the invented demo room, as it sees them](compose_demo.png)

```bash
python -m roomtwin.compose.sheet rooms/demo/room.json shots.png [--aspect 9:16] [--shots MCU MS WS] [--wish '{"seat": "desk"}'] [--json shots.json]
python -m roomtwin.compose.backdrop rooms/demo/room.json [--sheet walls.png]
```

```python
from roomtwin.compose import find_shots, score_view, backdrops
J["shots"] = find_shots(J, k=6, shots=("MCU", "MS", "WS"), aspect="16:9")     # best first
score_view(J, J["shots"][0])        # {"total", "terms", "why", "fix", "rejected", "shot"}; numpy only, about 0.1 s, also inside Blender
backdrops(J)                        # walls and corners as backgrounds, best first, each with its best shot
```

Shot kinds: `CU` close, `MCU` chest-up, `MS` waist-up (desk tutorials: the desk seat is preferred when it is within 15 points of the best),
`WS` wide, `BROLL` a thing with nobody in the picture.

`wish`, everything optional: `background` ("shelf", an object id, "window", "wall 2": the wall that is behind the head, numbered as in `backdrops`), `side` (left, right, middle: where the person is in the picture),
`seat` (chair, bed, desk, standing), `window` (front, beside, behind: where it is as seen from the person), `lens`, `look: "away"`, `preset`.
`subject` with a `pos` keeps the person there and only moves the phone; with a `yaw_deg` the body keeps that direction too. A misspelt wish, shot kind, seat,
lens, light preset or background raises a `ValueError` that lists what is possible. When nothing fits, the list is empty and `info["note"]` says so.
Fewer than `k` shots come back when the room has no more clearly different ones.

**Reasons.** `why` holds up to three reasons that set this shot apart from the others in the list, then, when the shot has no `fix`, one line that starts with
"but": what you give up with it (a plain wall, light from behind, the 0.5x lens, a chair that has to move). `fix` holds what to change, the most
rewarding change first. Whoever prints `why` can show the "but" line in another colour.

## How it works

| step | file | what happens |
|---|---|---|
| scene | `scene.py` | room.json → boxes, walls, one flat colour and one brightness per surface. Lamps and screens that are on or off, and things a preset adds, moves or hides, come from `spec.with_preset`. Open door leaves stand in the room as boxes. Direct light with furniture shadows plus one even bounce, for the chosen preset; exposed for the face. Any outline, also concave or turned |
| person | `person.py` | 19 ellipsoids with the mannequin's proportions; standing, sitting and talking, sitting and working |
| places | `spots.py` | person: free floor, the chair at home or rolled elsewhere, at the desk, on the edge of a bed, mattress or sofa. Phone: tripod on free floor, or standing on furniture. A tripod needs 20 cm around it with the phone at 90 cm, growing to 35 cm at 1.5 m and above (`J["phone"]["tripod_m"]`), near the floor only: legs may reach under a desk |
| camera | `framing.py` | says where the eyes land in the picture and how large the head is, and solves pan, tilt and distance. One definition of the angle of view, shared with Blender |
| rules | `terms.py` | 28 terms: 21 about faults, 7 about ideas; their weights per kind of shot, and the sentences. The only place where a measurement becomes points |
| measuring | `view.py`, `fast.py` | the same measurements twice: numpy (explains; runs in Blender) and compiled with numba (searches). A test keeps them equal |
| search | `search.py` | all places by arithmetic, the promising ones as 96 x 54 pictures, many starts polished, the last ones as 320 x 180 pictures, in which each chosen shot may still move by a few centimetres |
| words | `words.py`, `sheet.py`, `backdrop.py` | names, directions, contact sheet, background report |

The score is `100 * (0.7 * weighted average of the faults + 0.3 * worst critical one) * (1 - 0.18 * (1 - interest))`, 0 when the shot is impossible (face hidden or turned away, head cut, phone closer than 55 cm).
`interest` runs from 0 (correct but empty) to 1 (two strong ideas); see "Ideas" below.
The last ranking uses 30 % score and 70 % average score under small errors (6 cm, 7 degrees of body turn, 2 % of the frame), reported as `steady`:
a low `steady` next to a high `score` means the shot works only when set up exactly.
At most two shots share the wall behind the head, and a second shot in front of a plain wall has to be 8 points better than something else. When a desk
is in the room, seats at it get their own share of the search: they are few, and would hardly be looked at among all the places to stand.

A shot may ask to move the chair (`moves`), and unused ring or panel lights are taken out of the picture. Whoever renders the shot has to do the same.

To plan frame, light and clearing up together use [direct](direct.md); `find_shots` takes the lamps as they are.

## Ideas

The first version put "a nice background", "depth", "lines" and "frame in a frame" into the average, each with a weight of a few hundredths. The result was correct and dull: a plain wall lost 4 points against the best corner of the
room. Seven ideas now make one number, `interest = (1 - product of (1 - strength of the idea for this kind of shot * how much of it is there)) / 0.85`: one strong idea carries a picture, a second adds something, a fourth
hardly anything. A picture without any loses 18 %. That is less than any clear fault costs, so a pole behind the head cannot be paid for with a bookshelf, and an idea counts only as far as no fault spoils it.

- **setting**: plants, books, notes, pictures behind you (video-call study in the note).
- **lamps**: a table lamp or fairy lights that are on and in the picture. How much one counts depends on how it compares with the other light where it stands: in a bright room it is just a lamp. A bare tube in the picture is no such lamp, it is a fault.
- **layers**: *furniture* near the lens, with something to see at the far end. An air purifier or a bag in front only stands in the way.
- **lines**, **frame_in** (also a tall wardrobe or curtain that closes one side), **third** (you off the middle *and* something that balances you), **calm** (you in the middle of a quiet background; a real idea, not the absence of one).

**tidy** is a new fault: washing, an unmade bed, open wardrobes, things lying on the floor, an open door to a dark room. A crowded desk counts a little. What a shot clears away first (`dress`) is not counted.

## What differs from the research note

Looking at contact sheets showed mistakes that the numbers did not. Changes made for that reason (they are judgement, not measurement):

- **clear**: something in front of the body costs points, the chest most. A desk or a bed counts half, because it belongs there; a lamp counts in full.
- **front**: something large close to the lens costs points, more the higher it reaches into the picture. Low along the lower edge it is a normal foreground.
- **facing**: the body may turn 35 degrees away from the phone in chest-up shots and 42 in wider ones; more costs points, and over 105 degrees the
  phone sees the back of the head and the shot is rejected.
- **crop**: the lower edge must not cut feet or knees; a cut through the shins is half a mistake. Good cuts are below the shoes, at the thigh or at the lap. For
  someone sitting this is worked out from where knees and shoes land in the picture.
- **merger**: door frames, mirrors, pictures, poles and room corners count as lines even in the colour of the wall behind them, because a real
  one always shows as a line. Flat colours alone missed them in 17 of 64 shots.
- **light**: under 60 lux on the face the shot loses points, under 5 it counts as black. Above that this score leaves the light to `roomtwin/light`.
- **mirror**: when the phone sees itself, that counts as something that draws the eye, and the fix says how far to move.
- **Wide shots** are about the room, so leaning walls sink them, and the phone may stand lower than the eyes (the picture is level then).
- **Upright frames**: people 15 % smaller, and chest-up almost centred, because the shoulders do not fit otherwise.
- **Leaning walls** weigh more in waist-up shots (.07 instead of .05).
- **Glare** starts at L* 93 instead of 88, because a cream wall in good light reached 88 and sank every shot in a bright room. A bright
  window that makes the phone darken the face costs extra.
- **Separation** compares the background with the rim of the body only; the average over the body hid a dark shirt on a dark wall.
- **Talking shots face the phone.** With `look: "away"` the body turns up to 70 degrees away and `facing` does not count.

## Measured

On an M1 Pro that other jobs kept busy (load 7 to 17). `python tests/compose/validate.py <name>` repeats each one.

| question | result |
|---|---|
| Do the two implementations agree? | largest difference 0.02 points over 612 random views: 3 rooms (concave, turned), 16:9 and 9:16, two picture sizes |
| Inside Blender 5.2's Python (numpy only)? | same total as outside on the demo shot, 90 ms per view |
| Do bad frames lose? | the research note's test frames: lowest good 92.3, highest bad 87.9; every planted fault among the first two fixes |
| Planted faults, 10 good shots each | see below |
| 1 cm and 0.5 degrees of shake | 96.3 % of 9,916 cases move less than 3 points (half of them less than 0.27; the worst 1 % more than 5.7, mostly an edge that starts to touch the head). Before the ideas it was 97.1 % |
| Time, new process | 4.7 s with 4 threads; about 25 s the first time after a code change, while it compiles in two processes |
| Time, same process | 3.7 s with 4 threads, 2.9 s with 6, in the demo room |
| Do the placement terms order crops as people do? | 353 photos with one face, about 86 crops each, rated by 7 people (GAICD v2): rank correlation 0.66 inside a photo, 0.65 on the 41 test photos (bar: 0.60), 0.15 with the face position of another photo (bar: under 0.10, **missed**: people like large crops, and that part needs no face). The best crop is in the human top 10 in 37 % (chance 12 %, bar 55 %, **missed**: these terms ignore everything but the face) |
| Does the crop people like best beat the same crop moved? | slid by 10 %: 68 %, by 20 %: 80 %, by 30 %: 87 % (bar: 70 % at 20 %, rising); head 25 % smaller 69 %, larger 75 %. Test photos: 70, 81, 85, 77, 73 % |

| fault | demo room: smallest, median drop | named in the first two fixes | real room: smallest, median drop | named |
|---|---|---|---|---|
| back against the wall | 26, 33 | 10 of 10 | 20, 30 | 10 of 10 |
| dark pole behind the head | 10, 13 | 10 of 10 | 1, 12 | 10 of 10 |
| pole in the colour of the wall | 12, 13 | 10 of 10 | 1, 12 | 10 of 10 |
| edge of a door behind the head | 12, 14 | 10 of 10 | 0, 11 | 9 of 10 |
| mirror right behind the head | 15, 17 | 10 of 10 | 8, 16 | 10 of 10 |
| screen in front of the face | 88, 93 | 10 of 10 | 80, 90 | 10 of 10 |
| lamp in front of the belly | 14, 30 | 10 of 10 | 0, 27 | 9 of 10 |
| plant close to the lens | 35, 66 | 10 of 10 | 37, 81 | 10 of 10 |
| camera too low | 33, 92 | 10 of 10 | 80, 90 | 8 of 10 |
| body turned by 75 degrees | 20, 35 | 10 of 10 | 20, 38 | 10 of 10 |
| back to the phone | 88, 93 | 10 of 10 | 80, 90 | 10 of 10 |
| all lights off | 32, 38 | 10 of 10 | 26, 35 | 10 of 10 |

The real room is the measured one as it is, with everything that lies about; it is not in this repository, so only the numbers are here. The smallest drops come from the weakest of the ten shots: in it the head touches an edge already, so one
more pole or door edge costs next to nothing (that is a weakness: the score does not count a second fault of the same kind); and a planted lamp that falls below the lower edge of the picture is no fault. The brute-force table below was measured before the ideas changed the scale.

**Against brute force.** Reference: a grid with a place every 25 cm, 10 degrees between directions, 4 sizes, 5 camera heights, 7 places across and all lenses (at most
1.2 million pictures per kind of shot, drawn at random when the grid has more), then ten times the normal polish and the same final choice. So it is a
strong reference, not a proof of the best possible. Average score of the chosen shots, in brackets their average under small errors:

| room | reference | grid without polish | `find_shots` | with `budget_s=2` | pictures: grid / ours |
|---|---|---|---|---|---|
| demo | 95.1 (90.0) | 94.0 (89.0) | 94.8 (91.2) | 92.3 (85.7) | 3.6 M / 71 k |
| random 0 | 96.8 (92.9) | 96.2 (94.1) | 96.9 (93.0) | 96.3 (94.1) | 3.5 M / 72 k |
| random 1 | 97.5 (95.0) | 97.4 (94.7) | 97.6 (95.9) | 96.9 (94.6) | 3.6 M / 67 k |
| random 2 | 92.1 (87.9) | 92.0 (89.6) | 90.6 (88.7) | 88.5 (81.3) | 1.6 M / 66 k |
| random 3 | 97.9 (95.2) | 96.9 (95.1) | 97.7 (95.2) | 96.4 (94.2) | 1.3 M / 59 k |

`find_shots` is at most 1.5 points below the reference (random 2, a cramped room), and never below it in the average under errors; with `budget_s=2` at most 3.6 (6.6).
Small differences either way come from which different pictures were kept.

## What it does not know

- **Whether people agree.** The placement rules come from measured preferences, many others are convention, and the weights were not fitted to
  anyone's picks. Nobody but the author has judged these shots.
- **What things really look like.** A bookshelf is a striped box and a plant is a green one. Texture, clutter on a shelf and reflections in a mirror are
  not seen, except the phone itself. Ten demo shots rendered in Blender had the same framing and the same things in the same places as here, but books and
  shelf boards ran along the head in the shot with 99 points. Judge the final candidates in a render.
- **Where a missing chair comes from.** With a desk but no chair in the room, "at the desk" assumes that you bring one.
- **The head turns to the phone.** Shots with a turned body say "eyes to the phone"; a mannequin that keeps its head straight looks past it.
- **Light in detail.** One brightness per surface: good enough to notice a window behind you or a dark corner, not to judge a lighting set-up (that is
  the light part's job).
- **The phone's video crop** is taken as 1.1 from `J["phone"]`; it has not been measured on the owner's phone. A wrong value scales every distance.
- Scores are close together near the top. 97 against 94 is not a real difference; the reasons and the picture are.
