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

`wish`, everything optional: `background` ("shelf", an object id, "wall 2"), `side` (left, right, middle: where the person is in the picture),
`seat` (chair, bed, desk, standing), `window` (front, beside, behind: where it is as seen from the person), `lens`, `look: "away"`, `preset`.
`subject` with a `pos` keeps the person there and only moves the phone. An unknown background raises an error that lists what the room has; when
nothing fits, the list is empty and `info["note"]` says so. Fewer than `k` shots come back when the room has no more clearly different ones.

## How it works

| step | file | what happens |
|---|---|---|
| scene | `scene.py` | room.json → boxes, walls, one flat colour and one brightness per surface. Direct light with furniture shadows plus one even bounce, for the chosen preset; exposed for the face. Any outline, also concave or turned |
| person | `person.py` | 19 ellipsoids with the mannequin's proportions; standing, sitting and talking, sitting and working |
| places | `spots.py` | person: free floor, the chair at home or rolled elsewhere, at the desk, on the edge of a bed, mattress or sofa. Phone: tripod on free floor, or standing on furniture |
| camera | `framing.py` | says where the eyes land in the picture and how large the head is, and solves pan, tilt and distance. One definition of the angle of view, shared with Blender |
| rules | `terms.py` | 21 terms, their weights per kind of shot, and the sentences. The only place where a measurement becomes points |
| measuring | `view.py`, `fast.py` | the same measurements twice: numpy (explains; runs in Blender) and compiled with numba (searches). A test keeps them equal |
| search | `search.py` | all places by arithmetic, the promising ones as 96 x 54 pictures, many starts polished, the last ones as 320 x 180 pictures |
| words | `words.py`, `sheet.py`, `backdrop.py` | names, directions, contact sheet, background report |

The score is `100 * (0.7 * weighted average + 0.3 * worst critical term)`, 0 when the shot is impossible (face hidden, head cut, phone closer than 55 cm).
The last ranking uses 30 % score and 70 % average score under small errors (6 cm, 7 degrees of body turn, 2 % of the frame), reported as `steady`:
a low `steady` next to a high `score` means the shot works only when set up exactly.
At most two shots share the wall behind the head.

A shot may ask to move the chair (`moves`), and unused ring or panel lights are taken out of the picture. Whoever renders the shot has to do the same.

## What differs from the research note

Looking at contact sheets showed mistakes that the numbers did not. Changes made for that reason (they are judgement, not measurement):

- **clear**: something in front of the chest costs points; in a wide shot also in front of the legs.
- **crop**: the lower edge must not cut feet or knees.
- **setting**: a small bonus for a plant, books, pictures or a lamp behind (after the video-call study in the note). Its absence is never called a fault.
- **Upright frames**: people 15 % smaller, and chest-up almost centred, because the shoulders do not fit otherwise.
- **Leaning walls** weigh more in waist-up shots (.07 instead of .05).
- **Glare** starts at L* 93 instead of 88, because a cream wall in good light reached 88 and sank every shot in a bright room. A bright
  window that makes the phone darken the face costs extra.
- **Separation** compares the background with the rim of the body only; the average over the body hid a dark shirt on a dark wall.
- **Talking shots face the phone.** The body may turn away in wide shots only, or with `look: "away"`.

## Measured

On an M1 Pro that other jobs kept busy (load 7 to 17). `python tests/compose/validate.py <name>` repeats each one.

| question | result |
|---|---|
| Do the two implementations agree? | largest difference 0.02 points over 612 random views: 3 rooms (concave, turned), 16:9 and 9:16, two picture sizes |
| Inside Blender 5.2's Python (numpy only)? | same total as outside on the demo shot, 90 ms per view |
| Do bad frames lose? | the research note's test frames: lowest good 91.5, highest bad 87.5; every planted fault among the first two fixes |
| Planted faults in the demo room, 10 good shots each | see below |
| 1 cm and 0.5 degrees of shake | 97.6 % of 9,924 cases move less than 3 points (half of them less than 0.1; the worst 1 % more than 8.5, mostly an edge that starts to touch the head) |
| Time, new process | 4.9 and 5.9 s with 4 threads in two tests; 52 s the first time after a code change, while it compiles |
| Time, same process | 3.8 to 5.3 s with 4 threads. 6 threads gave 3.0 to 3.7 s in one test and 4.9 s in another: no clear gain on a busy machine |

| fault | smallest drop | median drop | named in the first two fixes |
|---|---|---|---|
| back against the wall | 28 | 30 | 10 of 10 |
| pole behind the head | 11 | 13 | 10 of 10 |
| screen in front of the face | 93 | 98 | 10 of 10 |
| camera too low | 34 | 69 | 8 of 10 (in the other two it says "too small", which lowering the phone also caused) |

**Against brute force.** Reference: a grid with a place every 25 cm, 10 degrees between directions, 4 sizes, 5 camera heights, 7 places across and all lenses (at most
1.2 million pictures per kind of shot, drawn at random when the grid has more), then ten times the normal polish and the same final choice. So it is a
strong reference, not a proof of the best possible. Average score of the chosen shots, in brackets their average under small errors:

| room | reference | grid without polish | `find_shots` | with `budget_s=2` | pictures: grid / ours |
|---|---|---|---|---|---|
| demo | 95.7 (94.0) | 95.4 (92.7) | 95.8 (92.8) | 95.7 (93.8) | 3.6 M / 74 k |
| random 0 | 98.2 (97.2) | 97.1 (96.6) | 97.7 (97.0) | 96.5 (95.7) | 3.6 M / 72 k |
| random 1 | 98.3 (97.5) | 98.1 (97.8) | 98.2 (97.9) | 97.3 (97.0) | 3.6 M / 76 k |
| random 2 | 98.0 (97.3) | 97.3 (96.1) | 98.0 (96.8) | 97.9 (96.6) | 2.3 M / 65 k |
| random 3 | 98.2 (97.5) | 97.6 (97.0) | 98.0 (97.3) | 97.0 (95.8) | 1.9 M / 66 k |

`find_shots` is at most 0.5 points below the reference (at most 1.2 in the average under errors); with `budget_s=2` at most 1.7.
In the demo room the reference and the short run kept only five clearly different shots, so those averages are over five. Small differences either way come from
which different pictures were kept.

## What it does not know

- **Whether people agree.** The placement rules come from measured preferences, many others are convention, and the weights were not fitted to
  anyone's picks. Nobody but the author has judged these shots. The test with professional photos against nudged copies is still to do.
- **What things really look like.** A bookshelf is a striped box and a plant is a green one. Texture, clutter on a shelf and reflections in a mirror are
  not seen. Judge the final candidates in a Blender render.
- **Light in detail.** One brightness per surface: good enough to notice a window behind you or a dark corner, not to judge a lighting set-up (that is
  the light part's job).
- **The phone's video crop** is taken as 1.1 from `J["phone"]`; it has not been measured on the owner's phone. A wrong value scales every distance.
- Scores are close together near the top. 97 against 94 is not a real difference; the reasons and the picture are.
