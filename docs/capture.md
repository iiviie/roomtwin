# From a folder of photos to a measured room (`roomtwin new`, `roomtwin objects`)

You give a folder of phone photos. You get, in `rooms/<name>/`, where every photo was taken, how big the room is, its walls, floor
and ceiling, a depth map in metres for every photo, and an empty `room.json`. Then somebody with eyes names the furniture and points at its corners, and
the program checks those points. Turning them into furniture is the next part (`roomtwin/fit/`).

```bash
.venv/bin/python -m roomtwin.cli doctor                                  # is everything installed?
.venv/bin/python -m roomtwin.cli new ~/Desktop/photos --out rooms/x      # add --known "ceiling=2.60": one length from a tape measure
.venv/bin/python -m roomtwin.cli objects rooms/x --tasks                 # writes task sheets, says what to do, checks the answers
```

In Claude Code, "turn the photos in ~/Desktop/photos into my room" does all of it (`.claude/skills/roomtwin/SKILL.md`).

## Taking the photos

12 or more, standing, from every corner and from the middle, each piece of furniture in two photos from clearly different places, with its feet on the floor
visible. Include each wall's corners, the ceiling once or twice, and the door from inside. Do not zoom or crop, and do not move things in between. HEIC and JPEG
work. Measure one length with a tape while you are there, best the ceiling or the longest wall: photos do not contain the size of a room (next but one section). The lens comes from the EXIF data; without it 26 mm is assumed and the program says so. Photos taken more than 20 minutes apart become separate sessions, because things may have moved
(`--session-gap`).

## Files of a room

| file | what | in git? |
|---|---|---|
| `cams.json` | per photo: `K`, size, `R`, `t` (metres, floor y = 0), `session` | may |
| `shell.json` | walls, ceiling, openings, with the evidence and `assumed` sides | may |
| `room.json` | the result, `roomtwin.scene/1` (`docs/design.md`). It counts for walls and openings too, once it exists: `shell.json` is only the evidence | may |
| `capture.json` | where the size comes from and how sure it is, your measured lengths, unfinished steps, floor check, sharpness of the photos, timings | may |
| `answers.json` | what was read off the photos (format: `roomtwin/capture/tasks.py`) | may |
| `private/` | upright copies of the photos, task sheets, overlays, `checks/plan.png` | never |
| `work/` | network output, depth maps, logs, `room.blend` | never |

`roomtwin.views.scene_paths("x")` and `roomtwin.capture.rooms.Room("x")` know these places. `room1` is older and keeps its own
(`data/room1`, `outputs/room1/best`, `work/`); both functions translate, so code written for one works on the other.

## The six steps

Each step is skipped when it is done, so after an interruption the same command goes on. It starts again by itself when the photos in the folder have changed (a photo
more, a blurred one less), and refuses a folder with quite different photos. `--redo cameras` (or `photos`, `mono`, `frame`, `depth`, `shell`)
repeats from there. New walls mean an empty `room.json`: the old one is kept in `work/room_before_redo.json`, and `roomtwin objects` puts the furniture back from the answers.
The networks run behind the queue (`roomtwin/gpulock.py`) in pieces of at most 8 minutes.

1. **Photos.** Upright copies, focal length from EXIF, sessions, a warning about shaken ones (how steep the strongest edges are, in the worst direction; `photos.sharpness`). Photos whose shape MASt3R's loader cannot take exactly (16:9) lose a few pixel rows.
2. **Cameras.** MASt3R with the known focal lengths, every photo against every other (`methods/mast3r/run.py`).
3. **Depth of single photos.** MoGe-2, with the lens from EXIF and with its own guess (`methods/monodepth/run.py`).
4. **Floor, up, walls, size** (`capture/frame.py`, `capture/scale.py`). "Up" starts from how people hold phones: the direction that is most square to all the photos' horizontal axes. The
   floor is the lowest large level plane below the cameras. The wall direction is the peak of the surface normals. Size: next section.
5. **Metric depth** (`roomtwin/metric_depth.py`, method in `docs/rebuild.md`).
6. **Walls** (`roomtwin/shell.py --room`, method in `docs/shell.md`), from the metric depth instead of the raw points. A ceiling or a whole side that no photo shows is assumed (2.6 m; where the seen things end)
   and listed in `shell.json: assumed` and on the screen. Closed doors look like wall here; they come with the furniture answers.

## Scale without a ruler

Photos never contain the size of a room. `roomtwin new` collects opinions, each with an uncertainty, and takes their weighted mean:

| opinion | trusted to | room1, against the MacBook ruler | invented demo room, against the truth |
|---|---|---|---|
| MASt3R (trained on metres) | 7 % | +2.9 % | −7.4 % |
| MoGe-2 (depth of single photos; mean of its answers with the true lens and with its own guess of the lens) | 8 % | +3.1 % (+9.5 and −3.0) | −3.2 % (−1.4 and −4.9) |
| ceilings are about 2.70 m high | 6.5 % | −5.5 % | +3.7 % |
| **these three together, what `new` uses** | | **−1.3 %** (it printed ±4.6 %) | **−1.3 %** (it printed ±5 %) |
| after `objects`: doors are 2.04 m high (2 %), desks 0.74 m (4 %) | | not tried, nobody has read that room yet | **+0.6 %** (it printed ±2 %) |

Believe the printed error, not the two lucky −1.3 %: in both rooms the guesses erred in opposite directions. How much each is trusted, and the averaging for MoGe-2, was decided while looking
at room1; only the demo room was a blind test, and its door (2.03 m) and desk (0.74 m) are very ordinary. The networks' errors count as related (correlation 0.5), and when
opinions contradict each other the printed error grows.

A length you measured replaces the guesses and is only compared with them: `--known "ceiling=2.60"`, `"room length=4.2"`, `"wall 2=3.4"` at any time, `"desk width=1.22"` once the desk's corners
are known (`roomtwin scale rooms/x --known ...`), or two ends clicked in photos in a small file (`--known-file`, format in `capture/known.py`). Correcting is cheap: everything is multiplied, only the walls are
searched again.

## Measured on a room whose truth is known

The invented room `rooms/demo` was rendered as 14 phone photos (26 mm lens, 1200x1600, noise, two as HEIC, plausible EXIF) with known cameras: `tests/capture/render_demo.py`, `finish_demo.py`.
`roomtwin new` got only the photos. `tests/capture/compare_demo.py` compares:

| | automatic scale | with door and desk read off | `--known "ceiling=2.60"` | `--known "room length=4.2"` | `"desk width=1.5"` | bookshelf height in a file |
|---|---|---|---|---|---|---|
| size error | −1.3 % | +0.6 % | +0.5 % | +0.7 % | +1.4 % | +1.7 % |
| ceiling (2.60 m) | 2.55 | 2.60 | 2.60 | 2.61 | 2.62 | 2.63 |
| room (4.20 x 3.40 m) | 4.12 x 3.34 | 4.20 x 3.40 | 4.20 x 3.40 | 4.21 x 3.40 | 4.23 x 3.43 | 4.25 x 3.44 |

Independent of the scale: cameras 3.5 mm off (median, worst 5.3 mm) and 0.09° (worst 0.15°); walls 0.6 to 2.2 cm from their true place, exactly square; floor tilted 0.07° and 1 cm too high (a rug
covers a good part of it); the window found 1.15 m wide instead of 1.30 because the curtains cover its sides; the closed door not found, as expected.

**All the way through.** With the answers of the next section and `roomtwin/fit`, the photos alone, without any ruler, gave the furnished room. 16 of 18 things stand within 2.2 cm of their true place
(median 1.0 cm) and their sizes agree within 2.5 cm. The other two: the bed is 4 cm off and 10 cm too short (its corners are under the blanket), the plant is 8 cm off. The door is right to 1 cm, the window 5 cm too narrow behind
its curtains.

![Top: three of the 14 photos of the invented room. Bottom: the room rebuilt from the photos, seen from the same places](images/capture_demo.jpg)

Top: three of the 14 "photos". Bottom: what came out, built by `roomtwin/blend` and seen from the same camera places, with the light the advice for shot 1 suggests (night, ring light on). Place, size and kind of everything come from the photos. Colours
do not yet: the mug is white instead of red, the green wall is beige, and the prints and books are the builder's own. It looks so similar partly because the invented room was drawn with earlier versions of the same furniture builders.

A real room is harder than a rendering: photos are not perfectly sharp, lenses bend, things move. On room1 (13 real photos) this code finds the same six walls as the older, hand-checked `shell.json`, corners 1 to 7 cm apart,
ceiling 2.864 against 2.858 m; there is no tape measurement of that room.

Time for 14 photos on an M1 Pro: photos 1 s, cameras 9 min, single depth 2.5 min, scale 3 s, metric depth 2.5 min, walls 0.5 min: about 15 minutes, plus waiting when other heavy jobs hold the
queue. Correcting the scale: 50 s.

## The furniture answers

`roomtwin objects` alternates between the program and a reader. Round 1: a gridded copy of every photo; the reader lists the objects with a box in each photo. Round 2: zoomed crops, up to four
photos of one object on a sheet; the reader names corners by the numbers on the grid. Then the program triangulates every corner and refuses what cannot be true: rays that do not meet, left and right swapped, a mirrored table top. It says which photo is to blame and writes close-ups (`3_recheck`). `private/overlays/all_answers.jpg` shows all outlines for a final look.

The format, the kinds, every corner's exact meaning and the left/right rule are in `roomtwin/capture/tasks.py`, in one place, and the task sheets are generated from it.

**Tried once:** a Claude session read the 14 demo photos from the sheets (`tests/capture/demo_answers.json`). It had built this test and so knew the room file, but took every number from the grid. 20 things, about 55 pictures, two rounds. 87 corners were seen in two or
more photos and agree to 1.0 grid units (median of the worst photo per corner; 9 of 10 within 4.3; one unit is about 2 mm at 2 m). Against the true room, 20 corners of stiff things (desk top, bookshelf, wardrobe, laptop, poster) are 0.9 cm off in the median and 3 cm at worst, except one
desk corner half behind the lamp (5.6 cm). The bed, whose corners lie under a blanket, is 4 to 5 cm off.
The checker caught one real mistake (left and right of the bed in a photo taken from its side) and named the right corner. It did not catch a rug corner hidden behind a tripod foot (10 cm off) and the foot of a plant half behind
the chair (17 cm off along the line of sight): two photos from similar directions agree on a wrong point.

`--auto` lets the `claude` command do the reading. It is off by default because it sends the sheets, photos of a private home, to Anthropic.

## Limits

- **One room per folder.** Photos of a second room, or of the corridor through the door, confuse the walls.
- **Walls are at right angles** to each other. A slanted wall comes out as the nearest square one. Alcoves and L-shapes work.
- **Few or similar photos.** Below 8 the result is a sketch. (Tried: 4 of the 14 photos, all towards the desk, gave the three walls they show to 4 cm and the size to 0.7 %; the fourth side was closed 1.2 m too early, and the
  program said that no photo shows it.) Two groups of photos that share no view cannot be joined.
- **Mirrors and windows** put points behind walls; the wall search copes with one of each, not with a mirrored wall.
- **Furniture against a wall** hides it: the wall's place then comes from what is visible above.
- **Nothing here is automatic seeing.** The furniture step needs a reader, a person or an assistant.
- The networks' weights (MASt3R, MoGe-2) may only be used non-commercially.
