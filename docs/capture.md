# From a folder of photos to a measured room (`roomtwin new`, `roomtwin objects`)

You give a folder of phone photos. You get, in `rooms/<name>/`, where every photo was taken, how big the room is, its walls, floor
and ceiling, a depth map in metres for every photo, and an empty `room.json`. Then somebody with eyes names the furniture and points at its corners, and
the program checks those points. Turning them into furniture is the next part (`roomtwin/fit/`).

```bash
.venv/bin/python -m roomtwin.cli doctor                                  # is everything installed?
.venv/bin/python -m roomtwin.cli new ~/Desktop/photos --out rooms/x      # add --known "ceiling=2.60" if you know one length
.venv/bin/python -m roomtwin.cli objects rooms/x --tasks                 # writes task sheets, says what to do, checks the answers
```

In Claude Code, "turn the photos in ~/Desktop/photos into my room" does all of it (`.claude/skills/roomtwin/SKILL.md`).

## Taking the photos

12 or more, standing, from every corner and from the middle, each piece of furniture in two photos from clearly different places, with its feet on the floor
visible. Include each wall's corners, the ceiling once or twice, and the door from inside. Do not zoom or crop, and do not move things in between. HEIC and JPEG
work. The lens comes from the EXIF data; without it 26 mm is assumed and the program says so. Photos taken more than 20 minutes apart become separate sessions, because things may have moved
(`--session-gap`).

## Files of a room

| file | what | in git? |
|---|---|---|
| `cams.json` | per photo: `K`, size, `R`, `t` (metres, floor y = 0), `session` | may |
| `shell.json` | walls, ceiling, openings, with the evidence and `assumed` sides | may |
| `room.json` | the result, `roomtwin.scene/1` (`docs/design.md`) | may |
| `capture.json` | scale hints, expected error, floor check, timings | may |
| `answers.json` | what was read off the photos (format: `roomtwin/capture/tasks.py`) | may |
| `private/` | upright copies of the photos, task sheets, overlays, `checks/plan.png` | never |
| `work/` | network output, depth maps, logs, `room.blend` | never |

`roomtwin.views.scene_paths("x")` and `roomtwin.capture.rooms.Room("x")` know these places. `room1` is older and keeps its own
(`data/room1`, `outputs/room1/best`, `work/`); both functions translate, so code written for one works on the other.

## The six steps

Each step is skipped when its files exist, so after an interruption the same command goes on. `--redo cameras` (or `photos`, `mono`, `frame`, `depth`, `shell`)
repeats from there. The networks run behind the queue (`roomtwin/gpulock.py`) in pieces of at most 8 minutes.

1. **Photos.** Upright copies, focal length from EXIF, sessions, a warning about blurred ones. Photos whose shape MASt3R's loader cannot take exactly (16:9) lose a few pixel rows.
2. **Cameras.** MASt3R with the known focal lengths, every photo against every other (`methods/mast3r/run.py`).
3. **Depth of single photos.** MoGe-2, with the lens from EXIF and with its own guess (`methods/monodepth/run.py`).
4. **Floor, up, walls, scale** (`capture/frame.py`, `capture/scale.py`). "Up" starts from how people hold phones: the direction that is most square to all the photos' horizontal axes. The
   floor is the lowest large level plane below the cameras. The wall direction is the peak of the surface normals. Scale: next section.
5. **Metric depth** (`roomtwin/metric_depth.py`, method in `docs/rebuild.md`).
6. **Walls** (`roomtwin/shell.py --room`, method in `docs/shell.md`), from the metric depth instead of the raw points. A ceiling or a whole side that no photo shows is assumed (2.6 m; where the seen things end)
   and listed in `shell.json: assumed` and on the screen. Closed doors look like wall here; they come with the furniture answers.

## Scale without a ruler

Photos never contain the size of a room. `roomtwin new` collects opinions, each with an uncertainty, and takes their weighted mean:

SCALE_TABLE

A length you measured replaces the guesses and is only compared with them: `--known "ceiling=2.60"`, `"room length=4.2"`, `"wall 2=3.4"` at any time, `"desk width=1.22"` once the desk's corners
are known (`roomtwin scale rooms/x --known ...`), or two ends clicked in photos in a small file (`--known-file`, format in `capture/known.py`). Correcting is cheap: everything is multiplied, only the walls are
searched again.

## Measured on a room whose truth is known

DEMO_TABLE

## The furniture answers

`roomtwin objects` alternates between the program and a reader. Round 1: a gridded copy of every photo; the reader lists the objects with a box in each photo. Round 2: zoomed crops, up to four
photos of one object on a sheet; the reader names corners by the numbers on the grid. Then the program triangulates every corner and refuses what cannot be true: rays that do not meet, left and right swapped, a mirrored table top, a floor corner in the
air. It says which photo is to blame and writes close-ups (`3_recheck`). `private/overlays/all_answers.jpg` shows all outlines for a final look.

The format, the kinds, every corner's exact meaning and the left/right rule are in `roomtwin/capture/tasks.py`, in one place, and the task sheets are generated from it.

READER_TABLE

`--auto` lets the `claude` command do the reading. It is off by default because it sends the sheets, photos of a private home, to Anthropic.

## Limits

LIMITS
