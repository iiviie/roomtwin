# roomtwin/blend: room.json -> usable .blend

Contract: [docs/design.md](../../docs/design.md), format: `roomtwin/spec.py`. Decisions and measurements:
[docs/research/blender-workflow.md](../../docs/research/blender-workflow.md). Needs Blender 5.2; renders go through `roomtwin/gpulock.py`.

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
python3 roomtwin/gpulock.py -- $B -b --factory-startup --python roomtwin/blend/make.py -- rooms/demo/room.json work/demo.blend   # build; add --quick to skip measuring
.venv/bin/python -m roomtwin.blend.finals work/demo.blend work/finals      # every shot as a finished picture, and one sheet with all of them
addon/build_extension.sh --install                                  # the "Room" sidebar tab, once
addon/open_room.sh work/demo.blend                                  # open with the tab even if it is not installed
$B -b work/demo.blend --python roomtwin/blend/export_web.py -- work/room.glb --bake
```

| file | what |
|---|---|
| `scene.py` | JSON -> scene, lamps in lumens, light set-ups, shots |
| `stage.py`, `timeline.py` | show one shot the way it was planned; the same through the arrow keys, with or without the add-on |
| `bounce.py` | light that comes back from walls and floor, measured once per light set-up for the live view |
| `window.py` | what the window looks like when the file opens |
| `subject.py`, `body.py`, `head.py`, `sdf.py` | the stand-in person: poses, skin, clothes, hair, gaze. All shapes come from formulas in these files; `head.npz` is the finished head (`$B -b --factory-startup --python roomtwin/blend/head.py` makes it again in 17 s) |
| `mesh.py` | the small modelling kit: rounded boxes, tubes, turned shapes, cushions, draped cloth; real-size UVs |
| `furniture.py`, `things.py`, `lamps.py`, `shell.py` | one builder per kind (all options: [docs/objects.md](../../docs/objects.md)); walls, doors, windows, the view outside |
| `materials.py` | procedural materials in metres |
| `units.py`, `phone.py` | photometry and phone lenses, no bpy, importable anywhere |
| `rendering.py`, `passes.py`, `buffers.py` | render presets, metering; rendered data passes; ray-cast id / depth / normal grid |
| `quickscore.py`, `overlay.py` | placeholder score, extra framing guides |
| `make.py`, `finals.py`, `export_web.py` | command-line tools. `make.py --session B --tidy --cams cams.json` |
| `compare.py` | renders from the photo cameras next to, over and blinking with the photos (run with .venv python) |
| `../../docs/objects.md` | what may stand in room.json: every kind, option and material |
| `../../addon/` | the "Room" panel as a Blender extension |
| `../../tests/blend/` | `check_*.py` run inside Blender (start them all with `pytest tests/blend`), `gallery.py` (every kind on a studio floor), `live_view.py` (live view against Cycles), `bench.py`, `profile_eevee.py` |

## What happens when a shot is shown

`rendering.goto(scene, camera)`, the shot list of the panel and the arrow keys all end in `stage.show`. In this order:

1. Everything the shot before had moved or carried out goes back. What *you* moved by hand stays where you put it.
2. Camera and frame shape (16:9, 9:16 ...).
3. The light set-up. `spec.with_preset` decides what it means: lamps on or off, brighter, moved, tilted, hidden, screens darker, lamps that exist only here. Moved lamps go back with the next shot.
4. The person: place, direction, pose, seat height. If a desk or table is within half a metre in front of somebody who sits, the hands lie on it. Head (up to about 60 degrees) and eyes turn to the phone, also when the body is turned away.
   A shot with `"look": "away"` keeps the eyes off the phone. `"subject": null` = nobody in the picture.
5. `moves` and `dress`: things are moved or taken away, with everything that stands on them.
6. The exposure of this shot, and the white balance of its light set-up.

Steps cost 8 ms in the demo and 40 ms in a room of 200 things; the first picture after it is ready in about 0.2 s.

**Arrow keys.** Frame 1 is shot 1, frame 2 is shot 2. With the add-on, `timeline.on_frame` calls `stage.show`. Without it the same states are in the file as keyframes, so the arrow keys still switch everything
except the shape of the frame: Blender cannot animate that, a 9:16 shot then shows inside 16:9. While the add-on drives, the keyframes are asleep, otherwise a lamp you dim would jump back at the next render.
Blender cannot swap a pose by keyframe either, so the collection "Without the Room add-on" holds one copy of the person per pose. The add-on switches it off.

## Exposure

Each shot is metered while building: Cycles, 64 pixels wide, 32 samples, with its own light, person and cleared-up room. That takes 0.3 to 0.6 s per shot and is within 0.12 stop of a picture with 512 samples
(one stop = twice the light). The value sits on the camera (`rt_exposure`); `make.py --write-exposure` also writes it into the `exposure` of every shot in room.json and in the parts the room is built from.
The rule is that of a phone: half the weight on the face, half on the whole frame, highlights capped (`rendering.expose`; `viewer/gl.js` has the same rule by hand, change both). Flying around freely? "Auto exposure" in the panel meters what you see.

## The live view

The live view is EEVEE. It is fast because it does not follow light from wall to wall. `make.py` therefore measures that bounced light once per light set-up on a 25 cm grid (a "light probe volume") and stores it in the file.
EEVEE catches only part of it, so each volume gets a strength that is fitted to the tiny Cycles picture. A light set-up made later in the panel has no volume; it gets an even glow of the right average, as before.

LIVE_NUMBERS

"Honest light" in the panel and `finals.py` use Cycles. For judging light on a face, trust those.

## What opens

A double click shows shot 1 through the phone, with its light and exposure: one big picture, no guides or outlines, the sidebar at the right. "Back to Previous" at the top of the window brings Blender's usual panels back.
Two things cannot be stored in a .blend. Blender opens every file in "Solid" if it was saved in "Rendered", so the file is saved in "Material Preview" with the lamps and world of the room, which draws the same picture.
And it does not remember a sidebar tab that it has never drawn: the add-on opens "Room" itself. This last step runs only in a real window and has not been watched by a person yet.

## Good to know

- Colours are developed with Filmic, Medium High Contrast: the closest of seven curves to this project's phone photos (table in the research doc). room.json can choose another one: `"look": {"view_transform": .., "look": ..}`.
- A real room with 178 objects (391 000 faces) builds in 6 s and makes a 23 MB .blend. On an M1 Pro the live view needs about 54 ms per sample at 960 x 720, 82 ms with a wardrobe mirror. The mirror's cost is there even when it is out of view; untick the collection "Mirrors in the live view" to save it. Cycles, 96 samples, 1280 x 720: 43 s.
- Lines that start with `BLEND` in the output are worth reading: unknown options, missing mesh files, one thing described twice.
- Change something? `pytest tests/blend` (30 s, no rendering) and then look: `tests/blend/gallery.py`, `python -m roomtwin.blend.compare`.
