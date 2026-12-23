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
| `state.py` | the other way round: the open file read back as room.json, view and light set-up, with everything people have moved in it. The panel scores that |
| `overlay.py` | the lines that are drawn over the picture |
| `make.py`, `finals.py`, `export_web.py` | command-line tools. `make.py --session B --tidy --cams cams.json` |
| `compare.py` | renders from the photo cameras next to, over and blinking with the photos (run with .venv python) |
| `../../docs/objects.md` | what may stand in room.json: every kind, option and material |
| `../../addon/` | the "Room" panel as a Blender extension |
| `../../tests/blend/` | `check_*.py` run inside Blender (start them all with `pytest tests/blend`), `gallery.py` (every kind on a studio floor), `live_view.py` (live view against Cycles), `bench.py`, `profile_eevee.py` |

![Final pictures of the demo room, made by finals.py](../../tests/blend/results/finals_demo.jpg)

## What happens when a shot is shown

`rendering.goto(scene, camera)`, the shot list of the panel and the arrow keys all end in `stage.show`. In this order:

1. Everything the shot before had moved or carried out goes back. What *you* moved by hand stays where you put it.
2. Camera and frame shape (16:9, 9:16 ...).
3. The light set-up. `spec.with_preset` decides what it means: lamps on or off, brighter, moved, tilted, hidden, screens darker, lamps that exist only here. Moved lamps go back with the next shot.
4. The person: place, direction, pose, seat height. If a desk or table is within half a metre in front of somebody who sits, the hands lie on it. Head (up to about 60 degrees) and eyes turn to the phone, also when the body is turned away.
   A shot with `"look": "away"` keeps the eyes off the phone. `"subject": null` = nobody in the picture.
5. `moves` and `dress`: things are moved or taken away, with everything that stands on them.
6. The exposure of this shot, and the white balance of its light set-up.

A step costs 8 to 20 ms in the demo and 40 to 60 ms in a room of 200 things; the first picture after it is ready in 0.2 to 0.35 s. A pose that was never shown before is modelled first (about 3 s, only after changes by hand).

**Arrow keys.** Frame 1 is shot 1, frame 2 is shot 2. With the add-on, `timeline.on_frame` calls `stage.show`. Without it the same states are in the file as keyframes, so the arrow keys still switch everything
except the shape of the frame: Blender cannot animate that, a 9:16 shot then shows inside 16:9. While the add-on drives, the keyframes are asleep, otherwise a lamp you dim would jump back at the next render.
Blender cannot swap a pose by keyframe either, so the collection "Without the Room add-on" holds one copy of the person per pose. The add-on switches it off.

## Exposure

Each shot is metered while building: Cycles, 64 pixels wide, 32 samples, with its own light, person and cleared-up room. That takes 0.3 to 0.6 s per shot and is within 0.12 stop of a picture with 512 samples
(one stop = twice the light). The value sits on the camera (`rt_exposure`); `make.py --write-exposure` also writes it into the `exposure` of every shot in room.json and in the parts the room is built from.
The rule is that of a phone: half the weight on the face, half on the whole frame, highlights capped (`rendering.expose`; `viewer/gl.js` has the same rule by hand, change both). Moved the camera or a lamp? "Auto brightness" in the part Light of the panel meters what you see.

## The live view

The live view is EEVEE. It is fast because it does not follow light from wall to wall. `make.py` therefore measures that bounced light once per light set-up on a 25 cm grid (a "light probe volume") and stores it in the file.
EEVEE catches only part of it, so each volume gets a strength that is fitted to the tiny Cycles picture. A light set-up made later in the panel has no volume; it gets an even glow of the right average, as before.

Measured with `tests/blend/live_view.py` on an M1 Pro, live view against Cycles, mean of four shots each. "Spread" is how far single pixels are off in stops, the last number is the difference in the finished picture (0 to 255):

| | demo, before | demo, now | room of 201 things, before | now |
|---|---|---|---|---|
| spread | 0.43 stop | 0.29 stop | 0.44 stop | 0.40 stop |
| difference | 15.9 | 10.6 | 13.2 | 11.1 |
| redraws per second at 960 x 540 | | 26 | | 15 |
| at 1280 x 720 | | 18 | | 9 (18 and 14 in two shots without a mirror, 7 in one with the mirror) |

- Not every view gains: one wide shot of the demo is slightly further off than before (14.8 against 13.6). Soft shadows are a little stronger than in Cycles and leave some grain on the walls until the picture has stood still for a moment.
- Building pays for it: 1.5 to 1.7 s per light set-up for the grid, 1.7 to 3.4 s for metering and fitting. 22 set-ups in the demo: 74 s in all; 24 set-ups in the big room: 131 s. A grid adds about 0.2 MB to the file.
- A mirror draws the room a second time. `stage.mirrors` therefore switches it off in shots that do not look into it; flying past a mirror by hand can then show it blurred.
- Tried and left out because the picture did not get closer: full-resolution screen tracing, more rays for the fast bounce, a finer grid (17 cm).

"Take a picture" in the panel and `finals.py` use Cycles. For judging light on a face, trust those.

## What opens

A double click shows the best planned shot through the phone, with its light and exposure: with the add-on as one big picture with the sidebar at the right ("Back to Previous" at the top of the window brings Blender's usual
panels back), without it inside Blender's usual layout. Three things cannot be stored in a .blend that was made without a window (`window.py`). A maximised view: the window has no size there, and the view keeps that: an empty
grey window. "Rendered": Blender opens such a file in "Solid", so it is saved in "Material Preview" with the lamps and world of the room, which draws the same picture. And a sidebar tab that was never drawn.
The add-on does the first and the last when the file opens.

## The panel (`addon/roomtwin_panel/`)

| file | what |
|---|---|
| `core.py` | finds the roomtwin code (in the extension, or the repository) and the project's Python |
| `live.py` | the clock. Ten times a second it asks "has anything moved?" (0.1 ms) and sends the view to a helper process, `roomtwin/direct/helper.py`; quick numbers while things move, the exact one 0.35 s after they rest. A second helper searches |
| `ops.py`, `ui.py` | what the buttons do; what is shown, in plain words, and what is drawn over the picture |

Blender never waits for a score, a search or a final picture: all three run in processes of their own. Without the project's `.venv` the live points still work (Blender's Python has numpy), searching does not and says so.
What people keep is stored as plain custom properties on cameras (`rt_shot`, `rt_preset`, `rt_exposure`) and in the scene (`rt_presets`), so the file makes sense without the panel.
`tests/blend/see_panel.py` opens a second Blender with a window and its own settings, clicks through the panel and saves pictures of it.

## Good to know

- Colours are developed with Filmic, Medium High Contrast: the closest of seven curves to this project's phone photos (table in the research doc). room.json can choose another one: `"look": {"view_transform": .., "look": ..}`.
- A real room with 201 things (541 000 faces) builds in 7 s. With 24 light set-ups and 11 shots the .blend has 46 MB and opens in 0.4 s; the demo with 3 of each has 12 MB. Final picture, Cycles, 64 samples, 1920 x 1080: 48 s in the demo.
- Lines that start with `BLEND` in the output are worth reading: unknown options, missing mesh files, one thing described twice.
- Change something? `pytest tests/blend` (about 65 s, only tiny pictures) and then look: `tests/blend/gallery.py`, `python -m roomtwin.blend.compare`.
