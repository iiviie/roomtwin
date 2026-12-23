# roomtwin/blend: room.json -> usable .blend

Contract: [docs/design.md](../../docs/design.md), format: `roomtwin/spec.py`. Decisions and measurements:
[docs/research/blender-workflow.md](../../docs/research/blender-workflow.md). Needs Blender 5.2; renders go through `roomtwin/gpulock.py`.

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
$B -b --factory-startup --python roomtwin/blend/make.py -- rooms/demo/room.json work/demo.blend --render work/out     # build + render every shot
addon/build_extension.sh --install                                  # the "Room" sidebar tab, once
addon/open_room.sh work/demo.blend                                  # open with the tab even if it is not installed
$B -b work/demo.blend --python roomtwin/blend/export_web.py -- work/room.glb --bake
```

| file | what |
|---|---|
| `scene.py` | JSON -> scene, lamps in lumens, light set-ups, shots |
| `mesh.py` | the small modelling kit: rounded boxes, tubes, turned shapes, cushions, draped cloth; real-size UVs |
| `furniture.py`, `things.py`, `lamps.py`, `shell.py` | one builder per kind (all options: [docs/objects.md](../../docs/objects.md)); walls, doors, windows, the view outside |
| `materials.py`, `subject.py` | procedural materials in metres; the mannequin (standing, seated, talking, any seat height) with keypoints |
| `units.py`, `phone.py` | photometry and phone lenses, no bpy, importable anywhere |
| `rendering.py`, `passes.py`, `buffers.py` | render presets, metering; rendered data passes; ray-cast id / depth / normal grid |
| `quickscore.py`, `overlay.py` | placeholder score, extra framing guides |
| `make.py`, `export_web.py` | command-line tools, run by Blender. `make.py --session B --tidy --cams cams.json` |
| `compare.py` | renders from the photo cameras next to, over and blinking with the photos (run with .venv python) |
| `../../docs/objects.md` | what may stand in room.json: every kind, option and material |
| `../../addon/` | the "Room" panel as a Blender extension |
| `../../tests/blend/` | `check_*.py` run inside Blender (start them all with `pytest tests/blend`), `gallery.py` (every kind on a studio floor), `bench.py`, `profile_eevee.py` |

## Good to know

- Colours are developed with Filmic, Medium High Contrast: the closest of seven curves to this project's phone photos (table in the research doc). room.json can choose another one: `"look": {"view_transform": .., "look": ..}`.
- A real room with 178 objects (391 000 faces) builds in 6 s and makes a 23 MB .blend. On an M1 Pro the live view needs about 54 ms per sample at 960 x 720, 82 ms with a wardrobe mirror. The mirror's cost is there even when it is out of view; untick the collection "Mirrors in the live view" to save it. Cycles, 96 samples, 1280 x 720: 43 s.
- Lines that start with `BLEND` in the output are worth reading: unknown options, missing mesh files, one thing described twice.
- Change something? `pytest tests/blend` (30 s, no rendering) and then look: `tests/blend/gallery.py`, `python -m roomtwin.blend.compare`.
