# lab/blender: room.json -> usable .blend

Decision and measurements: [docs/research/blender-workflow.md](../../docs/research/blender-workflow.md). Needs Blender 5.2; renders go through `roomtwin/gpulock.py`.

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
$B -b --factory-startup --python build_demo.py -- demo_room.json work/demo.blend --render work/out --engine EEVEE   # build + render every shot
./build_extension.sh --install                                      # the "Room" sidebar tab, once
./open_room.sh work/demo.blend                                      # open with the tab even if not installed
$B -b work/demo.blend --python export_web.py -- work/room.glb --bake
```

| file | what |
|---|---|
| `rtblend/scene.py` | JSON -> scene, lamps in lumens, light set-ups, shots |
| `rtblend/geometry.py`, `materials.py`, `subject.py` | parametric objects, procedural materials in metres, the mannequin with keypoints |
| `rtblend/units.py`, `phone.py` | photometry and phone lenses, no bpy, importable anywhere |
| `rtblend/render.py`, `passes.py`, `buffers.py` | render presets, metering; rendered data passes; ray-cast id/depth/normal grid |
| `rtblend/quickscore.py`, `overlay.py` | placeholder score, extra framing guides |
| `roomtwin_panel/` | the Blender extension |
| `test_light_units.py`, `test_view_transform.py`, `test_panel.py`, `test_overlay.py`, `test_security.sh`, `test_glb.py`, `bench.py`, `profile_eevee.py` | what the document's numbers come from; raw output in `results/` |

`images/` shows an invented room only.
