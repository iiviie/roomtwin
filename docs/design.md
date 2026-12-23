# roomtwin design: photos → clean room → good shots

**Goal, in the owner's words:** "I just take images and it turns everything into a 3D model which I can simulate in Blender to go through
angles and composition", and it should know what a good frame is, find good angles fast, and say what lighting would work.

The scan (points, fused mesh, splats) is no longer the product. It is the measuring tape. The product is a room of **clean,
separate, correctly sized objects** with real materials and real lights, plus an engine that finds and explains shots in it.

Research behind each choice: [`research/`](research/). This page is the contract between the parts.

```
photos ─► measure ─► room.json ─┬─► blend ───► room.blend (open it, "Room" tab), room.glb (web)
        cameras, shell, depth   ├─► compose ─► shots[] + reasons  ┐ written back
        objects, colours        └─► light ───► light_presets{} + advice ┘ into room.json
```

## 1. One file: `room.json` (`roomtwin.scene/1`)

`roomtwin/spec.py` is the definition: load, validate, sessions, tidy, walls, boxes. Every part reads and writes this file and nothing else
crosses between parts. Add a kind or a field there first, with a test.

| field | content |
|---|---|
| `room` | `polygon_xz`, `height`, `openings[] {wall, kind, s0, s1, y0, y1, ...}`, `wall_mat`, `wall_mats{"i"}`, `floor_mat`, `ceiling_mat`, `floor_dir_deg`, `skirting` |
| `objects[]` | `id, kind, pos, yaw_deg, size [w,h,d], mat, on` + options of the kind. Optional: `sessions {"A": {pos, yaw_deg}}`, `movable`, `tidy: "remove"` (clothes, clutter), `tags`, `boxes`, `mesh` (path relative to room.json: a measured shape; `kind` still says what the thing is, or `mesh` when it is nothing we have a word for), `source`, `sigma`, `evidence` |
| `tags` | what the frame score must know: `text` (large enough to read in a picture: a poster, a label; not handwriting on small notes), `screen_on`, `face`, `laundry`, `unmade_bed`, `open_wardrobe`, `plant`, `books`, `mirror`, `frame` (door, window, alcove, picture), `seat` (a chair whose shape is a mesh: somebody can sit there, `seat_h` high) |
| `lights[]` | `id, kind, pos, yaw_deg, lumens, cct, on, movable, owned` + options: `size`, `tilt_deg`, `height_range` (stand), `sigma_lumens` when known |
| `light_presets{}` | `name: {lights: {id: {on, lumens, cct, pos?, yaw_deg?, tilt_deg?, size?, hide?, covered?} or {nits} for a screen}, add?: [lamps that exist only in this preset], wb, exposure?, score, why[]}`. `spec.with_preset(J, name)` gives the room as the preset leaves it: show and score presets through it |
| `subject` | `pos, yaw_deg, pose (standing, seated, talking), height, seat_h, hidden`; from `find_shots` also `seat` (id of what the person sits on) |
| `shots[]` | `name, pos, look_at, lens, aspect, preset, subject, shot (CU, MCU, MS, WS, BROLL), score, why[] , fix[], terms{}`; from `find_shots` also `steady` (average score when phone and person end up a little off), `how[]` (steps to set it up), a last `why` line that starts with "but" (what you give up; only when `fix` is empty), `phone {height_cm, distance_m, tilt_deg, support}`, `moves {chair id: {pos, yaw_deg} or {absent: true}}` (what to move first; a renderer must do the same), `look: "away"` (looking past the phone was wished), `hero` (BROLL: the id of the thing shown, or `on:<id>` for the things on it; `subject` is then null). From `direct.plan`: `exposure`, `scores {frame, light}`, `dress []`, `idea {name, why, guides[]}`, `steps[]`, `but`, `group (talk, desk, wide, detail)`, `when`, `by: "direct"`; [direct.md](direct.md) says what they mean |
| `phone` | `lenses {"1x": mm_eq}`, `video_crop`, `tripod_m` (free floor a tripod needs around it, default .35) |

Conventions: metres, y up, yaw 0 faces +z, `pos` = centre of the footprint at the underside (exceptions: `spec.MOUNTED`), all `points` in room
coordinates, colours `#rrggbb` in sRGB. Blender is `(x, -z, y)` and only `roomtwin/blend` knows that.

## 2. Parts and who owns which files

| part | files | runs in |
|---|---|---|
| spec | `roomtwin/spec.py`, `tests/test_spec.py` | both |
| blend: builders, materials, lights, renders, export | `roomtwin/blend/`, `tests/blend/` | Blender 5.2 |
| measure: keypoints, fit, layout, colours | `roomtwin/fit/`, `rooms/room1/` | `.venv` |
| soft meshes: masks, image-to-3D, clean, place | `roomtwin/softmesh/`, `methods/midi/` | `envs/` |
| compose: framing, score, search, reasons | `roomtwin/compose/` | `.venv`; the scorer also in Blender (numpy only) |
| light: features, score, advice | `roomtwin/light/` | `.venv` and Blender (numpy only) |
| panel | `addon/roomtwin_panel/` | Blender |
| pipeline and command | `roomtwin/cli.py`, `roomtwin/capture/`, `.claude/skills/roomtwin/` | `.venv` |
| web viewer | `viewer/` | browser |

A part never edits another part's files. It asks for a change by writing it in its report.

## 3. Interfaces

```python
# compose
find_shots(J, k=6, shots=("MCU","MS","WS"), aspect="16:9", subject=None, wish=None, budget_s=10, preset=None) -> [shot dict]   # ready for J["shots"]
    # wish = {background, side, seat, window, lens, look, preset}, all optional: docs/compose.md
backdrops(J, aspect="16:9", preset=None) -> [{"name", "walls", "score", "why", "against", "shot"}]    # best wall or corner first
score_view(J, view) -> {"total": 0..100, "terms": {name: 0..1}, "why": [str], "fix": [str], "rejected": str|None}
    # view = {pos, look_at | yaw/pitch, lens, aspect, subject, preset}. The same function ranks, explains and drives the panel.
# light
advise(J, view, when=None) -> {"about", "verdict", "now": {...}, "ladder": [{"step", "score", "lux", "why": [str], "what_to_do": [str], "sure", "preset": {...}}]}
apply(J, advice) -> room.json with one preset per step ("<shot>, night: <step>"); nothing that was there changes
score_light(J, view, preset) -> {"total", "terms", "why", "fix"}
# direct: frame, light and clearing up decided together
plan(J, group=None, when="night", aspect="16:9", k=6, wish=None) -> {"shots": [...], "light_presets": {...}, "note"};  write(J, plan) -> J
improve(J, view, when) -> {"now": {"score", "scores", "good", "bad"}, "changes": [{"kind", "say", "gain", "score"}], "shots": [improved], "light_presets", "note"}
rate(J, view) -> {"score", "scores": {"frame", "light"}, "good": [str], "bad": [str], "fix", "rejected", "lux", "shot"}      THE number of a view: panel, browser page and plan all use it; under 0.1 s, needs no numba
advise(J, view, when) -> as light.advise, plus "points" per step: the whole picture, frame and light, with that set-up. Set-ups that would spoil the picture are left out
keep(path, shots, presets) -> J     frames somebody kept in Blender ("by": "me") go into room.json and parts/zz_mine.json
# blend (inside Blender)
blend.build(J) -> {id: object};  blend.render(...);  blend.export_glb(path)
blend.state.room(scene), .view(scene), .light(scene)      the open file read back as room.json, camera and light set-up, with everything people have moved in it
```

`score_view` works on small buffers (object id, depth, luminance) drawn from `spec.boxes`; Blender-side checks may feed it real id and depth
passes. Search and explanation must use the same terms, so that a shot is never recommended for one reason and praised for another.

## 4. Commands

```
roomtwin new photos/ --out rooms/x        cameras, scale, shell, depth         (--known "ceiling=2.60": a length from a tape measure)
roomtwin scale rooms/x --known "desk width=1.20"     corrects the size of everything, at any time
roomtwin wall rooms/x 2 --move 0.12       corrects one wall by hand
roomtwin objects rooms/x                  keypoint tasks → answers → fit → room.json      (a Claude session answers the tasks, or a click page)
roomtwin shots rooms/x                    plans complete shots with their light (evening and day, sideways and upright), writes them into room.json, prints them
roomtwin blend rooms/x                    room.blend + room.glb; frames kept in the old file come along
roomtwin pictures rooms/x                 every shot as a finished picture, and a sheet
roomtwin view rooms/x                     the room in the browser (--phone: also in the same Wi-Fi)
roomtwin light rooms/x --shot 1           explains the light of one shot; changes nothing
roomtwin build photos/ --out rooms/x      new, objects, shots, blend
roomtwin status rooms/x; roomtwin doctor  what is there and what is missing
```

Private things (photos, crops, textures, meshes made from photos, renders of the real room, .blend, .glb) stay in git-ignored folders. In git:
code, geometry numbers, generic object names, and pictures of invented rooms only.

## 5. Done means

1. A stranger opening `room.blend` recognises the room next to the photo, and nothing looks melted, floating or cut through.
2. Placed furniture agrees with the photos: outline within 6 px at 1536 px, sizes within 2 cm where they can be checked.
3. The found shots beat random ones and hand-planted bad ones, look different from each other, and each says why in plain words.
4. The light advice starts from the lamps the owner has and shows the gain of each step.
5. Each of these runs from one command, on a second room too.
6. Judged by eye on rendered pictures, by someone who did not build it.
