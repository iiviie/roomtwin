---
name: roomtwin
description: Turn a folder of phone photos of a room into a measured, clean 3D room (Blender file), then find good camera angles and light in it. Use when the user says "turn these photos into my room", "make a 3D model of my room", "find me good angles / shots", "what light should I use", "do the roomtwin task in <folder>", or works with rooms/<name>/ in this repository.
---

# roomtwin: photos to room to shots

You run the commands and you are the eyes: at one point the program needs somebody who can look at pictures and point at corners. That is
you, with the Read tool. Everything else is measured, never estimated by you.

Run commands from the repository folder. `rt` below stands for `.venv/bin/python -m roomtwin.cli`.

**Privacy.** The photos show a private home. Everything in `rooms/<name>/private` and `rooms/<name>/work` stays on this machine: never commit,
upload or publish it, and never quote readable text or names from the photos in files that go into git (`answers.json`, `room.json`).
Do not use `--auto` unless the user asks for it.

## 1. Before you start

- `rt doctor`. Fix what is MISSING, or tell the user what to install.
- Ask at most this, in one message, and go on without an answer: "Do you know one length in the room, for example the ceiling height or the desk
  width? Without it all sizes can be about 5 % off; proportions are fine either way."
- Fewer than 8 photos: say that 12 or more would be better, from every corner, standing, each piece of furniture in two photos from clearly different spots with its feet visible.

## 2. Cameras, scale, walls (about 15 minutes for 14 photos, longer when other heavy jobs run)

    rt new <photo folder> --out rooms/<name> [--known "ceiling=2.60"]

Run it in the background. It can be interrupted; the same command goes on where it stopped. Then **look** (Read) at:

- `rooms/<name>/private/checks/plan.png`: the outline must follow the coloured points, and have the right number of corners.
- `rooms/<name>/private/checks/walls_all.jpg`, and two or three single `walls_*.jpg`: green lines must run along the real edges between wall, floor and
  ceiling. A few pixels off is normal. A line through the middle of a wall is not.

If a wall is wrong, say which one and what you see, and go on: walls can be corrected in `room.json` (`room.polygon_xz`) by hand. If the cameras are wrong
(lines fit in no photo), look for blurred photos or photos of another room, remove them and run again with `--redo photos`.

## 3. The furniture: you are the reader

    rt objects rooms/<name> --tasks

Expect about 60 pictures to look at for 14 photos and 20 things. It writes a task folder and stops. Open its `README.md`, do the task, write `rooms/<name>/answers.json`, run the same command again. Repeat until it stops asking.

**Round 1, inventory.** Read every sheet. Then list the things and give a box in each photo that shows them.
- Go through the room in your mind: what stands along each wall, on the floor, on the desk, hangs on the walls and the ceiling. Doors (also closed ones),
  windows and every lamp matter for filming.
- Compare photos before you write: one real thing is one entry. Two similar chairs are two entries.
- Kind unclear: `rounded_box` for stiff things, `blob` for soft ones. A plain box of the right size beats a wrong object.

**Round 2, corners.** One object at a time, all its sheets directly after each other.
- First decide which side is the front (the README says what counts for each kind) and where left is. Say it to yourself in one sentence per photo:
  "I look at the desk from its left end, so the front edge is on the right in this picture."
- Read numbers off the grid between the lines, to one unit. The numbers mean the same on every sheet, zoomed or not. Never use picture pixels.
- An edge that disappears behind another thing (a headboard behind a curtain, a desk behind a chair) does not end there. Leave that corner out.
- A photo that shows the thing from its back or side is where left and right get mixed up. Look for what is next to the corner (the wall, the window) in all photos of the sheet.
- Give a point in at least two photos taken from different places. Leave out what you would have to guess; `"hidden"` is for covered corners whose place
  follows from visible straight edges.
- Save after every few objects. The program only asks for objects that have no points yet.

**Recheck.** When points do not fit, it says which, often also what they look like ("where it looks like mattress_front_right"), and writes close-ups to `3_recheck`. Look first, then correct. Usual causes: left and right swapped, the corner of the
wrong thing, the numbers of the wrong photo. Never shift a number just to silence the message.

**Then look** at `rooms/<name>/private/overlays/all_answers.jpg`: every outline sits on its object. This catches what numbers cannot.

If the user has given a length of a piece of furniture: `rt scale rooms/<name> --known "desk width=1.22"`.

## 4. Room, shots, light

    rt objects rooms/<name>      # fits the furniture into room.json; check private/overlays/all_objects.jpg
    rt shots rooms/<name> --aspect 16:9 9:16
    rt light rooms/<name> --shot 1       # --when night for the evening
    rt blend rooms/<name>        # work/room.blend and work/room.glb, with the shots and light settings in it

A step that is not in this version yet says so in one sentence. Tell the user; do not build a replacement.

## 5. When to ask the user, and when not

Ask when only they can know: a measured length, whether a lamp in the photos works and may be moved, whether clothes and clutter may be cleared away, which of two
photo sessions shows the room as it is now. Do not ask about corners, kinds or anything a picture answers.

## 6. What to tell the user at the end

Short and in plain words: the size of the room and how sure it is (`rt status rooms/<name>` prints the expected error), what is in it, what you could not place or guessed,
and the best shots with their reasons. Show pictures. If something looks wrong in an overlay, say so before showing the result.
