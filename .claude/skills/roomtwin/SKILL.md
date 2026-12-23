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
- **Ask for one measured length**, in one message, and start without waiting for the answer: "Please measure one thing with a tape while I compute: best the
  ceiling height, or the longest wall, or the desk width. Photos do not contain the size of a room. Without a measurement everything can be up to
  10 % too large or too small (a 1.20 m desk may come out as 1.07 or 1.33 m); with one it is about 2 %." It costs the user a minute and is worth more than anything you can do.
- Fewer than 8 photos: say that 12 or more would be better, from every corner, standing, each piece of furniture in two photos from clearly different spots with its feet visible.

## 2. Cameras, scale, walls (about 15 minutes for 14 photos, longer when other heavy jobs run)

    rt new <photo folder> --out rooms/<name> [--known "ceiling=2.60"]

Run it in the background. It can be interrupted; the same command goes on where it stopped. The same command with a photo more or less in the folder starts again
with all photos, and with `--known` it corrects the size (that takes seconds). Then **look** (Read) at:

- `rooms/<name>/private/checks/plan.png`: the outline must follow the coloured points, and have the right number of corners.
- `rooms/<name>/private/checks/walls_all.jpg`, and two or three single `walls_*.jpg`: green lines must run along the real edges between wall, floor and
  ceiling. A few pixels off is normal. A line through the middle of a wall is not.

**If it warns that photos "probably got a wrong place"**, stop there: everything those photos show would be wrong. Ask the user for one or two photos that show the same things together with a part of the room that other photos show, put them
into the folder and repeat the command. If no new photo is possible, take the named ones out of the folder and say what is then missing (often the door).

If one wall is wrong, move it: `rt wall rooms/<name> 2 --move 0.12` (metres, outwards; negative = into the room), then look at the pictures again. It stays where you
put it when the size is corrected later. If the cameras are wrong (lines fit in no photo), look at the photos the program called blurred and for photos of another room, move
them out of the folder and repeat the command.

**Before the furniture: is there a measured length?** `rt status rooms/<name>` says "measured" or "guessed". If guessed, ask the user once more, and say why. When it comes:

    rt scale rooms/<name> --known "ceiling=2.60"      # also "room length=4.2", "room width=3.1", "wall 2=3.4"; several lengths are averaged

If the program refuses a length because everything else contradicts it, it is usually another pair of walls or a slip in the number: show the user `plan.png` and ask. Use `--sure`
only when the user confirms. If two lengths contradict each other, tell the user which; `--forget "desk width"` takes one back.

## 3. The furniture: you are the reader

    rt objects rooms/<name> --tasks

Expect about 60 pictures to look at for 14 photos and 20 things. It writes a task folder and stops. Open its `README.md`, do the task, write `rooms/<name>/answers.json`, run the same command again. Repeat until it stops asking.

**Round 1, inventory.** Read every sheet. Then list the things and give a box in each photo that shows them.
- Go through the room in your mind: what stands along each wall, on the floor, on the desk, hangs on the walls and the ceiling. Doors (also closed ones),
  windows (also bare or curtained ones) and every lamp matter for filming. The program does not find closed doors and most windows itself, so what you leave out is missing.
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
- A corner you cannot see is left out, never `null`. If no corner of a thing is readable in any photo, write `"points": {}`: it is then listed as not placed, tell the user.
- Save after every few objects. The program only asks for objects that have no points yet.

**Recheck.** When points do not fit, it says which, often also what they look like ("where it looks like mattress_front_right"), and writes close-ups to `3_recheck`. Look first, then correct. Usual causes: left and right swapped, the corner of the
wrong thing, the numbers of the wrong photo. Never shift a number just to silence the message. "In every photo" means the rule for left/right or front was
misunderstood for this thing: rename all its corners. If a thing really stands with its front to the wall or really has that size, add `"sure": true` to it.

**Then look** at `rooms/<name>/private/overlays/all_answers.jpg`: every outline sits on its object. This catches what numbers cannot.

A length of a piece of furniture works from here on: `rt scale rooms/<name> --known "desk width=1.22"`.

## 4. Room, shots, light

    rt objects rooms/<name>      # fits the furniture into room.json; check private/overlays/all_objects.jpg
    rt shots rooms/<name> --aspect 16:9 9:16      # wishes: --shot MCU --wish background=shelf seat=desk; --shot BROLL films a thing, nobody in it
    rt light rooms/<name> --shot 1       # --when night for the evening
    rt blend rooms/<name>        # work/room.blend and work/room.glb, with the shots and light settings in it

A step that is not in this version yet says so in one sentence. Tell the user; do not build a replacement.

## 5. When to ask the user, and when not

Ask when only they can know: a measured length, whether a lamp in the photos works and may be moved, whether clothes and clutter may be cleared away, which of two
photo sessions shows the room as it is now. Do not ask about corners, kinds or anything a picture answers.

## 6. What to tell the user at the end

Short and in plain words: the size of the room and how sure it is (`rt status rooms/<name>` prints the range; say it plainly when nothing was measured), what is in it, what you could not place or guessed,
and the best shots with their reasons. Show pictures. If something looks wrong in an overlay, say so before showing the result.
