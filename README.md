# roomtwin

Turn a folder of phone photos of a room into a clean 3D room in Blender, with every piece of furniture as its own object in its real size. Then let it tell you **where to put the phone, where
to sit or stand, which lamps to switch on and what to clear away first**, for filming yourself alone with a phone on a tripod.

![Six shots it planned for an invented room, then what most people would do, then upright shots](docs/img/direct-demo.jpg)

*An invented room in the evening, one person, a desk lamp and a ring light. The first six pictures are what the planner proposes. The one after them is what most people do: phone on the desk, lamps
as they are. Below: the same for an upright phone.*

You do not need an eye for framing. Each proposal comes with points, with reasons in plain words, and with a list of steps such as "Put the ring light 1.4 m from your face, 20 degrees to your right".

## From photos to shots

```bash
git clone <this repository> && cd roomtwin
uv venv --python 3.12 .venv && uv pip install --python .venv -e . pytest && source .venv/bin/activate
roomtwin doctor                                              # says what is missing and how to get it (Blender 5.x, the photo networks)
```

```bash
roomtwin new ~/Desktop/photos --out rooms/x --known "ceiling=2.60"     # 1. where each photo was taken, walls, size: about 15 minutes for 14 photos
roomtwin objects rooms/x                                               # 2. the furniture: somebody with eyes names things and corners, the program measures
roomtwin shots rooms/x                                                 # 3. the best shots for evening and day, phone sideways and upright
roomtwin blend rooms/x                                                 # 4. everything in one file, rooms/x/work/room.blend
roomtwin pictures rooms/x                                              # 5. every shot as a finished picture, and a sheet with all of them
```

- **Photos:** 12 or more, standing, from every corner. **Measure one length with a tape** (best the ceiling): photos do not contain the size of a room.
- **Step 2 needs eyes.** The easy way is Claude Code: say "turn the photos in ~/Desktop/photos into my room" and it does all five steps, reading included ([the instructions it follows](.claude/skills/roomtwin/SKILL.md)).
- `roomtwin status rooms/x` says what is done and what comes next, `roomtwin light rooms/x --shot 1` explains the light of one shot, `roomtwin view rooms/x` shows the room in the browser, also on the phone.
- Want to try it without photos? `roomtwin blend rooms/demo` builds the invented room of the pictures above.

## In Blender

```bash
addon/open_room.sh rooms/x/work/room.blend            # opens the room with its panel
addon/build_extension.sh --install                    # or install the panel once: then a double click on any room.blend is enough
```

The window shows the picture the phone takes. Everything else is in the sidebar on the right, tab **Room** (if the sidebar is hidden: mouse over the picture, key **N**).

![The Blender window with the panel "Room": the list of shots, the points and the reasons beside the picture the phone takes](docs/img/panel-demo.jpg)

| part of the panel | what it is for |
|---|---|
| **Shots** | the list with points, best picture first (one with an idea comes before a correct but empty one, even with a few points less); Previous and Next, or the arrow keys. "Find new shots" searches again while you go on working |
| **This frame** | what you see right now, with points that follow while you move the camera: why it works, what to fix. "Improve this frame" looks for the few small changes that help most, "Keep this frame" puts it into the list |
| **Set it up** | what to do in the real room, step by step |
| **Camera** | lens 0.5x, 1x, 2x or selfie, shape, height. "Walk around with the phone" is like a computer game: mouse and W A S D |
| **You** | sit, stand or talk, and where: "Put me where I click" shows the room from above |
| **Light** | the lamps as planned, as they are today, with one purchase; or each lamp by hand |
| **Show**, **Picture** | lines of three, the idea of the shot, what the app's buttons cover, your own photo on top of the model; finished pictures |

What you keep is saved with the file (Cmd or Ctrl + S), and `roomtwin blend` takes it along when it builds the file again. The file you worked in stays beside the new one as `room_before.blend`.

## How good is it?

| | |
|---|---|
| Size of the room | with one measured length about 2 %, without up to 10 % wrong (five test rooms) |
| Places and sizes of furniture | about 1 cm in the middle for things with clear corners, 4 to 10 cm for what is half hidden or under a blanket |
| Looks | every object is a clean stand-in of the right size and colour, not a copy: no real book titles, own folds in the cloth |
| Shots | planned ones get 76 to 99 points in the two rooms tried. The obvious set-up, phone on the desk and lamps as they are, gets 60 and 69 |
| Light | lamp brightness is typical for the kind of lamp, not measured. The order of the advice is more reliable than the numbers |

Is there a formula for a good picture, such as the golden ratio? No: in studies people did not prefer it. What a computer finds well are mistakes (a pole growing out of a head, a face darker than
the wall) and simple ideas that carry a picture (lamps glowing behind you, a frame in the frame). The points mean that and no more: 95 against 92 is not a difference, 95 against 60 is.

## What it cannot do

- Recognise furniture without help. The program finds the camera positions, walls, sizes and colours, but somebody has to look at the photos, name each thing and mark its corners. Claude can do that for
  you, or you do it yourself (step 2 above).
- Work from a handful of photos. With fewer than 8 too much is hidden or seen only once, and you get a rough layout. Take 12 or more.
- Judge taste, faces or clothes. The person in the pictures is a mannequin of your height. Nobody but its makers has judged the pictures so far.
- Know your lamps. One photo of a white sheet of paper per lamp would tell it ([docs/light.md](docs/light.md)).
- Follow you: it plans fixed shots, no moving camera.

## Private things stay private

Photos, everything made from them, `.blend` files and pictures of a real room stay in folders that git ignores (`rooms/x/private`, `rooms/x/work`, `work/`). A `.blend` contains small copies of your photos: whoever gets the
file gets them.

The program itself works on your computer and sends your photos nowhere. **When Claude reads the photos, they go to Anthropic**, like any picture you show Claude: both when you ask Claude Code to build the room and
with `roomtwin objects --auto`. If you do not want that, do step 2 yourself: `roomtwin objects rooms/x --tasks` writes the pictures and a guide for it.

## Reading on

[Photos to room](docs/capture.md) · [good frames](docs/compose.md) · [light](docs/light.md) · [planning both together](docs/direct.md) · [the Blender file](roomtwin/blend/README.md) · [every kind of object](docs/objects.md) ·
[the page for the browser](docs/viewer.md) · [the first real room](docs/room1.md) · [how the parts fit together](docs/design.md) · [earlier experiments with point clouds and splats](docs/history.md)

Tests: `pytest tests` (some of them start Blender; about ten minutes in all).
