# direct: from a room to complete shots

`roomtwin/direct/` answers the question a person alone with a phone really has: **where do I put the phone, where do I go, which lamps are on, and what do I clear away first?**
[`compose`](compose.md) knows what a good frame is, [`light`](light.md) knows what good light on a face is. Asked one after the other they contradict each other: the best frame may have the only lamp
behind you, and one list says "put the ring light away" while the other says "turn it on". Here both decide together, and the answer is one list of steps.

![Planned shots of the invented demo room, rendered in Blender](img/direct-demo.jpg)

*The invented demo room in the evening. First six: the plan for a phone held sideways. Then, for comparison, what most people do: phone on the desk, lamps as they are (69 points). Last row: the plan for an upright phone.*

```bash
python -m roomtwin.direct rooms/demo/room.json                              # evening and day, sideways and upright: prints the shots with their steps
python -m roomtwin.direct rooms/demo/room.json --when night --aspect 16:9 --write     # puts them into room.json
python -m roomtwin.direct rooms/demo/room.json --improve "1 Desk talk"      # what would help a camera that stands already
```

```python
from roomtwin import direct
p = direct.plan(J, group=None, when="night", aspect="16:9", k=6, wish=None)    # {"shots": [...], "light_presets": {...}, "note", "when", "aspect", "group"}
direct.write(J, p)                       # into J. Older generated shots for the same time of day, picture shape and group make room; what people made by hand is never touched
direct.save("rooms/demo/room.json", p)   # the same for the file; a room built from parts/ also gets parts/zz_direct.json, so that building it again keeps the shots
r = direct.improve(J, view, "night")     # {"now": {"score", "scores", "good", "bad"}, "changes": [...], "shots": [the improved shot], "light_presets", "note"}: also goes into write()
r = direct.rate(J, view)                 # {"score", "scores", "good", "bad", "fix", ...} in under a tenth of a second: the live number of the panel and the browser page, the same as in the plan
r = direct.advise(J, view, "night")      # light.advise (docs/light.md), but every set-up is judged as a whole picture ("points"): a better light that puts the phone behind the lamp is no advice
```

The Blender panel does not wait for any of this: it talks to `python -m roomtwin.direct.helper`, a process that takes one question per line and answers per line. `rate` also runs in Blender's own Python;
`plan` and `improve` need the project's (`.venv`), because they need numba. `improve(..., leave=("light", "clear"))` changes only phone and person: the browser page uses that, since its light is baked.

`group`: `"talk"` (you talk to the camera), `"desk"` (you work or explain something at the desk), `"wide"` (you in the room), `"detail"` (a thing, nobody in it), `None` = a mix of all (3, 1, 1, 1 of six).
`wish` is the one of `compose.find_shots` (seat, lens, side, background ...). The first run on a computer compiles for about half a minute and says so; after that a plan takes 20 to 35 seconds, `improve` 3 to 8.

## What a planned shot holds

A normal shot of `room.json` ([design.md](design.md)) and:

| field | meaning |
|---|---|
| `preset`, `exposure` | the light preset of this shot, and the brightness of the picture when a phone exposes for the face (`exposure` is an estimate until Blender has metered it) |
| `score`, `scores` | what it is worth in the end, and its two halves: `{"frame": 0..100, "light": 0..100}` |
| `dress` | what to clear away or move first: `[{"id", "do": "take_away" or "move", "pos"?, "yaw_deg"?, "why"}]`. `spec.with_dress(J, shot["dress"])` is the room afterwards |
| `idea` | the picture idea that carries it: `{"name", "why", "guides": [{"kind": "line", "rect" or "point", "xy": [[x, y], ...], "label"?}]}`, x and y from 0 to 1 from the top left corner, to draw over the picture |
| `steps`, `why`, `but` | one ordered list of what to do; up to three reasons; the one drawback, or "" |
| `group`, `when`, `by` | see above; `"day"` or `"night"`; `"direct"` = generated, may be replaced; `"me"` = kept by hand in Blender, never replaced. Lists show the planned ones first (`spec.in_order`) |
| `steady` | average frame score when phone and person end up a few centimetres off |

## How it decides

**Worth = √(frame × light).** Both have to be good: 98 for the frame and 17 for the light is 41, not 58.

| step | what happens | seconds |
|---|---|---|
| 1 frames | the shot search of `compose`, twice: in the room with all clutter gone (what is possible) and in the room as it is (what costs no work). A good light next to the phone is taken for granted here. Some 250 different frames go on | 4 |
| 2 light | for each frame every on/off mix of the lamps that stay where they are, times about 100 places and 3 brightnesses for the ring light. Frame and light are weighed together per mix, because a lamp that is on changes the picture too | 6 to 10 |
| 3 chores | the clutter comes back. A chore is asked for only when it brings 1.5 points per unit of work or when the shot is impossible without it; 3 at most | 2 |
| 4 exact | the best 18 or so are moved a little to where they are best, the light is searched again in full, and both scores are computed from the finished `room.json`. The best different ones are kept | 7 to 10 |

- **Chores** (`clear.py`) are what one person does in a few minutes: clear a desk, put the washing away, fold a blanket, carry a stool or a suitcase to where the picture does not show it. They come from `tidy: "remove"` and
  `movable` in `room.json`. Small things on one desk are one chore, not twenty.
- **Seats.** Everything with a seat height is a seat (`spec.is_seat`): an armchair scanned from photos as well. You sit on it where it stands, or the steps say where to move it.
- **The ring light** goes on its stand, outside the picture, and not where a black screen or a mirror would show it as a white circle (30 points off the light, and it is the drawback the shot names). A mirror on a wardrobe door turns with the door.
- **A glowing small lamp behind you** may cost up to 15 points when mixes of lamps are compared. The numbers for "wall tube on" and "wall tube off, desk lamp glowing" were within 2 points of each other in six pairs, less than
  anybody knows about the lamps. Rendered side by side, the darker room with the glowing lamp was the better picture each time.
- **An idea counts when faultless frames compete.** Up to 10 points between a picture that an idea carries and a correct but empty one decide which gets a place in the plan. They are not in the score.

## The ideas

| name | what is measured |
|---|---|
| a background that tells something | books, plants, notes, pictures behind you, and how much of them is seen |
| small lamps glow behind you | a table lamp or fairy lights that are on, in the picture, and bright next to the light around them |
| depth in three layers | furniture near the lens, you in the middle, the room behind |
| lines lead to you | edges of furniture and room that run past your head |
| a frame in a frame | a door, a window or a niche around you, or a tall wardrobe or curtain that closes the picture at the side |
| one third | you off the middle, and something worth looking at on the other side |
| centred and calm | you in the middle of a quiet background |

**Is there a formula, such as the golden ratio?** Not one that holds. In the studies behind [composition-math.md](research/composition-math.md) people did not prefer the golden ratio, and thirds are a loose habit, not a law.
What can be computed well are *faults*: a pole that grows out of a head, a face darker than the wall, a cut at the knee. So the score first removes faults and then asks whether an idea carries the picture.

## Improving a camera that stands already

`improve` keeps your picture: the same kind of shot, phone and person within about a step. It tries five kinds of change, keeps the one that helps most, and repeats that up to three times: turn the phone,
move the phone (or change the lens), move or turn yourself, set the lamps, clear something. Each needs at least 2 points. `gain` is what the change brought when it was added, `score` what the shot is worth after it.
A camera that does not show you at all is first turned to you.

## Checked by looking

Every round: render the plan in Blender (Cycles, 640 pixels, person in place, lamps of the preset), look, say what is wrong, change the rule and not the picture.
`tests/direct/render.py` renders a plan, `tests/direct/sheet.py` makes the contact sheet, `tests/direct/baselines.py` makes the shots to beat.

| round | what the eye saw and the number did not | what changed |
|---|---|---|
| 1 | flat light from the wall tube; a dull corner with 96 points; somebody sitting on a mattress on the floor; a bare tube in the picture; a full desk in the close-up | ideas moved out of the average into one factor; bare lamps in the picture cost; nobody sits lower than 25 cm unasked; small things on a desk count as untidy |
| 2 | ring light white in the black screen and at the edge of the picture; a filler shot with 46 points | reflections cost; the stand keeps its distance from the edge of the picture; nothing under 60 points is offered |
| 3 | "tube on" and "tube off" with equal points, although one was clearly better | the background should be one to two stops (2 to 4 times) darker than the face; lit patches of wall cost; the 15 points above |
| 4 | plain walls ranked above the corner with the notes; a suitcase in front counted as depth | an idea counts in the choice; only furniture counts as a near layer |
| 5 | the ring light in the wardrobe mirror; standing people marked down because the stand ends at eye height | the mirror turns with its door; light at eye height is as good as above it, as the study in the light note found |
| 6 | three pictures of somebody standing before the same wall; "a frame in a frame" for a white door in a white wall | a second picture of the same kind has to be 5 points better; most of what is round a frame has to be lighter or darker than the frame |
| 7 | the ring light throws a dark, sharp shadow of the person onto the wall beside them, and the number did not know it | your own shadow costs up to 14 points of the light when it has an edge in the picture and falls on something light; the drawback under the shot says so |
| 8 | the ring light big and white in the mirror behind somebody at the desk, 15 points off were not enough; a passport picture before a plain wall on top of the list; "open door behind" for the edge of a door | 30 points off, and the drawback says so; the list is in the order of the plan, where an idea counts; a door gives a picture its name only when it fills a seventh of it |

**Against two baselines**, scored and rendered the same way, in the evening and sideways. "The obvious set-up" is what most people do: sit down where the chair stands, put the phone on a few books on the desk, leave the lamps as they
are. The random views are the first three of all views that are possible at all (you in the picture, nothing in front of your face).

| | real room | demo room |
|---|---|---|
| the six planned shots | 85 to 95 | 91 to 95 |
| the obvious set-up | 60 (frame 50, light 71) | 69 (frame 59, light 82) |
| three random views | 18, 22, 45 | 39, 61, 70 |
| `improve` on the obvious set-up | 81, after two changes | 90, after three changes |
| `improve` on the random views | 74, 77, 77 | 88, 89, 93 |

By eye in the real room: the phone on the desk looks up into the face from below, with a bare wall and the back of a wardrobe; the random views cut the room anywhere, one of them with a full bean bag in front. The first planned
shots show the corner with the notes, the desk and a glowing lamp behind a face with a soft shadow on one side. A plain wall still turns up as one of six, on purpose: it is the simplest set-up there is.

## What it does not know

- **Nobody but the author has judged the pictures.** The person in them is a mannequin with a straight face.
- **The lamps are not measured.** Output and colour are typical values for their kind; the light half of the score can be off by several points. One photo of a white sheet per lamp would settle it.
- **The owner's phone.** Its video crop is assumed to be 1.1.
- **Work it cannot ask for:** making a bed, closing a door, drawing a curtain. They are not in `dress`.
- Scores near the top are close together. 95 against 92 is not a real difference; the idea and the picture are.
