# View search lab: the measurements only

The raw numbers behind the tables in [docs/research/fast-view-search.md](../../docs/research/fast-view-search.md). The prototype that made them
has moved into the product, where it works on any `room.json` and with the real score:

| prototype | now |
|---|---|
| `framing.py`, `test_framing.py` | `roomtwin/compose/framing.py`, `tests/compose/test_framing.py` |
| `render.py`, `score.py` | `roomtwin/compose/fast.py` (compiled), `view.py` (numpy), `terms.py` (one set of rules for both) |
| `search.py` | `roomtwin/compose/spots.py`, `search.py` |
| `contact.py` | `roomtwin/compose/sheet.py` |
| `rooms.py` | `tests/compose/random_rooms.py` |
| `bench_search.py` | `tests/compose/validate.py brute` |

The renderer comparison (`bench_render.py`: six ways to draw a view) and the side experiments (`bench_extra.py`) need the old code:
`git show 2de43f7:lab/viewsearch/bench_render.py`, or check out that commit to run them.

- `results/render.json` cost per view of six methods
- `results/search_heldout.json` search against brute force on held-out rooms, the table in the document
- `results/search_v1_coarse_grid.json` the first version, on the tuning rooms
- `results/extra.json` resolution, weights, forgiving shots, box count
