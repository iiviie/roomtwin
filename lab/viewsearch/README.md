# View search lab

Prototype for [docs/research/fast-view-search.md](../../docs/research/fast-view-search.md): six good, different shots of a person in a box room in ~2.5 s.
Synthetic rooms only; the score is a stand-in.

```bash
uv venv --python 3.12 envs/viewsearch && uv pip install --python envs/viewsearch numpy numba trimesh embreex moderngl cma scipy pillow pytest
cd lab/viewsearch && PY=../../envs/viewsearch/bin/python
$PY -m pytest -q                       # framing formulas, sign conventions, "proven" == rendering the whole grid
$PY contact.py 4 /tmp/shots.png        # look at the six shots of room 4 (first run compiles for ~30 s)
$PY bench_render.py                    # cost per view, six methods          -> results/render.json
$PY bench_search.py --rooms 10 11      # against brute force (minutes/room)  -> results/search.json ; table.py prints it
$PY bench_extra.py                     # resolution, weights, forgiving shots, box count, ... -> results/extra.json
```

`rooms.py` room generator, `framing.py` closed-form camera, `render.py` ID+depth buffers, `score.py` tiered score with an upper bound, `search.py` the search.
`results/search_heldout.json` is the table in the document; `search_v1_coarse_grid.json` is the first version on the tuning rooms.
