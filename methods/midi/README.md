# MIDI-3D: one photo and a mask become a closed mesh

Optional generator for `roomtwin/softmesh` (method `generate`, see docs/soft-objects.md). MIDI-3D is Apache-2.0
(https://github.com/VAST-AI-Research/MIDI-3D); it runs locally, nothing is uploaded.

```
bash methods/midi/setup.sh                                                        # once: about 6 GB
python3 roomtwin/gpulock.py -- envs/objgen/bin/python methods/midi/run.py photo.jpg mask.png out.ply
python3 roomtwin/gpulock.py -- envs/objgen/bin/python methods/midi/run.py --latents out.latents.npy out.ply --res 384
```

- `run.py` replaces the original pipeline: it drops the parts that need CUDA-only wheels, runs in half precision on Apple MPS, and decodes the shape
  coarse to fine, only near the surface (a few per cent of the grid points).
- The mesh has no colour and no scale; its heading is arbitrary. `softmesh/clean.py` and `softmesh/place.py` take care of that.
- What it is good at: the hidden side, and things of a known type. What it is bad at: straight edges, thin parts (ribbons become spikes) and
  the real folds of a real cloth, which it replaces by plausible ones.
