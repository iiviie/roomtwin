# Checks behind `composition-math.md`

| File | What it does | Needs |
|---|---|---|
| `score_ref.py` | reference frame score (numpy): hard constraints, 18 soft terms, weights, reasons | - |
| `sanity.py` | made-up room + mannequin: good frames must beat 16 deliberately bad ones (`-v` all terms, `--png dir` pictures) | numpy |
| `gaicd_faces.py`, `gaicd_targets.py`, `gaicd_holdout.py` | which placement rules order framings of the same photo as people do; fitted limits; hold-out | GAICD v2 (322 MB), YuNet face detector (0.2 MB, MIT) |
| `gaic_eval.py` | GAIC crop evaluator in plain PyTorch, the second opinion | its weights (18 MB zip) |
| `cadb_fetch.py`, `cadb_stats.py` | do photos labelled with a rule score higher? | 3.5 MB of CADB annotations |

Local copies (git-ignored): `work/research-composition/{GAIC, gaic_mobilenetv2.pth, yunet.onnx, gaicd_face_crops.npy, cadb_annotations}`.

```bash
cd docs/research/composition_checks; R=../../../work/research-composition
python sanity.py
python gaicd_faces.py $R/GAIC $R/yunet.onnx $R/gaicd_face_crops.npy && python gaicd_targets.py $R/gaicd_face_crops.npy
python gaicd_holdout.py $R/gaicd_face_crops.npy
python gaic_eval.py $R/gaic_mobilenetv2.pth $R/GAIC      # needs an env with torch; run it through roomtwin/gpulock.py
python cadb_stats.py $R/cadb_annotations
```
