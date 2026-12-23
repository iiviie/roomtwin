"""Object and region masks from a box and a few points: SAM 2.1 small (Apache-2.0). Runs in envs/objgen (needs torch).

    envs/objgen/bin/python roomtwin/softmesh/masks.py tasks.json masks_dir [--only id,id]

tasks.json: see docs/soft-objects.md. Points and boxes are pixels of the photo resized to 1536 on its long side, which is also
the size of the masks: masks_dir/<id>.<region>.<view>.png, region "all" for the whole object. A region is asked once per point
group, so soft piles get one mask per garment. Existing files whose prompt did not change are kept.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
WORK = 1536
SAM = os.environ.get("ROOMTWIN_SAM", str(ROOT / "work/research-objects/gen/weights/sam2.1-small"))


def photo(path, side=WORK):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); s = side / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


def jobs(tasks):
    """(name, view, prompt) of every mask the tasks ask for. A prompt is {"box": [x0 y0 x1 y1], "pos": [[x, y]], "neg": [[x, y]]}."""
    for o in tasks["objects"]:
        for region, r in [("all", o)] + list(o.get("regions", {}).items()):
            for view, p in r.get("views", {}).items():
                yield o["id"], f"{o['id']}.{region}.{view}", view, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tasks"); ap.add_argument("out"); ap.add_argument("--only"); a = ap.parse_args()
    T = json.load(open(a.tasks)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); photos = ROOT / T["photos"]
    stamp = out / "prompts.json"; done = json.loads(stamp.read_text()) if stamp.exists() else {}
    todo = [(n, v, p, h) for i, n, v, p in jobs(T) if (not a.only or i in a.only.split(","))
            for h in [hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]] if done.get(n) != h or not (out / f"{n}.png").exists()]
    if not todo:
        return print("masks: all cached")
    import torch
    from transformers import Sam2Model, Sam2Processor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = Sam2Model.from_pretrained(SAM).to(dev).eval(); pr = Sam2Processor.from_pretrained(SAM)
    for view in sorted({t[1] for t in todo}):
        im = photo(next(photos.glob(view + ".*"))); emb = None
        for n, v, p, h in todo:
            if v != view: continue
            t = time.time(); pts = p.get("pos", []) + p.get("neg", []); kw = {}
            if pts: kw = dict(input_points=[[[list(map(float, q)) for q in pts]]], input_labels=[[[1] * len(p["pos"]) + [0] * len(p.get("neg", []))]])
            if "box" in p: kw["input_boxes"] = [[list(map(float, p["box"]))]]
            i = pr(images=im, return_tensors="pt", **kw).to(dev)
            with torch.no_grad():
                if emb is None: emb = m.get_image_embeddings(i["pixel_values"])      # the slow part, once per photo
                i.pop("pixel_values"); r = m(**i, image_embeddings=emb, multimask_output=False)
            k = pr.post_process_masks(r.pred_masks.cpu(), i["original_sizes"].cpu())[0][0, 0].numpy()
            Image.fromarray((k * 255).astype(np.uint8)).save(out / f"{n}.png"); done[n] = h; stamp.write_text(json.dumps(done, indent=0))
            print(f"{n}: score {float(r.iou_scores.flatten()[0]):.2f}, {int(k.sum())} px, {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
