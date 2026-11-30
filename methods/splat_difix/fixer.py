"""Clean splat renders with NVIDIA Difix (single-step SD-Turbo fixer, reference-conditioned) on Apple MPS.

envs/difix/bin/python methods/splat_difix/fixer.py <manifest.json> --in render/ --ref ref/ --out fixed/
    [--model nvidia/difix_ref] [--dtype fp32|fp16] [--device mps] [--names a,b]

Model: https://huggingface.co/nvidia/difix_ref (pinned revision below), pipeline code: github.com/nv-tlabs/Difix3D
(src/pipeline_difix.py, checked out in third_party/Difix3D). Licence: NVIDIA License (non-commercial: research /
evaluation only) + Stability AI Community License (SD-Turbo base) -> fine for this personal tool, not for products.
Same call as the official quickstart: prompt "remove degradation", 1 step, timestep 199, guidance 0, ref_image =
a real photo of the same area. Images must be multiples of 8; render and ref have the same size.
Run under roomtwin/gpulock.py (pipeline.py fix does that).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/Difix3D/src"))
REVISIONS = {"nvidia/difix_ref": "d4830559772a5795c9d136302c5b197d6418d3fb",
             "nvidia/difix": "2b0c6fb5797c26b01154dfdeb19d36e5e2eaf388"}


def load(model="nvidia/difix_ref", device="mps", dtype="fp32"):
    from pipeline_difix import DifixPipeline
    dt = torch.float16 if dtype == "fp16" else torch.float32
    pipe = DifixPipeline.from_pretrained(model, revision=REVISIONS.get(model), trust_remote_code=True, torch_dtype=dt)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="nvidia/difix_ref")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--names", default="")
    ap.add_argument("--timestep", type=int, default=199)
    a = ap.parse_args(argv)
    items = json.loads(Path(a.manifest).read_text())["items"]
    if a.names:
        keep = set(a.names.split(","))
        items = [i for i in items if i["name"] in keep]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = load(a.model, a.device, a.dtype)
    print(f"loaded {a.model} ({a.dtype}, {a.device}) in {time.time() - t0:.0f} s", flush=True)
    use_ref = a.ref and "ref" in a.model
    for it in items:
        t1 = time.time()
        img = Image.open(Path(a.inp) / f"{it['name']}.png").convert("RGB")
        kw = dict(ref_image=Image.open(Path(a.ref) / f"{it['name']}.png").convert("RGB")) if use_ref else {}
        with torch.no_grad():
            res = pipe("remove degradation", image=img, num_inference_steps=1, timesteps=[a.timestep],
                       guidance_scale=0.0, height=img.height, width=img.width, **kw).images[0]
        res.resize(img.size, Image.LANCZOS).save(out / f"{it['name']}.png")
        print(f"{it['name']} {img.size} {time.time() - t1:.1f} s", flush=True)
    if a.device == "mps":
        print(f"mps driver memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
    print(f"{len(items)} images in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
