"""Clean splat renders with NVIDIA Difix (single-step SD-Turbo fixer, reference-conditioned) on Apple MPS.

envs/difix/bin/python methods/splat_difix/fixer.py <manifest.json> --in render/ --ref ref/ --out fixed/
    [--model nvidia/difix_ref] [--dtype fp16|fp32] [--device mps] [--names a,b] [--long N] [--max-items N]

fp16 is the default: fp32 at 768x576 needs ~16 GB (swaps on a 16 GB Mac); fp16 matches it to 0.06/255.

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


def load(model="nvidia/difix_ref", device="mps", dtype="fp32", slice_attn=True):
    from pipeline_difix import DifixPipeline
    dt = torch.float16 if dtype == "fp16" else torch.float32
    pipe = DifixPipeline.from_pretrained(model, revision=REVISIONS.get(model), trust_remote_code=True, torch_dtype=dt)
    pipe.set_progress_bar_config(disable=True)
    if slice_attn:  # one head at a time: the ref model attends over both views' tokens (2 x H/8 x W/8) -> O(n^2)
        pipe.enable_attention_slicing("max")
    return pipe.to(device)


def fix_one(pipe, img, ref=None, timestep=199, size=None):
    """size: (W, H) the diffusion runs at (multiple of 8); output is resized back to img.size."""
    W, H = size or img.size
    kw = dict(ref_image=ref.resize((W, H), Image.LANCZOS)) if ref is not None else {}
    with torch.no_grad():
        res = pipe("remove degradation", image=img.resize((W, H), Image.LANCZOS), num_inference_steps=1,
                   timesteps=[timestep], guidance_scale=0.0, height=H, width=W, **kw).images[0]
    return res.resize(img.size, Image.LANCZOS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="nvidia/difix_ref")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--names", default="")
    ap.add_argument("--timestep", type=int, default=199)
    ap.add_argument("--max-items", type=int, default=0, help="process at most N missing outputs (chunking)")
    ap.add_argument("--no-slice", action="store_true", help="disable attention slicing (needs ~16 GB at 768 px)")
    ap.add_argument("--long", type=int, default=0, help="run the diffusion at this long side (0 = input size)")
    a = ap.parse_args(argv)
    items = json.loads(Path(a.manifest).read_text())["items"]
    if a.names:
        keep = set(a.names.split(","))
        items = [i for i in items if i["name"] in keep]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = [i for i in items if not (out / f"{i['name']}.png").exists()]  # resumable
    if a.max_items:
        items = items[:a.max_items]
    if not items:
        print("nothing to do"); return
    t0 = time.time()
    pipe = load(a.model, a.device, a.dtype, not a.no_slice)
    print(f"loaded {a.model} ({a.dtype}, {a.device}) in {time.time() - t0:.0f} s", flush=True)
    use_ref = a.ref and "ref" in a.model
    for it in items:
        t1 = time.time()
        img = Image.open(Path(a.inp) / f"{it['name']}.png").convert("RGB")
        ref = Image.open(Path(a.ref) / f"{it['name']}.png").convert("RGB") if use_ref else None
        size = None
        if a.long:
            sc = a.long / max(img.size)
            size = (int(round(img.width * sc / 8)) * 8, int(round(img.height * sc / 8)) * 8)
        fix_one(pipe, img, ref, a.timestep, size).save(out / f"{it['name']}.png")
        if a.device == "mps":
            torch.mps.empty_cache()
        msg = f" mps {torch.mps.driver_allocated_memory() / 1e9:.1f} GB" if a.device == "mps" else ""
        print(f"{it['name']} {img.size} {time.time() - t1:.1f} s{msg}", flush=True)
    if a.device == "mps":
        print(f"mps driver memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
    print(f"{len(items)} images in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
