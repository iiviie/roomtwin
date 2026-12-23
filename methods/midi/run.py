"""Image + mask -> closed mesh with MIDI-3D (Apache-2.0) on Apple MPS or CUDA. Env: envs/objgen (setup.sh). One object per call.

    envs/objgen/bin/python methods/midi/run.py photo.png mask.png out.ply [--steps 35] [--seed 42] [--res 256]
    envs/objgen/bin/python methods/midi/run.py --latents out.latents.npy out.ply --res 384          # only decode again (small model, ~1 min)

The mask may be smaller than the photo (it is scaled up); the object is cut out and centred here. The mesh comes out in the generator's own frame:
y up, arbitrary size and heading. Needs about 6.5 GB of GPU memory, so run it through roomtwin/gpulock.py.
"""
import argparse, os, sys, time, types
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps

HOME = Path(os.environ.get("ROOMTWIN_MIDI", Path(__file__).resolve().parents[2] / "work/research-objects/gen"))
sys.path.insert(0, str(HOME / "MIDI-3D"))
tc = types.ModuleType("torch_cluster"); sys.modules["torch_cluster"] = tc      # only the encoder needs it, and it has no arm64 wheel
tc.fps = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fps is not needed for decoding"))
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DT = torch.float32 if DEV == "cpu" else torch.float16
t0 = time.time()


def say(*a): print(f"[{time.time() - t0:5.0f} s]", *a, flush=True)


def square(rgb, seg):
    """Centre the object in a white square, filling 80 % of it: what the model was trained on."""
    a = np.asarray(seg.convert("L")) > 127; r, c = np.where(a); y0, y1, x0, x1 = r.min(), r.max() + 1, c.min(), c.max() + 1
    n = int(max(y1 - y0, x1 - x0) / .8); ox, oy = (n - (x1 - x0)) // 2 - x0, (n - (y1 - y0)) // 2 - y0
    im = Image.new("RGB", (n, n), "white"); im.paste(rgb.convert("RGB"), (int(ox), int(oy)))
    mk = Image.new("L", (n, n), 0); mk.paste(Image.fromarray((a * 255).astype(np.uint8)), (int(ox), int(oy)))
    return im.resize((1024, 1024), Image.LANCZOS), mk.resize((1024, 1024), Image.NEAREST)


def denoise(rgb, seg, steps, seed):
    from midi.pipelines.pipeline_midi import MIDIPipeline
    pipe = MIDIPipeline.from_pretrained(str(HOME / "weights/MIDI-3D"), torch_dtype=DT)
    pipe.init_custom_adapter(set_self_attn_module_names=[f"blocks.{i}" for i in range(8, 13)]); pipe.to(DEV, DT); say("model loaded")
    scene, mask = square(rgb, seg); cut = Image.composite(scene, Image.new("RGB", scene.size, "white"), mask)
    with torch.no_grad():
        lat = pipe(image=[cut], mask=[mask], image_scene=[scene], attention_kwargs={"num_instances": 1}, num_inference_steps=steps, guidance_scale=7.0,
                   generator=torch.Generator(device="cpu").manual_seed(seed), output_type="latent", return_dict=False)[0]
    say("denoised", f"{torch.mps.driver_allocated_memory() / 1e9:.1f} GB" if DEV == "mps" else "")
    if not torch.isfinite(lat).all(): sys.exit("the generator returned NaN: try another --seed")
    return lat.float().cpu().numpy()


def decode(lat, res):
    """Signed field on a res^3 grid (negative inside), evaluated only near the surface: coarse grid, then twice finer until res."""
    from midi.models.autoencoders.autoencoder_kl_triposg import TripoSGVAEModel
    from scipy.ndimage import binary_dilation, zoom
    vae = TripoSGVAEModel.from_pretrained(str(HOME / "weights/MIDI-3D"), subfolder="vae", torch_dtype=DT).to(DEV).eval()
    z = torch.from_numpy(lat[:1]).to(DEV, DT); B = 1.005

    def field(ijk, n):
        q = torch.from_numpy((ijk / n * 2 * B - B).astype(np.float32))[None]
        with torch.no_grad(): return np.concatenate([vae.decode(z, sampled_points=q[:, i:i + 40000]).sample[0, :, 0].float().cpu().numpy() for i in range(0, q.shape[1], 40000)])
    n = 64
    while res % n or (res // n) & (res // n - 1): n //= 2
    F = field(np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3), n).reshape([n + 1] * 3)
    while n < res:
        s = F < 0; near = binary_dilation(s, iterations=1) & ~(~binary_dilation(~s, iterations=1)); n *= 2
        G = np.empty([n + 1] * 3, np.float32); G[::2, ::2, ::2] = F                                   # trilinear start value
        G[1::2, ::2, ::2] = (F[1:] + F[:-1]) / 2; G[:, 1::2, ::2] = (G[:, 2::2, ::2] + G[:, :-1:2, ::2]) / 2; G[:, :, 1::2] = (G[:, :, 2::2] + G[:, :, :-1:2]) / 2
        m = np.zeros(G.shape, bool); m[::2, ::2, ::2] = near; m = binary_dilation(m, np.ones((3, 3, 3), bool), iterations=2)
        i = np.argwhere(m); G[m] = field(i, n); F = G; say(f"grid {n}: {len(i)} of {m.size} points")
    return F, 2 * B / res, -B


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--latents"); ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--res", type=int, default=256); a = ap.parse_args(); out = Path(a.files[-1])
    if a.latents: lat = np.load(a.latents)
    else:
        rgb = ImageOps.exif_transpose(Image.open(a.files[0])); lat = denoise(rgb, Image.open(a.files[1]).resize(rgb.size, Image.BILINEAR), a.steps, a.seed); np.save(out.with_suffix(".latents.npy"), lat)
        if DEV == "mps": torch.mps.empty_cache()
    import trimesh
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    F, h, o = decode(lat, a.res); v, f, _, _ = marching_cubes(gaussian_filter(F, .7), 0); m = trimesh.Trimesh(v * h + o, f)
    if m.volume < 0: m.invert()
    m.export(out); say(f"{len(m.vertices)} vertices, {len(m.faces)} faces, size {np.ptp(m.vertices, axis=0).round(2)}")


if __name__ == "__main__":
    main()
