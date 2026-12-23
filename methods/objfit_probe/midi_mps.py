"""MIDI-3D on Apple MPS: python run_midi.py rgb.png seg.png out.glb [steps] [seed]"""
import sys, time, types, os, resource
import numpy as np, torch, trimesh
tc = types.ModuleType("torch_cluster"); tc.fps = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fps not needed for decoding"))
sys.modules["torch_cluster"] = tc
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/MIDI-3D")
from PIL import Image
from skimage import measure
from scipy.ndimage import gaussian_filter
from midi.pipelines.pipeline_midi import MIDIPipeline
rgb, seg, out = sys.argv[1:4]; steps = int(sys.argv[4]) if len(sys.argv) > 4 else 30; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
dev, dt = "mps", torch.float16
t0 = time.time()
pipe = MIDIPipeline.from_pretrained(HERE + "/weights/MIDI-3D", torch_dtype=dt)
pipe.init_custom_adapter(set_self_attn_module_names=[f"blocks.{i}" for i in range(8, 13)])
pipe.to(dev, dt)
print("loaded", round(time.time() - t0, 1), "s", flush=True)
src = open(HERE + "/MIDI-3D/scripts/inference_midi.py").read().split("@torch.no_grad()")[0]
src = "\n".join(l for l in src.splitlines() if "gradio" not in l and "smooth_gpu" not in l and "snapshot_download" not in l or l.startswith(" ")).replace("snapshot_download(repo_id=\"VAST-AI/MIDI-3D\", local_dir=local_dir)", "pass")
ns = {}; exec(compile(src, "inference_midi_helpers", "exec"), ns)
im, sg = ns["preprocess_image"](rgb, seg)
inst, masks, scenes = ns["split_rgb_mask"](im, sg)
print("instances", len(inst), im.size, flush=True)
t1 = time.time()
g = torch.Generator(device="cpu").manual_seed(seed)
with torch.no_grad():
    lat = pipe(image=inst, mask=masks, image_scene=scenes, attention_kwargs={"num_instances": len(inst)}, num_inference_steps=steps,
               guidance_scale=7.0, generator=g, output_type="latent", return_dict=False)[0]
print("denoise", round(time.time() - t1, 1), "s", "mps alloc GB", round(torch.mps.driver_allocated_memory() / 1e9, 2), "finite", bool(torch.isfinite(lat).all()), flush=True)
np.save(out + ".latents.npy", lat.float().cpu().numpy())
pipe.transformer.to("cpu"); pipe.image_encoder_1.to("cpu"); pipe.image_encoder_2.to("cpu"); torch.mps.empty_cache()
t2 = time.time(); sc = trimesh.Scene()
for i in range(len(lat)):
    with torch.no_grad():
        o = pipe.decode_latents(lat[i:i + 1], None, decode_progressive=True, octree_depth=int(os.environ.get("OCT", 7)))
    logits, gs, bs, mn, mx = (x[0] for x in o)
    v = gaussian_filter(logits.view(gs).float().cpu().numpy(), 0.7)
    vert, f, _, _ = measure.marching_cubes(v, 0)
    sc.add_geometry(trimesh.Trimesh(vert / gs * bs + mn, f[:, ::-1]), node_name=f"inst{i}", geom_name=f"inst{i}")
    print("inst", i, len(vert), "verts", (np.asarray(mx) - mn).round(2), flush=True); torch.mps.empty_cache()
sc.export(out)
print("decode", round(time.time() - t2, 1), "s; total", round(time.time() - t0, 1), "s; peak RSS GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
