"""Speed check: metalsplat 3DGS / 2DGS forward+backward on MPS with N splats from the metric init cloud."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/metalsplat/src")); sys.path.insert(0, str(ROOT))
from metalsplat import Camera, GaussianModel, Gaussian2DModel, render, render_2dgs
from roomtwin.export_colmap import read_ply_vertices

data = ROOT / "outputs/room1/best/splat/runs/b13_band_masks/data"
meta = json.loads((data / "cameras.json").read_text())
v = np.loadtxt(data / "sparse/0/points3D.txt", comments="#", usecols=range(7))
P = torch.tensor(v[:, 1:4], dtype=torch.float32, device="mps"); C = torch.tensor(v[:, 4:7] / 255, dtype=torch.float32, device="mps")
print("points", len(P))
for scale in (0.5, 0.75):
    c = meta["views"][0]
    W, H = round(c["width"] * scale), round(c["height"] * scale)
    K = np.array(c["K"]) * scale
    cam = Camera(torch.tensor(c["R"], dtype=torch.float32), torch.tensor(c["t"], dtype=torch.float32),
                 float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), W, H).to("mps")
    for kind in ("3dgs", "2dgs"):
        if kind == "3dgs":
            m = GaussianModel(P.clone(), scales=torch.full((len(P), 3), 0.006, device="mps"), colors=C, sh_degree=3)
            f = lambda: render(m, cam, return_aux=True).image
        else:
            m = Gaussian2DModel(P.clone(), scales=torch.full((len(P), 2), 0.006, device="mps"), colors=C, sh_degree=3)
            f = lambda: (lambda a: a.image.mean() + a.depth.mean() + a.normal.mean() + a.distortion.mean())(render_2dgs(m, cam, return_aux=True))
        m = m.to("mps")
        for i in range(8):
            if i == 3:
                torch.mps.synchronize(); t0 = time.time()
            out = f(); loss = out.mean() if out.dim() else out
            loss.backward()
        torch.mps.synchronize()
        print(kind, W, H, f"{(time.time() - t0) / 5 * 1000:.0f} ms/step (fwd+bwd)", flush=True)
