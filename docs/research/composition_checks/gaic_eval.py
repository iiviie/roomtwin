"""GAIC crop evaluator (Zeng et al. 2020, MIT licence) in plain PyTorch: no compiled RoI/RoD layers, CPU or MPS, ~2.5 M parameters.
Second opinion for the rule score: rank many reframings of ONE wide render. Weights: "journal version" link in
github.com/HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch (18 MB zip, mobilenet_*.pth).

  python gaic_eval.py weights.pth GAIC_dir [max_images]     -> SRCC / PCC on the test split, per image, averaged
"""
import glob, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def cbr(i, o, k=1, s=1, g=1): return [nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU6(inplace=True)]


class IR(nn.Module):
    def __init__(s, i, o, st, t):
        super().__init__(); h = i * t; s.res = st == 1 and i == o
        s.conv = nn.Sequential(*(cbr(i, h) if t > 1 else []), *cbr(h, h, 3, st, h), nn.Conv2d(h, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(s, x): return x + s.conv(x) if s.res else s.conv(x)


class GAIC(nn.Module):
    def __init__(s, red=8, A=9):
        super().__init__(); s.A = A; L = [nn.Sequential(*cbr(3, 32, 3, 2))]; i = 32
        for t, c, n, st in ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)):
            for j in range(n): L.append(IR(i, c, st if j == 0 else 1, t)); i = c
        s.Feat_ext = nn.Module(); wrap = lambda a, b: nn.Sequential(nn.Sequential(*L)[a:b])  # slicing keeps the original layer numbers
        s.Feat_ext.feature3, s.Feat_ext.feature4, s.Feat_ext.feature5 = wrap(0, 7), wrap(7, 14), wrap(14, 18)
        s.DimRed = nn.Conv2d(448, red, 1); s.FC_layers = nn.Sequential(nn.Sequential(nn.Conv2d(2 * red, 768, A), nn.ReLU()), nn.Sequential(nn.Conv2d(768, 128, 1), nn.ReLU()), nn.Conv2d(128, 1, 1))

    @staticmethod
    def sample(f, x, y):
        """Bilinear lookup of feature map f (C,H,W) at pixel-index grids x (N,A), y (N,A) -> N,C,A,A."""
        C, H, W = f.shape; x0, y0 = x.floor().clamp(0, W - 2).long(), y.floor().clamp(0, H - 2).long(); a, b = (x - x0)[:, None, None], (y - y0)[:, None, :, None]
        g = lambda yy, xx: f[:, yy[:, :, None], xx[:, None, :]].permute(1, 0, 2, 3)
        return g(y0, x0) * (1 - a) * (1 - b) + g(y0, x0 + 1) * a * (1 - b) + g(y0 + 1, x0) * (1 - a) * b + g(y0 + 1, x0 + 1) * a * b

    def forward(s, im, box):
        """im 1x3xHxW normalised; box Nx4 (x0, y0, x1, y1) in input pixels -> N scores (z-scored mean opinion)."""
        f3 = s.Feat_ext.feature3(im); f4 = s.Feat_ext.feature4(f3); f5 = s.Feat_ext.feature5(f4); up = lambda t, sz: F.interpolate(t, size=sz, mode="bilinear", align_corners=True)
        z = f4.shape[-2:]; f = s.DimRed(torch.cat([up(f3, z), f4, .5 * up(f5, z)], 1))[0]; H, W = f.shape[-2:]; n = s.A + 1; b = box / 16.; t = torch.linspace(0, 1, n, device=im.device)
        x, y = b[:, :1] + (b[:, 2:3] - b[:, :1] + 1) * t, b[:, 1:2] + (b[:, 3:4] - b[:, 1:2] + 1) * t  # the +1 and the zero padding copy the original C code
        roi = s.sample(f, x, y) * ((x < W)[:, None, None] & (y < H)[:, None, :, None])
        gx, gy = (t * (W - 1.001)).expand(len(b), -1), (t * (H - 1.001)).expand(len(b), -1); rod = s.sample(f, gx, gy)
        ins = ((gx >= b[:, :1]) & (gx <= b[:, 2:3]))[:, None, None] & ((gy >= b[:, 1:2]) & (gy <= b[:, 3:4]))[:, None, :, None]; rod = rod.masked_fill(ins, 0.)
        return s.FC_layers(torch.cat([F.avg_pool2d(roi, 2, 1), F.avg_pool2d(rod, 2, 1)], 1)).flatten()


def load(path): m = GAIC(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return m.eval()


def prep(bgr, box, size=256):
    """BGR uint8 image + Nx4 boxes (x0, y0, x1, y1) in its pixels -> network inputs."""
    import cv2; H, W = bgr.shape[:2]; k = size / min(H, W); h, w = round(H * k / 32) * 32, round(W * k / 32) * 32
    x = cv2.resize(bgr[..., ::-1].copy(), (w, h)).astype(np.float32) / 256; x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225]); b = np.asarray(box, float) * [w / W, h / H, w / W, h / H]
    b[:, :2] = np.floor(b[:, :2]); b[:, 2:] = np.ceil(b[:, 2:]); return torch.from_numpy(x.transpose(2, 0, 1))[None], torch.tensor(b, dtype=torch.float32)


if __name__ == "__main__":
    import cv2
    from scipy.stats import spearmanr, pearsonr
    m = load(sys.argv[1]); R, Q, t, n = [], [], 0, 0; files = sorted(glob.glob(f"{sys.argv[2]}/annotations/test/*.txt"))[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
    for a in files:
        A = np.loadtxt(a, ndmin=2); A = A[A[:, 4] > -2]; im = cv2.imread(glob.glob(f"{sys.argv[2]}/images/test/{os.path.basename(a)[:-4]}.*")[0]); x, b = prep(im, A[:, [1, 0, 3, 2]]); t0 = time.time()
        with torch.no_grad(): p = m(x, b).numpy()
        t += time.time() - t0; n += len(p); R.append(spearmanr(p, A[:, 4])[0]); Q.append(pearsonr(p, A[:, 4])[0])
    print(f"{len(R)} images, {n} crops: SRCC {np.nanmean(R):.3f}  PCC {np.nanmean(Q):.3f}  {1000 * t / len(R):.0f} ms per image (all its crops) on CPU")
