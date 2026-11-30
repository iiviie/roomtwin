"""Small, dependency-light 3D Gaussian Splatting renderer (PyTorch, CPU or MPS) for evaluation and previews.

Standard INRIA/3DGS PLY in, OpenCV pinhole camera (K, R, t world->camera) out. Follows the reference
rasterizer: EWA projection with the 1.3*tan(fov) clamp, +0.3 px^2 low-pass, 3-sigma tile binning, front-to-back
alpha compositing (alpha <= 0.99, alpha < 1/255 skipped), SH up to degree 3 (+0.5 offset, clamped >= 0).
Not differentiable-optimised; it is for rendering held-out / novel views and checking files are standard.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roomtwin.export_colmap import read_ply_vertices  # noqa: E402

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
         1.445305721320277, -0.5900435899266435]


def load_ply(path):
    v = read_ply_vertices(path)
    names = v.dtype.names
    g = {}
    g["means"] = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    g["sh0"] = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)
    rest = sorted([n for n in names if n.startswith("f_rest_")], key=lambda n: int(n.split("_")[-1]))
    if rest:
        r = np.stack([v[n] for n in rest], 1).astype(np.float32)
        g["shN"] = r.reshape(len(r), 3, -1).transpose(0, 2, 1).copy()  # (N, K, 3)
    else:
        g["shN"] = np.zeros((len(v), 0, 3), np.float32)
    g["opacity"] = np.asarray(v["opacity"], np.float32)  # logit
    g["scales"] = np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float32)  # log
    g["quats"] = np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)  # w x y z
    return g


def save_ply(path, g):
    """Write the standard 3DGS PLY (same layout as the INRIA reference / Brush / SuperSplat)."""
    N = len(g["means"])
    K = g["shN"].shape[1]
    cols = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(3 * K)] \
        + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    data = np.concatenate([g["means"], np.zeros((N, 3), np.float32), g["sh0"],
                           g["shN"].transpose(0, 2, 1).reshape(N, -1), g["opacity"][:, None], g["scales"], g["quats"]],
                          1).astype("<f4")
    hdr = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {N}\n" + "".join(
        f"property float {c}\n" for c in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(data.tobytes())


def subset(g, mask):
    return {k: v[mask] for k, v in g.items()}


def quat_to_rotmat(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def eval_sh(sh0, shN, dirs):
    c = SH_C0 * sh0
    K = shN.shape[1]
    if K >= 3:
        x, y, z = dirs.unbind(-1)
        x, y, z = x[:, None], y[:, None], z[:, None]
        c = c - SH_C1 * y * shN[:, 0] + SH_C1 * z * shN[:, 1] - SH_C1 * x * shN[:, 2]
        if K >= 8:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            c = c + SH_C2[0] * xy * shN[:, 3] + SH_C2[1] * yz * shN[:, 4] + SH_C2[2] * (2 * zz - xx - yy) * shN[:, 5] \
                + SH_C2[3] * xz * shN[:, 6] + SH_C2[4] * (xx - yy) * shN[:, 7]
            if K >= 15:
                c = c + SH_C3[0] * y * (3 * xx - yy) * shN[:, 8] + SH_C3[1] * xy * z * shN[:, 9] \
                    + SH_C3[2] * y * (4 * zz - xx - yy) * shN[:, 10] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * shN[:, 11] \
                    + SH_C3[4] * x * (4 * zz - xx - yy) * shN[:, 12] + SH_C3[5] * z * (xx - yy) * shN[:, 13] \
                    + SH_C3[6] * x * (xx - 3 * yy) * shN[:, 14]
    return (c + 0.5).clamp_min(0.0)


class Renderer:
    def __init__(self, g, device=None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.means, self.sh0, self.shN = T(g["means"]), T(g["sh0"]), T(g["shN"])
        self.opac = torch.sigmoid(T(g["opacity"]))
        s = torch.exp(T(g["scales"]))
        Rq = quat_to_rotmat(T(g["quats"]))
        M = Rq * s[:, None, :]
        self.cov3 = M @ M.transpose(1, 2)

    @torch.no_grad()
    def render(self, K, R, t, W, H, bg=(0.0, 0.0, 0.0), tile=16, budget=2.5e7, return_depth=True):
        dev = self.device
        K = np.asarray(K, np.float64); R = np.asarray(R, np.float64); t = np.asarray(t, np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        Rt = torch.as_tensor(R, dtype=torch.float32, device=dev)
        tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
        pc = self.means @ Rt.T + tt
        z = pc[:, 2]
        keep = (z > 0.02) & (self.opac > 1 / 255)
        idx = torch.nonzero(keep).squeeze(1)
        pc, z = pc[idx], z[idx]
        limx, limy = 1.3 * 0.5 * W / fx, 1.3 * 0.5 * H / fy
        tx = (pc[:, 0] / z).clamp(-limx, limx) * z
        ty = (pc[:, 1] / z).clamp(-limy, limy) * z
        zero = torch.zeros_like(z)
        J = torch.stack([fx / z, zero, -fx * tx / z ** 2, zero, fy / z, -fy * ty / z ** 2], 1).reshape(-1, 2, 3)
        cov_c = Rt @ self.cov3[idx] @ Rt.T
        cov2 = J @ cov_c @ J.transpose(1, 2)
        a = cov2[:, 0, 0] + 0.3
        b = cov2[:, 0, 1]
        c = cov2[:, 1, 1] + 0.3
        det = a * c - b * b
        ok = det > 1e-12
        u = fx * pc[:, 0] / z + cx
        v = fy * pc[:, 1] / z + cy
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt((mid * mid - det).clamp_min(0.1))
        rad = torch.ceil(3 * torch.sqrt(lam))
        ok &= (u + rad > 0) & (u - rad < W) & (v + rad > 0) & (v - rad < H)
        sel = torch.nonzero(ok).squeeze(1)
        idx, z, u, v, rad = idx[sel], z[sel], u[sel], v[sel], rad[sel]
        a, b, c, det = a[sel], b[sel], c[sel], det[sel]
        conic = torch.stack([c / det, -b / det, a / det], 1)
        campos = -Rt.T @ tt
        dirs = self.means[idx] - campos
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        col = eval_sh(self.sh0[idx], self.shN[idx], dirs)
        op = self.opac[idx]
        n = len(idx)

        # --- tile binning (sorted by tile, then depth)
        ntx, nty = math.ceil(W / tile), math.ceil(H / tile)
        x0 = ((u - rad) / tile).floor().clamp(0, ntx - 1).long(); x1 = ((u + rad) / tile).floor().clamp(0, ntx - 1).long()
        y0 = ((v - rad) / tile).floor().clamp(0, nty - 1).long(); y1 = ((v + rad) / tile).floor().clamp(0, nty - 1).long()
        wspan = x1 - x0 + 1
        cnt = wspan * (y1 - y0 + 1)
        order = torch.argsort(z)
        rank = torch.empty_like(order); rank[order] = torch.arange(n, device=dev)
        cpu = torch.device("cpu")
        cnt_c = cnt.to(cpu)
        gid = torch.repeat_interleave(torch.arange(n), cnt_c)
        starts = torch.cumsum(cnt_c, 0) - cnt_c
        off = torch.arange(len(gid)) - starts[gid]
        ws, x0c, y0c = wspan.to(cpu)[gid], x0.to(cpu)[gid], y0.to(cpu)[gid]
        tid = (y0c + off // ws) * ntx + (x0c + off % ws)
        key = tid * n + rank.to(cpu)[gid]
        key, perm = torch.sort(key)
        gid = gid[perm]
        tid = key // n
        tcount = torch.bincount(tid, minlength=ntx * nty)
        tstart = torch.cumsum(tcount, 0) - tcount

        out = torch.zeros(nty * ntx, tile * tile, 3, device=dev)
        dep = torch.zeros(nty * ntx, tile * tile, device=dev)
        Tfin = torch.ones(nty * ntx, tile * tile, device=dev)
        ly, lx = torch.meshgrid(torch.arange(tile, device=dev), torch.arange(tile, device=dev), indexing="ij")
        lx, ly = lx.reshape(-1).float() + 0.5, ly.reshape(-1).float() + 0.5   # pixel centres
        tiles = torch.nonzero(tcount).squeeze(1)
        tiles = tiles[torch.argsort(tcount[tiles])]
        gid_d = gid.to(dev)
        mean2 = torch.stack([u, v], 1)
        P = tile * tile
        i = 0
        while i < len(tiles):
            kmax = int(tcount[tiles[i]])
            # grow the group while the padded tensor fits the budget
            j = i + 1
            while j < len(tiles) and (j - i + 1) * int(tcount[tiles[j]]) * P <= budget:
                j += 1
            grp = tiles[i:j]
            kmax = int(tcount[grp].max())
            B = len(grp)
            kc = max(1, min(kmax, int(budget // (B * P))))
            Tacc = torch.ones(B, P, device=dev)
            Cacc = torch.zeros(B, P, 3, device=dev)
            Dacc = torch.zeros(B, P, device=dev)
            gx = (grp % ntx).to(dev).float()[:, None] * tile + lx[None]
            gy = (grp // ntx).to(dev).float()[:, None] * tile + ly[None]
            st, ct = tstart[grp], tcount[grp]
            for k0 in range(0, kmax, kc):
                kk = torch.arange(k0, min(kmax, k0 + kc))
                pos = st[:, None] + kk[None]
                valid = kk[None] < ct[:, None]
                pos = torch.where(valid, pos, torch.zeros_like(pos)).to(dev)
                gi = gid_d[pos]                                   # (B, k)
                vd = valid.to(dev)
                m = mean2[gi]                                      # (B, k, 2)
                dx = gx[:, None, :] - m[..., 0:1]
                dy = gy[:, None, :] - m[..., 1:2]
                cn = conic[gi]
                pw = -0.5 * (cn[..., 0:1] * dx * dx + cn[..., 2:3] * dy * dy) - cn[..., 1:2] * dx * dy
                al = (op[gi][..., None] * torch.exp(pw)).clamp_max(0.99)
                al = torch.where((pw <= 0) & (al >= 1 / 255) & vd[..., None], al, torch.zeros_like(al))
                lt = torch.cumsum(torch.log1p(-al), 1)
                Tex = Tacc[:, None, :] * torch.exp(torch.cat([torch.zeros_like(lt[:, :1]), lt[:, :-1]], 1))
                w = al * Tex                                       # (B, k, P)
                Cacc += torch.einsum("bkp,bkc->bpc", w, col[gi])
                Dacc += torch.einsum("bkp,bk->bp", w, z[gi])
                Tacc = Tacc * torch.exp(lt[:, -1])
            out[grp.to(dev)] = Cacc
            dep[grp.to(dev)] = Dacc
            Tfin[grp.to(dev)] = Tacc
            i = j
        bgt = torch.as_tensor(bg, dtype=torch.float32, device=dev)
        out = out + Tfin[..., None] * bgt
        img = out.reshape(nty, ntx, tile, tile, 3).permute(0, 2, 1, 3, 4).reshape(nty * tile, ntx * tile, 3)[:H, :W]
        alpha = (1 - Tfin).reshape(nty, ntx, tile, tile).permute(0, 2, 1, 3).reshape(nty * tile, ntx * tile)[:H, :W]
        res = dict(rgb=img.clamp(0, 1).cpu().numpy(), alpha=alpha.cpu().numpy(), n_visible=n)
        if return_depth:
            d = dep.reshape(nty, ntx, tile, tile).permute(0, 2, 1, 3).reshape(nty * tile, ntx * tile)[:H, :W]
            res["depth"] = (d / alpha.clamp_min(1e-6)).cpu().numpy()  # expected z of the visible surface
        return res


def psnr(a, b, mask=None):
    d = (np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(a, b):
    """Standard SSIM (11x11 Gaussian, sigma 1.5) on [0,1] RGB, averaged over channels."""
    import torch.nn.functional as F
    x = torch.as_tensor(np.asarray(a, np.float32)).permute(2, 0, 1)[None]
    y = torch.as_tensor(np.asarray(b, np.float32)).permute(2, 0, 1)[None]
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    win = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda im: F.conv2d(im, win, groups=3)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return float(m.mean())


def look_at(eye, target, up=(0, 1, 0)):
    """World->camera R, t (OpenCV: x right, y down, z forward) for a camera at eye looking at target (Y-up world)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    zc = target - eye; zc /= np.linalg.norm(zc)
    xc = np.cross(zc, up); xc /= np.linalg.norm(xc)      # right
    yc = np.cross(zc, xc)                                  # down
    R = np.stack([xc, yc, zc])
    return R, -R @ eye
