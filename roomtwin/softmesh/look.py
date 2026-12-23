"""Pictures for judging a mesh: beside and over its photo at the calibrated camera. Output shows the real room: keep it in work/."""
import numpy as np, cv2
from .raster import render, shade


def over_photo(view, V, F, colors, mask=None, h=640, pad=.12, box=None, gain=1.):
    """RGB strip: photo | mesh drawn into the photo | photo with both outlines (mesh red, mask green). Cropped to the object."""
    W = 1536 / max(view.size); im = view.rgb(1536); H0, W0 = im.shape[:2]; px, z = view.project(V); px = px[z > .05] * W
    if box is None: lo, hi = np.clip(px.min(0), 0, [W0, H0]), np.clip(px.max(0), 0, [W0, H0]); d = (hi - lo).max() * pad; box = [*(lo - d), *(hi + d)]
    x0, y0, x1, y1 = [int(v) for v in (max(0, box[0]), max(0, box[1]), min(W0, box[2]), min(H0, box[3]))]; s = h / (y1 - y0); w = round((x1 - x0) * s)
    K = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]]) @ view.K_at(W0, H0); ph = cv2.resize(im[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_CUBIC)
    D, I = render(V, F, K, view.R, view.t, w, h); s1 = (I >= 0).astype(np.uint8); sh = shade(V, F, (K, view.R, view.t), w, h, None if colors is None else np.clip(np.asarray(colors) * gain, 0, 1))
    a = np.where(s1[..., None] > 0, sh, ph); b = ph.copy(); con = lambda m: cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    if mask is not None: cv2.drawContours(b, con(cv2.resize(mask.astype(np.uint8)[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_NEAREST)), -1, (60, 230, 60), 1)
    cv2.drawContours(b, con(s1), -1, (255, 60, 40), 1); g = np.full((h, 6, 3), 255, np.uint8); return np.hstack([ph, g, a, g, b])
