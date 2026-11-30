"""Image loading with EXIF orientation + intrinsics priors from EXIF."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import exifread
from PIL import Image, ImageOps

FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)  # 43.27


@dataclass
class Photo:
    name: str          # stem, e.g. "IMG_7280"
    path: Path
    width: int         # after EXIF orientation is applied
    height: int
    K: np.ndarray      # 3x3 prior intrinsics at full (oriented) resolution
    lens: str
    focal_35mm: float

    def load_rgb(self, max_side: int | None = None) -> np.ndarray:
        im = ImageOps.exif_transpose(Image.open(self.path)).convert("RGB")
        if max_side and max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        return np.asarray(im)

    def K_at(self, width: int, height: int) -> np.ndarray:
        """Intrinsics rescaled to a resized (same aspect) version of the oriented image."""
        K = self.K.copy()
        K[0] *= width / self.width
        K[1] *= height / self.height
        return K


def load_photos(image_dir: str | Path) -> list[Photo]:
    photos = []
    for p in sorted(Path(image_dir).glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".heic"}:
            continue
        with open(p, "rb") as fh:
            tags = exifread.process_file(fh, details=False)
        im = ImageOps.exif_transpose(Image.open(p))
        w, h = im.size
        f35 = float(str(tags.get("EXIF FocalLengthIn35mmFilm", "0")) or 0)
        if f35 <= 0:
            f35 = 26.0  # sensible phone default; flagged in lens string
        diag_px = math.hypot(w, h)
        f_px = f35 / FULL_FRAME_DIAG_MM * diag_px
        K = np.array([[f_px, 0, w / 2], [0, f_px, h / 2], [0, 0, 1.0]])
        photos.append(Photo(p.stem, p, w, h, K, str(tags.get("EXIF LensModel", "unknown")), f35))
    return photos
