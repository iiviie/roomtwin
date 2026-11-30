"""Photometry helpers for roomtwin.lighting: EXIF exposure, JPEG linearisation, luminance, chromaticity, CCT.

Everything here is per-image and geometry-free.

Pixel -> scene luminance (cd/m^2). Two calibrations are A/B tested by roomtwin.lighting:
  "exif":  L = (K / 0.18) * N^2 / (t * S) * Y_lin
           reflected-light meter equation (K = 12.5 cd s / m^2) with the usual assumption that the camera renders a
           surface at the metered luminance as 18 % linear grey.
  "bv":    L = 0.3 * K * 2^Bv * Y_lin / mean(Y_lin)
           Apple's own scene-brightness estimate (APEX Bv in EXIF) assigned to the image mean ("Pattern" metering);
           this absorbs Apple's per-shot digital gain / tone-curve choice that the exposure triangle does not see.
Both are approximate: iPhone JPEGs go through local tone mapping (Smart HDR), so Y_lin is only proportional to scene
luminance up to a smooth, scene-dependent gain. roomtwin.lighting quantifies this by re-observing the same 3D surface
points in differently exposed photos.

Colour: iPhone JPEGs are Display P3 (ICC 'Display P3': P3 primaries, D65 white, sRGB transfer curve).
The camera's auto white balance has already been applied: an achromatic surface under the illuminant the camera
estimated maps to D65 display white. Apple writes that estimate into its MakerNote (tag 0x002D, 'ColorTemperature' in
ExifTool's Apple table, Kelvin). We undo the AWB with a von Kries (Bradford) adaptation D65 -> Planckian(T_awb),
which recovers approximate *absolute* chromaticities; ratios between sources inside one photo do not depend on it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import math
import numpy as np
import exifread
from PIL import Image, ImageOps

K_METER = 12.5  # reflected-light meter calibration constant, cd s m^-2 (ISO 2720 range 10.6-13.4)

# Display P3 (D65) linear RGB -> CIE XYZ
P3_TO_XYZ = np.array([[0.4865709, 0.2656677, 0.1982173],
                      [0.2289746, 0.6917385, 0.0792869],
                      [0.0000000, 0.0451134, 1.0439444]])
XYZ_TO_P3 = np.linalg.inv(P3_TO_XYZ)
BRADFORD = np.array([[0.8951, 0.2664, -0.1614],
                     [-0.7502, 1.7135, 0.0367],
                     [0.0389, -0.0685, 1.0296]])
D65_XY = (0.31271, 0.32902)


def _num(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.startswith("["):
        return None
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        try:
            return float(s)
        except ValueError:
            return None


@dataclass
class Exposure:
    name: str
    t: float            # s
    N: float            # f-number
    S: float            # ISO
    bv: float | None    # APEX brightness value (Apple)
    bias: float | None  # exposure compensation, EV
    awb_cct: float | None  # Apple MakerNote 0x002D, K (camera AWB illuminant estimate)
    ae_target: float | None
    ae_average: float | None
    hdr_gain: float | None
    datetime: str = ""
    lens: str = ""
    focal35: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def ev100(self):  # exposure value normalised to ISO 100
        return math.log2(self.N ** 2 / self.t) - math.log2(self.S / 100.0)

    @property
    def bv_from_exposure(self):  # APEX Bv implied by the exposure triangle (Ev - Sv, Sv = log2(0.3 S))
        return math.log2(self.N ** 2 / self.t) - math.log2(0.3 * self.S)

    def lum_scale_exif(self, k=K_METER):
        """cd/m^2 per unit linear Y (Y_lin = 0.18 <=> metered luminance)."""
        return k / 0.18 * self.N ** 2 / (self.t * self.S)

    def as_dict(self):
        return dict(name=self.name, datetime=self.datetime, exposure_time_s=self.t, f_number=self.N, iso=self.S,
                    brightness_value_apex=self.bv, exposure_bias_ev=self.bias, ev100=round(self.ev100, 3),
                    bv_implied_by_exposure=round(self.bv_from_exposure, 3),
                    apple_awb_cct_K=self.awb_cct, apple_ae_target=self.ae_target, apple_ae_average=self.ae_average,
                    apple_hdr_gain=self.hdr_gain, lens=self.lens, focal_35mm=self.focal35)


def read_exposure(path) -> Exposure:
    path = Path(path)
    with open(path, "rb") as fh:
        tg = exifread.process_file(fh, details=True)
    g = lambda k: tg.get(k)
    return Exposure(
        name=path.stem, t=_num(g("EXIF ExposureTime")), N=_num(g("EXIF FNumber")), S=_num(g("EXIF ISOSpeedRatings")),
        bv=_num(g("EXIF BrightnessValue")), bias=_num(g("EXIF ExposureBiasValue")),
        awb_cct=_num(g("MakerNote Tag 0x002D")), ae_target=_num(g("MakerNote AETarget")),
        ae_average=_num(g("MakerNote AEAverage")), hdr_gain=_num(g("MakerNote Tag 0x0030")),
        datetime=str(g("EXIF DateTimeOriginal") or ""), lens=str(g("EXIF LensModel") or ""),
        focal35=_num(g("EXIF FocalLengthIn35mmFilm")) or 0.0)


def srgb_to_linear(v):
    v = np.asarray(v, np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def load_linear(path, reduce=4):
    """EXIF-oriented image decoded at 1/reduce resolution (JPEG DCT scaling, cheap).
    Returns (lin P3 float32 HxWx3, clipped mask HxW, full oriented size (w,h))."""
    im = Image.open(path)
    full = ImageOps.exif_transpose(Image.open(path)).size
    if reduce > 1:
        im.draft("RGB", (im.width // reduce, im.height // reduce))
    im = ImageOps.exif_transpose(im).convert("RGB")
    a = np.asarray(im)
    clipped = (a.max(axis=2) >= 250)
    lin = srgb_to_linear(a.astype(np.float32) / 255.0)
    return lin, clipped, full


def luminance_Y(lin):
    return lin @ P3_TO_XYZ[1].astype(np.float32)


def xyz_from_lin(lin):
    return np.asarray(lin) @ P3_TO_XYZ.T


def xy_from_xyz(XYZ):
    XYZ = np.asarray(XYZ, float)
    s = XYZ.sum(-1, keepdims=True)
    return (XYZ / np.maximum(s, 1e-12))[..., :2]


def planck_xy(T):
    """Planckian locus chromaticity, Kim et al. (2002) cubic spline, 1667-25000 K."""
    T = float(T)
    if T <= 4000:
        x = -0.2661239e9 / T**3 - 0.2343589e6 / T**2 + 0.8776956e3 / T + 0.179910
    else:
        x = -3.0258469e9 / T**3 + 2.1070379e6 / T**2 + 0.2226347e3 / T + 0.240390
    if T <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif T <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


def _uv(x, y):
    d = -2 * x + 12 * y + 3
    return 4 * x / d, 6 * y / d  # CIE 1960 u, v


_T_GRID = np.concatenate([np.arange(1667, 4000, 5), np.arange(4000, 25000, 20)]).astype(float)
_UV_GRID = np.array([_uv(*planck_xy(T)) for T in _T_GRID])


def cct_duv(xy):
    """Correlated colour temperature (K) and Duv (signed distance to the Planckian locus in CIE 1960 uv)
    by nearest point on a dense locus table. Returns (cct, duv)."""
    x, y = float(xy[0]), float(xy[1])
    u, v = _uv(x, y)
    d = np.hypot(_UV_GRID[:, 0] - u, _UV_GRID[:, 1] - v)
    i = int(np.argmin(d))
    up, vp = _UV_GRID[i]
    # sign: above locus (greenish) positive
    j = min(i + 1, len(_T_GRID) - 1); k = max(i - 1, 0)
    tu, tv = _UV_GRID[j] - _UV_GRID[k]
    sign = -np.sign(tu * (v - vp) - tv * (u - up))
    return float(_T_GRID[i]), float(sign * d[i])


def mccamy_cct(xy):
    n = (xy[0] - 0.3320) / (0.1858 - xy[1])
    return float(449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33)


def _xy_to_XYZ(xy, Y=1.0):
    x, y = xy
    return np.array([x / y * Y, Y, (1 - x - y) / y * Y])


def adapt_matrix(src_xy, dst_xy):
    """Bradford von Kries matrix taking colours seen under white src_xy to how they appear under dst_xy."""
    ws, wd = BRADFORD @ _xy_to_XYZ(src_xy), BRADFORD @ _xy_to_XYZ(dst_xy)
    return np.linalg.inv(BRADFORD) @ np.diag(wd / ws) @ BRADFORD


def unwhitebalance_xyz(XYZ, awb_cct):
    """Undo the camera AWB: image white (D65) -> Planckian(awb_cct). Returns XYZ in 'scene' chromaticity."""
    M = adapt_matrix(D65_XY, planck_xy(awb_cct))
    return np.asarray(XYZ) @ M.T


def mired(T):
    return 1e6 / T
