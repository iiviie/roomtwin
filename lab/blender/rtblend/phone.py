"""Phone lenses as Blender cameras. Works in 35 mm-equivalent millimetres, because that is what phones print.

Phones quote the equivalent focal length for the DIAGONAL of the 4:3 photo (checked: fx of a real 5712x4284 photo gives
26.0 mm on the 43.27 mm diagonal). A 4:3 frame with that diagonal is 34.61 x 25.96 mm, so:
    lens = 26, sensor_width = 34.61, sensor_fit = 'AUTO'   -> exactly the phone's photo, landscape or portrait.
16:9 video keeps the long side of the sensor and then loses a stabilisation margin: sensor_width = 34.61 / crop.
'AUTO' puts sensor_width on the longer image side, so the same camera works for 16:9 and 9:16.
"""
import math

DIAG = math.hypot(36, 24)
LONG_43 = DIAG * 4 / 5        # 34.61 mm
# real_mm = physical focal length (EXIF FocalLength), only used for the depth-of-field equivalent
LENSES = {
    "0.5x": dict(label="0.5x ultra wide", mm=14, f=2.2, real_mm=2.22),   # Apple says 13; iPhone 16 EXIF says 14
    "1x": dict(label="1x main", mm=26, f=1.6, real_mm=5.96),
    "2x": dict(label="2x main crop", mm=52, f=1.6, real_mm=5.96),
    "front": dict(label="selfie", mm=23, f=1.9, real_mm=2.69),
}
VIDEO_CROP = {"photo": 1.0, "video": 1.10, "action": 1.45}   # ASSUMED; measure yours with video_crop() below
ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "4:3": (1600, 1200), "3:4": (1200, 1600), "1:1": (1080, 1080), "4:5": (1080, 1350)}


def fstop_equiv(lens):
    """The full-frame f-number with the same blur and the same framing (Blender's DoF uses lens / fstop)."""
    L = LENSES[lens]; return L["f"] * L["mm"] / L["real_mm"]


def sensor_width(mode="video", aspect="16:9", crop=None):
    c = VIDEO_CROP[mode] if crop is None else crop
    w, h = ASPECTS[aspect]; r = max(w, h) / min(w, h)
    long43 = LONG_43 if r >= 4 / 3 else LONG_43 * 3 / 4 * r      # squarer than 4:3: the short side is the limit
    return long43 / c


def hfov_deg(lens, mode="video", aspect="16:9", crop=None):
    return math.degrees(2 * math.atan(sensor_width(mode, aspect, crop) / 2 / LENSES[lens]["mm"]))


def video_crop(width_seen_m, distance_m, lens="1x"):
    """Measure the crop once: film a tape measure on the wall from `distance_m`, read how many metres fit across the
    long side of the video frame, get the crop factor to put in VIDEO_CROP."""
    return LONG_43 / LENSES[lens]["mm"] * distance_m / width_seen_m


def apply(cam, lens="1x", mode="video", aspect="16:9", crop=None):
    L = LENSES[lens]
    cam.type = "PERSP"; cam.sensor_fit = "AUTO"; cam.lens_unit = "MILLIMETERS"
    cam.sensor_width = sensor_width(mode, aspect, crop); cam.lens = L["mm"]
    cam.dof.aperture_fstop = fstop_equiv(lens)
    cam.clip_start = 0.05; cam.clip_end = 50
    cam["rt_lens"] = lens; cam["rt_mode"] = mode; cam["rt_aspect"] = aspect


def apply_aspect(scene, aspect, long_side=1920):
    w, h = ASPECTS[aspect]; k = long_side / max(w, h)
    scene.render.resolution_x, scene.render.resolution_y = round(w * k / 2) * 2, round(h * k / 2) * 2
    scene.render.resolution_percentage = 100
