"""Photometric units for Blender 5.2 (pure Python; no bpy). See tests/blend/check_light_units.py for the measurements.

Measured (EEVEE and Cycles agree): Blender's light "power" P is radiant watts and scene-linear 1.0 = 1 W/(m^2 sr):
  point / spot   intensity I = P / (4 pi)      -> irradiance at d: P / (4 pi d^2)
  area (any shape) radiance L = P / (pi A)     -> on axis at d >> size: P / (pi d^2)
So a photometric scene only needs ONE number: how many lumens one Blender watt stands for. That is a free choice as long
as the exposure uses the same one. LM_PER_W = 22.2 makes `View > Exposure = 5 - EV100`, so a lamp-lit room (EV100 ~ 5)
sits at exposure 0, which is where EEVEE's light threshold, Cycles' clamps and the denoiser defaults are tuned.
"""
import math

LM_PER_W = 2 ** 5 / (100 * 0.18 / 12.5)   # 22.22 lm per Blender watt <=> scene-linear 1.0 = 22.22 cd/m^2


def watts(lumens):
    """Blender light power for a source that emits `lumens` in total (point, spot-without-cone-loss, area)."""
    return lumens / LM_PER_W


def lumens(watts_):
    return watts_ * LM_PER_W


def radiance(nits):
    """Emission strength for a screen / lamp diffuser / sky of `nits` cd/m^2."""
    return nits / LM_PER_W


def lumens_from_candela(cd, beam_deg=None):
    """A lamp quoted in candela on axis. beam_deg None: isotropic; otherwise a uniform cone of that full angle."""
    return cd * (4 * math.pi if beam_deg is None else 2 * math.pi * (1 - math.cos(math.radians(beam_deg) / 2)))


def lumens_from_lux(lux, distance_m):
    """LED panels / ring lights are sold as "x lux at y m": treat them as a flat Lambertian emitter seen on axis."""
    return math.pi * lux * distance_m ** 2


def spot_watts(lumens_in_beam, spot_deg):
    """Blender spots mask a 4-pi point light, so the power has to be scaled up to put `lumens_in_beam` in the cone."""
    return watts(lumens_in_beam) * 2 / (1 - math.cos(math.radians(spot_deg) / 2))


def ev100(shutter_s, f_number, iso):
    return math.log2(f_number ** 2 / shutter_s) - math.log2(iso / 100)


def exposure(ev100_):
    """`scene.view_settings.exposure` that reproduces a camera set to ev100 (18% grey metering, K = 12.5)."""
    return 5.0 - ev100_


def auto_exposure(mean_linear, target=0.18):
    """Exposure (stops) that puts a measured scene-linear mean at mid grey, like a phone's auto exposure."""
    return math.log2(target / max(mean_linear, 1e-9))
