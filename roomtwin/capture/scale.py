"""How many metres is one reconstruction unit? Several independent opinions, each with its uncertainty, and their combination.

Photos alone never tell the size of a room. The opinions ("hints"), as (metres per unit, relative 1-sigma):

  MASt3R     the network that aligns the photos was trained on metres; its raw depth against the aligned depth
  MoGe-2     a second network that guesses metric depth from single photos
  ceiling    rooms are 2.4 to 3.0 m high
  door       doors are 2.0 to 2.1 m high (needs the door's top and bottom: from the answers, or an open door)
  desk       desks are 0.70 to 0.78 m high (the office standard is 0.74 +- 0.02); same source
  known      a length the owner measured, or an object of known size: replaces all guesses and is checked against them

The two networks are wrong in the same direction more often than not (similar training data), so they count as correlated.
The sigmas are set from two rooms only (room1, the invented demo room): see docs/capture.md for the measured errors.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

SIGMA = {"MASt3R": 0.07, "MoGe-2": 0.08, "ceiling": 0.065, "door": 0.02, "desk": 0.04}
SAME_ORIGIN = 0.5                 # correlation of the two networks' errors
CEILING_M, DOOR_M, DESK_M = 2.70, 2.04, 0.74
KNOWN_SIGMA = 0.01                # an object of known size, all its corners marked
END_CM = 2.0                      # how well we find the same two ends in the photos that the owner held the tape to


def known_sigma(metres):
    """A measured length is as good as its ends: the longer the better. On the demo room four such lengths were 0.5 to 1.7 % off."""
    return float(np.hypot(.005, END_CM / 100 / metres))


@dataclass
class Hint:
    name: str
    metres_per_unit: float
    sigma: float                  # relative
    note: str = ""


def network_hints(rec, recon_meta, mono_npz=None, trust=1.5):
    """MASt3R's and MoGe-2's own metres against the aligned reconstruction, median over the photos."""
    out = []
    per = [v for v in recon_meta.get("raw_scale", {}).get("network_metres_per_unit_per_view") or [] if v]
    if not per:                                       # recon.npz of room1 is older: only medians per photo were kept
        q = recon_meta.get("raw_scale", {})
        per = [n / g for n, g in zip(q.get("network_pairwise_median_depth_per_view", []), q.get("ga_dense_median_depth_per_view", [])) if n and g]
    if per:
        out.append(Hint("MASt3R", float(np.median(per)), SIGMA["MASt3R"], f"photos differ by {_spread(per):.0%}"))
    if mono_npz is not None:
        r, own = [], []
        with np.load(mono_npz) as z:
            for n in map(str, rec["names"]):
                D, C = rec[f"depth_{n}"], rec[f"conf_{n}"]
                size = (D.shape[1], D.shape[0])
                for key, to in (("depth_exif", r), ("depth", own)):
                    M = cv2.resize(z[f"{key}_{n}"], size, interpolation=cv2.INTER_NEAREST)
                    ok = (C > trust) & (D > 0) & (M > 0)
                    if ok.sum() > 500:
                        to.append(float(np.median(M[ok] / D[ok])))
        if r:
            # run with the true lens MoGe came out 10 % large on room1, with its own guess of the lens 3 % small
            both = np.sqrt(np.median(r) * np.median(own))
            out.append(Hint("MoGe-2", float(both), SIGMA["MoGe-2"],
                            f"true lens {np.median(r):.3f}, own lens {np.median(own):.3f}, photos differ by {_spread(r):.0%}"))
    return out


def _spread(v):
    return float(np.std(np.log(v)))


def height_hint(name, units, metres, sigma, note=""):
    return Hint(name, metres / units, sigma, note)


def combine(hints):
    """-> dict(metres_per_unit, sigma, hints). Weighted mean of the logs with correlated network errors; when the hints
    disagree by more than their sigmas say, the uncertainty grows accordingly. A known length decides alone."""
    known = [h for h in hints if h.name.startswith("known")]
    guess = [h for h in hints if not h.name.startswith("known")]

    def mean(hs):
        x = np.log([h.metres_per_unit for h in hs]); s = np.array([h.sigma for h in hs])
        rho = np.array([[1. if i is j else SAME_ORIGIN if {i.name, j.name} == {"MASt3R", "MoGe-2"} else 0. for j in hs] for i in hs])
        W = np.linalg.inv(rho * np.outer(s, s))
        var = 1 / W.sum(); m = var * (W @ x).sum()
        chi = np.sqrt((x - m) @ W @ (x - m) / max(len(hs) - 1, 1))
        return float(np.exp(m)), float(np.sqrt(var) * max(1, chi))
    out = dict(hints=[asdict(h) for h in hints])
    if guess:
        k, s = mean(guess)
        out["guess"] = dict(metres_per_unit=k, sigma=s)
    if known:
        k, s = mean(known)
        out["known_vs_guess_pct"] = (k / out["guess"]["metres_per_unit"] - 1) * 100 if guess else None
        if guess and abs(np.log(k / out["guess"]["metres_per_unit"])) > 3 * out["guess"]["sigma"]:
            out["warning"] = (f"the known length says {100 * (k / out['guess']['metres_per_unit'] - 1):+.0f} % against all other hints. "
                              "Check the number, its unit, and that the right two points were measured.")
    if not hints:
        raise ValueError("no scale hint at all")
    out.update(metres_per_unit=k, sigma=s, source="known length" if known else "guessed from " + ", ".join(h.name for h in guess))
    return out


def percent(e):
    return f"{100 * e:.0f} %" if e >= .02 else f"{100 * e:.1f} %"


def describe(c):
    """The result in plain words."""
    lines = []
    for h in c["hints"]:
        lines.append(f"  {h['name']:<22} {100 * (h['metres_per_unit'] / c['metres_per_unit'] - 1):+5.1f} % against the result, "
                     f"trusted to {100 * h['sigma']:.0f} %   {h['note']}")
    e = c["sigma"]
    lines.append(f"  -> sizes are {c['source']}, expected error about {percent(e)} (a 1.20 m desk could really be "
                 f"{1.2 * (1 - e):.2f} to {1.2 * (1 + e):.2f} m; proportions are much better than that)")
    if c.get("warning"):
        lines.append("  WARNING: " + c["warning"])
    elif not c["source"].startswith("known"):
        lines.append("  One measured length removes most of it:  roomtwin scale <room> --known \"ceiling=2.60\"  (or \"desk width=1.20\")")
    return "\n".join(lines)


def parse_known(text):
    """"desk width=1.22" / "ceiling = 2.6 m" / "wall 2=340 cm" -> (what, metres)"""
    if "=" not in text:
        raise SystemExit(f"--known {text!r}: write it as  \"desk width=1.22\"  (metres)")
    what, v = text.rsplit("=", 1)
    v = v.strip().lower().replace(",", ".")
    for unit, k in (("mm", .001), ("cm", .01), ("m", 1.)):
        if v.endswith(unit):
            v = v[:-len(unit)]; break
    else:
        k = 1.
    try:
        m = float(v) * k
    except ValueError:
        raise SystemExit(f"--known {text!r}: {v!r} is not a number")
    if not 0.02 < m < 30:
        raise SystemExit(f"--known {text!r}: {m} m is not a length inside a room. Metres are expected (or write cm).")
    return " ".join(what.lower().replace("_", " ").split()), m
