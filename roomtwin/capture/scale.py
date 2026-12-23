"""How many metres is one reconstruction unit? Several opinions, each with its uncertainty, and their combination.

Photos alone never tell the size of a room. The opinions ("hints"), as (metres per unit, relative 1-sigma):

  MASt3R     the network that aligns the photos was trained on metres; its raw depth against the aligned depth
  MoGe-2     a second network that guesses metric depth from single photos
  ceiling    most ceilings are 2.5 to 3.0 m high, old buildings have more, attics and cellars less
  door       most doors are 2.0 to 2.2 m high (needs the door's top and bottom, from the answers)
  desk       most desks are 0.70 to 0.78 m high; same source. A raised standing desk contradicts the rest and is left out
  known      a length the owner measured, or an object of known size: replaces all guesses and is checked against them

Opinions of one kind err together: the two networks learned from similar data, and a room with a high ceiling usually has high doors too.
So each kind counts as correlated (0.5), and three guesses about ordinary rooms are not three independent measurements.

The sigmas come from what exists in homes (ceiling, door, desk) and from four rooms with a known size (the networks): docs/capture.md. That is
little, so the printed range is two sigmas wide, meant to hold 9 times out of 10 (Student's t for four rooms, not 1.64 as for many).
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

SIGMA = {"MASt3R": 0.08, "MoGe-2": 0.07, "ceiling": 0.10, "door": 0.05, "desk": 0.05}
KINDS = ({"MASt3R", "MoGe-2"}, {"ceiling", "door", "desk"})      # opinions that err together
SAME_ORIGIN = 0.5                 # and how much: correlation of their errors
CEILING_M, DOOR_M, DESK_M = 2.75, 2.08, 0.74
KNOWN_SIGMA = 0.01                # an object of known size, all its corners marked
END_CM = 2.0                      # how well we find the same two ends in the photos that the owner held the tape to
RANGE = 2.0                       # sigmas in the range we print
LEAST = 0.025                     # without a measured length never surer than this: guesses can share an error nobody thought of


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


def _mean(hs):
    """Weighted mean of the logs with correlated errors, its sigma (larger when the hints contradict each other), and how much they do."""
    x = np.log([h.metres_per_unit for h in hs]); s = np.array([h.sigma for h in hs])
    rho = np.array([[1. if i is j else SAME_ORIGIN if any({i.name, j.name} <= k for k in KINDS) else 0. for j in hs] for i in hs])
    W = np.linalg.inv(rho * np.outer(s, s))
    var = 1 / W.sum(); m = var * (W @ x).sum()
    chi = np.sqrt((x - m) @ W @ (x - m) / max(len(hs) - 1, 1))
    return float(np.exp(m)), float(np.sqrt(var) * max(1, chi))


def _stranger(hs):
    """The guess that fits the others least, when it is over 2.5 sigmas off: a standing desk, a loft. Needs three others to outvote it."""
    if len(hs) < 4:
        return None
    off = []
    for h in hs:
        m, s = _mean([o for o in hs if o is not h]); off.append(abs(np.log(h.metres_per_unit / m)) / np.hypot(s, h.sigma))
    return hs[int(np.argmax(off))] if max(off) > 2.5 else None


def combine(hints):
    """-> dict(metres_per_unit, sigma, hints, source, guess, warning). A known length decides alone, the guesses only check it."""
    if not hints:
        raise ValueError("no scale hint at all")
    known, guess = ([h for h in hints if h.name.startswith("known") == k] for k in (True, False))
    out, warn = dict(hints=[asdict(h) for h in hints]), []
    while odd := _stranger(guess):
        guess = [h for h in guess if h is not odd]; out.setdefault("left_out", []).append(odd.name)
    if guess:
        k, s = _mean(guess); s = max(s, LEAST)
        out["guess"] = dict(metres_per_unit=k, sigma=s)
    if known:
        if guess and abs(np.log(_mean(known)[0] / k)) > 3 * s:
            warn.append(f"the known length says {100 * (_mean(known)[0] / k - 1):+.0f} % against all other hints. Check the number, its unit, and that the right two points were measured.")
        k, s = _mean(known)
        out["known_vs_guess_pct"] = (k / out["guess"]["metres_per_unit"] - 1) * 100 if guess else None
        for i, a in enumerate(known):
            for b in known[i + 1:]:
                d = a.metres_per_unit / b.metres_per_unit - 1
                if abs(d) > 2.5 * np.hypot(a.sigma, b.sigma):
                    warn.append(f"the known lengths \"{a.name[6:]}\" and \"{b.name[6:]}\" contradict each other by {abs(100 * d):.0f} %: one of them is wrong. "
                                f"Measure again, or take one back:  roomtwin scale <room> --forget \"{b.name[6:]}\"")
    out.update(metres_per_unit=k, sigma=s, source=("measured: " if known else "guessed from ") + ", ".join(h.name.removeprefix("known ") for h in known or guess))
    if warn:
        out["warning"] = " ".join(warn)
    return out


def is_known(c):
    return any(h["name"].startswith("known") for h in c["hints"])


def percent(e):
    return f"{100 * e:.0f} %" if e >= .02 else f"{100 * e:.1f} %"


def expected(c):
    """The honest error in one sentence."""
    e = RANGE * c["sigma"]
    return (f"within +-{percent(e)}, 9 times out of 10: what measures 1.20 m here is really {1.2 * (1 - e):.2f} to {1.2 * (1 + e):.2f} m. "
            "Proportions are much better than that")


def describe(c, ask=True):
    """The result in plain words. ask: say how a measured length would help."""
    lines = []
    for h in c["hints"]:
        lines.append(f"  {h['name']:<22} {100 * (h['metres_per_unit'] / c['metres_per_unit'] - 1):+5.1f} % against the result, "
                     f"trusted to {100 * h['sigma']:.0f} %   {h['note']}" + ("   LEFT OUT, contradicts all others" if h["name"] in c.get("left_out", []) else ""))
    lines.append(f"  -> sizes are {c['source']}; {expected(c)}.")
    if c.get("warning"):
        lines.append("  WARNING: " + c["warning"])
    elif ask and not is_known(c):
        lines.append("  One length measured with a tape brings this to about +-2 %:  roomtwin scale <room> --known \"ceiling=2.60\"  (or \"desk width=1.20\")")
    return "\n".join(lines)


SAME_NAME = {"ceiling height": "ceiling", "room height": "ceiling", "height": "ceiling", "longest wall": "room length", "length": "room length", "width": "room width"}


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
    what = " ".join(what.lower().replace("_", " ").split())
    return SAME_NAME.get(what, what), m
