"""Plain words for light: what is wrong, what is good, what changed, what to do. Every number in a sentence is a computed one."""
import math
import numpy as np
from .score import WEIGHTS


def num(x):
    """Two digits are enough for a person: 1234 -> 1200, 0.347 -> 0.35"""
    if x == 0 or not math.isfinite(x):
        return "0"
    r = round(x, 1 - int(math.floor(math.log10(abs(x))))); return "%d" % r if abs(r) >= 10 else "%g" % r


def times(ev):
    return num(2 ** abs(ev))


NAMES = {"tube": "tube light", "ring": "ring light", "lamp": "lamp", "pendant": "ceiling light", "panel": "light panel", "fairy": "fairy lights"}


def the(o):
    """'the desk lamp', 'the window', for an entry of room.json"""
    n = o.get("label", "window") if o["kind"] == "window" else o.get("name") or NAMES.get(o["kind"], o["id"].replace("_", " "))
    return n if n.lower().startswith(("the ", "your ")) else "the " + (n if n[1:2].isupper() else n[0].lower() + n[1:])         # "LED panel" stays as it is


def hue(cct):
    return "orange" if cct < 3300 else "yellowish" if cct < 4300 else "white" if cct < 6000 else "bluish"


def cap(s):
    return s[0].upper() + s[1:]


def both(names):
    names = list(dict.fromkeys(names)); return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else ""


def side(az):
    return "left" if az > 0 else "right"


def where(az, el=0.):
    """The direction a light comes from, for the person sitting there (az > 0 = their left)."""
    a = abs(az); s = side(az)
    t = "from straight in front of you" if a < 12 else f"from in front, a little to your {s}" if a < 35 else f"from in front and to your {s}" if a < 65 else \
        f"from your {s}" if a < 110 else f"from behind, on your {s}" if a < 150 else "from behind you"
    return t + (", high up" if el > 48 else ", from below" if el < -5 else "")


def aside(az):
    """A direction as degrees to one side, and as an hour on a clock the person sits in the middle of, facing 12."""
    if abs(az) < 17:
        return "straight in front of you" if abs(az) < 6 else f"almost straight in front of you, {round(abs(az))} degrees to your {side(az)}"
    h = (-az / 30) % 12; n = round(h); f = lambda k: "%d" % ((k - 1) % 12 + 1)
    return f"{round(abs(az))} degrees to your {side(az)} (" + (f"{f(n)} o'clock" if abs(h - n) < .3 else f"between {f(math.floor(h))} and {f(math.floor(h) + 1)} o'clock") + " if you face 12)"


def iso(x):
    return "its limit" if x > 12000 else "ISO " + (num(x) if x >= 50 else "50")


def grain(x):
    return "dark and very grainy" if x > 6000 else "grainy" if x > 640 else "a little grainy" if x > 320 else "slightly soft in the dark parts"


# ------------------------------------------------------------------------------------------------ one set-up

def _pick(m, s, j):
    return {k: float(v[j]) for k, v in m.items()}, {k: float(v[j]) for k, v in s.items()}


def _lamps(S, W, j, entries):
    """Who does what on the face: [(share of the light, entry, side of the face it lights)], strongest first; who burns out in the picture."""
    if entries is None:
        return [], []
    w = np.atleast_2d(W)[j]; lux = w * S["face"][:, [0, 1, 2, 3, 4, 5, 6]].mean(1); t = max(lux.sum(), 1e-9)
    lit = sorted(((v / t, e, m) for v, e, m in zip(lux, entries, S["mired"]) if v > 0), key=lambda q: -q[0])
    limit = 1.6 / np.pi * lux.sum() / .737; burnt = [e for e, a, L, x in zip(entries, S["inframe"], S["Lsrc"], w) if a * 100 > .05 and L * x > limit]
    return lit, burnt


def faults(s, m, j=0, S=None, W=None, entries=None, below=.75):
    """One sentence for every term under `below`, worst first."""
    g, q = _pick(m, s, j)
    if g["lux"] < 1:
        return ["It is dark: no lamp lights your face."]
    lit, burnt = _lamps(S, W, j, entries); key = cap(the(lit[0][1])) if lit else "The main light"; a = abs(g["az"])
    if a > 100:
        way = "Most of the light comes from behind you, so your face is in shadow."
    elif g["el"] > 45:
        way = f"The light comes from high above ({num(g['el'])} degrees up). That puts shadows under your eyes, nose and chin."
    elif g["el"] < 5 and a < 65:
        way = "The light comes from below or from desk height, like a torch under the chin."
    else:
        way = f"The light comes from too far to your {side(g['az'])} ({num(a)} degrees), so the other half of your face drops away."
    mix = "Two colours of light mix on your face, so one part of it looks orange next to the other."
    if len(lit) > 1:
        warm = min(lit, key=lambda q: 1e6 / q[2] if q[0] > .04 else 1e9); cool = max(lit, key=lambda q: 1e6 / q[2] if q[0] > .04 else 0)
        if warm[1] is not cool[1]:
            mix = f"Two colours of light mix on your face: {the(warm[1])} is {hue(1e6 / warm[2])}, {the(cool[1])} is {hue(1e6 / cool[2])}. One part of your face looks {'orange' if warm[2] - cool[2] > 60 else 'warmer'} next to the other."
    say = {
        "level": f"Your face gets {'only ' if g['lux'] < 100 else ''}{num(g['lux'])} lux. The phone goes to {iso(g['iso'])} and the picture gets {grain(g['iso'])}.",
        "direction": way,
        "eyes": f"Your eyes sit in shadow: they get {num(100 * g['eye'])}% of the light on your forehead" + (f", the darker one {num(100 * g['eye_dark'])}%." if g["eye_dark"] < .3 else "."),
        "ratio": "Your face looks flat: both sides get the same light." if g["ratio_ev"] < 1 else f"One side of your face is {times(g['ratio_ev'])} times darker than the other.",
        "background": "Your own shadow falls on what is behind you, with a clear edge. Move the light further to the side or stand further from the wall." if g.get("cast", 0) > max(.03, g.get("hot", 0)) and g["bg_ev"] < .8 else f"A part of the wall behind you is lit brighter than your face, so eyes go there first." if g.get("hot", 0) > .06 and g["bg_ev"] < .4 else f"What is behind you is {times(g['bg_ev'])} times brighter than your face, so eyes go there first." if g["bg_ev"] > 0 else f"What is behind you is {times(g['bg_ev'])} times darker than your face, so you float in a black picture.",
        "clipping": f"{cap(both([the(e) for e in burnt])) if burnt else 'A lit patch of wall'} {'are' if len(burnt) > 1 or both([the(e) for e in burnt]).endswith('s') else 'is'} in the picture and pure white: {num(100 * g['clip'])}% of it is burnt out.",
        "softness": f"{key} looks small from where you sit, so shadows on your face have hard edges.",
        "separation": "Your hair is about as bright as what is behind it, so your outline gets lost.",
        "colour": mix}
    return [say[k] for k in sorted(q, key=lambda k: q[k] ** WEIGHTS[k]) if q[k] < below][:4]


def strengths(s, m, j=0, top=3):
    """What already works, most important first."""
    g, q = _pick(m, s, j); r = 2 ** g["ratio_ev"]
    if q["direction"] < .3 or q["level"] < .4:                          # a face in the dark has no good sides worth naming
        return []
    say = {"level": f"Enough light on your face: {num(g['lux'])} lux, {iso(g['iso'])}, so a clean picture.",
           "direction": f"The light comes {where(g['az'], g['el'])}{', a bit above your eyes' if 12 < g['el'] <= 48 else ''}. That gives a face shape.",
           "eyes": "Your eyes are well lit.",
           "ratio": f"One side of your face is a little darker than the other ({r:.1f} to 1). That gives it shape." if r > 1.3 else "Both sides of your face get nearly the same light.",
           "background": f"What is behind you is {times(g['bg_ev'])} times darker than your face, so people look at you." if g["bg_ev"] < -.2 else "What is behind you is about as bright as your face.",
           "softness": "The light is soft: no hard shadow edges."}
    return [say[k] for k in sorted(say, key=lambda k: -WEIGHTS[k]) if q[k] >= .93][:top]


# ------------------------------------------------------------------------------------------------ from one set-up to a better one

def gains(a, b, top=3):
    """Why set-up b beats set-up a. a, b = (terms, measures, _lamps) of one mix each. -> (reasons, price or None)"""
    (s0, m0), (s1, m1) = a, b; w = {k: WEIGHTS[k] * (math.log(max(s1[k], .02)) - math.log(max(s0[k], .02))) for k in WEIGHTS}; up = sum(v for v in w.values() if v > 0)
    L0, L1 = m0["lux"], m1["lux"]
    if L0 < 1:
        return [f"Before, your face was in the dark. Now it gets {num(L1)} lux and the phone can work at {iso(m1['iso'])}."], None
    level = f"Your face gets {num(L1 / L0)} times more light: {num(L0)} → {num(L1)} lux. The phone goes from {iso(m0['iso'])} to {iso(m1['iso'])}: less grain."
    b0, b1 = m0["bg_ev"], m1["bg_ev"]; rel = lambda e: "about as bright as" if abs(e) < .2 else f"{times(e)} times {'brighter' if e > 0 else 'darker'} than"
    say = {"level": level if L1 / L0 > 1.15 else None,
           "direction": f"The light now comes {where(m1['az'], m1['el'])}. Before, it came {where(m0['az'], m0['el'])}." if where(m0["az"], m0["el"]) != where(m1["az"], m1["el"]) else
                        f"The light now comes from a better height ({num(m1['el'])} degrees up instead of {num(m0['el'])})." if abs(m1["el"] - m0["el"]) > 4 else None,
           "eyes": f"The eye on the dark side is no longer in shadow: it gets {num(100 * m1['eye_dark'])}% of the light on your forehead instead of {num(100 * m0['eye_dark'])}%." if m0["eye_dark"] < .3 else
                   f"Your eyes get {num(100 * m1['eye'])}% of the light on your forehead instead of {num(100 * m0['eye'])}%.",
           "ratio": f"The dark side of your face is now {times(m1['ratio_ev'])} times darker than the bright side, instead of {times(m0['ratio_ev'])}." if m0["ratio_ev"] > 1 else
                    f"One side of your face is now a little darker than the other ({2 ** m1['ratio_ev']:.1f} to 1), so it looks less flat.",
           "background": "Your own shadow no longer shows on what is behind you." if m0.get("cast", 0) > .03 and m1.get("cast", 0) < .4 * m0["cast"] else f"What is behind you was {rel(b0)} your face. Now it is {rel(b1)} it{', so people look at you' if b1 < -.2 else ''}." if rel(b0) != rel(b1) else None,
           "clipping": "Nothing in the picture is burnt out any more." if m1["clip"] < .001 else f"The burnt-out part of the picture shrinks from {num(100 * m0['clip'])}% to {num(100 * m1['clip'])}%.",
           "softness": f"Shadows on your face get softer: seen from your face the light is {num(m1['delta'] / max(m0['delta'], .1))} times wider." if m1["delta"] > 1.15 * m0["delta"] else "Shadows on your face get softer: more of the light comes back from walls and big surfaces.",
           "separation": "Your hair stands out better from what is behind it.",
           "colour": "Your face has one colour again, no orange half." if m1["dmired"] <= 25 else "The colours on your face are closer together."}
    good = [say[k] for k in sorted(w, key=lambda k: -w[k]) if w[k] > .1 * up and say[k]][:top]
    worst = min(w, key=w.get); bad = {
        "level": "there is less light on your face", "direction": f"the light comes {where(m1['az'], m1['el'])}", "eyes": "your eyes are a bit darker than your forehead",
        "ratio": f"one side of your face is {times(m1['ratio_ev'])} times darker than the other" if m1["ratio_ev"] > 1 else "your face looks a bit flatter", "background": "your shadow shows on what is behind you" if m1.get("cast", 0) > max(.03, m0.get("cast", 0)) else "a part of what is behind you is lit brighter than your face" if m1.get("hot", 0) > .02 and b1 < 0 else f"what is behind you is {rel(b1)} your face",
        "clipping": f"{num(100 * m1['clip'])}% of the picture is burnt out", "softness": "shadows have harder edges", "separation": "your hair stands out less", "colour": "the colours on your face differ a little more"}[worst]
    return good, f"The price: {bad}." if s0[worst] - s1[worst] > .12 else None
