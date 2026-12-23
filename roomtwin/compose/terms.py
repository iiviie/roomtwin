"""The frame score: what each term wants, how much it weighs, and what to say about it. docs/research/composition-math.md has the
evidence for every number; docs/compose.md lists what changed since.

One view is first turned into RAW measurements (one number per term, by view.py in numpy or fast.py in numba). Everything after
that, raw -> 0..1 -> total, is the code in this file and nothing else, so a shot cannot be ranked by one score and explained by
another. The first ARITH terms need no picture, which gives the search an upper bound before anything is drawn.
"""
import math
import numpy as np
from ._jit import jit

NAMES = ("size", "eyeline", "place_x", "lookroom", "distance", "elevation", "stretch", "verticals", "crop", "facing",
         "clear", "front", "separation", "gap", "merger", "clutter_ring", "clutter", "rivals", "balance", "light", "tidy", "setting", "lamps", "layers", "lines", "frame_in", "third", "calm")
SIZE, EYELINE, PLACE_X, LOOKROOM, DISTANCE, ELEVATION, STRETCH, VERTICALS, CROP, FACING, CLEAR, FRONT, SEPARATION, GAP, MERGER, CLUTTER_RING, CLUTTER, RIVALS, BALANCE, LIGHT, TIDY, \
    SETTING, LAMPS, LAYERS, LINES, FRAME_IN, THIRD, CALM = range(28)
NT, ARITH, IDEA0 = 28, 10, 21                      # 0..9 need no picture, 10..20 are faults a picture can have, 21..27 are ideas that can carry it
SHOTS = ("CU", "MCU", "MS", "WS", "BROLL")        # BROLL: no person; the "head" is then the whole hero object
BROLL = 4
#                        head (or hero) height / frame height: low edge, plateau, high edge
SHOT = np.array([(.36, .42, .58, .72), (.21, .26, .36, .44), (.13, .165, .235, .29), (.05, .075, .125, .17), (.18, .34, .66, .90)])
#                        eye height (hero centre) below the top edge
EYES = np.array([(.22, .34, .42, .62), (.13, .28, .39, .62), (.10, .27, .39, .62), (.08, .24, .38, .62), (.22, .42, .62, .80)])
WEIGHTS = np.array([     # size eye  plcx look dist elev strc vert crop face clr  frnt sep  gap  merg ring clut rivl bal  lght tidy
    (.08, .12, .10, .05, .12, .09, .03, .01, .00, .08, .05, .04, .12, .03, .10, .08, .02, .03, .02, .03, .04),
    (.08, .12, .10, .05, .10, .08, .03, .04, .00, .08, .06, .04, .11, .06, .09, .07, .04, .04, .02, .03, .06),
    (.08, .10, .08, .04, .04, .05, .03, .07, .05, .07, .06, .05, .10, .07, .07, .05, .07, .06, .03, .03, .07),
    (.08, .05, .06, .03, .04, .04, .02, .12, .07, .06, .05, .05, .10, .05, .05, .03, .09, .06, .05, .03, .08),
    (.12, .08, .12, .00, .00, .08, .04, .10, .00, .00, .16, .05, .10, .00, .00, .00, .08, .10, .04, .03, .06)])
WEIGHTS = np.hstack([WEIGHTS, np.zeros((5, NT - IDEA0))])
REST = np.array([.0, .07, .13, .26, .06])          # weight that always counts as good: the ideas once were terms like the others, and without their share every fault would cost more than the checks were made with
# How far one idea alone carries a picture (0..1). A frame without a fault is only correct; one good idea makes it worth looking at, and a second one adds less than the first:
# interest = 1 - product of (1 - worth x strength). docs/compose.md says what is known about each: the setting is measured (people rate shelves and plants behind a speaker higher), the
# frame in a frame, layers and small lamps are the craft's word, being centred before something calm is safe but never exciting.
IDEA = np.array([        # sett lamp layr line fram thrd calm
    (.35, .30, .00, .00, .20, .15, .45),
    (.50, .50, .25, .20, .45, .25, .30),
    (.45, .50, .40, .30, .45, .25, .20),
    (.40, .45, .50, .45, .50, .20, .15),
    (.30, .60, .45, .35, .00, .20, .35)])
STAKE = .18                                        # what a picture without any idea loses at most. It has to stay below what a clear fault costs (tests/compose/test_sanity.py: every faultless frame beats every faulty one)
FULL = .85                                         # interest from which on more ideas add nothing: two strong ones
CRITICAL = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1] + [0] * (NT - IDEA0), bool) & (WEIGHTS >= .03)       # one of these being bad sinks the shot
CRITICAL[3, VERTICALS] = True                      # a wide shot is about the room: walls that fall over ruin it
# how good a term usually is in a decent shot: a reason that is true of every shot says nothing about this one
USUAL = dict(size=.9, eyeline=.95, place_x=.95, lookroom=.8, distance=.93, elevation=.95, stretch=.95, verticals=.75, crop=.95, facing=.97, clear=.95, front=.95, separation=.93, gap=.75, merger=.75, clutter_ring=.9,
             clutter=.75, rivals=.85, balance=.75, light=.98, tidy=.95, setting=.35, lamps=.15, layers=.4, lines=.4, frame_in=.1, third=.2, calm=.3)

(HIDDEN, EDGE_SIDE, EDGE_TOP, EDGE_BOTTOM, WRONG_SIZE, TOO_CLOSE, ROLLED, STEEP, FOREGROUND, BACK) = (1 << i for i in range(10))
REASONS = {HIDDEN: "something blocks {the face}", EDGE_SIDE: "{the head} leaves the frame at the side", EDGE_TOP: "the top of {the head} is cut off",
           EDGE_BOTTOM: "{the head} leaves the frame at the bottom", WRONG_SIZE: "{the head} has no usable size in the frame", TOO_CLOSE: "the phone is closer than 55 cm: nose and forehead balloon",
           ROLLED: "the phone is not level", STEEP: "extreme high or low angle", FOREGROUND: "something near the phone covers the frame", BACK: "the phone sees the back of {the head}"}


DARK = math.log2(5.), math.log2(60.)              # lux on the face: below the first a phone shows noise or nothing, from the second on this score leaves the light to roomtwin/light
TALL = .85                                         # an upright frame is narrow: people are framed this much smaller so that the shoulders fit


@jit
def trap(x, a, b, c, d):
    """0 below a, 1 from b to c, 0 above d, smooth in between."""
    lo = 1. if x >= b else 0. if x <= a else (x - a) / (b - a)
    hi = 1. if x <= c else 0. if x >= d else (d - x) / (d - c)
    t = min(lo, hi)
    return t * t * (3 - 2 * t)


@jit
def bell(x, lo, hi, soft):
    """1 inside [lo, hi], falling off as a gaussian outside."""
    d = lo - x if x < lo else x - hi if x > hi else 0.
    return math.exp(-.5 * (d / soft) ** 2)


@jit
def kind_of(h, allowed):
    """The shot size a head height counts as: the best fitting of the allowed ones, -1 when none fits."""
    best, col = 0., -1
    for k in range(4):
        if allowed[k] and SHOT[k, 0] <= h <= SHOT[k, 3]:
            t = trap(h, SHOT[k, 0], SHOT[k, 1], SHOT[k, 2], SHOT[k, 3]) + 1e-6
            if t > best:
                best, col = t, k
    return col


@jit
def grade(raw, col, tall, T, n):
    """raw measurements -> T[i] in 0..1 for the first n terms."""
    T[SIZE] = trap(raw[SIZE], SHOT[col, 0], SHOT[col, 1], SHOT[col, 2], SHOT[col, 3])
    T[EYELINE] = trap(raw[EYELINE] - (.02 if tall and col < BROLL else 0.), EYES[col, 0], EYES[col, 1], EYES[col, 2], EYES[col, 3])
    off = abs(raw[PLACE_X] - .5)
    if not tall: T[PLACE_X] = trap(off, -2., -1., .17, .31)
    elif col < 2: T[PLACE_X] = trap(off, -2., -1., .05, .18)                   # chest-up and closer: off centre by more than this and one shoulder is cut much more than the other
    else: T[PLACE_X] = trap(off, -2., -1., .10, .22)
    T[LOOKROOM] = trap(raw[LOOKROOM], .18, .52, .66, .84) if raw[LOOKROOM] >= 0 else 1.
    T[DISTANCE] = trap(raw[DISTANCE], .45, 1.15, 98., 99.)
    T[ELEVATION] = bell(raw[ELEVATION], -4., 10., 9.) if col < 3 else bell(raw[ELEVATION], -14., 8., 9.) if col == 3 else bell(raw[ELEVATION], -3., 28., 12.)
    T[STRETCH] = trap(raw[STRETCH], -2., -1., .05, .17)
    T[VERTICALS] = trap(raw[VERTICALS], -2., -1., 2., 9.) if col < 3 else .3 + .7 * trap(raw[VERTICALS], -2., -1., 2., 14.) if col == 3 else trap(raw[VERTICALS], -2., -1., 4., 24.)
    # where the lower edge cuts the legs, in metres above the floor of a 1.75 m person: feet or knees just cut off look like a mistake, the shin between them is
    # half a mistake. Below 0 the shoes are in, above .6 the cut is at the thigh or the lap
    c = raw[CROP]; T[CROP] = 1 - .75 * max(trap(c, -.08, .05, .23, .37), trap(c, .37, .46, .52, .64) if c < 9 else 0., .67 * trap(c, -.08, .05, .52, .64) if c < 9 else 0.)
    # degrees between the way the person faces and the phone. -1: looking away is wanted
    T[FACING] = trap(raw[FACING], -2., -1., 35., 80.) if col < 2 else trap(raw[FACING], -2., -1., 42., 100.)
    if n <= ARITH:
        return
    T[CLEAR] = trap(raw[CLEAR], -2., -1., .10, .55)
    T[FRONT] = trap(raw[FRONT], -2., -1., .02, .12)
    T[SEPARATION] = raw[SEPARATION]
    T[GAP] = .15 + .85 * trap(raw[GAP], .15, 1.3, 98., 99.)
    T[MERGER] = 1 - raw[MERGER]
    T[CLUTTER_RING] = trap(raw[CLUTTER_RING], -2., -1., .05, .20)
    c = raw[CLUTTER]
    T[CLUTTER] = .7 + .3 * trap(c, -1e-9, .012, 98., 99.) if c < .012 else trap(c, -2., -1., .06, .16)
    T[RIVALS] = trap(raw[RIVALS], -2., -1., .06, .60)
    T[BALANCE] = bell(raw[BALANCE], 0., 0., .12)
    T[LIGHT] = trap(math.log2(max(raw[LIGHT], .1)), DARK[0], DARK[1], 98., 99.)
    T[TIDY] = 1 - .85 * trap(raw[TIDY], .10, .9, 98., 99.)
    # ideas: how strong each is, 0 = not there
    T[SETTING] = raw[SETTING]; T[LAMPS] = raw[LAMPS]; T[FRAME_IN] = raw[FRAME_IN]
    T[LAYERS] = trap(raw[LAYERS], .60, .97, 98., 99.) * T[CLEAR] * T[FRONT] * (.35 + .65 * min(1., raw[SETTING] + raw[LAMPS]))      # depth needs somewhere to go: with a bare wall at the far end the thing in front only gets in the way. What stands before you is no layer. middle and far ground are nearly always there; the idea is that something near completes them
    T[LINES] = trap(raw[LINES], .10, .38, 98., 99.)
    T[THIRD] = raw[THIRD] * trap(off, .05, .10, .18, .26)                      # what balances you on the other side, and you off the middle
    T[CALM] = trap(off, -2., -1., .04, .11) * trap(raw[CLUTTER], -2., -1., .02, .06) * T[TIDY] * trap(raw[RIVALS], -2., -1., .04, .2)


@jit
def interest(T, col):
    """0..1: does an idea carry the picture? The strongest counts most, every further one adds less."""
    q = 1.
    for k in range(NT - IDEA0): q *= 1 - IDEA[col, k] * T[IDEA0 + k]
    return min(1., (1 - q) / FULL)


@jit
def total(T, raw, col, bound):
    """0..100: how free of faults the picture is, times what its ideas make of it. An idea counts only as far as no fault spoils it: nobody sees the
    fine lamp behind somebody whose head sprouts a pole. bound: count every term that needs a picture as perfect, which gives an upper limit."""
    s = w = REST[col]; worst = spoilt = 1.                  # spoilt leaves out three faults that come and go within a centimetre or half a degree: they cost enough as the worst term
    for i in range(IDEA0):
        wi = WEIGHTS[col, i]
        if wi == 0 or (i == LOOKROOM and raw[LOOKROOM] < 0):
            continue
        t = 1. if bound and i >= ARITH else T[i]
        s += wi * t; w += wi
        if CRITICAL[col, i]:
            worst = min(worst, t)
            if i != MERGER and i != CROP and i != PLACE_X: spoilt = min(spoilt, t)
    return 100 * (.7 * s / w + .3 * worst) * (1. if bound else 1 - STAKE * (1 - spoilt * interest(T, col)))


@jit
def arithmetic(raw, col, tall, crown_v, chin_v, head_u0, head_u1):
    """Reject bits that need no picture. head_u0, head_u1: left and right side of the head on screen."""
    hh = raw[SIZE]; bad = 0
    if head_u0 < .02 or head_u1 > .98: bad |= EDGE_SIDE
    if chin_v > .97: bad |= EDGE_BOTTOM
    if crown_v < (-.12 * hh if col == 0 else .015): bad |= EDGE_TOP
    if not SHOT[col, 0] <= hh <= SHOT[col, 3]: bad |= WRONG_SIZE
    if col < BROLL:
        if raw[DISTANCE] < .55: bad |= TOO_CLOSE
        if abs(raw[ELEVATION]) > 25: bad |= STEEP
        if raw[FACING] > 105: bad |= BACK          # that is a hidden face too
    elif raw[DISTANCE] < .25 or not -20 < raw[ELEVATION] < 60: bad |= STEEP
    return bad


# ------------------------------------------------------------------------------------------------ in words

def cm(x):
    return f"{5 * round(20 * abs(x))} cm" if abs(x) >= .1 else f"{max(1, round(100 * abs(x)))} cm"


def turn_words(r):
    """How to turn to the phone. looks > 0: the nose points to the right of the picture, which is the person's own left."""
    return f"turn about {5 * round(abs(r.get('looks', 0)) / 5)} degrees to your {'right' if r.get('looks', 0) > 0 else 'left'}"


def listed(names):
    """"desk lamp and the fairy lights and the ..." -> "the desk lamp, the fairy lights and the ..."."""
    L = ["the " + n for n in names.split(" and the ")]; return " and ".join([", ".join(L[:-1])] * (len(L) > 1) + L[-1:])


def many(name):
    """"the notes are", "the mattress is"."""
    return name.endswith("s") and not name.endswith("ss")


def _pct(x):
    return f"{100 * x:.0f}%"


# each entry: r = {name: raw value, plus extras}; the BAD ones always say what to do
GOOD = {
    "size": lambda r: "you are the right size in the frame for this kind of shot", "eyeline": lambda r: f"your eyes sit {_pct(r['eyeline'])} of the way down, about a third, where people like them",
    "place_x": lambda r: "you are in the middle" if abs(r["place_x"] - .5) < .06 else "you are a little off centre, safely inside the third line",
    "lookroom": lambda r: "there is open space in the direction you face", "distance": lambda r: f"the phone is {r['distance']:.1f} m away, so your face keeps its real proportions",
    "elevation": lambda r: "the phone is at your eye level", "stretch": lambda r: "the lens does not stretch your face", "verticals": lambda r: "walls and doors stand upright", "crop": lambda r: "the frame does not cut you at a joint", "facing": lambda r: "you face the phone",
    "clear": lambda r: "nothing stands in front of you", "front": lambda r: "nothing big stands near the lens", "light": lambda r: "there is enough light on your face", "separation": lambda r: "you stand out clearly from what is behind you",
    "gap": lambda r: f"about {r['gap']:.1f} m of air behind you gives depth", "merger": lambda r: "your head is clear of every edge behind it", "clutter_ring": lambda r: "it is calm around your face",
    "clutter": lambda r: "the background has some life without being busy", "rivals": lambda r: "nothing bright or readable competes with your face",
    "layers": lambda r: "there is something near, in the middle and far away", "lines": lambda r: "lines in the room lead to you", "frame_in": lambda r: f"the edge of the {r['frame_name']} frames you from the side" if r.get("frame_side") else f"the {r.get('frame_name', 'opening')} behind you works as a frame",
    "balance": lambda r: "left and right feel evenly weighted", "tidy": lambda r: "nothing untidy is in the picture",
    "setting": lambda r: f"the {r.get('nice', 'background')} give{'' if many(r.get('nice', '')) else 's'} the background some character",
    "lamps": lambda r: f"{listed(r.get('lamp_names', 'small lamp'))} {'are' if many(r.get('lamp_names', '')) or ' and the ' in r.get('lamp_names', '') else 'is'} on behind you: small warm lights give the room depth", "third": lambda r: f"you stand a little to one side and {('the ' + r['nice']) if r.get('nice') else 'the room'} fill{'' if many(r.get('nice', '')) else 's'} the other",
    "calm": lambda r: "you are in the middle of a calm background: nothing pulls the eye away"}
BAD = {
    "size": lambda r: f"you are too {'small' if r['small'] else 'large'} for this shot: {'move the phone closer or use a longer lens' if r['small'] else 'move the phone back or use a wider lens'}",
    "eyeline": lambda r: f"your eyes sit {_pct(r['eyeline'])} of the way down: tilt the phone {'down' if r['eyeline'] > .4 else 'up'} until they are about a third from the top",
    "place_x": lambda r: f"you are too close to the {'left' if r['place_x'] < .5 else 'right'} edge: turn the phone {'left' if r['place_x'] < .5 else 'right'}, stay between the middle and the third line",
    "lookroom": lambda r: "you face the near edge of the frame: leave more space in front of you" if r["lookroom"] < .5 else "too much empty space in front of you: move towards the middle",
    "distance": lambda r: f"the phone is only {r['distance']:.2f} m from your face, which enlarges the nose: move it back to 1.2 m or more and use a longer lens",
    "elevation": lambda r: f"the phone looks {'down on' if r['elevation'] > 0 else 'up at'} you by {abs(r['elevation']):.0f} degrees: {'lower' if r['elevation'] > 0 else 'raise'} it by about {cm(r['rise'])}",
    "stretch": lambda r: "your head is near the edge of a wide lens and gets stretched: turn the phone towards you or use a longer lens",
    "verticals": lambda r: f"walls lean by about {r['verticals']:.0f} degrees: keep the phone upright and change its height instead of tilting it",
    "crop": lambda r: f"the frame cuts your legs at the {'feet' if r['crop'] < .26 else 'shins' if r['crop'] < .44 else 'knees'}: "
                      + (f"step back until your shoes are in, or go closer and cut at the {'lap' if r.get('sits') else 'thigh'}" if r["crop"] < .44 else f"go a little closer and cut at the {'lap' if r.get('sits') else 'thigh'}"),
    "facing": lambda r: f"the phone sees the back of your head: {turn_words(r)}" if r["facing"] > 105 else f"you look past the phone: {turn_words(r)}, or turn your head to it",
    "clear": lambda r: f"{r.get('in_front', 'something')} covers {_pct(r['covered'])} of {r.get('covers', 'your chest')}: move it or the phone aside",
    "front": lambda r: f"{r.get('near_lens', 'something')} is large and close to the lens: move it away or move the phone past it",
    "light": lambda r: f"too dark with these lights: only about {max(1, round(r['light']))} lux on your face, a phone needs 60 or more for a clean picture",
    "separation": lambda r: "you blend into what is behind you: put more light on yourself, darken the background or wear another colour",
    "gap": lambda r: f"only {max(0, r['gap']):.1f} m between you and what is behind you: move away from it",
    "merger": lambda r: "busy: several things touch the outline of your head: clear them away or choose another direction" if r.get("merge") == "many" else f"{r.get('behind', 'an edge')} {dict(top=('seems', 'seem'), side=('draws', 'draw')).get(r.get('merge'), ('touches', 'touch'))[many(r.get('behind', ''))]}{dict(top=' to grow out of your head', side=' a line through your head or neck').get(r.get('merge'), ' the outline of your head')}: shift the phone or yourself 10 to 20 cm sideways",
    "clutter_ring": lambda r: "busy detail right around your face: clear it or shift the phone sideways", "clutter": lambda r: "the background is busy: take things away or choose another direction",
    "rivals": lambda r: f"the phone shows in the {r['mirror']}: move it {cm(r['mirror_move'])} sideways" if r.get("mirror") else f"{r.get('rival', 'something bright')} competes with your face: {r.get('rival_fix', 'turn it off, remove it or keep it out of the frame')}", "balance": lambda r: "all the weight is on one side",
    "tidy": lambda r: f"{r.get('mess', 'the clutter')} in the picture looks untidy: {r.get('mess_fix', 'take it away or turn the phone')}"}
HERO_GOOD = {"size": "it fills the frame well", "eyeline": "it sits at a natural height", "place_x": "it sits between the middle and the third line", "elevation": "a natural camera height for it",
             "stretch": "the lens does not stretch it", "clear": "you see all of it", "front": "nothing big stands near the lens", "separation": "it stands out from what is behind it", "clutter": "the rest of the picture is calm",
             "verticals": "walls and edges stand upright", "rivals": "nothing brighter competes with it", "lines": "lines in the room lead to it", "layers": "there is something near, in the middle and far away", "tidy": "nothing untidy is in the picture", "lamps": "a small lamp that is on gives it warmth and depth", "setting": "the things around it tell something", "third": "it sits to one side and something else fills the other", "calm": "nothing else asks for attention"}
HERO_BAD = {"size": "it is the wrong size: change the distance or the lens", "eyeline": "it sits too high or too low: tilt the phone", "place_x": "it is too close to the side: turn the phone",
            "elevation": "strange camera height for it: aim for level to slightly above", "stretch": "it is near the edge of a wide lens and gets stretched", "clear": "it is cut off or hidden: move the phone", "front": "something large stands close to the lens: move it away", "light": "too dark with these lights for a clean picture",
            "separation": "it blends into what is behind it: light it or change the direction", "clutter": "too many other things in the picture", "verticals": "edges lean: tilt less",
            "rivals": "something brighter or readable competes with it", "tidy": "something untidy is in the picture: take it away"}


def explain(T, raw, r, col, n=3):
    """(why, fix) sentences. A reason needs a score above .8, and at most one is about plain placement: a solved frame always has that, so it
    says nothing about this one. A fix is ordered by the points it would give back; under 1.5 points it is not worth a sentence."""
    r = dict(r, covered=r.get("covered", r["clear"])); w = np.r_[WEIGHTS[col, :IDEA0], .2 * IDEA[col]]; now = total(T, raw, col, False); why, fix = [], []
    used = [i for i in range(NT) if w[i] > 0 and not (i == LOOKROOM and raw[LOOKROOM] < 0)]
    good = {k: (lambda r, s=s: s) for k, s in HERO_GOOD.items()} if col == BROLL else GOOD
    bad = {k: (lambda r, s=s: s) for k, s in HERO_BAD.items()} if col == BROLL else BAD
    placed = 0
    for i in sorted(used, key=lambda i: -w[i] * (T[i] - USUAL[NAMES[i]])):
        plain = i in (SIZE, EYELINE, PLACE_X, LOOKROOM, DISTANCE, STRETCH, ELEVATION, CROP, FACING, CLEAR, FRONT, LIGHT)
        if T[i] > (.97 if i == MERGER else .55 if i >= IDEA0 else .8) and NAMES[i] in good and len(why) < n and not (plain and placed):
            why.append(good[NAMES[i]](r)); placed += plain
    gain = []
    for i in used:
        if i < IDEA0 and T[i] < .75 and w[i] >= .03 and NAMES[i] in bad:
            U = np.array(T, float); U[i] = 1.; gain.append((total(U, raw, col, False) - now, i))
    for g, i in sorted(gain, reverse=True)[:n]:
        if g > 1.5: fix.append(bad[NAMES[i]](r))
    return why, fix
