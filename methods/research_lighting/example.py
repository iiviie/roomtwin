"""Worked example for room 1: (a) at the desk facing the monitor, (b) back to the desk, facing the room. Prints the ladder."""
import itertools, time
import numpy as np
from lightlab import *
from score import *
import room1

rm = room1.make_room(); LB = room1.lights()
LB["tube"].area = 1.08 * .03; LB["tube"].size = (1.08 * .03) ** .5; LB["monitor"].area = .60 * .34
DESK_WALL_Z = rm.lo[2]
lampw = Light("lamp>wall", ring(LB["lamp"].pos.mean(0) + [0, .12, .30], (0, .15, -1), .065, 8), room1.LAMP_LM, 2700, axis=(0, .15, -1), size=.60)   # head turned to the desk wall
lampw.area = 1e-9 + .013
UP = np.array([0, 1.0, 0])
turn = lambda f, y: np.array([f[0] * np.cos(y) + f[2] * np.sin(y), 0, -f[0] * np.sin(y) + f[2] * np.cos(y)])
unit = lambda v: np.array(v, float) / np.linalg.norm(v)
HDR = "| step | score | face lux | ISO | main light: deg to your left(+), deg up | key side : shadow side | eyes / darker eye, vs forehead | background vs face, stops | blown out, % | colour gap, mired | light size, deg |\n|" + "---|" * 11
LIN = ("face", "vec", "sca", "bg", "direct", "mired", "delta", "Lsrc", "inframe")


def row(tag, q, j=0):
    tot, s, m = q; g = {k: float(v[j]) for k, v in m.items()}
    print("| %s | **%.0f** | %.0f | %.0f | %+.0f, %.0f | %.1f | %.2f / %.2f | %+.1f | %.1f | %.0f | %.0f |" % (tag, tot[j], g["lux"], g["iso"], g["az"], g["el"], 2 ** g["ratio_ev"], g["eye"], g["eye_dark"], g["bg_ev"], 100 * g["clip"], g["dmired"], g["delta"]))


def place(p, f, camaz, camd, camh=1.25):
    """camera at angle camaz (deg, + = person's left) from the nose; None if it is not inside free room space"""
    c = np.array(p) + camd * turn(f, np.radians(camaz)); c[1] = camh
    bad = np.any(c < rm.lo + .05) or np.any(c > rm.hi - .05) or any(np.all((c > b.lo - .03) & (c < b.hi + .03)) for b in rm.boxes) or blocked(np.array(p)[None], c[None], rm.boxes).any()
    return None if bad else c


def scene(p, f, c, lights):
    h = Head(p, f, rm); cam = Camera(c, np.array(p) + [0, -.08, 0]); return h, cam, stack(lights, h, rm, cam)


def join(S, X, i=slice(None)):
    return {q: np.concatenate([S[q], X[q][i]]) if q in LIN else S[q] for q in S}


def spots(h, cam, make, dist=(.7, .9, 1.2), azs=range(-90, 91, 10), els=(0, 12, 25, 38, 50), stand=.15):
    """light positions around the face: in the room, not in furniture, not in the picture, and with room on the floor for a stand (stand=None: clamped)"""
    out = []
    for d, az, el in itertools.product(dist, azs, els):
        a, e = np.radians([az, el]); q = h.pos + d * (np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]) @ h.M)
        if np.any(q < rm.lo + .12) or np.any(q > rm.hi - .12) or any(np.all((q > b.lo - .1) & (q < b.hi + .1)) for b in rm.boxes): continue
        if stand and any(np.all((q[[0, 2]] > b.lo[[0, 2]] - stand) & (q[[0, 2]] < b.hi[[0, 2]] + stand)) and b.lo[1] < q[1] for b in rm.boxes): continue
        L = make(q, h.pos); u, v = cam.project(L.pos)
        if np.any((np.abs(u) < 1.03) & (np.abs(v) < 1.03)) or blocked(h.pos[None], L.pos, rm.boxes).any(): continue
        L.spec = (d, az, el); out.append(L)
    return out


def pick(cands, tol=3.):
    """cheapest change whose score is within tol points of the best. cands: (score, effort, payload)"""
    top = max(c[0] for c in cands); return min((c for c in cands if c[0] >= top - tol), key=lambda c: (c[1], -c[0])), top


def mixes(*levels): return np.array(list(itertools.product(*levels)), float)


def add_light(h, cam, S, base, make, G, levels, today, tol=3., **kw):
    C = spots(h, cam, make, **kw); X = stack(C, h, rm, cam); out = []
    GG = np.concatenate([np.c_[G, np.full(len(G), v)] for v in levels])
    eff = np.abs(GG[:, :-1] - today).sum(1) * .3
    for c in range(len(C)):
        tot, _, _ = score(GG, join(S, X, slice(c, c + 1))); d, az, el = C[c].spec
        for j in np.argsort(-tot)[:5]: out.append((tot[j], eff[j] + .2 * d + abs(el - 25) / 100, (c, GG[j])))
    (sc, _, (c, w)), top = pick(out, tol); return C[c], w, join(S, X, slice(c, c + 1)), top, len(C), len(C) * len(GG)


def sheet(h, S, lights, w, az, d, side=1.2, rho=.7):
    """white sheet beside the face: one more light whose flux is what the others put on it"""
    a = np.radians(az); c = h.pos + d * (np.array([np.sin(a), 0, np.cos(a)]) @ h.M); n = unit(h.pos - c)
    P = rect(c, n, side, side, 5); E = sum(wi * L.E(P, np.tile(n, (len(P), 1)), rm).mean() for wi, L in zip(w, lights))
    L = Light("sheet", P, rho * E * side ** 2, 5000, axis=n, size=side); L.area = side ** 2; L.spec = (d, az, 0); L.E_on = E; return L


def run(name, p, f, camaz, camd, camh, keep_wall):
    print("\n### %s\n\n%s" % (name, HDR)); base = list(LB.values()); names = [l.name for l in base]; today = np.array([1, 1, 1, 0.])
    c = place(p, f, camaz, camd, camh); h, cam, S = scene(p, f, c, base); q0 = score([today], S); row("today (tube, lamp, fairy on)", q0)
    for w, t in [((1, 0, 0, 0), "tube only"), ((0, 1, 1, 0), "lamp + fairy lights only"), ((1, 1, 1, 1), "today + monitor showing a white page")]: row(t, score([w], S))
    G = mixes((0, 1), (0, 1), (0, 1), (0, .3, 1)); G = G[G.sum(1) > 0]
    say = lambda w, nn: ", ".join("%s %s" % (n, "on" if v == 1 else "%d %%" % (100 * v)) for n, v in zip(nn, w) if v > 0)
    # 1 own lights: chair, turning, camera side
    t0 = time.time(); C = []; cnt = 0; keepS = {}
    for dx, dz, yaw, ca in itertools.product((-.3, 0, .3), (-.1, 0, .3, .6), range(-180, 180, 20) if not keep_wall else range(-60, 61, 20), (-20, 0, 20)):
        pp = np.array(p) + [dx, 0, dz if not keep_wall else dz * .7]; ff = turn(unit(f), np.radians(yaw)); cc = place(pp, ff, ca, camd, camh)
        if cc is None or any(np.all((pp > b.lo - .15) & (pp < b.hi + .15)) for b in rm.boxes): continue
        hh, cm, SS = scene(pp, ff, cc, base); tot = score(G, SS)[0]; cnt += len(G); k = (dx, dz, yaw, ca); keepS[k] = (hh, cm, SS)
        for j in np.argsort(-tot)[:3]: C.append((tot[j], abs(dx) + abs(dz) + abs(yaw) / 90 + .3 * np.abs(G[j] - today).sum(), (k, G[j])))
    (sc, _, (k, w)), top = pick(C); row("1. own lights: %s; chair %+.1f m toward the mattress side, %+.1f m away from the desk, turn %+d deg, camera %+d deg off your nose" % (say(w, names), k[0], k[1], k[2], k[3]), score([w], keepS[k][2]))
    print("<!-- step 1: %d mixes x places in %.1f s, best %.0f -->" % (cnt, time.time() - t0, top))
    # 2a the ring light exactly where it stands today, only aimed and switched on
    R0 = room1.ring_light(room1.ab(room1.SRC["ring_light"]["position_m"]), h.pos, 225, 5500); SR = join(S, stack([R0], h, rm, cam)); GR = mixes((0, 1), (0, 1), (0, 1), (0, .3), (.5, 1))
    q = score(GR, SR); j = int(np.argmax(q[0])); row("2a. ring light where it stands now (%.1f m), aimed at you, 5500 K: %s" % (np.linalg.norm(R0.pos.mean(0) - h.pos), say(GR[j], names + ["ring"])), q, j)
    # 2 ring light, original seat
    G2 = mixes((0, 1), (0, 1), (0, 1), (0, .3)); best = {}
    for cct, stand in ((5500, .15), (3200, .15), (5500, None)):
        t0 = time.time(); L, w, S2, top, nc, nm = add_light(h, cam, S, base, lambda q, a: room1.ring_light(q, a, 225, cct), G2, (.25, .5, 1), today, stand=stand)
        row("2. ring light %s, %d K, %.1f m away, %+d deg, %d deg up; %s" % ("on its stand" if stand else "clamped above the desk", cct, *L.spec, say(w, names + ["ring"])), score([w], S2)); best.setdefault(cct, (L, w, S2))
        print("<!-- step 2: %d positions, %d mixes, %.2f s, best %.0f -->" % (nc, nm, time.time() - t0, top))
    L, w, S2 = best[5500]; mon = next(b for b in rm.boxes if b.name == "monitor")
    print("<!-- ring at 5500 K: catchlight %s, shows in glasses %s, mirrored in the monitor %s; tube in glasses %s -->" % (catchlight(L, h, cam), glasses_glare(L, h, cam), mirror_sees(cam, mon, 2, 1, L, rm), glasses_glare(LB["tube"], h, cam)))
    # do the conclusions survive what we do not know? lamp outputs drawn log-uniformly: tube 0.65-2x, lamp .67-1.67x, monitor .4-1.2x, ring .45-2x
    r = np.random.default_rng(0); n = 2000; X = np.exp(np.c_[r.uniform(np.log(.65), np.log(2), n), r.uniform(np.log(.67), np.log(1.67), n), np.zeros(n), r.uniform(np.log(.4), np.log(1.2), n), r.uniform(np.log(.45), np.log(2), n)])
    own = np.array([1, 0, 1, 1.]); a_ = score(X[:, :4] * today, S)[0]; b_ = score(X[:, :4] * own, S)[0]; c_ = score(X * w, S2)[0]; pc = lambda x: "%.0f (%.0f to %.0f)" % (np.median(x), *np.quantile(x, [.05, .95]))
    print("<!-- unknown outputs: today %s | lamp off + monitor on %s, better in %.0f %% | ring %s, better than both in %.0f %% -->" % (pc(a_), pc(b_), 100 * (b_ > a_).mean(), pc(c_), 100 * (c_ > np.maximum(a_, b_)).mean()))
    # 3 free modifications: lamp turned to the wall; white sheet on the shadow side
    monw = Light("warm monitor", LB["monitor"].pos, LB["monitor"].lm * .8, 3400, axis=(0, 0, 1), size=.45); monw.area = .204
    base3 = base + [lampw, monw]; S3 = join(S, stack([lampw, monw], h, rm, cam)); nn = names + ["lamp turned to the wall", "monitor on a warm white page"]
    for tag, G3 in (("tube off", mixes((0,), (0,), (0, 1), (0,), (1,), (0, .3, 1))), ("tube on", mixes((1,), (0,), (0, 1), (0, .3, 1), (1,), (0,)))):
        q = score(G3, S3); j = int(np.argmax(q[0])); row("3a. no ring, %s: %s" % (tag, say(G3[j], nn)), q, j)
    L, w, S2 = best[5500]; allL = base + [L]; ks = np.sign(L.spec[1]) or 1; o = []
    for az, d in itertools.product((40, 60, 80, 100), (.6, .8)):
        sh = sheet(h, S2, allL, w, -ks * az, d); u, v = cam.project(sh.pos)
        if np.any(sh.pos < rm.lo) or np.any(sh.pos > rm.hi): continue
        q = score([np.r_[w, 1]], join(S2, stack([sh], h, rm, cam))); o.append((q[0][0], sh, q))
    if o: b = max(o, key=lambda x: x[0]); row("3b. step 2 + white sheet %.1f m from the face at %+d deg" % b[1].spec[:2], b[2])
    # 4 one purchase: 60 cm soft light
    t0 = time.time(); mk = lambda q, a: Light("soft", disk(q, np.array(a) - q, .28, 24), np.pi * 900, 5500, axis=np.array(a) - q, size=.60)
    L, w, S4, top, nc, nm = add_light(h, cam, S, base, mk, G2, (.1, .2, .35, .5, 1), today, tol=1., dist=(.8, 1., 1.2)); L.area = .28
    row("4. 60 cm soft light (900 lx at 1 m, dimmed to %d %%), %.1f m, %+d deg, %d deg up; %s" % (100 * w[-1], *L.spec, say(w[:-1], names)), score([w], S4))
    print("<!-- best %.0f -->" % top); print("\nWhat it says about today:\n- " + "\n- ".join(explain(q0[1], q0[2])))


def window_day(lum=1500.):
    """daytime, nobody measured it: sit 1.4 m from the balcony door, looking at it; phone in front of the door. lum = assumed cd/m2 of the glass"""
    p = (-1.35, 1.2, .62); W = Light("window", rect((-2.76, 1.28, .68), (1, 0, 0), 1.1, 2.3, 8), np.pi * lum * 1.1 * 2.3, 6500, axis=(1, 0, 0), size=1.6); W.area = 2.5
    h, cam, S = scene(p, (-1, 0, 0), np.array([-2.45, 1.3, .40]), [W, LB["tube"]]); print("\n### daytime, facing the balcony door (glass at an ASSUMED %.0f cd/m2)\n\n%s" % (lum, HDR))
    row("facing the window, lamps off", score([[1, 0]], S)); row("facing the window, tube on", score([[1, 1]], S))
    for a in (40, 60): f = turn(np.array([-1., 0, 0]), np.radians(a)); c = place(p, f, -25, .9, 1.3); c = c if c is not None else place(p, f, 0, .8, 1.3); h, cam, S = scene(p, f, c, [W, LB["tube"]]); row("turned %d deg away from the window, lamps off" % a, score([[1, 0]], S))


if __name__ == "__main__":
    run("(a) at the desk, facing the monitor; phone above the monitor", (-.50, 1.2, -.77), (0, 0, -1), -20, .88, 1.30, True)
    run("(b) back to the desk, facing the room; phone on a tripod", (-.50, 1.2, -.70), (.12, 0, 1), 0, 1.75, 1.25, True)
    window_day()
