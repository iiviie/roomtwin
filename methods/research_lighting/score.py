"""Light score from linear features. score(W, F, ...) takes N light mixes at once: W is (N, lights) of dimmer values 0..1."""
from __future__ import annotations
import numpy as np
from lightlab import REG, HEAD, features, blocked

FRONT = [REG.index(r) for r in ("forehead", "cheek_left", "cheek_right", "eye_left", "eye_right", "nose", "mouth_chin")]
HAIR = [REG.index(r) for r in ("crown", "hair_left", "hair_right", "hair_back")]
i_ = {r: REG.index(r) for r in REG}
_front_dir = np.argsort(-(HEAD["dirs"] @ [0, 0, 1.0]))[:4]
K_FACE = HEAD["T"][FRONT][:, _front_dir].mean()                 # mean region response to straight-on light = "lux meter held at the face"
RHO_SKIN, RHO_HAIR = .25, .06
WEIGHTS = dict(level=.17, direction=.17, eyes=.15, ratio=.13, background=.13, clipping=.08, softness=.07, separation=.04, colour=.06)
STYLE = {"natural": [(-.2, .6), (.7, 1), (2., 1), (3, .5), (4.5, .1)], "dramatic": [(0, .2), (1.2, .6), (2, 1), (3, 1), (4.5, .3)],
         "flat": [(0, 1), (1, 1), (2, .6), (3, .2)]}
ip = lambda x, pts: np.interp(x, *zip(*pts))


class Camera:
    def __init__(self, pos, target, hfov=65., aspect=16 / 9, N=1.6, t=1 / 50):
        self.pos = np.array(pos, float); f = np.array(target, float) - self.pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1.0, 0]); r /= np.linalg.norm(r); self.R = np.stack([r, np.cross(r, f), f])
        self.tx = np.tan(np.radians(hfov / 2)); self.ty = self.tx / aspect; self.N, self.t = N, t

    def project(self, P):
        q = (np.atleast_2d(P) - self.pos) @ self.R.T; z = np.where(q[:, 2] > .05, q[:, 2], np.nan)
        return q[:, 0] / z / self.tx, q[:, 1] / z / self.ty              # -1..1 inside the frame

    def background(self, room, head):
        """indices and image-area weights of the room patches seen around the person"""
        u, v = self.project(room.C); d = self.pos - room.C; r = np.linalg.norm(d, axis=1)
        cos = (d * room.N).sum(1) / r; hu, hv = self.project(head.pos); hr = .12 / np.linalg.norm(head.pos - self.pos)
        body = (np.abs(u - hu) * self.tx < hr * np.where(v < hv - .1, 2, 1)) & (v * self.ty < hv * self.ty + 1.2 * hr)
        ok = (np.abs(u) < 1) & (np.abs(v) < 1) & (cos > .05) & ~body
        ok &= ~blocked(self.pos[None], room.C, room.boxes)[0]
        i = np.nonzero(ok)[0]; w = room.A[i] * cos[i] / r[i] ** 2
        return i, w / w.sum()


def stack(lights, head, room, cam):
    """Everything the score needs, one row per light."""
    bi, bw = cam.background(room, head); rows = []
    for L in lights:
        F = features(L, head, room); d = np.linalg.norm(L.pos.mean(0) - head.pos)
        u, v = cam.project(L.pos); inn = np.nanmean((np.abs(u) < 1) & (np.abs(v) < 1) & ~blocked(cam.pos[None], L.pos, room.boxes)[0])
        a = getattr(L, "area", None) or np.pi / 4 * (L.size or .1) ** 2
        if L.axis is not None and L.lobe == "cos":                       # a lamp head seen from its side shows little glowing area
            q = cam.pos - L.pos.mean(0); inn *= max(0, float(q @ L.axis) / np.linalg.norm(q))
        frac = inn * a / (4 * self_area(cam, L)) if inn > 0 else 0
        rows.append(dict(face=F["face"], vec=head.M @ F["vec"], sca=F["sca"], bg=F["patch"][bi], direct=F["direct"][FRONT].mean(),
                         mired=1e6 / L.cct, delta=np.degrees(2 * np.arctan((L.size or .1) / 2 / d)), Lsrc=L.lm / np.pi / a, inframe=frac))
    S = {k: np.array([r[k] for r in rows]) for k in rows[0]}; S["bw"] = bw; S["names"] = [L.name for L in lights]; S["cam"] = cam
    return S


def self_area(cam, L):                                                    # frame area (m2) at the light's distance / 4
    z = np.linalg.norm(L.pos.mean(0) - cam.pos); return cam.tx * cam.ty * z * z


def measure(W, S):
    W = np.atleast_2d(np.array(W, float)); f = W @ S["face"] + 1e-6; m = {}
    m["lux"] = f[:, FRONT].mean(1) / K_FACE; m["iso"] = 250 * S["cam"].N ** 2 / S["cam"].t / m["lux"]
    v = W @ S["vec"]; nv = np.linalg.norm(v, axis=1) + 1e-9
    m["az"], m["el"] = np.degrees(np.arctan2(v[:, 0], v[:, 2])), np.degrees(np.arcsin(v[:, 1] / nv)); m["vs"] = nv / (W @ S["sca"] + 1e-9)
    cl, cr = f[:, i_["cheek_left"]], f[:, i_["cheek_right"]]
    m["ratio_ev"] = np.log2(np.maximum(cl, cr) / np.minimum(cl, cr)); key = np.where(cl > cr, 1, 0)
    e = f[:, [i_["eye_left"], i_["eye_right"]]] / f[:, [i_["forehead"]]]; m["eye"], m["eye_dark"] = e.mean(1), e.min(1)
    bg = W @ S["bg"]; Lf = RHO_SKIN * f[:, FRONT].mean(1) / np.pi; m["bg_ev"] = np.log2(bg @ S["bw"] / Lf + 1e-9)
    white = m["lux"] / np.pi * 1.6                                        # luminance that clips: ~0.7 stop above a white card lit like the face
    m["clip"] = (bg > white[:, None]) @ S["bw"] + ((W * S["Lsrc"]) > white[:, None]) @ S["inframe"]
    m["hair_ev"] = np.log2(RHO_HAIR * f[:, HAIR].mean(1) / np.pi / (bg @ S["bw"]))
    g = lambda r: (W * S["face"][:, i_[r]] * S["mired"]).sum(1) / (W @ S["face"][:, i_[r]] + 1e-9)
    q = np.stack([g(r) for r in ("forehead", "cheek_left", "cheek_right", "nose", "mouth_chin")]); m["dmired"] = q.max(0) - q.min(0); m["face_mired"] = q.mean(0)
    b = (S["bg"] @ S["bw"]) * W; m["bg_dmired"] = (b * S["mired"]).sum(1) / b.sum(1) - m["face_mired"]
    d = W * S["direct"]; m["delta"] = (d * S["delta"]).sum(1) / (d.sum(1) + 1e-9); m["direct_share"] = d.sum(1) / f[:, FRONT].mean(1)
    return m


def score(W, S, style="natural"):
    m = measure(W, S); s = {}
    s["level"] = ip(np.log2(m["lux"]), [(np.log2(25), .05), (np.log2(75), .45), (np.log2(150), .75), (np.log2(300), 1)])
    s["direction"] = ip(np.abs(m["az"]), [(0, .85), (15, .95), (25, 1), (50, 1), (65, .7), (90, .35), (120, .05)]) * \
        ip(m["el"], [(-30, .1), (-5, .5), (12, 1), (45, 1), (60, .55), (75, .15)])
    s["eyes"] = ip(m["eye"], [(.15, .05), (.35, .5), (.6, 1)]) * ip(m["eye_dark"], [(.05, .4), (.3, 1)])
    s["ratio"] = ip(m["ratio_ev"], STYLE[style])
    s["background"] = ip(m["bg_ev"], [(-5, .3), (-3, .8), (-2, 1), (0, 1), (1, .7), (2, .35), (3.5, .05)])
    s["clipping"] = np.exp(-m["clip"] / .02)
    s["softness"] = 1 - m["direct_share"] * (1 - ip(m["delta"], [(1, .2), (5, .5), (15, .9), (25, 1)]))
    s["separation"] = ip(np.abs(m["hair_ev"]), [(0, .3), (.5, .7), (1.5, 1)])
    s["colour"] = ip(m["dmired"], [(0, 1), (20, 1), (60, .6), (120, .2)])
    w = np.array(list(WEIGHTS.values())); w = 2 * w / w.sum()              # sum 2 = square of the weighted geometric mean: spreads the scale
    tot = 100 * np.exp(sum(wi * np.log(np.maximum(s[k], .02)) for wi, k in zip(w, WEIGHTS)))
    return tot, s, m


def explain(s, m, j=0):
    """Plain words for mix j: what is wrong first, worst first."""
    g = {k: float(v[j]) for k, v in m.items()}; q = {k: float(v[j]) for k, v in s.items()}; side = "left" if g["az"] > 0 else "right"
    say = {
        "level": "Your face gets about %.0f lux; the phone will use about ISO %.0f and %s." % (g["lux"], g["iso"], "look grainy" if g["iso"] > 400 else "look slightly soft in dark areas"),
        "direction": ("The main light is too high (%.0f degrees up)." % g["el"]) if g["el"] > 45 else ("The main light is behind you, so your face is in shadow." if abs(g["az"]) > 100 else "The main light comes from below." if g["el"] < 0 else "The main light is too far to your %s (%.0f degrees)." % (side, abs(g["az"]))),
        "eyes": "Your eye sockets are dark: they get %.0f%% of the light on your forehead." % (100 * g["eye"]),
        "ratio": ("The face looks flat: both sides get almost the same light." if g["ratio_ev"] < .7 else "One side of the face is %.1fx darker than the other." % 2 ** g["ratio_ev"]),
        "background": ("The wall behind you is %.1fx brighter than your face, so eyes go to the wall." % 2 ** g["bg_ev"]) if g["bg_ev"] > 0 else "The background is very dark compared with your face.",
        "clipping": "A bare light or a blown-out patch covers %.1f%% of the picture." % (100 * g["clip"]),
        "softness": "The main light is small for its distance, so shadows have hard edges.",
        "separation": "Your hair and the background are about equally bright, so your outline gets lost.",
        "colour": "Parts of your face have different colours (%.0f mired apart): some parts go orange or blue." % g["dmired"]}
    return [say[k] for k in sorted(q, key=q.get) if q[k] < .75]


# ------------------------------------------------------------------ mirror-like surfaces: pure geometry, no light level needed
def half_vector(L, head, cam):
    """(deg from the nose direction, deg up) of the surface tilt that would mirror the light into the lens at the eyes."""
    e = head.pos + .085 * head.f; l = L.pos - e; l /= np.linalg.norm(l, axis=1, keepdims=True); v = cam.pos - e; v = v / np.linalg.norm(v)
    h = l + v; h /= np.linalg.norm(h, axis=1, keepdims=True); q = h @ head.M.T
    return np.degrees(np.arccos(np.clip(q[:, 2], -1, 1))), np.degrees(np.arcsin(q[:, 1]))


def catchlight(L, head, cam):
    """Is there a sparkle on the iris? cornea radius 7.8 mm, iris radius 5.9 mm, upper lid covers the top 2 mm."""
    a, up = half_vector(L, head, cam); return bool(np.any((a < 49) & (up < 30)))


def glasses_glare(L, head, cam, tilt=8., curve=14.):
    """Would the light show in spectacle lenses (tilted down by tilt deg, lens surface normals spread over +-curve deg)?"""
    e, t = head.f, np.radians(tilt); n = np.cos(t) * e - np.sin(t) * np.array([0, 1.0, 0]); p = head.pos + .1 * e
    l = L.pos - p; l /= np.linalg.norm(l, axis=1, keepdims=True); v = cam.pos - p; h = l + v / np.linalg.norm(v); h /= np.linalg.norm(h, axis=1, keepdims=True)
    return bool(np.any(np.degrees(np.arccos(np.clip(h @ n, -1, 1))) < curve))


def mirror_sees(cam, box, axis, side, L, room):
    """Does the camera see light L mirrored in one face of a box (screen, mirror door)? Image-source method."""
    k = (box.lo, box.hi)[side][axis]; q = L.pos.copy(); q[:, axis] = 2 * k - q[:, axis]
    s = 1 if side else -1
    if (cam.pos[axis] - k) * s <= 0: return False
    t = (k - cam.pos[axis]) / (q[:, axis] - cam.pos[axis]); hit = cam.pos + t[:, None] * (q - cam.pos)
    o = [i for i in range(3) if i != axis]; u, v = cam.project(hit)
    return bool(np.any((t > 0) & (t < 1) & np.all((hit[:, o] > box.lo[o]) & (hit[:, o] < box.hi[o]), 1) & (np.abs(u) < 1) & (np.abs(v) < 1)))
