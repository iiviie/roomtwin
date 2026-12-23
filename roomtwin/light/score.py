"""Light score from the features of engine.py. score(W, S) judges N light mixes at once: W is (N, lamps) of dimmer values 0..1.
Which quantity has which target, and why: docs/research/lighting-math.md, sections 3 and 4. Pictures without a face: things.py, same functions."""
import numpy as np
from .engine import HEAD, REG, UP, _flatten, features

i_ = {r: k for k, r in enumerate(REG)}
FRONT = [i_[r] for r in ("forehead", "cheek_left", "cheek_right", "eye_left", "eye_right", "nose", "mouth_chin")]
HAIR = [i_[r] for r in ("crown", "hair_left", "hair_right", "hair_back")]
FACE_PARTS = ("forehead", "cheek_left", "cheek_right", "nose", "mouth_chin")
_ahead = np.argsort(-(HEAD["dirs"] @ [0, 0, 1.]))[:4]
K_FACE = HEAD["T"][FRONT][:, _ahead].mean()                         # mean region response to straight-on light: "a lux meter held at the face"
RHO_SKIN, RHO_HAIR = .25, .06                                       # reflectance; skin: ITU-R BT.2408, lighter skin (subject["skin"] overrides it)
WEIGHTS = dict(level=.17, direction=.17, eyes=.15, ratio=.13, background=.13, clipping=.08, softness=.07, separation=.04, colour=.06)
STYLE = {"natural": [(-.2, .6), (.7, 1), (2., 1), (3, .5), (4.5, .1)], "dramatic": [(0, .2), (1.2, .6), (2, 1), (3, 1), (4.5, .3)],
         "flat": [(0, 1), (1, 1), (2, .6), (3, .2)]}
CAST = [(.01, 1), (.05, .85), (.12, .7), (.25, .55)]                 # your own shadow on what is behind you, by the share of it that shows a shadow with an edge. Set by eye on 25 renders, not from a study: a blemish (14 points at most), nothing to buy a lamp for
ip = lambda x, pts: np.interp(x, *zip(*pts))
SMALL = 300.                                                        # lumens up to which a lamp is one that people like to see in a picture
LONG_43 = 43.267 * 4 / 5                                            # long side (mm) of the 4:3 frame that phone "35 mm equivalents" refer to


def look_at(view):
    """The point a view aims at. The direction may also come as yaw / pitch or yaw_deg / pitch_deg (degrees, pitch up)."""
    if "look_at" in view:
        return np.array(view["look_at"], float)
    y, e = (next((view[k] for k in (n + "_deg", n) if k in view), None) for n in ("yaw", "pitch"))
    if y is None:
        raise ValueError("this view has no direction: give look_at, or yaw_deg and pitch_deg")
    y, e = np.radians([y, e or 0.]); return np.array(view["pos"], float) + [np.sin(y) * np.cos(e), np.sin(e), np.cos(y) * np.cos(e)]


class Camera:
    def __init__(self, pos, target, hfov=65., aspect=16 / 9, N=1.6, t=1 / 50):
        self.pos = np.array(pos, float); f = np.array(target, float) - self.pos; f /= np.linalg.norm(f)
        r = np.cross(f, UP); r = r if np.linalg.norm(r) > 1e-6 else np.array([1., 0, 0]); r /= np.linalg.norm(r); self.R = np.stack([r, np.cross(r, f), f])
        self.tx = np.tan(np.radians(hfov / 2)); self.ty = self.tx / aspect; self.N, self.t = N, t

    @classmethod
    def from_view(cls, view, phone=None):
        """view as in docs/design.md: pos, look_at or yaw_deg / pitch_deg, lens ("1x" or mm), aspect ("16:9" or a number)"""
        phone = phone or {}; L = view.get("lens", "1x"); mm = phone.get("lenses", {}).get(L, {"0.5x": 14, "1x": 26, "2x": 52}.get(L, 26)) if isinstance(L, str) else float(L)
        a = view.get("aspect", "16:9"); a = float(a.split(":")[0]) / float(a.split(":")[1]) if isinstance(a, str) else float(a)
        long = LONG_43 / phone.get("video_crop", 1.1) / 2 / mm; p = np.array(view["pos"], float)
        q = look_at(view)
        return cls(p, q, 2 * np.degrees(np.arctan(long * min(1, a))), a, 2.2 if mm < 18 else 1.6)

    def project(self, P):
        q = (np.atleast_2d(P) - self.pos) @ self.R.T; z = np.where(q[:, 2] > .05, q[:, 2], np.nan)
        return q[:, 0] / z / self.tx, q[:, 1] / z / self.ty              # -1..1 inside the frame

    def sees(self, P, margin=1.):
        u, v = self.project(P); return (np.abs(u) < margin) & (np.abs(v) < margin)

    def background(self, room, head):
        """indices and image-area weights of the room patches seen around the person"""
        u, v = self.project(room.C); d = self.pos - room.C; r = np.linalg.norm(d, axis=1)
        cos = (d * room.N).sum(1) / r; hu, hv = self.project(head.pos); hr = .12 / np.linalg.norm(head.pos - self.pos)
        body = (np.abs(u - hu) * self.tx < hr * np.where(v < hv - .1, 2, 1)) & (v * self.ty < hv * self.ty + 1.2 * hr)
        i = np.nonzero((np.abs(u) < 1) & (np.abs(v) < 1) & (cos > .05) & ~body)[0]
        i = i[~room.blocked(self.pos, room.C[i])[0]] if len(i) else i
        w = room.A[i] * cos[i] / r[i] ** 2
        return i, w / max(w.sum(), 1e-12)


FACES = 70.                                                         # degrees between nose and lens up to which the picture shows a face; beyond, an ear


def sees_face(head, cam):
    """-> (does the picture show the face?, degrees between where the person looks and the phone, what is wrong: "away", "side", "out" of the frame, "hidden")"""
    v = cam.pos - head.pos; a = float(np.degrees(np.arccos(np.clip(head.f @ v / np.linalg.norm(v), -1, 1)))); inn = bool(cam.sees(head.pos)[0])
    bad = "out" if not inn else "side" if FACES < a < 115 else "away" if a >= 115 else "hidden" if head.room.blocked(cam.pos, head.pos)[0, 0] else None; return bad is None, a, bad


def seen_side(head, cam):
    """Weight of each front region of the face in the picture: 1 for everything when the phone stands in front, less for the far cheek when it stands aside."""
    v = (cam.pos - head.pos) @ head.M.T; n = HEAD["normal"][FRONT]; w = np.clip(n @ (v / np.linalg.norm(v)) / np.maximum(n[:, 2], .1), .02, 1); return w / w.sum()


BODY = [(0., .13), (-.36, .2), (-.56, .21), (-.76, .2), (-.96, .19)]     # the person as balls: height against the eyes, radius


def shadow(lights, head, cam, i, coarse=1):
    """(lamps, background patches i): how much less a patch sends to the phone because the person stands in the light of the lamp (the room itself is computed without the person).
    What the eye minds is a shape with an edge. A blurred edge counts less, and how blurred it looks depends on the picture: the same edge fills a tenth of a wide shot and half of a close one."""
    room = head.room; C = room.C[i]; pos, own, beam = _flatten(lights, coarse); d = C[None] - pos[:, None]; r = np.sqrt((d ** 2).sum(-1)); d /= r[..., None]; free = np.ones(r.shape)
    for y, R in BODY:
        v = head.pos + [0, y, 0] - pos; t = (v[:, None] * d).sum(-1); off = np.sqrt(np.maximum((v ** 2).sum(1)[:, None] - t ** 2, 0)); free = np.minimum(free, np.where((t > 0) & (t < r), np.clip((off - R) / .06 + .5, 0, 1), 1))
    e = beam(d) * np.clip(-(d * room.N[i][None]).sum(-1), 0, None) / r ** 2 * (1 - free); out = np.zeros((len(lights), len(i))); np.add.at(out, own, e)
    near = np.array([np.linalg.norm(L.pos.mean(0) - head.pos) for L in lights]); edge = np.outer([L.size for L in lights] / near, np.linalg.norm(C - head.pos, axis=1)) / (2 * cam.ty * np.linalg.norm(C - cam.pos, axis=1))
    return out * room.rho[i] / np.pi * np.interp(edge, [.05, .3], [1, 0])


def stack(lights, head, cam, coarse=1, skin=RHO_SKIN):
    """Everything the score needs, one row per lamp."""
    if hasattr(head, "stack"):                                            # no face in this picture: things.Thing draws and judges what is there
        return head.stack(lights, coarse)
    room = head.room; bi, bw = cam.background(room, head); F = features(lights, head, room, coarse); shown = []
    for L in lights:                                                     # share of the picture covered by the glowing part of the lamp
        see = cam.sees(L.pos); see[see] = ~room.blocked(cam.pos, L.pos[see], L.body)[0]; inn = see.mean(); q = cam.pos - L.pos.mean(0)
        if L.axis is not None and L.lobe == "cos":                       # a lamp head seen from its side shows little glowing area
            inn *= max(0, float(q @ L.axis) / np.linalg.norm(q))
        shown.append(min(1, inn * L.area / (4 * cam.tx * cam.ty * (q @ q))))
    d = np.array([np.linalg.norm(L.pos.mean(0) - head.pos) for L in lights]); size = np.array([L.size for L in lights])
    return dict(face=F["face"], vec=F["vec"] @ head.M.T, sca=F["sca"], bg=F["patch"][:, bi], cast=np.minimum(shadow(lights, head, cam, bi, coarse), F["patch"][:, bi]), direct=F["direct"][:, FRONT].mean(1), main=F["face"][:, FRONT].mean(1), vis=seen_side(head, cam), mired=np.array([1e6 / L.cct for L in lights]),
                delta=np.degrees(2 * np.arctan(size / 2 / d)), Lsrc=np.array([L.lm / np.pi / L.area for L in lights]), inframe=np.array(shown),
                surface=np.array([float(L.surface) for L in lights]), small=np.array([float(L.lm <= SMALL) for L in lights]), bw=bw, names=[L.id for L in lights], cam=cam, skin=skin)


PER_LAMP = ("face", "vec", "sca", "bg", "cast", "direct", "main", "mired", "delta", "Lsrc", "inframe", "surface", "small", "E", "shine", "glow")


def join(S, X, i=slice(None)):
    """S with the lamps i of X added (same head and camera)."""
    return {**S, **{q: np.concatenate([S[q], X[q][i]]) for q in PER_LAMP if q in S}, "names": S["names"] + X["names"][i]}


def measure(W, S):
    W = np.atleast_2d(np.array(W, float)); f = W @ S["face"] + 1e-6; m = {}
    front = f[:, FRONT] @ S["vis"]                                        # what the phone sees of the face, not what a mirror would show
    m["lux"] = front / K_FACE; m["iso"] = 250 * S["cam"].N ** 2 / S["cam"].t / m["lux"]
    v = W @ S["vec"]; nv = np.linalg.norm(v, axis=1) + 1e-9
    m["az"], m["el"] = np.degrees(np.arctan2(v[:, 0], v[:, 2])), np.degrees(np.arcsin(v[:, 1] / nv)); m["vs"] = nv / (W @ S["sca"] + 1e-9)
    cl, cr = f[:, i_["cheek_left"]], f[:, i_["cheek_right"]]; m["ratio_ev"] = np.log2(np.maximum(cl, cr) / np.minimum(cl, cr)); m["bright_side"] = np.sign(cl - cr)
    e = f[:, [i_["eye_left"], i_["eye_right"]]] / f[:, [i_["forehead"]]]; m["eye"], m["eye_dark"] = e.mean(1), e.min(1)
    white = m["lux"] / np.pi * 1.6                                        # luminance that clips: ~0.7 stop above a white card lit like the face
    Lf = S["skin"] * front / np.pi; own = W * S["Lsrc"]; bg = W @ S["bg"]; panes = S["inframe"] * S["surface"]
    back = bg @ S["bw"] * (1 - min(1, panes.sum())) + np.minimum(own, white[:, None]) @ panes       # a window or a screen is part of what is behind you
    if not S["bw"].any():
        back = Lf                                                         # nothing to be seen around the person: no verdict on it
    m["face_nits"], m["back_nits"] = Lf, back; m["bg_ev"] = np.log2(back / Lf + 1e-9)
    big = (W * (1 - S["small"])) @ S["bg"]; m["hot"] = np.clip(np.log2(big / Lf[:, None] + 1e-9) - .5, 0, 1) @ S["bw"]                          # share of the background that outshines the face: the patch of wall under a tube. The pool of light round a small lamp is wanted
    drop = -np.log2(1 - np.minimum(W @ S["cast"] / (bg + 1e-9), .99)); m["cast"] = (np.clip((drop - .15) / .6, 0, 1) * np.clip(bg / Lf[:, None] / .3 - .3, 0, 1)) @ S["bw"]     # share of the background on which your own shadow shows; on a black wardrobe nobody sees it
    over = lambda L: np.clip(2 * np.log2(np.maximum(L, 1e-9) / white[:, None]), 0, 1)              # burnt out from half a stop above white; a ramp, so that nothing hangs on one lumen
    m["clip"] = over(bg) @ S["bw"] + over(own) @ S["inframe"]
    m["hair_ev"] = np.log2(RHO_HAIR * f[:, HAIR].mean(1) / np.pi / (back + 1e-9))
    q = np.stack([(W * S["face"][:, i_[r]] * S["mired"]).sum(1) / (W @ S["face"][:, i_[r]] + 1e-9) for r in FACE_PARTS])
    m["dmired"], m["face_mired"] = q.max(0) - q.min(0), q.mean(0)
    d = W * S["direct"]; m["delta"] = (d * S["delta"]).sum(1) / (d.sum(1) + 1e-9); m["direct_share"] = d.sum(1) / f[:, FRONT].mean(1)
    return m


def score(W, S, style="natural"):
    """-> total 0..100 (N,), terms {name: 0..1 (N,)}, measures {name: (N,)}"""
    if "thing" in S:
        return S["thing"].score(W, S)
    m = measure(W, S); s = {}
    s["level"] = ip(np.log2(m["lux"]), [(np.log2(25), .05), (np.log2(75), .45), (np.log2(150), .75), (np.log2(300), 1)])
    s["direction"] = ip(np.abs(m["az"]), [(0, .85), (15, .95), (25, 1), (50, 1), (65, .7), (90, .35), (120, .05)]) * \
        ip(m["el"], [(-30, .1), (-12, .5), (-2, .93), (8, 1), (45, 1), (60, .55), (75, .15)])                            # at eye height is as good as above: between 0 and 30 degrees people saw no difference (docs/research/lighting-math.md)
    s["eyes"] = ip(m["eye"], [(.15, .05), (.35, .5), (.6, 1)]) * ip(m["eye_dark"], [(.05, .4), (.3, 1)])
    s["ratio"] = ip(m["ratio_ev"], STYLE[style])
    s["background"] = ip(m["bg_ev"], [(-5, .3), (-3, .8), (-2, 1), (-1, 1), (-.4, .97), (0, .87), (1, .65), (2, .35), (3.5, .05)]) * ip(m["hot"], [(.01, 1), (.08, .7), (.3, .4)]) * ip(m["cast"], CAST)       # one to two stops darker is what makes a face stand out; as bright as the face is flat
    s["clipping"] = np.exp(-m["clip"] / .02)
    s["softness"] = 1 - m["direct_share"] * (1 - ip(m["delta"], [(1, .2), (5, .5), (15, .9), (25, 1)]))
    s["separation"] = ip(np.abs(m["hair_ev"]), [(0, .3), (.5, .7), (1.5, 1)])
    s["colour"] = ip(m["dmired"], [(0, 1), (20, 1), (60, .6), (120, .2)])
    w = np.array(list(WEIGHTS.values())); w = 2 * w / w.sum()              # sum 2 = square of the weighted geometric mean: spreads the scale
    return 100 * np.exp(sum(wi * np.log(np.maximum(s[k], .02)) for wi, k in zip(w, WEIGHTS))) * np.minimum(1, m["lux"] / 3), s, m      # in the dark nothing else counts


# ------------------------------------------------------------------------------------------------ mirror-like surfaces: geometry only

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
    e, t = head.f, np.radians(tilt); n = np.cos(t) * e - np.sin(t) * UP; p = head.pos + .1 * e
    l = L.pos - p; l /= np.linalg.norm(l, axis=1, keepdims=True); v = cam.pos - p; h = l + v / np.linalg.norm(v); h /= np.linalg.norm(h, axis=1, keepdims=True)
    return bool(np.any(np.degrees(np.arccos(np.clip(h @ n, -1, 1))) < curve))


def mirrored(cam, pane, L, room, margin=1.):
    """Does the picture show lamp L as a reflection in a flat pane (mirror, screen, dark window)? pane = (centre, normal, half
    width, half height); its lower edge is level, it may lean back like a laptop lid. The lamp is mirrored through the pane; the line lens -> image must cross the pane, inside the frame."""
    c, n, hw, hh = pane; back = (L.pos - c) @ n; ahead = (cam.pos - c) @ n
    if ahead <= .02 or np.all(back <= .02):
        return False
    q = L.pos - 2 * back[:, None] * n; t = ahead / (ahead + np.abs(back)); hit = cam.pos + t[:, None] * (q - cam.pos)
    side = np.cross(UP, n); side /= np.linalg.norm(side); ok = (back > .02) & (np.abs((hit - c) @ side) < hw) & (np.abs((hit - c) @ np.cross(n, side)) < hh) & cam.sees(hit, margin)
    if ok.any():                                                                # nothing may stand between lens and pane, or lamp and pane
        h = hit[ok] + .06 * n; ok = ~room.crosses(np.tile(cam.pos, (len(h), 1)), h) & ~room.crosses(L.pos[ok], h, L.body)
    return bool(ok.any())
