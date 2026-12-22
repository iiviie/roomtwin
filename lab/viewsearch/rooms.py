"""Random synthetic rooms of ~25 boxes (metres, y up, floor y=0) for the view-search experiments. No real-room data."""
import numpy as np

# object flags
SHELL, FURN, FRAME = 0, 1, 2            # FRAME = window / door / picture / shelf: something a head can sit inside
FLOOR, CEIL = 0, 1                      # fixed ids of the first two boxes
HEAD, TORSO, LEGS = 200, 201, 202       # ids of the subject in the ID buffer
EMPTY = 255


class Room:
    """boxes: (n, 8) float32 cx cy cz hx hy hz cos(yaw) sin(yaw); interest (n,) 0..1; flag (n,); lights (m, 5) x y z cd-ish kind"""

    def __init__(self, boxes, names, interest, flag, lights, poly_rects, H, seed):
        self.boxes = np.asarray(boxes, np.float32)
        self.names, self.interest, self.flag = names, np.asarray(interest, np.float32), np.asarray(flag, np.int32)
        self.lights = np.asarray(lights, np.float32)
        self.rects, self.H, self.seed = np.asarray(poly_rects, np.float32), H, seed    # floor = union of rects x0 z0 x1 z1

    @property
    def n(self):
        return len(self.boxes)


def box(cx, y0, cz, w, h, d, yaw=0.0):
    return [cx, y0 + h / 2, cz, w / 2, h / 2, d / 2, np.cos(yaw), np.sin(yaw)]


def make_room(seed, n_target=25):
    r = np.random.default_rng(seed)
    W, D, H = r.uniform(3.2, 4.6), r.uniform(3.0, 4.2), r.uniform(2.5, 2.9)
    L_shape = r.random() < 0.5
    t = 0.05
    B, names, interest, flag = [], [], [], []

    def add(name, b, i=0.0, f=FURN):
        B.append(b); names.append(name); interest.append(i); flag.append(f)

    rects = [[0, 0, W, D]]
    if L_shape:                                              # an alcove sticking out of the x=W wall
        aw, ad = r.uniform(0.9, 1.4), r.uniform(1.2, 1.7)
        z0 = 0.0 if r.random() < 0.5 else D - ad
        rects.append([W, z0, W + aw, z0 + ad])
    X1 = max(q[2] for q in rects)
    add("floor", box(X1 / 2, -t, D / 2, X1 + .4, t, D + .4), 0, SHELL)
    add("ceiling", box(X1 / 2, H, D / 2, X1 + .4, t, D + .4), 0, SHELL)
    add("wall_x0", box(-t / 2, 0, D / 2, t, H, D + 2 * t), 0, SHELL)
    add("wall_z0", box(X1 / 2, 0, -t / 2, X1 + 2 * t, H, t), 0, SHELL)
    add("wall_z1", box(X1 / 2, 0, D + t / 2, X1 + 2 * t, H, t), 0, SHELL)
    if L_shape:
        a = rects[1]
        rest = (a[3], D) if a[1] == 0 else (0, a[1])
        # solid block next to the alcove: gives the wall of the main room and the alcove's side wall
        add("wall_block", box((W + X1) / 2, 0, sum(rest) / 2, X1 - W, H, rest[1] - rest[0]), 0, SHELL)
    add("wall_x1", box(X1 + t / 2, 0, D / 2, t, H, D + 2 * t), 0, SHELL)

    placed = []

    def free(x, z, w, d, gap=0.02):
        for (px, pz, pw, pd) in placed:
            if abs(x - px) < (w + pw) / 2 + gap and abs(z - pz) < (d + pd) / 2 + gap:
                return False
        return True

    def against(name, w, h, d, i, y0=0.0, block=True, f=FURN):
        """put a w (along wall) x h x d box against a random wall of the main rectangle"""
        for _ in range(60):
            k = r.integers(0, 4 if not L_shape else 3)
            if k == 0: x, z, sw, sd = d / 2 + .01, r.uniform(w / 2, D - w / 2), d, w
            elif k == 1: x, z, sw, sd = r.uniform(w / 2, W - w / 2), d / 2 + .01, w, d
            elif k == 2: x, z, sw, sd = r.uniform(w / 2, W - w / 2), D - d / 2 - .01, w, d
            else: x, z, sw, sd = W - d / 2 - .01, r.uniform(w / 2, D - w / 2), d, w
            if not block or free(x, z, sw, sd):
                if block: placed.append((x, z, sw, sd))
                add(name, box(x, y0, z, sw, h, sd), i, f)
                return x, z, sw, sd, k
        return None

    # window: flat bright frame on a wall, plus the light it brings
    lights = []
    win = against("window", r.uniform(.9, 1.4), 1.2, .04, .5, y0=.9, block=False, f=FRAME)
    if win:
        n = [(1, 0), (0, 1), (0, -1), (-1, 0)][win[4]]
        lights.append([win[0] + .1 * n[0], 1.5, win[1] + .1 * n[1], 400, 1])
    against("wardrobe", r.uniform(1.0, 1.6), 2.1, .6, .15)
    against("bed", 2.0, .5, r.uniform(.9, 1.4), .2)
    desk = against("desk", r.uniform(1.0, 1.4), .75, .6, .3)
    if desk:
        x, z, sw, sd, k = desk
        s = r.uniform(-.25, .25)
        dx, dz = (0, s) if sw < sd else (s, 0)
        add("monitor", box(x + dx, .85, z + dz, .06 if sw < sd else .6, .35, .6 if sw < sd else .06), .6)
        add("desk_lamp", box(x - 1.5 * dx, .75, z - 1.5 * dz, .14, .4, .14, .3), .8)
        lights.append([x - 1.5 * dx, 1.15, z - 1.5 * dz, 60, 0])
    sh = against("bookshelf", r.uniform(.6, .9), 1.8, .3, .7, f=FRAME)
    against("drawers", r.uniform(.5, .9), .8, .45, .3)
    against("plant", .35, r.uniform(.9, 1.4), .35, .8)
    against("picture_a", .6, .8, .02, .7, y0=1.25, block=False, f=FRAME)
    against("picture_b", .4, .5, .02, .6, y0=1.4, block=False, f=FRAME)
    against("shelf", .8, .04, .2, .3, y0=1.6, block=False)
    against("tube_light", 1.2, .05, .05, .2, y0=2.25, block=False)
    lights.append([B[-1][0], B[-1][1], B[-1][2], 180, 0])
    against("door", .8, 2.0, .03, .1, block=False, f=FRAME)
    while len(B) < n_target:                                  # clutter standing on the floor, any yaw
        w, h, d = r.uniform(.25, .5), r.uniform(.2, .9), r.uniform(.25, .5)
        for _ in range(40):
            x, z = r.uniform(.3, W - .3), r.uniform(.3, D - .3)
            wall_near = min(x, W - x, z, D - z) < .5
            if free(x, z, w * 1.2, d * 1.2) and (wall_near or r.random() < .15):
                placed.append((x, z, w * 1.2, d * 1.2))
                add(f"item{len(B)}", box(x, 0, z, w, h, d, r.uniform(0, 1.5)), r.uniform(.1, .6))
                break
        else:
            break
    return Room(B, names, interest, flag, lights, rects, H, seed)
