"""Framing guides Blender does not have: eye line, headroom, golden spiral, phone-app safe zones. Coordinates are 0..1 in
the camera frame (origin bottom left), so the same shapes are drawn in the viewport and in an off-screen test image."""
import math

# parts of a 9:16 video that the app covers with buttons / captions: (x0, y0, x1, y1). APPROXIMATE, check on your phone.
APP_ZONES = [(0, .86, 1, 1), (0, 0, 1, .19), (.86, .19, 1, .5)]


def spiral(flip_x=False, flip_y=False, n=10):
    """Golden spiral from quarter arcs in shrinking squares, stretched to the frame."""
    out = []; x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0; g = .618034
    for k in range(9):
        d = k % 4
        if d == 0: c = x0 + (x1 - x0) * g; box = (x0, y0, c, y1); cen = (c, y0); a0 = 180; x0 = c
        elif d == 1: c = y1 - (y1 - y0) * g; box = (x0, c, x1, y1); cen = (x0, c); a0 = 90; y1 = c
        elif d == 2: c = x1 - (x1 - x0) * g; box = (c, y0, x1, y1); cen = (c, y1); a0 = 0; x1 = c
        else: c = y0 + (y1 - y0) * g; box = (x0, y0, x1, c); cen = (x1, c); a0 = 270; y0 = c
        w, h = box[2] - box[0], box[3] - box[1]
        for i in range(n + 1): a = math.radians(a0 - 90 * i / n); out.append((cen[0] + w * math.cos(a), cen[1] + h * math.sin(a)))
    return [((1 - x) if flip_x else x, (1 - y) if flip_y else y) for x, y in out]


def shapes(portrait, eye_line=True, app_zones=True, golden_spiral=False, flip=(False, False), face=None):
    """-> list of (kind, points, rgba): 'line' polylines and 'rect' fills."""
    S = []
    if app_zones and portrait: S += [("rect", z, (0, 0, 0, .6)) for z in APP_ZONES] + [("line", [(0, .86), (1, .86)], (1, 1, 1, .35)), ("line", [(1, .5), (.86, .5), (.86, .19), (0, .19)], (1, 1, 1, .35))]      # dark: colours that glow would change how the light looks
    if eye_line:
        S.append(("line", [(0, 1 - .34), (1, 1 - .34)], (.3, .9, 1, .9))); S.append(("rect", (0, 1 - .14, 1, 1 - .05), (.3, .9, 1, .10)))
    if golden_spiral: S.append(("line", spiral(*flip), (1, .8, .2, .9)))
    if face: x0, y0, x1, y1 = face; S.append(("line", [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], (.4, 1, .4, .8)))
    return S


def draw(shapes_, to_px, width=1.5):
    """to_px(x, y) -> pixel position. Needs an active GPU context (viewport handler or GPUOffScreen)."""
    import gpu
    from gpu_extras.batch import batch_for_shader
    gpu.state.blend_set("ALPHA"); fill = gpu.shader.from_builtin("UNIFORM_COLOR"); line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    for kind, p, c in shapes_:
        if kind == "rect":
            x0, y0, x1, y1 = p; q = [(*to_px(x, y), 0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]; b = batch_for_shader(fill, "TRIS", {"pos": q}, indices=[(0, 1, 2), (0, 2, 3)]); fill.bind(); fill.uniform_float("color", c); b.draw(fill)
        else:
            b = batch_for_shader(line, "LINE_STRIP", {"pos": [(*to_px(x, y), 0) for x, y in p]}); line.bind(); line.uniform_float("viewportSize", gpu.state.viewport_get()[2:]); line.uniform_float("lineWidth", width); line.uniform_float("color", c); b.draw(line)
    gpu.state.blend_set("NONE")
