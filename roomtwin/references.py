"""Known-size reference objects. All dimensions in metres.

Lid rectangle = the bounding rectangle of the closed lid as seen from above
(i.e. the intersection of the 4 straight edge lines, ignoring the rounded corners).
"""
KNOWN_OBJECTS = {
    # Apple MacBook Pro 14-inch (2021, M1 Pro/Max), model identifier MacBookPro18,3 / 18,4.
    # Apple tech specs: 31.26 cm wide x 22.12 cm deep x 1.55 cm thick.
    "macbook_pro_14_2021": {
        "width_m": 0.3126,
        "depth_m": 0.2212,
        "thickness_m": 0.0155,
        "corner_order": "TL(hinge-left), TR(hinge-right), BR(front-right), BL(front-left) as seen from above, hinge = back edge",
    },
}


def lid_corners_3d(name: str):
    """3D lid-top corners in a right-handed object frame: origin at lid centre, +x along the width
    (hinge-left -> hinge-right), +y toward the hinge, +z up. Order TL(hinge-left), TR(hinge-right),
    BR(front-right), BL(front-left) — same convention as roomtwin.pnp."""
    import numpy as np
    o = KNOWN_OBJECTS[name]
    w, d = o["width_m"] / 2, o["depth_m"] / 2
    return np.array([[-w, d, 0.0], [w, d, 0.0], [w, -d, 0.0], [-w, -d, 0.0]])
