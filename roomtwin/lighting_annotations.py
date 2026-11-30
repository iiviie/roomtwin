"""Hand-clicked pixel seeds for the light sources of room1 (FULL-res, EXIF-oriented px, x right, y down).

These only say *which* blob/feature is which source (data association); positions are then computed from
geometry (triangulation across views and/or ray casting onto the reconstructed mesh). Clicked on 2026-11-30 by
inspecting the photos; accuracy ~±10 px (≈ ±0.5 cm at 2 m with the 1x lens).
"""

ROOM1 = {
    # straight LED batten / 'tube light' on the wall to the right of the desk, ~2.2 m up.
    # 'blob' = bbox that contains the saturated tube (and nothing else saturated); 'cut' = ends touching the frame.
    "tube_light": {
        "type": "linear LED batten (tube light), wall-mounted",
        "blobs": {
            "IMG_7280": {"bbox": [3300, 600, 4284, 1000]},
            "IMG_7281": {"bbox": [1850, 1180, 2540, 1400]},
            "IMG_7285": {"bbox": [2780, 0, 4284, 480]},
        },
    },
    # LED ring-head desk lamp (warm), head ~0.45 m above the desk top, left of the monitor. Centre of the ring head.
    "desk_lamp": {
        "type": "LED desk lamp, ring-shaped head (~15 cm), warm white",
        "points": {
            "IMG_7280": [2555, 2355],
            "IMG_7281": [1616, 1871],
            "IMG_7285": [2244, 2331],
        },
        # session B photos (if those cameras exist in the recon)
        "points_B": {
            "IMG_7287": [970, 1300],     # landscape photo, ring head top-left of monitor
            "IMG_7291": [1100, 1110],
            "IMG_7289": [2065, 1900],
        },
    },
    # Ring light on a tripod stand right of the monitor: OFF in every photo (grey diffuser, no glow).
    "ring_light": {
        "type": "LED ring light on stand (~30 cm ring)",
        "points": {
            "IMG_7280": [3786, 1646],
            "IMG_7281": [2054, 1635],
            "IMG_7285": [3763, 1441],
        },
    },
    # Balcony door + transom window (glazed), behind the curtain. Outer frame corners TL, TR, BR, BL in IMG_7282.
    "window": {
        "type": "glazed balcony door + transom (window), west/east unknown",
        "corners": {"IMG_7282": [[832, 448], [2152, 368], [2248, 3000], [1060, 3020]]},
        # unobstructed sky/outdoor patches on the glass (for luminance + colour of the daylight)
        "sky_boxes": {"IMG_7282": [[1700, 480, 2080, 760], [1720, 960, 2080, 1520]]},
    },
    # Warm-white LED fairy-light string on the floor under/around the desk (+ along the wardrobe and ring-light stand).
    "fairy_lights": {
        "type": "LED fairy-light string (warm white), on the floor under the desk",
        "bbox": {"IMG_7280": [1550, 3420, 2950, 3760], "IMG_7285": [1600, 3650, 3100, 4350]},
    },
    # Monitor: black (off) in all photos. Centre of the screen, for the inventory only.
    "monitor": {
        "type": "computer monitor / TV (off in all photos)",
        "points": {"IMG_7280": [3349, 2414], "IMG_7281": [1906, 1919]},
    },
}

# Positions of interest for illuminance read-outs, as pixels that are lifted onto the mesh.
POI = {
    # desk top in front of the monitor (centre of the free desk area)
    "desk_top": {"IMG_7280": [3100, 2860]},
    # wall behind the desk, between lamp and monitor, ~1.2 m up (lifted onto mesh)
    "wall_behind_desk": {"IMG_7280": [2700, 2050]},
}
