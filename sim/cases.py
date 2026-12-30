"""Scene definitions in millimetres. No catalog information is provided to the controller."""

from dataclasses import replace

import numpy as np

from .scene import AMBER, AQUA, BLUE, DESK, INK, MINT, RED, SILVER, SNOW, TIGHT, Part

EXTRA = {
    "Gear": (17, 13, 0.64, AMBER),
    "Ring": (13, 11, 0.66, AQUA),
    "Nut": (39, 15, 0.52, SILVER),
    "Key": (16, 9, 0.52, AMBER),
    "Elbow": (19, 16, 0.61, RED),
    "Cross": (24, 16, 0.7, MINT),
    "Eraser": (19, 12, 0.84, SNOW),
    "Cell": (24, 16, 0.5, BLUE),
    "Drive": (11, 9, 0.59, INK),
    "Die": (13, 24, 0.63, RED),
    "Spool": (26, 26, 0.68, BLUE),
    "Tee": (18, 18, 0.65, BLUE),
    "Star": (20, 17, 0.65, AMBER),
    "Dumbbell": (35, 28, 0.64, RED),
    "Box": (27, 23, 0.54, AQUA),
    "Yoke": (17, 12, 0.76, SNOW),
    "Stick": (16, 13, 0.62, MINT),
    "Tile": (11, 5, 0.65, BLUE),
    "Gasket": (13, 8, 0.87, INK),
    "Fork": (18, 11, 0.52, AQUA),
    "Wrench": (31, 9, 0.48, SILVER),
    "Step": (16, 14, 0.64, RED),
    "Bridge": (23, 17, 0.64, AMBER),
    "Frame": (18, 10, 0.56, BLUE),
    "Ball": (17, 35, 0.81, RED),
    "Egg": (23, 31, 0.74, SNOW),
    "Bobbin": (18, 26, 0.6, MINT),
}


def piece(name, x, y, yaw=0, **kwargs):
    mass, h, fr, color = EXTRA[name]
    return replace(Part(name, x, y, yaw, mass, h, fr, color), **kwargs)


def toss(name, when, y, speed, side, yaw, spin, idx=0, **kw):
    return piece(
        name,
        -825 - (idx // 5) * 88,
        y,
        yaw,
        z=244 + 34 * (idx % 4) + (62 if idx >= 9 else 0),
        release=when,
        velocity=(speed, side, 0.25),
        spin=spin,
        **kw,
    )


def stream():
    # All events are clocked independently of the arm and its target selection.
    return (
        piece("Gear", -398, 75, 10),
        piece("Eraser", -313, -79, 26),
        toss("Elbow", 2.1, -190, 1.48, 0.12, 9, 3.2, 0),
        toss("Cell", 6.8, 139, 1.41, -0.085, -5, 0.25, 1),
        toss("Nut", 14.1, -28, 1.27, 0.28, 0, 5, 2),
        toss("Tee", 20.2, -248, 1.42, 0.2, 38, -3.7, 3),
        toss("Ring", 29.8, 215, 1.47, -0.25, 0, -7, 4),
        toss("Drive", 36.8, 44, 1.56, -0.24, 125, 3.7, 5),
        toss("Star", 45.4, -147, 1.67, 0.13, 0, 3.3, 6),
        toss("Die", 54.3, 180, 1.42, -0.19, 17, 8.1, 7, pitch=19),
        toss("Key", 64.0, -194, 1.81, 0.13, -11, -5, 8),
        toss("Spool", 71.0, 34, 1.65, -0.16, 14, 3.5, 9),
    )


def difficult():
    return (
        piece("Frame", -387, -139, 34),
        piece("Stick", -382, -137, -35, z=24),
        piece("Ball", -320, -16),
        piece("Fork", -433, 80, 12),
        piece("Tile", -309, 129, 39),
        piece("Wrench", -450, -22, -12),
        piece("Bridge", -322, -178, -30),
    )


def layout(key):
    return {
        "desk": DESK,
        "live": live(),
        "tight": TIGHT,
        "stream": stream(),
        "difficult": difficult(),
        "impact": impact(),
    }[key]


def live():
    """Original eight silhouettes. Three loose items arrive during the first three grasps."""
    arrivals = {
        "Cap": (2.7, -825, 161, 1.85, -0.094, 326, 0.5),
        "Badge": (9.95, -816, -150, 1.63, 0.147, 343, -0.77),
        "Clip": (23.3, -810, -237, 1.61, 0.16, 294, 1.64),
    }
    parts = []
    for part in DESK:
        if part.name in arrivals:
            t, x, y, vx, vy, z, omega = arrivals[part.name]
            part = replace(
                part, x=x, y=y, release=t, z=z, velocity=(vx, vy, 0.27), spin=omega
            )
        parts.append(part)
    return tuple(parts)


# Shape-disjoint physical trials. Test names never participate in rule selection.
DEV = (
    "Gear",
    "Key",
    "Eraser",
    "Die",
    "Drive",
    "Elbow",
    "Star",
    "Tee",
    "Frame",
    "Bridge",
    "Ring",
    "Wrench",
    "Fork",
    "Tile",
    "Stick",
    "Nut",
    "Spool",
    "Ball",
    "Cell",
)
TEST = ("Cross", "Step", "Yoke", "Gasket", "Box", "Bobbin", "Egg", "Dumbbell")


def sample(seed, split="dev"):
    rng = np.random.default_rng(seed)
    names = rng.choice(DEV if split == "dev" else TEST, size=5, replace=False)
    pts = [
        (-444, 166 if seed % 3 == 0 else 106),
        (-333, 83),
        (-395, -25),
        (-471, -144),
        (-319, -162),
    ]
    case = []
    for (x, y), k in zip(pts, names):
        a = piece(
            str(k),
            x + int(rng.integers(-18, 19)),
            y + int(rng.integers(-22, 23)),
            float(rng.uniform(-180, 180)),
        )
        scale = float(rng.uniform(0.80, 1.10))
        a = replace(
            a,
            grams=round(a.grams * scale**3 * rng.uniform(0.72, 1.31), 2),
            friction=round(a.friction * rng.uniform(0.75, 1.22), 3),
            scale=round(scale, 4),
        )
        case.append(a)
    return tuple(case), round(float(rng.uniform(0.0002, 0.00125)), 6)


def impact():
    """Moving-target test. A nut collides with the original target after the first scan."""
    return (
        piece("Eraser", -418, 0, 78),
        toss("Nut", 1.58, -2, 1.72, 0.004, 0, 1.2, 1),
        piece("Cell", -398, -138, -23),
        piece("Key", -351, 114, 26, scale=0.68),
    )
