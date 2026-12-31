"""Post-freeze probes. A moving scissor pivot, a thin blade and a folded ribbon."""

import itertools
import xml.etree.ElementTree as ET
from dataclasses import replace
from math import atan2, cos, degrees, hypot, pi, radians, sin

import numpy as np

from .scene import CATALOG, INK, RED, SILVER, SNOW, Part, shape, vec

TOOLS = (
    Part("Scissors", -359, -143, 14, 30, 10.4, 0.53, RED),
    Part("Knife", -430, 14, -17, 43, 14, 0.58, INK),
    Part("Ribbon", -342, 128, 25, 5, 21, 0.77, SNOW),
    CATALOG["Tissue"],
)


def probe(i):
    seed = 76231 + i
    rng = np.random.default_rng(seed)
    o = TOOLS[i % len(TOOLS)]
    part = replace(
        o,
        yaw=round(rng.uniform(-180, 180), 2),
        x=int(rng.integers(-442, -320)),
        y=int(rng.integers(-145, 127)),
        grams=round(o.grams * rng.uniform(0.78, 1.26), 3),
        friction=round(o.friction * rng.uniform(0.82, 1.13), 4),
        scale=round(rng.uniform(0.9, 1.04), 3) if i % 4 < 2 else 1.0,
        height=round(o.height * rng.uniform(0.78, 1.12), 3) if i % 4 >= 2 else o.height,
    )
    return (part,), round(rng.uniform(0.00024, 0.00081), 6), seed


def geometry(key):
    """Shared render and collision bands in mm. The two scissor leaves have distinct poses."""
    pieces = []

    def bar(a, b, width, z, h, mat):
        x, y = a
        u, v = b
        pieces.append(
            (
                "box",
                ((x + u) / 2, (y + v) / 2, z),
                (hypot(u - x, v - y) / 2, width / 2, h / 2),
                degrees(atan2(v - y, u - x)),
                mat,
            )
        )

    def disk(x, y, r, z, h, mat):
        pieces.append(("cylinder", (x, y, z), (r, h / 2), 0, mat))

    if key == "Knife":
        bar((-64, 0), (-8, 0), 20, 0, 14, 0)
        disk(-64, 0, 10, 0, 14, 0)
        bar((-10, 0), (-4, 0), 21, 0, 14, 1)
        for x in (-58, -23):
            disk(x, 0, 1.75, 0, 14.35, 1)
        # The blade is just 2.4 mm thick. Narrow strips approximate the curved tip.
        bar((-5, 1), (35, 1), 24, 0, 2.4, 1)
        for i in range(16):
            x = 35 + 2.4 * i
            top = 13 - 4 * ((i + 0.5) / 16) ** 3
            bottom = -11 + 20 * ((i + 0.5) / 16) ** 2
            bar(
                (x, (top + bottom) / 2),
                (x + 2.41, (top + bottom) / 2),
                top - bottom,
                0,
                2.4,
                1,
            )
    else:
        s = 1 if key == "Scissors" else -1
        z = -s * 1.25
        # Same pivot in both frames. A loop and its blade form a single rigid leaf.
        ring = [
            (-48 + 17 * cos(t), s * (-15 + 12 * sin(t)))
            for t in np.linspace(0, 2 * pi, 25)
        ]
        for a, b in itertools.pairwise(ring):
            bar(a, b, 5.9, 0, 10.4, 0)
        bar((-35, -9 * s), (-15, -4.8 * s), 8, 0, 10.4, 0)
        bar((-21, -6 * s), (0, 0), 8, z, 2.35, 1)
        disk(0, 0, 6.1, z, 2.4, 1)
        if s == 1:
            disk(0, 0, 3.25, 0, 7.7, 1)
        bar((0, 3.5 * s), (31, 3.5 * s), 7, z, 2.4, 1)
        for i in range(12):
            x = 31 + 2.6 * i
            width = 7 - 6.2 * ((i + 0.5) / 12) ** 1.4
            bar((x, s * width / 2), (x + 2.62, s * width / 2), width, z, 2.4, 1)
    return pieces


def assemble(parent, o):
    for key in [o.name, "Scissors:B"] if o.name == "Scissors" else [o.name]:
        body = parent
        if key.endswith(":B"):
            body = ET.SubElement(
                parent,
                "body",
                name=key,
                quat=vec([cos(radians(13)), 0, 0, -sin(radians(13))]),
            )
            ET.SubElement(
                body,
                "joint",
                name="pivot",
                type="hinge",
                axis="0 0 1",
                range=vec(np.radians([-28, 26])),
                damping=".0002",
                frictionloss=".0005",
                solreflimit=".002 1",
            )
        for k, p, size, yaw, metal in geometry(key):
            shape(
                body,
                k,
                np.array(p) * o.scale,
                np.array(size) * o.scale,
                SILVER if metal else o.tint,
                (0, 0, yaw),
                friction=f"{0.34 if metal else o.friction} .002 .00012",
                density="2850" if metal else "1120",
            )
