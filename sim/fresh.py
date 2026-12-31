"""Held-out geometry and placement generators for the 24-byte score.

The controller has no access to this module or the trial index.
"""

import itertools
import math

import numpy as np

from .scene import INK, Part
from .tools import probe

FAMILIES = ("PiFrame", "Keyhole", "Ratchet", "Trestle", "Eccentric", "Switchback")
RIGID_COUNT = 72
COUNT = 120


def geometry(name: str):
    if not name.startswith(FAMILIES):
        raise KeyError(name)
    i = int(name[-2:])
    label = name[:-2]
    t = 11 + i % 5
    w = 6 + i % 4
    parts = []

    def bar(a, b, width=w, rise=0):
        x, y = a
        u, v = b
        parts.append(
            (
                "box",
                ((x + u) / 2, (y + v) / 2, rise / 2),
                (math.hypot(u - x, v - y) / 2 + 0.22, width / 2, (t + rise) / 2),
                math.degrees(math.atan2(v - y, u - x)),
                int(rise > 0),
            )
        )

    def rim(x, y, r, s=0, e=360, n=17):
        def pt(a):
            return (x + r * math.cos(a), y + r * math.sin(a))

        angles = np.deg2rad(np.linspace(s, e, n + 1))
        for a, b in itertools.pairwise(angles):
            bar(pt(a), pt(b))

    if label == "PiFrame":
        bar((-42, 22), (42, 22), 9)
        for side in (-1, 1):
            x = side * (17 + i)
            bar((x, 22), (x + side * i / 2, -23), w, 4 if side > 0 else 0)
            bar((x + side * i / 2, -23), (x + side * (13 + i / 2), -23))
    elif label == "Keyhole":
        rim(-19, 0, 18 + i * 0.55, 35, 325)
        x = -19 + (18 + i * 0.55) * math.cos(math.radians(35))
        for s in (-1, 1):
            bar(
                (x, s * (18 + i * 0.55) * math.sin(math.radians(35))),
                (31, s * (5 + i * 0.45)),
            )
            bar((31, s * (5 + i * 0.45)), (40, s * (13 + i * 0.4)), 8, 3)
    elif label == "Ratchet":
        rim(0, 0, 22)
        for a in np.arange(5 + i % 3) * 2 * math.pi / (5 + i % 3):
            b = a + 0.51
            bar(
                (22 * math.cos(a), 22 * math.sin(a)),
                (38 * math.cos(b), 38 * math.sin(b)),
                w,
            )
    elif label == "Trestle":
        bar((-36, -19), (0, 24))
        bar((0, 24), (36, -19))
        bar((36, -19), (-36, -19))
        bar((-14, 7), (14, 7), 6, 2)
        bar((0, 7), (i * 2 - 10, -19), w, 6)
    elif label == "Eccentric":
        rim(0, 0, 33, n=23)
        rim(-9 - i * 0.8, 0, 13 + i * 0.3, n=14)
        bar((4 - i * 0.5, 0), (33, 8 - i), w, 4)
    elif label == "Switchback":
        z = 15 + i * 0.85
        pts = [(-43, 0), (-26, z), (-10, -z), (9, z), (27, -z), (43, 0)]
        for k, (a, b) in enumerate(itertools.pairwise(pts)):
            bar(a, b, w, 3 if k == i % 5 else 0)
    return parts


def case(i: int):
    if not 0 <= i < COUNT:
        raise ValueError("Expected a fresh index from 0 to 119")
    if i >= RIGID_COUNT:
        return probe(120 + i - RIGID_COUNT)
    name = FAMILIES[i % 6] + f"{i // 6:02d}"
    seed = 736527 + i
    rng = np.random.default_rng(seed)
    obj = Part(
        name,
        int(rng.integers(-452, -309)),
        int(rng.integers(-148, 138)),
        round(rng.uniform(-180, 180), 3),
        round(rng.uniform(17, 48), 2),
        11 + (i // 6) % 5,
        round(rng.uniform(0.42, 0.84), 3),
        INK,
        scale=round(rng.uniform(0.83, 1.08), 3),
    )
    return (obj,), round(rng.uniform(0.00024, 0.00087), 6), seed
