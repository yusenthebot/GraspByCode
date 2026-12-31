"""Held-out shapes, dynamic arrivals and controlled height changes for the evaluator."""

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np

from .scene import AQUA, INK, Part
from .tools import probe

PANELS = {"held": 160, "drops": 6, "hub": 216}
FAMILIES = (
    "Anchor",
    "Harp",
    "Bobbin",
    "Crystal",
    "Padlock",
    "Goblet",
    "Trident",
    "Cleat",
)


def geometry(name):
    if name.startswith(HEIGHT_FAMILIES):
        return height_geometry(name)
    if name[:-2] not in FAMILIES or not name[-2:].isdigit():
        raise ValueError(f"Unknown transfer shape: {name}")
    k = name[:-2]
    i = int(name[-2:])
    t = 9 + i % 5
    v = i % 8
    w = 5 + i % 4
    z = 5 + (i * 3) % 10
    parts = []

    def bar(a, b, width=w, h=0):
        x, y = a
        u, r = b
        parts.append(
            (
                "box",
                ((x + u) / 2, (y + r) / 2, h / 2),
                (math.hypot(u - x, r - y) / 2 + 0.26, width / 2, (t + h) / 2),
                math.degrees(math.atan2(r - y, u - x)),
                int(h > 0),
            )
        )

    def ring(x, y, r, start=0, end=360, width=w, h=0):
        a = np.deg2rad(np.linspace(start, end, 1 + math.ceil((end - start) / 15)))
        p = list(zip(x + r * np.cos(a), y + r * np.sin(a)))
        for left, right in pairwise(p):
            bar(left, right, width, h)

    def disk(x, y, r, h=0):
        parts.append(("cylinder", (x, y, h / 2), (r, (t + h) / 2), 0, int(h > 0)))

    if k == "Anchor":
        ring(0, 34, 8 + v / 2, width=5)
        bar((0, 26), (0, -30), w + 3)
        bar((-17 - v, 16), (17 + v, 16), 6, z)
        r = 28 + v / 2
        ring(0, 0, r, 198, 342)
        for s in [-1, 1]:
            bar((s * r * 0.95, -r * 0.31), (s * (r - 9), -7), 7)
    elif k == "Harp":
        a = 27 + v
        bar((-a, -24), (-a + 4, 28), 9, z)
        bar((-a, -24), (a, -24), 10)
        ring(a - 15, -9, 15, -90, 32, width=8)
        bar((a - 2, -1), (-a + 4, 28), 7)
        for x in np.linspace(-a + 14, a - 13, 3 + i % 3):
            bar((x, -24), (x, 28 - 29 * (x + a - 4) / (2 * a - 6)), 3)
    elif k == "Bobbin":
        r = 26 + v
        disk(0, 0, r)
        disk(0, 0, 10 + v * 0.65, z)
        for s in (-1, 1):
            bar((0, s * 3), (s * (r + 9), s * 4), w, z * (i % 2))
    elif k == "Crystal":
        for a in np.arange(6) * math.pi / 3:

            def pt(r, d=0, angle=a):
                return (
                    r * math.cos(angle) - d * math.sin(angle),
                    r * math.sin(angle) + d * math.cos(angle),
                )

            bar((0, 0), pt(36 + v), w)
            for s in (-1, 1):
                bar(pt(15 + v), pt(25 + v, 10 * s), 4)
        disk(0, 0, 8 + i % 6, z)
    elif k == "Padlock":
        r = 14 + v
        ring(0, 8, r, 0, 180, 6)
        for s in [-1, 1]:
            bar((s * r, 8), (s * r, -8), 6)
        bar((-27 - v, -19), (27 + v, -19), 29, z)
        disk(-10 + 2 * v, -19, 6, z + 2)
    elif k == "Goblet":
        r = 22 + v
        ring(0, 31, r, 180, 360, w)
        bar((-r, 31), (r, 31), 5)
        bar((0, 31 - r), (0, -34), w + 1, z)
        bar((-17 - v, -34), (17 + v, -34), 8)
    elif k == "Trident":
        bar((0, -47), (0, 39), w + 2)
        bar((-22 - v, 2), (22 + v, 2), 9, z)
        for s in [-1, 1]:
            bar((s * (22 + v), 2), (s * (18 + v), 33), w)
            bar((s * (18 + v), 33), (s * (12 + v), 26), 5)
    elif k == "Cleat":
        bar((-34, 0), (34, 0), 25)
        for s in [-1, 1]:
            disk(s * (20 + v), 0, 8, z)
            bar((s * (20 + v), 0), (s * (36 + v), s * 19), 9, z)
        bar((-9, 0), (9, 0), w, z / 2)
    assert parts
    return parts


def shape(j, i, rng):
    return Part(
        FAMILIES[j] + f"{i:02d}",
        int(rng.integers(-451, -308)),
        int(rng.integers(-152, 140)),
        round(rng.uniform(-180, 180), 2),
        round(rng.uniform(16, 52), 2),
        9 + i % 5,
        round(rng.uniform(0.39, 0.86), 3),
        AQUA,
        scale=round(rng.uniform(0.82, 1.1), 3),
    )


def case(key: str):
    """Generate one of the recorded trials with a local RNG."""
    panel, _, ordinal = key.partition("-")
    if panel not in PANELS or not ordinal.isdecimal() or int(ordinal) >= PANELS[panel]:
        raise ValueError(f"Invalid generalization trial: {key}")
    index = int(ordinal)
    if panel == "hub":
        return height_case(index)
    if panel == "held":
        a = index
        if a >= 128:
            return probe(480 + a - 128)
        seed = 539140 + a
        rng = np.random.default_rng(seed)
        return (
            (shape(a % 8, a // 8, rng),),
            round(rng.uniform(0.00023, 0.00090), 6),
            seed,
        )
    if panel == "drops":
        i = index
        seed = 833220 + i
        rng = np.random.default_rng(seed)
        scene = []
        for a, j in enumerate(rng.permutation(8)):
            o = shape(j, 16 + i, rng)
            o = replace(o, scale=round(rng.uniform(0.81, 0.96), 3))
            if a < 3:
                x, y = [(-388, -64), (-453, 78), (-312, 106)][a]
                o = replace(o, x=x, y=y)
            else:
                b = a - 3
                y = [-219, -6, 177, -128, 71][b]
                o = replace(
                    o,
                    x=-826 - (b // 4) * 120,
                    y=y,
                    z=240 + 31 * (b % 4),
                    release=2.42 + 8.25 * b,
                    velocity=(
                        round(rng.uniform(1.42, 1.55) + 0.38 * (b // 4), 3),
                        -y * 0.0006,
                        0.24,
                    ),
                    spin=round(rng.uniform(-4, 4), 2),
                )
            scene.append(o)
        return tuple(scene), round(rng.uniform(0.00032, 0.00072), 6), seed
    raise ValueError(key)


HEIGHT_FAMILIES = ("Yoke", "Crosswheel", "Dovetail")
HEIGHT_LEVELS = (0, 0.5, 1)


def height_geometry(name: str):
    kind = name[:-3]
    i = int(name[-2:])
    depth = 10 + i % 5
    rise = HEIGHT_LEVELS[int(name[-3])] * depth
    radius = 10 + i % 6
    w = 8 + i % 4
    parts = []

    def rail(x, y, u, v, W=w):
        parts.append(
            (
                "box",
                ((x + u) / 2, (y + v) / 2, 0),
                (math.hypot(u - x, v - y) / 2, W / 2, depth / 2),
                math.degrees(math.atan2(v - y, u - x)),
                0,
            )
        )

    if kind == "Yoke":
        rail(-34, 0, 34, 0, w + 4)
        for s in (-1, 1):
            rail(34 * s, -26, 34 * s, 26)
            for v in (-1, 1):
                rail(34 * s, 26 * v, 22 * s, 26 * v, 6)
    if kind == "Crosswheel":
        for j in range(4):
            a = j * math.pi / 2
            x, y = math.cos(a), math.sin(a)
            rail(0, 0, x * 35, y * 35)
            rail(35 * x - 12 * y, 35 * y + 12 * x, 35 * x + 12 * y, 35 * y - 12 * x)
    if kind == "Dovetail":
        rail(-32, 0, 32, 0)
        for s in (-1, 1):
            for v in (-1, 1):
                rail(29 * s, 0, 42 * s, v * (19 + i % 6))
    parts.append(("cylinder", (0, 0, rise / 2), (radius, (depth + rise) / 2), 0, 1))
    return parts


def height_case(a: int):
    p = a // 3
    i = p // 3
    seed = 153304 + p
    rng = np.random.default_rng(seed)
    name = HEIGHT_FAMILIES[p % 3] + str(a % 3) + f"{i:02}"
    o = Part(
        name,
        int(rng.integers(-440, -324)),
        int(rng.integers(-142, 138)),
        float(rng.uniform(-180, 180)),
        float(rng.uniform(21, 41)),
        10 + i % 5,
        float(rng.uniform(0.42, 0.83)),
        INK,
        scale=round(rng.uniform(0.83, 1.06), 3),
    )
    return (o,), round(rng.uniform(0.00023, 0.00081), 6), seed
