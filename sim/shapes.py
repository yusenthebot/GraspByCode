"""Compound colliders shared by the solver and the movie. Millimetres, degrees."""

from math import atan2, cos, hypot, pi, sin, tan

# Nominal height and mass. Each template is a single free body.
DEV = {
    "Clevis": (14, 29),
    "Dogbone": (13, 32),
    "Pulley": (13, 29),
    "Rake": (10, 23),
    "Hinge": (16, 33),
    "Crank": (12, 30),
    "Slotted": (12, 27),
    "Spanner": (10, 31),
}
NOVEL = {
    "Carabiner": (13, 21),
    "Rotor": (12, 28),
    "Serpentine": (14, 23),
    "Flange": (15, 36),
    "ClipRail": (11, 27),
    "Tripod": (17, 28),
    "Crown": (14, 34),
    "Keyplate": (10, 23),
    "Link": (12, 26),
    "Clamp": (13, 38),
    "Anvil": (16, 41),
    "Caliper": (11, 27),
}


# Reserved after the first crossover, prior to evaluating the next proposal.
RESERVE = {
    "Hanger": (10, 25),
    "Spectacles": (9, 19),
    "Bulldog": (12, 35),
    "Shuttle": (13, 27),
    "Bow": (12, 25),
    "Butterfly": (18, 38),
    "Opener": (10, 28),
    "Impeller": (14, 37),
}


# Four families outside the proposal search. Each specimen changes internal geometry.
FAMILY = ("Rosette", "TuningFork", "Paddle", "Ladder")
TRANSFER = {f"{k}{i:02d}": (11 + i % 5, 23 + i) for k in FAMILY for i in range(12)}


# Unseen shape families for testing whether distance normalization is necessary.
LAST_FAMILIES = ("TwinLoop", "Scroll", "Buckle", "FanKey")
UNSEEN = {f"{k}{i:02d}": (10 + i % 6, 20 + i) for k in LAST_FAMILIES for i in range(10)}


def geometry(name):
    from . import fresh, generalization

    if name.startswith(generalization.FAMILIES + generalization.HEIGHT_FAMILIES):
        return generalization.geometry(name)

    if name.startswith(fresh.FAMILIES):
        return fresh.geometry(name)
    h, _ = (DEV | NOVEL | RESERVE | TRANSFER | UNSEEN)[name]
    parts = []

    def box(x, y, w, l, angle=0, z=0, thick=h, mat=0):
        parts.append(("box", (x, y, z), (w / 2, l / 2, thick / 2), angle, mat))

    def disk(x, y, r, z=0, thick=h, mat=0):
        parts.append(("cylinder", (x, y, z), (r, thick / 2), 0, mat))

    def bar(x, y, u, v, w, mat=0, z=0, thick=h):
        box(
            (x + u) / 2,
            (y + v) / 2,
            hypot(u - x, v - y) + 0.2,
            w,
            atan2(v - y, u - x) * 180 / pi,
            z,
            thick,
            mat,
        )

    def polar(r, a):
        return r * cos(a * pi / 180), r * sin(a * pi / 180)

    def arc(x, y, r, w, start=0, sweep=360, n=24, mat=0, z=0, thick=h):
        for i in range(n):
            a = start + sweep * (i + 0.5) / n
            u, v = polar(r, a)
            box(
                x + u,
                y + v,
                w,
                2 * (r + w / 2) * tan(pi * sweep / (360 * n)) + 0.12,
                a,
                z,
                thick,
                mat,
            )

    signs = (-1, 1)
    if name in UNSEEN:
        k, i = name[:-2], int(name[-2:])
        if k == "TwinLoop":
            # Two complete holes and a raised, off-center link.
            for side in signs:
                arc(26 * side, 0, 16 + i % 4, 7 + i % 3, n=18)
            box(0, 0, 29, 8 + i % 4, mat=1)
            disk(i - 4, 0, 6, 3, h + 6, 1)
        elif k == "Scroll":
            radius = 17 + i % 6
            # One half-turn of symmetry. Each end curves back towards the link.
            for side in signs:
                arc(
                    side * radius,
                    0,
                    radius,
                    7 + i % 4,
                    180 if side > 0 else 0,
                    250 + i * 6,
                    n=19,
                )
            disk(0, 0, 6)
        elif k == "Buckle":
            radius = 25 + i
            for side in signs:
                box(0, side * radius, 87, 7)
                box(side * 40, 0, 7, 2 * radius)
            bar(-12 + 2 * i, -radius, -12 + 2 * i, radius, 9, 1, 3, h + 6)
            box(9, 0, 45, 6, z=1.5, thick=h + 3, mat=1)
        else:
            bar(-50, 0, 3, 0, 10 + i % 4)
            disk(-44, 0, 9, 2, h + 4, 1)
            disk(0, 0, 10)
            for j in range(5):
                angle = (j - 2) * (22 + i)
                bar(0, 0, *polar(44 + i % 5, angle), 7, 1 if j % 2 else 0)
    elif name in TRANSFER:
        family, i = name[:-2], int(name[-2:])
        sign = 1 if i % 2 else -1
        if family == "Rosette":
            r, spokes = 32 + i % 6, 3 + i % 5
            arc(0, 0, r, 7 + i % 4, n=26)
            disk(0, 0, 9, 2, h + 4, 1)
            for j in range(spokes):
                bar(0, 0, *polar(r, 360 * j / spokes), 6 + i % 4)
        elif family == "TuningFork":
            half = 14 + i
            bar(-53, 0, -9, 0, 8 + i % 6, 1)
            bar(-13, -half, -13, half, 10)
            for side in signs:
                bar(
                    -13, side * half, 37 + side * sign * (i % 6), side * half, 7 + i % 3
                )
            disk(-49, 0, 8)
        elif family == "Paddle":
            bar(-54, 0, 30, 0, 9 + i % 5, 1)
            arc(21, 0, 18 + i, 8, n=22)
            for side in signs:
                bar(-4, 0, 20, side * (18 + i), 5)
            box(-37, 0, 31, 16, 0, 3, h + 6, 1)
        else:
            w = 17 + i
            for side in signs:
                box(0, side * w, 91, 7 + i % 5)
            for j in range(3 + i % 3):
                x = -39 + 78 * j / (2 + i % 3)
                bar(x, -w, x, w, 6, 1, 1.5 if j % 2 else 0, h + 3 if j % 2 else h)
    elif name == "Clevis":
        box(0, -31, 87, 13)
        for s in signs:
            box(s * 37, 4, 13, 59)
            disk(s * 37, 33, 6.5)
    elif name == "Dogbone":
        box(0, 0, 72, 11, mat=1)
        for s in signs:
            disk(36 * s, 0, 15)
    elif name == "Pulley":
        arc(0, 0, 36, 9, n=28)
        disk(0, 0, 12)
        for a in range(0, 360, 90):
            bar(0, 0, *polar(34, a), 8, 1)
    elif name == "Rake":
        box(-24, 0, 68, 12, mat=1)
        box(12, 0, 11, 75)
        for i in range(-2, 3):
            box(34, 17 * i, 34, 6)
    elif name == "Hinge":
        box(-25, -23, 51, 36)
        box(26, 24, 48, 34)
        box(0, 0, 15, 67, mat=1)
    elif name == "Crank":
        box(0, 0, 74, 12)
        for s in signs:
            box(s * 32, s * 18, 12, 40)
            disk(32 * s, 34 * s, 9, mat=1)
    elif name == "Slotted":
        for s in signs:
            box(0, s * 29, 94, 10)
            box(s * 41, 0, 12, 49)
        box(-15, 0, 9, 51, mat=1)
    elif name == "Spanner":
        box(0, 0, 67, 11, mat=1)
        arc(-35, 0, 13, 8, n=16)
        arc(33, 0, 17, 9, 47, 266, 16)
    elif name == "Carabiner":
        arc(-22, 0, 23, 9, 90, 180, 15)
        arc(22, 0, 15, 9, -90, 180, 12)
        for s in signs:
            bar(-22, 23 * s, 22, 15 * s, 9, int(s > 0))
    elif name == "Rotor":
        disk(0, 0, 13)
        for a in range(0, 360, 120):
            bar(0, 0, *polar(40, a), 12)
            bar(*polar(38, a), *polar(43, a + 27), 15, 1)
    elif name == "Serpentine":
        arc(-21, 0, 21, 11, 0, 225, 17)
        arc(21, 0, 21, 11, 180, 225, 17)
    elif name == "Flange":
        arc(0, 0, 31, 13, n=8)
        for a in range(45, 360, 90):
            x, y = polar(37, a)
            disk(x, y, 9)
            disk(x, y, 5, h / 2 + 2, 4, 1)
    elif name == "ClipRail":
        for s in signs:
            box(0, 23 * s, 99, 8)
            box(-45, 13 * s, 9, 22)
            box(45, 17 * s, 9, 14)
        box(-45, 0, 9, 8)
        box(22, 0, 13, 40, mat=1)
    elif name == "Tripod":
        for a in range(0, 360, 120):
            x, y = polar(42, a)
            bar(0, 0, x, y, 11, z=4, thick=9)
            disk(x, y, 10, mat=1)
        disk(0, 0, 15, z=6, thick=12)
    elif name == "Crown":
        arc(0, 0, 32, 9, n=24)
        for a in range(0, 360, 30):
            box(*polar(39, a), 12, 10, a)
        for a in (45, 135):
            box(0, 0, 58, 8, a, mat=1)
    elif name == "Keyplate":
        arc(-22, 0, 24, 9, n=18)
        box(27, 0, 50, 13)
        for x, y in ((24, 10), (45, 16)):
            box(x, y, 9, 2 * y, mat=1)
    elif name == "Link":
        for s in signs:
            arc(s * 25, 0, 20, 9, n=18, mat=int(s > 0))
        box(0, 0, 12, 14, mat=1)
    elif name == "Clamp":
        arc(-5, 0, 34, 13, 68, 224, 18)
        for s in signs:
            box(21, s * 32, 34, 13)
        box(29, 15, 9, 32, mat=1)
        box(29, 0, 21, 7, mat=1)
    elif name == "Anvil":
        box(0, 0, 35, 21)
        for s in signs:
            box(s * 31, 0, 29, 59 if s > 0 else 36)
            box(s * 31, 0, 20, 28, 0, 10, 5, 1)
    elif name == "Caliper":
        box(0, -19, 111, 11, mat=1)
        for x in (-40, 13):
            box(x, 0, 10, 47)
            bar(x, 21, x + 9, 32, 6)
        box(13, -19, 24, 22, 0, 5, 7)
    elif name == "Hanger":
        for d in signs:
            bar(0, 14, d * 62, -13, 7)
        box(0, -13, 126, 6)
        bar(0, 14, 0, 26, 6, 1)
        arc(11, 26, 11, 6, -12, 194, 16, 1)
    elif name == "Spectacles":
        for d in signs:
            arc(d * 32, 0, 25, 6, n=24)
            box(d * 59, 0, 8, 12, mat=1)
            bar(d * 59, 0, -d * 37, 10 * d, 5, 1, 5.75, 3)
        box(0, 4, 12, 6)
    elif name == "Bulldog":
        box(0, -18, 65, 24)
        for d in signs:
            bar(d * 26, -8, d * 14, 29, 5, 1)
            disk(d * 26, -8, 6)
        box(0, 29, 32, 5, mat=1)
        box(0, -25, 68, 5, 0, 6, 4, 1)
    elif name == "Shuttle":
        disk(-32, 0, 16)
        box(-14, 0, 25, 21, mat=1)
        for i in range(-2, 3):
            bar(-3, 4 * i, 40, 17 * i, 5)
        box(40, 0, 6, 72, mat=1)
        box(23, 0, 5, 54)
    elif name == "Bow":
        for d in signs:
            bar(0, 0, d * 39, 31, 10)
            bar(0, 0, d * 39, -31, 10)
            box(d * 39, 0, 10, 66)
        disk(0, 0, 14, 3, 17, 1)
    elif name == "Butterfly":
        arc(0, 0, 15, 12, n=18, mat=1)
        for d in signs:
            box(d * 32, 0, 32, 14, -22)
            box(d * 46, -d * 5, 15, 25, 0, 3, 22)
    elif name == "Opener":
        box(-22, 0, 68, 14, 0, 1, 12)
        disk(-54, 0, 7, 1, 12)
        arc(30, 0, 23, 8, n=26, mat=1)
        box(16, 0, 13, 15, 0, 1, 8, 1)
        box(47, 0, 8, 15, 0, -1, 6, 1)
    elif name == "Impeller":
        disk(0, 0, 20)
        disk(0, 0, 12, 7, 13, 1)
        for j in range(0, 360, 72):
            bar(*polar(16, j), *polar(44, j + 32), 14)
            bar(*polar(44, j + 32), *polar(47, j + 52), 11)
    else:
        raise ValueError(name)
    return parts
