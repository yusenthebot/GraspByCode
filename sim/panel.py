"""Preregistered development and shape-disjoint tests. No geometry metadata enters a policy."""

from dataclasses import replace

import numpy as np

from . import fresh, generalization
from .cases import layout, sample
from .scene import AMBER, AQUA, BLUE, INK, RED, SNOW, Part
from .shapes import DEV, NOVEL, RESERVE


def part(name, x, y, a, **kw):
    h, m = (DEV | NOVEL | RESERVE)[name]
    tint = [RED, INK, AQUA, AMBER, SNOW, BLUE][
        list(DEV | NOVEL | RESERVE).index(name) % 6
    ]
    return replace(Part(name, x, y, a, m, h, 0.62, tint), **kw)


def randomized(name, x, y, rng):
    scale = round(rng.uniform(0.83, 1.11), 4)
    base = part(name, x, y, round(rng.uniform(-180, 180), 2))
    return replace(
        base,
        scale=scale,
        grams=round(base.grams * scale**3 * rng.uniform(0.7, 1.4), 2),
        friction=round(rng.uniform(0.39, 0.85), 3),
    )


def scene(key):
    if key.partition("-")[0] in generalization.PANELS:
        return generalization.case(key)
    if key.startswith("fresh-"):
        return fresh.case(int(key[6:]))
    if key.startswith("unseen-"):
        from .shapes import LAST_FAMILIES, UNSEEN

        i = int(key.split("-")[1])
        seed = 812500 + i
        rng = np.random.default_rng(seed)
        name = f"{LAST_FAMILIES[i % 4]}{i // 4:02d}"
        h, g = UNSEEN[name]
        p = Part(
            name,
            int(rng.integers(-448, -312)),
            int(rng.integers(-150, 137)),
            float(rng.uniform(-180, 180)),
            round(g * rng.uniform(0.8, 1.3), 2),
            h,
            round(rng.uniform(0.42, 0.82), 3),
            BLUE,
            scale=round(rng.uniform(0.82, 1.11), 3),
        )
        return (p,), round(rng.uniform(0.00024, 0.00088), 6), seed
    if key.startswith("aperture-"):
        from .shapes import TRANSFER

        i = int(key.split("-")[1])
        seed = 723090 + i
        rng = np.random.default_rng(seed)
        j = i // 8
        names = (
            "Pulley",
            f"Rosette{j:02d}",
            f"Ladder{j:02d}",
            "Impeller",
            "Bow",
            "Hanger",
            "Crown",
            "Spectacles",
        )
        name = names[i % 8]
        h, g = (DEV | NOVEL | RESERVE | TRANSFER)[name]
        p = Part(
            name,
            int(rng.integers(-451, -318)),
            int(rng.integers(-149, 138)),
            float(rng.uniform(-180, 180)),
            round(g * rng.uniform(0.8, 1.25), 2),
            h,
            round(rng.uniform(0.44, 0.86), 3),
            AQUA,
            scale=round(rng.uniform(0.88, 1.08), 3),
        )
        return (p,), round(rng.uniform(0.00023, 0.0009), 6), seed
    if key.startswith("transfer-"):
        from .shapes import FAMILY, TRANSFER

        i = int(key.split("-")[1])
        seed = 483300 + i
        rng = np.random.default_rng(seed)
        name = f"{FAMILY[i % 4]}{i // 4:02d}"
        h, g = TRANSFER[name]
        p = Part(
            name,
            int(rng.integers(-449, -314)),
            int(rng.integers(-154, 140)),
            float(rng.uniform(-180, 180)),
            round(g * rng.uniform(0.8, 1.25), 2),
            h,
            round(rng.uniform(0.42, 0.85), 3),
            AQUA,
            scale=round(rng.uniform(0.85, 1.08), 3),
        )
        return (p,), round(rng.uniform(0.00023, 0.0009), 6), seed
    if key.startswith("pile-"):
        return pile(int(key.split("-")[1]))
    if key.startswith(("reserve-", "crowd-", "handle-")):
        return additional(key)
    if key == "tools":
        from .tools import TOOLS

        return TOOLS[:3], 0.00039, 92
    if key.startswith("probe-"):
        from .tools import probe

        return probe(int(key.split("-")[1]))
    if key in ("live", "desk", "stream", "impact", "tight", "difficult"):
        return layout(key), 0.0003, 12
    task, index = key.split("-")
    i = int(index)
    seed = {"train": 7050, "novel": 27012, "mix": 4751, "classic": 1942}[task] + i
    rng = np.random.default_rng(seed)
    if task == "classic":
        return (*sample(seed, "test"), seed)
    if task == "mix":
        # Three distinct objects. Throw the last one into an empty lane.
        chosen = rng.choice(list(NOVEL), 3, replace=False)
        a, b, c = [
            randomized(str(k), int(rng.integers(-427, -316)), y, rng)
            for k, y in zip(chosen, (-137, 4, 145))
        ]
        parts = (
            a,
            b,
            replace(
                c,
                x=-826,
                release=2.61,
                z=258,
                velocity=(rng.uniform(1.43, 1.63), rng.uniform(-0.08, 0.07), 0.25),
                spin=rng.uniform(-4, 4),
            ),
        )
    else:
        pool = DEV if task == "train" else NOVEL
        name = list(pool)[i % len(pool)]
        parts = (
            randomized(
                name, int(rng.integers(-457, -309)), int(rng.integers(-167, 138)), rng
            ),
        )
    return parts, round(rng.uniform(0.00023, 0.00089), 6), seed


def additional(key):
    """New shapes and disturbances. No data here are imported by either policy."""
    task, i = key.split("-")
    i = int(i)
    seed = {"reserve": 91128, "crowd": 45473, "handle": 39240}[task] + i
    rng = np.random.default_rng(seed)
    if task == "handle":
        from .tools import TOOLS

        k = i % 2
        parts = (
            replace(
                TOOLS[k],
                x=int(rng.integers(-447, -315)),
                y=int(rng.integers(-158, 145)),
                yaw=round(rng.uniform(-180, 180), 2),
                scale=round(rng.uniform(0.86, 1.065), 4),
                grams=round(TOOLS[k].grams * rng.uniform(0.73, 1.34), 3),
                friction=round(rng.uniform(0.42, 0.75), 3),
            ),
        )
    elif task == "reserve":
        parts = (
            randomized(
                list(RESERVE)[i % len(RESERVE)],
                int(rng.integers(-454, -305)),
                int(rng.integers(-148, 141)),
                rng,
            ),
        )
    else:
        chosen = rng.choice(list(RESERVE), 3, replace=False)
        a, b, c = [
            randomized(str(k), int(rng.integers(-425, -314)), y, rng)
            for k, y in zip(chosen, (-148, 4, 154))
        ]
        parts = (
            a,
            b,
            replace(
                c,
                x=-813,
                z=260,
                release=round(rng.uniform(1.05, 3.86), 3),
                velocity=(rng.uniform(1.4, 1.67), rng.uniform(-0.19, 0.07), 0.23),
                spin=rng.uniform(-6, 6),
            ),
        )
    return parts, round(rng.uniform(0.00029, 0.00091), 6), seed


def pile(i):
    """Six paired, previously unrun bin-filling sequences. Three starts, nine arrivals."""
    from .reel import sequence

    seed = 36519 + i
    rng = np.random.default_rng(seed)
    stations, _, _ = sequence("film")
    parts = []
    for name, slot in zip(rng.permutation(list(NOVEL)), stations[:12], strict=True):
        p = part(
            str(name),
            slot.x,
            slot.y,
            round(float(rng.uniform(-180, 180)), 2),
            scale=round(float(rng.uniform(0.82, 0.97)), 4),
        )
        if slot.release:
            p = replace(
                p,
                z=slot.z,
                velocity=slot.velocity,
                release=round(slot.release + rng.uniform(-0.18, 0.18), 3),
                spin=round(float(rng.uniform(-5, 5)), 2),
            )
        parts.append(p)
    return tuple(parts), 0.00042, seed


PANELS = {
    **generalization.PANELS,
    "fresh": fresh.COUNT,
    "unseen": 40,
    "aperture": 64,
    "transfer": 48,
    "pile": 6,
    "reserve": 64,
    "crowd": 12,
    "handle": 32,
    "probe": 32,
    "train": 32,
    "novel": 96,
    "mix": 16,
    "classic": 10,
}
