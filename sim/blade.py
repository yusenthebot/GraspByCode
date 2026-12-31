"""Audit whether the fingers ever press on a blade, separately from placement.

This is a simulation diagnostic and does not certify safe handling. Intended for
the static tool trials, with no scheduled launch forces.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .run import digest
from .scene import Part, compile_model, mj


def audit(directory: Path):
    score = json.loads((directory / "score.json").read_text())
    if any(i["release"] for i in score["inputs"]):
        raise ValueError("Blade metric is for static trials")
    if digest(directory / "states.npz") != score["record_sha256"]["states.npz"]:
        raise ValueError("State file changed")
    objects = {o["name"]: Part(**o) for o in score["inputs"]}
    with np.load(directory / "states.npz") as z:
        commands = z["actions"]
        expected = z["q"]
    model, data = compile_model(objects.values())
    tips = {model.geom(k).id for k in ("pad1", "pad2", "shank1", "shank2")}
    owners = {}
    for i, b in enumerate(model.geom_bodyid):
        body = model.body(b).name.split(":")[0]
        if body in ("Knife", "Scissors"):
            # The bolster ends 4 mm before the pivot on the knife. Scissor blades
            # project forward from the pivot. Use the actual point of contact.
            owners[i] = (b, body)
    readings = {
        k: {
            "touches": 0,
            "blade_steps": 0,
            "peak_blade_N": 0.0,
            "x_min_mm": None,
            "x_max_mm": None,
        }
        for k in objects
        if k in {"Knife", "Scissors"}
    }
    impulse = np.zeros(6)
    for i, u in enumerate(commands):
        data.ctrl[:] = u
        mj.mj_step(model, data)
        if (i + 1) % 20 == 0 and not np.allclose(
            data.qpos[:9], expected[(i + 1) // 20], rtol=0, atol=1e-8
        ):
            raise ValueError("Trajectory mismatch")
        touched = set()
        blade = set()
        for c in range(data.ncon):
            con = data.contact[c]
            g, h = con.geom
            if h in tips:
                g, h = h, g
            if g not in tips or h not in owners:
                continue
            mj.mj_contactForce(model, data, c, impulse)
            if impulse[0] <= 0.0001:
                continue
            b, name = owners[h]
            x = float(
                (con.pos - data.xpos[b])
                @ data.xmat[b].reshape(3, 3)[:, 0]
                * 1000
                / objects[name].scale
            )
            touched.add(name)
            m = readings[name]
            for fn, key in [(min, "x_min_mm"), (max, "x_max_mm")]:
                m[key] = fn(x, x if m[key] is None else m[key])
            if x > (-4 if name == "Knife" else 6.1):
                blade.add(name)
                m["peak_blade_N"] = max(m["peak_blade_N"], float(impulse[0]))
        for name in touched:
            readings[name]["touches"] += 1
        for name in blade:
            readings[name]["blade_steps"] += 1
    for name, r in readings.items():
        r["first_without_blade"] = (
            score["objects"][name]["first"]
            and r["touches"] > 0
            and not r["blade_steps"]
        )
    return readings


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", type=Path, nargs="+")
    for d in cli.parse_args().directories:
        r = audit(d)
        (d / "blade.json").write_text(json.dumps(r, indent=2) + "\n")
        print(d.name, r, flush=True)


if __name__ == "__main__":
    main()
