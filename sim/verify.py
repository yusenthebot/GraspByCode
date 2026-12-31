"""Resimulate only actuator requests and launch forces in a fresh model, then compare traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import analyze
from .run import digest
from .scene import Part, compile_model, mj


def verify(directory: Path):
    meta = json.loads((directory / "run.json").read_text())
    recorded = json.loads((directory / "score.json").read_text())
    for key in ("run.json", "states.npz"):
        value = recorded["record_sha256"][key]
        if digest(directory / key) != value:
            raise ValueError(f"File changed: {key}")
    with np.load(directory / "states.npz") as data:
        z = dict(data)
    m, d = compile_model([Part(**o) for o in meta["parts"]])
    if np.any(m.eq_type == mj.mjtEq.mjEQ_WELD) or m.nmocap or m.nu != 9:
        raise ValueError("Unexpected coupling or actuator count")
    _check_drive(m)
    peaks = np.zeros(6)
    score = analyze(m, meta, z)
    if any(recorded[k] != json.loads(json.dumps(v)) for k, v in score.items()):
        raise ValueError("Metric mismatch")
    dt = m.opt.timestep
    if not np.isclose(dt, meta["dt"]):
        raise ValueError("Step mismatch")
    measured = np.array([t[0] for t in meta["marks"]])
    ids = np.array([m.body(k).id for k in meta["bodies"]])
    corrections = {
        key: 0.0 for key in ("q", "v", "force", "pos", "quat", "flex", "ctrl")
    }

    def compare(k, j, values):
        err = float(np.max(np.abs(z[k][j] - values), initial=0.0))
        if not np.isfinite(err):
            raise ValueError("Invalid state")
        corrections[k] = max(corrections[k], err)

    forces = {}
    for o in meta["parts"]:
        if not o["release"]:
            continue
        start = round(o["release"] / dt)
        stop = start + round(0.024 / dt)
        b = m.body(o["name"]).id
        basis = d.ximat[b].reshape(3, 3)
        moment = basis @ (m.body_inertia[b] * basis[2]) * o["spin"]
        force = np.r_[m.body_mass[b] * np.asarray(o["velocity"]), moment] / (
            (stop - start) * dt
        )
        d.xfrc_applied[b, 2] = m.body_mass[b] * 9.81
        forces.setdefault(start, []).append((b, force))
        forces.setdefault(stop, []).append((b, 0.0))
    if measured[-1] != len(z["actions"]):
        raise ValueError("Unrecorded tail")
    compare("q", 0, d.qpos[:9])
    compare("v", 0, d.qvel[:9])
    # Independently integrate contact impulses. Do not use the recorded normal trace as input.
    tags = np.full(m.ngeom + 1, -1, int)
    sheets = np.full(m.nflex + 1, -1, int)
    lookup = {p["name"]: j for j, p in enumerate(meta["parts"])}
    for name, k in lookup.items():
        if name in meta["cloth"]:
            sheets[mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)] = k
        else:
            tags[np.flatnonzero(m.body_rootid[m.geom_bodyid] == m.body(name).id)] = k
    observed = np.full(len(z["actions"]), -1, int)
    for e in meta["events"]:
        observed[round(e["start"] / dt) : round(e["end"] / dt)] = lookup[e["name"]]
    pads = [m.geom("pad1").id, m.geom("pad2").id]
    actual = np.zeros_like(z["normal"])
    impulse = np.zeros(6)
    idx = 0
    for i, action in enumerate(z["actions"]):
        for b, value in forces.get(i, ()):
            d.xfrc_applied[b] = value
        d.ctrl[:] = action
        mj.mj_step(m, d)
        _peaks(d, peaks)
        if observed[i] != -1 and d.ncon:
            for side, pad in enumerate(pads):
                for cid in np.flatnonzero((d.contact.geom == pad).any(1)):
                    c = d.contact[cid]
                    other = 1 if c.geom[0] == pad else 0
                    obj = (
                        tags[c.geom[other]]
                        if c.geom[other] >= 0
                        else sheets[c.flex[other]]
                    )
                    if obj == observed[i]:
                        mj.mj_contactForce(m, d, cid, impulse)
                        actual[i, side] += max(0.0, impulse[0])
        # mj_step leaves derived frames at the beginning of the interval.
        if i == measured[idx]:
            compare("pos", idx, d.xpos[ids])
            compare("quat", idx, d.xquat[ids])
            compare("flex", idx, d.flexvert_xpos)
            idx += 1
        if i + 1 == measured[idx]:
            compare("q", idx, d.qpos[:9])
            compare("v", idx, d.qvel[:9])
            compare("ctrl", idx, d.ctrl)
            compare("force", idx, d.actuator_force)
    mj.mj_kinematics(m, d)
    mj.mj_flex(m, d)
    compare("pos", idx, d.xpos[ids])
    compare("quat", idx, d.xquat[ids])
    compare("flex", idx, d.flexvert_xpos)
    if any(w.number for w in d.warning) or d.xfrc_applied.any():
        raise RuntimeError("Unstable or incomplete run")
    corrections["pad_loads"] = float(np.max(np.abs(actual - z["normal"])))
    if max(corrections.values()) > 1e-8:
        raise ValueError(f"Diverged from recorded dynamics {corrections}")
    result = {
        "steps": len(z["actions"]),
        "samples": len(measured),
        "pad_samples": len(actual),
        "max_abs_error": corrections,
        "welds": 0,
        "mocap": 0,
        "launch_pulses": len(meta["flights"]),
        "controller": recorded["source_sha256"],
    }

    if np.max(np.abs(z["actions"][:, 7:].sum(axis=1))) > 1e-12:
        raise ValueError("The opposing jaw targets must come from a single opening")
    result["drive_1khz"] = {
        "constraint": "finger_joint1 + finger_joint2 = 0",
        "max_center_mm": float(peaks[0] * 1000),
        "max_slider_travel_mm": float(peaks[1] * 1000),
        "max_arm_speed_rad_s": float(peaks[2]),
        "max_slider_speed_m_s": float(peaks[3]),
        "max_actuator_torque_Nm": float(peaks[4]),
        "max_slider_force_N": float(peaks[5]),
    }
    root = Path(__file__).parent
    if recorded["scenario"] == "film":
        reference = json.loads((root / "results/one.json").read_text())
        if recorded["source_sha256"] != reference["source_sha256"]:
            reference = json.loads((root / "results/golf.json").read_text())
    else:
        reference = json.loads((root / "reference.json").read_text())
    if (
        recorded["scenario"] == reference["scenario"]
        and meta["seed"] == reference["seed"]
    ):
        result["matches_demo"] = (
            recorded["record_sha256"]["states.npz"] == reference["states_sha256"]
            and recorded["source_sha256"] == reference["source_sha256"]
        )
    return result


def _check_drive(m):
    """Only internal flex constraints and the mechanical relation between the fingers are valid."""
    gear = np.flatnonzero(m.eq_type == mj.mjtEq.mjEQ_JOINT)
    if len(gear) != 1 or np.count_nonzero(m.eq_type != mj.mjtEq.mjEQ_FLEX) != 1:
        raise ValueError("Unexpected equality in the geared arm")
    i = int(gear[0])
    if (
        int(m.eq_obj1id[i]) != m.joint("finger_joint1").id
        or int(m.eq_obj2id[i]) != m.joint("finger_joint2").id
        or not np.array_equal(m.eq_data[i, :5], [0, -1, 0, 0, 0])
        or not m.eq_active0[i]
    ):
        raise ValueError("Wrong jaw linkage")


def _peaks(d, peaks):
    fingers = d.qpos[7:9]
    current = (
        abs(fingers[0] + fingers[1]) * 0.5,
        max(abs(fingers[0]), abs(fingers[1])),
        abs(d.qvel[:7]).max(),
        abs(d.qvel[7:9]).max(),
        abs(d.actuator_force[:7]).max(),
        abs(d.actuator_force[7:9]).max(),
    )
    np.maximum(peaks, current, out=peaks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+", type=Path)
    a = p.parse_args()
    for directory in a.directories:
        result = verify(directory)
        (directory / "independent.json").write_text(json.dumps(result, indent=2) + "\n")
        print(directory.name, result, flush=True)


if __name__ == "__main__":
    main()
