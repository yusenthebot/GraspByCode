"""Check contacts and containment independently of the controller or renderer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import BIN, INSIDE, RIM, Part, compile_model, mj


def rot(q):
    return Rotation.from_quat(q, scalar_first=True).as_matrix()


def extremes(model, meta, z, name, where):
    """World AABB from every collision primitive or every simulated flex vertex."""
    if name in meta["cloth"]:
        a, b = meta["cloth"][name]
        xyz = z["flex"][where, a:b]
        r = model.flex_radius[list(meta["cloth"]).index(name)]
        return xyz.min(1) - r, xyz.max(1) + r
    j = meta["bodies"].index(name)
    for child in meta["bodies"]:
        if child.startswith(name + ":"):
            # Report the union of the two moving envelopes, including at dwell.
            lo, hi = extremes(model, meta, z, child, where)
            own_lo, own_hi = rigid_bounds(model, z, name, where, j)
            return np.minimum(own_lo, lo), np.maximum(own_hi, hi)
    return rigid_bounds(model, z, name, where, j)


def rigid_bounds(model, z, name, where, j):
    t = z["pos"][where, j]
    Q = rot(z["quat"][where, j])
    lower, upper = [], []
    for i in np.flatnonzero(
        (model.geom_bodyid == model.body(name).id) & (model.geom_contype != 0)
    ):
        p = t + Q @ model.geom_pos[i]
        basis = Q @ rot(model.geom_quat[i])
        a, b, _ = model.geom_size[i]
        kind = mj.mjtGeom(model.geom_type[i]).name
        if kind == "mjGEOM_BOX":
            r = np.abs(basis) @ model.geom_size[i]
        elif kind == "mjGEOM_ELLIPSOID":
            r = np.linalg.norm(basis * model.geom_size[i], axis=2)
        elif kind in ("mjGEOM_CAPSULE", "mjGEOM_CYLINDER"):
            u = np.abs(basis[:, :, 2])
            r = b * u + a * (
                np.sqrt(np.maximum(0, 1 - u**2)) if kind == "mjGEOM_CYLINDER" else 1.0
            )
        elif kind == "mjGEOM_SPHERE":
            r = a
        else:
            raise ValueError(kind)
        lower.append(p - r)
        upper.append(p + r)
    return np.min(lower, axis=0), np.max(upper, axis=0)


def containment(model, r, z, name, where):
    low, high = extremes(model, r, z, name, where)
    bounds = np.minimum(
        low - np.r_[BIN - INSIDE, 0.008], np.r_[BIN + INSIDE, RIM] - high
    )
    return bounds.min(1)


# Submillimetre tolerance for finite contact compliance, including the floor of the box.
TOL = 0.0005


def stability(model, r, z, name, where):
    """Worst point displacement over a dwell window, including rotation."""
    if name in r["cloth"]:
        a, b = r["cloth"][name]
        return float(
            np.linalg.norm(np.ptp(z["flex"][where, a:b], axis=0), axis=1).max()
        )
    j = r["bodies"].index(name)
    centers = z["pos"][where, j]
    R = rot(z["quat"][where, j])
    # Use a bounding sphere to conservatively include the rotation of every part.
    i = model.body(name).id
    radius = max(
        np.linalg.norm(model.geom_pos[g]) + model.geom_rbound[g]
        for g in np.flatnonzero((model.geom_bodyid == i) & (model.geom_contype != 0))
    )
    return float(
        np.linalg.norm(np.ptp(centers, axis=0))
        + radius * np.linalg.norm(np.ptp(R, axis=0))
    )


def analyze(m, r, z):
    """Credit requires a two-pad carry, a deliberate release, and retention after settling."""
    dt = r["dt"]
    frames = np.asarray([record[0] for record in r["marks"]], dtype=int)
    step = round(0.02 / dt)
    if not np.array_equal(frames, np.arange(len(frames)) * step):
        raise ValueError("Frame drop")
    if not all(np.isfinite(values).all() for values in z.values()):
        raise ValueError("Nonfinite state")
    if len(z["normal"]) != round(r["seconds"] / dt):
        raise ValueError("Missing contact samples")
    items = [o["name"] for o in r["parts"]]
    # Half-second dwell measured against the full collision shape, not just a center.
    dwell = slice(-26, None)
    scores = {}
    for name in items:
        margin = float(containment(m, r, z, name, dwell).min())
        drift = max(
            stability(m, r, z, n, dwell)
            for n in [name] + [b for b in r["bodies"] if b.startswith(name + ":")]
        )
        scores[name] = {
            "inside": bool(margin >= -TOL),
            "clearance_mm": round(1000 * margin, 4),
            "drift_mm": round(1000 * drift, 4),
            "sweeps": 0,
            "attempts": 0,
            "first": False,
            "delivered": False,
        }
    attempts = []
    replans = 0
    for e in r["events"]:
        name = e["name"]
        record = scores[name]
        if "cancel" in e:
            replans += 1
            continue
        if e["rule"] == "sweep":
            record["sweeps"] += 1
            continue
        record["attempts"] += 1
        start = round(e["close"] / dt)
        stop = round(e.get("release", e["end"]) / dt)
        trace = z["normal"][start:stop]
        sustained = trace.min(1) > 0.0001
        valid = np.flatnonzero(sustained)
        longest = int((np.diff(np.r_[-1, valid, len(trace)]) - 1).max())
        close_idx = np.searchsorted(frames, start)
        release_idx = np.searchsorted(frames, stop, side="right") - 1
        if name in r["cloth"]:
            a, b = r["cloth"][name]
            pts = z["flex"][:, a:b].mean(1)
        else:
            pts = z["pos"][:, r["bodies"].index(name)]
        origin = pts[close_idx]
        pos = pts[release_idx]
        lift = pts[close_idx : release_idx + 1, 2].max() - origin[2]
        # A short loss of pressure can occur during re-contact. Expose raw counts as well.
        supported = bool(
            len(valid) and longest <= 5 and sustained[-1] and sustained.mean() >= 0.99
        )
        placed = bool(np.all(abs(pos[:2] - BIN) < INSIDE) and pos[2] > RIM)
        carry = bool("release" in e and supported and placed and lift > 0.075)
        ok = bool(carry and record["inside"] and record["drift_mm"] < 4)
        if ok:
            record["delivered"] = True
        if record["attempts"] == 1:
            record["first"] = ok
        others = sorted(
            {
                (link, obj)
                for t, phase, contacts, *_ in r["marks"]
                if e["start"] < t * dt <= e["end"]
                for link, obj in contacts
                if obj != name
            }
        )
        attempts.append(
            {
                "name": name,
                "rule": e["rule"],
                "s": round(e["start"], 3),
                "closure": round(e["close"], 3),
                "release": e.get("release"),
                "attempt": record["attempts"],
                "success": ok,
                "supported": supported,
                "bilateral_samples": int(sustained.sum()),
                "carry_samples": len(sustained),
                "max_gap_ms": round(longest * dt * 1000, 3),
                "min_N": round(float(trace.min()), 4),
                "max_N": round(float(trace.max()), 4),
                "lift_mm": round(float(lift * 1000), 2),
                "release_xyz_mm": np.round(pos * 1000, 2).tolist(),
                "over_opening": placed,
                "other_contacts": others,
            }
        )
    total = len(items)
    unexpected = sorted(
        {
            (link, target)
            for _, _, contacts, *_ in r["marks"]
            for link, target in contacts
            if target not in items
        }
    )
    landed = []
    for o in r["parts"]:
        if not o["release"]:
            continue
        b = r["bodies"].index(o["name"])
        f = int(np.searchsorted(frames * dt, o["release"]))
        before = z["pos"][:f, b]
        if len(before) and np.max(abs(before - before[0])) > 1e-6:
            raise ValueError("Moved before throw")
        path = z["pos"][f:, b]
        if not len(path):
            continue
        hit = np.flatnonzero(path[:, 2] <= o["height"] * 0.0005 + 0.025)
        if not len(hit):
            continue
        x = path[hit[0], :2]
        landed.append(
            {
                "name": o["name"],
                "release": o["release"],
                "impact_estimate_s": round(float(frames[f + hit[0]] * dt), 3),
                "impact_xy_mm": (1000 * x).round(2).tolist(),
            }
        )
    return {
        "total": total,
        "replans": replans,
        "first": sum(e["first"] for e in scores.values()),
        "carried": sum(e["delivered"] for e in scores.values()),
        "inside": sum(e["inside"] for e in scores.values()),
        "sweeps": sum(e["sweeps"] for e in scores.values()),
        "closures": len(attempts),
        "seconds": r["seconds"],
        "all_samples": sum(e["carry_samples"] for e in attempts),
        "two_pad_samples": sum(e["bilateral_samples"] for e in attempts),
        "arm_peak_penetration_mm": round(
            float(max(k[4] for k in r["marks"])) * 1000, 3
        ),
        "contact_peak_penetration_mm": round(
            float(max(k[3] for k in r["marks"])) * 1000, 3
        ),
        "fixed_obstacle_contacts": unexpected,
        "arrivals": landed,
        "objects": scores,
        "attempts": attempts,
    }


def check(directory, model=None):
    directory = Path(directory)
    r = json.loads((directory / "run.json").read_text())
    with np.load(directory / "states.npz") as z:
        data = {k: z[k] for k in z.files if k != "actions"}
    if model is None:
        model, _ = compile_model([Part(**o) for o in r["parts"]])
    return analyze(model, r, data)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    opts = parser.parse_args()
    for directory in opts.runs:
        a = check(directory)
        print(
            directory,
            f"first {a['first']}/{a['total']}, carried {a['carried']}, in box {a['inside']},",
            "gaps",
            a["all_samples"] - a["two_pad_samples"],
            "misses",
            [name for name, item in a["objects"].items() if not item["first"]],
            flush=True,
        )


if __name__ == "__main__":
    main()
