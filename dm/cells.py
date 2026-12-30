"""Contact cells on an object and the fields that rank them (the L2 decision, ~10 Hz).

A cell is a contact set written in the object frame: where the tool centre goes, which way it
approaches (with a cone), and which axis the fingers must close across. The fields are
evaluated on every cell against the live obstacle cloud and multiplied; the argmax (with
hysteresis) is handed to the controller as a SetGoal that follows the tracked object.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Cell:
    pos: np.ndarray
    approach: np.ndarray
    perp: np.ndarray | None
    cone: float
    q: float = 1.0  # its own quality in [0, 1] (the friction cone's margin, a far side unseen): the bank's feasible


def cylinder_cells(half_h: float, n: int = 16) -> list[Cell]:
    z = np.array([0.0, 0.0, 1.0])
    side = [
        Cell(np.array([0.0, 0.0, 0.02]), -np.array([np.cos(t), np.sin(t), 0.0]), z, np.deg2rad(15))
        for t in np.linspace(0, 2 * np.pi, n, endpoint=False)
    ]
    return side + [Cell(np.array([0.0, 0.0, half_h - 0.025]), -z, None, np.deg2rad(15))]


def fields(
    cells: list[Cell], pos: np.ndarray, rot: np.ndarray, tree: cKDTree, base_xy: np.ndarray, pre: float = 0.12
) -> dict:
    p = pos + np.array([c.pos for c in cells]) @ rot.T
    a = np.array([c.approach for c in cells]) @ rot.T
    s = np.linspace(0.03, pre + 0.06, 6)
    corridor = p[:, None] - a[:, None] * s[None, :, None]  # where the gripper travels on its way in
    dist, _ = tree.query(corridor.reshape(-1, 3))
    clear = np.clip((dist.reshape(len(cells), -1).min(1) - 0.03) / 0.05, 0, 1)
    to_obj = p[:, :2] - base_xy
    to_obj /= np.linalg.norm(to_obj, axis=1, keepdims=True)
    face = np.clip(0.5 + 0.5 * np.einsum("ij,ij->i", a[:, :2], to_obj), 0.05, 1)
    return {"clear": clear, "face": face, "score": clear * face}


def reach_field(shoulder_xy: np.ndarray, inward: np.ndarray, p: np.ndarray, full=(0.32, 0.38)) -> np.ndarray:
    """Reach field of a hand over points p (..., 2+), in the plane: 1 from 32 to 38 cm out of its shoulder and up
    to 8 cm across toward the other arm's side (`inward`, unit), 0.05 by 10 or 70 cm out and 20 cm across (peaked,
    so the stance search centres the work; with a flat top from 28 to 42 cm it took the least-moved stance at the
    plateau's edge and the can was out of reach from above, 1 of 8).
    Measured with perfect tracking and no obstacles: a level hand falls 6 cm short 30 cm out of its shoulder (12 cm
    at 20 cm, the arm cannot fold that close); a hand from above at table height stopped 6 cm short 45 cm out;
    Malo's shoulder joint 2 stops at 0 (the arm cannot swing in across the body), so a level hand 18 cm across
    misses by 1.4 cm and a hand from above 23 cm across by 2.6 cm, 15 cm across reaches. fold2's field (full
    within 35 cm, nothing across) chose stances the arms could not serve. (exp/asym.py, PLAN 14.2)"""
    r = np.linalg.norm(p[..., :2] - shoulder_xy, axis=-1)
    u = ((p[..., :2] - shoulder_xy) * inward).sum(-1)
    lo, hi = full  # (exp/asym_peg.py: 24-30 cm for hands working from above at the table's height)
    return np.clip(np.minimum(np.minimum((r - lo + 0.22) / 0.22, 1 - (r - hi) / 0.32), 1 - (u - 0.08) / 0.12), 0.05, 1)


def inward(th: np.ndarray | float, h: int) -> np.ndarray:
    """Unit vector from hand h's side toward the other's, for a base turned th: the right hand's is the base's +y."""
    v = np.stack([-np.sin(th), np.cos(th)], -1)
    return v if h == 0 else -v


def band(a: np.ndarray) -> tuple:
    """The reach field's full band for an approach (PLAN 14.2's measured fields): from above at table height 24-32 cm
    out of the shoulder, level or tilted 30-38."""
    return (0.24, 0.32) if a[2] < -0.9 else (0.30, 0.38)


def bank(cells: list[Cell], pos: np.ndarray, rot: np.ndarray, tree: cKDTree, base: np.ndarray, pts: np.ndarray | None = None,
         shoulders: np.ndarray | None = None, pre: float = 0.12, torque: float | None = None) -> dict:  # fmt: skip
    """The FieldBank (PLAN 4, 16): every field over a rigid thing's grasp cells, each (n,) in [0, 1].
    clear, face: `fields` (the way in clear of the cloud in `tree`, the approach facing away from the base).
    With the thing's points `pts` (world):
      lever: near its middle height (held far from it a thing turns out of the fingers: the 19.5 cm mustard bottle
        taken near its top slipped out on the lift, exp/tidy.py seed 1801);
      width: the thing fills the fingers across the cell (its points within 1.5 cm of the cell's height, `wid` m):
        not a neck (the bottle's 2.3 cm cap slipped out), not the fingers' 8 cm (across 7.7 cm the bottle slipped
        out, past 7.2 none held);
      visible: how much of both sides the fingers close on is seen (the slab between the pads: points past half the
        width on the near and on the far side, 10 or more each is 1); shown, not in the score (one-side cells are
        unseen on the far side by construction).
    feasible: each cell's own quality (`Cell.q`: friction cone and fingers, dm.graph.grasp_cells), 1 if it has none.
    With the shoulders (2, 2) and the base (x, y, yaw): reach (2, n), each hand's planar field (`band` per approach).
    score = clear x face x lever x width x feasible (the reach is the hand's: score x reach[h]).
    `torque` (m, with `pts`; opt-in, PLAN 20 Goal 2 A): the torque field exp(-arm / torque), arm the level distance
    from the thing's middle (its points' box's) to the vertical plane of the closing axis through
    the cell: gravity's lever about the line the pads close on, which only their twist friction holds (a pastry
    taken at one end from the back of a shelf turned out of the fingers on the carry, 3 of 4 drops); times the score."""
    out = fields(cells, pos, rot, tree, base[:2], pre)
    n = len(cells)
    p = pos + np.array([c.pos for c in cells]) @ rot.T
    a = np.array([c.approach for c in cells]) @ rot.T
    close = np.array([np.cross(c.perp, c.approach) for c in cells]) @ rot.T
    score = out["score"]
    if pts is not None:
        z, lo, hi = p[:, 2], pts[:, 2].min(), pts[:, 2].max()
        out["lever"] = np.exp(-np.abs(z - (lo + hi) / 2) / max(0.04, 0.4 * (hi - lo)))
        wid = np.array([np.ptp(pts[np.abs(pts[:, 2] - zz) < 0.015] @ cc) if (np.abs(pts[:, 2] - zz) < 0.015).sum() > 5 else 0.0
                        for zz, cc in zip(z, close)])  # fmt: skip
        wa, wb, wc = np.clip((wid - 0.02) / 0.03, 0.1, 1.0), np.clip((0.075 - wid) / 0.01, 0.1, 1.0), wid < 0.072
        score = score * out["lever"] * wa * wb * wc  # (this order: exp/tidy.py's choose, bit for bit)
        out.update(wid=wid, width=wa * wb * wc)
        vis = np.zeros(n)
        for k in range(n):
            q = pts - p[k]
            slab = (np.abs(q @ np.cross(a[k], close[k])) < 0.014) & (np.abs(q @ a[k]) < 0.03)
            s = q[slab] @ close[k]
            vis[k] = min(1.0, min((s > wid[k] / 4).sum(), (s < -wid[k] / 4).sum()) / 10)
        out["visible"] = vis
        if torque is not None:
            m0 = pts.mean(0)
            u = np.linalg.svd(pts - m0, full_matrices=False)[2]
            loc = (pts - m0) @ u.T
            r = m0 + ((loc.min(0) + loc.max(0)) / 2) @ u - p
            out["arm"] = np.abs(close[:, 0] * r[:, 1] - close[:, 1] * r[:, 0])
            out["torque"] = np.exp(-out["arm"] / torque)
            score = score * out["torque"]
    out["feasible"] = np.array([getattr(c, "q", 1.0) for c in cells])
    out["score"] = score * out["feasible"]
    if shoulders is not None:
        top = a[:, 2] < -0.9
        out["reach"] = np.stack([np.where(top, reach_field(shoulders[h], inward(base[2], h), p, band(np.r_[0, 0, -1.0])),
                                          reach_field(shoulders[h], inward(base[2], h), p, band(np.r_[1.0, 0, 0])))
                                 for h in (0, 1)])  # fmt: skip
    return out


def select(score: np.ndarray, current: int | None, hysteresis: float = 1.25) -> int:
    s = score.copy()
    if current is not None:
        s[current] *= hysteresis
    return int(np.argmax(s))


def detour(tree: cKDTree, tcp: np.ndarray, target: np.ndarray, axis: np.ndarray, clear: float = 0.05):
    """Via point for the hand when the straight way to `target` is blocked, else None.

    The hand is the tool point plus a point 10 cm back along the tool axis (the wrist); both legs are
    checked against the cloud. Candidates: 8 directions x 2 reaches x 3 lifts around the hand.
    ponytail: one via point for the hand only; a configuration-space planner (VAMP) when that is not enough.
    """
    back = -0.1 * axis

    def free(a, b, need):
        s = np.linspace(0, 1, 8)[:, None]
        p = a + s * (b - a)
        return tree.query(np.vstack([p, p + back]), distance_upper_bound=clear)[0].min() >= need

    # A hand already near something (pressed against the post, or a goal close to the table) may leave or
    # arrive, it just may not get any closer than it already is. Via points get no such allowance.
    near = tree.query([tcp, tcp + back, target, target + back], distance_upper_bound=clear)[0] - 0.005
    start, end = min(clear, near[:2].min()), min(clear, near[2:].min())
    if free(tcp, target, min(start, end)):
        return None
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(8)], 1)
    cands = [tcp + r * u + [0, 0, h] for r in (0.15, 0.3) for u in dirs for h in (0.0, 0.15, 0.3)]
    cands = sorted(cands, key=lambda v: np.linalg.norm(v - tcp) + np.linalg.norm(target - v))
    return next((v for v in cands if free(tcp, v, start) and free(v, target, end)), None)


def stance(
    tree: cKDTree,
    base: tuple,
    hand: np.ndarray,
    wrist: np.ndarray,
    prev=None,
    reach=(0.55, 0.65, 0.75),
    clear: float = 0.06,
):
    """Where the base should stand for the hand to reach `hand` with the wrist at `wrist`, or None.

    `base` is (xy now, sphere offsets from it, radii, shoulder height). Candidates sit `reach` m from the
    hand, fanned +-60 deg about the current direction; the nearest one wins whose footprint is free and whose
    shoulder -> wrist -> hand line passes nothing (no reaching around a post). `prev` stays while it is free.
    ponytail: straight-line arm; a reachability model (trained on our own solver's labels) when that is not enough.
    """
    xy, off, rad, shoulder = base

    def free(c):
        if (tree.query(off + np.r_[c, 0.0], distance_upper_bound=0.5)[0] - rad).min() < 0.03:
            return False
        s = np.linspace(0, 1, 10)[:, None]
        sh = np.r_[c, shoulder]
        line = np.vstack([sh + s * (wrist - sh), wrist + s * (hand - wrist)])
        return tree.query(line, distance_upper_bound=clear)[0].min() >= clear

    if prev is not None and free(prev):
        return prev
    u = (xy - hand[:2]) / np.linalg.norm(xy - hand[:2])
    cands = []
    for phi in np.deg2rad([0, 20, -20, 40, -40, 60, -60]):
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        cands += [hand[:2] + r * rot @ u for r in reach]
    return min((c for c in cands if free(c)), key=lambda c: np.linalg.norm(c - xy), default=None)
