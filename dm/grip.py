"""Grasps checked and scored with the whole gripper of an embodiment (dm.embodiment): where the hand would be, not
where a pad box would be.

    cands = score_grasps(emb, obj_pts, env_pts, table_z, q_now)     # JSON-able, best first
    goal = grasp_goal(cands[0], back=0.10)                          # the pre-grasp for dm.embodiment.Realtime

Candidates: dm.graph.grasp_cells on the thing's points with the embodiment's pads (antipodal pairs in the friction
cone, one-side cells, the pads and palm box kept off the cloud round it), and `face_cells` (grasps square to the
thing's own faces, box-like things), and `line_cells` (per level closing line the grasps to try in order: the
first that passes is the line's), and `rim_cells` (a thin wall's top edge, one finger in and one out), and
`bar_cells` (a handle a segmenter marked, taken across its width), and line_cells' caps (a thing wider past the
fingertips, taken by its upper part).
Each is tried as found and tipped to its cone's edge four ways (`_tilted`), solved
(Embodiment.ik) at the grasp and every 1 cm back along its approach to the pre-grasp, and at each of those poses the
arm's covering spheres (the same ones the QP uses: palm, fingers open, wrist camera, every link) are checked against
the environment's points, the table plane, and the thing's own points; the pads by dm.graph.fingers_hit (a pad may
close on the thing, not land on it).

Rejected (`reason`): from below; no IK (at the grasp, the pre-grasp or on the way in); a part (named) hits the
environment, the table or, other than the pads, the thing (`hit_back_mm`: how far out along the approach the hand
coming in first meets it); a pad lands on the thing; the thing too wide for the open
fingers; the pads miss it; no contact face seen; its weight would turn it in the fingers (TURNS; not a `bar`).
Scored, each in [0, 1], `total` their product (each floored at 0.05: a weak term ranks, it does not veto):
  parallel  the contact faces' normals against the closing axis where the pad touches first (per seen side its
            layer's outermost quarter, the median angle; the worse side's; 0 at 30 deg),
  area      the share of each pad's area over the thing (its depth between the fingers) with the thing's points
            behind it (both sides' mean: an unseen far face counts 0, it is not known to be there),
  width     the open fingers' margin over the thing's width across (0 at 4 mm, 1 at 2.4 cm),
  depth     how far the fingertips go past where the pads touch first (the worse side; 1 at 1.5 cm: a flat face
            3 cm into the pads, or a round thing's widest 1.5 cm in),
  reach     the joints' margin to their limits at the grasp and pre-grasp (1 at 15 deg),
  clear     the least clearance of any part to the environment or table on the way in (0 at 5 mm, 1 at 3.5 cm),
  path      (with a short `approach_len`) the planned path's joint travel: 1 / (1 + rad / 2).
Best first: the passing ones the thing does not widen past (`holds`, `_widen`) before the rest, of those the ones
on a part made to hold it by (`bar_cells`), then those whose `torque_Nmm` (the weight about the pinch axis as the
points tell it, `_weight`) is under 80 N mm, a cap after the others, then by `total`. `measured`: the measured points at
the two places the pads close on, the fewer (0: one of them is a guess, the thing's unseen side as completed); the
caller's to act on.
"""

from __future__ import annotations

import time
from dataclasses import replace
from itertools import pairwise

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from dm.cells import Cell
from dm.embodiment import PLANE_M
from dm.graph import fingers_hit, grasp_cells
from dm.wbc import SetGoal, body_spheres, cloud_tree, subtree

PRE = 0.10  # m back along the approach: the pre-grasp
STEP = 0.01  # m between the checked poses on the way in
HIT_PTS, HIT_M = 3, 0.003  # points within a sphere (+ margin) that make a hit (stereo noise: 1-2 stray points)
RESTARTS = 24  # IK starts besides the current posture, at the grasp (Embodiment.ik)
WIDEN = 0.0015  # m a thing may reach farther out past the fingertips than between the pads (`_widen`)
# `line_cells`, a thing taken by its upper part: m it may widen past the fingertips, m of it in the pads at least, the
# share of its whole width along the closing line that is between the pads at least, m it may be long across the line
CAP = 0.010, 0.018, 0.8, 0.10
STEEP = np.cos(np.radians(45))  # |normal . approach| over which the thing's surface is square to the approach (`_check`)
PUSH = 0.005  # m a flank steep to the approach may reach into an open pad: the fingertip pushes it aside (`_check`)
TURNS = 200.0  # N mm of the weight about the pinch axis, as the points tell it (`_weight`), over which no grasp is gone to
SELF_M = 0.012  # m between the arm's own spheres: under it the QP (its damper holds 1 cm) never gets to the posture


def normals(pts: np.ndarray, k: int = 16) -> np.ndarray:
    """Unit surface normals by local PCA over k neighbours, turned away from the points' centre."""
    idx = cKDTree(pts).query(pts, k=min(k, len(pts)))[1]
    nb = pts[idx] - pts[idx].mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))[1][:, :, 0]
    return n * np.sign(np.einsum("ni,ni->n", n, pts - pts.mean(0)) + 1e-12)[:, None]


def face_cells(obj: np.ndarray, table_z: float, pads: tuple, max_open: float, margin: float = 0.008) -> list[Cell]:
    """Grasps square to a box-like thing's own faces (base frame Cells). The frame: the dominant surface normal of its
    points, the next one square to it, their cross product. Each axis whose extent fits the open fingers less
    `margin` is a closing axis; the approaches square to it every 30 deg (not from below: the faces and the edges
    between them; a thing under a shelf is taken from the front, slanted), the fingertips up to 4 cm in past its
    near side or 8 mm short of the far side, and 8 mm over the table. q: the share of
    points on the two contact faces x the width margin. ponytail: one dominant-normal frame; curved things fall back
    to grasp_cells. (From piper-hw's face_cells.)"""
    n = normals(obj)
    c = obj.mean(0)
    seen = []
    for _ in range(2):
        cand = n if not seen else n - np.outer(n @ seen[0], seen[0])
        cand = cand[np.linalg.norm(cand, axis=1) > 0.5]
        if len(cand) < 10:
            break
        cand = cand / np.linalg.norm(cand, axis=1)[:, None]
        best = max(cand[:: max(1, len(cand) // 200)], key=lambda d: np.sum(np.abs(cand @ d) > np.cos(np.radians(15))))
        seen.append(best / np.linalg.norm(best))
    if len(seen) < 2:
        return []
    ax = [seen[0], seen[1] - (seen[1] @ seen[0]) * seen[0]]
    ax[1] /= np.linalg.norm(ax[1])
    ax.append(np.cross(ax[0], ax[1]))
    ext = [np.percentile((obj - c) @ a, [2, 98]) for a in ax]
    c = c + sum(a * e.mean() for a, e in zip(ax, ext))  # the middle of its extent (its points are denser where seen)
    d = obj - c
    ahead = pads[3]
    out = []
    for ci, cax in enumerate(ax):
        width = ext[ci][1] - ext[ci][0]
        if width > max_open - margin or width < 0.01:
            continue
        on_face = float(np.mean(np.abs(n @ cax) > np.cos(np.radians(25))))
        q = min(1.0, 2.0 * on_face) * min(1.0, (max_open - margin - width) / 0.02)
        u, w = (ax[k] for k in range(3) if k != ci)
        for t in np.radians(np.arange(0, 360, 30)):
            a = np.cos(t) * u + np.sin(t) * w  # the hand moves along +a into the thing, square to the closing axis
            if a[2] > 0.2:
                continue
            da = d @ a
            lo, hi = np.percentile(da, 2), np.percentile(da, 98)
            if a[2] < -0.7:  # from above the thing ends on the table, not where its points do (cut 6 mm over it)
                hi = max(hi, (c[2] - table_z) / -a[2])
            tip = c + a * (lo + min(0.04, hi - lo - 0.008))
            if tip[2] < table_z + 0.008 and a[2] < -0.05:
                tip = tip + a * ((table_z + 0.008 - tip[2]) / a[2])
            out.append(Cell(tip - ahead * a, a, np.cross(a, cax), np.radians(15), q))
    return out


def reach_cells(obj: np.ndarray, pitches=(15, 25, 35), heights=(0.3, 0.5)) -> list[Cell]:
    """Grasps reached in from the base's side, low (the hand under a shelf or a box's top): the approach along the
    level direction from the base to the thing tipped down by `pitches` (deg), the closing axis level across it,
    the pinch on the thing's vertical middle at `heights` of its height. Square to no face in particular: the
    scoring's `parallel` says how well the pads meet it. (A 6-dof arm reaching low and far is held to a narrow
    band of approaches by its wrist: Piper's j5 leaves 25-28 deg down at 37 cm, from the base's side only.)"""
    c = np.median(obj, 0)
    lo, hi = np.percentile(obj[:, 2], [2, 98])
    r = np.r_[c[:2] / np.linalg.norm(c[:2]), 0.0]
    cl = np.array([-r[1], r[0], 0.0])
    out = []
    for p in np.radians(pitches):
        a = np.cos(p) * r - np.sin(p) * np.array([0, 0, 1.0])
        for h in heights:
            out.append(Cell(np.r_[c[:2], lo + h * (hi - lo)], a, np.cross(a, cl), np.radians(15), 0.5))
    return out


def _widen(loc: np.ndarray, pads: tuple, seen: int | None = None):
    """The thing between the pads, behind their last 6 mm, in the pinch frame (x across the pads, y closing, z
    approach): (how much wider it is elsewhere, m a side; its extent lo, hi along the closing axis; of the first, what
    is one half of the pads' breadth against the other); None with under
    20 points there. `seen`: how many of the first points are measured (the rest: its unseen sides as completed):
    then 20 measured ones must lie between the pads, and it is wider past the fingertips where its measured points
    are, against the measured ones between the pads (a
    corner of nothing but completed points, 12 mm outside a lying mug's foot, was pinched and closed on air; and the
    outline of a handle standing up, completed down to the table as a wall, read 12-21 mm wider under the handle). Elsewhere: at the fingertips and up to 1 cm past them (the worse side, as far as it is wider
    there in all: a wall leaning between the pads is as thick at their tips, only farther to one side), and under
    one half of the pads' breadth against the other (half the difference: a wedge; nothing under one half: held by
    an edge). Fingers that close on a thing wider past them squeeze it out: on the true hulls of 24 closed-on grasps
    the 16 held met the thing within 7 deg of the closing axis (but one), the 8 dropped at 11 deg and more. (1 cm:
    what the fingertips can come to. At 3 cm a part that stands out of a thing was never held by it: a mug's
    handle 26 mm over its body, a bottle's neck over its shoulders.)"""
    gap, _, across, ahead, behind = pads
    # (between the open pads: a mug's far wall, 8 cm along the closing line, was counted in, and a hand tipped 15 deg
    # on the near wall read 3 mm wider at its tips by that one's shift)
    col = (np.abs(loc[:, 0]) <= across / 2) & (np.abs(loc[:, 1]) < gap)
    own = np.arange(len(loc)) < (len(loc) if seen is None else seen)
    inner = col & (loc[:, 2] >= -behind) & (loc[:, 2] <= ahead - 0.006)
    if (inner & own).sum() < 20:
        return None
    lo, hi = np.percentile(loc[inner, 1], [2, 98])
    past, more = col & own & (loc[:, 2] > ahead - 0.006) & (loc[:, 2] <= ahead + 0.01), 0.0
    if past.sum() >= max(10, 0.05 * inner.sum()):  # (fewer: strays at its foot, 50 to 7000 read a cube 2-5 mm wider)
        # (measured against measured: a bottle seen from one side has its near half alone measured past the tips,
        # narrower than the whole of it between the pads, and its shoulder 17 mm out there read as no wider)
        (lo1, hi1), (lo2, hi2) = np.percentile(loc[inner & own, 1], [2, 98]), np.percentile(loc[past, 1], [2, 98])
        more = min(max(hi2 - hi1, lo1 - lo2), max(0.0, (hi2 - lo2) - (hi1 - lo1)))
    half = [np.ptp(np.percentile(loc[k, 1], [2, 98])) if k.sum() >= 10 else 0.0 for k in (inner & (loc[:, 0] < 0), inner & (loc[:, 0] > 0))]
    wedge = abs(half[0] - half[1]) / 2
    return max(more, wedge), lo, hi, wedge


def line_cells(obj: np.ndarray, table_z: float, pads: tuple, max_open: float, cap: bool = False) -> list[list[Cell]]:
    """Grasps searched on the thing's points (base frame): per closing line the ones to try, in order. The closing
    line level, every 5 deg (a box is closed on square to its faces: 10 deg off, 57 mm reads 63.5 between the pads);
    about it the approach straight down, then tipped 30 deg either way; the pinch on the thing's middle across the
    line, then every 2 cm along it to either side (a long thing is taken where it is narrow, often an end); the
    fingertips 3 mm past the thing's far side, or 5 mm over the table, or the palm 4 mm short of its near side, then
    1.5 cm less at a time. Kept: those the thing, from the middle of what is between the pads, does not widen past
    (`_widen`, WIDEN) and the open fingers clear by 4 mm, the pinch centred there.
    `cap`: those it does widen past instead, a thing taken by its upper part (CAP): on its middle only, tipped only
    where there is one straight down, every 7.5 mm deep, no wider past the fingertips than CAP[0] and as wide under either half of the pads (a ball, not a box
    taken across its corners), CAP[1] of it in the pads or more, CAP[2] of its whole width along the line between
    them (the contacts' slope: an orange's 0.82-0.90, the body of a mug lying on its side 0.76, which held at a
    finger friction of 1.5 and dropped at 0.8), the thing under CAP[3] long across the line (a 0.6 kg bottle lying on
    its side, taken so, dropped 7 of 7). (On the truth's physics oranges and baseballs, 73-75 mm and wider than the
    fingers open, held 41 of 41 with the fingertips 16-36 mm under their top, the contacts 25-31 deg off the closing
    axis, now that the fingers squeeze on after they close; an apple pinched 14 mm under its top dropped.)"""
    _, _, across, ahead, behind = pads
    c0 = np.percentile(obj, [1, 99], 0).mean(0)
    r, dn = obj - c0, np.array([0, 0, -1.0])
    out = []
    for az in np.radians(np.arange(0, 180, 5)):
        cl = np.array([np.cos(az), np.sin(az), 0.0])
        whole = np.ptp(np.percentile(r @ cl, [1, 99]))
        line = []
        for phi in np.radians([0, 30, -30]):
            a = np.cos(phi) * dn + np.sin(phi) * np.cross(cl, dn)
            x = np.cross(cl, a)
            (x_lo, x_hi), (z_lo, z_hi) = np.percentile(r @ x, [1, 99]), np.percentile(r @ a, [1, 99])
            n = 0 if cap else min(3, max(0, int((x_hi - x_lo - 0.024) / 0.04)))  # (the pads 12 mm in from its ends, 3 a side at most)
            if cap and (x_hi - x_lo > CAP[3] or phi and not line):  # (tipped only where it is one from straight over it: a
                continue  # cube's top edge, come at 30 deg off the vertical, reads as wider past the fingertips too)
            for x0 in (x_lo + x_hi) / 2 + 0.02 * np.array(sorted(range(-n, n + 1), key=abs)):
                over = (c0[2] - table_z + x0 * x[2] - 0.005 - abs(x[2]) * across / 2) / -a[2]  # the pads' low corner
                zt = min(z_hi + 0.003, over, z_lo + ahead + behind - 0.004)
                # (a cap every 7.5 mm: a baseball's good band, 16-32 mm under its top, fell between steps of 15)
                for back in np.arange(0.0, 0.0601, 0.0075 if cap else 0.015):
                    p = c0 + x0 * x + (zt - back - ahead) * a
                    w = _widen((obj - p) @ np.c_[x, cl, a], pads)
                    if w is not None:  # (as the check sees it, from its middle: `_widen` reads what lies between the
                        # open pads, and with a banana's bend 2-3 cm off the middle of its extent that was its edge
                        # alone, 2 mm wide and kept; from its middle the same pinch read 31 mm and 5 mm wider below)
                        p = p + (w[1] + w[2]) / 2 * cl
                        w = _widen((obj - p) @ np.c_[x, cl, a], pads)
                    if w is None or w[2] - w[1] > max_open - 0.004:
                        continue
                    if (w[3] <= WIDEN < w[0] <= CAP[0] and zt - back - z_lo >= CAP[1] and w[2] - w[1] >= CAP[2] * whole) if cap else w[0] <= WIDEN:
                        line.append(Cell(p + (w[1] + w[2]) / 2 * cl, a, np.cross(a, cl), 0.0, 0.5))
        if line:
            out.append(line)
    return out


def rim_cells(obj: np.ndarray, pads: tuple, seen: int | None = None) -> list[list[Cell]]:
    """Grasps on a thin wall's top edge, one finger in and one out (a bowl's rim, a mug's; base frame): per place
    on the edge the ones to try, in order. `seen`: how many of `obj`'s first points are measured (the rest: its
    unseen sides as completed); the edge and its wall are the measured ones'. (A lying mug's outline, completed up
    to its top, stood as a 10 mm lip 16 mm over the mug's own foot: taken for a wall, and the fingers went to the
    corner of the foot.) The edge: the points within 6 mm of the top where, across the edge's own direction there,
    they lie within 15 mm, with nothing measured within 2 cm of the top outside it, no top inside it (a top beside
    an edge is seen from over it; of an upright mug's sides as completed a ring stayed just inside its rim, where
    the depth's own edge leaves no points to say otherwise, and 11-24 of its 24 rim places read as covered, one plan
    in three with none left) and points lower down inside it (a hollow, not a lid). Inside: toward the middle of the edge's
    points (a rim goes round its hollow; by which side has points going down a bowl's is right and a mug's wrong:
    its wall is straight and its floor 7 cm down). Every 2 cm along it; the pinch 14, 8 and 20 mm down the wall as
    its inside leans (a bowl's 35 deg, a mug's none); the hand tipped 15 deg more than that, then as the wall leans,
    30 more (never less than it leans: on the true bowls a hand tipped under the wall's flare held 14 of 84 and turned
    the bowl 20-31 deg, at it or over 13-19 of 26-37 and 6 deg; two bowls taken tipped 8 and 12 deg turned 19 and 22
    deg in the fingers), then as it leans and tipped 30 deg along the edge either way (14 and 8 mm). (Placed from the
    true scans, a bowl's wall taken with the hand tipped 30 deg held 8 of 9 and straight down 0 of 4: the pads
    close on a leaning wall and it slides out from between them.) (No whole-thing width fits the fingers on these: a bowl's
    narrowest is 69-77 mm.)"""
    _, _, across, _, _ = pads
    own = obj if seen is None else obj[:seen]
    top = np.percentile(own[:, 2], 99.5)
    edge = own[own[:, 2] > top - 0.006]
    if len(edge) < 50:
        return []
    tree, out, c0 = cKDTree(edge[:, :2]), [], edge[:, :2].mean(0)
    for k in np.unique(np.floor(edge[:, :2] / 0.02).astype(int), axis=0, return_index=True)[1]:
        nb = edge[tree.query_ball_point(edge[k, :2], 0.02)]
        if len(nb) < 10:
            continue
        p = nb.mean(0)
        t = np.linalg.eigh(np.cov((nb[:, :2] - p[:2]).T))[1][:, 1]  # the edge's direction here (level)
        n = np.array([-t[1], t[0], 0.0])
        n *= np.sign((c0 - p[:2]) @ n[:2] + 1e-12)  # across it, toward the inside

        r = own - p  # of the measured points within the pads' breadth of here: across the edge, and under its top
        k = (np.abs(r[:, :2] @ t) < across / 2) & (np.abs(r @ n) < 0.035)
        y, h = r[k] @ n, top - own[k, 2]
        on = h < 0.006
        if on.sum() < 10:
            continue
        lo, hi = np.percentile(y[on], [2, 98])
        if hi - lo > 0.015:
            continue
        y = y - (lo + hi) / 2
        beside = (np.abs(y) > 0.008) & (np.abs(y) < 0.03)  # 8 mm to 3 cm from the edge, either side
        if (beside & (y < 0) & (h < 0.02)).sum() >= 5 or (beside & (h < 0.006)).sum() >= 5:
            continue
        if ((y > 0.003) & (h > 0.006)).sum() < 5:  # (a hollow seen as depth, its inside wall or floor, not as points
            continue  # missing: a box's edge with its top face dropped out of the cloud beside it has none)
        # its inside as seen (a straight wall's, from over it: little), where those points lie on one line to 3 mm: a
        # cup's floor 25-35 mm under its rim filled this box alone, and the line through it read 33-35 deg for a wall
        # that stands straight
        wall, lean = (y > 0.003) & (y < 0.03) & (h > 0.006) & (h < 0.04), 0.0
        if wall.sum() >= 20 and np.ptp(h[wall]) > 0.01:
            k, y0 = np.polyfit(h[wall], y[wall], 1)
            if np.sqrt(np.mean((y[wall] - k * h[wall] - y0) ** 2)) < 0.003:
                lean = float(np.clip(np.arctan(k), 0.0, np.radians(35)))
        p0, up, alts = np.r_[p[:2] + (lo + hi) / 2 * n[:2], top], np.array([0, 0, 1.0]), []
        down = np.tan(lean) * n - up  # down the wall as it leans, a m of depth (the pinch stays on the wall however
        # the hand is tipped: along the hand's own line a hand tipped 30 deg on a straight wall had it 7-11 mm inside
        # the hollow, and the outer finger shoved the mug that far before the inner one met it)
        # 15 deg more than the wall leans, then as it leans, 30 more (on the true upright mug all held through
        # a shake; at the lift the mug turns in the fingers by the hand's lean less the wall's own flare, 11 deg: 4 deg
        # at 15, 18 at 30. And the wrist does not get everywhere straight down: a mug 0.55 m out had no IK with the
        # hand upright; tipped 30 deg the arm reached 75 of 216 true poses, at 15 deg 46, upright 29)
        for ln in dict.fromkeys(np.clip(lean + np.radians([15, 0, 30]), 0.0, np.radians(35)).round(3)):
            a, cl = -np.cos(ln) * up + np.sin(ln) * n, np.cos(ln) * n + np.sin(ln) * up
            alts += [Cell(p0 + d * down, a, np.cross(a, cl), 0.0, 0.5) for d in (0.014, 0.008, 0.020)]
        # then as the wall leans, tipped 30 deg along the edge either way (of the true poses on an upright mug
        # 0.53-0.57 m out the arm reached only these and the ones tipped inward)
        a, cl = -np.cos(lean) * up + np.sin(lean) * n, np.cos(lean) * n + np.sin(lean) * up
        for s in (0.5, -0.5):
            b = np.cos(np.pi / 6) * a + s * np.r_[t, 0.0]
            alts += [Cell(p0 + d * down, b, np.cross(b, cl), 0.0, 0.5) for d in (0.014, 0.008)]
        out.append(alts)
    return out


def bar_cells(part: np.ndarray, obj: np.ndarray, pads: tuple) -> list[list[Cell]]:
    """Grasps on a part that stands off the thing as a bar along its side (a mug's handle; `part`: its measured
    points, as a segmenter marked them, base frame): the bar taken across its width from outside. The bar's
    direction: the part's longest; the approach from it toward the thing's middle, square to the bar, then tipped
    30 deg toward either end; the closing line square to both; the pinch on the bar's middle, the fingertips 12, 8
    and 16 mm past its near side. (On the true mug with the handle standing up, taken so, 20 of 20 held through a
    shake, the mug turning 6 deg in the fingers; fingertips nearer than 1 cm to the body behind the bar are not
    certified: `_widen`.) None for a part shorter than the pads are broad (from over an upright mug 15 mm of its
    handle show: its wall is the grasp) or one that points at the thing's middle (a pan's handle, a hammer's:
    line_cells cross those)."""
    _, _, across, ahead, _ = pads
    c = np.median(part, 0)
    e = np.linalg.eigh(np.cov((part - c).T))[1][:, 2]
    lo, hi = np.percentile((part - c) @ e, [5, 95])
    c = c + (lo + hi) / 2 * e
    to = np.percentile(obj, [1, 99], 0).mean(0) - c
    a0 = to - (to @ e) * e
    if hi - lo < across or np.linalg.norm(a0) < abs(to @ e):  # (the thing's middle more along the bar than beside it)
        return []
    a0 /= np.linalg.norm(a0)
    cl, out = np.cross(e, a0), []
    for phi in np.radians([0, 30, -30]):
        a = np.cos(phi) * a0 + np.sin(phi) * e
        near, alts = np.percentile((part - c) @ a, 10), []  # (10 %: stereo's halo stands 6-7 mm off a handle)
        for tip in (0.012, 0.008, 0.016):
            p = c + (near + tip - ahead) * a
            w = _widen((obj - p) @ np.c_[np.cross(cl, a), cl, a], pads)
            if w is not None:
                alts.append(Cell(p + (w[1] + w[2]) / 2 * cl, a, np.cross(a, cl), 0.0, 0.5))
        if alts:
            out.append(alts)
    return out


def candidates(emb, obj: np.ndarray, env: np.ndarray, table_z: float, reach: bool = False,
               seen: int | None = None, part: np.ndarray | None = None) -> list[tuple[str, Cell]]:  # fmt: skip
    """(kind, base-frame Cell, or Cells to try in order): dm.graph.grasp_cells with the embodiment's pads, then
    face_cells, then line_cells (and its caps), then rim_cells (`seen`: its), then (`part`: its points) bar_cells,
    then (`reach`) reach_cells."""
    g = emb.gripper
    c = obj.mean(0)
    near = env[np.linalg.norm(env[:, :2] - c[:2], axis=1) < 0.25]
    cells = grasp_cells(obj - c, width=g.max_open - 0.005, mu=0.75, other=near - c, cover=True, side=True,
                        support_clear=0.008, pads=g.pads)  # fmt: skip
    out = [("pair" if k.q != 0.5 else "side", replace(k, pos=k.pos + c)) for k in cells]
    out += [("face", k) for k in face_cells(obj, table_z, g.pads, g.max_open)]
    out += [("line", k) for k in line_cells(obj, table_z, g.pads, g.max_open)]
    out += [("cap", k) for k in line_cells(obj, table_z, g.pads, g.max_open, cap=True)]
    out += [("rim", k) for k in rim_cells(obj, g.pads, seen)]
    if part is not None and len(part) >= 50:
        out += [("bar", k) for k in bar_cells(part, obj, g.pads)]
    return out + [("reach", k) for k in reach_cells(obj)] if reach else out


class Hand:
    """The embodiment's covering spheres (dm.wbc.body_spheres: the QP's) with a part name each, and a scratch MjData."""

    def __init__(self, emb):
        self.emb = emb
        self.m, mf = emb.model()
        self.d = mujoco.MjData(self.m)
        root = self.m.body(self.m.jnt_bodyid[self.m.joint(emb.joints[0]).id]).name
        self.sb, self.so, self.sr = body_spheres(self.m, mf, subtree(self.m, root))
        names = np.array([self.m.body(b).name for b in self.sb], dtype=object)
        tool = self.m.body(emb.tool).id
        fingers = [self.m.body(b).id for b in subtree(self.m, emb.tool) if b != tool]
        names[np.isin(self.sb, fingers)] = "finger"
        names[self.sb == tool] = "palm"
        if emb.camera is not None and emb.camera.body:
            names[self.sb == self.m.body(emb.camera.body).id] = "camera"
        elif emb.camera is not None:  # the camera body's spheres: inside its box (its own frame) + their radius
            T = np.asarray(emb.camera.T, float)
            loc = (self.so - T[:3, 3]) @ T[:3, :3]
            inside = np.all(np.abs(loc) <= np.asarray(emb.camera.box) / 2 + 1e-3, axis=1) & (self.sb == tool)
            names[inside] = "camera"
        self.part = names
        self.finger = names == "finger"
        self.tool = np.isin(names.astype(str), ("finger", "palm", "camera"))
        self.pi, self.pj = emb.wbc().pairs.T  # (the QP's own sphere pairs: the same spheres, the same order)
        self.lim = self.m.jnt_range[: emb.dof]

    def self_gap(self, q: np.ndarray) -> tuple[float, str]:
        """The least gap between the arm's own spheres at q (the QP's pairs), and which two parts."""
        c = self.centres(q)
        g = np.linalg.norm(c[self.pi] - c[self.pj], axis=1) - self.sr[self.pi] - self.sr[self.pj]
        k = int(np.argmin(g))
        return float(g[k]), f"{self.m.body(self.sb[self.pi[k]]).name} and {self.m.body(self.sb[self.pj[k]]).name}"

    def usable(self, q: np.ndarray) -> bool:
        """A posture the QP can get to and hold: its own links apart, 2 deg off every joint limit."""
        return min((q - self.lim[:, 0]).min(), (self.lim[:, 1] - q).min()) > np.radians(2) and self.self_gap(q)[0] > SELF_M

    def centres(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.sb] + np.einsum("nij,nj->ni", self.d.xmat[self.sb].reshape(-1, 3, 3), self.so)


def score_grasps(emb, obj_pts: np.ndarray, env_pts: np.ndarray, table_z: float, q_now: np.ndarray,
                 cells: list | None = None, hand: Hand | None = None, approach_len: float = PRE,
                 floor_z: float | None = None, seen: int | None = None, part: np.ndarray | None = None) -> list[dict]:  # fmt: skip
    """Every candidate (`cells`: (kind, Cell) pairs in the base frame; default `candidates`) checked and scored as
    in the module docstring. Base frame, m, rad. Returns JSON-able dicts, the passing ones first, best first.
    `floor_z`: the plane under the arm where the thing stands on something else (a shelf above the arm's table):
    `table_z` is then the hand's plane only (palm, fingers, camera), the links keep off `floor_z`, and what there is
    of the shelf between the two is `env_pts`' to tell.
    `seen`: how many of `obj_pts`' first points are measured, the rest its unseen sides as completed (rim_cells,
    and `holds`: `_widen`).
    `part`: the measured points of a part of the thing made to hold it by (its handle: bar_cells).
    `approach_len` (m): the straight line in that must be free and solvable. At PRE (default) that is the whole
    approach. Shorter (e.g. 0.03), the hand may come to the line's start any way it can: dm.plan's RRT-Connect, on the
    QP's own spheres against the environment, the thing and the table, looks for a joint path from q_now there, and
    a candidate passes only with one (`path`: joint waypoints from q_now to `q_pre`, the line's start, which is
    `approach_len` out or on out to where the hand clears the planner's margin, `line_mm`; `path_rad`:
    the joints' travel, the largest joint per segment summed; `path_clear_mm`; score `path`). A box on its side,
    its opening toward the arm and its top low over the thing: down first, then in. The candidates then include
    `reach_cells` (from the base's side, low: what only a path that drops first can get to)."""
    hand = Hand(emb) if hand is None else hand
    obj, env = np.asarray(obj_pts, float), np.asarray(env_pts, float)
    plan = None
    short = approach_len < PRE - 1e-9
    cells = candidates(emb, obj, env, table_z, reach=short, seen=seen, part=part) if cells is None else cells
    if short:
        from dm.plan import Planner

        m = hand.m
        pts = np.vstack([env, obj])
        key, cnt = np.unique(np.floor(pts / 0.005).astype(np.int64), axis=0, return_counts=True)
        tree = cloud_tree((key[cnt >= 2] + 0.5) * 0.005)  # 5 mm voxels with 2 points or more (a stray point is noise)
        w = emb.wbc(floor_z=table_z) if floor_z is None else emb.wbc(floor_z=floor_z, support_z=table_z)
        planner = Planner(m, w, np.zeros(m.nq), np.random.default_rng(0))
        planner.tree = tree
        plan = planner, tree
    n_obj, n_wide = normals(obj), normals(obj, 128)  # (`_check`: which surface a pad meets is steep)
    # (the hand's environment without the points of what the thing stands on: that is the plane at `table_z`, its
    # points lie 0-1.5 mm off it, and as points they kept the fingers HIT_M more off it: of 20 small things (17-36 mm)
    # a marble and two wooden cubes had no grasp, the truth holding them 24 of 24, 19 of 21, 16 of 21. The links keep
    # them, and on a shelf (`floor_z`) the hand too: without them a screwdriver in a cabinet got a grasp whose way to
    # the pre-grasp took the wrist camera 11-23 mm into the cabinet's top; with them 20 things in it: 3 held, none hit)
    t_obj, t_env = cKDTree(obj), cKDTree(env) if len(env) else None
    low = env[np.abs(env[:, 2] - table_z) > HIT_M] if len(env) and floor_z is None else env
    t_hand = cKDTree(low) if len(low) else None
    c0 = obj.mean(0)
    out = []
    for i, (kind, alts) in enumerate(cells):
        cell = alts[0] if isinstance(alts, list) else alts
        a0 = cell.approach / np.linalg.norm(cell.approach)
        close0 = np.cross(cell.perp, a0)
        rec = {"i": i, "kind": kind, "q": float(cell.q), "pos": cell.pos.tolist(), "approach": a0.tolist(),
               "closing": close0.tolist(), "ok": False, "reason": "from below", "total": 0.0}  # fmt: skip
        out.append(rec)
        if a0[2] > 0.2:
            continue
        if alts is cell:  # one cell: as found, then tipped to its cone's edge
            alts = []
            for a in _tilted(a0, cell.cone, c0):
                cl = close0 - (close0 @ a) * a
                alts.append(Cell(cell.pos, a, np.cross(a, cl / np.linalg.norm(cl)), cell.cone, cell.q))
        best = None
        for alt in alts:
            r = _check(emb, hand, alt, obj, n_obj, t_obj, t_env, table_z, q_now, approach_len, plan, floor_z, seen, n_wide, t_hand)
            r["tilt_deg"] = float(np.degrees(np.arccos(np.clip(alt.approach @ a0, -1, 1))))
            if best is None or _rank(r) > _rank(best):
                best = r
            if r["ok"] and (r["holds"] or kind == "cap"):
                break  # (the first passing variant the thing does not widen past: the cell as found, if it is that;
                # of a cap's the first passing, the deepest: they are tried from the deepest up)
        rec.update(best)
    mid, kg = _weight(obj, table_z)
    for r in out:
        if r["ok"]:
            d, cl = mid - np.array(r["pos"][:2]), r["closing"]
            r["torque_Nmm"] = float(9.81e3 * kg * abs(cl[0] * d[1] - cl[1] * d[0]))  # (its lever about the pinch axis, level)
            if r["torque_Nmm"] > TURNS and r["kind"] != "bar":
                r["ok"], r["reason"] = False, "its weight would turn it in the fingers"
    # (a part made to hold the thing by before its other places: `total`'s terms are a box's seen from over it, a
    # handle's sides and a wall's are not seen and score 0.00-0.02 either way.) Then the weight's torque about the
    # pinch axis, under 80 N mm before over it: on the truth physics, 2430 runs, under 80 N mm 84-92 % held through a
    # shake without sliding, 80-200 23-59 %, over 200 1 of 199 (TURNS: those are not gone to); a hammer taken by its
    # head, 660-780 N mm, turned 31-41 deg in the fingers and stayed on the table. (No finer: in steps of 20 N mm a
    # 0.6 kg bottle went from a face grasp at 58 N mm, good 7 of 7, to its 58 mm wide body at 34, 2 of 7.) Then a pinch
    # the thing does not widen past before a cap; then `total`, which tells the truth's good from its bad no better
    # than chance (AUC 0.42-0.57)
    out.sort(key=lambda r: (r["ok"], r.get("holds", False), r["kind"] == "bar", r.get("torque_Nmm", 0) <= 80,
                            r["kind"] != "cap", r["total"]), reverse=True)  # fmt: skip
    return out


def _weight(obj: np.ndarray, table_z: float, cell: float = 0.004) -> tuple[np.ndarray, float]:
    """The thing's weight as its points tell it: the level middle of the volume under its top surface down to the
    table, and that volume at 1 g/cm3 (kg). (Over 52 plans with all of the right thing in view the middle was 3.9 mm
    off the true centre of mass level, median, 6.6 at the 90th percentile, 9.1 at most; the completed cloud's own
    voxels' middle 4.2 / 8.5 / 19.9. A thing cut by the image's border: 21-65 mm, the middle of the part in view.
    The volume over the true mass: 0.16-0.85 g/cm3 but the hammer's 1.2-1.6 and the Rubik's cube 1.1-1.2: water's
    is high for all else, which keeps the light things' order as it was.) ponytail: uniform density; a steel head
    or a hollow under a lid is not seen, then weigh it in the hand after the lift."""
    key = np.floor(obj[:, :2] / cell).astype(int)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    top = np.full(len(u), -np.inf)
    np.maximum.at(top, inv.ravel(), obj[:, 2])
    h = np.clip(top - table_z, 0, None)
    return ((u + 0.5) * cell * h[:, None]).sum(0) / max(h.sum(), 1e-9), float(h.sum() * cell**2 * 1e3)


def _rank(r: dict) -> tuple:
    """Of a cell's variants a passing one the thing does not widen past, else the passing one with the best total,
    else the one that failed latest (the geometry, IK at the grasp, IK on the way in, a collision): its reason is
    the cell's."""
    why = r["reason"]
    late = (4 if "no path" in why else 3 - r.get("hit_back_mm", 0.0) / 1e3 if "hits" in why else 2 if "on the way" in why
            else 1 if "at the grasp" in why else 0)  # fmt: skip
    return r["ok"], r["ok"] and r.get("holds", False), r["total"], late


def _tilted(a0: np.ndarray, cone: float, c0: np.ndarray) -> list[np.ndarray]:
    """The approach as found, then tipped to the cell's cone edge four ways: away from the base first (an arm reaching
    down near its base runs its wrist into its limit), toward it (the hand leaning away from what is between the base
    and the thing), and to either side."""
    out = np.r_[c0[:2] / np.linalg.norm(c0[:2]), 0.0]
    u = out - (out @ a0) * a0
    if np.linalg.norm(u) < 1e-6:
        return [a0]
    u /= np.linalg.norm(u)
    w = np.cross(a0, u)
    return [a0] + [np.cos(cone) * a0 + np.sin(cone) * d for d in (u, -u, w, -w)]


def _check(emb, hand: Hand, cell: Cell, obj, n_obj, t_obj, t_env, table_z: float, q_now, length: float = PRE,
           plan=None, floor_z: float | None = None, seen: int | None = None, n_wide=None, t_hand=...) -> dict:  # fmt: skip
    """`n_wide`: the thing's normals over 128 neighbours (score_grasps': once for all its cells). `t_hand`: the
    environment's tree for the hand's own spheres (score_grasps': without what the thing stands on; default `t_env`)."""
    t_hand = t_env if t_hand is ... else t_hand
    g = emb.gripper
    gap, _, across, ahead, behind = g.pads
    a, cl = cell.approach, np.cross(cell.perp, cell.approach)
    x = np.cross(cl, a)
    r = {"pos": cell.pos.tolist(), "approach": a.tolist(), "closing": cl.tolist(), "ok": False, "total": 0.0}

    # the thing between the pads, in the pinch frame (x across the pads, y closing, z approach)
    loc = np.c_[(obj - cell.pos) @ x, (obj - cell.pos) @ cl, (obj - cell.pos) @ a]
    col = (np.abs(loc[:, 0]) < across / 2) & (np.abs(loc[:, 1]) < gap)
    pad = col & (loc[:, 2] > -behind) & (loc[:, 2] < ahead)
    if pad.sum() < 5:
        r["reason"] = "the pads miss the thing"
        return r
    zmin = np.percentile(loc[col, 2], 2)
    y = loc[pad, 1]
    lo, hi = np.percentile(y, [2, 98])
    width = hi - lo
    angles, areas, tips = [], [], []
    for s, edge in ((-1, lo), (1, hi)):  # a side is seen when its outermost layer lies past the middle
        face = pad & (s * loc[:, 1] > s * edge - 0.005) & (s * (loc[:, 1] - (lo + hi) / 2) > 0.25 * width)
        if face.sum() < 5:
            angles.append(None)
            areas.append(0.0)
            continue
        # where the pad touches first: the layer's outermost quarter (a round thing 6 cm across: its 5 mm layer runs
        # 34 deg round from there, its normals with it, and to 17 mm nearer the palm)
        touch = np.nonzero(face)[0][s * loc[face, 1] >= np.percentile(s * loc[face, 1], 75)]
        angles.append(float(np.degrees(np.arccos(np.clip(np.median(np.abs(n_obj[touch] @ cl)), 0, 1)))))  # (median: edge points)
        tips.append(ahead - float(np.median(loc[touch, 2])))
        cells_seen = np.unique(np.floor(loc[face][:, [0, 2]] / 0.003).astype(int), axis=0)
        # of the pad over the thing's depth between the fingers (a pad past the thing's far end is not short of area)
        span = min(ahead, np.percentile(loc[col, 2], 98)) - max(-behind, zmin)
        areas.append(min(1.0, len(cells_seen) / max(1.0, (across / 0.003) * (span / 0.003))))
    more = _widen(loc, g.pads, seen)
    # the measured points at the two places the pads close on (within 5 mm of either end of what is between them), the
    # fewer: 0 where one of them is the thing's unseen side as completed (the stereo's own points end 1-3 mm short of
    # an outline; a pinch on a lying mug's foot had 13-30 on its seen side and 0 on the other, 12 mm outside the mug)
    own = pad if seen is None else pad & (np.arange(len(loc)) < seen)
    ends = min((own & (loc[:, 1] < lo + 0.005)).sum(), (own & (loc[:, 1] > hi - 0.005)).sum())
    r.update(width_mm=1e3 * width, insertion_mm=1e3 * (ahead - zmin), angle_deg=angles, area=areas, measured=int(ends),
             widen_mm=None if more is None else 1e3 * more[0], holds=bool(more is not None and more[0] <= WIDEN))  # fmt: skip
    if all(v is None for v in angles):
        r["reason"] = "no contact face seen"
        return r
    if g.max_open - width < 0.004:
        r["reason"] = "too wide for the open fingers"
        return r
    # a pad may meet the thing on the way in where its surface is steep to the approach, PUSH into the pad at most (a
    # ball's flank, a can's side: the fingertip pushes it aside), not where it is square to it (a box's top, a can's
    # lid: a fingertip pressed on it jams). On the truth the good poses on tennis balls, soup cans, oranges and
    # baseballs clear the open fingers by 0-1 mm, and the plan's cloud puts the thing 1-5 mm into them (its completed
    # sides to 9): all were refused, and with the 3 mm margin off still 16 of 17 oranges' poses. Placed 4-7 mm off,
    # the open finger pushed a tennis ball or a standing can 3-27 mm aside and they were held 43 of 44 and 14 of 14.
    # (Steep by the normals over 128 neighbours: over 16, stereo's 1-2 mm put 22-77 points of an orange's flank, true
    # 26 deg off square to the approach, at over 45; over 128 none.) ponytail: the simulated arm gives to nothing and
    # its fingers do not open past 70 mm: on the real arm a rigid thing wider than they open wedges, to be tried there
    back = tuple(np.arange(0.0, min(length, 0.06) + 1e-9, 0.03))  # (fingers_hit grows its boxes 3 mm: the 0.003 below)
    square = np.abs((normals(obj, 128) if n_wide is None else n_wide) @ a) > STEEP
    if fingers_hit(cell, obj[square], None, back=back, pads=g.pads) or fingers_hit(cell, obj, None, back=back, pads=(gap + PUSH + 0.003, *g.pads[1:])):
        r["reason"] = "a pad lands on the thing"
        return r

    # the way in: IK at the grasp, then every STEP back to the pre-grasp or the line's start (warm-started)
    qs, q = [], q_now
    for s in np.arange(0.0, length + 1e-9, STEP):
        q = _line_ik(emb, cell, q, qs, s, r, hand.d, hand.usable)
        if q is None:
            return r
    r.update(q_grasp=qs[0].tolist(), q_pre=qs[-1].tolist())
    # (planned: the QP executes the route and keeps its tool PLANE_M off the table plane, so a grasp closer stops short)
    table_m = 0.0 if plan is None else PLANE_M
    clear = _hits(hand, qs, STEP * np.arange(len(qs)), cell, t_env, t_obj, table_z, r, table_m, floor_z, t_hand)
    if clear is None:
        return r
    if plan is not None:
        planner, tree = plan
        # the line goes on out until the hand clears the planner's margin (1.5 cm tool, 2.5 links): from a start
        # inside it every random step of RRT-Connect fails (the fingers 1 cm off the box 3 cm out, clear by 5-6 cm)
        while (planner.gaps(qs[-1][None])[0] < planner.w.margin + 0.005).any():
            s = STEP * len(qs)
            if s > PRE + 1e-9:
                r["reason"] = "the hand is not clear anywhere on the line out"
                return r
            if _line_ik(emb, cell, qs[-1], qs, s, r, hand.d) is None:
                return r
            if (c2 := _hits(hand, qs[-1:], [s], cell, t_env, t_obj, table_z, r, table_m, floor_z, t_hand)) is None:
                return r
            clear = min(clear, c2)
        r["q_pre"] = qs[-1].tolist()
        t0 = time.perf_counter()
        path = planner.plan(np.asarray(q_now, float), [qs[-1]], tree, span=np.full(emb.dof, np.pi))
        r["plan_ms"] = 1e3 * (time.perf_counter() - t0)
        if path is None:
            r["reason"] = "no path to the line in"
            return r
        dense = np.vstack([a_ + np.linspace(0, 1, 20)[:, None] * (b_ - a_) for a_, b_ in pairwise(path)])
        travel = float(sum(np.abs(b_ - a_).max() for a_, b_ in pairwise(path)))
        r.update(path=[q.tolist() for q in path], path_rad=travel, line_mm=1e3 * STEP * (len(qs) - 1),
                 path_clear_mm=1e3 * float(planner.gaps(dense).min()))  # fmt: skip
    m = hand.m
    lim = m.jnt_range[: emb.dof]
    margin = float(min(np.minimum(q - lim[:, 0], lim[:, 1] - q).min() for q in (qs[0], qs[-1])))
    sc = {
        "parallel": float(np.clip(1 - max(v for v in angles if v is not None) / 30, 0, 1)),  # (the worse side: both hold)
        "area": float(np.mean(areas)),
        "width": float(np.clip((g.max_open - width - 0.004) / 0.02, 0, 1)),
        "depth": float(np.clip(min(tips) / 0.015, 0, 1)),
        "reach": float(np.clip(margin / np.radians(15), 0, 1)),
        "clear": float(np.clip((clear - 0.005) / 0.03, 0, 1)),
    }
    if plan is not None:
        sc["path"] = 1.0 / (1.0 + r["path_rad"] / 2.0)  # (0.5 at 2 rad of joint travel)
    r.update(ok=True, reason="", scores=sc, total=float(np.prod([max(0.05, v) for v in sc.values()])),
             clear_mm=1e3 * float(clear), joint_margin_deg=float(np.degrees(margin)))
    return r


def _line_ik(emb, cell: Cell, q, qs: list, s: float, r: dict, d, usable=None):
    """IK `s` m out along the cell's approach from q, appended to qs; None (and r's reason) if none or a jump. `d`: the
    caller's scratch MjData (not the embodiment's own: score_grasps may run beside another thread that uses that)."""
    a = cell.approach
    q = emb.ik(cell.pos - s * a, a, np.cross(cell.perp, a), q, restarts=0 if qs else RESTARTS, d=d, usable=usable)
    if q is None:
        r["reason"] = "no IK at the grasp" if not qs else "no IK on the way in"
        return None
    if qs and np.max(np.abs(q - qs[-1])) > np.radians(5):
        r["reason"] = "no IK on the way in (a jump)"
        return None
    qs.append(q)
    return q


def _hits(hand: Hand, qs, back, cell: Cell, t_env, t_obj, table_z: float, r: dict, table_m: float = 0.0,
          floor_z: float | None = None, t_hand=...):  # fmt: skip
    """The least clearance to the environment and table over the poses qs (`back` m out), from the outermost in;
    None (r's reason and hit_back_mm) at the first hit of the table (closer than `table_m`), the environment, or the
    thing other than by the pads. With `floor_z` the table plane is the hand's only (see score_grasps). `t_hand`:
    the environment the hand's own spheres are held against (default `t_env`)."""
    t_hand = t_env if t_hand is ... else t_hand
    clear = np.inf
    plane = table_z if floor_z is None else np.where(hand.tool, table_z, floor_z)
    for s, q in zip(back[::-1], qs[::-1]):
        c = hand.centres(q)
        tz = c[:, 2] - hand.sr - plane
        cnt = np.zeros(len(c), int) if t_env is None else t_env.query_ball_point(c, hand.sr + HIT_M, return_length=True)
        if t_hand is not t_env:
            cnt[hand.tool] = 0 if t_hand is None else t_hand.query_ball_point(c[hand.tool], hand.sr[hand.tool] + HIT_M, return_length=True)
        own = t_obj.query_ball_point(c, hand.sr + HIT_M, return_length=True) * ~hand.finger
        hit = None
        if (sg := hand.self_gap(q))[0] < SELF_M:
            hit = f"the arm's own {sg[1]} are {1e3 * sg[0]:.0f} mm apart"
        elif (tz < table_m).any():
            hit = f"the {hand.part[np.argmin(tz)]} hits the table"
        elif (cnt >= HIT_PTS).any():
            hit = f"the {hand.part[np.argmax(cnt)]} hits the environment"
        elif (own >= HIT_PTS).any():
            hit = f"the {hand.part[np.argmax(own)]} hits the thing"
        if hit:  # how far out the hand meets it: a QP goal on this cell stops about there
            r.update(reason=hit, hit_back_mm=1e3 * float(s))
            return None
        clear = min(clear, tz.min())
        if t_env is not None:
            d3 = t_env.query(c, k=HIT_PTS, distance_upper_bound=0.2)[0][:, -1]
            clear = min(clear, (d3 - hand.sr).min())
    return clear


def grasp_goal(cand: dict, back: float = 0.0, cone: float = np.radians(5), joint: bool = False) -> SetGoal:
    """The candidate as a QP goal `back` m out along its approach (0: the grasp itself), its IK posture (pre-grasp or
    grasp) as the null space's: a local QP alone settles in whatever IK branch it starts in (from the look pose, 3.5
    cm short of a pre-grasp at j5's limit). `joint`: the straight joint-space move to that posture instead (the way
    there from far: dm.wbc's pos=None goal, still kept off the cloud)."""
    a, cl = np.array(cand["approach"]), np.array(cand["closing"])
    post = cand.get("q_pre" if back > 0 else "q_grasp")
    post = None if post is None else np.array(post)
    if joint:
        return SetGoal(None, posture=post)
    return SetGoal(np.array(cand["pos"]) - back * a, a, cone, perp=np.cross(a, cl), posture=post)
