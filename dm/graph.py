"""An object as a cell graph, built from its segmented points (the L0 output the fields and the model read).

A cell is a voxel of the object's surface: position, normal, the material coordinate it had when first seen
(uv: where it sits on the flat object, what a task is written in), a stiffness and its uncertainty. Edges join
cells within 1.5 voxels and keep their rest length. Rigid, joint and elastic objects are the same graph; only
how edges couple differs (here: elastic, for cloth).
After the first frame the graph is not rebuilt: the world model predicts where every cell went, the cameras
correct the cells they can see, and the edges pull the hidden ones along.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class JointEdge:
    """A joint edge: `cells` move as one rigid part along one dof against the rest of the scene (a drawer's
    slide, a door's hinge). Nothing about it is given: it is fitted to the path one point of the part took."""

    kind: str  # "prismatic" | "revolute"
    axis: np.ndarray  # prismatic: unit direction the travel went; revolute: unit hinge axis, travel turns + about it
    origin: np.ndarray  # a point on the slide line / on the hinge axis
    range: tuple[float, float]  # travel seen from the path's first point: m along axis, or rad about it
    residual: float  # RMS distance of the path from the fitted line / circle (m)
    cells: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # the cells that move with it

    def move(self, p: np.ndarray, s: float) -> np.ndarray:
        """Points p (..., 3) on the part after a further travel s (m or rad)."""
        if self.kind == "prismatic":
            return p + s * self.axis
        k, r = self.axis, p - self.origin
        return self.origin + r * np.cos(s) + np.cross(k, r) * np.sin(s) + np.outer(r @ k, k).reshape(r.shape) * (1 - np.cos(s))

    def tangent(self, p: np.ndarray) -> np.ndarray:
        """Unit direction a point p of the part moves in as travel grows."""
        t = self.axis if self.kind == "prismatic" else np.cross(self.axis, p - self.origin)
        return t / (np.linalg.norm(t) + 1e-12)

    def travel(self, p0: np.ndarray, p: np.ndarray) -> float:
        """Travel (m or rad) that takes a point of the part from p0 to p."""
        if self.kind == "prismatic":
            return float((p - p0) @ self.axis)
        a, b = p0 - self.origin, p - self.origin
        return float(np.arctan2(np.cross(a, b) @ self.axis, a @ b - (a @ self.axis) * (b @ self.axis)))


def fit_joint(path: np.ndarray, tol: float = 0.002) -> JointEdge:
    """Prismatic or revolute, from the path (T, 3) of one point on the moving part: a line (PCA) and a circle
    (plane by PCA, then an algebraic fit in it) are both fitted; the circle is taken only when the line misses by
    more than `tol` (the noise) and by more than 3x the circle does. A short arc is a line until its sagitta
    (chord^2 / 8 r) clears the noise: 5 mm needs ~12 cm of travel on a 35 cm door."""
    p = np.asarray(path, float)
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c)
    u = vt[0] * np.sign(vt[0] @ (p[-1] - p[0]) + 1e-12)
    off = p - c - np.outer((p - c) @ u, u)
    line_res = float(np.sqrt((off**2).sum(1).mean()))
    s = (p - p[0]) @ u
    line = JointEdge("prismatic", u, c, (float(s.min()), float(s.max())), line_res)
    if line_res <= tol or len(p) < 5:
        return line
    n, e1 = vt[2], vt[0]
    e2 = np.cross(n, e1)
    q = np.c_[(p - c) @ e1, (p - c) @ e2]
    (a, b, k), *_ = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q**2).sum(1), rcond=None)
    r = np.sqrt(k + a * a + b * b)
    ctr = c + a * e1 + b * e2
    circ_res = float(np.sqrt(((np.linalg.norm(q - [a, b], axis=1) - r) ** 2 + ((p - c) @ n) ** 2).mean()))
    if line_res < 3 * circ_res:
        return line
    ang = np.unwrap(np.arctan2(q[:, 1] - b, q[:, 0] - a))
    ang -= ang[0]
    if ang[-1] < 0:  # turn the axis so that the travel is positive about it
        n, ang = -n, -ang
    return JointEdge("revolute", n, ctr, (float(ang.min()), float(ang.max())), circ_res)


@dataclass
class CellGraph:
    x: np.ndarray  # (N, 3) cell positions
    uv: np.ndarray  # (N, 2) material coordinates: the position on the object when first seen flat
    edges: np.ndarray  # (E, 2)
    rest: np.ndarray  # (E,) rest lengths
    phi: np.ndarray  # (N,) stretch stiffness in [0, 1] (PBD), identified online
    sigma: np.ndarray  # (N,) uncertainty of x (m)
    voxel: float
    joints: list[JointEdge] = field(default_factory=list)  # joint edges: parts that move against the rest

    @property
    def n(self) -> np.ndarray:
        """(N, 3) unit normals from each cell's neighbourhood (PCA), pointing up."""
        nb = cKDTree(self.x).query_ball_point(self.x, 2.1 * self.voxel)
        out = np.empty_like(self.x)
        for i, js in enumerate(nb):
            p = self.x[js] - self.x[js].mean(0)
            out[i] = np.linalg.svd(p, full_matrices=False)[2][-1] if len(js) > 2 else [0, 0, 1]
        return out * np.sign(out[:, 2:3] + 1e-9)

    def gap(self) -> np.ndarray:
        """(N,) largest angle (deg) between neighbouring edges around each cell in the material plane: ~90 inside,
        ~180 on an edge, ~270 at a corner. What a pinch from above can hold: the cloth's border, not its middle."""
        out = np.zeros(len(self.x))
        for i in range(len(self.x)):
            j = np.r_[self.edges[self.edges[:, 0] == i, 1], self.edges[self.edges[:, 1] == i, 0]]
            if len(j) < 2:
                out[i] = 360.0
                continue
            a = np.sort(np.degrees(np.arctan2(*(self.uv[j] - self.uv[i])[:, ::-1].T)))
            out[i] = np.max(np.diff(np.r_[a, a[0] + 360]))
        return out

    def hidden(self) -> np.ndarray:
        """(N,) a cell under another one (a folded-over layer): the camera sees the top layer only."""
        out = np.zeros(len(self.x), bool)
        for i, js in enumerate(cKDTree(self.x[:, :2]).query_ball_point(self.x[:, :2], 0.6 * self.voxel)):
            out[i] = (self.x[js, 2] > self.x[i, 2] + 0.003).any()
        return out

    def correct(self, pts: np.ndarray, gain: float = 0.5, rounds: int = 25) -> np.ndarray:
        """Non-rigid ICP of the graph onto the towel the cameras see. Each round: top-layer cells step toward
        their nearest observed point (one where the camera sees bare table is contradicted and goes to the
        nearest towel seen), cells step toward observed towel no cell explains (a predicted fold that did not
        happen leaves its real half unexplained; a slid sheet, its leading edge), then the edges restore the
        flat rest lengths over all cells, which carries hidden cells along and turns border pulls into in-plane
        shifts. Returns each top-layer cell's first-round miss (m), nan if hidden."""
        tree, n = cKDTree(pts), len(self.x)
        for r in range(rounds):
            dist, idx = tree.query(self.x)
            seen = ~self.hidden()
            if r == 0:
                miss = np.where(seen, dist, np.nan)
            step = np.where(seen[:, None], pts[idx] - self.x, 0.0)
            dc, ic = cKDTree(self.x).query(pts)
            lost = dc > 0.6 * self.voxel
            cnt = np.bincount(ic[lost], minlength=n)
            for k in range(3):
                step[:, k] += np.where(cnt > 0, np.bincount(ic[lost], pts[lost, k] - self.x[ic[lost], k], n), 0) / np.maximum(cnt, 1)
            self.x += gain * step
            for _ in range(5):
                d = self.x[self.edges[:, 1]] - self.x[self.edges[:, 0]]
                ln = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
                c = 0.25 * (ln[:, 0] - self.rest)[:, None] * d / ln
                np.add.at(self.x, self.edges[:, 0], c)
                np.add.at(self.x, self.edges[:, 1], -c)
        self.sigma = np.where(seen, 0.005, self.sigma + 0.005)
        return miss


def from_points(pts: np.ndarray, voxel: float = 0.025, min_pts: int = 3, one_layer: bool = False) -> CellGraph:
    """Cells = voxel means of the object's points (voxels with fewer than `min_pts` points only graze the
    surface); edges = cell pairs within 1.5 voxels (the 8-neighbourhood on a flat sheet). `one_layer`: cells over
    the same xy voxel less than half a voxel apart in height are one cell. A flat sheet lying across a boundary of
    the world-aligned grid (a towel's top at 0.876 m, the boundary 0.875) otherwise comes out on noisy depth as two
    stacked layers of cells, up to 17 edges a cell, and CellGraph.correct's Jacobi edge projection diverges
    (exp/real_cloth.py, PLAN 14.12)."""
    key = np.floor(pts / voxel).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    x = np.zeros((len(cnt), 3))
    np.add.at(x, inv.ravel(), pts)
    if one_layer:  # sums and counts merged along each column, bottom up, while the means stay within half a voxel
        o = np.lexsort((x[:, 2] / cnt, uk[:, 1], uk[:, 0]))
        z = x[o, 2] / cnt[o]
        new = np.r_[True, (np.diff(uk[o, :2], axis=0) != 0).any(1) | (np.diff(z) >= 0.5 * voxel)]
        x, cnt = np.add.reduceat(x[o], np.flatnonzero(new)), np.add.reduceat(cnt[o], np.flatnonzero(new))
    x /= cnt[:, None]
    x = x[cnt >= min_pts]
    e = np.array(sorted(cKDTree(x).query_pairs(1.5 * voxel)), int).reshape(-1, 2)
    rest = np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
    return CellGraph(x, x[:, :2].copy(), e, rest, np.full(len(x), 0.9), np.full(len(x), 0.005), voxel)


PADS = (0.040, 0.012, 0.028, 0.025, 0.035)  # Malo's finger pads about its pinch site (dm/malo.py's box geoms): the open
# gap's half, their thickness along the closing axis, width across it, reach ahead of the site and behind it (m)
# How much deeper than a cell the tool point goes so that the pads' middle, not their tips, closes on the thing (m):
# a pair's midpoint, 5 mm (Malo's pads' middle is 5 mm behind the pinch site; grasp_cells takes it from `pads`: the
# Piper's and the NERO's, 18.5 mm, whose tips at 5 mm closed on a bottle's front); a one-side cell (2.5 cm under a top, the
# hand 45 deg down), 15 mm: on the grasp bench's baseline the pads met the thing 20 mm past the tool point (median,
# truth contacts, G3 and G5), on their front 5 mm, and those grips dropped it on the way (PLAN 16.4)
DEEP = (0.005, 0.015)


def grasp_cells(pts: np.ndarray, width: float = 0.08, voxel: float = 0.008, n_max: int = 24, mu: float | None = None,
                other: np.ndarray | None = None, cover: bool = False, side: bool = False, finger_pts: int = 3,
                support_clear: float | None = None, pads: tuple = PADS) -> list:  # fmt: skip
    """Parallel-gripper contact cells of a rigid object from its own points (object frame, centred), no template.

    A cell pair is antipodal when their outward normals oppose (< -0.85) and the line between them runs within
    20 deg of both normals, closer than the open fingers (`width`). The tool centre goes midway, the fingers close
    along the pair, and the hand may come in along any direction square to that (sampled every 45 deg, never
    from below): the same Cell the controller takes (approach, closing axis via `perp`, 15 deg cone).
    PLAN 16 step 3, each off by default (then the cells are the old ones, bit for bit):
    `mu`: the pair test is the pads' friction cone instead: both normals within atan(mu) of the line (the pads' 1.5
      halved for margin, 0.75: 37 deg); the cell's q is the share of the cone left at its worse contact.
    `other` (the points round it, this frame; may be empty): the open pads and the palm (PADS), where the cell puts
      them and on the last 6 cm of the way in, may hold none of the thing's own points but those between the pads,
      and none of `other`; a cell that hits is moved back along its approach, 5 mm at a time up to 2 cm (the
      fingertips off the table beside a low thing), else dropped.
    `cover`: n_max cells spread over position and approach (farthest-point sampling), not every k-th of a list.
    `side`: the one-side cells too (`side_cells`, q 0.5: their far contact is not seen).
    `finger_pts`: how many points in a pad or the palm make a hit (`fingers_hit`'s min_pts). 3 counts stereo noise
      as a hit: a 6.6 cm can lying on its side leaves the open pads 7 mm each side; with 5 mm depth noise 2-8 of its
      cells passed at 3 points, 9-16 at 10 (PLAN 17.14, three yaws).
    `support_clear` (m, with `other`; PLAN 20, off by default): the open pads' lowest corners (PADS: the gap, their
      width, their reach ahead) kept this far over what the thing stands on (`support_z`), backed off along the
      approach as for `other`: a point count missed the deck under the fingertips beside a 3 cm loaf (its stereo points
      sparse there: 10 to a hit), and the fingertips met it in 8 of 21 touches.
    `pads`: the gripper's pads (PADS' layout; an embodiment's `Gripper.pads`) for `other`, `support_clear` and the
      one-side cells' open width (twice the gap's half less 2 mm: Malo's 7.8 cm) and how deep a pair's tool point
      goes (the pads' middle on the pair's: Malo's 5 mm, DEEP[0]). DEEP[1] stays Malo's bench measurement.
    ponytail: normals from a 2-voxel PCA."""
    from dataclasses import replace

    from dm.cells import Cell

    g = from_points(pts, voxel, min_pts=1)
    x, n = g.x, g.n
    n *= np.sign(((x - x.mean(0)) * n).sum(1, keepdims=True) + 1e-9)  # outward
    out = []
    tree = cKDTree(x)
    cone = None if mu is None else np.arctan(mu)
    if cone is not None:  # the same pairs and approaches, all at once (the loop below, kept for the old cells' order)
        cells = _cone_cells(x, n, tree, width, cone)
        x = x[:0]
    for i in range(len(x)):
        for j in tree.query_ball_point(x[i], width):
            d = x[j] - x[i]
            w = np.linalg.norm(d)
            if j <= i or w < 0.01:
                continue
            if cone is None:
                if n[i] @ n[j] > -0.85 or -(d / w) @ n[i] < 0.94 or (d / w) @ n[j] < 0.94:
                    continue
                q = 1.0
            else:
                worst = np.arccos(np.clip(min(-(d / w) @ n[i], (d / w) @ n[j]), -1, 1))
                if worst > cone:
                    continue
                q = float(1 - worst / cone)
            c = d / w
            u = np.cross(c, [0, 0, 1.0]) if abs(c[2]) < 0.9 else np.cross(c, [1.0, 0, 0])
            u /= np.linalg.norm(u)
            for t in np.deg2rad(np.arange(0, 360, 45)):
                a = np.cos(t) * u + np.sin(t) * np.cross(c, u)  # square to the closing axis
                if a[2] <= 0.3:  # not from below
                    out.append((x[i] + d / 2, a, c, q))
    # one cell per (centre on a 1 cm grid, approach, closing axis up to sign): the first (old) or the best q
    if cone is None:
        keep = {}
        for p, a, c, q in out:
            key = (*np.round(p / 0.01).astype(int), *np.round(a * 2).astype(int), *np.round(np.abs(c) * 2).astype(int))
            keep.setdefault(key, (p, a, c, q))
        cells = [Cell(p, a, np.cross(a, c), np.deg2rad(15), q) for p, a, c, q in keep.values()]
    deep = (pads[4] - pads[3]) / 2  # the tool point goes where the pads' middle lands on the thing (Malo: 5 mm, DEEP[0])
    if cone is not None:
        cells = [replace(k, pos=k.pos + deep * k.approach) for k in cells]
    if side:
        cells += [replace(k, pos=k.pos + (0.0 if cone is None else DEEP[1]) * k.approach, q=0.5) for k in side_cells(pts, np.zeros(3), 2 * pads[0] - 0.002)]
    if not (cover or other is not None):
        step = max(1, len(cells) // n_max)
        return cells[::step][:n_max]
    cells = _spread(cells, 2 * n_max if other is not None else n_max)
    if other is not None:
        zs = None if support_clear is None else support_z(pts, other)
        free = []
        for k in cells:
            for s in np.arange(0.0, 0.0151 + deep, 0.005):  # (back to 1.5 cm short of the pair's middle)
                k2 = replace(k, pos=k.pos - s * k.approach)
                if not fingers_hit(k2, pts, other, min_pts=finger_pts, pads=pads) and (zs is None or tips_z(k2, pads) >= zs + support_clear):
                    free.append(k2)
                    break
        cells = _spread(free, n_max)
    return cells


def support_z(pts: np.ndarray, other: np.ndarray, ring=(0.02, 0.06)) -> float | None:
    """The height of what a thing stands on (same frame as its points): `other`'s points `ring` (m) out from its
    footprint and under its lowest 5 %, their median (a plane); None without 20 of them. (Not right at its foot: a low
    loaf seen from above has its lower sides out of its mask and in `other`, under its seen bottom.)"""
    lo = np.percentile(pts[:, 2], 5)
    dist = cKDTree(pts[:, :2]).query(other[:, :2], distance_upper_bound=ring[1])[0]
    under = other[(dist >= ring[0]) & (dist < ring[1]) & (other[:, 2] < lo + 0.005)]
    return float(np.median(under[:, 2])) if len(under) >= 20 else None


def tips_z(cell, pads: tuple = PADS) -> float:
    """The lowest corner of the open pads at the cell (`pads`, Malo's by default: the gap's half plus their thickness,
    their width, their reach ahead of the site), its height in the cell's frame."""
    gap, thick, across, ahead, _ = pads
    a, b = cell.approach, cell.perp
    c = np.cross(b, a)
    return float(min((cell.pos + s * (gap + thick) * c + t * across / 2 * b + ahead * a)[2] for s in (-1, 1) for t in (-1, 1)))


def _cone_cells(x: np.ndarray, n: np.ndarray, tree: cKDTree, width: float, cone: float) -> list:
    """grasp_cells' pairs under the friction cone, vectorised: every pair within `width` (over 1 cm) whose outward
    normals both lie within `cone` of the line between them, 8 approaches square to it (none from below), one cell per
    (centre on a 1 cm grid, approach, closing axis up to sign), the best q kept."""
    from dm.cells import Cell

    ij = tree.query_pairs(width, output_type="ndarray")
    if not len(ij):
        return []
    d = x[ij[:, 1]] - x[ij[:, 0]]
    w = np.linalg.norm(d, axis=1)
    c = d / np.maximum(w, 1e-9)[:, None]
    worst = np.arccos(np.clip(np.minimum(-(c * n[ij[:, 0]]).sum(1), (c * n[ij[:, 1]]).sum(1)), -1, 1))
    ok = (w >= 0.01) & (worst <= cone)
    if not ok.any():
        return []
    mid, c, q = x[ij[ok, 0]] + d[ok] / 2, c[ok], 1 - worst[ok] / cone
    u = np.where((np.abs(c[:, 2]) < 0.9)[:, None], np.cross(c, [0, 0, 1.0]), np.cross(c, [1.0, 0, 0]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    t = np.deg2rad(np.arange(0, 360, 45))[None, :, None]
    a = (np.cos(t) * u[:, None] + np.sin(t) * np.cross(c, u)[:, None]).reshape(-1, 3)
    mid, c, q = np.repeat(mid, 8, 0), np.repeat(c, 8, 0), np.repeat(q, 8)
    up = a[:, 2] <= 0.3
    mid, a, c, q = mid[up], a[up], c[up], q[up]
    key = np.c_[np.round(mid / 0.01), np.round(a * 2), np.round(np.abs(c) * 2)].astype(int)
    o = np.argsort(-q, kind="stable")
    _, first = np.unique(key[o], axis=0, return_index=True)
    return [Cell(mid[i], a[i], np.cross(a[i], c[i]), np.deg2rad(15), float(q[i])) for i in o[np.sort(first)]]


def _spread(cells: list, n: int) -> list:
    """n of the cells far apart in position (cm) and approach (x3), the best q first (farthest-point sampling)."""
    if len(cells) <= n:
        return cells
    f = np.array([np.r_[k.pos / 0.01, 3 * k.approach] for k in cells])
    pick = [int(np.argmax([k.q for k in cells]))]
    dist = np.linalg.norm(f - f[pick[0]], axis=1)
    while len(pick) < n:
        pick.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(f - f[pick[-1]], axis=1))
    return [cells[i] for i in pick]


def fingers_hit(cell, own: np.ndarray, other: np.ndarray | None = None, back=(0.0, 0.03, 0.06), min_pts: int = 3,
                pads: tuple = PADS) -> bool:  # fmt: skip
    """Whether the open pads or palm (`pads`, Malo's by default; 3 mm margin) at the cell, or `back` m back along its approach on the
    way in, hold `min_pts` or more of the thing's own points `own` or of `other` (same frame). Own points between
    the pads are what they close on and do not count; own points behind the pads' roots (the palm) do: the thing
    goes deeper than the fingers."""
    gap, thick, across, ahead, behind = pads
    a, b = cell.approach, cell.perp
    c = np.cross(b, a)
    m = 0.003
    boxes = [(np.r_[s * (gap + thick / 2), 0, (ahead - behind) / 2], np.r_[thick / 2 + m, across / 2 + m, (ahead + behind) / 2 + m])
             for s in (-1, 1)] + [(np.r_[0, 0, -behind - 0.03], np.r_[gap + thick, 0.03, 0.03])]  # fmt: skip
    for q in (own, other):
        if q is None or not len(q):
            continue
        r = q - cell.pos
        loc = np.c_[r @ c, r @ b, r @ a]
        for dz in back:
            sh = loc + [0, 0, dz]
            if any((np.abs(sh - ctr) <= half).all(1).sum() >= min_pts for ctr, half in boxes):
                return True
    return False


def side_cells(pts: np.ndarray, c0: np.ndarray, open_: float = 0.078) -> list:
    """Cells for a thing seen from one side (its points `pts`, cells about `c0`): from one head the far side is not seen
    and there are no antipodal pairs (the top and the near side only). Across it along 8 closing directions where its
    width fits the open fingers (`open_`, from the points' spread across), from above or 45 deg down either way square
    to the closing axis, 2.5 and 6 cm under its top and at half its height if it is over 12 cm tall (exp/asym.py
    pick_top's one-side cell, all round; exp/tidy.py's candidates)."""
    from dm.cells import Cell

    top, h = pts[:, 2].max(), np.ptp(pts[:, 2])
    out = []
    for th in np.linspace(0, np.pi, 8, endpoint=False):
        close = np.r_[np.cos(th), np.sin(th), 0.0]
        side = np.r_[-close[1], close[0], 0.0]
        for below in (0.025, 0.06, h / 2) if h > 0.12 else (0.025, 0.06) if h > 0.08 else (min(0.025, 0.4 * h),):
            band_ = pts[np.abs(pts[:, 2] - (top - below)) < 0.02]
            if len(band_) < 10:
                continue
            w = np.ptp(band_ @ close)
            if w > open_:  # (the fingers open 8 cm)
                continue
            mid = band_.mean(0)
            mid = mid + ((band_ @ close).min() + w / 2 - mid @ close) * close  # the middle of the width across
            pos = np.r_[mid[:2], top - below] - c0
            for a in (np.array([0, 0, -1.0]), np.r_[0.7071 * side[:2], -0.7071], np.r_[-0.7071 * side[:2], -0.7071]):
                out.append(Cell(pos, a, np.cross(a, close), np.deg2rad(15)))
    return out


def rect_corners(pts: np.ndarray) -> np.ndarray:
    """(4, 2) corners of the smallest rectangle around the points (rotating calipers over the hull edges): a
    towel's corners from the cloud itself. The largest-gap cells are not enough: lying at 45 deg to the voxel
    grid, its tips keep too few points to make a cell and staircase edges win instead (one corner 28 cm off)."""
    from scipy.spatial import ConvexHull

    p = pts[:, :2]
    h = p[ConvexHull(p).vertices]
    best = None
    for e in np.diff(np.vstack([h, h[:1]]), axis=0):
        u = e / np.linalg.norm(e)
        r = np.array([u, [-u[1], u[0]]])
        q = h @ r.T
        lo, hi = q.min(0), q.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = (np.prod(hi - lo), r, lo, hi)
    _, r, lo, hi = best
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ r
