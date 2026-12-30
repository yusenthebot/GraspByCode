"""Whole-body paths around what the cameras see (the L2 plan, on demand when the straight way is blocked).

The robot is the controller's own sphere model, checked against the static part of the perceived cloud, against
itself, and against the controller's floor plane if it has one (dm.embodiment.ArmWBC). A goal is the same set the controller takes (tool position, approach axis in a cone, closing
axis perpendicular to a direction); damped least squares from a few seeds (the base around the hand, the arm
as it is or at home) turns it into free joint configurations, RRT-Connect joins the current configuration to
the nearest of them, and shortcutting straightens the result. The controller follows the waypoints as
straight joint-space moves and keeps its reactive rows for whatever moves or was not seen.
ponytail: Python RRT-Connect, 10-300 ms; VAMP-style SIMD checks if plans must come at control rate.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import cKDTree

RES = 0.015  # rad or m between collision-checked configurations (~1.5 cm of sphere motion at 1 m reach)


class Planner:
    def __init__(self, m: mujoco.MjModel, wbc, qpos: np.ndarray, rng: np.random.Generator):
        self.m, self.w, self.rng = m, wbc, rng
        self.d = mujoco.MjData(m)
        self.d.qpos[:] = qpos
        self.tree: cKDTree | None = None

    # ---- checks ---------------------------------------------------------------------------
    def gaps(self, qs: np.ndarray) -> np.ndarray:
        """(k, spheres) clearance of every sphere to the cloud, self pairs folded in as the smaller gap."""
        w, d = self.w, self.d
        c = np.empty((len(qs), len(w.sr), 3))
        for k, q in enumerate(qs):
            d.qpos[w.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            c[k] = w.centers(d)
        cap = 0.3 + w.sr.max()  # nothing this far matters, whatever the sphere's size
        dist, _ = self.tree.query(c.reshape(-1, 3), distance_upper_bound=cap)
        g = np.minimum(dist.reshape(len(qs), -1), cap) - w.sr
        if getattr(w, "floor_z", None) is not None:  # (dm.embodiment.ArmWBC's table plane, the tool's own)
            g = np.minimum(g, c[:, :, 2] - w.sr - w.plane)
        i, j = w.pairs.T
        self_gap = np.linalg.norm(c[:, i] - c[:, j], axis=2) - w.sr[i] - w.sr[j]
        np.minimum.at(g.T, i, (self_gap + w.margin[i] + 0.005).T)  # self pairs only need to stay apart
        return g

    def free(self, a: np.ndarray, b: np.ndarray, need: np.ndarray) -> bool:
        n = max(1, int(np.ceil(np.abs(b - a).max() / RES)))
        return bool((self.gaps(a + np.linspace(0, 1, n + 1)[1:, None] * (b - a)) >= need).all())

    # ---- goal configurations --------------------------------------------------------------
    def ik(self, q: np.ndarray, pos, approach=None, cone=0.0, perp=None, iters=60) -> np.ndarray | None:
        w, m, d = self.w, self.m, self.d
        q = q.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        wi = np.where(np.arange(len(q)) < 2, 0.0, 1.0)  # the seed places the base; yaw and arm do the reaching
        for _ in range(iters):
            d.qpos[w.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jp, jr, w.site)
            jpd, jrd = jp[:, w.dof], jr[:, w.dof]
            rot = d.site_xmat[w.site].reshape(3, 3)
            rows, errs = [jpd], [pos - d.site_xpos[w.site]]
            ang = 0.0
            if approach is not None:
                a = rot[:, 2]
                ang = np.arccos(np.clip(a @ approach, -1, 1))
                ax = np.cross(a, approach)
                ax /= np.linalg.norm(ax) + 1e-9
                rows.append((np.eye(3) - np.outer(a, a)) @ jrd)
                errs.append(max(ang - 0.7 * cone, 0.0) * ax)
            off = 0.0 if perp is None else rot[:, 0] @ perp
            if perp is not None:
                rows.append(np.cross(rot[:, 0], perp)[None] @ jrd)
                errs.append(np.array([-off]))
            if np.linalg.norm(errs[0]) < 0.004 and ang <= cone and abs(off) < 0.05:
                return q
            jac, e = np.vstack(rows), np.concatenate(errs)
            jw = jac * wi
            dq = wi * (jac.T @ np.linalg.solve(jw @ jac.T + 1e-3 * np.eye(len(e)), e))
            q = np.clip(q + dq * min(1.0, 0.3 / np.abs(dq).max()), w.qmin, w.qmax)
        return None

    def goals(self, q0, pos, approach, cone, perp, need, reach=(0.5, 0.6, 0.7, 0.8), n=3) -> list[np.ndarray]:
        """Up to `n` free configurations reaching the goal set, seeded nearest first: as is, then the base on
        rings `reach` m from the hand fanned +-60 deg (yawed with the fan, so the arm sees the hand the same
        way), the arm as is or at home."""
        u = q0[:2] - pos[:2]
        u /= np.linalg.norm(u) + 1e-9
        seeds = [q0]
        for phi in np.deg2rad([0, 25, -25, 50, -50]):
            rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            for r in reach:
                for arm in (q0[3:], self.w.home[3:]):
                    seeds.append(np.r_[pos[:2] + r * rot @ u, q0[2] + phi, arm])
        out = []
        for s in seeds:
            q = self.ik(s, pos, approach, cone, perp)
            if q is not None and (self.gaps(q[None])[0] >= need).all():
                out.append(q)
                if len(out) == n:
                    break
        return out

    # ---- path -----------------------------------------------------------------------------
    def plan(self, q0: np.ndarray, goals: list[np.ndarray], tree: cKDTree, iters=1500, step=0.3, span=None):
        """Waypoints from q0 to one of `goals` (q0 first), or None. Edges leaving q0 may not bring any sphere
        closer than it already is when that is inside the margin; nothing else gets that allowance. `span`: how far
        past q0 and the goals samples may go per joint (default: a mobile base's, 0.4 m on x, y, 90 deg of yaw, 180
        deg on the rest; a fixed arm passes its own)."""
        w = self.w
        self.tree = tree
        need = w.margin + 0.005
        start = np.minimum(need, self.gaps(q0[None])[0] - 0.005)
        scale = 1.0 / w.vmax  # distance in seconds at full speed

        def edge_ok(a, b, from_start):
            return self.free(a, b, start if from_start else need)

        for g in goals:  # often the straight way is free
            if edge_ok(q0, g, True):
                return [q0, g]
        if not goals:
            return None
        pad = np.r_[0.4, 0.4, np.pi / 2, [np.pi] * (len(q0) - 3)] if span is None else span
        lo = np.minimum(q0, np.min(goals, 0)) - pad
        hi = np.maximum(q0, np.max(goals, 0)) + pad
        lo, hi = np.maximum(lo, w.qmin), np.minimum(hi, w.qmax)
        ta = ([q0.copy()], [-1])  # tree from the start; nodes, parents
        tb = ([g.copy() for g in goals], [-1] * len(goals))
        a_is_start = True

        def nearest(tr, q):
            return int(np.argmin(np.linalg.norm((np.array(tr[0]) - q) * scale, axis=1)))

        def extend(tr, q, from_start):
            i = nearest(tr, q)
            v = (q - tr[0][i]) * scale
            dn = np.linalg.norm(v)
            new = q if dn <= step else tr[0][i] + v / dn * step / scale
            if not edge_ok(tr[0][i], new, from_start and i == 0):
                return None
            tr[0].append(new)
            tr[1].append(i)
            return dn <= step

        def branch(tr, i):
            out = []
            while i >= 0:
                out.append(tr[0][i])
                i = tr[1][i]
            return out

        for _ in range(iters):
            reached = extend(ta, lo + self.rng.random(len(q0)) * (hi - lo), a_is_start)
            if reached is not None:
                q_new = ta[0][-1]
                while (r := extend(tb, q_new, not a_is_start)) is False:
                    pass
                if r:
                    pa, pb = branch(ta, len(ta[0]) - 1), branch(tb, len(tb[0]) - 1)
                    path = pa[::-1] + pb[1:] if a_is_start else pb[::-1] + pa[1:]
                    return self.shortcut(path, start, need)
            ta, tb, a_is_start = tb, ta, not a_is_start
        return None

    def shortcut(self, path: list[np.ndarray], start, need, tries=60) -> list[np.ndarray]:
        for _ in range(tries):
            if len(path) < 3:
                break
            i, j = sorted(self.rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self.free(path[i], path[j], start if i == 0 else need):
                path = path[: i + 1] + path[j:]
        return path
