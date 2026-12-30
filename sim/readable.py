"""Point-cloud to actuator setpoints. All planning uses a separate, empty robot model."""

import itertools

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def flat(x):
    return np.array([*x, 0.0])


def norm(x):
    return np.linalg.norm(x)


def norm2(x):
    return np.linalg.norm(x, axis=1)


def perp(n):
    return np.array([-n[1], n[0]])


def frame(n, tilt=0.0, side=0.0):
    x = flat(perp(n))
    y = flat(n)
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, z]) @ Rotation.from_rotvec([side, tilt, 0.0]).as_matrix()


class Arm:
    def __init__(self, model):
        self.m = model
        # Guard against small servo lag beside a wall. This model contains only the workcell.
        model.geom_margin[model.geom_bodyid == model.body("bin").id] = 0.0012
        self.f = mj.MjData(model)
        self.k = model.body("gripper_base").id
        self.lo, self.hi = model.jnt_range[:7].T + np.array([[0.025], [-0.025]])
        self.jp, self.jr = np.empty((2, 3, model.nv))

    def fk(self, q):
        f = self.f
        f.qpos[:7] = q
        mj.mj_kinematics(self.m, f)
        r = f.xmat[self.k].reshape(3, 3).copy()
        return f.xpos[self.k] + r[:, 2] * 0.118, r

    def ik(self, pos, rot, q, maxit=47, tol=0.00028):
        q = np.clip(q, self.lo, self.hi)
        for _ in range(maxit):
            p, r = self.fk(q)
            dp = pos - p
            w = Rotation.from_matrix(rot @ r.T).as_rotvec()
            if dp @ dp < tol**2 and w @ w < 0.002**2:
                return q
            mj.mj_comPos(self.m, self.f)
            mj.mj_jac(self.m, self.f, self.jp, self.jr, p, self.k)
            J = np.vstack((self.jp, self.jr * 0.16))[:, :7]
            goal = np.concatenate([dp, 0.16 * w])
            h = J.T @ J
            h.flat[::8] += 0.00013
            dq = np.linalg.solve(h, J.T @ goal)
            new = np.clip(q + dq / max(1, abs(dq).max() / 0.36), self.lo, self.hi)
            if abs(new - q).max() < 1e-6:
                break
            q = new
        return None

    def seeds(self, xy):
        yaw = np.degrees(np.arctan2(-xy[1], -xy[0]))
        for roll in [0, 90, -90, 135, -135, 45, -45]:
            yield np.radians([yaw, 32, 0, 80, roll, 5, 30])

    def follow(self, p, r, q):
        """Translate the pinch point and relax wrist attitude near joint limits."""
        q = q.copy()
        for it in range(50):
            x, w = self.fk(q)
            dp = p - x
            if norm(dp) < 0.00025:
                return q
            mj.mj_comPos(self.m, self.f)
            mj.mj_jac(self.m, self.f, self.jp, self.jr, x, self.k)
            a = self.jp[:, :7]
            b = self.jr[:, :7]
            z = Rotation.from_matrix(r @ w.T).as_rotvec()
            free = np.ones(7, bool)
            for _ in range(4):
                j = a * free
                k = (b * free) * (0.065 if it < 15 else 0.005)
                h = j.T @ j + k.T @ k
                h.flat[::8] += 0.00008
                v = np.linalg.solve(h, j.T @ dp + k.T @ (0.015 * z))
                bad = ((q < self.lo + 0.003) & (v < 0)) | ((q > self.hi - 0.003) & (v > 0))
                if not bad.any():
                    break
                free[bad] = False
            q = np.clip(q + v / max(1, abs(v).max() / 0.25), self.lo, self.hi)
        return None

    def safe(self, seq, width):
        f = self.f
        f.qpos[7:9] = [width / 2, -width / 2]
        for start, end in itertools.pairwise(seq):
            for q in np.linspace(
                start, end, max(6, int(np.ceil(abs(end - start).max() / 0.045)) + 1)
            ):
                f.qpos[:7] = q
                mj.mj_fwdPosition(self.m, f)
                if f.ncon:
                    return False
        return True

    def pose(self, xy, n, tip, height, opening, origin):
        if n @ perp(xy) < 0:
            n = -n
        for tilt in [0, -0.18, 0.18, -0.32, 0.32, 0.45, -0.45, 0.61, -0.61]:
            for flip in [1, -1]:
                r = frame(n * flip, tilt * flip)
                bottom = max(tip, 0.001 + 0.013 * abs(r[2, 0]))
                if bottom >= height - 0.0004 or (abs(r[2, 0]) > 0.39 and bottom > 0.49 * height):
                    continue
                p = flat(xy) + [0, 0, bottom] - 0.0178 * r[:, 2]
                for seed in list(self.seeds(xy))[:3]:
                    q = self.ik(p, r, seed, maxit=30)
                    if q is None:
                        continue
                    a = self.follow(p + [0, 0, 0.052], r, q)
                    if a is None or max(abs(a - q)) > 0.6:
                        continue
                    up = self.follow(p + [0, 0, 0.181], r, a)
                    if (
                        up is not None
                        and abs(up - a).max() < 1.25
                        and self.safe([q, a, up, origin], opening)
                    ):
                        return q, a, up
        return None

    def clear_fingers(self, others, plan, w):
        # Estimate collisions with surrounding clutter in the instantaneous hand frame.
        # Sampling along descent catches the downhill corner of an inclined pad.
        if not len(others):
            return True
        for u in [0, 0.20, 0.46, 0.72]:
            q, pre, _ = plan
            t, r = self.fk(q + (pre - q) * u)
            v = (others - t) @ r
            v[:, 1] = abs(v[:, 1]) - 0.5 * w
            if np.any(
                (abs(v[:, 0]) < 0.016)
                & (v[:, 2] > 0.0178 - 0.038)
                & (v[:, 2] < 0.0181)
                & (v[:, 1] > -0.0018)
                & (v[:, 1] < 0.013)
            ):
                return False
        return True

    def sweep(self, xy, out, length):
        # Rake from the safe side of the box with a narrow, inclined gripper.
        for tilt in [1.04, 0.88, 0.7, 0.56]:
            for flip in [-1, 1]:
                r = frame(perp(out) * flip, tilt * flip)
                tip = 0.001 + 0.013 * abs(r[2, 0])
                p = flat(xy) + [0, 0, tip] - 0.0178 * r[:, 2]
                for seed in self.seeds(xy):
                    q = self.ik(p, r, seed, maxit=24)
                    if q is None:
                        continue
                    pre = self.follow(p - r[:, 2] * 0.055, r, q)
                    if pre is None:
                        continue
                    up = self.follow(p - r[:, 2] * 0.13, r, pre)
                    end = p + flat(out) * length
                    go = self.ik(end, r, q)
                    if go is None or up is None:
                        continue
                    away = self.follow(end + [0, 0, 0.091], r, go)
                    if away is not None and self.safe([up, pre, q, go, away], 0.001):
                        return up, pre, q, go, away

    def clearance(self, cloud, pick, up, target, bin):
        # Conservatively extend the observed footprint to the support plane.
        center, rot = self.fk(pick)
        axes = rot[:2, :2].copy()
        axes /= np.linalg.norm(axes, axis=0)
        local = (cloud[:, :2] - center[:2]) @ axes
        low, high = local.min(0), local.max(0)
        span = np.array([low, high])
        edge = np.linspace(0, 1, 7)
        points = np.vstack(
            [
                np.column_stack((np.full_like(edge, a), low[1] + (high[1] - low[1]) * edge))
                for a in span[:, 0]
            ]
            + [
                np.column_stack((low[0] + (high[0] - low[0]) * edge, np.full_like(edge, a)))
                for a in span[:, 1]
            ]
        )
        base = np.c_[points @ axes.T, np.full(len(points), -center[2])] @ rot
        for q in np.linspace(up, target, 41):
            tcp, wrist = self.fk(q)
            delta = tcp + base @ wrist.T - bin
            if np.any((abs(delta[:, :2]) < [0.095, 0.10]).all(1) & (delta[:, 2] < 0.003)):
                return False
        return True

    def protected(self, bin, offset, up, pick, cloud):
        n = np.array([np.sign(offset[1] * bin[0]), 0.0])
        for tilt, gap in ((-0.14, 0.082), (-0.10, 0.093)):
            rot = frame(n, tilt * n[0] / np.sign(bin[0]))
            delta = rot @ offset
            goal = flat(bin[:2] - delta[:2]) + [0, 0, bin[2] + gap - min(delta[2], 0)]
            for seed in list(self.seeds(bin[:2]))[:3]:
                q = self.ik(goal, rot, seed)
                if (
                    q is not None
                    and self.safe([up, q, self.home], 0.07)
                    and self.clearance(cloud, pick, up, q, bin)
                ):
                    return q

    def delivery(self, bin, offset, crowded=False):
        xy = bin[:2]
        n = perp(xy) / norm(xy)
        # A long part can pivot over the rim on a pile. Pull back enough to reach
        # a level orientation. If IK fails, retain the original pitched approach.
        trials = [(0.016, 0, 0.027)] if crowded else []
        # Tall parts can bridge a stack. Place them off axis on the near side.
        if crowded == 2:
            trials = [(0.032, 0, 0.028)]
        for pull, tilt, gap in trials + [(0, t, 0.082) for t in [-0.31, -0.42, -0.55]]:
            rot = frame(n, tilt)
            target = xy - pull * xy / norm(xy) if pull else xy
            if crowded == 2 and pull:
                target = target + 0.018000000000000002 * perp(xy / norm(xy))
            delta = rot @ offset
            p = flat(target - delta[:2]) + [0, 0, bin[2] + gap - min(delta[2], 0)]
            q = self.ik(p, rot, next(self.seeds(xy)))
            if q is not None:
                return q
        return None


class Motor:
    def __init__(self, io):
        self.io = io
        self.arm = Arm(io.arm)
        self.arm.home = io.home
        self.q = io.home
        self.width = 0.070
        self.state = np.r_[self.q, 0.035, -0.035]

    def hold(self, t):
        self.state = self.io.tick(
            np.r_[self.q, self.width / 2, -self.width / 2], round(t / self.io.dt)
        )

    def move(self, name, q, t=0.36, width=None, speed=2.2):
        self.io.phase(name)
        w = self.width if width is None else width
        start = np.r_[self.q, self.width * 0.5, -self.width * 0.5]
        delta = np.r_[q, w * 0.5, -w * 0.5] - start
        n = int(
            np.ceil(
                max(t, 1.88 * max(abs(delta[:7])) / speed, abs(w - self.width) / 0.18) / self.io.dt
            )
        )
        for x in np.arange(1, n + 1) / n:
            self.state = self.io.tick(start + (x**3 * (10 + x * (-15 + 6 * x))) * delta)
        self.q = q
        self.width = w

    def separate(self, label, p):
        delta = p[:, :2] - self.io.bin[:2]
        center = np.median(delta, axis=0)
        bounds = np.array([0.085, 0.09])
        a = np.argmax(abs(center) - bounds)
        out = np.eye(2)[a] * np.sign(center[a])
        gap = np.min(delta @ out) - bounds[a]
        if gap > 0.08 or gap < 0.012:
            return False
        xy = self.io.bin[:2] + center + out * (bounds[a] + max(0.016, gap - 0.021) - center @ out)
        plan = self.arm.sweep(xy, out, 0.074)
        if plan is None or not self.arm.safe([self.q, *plan, self.io.home], 0.001):
            return False
        self.io.start_attempt(
            label, {"xy": xy, "axis": out, "rule": "sweep", "opening": 0.001, "tip": 0.001}
        )
        up, pre, q, go, away = plan
        self.move("approach", up, 0.7, 0.001)
        self.move("align", pre, 0.55)
        self.move("descend", q, 0.58)
        self.hold(0.15)
        self.move("slide", go, 0.75)
        self.hold(0.07)
        self.move("clear", away, 0.44)
        self.move("home", self.io.home, 0.7, 0.07)
        self.hold(0.2)
        self.io.finish_attempt()
        return True

    def pick(self, plan, width, drop, cloud, cam):
        q, pre, up = plan
        self.move("approach", up, 0.65, width)
        # Revalidate the contact patch in a new image. Masks have no persistent identity.
        point = self.arm.fk(q)[0][:2]
        old = cloud[norm2(cloud[:, :2] - point) < 0.041]
        groups, depth, f, xyz, r = scan(self.io, cam, detail=True)
        # Compare only points that should still be visible at the new optical pose.
        loc = (old - xyz) @ r
        hh, ww = depth.shape
        u, v = (loc[:, :2] * [-f, f] / np.minimum(loc[:, 2:], -1e-5) + [ww / 2, hh / 2]).T.astype(
            int
        )
        i = (u > 3) & (u < ww - 4) & (v > 3) & (v < hh - 4) & (loc[:, 2] < 0)
        visible = depth[v[i], u[i]] > -loc[i, 2] - 0.006
        old = old[i][visible]
        observed = np.concatenate([np.empty((0, 3))] + [p for _, p in groups])
        if len(old) > 40:
            from scipy.spatial import cKDTree

            dist = cKDTree(observed).query(old[::4], distance_upper_bound=0.1)[0].clip(0, 0.1)
            miss = float(np.quantile(dist, 0.55))
            self.io.report(mismatch_mm=round(miss * 1000, 2))
            if miss > 0.016:
                self.io.report(cancel="view changed", rescan=self.io.now)
                self.move("rescan", self.io.home, 0.85, 0.07)
                self.hold(0.22)
                return
        self.move("align", pre, 0.56)
        self.move("descend", q, 0.47)
        self.hold(0.125)
        self.move("close", q, 0.36, 0.0004)
        self.hold(0.11)
        measured = self.state[7] - self.state[8]
        self.io.report(measured=round(float(measured) * 1e3, 2), close=self.io.now)
        self.move("extract", pre, 0.46)
        self.move("lift", up, 0.68)
        self.hold(0.08)
        if self.state[7] - self.state[8] < 0.0012:
            self.io.report(abort="empty", empty=self.io.now)
            self.move("home", self.io.home, 0.85, 0.07)
            self.hold(0.22)
            return
        self.move("transfer", drop, 1.18, speed=1.75)
        self.hold(0.14)
        self.io.report(release=self.io.now)
        self.move("release", drop, 0.235, 0.07)
        self.hold(0.2)
        self.move("home", self.io.home, 0.85)
        self.hold(0.22)


def scan(io, cam, hidden=None, detail=False):
    depth, mask, f, xyz, r = io.sense(cam, detail)
    if hidden is not None:
        from scipy.ndimage import maximum_filter

        shadow = maximum_filter((depth > 0) & (depth < 0.235), 7)
        hidden.update(np.unique(mask[shadow]))
    y, x = np.nonzero(mask)
    p = (
        np.stack(
            [
                (x + 0.5 - mask.shape[1] / 2) / f,
                (mask.shape[0] / 2 - y - 0.5) / f,
                -np.ones(len(x)),
            ],
            1,
        )
        * depth[y, x, None]
    ) @ r.T + xyz
    labels = mask[y, x]
    valid = (
        (np.abs(p[:, :2] - io.bin[:2]) > [0.093, 0.102]).any(1)
        & (p[:, 2] > 0.0009)
        & (p[:, 2] < 0.22)
        & (p[:, 0] < -0.155)
        & (p[:, 0] > -0.6)
    )
    groups = [
        (int(l), p[(labels == l) & valid])
        for l in np.unique(labels[valid])
        if ((labels == l) & valid).sum() > 50
    ]
    return (groups, depth, f, xyz, r) if detail else groups


def candidates(p):
    xy = p[:, :2]
    h = np.quantile(p[:, 2], 0.98)
    axes = np.arange(90) * np.pi / 90
    uv = np.stack([np.cos(axes), np.sin(axes)], 1)
    pr = xy @ uv.T
    a, b = pr.min(0), pr.max(0)
    span = b - a
    idx = np.argmin(span * np.roll(span, 45))
    if span[(idx + 45) % 90] < span[idx]:
        idx = (idx + 45) % 90
    n = uv[idx]
    k = np.stack([n, perp(n)])
    proj = xy @ k.T
    lo, hi = proj.min(0), proj.max(0)
    center = (lo + hi) * 0.5 @ k
    w, length = hi - lo
    if w <= 0.061:
        # If the middle is hollow, find an off-center strip supported on *both* faces.
        u, v = (xy - center) @ k.T[:, 0], (xy - center) @ k.T[:, 1]
        high = p[:, 2] > 0.57 * h
        if not np.any((abs(v) < 0.009) & high):
            shifts = []
            for dist in [-1, 1]:
                d = dist * min(0.011, length * 0.21)
                strip = high & (abs(v - d) < 0.010)
                support = min(np.sum(strip & (u * sign > w * 0.5 - 0.004)) for sign in [-1, 1])
                if support > 5:
                    shifts.append((support, d))
            for _, d in sorted(shifts, reverse=True):
                off = d * perp(n)
                yield center + off, n, 0.24 * h, h, min(0.07, w + 0.017), -off, "shoulder"
        # Do not pinch a flared end with only the last millimetre of the pad.
        if length > 2 * w:
            wide = abs(u) > 0.415 * w
            if wide.any() and 0.007 < np.quantile(abs(v[wide]), 0.04) < 0.017:
                d = np.clip(np.median(v[wide]), -0.014, 0.014)
                band = abs(v - d) < 0.011
                if min(np.sum(band & (u * sgn > 0.39 * w)) for sgn in [-1, 1]) > 5:
                    off = d * perp(n)
                    yield (
                        center + off,
                        n,
                        max(0.0012, h * 0.15),
                        h,
                        min(0.07, w + 0.017),
                        -off,
                        "flare",
                    )
        for step in [0, 3, -3, 6, -6, 45, 12, -12, 24, -24, 36, -36]:
            j = (idx + step) % 90
            if span[j] > 0.061:
                continue
            yield (
                center,
                uv[j],
                max(0.0012, h * 0.15),
                h,
                min(0.07, span[j] + 0.017),
                np.zeros(2),
                "span",
            )
    if w > 0.061:
        high = xy[p[:, 2] > 0.74 * h]
        if len(high) > 12:
            # A tall crease has narrow upper support. A hollow rim spans the footprint.
            if np.min(np.ptp(high @ uv.T, axis=0)) < 0.50 * w:
                top = np.median(xy[p[:, 2] > 0.86 * h], axis=0)
                options = []
                for j, axis in enumerate(uv[::5]):
                    band = high[abs((high - top) @ perp(axis)) < 0.014]
                    if len(band) < 10:
                        continue
                    gap = np.ptp(band @ axis)
                    if gap > 0.052:
                        continue
                    options.append((gap, j, axis))
                for gap, j, axis in sorted(options):
                    yield top, axis, 0.37 * h, h, max(0.038, gap + 0.018), np.zeros(2), "crest"
            for edge in [perp(n), n, -n, -perp(n)]:
                side = high[(high - center) @ edge > np.max((high - center) @ edge) - 0.006]
                if len(side) < 6:
                    continue
                pick = np.median(side, axis=0)
                yield pick, edge, 0.28 * h, h, 0.043, center - pick, "lip"
        for j in range(8):
            axis = np.array([np.cos(j * np.pi / 8), np.sin(j * np.pi / 8)])
            peak = xy[p[:, 2] > 0.87 * h]
            yield np.median(peak, axis=0), axis, 0.002, h, 0.07, np.zeros(2), "ridge"


def plan(io, n=12, camera="wrist"):
    motor = Motor(io)
    motor.hold(0.7)
    past = []
    evidence = 0
    swept = 0
    searched = False
    for _ in range(n):
        hidden = set()
        groups = scan(io, camera, hidden)
        if not groups and not searched:
            # A finger can hide an *entire* small object. Certify an empty desk from both sides.
            searched = True
            for offset in [0.48, -0.48, 0]:
                view = io.home.copy()
                view[0] += offset
                motor.move("look", view, 0.56)
                motor.hold(0.18)
                hidden = set()
                groups = scan(io, camera, hidden)
                if groups:
                    break
        if groups and all(l in hidden for l, _ in groups):
            _, cloud = max(groups, key=lambda t: len(t[1]))
            xy = cloud[:, :2].mean(0)
            view = io.home.copy()
            view[0] = np.clip(np.arctan2(-xy[1], -xy[0]), -0.78, 0.78)
            motor.move("look", view, 0.55)
            motor.hold(0.18)
            hidden = set()
            groups = scan(io, camera, hidden)

        evidence += io.high

        def skip(p):
            return max((i for x, i in past if norm(p[:, :2].mean(0) - x) < 0.032), default=0)

        for label, p in sorted(groups, key=lambda x: (x[0] in hidden, skip(x[1]), -priority(x[1]))):
            chosen = None
            scene = np.concatenate([np.empty((0, 3))] + [g for l, g in groups if l != label])
            for idx, (xy, axis, tip, h, w, offset, tag) in enumerate(candidates(p)):
                if idx < skip(p):
                    continue
                # Sweep of the pad, including the occupied space behind a fully open finger.
                barrier = 0
                for other, g in groups:
                    if other == label:
                        continue
                    uv = g[:, :2] - xy
                    clash = (abs(uv @ axis) < w / 2 + 0.011) & (abs(uv @ perp(axis)) < 0.014)
                    if clash.sum() > 10:
                        barrier = max(barrier, np.quantile(g[clash, 2], 0.96) + 0.00125)
                if barrier > h - 0.003:
                    continue
                tip = max(tip, barrier)
                plan = motor.arm.pose(xy, axis, tip, h, w, motor.q)
                if plan is None:
                    continue
                if not motor.arm.clear_fingers(scene, plan, w):
                    continue
                _, rot = motor.arm.fk(plan[0])
                if tag == "crest" and abs(rot[2, 0]) > 0.1:
                    continue
                crowded = evidence >= 2 and (2 if h > 0.034 and abs(rot[2, 0]) > 0.22 else int(priority(p) > len(p)))
                grasp = rot.T @ flat(offset)
                drop = (
                    motor.arm.protected(io.bin, grasp, plan[2], plan[0], p)
                    if abs(grasp[1]) > 0.038 and tag == "lip"
                    else None
                )
                if drop is None:
                    drop = motor.arm.delivery(io.bin, grasp, crowded)
                if drop is None:
                    continue
                if not motor.arm.safe([plan[2], drop, io.home], w):
                    continue
                chosen = plan, w, drop
                break
            if chosen:
                break
        else:
            if swept < 2 and any(motor.separate(label, p) for label, p in groups):
                swept += 1
                continue
            return
        io.start_attempt(
            label, {"xy": xy, "axis": axis, "rule": tag, "tip": tip, "opening": w, "index": idx}
        )
        motor.pick(*chosen, p, camera)
        past.append((p[:, :2].mean(0), idx + 1))
        io.finish_attempt()

"""Group wrist depth samples into surfaces before proposing new grasps."""


from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

DEPTH_ONLY = True


def edges(depth, mask):
    """A sparse four-neighbor surface graph. Never connect opposite image borders."""
    y, x = np.nonzero(mask)
    index = y * depth.shape[1] + x
    u = np.repeat(np.arange(len(y))[:, None], 2, axis=1)
    v = np.full(np.array(depth.shape) + 1, -1)
    v[y, x] = np.arange(len(y))
    w = np.column_stack([v[y + 1, x], v[y, x + 1]])
    m = w >= 0
    i, j = u[m], w[m]
    d = depth[y, x]
    return index, i, j, abs(d[i] - d[j])


def components(dep, mask, t, focal):
    index, i, j, dist = edges(dep, mask)
    # A near and a far wall can belong to one small hollow component.
    rough, num = ndi.label(mask)
    sizes = np.bincount(rough.ravel())
    small = np.zeros(num + 1, bool)
    for label, sl in enumerate(ndi.find_objects(rough), 1):
        if sizes[label] < 40:
            continue
        span = max(ax.stop - ax.start for ax in sl)
        small[label] = span * np.median(dep[sl][rough[sl] == label]) / focal < 0.078
    keep = (dist < t) | small[rough.ravel()[index[i]]]
    table = csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(len(index),) * 2)
    labels = connected_components(table, directed=False)[1] + 1
    sizes = np.bincount(labels)
    z = np.zeros(dep.size, int)
    z[index] = np.where(sizes[labels] < 40, 0, labels)
    return z.reshape(dep.shape)


def patches(depth, f, xyz, r, bin):
    n, m = depth.shape
    a = (np.arange(m) + 0.5 - m / 2) / f
    b = (n / 2 - np.arange(n)[:, None] - 0.5) / f
    h = xyz[2] + depth * (a * r[2, 0] + b * r[2, 1] - r[2, 2])
    # Estimate the noise floor from visible, nearly coplanar desk pixels.
    near = abs(h[abs(h) < 0.003])
    cut = max(0.00155, min(0.0036, 4.2 * np.median(near))) if near.size > 200 else 0.00155
    y, x = np.nonzero((depth > 0.215) & (h > cut) & (h < 0.20))
    p = (np.column_stack((a[x], b[y, 0], -np.ones(len(y)))) * depth[y, x, None]) @ r.T + xyz
    keep = (
        (p[:, 0] < -0.155)
        & (p[:, 0] > -0.6)
        & (abs(p[:, 1]) < 0.30)
        & (np.abs(p[:, :2] - bin[:2]) > [0.093, 0.102]).any(1)
    )
    mask = np.zeros(depth.shape, bool)
    mask[y[keep], x[keep]] = True
    # Ignore isolated table speckle without eroding a narrow neck.
    support = ndi.uniform_filter(mask.astype(np.float32), 3)
    return components(depth, mask & (support > 0.33), 0.039, f)


def priority(points):
    """Pack long parts before small clutter can prop one end over the rim."""
    xy = points[:, :2]
    basis = np.linalg.eigh(np.cov(xy.T))[1]
    width, length = np.ptp(xy @ basis, axis=0)
    return len(points) * (4 if length > 0.102 and length > 2.15 * width else 1)


def high_surface(depth, f, eye, basis, target):
    # Two depth hits per square centimetre, clear of the walls and the hand.
    sampled = depth[::4, ::4]
    y, x = np.nonzero((sampled > 0.235) & (sampled < 1.35))
    u = (4 * x + 0.5 - depth.shape[1] / 2) / f
    v = (depth.shape[0] / 2 - 4 * y - 0.5) / f
    pts = (
        np.column_stack((u, v, -np.ones(len(u)))) * sampled[y, x, None] @ basis.T + eye
    )
    xy = pts[:, :2] - target[:2]
    inner = (abs(xy) < [0.07, 0.075]).all(1)
    high = inner & (pts[:, 2] > 0.6 * target[2]) & (pts[:, 2] < 0.20)
    a, b = np.floor(100 * xy[high]).astype(int).T
    hits = np.unique(32 * a + b, return_counts=True)[1]
    return np.count_nonzero(hits >= 2) >= 16


class Reader:
    def __init__(self, io):
        self.io = io

    def __getattr__(self, name):
        return getattr(self.io, name)

    def sense(self, camera, detail=False):
        depth, mask, f, xyz, r = self.io.sense(camera, detail)
        if mask is not None:
            raise ValueError("Depth-only input expected")
        groups = patches(depth, f, xyz, r, self.io.bin)
        if not detail:
            self.groups = groups
            self.packet = depth, f, xyz, r
            self.high = high_surface(depth, f, xyz, r, self.io.bin)
        return depth, groups, f, xyz, r

    def start_attempt(self, k, info):
        # Declare the predicted contact pixels before the first actuator command.
        # A one-way logger can identify the target. No label or success bit is returned.
        d, f, o, r = self.packet
        n, m = d.shape
        y, x = np.where(self.groups == k)
        pts = (
            np.column_stack(((x + 0.5 - m / 2) / f, (n / 2 - y - 0.5) / f, -np.ones(len(x))))
            * d[y, x, None]
        ) @ r.T + o
        delta = pts[:, :2] - info["xy"]
        axis = info["axis"]
        strip = (
            (abs(delta @ axis) < info["opening"] * 0.5 + 0.002)
            & (abs(delta @ [-axis[1], axis[0]]) < 0.0128)
            & (pts[:, 2] > info["tip"] - 0.0008)
        )
        ids = np.where(strip)[0] if strip.any() else np.arange(len(x))
        self.io.start_attempt((y * m + x)[ids], info)


def clear(io,n=12,camera="wrist"):
    return plan(Reader(io),n,camera)
