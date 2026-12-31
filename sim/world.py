"""Continuous MuJoCo world. Only actuator setpoints and the scheduled tosses affect dynamics."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .scene import BIN, HOME, RIM, STEP, compile_model, mj


@cache
def calibrated_arm():
    return compile_model(())[0]


@dataclass(frozen=True, slots=True)
class Port:
    """Bounded controller interface. No scene state, object IDs, masses or launch clock."""

    home: np.ndarray
    bin: np.ndarray
    dt: float
    arm: mj.MjModel
    tick: Callable
    sense: Callable
    phase: Callable
    start_attempt: Callable
    finish_attempt: Callable
    report: Callable
    clock: Callable

    @property
    def now(self):
        return self.clock()


class World:
    def __init__(self, parts, out, noise=0.0003, seed=12, log=True, commands=False):
        self.parts = parts
        self.path = Path(out)
        self.path.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.detail_rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
        self.arm = calibrated_arm()
        m, d = compile_model(parts)
        self.m, self.d = m, d
        self.home = HOME.copy()
        self.bin = np.r_[BIN, RIM]
        self.dt = STEP
        self.n = 0
        self.verbose = log
        self.capture: Callable[[], None] | None = None
        self.names = [o.name for o in parts]
        self.command_bytes = bytearray() if commands else None
        self.normal_force = bytearray()
        self.measured = np.zeros(2, np.float32)
        self.active = None
        self.snapshot = mj.MjData(m)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[2] = 0
        self.opt.geomgroup[3] = 0
        self.hand = m.body("gripper_base").id
        self.robot = [m.body(i).name for i in range(1, 14)]
        self.rigid = [
            o.name for o in parts if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, o.name) >= 0
        ]
        # Record every moving leaf. Object ownership is available only to the auditor.
        self.rigid += [
            m.body(j).name
            for j in range(1, m.nbody)
            if m.body_rootid[j] != j and m.body(m.body_rootid[j]).name in self.names
        ]
        self.bids = np.array([m.body(name).id for name in self.robot + self.rigid])
        self.cloth = {}
        for j in range(m.nflex):
            label = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, j)
            self.cloth[label] = slice(
                int(m.flex_vertadr[j]), int(m.flex_vertadr[j] + m.flex_vertnum[j])
            )
        self.ids = np.zeros(m.ngeom + 1, dtype=int)
        for s in self.rigid:
            self.ids[np.flatnonzero(m.geom_bodyid == m.body(s).id)] = (
                self.names.index(m.body(m.body_rootid[m.body(s).id]).name) + 1
            )
        self.flex_ids = np.array(
            [self.names.index(name) + 1 for name in self.cloth] + [0]
        )
        self.links = np.isin(
            m.geom_bodyid, [m.body(name).id for name in self.robot[1:]]
        )
        self.links_ext = np.r_[self.links, False]
        self.left = int(m.geom("pad1").id)
        self.right = int(m.geom("pad2").id)
        self.cam = mj.Renderer(m, height=540, width=960, max_geom=2500)
        self.events = []
        self.snapshots = []
        self.pairs = set()
        self.peak = 0.0
        self.tap = 0.0
        self.current_phase = "settle"
        self.marks = []
        self.names_by_mask = {}
        self.start = time.monotonic()
        self.steps_per_frame = round(0.02 / self.dt)
        self.flights = []
        self.waiting = []
        for o in parts:
            if not o.release:
                continue
            b = m.body(o.name).id
            begin = round(o.release / self.dt)
            span = round(0.024 / self.dt)
            # Model the throw as a short force and torque pulse on a free body.
            inertia = d.ximat[b].reshape(3, 3)
            torque = inertia @ (m.body_inertia[b] * inertia[2]) * o.spin
            impulse = np.r_[m.body_mass[b] * np.array(o.velocity), torque] / (
                self.dt * span
            )
            self.waiting.append((b, begin, span, impulse))
            self.flights.append(
                {
                    "name": o.name,
                    "start_step": begin,
                    "free_step": begin + span,
                    "force": impulse,
                }
            )
        self.throw_stop = max([t + n for _, t, n, _ in self.waiting], default=-1)
        self.release_pose = d.xpos.copy()
        self.record()

    def port(self):
        return Port(
            self.home.copy(),
            self.bin.copy(),
            self.dt,
            self.arm,
            self.tick,
            self.sense,
            self.phase,
            self.start_attempt,
            self.finish_attempt,
            self.report,
            lambda: self.now,
        )

    def settle(self):
        self.phase("settle")
        steps = round(2.5 / self.dt)
        steps += (-(self.n + steps)) % self.steps_per_frame
        self.tick(self.d.ctrl.copy(), steps)

    def centers(self):
        return {
            name: (
                self.d.flexvert_xpos[self.cloth[name]].mean(0)
                if name in self.cloth
                else self.d.body(name).xipos.copy()
            )
            for name in self.names
        }

    def log(self, *args):
        if self.verbose:
            print(f"{self.d.time:7.3f}", *args, flush=True)

    @property
    def now(self):
        return self.n * self.dt

    def record(self):
        m, d = self.m, self.d
        # mj_step integrates qpos last. Derive all displayed poses at that same instant
        # on an isolated data object so the recorder cannot disturb the solver.
        x = self.snapshot
        x.qpos[:] = d.qpos
        mj.mj_kinematics(m, x)
        mj.mj_flex(m, x)
        self.snapshots.append(
            (
                x.xpos[self.bids].copy(),
                x.xquat[self.bids].copy(),
                x.flexvert_xpos.copy(),
                d.qpos[:9].copy(),
                d.qvel[:9].copy(),
                d.ctrl.copy(),
                d.actuator_force.copy(),
            )
        )
        self.marks.append(
            (self.n, self.current_phase, sorted(self.pairs), self.peak, self.tap)
        )
        self.pairs = set()
        self.peak = self.tap = 0.0

    def advance(self, ctrl):
        m, d = self.m, self.d
        d.ctrl[:] = ctrl
        if self.command_bytes is not None:
            self.command_bytes.extend(d.ctrl.tobytes())
        self.measured.fill(0)
        if self.n <= self.throw_stop:
            for b, t, n, force in self.waiting:
                if self.n < t:
                    d.xfrc_applied[b, 2] = m.body_mass[b] * 9.81
                elif self.n < t + n:
                    if (
                        self.n == t
                        and np.linalg.norm(d.xpos[b] - self.release_pose[b]) > 1e-6
                    ):
                        raise RuntimeError(
                            f"Object disturbed before launch: {m.body(b).name}"
                        )
                    d.xfrc_applied[b] = force
                elif self.n == t + n:
                    d.xfrc_applied[b] = 0.0
        mj.mj_step(m, d)
        if self.capture is not None and self.n % (2 * self.steps_per_frame) == 0:
            self.capture()
        self.n += 1
        if d.ncon:
            self.peak = max(self.peak, -float(d.contact.dist.min()))
            g = d.contact.geom
            ix = np.flatnonzero(self.links_ext[g[:, 0]] | self.links_ext[g[:, 1]])
            if len(ix):
                for idx in ix:
                    c = d.contact[idx]
                    a, b = [int(x) for x in c.geom]
                    if not self.links_ext[a]:
                        a, b = b, a
                    link = m.geom(a).name or m.body(m.geom_bodyid[a]).name
                    hit = (
                        m.body(m.geom_bodyid[b]).name
                        if b >= 0
                        else mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, max(c.flex))
                    )
                    if b >= 0 and self.ids[b]:
                        hit = self.names[self.ids[b] - 1]
                    if hit == "world":
                        hit = m.geom(b).name or hit
                    self.pairs.add((link, hit))
                    if (
                        hit == self.active
                        and a in (self.left, self.right)
                        and c.efc_address >= 0
                    ):
                        # Elliptic cone contact stores the normal load in its first row.
                        self.measured[int(a == self.right)] += max(
                            0.0, d.efc_force[c.efc_address]
                        )
                    self.tap = max(self.tap, -float(c.dist))
        self.normal_force.extend(self.measured.tobytes())
        if self.n % self.steps_per_frame == 0:
            if (
                not np.isfinite(d.qpos).all()
                or any(w.number for w in d.warning)
                or abs(d.time - self.now) > 0.00001
            ):
                raise RuntimeError(f"Unstable solver at {self.n}")
            self.record()

    def phase(self, name):
        self.current_phase = name

    def tick(self, command, steps=1):
        for _ in range(steps):
            self.advance(command)
        return self.d.qpos[:9].copy()

    def sense(self, which="wrist", detail=False):
        """Only visible depth, anonymous segmentation and camera calibration cross the boundary."""
        m, d = self.m, self.d
        r = self.cam
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(d, camera=which, scene_option=self.opt)
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=which, scene_option=self.opt)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids, kind = seg.transpose(2, 0, 1)
        labels = np.zeros(depth.shape, np.int32)
        geo = kind == int(mj.mjtObj.mjOBJ_GEOM)
        labels[geo] = self.ids[ids[geo]]
        flex = kind == int(mj.mjtObj.mjOBJ_FLEX)
        labels[flex] = self.flex_ids[ids[flex]]
        rng = self.detail_rng if detail else self.rng
        lut = np.r_[0, 1 + rng.permutation(len(self.parts))]
        if not detail:
            self.names_by_mask = {
                int(lut[k + 1]): name for k, name in enumerate(self.names)
            }
        depth = depth + rng.normal(0, self.noise, depth.shape)
        i = m.camera(which).id
        focal = depth.shape[0] * 0.5 / np.tan(np.deg2rad(m.cam_fovy[i] / 2))
        return (
            depth,
            lut[labels],
            focal,
            d.cam_xpos[i].copy(),
            d.cam_xmat[i].reshape(3, 3).copy(),
        )

    def start_attempt(self, label, info):
        name = self.names_by_mask[label]
        self.active = name
        self.events.append(dict(start=self.now, name=name, **info))
        self.log(
            "try",
            len(self.events),
            name,
            info["rule"],
            np.round(info["xy"], 4),
            np.round(info["axis"], 2),
            round(info["tip"] * 1e3, 1),
        )

    def finish_attempt(self):
        self.active = None
        rec = self.events[-1]
        rec.update(end=self.now)
        pos = self.centers()[rec["name"]]
        self.log("end", rec["name"], np.round(pos, 3), "grip", rec.get("measured"))

    def report(self, **kwargs):
        self.events[-1].update(kwargs)

    def close(self, save=True):
        self.cam.close()
        if not self.snapshots:
            return
        frames = list(zip(*self.snapshots))
        data = {"normal": np.frombuffer(self.normal_force, np.float32).reshape(-1, 2)}
        if self.command_bytes is not None:
            data["actions"] = np.frombuffer(self.command_bytes, np.float64).reshape(
                -1, self.m.nu
            )
        data.update(
            dict(
                zip(
                    ("pos", "quat", "flex", "q", "v", "ctrl", "force"),
                    [np.asarray(x) for x in frames],
                )
            )
        )
        if save:
            np.savez_compressed(self.path / "states.npz", **data)
        meta = {
            "parts": [vars(o) for o in self.parts],
            "bodies": self.robot + self.rigid,
            "cloth": {k: [v.start, v.stop] for k, v in self.cloth.items()},
            "triangles": self.m.flex_elem.tolist(),
            "elements": self.m.flex_elemadr.tolist(),
            "events": self.events,
            "marks": self.marks,
            "dt": self.dt,
            "seconds": self.now,
            "flights": self.flights,
            "seed": self.seed,
            "noise": self.noise,
            "elapsed": time.monotonic() - self.start,
        }
        if save:
            (self.path / "run.json").write_text(
                json.dumps(
                    meta,
                    default=lambda x: (
                        x.item() if isinstance(x, np.generic) else x.tolist()
                    ),
                )
            )
        self.log(
            "final",
            {k: v.round(3).tolist() for k, v in self.centers().items()},
            "wall",
            round(meta["elapsed"], 1),
        )
        return meta, data
