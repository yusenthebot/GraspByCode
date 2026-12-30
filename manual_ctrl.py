"""Standalone manual joint jogging, measured HOME persistence, safe auto-enable, and power-down.

Manual console extension with self-contained collision path checks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np
from scipy.spatial import cKDTree


def check_path(hw, q_rad: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Verify a joint-space path (N, 7) rad against joint limits, observed cloud, self-collision, and floor."""
    import mujoco
    if np.any(q_rad < hw.LIM[:, 0]) or np.any(q_rad > hw.LIM[:, 1]):
        raise RuntimeError("Path violates joint limits")
    w = hw.EMB.wbc(floor_z=hw.TABLE_Z)
    m = hw.EMB.model()[0]
    d = mujoco.MjData(m)
    tree = cKDTree(cloud) if len(cloud) >= 10 else None
    i, j = w.pairs.T
    moving = np.array([m.body(int(b)).name != "link1" for b in w.sb])
    minimum = np.full(3, np.inf)
    for row in q_rad:
        d.qpos[w.qadr] = row
        mujoco.mj_kinematics(m, d)
        c = w.centers(d)
        cloud_gap = (tree.query(c)[0] - w.sr - w.margin - 0.005).min() if tree is not None else np.inf
        self_gap = (np.linalg.norm(c[i] - c[j], axis=1) - w.sr[i] - w.sr[j]).min()
        floor_gap = (c[:, 2] - w.sr - w.plane - w.plane_m)[moving].min()
        minimum = np.minimum(minimum, [cloud_gap, self_gap, floor_gap])
    if np.any(minimum < 0):
        raise RuntimeError(f"Path blocked by cloud/self/floor (mm): {(minimum * 1000).round(1).tolist()}")
    return minimum


def validate_joints(value, limits: np.ndarray) -> np.ndarray:
    q = np.asarray(value, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("需要 7 个限位内的有限关节角（度）")
    return q


class ManualController:
    mode, phase, result, err_mm, why = "manual", "idle", None, None, ""

    def __init__(self, ui, home_path: Path):
        self.ui, self.hw, self.arm, self.path = ui, ui.hw, ui.arm, Path(home_path)
        self.limits = np.degrees(self.hw.LIM)
        self.default_home = validate_joints(np.degrees(self.hw.EMB.home), self.limits)
        if self.path.exists():
            self.home = validate_joints(json.loads(self.path.read_text())["joints_deg"], self.limits)
        else:
            self.home = self.default_home.copy()
        self.hw.HOME[:] = self.home
        self.lock = threading.RLock()
        self.token, self.target, self.heartbeat, self.diag = None, None, 0.0, {}

    def fresh(self):
        if not self.arm.hist or time.time() - self.arm.hist[-1][0] > 0.25:
            raise RuntimeError("关节反馈过期，已停止")
        if time.time() - self.ui.S.tel.get("t", 0) > 1.5:
            raise RuntimeError("相机/深度反馈过期，已停止")

    def environment(self):
        self.fresh()
        return self.ui.S.env

    def idle(self):
        sv = self.ui.S.servo
        if self.ui.S.planning or (sv is not None and sv.phase != "idle"):
            raise RuntimeError("请先 STOP 并等机械臂停稳")

    def reserve(self, mode: str):
        self.idle()
        self.fresh()
        self.mode, self.phase, self.result, self.diag = mode, mode, None, {}
        self.ui.S.servo = self
        self.arm.stop.clear()

    def start(self) -> str:
        with self.lock, self.ui.S.lock:
            self.idle()
            self.fresh()
            st = self.arm.status()
            if not st["ok"] or not all(st["enabled"]):
                raise RuntimeError("机械臂未使能或有故障；先执行 Back home 自动使能回位")
            self.target = validate_joints(self.arm.joints(), self.limits)
            self.reserve("manual")
            self.ui.S.plan, self.ui.S.tracker = None, None
            self.token, self.heartbeat = uuid.uuid4().hex, time.monotonic()
            threading.Thread(target=self.run, daemon=True).start()
            return self.token

    def command(self, token: str, target=None):
        with self.lock:
            if self.token is None or token != self.token or self.phase != "manual" or self.arm.stop.is_set():
                raise RuntimeError("手动会话已停止，请重新开启")
            if target is not None:
                self.target = validate_joints(target, self.limits)
            self.heartbeat = time.monotonic()

    def run(self):
        try:
            rt = self.hw.Realtime(self.hw.EMB, floor_z=self.hw.TABLE_Z, dt=0.01)
            rt.wbc.vmax = np.minimum(rt.wbc.vmax, np.radians(6.0))
            sm = self.hw.Smooth(np.radians(self.arm.joints()))
            sm.VMAX, sm.AMAX, sm.SPEED = np.radians(6.0), np.radians(12.0), 10
            t = time.time() - 0.01
            while not self.arm.stop.is_set():
                self.fresh()
                with self.lock:
                    if time.monotonic() - self.heartbeat > 0.8:
                        raise RuntimeError("页面心跳超时，保持当前位置")
                    target = self.target.copy()
                *_, t = self.hw.tick(
                    self.arm, rt, sm, self.hw.SetGoal(None, posture=np.radians(target)), self.environment(), t
                )
                self.diag = dict(rt.diag)
                time.sleep(max(0.0, 0.01 - (time.time() - t)))
            self.result = "STOPPED: holding"
        except Exception as e:
            self.result = f"STOPPED: {e}"
        finally:
            self.arm.stop.set()
            try:
                self.arm.hold_here()
            finally:
                with self.lock:
                    self.token, self.phase = None, "idle"
                self.ui.S.say(self.result or "manual: stopped")

    def save_home(self):
        with self.lock, self.ui.S.lock:
            self.idle()
            self.fresh()
            q = validate_joints(self.arm.joints(), self.limits)
            history = [np.asarray(v) for t, v in list(self.arm.hist) if time.time() - t < 0.5]
            if len(history) < 10 or np.ptp(history, axis=0).max() > 0.2:
                raise RuntimeError("请先停止并等待关节稳定，再设置 HOME")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(joints_deg=q.tolist(), saved_at=time.time(), source="measured_joint_feedback"), indent=2
                )
                + "\n"
            )
            os.replace(tmp, self.path)
            self.home = q
            self.hw.HOME[:] = q
        self.ui.S.say("HOME saved from joint feedback: " + str(q.round(2).tolist()))
        return q.tolist()

    def start_home(self, reset: bool = False):
        with self.lock, self.ui.S.lock:
            if reset:
                self.idle()
                self.fresh()
                if self.path.exists():
                    backup = self.path.with_name(f"{self.path.stem}.before-reset-{time.time_ns()}.json")
                    os.replace(self.path, backup)
                self.home = self.default_home.copy()
                self.hw.HOME[:] = self.home
            self.reserve("home")
            target = self.home.copy()
        threading.Thread(target=self.run_home, args=(target,), daemon=True).start()

    def run_home(self, target: np.ndarray):
        try:
            st, q = self.arm.status(), np.asarray(self.arm.joints())
            if not all(st["enabled"]):
                if any(st["enabled"]) or st["err"] != 6 or np.abs(q - self.hw.REST).max() > 15:
                    raise RuntimeError("只有已核对的未使能 REST 邻域可以自动使能回位")
                deadline = time.monotonic() + 5.0
                self.ui.S.say("HOME: enabling at parked REST posture, then ramping to REST")
                while True:
                    if self.arm.stop.is_set() or time.monotonic() > deadline:
                        raise RuntimeError("使能取消或超时")
                    self.fresh()
                    if self.arm.r.enable():
                        break
                    time.sleep(0.05)
                self.fresh()
                self.arm.ramp(self.hw.REST, 3.0, speed=15)
            if self.arm.stop.is_set():
                raise RuntimeError("HOME cancelled")
            q = np.asarray(self.arm.joints())
            if np.abs(q - target).max() > 20 and np.abs(q - self.hw.REST).max() > 15:
                retreat = self.hw.backed_out(q)
                if retreat is None:
                    steps = max(2, int(np.ceil(np.max(abs(q - target)))) + 1)
                    check_path(self.hw, np.radians(np.linspace(q, target, steps)), self.environment())
                    self.ui.S.say("HOME: axial retreat unavailable; direct route passed cloud/self/floor checks")
                else:
                    self.hw.go_home(self.arm, self.environment, state=self, to=retreat)
            self.hw.go_home(self.arm, self.environment, state=self, to=target)
            self.result = "done"
            self.ui.S.say("HOME: done")
        except Exception as e:
            self.result = f"ERROR: {e}"
            self.arm.stop.set()
            if all(self.arm.status()["enabled"]):
                self.arm.hold_here()
            self.ui.S.say(self.result)
        finally:
            self.phase = "idle"

    def state(self) -> dict:
        with self.lock:
            st = self.arm.status()
            return dict(
                active=self.token is not None,
                target=self.target.tolist() if self.target is not None else None,
                busy=self.ui.S.planning or (self.ui.S.servo is not None and self.ui.S.servo.phase != "idle"),
                limits=self.limits.tolist(),
                home=self.home.tolist(),
                result=self.result,
                joints=np.asarray(self.arm.joints()).tolist(),
                enabled=all(st["enabled"]),
            )

    def start_power_down(self):
        with self.lock, self.ui.S.lock:
            self.idle()
            self.fresh()
            if not all(self.arm.status()["enabled"]):
                raise RuntimeError("电机未全部使能；不自动改变停机状态")
            self.reserve("power_down")
            self.ui.S.plan, self.ui.S.tracker = None, None
        threading.Thread(target=self.run_power_down, daemon=True).start()

    def run_power_down(self):
        try:
            q = np.asarray(self.arm.joints())
            # If far from HOME, first return safely to HOME before folding to REST
            if np.abs(q - self.home).max() > 5.0 and np.abs(q - self.hw.REST).max() > 15.0:
                self.ui.S.say("POWER DOWN: returning to HOME first")
                self.hw.go_home(self.arm, self.environment, state=self, to=self.home)
            self.ui.S.say("POWER DOWN: folding to REST")
            self.arm.ramp(self.hw.REST, 6.0, speed=15)
            err = self.arm.ramp(self.hw.REST, 1.0, speed=10)
            self.fresh()
            if self.arm.stop.is_set() or np.abs(err).max() > 3.0:
                raise RuntimeError(f"未到 REST（max err {np.abs(err).max():.2f}°）或已 STOP，保持使能")
            self.arm.r.disable()
            self.arm.g.disable_gripper()
            deadline = time.monotonic() + 3.0
            while any(self.arm.status()["enabled"]):
                self.fresh()
                if time.monotonic() > deadline:
                    raise RuntimeError("失能反馈超时；请检查电机状态")
                time.sleep(0.05)
            self.result = "电机已全部失能；已发送夹爪失能命令（非物理电源断开）"
            self.ui.S.say("POWER DOWN: " + self.result)
        except Exception as e:
            self.result = f"ERROR: {e}"
            if all(self.arm.status()["enabled"]):
                self.arm.hold_here()
            self.ui.S.say(self.result)
        finally:
            self.arm.stop.set()
            self.phase = "idle"
