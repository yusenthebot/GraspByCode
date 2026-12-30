"""Python client SDK for controlling the NERO 7-DoF arm through the running standalone UI server.

Because ui_server.py is the sole owner of can0 and the wrist D435i, all manipulation scripts
talk to http://127.0.0.1:8780 while the operator watches live RGB/Depth/3D scene and retains
a software stop control in the browser. This is not a physical emergency stop.
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request

import numpy as np


class NeroClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8780"):
        self.base_url = base_url.rstrip("/")

    def _req(self, path: str, body: dict | None = None, timeout: float = 30.0):
        url = self.base_url + path
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code} on {path}: {raw}") from None

    def state(self) -> dict:
        return self._req("/api/state", timeout=5.0)

    def manual_state(self) -> dict:
        return self._req("/api/manual/state", timeout=5.0)

    def telemetry(self) -> dict:
        return self.state().get("tel") or {}

    def rgbd(self) -> dict:
        """Fetch synchronized RGB (720x1280x3), depth (480x848 m), joints, FK, camera pose, and env cloud."""
        with urllib.request.urlopen(self.base_url + "/api/ctrl/rgbd.npz", timeout=10.0) as r:
            z = np.load(io.BytesIO(r.read()))
            return {k: z[k] for k in z.files}

    def reset_camera(self, hardware: bool = False) -> dict:
        """Restart the D435i camera stream (soft restart or USB hardware_reset) if RGB freezes."""
        return self._req("/api/cam/reset", {"hardware": bool(hardware)}, timeout=15.0)

    def stop(self) -> dict:
        return self._req("/api/stop", {}, timeout=5.0)

    def wait_idle(self, timeout_s: float = 30.0) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            st = self.state()
            sv = st.get("servo")
            if sv is None or sv.get("phase") == "idle":
                return st
            time.sleep(0.1)
        raise TimeoutError(f"Arm still busy after {timeout_s}s")

    def home(self, wait: bool = True, timeout_s: float = 30.0) -> dict:
        res = self._req("/api/home", {}, timeout=10.0)
        if wait:
            return self.wait_idle(timeout_s=timeout_s)
        return res

    def recover(self) -> dict:
        """Re-enable tripped joint brakes in place without dropping the arm."""
        return self._req("/api/ctrl/recover", {}, timeout=15.0)

    def power_down(self, wait: bool = True, timeout_s: float = 30.0) -> dict:
        res = self._req("/api/manual/power-down", {}, timeout=10.0)
        if wait:
            return self.wait_idle(timeout_s=timeout_s)
        return res

    def move_joints(
        self,
        joints_deg,
        max_speed_deg_s: float = 15.0,
        timeout_s: float = 20.0,
        use_cloud: bool = True,
        tol_deg: float = 0.6,
        floor_z: float | None = None,
    ) -> dict:
        payload = {
            "joints_deg": [float(x) for x in joints_deg],
            "max_speed_deg_s": float(max_speed_deg_s),
            "timeout_s": float(timeout_s),
            "use_cloud": bool(use_cloud),
            "tol_deg": float(tol_deg),
        }
        if floor_z is not None:
            payload["floor_z"] = float(floor_z)
        return self._req("/api/ctrl/move_joints", payload, timeout=timeout_s + 10.0)

    def move_traj(
        self,
        waypoints_deg,
        max_speed_deg_s: float = 58.0,
        blend_deg: float = 9.0,
        tol_deg: float = 2.2,
        timeout_s: float = 25.0,
        use_cloud: bool = False,
        floor_z: float | None = None,
    ) -> dict:
        """Fluid multi-waypoint joint trajectory with seamless fly-through blending."""
        payload = {
            "waypoints_deg": [[float(x) for x in wp] for wp in waypoints_deg],
            "max_speed_deg_s": float(max_speed_deg_s),
            "blend_deg": float(blend_deg),
            "tol_deg": float(tol_deg),
            "timeout_s": float(timeout_s),
            "use_cloud": bool(use_cloud),
        }
        if floor_z is not None:
            payload["floor_z"] = float(floor_z)
        return self._req("/api/ctrl/move_traj", payload, timeout=timeout_s + 10.0)

    def push_stroke(
        self,
        p_start,
        p_end,
        approach=None,
        speed_m_s: float = 0.055,
        max_force_n: float = 12.0,
        cone_deg: float = 8.0,
        posture_deg=None,
        tare: bool = True,
        floor_z: float = -0.03,
    ) -> dict:
        """Force-guarded linear Cartesian push/slide stroke from `p_start` to `p_end`."""
        payload = {
            "p_start": [float(x) for x in p_start],
            "p_end": [float(x) for x in p_end],
            "speed_m_s": float(speed_m_s),
            "max_force_n": float(max_force_n),
            "cone_deg": float(cone_deg),
            "tare": bool(tare),
            "floor_z": float(floor_z),
        }
        if approach is not None:
            payload["approach"] = [float(x) for x in approach]
        if posture_deg is not None:
            payload["posture_deg"] = [float(x) for x in posture_deg]
        return self._req("/api/ctrl/push", payload, timeout=20.0)

    def move_pose(
        self,
        pos,
        approach=None,
        perp=None,
        cone_deg: float = 5.0,
        posture_deg=None,
        max_speed_deg_s: float = 15.0,
        timeout_s: float = 20.0,
        use_cloud: bool = True,
        pos_tol_m: float = 0.005,
        ang_tol_deg: float = 6.0,
        floor_z: float | None = None,
    ) -> dict:
        payload = {
            "pos": [float(x) for x in pos],
            "cone_deg": float(cone_deg),
            "max_speed_deg_s": float(max_speed_deg_s),
            "timeout_s": float(timeout_s),
            "use_cloud": bool(use_cloud),
            "pos_tol_m": float(pos_tol_m),
            "ang_tol_deg": float(ang_tol_deg),
        }
        if approach is not None:
            payload["approach"] = [float(x) for x in approach]
        if perp is not None:
            payload["perp"] = [float(x) for x in perp]
        if posture_deg is not None:
            payload["posture_deg"] = [float(x) for x in posture_deg]
        if floor_z is not None:
            payload["floor_z"] = float(floor_z)
        return self._req("/api/ctrl/move_pose", payload, timeout=timeout_s + 10.0)

    def open_gripper(self, effort_nm: float = 1.0, secs: float = 1.0) -> dict:
        return self._req("/api/ctrl/gripper", {"width_m": 0.070, "effort_nm": effort_nm, "secs": secs}, timeout=10.0)

    def set_gripper(self, width_m: float, effort_nm: float = 0.8, secs: float = 1.2) -> dict:
        return self._req("/api/ctrl/gripper", {"width_m": width_m, "effort_nm": effort_nm, "secs": secs}, timeout=10.0)

    def grip_soft(self, effort_nm: float = 0.6, squeeze_m: float = 0.002) -> dict:
        return self._req(
            "/api/ctrl/gripper",
            {"soft": True, "effort_nm": effort_nm, "squeeze_m": squeeze_m},
            timeout=15.0,
        )

    def tare_force(self, samples: int = 12) -> dict:
        """Zero 7-joint torque force estimator at current free-space posture."""
        return self._req("/api/ctrl/tare_force", {"samples": int(samples)}, timeout=10.0)

    def touch_down(
        self,
        approach=None,
        speed_m_s: float = 0.015,
        force_thresh_n: float = 3.5,
        max_travel_m: float = 0.10,
        backoff_m: float = 0.001,
        cone_deg: float = 5.0,
        posture_deg=None,
        tare: bool = True,
        floor_z: float = -0.04,
    ) -> dict:
        """Guarded force touch-down along `approach` until normal contact force >= `force_thresh_n`."""
        payload = {
            "speed_m_s": float(speed_m_s),
            "force_thresh_n": float(force_thresh_n),
            "max_travel_m": float(max_travel_m),
            "backoff_m": float(backoff_m),
            "cone_deg": float(cone_deg),
            "tare": bool(tare),
            "floor_z": float(floor_z),
        }
        if approach is not None:
            payload["approach"] = [float(x) for x in approach]
        if posture_deg is not None:
            payload["posture_deg"] = [float(x) for x in posture_deg]
        return self._req("/api/ctrl/touch_down", payload, timeout=max(20.0, max_travel_m / max(speed_m_s, 1e-3) + 12.0))

    def wipe(
        self,
        waypoints_xy,
        approach=None,
        target_fz_n: float = 5.0,
        max_fz_n: float = 14.0,
        speed_m_s: float = 0.06,
        k_adm: float = 0.0035,
        dz_bounds=(-0.025, 0.025),
        retract_m: float = 0.06,
        cone_deg: float = 6.0,
        posture_deg=None,
        floor_z: float = -0.04,
    ) -> dict:
        """Force-controlled admittance surface wiping along `waypoints_xy` at constant `target_fz_n`."""
        payload = {
            "waypoints_xy": [[float(p[0]), float(p[1])] for p in waypoints_xy],
            "target_fz_n": float(target_fz_n),
            "max_fz_n": float(max_fz_n),
            "speed_m_s": float(speed_m_s),
            "k_adm": float(k_adm),
            "dz_bounds": [float(dz_bounds[0]), float(dz_bounds[1])],
            "retract_m": float(retract_m),
            "cone_deg": float(cone_deg),
            "floor_z": float(floor_z),
        }
        if approach is not None:
            payload["approach"] = [float(x) for x in approach]
        if posture_deg is not None:
            payload["posture_deg"] = [float(x) for x in posture_deg]
        return self._req("/api/ctrl/wipe", payload, timeout=90.0)

    def publish_pipeline_viz(self, payload: dict) -> None:
        """Push live segmented objects + RL grasp candidates (+ 2D overlay JPEG) to the Web UI."""
        try:
            self._req("/api/pipeline/viz", payload, timeout=2.5)
        except Exception:
            pass
