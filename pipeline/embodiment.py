"""Cross-embodiment abstraction layer for scalable, robot- and gripper-agnostic manipulation.

Decouples the entire `pipeline/` (perception, 3D grasp synthesis, 6-DoF SO(3) IK, collision
checking, force estimation, online RL bandit, and execution) from any single arm or gripper:

  - Swap gripper? -> Change `GripperSpec` (or URDF + JSON profile): jaw width, tip/pinch
    offset, closing axis, and thin-object torque thresholds adapt automatically across
    grasp synthesis, IK, RL features, and contact verification.
  - Swap robot arm (6-DoF or 7-DoF)? -> Point `GenericMuJoCoEmbodiment` at the new arm's
    MuJoCo XML/URDF + `RobotProfile` JSON and implement `RobotInterface` (10 thin methods):
    DoF-agnostic SO(3) nullspace IK, automatic tight-joint centering, force estimation,
    eye-in-hand close-up look poses, and 3D collision checking adapt with ZERO pipeline edits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
from typing import Any, Callable, Protocol, runtime_checkable

import mujoco
import numpy as np


PROJ_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = PROJ_ROOT / "config" / "robots" / "nero_7dof.json"


@dataclass
class GripperSpec:
    """Physical and tactile specification of any 2-finger parallel gripper."""

    name: str = "nero_parallel_70mm"
    max_open_m: float = 0.070
    jaw_clearance_margin_m: float = 0.009  # open-jaw safety margin on rigid grasps
    pinch_offset_m: float = 0.118          # EE flange -> pinch center along approach axis
    tip_offset_m: float = 0.136            # EE flange -> fingertip end along approach axis
    closing_axis_in_ee: tuple[float, float, float] = (0.0, 1.0, 0.0)
    approach_axis_in_ee: tuple[float, float, float] = (0.0, 0.0, 1.0)
    default_effort_nm: float = 1.20
    thin_contact_min_width_mm: float = 0.35
    thin_contact_min_torque_nm: float = 0.26
    empty_air_max_width_mm: float = 0.25
    empty_air_max_torque_nm: float = 0.22

    @property
    def tip_minus_pinch_m(self) -> float:
        return max(0.0, float(self.tip_offset_m - self.pinch_offset_m))

    @property
    def max_rigid_grasp_width_mm(self) -> float:
        return max(10.0, float((self.max_open_m - self.jaw_clearance_margin_m) * 1000.0))

    @property
    def max_contact_width_mm(self) -> float:
        return float(max(0.0, self.max_open_m * 1000.0 - 4.0))


@dataclass
class ArmSpec:
    """Kinematic, workspace, and safety specification of any 6-DoF or 7-DoF arm."""

    name: str = "agilex_nero_7dof"
    dof: int = 7
    pinch_site: str = "pinch_site"
    ee_body: str = "gripper_base"
    home_deg: list[float] = field(default_factory=lambda: [0.0, -86.0, 0.0, 121.0, 0.0, 0.0, 70.0])
    joint_margin_deg: list[float] = field(default_factory=lambda: [3.0, 3.0, 3.0, 3.0, 5.0, 6.0, 6.0])
    forearm_roll_joint_idx: int = 4  # joint index seeded across 360 deg for full wrist yaw (e.g. j5 on 7-DoF, -1 on 6-DoF)
    workspace_x: tuple[float, float] = (-0.56, -0.15)
    workspace_y: tuple[float, float] = (-0.38, 0.38)
    near_base_x_m: float = -0.24
    min_clearance_mm: float = 10.2
    min_self_clearance_mm: float = 10.2
    self_filter_pad_m: float = 0.070
    torque_sign: float = 1.0
    use_home_2d_finger_mask: bool = True  # only for NERO wrist D435i HOME-view open-finger wedges


@dataclass
class RobotProfile:
    """Serializable robot + gripper configuration loaded from JSON."""

    arm: ArmSpec = field(default_factory=ArmSpec)
    gripper: GripperSpec = field(default_factory=GripperSpec)
    model_xml: str | None = None
    handeye_json: str | None = None

    @classmethod
    def from_json(cls, path: Path | str) -> "RobotProfile":
        data = json.loads(Path(path).read_text())
        arm_d = dict(data.get("arm", {}))
        if "workspace_x" in arm_d:
            arm_d["workspace_x"] = tuple(arm_d["workspace_x"])
        if "workspace_y" in arm_d:
            arm_d["workspace_y"] = tuple(arm_d["workspace_y"])
        grip_d = dict(data.get("gripper", {}))
        if "closing_axis_in_ee" in grip_d:
            grip_d["closing_axis_in_ee"] = tuple(grip_d["closing_axis_in_ee"])
        if "approach_axis_in_ee" in grip_d:
            grip_d["approach_axis_in_ee"] = tuple(grip_d["approach_axis_in_ee"])
        return cls(
            arm=ArmSpec(**arm_d),
            gripper=GripperSpec(**grip_d),
            model_xml=data.get("model_xml"),
            handeye_json=data.get("handeye_json"),
        )

    def to_json(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


@runtime_checkable
class RobotInterface(Protocol):
    """Minimal hardware / simulator backend protocol required by `PickAndPlacePipeline`.

    Implement these methods to connect ANY real robot driver (NERO, Franka FR3, UR5,
    Piper, I2RT YAM) or MuJoCo simulation backend directly to the manipulation pipeline.
    """

    def rgbd(self) -> dict: ...
    def telemetry(self) -> dict: ...
    def home(self, wait: bool = True, timeout_s: float = 25.0) -> dict: ...
    def recover(self) -> dict: ...
    def move_joints(
        self,
        q_deg,
        max_speed_deg_s: float = 35.0,
        timeout_s: float = 15.0,
        use_cloud: bool = True,
        tol_deg: float = 2.0,
        floor_z: float = -0.02,
    ) -> dict: ...
    def move_pose(
        self,
        pos_m,
        approach=None,
        perp=None,
        cone_deg: float = 5.0,
        posture_deg=None,
        max_speed_deg_s: float = 22.0,
        timeout_s: float = 12.0,
        use_cloud: bool = False,
        pos_tol_m: float = 0.003,
        ang_tol_deg: float = 5.0,
        floor_z: float = -0.02,
    ) -> dict: ...
    def open_gripper(self, effort_nm: float = 1.0, secs: float = 0.4) -> dict: ...
    def set_gripper(self, width_m: float, effort_nm: float = 1.0, secs: float = 0.4) -> dict: ...
    def grip_soft(self, effort_nm: float = 1.0, squeeze_m: float = 0.010, speed_m_s: float = 0.02) -> dict: ...
    def touch_down(
        self,
        approach=None,
        speed_m_s: float = 0.016,
        force_thresh_n: float = 6.0,
        max_travel_m: float = 0.035,
        backoff_m: float = 0.001,
        posture_deg=None,
        tare: bool = True,
        floor_z: float = -0.04,
    ) -> dict: ...
    def publish_pipeline_viz(self, payload: dict) -> None: ...


class EmbodimentAdapter:
    """Base kinematics, collision, and extrinsics adapter for any 6-DoF / 7-DoF robot + gripper."""

    def __init__(self, profile: RobotProfile):
        self.profile = profile
        self.arm = profile.arm
        self.gripper = profile.gripper
        self.n_dof = int(profile.arm.dof)

    @property
    def home_deg(self) -> np.ndarray:
        return np.asarray(self.arm.home_deg, dtype=np.float64)

    def get_ik_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
        raise NotImplementedError

    def joint_limits_rad(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return safe IK limits (lo, hi, mid) in radians with joint margins applied."""
        m, _, _ = self.get_ik_model()
        n = self.n_dof
        raw_lo = m.jnt_range[:n, 0].copy()
        raw_hi = m.jnt_range[:n, 1].copy()
        margins = np.asarray(self.arm.joint_margin_deg, dtype=np.float64)
        if len(margins) != n:
            margins = np.full(n, 4.0, dtype=np.float64)
        m_rad = np.radians(margins)
        # Never collapse a narrow joint range below 50% of its span
        m_rad = np.minimum(m_rad, 0.20 * np.maximum(raw_hi - raw_lo, 0.05))
        lo = raw_lo + m_rad
        hi = raw_hi - m_rad
        return lo, hi, 0.5 * (lo + hi)

    def nullspace_weights(self) -> np.ndarray:
        """Auto-derive DoF-agnostic nullspace centering weights inversely proportional to joint span.

        Narrow-range joints (e.g., NERO j6 [-42,+50] or Franka j4/j6) automatically receive
        stronger centering pull so IK never pins tight wrist joints against hardware stops!
        """
        lo, hi, _ = self.joint_limits_rad()
        span = np.maximum(hi - lo, 0.35)
        w = 0.03 + 0.14 * np.clip(np.radians(105.0) / span - 0.35, 0.0, 1.2)
        return w.astype(np.float64)

    def wrist_comfort(self, q_rad: np.ndarray) -> float:
        """DoF-agnostic wrist limit comfort in [0, 1] over the last 3 joints."""
        lo, hi, mid = self.joint_limits_rad()
        q_arr = np.asarray(q_rad, dtype=np.float64)[: self.n_dof]
        half = np.maximum(0.5 * (hi - lo), 0.1)
        idx = slice(max(0, self.n_dof - 3), self.n_dof)
        util = np.abs(q_arr[idx] - mid[idx]) / half[idx]
        return float(np.clip(1.0 - float(np.max(util)), 0.0, 1.0))

    def fk_ee(self, q_deg: np.ndarray) -> np.ndarray:
        """4x4 base-to-EE-flange transform (or pinch frame fallback)."""
        raise NotImplementedError

    def closing_axis_world(self, q_deg: np.ndarray) -> np.ndarray:
        """Unit finger closing axis in robot base frame for joint angles `q_deg`."""
        T_ee = self.fk_ee(q_deg)
        cl_ee = np.asarray(self.gripper.closing_axis_in_ee, dtype=np.float64)
        v = T_ee[:3, :3] @ cl_ee
        return v / (float(np.linalg.norm(v)) + 1e-12)

    def fingertip_positions_world(self, q_deg: np.ndarray) -> np.ndarray:
        """Return (2, 3) open-jaw fingertip positions in base frame for floor clearance check."""
        T_ee = self.fk_ee(q_deg)
        a_w = T_ee[:3, :3] @ np.asarray(self.gripper.approach_axis_in_ee, dtype=np.float64)
        c_w = T_ee[:3, :3] @ np.asarray(self.gripper.closing_axis_in_ee, dtype=np.float64)
        tip_c = T_ee[:3, 3] + self.gripper.tip_offset_m * a_w
        half = 0.30 * self.gripper.max_open_m
        return np.vstack([tip_c - half * c_w, tip_c + half * c_w])

    def camera_in_ee(self) -> np.ndarray:
        """4x4 EE-flange-to-wrist-camera transform `T_ee_cam`."""
        raise NotImplementedError

    def camera_in_pinch(self) -> np.ndarray:
        """4x4 pinch_site-to-camera transform derived from `GripperSpec` + `T_ee_cam`."""
        z_ee = np.asarray(self.gripper.approach_axis_in_ee, dtype=np.float64)
        z_ee /= np.linalg.norm(z_ee) + 1e-12
        x_ee = np.asarray(self.gripper.closing_axis_in_ee, dtype=np.float64)
        x_ee = x_ee - np.dot(x_ee, z_ee) * z_ee
        x_ee /= np.linalg.norm(x_ee) + 1e-12
        y_ee = np.cross(z_ee, x_ee)
        T_ee_pinch = np.eye(4, dtype=np.float64)
        T_ee_pinch[:3, 0] = x_ee
        T_ee_pinch[:3, 1] = y_ee
        T_ee_pinch[:3, 2] = z_ee
        T_ee_pinch[:3, 3] = self.gripper.pinch_offset_m * z_ee
        return np.linalg.inv(T_ee_pinch) @ self.camera_in_ee()

    def make_collision_checker(self, table_z: float, tree: Any) -> Callable[[np.ndarray], np.ndarray]:
        """Return `gaps_mm(qs_rad) -> [min_env_mm, min_self_mm]` for a trajectory `qs_rad`."""
        raise NotImplementedError

    def self_filter_points(self, pts: np.ndarray, q_deg: np.ndarray, pad_m: float | None = None) -> np.ndarray:
        """Boolean mask keeping points OUTSIDE the robot's own body."""
        return np.ones(len(pts), dtype=bool)

    def get_dynamics_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
        """Return `(model, data, ee_body_id)` for gravity-compensated torque-to-force estimation."""
        m, d, _ = self.get_ik_model()
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.arm.ee_body)
        if bid < 0:
            bid = m.nbody - 1
        return m, mujoco.MjData(m), int(bid)


class NeroEmbodimentAdapter(EmbodimentAdapter):
    """Concrete adapter for AgileX NERO 7-DoF backed by `nero_hw` + `dm.embodiment`."""

    def __init__(self, profile: RobotProfile | None = None):
        import nero_hw as hw

        self._hw = hw
        if profile is None:
            if DEFAULT_PROFILE_PATH.exists():
                profile = RobotProfile.from_json(DEFAULT_PROFILE_PATH)
            else:
                profile = RobotProfile()
        super().__init__(profile)
        self._sf = hw.SelfFilter()
        self._m_sf = self._sf.m
        self._d_sf = mujoco.MjData(self._m_sf)
        self._m_ik = hw.EMB.model()[0]
        self._d_ik = mujoco.MjData(self._m_ik)
        self._tls_ik = threading.local()
        self._sid = self._m_ik.site(self.arm.pinch_site).id
        self._wbc_cache: dict[float, Any] = {}

    def get_ik_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
        d = getattr(self._tls_ik, "d", None)
        if d is None:
            d = mujoco.MjData(self._m_ik)
            self._tls_ik.d = d
        return self._m_ik, d, self._sid

    def fk_ee(self, q_deg: np.ndarray) -> np.ndarray:
        return self._hw.fk(np.asarray(q_deg, dtype=np.float64))

    def fingertip_positions_world(self, q_deg: np.ndarray) -> np.ndarray:
        # Use exact GripperSpec tip offset if user swapped gripper length, else native hw.skeleton
        if abs(self.gripper.tip_offset_m - self._hw.TIP) > 1e-4 or abs(self.gripper.max_open_m - 0.070) > 1e-4:
            return super().fingertip_positions_world(q_deg)
        _, tips = self._hw.skeleton(np.asarray(q_deg, dtype=np.float64))
        return tips

    def camera_in_ee(self) -> np.ndarray:
        return np.asarray(self._hw.X, dtype=np.float64)

    def _get_wbc(self, floor_z: float):
        key = round(float(floor_z), 3)
        if key not in self._wbc_cache:
            self._wbc_cache[key] = self._hw.EMB.wbc(floor_z=key)
        return self._wbc_cache[key]

    def make_collision_checker(self, table_z: float, tree: Any) -> Callable[[np.ndarray], np.ndarray]:
        w = self._get_wbc(table_z)
        m, d = self._m_sf, self._d_sf
        i_p, j_p = w.pairs.T
        min_env = self.arm.min_clearance_mm
        min_self = self.arm.min_self_clearance_mm

        def gaps_mm(qs: np.ndarray) -> np.ndarray:
            mg = np.array([np.inf, np.inf], dtype=np.float64)
            for q in qs:
                d.qpos[w.qadr] = q
                mujoco.mj_kinematics(m, d)
                cc = w.centers(d)
                eg = (tree.query(cc)[0] - w.sr).min() if tree is not None else np.inf
                sg = (np.linalg.norm(cc[i_p] - cc[j_p], axis=1) - w.sr[i_p] - w.sr[j_p]).min()
                mg = np.minimum(mg, [eg, sg])
                if mg[0] * 1000.0 < min_env or mg[1] * 1000.0 < min_self:
                    return mg * 1000.0
            return mg * 1000.0

        return gaps_mm

    def self_filter_points(self, pts: np.ndarray, q_deg: np.ndarray, pad_m: float | None = None) -> np.ndarray:
        pad = self.arm.self_filter_pad_m if pad_m is None else float(pad_m)
        return self._sf(pts, np.asarray(q_deg, dtype=np.float64), pad=pad)

    def get_dynamics_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
        bid = mujoco.mj_name2id(self._m_sf, mujoco.mjtObj.mjOBJ_BODY, self.arm.ee_body)
        return self._m_sf, mujoco.MjData(self._m_sf), int(bid)


class GenericMuJoCoEmbodiment(EmbodimentAdapter):
    """Drop-in adapter for ANY 6-DoF or 7-DoF MuJoCo XML / URDF robot + custom gripper!

    Requires ZERO `nero_hw` dependency — simply provide a `mujoco.MjModel` (from any XML/URDF),
    a `RobotProfile` (arm DoF/limits + gripper jaw width/offsets), and `T_ee_cam` extrinsics.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        profile: RobotProfile,
        T_ee_cam: np.ndarray | None = None,
        link_sphere_radius_m: float = 0.040,
    ):
        super().__init__(profile)
        self._m = model
        self._d = mujoco.MjData(model)
        self._tls_ik = threading.local()
        self._sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.arm.pinch_site)
        if self._sid < 0:
            raise ValueError(f"Site '{self.arm.pinch_site}' not found in MuJoCo model")
        self._ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.arm.ee_body)
        if self._ee_bid < 0:
            self._ee_bid = model.nbody - 1
        self._T_ee_cam = np.eye(4, dtype=np.float64) if T_ee_cam is None else np.asarray(T_ee_cam, dtype=np.float64)
        self._link_r = float(link_sphere_radius_m)

    def get_ik_model(self) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
        d = getattr(self._tls_ik, "d", None)
        if d is None:
            d = mujoco.MjData(self._m)
            self._tls_ik.d = d
        return self._m, d, int(self._sid)

    def fk_ee(self, q_deg: np.ndarray) -> np.ndarray:
        self._d.qpos[: self.n_dof] = np.radians(np.asarray(q_deg, dtype=np.float64)[: self.n_dof])
        mujoco.mj_kinematics(self._m, self._d)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self._d.xmat[self._ee_bid].reshape(3, 3)
        T[:3, 3] = self._d.xpos[self._ee_bid]
        return T

    def camera_in_ee(self) -> np.ndarray:
        return self._T_ee_cam.copy()

    def make_collision_checker(self, table_z: float, tree: Any) -> Callable[[np.ndarray], np.ndarray]:
        m = self._m
        d = mujoco.MjData(m)
        n = self.n_dof
        body_ids = list(range(1, m.nbody))
        r_link = self._link_r

        def gaps_mm(qs: np.ndarray) -> np.ndarray:
            mg = np.array([np.inf, np.inf], dtype=np.float64)
            for q in qs:
                d.qpos[:n] = q[:n]
                mujoco.mj_kinematics(m, d)
                pts_b = d.xpos[body_ids]
                eg = (tree.query(pts_b)[0] - r_link).min() if (tree is not None and len(pts_b) > 0) else np.inf
                # Simple non-adjacent link self-distance check
                sg = np.inf
                for i in range(len(pts_b)):
                    for j in range(i + 2, len(pts_b)):
                        sg = min(sg, float(np.linalg.norm(pts_b[i] - pts_b[j])) - 1.5 * r_link)
                mg = np.minimum(mg, [eg, sg])
            return mg * 1000.0

        return gaps_mm


_DEFAULT_EMBODIMENT: EmbodimentAdapter | None = None


def get_default_embodiment() -> EmbodimentAdapter:
    """Return the singleton default NERO embodiment adapter (lazy-loaded)."""
    global _DEFAULT_EMBODIMENT
    if _DEFAULT_EMBODIMENT is None:
        _DEFAULT_EMBODIMENT = NeroEmbodimentAdapter()
    return _DEFAULT_EMBODIMENT


def load_embodiment(profile_path: Path | str | None = None) -> EmbodimentAdapter:
    """Load an embodiment adapter from a JSON `RobotProfile` (or default NERO)."""
    if profile_path is None:
        return get_default_embodiment()
    prof = RobotProfile.from_json(profile_path)
    if prof.arm.name.startswith("agilex_nero") or prof.model_xml is None:
        return NeroEmbodimentAdapter(prof)
    xml_path = Path(prof.model_xml)
    if not xml_path.is_absolute():
        xml_path = PROJ_ROOT / xml_path
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    T_cam = np.eye(4, dtype=np.float64)
    if prof.handeye_json:
        he_path = Path(prof.handeye_json)
        if not he_path.is_absolute():
            he_path = PROJ_ROOT / he_path
        if he_path.exists():
            he = json.loads(he_path.read_text())
            if "T_ee_cam" in he:
                T_cam = np.asarray(he["T_ee_cam"], dtype=np.float64)
    return GenericMuJoCoEmbodiment(m, prof, T_ee_cam=T_cam)
