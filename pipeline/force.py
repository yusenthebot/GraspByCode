"""Real-time N-DoF joint torque to 3D fingertip contact force estimator (cross-embodiment)."""
from __future__ import annotations

import mujoco
import numpy as np

from pipeline.embodiment import EmbodimentAdapter, get_default_embodiment


class ForceEstimator:
    """Estimates external 3D contact force F_env (N) acting ON the fingertip from N-joint motor torques.

    Model:
      tau_ext = sign * tau_meas - qfrc_bias(q) - tau_tare
      F_env   = -(J_v(q) @ J_v(q)^T + damp^2 I)^(-1) @ J_v(q) @ tau_ext

    Works identically on any 6-DoF or 7-DoF torque-sensing arm via `EmbodimentAdapter`.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        damping: float = 0.03,
        torque_sign: float | None = None,
        point_along_z: float | None = None,
        embodiment: EmbodimentAdapter | None = None,
    ):
        emb = embodiment if embodiment is not None else get_default_embodiment()
        self.emb = emb
        self.n_dof = emb.n_dof
        self.m, self.d, self.bid = emb.get_dynamics_model()
        self.alpha = float(alpha)
        self.damping = float(damping)
        self.torque_sign = float(emb.arm.torque_sign if torque_sign is None else torque_sign)
        self.point_along_z = float(emb.gripper.tip_offset_m if point_along_z is None else point_along_z)
        self.approach_axis_ee = np.asarray(emb.gripper.approach_axis_in_ee, dtype=np.float64)
        self.approach_axis_ee /= np.linalg.norm(self.approach_axis_ee) + 1e-12
        self.tau_tare = np.zeros(self.n_dof, dtype=np.float64)
        self.f_filt = np.zeros(3, dtype=np.float64)
        self.tau_ext_last = np.zeros(self.n_dof, dtype=np.float64)
        self.tau_grav_last = np.zeros(self.n_dof, dtype=np.float64)
        self._has_filt = False

    def _kinematics_and_grav(self, q_deg: np.ndarray):
        n = self.n_dof
        self.d.qpos[:n] = np.radians(np.asarray(q_deg, dtype=np.float64)[:n])
        self.d.qvel[:] = 0.0
        self.d.qacc[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        tau_grav = self.d.qfrc_bias[:n].copy()

        # Fingertip world position & 3xN translational Jacobian
        R = self.d.xmat[self.bid].reshape(3, 3)
        p_tip = self.d.xpos[self.bid] + self.point_along_z * (R @ self.approach_axis_ee)
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        mujoco.mj_jac(self.m, self.d, jacp, None, p_tip, self.bid)
        Jv = jacp[:, :n]
        return tau_grav, Jv

    def tare(self, q_deg: np.ndarray, tau_meas: np.ndarray) -> np.ndarray:
        """Zero out static gravity-model residual & friction at current free-space posture."""
        tau_grav, _ = self._kinematics_and_grav(q_deg)
        self.tau_tare = self.torque_sign * np.asarray(tau_meas, dtype=np.float64)[: self.n_dof] - tau_grav
        self.f_filt[:] = 0.0
        self._has_filt = True
        return self.tau_tare.copy()

    def update(self, q_deg: np.ndarray, tau_meas: np.ndarray) -> np.ndarray:
        """Compute EMA-filtered 3D contact force [Fx, Fy, Fz] (N) exerted by environment on fingertip."""
        tau_grav, Jv = self._kinematics_and_grav(q_deg)
        tau_m = self.torque_sign * np.asarray(tau_meas, dtype=np.float64)[: self.n_dof]
        tau_ext = tau_m - tau_grav - self.tau_tare
        self.tau_grav_last = tau_grav
        self.tau_ext_last = tau_ext

        # Damped least-squares pseudoinverse of J_v^T: F_env = -(J J^T + d^2 I)^-1 J tau_ext
        # Positive F_env[2] (+Z) means the table is pushing UP against the fingertip (normal pressing force).
        A = Jv @ Jv.T + (self.damping**2) * np.eye(3)
        f_raw = -np.linalg.solve(A, Jv @ tau_ext)

        if not self._has_filt:
            self.f_filt = f_raw
            self._has_filt = True
        else:
            self.f_filt = self.alpha * f_raw + (1.0 - self.alpha) * self.f_filt
        return self.f_filt.copy()
