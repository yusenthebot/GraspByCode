"""Real-robot Online Contextual Bandit (Bayesian LinUCB) Grasp-Pose Quality Learner.

Designed specifically for sample-efficient real-world manipulation on NERO 7-DoF:
  - Evaluates multiple geometrically valid, collision-verified grasp poses (s, a) per object
    using a 14-dimensional color-agnostic 3D geometry & kinematic feature vector phi(s, a).
  - Maintains a Bayesian linear reward posterior (A, b) initialized from a physics-informed
    prior theta_0 so Episode 1 starts safe and high-performing, then updates online after
    EVERY real-robot pick from continuous physical reward (success, zero-slip, hold torque).
  - Persists posterior + experience replay buffer to `config/grasp_bandit.json` across runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from pipeline.embodiment import EmbodimentAdapter
from pipeline.grasp_strategies import (
    GraspCandidate,
    MAX_RIGID_GRASP_WIDTH_MM,
    _find_protruding_peak_and_ridge,
    _local_slice_width_mm,
    eval_antipodal_contact_3d,
)
from pipeline.perception import ObjectCluster


DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent / "config" / "grasp_bandit.json"
BANDIT_SCHEMA_VERSION = 2

FEATURE_NAMES = (
    "bias",
    "jaw_margin",            # 1 - w_eff / 61mm (higher = more open-jaw clearance)
    "narrow_align",          # |dot(cl_xy, thin_xy)| (1.0 = exact perpendicular to long edge)
    "protrusion_relief",     # min(1, (peak_z - median_z) / 40mm)
    "peak_proximity",        # exp(-dist(pg_xy, peak_xy) / 35mm)
    "local_pad_density",     # fraction of object points inside the finger pad zone (avoids hollow gaps!)
    "tip_levelness",         # 1 - min(1, |cl_z| * w_eff / max(4, h_mm))
    "approach_verticality",  # -a_z in [0, 1]
    "side_x_protrusion",     # (1 - (-a_z)) * protrusion_relief (side pinch excels on tall bumps!)
    "clearance_norm",        # min(1, min_gap_mm / 20mm)
    "wrist_comfort",         # 1 - max(|j6|/44, |j7|/82)
    "closeup_x_flat",        # 1 if refined via close-up on thin/flat object
    "is_protrusion_strat",   # 1 if protrusion_side_antipodal / soft_peak_ridge / rim/ridge pinch
    "is_antipodal_strat",    # 1 if flat_antipodal / rigid_antipodal
    "bilateral_symmetry",    # 1 - |slice_midpoint_offset| / 12mm (simultaneous two-finger touch!)
    "pad_outer_clearance",   # 0..1 free space at open fingertip footprints +/- 0.5*pre_open
)

# Physics-informed Bayesian MAP prior theta_0 (predicts expected reward in [-1, +1] before any episodes)
PRIOR_THETA = np.array(
    [
        0.15,   # bias
        0.18,   # jaw_margin: more margin inside jaw capacity -> higher success
        0.26,   # narrow_align: exact narrow-axis alignment (strictly preferred over rot+-15!)
        0.05,   # protrusion_relief
        0.14,   # peak_proximity: grasping the true 3D protruding feature
        0.18,   # local_pad_density: solid material between pads (not hollow air)
        0.24,   # tip_levelness: level fingertips on thin/flat items
        0.08,   # approach_verticality
        0.22,   # side_x_protrusion: angled side-pinch on standing bumps/flaps!
        0.14,   # clearance_norm: safer collision clearance
        0.10,   # wrist_comfort: away from tight wrist joint limits
        0.08,   # closeup_x_flat: close-up localization accuracy
        0.06,   # is_protrusion_strat
        0.10,   # is_antipodal_strat
        0.20,   # bilateral_symmetry: simultaneous left/right fingertip contact (zero lateral push!)
        0.22,   # pad_outer_clearance: open fingertips clear of internal flanges/ribs!
    ],
    dtype=np.float64,
)

# Physics-monotonic lower bounds: online updates tune relative weights from real hardware data,
# but collinear historical failures can NEVER invert fundamental grasp mechanics (e.g. preferring
# misaligned rot+-15 or unlevel fingertips over exact narrow-axis level antipodal grasps!).
MONOTONIC_MIN_THETA = np.array(
    [
        -0.35,  # bias
        0.08,   # jaw_margin >= +0.08
        0.14,   # narrow_align >= +0.14
        -0.10,  # protrusion_relief
        0.02,   # peak_proximity >= +0.02
        0.10,   # local_pad_density >= +0.10
        0.14,   # tip_levelness >= +0.14
        -0.05,  # approach_verticality
        0.04,   # side_x_protrusion >= +0.04
        0.08,   # clearance_norm >= +0.08
        0.05,   # wrist_comfort >= +0.05
        0.00,   # closeup_x_flat >= 0.00
        -0.15,  # is_protrusion_strat
        -0.10,  # is_antipodal_strat
        0.12,   # bilateral_symmetry >= +0.12
        0.14,   # pad_outer_clearance >= +0.14
    ],
    dtype=np.float64,
)
MONOTONIC_MAX_THETA = np.full(len(FEATURE_NAMES), 0.85, dtype=np.float64)
PRIOR_LAMBDA = 4.0  # prior precision (equivalent to ~4 pseudo-observations per feature)
DEFAULT_DISCOUNT = 0.96  # exponential forgetting (~25-pick effective horizon; prevents stale bug poisoning!)


def extract_grasp_features(
    obj: ObjectCluster,
    cand: GraspCandidate,
    approach: np.ndarray,
    closing: np.ndarray | None,
    qg_rad: np.ndarray,
    min_gap_mm: float,
    table_z: float,
    used_closeup: bool = False,
    embodiment: EmbodimentAdapter | None = None,
) -> np.ndarray:
    """Compute a 14-D color-agnostic, embodiment-agnostic geometric & kinematic feature vector phi(s, a)."""
    tz = obj.local_tz if obj.local_tz != 0.0 else table_z
    max_w_mm = embodiment.gripper.max_rigid_grasp_width_mm if embodiment is not None else MAX_RIGID_GRASP_WIDTH_MM
    peak_xy, peak_z, _, _, _, _ = _find_protruding_peak_and_ridge(obj, tz)
    relief_mm = max(0.0, (peak_z - obj.median_z) * 1000.0)
    protr_relief = min(1.0, relief_mm / 40.0)

    # Effective width along achieved closing axis & narrow-axis alignment
    if closing is not None:
        cl_xy = closing[:2]
        cn = float(np.linalg.norm(cl_xy))
        cl_xy_u = cl_xy / cn if cn > 1e-6 else obj.thin_xy
        narrow_align = abs(float(np.dot(cl_xy_u, obj.thin_xy)))
        w_eff = _local_slice_width_mm(obj, cand.pg[:2], np.array([cl_xy_u[0], cl_xy_u[1], 0.0]))
        tip_dz = abs(float(closing[2])) * min(w_eff, obj.w_thin_mm)
        # Level fingertips matter strictly on flat objects (<= 18 mm); tall standing bumps welcome side tilts!
        tip_level = (1.0 - min(1.0, tip_dz / max(4.0, obj.height_mm))) if obj.height_mm <= 18.0 else 0.95
    else:
        narrow_align = 0.35
        w_eff = min(obj.w_wide_mm, max_w_mm)
        tip_level = 0.70

    jaw_margin = float(np.clip(1.0 - w_eff / max_w_mm, -0.3, 1.0))

    # Proximity of pinch XY to the true 3D protruding peak
    peak_dist_m = float(np.linalg.norm(cand.pg[:2] - peak_xy))
    peak_prox = float(np.exp(-peak_dist_m / 0.035))

    # Local 3D point density right inside the finger contact zone (r <= 24 mm around pg_xy):
    # strongly penalizes hollow rings/valleys where the jaws would close on empty space!
    if len(obj.pts) > 0:
        d_xy = np.linalg.norm(obj.pts[:, :2] - cand.pg[:2], axis=1)
        pad_pts = int((d_xy <= 0.024).sum())
        local_density = float(np.clip(pad_pts / max(30.0, 0.22 * len(obj.pts)), 0.0, 1.0))
    else:
        local_density = 0.5

    vert = float(np.clip(-approach[2], 0.0, 1.0))
    side_x_protr = (1.0 - vert) * protr_relief
    clear_norm = float(np.clip(min_gap_mm / 20.0, 0.0, 1.0))

    if embodiment is not None:
        wrist_comfort = embodiment.wrist_comfort(qg_rad)
    else:
        j6_abs = abs(float(np.degrees(qg_rad[-2]))) if len(qg_rad) >= 2 else 0.0
        j7_abs = abs(float(np.degrees(qg_rad[-1]))) if len(qg_rad) >= 1 else 0.0
        wrist_comfort = float(np.clip(1.0 - max(j6_abs / 44.0, j7_abs / 82.0), 0.0, 1.0))

    closeup_flat = 1.0 if (used_closeup and obj.height_mm <= 18.0) else 0.0
    sname = cand.strategy.lower()
    is_protr = 1.0 if ("protrusion_side" in sname or "soft_peak_ridge" in sname or "ridge_edge_pinch" in sname or "rim_edge_pinch" in sname) else 0.0
    is_anti = 1.0 if ("antipodal" in sname and "protrusion" not in sname) else 0.0

    # 3D bilateral centering symmetry & open-fingertip outer pad clearance (directly from point cloud!)
    if closing is not None and len(obj.pts) >= 8:
        d_tip = embodiment.gripper.tip_minus_pinch_m if embodiment is not None else 0.018
        tip_z = float(cand.pg[2]) - d_tip
        _, _, pad_outer_clr, bilat_sym = eval_antipodal_contact_3d(
            obj, cand.pg[:2], closing, pre_open_m=float(cand.pre_open_m), table_z=tz, tip_z_m=tip_z
        )
    else:
        pad_outer_clr = 0.85
        bilat_sym = 0.70

    return np.array(
        [
            1.0,
            jaw_margin,
            narrow_align,
            protr_relief,
            peak_prox,
            local_density,
            tip_level,
            vert,
            side_x_protr,
            clear_norm,
            wrist_comfort,
            closeup_flat,
            is_protr,
            is_anti,
            bilat_sym,
            pad_outer_clr,
        ],
        dtype=np.float64,
    )


def compute_pick_reward(
    ok: bool,
    grip_width_mm: float | None,
    lift_width_mm: float | None,
    lift_torque_nm: float | None,
    attempts: int = 1,
) -> float:
    """Continuous real-robot grasp reward R in [-1.0, +1.0] measuring success, zero-slip, and hold firmness."""
    if not ok:
        return -1.0
    slip_mm = abs(float(grip_width_mm) - float(lift_width_mm)) if (grip_width_mm is not None and lift_width_mm is not None) else 0.0
    slip_bonus = 0.20 * float(np.exp(-slip_mm / 4.0))
    tau_abs = abs(float(lift_torque_nm)) if lift_torque_nm is not None else 0.5
    torque_bonus = 0.15 * min(1.0, tau_abs / 1.0)
    raw = 0.65 + slip_bonus + torque_bonus
    return round(float(raw * (1.0 if attempts <= 1 else 0.88)), 4)


@dataclass
class BanditScore:
    q_mean: float
    ucb_bonus: float
    total: float
    features: np.ndarray


class RealRobotGraspBandit:
    """Persistent Physics-Monotonic Discounted Bayesian LinUCB bandit for real-robot grasp selection."""

    def __init__(
        self,
        state_path: Path | str = DEFAULT_STATE_PATH,
        ucb_beta: float = 0.10,
        prior_lambda: float = PRIOR_LAMBDA,
        discount: float = DEFAULT_DISCOUNT,
    ):
        self.state_path = Path(state_path)
        self.ucb_beta = float(ucb_beta)
        self.prior_lambda = float(prior_lambda)
        self.discount = float(np.clip(discount, 0.80, 1.0))
        self.d = len(FEATURE_NAMES)
        self.A = self.prior_lambda * np.eye(self.d, dtype=np.float64)
        self.b = self.prior_lambda * PRIOR_THETA.copy()
        self.history: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text())
            if int(data.get("schema_version", 1)) != BANDIT_SCHEMA_VERSION:
                return
            A = np.asarray(data["A"], dtype=np.float64)
            b = np.asarray(data["b"], dtype=np.float64)
            if A.shape == (self.d, self.d) and b.shape == (self.d,):
                self.A = A
                self.b = b
                self.history = list(data.get("history", []))
        except Exception:
            pass

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": BANDIT_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "theta": np.round(self.theta, 5).tolist(),
            "n_updates": len(self.history),
            "success_rate": round(self.rolling_success_rate(20), 4),
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "history": self.history[-200:],
        }
        self.state_path.write_text(json.dumps(payload, indent=2) + "\n")

    @property
    def theta(self) -> np.ndarray:
        raw = np.linalg.solve(self.A, self.b)
        return np.clip(raw, MONOTONIC_MIN_THETA, MONOTONIC_MAX_THETA)

    def score(self, phi: np.ndarray, explore: bool = True) -> BanditScore:
        A_inv_phi = np.linalg.solve(self.A, phi)
        q_mean = float(np.dot(self.theta, phi))
        sigma = float(np.sqrt(max(0.0, float(np.dot(phi, A_inv_phi)))))
        bonus = (self.ucb_beta * sigma) if explore else 0.0
        return BanditScore(q_mean=q_mean, ucb_bonus=bonus, total=q_mean + bonus, features=phi)

    def update(self, phi: np.ndarray, reward: float, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Discounted online Bayesian posterior update after a real-robot pick attempt."""
        phi = np.asarray(phi, dtype=np.float64)
        prior_A = self.prior_lambda * np.eye(self.d, dtype=np.float64)
        prior_b = self.prior_lambda * PRIOR_THETA
        self.A = prior_A + self.discount * (self.A - prior_A) + np.outer(phi, phi)
        self.b = prior_b + self.discount * (self.b - prior_b) + float(reward) * phi
        entry = {
            "ts": round(time.time(), 2),
            "reward": round(float(reward), 4),
            "ok": bool(reward > 0.0),
            "meta": meta or {},
            "phi": np.round(phi, 4).tolist(),
        }
        self.history.append(entry)
        self.save()
        return {
            "n_updates": len(self.history),
            "reward": entry["reward"],
            "rolling_sr": self.rolling_success_rate(20),
        }

    def rolling_success_rate(self, window: int = 20) -> float:
        if not self.history:
            return 1.0
        recent = self.history[-window:]
        return sum(1 for h in recent if h.get("ok")) / len(recent)
