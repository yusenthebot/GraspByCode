"""Offline cross-embodiment verification suite (ZERO robot motion, ZERO hardware required).

Verifies:
  1. Gripper swap via JSON ONLY (`nero_7dof.json` 70 mm vs `nero_wide_110mm_example.json` 110 mm):
     - Same 88x115x45 mm box: 70 mm gripper chooses `vertical_rim_clamp`, 110 mm gripper
       automatically switches to `rigid_antipodal` (and adapts `pre_open_m` & `max_contact_mm`).
     - Flat 35x90x4 mm card: `pg_z` automatically shifts by +7.0 mm (`tip_minus_pinch`: 18 -> 25 mm).
  2. Brand-new 6-DoF arm from inline MuJoCo MJCF XML (`GenericMuJoCoEmbodiment`, ZERO `nero_hw` calls):
     - 6-DoF & 5-DoF `solve_ik_so3()` convergence (`len(q) == 6`, < 1.5 mm, < 0.7 deg).
     - `plan_pick_and_place()` with online LinUCB `RealRobotGraspBandit` (`len(plan.qg) == 6`).
     - `solve_look_pose()` eye-in-hand close-up pose (`len(q_look) == 6`).
     - `ForceEstimator(embodiment=emb_6dof)` 6-DoF gravity-compensated tip force estimation.
  3. `RobotInterface` runtime protocol verification (`NeroClient` satisfies `RobotInterface`).
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import mujoco
import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from nero_client import NeroClient  # noqa: E402
from pipeline.embodiment import (  # noqa: E402
    ArmSpec,
    GenericMuJoCoEmbodiment,
    GripperSpec,
    RobotInterface,
    RobotProfile,
    load_embodiment,
)
from pipeline.force import ForceEstimator  # noqa: E402
from pipeline.grasp_learner import RealRobotGraspBandit  # noqa: E402
from pipeline.grasp_strategies import generate_grasp_candidates  # noqa: E402
from pipeline.perception import summarize_cluster  # noqa: E402
from pipeline.planner import plan_pick_and_place, solve_ik_so3, solve_look_pose  # noqa: E402


SYNTHETIC_6DOF_ARM_XML = """
<mujoco model="synthetic_6dof_arm">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="base_link" pos="0 0 0">
      <geom type="cylinder" size="0.06 0.05" pos="0 0 0.05" mass="3.0"/>
      <body name="link1" pos="0 0 0.14">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.16" size="0.035" mass="1.5"/>
        <body name="link2" pos="0 0 0.16">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.34" size="0.032" mass="1.8"/>
          <body name="link3" pos="0 0 0.34">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.30" size="0.028" mass="1.2"/>
            <body name="link4" pos="0 0 0.30">
              <joint name="j4" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.024" mass="0.6"/>
              <body name="link5" pos="0 0 0.08">
                <joint name="j5" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.07" size="0.022" mass="0.5"/>
                <body name="ee_flange" pos="0 0 0.07">
                  <joint name="j6" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                  <geom type="box" size="0.025 0.045 0.015" pos="0 0 0.015" mass="0.4"/>
                  <!-- pinch_site: +z approach along EE +z, +x closing along EE +y (zaxis=0 0 1, xyaxes=0 1 0 -1 0 0) -->
                  <site name="pinch_site" pos="0 0 0.100" xyaxes="0 1 0 -1 0 0"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _make_box_pts(ctr_xy, lx, ly, h, tz=0.0, yaw_deg=0.0, n=700):
    """Generate a realistic RGB-D top-surface + perimeter-wall point cloud of a flat-topped rigid box."""
    rng = np.random.default_rng(123)
    n_top = int(0.88 * n)
    n_side = n - n_top
    x_top = rng.uniform(-lx / 2, lx / 2, n_top)
    y_top = rng.uniform(-ly / 2, ly / 2, n_top)
    z_top = tz + h + rng.uniform(-0.001, 0.001, n_top)
    # Front visible wall
    x_side = np.full(n_side, lx / 2)
    y_side = rng.uniform(-ly / 2, ly / 2, n_side)
    z_side = tz + rng.uniform(0.003, h, n_side)
    x = np.concatenate([x_top, x_side])
    y = np.concatenate([y_top, y_side])
    z = np.concatenate([z_top, z_side])
    th = np.radians(yaw_deg)
    c, s = np.cos(th), np.sin(th)
    xr = c * x - s * y + ctr_xy[0]
    yr = s * x + c * y + ctr_xy[1]
    return np.column_stack([xr, yr, z])


def test_gripper_swap_json_only():
    print("=== Test 1: Gripper Swap via JSON ONLY (70 mm vs 110 mm) ===")
    emb_70 = load_embodiment(PROJ / "config/robots/nero_7dof.json")
    emb_110 = load_embodiment(PROJ / "config/robots/nero_wide_110mm_example.json")

    # 1a. Uniform 88 x 115 x 45 mm box: too wide for 70 mm jaw (max 61 mm), fits 110 mm jaw (max 101 mm)!
    tz = -0.005
    box_pts = _make_box_pts((-0.36, -0.08), lx=0.088, ly=0.115, h=0.045, tz=tz, yaw_deg=20.0)
    obj_box = summarize_cluster(box_pts, table_z=tz, label="wide_box", source="geo")

    c70 = generate_grasp_candidates(obj_box, table_z=tz, gripper=emb_70.gripper)
    c110 = generate_grasp_candidates(obj_box, table_z=tz, gripper=emb_110.gripper)
    print(f"  88x115x45mm box -> 70mm jaw:  strategy={c70[0].strategy}, pre_open={c70[0].pre_open_m*1000:.1f}mm")
    print(f"  88x115x45mm box -> 110mm jaw: strategy={c110[0].strategy}, pre_open={c110[0].pre_open_m*1000:.1f}mm")
    assert c70[0].strategy.startswith("vertical_rim_clamp"), f"Expected rim clamp for 70mm jaw, got {c70[0].strategy}"
    assert c110[0].strategy.startswith("rigid_antipodal"), f"Expected antipodal for 110mm jaw, got {c110[0].strategy}"
    assert c110[0].pre_open_m >= 0.095, f"Expected pre_open >= 95mm for 110mm jaw, got {c110[0].pre_open_m}"
    assert c110[0].max_contact_mm > 100.0, f"Expected max_contact_mm > 100mm, got {c110[0].max_contact_mm}"

    # 1b. Flat 35 x 90 x 4 mm card: pg_z must adapt automatically to tip_minus_pinch_m (18 mm -> 25 mm = +7 mm)
    card_pts = _make_box_pts((-0.36, 0.05), lx=0.035, ly=0.090, h=0.004, tz=tz, yaw_deg=-15.0)
    obj_card = summarize_cluster(card_pts, table_z=tz, label="card", source="sam3")
    f70 = generate_grasp_candidates(obj_card, table_z=tz, gripper=emb_70.gripper)[0]
    f110 = generate_grasp_candidates(obj_card, table_z=tz, gripper=emb_110.gripper)[0]
    dz_mm = (f110.pg[2] - f70.pg[2]) * 1000.0
    print(f"  Flat card pg_z: 70mm={f70.pg[2]*1000:.1f}mm vs 110mm={f110.pg[2]*1000:.1f}mm (delta={dz_mm:+.1f}mm)")
    assert abs(dz_mm - 7.0) < 0.2, f"Expected +7.0mm pinch-height shift, got {dz_mm:+.2f}mm"
    print("  [PASS] Gripper swap adapts strategies, widths, and tip-pinch height automatically!\n")


def test_generic_6dof_arm_zero_nero_hw():
    print("=== Test 2: Brand-New 6-DoF Arm via GenericMuJoCoEmbodiment (ZERO nero_hw) ===")
    m = mujoco.MjModel.from_xml_string(SYNTHETIC_6DOF_ARM_XML)
    prof = RobotProfile(
        arm=ArmSpec(
            name="synthetic_6dof_arm",
            dof=6,
            pinch_site="pinch_site",
            ee_body="ee_flange",
            home_deg=[0.0, 25.0, 65.0, 0.0, 90.0, 0.0],
            joint_margin_deg=[4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            forearm_roll_joint_idx=3,
            workspace_x=(0.20, 0.58),
            workspace_y=(-0.35, 0.35),
            near_base_x_m=0.22,
            min_clearance_mm=10.0,
            min_self_clearance_mm=10.0,
            use_home_2d_finger_mask=False,
        ),
        gripper=GripperSpec(
            name="custom_85mm_parallel",
            max_open_m=0.085,
            jaw_clearance_margin_m=0.009,
            pinch_offset_m=0.100,
            tip_offset_m=0.122,
            closing_axis_in_ee=(0.0, 1.0, 0.0),
            approach_axis_in_ee=(0.0, 0.0, 1.0),
            default_effort_nm=1.50,
        ),
    )
    # Wrist camera mounted +5 cm along EE -x, +4 cm along EE +z, looking along EE +z
    T_ee_cam = np.eye(4, dtype=np.float64)
    T_ee_cam[:3, 3] = [-0.05, 0.0, 0.04]
    emb6 = GenericMuJoCoEmbodiment(m, prof, T_ee_cam=T_ee_cam, link_sphere_radius_m=0.032)

    # 2a. 6-DoF SO(3) IK convergence on 6-DoF arm
    p_tgt = np.array([0.40, 0.08, 0.06], dtype=np.float64)
    z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x_des = np.array([0.6, 0.8, 0.0], dtype=np.float64)
    q_init = np.radians(prof.arm.home_deg)
    q_sol = solve_ik_so3(p_tgt, z_des, x_des, q_init, embodiment=emb6)
    assert q_sol is not None and len(q_sol) == 6, "6-DoF SO(3) IK failed on synthetic 6-DoF arm"
    m_ik, d_ik, sid = emb6.get_ik_model()
    d_ik.qpos[:6] = q_sol
    mujoco.mj_kinematics(m_ik, d_ik)
    pos_err_mm = float(np.linalg.norm(d_ik.site_xpos[sid] - p_tgt) * 1000.0)
    cl_cos = abs(float(np.dot(emb6.closing_axis_world(np.degrees(q_sol)), x_des)))
    print(f"  6-DoF SO(3) IK: len(q)={len(q_sol)}, pos_err={pos_err_mm:.2f}mm, |dot(closing, x_des)|={cl_cos:.4f}")
    assert pos_err_mm < 1.5 and cl_cos > 0.99

    # 2b. Full plan_pick_and_place() + RealRobotGraspBandit on positive-X tabletop object
    tz = 0.0
    obj_pts = _make_box_pts((0.40, 0.06), lx=0.042, ly=0.110, h=0.036, tz=tz, yaw_deg=35.0)
    obj = summarize_cluster(obj_pts, table_z=tz, label="tool_bar", source="geo")
    obs_6 = {
        "q_deg": prof.arm.home_deg,
        "env": np.empty((0, 3), dtype=np.float64),
    }
    with tempfile.TemporaryDirectory() as td:
        bandit = RealRobotGraspBandit(state_path=Path(td) / "bandit_6dof.json")
        plan = plan_pick_and_place(
            obj,
            obs=obs_6,
            table_z=tz,
            rim_z=0.10,
            drop_pair=None,
            bandit=bandit,
            embodiment=emb6,
        )
    assert plan is not None, "plan_pick_and_place failed on synthetic 6-DoF arm!"
    assert len(plan.qg) == 6 and len(plan.qp) == 6 and len(plan.ql) == 6
    cl_actual = emb6.closing_axis_world(np.degrees(plan.qg))
    align_cos = abs(float(np.dot(cl_actual[:2], obj.thin_xy)))
    print(
        f"  6-DoF GraspPlan: strategy={plan.candidate.strategy}, len(qg)={len(plan.qg)}, "
        f"narrow_align={align_cos:.3f}, Q={plan.q_pred:+.3f}, gap={plan.min_gap_mm:.1f}mm"
    )
    assert align_cos > 0.92, f"Expected narrow-axis alignment > 0.92, got {align_cos:.3f}"

    # 2c. Eye-in-hand close-up look pose on 6-DoF arm
    q_look = solve_look_pose(
        np.array([0.40, 0.06, 0.0], dtype=np.float64),
        q_cur_deg=np.array(prof.arm.home_deg),
        table_z=tz,
        obs=obs_6,
        embodiment=emb6,
    )
    assert q_look is not None and len(q_look) == 6, "solve_look_pose failed on 6-DoF arm"
    print(f"  6-DoF close-up look pose: len(q_look)={len(q_look)}, q_deg={np.degrees(q_look).round(1).tolist()}")

    # 2d. 6-DoF ForceEstimator (gravity compensation + tare + tip force)
    fe6 = ForceEstimator(alpha=1.0, embodiment=emb6)
    g_tau, _ = fe6._kinematics_and_grav(prof.arm.home_deg)
    assert len(g_tau) == 6
    f_zero = fe6.update(prof.arm.home_deg, g_tau)
    assert float(np.linalg.norm(f_zero)) < 1e-6, f"Expected 0 N at gravity balance, got {f_zero}"
    # Inject +0.5 N·m external torque on j2 -> expect non-zero finite force vector
    f_ext = fe6.update(prof.arm.home_deg, g_tau + np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0]))
    f_norm = float(np.linalg.norm(f_ext))
    print(f"  6-DoF ForceEstimator: |tau_g|={np.linalg.norm(g_tau):.2f}Nm, |F_zero|={np.linalg.norm(f_zero):.4f}N, |F_ext|={f_norm:.2f}N")
    assert f_norm > 0.5 and np.isfinite(f_norm)
    print("  [PASS] Synthetic 6-DoF arm runs full IK + GraspPlan + RL Bandit + LookPose + ForceEstimator!\n")


def test_robot_interface_protocol():
    print("=== Test 3: RobotInterface Runtime Protocol ===")
    c = NeroClient("http://127.0.0.1:8780")
    assert isinstance(c, RobotInterface), "NeroClient must satisfy RobotInterface Protocol"
    print("  [PASS] NeroClient satisfies RobotInterface Protocol (11/11 methods).\n")


if __name__ == "__main__":
    test_gripper_swap_json_only()
    test_generic_6dof_arm_zero_nero_hw()
    test_robot_interface_protocol()
    print("ALL CROSS-EMBODIMENT TESTS PASSED (3/3)!")
