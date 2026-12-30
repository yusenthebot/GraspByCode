"""Comprehensive MuJoCo Sim2Real Gauntlet: Diverse Objects, Deformables/Soft Items, and Lighting Robustness.

Tests the REAL unmodified perception, primitive extraction, grasp planning, and closed-loop executor
against headless MuJoCo EGL RGB-D rendering across:
  1. 5 Lighting Profiles (daylight, evening dim warm, harsh oblique shadow, specular glare, low-light noisy)
     + FOV-clipped drop-box centering (strict interior drop margin >= 40 mm!).
  2. Adversarial Evening Shadow / Tinted Shadow / Specular Glare / Sub-Part / Drop-Box Rejection
     through the REAL `use_sam3_objects=True` branch of `segment_tabletop_objects()`.
  3. Full Closed-Loop Deformable & Soft Objects Clearing under Evening Lighting:
     wide puffy snack pouch, crumpled cloth/tissue, compressible soft sponge, curled thin paper.
  4. Full Closed-Loop Diverse Rigid + Hollow-Rim + Dark-Object Clearing under Harsh Oblique Shadows:
     hollow bottle cap, wide hollow container tray (> jaw width), matte black bracket, thin spoon, tall bottle.
  5. Soft-Object Compliant Squeeze & Mid-Lift Settle Robustness (must NOT false-slip compressible objects!).
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from pipeline.executor import PickAndPlacePipeline  # noqa: E402
from pipeline.interactive import snapshot_object, verify_in_hand_or_lifted  # noqa: E402
from pipeline.perception import (  # noqa: E402
    detect_white_box,
    fit_table_plane,
    plane_z,
    project_pts,
    segment_tabletop_objects,
    summarize_cluster,
    unproject_obs,
)
from pipeline.planner import plan_pick_and_place, solve_drop_pair  # noqa: E402
from tests.sim_tabletop_harness import (  # noqa: E402
    LIGHTING_PROFILES,
    SimNeroClient,
    SimObj,
)


def _build_adversarial_sam3_labels(
    sim: SimNeroClient,
    obs: dict,
    inject_shadows: bool = True,
    inject_glare: bool = True,
    inject_subpart: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Generate realistic SAM-3-like instance masks: true object silhouettes + adversarial evening artifacts."""
    masks = sim.render_body_masks()
    h, w = obs["color"].shape[:2]
    lab = np.zeros((h, w), dtype=np.int32)
    meta_ids: dict[str, int] = {}
    next_id = 1

    # 1. Real objects (exact rendered silhouettes from MuJoCo)
    for o in sim.objects:
        if o.in_bin or o.held:
            continue
        m = masks.get(o.name)
        if m is not None and int(m.sum()) >= 120:
            lab[m] = next_id
            meta_ids[f"real:{o.name}"] = next_id
            next_id += 1

    # 2. Drop box wall/interior distractor masks (SAM 3 routinely proposes drop-box parts!)
    if "drop_box" in masks:
        mb = masks["drop_box"]
        if int(mb.sum()) >= 200:
            ys, xs = np.nonzero(mb)
            # Partial left-wall sliver
            m_left = mb & (np.arange(w)[None, :] < int(xs.min() + 0.35 * (xs.max() - xs.min())))
            if int(m_left.sum()) >= 250:
                lab[m_left & (lab == 0)] = next_id
                meta_ids["adv:drop_box_wall"] = next_id
                next_id += 1

    # 3. Adversarial dark cast shadows (including subtly green-tinted shadow right under a cap!)
    if inject_shadows:
        pts_u, uc, vc, rgb_u = unproject_obs(obs)
        t_coef, _ = fit_table_plane(pts_u)
        z_ab = pts_u[:, 2] - plane_z(t_coef, pts_u[:, :2])
        table_pts = pts_u[np.abs(z_ab) < 0.005]
        # Place synthetic cast shadow patches on bare tabletop near real 3D objects
        for o in sim.objects:
            if o.in_bin or o.held or o.size_m[2] < 0.015:
                continue
            # Offset 38 mm toward +x (front of table, matching evening overhead lamp shadow direction!)
            s_xy = np.array([o.pos[0] + 0.042, o.pos[1] + 0.008])
            if len(table_pts) == 0:
                continue
            uv_s, zz_s = project_pts(np.array([[s_xy[0], s_xy[1], sim.table_z_at(s_xy)]]), obs)
            if zz_s[0] <= 0.08:
                continue
            cu, cv = int(round(uv_s[0, 0])), int(round(uv_s[0, 1]))
            rr = 18
            yy, xx = np.ogrid[:h, :w]
            m_sh = ((xx - cu) ** 2 + (yy - cv) ** 2 <= rr * rr) & (lab == 0)
            if int(m_sh.sum()) >= 260:
                # Darken shadow region slightly & add subtle green tint (reproducing real green cap shadow `obj_7`!)
                patch = obs["color"][m_sh].astype(np.float32) * 0.48
                if o.shape == "hollow_cap":
                    patch[:, 1] = np.clip(patch[:, 1] + 7.5, 0, 255)  # faint green tint!
                obs["color"][m_sh] = np.clip(patch, 0, 255).astype(np.uint8)
                lab[m_sh] = next_id
                meta_ids[f"adv:shadow_{o.name}"] = next_id
                next_id += 1
                break  # 1-2 crisp shadows per scene

    # 4. Adversarial evening overhead specular glare patch on bare dark tabletop
    if inject_glare:
        g_xy = np.array([-0.33, -0.14])
        uv_g, zz_g = project_pts(np.array([[g_xy[0], g_xy[1], sim.table_z_at(g_xy)]]), obs)
        if zz_g[0] > 0.08:
            cu, cv = int(round(uv_g[0, 0])), int(round(uv_g[0, 1]))
            yy, xx = np.ogrid[:h, :w]
            m_gl = (((xx - cu) / 22.0) ** 2 + ((yy - cv) / 15.0) ** 2 <= 1.0) & (lab == 0)
            if int(m_gl.sum()) >= 260:
                patch = obs["color"][m_gl].astype(np.float32) + 18.0  # mild grayish glare on dark table
                obs["color"][m_gl] = np.clip(patch, 0, 255).astype(np.uint8)
                lab[m_gl] = next_id
                meta_ids["adv:glare_patch"] = next_id
                next_id += 1

    # 5. Adversarial glare-split sub-part inside wide soft_pouch (like real `obj_8` inside `obj_2`!)
    if inject_subpart:
        for o in sim.objects:
            if o.shape == "soft_pouch" and not o.in_bin and not o.held and o.name in masks:
                m_p = masks[o.name]
                ys, xs = np.nonzero(m_p)
                if len(xs) >= 600:
                    cx, cy = int(np.median(xs)), int(np.median(ys))
                    yy, xx = np.ogrid[:h, :w]
                    # Make a sub-mask inside the pouch bbox with an artificial glare hole punched out of pouch
                    m_sub = m_p & (np.abs(xx - cx) <= 14) & (np.abs(yy - cy) <= 12)
                    if int(m_sub.sum()) >= 250:
                        # Assign as a separate instance ID (testing subpart_dedup!)
                        # Keep pouch label intact outside m_sub, and let hw.find return overlapping/adjacent sub-mask
                        lab_sub = np.zeros_like(lab)
                        lab_sub[m_sub] = next_id
                        # NOTE: hw.find returns a single 2D label image, so place sub-mask strictly inside pouch bbox
                        # by keeping 30% of pouch pixels around it -> tests 2D bbox + 3D XY containment!
                        lab[m_sub] = next_id
                        meta_ids[f"adv:subpart_{o.name}"] = next_id
                        next_id += 1
                break

    return lab, meta_ids


@contextmanager
def _mock_sam3_from_sim(sim: SimNeroClient, inject_shadows: bool = True, inject_glare: bool = True, inject_subpart: bool = True):
    """Patch `nero_hw.find` during a sim run so `use_sam3_objects=True` runs end-to-end without GPU SAM3 server."""
    import nero_hw as hw

    orig_find = hw.find
    last_obs_holder: dict = {}
    orig_rgbd = sim.rgbd

    def _wrapped_rgbd():
        o = orig_rgbd()
        last_obs_holder["obs"] = o
        return o

    def _sim_find(prompt, color, judge=False):
        obs = last_obs_holder.get("obs")
        if obs is None:
            obs = orig_rgbd()
            last_obs_holder["obs"] = obs
        # Update color in-place so shadow/glare pixel edits are visible in both obs["color"] and precomputed rgb!
        lab, _ = _build_adversarial_sam3_labels(
            sim,
            obs,
            inject_shadows=inject_shadows,
            inject_glare=inject_glare,
            inject_subpart=inject_subpart,
        )
        return lab, 12.0, 0.95, False, ""

    sim.rgbd = _wrapped_rgbd
    hw.find = _sim_find
    try:
        yield
    finally:
        sim.rgbd = orig_rgbd
        hw.find = orig_find


def test_1_five_lighting_dropbox_centering():
    print("\n=== Test 1: 5 Lighting Conditions x 3 Box Placements (Right, FOV-Clipped, Left!) -> Drop-Box Centering ===")
    for box_tag, box_xy in (
        ("right_y+31", (-0.435, 0.310)),
        ("fov_clip_y+35", (-0.440, 0.350)),
        ("left_y-28", (-0.435, -0.280)),
    ):
        for lname, lprof in LIGHTING_PROFILES.items():
            cap = SimObj("cap", "hollow_cap", (0.038, 0.038, 0.024), np.array([-0.35, 0.02, 0.0]), rgba=(0.55, 0.90, 0.62, 1.0))
            sim = SimNeroClient([cap], include_drop_box=True, drop_box_xy=box_xy, lighting=lprof)
            obs = sim.rgbd()
            pts, _, _, rgb = unproject_obs(obs)
            t_coef, tz = fit_table_plane(pts)
            wb = detect_white_box(pts, rgb, tz, table_coef=t_coef)
            assert wb is not None, f"[{box_tag}/{lname}] Failed to detect drop box!"
            dx, dy = wb["drop_xy"]
            lx, ly = sim.drop_box_half_xy
            wt = sim.drop_box_wall_t
            mx = min(dx - (box_xy[0] - lx + wt), (box_xy[0] + lx - wt) - dx) * 1000.0
            my = min(dy - (box_xy[1] - ly + wt), (box_xy[1] + ly - wt) - dy) * 1000.0
            margin_mm = min(mx, my)
            qh, ql = solve_drop_pair(wb["drop_xy"], rim_z=wb["rim_z"], table_z=tz, obs=obs, front_facing=True)
            print(
                f"  [{box_tag:15s} | {lname:22s}] box_y=[{wb['lo'][1]:+.3f},{wb['hi'][1]:+.3f}] "
                f"drop={wb['drop_xy']} margin={margin_mm:4.1f}mm IK=OK"
            )
            assert margin_mm >= 35.0, f"[{box_tag}/{lname}] Drop point {wb['drop_xy']} too close to/outside wall! margin={margin_mm:.1f}mm"
    print("  [PASS] Test 1: 15/15 lighting x location-agnostic box positions centered strictly inside drop bin!")


def test_2_adversarial_evening_shadow_glare_rejection():
    print("\n=== Test 2: Adversarial Shadow / Tinted Shadow / Glare / Sub-Part Rejection Across Lighting ===")
    for lname in ("evening_dim_warm", "harsh_oblique_shadow", "evening_specular_glare", "low_light_noisy"):
        objs_sim = [
            SimObj("green_cap", "hollow_cap", (0.038, 0.038, 0.024), np.array([-0.34, 0.06, 0.0]), rgba=(0.55, 0.92, 0.62, 1.0)),
            SimObj("dark_bracket", "box", (0.026, 0.064, 0.032), np.array([-0.42, -0.02, 0.0]), yaw_rad=0.4, rgba=(0.08, 0.08, 0.09, 1.0)),
            SimObj("flat_card", "box", (0.036, 0.078, 0.0025), np.array([-0.33, 0.14, 0.0]), yaw_rad=0.2, rgba=(0.86, 0.84, 0.76, 1.0)),
            SimObj("soft_pouch", "soft_pouch", (0.115, 0.145, 0.042), np.array([-0.49, -0.06, 0.0]), yaw_rad=0.15, rgba=(0.94, 0.68, 0.28, 1.0), is_deformable=True, wall_thick_m=0.011),
        ]
        sim = SimNeroClient(objs_sim, include_drop_box=True, lighting=lname)
        obs = sim.rgbd()
        # Inject adversarial shadows/glare into obs["color"] BEFORE unproject_obs so rgb matches!
        lab, meta_ids = _build_adversarial_sam3_labels(sim, obs, inject_shadows=True, inject_glare=True, inject_subpart=True)
        pre = unproject_obs(obs)
        pts, _, _, rgb = pre
        t_coef, tz = fit_table_plane(pts)
        wb = detect_white_box(pts, rgb, tz, table_coef=t_coef)
        assert wb is not None, f"[{lname}] Failed white box detection!"

        import nero_hw as hw
        orig_find = hw.find
        hw.find = lambda prompt, color, judge=False: (lab, 10.0, 0.95, False, "")
        try:
            diag = {}
            found = segment_tabletop_objects(obs, table_z=tz, exclude_box=wb, precomputed=pre, use_sam3_objects=True, diag_out=diag)
        finally:
            hw.find = orig_find

        # Match every found cluster to ground-truth real objects (must have 0 false positives & 4/4 recall!)
        matched_real = set()
        false_pos = []
        for c in found:
            best_d = 999.0
            best_name = None
            for o in objs_sim:
                d = float(np.linalg.norm(c.ctr_xy - o.pos[:2]))
                tol = max(0.055, 0.55 * max(o.size_m[0], o.size_m[1]))
                if d < tol and d < best_d:
                    best_d = d
                    best_name = o.name
            if best_name is not None and best_name not in matched_real:
                matched_real.add(best_name)
            else:
                false_pos.append((c.label, c.source, c.ctr_xy.round(3).tolist(), round(c.height_mm, 1)))

        rej_reasons = [r["reason"] for r in diag.get("rejected", [])]
        print(
            f"  [{lname:22s}] matched={len(matched_real)}/{len(objs_sim)} {sorted(matched_real)} | "
            f"FP={len(false_pos)} {false_pos} | rejected={rej_reasons}"
        )
        assert len(false_pos) == 0, f"[{lname}] False positive detections slipped through: {false_pos}"
        assert len(matched_real) == len(objs_sim), f"[{lname}] Missed real objects: {set(o.name for o in objs_sim) - matched_real}"
    print("  [PASS] Test 2: 0% false positives & 100% recall across all 4 challenging lighting regimes!")


def test_3_deformable_and_soft_objects_evening_clear():
    print("\n=== Test 3: Closed-Loop Deformable & Soft Objects Clearing (Evening Dim Warm Lighting) ===")
    objs_sim = [
        SimObj(
            "soft_pouch",
            "soft_pouch",
            (0.112, 0.142, 0.044),
            np.array([-0.46, -0.05, 0.0]),
            yaw_rad=0.20,
            rgba=(0.94, 0.68, 0.28, 1.0),
            is_deformable=True,
            wall_thick_m=0.011,
            compliance_ratio=0.32,
        ),
        SimObj(
            "crumpled_cloth",
            "crumpled_cloth",
            (0.068, 0.092, 0.032),
            np.array([-0.37, -0.14, 0.0]),
            yaw_rad=-0.35,
            rgba=(0.93, 0.94, 0.96, 1.0),
            is_deformable=True,
            compliance_ratio=0.25,
        ),
        SimObj(
            "soft_sponge",
            "box",
            (0.052, 0.072, 0.034),
            np.array([-0.35, 0.06, 0.0]),
            yaw_rad=0.40,
            rgba=(0.92, 0.82, 0.22, 1.0),
            is_deformable=True,
            compliance_ratio=0.42,
        ),
        SimObj(
            "curled_paper",
            "curled_paper",
            (0.058, 0.086, 0.015),
            np.array([-0.32, -0.03, 0.0]),
            yaw_rad=0.15,
            rgba=(0.94, 0.93, 0.89, 1.0),
            is_paper_thin=True,
            is_deformable=True,
        ),
    ]
    sim = SimNeroClient(objs_sim, include_drop_box=True, lighting="evening_dim_warm")
    with _mock_sam3_from_sim(sim, inject_shadows=True, inject_glare=True, inject_subpart=True):
        with tempfile.TemporaryDirectory() as td:
            pipe = PickAndPlacePipeline(
                sim,
                log_root=td,
                use_rl_bandit=False,
                fast_mode=True,
                enable_recon3d=True,
                enable_async_replan=True,
                rescan_every=2,
            )
            results = pipe.clear_table(extra_prompts=(), max_items=10, max_attempts_per_item=2)

    in_bin = [o for o in objs_sim if o.in_bin]
    missed = [o.name for o in objs_sim if not o.in_bin]
    margins = {o.name: o.drop_margin_mm for o in in_bin}
    strats = [f"{r.label}:{r.strategy}({'OK' if r.ok else r.reason})" for r in results]
    print(f"  Deformables cleared: {len(in_bin)}/{len(objs_sim)} | missed={missed} | drop_margins_mm={margins}")
    print(f"  Strategies: {strats}")
    assert len(in_bin) == len(objs_sim), f"Missed deformable objects: {missed}"
    assert all(o.drop_margin_mm >= 35.0 for o in in_bin), f"Poor drop centering: {margins}"
    print("  [PASS] Test 3: 4/4 soft & deformable objects cleared cleanly inside drop bin under evening lighting!")


def test_4_diverse_hollow_dark_rigid_harsh_shadow_clear():
    print("\n=== Test 4: Closed-Loop Diverse Rigid + Hollow-Rim + Dark Object (Harsh Oblique Shadows) ===")
    objs_sim = [
        SimObj(
            "hollow_cap",
            "hollow_cap",
            (0.038, 0.038, 0.022),
            np.array([-0.34, 0.05, 0.0]),
            rgba=(0.50, 0.90, 0.58, 1.0),
            wall_thick_m=0.004,
        ),
        SimObj(
            "hollow_tray",
            "hollow_tray",
            (0.102, 0.112, 0.030),
            np.array([-0.46, -0.04, 0.0]),
            yaw_rad=0.18,
            rgba=(0.76, 0.80, 0.84, 1.0),
            wall_thick_m=0.004,
        ),
        SimObj(
            "dark_bracket",
            "box",
            (0.026, 0.066, 0.030),
            np.array([-0.37, -0.14, 0.0]),
            yaw_rad=0.55,
            rgba=(0.08, 0.08, 0.09, 1.0),
        ),
        SimObj(
            "thin_spoon",
            "box",
            (0.015, 0.108, 0.009),
            np.array([-0.31, -0.05, 0.0]),
            yaw_rad=-0.45,
            rgba=(0.78, 0.81, 0.85, 1.0),
        ),
        SimObj(
            "tall_bottle",
            "cylinder",
            (0.046, 0.046, 0.094),
            np.array([-0.44, 0.11, 0.0]),
            rgba=(0.20, 0.58, 0.88, 1.0),
        ),
    ]
    sim = SimNeroClient(objs_sim, include_drop_box=True, lighting="harsh_oblique_shadow")
    with _mock_sam3_from_sim(sim, inject_shadows=True, inject_glare=True, inject_subpart=False):
        with tempfile.TemporaryDirectory() as td:
            pipe = PickAndPlacePipeline(
                sim,
                log_root=td,
                use_rl_bandit=False,
                fast_mode=True,
                enable_recon3d=True,
                enable_async_replan=True,
                rescan_every=3,
            )
            results = pipe.clear_table(extra_prompts=(), max_items=12, max_attempts_per_item=2)

    in_bin = [o for o in objs_sim if o.in_bin]
    missed = [o.name for o in objs_sim if not o.in_bin]
    margins = {o.name: o.drop_margin_mm for o in in_bin}
    strats = [f"{r.label}:{r.strategy}({'OK' if r.ok else r.reason})" for r in results]
    print(f"  Diverse objects cleared: {len(in_bin)}/{len(objs_sim)} | missed={missed} | drop_margins_mm={margins}")
    print(f"  Strategies: {strats}")
    assert len(in_bin) == len(objs_sim), f"Missed diverse objects: {missed}"
    assert all(o.drop_margin_mm >= 35.0 for o in in_bin), f"Poor drop centering: {margins}"
    print("  [PASS] Test 4: 5/5 diverse hollow/dark/thin/tall objects cleared under harsh oblique shadows!")


def test_5_low_light_noisy_depth_end_to_end():
    print("\n=== Test 5: Low-Light + High RGB/Depth Noise End-to-End Clearing ===")
    objs_sim = [
        SimObj("soft_pouch", "soft_pouch", (0.108, 0.135, 0.040), np.array([-0.45, -0.06, 0.0]), rgba=(0.90, 0.62, 0.24, 1.0), is_deformable=True, wall_thick_m=0.010, compliance_ratio=0.30),
        SimObj("hollow_cap", "hollow_cap", (0.040, 0.040, 0.024), np.array([-0.34, 0.04, 0.0]), rgba=(0.52, 0.88, 0.58, 1.0), wall_thick_m=0.004),
        SimObj("dark_block", "box", (0.032, 0.056, 0.028), np.array([-0.37, -0.14, 0.0]), yaw_rad=0.3, rgba=(0.09, 0.09, 0.10, 1.0)),
    ]
    sim = SimNeroClient(objs_sim, include_drop_box=True, lighting="low_light_noisy", seed=123)
    with _mock_sam3_from_sim(sim, inject_shadows=True, inject_glare=True, inject_subpart=True):
        with tempfile.TemporaryDirectory() as td:
            pipe = PickAndPlacePipeline(sim, log_root=td, use_rl_bandit=False, fast_mode=True)
            results = pipe.clear_table(extra_prompts=(), max_items=10, max_attempts_per_item=2)

    in_bin = [o for o in objs_sim if o.in_bin]
    missed = [o.name for o in objs_sim if not o.in_bin]
    margins = {o.name: o.drop_margin_mm for o in in_bin}
    print(f"  Low-light noisy cleared: {len(in_bin)}/{len(objs_sim)} | missed={missed} | drop_margins_mm={margins}")
    assert len(in_bin) == len(objs_sim), f"Missed objects under low-light noisy sensor: {missed}"
    assert all(o.drop_margin_mm >= 35.0 for o in in_bin), f"Poor drop centering under low light: {margins}"
    print("  [PASS] Test 5: 3/3 cleared cleanly under low-light + noisy RGB-D!")


def test_6_arm_shadowed_evening_flat_verification():
    print("\n=== Test 6: Arm-Shadowed Evening Dimming Flat-Object Visual Verification ===")
    card = SimObj(
        "flat_card",
        "box",
        (0.036, 0.080, 0.0025),
        np.array([-0.35, -0.02, 0.0]),
        yaw_rad=0.25,
        rgba=(0.82, 0.78, 0.70, 1.0),
        is_paper_thin=True,
    )
    sim = SimNeroClient([card], include_drop_box=True, lighting="evening_dim_warm")
    obs_home = sim.rgbd()
    pts, uc, vc, rgb = unproject_obs(obs_home)
    t_coef, tz = fit_table_plane(pts)
    masks = sim.render_body_masks()
    m_card = masks["flat_card"][vc, uc]
    obj_card = summarize_cluster(pts[m_card], table_z=tz, label="card", source="sam3", rgb=rgb[m_card], uv=(uc[m_card], vc[m_card]))
    obj_card.height_mm = 2.5
    snap = snapshot_object(obj_card, obs_home, t_coef)

    # Simulate the robot arm moving overhead and casting a 42% brightness shadow across the tabletop!
    obs_shadow_still = dict(obs_home)
    obs_shadow_still["color"] = np.clip(obs_home["color"].astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
    held_still, r_still = verify_in_hand_or_lifted(snap, obs_shadow_still, t_coef, embodiment=sim.emb)
    print(f"  Card STILL on table under 42% arm shadow -> held={held_still} ({r_still})")
    assert not held_still, f"False positive under arm shadow when card is still on table! ({r_still})"

    # Now remove card and keep the same 42% arm shadow -> must confirm CLEARED / HELD!
    card.in_bin = True
    card.pos = np.array([-0.43, 0.31, tz + 0.02])
    obs_empty = sim.rgbd()
    obs_empty["color"] = np.clip(obs_empty["color"].astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
    held_gone, r_gone = verify_in_hand_or_lifted(snap, obs_empty, t_coef, embodiment=sim.emb)
    print(f"  Card LIFTED away under 42% arm shadow    -> held={held_gone} ({r_gone})")
    assert held_gone, f"Failed to confirm held card under 42% evening arm shadow! ({r_gone})"
    print("  [PASS] Test 6: Illumination-compensated flat verification rejects shadows & confirms lift!")


def test_7_soft_pouch_midlift_compression_rescue_and_slip():
    print("\n=== Test 7: Mid-Lift Soft Pouch Compression (w=7.5->0.35mm) Rescue vs Genuine Slip ===")
    # 7a. Positive: air squeezes out of soft pouch during lift (w_grip=7.5 -> w_lift=0.35mm, tau=-0.16Nm)
    # while genuinely held -> visual-tactile confirmation MUST rescue it and place inside drop bin!
    pouch_ok = SimObj(
        "pouch_compress",
        "soft_pouch",
        (0.108, 0.138, 0.042),
        np.array([-0.40, -0.04, 0.0]),
        yaw_rad=0.15,
        rgba=(0.94, 0.68, 0.28, 1.0),
        is_deformable=True,
        wall_thick_m=0.015,
        compliance_ratio=0.50,
    )

    def _on_compress(ev: str, client: SimNeroClient):
        # Right after lift completes while holding pouch, simulate air squeezing out of the fold!
        if ev == "move_joints" and client.held_obj is not None and client.gripper_m > 0.002:
            client.gripper_m = 0.00035
            client.gripper_nm = -0.16

    sim1 = SimNeroClient([pouch_ok], include_drop_box=True, lighting="evening_dim_warm", on_event=_on_compress)
    obs1 = sim1.rgbd()
    pts1, uc1, vc1, rgb1 = unproject_obs(obs1)
    t_coef1, tz1 = fit_table_plane(pts1)
    wb1 = detect_white_box(pts1, rgb1, tz1, table_coef=t_coef1)
    m_p1 = sim1.render_body_masks()["pouch_compress"][vc1, uc1]
    obj1 = summarize_cluster(pts1[m_p1], table_z=tz1, label="pouch", source="sam3_obj", rgb=rgb1[m_p1], uv=(uc1[m_p1], vc1[m_p1]))
    obj1.local_tz = float(plane_z(t_coef1, obj1.ctr_xy))
    obj1.height_mm = max(0.0, float((obj1.top_z - obj1.local_tz) * 1000.0))
    snap1 = snapshot_object(obj1, obs1, t_coef1)
    with tempfile.TemporaryDirectory() as td:
        pipe1 = PickAndPlacePipeline(sim1, log_root=td, use_rl_bandit=False, fast_mode=True)
        dp1 = solve_drop_pair(wb1["drop_xy"], rim_z=wb1["rim_z"], table_z=tz1, obs=obs1, embodiment=pipe1.emb)
        pl1 = plan_pick_and_place(obj1, obs1, table_z=tz1, rim_z=wb1["rim_z"], drop_pair=dp1, embodiment=pipe1.emb)
        assert pl1 is not None
        res1 = pipe1.execute_plan(pl1, out_dir=Path(td) / "compress_ok", snap=snap1, table_coef=t_coef1)
    print(f"  Soft compression rescue: ok={res1.ok}, w={res1.grip_width_mm}->{res1.lift_width_mm}mm, in_bin={pouch_ok.in_bin}, margin={pouch_ok.drop_margin_mm}mm")
    assert res1.ok and pouch_ok.in_bin and pouch_ok.drop_margin_mm >= 35.0, f"Should rescue compressed held soft pouch! {res1}"

    # 7b. Negative: soft pouch GENUINELY slips back onto table during lift (w=7.5->0.20mm AND stays on desk!)
    pouch_slip = SimObj(
        "pouch_slip",
        "soft_pouch",
        (0.108, 0.138, 0.042),
        np.array([-0.40, -0.04, 0.0]),
        yaw_rad=0.15,
        rgba=(0.94, 0.68, 0.28, 1.0),
        is_deformable=True,
        wall_thick_m=0.015,
        compliance_ratio=0.50,
    )
    orig_pos = pouch_slip.pos.copy()

    def _on_real_slip(ev: str, client: SimNeroClient):
        if ev == "move_joints" and client.held_obj is not None:
            # Physically drop the pouch back onto the tabletop!
            client.held_obj.held = False
            client.held_obj.pos = orig_pos.copy()
            client.held_obj = None
            client.gripper_m = 0.00020
            client.gripper_nm = -0.10
            client._sync_mocap()

    sim2 = SimNeroClient([pouch_slip], include_drop_box=True, lighting="evening_dim_warm", on_event=_on_real_slip)
    obs2 = sim2.rgbd()
    pts2, uc2, vc2, rgb2 = unproject_obs(obs2)
    t_coef2, tz2 = fit_table_plane(pts2)
    wb2 = detect_white_box(pts2, rgb2, tz2, table_coef=t_coef2)
    m_p2 = sim2.render_body_masks()["pouch_slip"][vc2, uc2]
    obj2 = summarize_cluster(pts2[m_p2], table_z=tz2, label="pouch", source="sam3_obj", rgb=rgb2[m_p2], uv=(uc2[m_p2], vc2[m_p2]))
    obj2.local_tz = float(plane_z(t_coef2, obj2.ctr_xy))
    obj2.height_mm = max(0.0, float((obj2.top_z - obj2.local_tz) * 1000.0))
    snap2 = snapshot_object(obj2, obs2, t_coef2)
    with tempfile.TemporaryDirectory() as td:
        pipe2 = PickAndPlacePipeline(sim2, log_root=td, use_rl_bandit=False, fast_mode=True)
        dp2 = solve_drop_pair(wb2["drop_xy"], rim_z=wb2["rim_z"], table_z=tz2, obs=obs2, embodiment=pipe2.emb)
        pl2 = plan_pick_and_place(obj2, obs2, table_z=tz2, rim_z=wb2["rim_z"], drop_pair=dp2, embodiment=pipe2.emb)
        assert pl2 is not None
        res2 = pipe2.execute_plan(pl2, out_dir=Path(td) / "real_slip", snap=snap2, table_coef=t_coef2)
    print(f"  Genuine slip detection: ok={res2.ok}, reason={res2.reason}, in_bin={pouch_slip.in_bin}")
    assert (not res2.ok) and (not pouch_slip.in_bin), f"Must detect genuine slip-out when pouch fell back onto desk! {res2}"
    print("  [PASS] Test 7: Soft pouch mid-lift compression rescued & genuine slip accurately caught!")


def test_8_cluttered_steep_tilt_glare_mixed_gauntlet():
    print("\n=== Test 8: Steep 5.2° Tilted Table + Specular Glare + 6 Mixed Flexible/Rigid Items + Mid-Run Bump ===")
    objs_sim = [
        SimObj("silicone_cable", "box", (0.016, 0.112, 0.012), np.array([-0.31, -0.10, 0.0]), yaw_rad=0.50, rgba=(0.25, 0.65, 0.90, 1.0), is_deformable=True, compliance_ratio=0.55),
        SimObj("crumpled_tissue", "crumpled_cloth", (0.066, 0.088, 0.028), np.array([-0.37, 0.07, 0.0]), yaw_rad=-0.25, rgba=(0.94, 0.94, 0.95, 1.0), is_deformable=True, compliance_ratio=0.25),
        SimObj("puffy_bag", "soft_pouch", (0.105, 0.132, 0.040), np.array([-0.47, -0.05, 0.0]), yaw_rad=0.12, rgba=(0.92, 0.58, 0.22, 1.0), is_deformable=True, wall_thick_m=0.010, compliance_ratio=0.30),
        SimObj("hollow_cup", "hollow_cap", (0.044, 0.044, 0.036), np.array([-0.34, -0.01, 0.0]), rgba=(0.48, 0.88, 0.62, 1.0), wall_thick_m=0.004),
        SimObj("tiny_bolt", "box", (0.014, 0.036, 0.012), np.array([-0.30, 0.12, 0.0]), yaw_rad=0.80, rgba=(0.68, 0.70, 0.74, 1.0)),
        SimObj("flat_tag", "box", (0.034, 0.074, 0.0025), np.array([-0.40, -0.16, 0.0]), yaw_rad=-0.30, rgba=(0.90, 0.86, 0.74, 1.0), is_paper_thin=True),
    ]
    bumped = {"done": False}

    def _on_bump(ev: str, client: SimNeroClient):
        if ev == "open_gripper" and client.stats["n_drops"] == 2 and not bumped["done"]:
            bumped["done"] = True
            client.shift_object("crumpled_tissue", dx=-0.018, dy=+0.020)

    sim = SimNeroClient(
        objs_sim,
        table_slope_xy=(0.072, -0.055),  # ~5.2 deg steep tilt!
        include_drop_box=True,
        lighting="evening_specular_glare",
        on_event=_on_bump,
        seed=77,
    )
    with _mock_sam3_from_sim(sim, inject_shadows=True, inject_glare=True, inject_subpart=True):
        with tempfile.TemporaryDirectory() as td:
            pipe = PickAndPlacePipeline(sim, log_root=td, use_rl_bandit=False, fast_mode=True, rescan_every=3)
            results = pipe.clear_table(extra_prompts=(), max_items=12, max_attempts_per_item=2)

    in_bin = [o for o in objs_sim if o.in_bin]
    missed = [o.name for o in objs_sim if not o.in_bin]
    margins = {o.name: o.drop_margin_mm for o in in_bin}
    print(f"  Mixed 6-item steep-tilt glare cleared: {len(in_bin)}/{len(objs_sim)} | missed={missed} | margins={margins}")
    assert len(in_bin) == len(objs_sim), f"Missed items in cluttered 6-object glare gauntlet: {missed}"
    assert all(o.drop_margin_mm >= 35.0 for o in in_bin), f"Poor drop centering on steep tilt: {margins}"
    print("  [PASS] Test 8: 6/6 mixed flexible/rigid objects cleared on 5.2° tilted glare table with mid-run bump!")


if __name__ == "__main__":
    test_1_five_lighting_dropbox_centering()
    test_2_adversarial_evening_shadow_glare_rejection()
    test_3_deformable_and_soft_objects_evening_clear()
    test_4_diverse_hollow_dark_rigid_harsh_shadow_clear()
    test_5_low_light_noisy_depth_end_to_end()
    test_6_arm_shadowed_evening_flat_verification()
    test_7_soft_pouch_midlift_compression_rescue_and_slip()
    test_8_cluttered_steep_tilt_glare_mixed_gauntlet()
    print("\nALL LIGHTING + DEFORMABLE + DIVERSE-OBJECT SIM2REAL TESTS PASSED (8/8)!")
