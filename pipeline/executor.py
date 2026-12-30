"""High-speed, force-aware closed-loop pick-and-place executor for NERO 7-DoF.

Upgrades:
  - Fast 48 deg/s joint transit & fast return-to-HOME (2x faster cycle time).
  - Automatic dynamic front-facing drop-pair caching for wherever the white box sits.
  - Force-based gripper contact acceptance (never falsely drops 1-3 mm spoons/screws/rims).
  - Live 7-joint force safety check + automatic retry with deeper/firmer grip.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from pipeline.diagnostics import (
    _build_object_3d_cells,
    _hull_to_cell_dict,
    build_held_object_payload,
    build_object_3d_cells,
    build_pipeline_viz_payload,
    save_scan_diagnostics,
)
from pipeline.embodiment import EmbodimentAdapter, RobotInterface, get_default_embodiment
from pipeline.grasp_learner import RealRobotGraspBandit, compute_pick_reward
from pipeline.ibvs import run_hover_ibvs
from pipeline.interactive import (
    PickSnapshot,
    execute_push_singulate,
    plan_and_execute_flat_scoop,
    plan_push_singulate,
    snapshot_object,
    verify_in_hand_or_lifted,
    verify_object_cleared,
)
from pipeline.recon3d import (
    fuse_multiview_clouds,
    needs_multiview_recon,
    reconstruct_object_active,
)
from pipeline.perception import (
    ObjectCluster,
    build_obstacle_tree,
    detect_drop_bin,
    detect_white_box,
    estimate_table_z,
    filter_arm_halo_mask,
    find_by_prompt,
    fit_table_plane,
    merge_white_box,
    plane_z,
    project_pts,
    segment_tabletop_objects,
    summarize_cluster,
    unproject_obs,
)
from pipeline.planner import (
    PROVEN_WHITE_BOX_DROP,
    GraspPlan,
    plan_pick_and_place,
    save_plan_overlay,
    solve_drop_pair,
    solve_look_pose,
)


@dataclass
class PickResult:
    ok: bool
    label: str
    strategy: str = ""
    attempts: int = 0
    plan_ms: float | None = None
    grip_width_mm: float | None = None
    grip_torque_nm: float | None = None
    lift_width_mm: float | None = None
    lift_torque_nm: float | None = None
    tip_force_n: float | None = None
    min_gap_mm: float | None = None
    q_pred: float | None = None
    reward: float | None = None
    reason: str = ""
    log_dir: str = ""


class PickAndPlacePipeline:
    """High-speed, force-aware, online-RL tabletop pick-and-place pipeline (cross-embodiment)."""

    def __init__(
        self,
        client: RobotInterface,
        log_root: Path | str = "logs/pipeline",
        drop_pair: tuple[np.ndarray, np.ndarray] | None = None,
        transit_speed_deg_s: float = 60.0,
        descend_speed_deg_s: float = 26.0,
        lift_speed_deg_s: float = 46.0,
        use_rl_bandit: bool = True,
        embodiment: EmbodimentAdapter | None = None,
        fast_mode: bool = True,
        enable_push_singulate: bool = True,
        enable_flat_scoop: bool = True,
        enable_visual_verify: bool = True,
        enable_recon3d: bool = True,
        enable_async_replan: bool = False,
        rescan_every: int = 1,
        bin_prompt: str | None = None,
    ):
        self.c = client
        self.emb = embodiment or get_default_embodiment()
        self.log_root = Path(log_root)
        self.log_root.mkdir(parents=True, exist_ok=True)
        self._drop_pair = drop_pair
        self._drop_xy_cached: np.ndarray | None = None
        self._last_obs: dict | None = None
        self.fast_mode = bool(fast_mode)
        self.transit_speed = float(transit_speed_deg_s if fast_mode else min(transit_speed_deg_s, 46.0))
        self.descend_speed = float(descend_speed_deg_s if fast_mode else min(descend_speed_deg_s, 22.0))
        self.lift_speed = float(lift_speed_deg_s if fast_mode else min(lift_speed_deg_s, 36.0))
        self.enable_push_singulate = bool(enable_push_singulate)
        self.enable_flat_scoop = bool(enable_flat_scoop)
        self.enable_visual_verify = bool(enable_visual_verify)
        self.enable_recon3d = bool(enable_recon3d)
        self.enable_async_replan = bool(enable_async_replan)
        self.rescan_every = max(1, int(rescan_every))
        self.bin_prompt = bin_prompt.strip() if isinstance(bin_prompt, str) and bin_prompt.strip() else None
        self.bandit = RealRobotGraspBandit() if use_rl_bandit else None

    def _grab_fresh_rgbd(self, prev_obs: dict | None = None) -> dict:
        """Fetch an RGB-D frame and verify the RGB stream is NOT frozen (auto-resets D435i if stale)."""
        ref_obs = prev_obs if prev_obs is not None else self._last_obs
        for rec_try in range(3):
            obs = self.c.rgbd()
            stale = bool(obs.get("color_stale", False))
            if (
                not stale
                and ref_obs is not None
                and "color" in obs
                and "color" in ref_obs
                and "q_deg" in obs
                and "q_deg" in ref_obs
            ):
                dq = float(
                    np.linalg.norm(
                        np.asarray(obs["q_deg"], dtype=np.float64)[: self.emb.n_dof]
                        - np.asarray(ref_obs["q_deg"], dtype=np.float64)[: self.emb.n_dof]
                    )
                )
                c_now = obs["color"]
                c_ref = ref_obs["color"]
                if dq >= 3.0 and c_now.shape == c_ref.shape:
                    sy = max(1, c_now.shape[0] // 16)
                    sx = max(1, c_now.shape[1] // 16)
                    if np.array_equal(c_now[::sy, ::sx], c_ref[::sy, ::sx]):
                        stale = True
            if not stale:
                self._last_obs = obs
                return obs
            print(
                f"[camera-watchdog] Frozen RGB frame detected (try {rec_try + 1}/2) -> resetting camera!",
                flush=True,
            )
            if hasattr(self.c, "reset_camera"):
                try:
                    self.c.reset_camera(hardware=(rec_try >= 1))
                except Exception as e:
                    print(f"[camera-watchdog] reset_camera error: {e}", flush=True)
                time.sleep(0.75)
            else:
                time.sleep(0.35)
        self._last_obs = obs
        return obs

    def _record_rl_feedback(self, plan: GraspPlan, res: PickResult) -> None:
        if self.bandit is None or plan.features is None:
            return
        reward = compute_pick_reward(
            ok=res.ok,
            grip_width_mm=res.grip_width_mm,
            lift_width_mm=res.lift_width_mm,
            lift_torque_nm=res.lift_torque_nm,
            attempts=res.attempts,
        )
        res.q_pred = round(float(plan.q_pred), 4)
        res.reward = reward
        info = self.bandit.update(
            plan.features,
            reward,
            meta={
                "label": res.label,
                "strategy": res.strategy,
                "ok": res.ok,
                "w_grip": res.grip_width_mm,
                "w_lift": res.lift_width_mm,
                "tau_lift": res.lift_torque_nm,
            },
        )
        print(
            f"[RL-Bandit] Update #{info['n_updates']}: R={reward:+.3f} (Q_pred={plan.q_pred:+.3f}) | "
            f"rolling SR={info['rolling_sr'] * 100:.1f}%",
            flush=True,
        )

    def _push_ui_viz(
        self,
        obs: dict,
        all_objs: list[ObjectCluster],
        target_obj: ObjectCluster | None = None,
        plan: GraspPlan | None = None,
        note: str = "",
        last_reward: float | None = None,
        table_coef: np.ndarray | None = None,
        white_box: dict | None = None,
        stage: str = "plan",
        push_plan=None,
        ibvs_info: dict | None = None,
    ) -> None:
        """Publish live 3D geometric reasoning, segmented objects, grasp candidates, trajectory & 2D overlay."""
        try:
            payload = build_pipeline_viz_payload(
                obs=obs,
                all_objs=all_objs,
                target_obj=target_obj,
                plan=plan,
                table_coef=table_coef,
                white_box=white_box,
                stage=stage,
                note=note,
                bandit=self.bandit,
                last_reward=last_reward,
                push_plan=push_plan,
                ibvs_info=ibvs_info,
                embodiment=self.emb,
            )
            self.c.publish_pipeline_viz(payload)
        except Exception:
            pass

    def _set_ui_holding(
        self,
        obj: ObjectCluster | None,
        stage: str = "lift",
        width_mm: float | None = None,
        fallback_q_rad: np.ndarray | None = None,
    ) -> None:
        """Attach or release the grasped object's 3D geometry on the live gripper in the Web Console (~1 ms)."""
        try:
            if obj is None:
                self.c.publish_pipeline_viz({"patch": True, "stage": stage, "holding": None})
                return
            tel_g = self.c.telemetry()
            T_raw = tel_g.get("T_gripper") if isinstance(tel_g, dict) else None
            if T_raw is not None:
                T_g = np.asarray(T_raw, dtype=np.float64)
            elif fallback_q_rad is not None:
                T_g = self.emb.fk(np.degrees(np.asarray(fallback_q_rad, dtype=np.float64)))
            else:
                return
            held = build_held_object_payload(obj, T_g, width_mm=width_mm)
            self.c.publish_pipeline_viz({"patch": True, "stage": stage, "holding": held})
        except Exception:
            pass

    def ensure_healthy(self) -> None:
        tel = self.c.telemetry()
        enabled = tel.get("status", {}).get("enabled")
        if enabled is not None and not all(enabled):
            print(f"[pipeline] Joint enable fault ({enabled}); running /api/ctrl/recover ...", flush=True)
            self.c.recover()
            time.sleep(0.25)

    def fast_home(self, table_z: float = -0.01, via_q_deg: np.ndarray | None = None) -> None:
        if via_q_deg is not None and hasattr(self.c, "move_traj"):
            r = self.c.move_traj(
                [np.asarray(via_q_deg, dtype=np.float64).tolist(), self.emb.home_deg.tolist()],
                max_speed_deg_s=self.transit_speed,
                blend_deg=12.0,
                tol_deg=2.4,
                use_cloud=False,
                floor_z=table_z,
            )
            if r.get("ok"):
                return
        r = self.c.move_joints(
            self.emb.home_deg.tolist(),
            max_speed_deg_s=self.transit_speed,
            timeout_s=16.0,
            use_cloud=False,
            tol_deg=2.4,
            floor_z=table_z,
        )
        if not r.get("ok"):
            self.c.home(wait=True, timeout_s=22.0)

    def _safe_retreat(self, qp: np.ndarray, table_z: float, return_home: bool = True) -> None:
        try:
            self.ensure_healthy()
            self.c.open_gripper(effort_nm=1.0, secs=0.35)
            self.c.move_joints(
                np.degrees(qp),
                max_speed_deg_s=38.0,
                timeout_s=12.0,
                use_cloud=False,
                tol_deg=2.5,
                floor_z=table_z,
            )
        finally:
            if return_home:
                self.fast_home(table_z)

    @staticmethod
    def _needs_closeup(obj: ObjectCluster, obs: dict | None = None) -> bool:
        """True for ultra-flat, very skinny, small (<= 55 mm), or image-border objects needing 32 cm refinement."""
        u, v = obj.uv_mean
        if obs is not None and "color" in obs and obs["color"] is not None:
            h_im, w_im = obs["color"].shape[:2]
        else:
            h_im, w_im = 720, 1280
        near_edge = (u > 0.0) and (
            (u / float(w_im)) < 0.13 or (u / float(w_im)) > 0.87 or (v / float(h_im)) > 0.76
        )
        is_small = max(obj.w_thin_mm, obj.w_wide_mm) <= 55.0
        return bool(obj.height_mm <= 16.0 or obj.w_thin_mm <= 16.0 or is_small or near_edge)

    def _closeup_relook(
        self,
        obj: ObjectCluster,
        obs_hint: dict | None,
        table_z: float,
        white_box: dict | None,
        out_dir: Path,
        prompt_override: str | None = None,
        home_table_coef: np.ndarray | None = None,
    ) -> tuple[dict, ObjectCluster] | None:
        """Glide directly to ~32 cm straight above `obj` (NO return to HOME!), re-perceive to ~1-2 mm accuracy."""
        tel = self.c.telemetry()
        q_cur = np.asarray(tel.get("q_deg", obs_hint["q_deg"] if obs_hint is not None else self.emb.home_deg), dtype=np.float64)
        tz_obj = obj.local_tz if obj.local_tz != 0.0 else table_z
        tgt_xyz = np.array([obj.ctr_xy[0], obj.ctr_xy[1], tz_obj], dtype=np.float64)
        q_look = solve_look_pose(tgt_xyz, q_cur, table_z=tz_obj, obs=obs_hint, embodiment=self.emb)
        if q_look is None:
            return None

        self.ensure_healthy()
        r = self.c.move_joints(
            np.degrees(q_look),
            max_speed_deg_s=44.0,
            timeout_s=14.0,
            use_cloud=False,
            tol_deg=2.2,
            floor_z=table_z,
        )
        if not r.get("ok"):
            return None
        time.sleep(0.22)
        obs_c = self._grab_fresh_rgbd(prev_obs=obs_hint)
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(obs_c["color"]).save(out_dir / "00_closeup_rgb.png")

        pre_c = unproject_obs(obs_c)
        pts_c, _, _, _ = pre_c
        # Lock table plane to full-desk HOME plane when available so cluttered close-ups
        # (bright cloth/box walls in frame) NEVER bias local_tz upward by +10..20 mm!
        if home_table_coef is not None:
            table_coef_c = home_table_coef
            tz_c = float(plane_z(home_table_coef, obj.ctr_xy))
        else:
            table_coef_c, tz_c = fit_table_plane(pts_c)

        use_prompt = prompt_override or (obj.label if obj.source == "sam3" else None)
        if use_prompt:
            found = find_by_prompt(
                use_prompt,
                obs_c,
                table_z=tz_c,
                exclude_box=white_box,
                min_pts=25,
                allow_flat=True,
                precomputed=pre_c,
                table_coef=table_coef_c,
                embodiment=self.emb,
            )
        else:
            found = segment_tabletop_objects(
                obs_c,
                table_z=tz_c,
                exclude_box=white_box,
                extra_prompts=(),
                precomputed=pre_c,
                embodiment=self.emb,
            )

        # Scale match radius slightly for wide containers/bags (>100 mm) while staying tight (55 mm) for small items,
        # and reject huge jumps (>35 mm) onto tiny unrelated background blobs (<45% of original size).
        match_r = max(0.055, min(0.088, 0.52 * float(obj.w_wide_mm) / 1000.0))
        near = []
        for f in found:
            d_xy = float(np.linalg.norm(f.ctr_xy - obj.ctr_xy))
            if d_xy >= match_r:
                continue
            if d_xy > 0.035 and f.w_wide_mm < 0.45 * float(obj.w_wide_mm) and f.height_mm < max(12.0, 0.5 * float(obj.height_mm)):
                continue
            near.append(f)
        # Deterministic RGB-contrast flat-object fallback at 32 cm close-up:
        # When SAM 3 "object" misses a bright flat card/paper at close range (low semantic context) and
        # geo fallback skips it (< 11 mm height), segment the crisp high-contrast tabletop patch directly!
        if not near and obj.height_mm <= 16.0:
            try:
                from scipy.sparse import csr_matrix
                from scipy.sparse.csgraph import connected_components
                from scipy.spatial import cKDTree

                pts_f, uc_f, vc_f, rgb_f = pre_c
                not_arm_f = filter_arm_halo_mask(
                    pts_f, q_deg=obs_c.get("q_deg"), pad_m=self.emb.arm.self_filter_pad_m, uv=(uc_f, vc_f), embodiment=self.emb
                )
                z_ab_f = pts_f[:, 2] - plane_z(table_coef_c, pts_f[:, :2])
                r_xy_f = np.linalg.norm(pts_f[:, :2] - obj.ctr_xy, axis=1)
                # Use generous 135 mm inner radius so an 85 mm flat card is NEVER clipped at the ROI boundary,
                # and pick the component CLOSEST to `obj.ctr_xy` (never jump 70 mm onto a brighter neighbor!).
                ring_f = not_arm_f & (np.abs(z_ab_f) < 0.012) & (r_xy_f >= 0.105) & (r_xy_f <= 0.175)
                if int(ring_f.sum()) < 40:
                    ring_f = not_arm_f & (np.abs(z_ab_f) < 0.012) & (r_xy_f >= 0.075) & (r_xy_f <= 0.145)
                inner_f = not_arm_f & (z_ab_f > -0.008) & (z_ab_f < 0.030) & (r_xy_f <= 0.135)
                if int(ring_f.sum()) >= 40 and int(inner_f.sum()) >= 60:
                    bg_f = np.median(rgb_f[ring_f].astype(np.float64), axis=0)
                    bg_lum_f = float(bg_f.mean())
                    in_idx = np.flatnonzero(inner_f)
                    d_col = np.linalg.norm(rgb_f[in_idx].astype(np.float64) - bg_f, axis=1)
                    fg_sel = in_idx[d_col > max(34.0, 0.55 * bg_lum_f)]
                    if len(fg_sel) >= 70:
                        fg_p = pts_f[fg_sel]
                        sub_i = np.arange(0, len(fg_p), max(1, len(fg_p) // 550))
                        pairs_f = cKDTree(fg_p[sub_i, :2]).query_pairs(0.012, output_type="ndarray")
                        if len(pairs_f) > 0:
                            adj_f = csr_matrix((np.ones(len(pairs_f)), (pairs_f[:, 0], pairs_f[:, 1])), shape=(len(sub_i), len(sub_i)))
                            n_c, lab_c = connected_components(adj_f, directed=False)
                        else:
                            n_c, lab_c = len(sub_i), np.arange(len(sub_i))
                        _, nn_f = cKDTree(fg_p[sub_i, :2]).query(fg_p[:, :2])
                        plab_f = lab_c[nn_f]
                        best_k = None
                        best_key = None
                        for k_c in range(n_c):
                            sel_k = fg_sel[plab_f == k_c]
                            if len(sel_k) < 70:
                                continue
                            pk_xy = pts_f[sel_k, :2]
                            min_d_hint = float(np.linalg.norm(pk_xy - obj.ctr_xy, axis=1).min())
                            ctr_d_hint = float(np.linalg.norm(np.median(pk_xy, axis=0) - obj.ctr_xy))
                            if min_d_hint > 0.028 or ctr_d_hint > 0.048:
                                continue
                            key_k = (round(min_d_hint, 3), ctr_d_hint, -len(sel_k))
                            if best_key is None or key_k < best_key:
                                best_key = key_k
                                best_k = k_c
                        sel_best = fg_sel[plab_f == best_k] if best_k is not None else np.zeros(0, dtype=int)
                        if len(sel_best) >= 70:
                            cand_ref = summarize_cluster(
                                pts_f[sel_best],
                                table_z=tz_c,
                                label=obj.label,
                                source="closeup_rgb",
                                rgb=rgb_f[sel_best],
                                uv=(uc_f[sel_best], vc_f[sel_best]),
                                all_pts=pts_f,
                            )
                            cand_ref.local_tz = float(plane_z(table_coef_c, cand_ref.ctr_xy))
                            cand_ref.height_mm = max(0.0, float((cand_ref.top_z - cand_ref.local_tz) * 1000.0))
                            # Shrinkage guard: never let low-contrast closeup_rgb chop a full SAM 3 card in half!
                            not_shrunk = (
                                (obj.w_wide_mm < 35.0 or cand_ref.w_wide_mm >= 0.72 * float(obj.w_wide_mm))
                                and (obj.w_thin_mm < 20.0 or cand_ref.w_thin_mm >= 0.70 * float(obj.w_thin_mm))
                            )
                            if (
                                not_shrunk
                                and 8.0 <= cand_ref.w_thin_mm <= 160.0
                                and float(np.linalg.norm(cand_ref.ctr_xy - obj.ctr_xy)) < 0.048
                            ):
                                near = [cand_ref]
            except Exception:
                pass
        if not near:
            return None
        near.sort(key=lambda f: float(np.linalg.norm(f.ctr_xy - obj.ctr_xy)))
        ref = near[0]
        if home_table_coef is not None:
            # Never let cluttered close-up table estimation pull local_tz UP above the true full-desk plane
            tz_home_at_ref = float(plane_z(home_table_coef, ref.ctr_xy))
            ref.local_tz = min(ref.local_tz, tz_home_at_ref)
            ref.height_mm = max(0.0, float((ref.top_z - ref.local_tz) * 1000.0))
        dxy_mm = float(np.linalg.norm(ref.ctr_xy - obj.ctr_xy) * 1000.0)
        dtz_mm = float((ref.local_tz - tz_obj) * 1000.0)
        print(
            f"[pipeline] close-up re-look (32cm, no HOME): ctr={obj.ctr_xy.round(3).tolist()} -> "
            f"{ref.ctr_xy.round(3).tolist()} (dxy={dxy_mm:.1f}mm, dtz={dtz_mm:+.1f}mm, "
            f"dims={ref.w_thin_mm:.0f}x{ref.w_wide_mm:.0f}x{ref.height_mm:.1f}mm)",
            flush=True,
        )
        return obs_c, ref

    def _resolve_drop_pair(
        self,
        obs: dict,
        table_z: float,
        white_box: dict | None,
        drop_xy: list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if drop_xy is not None:
            rim_z = white_box["rim_z"] if white_box is not None else 0.115
            return solve_drop_pair(drop_xy, rim_z=rim_z, table_z=table_z, obs=obs, embodiment=self.emb)
        if white_box is not None and "drop_xy" in white_box:
            cur_xy = np.asarray(white_box["drop_xy"], dtype=np.float64)
            cur_rim = float(white_box.get("rim_z", 0.115))
            # Re-solve automatically whenever the drop box moved > 18 mm or rim height shifted > 12 mm!
            if (
                self._drop_pair is not None
                and self._drop_xy_cached is not None
                and float(np.linalg.norm(cur_xy - self._drop_xy_cached)) <= 0.018
                and abs(cur_rim - float(getattr(self, "_rim_z_cached", cur_rim))) <= 0.012
            ):
                return self._drop_pair
            try:
                self._drop_pair = solve_drop_pair(
                    white_box["drop_xy"],
                    rim_z=cur_rim,
                    table_z=table_z,
                    obs=obs,
                    front_facing=True,
                    embodiment=self.emb,
                )
                self._drop_xy_cached = cur_xy.copy()
                self._rim_z_cached = cur_rim
                print(
                    f"[pipeline] Solved cached front-facing white-box drop over {white_box['drop_xy']} "
                    f"(rim_z={white_box['rim_z']:.3f}m)",
                    flush=True,
                )
                return self._drop_pair
            except RuntimeError as e:
                print(f"[pipeline] Dynamic drop fallback ({e})", flush=True)
        if self._drop_pair is not None:
            return self._drop_pair
        if self.emb.n_dof == 7 and self.emb.arm.name == "agilex_nero_7dof":
            return PROVEN_WHITE_BOX_DROP
        return None

    def _solve_fast_glance_deg(
        self,
        drop_pair: tuple[np.ndarray, np.ndarray] | None,
        obs: dict | None,
        table_z: float,
    ) -> np.ndarray | None:
        """Compute a fast, collision-verified overhead glance pose ~55 deg from `qh_drop` (no HOME return!).

        Sits ~54 cm high directly over the tabletop workspace on the natural return arc from the drop box,
        giving BOTH full-desk dynamic-bump detection AND a ~37 cm stereo baseline against HOME for free
        2-view 3D point-cloud reconstruction of all remaining objects simultaneously!
        """
        if drop_pair is None or obs is None:
            return None
        qh = np.asarray(drop_pair[0], dtype=np.float64)
        q_home = np.radians(self.emb.home_deg)
        # Keep elevated overview centered over the whole tabletop (~34% toward qh_drop, J1 pulled 78% toward HOME)
        q_gl = 0.34 * qh + 0.66 * q_home
        q_gl[0] = 0.22 * qh[0] + 0.78 * q_home[0]
        lo, hi, _ = self.emb.joint_limits_rad()
        if np.any(q_gl < lo + 0.03) or np.any(q_gl > hi - 0.03):
            return None
        try:
            wx, wy = self.emb.arm.workspace_x, self.emb.arm.workspace_y
            ctr = np.array([0.5 * (wx[0] + wx[1]), 0.5 * (wy[0] + wy[1])], dtype=np.float64)
            tree = build_obstacle_tree(obs, table_z, ctr, excl_radius_m=0.04, embodiment=self.emb)
            gaps = self.emb.make_collision_checker(table_z, tree)
            g = gaps(np.linspace(qh, q_gl, 8))
            if g[0] >= self.emb.arm.min_clearance_mm and g[1] >= self.emb.arm.min_self_clearance_mm:
                return np.degrees(q_gl)
        except Exception:
            pass
        return None

    def execute_plan(
        self,
        plan: GraspPlan,
        out_dir: Path,
        dry_run: bool = False,
        return_home_on_fail: bool = True,
        return_home_on_done: bool = True,
        via_q_deg: np.ndarray | None = None,
        snap: PickSnapshot | None = None,
        table_coef: np.ndarray | None = None,
        on_lifted_obs: Callable[[dict], None] | None = None,
    ) -> PickResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        cand = plan.candidate
        table_z = plan.table_z

        if dry_run:
            return PickResult(
                ok=True,
                label=plan.target.label,
                strategy=cand.strategy,
                attempts=1,
                min_gap_mm=round(plan.min_gap_mm, 1),
                reason="dry_run_plan_ok",
                log_dir=str(out_dir),
            )

        self.ensure_healthy()

        # 1. Pre-open gripper to strategy-specific width (adapts automatically to GripperSpec.max_open_m)
        open_secs = 0.24 if self.fast_mode else 0.36
        if cand.pre_open_m >= self.emb.gripper.max_open_m - 0.002:
            self.c.open_gripper(effort_nm=1.0, secs=open_secs)
        else:
            self.c.set_gripper(cand.pre_open_m, effort_nm=1.0, secs=open_secs)

        # 2. High-speed collision-guarded transit to pre-grasp (blended from box when via_q_deg set!)
        try:
            if via_q_deg is not None and self.fast_mode and hasattr(self.c, "move_traj"):
                r = self.c.move_traj(
                    [np.asarray(via_q_deg, dtype=np.float64).tolist(), np.degrees(plan.qp).tolist()],
                    max_speed_deg_s=self.transit_speed,
                    blend_deg=10.0,
                    tol_deg=2.2,
                    timeout_s=16.0,
                    use_cloud=False,
                    floor_z=table_z,
                )
            else:
                # 4-segment MuJoCo obstacle check already verified >= 10.2 mm clearance; keep cloud off on final
                # pre-grasp near drop box so noisy bin wall voxels don't stall QP 3 deg short of target!
                r = self.c.move_joints(
                    np.degrees(plan.qp),
                    max_speed_deg_s=self.transit_speed,
                    timeout_s=15.0,
                    use_cloud=False,
                    tol_deg=2.2,
                    floor_z=table_z,
                )
        except RuntimeError as e:
            r = {"ok": False, "error": str(e)}
        if not r.get("ok"):
            if return_home_on_fail:
                self.fast_home(table_z)
            return PickResult(
                ok=False,
                label=plan.target.label,
                strategy=cand.strategy,
                min_gap_mm=round(plan.min_gap_mm, 1),
                reason=f"pregrasp_failed: {r}",
                log_dir=str(out_dir),
            )

        # 3. Controlled descent: for ultra-flat objects (<= 10 mm) or flat retries with level
        # fingertips (|closing_z| < 0.08, approach_z < -0.82 up to 35 deg level tilt along long axis),
        # use 7-DoF force-guarded touch-down to eliminate Z bias even near base!
        desc_floor = table_z - cand.floor_relax_m
        level_tips = (plan.closing is None) or (abs(float(plan.closing[2])) < 0.08)
        use_force_td = bool(
            level_tips
            and float(plan.approach[2]) < -0.82
            and (
                plan.target.height_mm <= 10.0
                or cand.use_touch_down
                or (plan.target.height_mm <= 16.0 and "_retry" in cand.strategy)
            )
        )
        try:
            if use_force_td:
                # Precision pre-touch positioning strictly along `-plan.approach` (zero lateral XY drift on tilt!)
                p_above = cand.pg - 0.015 * plan.approach
                r = self.c.move_pose(
                    p_above,
                    approach=plan.approach,
                    perp=plan.perp,
                    cone_deg=1.5,
                    posture_deg=np.degrees(plan.qg),
                    max_speed_deg_s=24.0,
                    timeout_s=10.0,
                    use_cloud=False,
                    pos_tol_m=0.0015,
                    ang_tol_deg=2.2,
                    floor_z=desc_floor,
                )
                if not r.get("ok"):
                    # Fallback if p_above grazed a tight j6 limit: land smoothly at interpolated pre-touch joint pose!
                    q_pre_td = 0.22 * plan.qp + 0.78 * plan.qg
                    r = self.c.move_joints(
                        np.degrees(q_pre_td),
                        max_speed_deg_s=24.0,
                        timeout_s=10.0,
                        use_cloud=False,
                        tol_deg=0.8,
                        floor_z=desc_floor,
                    )
                if r.get("ok"):
                    try:
                        med_h_td = (
                            float((plan.target.median_z - plan.target.local_tz) * 1000.0)
                            if plan.target.local_tz != 0.0
                            else float(plan.target.height_mm)
                        )
                        is_flush_sheet = bool(
                            plan.target.height_mm <= 10.0
                            or med_h_td <= 10.0
                            or "flat_surface_bunch" in cand.strategy
                        )
                        f_thr_td = 6.2 if float(cand.pg[0]) > -0.32 else (5.2 if is_flush_sheet else 5.8)
                        td = self.c.touch_down(
                            approach=plan.approach.tolist(),
                            speed_m_s=0.011,
                            force_thresh_n=f_thr_td,
                            max_travel_m=0.036,
                            backoff_m=0.0005 if is_flush_sheet else 0.0012,
                            posture_deg=np.degrees(plan.qg).tolist(),
                            tare=True,
                            floor_z=desc_floor,
                        )
                        print(
                            f"[pipeline] force touch-down: contact={td.get('contact')} "
                            f"F={td.get('f_normal_n')}N travel={td.get('travel_mm')}mm",
                            flush=True,
                        )
                        # Guard against premature inertia/friction false-trip in mid-air (started 18 mm above table!)
                        # If travel < 11 mm and fingertips are still > 5 mm above the table, re-tare and finish descending!
                        trav_mm = float(td.get("travel_mm") or 0.0)
                        if is_flush_sheet and td.get("contact") and trav_mm < 11.0:
                            tel_td = self.c.telemetry()
                            tip_z_now = float(tel_td["tip"][2]) if tel_td.get("tip") is not None else (table_z + 0.012)
                            if (tip_z_now - table_z) > 0.0055:
                                rem_m = min(0.024, max(0.008, (tip_z_now - table_z) + 0.006))
                                td2 = self.c.touch_down(
                                    approach=plan.approach.tolist(),
                                    speed_m_s=0.013,
                                    force_thresh_n=f_thr_td + 1.4,
                                    max_travel_m=rem_m,
                                    backoff_m=0.0,
                                    posture_deg=np.degrees(plan.qg).tolist(),
                                    tare=True,
                                    floor_z=desc_floor,
                                )
                                print(
                                    f"[pipeline] force touch-down finish: contact={td2.get('contact')} "
                                    f"F={td2.get('f_normal_n')}N travel={td2.get('travel_mm')}mm",
                                    flush=True,
                                )
                    except RuntimeError as e:
                        # Max travel reached gently near table -> proceed to grip_soft at current height!
                        print(f"[pipeline] force touch-down max-travel (proceeding to grip): {e}", flush=True)
            elif cand.use_pose_descend:
                # Precision closed-loop Cartesian landing (< 1.2 mm pinch error, 1.5 deg cone, anti-sag trim!)
                r = self.c.move_pose(
                    cand.pg,
                    approach=plan.approach,
                    perp=plan.perp,
                    cone_deg=1.5,
                    posture_deg=np.degrees(plan.qg),
                    max_speed_deg_s=min(24.0, self.descend_speed),
                    timeout_s=12.0,
                    use_cloud=False,
                    pos_tol_m=0.0012,
                    ang_tol_deg=2.2,
                    floor_z=desc_floor,
                )
            else:
                # Precision joint-space landing (0.35 deg + anti-sag trim -> < 1.5 mm Cartesian accuracy!)
                r = self.c.move_joints(
                    np.degrees(plan.qg),
                    max_speed_deg_s=self.descend_speed,
                    timeout_s=12.0,
                    use_cloud=False,
                    tol_deg=0.35,
                    floor_z=desc_floor,
                )
        except RuntimeError as e:
            r = {"ok": False, "error": str(e)}

        if not r.get("ok"):
            self._safe_retreat(plan.qp, table_z, return_home=return_home_on_fail)
            return PickResult(
                ok=False,
                label=plan.target.label,
                strategy=cand.strategy,
                min_gap_mm=round(plan.min_gap_mm, 1),
                reason=f"descend_failed: {r}",
                log_dir=str(out_dir),
            )

        # 4. Force-limited compliant squeeze with SMART visual-tactile full-close support for paper/thin items
        g_spec = self.emb.gripper
        rg = self.c.grip_soft(effort_nm=cand.effort_nm, squeeze_m=cand.squeeze_m)
        w_grip = rg.get("width_mm")
        tau_grip = rg.get("gripper_nm")
        tau_abs = abs(float(tau_grip)) if tau_grip is not None else 0.0
        flag_contact_ok = bool(
            rg.get("contact")
            and w_grip is not None
            and w_grip >= g_spec.thin_contact_min_width_mm
            and (tau_grip is None or tau_abs >= 0.15)
        )
        torque_contact_ok = bool(
            w_grip is not None
            and w_grip >= g_spec.thin_contact_min_width_mm
            and tau_abs >= g_spec.thin_contact_min_torque_nm
        )
        width_ok = bool(
            w_grip is not None
            and (cand.min_contact_mm <= w_grip <= cand.max_contact_mm)
            and (w_grip >= g_spec.thin_contact_min_width_mm or tau_abs >= g_spec.thin_contact_min_torque_nm - 0.02)
        )
        tactile_ok = bool(
            rg.get("ok")
            and w_grip is not None
            and w_grip <= cand.max_contact_mm
            and (width_ok or flag_contact_ok or torque_contact_ok)
        )
        # Paper / tissue / curled ribbon / thin film (< 0.45 mm) MUST close completely to hold! Do NOT open prematurely —
        # flat sheets (h <= 18 mm, med <= 10 mm) OR delicate edge/ridge pinches on curled paper (h <= 42 mm, med <= 18 mm)
        # lift closed for Cue-1 tabletop disappearance confirmation!
        med_h_mm = (
            float((plan.target.median_z - plan.target.local_tz) * 1000.0)
            if plan.target.local_tz != 0.0
            else float(plan.target.height_mm)
        )
        is_edge_pinch_strat = any(
            k in cand.strategy for k in ("ridge_edge_pinch", "flat_antipodal", "flat_surface_bunch", "protrusion", "soft_pinch")
        )
        is_thin_candidate = bool(
            (plan.target.height_mm <= 18.0 and med_h_mm <= 10.0)
            or (is_edge_pinch_strat and plan.target.height_mm <= 85.0 and med_h_mm <= 40.0)
        )
        allow_visual_thin_lift = bool(
            (not tactile_ok)
            and rg.get("ok")
            and w_grip is not None
            and (w_grip <= 0.45)
            and is_thin_candidate
            and (snap is not None)
            and (table_coef is not None)
        )
        if not tactile_ok and not allow_visual_thin_lift:
            self._safe_retreat(plan.qp, table_z, return_home=return_home_on_fail)
            return PickResult(
                ok=False,
                label=plan.target.label,
                strategy=cand.strategy,
                grip_width_mm=w_grip,
                grip_torque_nm=tau_grip,
                min_gap_mm=round(plan.min_gap_mm, 1),
                reason=f"no_contact: w={w_grip}mm tau={tau_grip}Nm contact={rg.get('contact')}",
                log_dir=str(out_dir),
            )
        if allow_visual_thin_lift:
            print(
                f"[verify-thin] Full-close on thin/paper '{plan.target.label}' (w={w_grip}mm, tau={tau_grip}Nm) "
                f"-> lifting closed for visual confirmation!",
                flush=True,
            )

        # Attach grasped 3D object geometry to live gripper pose in Web UI right before lifting!
        self._set_ui_holding(plan.target, stage="lift", width_mm=w_grip, fallback_q_rad=plan.qg)

        # 5. Fast lift + hybrid visual-tactile slip verification (never falsely drops 0.1 mm paper!)
        r_lift = self.c.move_joints(
            np.degrees(plan.ql),
            max_speed_deg_s=self.lift_speed,
            timeout_s=12.0,
            use_cloud=False,
            tol_deg=2.5,
            floor_z=table_z,
        )
        tel_l = self.c.telemetry()
        w_lift = tel_l.get("gripper_mm")
        tau_lift = tel_l.get("gripper_nm")
        tip_f = tel_l.get("force_norm_n")
        tau_lift_abs = abs(float(tau_lift)) if tau_lift is not None else 0.0
        dropped_to_empty = bool(
            w_lift is not None
            and w_lift < g_spec.empty_air_max_width_mm
            and (tau_lift is None or tau_lift_abs < g_spec.empty_air_max_torque_nm)
        )
        # Detect mid-lift slip-out (jaws collapsed >= 5 mm during lift while holding torque dropped < 0.28 Nm!)
        slipped_wide = bool(
            w_grip is not None
            and w_lift is not None
            and (w_grip - w_lift) >= 5.0
            and tau_lift_abs < 0.28
        )
        slipped = (
            not r_lift.get("ok")
            or dropped_to_empty
            or slipped_wide
            or (
                cand.min_lift_torque_nm > 0.0
                and tau_lift is not None
                and tau_lift_abs < cand.min_lift_torque_nm
            )
        )
        obs_lifted: dict | None = None
        visual_confirmed_thin = False
        # Run visual-tactile confirmation for BOTH:
        #   (a) full-closed ultra-thin sheets/paper (`allow_visual_thin_lift`), AND
        #   (b) soft/deformable bags or cloth folds that compressed down to <= 1.2 mm during lift!
        # Never blindly drop a held puffy bag when air squeezes out during lift — visually check the spot first!
        soft_compressed_check = bool(
            slipped
            and r_lift.get("ok")
            and is_thin_candidate
            and (w_lift is None or w_lift <= 1.2)
            and (snap is not None)
            and (table_coef is not None)
        )
        if r_lift.get("ok") and (
            (allow_visual_thin_lift and (w_lift is None or w_lift <= 0.6))
            or soft_compressed_check
        ):
            time.sleep(0.10)
            obs_lifted = self._grab_fresh_rgbd()
            vis_ok, vis_reason = verify_in_hand_or_lifted(snap, obs_lifted, table_coef, embodiment=self.emb)
            # If the lifted camera at `ql` slightly clipped or occluded the old tabletop spot,
            # take one fast closed-gripper overhead look pose (~0.6 s) to verify cleanly before deciding!
            if (not vis_ok) and vis_reason in ("visual_spot_out_of_fov", "visual_spot_occluded"):
                q_peek = solve_look_pose(
                    np.array([snap.ctr_xy[0], snap.ctr_xy[1], snap.local_tz], dtype=np.float64),
                    np.degrees(plan.ql),
                    table_z=table_z,
                    embodiment=self.emb,
                )
                if q_peek is not None:
                    r_pk = self.c.move_joints(
                        np.degrees(q_peek),
                        max_speed_deg_s=self.transit_speed,
                        timeout_s=6.0,
                        use_cloud=False,
                        tol_deg=3.0,
                        floor_z=table_z,
                    )
                    if r_pk.get("ok"):
                        time.sleep(0.10)
                        obs_lifted = self._grab_fresh_rgbd(prev_obs=obs_lifted)
                        vis_ok, vis_reason = verify_in_hand_or_lifted(snap, obs_lifted, table_coef, embodiment=self.emb)
            if vis_ok:
                print(f"[verify-thin] CONFIRMED HELD '{plan.target.label}' ({vis_reason}) -> keeping grasp!", flush=True)
                visual_confirmed_thin = True
                slipped = False
            else:
                print(f"[verify-thin] Confirmed empty air ({vis_reason}) -> releasing.", flush=True)
                slipped = True

        if slipped:
            self.c.open_gripper(effort_nm=1.0, secs=0.30)
            self._set_ui_holding(None, stage="plan")
            if return_home_on_fail:
                self.fast_home(table_z)
            return PickResult(
                ok=False,
                label=plan.target.label,
                strategy=cand.strategy,
                grip_width_mm=w_grip,
                grip_torque_nm=tau_grip,
                lift_width_mm=w_lift,
                lift_torque_nm=tau_lift,
                tip_force_n=tip_f,
                min_gap_mm=round(plan.min_gap_mm, 1),
                reason=f"slipped_on_lift: w={w_lift}mm tau={tau_lift}Nm",
                log_dir=str(out_dir),
            )

        # Zero-deadtime hook: capture 30 ms lifted frame & launch async background replanning BEFORE drop transit!
        if on_lifted_obs is not None:
            try:
                if obs_lifted is None:
                    obs_lifted = self.c.rgbd()
                on_lifted_obs(obs_lifted)
            except Exception:
                pass

        # 6. Fluid blended transit over drop box -> lower -> release -> (optional fast HOME or stay at box!)
        if self.fast_mode and hasattr(self.c, "move_traj"):
            self.c.move_traj(
                [np.degrees(plan.qh_drop).tolist(), np.degrees(plan.ql_drop).tolist()],
                max_speed_deg_s=self.transit_speed,
                blend_deg=11.0,
                tol_deg=2.6,
                timeout_s=18.0,
                use_cloud=False,
                floor_z=table_z,
            )
            self.c.open_gripper(effort_nm=1.0, secs=0.24)
            self._set_ui_holding(None, stage="done")
            if return_home_on_done:
                self.fast_home(table_z, via_q_deg=np.degrees(plan.qh_drop))
                time.sleep(0.14)
        else:
            self.c.move_joints(
                np.degrees(plan.qh_drop),
                max_speed_deg_s=self.transit_speed,
                timeout_s=15.0,
                use_cloud=False,
                tol_deg=2.8,
                floor_z=table_z,
            )
            self.c.move_joints(
                np.degrees(plan.ql_drop),
                max_speed_deg_s=34.0,
                timeout_s=10.0,
                use_cloud=False,
                tol_deg=2.5,
                floor_z=table_z,
            )
            self.c.open_gripper(effort_nm=1.0, secs=0.38)
            self._set_ui_holding(None, stage="done")
            self.c.move_joints(
                np.degrees(plan.qh_drop),
                max_speed_deg_s=44.0,
                timeout_s=10.0,
                use_cloud=False,
                tol_deg=3.0,
                floor_z=table_z,
            )
            if return_home_on_done:
                self.fast_home(table_z)
                time.sleep(0.25)

        return PickResult(
            ok=True,
            label=plan.target.label,
            strategy=cand.strategy,
            grip_width_mm=w_grip,
            grip_torque_nm=tau_grip,
            lift_width_mm=w_lift,
            lift_torque_nm=tau_lift,
            tip_force_n=tip_f,
            min_gap_mm=round(plan.min_gap_mm, 1),
            reason="done",
            log_dir=str(out_dir),
        )

    def pick_by_prompt(
        self,
        prompt: str,
        max_attempts: int = 2,
        drop_xy: list[float] | None = None,
        dry_run: bool = False,
    ) -> PickResult:
        slug = prompt.strip().lower().replace(" ", "_")
        last_res = PickResult(ok=False, label=prompt, reason="not_started")

        obs = self._grab_fresh_rgbd()
        pre = unproject_obs(obs)
        pts_base, _, _, rgb = pre
        home_table_coef, table_z = fit_table_plane(pts_base, embodiment=self.emb)
        white_box = detect_drop_bin(
            pts_base,
            rgb,
            table_z,
            obs=obs,
            bin_prompt=self.bin_prompt,
            table_coef=home_table_coef,
            embodiment=self.emb,
        )
        rim_z = white_box["rim_z"] if white_box is not None else 0.115

        objs = find_by_prompt(
            prompt,
            obs,
            table_z=table_z,
            exclude_box=white_box,
            precomputed=pre,
            table_coef=home_table_coef,
            embodiment=self.emb,
        )
        if not objs:
            return PickResult(ok=False, label=prompt, attempts=1, reason="not_found_outside_box")

        obj = objs[0]
        self._push_ui_viz(
            obs,
            objs,
            target_obj=obj,
            plan=None,
            table_coef=home_table_coef,
            white_box=white_box,
            stage="scan",
            note=f"segmented {len(objs)} obj(s)",
        )
        drop_pair = self._resolve_drop_pair(obs, table_z, white_box, drop_xy)

        failed_strategies: set[str] = set()
        for attempt in range(max_attempts):
            out_dir = self.log_root / f"{slug}_try{attempt + 1}"
            # Coarse-to-fine local close-up (32 cm above object, NO return to HOME!) on small/flat/edge
            # targets OR on any retry! Eliminates corner XYZ error while locking Z to full-desk HOME plane.
            used_closeup = False
            if not dry_run and (attempt > 0 or self._needs_closeup(obj)):
                relook = self._closeup_relook(
                    obj,
                    obs_hint=obs,
                    table_z=table_z,
                    white_box=white_box,
                    out_dir=out_dir,
                    prompt_override=prompt,
                    home_table_coef=home_table_coef,
                )
                if relook is not None:
                    obs, obj = relook
                    used_closeup = True

            t0 = time.time()
            plan = plan_pick_and_place(
                obj,
                obs=obs,
                table_z=table_z,
                rim_z=rim_z,
                drop_pair=drop_pair,
                attempt=attempt,
                bandit=self.bandit,
                used_closeup=used_closeup,
                embodiment=self.emb,
                avoid_strategies=failed_strategies if failed_strategies else None,
            )
            plan_ms = (time.time() - t0) * 1000.0
            if plan is None:
                last_res = PickResult(
                    ok=False, label=prompt, attempts=attempt + 1, plan_ms=round(plan_ms, 1), reason="no_collision_free_ik"
                )
                continue

            save_plan_overlay(plan, obs, out_dir / "00_plan_overlay.png")
            self._push_ui_viz(
                obs,
                [obj] if used_closeup else objs,
                target_obj=obj,
                plan=plan,
                table_coef=home_table_coef,
                white_box=white_box,
                stage="exec",
                note=f"'{prompt}' try {attempt + 1} · {len(plan.all_evaluated)} cands",
            )
            print(
                f"[pipeline] '{prompt}' try {attempt + 1}: {plan.candidate.strategy} "
                f"Q={plan.q_pred:+.3f} plan={plan_ms:.0f}ms pg={plan.candidate.pg.round(3).tolist()} gap={plan.min_gap_mm:.1f}mm",
                flush=True,
            )
            is_last = (attempt + 1) >= max_attempts
            snap_p = snapshot_object(obj, obs, home_table_coef)
            res = self.execute_plan(
                plan,
                out_dir=out_dir,
                dry_run=dry_run,
                return_home_on_fail=is_last,
                snap=snap_p,
                table_coef=home_table_coef,
            )
            res.attempts = attempt + 1
            res.plan_ms = round(plan_ms, 1)
            if not dry_run:
                self._record_rl_feedback(plan, res)
            (out_dir / "summary.json").write_text(json.dumps(asdict(res), indent=2) + "\n")
            if res.ok:
                return res
            failed_strategies.add(plan.candidate.strategy)
            print(f"[pipeline] '{prompt}' try {attempt + 1} failed: {res.reason}", flush=True)
            last_res = res

        if not dry_run:
            self.fast_home(table_z)
        return last_res

    def clear_table(
        self,
        extra_prompts: Iterable[str] = (
            "card",
            "name tag",
            "pen",
            "spoon",
            "screw",
            "tissue",
            "paper",
            "cloth",
            "pouch",
            "plastic container",
        ),
        max_items: int = 16,
        max_attempts_per_item: int = 2,
        drop_xy: list[float] | None = None,
        dry_run: bool = False,
    ) -> list[PickResult]:
        """Autonomously clear all reachable tabletop objects with No-HOME continuous IBVS, Push-Singulate & Visual Verify."""
        results: list[PickResult] = []
        skipped_xy: list[np.ndarray] = []
        pushed_xy: list[np.ndarray] = []
        active_prompts = list(extra_prompts)

        pending_queue: list[ObjectCluster] = []
        pending_verifications: list[tuple[PickSnapshot, GraspPlan | None, PickResult]] = []
        # Episodic spatial memory of failed grasp strategy families per tabletop spot (r <= 55 mm),
        # so re-queued items immediately switch to an alternative geometric strategy instead of repeating!
        failed_strat_by_spot: list[tuple[np.ndarray, set[str]]] = []
        at_box_after_drop = False
        overview_obs: dict | None = None
        prev_scan_objs: list[ObjectCluster] = []
        prev_scan_cam_pos: np.ndarray | None = None
        home_table_coef: np.ndarray | None = None
        table_z: float = -0.01
        white_box: dict | None = None
        rim_z: float = 0.115
        drop_pair: tuple[np.ndarray, np.ndarray] | None = self._drop_pair
        q_glance_deg: np.ndarray | None = None
        perc_ms: float = 0.0
        since_rescan: int = 0
        diag_dir = self.log_root / "diagnostics"
        scan_count: int = 0
        scan_metas: list[dict] = []
        ep_t0 = time.time()

        # Background thread pool for ZERO-DEADTIME overlapped perception + replanning while dropping!
        bg_pool = ThreadPoolExecutor(max_workers=1)
        bg_future: Future | None = None

        def _bg_prepare_next(
            next_obj: ObjectCluster,
            obs_lifted: dict,
            base_obs: dict,
            t_coef: np.ndarray,
            tz_val: float,
            rim_val: float,
            dp_val: tuple[np.ndarray, np.ndarray],
        ) -> tuple[ObjectCluster, dict, GraspPlan | None, str]:
            """Runs in parallel DURING the ~3 s drop transit: passive 2-view fusion / bump replacement + IK pre-plan!"""
            t_bg0 = time.time()
            upd_obj = next_obj
            note_bg = "preplanned"
            # 1. Check if the lifted wrist frame sees `next_obj` -> bump replacement OR passive 2-view 3D fusion!
            try:
                pts_l, uc_l, vc_l, rgb_l = unproject_obs(obs_lifted)
                not_arm_l = filter_arm_halo_mask(
                    pts_l,
                    q_deg=obs_lifted.get("q_deg"),
                    pad_m=self.emb.arm.self_filter_pad_m,
                    uv=(uc_l, vc_l),
                    embodiment=self.emb,
                )
                wx, wy = self.emb.workspace.x_bounds, self.emb.workspace.y_bounds
                in_ws = (
                    (pts_l[:, 0] > wx[0] + 0.015)
                    & (pts_l[:, 0] < wx[1])
                    & (pts_l[:, 1] > wy[0])
                    & (pts_l[:, 1] < wy[1])
                )
                z_ab = pts_l[:, 2] - plane_z(t_coef, pts_l[:, :2])
                r_xy = np.linalg.norm(pts_l[:, :2] - next_obj.ctr_xy, axis=1)
                r_lim = min(0.10, 0.60 * max(next_obj.w_wide_mm, next_obj.w_thin_mm) / 1000.0 + 0.028)
                sel = not_arm_l & in_ws & (r_xy < r_lim) & (z_ab > 0.008) & (z_ab < 0.28)
                if int(sel.sum()) >= 35:
                    p2 = pts_l[sel]
                    c2 = np.median(p2[:, :2], axis=0)
                    shift_mm = float(np.linalg.norm(c2 - next_obj.ctr_xy) * 1000.0)
                    if 7.0 <= shift_mm <= 42.0:
                        # Neighbor bumped! REPLACE cloud only if geometry matches (never jump onto rear shelf/neighbor!)
                        fresh = summarize_cluster(
                            p2,
                            table_z=tz_val,
                            label=next_obj.label,
                            source=next_obj.source,
                            rgb=rgb_l[sel],
                            uv=(uc_l[sel], vc_l[sel]),
                        )
                        fresh.local_tz = float(plane_z(t_coef, fresh.ctr_xy))
                        fresh.height_mm = max(0.0, float((fresh.top_z - fresh.local_tz) * 1000.0))
                        h_ok = fresh.height_mm <= max(next_obj.height_mm * 1.45, next_obj.height_mm + 14.0)
                        w_ok = fresh.w_wide_mm <= max(next_obj.w_wide_mm * 1.45, next_obj.w_wide_mm + 25.0)
                        if h_ok and w_ok:
                            upd_obj = fresh
                            note_bg = f"bump_updated(dxy={shift_mm:.1f}mm)"
                    elif shift_mm < 7.0:
                        # Stationary -> passive free 2-view 3D point-cloud fusion!
                        fr = fuse_multiview_clouds(next_obj, p2, t_coef, tz_val, align_icp=True)
                        if fr.ok:
                            upd_obj = fr.fused_obj
                            note_bg = f"passive_recon3d(+{fr.added_pts}pts)"
            except Exception:
                pass

            # 2. Pre-plan next pick starting directly from `qh_drop` while arm is still carrying previous item!
            obs_next = dict(base_obs)
            obs_next["q_deg"] = np.degrees(dp_val[0])
            pl_next = plan_pick_and_place(
                upd_obj,
                obs=obs_next,
                table_z=tz_val,
                rim_z=rim_val,
                drop_pair=dp_val,
                attempt=0,
                bandit=self.bandit,
                used_closeup=False,
                embodiment=self.emb,
            )
            dt_bg = (time.time() - t_bg0) * 1000.0
            return upd_obj, obs_next, pl_next, f"{note_bg}({dt_bg:.0f}ms)"

        def _verify_pending(
            obs_scan: dict,
            pre_scan: tuple,
            coef_scan: np.ndarray,
            partial_fov: bool = False,
        ) -> None:
            if not self.enable_visual_verify or not pending_verifications:
                pending_verifications.clear()
                return
            h_im, w_im = obs_scan["color"].shape[:2] if "color" in obs_scan else (720, 1280)
            still_waiting: list[tuple[PickSnapshot, GraspPlan | None, PickResult]] = []
            for snap, prev_plan, prev_res in pending_verifications:
                if partial_fov:
                    uv_s, zz_s = project_pts(
                        np.array([[snap.ctr_xy[0], snap.ctr_xy[1], snap.local_tz]]), obs_scan
                    )
                    if not (zz_s[0] > 0.10 and 30 <= uv_s[0, 0] <= w_im - 30 and 30 <= uv_s[0, 1] <= h_im - 30):
                        still_waiting.append((snap, prev_plan, prev_res))
                        continue
                cleared, v_reason = verify_object_cleared(
                    snap, obs_scan, coef_scan, precomputed=pre_scan, embodiment=self.emb
                )
                # Guard: if the gripper physically held a solid object (w >= 2.5 mm, |tau| >= 0.60 Nm) all the way
                # through lift AND the exact original spot (`r_check`) is empty, never let a bright neighbor inside
                # the +-13 cm `r_slide` neighborhood falsely override a solid tactile pick on a transparent item!
                solid_tactile = (
                    prev_res.lift_width_mm is not None
                    and float(prev_res.lift_width_mm) >= 2.5
                    and prev_res.lift_torque_nm is not None
                    and abs(float(prev_res.lift_torque_nm)) >= 0.60
                )
                if (not cleared) and solid_tactile and v_reason.startswith("slid_on_table"):
                    cleared = True
                    v_reason = f"cleared_tactile_spot_empty(w={prev_res.lift_width_mm}mm,tau={prev_res.lift_torque_nm}Nm)"
                if cleared:
                    print(f"[verify] '{snap.label}' confirmed cleared ({v_reason})", flush=True)
                else:
                    print(
                        f"[verify] FALSE PICK on '{snap.label}' ({v_reason}) -> correcting RL reward & re-queuing!",
                        flush=True,
                    )
                    prev_res.ok = False
                    prev_res.reason = f"visual_verify_failed:{v_reason}"
                    if prev_plan is not None:
                        failed_strat_by_spot.append((snap.ctr_xy.copy(), {prev_plan.candidate.strategy}))
                    if self.bandit is not None and prev_plan is not None and prev_plan.features is not None:
                        self.bandit.update(
                            prev_plan.features,
                            0.0,
                            meta={"label": snap.label, "strategy": prev_res.strategy, "ok": False, "visual_fix": True},
                        )
            pending_verifications.clear()
            pending_verifications.extend(still_waiting)

        try:
            for step in range(max_items):
                t_item0 = time.time()

                # 1. Refresh tabletop overview when queue is empty OR periodic rescan interval hit (catches bumped items!)
                need_rescan = (not pending_queue) or (not self.fast_mode) or (since_rescan >= self.rescan_every)
                if need_rescan:
                    if bg_future is not None:
                        try:
                            bg_future.result(timeout=0.5)
                        except Exception:
                            pass
                        bg_future = None
                    since_rescan = 0

                    used_glance = False
                    if at_box_after_drop and not dry_run:
                        via_q = None if drop_pair is None else np.degrees(drop_pair[0])
                        if self.fast_mode and q_glance_deg is not None and home_table_coef is not None:
                            # Fast ~55 deg overhead glance (NO HOME return!) -> 2.5x faster + 37 cm stereo baseline!
                            if via_q is not None and hasattr(self.c, "move_traj"):
                                rg_mv = self.c.move_traj(
                                    [via_q.tolist(), q_glance_deg.tolist()],
                                    max_speed_deg_s=self.transit_speed,
                                    blend_deg=11.0,
                                    tol_deg=1.0,
                                    use_cloud=False,
                                    floor_z=table_z,
                                )
                            else:
                                rg_mv = self.c.move_joints(
                                    q_glance_deg.tolist(),
                                    max_speed_deg_s=self.transit_speed,
                                    use_cloud=False,
                                    tol_deg=1.0,
                                    floor_z=table_z,
                                )
                            if rg_mv.get("ok"):
                                used_glance = True
                                time.sleep(0.12)
                                at_box_after_drop = False
                        if not used_glance:
                            self.fast_home(table_z, via_q_deg=via_q)
                            time.sleep(0.14)
                            at_box_after_drop = False

                    def _scan_current_view(is_glance: bool) -> tuple[dict, list[ObjectCluster], float]:
                        nonlocal home_table_coef, table_z, white_box, rim_z, drop_pair, active_prompts, scan_count
                        t_p0 = time.time()
                        obs_now = self._grab_fresh_rgbd()
                        pre_now = unproject_obs(obs_now)
                        pts_now, _, _, rgb_now = pre_now
                        if (not is_glance) or home_table_coef is None:
                            home_table_coef, table_z = fit_table_plane(pts_now, embodiment=self.emb)
                        if not is_glance:
                            # Fresh HOME scan: always re-locate the drop bin anywhere on the desk (any color/side)!
                            wb_now = detect_drop_bin(
                                pts_now,
                                rgb_now,
                                table_z,
                                obs=obs_now,
                                bin_prompt=self.bin_prompt,
                                table_coef=home_table_coef,
                                embodiment=self.emb,
                            )
                            if wb_now is not None:
                                white_box = wb_now
                                if drop_xy is None:
                                    drop_pair = self._resolve_drop_pair(obs_now, table_z, white_box, drop_xy)
                        else:
                            # During oblique partial-FOV overhead glance, lock the full HOME drop-box footprint
                            # so a skewed side view never drags `drop_xy` 3-4 cm toward the rim!
                            has_full_home_box = (
                                white_box is not None
                                and (float(white_box["hi"][0]) - float(white_box["lo"][0])) >= 0.11
                                and (float(white_box["hi"][1]) - float(white_box["lo"][1])) >= 0.11
                            )
                            if not has_full_home_box:
                                wb_now = detect_drop_bin(
                                    pts_now,
                                    rgb_now,
                                    table_z,
                                    obs=obs_now,
                                    bin_prompt=self.bin_prompt,
                                    table_coef=home_table_coef,
                                    embodiment=self.emb,
                                )
                                white_box = merge_white_box(white_box, wb_now)
                        rim_z = white_box["rim_z"] if white_box is not None else 0.115
                        _verify_pending(obs_now, pre_now, home_table_coef, partial_fov=is_glance)

                        seg_diag: dict = {}
                        geo_now = segment_tabletop_objects(
                            obs_now,
                            table_z=table_z,
                            exclude_box=white_box,
                            extra_prompts=(),
                            precomputed=pre_now,
                            embodiment=self.emb,
                            diag_out=seg_diag,
                        )
                        geo_now = [o for o in geo_now if all(np.linalg.norm(o.ctr_xy - s) > 0.032 for s in skipped_xy)]
                        objs_now = list(geo_now)
                        if not objs_now and active_prompts and not is_glance:
                            still_active = []
                            for p in active_prompts:
                                found_p = find_by_prompt(
                                    p,
                                    obs_now,
                                    table_z=table_z,
                                    exclude_box=white_box,
                                    min_pts=20 if p in ("screw", "bolt", "pen", "spoon") else 50,
                                    allow_flat=True,
                                    precomputed=pre_now,
                                    embodiment=self.emb,
                                )
                                found_p = [
                                    o
                                    for o in found_p
                                    if o.w_thin_mm <= 190.0 and all(np.linalg.norm(o.ctr_xy - s) > 0.032 for s in skipped_xy)
                                ]
                                if found_p:
                                    still_active.append(p)
                                    for o in found_p:
                                        if all(np.linalg.norm(o.ctr_xy - prev.ctr_xy) > 0.045 for prev in objs_now):
                                            objs_now.append(o)
                            active_prompts = still_active
                        scan_count += 1
                        tag = f"scan_{scan_count:02d}_{'glance' if is_glance else 'home'}"
                        try:
                            scan_metas.append(
                                save_scan_diagnostics(
                                    obs_now, objs_now, white_box, seg_diag, diag_dir, tag, embodiment=self.emb
                                )
                            )
                        except Exception:
                            pass
                        return obs_now, objs_now, (time.time() - t_p0) * 1000.0

                    overview_obs, objs, perc_ms = _scan_current_view(used_glance)

                    # Free 37 cm stereo cross-view 2-view 3D fusion for stationary objects seen from a different view!
                    cam_now = np.asarray(overview_obs.get("T_camera", np.eye(4))[:3, 3], dtype=np.float64)
                    if (
                        self.enable_recon3d
                        and objs
                        and prev_scan_objs
                        and prev_scan_cam_pos is not None
                        and float(np.linalg.norm(cam_now - prev_scan_cam_pos)) >= 0.15
                    ):
                        n_fused_free = 0
                        n_bumped = 0
                        fused_objs: list[ObjectCluster] = []
                        for o_now in objs:
                            # Match against closest previous object
                            best_prev = min(prev_scan_objs, key=lambda op: float(np.linalg.norm(op.ctr_xy - o_now.ctr_xy)))
                            d_mm = float(np.linalg.norm(best_prev.ctr_xy - o_now.ctr_xy) * 1000.0)
                            if d_mm <= 18.0 and max(o_now.height_mm, best_prev.height_mm) >= 22.0:
                                fr = fuse_multiview_clouds(best_prev, o_now.pts, home_table_coef, table_z, align_icp=True)
                                if fr.ok:
                                    fused_objs.append(fr.fused_obj)
                                    n_fused_free += 1
                                    continue
                            elif 18.0 < d_mm <= 85.0:
                                n_bumped += 1
                            fused_objs.append(o_now)
                        objs = fused_objs
                        if used_glance:
                            print(
                                f"[glance] Fast overhead rescan (NO HOME, {perc_ms:.0f}ms): {len(objs)} objs "
                                f"(free_2view_fused={n_fused_free}, bumped_updated={n_bumped})",
                                flush=True,
                            )

                    # If fast glance reports 0 objects, do ONE final full-desk HOME confirmation for 100% 5-corner recall!
                    if not objs and used_glance and not dry_run:
                        self.fast_home(table_z)
                        time.sleep(0.14)
                        used_glance = False
                        overview_obs, objs, perc_ms = _scan_current_view(False)

                    if not objs:
                        print(f"[pipeline] Tabletop visually verified CLEAR after {len(results)} items (perc={perc_ms:.0f}ms).", flush=True)
                        break

                    prev_scan_objs = list(objs)
                    prev_scan_cam_pos = np.asarray(overview_obs.get("T_camera", np.eye(4))[:3, 3], dtype=np.float64)
                    drop_pair = self._resolve_drop_pair(overview_obs, table_z, white_box, drop_xy)
                    if q_glance_deg is None and drop_pair is not None:
                        q_glance_deg = self._solve_fast_glance_deg(drop_pair, overview_obs, table_z)
                    pending_queue = list(objs)
                    self._push_ui_viz(
                        overview_obs,
                        pending_queue,
                        target_obj=pending_queue[0],
                        plan=None,
                        table_coef=home_table_coef,
                        white_box=white_box,
                        stage="scan",
                        note=f"{'glance' if used_glance else 'scan'}: {len(pending_queue)} queued",
                    )

                obj = pending_queue.pop(0)
                obs = overview_obs
                snap = snapshot_object(obj, overview_obs, home_table_coef)
                will_rescan_after = (since_rescan + 1) >= self.rescan_every
                # Stay over drop box (`qh_drop`) whenever another pick or fast overhead glance follows -> ZERO mid-run HOME trips!
                stay_at_box = (
                    self.fast_mode
                    and (not dry_run)
                    and ((step + 1) < max_items)
                    and (drop_pair is not None)
                    and (len(pending_queue) > 0 or q_glance_deg is not None)
                )
                has_more = stay_at_box and (len(pending_queue) > 0) and (not will_rescan_after)
                picked = False
                last_res = PickResult(ok=False, label=obj.label, reason="no_plan")
                last_plan: GraspPlan | None = None

                # Consume any zero-deadtime async pre-plan that finished IN PARALLEL during the previous drop!
                preplanned_ready: GraspPlan | None = None
                preplanned_obs: dict | None = None
                if bg_future is not None:
                    try:
                        bg_obj, bg_obs, bg_pl, bg_note = bg_future.result(timeout=6.0)
                        bg_future = None
                        if bg_pl is not None and float(np.linalg.norm(bg_obj.ctr_xy - obj.ctr_xy)) < 0.045:
                            obj = bg_obj
                            preplanned_obs = bg_obs
                            preplanned_ready = bg_pl
                            print(f"[async] Zero-deadtime pre-plan ready for '{obj.label}': {bg_note}", flush=True)
                    except Exception as e:
                        print(f"[async] Background pre-plan skipped ({e})", flush=True)
                        bg_future = None

                # Seed per-item retry avoidance from episodic spatial memory (within 55 mm of this object)
                item_failed_strats: set[str] = set()
                for fxy, fset in failed_strat_by_spot:
                    if float(np.linalg.norm(obj.ctr_xy - fxy)) <= 0.055:
                        item_failed_strats.update(fset)

                for attempt in range(max_attempts_per_item):
                    out_dir = self.log_root / f"item_{step + 1:02d}_{obj.label.replace(' ', '_')}_try{attempt + 1}"
                    used_closeup = False
                    via_q_exec: np.ndarray | None = None
                    plan: GraspPlan | None = None
                    plan_ms: float = 0.0

                    if attempt == 0 and preplanned_ready is not None and preplanned_obs is not None and at_box_after_drop and drop_pair is not None:
                        # Instant 0-ms handoff from background planner!
                        obs = preplanned_obs
                        plan = preplanned_ready
                        via_q_exec = np.degrees(drop_pair[0])
                        at_box_after_drop = False
                    else:
                        # Geometry-triggered active multi-view 3D reconstruction (ONLY for tall/occluded/hollow objects!)
                        recon_dec = needs_multiview_recon(obj, obs) if (self.enable_recon3d and not dry_run and attempt == 0) else None
                        if recon_dec is not None and recon_dec.needed and obj.source != "recon3d":
                            via_q = np.degrees(drop_pair[0]) if (at_box_after_drop and drop_pair is not None) else None
                            rr = reconstruct_object_active(
                                self.c,
                                obj,
                                obs_v1=obs,
                                table_coef=home_table_coef,
                                table_z=table_z,
                                embodiment=self.emb,
                                transit_speed_deg_s=self.transit_speed,
                                via_q_deg=via_q,
                                exclude_box=white_box,
                            )
                            if rr.ok and rr.obs_v2 is not None:
                                obs, obj = rr.obs_v2, rr.fused_obj
                                used_closeup = True
                                at_box_after_drop = False
                                self._push_ui_viz(
                                    obs,
                                    [obj] + pending_queue,
                                    target_obj=obj,
                                    plan=None,
                                    table_coef=home_table_coef,
                                    white_box=white_box,
                                    stage="ibvs",
                                    note=f"3D Recon ({recon_dec.reason}) {rr.reason}",
                                )
                                print(
                                    f"[recon3d] Active 2-view fusion on '{obj.label}' ({recon_dec.reason}): "
                                    f"{rr.reason} ({rr.elapsed_ms:.0f}ms)",
                                    flush=True,
                                )

                        # Run close-up IBVS ONLY when needed (flat/skinny/border objects OR retries) and not already reconstructed!
                        if (not used_closeup) and (not dry_run) and (attempt > 0 or self._needs_closeup(obj, obs=overview_obs)):
                            via_q = np.degrees(drop_pair[0]) if (at_box_after_drop and drop_pair is not None) else None
                            if self.fast_mode and attempt == 0 and obj.source != "sam3":
                                ibvs_r = run_hover_ibvs(
                                    self.c,
                                    obj,
                                    table_coef=home_table_coef,
                                    table_z=table_z,
                                    obs_hint=overview_obs,
                                    embodiment=self.emb,
                                    max_steps=1,
                                    transit_speed_deg_s=self.transit_speed,
                                    via_q_deg=via_q,
                                )
                                if ibvs_r.ok and ibvs_r.obs is not None and ibvs_r.refined_obj is not None:
                                    # ONLY fuse HOME + IBVS if target is genuinely tall (>=35 mm) AND shift <=10 mm;
                                    # otherwise keep the crisp close-up IBVS cloud directly (never smear shifted/specular HOME noise!).
                                    obs = ibvs_r.obs
                                    if ibvs_r.dxy_mm <= 10.0 and ibvs_r.refined_obj.height_mm >= 35.0:
                                        fr_ibvs = fuse_multiview_clouds(obj, ibvs_r.refined_obj.pts, home_table_coef, table_z)
                                        obj = fr_ibvs.fused_obj if fr_ibvs.ok else ibvs_r.refined_obj
                                    else:
                                        obj = ibvs_r.refined_obj
                                    used_closeup = True
                                    at_box_after_drop = False
                                    self._push_ui_viz(
                                        obs,
                                        [obj] + pending_queue,
                                        target_obj=obj,
                                        plan=None,
                                        table_coef=home_table_coef,
                                        white_box=white_box,
                                        stage="ibvs",
                                        ibvs_info={"dxy_mm": round(ibvs_r.dxy_mm, 1), "steps": ibvs_r.steps, "ctr_xy": obj.ctr_xy.round(4).tolist()},
                                        note=f"IBVS refined dxy={ibvs_r.dxy_mm:.1f}mm",
                                    )
                                    print(
                                        f"[IBVS] hover refine ({ibvs_r.steps} step, {ibvs_r.elapsed_ms:.0f}ms, no HOME): "
                                        f"dxy={ibvs_r.dxy_mm:.1f}mm dims={obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}x{obj.height_mm:.1f}mm",
                                        flush=True,
                                    )
                            if not used_closeup and (attempt > 0 or obj.source in ("sam3", "sam3_obj")):
                                relook = self._closeup_relook(
                                    obj,
                                    obs_hint=obs,
                                    table_z=table_z,
                                    white_box=white_box,
                                    out_dir=out_dir,
                                    prompt_override=obj.label if obj.source == "sam3" else None,
                                    home_table_coef=home_table_coef,
                                )
                                if relook is not None:
                                    obs, obj = relook
                                    used_closeup = True
                                    at_box_after_drop = False
                                elif attempt > 0:
                                    break
                        elif (not used_closeup) and (not dry_run) and at_box_after_drop and drop_pair is not None:
                            # Direct No-HOME blended fly-out from drop box (`ql_drop -> qh_drop -> qp`)!
                            via_q_exec = np.degrees(drop_pair[0])
                            obs = dict(overview_obs)
                            obs["q_deg"] = via_q_exec
                            at_box_after_drop = False

                        # Always refresh `snap` whenever close-up / IBVS / 2-view recon updated `(obs, obj)` so
                        # `[verify-thin]` & post-drop verify check the EXACT refined target (never stale pre-IBVS height/XY!).
                        if used_closeup and home_table_coef is not None:
                            snap = snapshot_object(obj, obs, home_table_coef)

                        t0 = time.time()
                        plan = plan_pick_and_place(
                            obj,
                            obs=obs,
                            table_z=table_z,
                            rim_z=rim_z,
                            drop_pair=drop_pair,
                            attempt=attempt,
                            bandit=self.bandit,
                            used_closeup=used_closeup,
                            embodiment=self.emb,
                            avoid_strategies=item_failed_strats if item_failed_strats else None,
                        )
                        plan_ms = (time.time() - t0) * 1000.0
                    if plan is None:
                        print(f"[pipeline] item #{step + 1} '{obj.label}' try {attempt + 1}: no plan ({plan_ms:.0f}ms)", flush=True)
                        # Direction B: Push-to-Singulate when tight clutter/wall blocks every collision-free grasp!
                        can_push = (
                            self.enable_push_singulate
                            and not dry_run
                            and all(np.linalg.norm(obj.ctr_xy - pxy) > 0.055 for pxy in pushed_xy)
                        )
                        if can_push:
                            p_plan = plan_push_singulate(
                                obj, obs=obs, table_z=table_z, exclude_box=white_box, embodiment=self.emb
                            )
                            if p_plan is not None:
                                self._push_ui_viz(
                                    obs,
                                    [obj] + pending_queue,
                                    target_obj=obj,
                                    plan=None,
                                    table_coef=home_table_coef,
                                    white_box=white_box,
                                    stage="push",
                                    push_plan=p_plan,
                                    note=f"Push-to-Singulate {p_plan.stroke_mm:.0f}mm",
                                )
                                print(
                                    f"[push] Singulating blocked cluster '{obj.label}' -> "
                                    f"dir={p_plan.direction_xy.round(2).tolist()} stroke={p_plan.stroke_mm:.0f}mm",
                                    flush=True,
                                )
                                rp = execute_push_singulate(
                                    self.c, p_plan, table_z=table_z, transit_speed_deg_s=self.transit_speed
                                )
                                pushed_xy.append(obj.ctr_xy.copy())
                                pending_queue.clear()  # force immediate re-scan of singulated objects!
                                at_box_after_drop = False
                                last_res = PickResult(
                                    ok=False,
                                    label=obj.label,
                                    strategy="push_singulate",
                                    attempts=attempt + 1,
                                    plan_ms=round(plan_ms, 1),
                                    reason=f"singulated:{rp}",
                                )
                                break
                        last_res = PickResult(
                            ok=False, label=obj.label, attempts=attempt + 1, plan_ms=round(plan_ms, 1), reason="no_collision_free_ik"
                        )
                        continue

                    save_plan_overlay(plan, obs, out_dir / "00_plan_overlay.png")
                    self._push_ui_viz(
                        obs,
                        [obj] if used_closeup else ([obj] + pending_queue),
                        target_obj=obj,
                        plan=plan,
                        table_coef=home_table_coef,
                        white_box=white_box,
                        stage="exec",
                        note=f"#{step + 1} {obj.label} · {len(plan.all_evaluated)} cands",
                    )
                    print(
                        f"[pipeline] item #{step + 1} '{obj.label}' ({obj.source}, "
                        f"{obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}x{obj.height_mm:.1f}mm) -> "
                        f"{plan.candidate.strategy} Q={plan.q_pred:+.3f} perc={perc_ms:.0f}ms plan={plan_ms:.0f}ms gap={plan.min_gap_mm:.1f}mm",
                        flush=True,
                    )
                    # Schedule overlapped background pre-planning for next queued item DURING our ~3 s drop transit!
                    def _on_lifted(obs_l: dict) -> None:
                        nonlocal bg_future
                        if (
                            self.enable_async_replan
                            and has_more
                            and pending_queue
                            and drop_pair is not None
                            and not self._needs_closeup(pending_queue[0])
                            and not (
                                self.enable_recon3d
                                and pending_queue[0].source != "recon3d"
                                and needs_multiview_recon(pending_queue[0], overview_obs).needed
                            )
                        ):
                            bg_future = bg_pool.submit(
                                _bg_prepare_next,
                                pending_queue[0],
                                obs_l,
                                overview_obs,
                                home_table_coef,
                                table_z,
                                rim_z,
                                drop_pair,
                            )

                    is_last = (attempt + 1) >= max_attempts_per_item
                    res = self.execute_plan(
                        plan,
                        out_dir=out_dir,
                        dry_run=dry_run,
                        return_home_on_fail=is_last,
                        return_home_on_done=not stay_at_box,
                        via_q_deg=via_q_exec,
                        snap=snap,
                        table_coef=home_table_coef,
                        on_lifted_obs=_on_lifted if not dry_run else None,
                    )
                    res.attempts = attempt + 1
                    res.plan_ms = round(plan_ms, 1)
                    if not dry_run:
                        self._record_rl_feedback(plan, res)
                    (out_dir / "summary.json").write_text(json.dumps(asdict(res), indent=2) + "\n")
                    last_res = res
                    last_plan = plan
                    if res.ok:
                        cyc_s = time.time() - t_item0
                        print(
                            f"[pipeline] item #{step + 1} '{obj.label}' OK in {cyc_s:.1f}s! "
                            f"w={res.grip_width_mm}->{res.lift_width_mm}mm tau={res.lift_torque_nm}Nm |F|={res.tip_force_n}N",
                            flush=True,
                        )
                        picked = True
                        since_rescan += 1
                        at_box_after_drop = stay_at_box
                        if not dry_run:
                            pending_verifications.append((snap, last_plan, res))
                        break
                    item_failed_strats.add(plan.candidate.strategy)
                    failed_strat_by_spot.append((obj.ctr_xy.copy(), {plan.candidate.strategy}))
                    print(f"[pipeline] retry {attempt + 1} failed: {res.reason}", flush=True)

                # Direction B: Flush-Flat Scoop fallback if normal pinch failed on ultra-flat rigid object (<= 6.5 mm)!
                if (
                    not picked
                    and not dry_run
                    and self.enable_flat_scoop
                    and obj.height_mm <= 6.5
                    and last_res.strategy != "push_singulate"
                ):
                    print(f"[scoop] Trying bevel-tilt micro-scoop on ultra-flat '{obj.label}' (h={obj.height_mm:.1f}mm)...", flush=True)
                    rs = plan_and_execute_flat_scoop(
                        self.c,
                        obj,
                        obs=obs,
                        table_z=table_z,
                        drop_pair=drop_pair,
                        embodiment=self.emb,
                        snap=snap,
                        table_coef=home_table_coef,
                    )
                    if rs.get("ok"):
                        last_res.ok = True
                        last_res.strategy = "flat_scoop"
                        last_res.lift_width_mm = rs.get("width_mm")
                        last_res.lift_torque_nm = rs.get("torque_nm")
                        last_res.reason = "scoop_done"
                        picked = True
                        at_box_after_drop = False
                        pending_verifications.append((snap, None, last_res))
                        print(f"[scoop] '{obj.label}' OK! w={rs.get('width_mm')}mm", flush=True)

                if last_res.strategy != "push_singulate":
                    results.append(last_res)
                if not picked and not dry_run and last_res.strategy != "push_singulate":
                    # Any failed pick may have nudged this object or neighbors -> NEVER act on stale queue!
                    pending_queue.clear()
                    self.fast_home(table_z)
                    at_box_after_drop = False
                if (not picked and last_res.strategy != "push_singulate") or dry_run:
                    skipped_xy.append(obj.ctr_xy.copy())
        finally:
            bg_pool.shutdown(wait=False)

        # Final return HOME + final visual verification of last batch
        if not dry_run and at_box_after_drop:
            via_q = None if drop_pair is None else np.degrees(drop_pair[0])
            self.fast_home(table_z, via_q_deg=via_q)
            time.sleep(0.14)
        final_obs = self._grab_fresh_rgbd()
        pre_final = unproject_obs(final_obs)
        if not dry_run and pending_verifications and home_table_coef is not None:
            _verify_pending(final_obs, pre_final, home_table_coef)
        Image.fromarray(final_obs["color"]).save(self.log_root / "99_final_home.png")
        # Save final HOME diagnostic segmentation (shows any leftover or rejected items for post-run RL tuning!)
        try:
            final_diag: dict = {}
            final_objs = segment_tabletop_objects(
                final_obs,
                table_z=table_z,
                exclude_box=white_box,
                extra_prompts=(),
                precomputed=pre_final,
                embodiment=self.emb,
                diag_out=final_diag,
            )
            final_meta = save_scan_diagnostics(
                final_obs, final_objs, white_box, final_diag, diag_dir, "scan_99_final_home", embodiment=self.emb
            )
            scan_metas.append(final_meta)
        except Exception:
            pass
        # Write structured episode report linking every scan, rejection, and pick result for `scripts/tune_after_run.py`
        try:
            ep_report = {
                "log_root": str(self.log_root),
                "elapsed_s": round(time.time() - ep_t0, 1),
                "n_items": len(results),
                "n_ok": sum(1 for r in results if r.ok),
                "success_rate": round(sum(1 for r in results if r.ok) / max(1, len(results)), 3),
                "scans": scan_metas,
                "results": [asdict(r) for r in results],
            }
            (self.log_root / "episode_report.json").write_text(json.dumps(ep_report, indent=2) + "\n")
        except Exception:
            pass
        return results

    def watch_and_clear(
        self,
        extra_prompts: Iterable[str] = (
            "card",
            "name tag",
            "pen",
            "spoon",
            "screw",
            "tissue",
            "paper",
            "cloth",
            "pouch",
            "plastic container",
        ),
        max_attempts_per_item: int = 2,
        drop_xy: list[float] | None = None,
        poll_interval_s: float = 0.40,
        settle_frames: int = 2,
        max_waves: int = 0,
        dry_run: bool = False,
    ) -> list[PickResult]:
        """Human-in-the-loop continuous tabletop clearing mode (`--watch`).

        Parks safely at HOME, watches the tabletop at ~2.5 Hz (zero GPU calls while idle),
        strictly holds motionless while a human hand/arm is moving or intruding in the workspace,
        waits for the scene to settle (~0.8 s still), then autonomously clears every new item
        into the drop box and resumes watching.
        """
        base_root = Path(self.log_root)
        base_root.mkdir(parents=True, exist_ok=True)
        all_results: list[PickResult] = []
        wave_idx = 0

        if not dry_run:
            self.fast_home()
            self.c.open_gripper(effort_nm=1.0, secs=0.35)
            time.sleep(0.20)

        def _build_watch_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict | None]:
            ref_obs = self._grab_fresh_rgbd()
            h_im, w_im = ref_obs["color"].shape[:2]
            pts, u, v, rgb = unproject_obs(ref_obs)
            t_coef, tz = fit_table_plane(pts, embodiment=self.emb)
            wb = detect_drop_bin(
                pts,
                rgb,
                tz,
                obs=ref_obs,
                bin_prompt=self.bin_prompt,
                table_coef=t_coef,
                embodiment=self.emb,
            )
            # Build 2D workspace-only ROI mask (excludes background behind desk, drop box, and wrist fingers!)
            roi = np.zeros((h_im, w_im), dtype=bool)
            wx = self.emb.arm.workspace_x
            wy = self.emb.arm.workspace_y
            in_ws = (
                (pts[:, 0] >= wx[0])
                & (pts[:, 0] <= wx[1])
                & (pts[:, 1] >= wy[0])
                & (pts[:, 1] <= wy[1])
                & (np.abs(pts[:, 2] - plane_z(t_coef, pts[:, :2])) <= 0.12)
            )
            if wb is not None:
                in_ws &= ~(
                    (pts[:, 0] >= wb["lo"][0] - 0.03)
                    & (pts[:, 0] <= wb["hi"][0] + 0.03)
                    & (pts[:, 1] >= wb["lo"][1] - 0.03)
                    & (pts[:, 1] <= wb["hi"][1] + 0.03)
                )
            u_i = np.clip(np.round(u[in_ws]).astype(np.int32), 0, w_im - 1)
            v_i = np.clip(np.round(v[in_ws]).astype(np.int32), 0, h_im - 1)
            roi[v_i, u_i] = True
            # Keep clean interior tabletop pixels (avoid bottom wrist finger corners)
            roi[int(h_im * 0.78) :, :] = False
            if int(roi.sum()) < 2000:
                roi[int(h_im * 0.30) : int(h_im * 0.78), int(w_im * 0.12) : int(w_im * 0.85)] = True
            return ref_obs["color"].astype(np.float32), roi, t_coef, tz, wb

        ref_rgb, roi_mask, t_coef, tz, wb = _build_watch_reference()
        roi_n = max(1, int(roi_mask.sum()))
        # Border strip of the ROI detects a human arm entering from the side/front of the desk
        h_im, w_im = roi_mask.shape
        border_strip = np.zeros_like(roi_mask)
        border_strip[:, : int(w_im * 0.09)] = True
        border_strip[:, int(w_im * 0.91) :] = True
        border_strip[int(h_im * 0.70) : int(h_im * 0.78), :] = True
        border_roi = roi_mask & border_strip
        border_n = max(1, int(border_roi.sum()))

        prev_rgb = ref_rgb.copy()
        steady_count = 0
        was_waiting_hand = False
        last_periodic_check = time.time()

        print(
            f"[watch] Continuous mode ACTIVE at HOME (table_z={tz:.3f}m, ROI={roi_n}px). "
            f"Drop items on the table anytime — arm holds still while hand is present!",
            flush=True,
        )
        # First check immediately in case items are ALREADY sitting on the table!
        need_initial_scan = True

        try:
            while max_waves <= 0 or wave_idx < max_waves:
                obs_cur = self._grab_fresh_rgbd()
                cur_rgb = obs_cur["color"].astype(np.float32)

                # 1. Exposure-compensated consecutive-frame motion inside tabletop ROI
                # (subtracts global median AE/fluorescent flicker so room light jitter never false-triggers!)
                d_mot_raw = cur_rgb - prev_rgb
                d_mot_med = np.median(d_mot_raw[roi_mask], axis=0)
                mot_diff = np.mean(np.abs(d_mot_raw - d_mot_med), axis=2)
                mot_mean = float(mot_diff[roi_mask].mean())
                mot_frac = float((mot_diff[roi_mask] > 18.0).sum()) / roi_n

                # 2. Exposure-compensated difference vs empty-table reference (catches new objects or stationary hand)
                d_bg_raw = cur_rgb - ref_rgb
                d_bg_med = np.median(d_bg_raw[roi_mask], axis=0)
                bg_diff = np.mean(np.abs(d_bg_raw - d_bg_med), axis=2)
                bg_changed = bg_diff > 22.0
                bg_frac = float(bg_changed[roi_mask].sum()) / roi_n
                border_frac = float(bg_changed[border_roi].sum()) / border_n

                # 3. 3D tall-intrusion guard (hand/forearm hovering > 165 mm above table inside workspace!)
                tall_hand = False
                if bg_frac > 0.030 or mot_frac > 0.020:
                    pts_c, _, _, _ = unproject_obs(obs_cur)
                    wx, wy = self.emb.arm.workspace_x, self.emb.arm.workspace_y
                    in_ws_c = (
                        (pts_c[:, 0] >= wx[0])
                        & (pts_c[:, 0] <= wx[1])
                        & (pts_c[:, 1] >= wy[0])
                        & (pts_c[:, 1] <= wy[1])
                    )
                    if wb is not None:
                        in_ws_c &= ~(
                            (pts_c[:, 0] >= wb["lo"][0] - 0.04)
                            & (pts_c[:, 0] <= wb["hi"][0] + 0.04)
                            & (pts_c[:, 1] >= wb["lo"][1] - 0.04)
                            & (pts_c[:, 1] <= wb["hi"][1] + 0.04)
                        )
                    if in_ws_c.any():
                        dz_c = pts_c[in_ws_c, 2] - plane_z(t_coef, pts_c[in_ws_c, :2])
                        tall_hand = int((dz_c > 0.165).sum()) >= 220

                prev_rgb = cur_rgb
                # Only real active motion or 3D tall-hand intrusion holds the arm — NEVER static `border_frac`
                # vs a possibly non-empty initial `ref_rgb` (which would deadlock once the initial table is cleared!).
                hand_present = bool(mot_mean > 5.0 or mot_frac > 0.025 or tall_hand)

                if hand_present:
                    steady_count = 0
                    if not was_waiting_hand:
                        print(
                            f"[watch] Hand/motion detected (mot={mot_mean:.1f}, frac={mot_frac:.3f}, tall={tall_hand}) "
                            f"-> holding at HOME until clear...",
                            flush=True,
                        )
                        was_waiting_hand = True
                    self._push_ui_viz(
                        obs_cur,
                        [],
                        table_coef=t_coef,
                        white_box=wb,
                        stage="watch",
                        note="Hand/motion detected · waiting to settle...",
                    )
                    time.sleep(poll_interval_s)
                    continue

                if was_waiting_hand:
                    print("[watch] Hand cleared — verifying scene stability...", flush=True)
                    was_waiting_hand = False

                periodic_due = (time.time() - last_periodic_check) >= 14.0
                if need_initial_scan or bg_frac >= 0.0022 or periodic_due:
                    steady_count += 1
                    if steady_count < settle_frames and not need_initial_scan:
                        time.sleep(poll_interval_s)
                        continue
                    need_initial_scan = False
                    steady_count = 0
                    last_periodic_check = time.time()

                    # Quick pre-check before launching a full wave so periodic checks on an empty desk are silent
                    pre_chk = unproject_obs(obs_cur)
                    objs_chk = segment_tabletop_objects(
                        obs_cur,
                        table_z=tz,
                        exclude_box=wb,
                        extra_prompts=tuple(extra_prompts) if bg_frac >= 0.0022 else (),
                        precomputed=pre_chk,
                        embodiment=self.emb,
                    )
                    if not objs_chk:
                        # Drift-adapt empty reference gently when desk is verified completely clear & still
                        if bg_frac < 0.04:
                            ref_rgb = 0.7 * ref_rgb + 0.3 * cur_rgb
                        self._push_ui_viz(
                            obs_cur,
                            [],
                            table_coef=t_coef,
                            white_box=wb,
                            stage="watch",
                            note=f"Watching desk · cleared {sum(1 for r in all_results if r.ok)} total",
                        )
                        time.sleep(poll_interval_s)
                        continue

                    wave_idx += 1
                    print(
                        f"\n[watch] === Wave #{wave_idx}: detected {len(objs_chk)} new item(s) "
                        f"(bg_chg={bg_frac * 100:.1f}%) -> clearing! ===",
                        flush=True,
                    )
                    self.log_root = base_root / f"wave_{wave_idx:03d}"
                    self.log_root.mkdir(parents=True, exist_ok=True)
                    wave_res = self.clear_table(
                        extra_prompts=extra_prompts,
                        max_items=16,
                        max_attempts_per_item=max_attempts_per_item,
                        drop_xy=drop_xy,
                        dry_run=dry_run,
                    )
                    all_results.extend(wave_res)
                    n_ok_w = sum(1 for r in wave_res if r.ok)
                    n_ok_tot = sum(1 for r in all_results if r.ok)
                    print(
                        f"[watch] === Wave #{wave_idx} finished: {n_ok_w}/{len(wave_res)} picked "
                        f"(total cleared={n_ok_tot}). Returning to watch at HOME! ===",
                        flush=True,
                    )
                    if not dry_run:
                        time.sleep(0.25)
                    # Refresh `ref_rgb` to the freshly cleared empty desk (only if no tall hand is hovering!)
                    post_obs = self._grab_fresh_rgbd()
                    post_rgb = post_obs["color"].astype(np.float32)
                    pts_p, _, _, _ = unproject_obs(post_obs)
                    wx_p, wy_p = self.emb.arm.workspace_x, self.emb.arm.workspace_y
                    in_ws_p = (pts_p[:, 0] >= wx_p[0]) & (pts_p[:, 0] <= wx_p[1]) & (pts_p[:, 1] >= wy_p[0]) & (pts_p[:, 1] <= wy_p[1])
                    if wb is not None:
                        in_ws_p &= ~((pts_p[:, 0] >= wb["lo"][0] - 0.04) & (pts_p[:, 0] <= wb["hi"][0] + 0.04) & (pts_p[:, 1] >= wb["lo"][1] - 0.04) & (pts_p[:, 1] <= wb["hi"][1] + 0.04))
                    tall_post = bool(in_ws_p.any() and int(((pts_p[in_ws_p, 2] - plane_z(t_coef, pts_p[in_ws_p, :2])) > 0.165).sum()) >= 220)
                    if not tall_post:
                        ref_rgb = post_rgb.copy()
                    prev_rgb = post_rgb
                    last_periodic_check = time.time()
                    self._push_ui_viz(
                        post_obs,
                        [],
                        table_coef=t_coef,
                        white_box=wb,
                        stage="watch",
                        note=f"Desk clear! Total picked: {n_ok_tot} · drop more anytime",
                    )
                else:
                    time.sleep(poll_interval_s)
        except KeyboardInterrupt:
            print(
                f"\n[watch] Stopped by user after {wave_idx} wave(s), "
                f"{sum(1 for r in all_results if r.ok)}/{len(all_results)} total picked.",
                flush=True,
            )
            if not dry_run:
                try:
                    self.fast_home(tz)
                except Exception:
                    pass
        finally:
            self.log_root = base_root
        return all_results
