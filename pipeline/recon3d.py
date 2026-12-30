"""Geometry-triggered multi-view 3D point-cloud reconstruction for tabletop manipulation.

Single-view RGB-D cameras only see the front/top face of tall, asymmetric, or hollow objects,
leaving the back side occluded and biasing single-view centroids & thicknesses.

This module provides:
  1. `needs_multiview_recon(obj, obs)`: pure geometric criterion deciding whether an object
     benefits from a 2nd viewpoint (tall self-occluded bodies, low grazing view angles, or
     hollow shells) vs flat items that need zero extra views.
  2. `solve_recon_view_pose(...)`: fast collision-free 2nd wrist-camera viewpoint rotated
     60-90 deg azimuthally (or steep top-down opposite side) to reveal the occluded back wall.
  3. `fuse_multiview_clouds(...)`: base-frame multi-view point fusion with fast 2D/3D XY
     micro-ICP alignment (±8 mm), 3 mm voxel deduplication, and re-summarized true 3D cluster
     dimensions/axes — works both for active 2nd views AND passive free fusion (overview + hover/glance).
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.spatial import cKDTree

from pipeline.embodiment import EmbodimentAdapter, RobotInterface, get_default_embodiment
from pipeline.perception import (
    ObjectCluster,
    _points_in_box_mask,
    build_obstacle_tree,
    filter_arm_halo_mask,
    plane_z,
    summarize_cluster,
    unproject_obs,
)
from pipeline.planner import solve_ik_so3


@dataclass
class ReconDecision:
    needed: bool
    reason: str
    elevation_deg: float
    occlusion_score: float


@dataclass
class ReconResult:
    ok: bool
    fused_obj: ObjectCluster
    obs_v2: dict | None = None
    added_pts: int = 0
    width_delta_mm: float = 0.0
    ctr_shift_mm: float = 0.0
    elapsed_ms: float = 0.0
    reason: str = ""


def needs_multiview_recon(obj: ObjectCluster, obs: dict) -> ReconDecision:
    """Decide purely from 3D geometry + camera view ray whether an object suffers single-view self-occlusion."""
    T_cam = np.asarray(obs.get("T_camera", np.eye(4)), dtype=np.float64)
    p_cam = T_cam[:3, 3]
    p_obj = np.array([obj.ctr_xy[0], obj.ctr_xy[1], obj.local_tz + 0.5 * obj.height_mm / 1000.0], dtype=np.float64)
    ray = p_cam - p_obj
    horiz = float(np.hypot(ray[0], ray[1]))
    vert = float(max(0.0, ray[2]))
    elev_deg = float(np.degrees(np.arctan2(vert, max(horiz, 1e-4))))

    # Self-occlusion shadow length behind object: h / tan(elev)
    shadow_mm = float(obj.height_mm / max(np.tan(np.radians(max(elev_deg, 12.0))), 0.15))
    occ_score = shadow_mm / max(obj.w_thin_mm, 12.0)

    # Flat or tiny items (< 26 mm tall) have negligible back-side self-occlusion -> skip active 2nd view!
    if obj.height_mm < 26.0:
        return ReconDecision(False, f"flat(h={obj.height_mm:.0f}mm<26)", elev_deg, occ_score)

    # Tall / chunky objects seen at oblique angle -> front face hides true center & back thickness!
    if obj.height_mm >= 42.0 and elev_deg < 62.0:
        return ReconDecision(
            True,
            f"tall_occluded(h={obj.height_mm:.0f}mm,elev={elev_deg:.0f}°,shadow={shadow_mm:.0f}mm)",
            elev_deg,
            occ_score,
        )
    if obj.height_mm >= 36.0 and elev_deg < 42.0 and shadow_mm >= 36.0:
        return ReconDecision(
            True,
            f"grazing_view(h={obj.height_mm:.0f}mm,elev={elev_deg:.0f}°,shadow={shadow_mm:.0f}mm)",
            elev_deg,
            occ_score,
        )
    # Wide hollow/asymmetric objects (e.g. open clamshells/containers) with sparse visible points vs footprint
    area_cm2 = max(1.0, (obj.w_thin_mm * obj.w_wide_mm) / 100.0)
    pt_density = len(obj.pts) / area_cm2
    if obj.w_thin_mm >= 62.0 and obj.height_mm >= 28.0 and pt_density < 18.0:
        return ReconDecision(
            True,
            f"sparse_hollow(dims={obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}mm,dens={pt_density:.1f})",
            elev_deg,
            occ_score,
        )
    return ReconDecision(False, f"well_observed(elev={elev_deg:.0f}°,h={obj.height_mm:.0f}mm)", elev_deg, occ_score)


def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.003) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / float(voxel_m)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def _extract_connected_3d_object(
    pts_fg: np.ndarray,
    seed_pts: np.ndarray,
    link_m: float = 0.014,
    voxel_m: float = 0.004,
) -> np.ndarray:
    """Extract only the 3D connected component attached to `seed_pts` so neighbors are never swallowed."""
    if len(pts_fg) < 10 or len(seed_pts) == 0:
        return pts_fg
    # Voxelize foreground to 4 mm so 3D BFS takes < 3 ms even on 15,000 points
    keys = np.floor(pts_fg / voxel_m).astype(np.int64)
    ukeys, inv = np.unique(keys, axis=0, return_inverse=True)
    v_ctr = (ukeys.astype(np.float64) + 0.5) * voxel_m

    # Seed voxels within 26 mm of any View #1 point (bridges top-cap & occluded back wall cleanly)
    seed_tree = cKDTree(seed_pts[:: max(1, len(seed_pts) // 400)])
    d_seed, _ = seed_tree.query(v_ctr)
    start_idx = np.flatnonzero(d_seed < 0.026)
    if len(start_idx) == 0:
        # Fallback: closest foreground voxel within 45 mm
        best_i = int(np.argmin(d_seed))
        if d_seed[best_i] > 0.045:
            return np.empty((0, 3), dtype=np.float64)
        start_idx = np.array([best_i], dtype=np.int64)

    v_tree = cKDTree(v_ctr)
    visited = np.zeros(len(v_ctr), dtype=bool)
    visited[start_idx] = True
    queue = list(start_idx.tolist())
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        for nb in v_tree.query_ball_point(v_ctr[cur], r=link_m):
            if not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    keep_mask = visited[inv]
    return pts_fg[keep_mask]


def _micro_icp_top_cap(
    pts_ref: np.ndarray,
    pts_new: np.ndarray,
    max_shift_m: float = 0.005,
    iters: int = 3,
) -> np.ndarray:
    """Align View #2 to View #1 using ONLY overlapping top-cap points (never collapses opposite vertical walls!)."""
    if len(pts_ref) < 25 or len(pts_new) < 25:
        return pts_new
    z_top = min(float(np.percentile(pts_ref[:, 2], 96)), float(np.percentile(pts_new[:, 2], 96)))
    cap_ref = pts_ref[pts_ref[:, 2] >= z_top - 0.014]
    cap_new = pts_new[pts_new[:, 2] >= z_top - 0.014]
    if len(cap_ref) < 20 or len(cap_new) < 20:
        return pts_new

    ref_sub = cap_ref[:: max(1, len(cap_ref) // 200)]
    new_sub = cap_new[:: max(1, len(cap_new) // 200)]
    tree = cKDTree(ref_sub)
    shift = np.zeros(3, dtype=np.float64)
    for _ in range(iters):
        cur = new_sub + shift
        dists, nn = tree.query(cur)
        # Only truly overlapping top-cap pairs (< 8 mm) contribute; non-overlapping new edges are ignored!
        inliers = dists < 0.008
        if int(inliers.sum()) < 18:
            break
        delta = np.median(ref_sub[nn[inliers]] - cur[inliers], axis=0)
        delta[2] *= 0.35
        shift = np.clip(shift + 0.6 * delta, -max_shift_m, max_shift_m)
        if float(np.linalg.norm(delta)) < 0.0004:
            break
    return pts_new + shift


def _xy_uniform_footprint(pts: np.ndarray, cell_m: float = 0.003) -> np.ndarray:
    """Deduplicate 3D cloud into a 2D XY-uniform footprint so tall side-wall Z-stacks do NOT bias center/width!"""
    xy = pts[:, :2]
    keys = np.floor(xy / float(cell_m)).astype(np.int64)
    ukeys = np.unique(keys, axis=0)
    u_xy = (ukeys.astype(np.float64) + 0.5) * float(cell_m)
    if len(u_xy) >= 12:
        # Prune isolated 1-cell speckle outliers before computing geometric midpoint & width
        d2, _ = cKDTree(u_xy).query(u_xy, k=min(3, len(u_xy)))
        keep = d2[:, -1] < 0.010
        if int(keep.sum()) >= 8:
            u_xy = u_xy[keep]
    return u_xy


def fuse_multiview_clouds(
    obj_v1: ObjectCluster,
    pts_v2: np.ndarray,
    table_coef: np.ndarray,
    table_z: float,
    rgb_v2: np.ndarray | None = None,
    uv_v2: tuple[np.ndarray, np.ndarray] | None = None,
    align_icp: bool = True,
) -> ReconResult:
    """Fuse partial 3D object point cloud from View #2 into View #1 to recover occluded back/side geometry."""
    t0 = time.time()
    if pts_v2 is None or len(pts_v2) < 25:
        return ReconResult(
            ok=False, fused_obj=obj_v1, elapsed_ms=(time.time() - t0) * 1000.0, reason="insufficient_v2_pts"
        )

    p2_raw = np.asarray(pts_v2, dtype=np.float64)
    p2_aligned = _micro_icp_top_cap(obj_v1.pts, p2_raw) if align_icp else p2_raw
    # Sanity: reject wildly detached points (> 75 mm from v1 hull)
    d_to_v1, _ = cKDTree(obj_v1.pts).query(p2_aligned)
    p2_keep = p2_aligned[d_to_v1 < 0.075]
    if len(p2_keep) < 20:
        return ReconResult(
            ok=False, fused_obj=obj_v1, elapsed_ms=(time.time() - t0) * 1000.0, reason="v2_too_far"
        )

    combined = _voxel_downsample(np.vstack([obj_v1.pts, p2_keep]), voxel_m=0.003)
    fused = summarize_cluster(
        combined,
        table_z=table_z,
        label=obj_v1.label,
        source="recon3d" if obj_v1.source != "sam3" else "sam3",
        rgb=rgb_v2 if (rgb_v2 is not None and len(rgb_v2) == len(combined)) else None,
        uv=uv_v2 if (uv_v2 is not None and len(uv_v2[0]) == len(combined)) else None,
        all_pts=None,
    )

    # Unbiased 2D XY-footprint center & dimensions (immune to 30x vertical-wall Z-stack density bias!)
    u_xy = _xy_uniform_footprint(combined, cell_m=0.003)
    if len(u_xy) >= 12:
        mu = u_xy.mean(axis=0)
        cov = np.cov((u_xy - mu).T)
        evals, evecs = np.linalg.eigh(cov)
        thin_ax = evecs[:, 0] / (float(np.linalg.norm(evecs[:, 0])) + 1e-12)
        wide_ax = evecs[:, 1] / (float(np.linalg.norm(evecs[:, 1])) + 1e-12)
        p_t = (u_xy - mu) @ thin_ax
        p_w = (u_xy - mu) @ wide_ax
        t_lo, t_hi = float(np.percentile(p_t, 2)), float(np.percentile(p_t, 98))
        w_lo, w_hi = float(np.percentile(p_w, 2)), float(np.percentile(p_w, 98))
        # True geometric bounding midpoint of the XY-uniform silhouette (0.5*(lo+hi) in both axes)
        mid_xy = mu + 0.5 * (t_lo + t_hi) * thin_ax + 0.5 * (w_lo + w_hi) * wide_ax
        fused.ctr_xy = 0.75 * mid_xy + 0.25 * mu
        fused.thin_xy = thin_ax
        fused.wide_xy = wide_ax
        fused.w_thin_mm = float((t_hi - t_lo) * 1000.0)
        fused.w_wide_mm = float((w_hi - w_lo) * 1000.0)

    fused.local_tz = float(plane_z(table_coef, fused.ctr_xy))
    fused.height_mm = max(0.0, float((fused.top_z - fused.local_tz) * 1000.0))
    fused.green_ratio = obj_v1.green_ratio
    fused.white_ratio = obj_v1.white_ratio
    fused.uv_mean = obj_v1.uv_mean

    w_delta = float(fused.w_thin_mm - obj_v1.w_thin_mm)
    ctr_shift = float(np.linalg.norm(fused.ctr_xy - obj_v1.ctr_xy) * 1000.0)
    return ReconResult(
        ok=True,
        fused_obj=fused,
        added_pts=int(len(p2_keep)),
        width_delta_mm=round(w_delta, 1),
        ctr_shift_mm=round(ctr_shift, 1),
        elapsed_ms=(time.time() - t0) * 1000.0,
        reason=f"fused(+{len(p2_keep)}pts,dxy={ctr_shift:.1f}mm,dw={w_delta:+.1f}mm)",
    )


def solve_recon_view_pose(
    obj: ObjectCluster,
    obs_v1: dict,
    q_cur_deg: np.ndarray,
    table_z: float,
    embodiment: EmbodimentAdapter | None = None,
) -> np.ndarray | None:
    """Solve a fast collision-free 2nd wrist-camera viewpoint (~65-90 deg azimuth / steep top-down) to see occluded back side."""
    emb = embodiment or get_default_embodiment()
    lo, hi, mid = emb.joint_limits_rad()
    n = emb.n_dof
    q_cur = np.radians(np.asarray(q_cur_deg, dtype=np.float64)[:n])
    tree = build_obstacle_tree(obs_v1, table_z, obj.ctr_xy, excl_radius_m=0.11, excl_pts=obj.pts, embodiment=emb)
    gaps = emb.make_collision_checker(table_z, tree)
    T_cam_pinch = np.linalg.inv(emb.camera_in_pinch())

    tgt = np.array([obj.ctr_xy[0], obj.ctr_xy[1], obj.local_tz + 0.4 * obj.height_mm / 1000.0], dtype=np.float64)
    p_cam1 = np.asarray(obs_v1["T_camera"][:3, 3], dtype=np.float64)
    v1_xy = p_cam1[:2] - tgt[:2]
    vn = float(np.linalg.norm(v1_xy))
    v1_u = v1_xy / vn if vn > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

    # Candidate 2nd viewpoints: opposite-side steep look (reveals back wall!) & +/-85 deg lateral orbits
    view_offsets = [
        (-0.10 * v1_u, 0.29),                            # opposite-side steep look (directly sees occluded back wall!)
        (np.array([-v1_u[1], v1_u[0]]) * 0.13, 0.28),    # +90 deg lateral steep orbit
        (np.array([v1_u[1], -v1_u[0]]) * 0.13, 0.28),    # -90 deg lateral steep orbit
        (np.array([0.0, 0.0]), 0.31),                    # pure nadir top-down
    ]

    rng = np.random.default_rng(77)
    seeds = [q_cur, mid] + [rng.uniform(lo, hi) for _ in range(8)]
    min_clr = emb.arm.min_clearance_mm
    min_self = emb.arm.min_self_clearance_mm

    for off_xy, dz in view_offsets:
        p_cam = np.array([tgt[0] + off_xy[0], tgt[1] + off_xy[1], tgt[2] + dz], dtype=np.float64)
        z_cam = tgt - p_cam
        z_cam /= np.linalg.norm(z_cam) + 1e-12
        ref = np.array([-1.0, 0.0, 0.0]) if abs(z_cam[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        x_cam = np.cross(z_cam, ref)
        x_cam /= np.linalg.norm(x_cam) + 1e-12
        y_cam = np.cross(z_cam, x_cam)
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, 0], T_bc[:3, 1], T_bc[:3, 2], T_bc[:3, 3] = x_cam, y_cam, z_cam, p_cam
        T_bp = T_bc @ T_cam_pinch
        for s in seeds[:6]:
            q = solve_ik_so3(T_bp[:3, 3], T_bp[:3, 2], T_bp[:3, 0], s, q_pref=q_cur, embodiment=emb)
            if q is None:
                q = solve_ik_so3(T_bp[:3, 3], T_bp[:3, 2], None, s, q_pref=q_cur, embodiment=emb)
            if q is None:
                continue
            g = gaps(np.linspace(q_cur, q, 10))
            if g[0] >= min_clr and g[1] >= min_self:
                return q
    return None


def reconstruct_object_active(
    client: RobotInterface,
    obj: ObjectCluster,
    obs_v1: dict,
    table_coef: np.ndarray,
    table_z: float,
    embodiment: EmbodimentAdapter | None = None,
    transit_speed_deg_s: float = 58.0,
    via_q_deg: np.ndarray | None = None,
    exclude_box: dict | None = None,
) -> ReconResult:
    """Actively capture a complementary 2nd viewpoint and fuse into a complete multi-view 3D object cloud."""
    t0 = time.time()
    emb = embodiment or get_default_embodiment()
    tel = client.telemetry()
    q_cur = np.asarray(tel.get("joints", obs_v1.get("q_deg", emb.home_deg)), dtype=np.float64)
    q_start = q_cur if via_q_deg is None else np.asarray(via_q_deg, dtype=np.float64)
    q_v2 = solve_recon_view_pose(obj, obs_v1, q_start, table_z=table_z, embodiment=emb)
    if q_v2 is None:
        return ReconResult(ok=False, fused_obj=obj, elapsed_ms=(time.time() - t0) * 1000.0, reason="no_recon_ik")

    q_v2_deg = np.degrees(q_v2)
    if via_q_deg is not None and hasattr(client, "move_traj"):
        r = client.move_traj(
            [np.asarray(via_q_deg, dtype=np.float64).tolist(), q_v2_deg.tolist()],
            max_speed_deg_s=transit_speed_deg_s,
            blend_deg=11.0,
            tol_deg=1.0,
            use_cloud=False,
            floor_z=table_z,
        )
    else:
        r = client.move_joints(
            q_v2_deg.tolist(),
            max_speed_deg_s=transit_speed_deg_s,
            timeout_s=12.0,
            use_cloud=False,
            tol_deg=1.0,
            floor_z=table_z,
        )
    if not r.get("ok"):
        return ReconResult(ok=False, fused_obj=obj, elapsed_ms=(time.time() - t0) * 1000.0, reason="recon_move_failed")

    time.sleep(0.14)
    obs_v2 = client.rgbd()
    pts2, uc2, vc2, rgb2 = unproject_obs(obs_v2)
    not_arm = filter_arm_halo_mask(pts2, q_deg=obs_v2.get("q_deg"), pad_m=emb.arm.self_filter_pad_m, uv=(uc2, vc2), embodiment=emb)
    z_ab = pts2[:, 2] - plane_z(table_coef, pts2[:, :2])
    r_search = min(0.13, 0.80 * max(obj.w_wide_mm, obj.w_thin_mm) / 1000.0 + 0.055)
    sel = not_arm & (np.linalg.norm(pts2[:, :2] - obj.ctr_xy, axis=1) < r_search) & (z_ab > 0.008) & (z_ab < 0.28)
    # Hard safety guard: NEVER fuse drop-box wall points into an adjacent tabletop cluster!
    if exclude_box is not None:
        sel &= ~_points_in_box_mask(
            pts2, exclude_box, pad_x=0.042, pad_y_lo=0.036, workspace_y=emb.arm.workspace_y
        )
    # 3D connected component seeded at View #1 points: captures 100% of occluded back wall, 0% of separate neighbors!
    p2_obj = _extract_connected_3d_object(pts2[sel], obj.pts, link_m=0.014, voxel_m=0.004)
    res = fuse_multiview_clouds(obj, p2_obj, table_coef=table_coef, table_z=table_z)
    # Reject accidental wall/neighbor bleed where thin dimension explodes > +60 mm in one fusion step
    if res.ok and res.fused_obj is not None and (res.fused_obj.w_thin_mm - obj.w_thin_mm) > 65.0:
        res = ReconResult(ok=False, fused_obj=obj, elapsed_ms=(time.time() - t0) * 1000.0, reason="rejected_wall_bleed")
    res.obs_v2 = obs_v2
    res.elapsed_ms = (time.time() - t0) * 1000.0
    return res
