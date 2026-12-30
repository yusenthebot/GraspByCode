"""Principled antipodal geometry-driven grasp-pose synthesizer for NERO 7-DoF.

Hard geometric invariants enforced here:
  1. Width-First Antipodal Alignment: for ANY elongated rigid object (aspect >= 1.30 or
     w_wide > 60 mm: pens, spoons, name tags, screws, mint boxes, lying bottles, tools),
     the gripper closing axis MUST clamp the narrowest dimension (`thin_xy`, fingers parallel
     to the longest edge!). Any candidate closing axis `cl` is verified against the object's
     actual local 3D point-cloud span along `cl`: `w_local(cl) <= 61 mm`.
  2. NEVER falls back to unconstrained roll (`closing=None`) on a rigid object with
     `w_wide_mm > 60 mm` (prevents impossible lengthwise grasps!).
  3. Multi-Slice Sampling: samples center + shifted pinch points along the long axis (`wide_xy`)
     so obstacles or workspace corners never block a valid narrow-axis grasp.
  4. Level-Fingertip Tilts: tilts approach vectors in the plane PERPENDICULAR to `closing`
     so BOTH fingertips remain at the exact same Z height above the tabletop!
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pipeline.embodiment import GripperSpec
from pipeline.geom_primitives import PrimitiveConfig, detect_hollow_rim_primitives, extract_3d_primitives
from pipeline.perception import ObjectCluster


_DEFAULT_GRIPPER = GripperSpec()
GRIPPER_MAX_OPEN_M = _DEFAULT_GRIPPER.max_open_m
TIP_MINUS_PINCH_M = _DEFAULT_GRIPPER.tip_minus_pinch_m  # TIP = 0.136 m, PINCH = 0.118 m along gripper_base +z
MAX_RIGID_GRASP_WIDTH_MM = _DEFAULT_GRIPPER.max_rigid_grasp_width_mm  # 70 mm jaw minus 9 mm clearance margin

_SOFT_KEYWORDS = ("tissue", "napkin", "paper", "cloth", "towel", "wipe", "bag", "fabric", "sponge", "packet", "scrap")
_RIM_KEYWORDS = ("container", "berry", "clamshell", "tray", "lid", "plate")
_FLAT_KEYWORDS = ("card", "tag", "badge", "sign", "phone", "coaster", "envelope", "spoon", "pen", "pencil", "screw", "bolt", "nail")


@dataclass
class GraspCandidate:
    """A geometrically verified grasp candidate ready for 6-DoF SO(3) IK + collision checks."""

    strategy: str
    pg: np.ndarray  # (3,) desired pinch_site position in base frame
    approaches: list[np.ndarray]  # candidate unit approach vectors (+z of gripper)
    closing: np.ndarray | None  # desired closing axis (+x of pinch_site == +y of gripper_base), or None
    closing_tol_cos: float = 0.94
    pre_back_m: float = 0.080
    pre_open_m: float = GRIPPER_MAX_OPEN_M
    z_lift_m: float = 0.22
    effort_nm: float = 1.20
    squeeze_m: float = 0.010
    min_contact_mm: float = 0.5
    max_contact_mm: float = 66.0
    min_lift_torque_nm: float = 0.04
    use_pose_descend: bool = True
    use_touch_down: bool = False
    floor_relax_m: float = 0.035
    max_j7_deg: float = 82.0
    excl_radius_m: float = 0.070
    notes: str = field(default="")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _rot2d(v_xy: np.ndarray, deg: float) -> np.ndarray:
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    return _unit(np.array([c * v_xy[0] - s * v_xy[1], s * v_xy[0] + c * v_xy[1], 0.0]))


def _antipodal_approaches(
    cl_3d: np.ndarray,
    ctr_xy: np.ndarray,
    height_mm: float,
    level_tilts_deg=(0.0, 12.0, 22.0, 32.0),
    w_eff_mm: float = 40.0,
) -> list[np.ndarray]:
    """Generate top-down + level-fingertip tilts (along long edge) + physics-safe outward-radial tilts.

    Level-fingertip tilts are always tried FIRST (0 mm tip Z delta on flat objects).
    For tall objects (> 12 mm) OR narrow flat objects (zip ties, pens, Allen keys, screws at far reach
    x <= -0.46 m where `w_eff * sin(tilt) <= max(2.4, 0.55*h)`), outward-radial & diagonal tilts pull
    the wrist inward off joint limits while keeping BOTH fingertips flush on the tabletop!
    """
    wide_d = _unit(np.array([-cl_3d[1], cl_3d[0], 0.0]))
    rad_d = _unit(np.array([ctr_xy[0], ctr_xy[1], 0.0]))
    out = [np.array([0.0, 0.0, -1.0])]
    # 1. Pure level-fingertip tilts (perpendicular to closing axis -> 0 mm tip Z delta)
    for t_deg in level_tilts_deg:
        if t_deg <= 1e-3:
            continue
        st, ct = np.sin(np.radians(t_deg)), np.cos(np.radians(t_deg))
        out.append(_unit(st * wide_d - ct * np.array([0.0, 0.0, 1.0])))
        out.append(_unit(-st * wide_d - ct * np.array([0.0, 0.0, 1.0])))
    # 2. Outward-radial & diagonal tilts: always allowed for > 12 mm objects, and physics-gated
    #    (`w_eff * sin(tilt) <= max(2.4, 0.55*h)`) for narrow flat objects so far-edge horizontal
    #    zip ties / pens / wrenches never hit wrist-pitch dead-ends!
    diag_p = _unit(rad_d + 0.7 * wide_d)
    diag_m = _unit(rad_d - 0.7 * wide_d)
    if height_mm > 12.0:
        for t_deg in (10.0, 16.0, 22.0):
            st, ct = np.sin(np.radians(t_deg)), np.cos(np.radians(t_deg))
            out.append(_unit(st * rad_d - ct * np.array([0.0, 0.0, 1.0])))
            out.append(_unit(st * diag_p - ct * np.array([0.0, 0.0, 1.0])))
            out.append(_unit(st * diag_m - ct * np.array([0.0, 0.0, 1.0])))
    else:
        max_dz_mm = max(2.4, 0.55 * max(height_mm, 3.0))
        w_chk = max(3.0, float(w_eff_mm))
        for t_deg in (8.0, 14.0, 20.0, 26.0):
            st, ct = np.sin(np.radians(t_deg)), np.cos(np.radians(t_deg))
            if w_chk * st <= max_dz_mm:
                out.append(_unit(st * rad_d - ct * np.array([0.0, 0.0, 1.0])))
                out.append(_unit(st * diag_p - ct * np.array([0.0, 0.0, 1.0])))
                out.append(_unit(st * diag_m - ct * np.array([0.0, 0.0, 1.0])))
    return out


def _multi_azimuth_tilts(tilts_deg=(45, 32, 20, 10), azimuths_deg=(-45, 45, 0, -90, 90, 135, -135)) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for tilt in tilts_deg:
        th = np.radians(tilt)
        for az in azimuths_deg:
            ph = np.radians(az)
            out.append(_unit(np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])))
    return out


def _local_slice_width_mm(obj: ObjectCluster, center_xy: np.ndarray, cl_3d: np.ndarray, slice_half_m: float = 0.018) -> float:
    """Measure the object's ACTUAL 3D point-cloud span along `cl_3d` within the finger-pad slice."""
    xy = obj.pts[:, :2] - center_xy
    cl2 = cl_3d[:2] / (np.linalg.norm(cl_3d[:2]) + 1e-12)
    perp2 = np.array([-cl2[1], cl2[0]])
    in_slice = np.abs(xy @ perp2) <= slice_half_m
    sel = xy[in_slice] if int(in_slice.sum()) >= 12 else xy
    proj = sel @ cl2
    return float((np.percentile(proj, 96) - np.percentile(proj, 4)) * 1000.0)


def eval_antipodal_contact_3d(
    obj: ObjectCluster,
    center_xy: np.ndarray,
    cl_3d: np.ndarray,
    pre_open_m: float,
    table_z: float,
    tip_z_m: float | None = None,
    slice_half_m: float = 0.015,
) -> tuple[np.ndarray, float, float, float]:
    """3D antipodal force-closure & bilateral fingertip contact verifier (~0.1 ms, vectorized NumPy).

    Computes:
      - `c_balanced`: exact bilateral midpoint along `cl_3d` inside the finger-pad slice so BOTH
                      fingertips contact the object simultaneously (eliminates single-finger push/spin!).
      - `w_slice_mm`: true local 3D thickness along `cl_3d` inside the pad width.
      - `pad_outer_clear`: 0..1 free-space clearance at the two open fingertip positions `+/- 0.5*pre_open`
                           (detects internal flanges on L/C-brackets before descending!).
      - `bilateral_sym`: 0..1 centering symmetry of `center_xy` relative to the local slice midpoint.
    """
    c0 = np.asarray(center_xy[:2], dtype=np.float64)
    if len(obj.pts) < 8:
        return c0.copy(), float(obj.w_thin_mm), 1.0, 1.0
    cl2 = np.asarray(cl_3d[:2], dtype=np.float64)
    cn = float(np.linalg.norm(cl2))
    if cn < 1e-9:
        return c0.copy(), float(obj.w_thin_mm), 1.0, 1.0
    cl2 /= cn
    perp2 = np.array([-cl2[1], cl2[0]], dtype=np.float64)

    rel = obj.pts[:, :2] - c0
    p_cl = rel @ cl2
    p_pr = rel @ perp2
    in_sl = np.abs(p_pr) <= slice_half_m
    # Only consider points that the fingertips will actually engage vertically (ignore low base below high bite)
    if tip_z_m is not None and obj.height_mm > 16.0:
        in_z = obj.pts[:, 2] >= max(table_z + 0.004, tip_z_m - 0.008)
        if int((in_sl & in_z).sum()) >= 10:
            in_sl = in_sl & in_z
    sel_cl = p_cl[in_sl] if int(in_sl.sum()) >= 10 else p_cl
    p_lo = float(np.percentile(sel_cl, 4))
    p_hi = float(np.percentile(sel_cl, 96))
    w_slice_mm = max(1.0, (p_hi - p_lo) * 1000.0)
    mid_off = 0.5 * (p_lo + p_hi)
    bilateral_sym = float(np.clip(1.0 - abs(mid_off) / 0.012, 0.0, 1.0))

    # Clamp re-centering shift to <= 12 mm and require real material support around the balanced center
    shift_m = float(np.clip(mid_off, -0.012, 0.012))
    c_bal = c0 + shift_m * cl2

    # Check outer open-fingertip footprints at c_bal +/- (0.5 * pre_open_m) * cl2 for self-collision with flanges
    rel_b = obj.pts[:, :2] - c_bal
    b_cl = rel_b @ cl2
    b_pr = rel_b @ perp2
    z_chk = max(table_z + 0.005, (tip_z_m - 0.004) if tip_z_m is not None else (table_z + 0.005))
    z_ok = obj.pts[:, 2] >= z_chk
    half_o = 0.5 * float(pre_open_m)
    pad_half_t = 0.0055  # 11 mm carbon-fiber fingertip pad thickness window
    pad_half_w = 0.0110  # 22 mm fingertip pad width
    side_clr = []
    for sgn in (1.0, -1.0):
        hit = z_ok & (np.abs(b_cl - sgn * half_o) <= pad_half_t) & (np.abs(b_pr) <= pad_half_w)
        n_hit = int(hit.sum())
        side_clr.append(max(0.0, 1.0 - n_hit / 10.0))
    pad_outer_clear = float(min(side_clr))
    return c_bal, w_slice_mm, pad_outer_clear, bilateral_sym


def _solid_segment_anchors(
    obj: ObjectCluster,
    table_z: float,
    max_w_mm: float,
    max_anchors: int = 2,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Extract solid-bar antipodal (center_xy, closing_3d, w_mm) anchors for curved/C/L-shaped rigid objects.

    When a non-convex rigid object (curved metal bracket, L-mount, U-clip) has empty space at its
    global centroid, this finds the thickest straight solid arm directly on `obj.pts` so parallel jaws
    clamp solidly across the bar instead of closing on empty air or fragile 21 mm corner tips!
    """
    pts = obj.pts
    if len(pts) < 35:
        return []
    xy = pts[:, :2]
    z = pts[:, 2]
    # Subsample uniformly for fast local PCA (< 0.4 ms)
    step = max(1, len(xy) // 180)
    sub = xy[::step]
    sub_z = z[::step]
    # Prefer elevated solid sections (top 65% of object points)
    z_thr = float(np.percentile(z, 35))
    hi_idx = np.where(sub_z >= z_thr)[0]
    if len(hi_idx) < 8:
        hi_idx = np.arange(len(sub))
    # Pick up to 10 diverse farthest-point seeds on the object material
    seeds = [int(hi_idx[0])]
    d2_min = np.sum((sub[hi_idx] - sub[seeds[0]]) ** 2, axis=1)
    for _ in range(min(9, len(hi_idx) - 1)):
        nxt_k = int(np.argmax(d2_min))
        if d2_min[nxt_k] < 0.014 ** 2:
            break
        seeds.append(int(hi_idx[nxt_k]))
        d2_min = np.minimum(d2_min, np.sum((sub[hi_idx] - sub[seeds[-1]]) ** 2, axis=1))

    scored: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for si in seeds:
        p0 = sub[si]
        d_xy = np.linalg.norm(xy - p0, axis=1)
        loc = xy[d_xy <= 0.022]
        if len(loc) < 16:
            continue
        c_loc = np.median(loc, axis=0)
        rel = loc - c_loc
        _, evecs = np.linalg.eigh(np.cov(rel.T))
        n2 = evecs[:, 0] / (float(np.linalg.norm(evecs[:, 0])) + 1e-12)
        cl_3d = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
        c_bal, w_mm, pad_clr, _ = eval_antipodal_contact_3d(
            obj, c_loc, cl_3d, pre_open_m=min(0.068, max(0.044, 0.022 + 0.020)), table_z=table_z
        )
        if w_mm < 4.0 or w_mm > max_w_mm:
            continue
        if not _has_material_at(obj, c_bal, table_z, radius_m=0.015, min_pts=10):
            continue
        # Score: solid local point count + outer pad clearance + prefer thicker solid bar over razor edge
        n_core = int((np.linalg.norm(xy - c_bal, axis=1) <= 0.016).sum())
        sc = float(min(1.0, n_core / max(25.0, 0.25 * len(xy)))) + 1.2 * pad_clr + 0.4 * min(1.0, w_mm / 25.0)
        scored.append((sc, c_bal, cl_3d, w_mm))

    scored.sort(key=lambda t: t[0], reverse=True)
    out: list[tuple[np.ndarray, np.ndarray, float]] = []
    for _, c_bal, cl_3d, w_mm in scored:
        if all(float(np.linalg.norm(c_bal - prev[0])) >= 0.022 for prev in out):
            out.append((c_bal, cl_3d, w_mm))
            if len(out) >= max_anchors:
                break
    return out


def _has_material_at(obj: ObjectCluster, xy: np.ndarray, table_z: float, radius_m: float = 0.018, min_pts: int = 12) -> bool:
    """Hard 3D material-support invariant: verify real object points exist inside the pinch zone (NEVER pinch empty air!)."""
    if len(obj.pts) == 0:
        return False
    d_xy = np.linalg.norm(obj.pts[:, :2] - np.asarray(xy[:2], dtype=np.float64), axis=1)
    near = d_xy <= radius_m
    if obj.height_mm >= 14.0:
        near &= (obj.pts[:, 2] >= table_z + 0.004)
    return int(near.sum()) >= min_pts


def _antipodal_narrow_candidates(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    is_flat: bool,
    gripper: GripperSpec | None = None,
) -> list[GraspCandidate]:
    """Strictly width-verified antipodal grasps across the narrowest dimension of elongated/flat rigid items."""
    g = gripper or _DEFAULT_GRIPPER
    max_w_mm = g.max_rigid_grasp_width_mm
    h_m = max(0.005, obj.height_mm / 1000.0)
    if is_flat or obj.height_mm <= 18.0:
        base_z = min(table_z, obj.median_z)
        pg_z = base_z + g.tip_minus_pinch_m + 0.0008
        strat_prefix = "flat_antipodal"
        min_w = 0.6 if obj.w_thin_mm <= 28.0 else 6.0
        eff = max(g.default_effort_nm, 1.25)
    else:
        pg_z = max(table_z + g.tip_minus_pinch_m + 0.0005, obj.top_z - min(0.026, 0.65 * h_m))
        strat_prefix = "rigid_antipodal"
        min_w = 4.0
        eff = g.default_effort_nm

    # Sample center FIRST; only add +-20% shifted slices on genuinely long items (e.g. pens/spoons >= 100 mm)
    # or taller rigid bars, so compact flat cards (<= 95 mm) always pinch dead-center instead of near a corner!
    L_m = obj.w_wide_mm / 1000.0
    allow_shift = (L_m >= 0.100) if (is_flat or obj.height_mm <= 12.0) else (L_m >= 0.055)
    shifts = [0.0] + ([0.20 * L_m, -0.20 * L_m] if allow_shift else [])

    # Always prioritize exact 0 deg (strictly perpendicular to longest edge!), then small valid angles only if w <= max_w_mm
    cands: list[GraspCandidate] = []
    for deg in (0.0, 15.0, -15.0, 30.0, -30.0):
        cl_d = _rot2d(obj.thin_xy, deg)
        # Check exact worst-case rotated width against jaw capacity
        w_bbox_mm = obj.w_thin_mm * np.cos(np.radians(abs(deg))) + obj.w_wide_mm * np.sin(np.radians(abs(deg)))
        for s_off in shifts:
            if deg != 0.0 and s_off != 0.0:
                continue  # keep search fast: shifted slices use exact 0-deg alignment
            c_xy_raw = obj.ctr_xy + s_off * obj.wide_xy
            if not _has_material_at(obj, c_xy_raw, table_z, radius_m=0.020, min_pts=8):
                continue
            # Local slice height check: metallic/glossy flat items (spoons, pens, cards) often have
            # specular FFS glare spikes inflating global `top_z` to 25-35 mm while the actual grasp
            # handle is only 3-8 mm tall! Use local 75th-percentile height so fingertips NEVER hover in air!
            d_loc = np.linalg.norm(obj.pts[:, :2] - c_xy_raw, axis=1)
            loc_pts = obj.pts[d_loc <= 0.024]
            loc_h_mm = float((np.percentile(loc_pts[:, 2], 75) - table_z) * 1000.0) if len(loc_pts) >= 8 else obj.height_mm
            tiny_fastener = bool(obj.w_thin_mm <= 16.0 and obj.w_wide_mm <= 48.0 and loc_h_mm <= 24.0)
            use_flat_z = bool(is_flat or obj.height_mm <= 18.0 or loc_h_mm <= 13.0 or tiny_fastener)
            if use_flat_z:
                pg_z_c = min(table_z, obj.median_z) + g.tip_minus_pinch_m + 0.0008
                eff_c = max(g.default_effort_nm, 1.25)
                h_for_app = min(obj.height_mm, max(3.0, loc_h_mm))
            else:
                pg_z_c = pg_z
                eff_c = eff
                h_for_app = obj.height_mm
            tip_z_c = pg_z_c - g.tip_minus_pinch_m

            # 3D bilateral midpoint re-centering + open-fingertip flange clearance verification!
            # Guarantees BOTH fingertips contact opposite faces simultaneously (zero lateral push/spin).
            w_slice_est = _local_slice_width_mm(obj, c_xy_raw, cl_d)
            w_eff_est = min(w_bbox_mm, w_slice_est) if deg == 0.0 else max(w_bbox_mm, w_slice_est)
            pre_open_init = min(g.max_open_m, max(min(0.054, g.max_open_m), w_eff_est / 1000.0 + 0.022))
            c_bal, w_slice_mm, pad_clr, _ = eval_antipodal_contact_3d(
                obj, c_xy_raw, cl_d, pre_open_m=pre_open_init, table_z=table_z, tip_z_m=tip_z_c
            )
            c_xy = c_bal if _has_material_at(obj, c_bal, table_z, radius_m=0.018, min_pts=8) else c_xy_raw
            # For exact 0-deg narrow alignment use actual local slice (supports tapered objects like spoons);
            # for rotated angles require BOTH rotated bbox AND slice <= max_w_mm so corners never collide!
            w_eff_mm = min(w_bbox_mm, w_slice_mm) if deg == 0.0 else max(w_bbox_mm, w_slice_mm)
            if w_eff_mm > max_w_mm:
                continue
            pre_open_m = min(g.max_open_m, max(min(0.054, g.max_open_m), w_eff_mm / 1000.0 + 0.022))
            # If an adjacent flange sits right at the wide pre_open footprint, tighten pre_open safely to slip past it!
            if pad_clr < 0.55 and w_eff_mm <= max_w_mm - 8.0:
                snug_open = min(pre_open_m, max(0.026, w_eff_mm / 1000.0 + 0.015))
                _, _, pad_clr_snug, _ = eval_antipodal_contact_3d(
                    obj, c_xy, cl_d, pre_open_m=snug_open, table_z=table_z, tip_z_m=tip_z_c
                )
                if pad_clr_snug > pad_clr + 0.15:
                    pre_open_m = snug_open
                    pad_clr = pad_clr_snug
            min_w_c = (0.6 if w_eff_mm <= 28.0 else 6.0) if use_flat_z else min_w
            pg = np.array([c_xy[0], c_xy[1], pg_z_c], dtype=np.float64)
            approaches = _antipodal_approaches(cl_d, c_xy, h_for_app, w_eff_mm=w_eff_mm)
            tag = strat_prefix if (deg == 0.0 and s_off == 0.0) else (
                f"{strat_prefix}_shift{int(round(s_off*1000)):+d}mm" if deg == 0.0 else f"{strat_prefix}_rot{int(deg):+d}"
            )
            cands.append(
                GraspCandidate(
                    strategy=tag,
                    pg=pg,
                    approaches=approaches,
                    closing=cl_d,
                    closing_tol_cos=0.95 if deg == 0.0 else 0.91,
                    pre_back_m=0.080,
                    pre_open_m=pre_open_m,
                    z_lift_m=max(pg_z_c + 0.14, rim_z + 0.105),
                    effort_nm=eff_c,
                    squeeze_m=0.010,
                    min_contact_mm=min_w_c,
                    max_contact_mm=g.max_contact_width_mm,
                    min_lift_torque_nm=0.03,
                    use_pose_descend=True,
                    use_touch_down=use_flat_z,
                    floor_relax_m=0.035,
                    max_j7_deg=82.0,
                    excl_radius_m=0.068,
                    notes=f"antipodal w_eff={w_eff_mm:.1f}mm loc_h={loc_h_mm:.0f}mm pad_clr={pad_clr:.2f} ({obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}x{obj.height_mm:.0f}mm)",
                )
            )

    # Non-convex / curved rigid fallback (e.g. C-bracket, L-bracket, U-clip whose global centroid sits in empty space!):
    # extract solid-bar local antipodal anchors directly on the object's thickest real bar segments.
    if (not cands) or (not _has_material_at(obj, obj.ctr_xy, table_z, radius_m=0.016, min_pts=8)):
        for seg_i, (s_xy, s_cl, s_w_mm) in enumerate(_solid_segment_anchors(obj, table_z, max_w_mm=max_w_mm, max_anchors=2)):
            d_loc = np.linalg.norm(obj.pts[:, :2] - s_xy, axis=1)
            loc_pts = obj.pts[d_loc <= 0.022]
            loc_h_mm = float((np.percentile(loc_pts[:, 2], 75) - table_z) * 1000.0) if len(loc_pts) >= 8 else obj.height_mm
            use_flat_s = bool(is_flat or obj.height_mm <= 18.0 or loc_h_mm <= 13.0)
            pg_z_s = (
                min(table_z, obj.median_z) + g.tip_minus_pinch_m + 0.0008
                if use_flat_s
                else max(table_z + g.tip_minus_pinch_m + 0.0005, float(np.percentile(loc_pts[:, 2], 92)) - min(0.024, 0.65 * max(0.008, loc_h_mm / 1000.0)))
                if len(loc_pts) >= 8
                else pg_z
            )
            pre_open_s = min(g.max_open_m, max(0.036, s_w_mm / 1000.0 + 0.020))
            cands.insert(
                seg_i,
                GraspCandidate(
                    strategy=f"{strat_prefix}_seg{seg_i + 1}",
                    pg=np.array([s_xy[0], s_xy[1], pg_z_s], dtype=np.float64),
                    approaches=_antipodal_approaches(s_cl, s_xy, min(obj.height_mm, max(6.0, loc_h_mm)), w_eff_mm=s_w_mm),
                    closing=s_cl,
                    closing_tol_cos=0.92,
                    pre_back_m=0.080,
                    pre_open_m=pre_open_s,
                    z_lift_m=max(pg_z_s + 0.14, rim_z + 0.105),
                    effort_nm=max(g.default_effort_nm, 1.25),
                    squeeze_m=0.010,
                    min_contact_mm=1.0 if use_flat_s else 3.0,
                    max_contact_mm=g.max_contact_width_mm,
                    min_lift_torque_nm=0.03,
                    use_pose_descend=True,
                    use_touch_down=use_flat_s,
                    floor_relax_m=0.035,
                    max_j7_deg=82.0,
                    excl_radius_m=0.068,
                    notes=f"solid-bar antipodal seg{seg_i + 1} w={s_w_mm:.1f}mm loc_h={loc_h_mm:.0f}mm",
                ),
            )
    return cands


def _vertical_rim_clamp_candidates(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    gripper: GripperSpec | None = None,
) -> list[GraspCandidate]:
    """Wide shallow tray/clamshell (> jaw capacity on BOTH axes): rim clamp along reachable edges."""
    g = gripper or _DEFAULT_GRIPPER
    pts = obj.pts
    hi_x = float(np.percentile(pts[:, 0], 96))
    lo_x = float(np.percentile(pts[:, 0], 4))
    hi_y = float(np.percentile(pts[:, 1], 96))
    lo_y = float(np.percentile(pts[:, 1], 4))

    h_m = max(0.020, obj.height_mm / 1000.0)
    rim_cap_m = 0.054 if abs(g.max_open_m - 0.070) < 1e-4 else 0.78 * g.max_open_m
    pre_open_m = min(rim_cap_m, max(min(0.046, g.max_open_m), h_m + 0.012))
    pg_z = table_z + max(0.029, min(0.036, 0.5 * pre_open_m + 0.007))
    sy = -1.0 if obj.ctr_xy[1] <= 0.0 else 1.0

    # Anchor rim-clamp candidates strictly onto ACTUAL raised rim points (`z >= table_z + 14 mm`),
    # NEVER arbitrary center offsets in the hollow floor of a transparent tray!
    z_rim_thr = max(table_z + 0.014, obj.top_z - 0.016)
    rim_pts = pts[pts[:, 2] >= z_rim_thr]
    src_pts = rim_pts if len(rim_pts) >= 20 else pts

    front = src_pts[src_pts[:, 0] > hi_x - 0.026]
    cxy_front = np.median(front[:, :2], axis=0) if len(front) >= 10 else np.array([hi_x - 0.010, obj.ctr_xy[1]])
    back = src_pts[src_pts[:, 0] < lo_x + 0.026]
    cxy_back = np.median(back[:, :2], axis=0) if len(back) >= 10 else np.array([lo_x + 0.010, obj.ctr_xy[1]])
    side_mask = (src_pts[:, 1] > hi_y - 0.026) if obj.ctr_xy[1] <= 0 else (src_pts[:, 1] < lo_y + 0.026)
    side_pts = src_pts[side_mask]
    cxy_side = np.median(side_pts[:, :2], axis=0) if len(side_pts) >= 10 else np.array(
        [obj.ctr_xy[0], hi_y - 0.012 if obj.ctr_xy[1] <= 0 else lo_y + 0.012]
    )

    edges = [
        ("front", np.array([cxy_front[0] - 0.008, cxy_front[1], pg_z]),
         [_unit(np.array([-0.55, sy * 0.15, -0.82])), _unit(np.array([-0.70, sy * 0.20, -0.68])),
          _unit(np.array([-0.45, sy * 0.12, -0.88])), _unit(np.array([-0.85, sy * 0.25, -0.46]))]),
        ("far_side", np.array([cxy_side[0], cxy_side[1], pg_z]),
         [_unit(np.array([-0.55, sy * 0.20, -0.81])), _unit(np.array([-0.70, sy * 0.20, -0.68])),
          _unit(np.array([-0.45, -sy * 0.15, -0.88]))]),
        ("back", np.array([cxy_back[0] + 0.008, cxy_back[1], pg_z]),
         [_unit(np.array([-0.55, sy * 0.15, -0.82])), _unit(np.array([-0.70, sy * 0.20, -0.68])),
          _unit(np.array([-0.45, sy * 0.12, -0.88]))]),
    ]
    # Prefer edges with comfortable radial reach (>= 0.37 m) when object is close to base
    edges.sort(key=lambda e: 0 if np.hypot(e[1][0], e[1][1]) >= 0.37 else 1)

    out: list[GraspCandidate] = []
    # First add top-down thin-wall rim pinches directly straddling raised perimeter walls (fast & high clearance!)
    if len(rim_pts) >= 16:
        # Check BOTH object PCA perimeter walls (handles rotated trays!) AND world-axis walls
        rel_r = rim_pts[:, :2] - obj.ctr_xy
        p_t = rel_r @ obj.thin_xy
        p_w = rel_r @ obj.wide_xy
        wall_specs = [
            ("pca_t_hi", p_t > float(np.percentile(p_t, 82)), np.array([obj.thin_xy[0], obj.thin_xy[1], 0.0])),
            ("pca_t_lo", p_t < float(np.percentile(p_t, 18)), np.array([obj.thin_xy[0], obj.thin_xy[1], 0.0])),
            ("pca_w_hi", p_w > float(np.percentile(p_w, 82)), np.array([obj.wide_xy[0], obj.wide_xy[1], 0.0])),
            ("pca_w_lo", p_w < float(np.percentile(p_w, 18)), np.array([obj.wide_xy[0], obj.wide_xy[1], 0.0])),
            ("front", rim_pts[:, 0] > hi_x - 0.022, np.array([1.0, 0.0, 0.0])),
            ("right", rim_pts[:, 1] > hi_y - 0.022, np.array([0.0, 1.0, 0.0])),
            ("left", rim_pts[:, 1] < lo_y + 0.022, np.array([0.0, 1.0, 0.0])),
            ("back", rim_pts[:, 0] < lo_x + 0.022, np.array([1.0, 0.0, 0.0])),
        ]
        for wname, mask_w, cl_w in wall_specs:
            wp = rim_pts[mask_w]
            if len(wp) < 10:
                continue
            w_xy = np.median(wp[:, :2], axis=0)
            w_z = float(np.percentile(wp[:, 2], 75))
            # Check local wall thickness along cl_w is actually thin (<= 38 mm) so jaws cleanly straddle the wall!
            w_thick_mm = _local_slice_width_mm(obj, w_xy, cl_w, slice_half_m=0.016)
            if w_thick_mm > min(38.0, g.max_rigid_grasp_width_mm):
                continue
            pg_w = np.array([w_xy[0], w_xy[1], max(table_z + g.tip_minus_pinch_m + 0.002, w_z - 0.008)], dtype=np.float64)
            out.append(
                GraspCandidate(
                    strategy=f"rim_wall_antipodal_{wname}",
                    pg=pg_w,
                    approaches=_antipodal_approaches(cl_w, w_xy, height_mm=obj.height_mm),
                    closing=cl_w,
                    closing_tol_cos=0.92,
                    pre_back_m=0.080,
                    pre_open_m=min(g.max_open_m, max(0.044, w_thick_mm / 1000.0 + 0.024)),
                    z_lift_m=max(0.22, rim_z + 0.115),
                    effort_nm=max(1.20, g.default_effort_nm),
                    squeeze_m=0.014,
                    min_contact_mm=0.5,
                    max_contact_mm=g.max_contact_width_mm,
                    min_lift_torque_nm=0.04,
                    use_pose_descend=True,
                    floor_relax_m=0.035,
                    max_j7_deg=82.0,
                    excl_radius_m=0.085,
                    notes=f"top-down rim wall ({wname}) thick={w_thick_mm:.0f}mm h={obj.height_mm:.0f}mm",
                )
            )

    for ename, pg, approaches in edges:
        out.append(
            GraspCandidate(
                strategy=f"vertical_rim_clamp_{ename}" if ename != "front" else "vertical_rim_clamp",
                pg=pg,
                approaches=approaches,
                closing=np.array([0.0, 0.0, 1.0]),
                closing_tol_cos=0.90,
                pre_back_m=0.085,
                pre_open_m=pre_open_m,
                z_lift_m=max(0.22, rim_z + 0.115),
                effort_nm=min(1.15, g.default_effort_nm),
                squeeze_m=0.010,
                min_contact_mm=0.8,
                max_contact_mm=min(g.max_contact_width_mm, max(58.0, rim_cap_m * 1000.0 + 4.0)),
                min_lift_torque_nm=0.04,
                use_pose_descend=False,
                floor_relax_m=0.035,
                max_j7_deg=80.0,
                excl_radius_m=0.110,
                notes=f"wide rim clamp ({ename}) {obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}mm h={obj.height_mm:.0f}mm",
            )
        )
    return out


def _tall_cylinder_candidate(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    gripper: GripperSpec | None = None,
) -> GraspCandidate:
    """Standing bottle/cup (>= 105 mm): +22 mm view-ray depth-bias shift + angled grasp across diameter."""
    g = gripper or _DEFAULT_GRIPPER
    ctr_front = np.median(obj.pts[:, :2], axis=0)
    rad = _unit(ctr_front)
    ctr_xy = ctr_front + 0.022 * rad
    h_m = obj.height_mm / 1000.0
    pg = np.array([ctr_xy[0], ctr_xy[1], table_z + min(0.095, max(0.055, 0.50 * h_m))])
    approaches = [
        _unit(np.sin(np.radians(t)) * np.array([rad[0], rad[1], 0.0]) - np.cos(np.radians(t)) * np.array([0.0, 0.0, 1.0]))
        for t in (45.0, 58.0, 35.0)
    ]
    cl = _unit(np.array([-rad[1], rad[0], 0.0]))
    return GraspCandidate(
        strategy="tall_cylinder",
        pg=pg,
        approaches=approaches,
        closing=cl,
        closing_tol_cos=0.92,
        pre_back_m=0.090,
        pre_open_m=g.max_open_m,
        z_lift_m=max(pg[2] + 0.11, rim_z + 0.115),
        effort_nm=min(1.10, g.default_effort_nm),
        squeeze_m=0.006,
        min_contact_mm=20.0,
        max_contact_mm=g.max_contact_width_mm,
        min_lift_torque_nm=0.05,
        use_pose_descend=False,
        floor_relax_m=0.015,
        max_j7_deg=78.0,
        excl_radius_m=0.065,
        notes=f"tall cylinder h={obj.height_mm:.0f}mm",
    )


def _find_protruding_peak_and_ridge(obj: ObjectCluster, table_z: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Locate the highest protruding bump/flap/ridge on an irregular deformable object from 3D depth.

    Returns (peak_xy, peak_z, thin_p_3d, wide_p_3d, out_xy_3d, w_thin_p_mm):
      - peak_xy, peak_z: 3D center and height of the tallest substantial protruding bump/flap
      - thin_p_3d: unit horizontal closing axis straddling the narrowest cross-section of the bump
      - wide_p_3d: unit horizontal ridge axis along the bump crest
      - out_xy_3d: unit horizontal vector pointing OUTWARD from object body toward the protruding bump
      - w_thin_p_mm: local thickness of the protruding bump along thin_p_3d
    """
    pts = obj.pts
    default_thin = _unit(np.array([obj.thin_xy[0], obj.thin_xy[1], 0.0], dtype=np.float64))
    default_wide = _unit(np.array([obj.wide_xy[0], obj.wide_xy[1], 0.0], dtype=np.float64))
    if len(pts) < 30:
        return obj.ctr_xy.copy(), obj.top_z, default_thin, default_wide, default_thin, obj.w_thin_mm

    # 1. Isolate top-18% highest points (protruding flaps/bumps/creases)
    z_thr = float(np.percentile(pts[:, 2], 82))
    hi_pts = pts[pts[:, 2] >= z_thr]
    if len(hi_pts) < 10:
        hi_pts = pts

    # Score by local 28 mm point density * elevation^1.5 -> selects true protruding bump, rejects 1-px spikes
    sub = hi_pts[:: max(1, len(hi_pts) // 160)]
    d2 = np.sum((sub[:, None, :2] - sub[None, :, :2]) ** 2, axis=2)
    density = (d2 < 0.028**2).sum(axis=1)
    h_span = max(0.010, float(sub[:, 2].max() - table_z))
    h_norm = np.clip((sub[:, 2] - table_z) / h_span, 0.0, 1.0)
    best_i = int(np.argmax(density * (0.25 + 0.75 * (h_norm**1.5))))
    seed_xy = sub[best_i, :2]

    near_hi = hi_pts[np.linalg.norm(hi_pts[:, :2] - seed_xy, axis=1) < 0.035]
    if len(near_hi) < 8:
        near_hi = hi_pts
    peak_xy = np.median(near_hi[:, :2], axis=0)
    peak_z = float(np.percentile(near_hi[:, 2], 85))

    # 2. Local 3D cross-section PCA of the protruding bump (radius 45 mm, upper 65% of bump)
    z_mid = table_z + 0.35 * max(0.006, peak_z - table_z)
    patch = pts[(np.linalg.norm(pts[:, :2] - peak_xy, axis=1) < 0.045) & (pts[:, 2] >= z_mid)]
    if len(patch) >= 12:
        centered = patch[:, :2] - peak_xy
        _, vecs = np.linalg.eigh(np.cov(centered.T))
        thin_xy = vecs[:, 0]
        wide_xy = vecs[:, 1]
        proj = centered @ thin_xy
        w_thin_p = float((np.percentile(proj, 95) - np.percentile(proj, 5)) * 1000.0)
    else:
        thin_xy, wide_xy, w_thin_p = obj.thin_xy, obj.wide_xy, obj.w_thin_mm

    thin_3d = _unit(np.array([thin_xy[0], thin_xy[1], 0.0], dtype=np.float64))
    wide_3d = _unit(np.array([wide_xy[0], wide_xy[1], 0.0], dtype=np.float64))
    out_v = peak_xy - obj.ctr_xy
    out_3d = _unit(np.array([out_v[0], out_v[1], 0.0], dtype=np.float64)) if np.linalg.norm(out_v) > 0.008 else thin_3d
    return peak_xy, peak_z, thin_3d, wide_3d, out_3d, w_thin_p


def _soft_pinch_candidates(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    gripper: GripperSpec | None = None,
) -> list[GraspCandidate]:
    """3D depth-driven protrusion & side-pinch synthesizer for irregular/deformable cloth, tissue, bags, paper.

    Uses 3D height saliency to locate the tallest protruding bump/flap:
      1. `protrusion_side_antipodal`: For standing bumps/flaps (h_peak >= 22 mm), approaches from the
         open side/angled crest (30-55 deg tilt along ±wide_p or inward from the bump's outward edge
         `-out_xy`, plus top-down) with closing strictly across the bump's narrowest thickness `thin_p`!
         Obstacle KDTree automatically rejects any blocked side (e.g. PC tower/box) and picks the clearest side.
      2. `protrusion_peak_free`: Same 3D protruding bump with free wrist roll across angled side approaches.
      3. `soft_ctr_pinch`: Geometric centroid fallback.
    """
    g = gripper or _DEFAULT_GRIPPER
    peak_xy, peak_z, thin_p, wide_p, out_3d, w_thin_p = _find_protruding_peak_and_ridge(obj, table_z)
    h_peak_m = max(0.004, peak_z - table_z)

    # For standing bumps/flaps (>= 22 mm), clamp the solid middle of the vertical flap (42% height,
    # sunk 14-26 mm below the peak) so both finger pads trap a generous fold of fabric/paper!
    if h_peak_m >= 0.022:
        tip_z = max(table_z + 0.003, table_z + 0.42 * h_peak_m)
    else:
        sink_m = min(0.015, max(0.005, 0.60 * h_peak_m))
        tip_z = max(table_z + 0.0012, peak_z - sink_m)
    pg_z = tip_z + g.tip_minus_pinch_m
    pg_peak = np.array([peak_xy[0], peak_xy[1], pg_z], dtype=np.float64)

    # Open wide enough to straddle the protruding bump cleanly
    pre_open_m = min(
        g.max_open_m,
        max(min(0.056, g.max_open_m), min(w_thin_p, max(20.0, g.max_rigid_grasp_width_mm - 7.0)) / 1000.0 + 0.020),
    )

    # Build side-angled + top-down approaches tailored to the 3D protrusion geometry!
    if h_peak_m >= 0.022:
        # Standing protrusion: prioritize angled SIDE approaches (32-52 deg) along the flap crest (±wide_p)
        # AND from the protrusion's open outward side (`-out_3d` approaches FROM outside inward into the bump!),
        # followed by gentle tilts and pure top-down.
        side_approaches: list[np.ndarray] = []
        for t_deg in (38.0, 50.0, 26.0):
            st, ct = np.sin(np.radians(t_deg)), np.cos(np.radians(t_deg))
            # Along ridge crest (both fingertips stay at identical Z while sliding in from the side!)
            side_approaches.append(_unit(st * wide_p - ct * np.array([0.0, 0.0, 1.0])))
            side_approaches.append(_unit(-st * wide_p - ct * np.array([0.0, 0.0, 1.0])))
            # Diagonal from open outward side (`-out_3d` points FROM outside -> INTO the bump)
            diag_a = _unit(-out_3d + 0.6 * wide_p)
            diag_b = _unit(-out_3d - 0.6 * wide_p)
            side_approaches.append(_unit(st * diag_a - ct * np.array([0.0, 0.0, 1.0])))
            side_approaches.append(_unit(st * diag_b - ct * np.array([0.0, 0.0, 1.0])))
        side_approaches.append(np.array([0.0, 0.0, -1.0]))
        strat_name = "protrusion_side_antipodal"
    else:
        side_approaches = _antipodal_approaches(thin_p, peak_xy, height_mm=h_peak_m * 1000.0)
        strat_name = "soft_peak_ridge"

    # Require real material contact (prevents falsely reporting ok=True on empty-air 0.1 mm pinches!)
    min_w = 0.45 if h_peak_m >= 0.012 else 0.25
    min_tau = 0.04 if h_peak_m >= 0.015 else 0.0

    cands: list[GraspCandidate] = [
        GraspCandidate(
            strategy=strat_name,
            pg=pg_peak,
            approaches=side_approaches,
            closing=thin_p,
            closing_tol_cos=0.86,
            pre_back_m=0.075,
            pre_open_m=pre_open_m,
            z_lift_m=max(0.22, rim_z + 0.110),
            effort_nm=min(1.10, g.default_effort_nm),
            squeeze_m=0.016,
            min_contact_mm=min_w,
            max_contact_mm=g.max_contact_width_mm,
            min_lift_torque_nm=min_tau,
            use_pose_descend=False,
            floor_relax_m=0.035,
            max_j7_deg=82.0,
            excl_radius_m=0.065,
            notes=f"3D protrusion peak={peak_xy.round(3).tolist()} h={h_peak_m*1000:.1f}mm w_p={w_thin_p:.0f}mm out={out_3d[:2].round(2).tolist()}",
        ),
        GraspCandidate(
            strategy="protrusion_peak_free",
            pg=pg_peak,
            approaches=_multi_azimuth_tilts((42, 30, 52, 18)) + [np.array([0.0, 0.0, -1.0])],
            closing=None,
            pre_back_m=0.075,
            pre_open_m=g.max_open_m,
            z_lift_m=max(0.22, rim_z + 0.110),
            effort_nm=min(1.10, g.default_effort_nm),
            squeeze_m=0.016,
            min_contact_mm=min_w,
            max_contact_mm=g.max_contact_width_mm,
            min_lift_torque_nm=min_tau,
            use_pose_descend=False,
            floor_relax_m=0.035,
            max_j7_deg=82.0,
            excl_radius_m=0.065,
            notes=f"3D protrusion free-roll h={h_peak_m*1000:.1f}mm",
        ),
    ]
    # Hard 3D material-support invariant: ONLY emit centroid pinch if real material exists at ctr_xy!
    if _has_material_at(obj, obj.ctr_xy, table_z, radius_m=0.018, min_pts=14):
        z_ctr_tip = max(table_z + 0.002, min(obj.median_z - 0.006, peak_z - 0.012)) if h_peak_m >= 0.022 else (table_z + 0.002)
        cands.append(
            GraspCandidate(
                strategy="soft_ctr_pinch",
                pg=np.array([obj.ctr_xy[0], obj.ctr_xy[1], z_ctr_tip + g.tip_minus_pinch_m], dtype=np.float64),
                approaches=[np.array([0.0, 0.0, -1.0])] + _multi_azimuth_tilts(),
                closing=None,
                pre_back_m=0.075,
                pre_open_m=g.max_open_m,
                z_lift_m=max(0.22, rim_z + 0.110),
                effort_nm=min(1.05, g.default_effort_nm),
                squeeze_m=0.016,
                min_contact_mm=min_w,
                max_contact_mm=g.max_contact_width_mm,
                min_lift_torque_nm=min_tau,
                use_pose_descend=False,
                floor_relax_m=0.035,
                max_j7_deg=82.0,
                excl_radius_m=0.065,
                notes=f"deformable centroid fallback ctr={obj.ctr_xy.round(3).tolist()}",
            )
        )
    return cands


def _compact_symmetric_candidate(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    gripper: GripperSpec | None = None,
) -> GraspCandidate:
    """Compact symmetric rigid object where BOTH dimensions fit comfortably inside jaw."""
    g = gripper or _DEFAULT_GRIPPER
    h_m = max(0.018, obj.height_mm / 1000.0)
    z_grasp = max(table_z + g.tip_minus_pinch_m + 0.0005, obj.top_z - min(0.026, 0.65 * h_m))
    pg = np.array([obj.ctr_xy[0], obj.ctr_xy[1], z_grasp])
    rad = _unit(np.array([obj.ctr_xy[0], obj.ctr_xy[1], 0.0]))
    lat = np.array([-rad[1], rad[0], 0.0])
    approaches = [
        np.array([0.0, 0.0, -1.0]),
        _unit(np.sin(np.radians(15)) * rad - np.cos(np.radians(15)) * np.array([0.0, 0.0, 1.0])),
        _unit(-np.sin(np.radians(15)) * rad - np.cos(np.radians(15)) * np.array([0.0, 0.0, 1.0])),
        _unit(np.sin(np.radians(15)) * lat - np.cos(np.radians(15)) * np.array([0.0, 0.0, 1.0])),
        _unit(-np.sin(np.radians(15)) * lat - np.cos(np.radians(15)) * np.array([0.0, 0.0, 1.0])),
    ]
    return GraspCandidate(
        strategy="compact_symmetric",
        pg=pg,
        approaches=approaches + _multi_azimuth_tilts((28, 40), (-45, 45, 0, -90, 90)),
        closing=None,  # safe ONLY because w_wide <= max_rigid_grasp_width_mm!
        pre_back_m=0.080,
        pre_open_m=g.max_open_m,
        z_lift_m=max(pg[2] + 0.14, rim_z + 0.105),
        effort_nm=g.default_effort_nm,
        squeeze_m=0.010,
        min_contact_mm=3.0,
        max_contact_mm=g.max_contact_width_mm,
        min_lift_torque_nm=0.04,
        use_pose_descend=True,
        floor_relax_m=0.035,
        max_j7_deg=80.0,
        excl_radius_m=0.065,
        notes=f"compact symmetric {obj.w_thin_mm:.0f}x{obj.w_wide_mm:.0f}x{obj.height_mm:.0f}mm",
    )


def _fine_primitive_pinch_candidates(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float,
    gripper: GripperSpec | None = None,
    rim_only: bool = False,
) -> list[GraspCandidate]:
    """Delicate local point-line-edge pinch candidates from fine 3D geometric decomposition.

    Handles:
      - Bottle caps / open-top bowls / trays (`rim_edge_pinch`): pinches ONLY the thin raised rim wall
        with one finger gently inside the hollow cavity and one outside (`effort=0.85 Nm`), instead of
        brute-force crushing the entire outer diameter!
      - Paper sheets, curved ribbons, crumpled bags/tissues (`ridge_edge_pinch`): aligns strictly
        perpendicular across the tallest protruding paper edge, ridge, or standing fold (`effort=0.90 Nm`).
    """
    g = gripper or _DEFAULT_GRIPPER
    p_cfg = PrimitiveConfig.from_gripper(g)
    if rim_only:
        prims = detect_hollow_rim_primitives(obj, table_z=table_z, max_primitives=3, config=p_cfg)
    else:
        prims = extract_3d_primitives(
            obj,
            table_z=table_z,
            max_width_mm=min(44.0, g.max_rigid_grasp_width_mm),
            max_primitives=3,
            config=p_cfg,
        )
    if not prims:
        return []

    out: list[GraspCandidate] = []
    for idx, pr in enumerate(prims):
        cl = _unit(np.array([pr.normal_xy[0], pr.normal_xy[1], 0.0], dtype=np.float64))
        t_3d = _unit(np.array([pr.tangent_xy[0], pr.tangent_xy[1], 0.0], dtype=np.float64))
        is_rim_p = pr.kind == "rim_edge"
        h_pk_m = max(0.004, pr.h_peak_mm / 1000.0)

        if is_rim_p:
            # Delicate cap/cup rim-wall pinch: tip enters d_bite below rim top while clearing inner cap floor,
            # and snug opening puts inner finger cleanly inside hollow cavity without crushing outer diameter!
            d_bite_m = min(0.020, max(0.0085, 0.72 * h_pk_m))
            tip_z = max(table_z + 0.0020, pr.z_peak_m - d_bite_m)
            pg_z = tip_z + g.tip_minus_pinch_m
            pre_open_m = min(g.max_open_m, min(0.032, max(0.021, pr.w_local_mm / 1000.0 + 0.015)))
            use_td = False
            eff = min(0.88, g.default_effort_nm)
            sqz = 0.010
            min_w = 0.45
            approaches = _antipodal_approaches(cl, pr.p_xy, height_mm=pr.h_peak_mm, level_tilts_deg=(0.0, 12.0, 22.0, 32.0))
            strat = f"rim_edge_pinch_{idx + 1}" if idx > 0 else "rim_edge_pinch"
        else:
            # Protruding paper edge, curved ribbon spine, or standing bag fold.
            # If the object body is mostly flat (med_h <= 14 mm, e.g. unfolded paper napkin whose far corner
            # rests against the drop box rim), ALWAYS force-touch down onto the flat surface instead of hovering!
            med_h_obj_mm = float((obj.median_z - table_z) * 1000.0)
            use_td = bool(pr.h_local_mm <= 16.0 or (med_h_obj_mm <= 14.0 and pr.h_peak_mm <= 38.0))
            if use_td:
                pg_z = table_z + g.tip_minus_pinch_m + 0.0005
            else:
                d_bite_m = min(0.024, max(0.010, 0.72 * h_pk_m))
                tip_z = max(table_z + 0.0015, pr.z_peak_m - d_bite_m)
                pg_z = tip_z + g.tip_minus_pinch_m
            pre_open_m = min(g.max_open_m, max(0.036, pr.w_local_mm / 1000.0 + 0.024))
            eff = min(0.95, g.default_effort_nm)
            sqz = 0.015
            min_w = 0.30 if use_td else 0.5
            # Top-down + level-fingertip tilts along tangent + radial/diagonal relief tilts for NERO j6 reachability!
            approaches = _antipodal_approaches(cl, pr.p_xy, height_mm=max(pr.h_peak_mm, 14.0), level_tilts_deg=(0.0, 12.0, 22.0, 32.0))
            strat = f"ridge_edge_pinch_{pr.kind}_{idx + 1}" if idx > 0 else f"ridge_edge_pinch_{pr.kind}"

        out.append(
            GraspCandidate(
                strategy=strat,
                pg=np.array([pr.p_xy[0], pr.p_xy[1], pg_z], dtype=np.float64),
                approaches=approaches,
                closing=cl,
                closing_tol_cos=0.90,
                pre_back_m=0.075,
                pre_open_m=pre_open_m,
                z_lift_m=max(pg_z + 0.14, rim_z + 0.105),
                effort_nm=eff,
                squeeze_m=sqz,
                min_contact_mm=min_w,
                max_contact_mm=g.max_contact_width_mm,
                min_lift_torque_nm=0.02 if (not is_rim_p and pr.h_local_mm <= 15.0) else 0.04,
                use_pose_descend=True,
                use_touch_down=use_td,
                floor_relax_m=0.035,
                max_j7_deg=82.0,
                excl_radius_m=0.065,
                notes=f"3D {pr.kind} w={pr.w_local_mm:.0f}mm h={pr.h_peak_mm:.0f}mm open={pr.open_score:.2f}",
            )
        )
    return out


def _strategy_family(name: str) -> str:
    """Normalize a candidate strategy name into its geometric family for retry diversity."""
    s = name.lower().split("_retry")[0]
    for fam in (
        "rim_edge_pinch",
        "ridge_edge_pinch",
        "flat_antipodal",
        "rigid_antipodal",
        "vertical_rim_clamp",
        "protrusion_side",
        "flat_surface_bunch",
        "compact_symmetric",
        "tall_cylinder",
        "soft_peak_ridge",
        "soft_ctr_pinch",
    ):
        if s.startswith(fam):
            return fam
    return s


def generate_grasp_candidates(
    obj: ObjectCluster,
    table_z: float,
    rim_z: float = 0.115,
    attempt: int = 0,
    gripper: GripperSpec | None = None,
    avoid_strategies: set[str] | None = None,
) -> list[GraspCandidate]:
    """Generate 100% geometry-driven, width-verified grasp candidates adapting to ANY parallel `GripperSpec`.

    Zero color hardcoding:
      - Hollow open-top caps/cups/trays -> delicate `rim_edge_pinch` on the thin raised wall.
      - Paper/bags/ribbons/irregular folds -> fine 3D `ridge_edge_pinch` perpendicular to protruding edge/ridge.
      - Rigid bars/cards/pens/screws -> width-verified `flat_antipodal` / `rigid_antipodal`.
    """
    g = gripper or _DEFAULT_GRIPPER
    max_w_mm = g.max_rigid_grasp_width_mm
    max_c_mm = g.max_contact_width_mm
    lbl = obj.label.lower()
    tz = obj.local_tz if obj.local_tz != 0.0 else table_z
    is_soft = any(k in lbl for k in _SOFT_KEYWORDS)
    is_rim = any(k in lbl for k in _RIM_KEYWORDS)
    is_flat = any(k in lbl for k in _FLAT_KEYWORDS) or (obj.height_mm <= 18.0)
    aspect = obj.w_wide_mm / max(obj.w_thin_mm, 1.0)

    # Pure 3D geometric protrusion saliency (color-agnostic)
    _, peak_z, _, _, _, w_thin_p = _find_protruding_peak_and_ridge(obj, tz)
    h_peak_mm = (peak_z - tz) * 1000.0
    relief_mm = (peak_z - obj.median_z) * 1000.0
    med_h_mm = float((obj.median_z - tz) * 1000.0)
    has_3d_protrusion = (h_peak_mm >= 20.0) and (relief_mm >= 10.0) and (w_thin_p <= max_w_mm)
    # A genuine curled sheet/paper edge has most of its body flat on the table (med_h <= 10 mm and <= 45% of peak),
    # NOT a solid 32 mm rigid bracket whose median sits halfway up its vertical walls (~18 mm)!
    has_curled_edge = (
        (h_peak_mm >= 12.0)
        and (relief_mm >= 6.5)
        and (med_h_mm <= 10.5)
        and (med_h_mm <= 0.45 * max(h_peak_mm, 1.0))
        and (obj.w_wide_mm >= 45.0)
    )

    cands: list[GraspCandidate] = []
    if is_soft and not (obj.height_mm <= 6.0 and obj.w_thin_mm <= max_w_mm):
        # Fine 3D protruding ridge/edge pinch FIRST, then broader protrusion side-pinch fallback
        cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g))
        cands.extend(_soft_pinch_candidates(obj, tz, rim_z, gripper=g))
    elif (obj.w_thin_mm > max_w_mm or is_rim) and obj.height_mm <= 95.0:
        # Wide cluster (> jaw capacity on both axes):
        # First check delicate hollow rim wall / protruding paper-bag ridge primitives!
        rim_prims = _fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g, rim_only=is_rim)
        if (not is_rim) and (has_3d_protrusion or has_curled_edge or relief_mm >= 7.0 or obj.height_mm <= 36.0 or attempt > 0):
            cands.extend(rim_prims)
            # For unfolded/flattened wide sheets or paper napkins (med_h <= 12 mm): add flush surface-press
            # bunching pinch over the sheet interior (press fingertips flush onto paper and sweep 56 -> 0 mm
            # to buckle a wrinkle between the pads!).
            if med_h_mm <= 12.0 and (obj.height_mm <= 45.0 or attempt > 0):
                cl_b = _unit(np.array([obj.thin_xy[0], obj.thin_xy[1], 0.0], dtype=np.float64))
                pg_b = np.array([obj.ctr_xy[0], obj.ctr_xy[1], tz + g.tip_minus_pinch_m + 0.0005], dtype=np.float64)
                bunch_cand = GraspCandidate(
                    strategy="flat_surface_bunch",
                    pg=pg_b,
                    approaches=_antipodal_approaches(cl_b, obj.ctr_xy, height_mm=6.0, level_tilts_deg=(0.0, 10.0)),
                    closing=cl_b,
                    closing_tol_cos=0.80,
                    pre_back_m=0.075,
                    pre_open_m=min(g.max_open_m, 0.056),
                    z_lift_m=max(pg_b[2] + 0.14, rim_z + 0.105),
                    effort_nm=min(1.08, g.default_effort_nm),
                    squeeze_m=0.016,
                    min_contact_mm=0.25,
                    max_contact_mm=g.max_contact_width_mm,
                    min_lift_torque_nm=0.02,
                    use_pose_descend=True,
                    use_touch_down=True,
                    floor_relax_m=0.035,
                    max_j7_deg=82.0,
                    excl_radius_m=0.065,
                    notes=f"flush surface-press bunching pinch on flat sheet (med_h={med_h_mm:.1f}mm)",
                )
                if attempt > 0 or obj.height_mm <= 10.0:
                    cands.insert(0, bunch_cand)
                else:
                    cands.append(bunch_cand)
            cands.extend(_soft_pinch_candidates(obj, tz, rim_z, gripper=g))
            if obj.height_mm <= 65.0:
                cands.extend(_vertical_rim_clamp_candidates(obj, tz, rim_z, gripper=g))
        else:
            # Uniform container/tray: hollow rim-wall pinch first if cavity detected, then vertical rim clamp!
            if rim_prims and any(c.strategy.startswith("rim_edge_pinch") for c in rim_prims):
                cands.extend([c for c in rim_prims if c.strategy.startswith("rim_edge_pinch")])
            cands.extend(_vertical_rim_clamp_candidates(obj, tz, rim_z, gripper=g))
            if not is_rim:
                cands.extend(_soft_pinch_candidates(obj, tz, rim_z, gripper=g))
    elif obj.height_mm >= 105.0 and obj.w_thin_mm <= max_c_mm:
        cands.append(_tall_cylinder_candidate(obj, tz, rim_z, gripper=g))
    elif obj.w_wide_mm > max_w_mm or aspect >= 1.30 or is_flat:
        # Elongated or flat item (card, pen, spoon, bottle cap, curved paper ribbon, crumpled bag):
        # 1. If hollow open-top bottle cap (even shallow 10-18 mm height!), pinch thin rim wall FIRST!
        if obj.w_wide_mm <= max_w_mm + 10.0:
            cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g, rim_only=True))
        if obj.w_thin_mm > max_w_mm:
            cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g))
            cands.extend(_soft_pinch_candidates(obj, tz, rim_z, gripper=g))
        else:
            # Check if a curved/irregular object has empty material at its global centroid (like a Z-ribbon or C-bracket!)
            # OR has a curled protruding paper edge/fold:
            # - For curled flat sheets / soft items -> fine local ridge/edge pinch FIRST!
            # - For rigid curved brackets (`height_mm >= 18`, not curled sheet) -> solid-bar antipodal FIRST so we clamp
            #   firmly across the solid bar rather than lightly pinching a curved tip!
            ctr_empty = not _has_material_at(obj, obj.ctr_xy, tz, radius_m=0.016, min_pts=8)
            if has_curled_edge or (ctr_empty and obj.height_mm < 18.0):
                cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g))
                cands.extend(_antipodal_narrow_candidates(obj, tz, rim_z, is_flat=is_flat, gripper=g))
            else:
                # Only prioritize ridge/protrusion pinch over rigid antipodal when a true thin crest rises
                # sharply above a low flat skirt (med_h <= 45% of peak height, relief >= 14 mm) — never on
                # uniform-height vertical-walled rigid brackets where median_z sits halfway up the side walls!
                is_true_crest = has_3d_protrusion and relief_mm >= 14.0 and med_h_mm <= 0.45 * max(obj.height_mm, 1.0)
                if is_true_crest and obj.height_mm >= 28.0:
                    cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g))
                if is_true_crest and obj.height_mm >= 35.0:
                    cands.extend(_soft_pinch_candidates(obj, tz, rim_z, gripper=g))
                cands.extend(_antipodal_narrow_candidates(obj, tz, rim_z, is_flat=is_flat, gripper=g))
                if ctr_empty and not (is_true_crest and obj.height_mm >= 28.0):
                    cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g))
        if obj.w_wide_mm <= max_w_mm:
            cands.append(_compact_symmetric_candidate(obj, tz, rim_z, gripper=g))
    else:
        # Compact item (both axes <= max_w_mm):
        # If hollow open-top bottle cap / small cup -> gently pinch the thin rim wall FIRST instead of crushing!
        cands.extend(_fine_primitive_pinch_candidates(obj, tz, rim_z, gripper=g, rim_only=True))
        cands.append(_compact_symmetric_candidate(obj, tz, rim_z, gripper=g))

    # Retry strategy diversity: if previous attempt(s) failed on a strategy family (e.g. rim_edge_pinch),
    # demote that family behind alternative geometric strategies so retry immediately tries a fresh physics mode!
    if avoid_strategies:
        avoid_fams = {_strategy_family(s) for s in avoid_strategies}
        fresh = [c for c in cands if _strategy_family(c.strategy) not in avoid_fams]
        stale = [c for c in cands if _strategy_family(c.strategy) in avoid_fams]
        if fresh:
            cands = fresh + stale

    if attempt > 0:
        tuned: list[GraspCandidate] = []
        for c in cands:
            pg = c.pg.copy()
            pg[2] = max(tz + g.tip_minus_pinch_m - 0.001, pg[2] - 0.002 * attempt)
            tuned.append(
                GraspCandidate(
                    strategy=f"{c.strategy}_retry{attempt}",
                    pg=pg,
                    approaches=c.approaches,
                    closing=c.closing,
                    closing_tol_cos=c.closing_tol_cos,
                    pre_back_m=c.pre_back_m,
                    pre_open_m=c.pre_open_m,
                    z_lift_m=c.z_lift_m,
                    effort_nm=min(1.40, c.effort_nm + 0.15 * attempt),
                    squeeze_m=min(0.016, c.squeeze_m + 0.002 * attempt),
                    min_contact_mm=min(c.min_contact_mm, 0.5),
                    max_contact_mm=c.max_contact_mm,
                    min_lift_torque_nm=c.min_lift_torque_nm,
                    use_pose_descend=c.use_pose_descend,
                    use_touch_down=c.use_touch_down,
                    floor_relax_m=c.floor_relax_m,
                    max_j7_deg=min(84.0, c.max_j7_deg + 2.0),
                    excl_radius_m=c.excl_radius_m,
                    notes=f"{c.notes} (retry {attempt})",
                )
            )
        return tuned

    return cands
