"""Closed-loop MuJoCo RGB-D Tabletop Simulator implementing `RobotInterface` for end-to-end pipeline verification.

Uses real headless MuJoCo EGL RGB + Metric Depth rendering from the exact calibrated NERO wrist
camera pose `T_cam = emb.fk_ee(q) @ emb.camera_in_ee()`, reproducing:
  - True single-view self-occlusion on tall objects (Z-buffer sees ONLY front face!).
  - Exact white+blue hollow drop box on the right side (white upper walls + blue lower base).
  - Realistic full-close ultra-thin paper physics (`w=0.14 mm, tau=-0.15 Nm, contact=False`).
  - Dynamic mid-run environment perturbations (bumping/shifting neighbor objects while arm is busy!).
  - Physical grasp carrying, pushing, and dropping into the bin.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass, field
import time
from typing import Callable

import mujoco
import numpy as np

from pipeline.embodiment import EmbodimentAdapter, get_default_embodiment


@dataclass
class LightingProfile:
    """Physically based MuJoCo lighting + camera sensor noise profile for Sim2Real robustness testing."""

    name: str = "daylight_overhead"
    headlight_diffuse: tuple[float, float, float] = (0.70, 0.70, 0.70)
    headlight_ambient: tuple[float, float, float] = (0.35, 0.35, 0.35)
    light_pos: tuple[float, float, float] = (-0.30, 0.0, 1.40)
    light_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    light_diffuse: tuple[float, float, float] = (0.80, 0.80, 0.80)
    light_specular: tuple[float, float, float] = (0.35, 0.35, 0.35)
    cast_shadow: bool = True
    table_rgba: tuple[float, float, float, float] = (0.11, 0.11, 0.12, 1.0)
    table_specular: float = 0.20
    table_shininess: float = 0.25
    rgb_noise_std: float = 0.0
    depth_noise_mm: float = 0.0
    exposure_gain: float = 1.0
    color_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


LIGHTING_PROFILES: dict[str, LightingProfile] = {
    "daylight_overhead": LightingProfile(),
    "evening_dim_warm": LightingProfile(
        name="evening_dim_warm",
        headlight_diffuse=(0.36, 0.32, 0.27),
        headlight_ambient=(0.17, 0.15, 0.13),
        light_pos=(-0.22, -0.18, 1.15),
        light_dir=(-0.15, 0.18, -0.97),
        light_diffuse=(0.56, 0.49, 0.40),
        light_specular=(0.45, 0.40, 0.32),
        cast_shadow=True,
        table_rgba=(0.13, 0.13, 0.14, 1.0),
        table_specular=0.45,
        table_shininess=0.45,
        rgb_noise_std=3.0,
        depth_noise_mm=0.8,
        exposure_gain=0.92,
        color_tint=(1.04, 0.99, 0.92),
    ),
    "harsh_oblique_shadow": LightingProfile(
        name="harsh_oblique_shadow",
        headlight_diffuse=(0.18, 0.18, 0.18),
        headlight_ambient=(0.12, 0.12, 0.13),
        light_pos=(-0.10, -0.58, 0.58),
        light_dir=(-0.28, 0.68, -0.68),
        light_diffuse=(0.95, 0.92, 0.86),
        light_specular=(0.55, 0.55, 0.55),
        cast_shadow=True,
        table_rgba=(0.14, 0.14, 0.15, 1.0),
        table_specular=0.35,
        table_shininess=0.35,
        rgb_noise_std=2.5,
        depth_noise_mm=0.7,
    ),
    "evening_specular_glare": LightingProfile(
        name="evening_specular_glare",
        headlight_diffuse=(0.42, 0.42, 0.44),
        headlight_ambient=(0.18, 0.18, 0.20),
        light_pos=(-0.48, 0.02, 0.62),
        light_dir=(0.18, 0.0, -0.98),
        light_diffuse=(0.82, 0.80, 0.78),
        light_specular=(0.95, 0.95, 0.95),
        cast_shadow=True,
        table_rgba=(0.12, 0.12, 0.13, 1.0),
        table_specular=0.85,
        table_shininess=0.75,
        rgb_noise_std=2.5,
        depth_noise_mm=0.9,
    ),
    "low_light_noisy": LightingProfile(
        name="low_light_noisy",
        headlight_diffuse=(0.24, 0.24, 0.26),
        headlight_ambient=(0.11, 0.11, 0.12),
        light_pos=(-0.32, -0.10, 1.30),
        light_dir=(0.0, 0.08, -0.99),
        light_diffuse=(0.44, 0.42, 0.40),
        light_specular=(0.25, 0.25, 0.25),
        cast_shadow=True,
        table_rgba=(0.10, 0.10, 0.11, 1.0),
        table_specular=0.30,
        table_shininess=0.30,
        rgb_noise_std=5.5,
        depth_noise_mm=1.3,
        exposure_gain=0.82,
    ),
}


@dataclass
class SimObj:
    name: str
    shape: str  # "box" | "cylinder" | "hollow_cap" | "hollow_tray" | "soft_pouch" | "crumpled_cloth" | "curled_paper"
    size_m: tuple[float, float, float]  # full (lx, ly, lz) in meters
    pos: np.ndarray  # (3,) center [x, y, z] in base frame
    yaw_rad: float = 0.0
    rgba: tuple[float, float, float, float] = (0.85, 0.25, 0.25, 1.0)
    is_paper_thin: bool = False  # if True, gripper closes fully (w=0.14 mm, tau=-0.15 Nm) even when held!
    is_deformable: bool = False  # if True, object yields softly to finger pinch (crest/fold/sponge compliance!)
    wall_thick_m: float = 0.004  # wall thickness for hollow_cap / hollow_tray or crest thickness for soft_pouch
    compliance_ratio: float = 0.35  # fraction of local thickness remaining when squeezed for soft/deformable items
    in_bin: bool = False
    held: bool = False
    drop_margin_mm: float = 0.0  # signed min distance inside the 4 inner walls of the drop box (>0 means strictly inside!)


class SimNeroClient:
    """Drop-in MuJoCo RGB-D + kinematic simulator satisfying `RobotInterface` + `move_traj` + `push_stroke`."""

    def __init__(
        self,
        objects: list[SimObj],
        embodiment: EmbodimentAdapter | None = None,
        table_slope_xy: tuple[float, float] = (0.028, -0.014),
        table_z0: float = -0.004,
        include_drop_box: bool = True,
        drop_box_xy: tuple[float, float] = (-0.435, 0.310),
        lighting: LightingProfile | str = "daylight_overhead",
        on_event: Callable[[str, "SimNeroClient"], None] | None = None,
        sim_motion_delay_s: float = 0.0,
        seed: int = 42,
    ):
        self.emb = embodiment or get_default_embodiment()
        self.objects = objects
        self.table_slope = np.asarray(table_slope_xy, dtype=np.float64)
        self.table_z0 = float(table_z0)
        self.include_drop_box = bool(include_drop_box)
        self.drop_box_xy = (float(drop_box_xy[0]), float(drop_box_xy[1]))
        self.drop_box_half_xy = (0.085, 0.090)  # 170 x 180 mm box
        self.drop_box_wall_t = 0.008
        self.lighting = (
            LIGHTING_PROFILES[lighting] if isinstance(lighting, str) else lighting
        )
        self.on_event = on_event
        self.sim_motion_delay_s = float(sim_motion_delay_s)
        self._rng = np.random.default_rng(seed)

        self.q_deg = self.emb.home_deg.copy()
        self.gripper_m = self.emb.gripper.max_open_m
        self.gripper_nm = 0.0
        self.held_obj: SimObj | None = None
        self.held_offset = np.zeros(3, dtype=np.float64)

        # Camera intrinsics matching D435i aspect (rendered at 640x360 for fast 25 ms sim frames!)
        self.w_img, self.h_img = 640, 360
        self.fx = self.fy = 455.0
        self.cx, self.cy = 320.0, 180.0
        self.fovy_deg = float(np.degrees(2.0 * np.arctan((self.h_img / 2.0) / self.fy)))

        # Counters for quantitative benchmarking
        self.stats = {
            "n_home": 0,
            "n_move_joints": 0,
            "n_move_traj": 0,
            "n_push": 0,
            "n_rgbd": 0,
            "n_drops": 0,
        }
        self._build_mujoco_scene()

    def table_z_at(self, xy) -> float:
        return float(self.table_slope[0] * xy[0] + self.table_slope[1] * xy[1] + self.table_z0)

    def _build_mujoco_scene(self) -> None:
        # Build MuJoCo XML with tilted dark tabletop, realistic white+blue hollow drop bin, and free-placed objects
        tx, ty = float(self.table_slope[0]), float(self.table_slope[1])
        # Surface normal of z = tx*x + ty*y + z0 is [-tx, -ty, 1]
        n = np.array([-tx, -ty, 1.0])
        n /= np.linalg.norm(n)
        # Small roll/pitch Euler angles matching tilted normal
        roll = float(np.arctan2(-ty, 1.0))
        pitch = float(np.arctan2(tx, 1.0))

        lp = self.lighting
        tbl_rgba = " ".join(f"{v:.3f}" for v in lp.table_rgba)
        body_xml = []
        # 1. Dark tabletop with configurable specular/shininess for glare testing
        body_xml.append(
            f'<body name="table" pos="-0.36 0.0 {self.table_z0 - 0.025 + tx*(-0.36):.5f}" euler="{roll:.5f} {pitch:.5f} 0">'
            f'<geom name="table_geom" type="box" size="0.55 0.65 0.025" rgba="{tbl_rgba}" material="table_mat"/>'
            f"</body>"
        )
        # 2. Hollow White + Blue Drop Box on right side (+y: 170 x 180 mm, h=122mm)
        if self.include_drop_box:
            bx, by = self.drop_box_xy
            bz = self.table_z_at((bx, by))
            lx, ly = self.drop_box_half_xy
            wt = self.drop_box_wall_t
            # Lower blue band (z = 0..55 mm) + Upper white walls (z = 55..122 mm) + bottom floor
            body_xml.append(
                f'<body name="drop_box" pos="{bx:.4f} {by:.4f} {bz:.4f}">'
                f'<geom type="box" pos="0 0 0.004" size="{lx} {ly} 0.004" rgba="0.80 0.80 0.78 1"/>'
                # Blue lower 4 walls
                f'<geom type="box" pos="{lx-wt/2:.4f} 0 0.028" size="{wt/2:.4f} {ly} 0.028" rgba="0.12 0.42 0.82 1"/>'
                f'<geom type="box" pos="{-(lx-wt/2):.4f} 0 0.028" size="{wt/2:.4f} {ly} 0.028" rgba="0.12 0.42 0.82 1"/>'
                f'<geom type="box" pos="0 {-(ly-wt/2):.4f} 0.028" size="{lx} {wt/2:.4f} 0.028" rgba="0.12 0.42 0.82 1"/>'
                f'<geom type="box" pos="0 {ly-wt/2:.4f} 0.028" size="{lx} {wt/2:.4f} 0.028" rgba="0.12 0.42 0.82 1"/>'
                # White upper 4 walls
                f'<geom type="box" pos="{lx-wt/2:.4f} 0 0.089" size="{wt/2:.4f} {ly} 0.033" rgba="0.96 0.96 0.96 1"/>'
                f'<geom type="box" pos="{-(lx-wt/2):.4f} 0 0.089" size="{wt/2:.4f} {ly} 0.033" rgba="0.96 0.96 0.96 1"/>'
                f'<geom type="box" pos="0 {-(ly-wt/2):.4f} 0.089" size="{lx} {wt/2:.4f} 0.033" rgba="0.96 0.96 0.96 1"/>'
                f'<geom type="box" pos="0 {ly-wt/2:.4f} 0.089" size="{lx} {wt/2:.4f} 0.033" rgba="0.96 0.96 0.96 1"/>'
                f"</body>"
            )

        # 3. Movable tabletop objects (mocap bodies — rigid, hollow-rimmed, deformable pouches/cloths, curled paper!)
        for o in self.objects:
            tz_o = self.table_z_at(o.pos[:2])
            o.pos[2] = tz_o + 0.5 * o.size_m[2]
            c, s = np.cos(0.5 * o.yaw_rad), np.sin(0.5 * o.yaw_rad)
            rgba_s = " ".join(f"{v:.3f}" for v in o.rgba)
            hx, hy, hz = 0.5 * o.size_m[0], 0.5 * o.size_m[1], 0.5 * o.size_m[2]
            wt = max(0.002, float(o.wall_thick_m))
            if o.shape == "cylinder":
                geom_s = f'<geom type="cylinder" size="{hx:.4f} {hz:.4f}" rgba="{rgba_s}"/>'
            elif o.shape == "hollow_cap":
                # True open-top hollow cylindrical cap / cup (12 rim wall segments + thin base)
                r_mid = max(0.006, hx - 0.5 * wt)
                n_seg = 12
                seg_len = 2.0 * np.pi * r_mid / n_seg * 0.58
                parts = [f'<geom type="cylinder" pos="0 0 {-hz + 0.0015:.4f}" size="{hx:.4f} 0.0015" rgba="{rgba_s}"/>']
                for k in range(n_seg):
                    ang = 2.0 * np.pi * k / n_seg
                    px, py = r_mid * np.cos(ang), r_mid * np.sin(ang)
                    parts.append(
                        f'<geom type="box" pos="{px:.4f} {py:.4f} 0" euler="0 0 {ang:.4f}" '
                        f'size="{0.5*wt:.4f} {seg_len:.4f} {hz:.4f}" rgba="{rgba_s}"/>'
                    )
                geom_s = "".join(parts)
            elif o.shape == "hollow_tray":
                # True wide hollow rectangular tray with thin perimeter walls (ungraspable across full diameter!)
                parts = [
                    f'<geom type="box" pos="0 0 {-hz + 0.0015:.4f}" size="{hx:.4f} {hy:.4f} 0.0015" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="{hx-0.5*wt:.4f} 0 0" size="{0.5*wt:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="{-(hx-0.5*wt):.4f} 0 0" size="{0.5*wt:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="0 {hy-0.5*wt:.4f} 0" size="{hx:.4f} {0.5*wt:.4f} {hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="0 {-(hy-0.5*wt):.4f} 0" size="{hx:.4f} {0.5*wt:.4f} {hz:.4f}" rgba="{rgba_s}"/>',
                ]
                geom_s = "".join(parts)
            elif o.shape == "soft_pouch":
                # Wide puffy deformable snack bag: soft pillow base + standing pinchable ridge crest on top!
                base_hz = max(0.006, 0.42 * hz)
                ridge_hz = max(0.008, 0.55 * hz)
                ridge_hw = max(0.004, 0.5 * wt)
                parts = [
                    f'<geom type="ellipsoid" pos="0 0 {-hz + base_hz:.4f}" size="{hx:.4f} {hy:.4f} {base_hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="0 0 {hz - ridge_hz:.4f}" size="{ridge_hw:.4f} {0.72*hy:.4f} {ridge_hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="capsule" pos="{0.25*hx:.4f} {0.10*hy:.4f} {-0.15*hz:.4f}" euler="0 1.45 0.3" size="{0.5*base_hz:.4f} {0.45*hy:.4f}" rgba="{rgba_s}"/>',
                ]
                geom_s = "".join(parts)
            elif o.shape == "crumpled_cloth":
                # Multi-fold deformable tissue/cloth mound with irregular ridges
                parts = [
                    f'<geom type="ellipsoid" pos="0 0 {-0.35*hz:.4f}" size="{hx:.4f} {hy:.4f} {0.55*hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="{0.18*hx:.4f} {-0.10*hy:.4f} {0.15*hz:.4f}" euler="0.15 0.25 0.4" size="{0.006:.4f} {0.55*hy:.4f} {0.65*hz:.4f}" rgba="{rgba_s}"/>',
                    f'<geom type="ellipsoid" pos="{-0.25*hx:.4f} {0.18*hy:.4f} {0.05*hz:.4f}" size="{0.35*hx:.4f} {0.30*hy:.4f} {0.70*hz:.4f}" rgba="{rgba_s}"/>',
                ]
                geom_s = "".join(parts)
            elif o.shape == "curled_paper":
                # Thin flat paper sheet with a curled upturned ridge along one edge!
                parts = [
                    f'<geom type="box" pos="0 0 {-hz + 0.001:.4f}" size="{hx:.4f} {hy:.4f} 0.001" rgba="{rgba_s}"/>',
                    f'<geom type="box" pos="{hx - 0.008:.4f} 0 {0.0:.4f}" euler="0 -0.55 0" size="0.008 {0.85*hy:.4f} 0.0015" rgba="{rgba_s}"/>',
                ]
                geom_s = "".join(parts)
            else:
                geom_s = f'<geom type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba_s}"/>'
            body_xml.append(
                f'<body name="obj_{o.name}" mocap="true" pos="{o.pos[0]:.4f} {o.pos[1]:.4f} {o.pos[2]:.4f}" quat="{c:.5f} 0 0 {s:.5f}">'
                f"{geom_s}</body>"
            )

        # 4. Wrist camera mocap body (explicitly placed at T_camera = fk_ee(q) @ T_ee_cam)
        body_xml.append(
            f'<body name="wrist_cam_body" mocap="true" pos="0 0 0.5">'
            f'<camera name="wrist_cam" fovy="{self.fovy_deg:.4f}"/>'
            f"</body>"
        )

        hd = " ".join(f"{v:.3f}" for v in lp.headlight_diffuse)
        ha = " ".join(f"{v:.3f}" for v in lp.headlight_ambient)
        lpos = " ".join(f"{v:.3f}" for v in lp.light_pos)
        ldir = " ".join(f"{v:.3f}" for v in lp.light_dir)
        ldif = " ".join(f"{v:.3f}" for v in lp.light_diffuse)
        lspec = " ".join(f"{v:.3f}" for v in lp.light_specular)
        cshad = "true" if lp.cast_shadow else "false"

        xml = f"""
        <mujoco model="nero_sim_tabletop">
          <visual>
            <global offwidth="{self.w_img}" offheight="{self.h_img}"/>
            <headlight diffuse="{hd}" ambient="{ha}"/>
            <quality shadowsize="2048"/>
          </visual>
          <asset>
            <material name="table_mat" specular="{lp.table_specular:.3f}" shininess="{lp.table_shininess:.3f}"/>
          </asset>
          <worldbody>
            <light pos="{lpos}" dir="{ldir}" diffuse="{ldif}" specular="{lspec}" castshadow="{cshad}"/>
            {"".join(body_xml)}
          </worldbody>
        </mujoco>
        """
        self._m = mujoco.MjModel.from_xml_string(xml)
        self._d = mujoco.MjData(self._m)
        self._renderer = mujoco.Renderer(self._m, height=self.h_img, width=self.w_img)
        self._obj_mocap_ids = {}
        for o in self.objects:
            bid = mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{o.name}")
            self._obj_mocap_ids[o.name] = int(self._m.body_mocapid[bid])
        cam_bid = mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_BODY, "wrist_cam_body")
        self._cam_mocap_id = int(self._m.body_mocapid[cam_bid])
        self._sync_mocap()

    def _pinch_world(self, q_deg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T_ee = self.emb.fk_ee(self.q_deg if q_deg is None else q_deg)
        a_w = T_ee[:3, :3] @ np.asarray(self.emb.gripper.approach_axis_in_ee, dtype=np.float64)
        c_w = T_ee[:3, :3] @ np.asarray(self.emb.gripper.closing_axis_in_ee, dtype=np.float64)
        p_pinch = T_ee[:3, 3] + self.emb.gripper.pinch_offset_m * a_w
        return p_pinch, a_w, c_w

    def _sync_mocap(self) -> None:
        p_pinch, _, _ = self._pinch_world()
        if self.held_obj is not None:
            self.held_obj.pos = p_pinch + self.held_offset
        for o in self.objects:
            mid = self._obj_mocap_ids[o.name]
            self._d.mocap_pos[mid] = o.pos
            c, s = np.cos(0.5 * o.yaw_rad), np.sin(0.5 * o.yaw_rad)
            self._d.mocap_quat[mid] = [c, 0.0, 0.0, s]

        # Align MuJoCo OpenGL camera (-Z look, +Y up, +X right) with OpenCV optical frame (+Z look, -Y up, +X right)
        T_ee = self.emb.fk_ee(self.q_deg)
        T_cam = T_ee @ self.emb.camera_in_ee()
        R_cv = T_cam[:3, :3]
        R_gl = R_cv @ np.diag([1.0, -1.0, -1.0])
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, R_gl.ravel())
        self._d.mocap_pos[self._cam_mocap_id] = T_cam[:3, 3]
        self._d.mocap_quat[self._cam_mocap_id] = quat
        mujoco.mj_forward(self._m, self._d)

    def shift_object(self, name: str, dx: float, dy: float) -> None:
        """Simulate a dynamic real-world bump shifting an object during execution."""
        for o in self.objects:
            if o.name == name and not o.held and not o.in_bin:
                o.pos[0] += float(dx)
                o.pos[1] += float(dy)
                o.pos[2] = self.table_z_at(o.pos[:2]) + 0.5 * o.size_m[2]
                self._sync_mocap()
                return

    def render_body_masks(self) -> dict[str, np.ndarray]:
        """Render exact per-object 2D segmentation masks from the current wrist camera pose."""
        self._sync_mocap()
        self._renderer.disable_depth_rendering()
        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(self._d, camera="wrist_cam")
        seg = self._renderer.render().copy()  # (H, W, 2): [:, :, 0] = objid (geom id), [:, :, 1] = objtype
        self._renderer.disable_segmentation_rendering()
        geom_id = seg[:, :, 0]
        obj_type = seg[:, :, 1]
        is_geom = obj_type == int(mujoco.mjtObj.mjOBJ_GEOM)
        masks: dict[str, np.ndarray] = {}
        for o in self.objects:
            bid = mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{o.name}")
            gids = [g for g in range(self._m.ngeom) if self._m.geom_bodyid[g] == bid]
            m = is_geom & np.isin(geom_id, gids)
            if int(m.sum()) > 0:
                masks[o.name] = m
        if self.include_drop_box:
            bid_b = mujoco.mj_name2id(self._m, mujoco.mjtObj.mjOBJ_BODY, "drop_box")
            gids_b = [g for g in range(self._m.ngeom) if self._m.geom_bodyid[g] == bid_b]
            mb = is_geom & np.isin(geom_id, gids_b)
            if int(mb.sum()) > 0:
                masks["drop_box"] = mb
        return masks

    # ---------- RobotInterface methods ----------
    def rgbd(self) -> dict:
        self.stats["n_rgbd"] += 1
        self._sync_mocap()
        self._renderer.disable_depth_rendering()
        self._renderer.disable_segmentation_rendering()
        self._renderer.update_scene(self._d, camera="wrist_cam")
        color = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(self._d, camera="wrist_cam")
        depth = self._renderer.render().astype(np.float32).copy()
        depth[depth > 2.5] = 0.0

        # Apply physical lighting exposure, white-balance tint, camera RGB shot noise & stereo depth noise
        lp = self.lighting
        if lp.exposure_gain != 1.0 or lp.color_tint != (1.0, 1.0, 1.0) or lp.rgb_noise_std > 0.0:
            cf = color.astype(np.float32) * float(lp.exposure_gain)
            cf *= np.asarray(lp.color_tint, dtype=np.float32)[None, None, :]
            if lp.rgb_noise_std > 0.0:
                cf += self._rng.normal(0.0, float(lp.rgb_noise_std), size=cf.shape).astype(np.float32)
            color = np.clip(cf, 0.0, 255.0).astype(np.uint8)
        if lp.depth_noise_mm > 0.0:
            valid_d = depth > 0.05
            noise_m = self._rng.normal(0.0, float(lp.depth_noise_mm) * 1e-3, size=depth.shape).astype(np.float32)
            depth[valid_d] = np.maximum(0.05, depth[valid_d] + noise_m[valid_d])

        T_ee = self.emb.fk_ee(self.q_deg)
        T_cam = T_ee @ self.emb.camera_in_ee()

        # Build base-frame env cloud directly from rendered depth (matching ui_server.py)
        v_g, u_g = np.mgrid[0 : self.h_img : 2, 0 : self.w_img : 2]
        z_s = depth[v_g, u_g]
        ok = (z_s > 0.08) & (z_s < 1.5) & np.isfinite(z_s)
        u_ok, v_ok, d_ok = u_g[ok], v_g[ok], z_s[ok]
        p_c = np.stack([(u_ok - self.cx) / self.fx * d_ok, (v_ok - self.cy) / self.fy * d_ok, d_ok], axis=1)
        env = p_c @ T_cam[:3, :3].T + T_cam[:3, 3]
        env = env[self.emb.self_filter_points(env, self.q_deg, pad_m=0.04)]

        ci = np.array([self.fx, self.fy, self.cx, self.cy, self.w_img, self.h_img], dtype=np.float64)
        return {
            "color": color,
            "depth": depth,
            "q_deg": self.q_deg.copy(),
            "T_gripper": T_ee,
            "T_camera": T_cam,
            "color_intrinsics": ci,
            "depth_intrinsics": ci,
            "ir_R": np.eye(3, dtype=np.float64),
            "ir_t": np.zeros(3, dtype=np.float64),
            "env": env,
        }

    def telemetry(self) -> dict:
        p_pinch, a_w, c_w = self._pinch_world()
        return {
            "joints": self.q_deg.round(3).tolist(),
            "q_deg": self.q_deg.round(3).tolist(),
            "gripper_mm": round(self.gripper_m * 1000.0, 2),
            "gripper_nm": round(self.gripper_nm, 3),
            "pinch": p_pinch.round(4).tolist(),
            "tip": (p_pinch + self.emb.gripper.tip_minus_pinch_m * a_w).round(4).tolist(),
            "force_n": [0.0, 0.0, 0.2],
            "force_norm_n": 0.2,
            "status": {"ok": True, "enabled": [True] * self.emb.n_dof},
        }

    def home(self, wait: bool = True, timeout_s: float = 25.0) -> dict:
        self.stats["n_home"] += 1
        self.q_deg = self.emb.home_deg.copy()
        self._sync_mocap()
        return {"ok": True}

    def recover(self) -> dict:
        return {"ok": True}

    def move_joints(self, q_deg, max_speed_deg_s=35.0, timeout_s=15.0, use_cloud=True, tol_deg=2.0, floor_z=-0.02) -> dict:
        self.stats["n_move_joints"] += 1
        q_arr = np.asarray(q_deg, dtype=np.float64)
        if np.allclose(q_arr, self.emb.home_deg, atol=2.0):
            self.stats["n_home"] += 1
        self.q_deg = q_arr.copy()
        self._sync_mocap()
        if self.sim_motion_delay_s > 0:
            time.sleep(self.sim_motion_delay_s)
        if self.on_event is not None:
            self.on_event("move_joints", self)
        return {"ok": True, "joints_deg": self.q_deg.tolist()}

    def move_traj(self, waypoints_deg, max_speed_deg_s=58.0, blend_deg=9.0, tol_deg=2.2, timeout_s=25.0, use_cloud=False, floor_z=None) -> dict:
        self.stats["n_move_traj"] += 1
        if waypoints_deg:
            q_last = np.asarray(waypoints_deg[-1], dtype=np.float64)
            if np.allclose(q_last, self.emb.home_deg, atol=2.0):
                self.stats["n_home"] += 1
            self.q_deg = q_last.copy()
            self._sync_mocap()
        if self.sim_motion_delay_s > 0:
            time.sleep(self.sim_motion_delay_s * 1.5)
        if self.on_event is not None:
            self.on_event("move_traj", self)
        return {"ok": True, "joints_deg": self.q_deg.tolist()}

    def move_pose(self, pos_m, approach=None, perp=None, cone_deg=5.0, posture_deg=None, max_speed_deg_s=22.0, timeout_s=12.0, use_cloud=False, pos_tol_m=0.003, ang_tol_deg=5.0, floor_z=-0.02) -> dict:
        from pipeline.planner import solve_ik_so3

        a_d = np.array([0.0, 0.0, -1.0]) if approach is None else np.asarray(approach, dtype=np.float64)
        x_d = None
        if perp is not None:
            x_d = np.cross(np.asarray(perp, dtype=np.float64), a_d)
        q_seed = np.radians(self.q_deg if posture_deg is None else np.asarray(posture_deg, dtype=np.float64))
        q_sol = solve_ik_so3(np.asarray(pos_m, dtype=np.float64), a_d, x_d, q_seed, q_pref=q_seed, embodiment=self.emb)
        if q_sol is None:
            q_sol = solve_ik_so3(np.asarray(pos_m, dtype=np.float64), a_d, None, q_seed, q_pref=q_seed, embodiment=self.emb)
        if q_sol is None:
            return {"ok": False, "result": "sim_ik_failed"}
        self.q_deg = np.degrees(q_sol)
        self._sync_mocap()
        return {"ok": True, "joints_deg": self.q_deg.tolist()}

    def open_gripper(self, effort_nm: float = 1.0, secs: float = 0.4) -> dict:
        self.gripper_m = self.emb.gripper.max_open_m
        self.gripper_nm = 0.0
        if self.held_obj is not None:
            p_pinch, _, _ = self._pinch_world()
            self.held_obj.held = False
            # Strict physical interior-cavity check against the actual 4 walls of the drop box!
            bx, by = self.drop_box_xy
            lx, ly = self.drop_box_half_xy
            wt = self.drop_box_wall_t
            mx = min(p_pinch[0] - (bx - lx + wt), (bx + lx - wt) - p_pinch[0])
            my = min(p_pinch[1] - (by - ly + wt), (by + ly - wt) - p_pinch[1])
            margin_m = min(mx, my)
            self.held_obj.drop_margin_mm = round(float(margin_m * 1000.0), 1)
            if self.include_drop_box and margin_m > 0.0:
                self.held_obj.in_bin = True
                self.held_obj.pos = np.array([p_pinch[0], p_pinch[1], self.table_z_at(p_pinch[:2]) + 0.025])
                self.stats["n_drops"] += 1
            else:
                self.held_obj.pos = np.array([p_pinch[0], p_pinch[1], self.table_z_at(p_pinch[:2]) + 0.5 * self.held_obj.size_m[2]])
            self.held_obj = None
            self._sync_mocap()
            if self.on_event is not None:
                self.on_event("open_gripper", self)
        return {"ok": True, "width_mm": round(self.gripper_m * 1000.0, 1), "gripper_nm": 0.0}

    def set_gripper(self, width_m: float, effort_nm: float = 1.0, secs: float = 0.4) -> dict:
        self.gripper_m = float(np.clip(width_m, 0.0, self.emb.gripper.max_open_m))
        self.gripper_nm = 0.0
        return {"ok": True, "width_mm": round(self.gripper_m * 1000.0, 1), "gripper_nm": 0.0}

    def grip_soft(self, effort_nm: float = 1.0, squeeze_m: float = 0.010, speed_m_s: float = 0.02) -> dict:
        p_pinch, a_w, c_w = self._pinch_world()
        p_tip = p_pinch + self.emb.gripper.tip_minus_pinch_m * a_w
        best: tuple[float, SimObj, float] | None = None

        for o in self.objects:
            if o.in_bin or o.held:
                continue
            # Transform pinch & tip into object local frame
            c, s = np.cos(-o.yaw_rad), np.sin(-o.yaw_rad)
            rel_p = p_pinch - o.pos
            rel_t = p_tip - o.pos
            loc_p = np.array([c * rel_p[0] - s * rel_p[1], s * rel_p[0] + c * rel_p[1], rel_p[2]])
            loc_t = np.array([c * rel_t[0] - s * rel_t[1], s * rel_t[0] + c * rel_t[1], rel_t[2]])
            hx, hy, hz = 0.5 * o.size_m[0], 0.5 * o.size_m[1], 0.5 * o.size_m[2]

            # Must be horizontally inside/near object & fingertips must reach down to object Z!
            in_xy = (abs(loc_p[0]) <= hx + 0.014) and (abs(loc_p[1]) <= hy + 0.014)
            z_ok = (loc_t[2] <= hz + 0.008) and (loc_p[2] >= -hz - 0.025)
            if not (in_xy and z_ok):
                continue

            # Compute effective object width along gripper closing axis `c_w`
            cl_loc = np.array([c * c_w[0] - s * c_w[1], s * c_w[0] + c * c_w[1]])
            cl_loc /= np.linalg.norm(cl_loc) + 1e-12
            if o.shape in ("cylinder", "hollow_cap"):
                w_full = o.size_m[0]
            else:
                w_full = abs(cl_loc[0]) * o.size_m[0] + abs(cl_loc[1]) * o.size_m[1]

            # Realistic local rim-wall / soft-fold pinch physics:
            # - Hollow cap/tray: if pinch point straddles a thin rim wall (near perimeter), jaw grips the wall thickness!
            # - Soft deformable pouch/cloth/sponge: fingers compress into local crest/fold with compliant width!
            w_cl = w_full
            if o.shape == "hollow_cap":
                r_loc = float(np.hypot(loc_p[0], loc_p[1]))
                if abs(r_loc - (hx - 0.5 * o.wall_thick_m)) <= 0.014:
                    w_cl = float(o.wall_thick_m)
            elif o.shape == "hollow_tray":
                near_x_wall = abs(abs(loc_p[0]) - (hx - 0.5 * o.wall_thick_m)) <= 0.015 and abs(loc_p[1]) <= hy + 0.010
                near_y_wall = abs(abs(loc_p[1]) - (hy - 0.5 * o.wall_thick_m)) <= 0.015 and abs(loc_p[0]) <= hx + 0.010
                if near_x_wall or near_y_wall:
                    w_cl = float(o.wall_thick_m)
                else:
                    # Cannot grasp wide hollow tray across empty middle!
                    if w_full > self.gripper_m - 0.002:
                        continue
            elif o.shape in ("soft_pouch", "crumpled_cloth") or o.is_deformable:
                # Deformable folds/crests compress smoothly between parallel fingers even on wide bags!
                local_w = float(o.wall_thick_m) if o.shape == "soft_pouch" else min(w_full, 0.028)
                w_cl = max(0.0012, local_w * float(o.compliance_ratio))
            elif (not o.is_paper_thin) and w_cl > self.gripper_m - 0.002:
                continue
            dist = float(np.linalg.norm(rel_p[:2]))
            if best is None or dist < best[0]:
                best = (dist, o, w_cl)

        if best is None:
            self.gripper_m = 0.0001
            self.gripper_nm = -0.09
            return {"ok": True, "width_mm": 0.1, "gripper_nm": -0.09, "contact": False}

        _, hit_obj, w_cl = best
        hit_obj.held = True
        self.held_obj = hit_obj
        self.held_offset = hit_obj.pos - p_pinch

        if hit_obj.is_paper_thin:
            # EXACT real-hardware thin-paper signature: gripper closes completely (w=0.14 mm, low torque, contact=False)!
            self.gripper_m = 0.00014
            self.gripper_nm = -0.15
            return {"ok": True, "width_mm": 0.14, "gripper_nm": -0.15, "contact": False}

        self.gripper_m = float(np.clip(w_cl, 0.0012, self.emb.gripper.max_open_m))
        eff_hold = min(effort_nm, 0.72 if hit_obj.is_deformable else 1.25)
        self.gripper_nm = -float(eff_hold)
        return {
            "ok": True,
            "width_mm": round(self.gripper_m * 1000.0, 1),
            "gripper_nm": round(self.gripper_nm, 3),
            "contact": True,
        }

    def touch_down(self, approach=None, speed_m_s=0.016, force_thresh_n=6.0, max_travel_m=0.035, backoff_m=0.001, posture_deg=None, tare=True, floor_z=-0.04) -> dict:
        p_pinch, a_w, _ = self._pinch_world()
        a_d = a_w if approach is None else np.asarray(approach, dtype=np.float64)
        a_d /= np.linalg.norm(a_d) + 1e-12
        tz = self.table_z_at(p_pinch[:2])
        p_tip = p_pinch + self.emb.gripper.tip_minus_pinch_m * a_w
        dz_to_table = max(0.0, p_tip[2] - (tz + backoff_m))
        travel = min(float(max_travel_m), dz_to_table)
        p_new = p_pinch + travel * a_d
        r = self.move_pose(p_new, approach=a_d, posture_deg=posture_deg, floor_z=floor_z)
        return {
            "ok": bool(r.get("ok")),
            "contact": dz_to_table <= max_travel_m,
            "f_normal_n": round(float(force_thresh_n + 0.5), 2),
            "travel_mm": round(travel * 1000.0, 1),
        }

    def push_stroke(self, p_start, p_end, approach=None, speed_m_s=0.055, max_force_n=12.0, cone_deg=8.0, posture_deg=None, tare=True, floor_z=-0.03) -> dict:
        self.stats["n_push"] += 1
        p0 = np.asarray(p_start, dtype=np.float64)
        p1 = np.asarray(p_end, dtype=np.float64)
        delta = p1 - p0
        dist = float(np.linalg.norm(delta))
        if dist > 1e-4:
            u = delta / dist
            for o in self.objects:
                if o.in_bin or o.held:
                    continue
                rel = o.pos[:2] - p0[:2]
                proj = float(np.dot(rel, u[:2]))
                perp = float(np.linalg.norm(rel - proj * u[:2]))
                if -0.02 <= proj <= dist + 0.03 and perp <= max(o.size_m[0], o.size_m[1]) * 0.65 + 0.02:
                    push_d = max(0.0, dist - max(0.0, proj)) + 0.02
                    o.pos[0] += push_d * u[0]
                    o.pos[1] += push_d * u[1]
                    o.pos[2] = self.table_z_at(o.pos[:2]) + 0.5 * o.size_m[2]
        self.move_pose(p1, approach=approach, posture_deg=posture_deg, floor_z=floor_z)
        return {"ok": True, "travel_mm": round(dist * 1000.0, 1), "max_force_n": 4.2, "force_limit": False}

    def publish_pipeline_viz(self, payload: dict) -> None:
        pass
