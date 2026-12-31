"""NERO dynamics, physical tabletop and materials. Lengths in the parts catalog are mm."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
HOME = np.deg2rad([0, -86, 0, 121, 0, 0, 70])
BIN = np.array([-0.435, 0.310])
INSIDE = np.array([0.077, 0.082])
RIM = 0.122
STEP = 0.001
SNOW = ".94 .935 .89"
INK = ".063 .079 .104"
SILVER = ".58 .64 .70"
MINT = ".62 .82 .29"
PET = ".59 .79 .86"
AMBER = ".96 .46 .074"
AQUA = ".058 .53 .56"
RED = ".84 .23 .13"
BLUE = ".14 .37 .78"


@dataclass(frozen=True)
class Part:
    name: str
    x: float
    y: float
    yaw: float
    grams: float
    height: float
    friction: float = 0.65
    tint: str = AMBER
    release: float = 0.0
    velocity: tuple = (0.0, 0.0, 0.0)
    spin: float = 0.0
    z: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    scale: float = 1.0


DESK = (
    Part("Cap", -256, 116, 0, 4, 14),
    Part("Lid", -341, 95, 0, 8, 18),
    Part("Spoon", -422, 146, 6, 23, 12, 0.52),
    Part("Punnet", -313, -1, -10, 14, 37, 0.58),
    Part("Badge", -354, -105, -9, 12, 6),
    Part("Clip", -322, -202, 26, 37, 47),
    Part("Tissue", -466, -6, -12, 5, 54, 0.74),
    Part("Scrap", -446, -185, 7, 2, 26, 0.74),
)
TIGHT = tuple(
    replace(o, x=-412, y=174)
    if o.name == "Spoon"
    else replace(o, x=-354, y=108)
    if o.name == "Lid"
    else o
    for o in DESK
)
CATALOG = {o.name: o for o in DESK}


def vec(a):
    return " ".join(f"{x:.10g}" for x in np.asarray(a).ravel())


def quat(angles):
    return vec(
        Rotation.from_euler("xyz", angles, degrees=True).as_quat(scalar_first=True)
    )


def shape(body, kind, pos, size, color, angles=(0, 0, 0), visual=False, **kw):
    if visual:
        kw.update(contype="0", conaffinity="0", mass="0")
    if color is None:
        color = "0 0 0"
        kw.update(group="3", rgba="0 0 0 0")
    else:
        kw.update(rgba=color + " 1")
    return ET.SubElement(
        body,
        "geom",
        type=kind,
        size=vec(np.asarray(size) * 0.001),
        pos=vec(np.asarray(pos) * 0.001),
        quat=quat(angles),
        **kw,
    )


# URDF hand-eye estimate. The optical axis and the D435i CAD share a single pose.
SENSOR_POS = np.array([-76.7, 1.7, 26.9])
SENSOR_ROT = Rotation.from_euler("xyz", [-0.4075, -0.0167, -1.5626])


def wrist(body):
    """Native viewer details. Collision still uses the calibrated URDF envelope."""
    for g in body.findall("geom"):
        g.attrib.update(group="3", rgba="0 0 0 0")

    def feature(kind, local, size, color, angle=(0, 0, 0)):
        p = SENSOR_POS + SENSOR_ROT.apply(local)
        R = SENSOR_ROT * Rotation.from_euler("xyz", angle, degrees=True)
        g = shape(body, kind, p, size, color, visual=True, group="2")
        g.set("quat", vec(R.as_quat(scalar_first=True)))

    def pill(z, r, h, color):
        feature("box", (0, 0, z), (32.5, r, h), color)
        for sign in (-1, 1):
            feature("cylinder", (32.5 * sign, 0, z), (r, h), color)

    pill(-11.45, 11.7, 1, INK)
    pill(0.5, 12.5, 11.5, SNOW)
    pill(12.1, 10.9, 0.28, ".009 .016 .026")
    for x in [-25, 12.5, 25, -8.2]:
        feature("cylinder", (x, 0, 12.5), (5.15, 0.18), ".21 .23 .26")
        feature("cylinder", (x, 0, 12.8), (4.24, 0.21), ".029 .049 .069")
        feature(
            "cylinder",
            (x, 0, 13.1),
            (2.9, 0.15),
            ".29 .051 .072" if x == -8.2 else ".026 .13 .19",
        )
        feature("cylinder", (x + 0.9, 0.9, 13.3), (0.7, 0.09), SILVER)
    feature("cylinder", (34, 0, 12.68), (0.61, 0.34), MINT)
    for x in np.linspace(-27.2, 27.2, 18):
        for side in [-1, 1]:
            feature("box", (x, side * 12.5, -0.5), (0.62, 0.18, 3.3), INK)
    feature("box", (49, 0, -8), (5, 5.2, 6), INK)
    feature("cylinder", (49, 0, -26), (3.2, 14), INK)
    for z in (-16, -18, -20, -22):
        feature("cylinder", (49, 0, z), (4, 0.63), INK)
    for y in [-18, 18]:
        shape(body, "box", (-58, y, 7), (28, 2.2, 5), INK, visual=True, group="2")
        shape(body, "box", (-76, y, 7), (11, 3, 4), INK, visual=True, group="2")
        shape(body, "cylinder", (-78, y, 2), (3.3, 2), SILVER, visual=True, group="2")
    shape(body, "box", (-53, 0, 2.2), (31, 23, 2.2), INK, visual=True, group="2")


@cache
def robot_source():
    # Retain joint/mesh transforms and inertias from the exact URDF. No file exports.
    assets = ROOT / "assets"
    urdf = ET.parse(assets / "nero_gripper.urdf").getroot()
    tag = ET.SubElement(urdf, "mujoco")
    ET.SubElement(
        tag,
        "compiler",
        meshdir=str(assets / "meshes"),
        fusestatic="false",
        strippath="true",
    )
    spec = mj.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    root.find("compiler").set("autolimits", "true")
    act = ET.SubElement(root, "actuator")
    for i, (kp, kv, ar) in enumerate(
        zip(
            [1850, 2200, 1550, 1450, 520, 450, 300],
            [55, 68, 44, 42, 12, 10, 6],
            [0.07, 0.09, 0.06, 0.055, 0.02, 0.018, 0.012],
        ),
        1,
    ):
        j = f"joint{i}"
        root.find(f".//joint[@name='{j}']").set("armature", str(ar))
        ET.SubElement(
            act,
            "position",
            joint=j,
            name=j,
            kp=str(kp),
            kv=str(kv),
            forcerange="-100 100",
        )
    for i, b in enumerate(root.iter("body")):
        b.set("gravcomp", "1")
        for g in b.findall("geom"):
            g.attrib.update(
                contype="2",
                conaffinity="3",
                rgba=(".20 .229 .258 1" if i in (1, 3, 5, 7, 9) else ".10 .12 .145 1"),
            )
        if b.get("name") == "wrist_camera":
            wrist(b)
    base = root.find(".//body[@name='gripper_base']")
    ET.SubElement(base, "site", name="tcp", pos="0 0 .118", size=".001", rgba="0 0 0 0")
    r = SENSOR_ROT * Rotation.from_euler("x", np.pi)
    lens = 0.001 * (SENSOR_POS + SENSOR_ROT.apply([0, 0, 7.5]))
    ET.SubElement(
        base,
        "camera",
        name="wrist",
        pos=vec(lens),
        quat=vec(r.as_quat(scalar_first=True)),
        fovy="43.17",
    )
    for i in (1, 2):
        b = base.find(f"body[@name='finger{i}']")
        # Portion of the fingertip actually covered in high-friction rubber.
        b.find("geom").attrib.update(
            contype="0", conaffinity="0", rgba=".076 .092 .11 1"
        )
        shape(
            b,
            "box",
            (0, -18, 5),
            (12.8, 17.9, 5),
            None,
            name=f"pad{i}",
            contype="2",
            conaffinity="3",
            friction="1.05 .005 .00015",
            condim="4",
            priority="2",
            solref=".0025 1",
            solimp=".965 .997 .0007",
        )
        shape(
            b,
            "box",
            (0, -50, 7),
            (16, 14, 7),
            None,
            name=f"shank{i}",
            contype="2",
            conaffinity="3",
        )
        shape(b, "box", (0, -68, 13), (24, 7, 13), None, contype="2", conaffinity="3")
        ET.SubElement(
            act,
            "position",
            joint=f"finger_joint{i}",
            name=f"jaw{i}",
            kp="3000",
            kv="30",
            forcerange="-6 6",
        )
    ET.SubElement(
        ET.SubElement(root, "contact"),
        "pair",
        geom1="pad1",
        geom2="pad2",
        condim="1",
        solref=".002 1",
        solimp=".99 .999 .0003",
    )
    # Convex hulls of the motor and flange interlock at these mechanical interfaces.
    for child, parent in [
        ("link1", "base_link"),
        ("link7", "link5"),
        ("flange_link", "link5"),
    ]:
        ET.SubElement(root.find("contact"), "exclude", body1=child, body2=parent)
    ET.SubElement(
        root,
        "option",
        timestep=str(STEP),
        integrator="discrete",
        cone="elliptic",
        impratio="12",
        iterations="15",
        tolerance="1e-9",
        gravity="0 0 -9.81",
    )
    ET.SubElement(root.find("option"), "flag", autoreset="disable")
    defs = ET.SubElement(root, "default")
    ET.SubElement(
        defs,
        "geom",
        condim="3",
        solref=".003 1",
        solimp=".955 .995 .0009",
        friction=".55 .001 .0001",
    )
    names = ("finger_joint1", "finger_joint2")
    for name in names:
        joint = root.find(f".//joint[@name='{name}']")
        if joint is None or joint.get("type") != "slide":
            raise ValueError("Expected a parallel-jaw gripper")
        joint.set("solreflimit", ".0022 1")
        joint.set("solimplimit", ".985 .998 .0001")
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "joint",
        name="jaw_drive",
        joint1=names[0],
        joint2=names[1],
        polycoef="0 -1 0 0 0",
        solref=".0022 1",
        solimp=".985 .998 .0001",
    )
    return ET.tostring(root, encoding="unicode")


def place(root):
    world = root.find("worldbody")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1600", offheight="960", fovy="37")
    ET.SubElement(vis, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(
        vis, "map", znear=".008", zfar="6", shadowscale="1.1", shadowclip="1.05"
    )
    ET.SubElement(
        vis,
        "headlight",
        ambient=".35 .36 .39",
        diffuse=".22 .22 .22",
        specular=".15 .15 .15",
    )
    ET.SubElement(root, "statistic", extent="1.52", center="-.21 0 .12")
    ET.SubElement(
        world,
        "light",
        type="directional",
        dir=".23 -.38 -1",
        pos="-.44 .5 1",
        diffuse=".52 .50 .46",
        specular=".36 .34 .31",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        type="directional",
        dir="-.7 .8 -.46",
        diffuse=".28 .31 .35",
        castshadow="false",
    )
    # Fixed 4:3 observer. The controller only requests wrist depth.
    ET.SubElement(
        world,
        "camera",
        name="tripod",
        pos="-.756 -1.415 .962",
        xyaxes=".922216 -.386675 0 .164460 .392234 .905045",
        fovy="31.11",
    )
    # Fixed calibration view for evaluation and for the inflight tossing experiments.
    ET.SubElement(
        world,
        "camera",
        name="survey",
        pos="-.36 0 .79",
        xyaxes="0 -1 0 1 0 0",
        fovy="38",
    )
    shape(
        world,
        "box",
        (-195, 0, -25),
        (435, 562, 25),
        ".142 .156 .176",
        name="table",
        friction=".48 .002 .0001",
    )
    shape(world, "box", (0, 0, 5), (67, 145, 5), INK)
    for x in (-42, 42):
        for y in (-117, 117):
            shape(world, "cylinder", (x, y, 12), (6, 3), SILVER, visual=True)
    shape(world, "box", (0, 0, -756), (2600, 2600, 8), ".42 .45 .49", name="floor")
    unit = ET.SubElement(world, "body", name="bin", pos=vec([*BIN, 0]))
    shape(unit, "box", (0, 0, 4), (85, 90, 4), SNOW, name="bottom")
    for sign in (-1, 1):
        for k, (x, y, a, b) in enumerate(
            [(81 * sign, 0, 4, 90), (0, 86 * sign, 77, 4)]
        ):
            shape(unit, "box", (x, y, 65), (a, b, 57), None, name=f"wall{sign}_{k}")
            for h, z, c in ((27.5, 27.5, ".081 .225 .64"), (33.5, 88.5, SNOW)):
                shape(unit, "box", (x, y, z), (a, b, h), c, visual=True)


def refined_grid(element, n):
    """Refine only the unloaded initial cloth. All new nodes are free dynamic degrees of freedom."""
    raw = np.fromstring(element.get("point"), sep=" ").reshape(9, 9, 3)
    u = np.arange(9)
    v = np.linspace(0, 8, n)
    points = np.stack(
        [RectBivariateSpline(u, u, w)(v, v) for w in raw.transpose(2, 0, 1)], axis=-1
    )
    points[:, :, 2] += raw[:, :, 2].min() - points[:, :, 2].min()
    tris = [
        [[i, i + 1, i + n], [i + 1, i + n + 1, i + n]]
        for i in range(n * (n - 1))
        if i % n < n - 1
    ]
    element.set("point", vec(points.reshape(-1, 3)))
    element.set("element", vec(tris))
    element.set("radius", ".0014")


def tissue(world, obj):
    big = obj.name == "Tissue"
    nx, ny = (9, 9) if big else (5, 6)
    x, y = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
    w, l = (60, 68) if big else (20, 24)
    z = obj.height * (
        0.55 * np.exp(-2.2 * (x * x + y * y))
        + 0.29 * np.cos(2.1 * np.pi * x + 0.4 * np.sin(5 * y))
        + 0.13 * np.sin(9 * y + x)
        + 0.05 * np.cos(11 * x - 5 * y)
    )
    points = np.stack(
        [
            w * (x * (1 - 0.12 * y * y) + 0.05 * np.sin(4 * y)),
            l * (y + 0.059 * np.cos(6 * x)),
            z - z.min() + 5,
        ],
        axis=2,
    ).reshape(-1, 3)
    if obj.name == "Ribbon":
        # A narrow corrugated strip. Each node has three free translations.
        nx, ny = 5, 12
        x, y = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
        z = obj.height * (0.47 * np.cos(3.7 * np.pi * y + 0.56 * x) + 0.18 * x * y)
        points = np.stack(
            [16 * x + 2 * np.sin(6 * y), 54 * y, z - z.min() + 4], axis=2
        ).reshape(-1, 3)
    points = points @ Rotation.from_euler("z", obj.yaw, degrees=True).as_matrix().T + [
        obj.x,
        obj.y,
        0,
    ]
    triangles = [
        [[i, i + 1, i + nx], [i + 1, i + nx + 1, i + nx]]
        for i in range(nx * (ny - 1))
        if i % nx < nx - 1
    ]
    b = ET.SubElement(
        world,
        "flexcomp",
        name=obj.name,
        type="direct",
        dim="2",
        point=vec(points * 0.001),
        element=vec(triangles),
        radius=".0016",
        mass=str(obj.grams * 0.001),
        rgba=SNOW + " 1",
        flatskin="false",
    )
    ET.SubElement(
        b,
        "contact",
        selfcollide="auto",
        friction=f"{obj.friction} .001 .0001",
        solref=".002 1",
        solimp=".99 .999 .0005",
        priority="3",
        condim="3",
    )
    if big:
        refined_grid(b, 13)
    ET.SubElement(b, "edge", equality="true", solref=".002 1", solimp=".993 .999 .0006")
    ET.SubElement(
        b,
        "elasticity",
        young="2600",
        poisson=".3",
        thickness=".002",
        elastic2d="bend",
        damping=".001",
    )


def objects(root, obj):
    world = root.find("worldbody")
    if obj.name in ("Tissue", "Scrap", "Ribbon"):
        tissue(world, obj)
        return
    z = obj.z or (obj.height * obj.scale / 2 + 1 if not obj.release else 350)
    b = ET.SubElement(
        world,
        "body",
        name=obj.name,
        pos=vec([obj.x * 0.001, obj.y * 0.001, z * 0.001]),
        quat=quat((obj.roll, obj.pitch, obj.yaw)),
    )
    ET.SubElement(b, "freejoint", name="free_" + obj.name)

    def g(kind, p, size, col, ang=(0, 0, 0), visual=False, **kw):
        return shape(
            b,
            kind,
            np.asarray(p) * obj.scale,
            np.asarray(size) * obj.scale,
            col,
            ang,
            visual,
            friction=f"{obj.friction} .002 .00012",
            **kw,
        )

    if obj.name in ("Scissors", "Knife"):
        from .tools import assemble

        assemble(b, obj)
    elif obj.name in ("Cap", "Lid"):
        h = obj.height * 0.5
        r = 17 if obj.name == "Cap" else 22.5
        col = SNOW if obj.name == "Cap" else MINT
        g("cylinder", (0, 0, 1 - h), (r, 1), col)
        for i in range(24):
            a = i * 15
            u, v = np.cos(np.radians(a)), np.sin(np.radians(a))
            g(
                "box",
                ((r - 1) * u, (r - 1) * v, 1),
                (1, 0.132 * r, h - 1),
                col,
                (0, 0, a),
            )
        for i in range(48):
            u, v = np.cos(i * np.pi / 24), np.sin(i * np.pi / 24)
            g("cylinder", (r * u, r * v, 0), (0.4, h * 0.76), col, visual=True)
    elif obj.name == "Spoon":
        # Dished bowl. Separate shallow base and inclined rim contacts.
        vs, fs = [(-45, 0, -5.7)], []
        for k in range(1, 12):
            f = k / 11
            for i in range(48):
                a = np.pi * i / 24
                vs.append(
                    (-45 + 23 * f * np.cos(a), 15 * f * np.sin(a), -5.7 + 9 * f * f)
                )
                j = 1 + (k - 1) * 48 + i
                t = 1 + (k - 1) * 48 + (i + 1) % 48
                if k == 1:
                    fs.append((0, j, t))
                else:
                    fs.extend([(j - 48, j, t), (j - 48, t, t - 48)])
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name="bowl",
            vertex=vec(np.array(vs) * 0.001),
            face=vec(fs),
        )
        ET.SubElement(
            b,
            "geom",
            type="mesh",
            mesh="bowl",
            rgba=SILVER + " 1",
            mass="0",
            contype="0",
            conaffinity="0",
        )
        g("ellipsoid", (-45, 0, -4.6), (14, 8, 1.5), None)
        for i in range(16):
            a = i * np.pi / 8
            x, y = np.cos(a), np.sin(a)
            ang = np.degrees(np.arctan2(y / 15, x / 23))
            g(
                "box",
                (-45 + 17.7 * x, 11.4 * y, -1),
                (6.6, 4.5, 0.78),
                None,
                (0, -35, ang),
            )
        g("box", (19, 0, 3), (46, 3.2, 1.1), SILVER, (0, -1, 0))
        g("ellipsoid", (53, 0, 4), (15, 5.4, 1.2), SILVER)
    elif obj.name == "Punnet":
        x, y, h = 59, 52.5, 18.5
        g("box", (0, 0, 1 - h), (x - 6, y - 6, 1), PET)
        for sign in (-1, 1):
            for axis, (a, d) in enumerate(((x, y), (y, x))):

                def wall(r, t, z, w, v, l, col, visual=False, axis=axis, sign=sign):
                    pos = (sign * r, t, z) if not axis else (t, sign * r, z)
                    size = (w, v, l) if not axis else (v, w, l)
                    rot = (
                        (0, 0, 0)
                        if z > 10
                        else ((-9 * sign, 0, 0) if axis else (0, 9 * sign, 0))
                    )
                    g("box", pos, size, col, rot, visual)

                wall(a - 4, 0, 0, 1.05, d - 4, h - 0.9, PET)
                wall(a - 2, 0, h - 1, 2, d, 1, ".86 .95 .99")
                for t in np.linspace(7 - d, d - 7, 16):
                    wall(a - 3, t, -0.4, 0.98, 0.8, h - 2, PET, True)
    elif obj.name == "Badge":
        g("box", (0, 0, 0), (41, 19, 3), ".76 .73 .54")
        g("box", (0, 0, 3), (39, 17, 0.15), ".96 .93 .77", visual=True)
        for i in range(30):
            g(
                "box",
                (-34 + 1.2 * i, 8, 3.2),
                (0.18 + (i % 3) * 0.12, 5, 0.1),
                INK,
                visual=True,
            )
        for i in range(3):
            g("box", (-5, -3 - 4 * i, 3.2), (29 - 4 * i, 0.59, 0.1), INK, visual=True)
        g("cylinder", (32, 9, 3.2), (3.2, 0.1), SILVER, visual=True)
    elif obj.name == "Clip":
        for a in np.linspace(-117, 117, 25):
            s, c = np.sin(np.radians(a)), np.cos(np.radians(a))
            g("box", (24 * s, 0, 3 - 24 * c), (2.24, 17, 2.5), INK, (0, -a, 0))
            for sign in (-1, 1):
                g(
                    "box",
                    (26 * s, sign * 17, 3 - 26 * c),
                    (2.4, 1, 1),
                    SILVER,
                    (0, -a, 0),
                    True,
                )
        for sign in (-1, 1):
            g("box", (20 * sign, 0, 16), (5, 20, 2), INK)
            for t in (-13, 13):
                g("cylinder", (20 * sign, t, 18), (2.6, 1), SILVER, visual=True)
    elif obj.name in ("Spool", "Cell", "Bobbin"):
        # Sideways batteries roll under gravity. End contacts include rolling friction.
        axis = (0, 90, 0) if obj.name == "Cell" else (0, 0, 0)
        rad = 8 if obj.name == "Cell" else (19 if obj.name == "Spool" else 14)
        h = 24 if obj.name == "Cell" else 13
        for offset in [-1, 0, 1]:
            z = offset * (h - 1.5)
            p = (z, 0, 0) if axis[1] else (0, 0, z)
            shp = g(
                "cylinder",
                p,
                (
                    rad if offset else rad * (0.96 if axis[1] else 0.52),
                    1.5 if offset else h - 3,
                ),
                SNOW if offset else obj.tint,
                axis,
                condim="6",
            )
            shp.set("friction", f"{obj.friction} .002 .00036")
    elif obj.name in (
        "Cross",
        "Star",
        "Yoke",
        "Elbow",
        "Tee",
        "Bridge",
        "Step",
        "Key",
        "Wrench",
        "Fork",
    ):
        if obj.name == "Cross":
            slabs = [(0, 0, 62, 17), (0, 0, 17, 49)]
        elif obj.name == "Elbow":
            slabs = [(0, -11, 63, 15), (-24, 8, 15, 23)]
        elif obj.name == "Tee":
            slabs = [(0, -14, 58, 16), (0, 9, 16, 30)]
        elif obj.name == "Bridge":
            slabs = [(0, -14, 61, 12), (-24, 6, 13, 29), (24, 6, 13, 29)]
        elif obj.name == "Step":
            slabs = [(-11, -8, 41, 17), (11, 8, 41, 15)]
        elif obj.name == "Key":
            slabs = [(-22, 0, 26, 26), (12, 0, 42, 10), (26, -7, 9, 10)]
        elif obj.name == "Wrench":
            slabs = [
                (0, 0, 59, 10),
                (-27, 0, 12, 20),
                (-38, 9, 13, 6),
                (-38, -9, 13, 6),
                (28, 0, 13, 21),
                (39, 9, 12, 6),
                (39, -9, 12, 6),
            ]
        elif obj.name == "Fork":
            slabs = [(14, 0, 60, 11), (-17, 0, 9, 30)] + [
                (-32, y, 22, 4) for y in (-13, 0, 13)
            ]
        else:
            slabs = []
            count = 5 if obj.name == "Star" else 3
            for a in np.arange(count) * 360 / count:
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                g(
                    "box",
                    (14 * c, 14 * s, 0),
                    (14, 5.7, obj.height / 2),
                    obj.tint,
                    (0, 0, a),
                )
                g("cylinder", (27 * c, 27 * s, 0), (5.7, obj.height / 2), obj.tint)
        for x, y, a, w in slabs:
            g("box", (x, y, 0), (a / 2, w / 2, obj.height / 2), obj.tint)
    elif obj.name in ("Gear", "Ring", "Gasket", "Nut", "Frame"):
        if obj.name == "Frame":
            for sign in (-1, 1):
                g("box", (sign * 29, 0, 0), (5, 25, obj.height / 2), obj.tint)
                g("box", (0, sign * 20, 0), (24, 5, obj.height / 2), obj.tint)
        else:
            rad, width, cnt = {
                "Gear": (18, 10, 36),
                "Ring": (20, 5, 32),
                "Gasket": (24, 8, 32),
                "Nut": (13, 8, 6),
            }[obj.name]
            for i in range(cnt):
                a = i * 360 / cnt
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                g(
                    "box",
                    (rad * c, rad * s, 0),
                    (width / 2, rad * np.tan(np.pi / cnt) * 1.056, obj.height / 2),
                    obj.tint,
                    (0, 0, a),
                )
                if obj.name == "Gear" and i % 3 == 0:
                    g(
                        "box",
                        ((rad + 6) * c, (rad + 6) * s, 0),
                        (3.15, 2.72, obj.height / 2),
                        obj.tint,
                        (0, 0, a),
                    )
    elif obj.name in ("Ball", "Egg"):
        rad = obj.height / 2
        geo = g(
            "sphere" if obj.name == "Ball" else "ellipsoid",
            (0, 0, 0),
            (rad,) if obj.name == "Ball" else (27, rad, rad),
            obj.tint,
            condim="6",
        )
        geo.set("friction", f"{obj.friction} .002 .00145")
    elif obj.name in ("Eraser", "Die", "Stick", "Drive", "Tile", "Box"):
        a, w = {
            "Eraser": (46, 22),
            "Die": (24, 24),
            "Stick": (86, 13),
            "Drive": (41, 19),
            "Tile": (50, 40),
            "Box": (52, 29),
        }[obj.name]
        g("box", (0, 0, 0), (a / 2, w / 2, obj.height / 2), obj.tint)
        if obj.name == "Drive":
            g("box", (27, 0, 0), (6.5, 6, 2.25), SILVER)
    elif obj.name == "Dumbbell":
        g("cylinder", (0, 0, 0), (6, 26), SILVER, (0, 90, 0))
        for s in [-1, 1]:
            geom = g(
                "cylinder", (25 * s, 0, 0), (14, 6.5), obj.tint, (0, 90, 0), condim="6"
            )
            geom.set("friction", f"{obj.friction} .002 .00077")
    else:
        from .shapes import geometry

        for kind, pos, size, yaw, accent in geometry(obj.name):
            g(kind, pos, size, SILVER if accent else obj.tint, (0, 0, yaw))


def compile_model(parts):
    root = ET.fromstring(robot_source())
    place(root)
    for obj in parts:
        objects(root, obj)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Preserve the geometry-derived COM and principal axes when assigning mass.
    for obj in parts:
        if obj.name in ("Tissue", "Scrap", "Ribbon"):
            continue
        b = m.body(obj.name).id
        members = np.where(m.body_rootid == b)[0]
        ratio = obj.grams * 0.001 / m.body_mass[members].sum()
        m.body_mass[members] *= ratio
        m.body_inertia[members] *= ratio
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    d.qpos[:9] = d.ctrl[:9] = [*HOME, 0.035, -0.035]
    mj.mj_forward(m, d)
    return m, d
