"""Recorded-scene cuRobo adapter. No device drivers or hardware execution entry point."""
import itertools
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree


SOURCE = '71ce1726925adfdcc7d0d39dabec5f2d6bb71acd'


def robot_config(robot, start):
    """Preserve the controller's spheres and checked link pairs, including fingers/camera."""
    spheres = robot['collision_spheres']
    links = list(dict.fromkeys(s['link'] for s in spheres))
    checked = {tuple(sorted((spheres[i]['link'], spheres[j]['link'])))
               for i, j in robot['checked_self_sphere_pairs']}
    padding = {}
    for link in links:
        margins = {s['margin'] for s in spheres if s['link'] == link}
        assert len(margins) == 1
        padding[link] = margins.pop() + .005
    joints = robot['joints'] + robot['locked_gripper_joints']
    urdf = ET.parse(robot['urdf']).getroot()
    assert all(j in {x.attrib['name'] for x in urdf.findall('joint')} for j in joints)
    return {'robot_cfg': {'kinematics': dict(
        format_version=2.0, urdf_path=robot['urdf'], asset_root_path=robot['meshdir'],
        base_link='base_link', tool_frames=[robot['tool']], collision_link_names=links,
        collision_spheres={link: [dict(center=s['centre'], radius=s['radius'])
                                 for s in spheres if s['link'] == link] for link in links},
        collision_sphere_buffer=padding,
        self_collision_buffer={link: -padding[link] for link in links},
        self_collision_ignore={a: [b for b in links[i+1:] if tuple(sorted((a, b))) not in checked]
                               for i, a in enumerate(links)},
        lock_joints=dict(zip(robot['locked_gripper_joints'], robot['locked_gripper_q'])),
        cspace=dict(joint_names=joints,
                    default_joint_position=list(start)+robot['locked_gripper_q'],
                    cspace_distance_weight=[1.] * len(joints), null_space_weight=[1.] * len(joints),
                    velocity_scale=[1.]*len(joints),
                    max_acceleration=robot['pilot_acceleration_rad_s2']+[.2,.2],
                    max_jerk=[float(np.radians(120))]*7+[2.,2.]))}}


def cloud_field(points, voxel=.005, extent=.85):
    """Distance to measured surfaces, NOT an observed-free/unknown-space map."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid base-frame point cloud')
    n = int(np.ceil(2*extent/voxel)); axis = (np.arange(n)-(n-1)/2)*voxel
    field = np.empty((n,n,n),np.float16); tree = cKDTree(points)
    yz = np.array(list(itertools.product(axis,axis)))
    for i,x in enumerate(axis):
        d = tree.query(np.c_[np.full(len(yz),x),yz],workers=2)[0]
        # Lipschitz bound for trilinear sampling plus float16 rounding, not sensor-noise calibration.
        field[i] = (d.reshape(n,n)-np.sqrt(3)*voxel/2-.0005).astype(np.float16)
    return field, [n*voxel]*3


def trajectory_checks(q, dt, names, robot, start, goal):
    q = np.asarray(q,float)
    if q.ndim != 2 or len(q)<3 or q.shape[1]!=len(names) or not np.isfinite(q).all() or not np.isfinite(dt) or dt<=0:
        raise ValueError('Invalid interpolated trajectory')
    if len(set(names))!=len(names) or any(j not in names for j in robot['joints']):
        raise ValueError('Missing/duplicate commanded joint names')
    q = q[:,[names.index(j) for j in robot['joints']]]
    limits=np.array(robot['joint_limits_rad'])
    velocity=np.diff(q,axis=0)/dt; acceleration=np.diff(velocity,axis=0)/dt
    if np.any(q<limits[:,0]-1e-5) or np.any(q>limits[:,1]+1e-5):raise ValueError('Joint limits')
    if np.max(abs(q[0]-start))>.001 or np.max(abs(q[-1]-goal))>.005:raise ValueError('Wrong trajectory endpoints')
    if np.any(abs(velocity)>np.array(robot['pilot_velocity_rad_s'])*1.02):raise ValueError('Velocity limit')
    if np.any(abs(acceleration)>np.array(robot['pilot_acceleration_rad_s2'])*1.05):raise ValueError('Acceleration limit')
    return q,dict(duration_s=float(dt*(len(q)-1)),samples=len(q),
                  max_velocity_deg_s=float(np.degrees(abs(velocity)).max()),
                  max_acceleration_deg_s2=float(np.degrees(abs(acceleration)).max()))
