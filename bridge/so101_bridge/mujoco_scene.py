"""MJCF of the PhyRC 2027 dressing scene, for visualising and testing outside Isaac Sim.

What matches the challenge exactly (taken from its USD / config / source):
  * Stretch 4 kinematic tree, joint axes and limits (data/mujoco/stretch4_tree.json,
    extracted from stretch_4.usd) and, if built locally, its visual meshes;
  * robot spawns (-+1.067, -0.139, yaw 270 deg), the 4 garment tables (0.933 x 0.70 x 0.57 m at
    x = -+1.067, -+3.2, y = -1.471), the stool;
  * the 5 policy cameras: overview (60 deg, mounted on the manikin's spawn transform, like
    in the challenge), head and wrist cameras (70 deg) with the contract's mount look-ats.
What is approximate:
  * the manikin is a capsule figure from so101_bridge.body (template, not the real mesh);
  * the shirt is a flat blue patch with a yellow hem stripe: there is NO cloth simulation.

Everything is kinematic (no contacts): it is a visual/kinematic twin for teleop,
policy debugging and perception tests, not a physics replacement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .body import CAPSULES, DEFAULT_TEMPLATE

DATA = Path(__file__).parent / 'data/mujoco'
TREE = json.loads((DATA / 'stretch4_tree.json').read_text())
ROBOT_SPAWNS = ((-1.0666, -0.139, np.radians(270)), (1.0666, -0.139, np.radians(270)))
TABLE_SIZE = (0.93312, 0.69984, 0.57)
TABLE_XS = (-3.19936, -1.06645, 1.06645, 3.19936)
TABLE_Y = -1.47092
MANIKIN_REF = (0.0, 0.45, -np.pi / 2)          # same convention as tpgmm.perception / so101_bridge.body
OVERVIEW = dict(eye=(0.0, 2.8, 2.25), target=(0.0, 0.45, 1.0), fov=60.0)
HEAD_CAM = dict(eye=(0.0017, 0, 0), target=(1.0017, 0, 0), up=(0, 0, -1), fov=70.0)
WRIST_CAM = dict(eye=(0, 0, 0), target=(-0.075, -0.35, 0), up=(1, 0, 0), fov=70.0)
CAMERA_ORDER = ('overview', 'r0_wrist', 'r1_wrist', 'r0_head', 'r1_head')

# fallback shapes when the meshes were not extracted: (link, type, size, pos, rgba)
PRIMITIVES = {
    'base_link': [('box', (0.21, 0.20, 0.095), (0, 0, 0.095))],
    'mast_link': [('box', (0.038, 0.02, 0.735), (-0.093, -0.1, 0.847))],
    'head_link': [('box', (0.147, 0.154, 0.05), (-0.042, 0, 1.549))],
    'lift_link': [('box', (0.138, 0.1, 0.086), (-0.051, -0.046, 0.305))],
    'arm_l0_link': [('box', (0.13, 0.03, 0.03), (0.0, 0, 0))],
    'arm_l1_link': [('box', (0.13, 0.026, 0.026), (0.0, 0, 0))],
    'arm_l2_link': [('box', (0.13, 0.022, 0.022), (0.0, 0, 0))],
    'arm_l3_link': [('box', (0.13, 0.018, 0.018), (0.0, 0, 0))],
    'arm_l4_link': [('box', (0.13, 0.015, 0.015), (0.0, 0, 0))],
    'wrist_yaw_link': [('cylinder', (0.03, 0.03, 0), (0, -0.02, -0.025))],
    'wrist_pitch_link': [('cylinder', (0.03, 0.03, 0), (0.02, -0.04, 0))],
    'wrist_roll_link': [('box', (0.06, 0.04, 0.04), (0.06, 0, 0))],
    'gripper_finger_left_link': [('box', (0.012, 0.012, 0.09), (0.01, 0, -0.09))],
    'gripper_finger_right_link': [('box', (0.012, 0.012, 0.09), (0.01, 0, -0.09))],
    'wheel_0_link': [('cylinder', (0.05, 0.02, 0), (0, 0, 0))],
    'wheel_1_link': [('cylinder', (0.05, 0.02, 0), (0, 0, 0))],
    'wheel_2_link': [('cylinder', (0.05, 0.02, 0), (0, 0, 0))],
}


def look_at(eye, target, up):
    back = np.asarray(eye, float) - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    out = np.eye(4)
    out[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    out[:3, 3] = eye
    return out


def _quat(R):
    """Rotation matrix -> MuJoCo wxyz."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0, 0, 0, 0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _f(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))


def _planar(x, y, yaw):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:2, 3] = [x, y]
    return T


def _camera(name, cam):
    T = look_at(cam['eye'], cam['target'], cam.get('up', (0, 0, 1)))
    return (f'<camera name="{name}" pos="{_f(T[:3, 3])}" quat="{_f(_quat(T[:3, :3]))}" '
            f'fovy="{cam["fov"]}"/>')


def robot_xml(prefix, meshes: bool):
    children = {}
    for b in TREE['bodies']:
        children.setdefault(b['parent'], []).append(b)

    def body(b, depth):
        ind = '  ' * depth
        out = [f'{ind}<body name="{prefix}{b["name"]}" pos="{_f(b["pos"])}" quat="{_f(b["quat"])}">']
        j = b['joint']
        if j:
            rng = f' range="{_f(j["range"])}"' if j['range'] else ''
            out.append(f'{ind}  <joint name="{prefix}{j["name"]}" type="{j["type"]}" pos="{_f(j["pos"])}" '
                       f'axis="{_f(j["axis"])}"{rng} limited="{"true" if j["range"] else "false"}"/>')
        rgba = _f(b['rgba'])
        if meshes and (DATA / 'meshes' / f'{b["name"]}.stl').exists():
            out.append(f'{ind}  <geom type="mesh" mesh="stretch_{b["name"]}" rgba="{rgba}" class="visual"/>')
        else:
            for kind, size, pos in PRIMITIVES.get(b['name'], []):
                out.append(f'{ind}  <geom type="{kind}" size="{_f(size)}" pos="{_f(pos)}" rgba="{rgba}" class="visual"/>')
        if b['name'] == 'camera_center_link':
            out.append(f'{ind}  ' + _camera(f'{prefix}head', HEAD_CAM))
        if b['name'] == 'gripper_camera_link':
            out.append(f'{ind}  ' + _camera(f'{prefix}wrist', WRIST_CAM))
        if b['name'] == 'grasp_center_link':
            out.append(f'{ind}  <site name="{prefix}grasp" size="0.012" rgba="1 0.3 0.1 1" group="5"/>')
        for c in children.get(b['name'], []):
            out.extend(body(c, depth + 1))
        out.append(f'{ind}</body>')
        return out

    lines = [f'    <body name="{prefix}root">',
             f'      <joint name="{prefix}base_x" type="slide" axis="1 0 0" limited="false"/>',
             f'      <joint name="{prefix}base_y" type="slide" axis="0 1 0" limited="false"/>',
             f'      <joint name="{prefix}base_yaw" type="hinge" axis="0 0 1" limited="false"/>',
             f'      <body name="{prefix}base_footprint">']
    for c in children.get(TREE['root'], []):
        lines.extend(body(c, 4))
    lines += ['      </body>', '    </body>']
    return '\n'.join(lines)


def manikin_xml(template=None):
    tpl = template or DEFAULT_TEMPLATE
    geoms = []
    for a, b, r in CAPSULES:
        if a not in tpl or b not in tpl:
            continue
        pa, pb = np.asarray(tpl[a], float), np.asarray(tpl[b], float)
        if a == 'seat_floor':
            geoms.append(f'<geom type="cylinder" fromto="{_f(pa)} {_f(pb)}" size="{r}" rgba="0.35 0.24 0.16 1" class="visual"/>')
        elif np.linalg.norm(pb - pa) < 1e-6:
            geoms.append(f'<geom type="sphere" pos="{_f(pa)}" size="{r}" rgba="0.85 0.72 0.62 1" class="visual"/>')
        else:
            geoms.append(f'<geom type="capsule" fromto="{_f(pa)} {_f(pb)}" size="{r}" rgba="0.85 0.72 0.62 1" class="visual"/>')
    # the overview camera rides on the manikin spawn transform, exactly as in the challenge:
    # its pose in the manikin frame is the public reference pose expressed in the reference manikin frame
    cam_world = look_at(OVERVIEW['eye'], OVERVIEW['target'], (0, 0, 1))
    cam_local = np.linalg.inv(_planar(*MANIKIN_REF)) @ cam_world
    geoms.append(f'<camera name="overview" pos="{_f(cam_local[:3, 3])}" quat="{_f(_quat(cam_local[:3, :3]))}" '
                 f'fovy="{OVERVIEW["fov"]}"/>')
    M = _planar(*MANIKIN_REF)
    return (f'    <body name="manikin" mocap="true" pos="{_f(M[:3, 3])}" quat="{_f(_quat(M[:3, :3]))}">\n      '
            + '\n      '.join(geoms) + '\n    </body>')


def scene_xml(meshes=None, template=None):
    meshes = (DATA / 'meshes').exists() if meshes is None else meshes
    assets = []
    if meshes:
        for p in sorted((DATA / 'meshes').glob('*.stl')):
            assets.append(f'    <mesh name="stretch_{p.stem}" file="{p.resolve()}"/>')
    tables = '\n'.join(
        f'    <geom name="table_{i}" type="box" size="{_f(np.array(TABLE_SIZE) / 2)}" '
        f'pos="{x:.5f} {TABLE_Y:.5f} {TABLE_SIZE[2] / 2:.5f}" rgba="0.55 0.42 0.3 1" class="visual"/>'
        for i, x in enumerate(TABLE_XS))
    return f'''<mujoco model="phyrc2027_kinematic_twin">
  <compiler angle="radian"/>
  <option timestep="0.0041667"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="60"/>
  </visual>
  <default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1"/></default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.72 0.72 0.70" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="12 12" reflectance="0.05"/>
{chr(10).join(assets)}
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <light pos="2 -3 3" dir="-0.4 0.6 -0.7" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="floor" type="plane" size="8 8 0.1" material="floor" class="visual"/>
{tables}
    <body name="shirt" mocap="true" pos="{TABLE_XS[2]:.5f} {TABLE_Y:.5f} {TABLE_SIZE[2] + 0.006:.4f}">
      <geom type="box" size="0.26 0.30 0.005" rgba="0 0 1 1" class="visual"/>
      <geom type="box" size="0.26 0.025 0.0055" pos="0 -0.27 0" rgba="0.9 0.85 0.05 1" class="visual"/>
    </body>
{manikin_xml(template)}
{robot_xml('r0_', meshes)}
{robot_xml('r1_', meshes)}
    <camera name="free_overview" pos="0 -4.2 3.2" xyaxes="1 0 0 0 0.6 0.8"/>
  </worldbody>
</mujoco>
'''


def write_scene(path=None, **kw):
    path = Path(path or DATA / 'phyrc_scene.xml')
    path.write_text(scene_xml(**kw))
    return path
