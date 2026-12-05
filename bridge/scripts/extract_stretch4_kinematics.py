#!/usr/bin/env python3
"""Extract the Stretch 4 kinematic constants used by the bridge from the
challenge's own USD (assets/custom/robots/stretch_4/stretch_4.usd).

Run once (needs `pip install usd-core`):
    python scripts/extract_stretch4_kinematics.py PATH/TO/PhyRC_2027_Challenge

Writes so101_bridge/data/stretch4_kinematics.json. The FK built from these
numbers reproduces `grasp_pose_base` of the challenge's example recording to
~2e-6 m / 6e-5 deg (see tests/test_stretch4.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation


def main(repo):
    stage = Usd.Stage.Open(str(Path(repo) / 'assets/custom/robots/stretch_4/stretch_4.usd'))
    joints = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        quat = lambda g: [g.GetReal(), *g.GetImaginary()]
        joints[j.GetBody1Rel().GetTargets()[0].name] = dict(
            name=prim.GetName(), parent=j.GetBody0Rel().GetTargets()[0].name, type=prim.GetTypeName(),
            axis=prim.GetAttribute('physics:axis').Get() if prim.HasAttribute('physics:axis') else None,
            lp0=list(j.GetLocalPos0Attr().Get()), lr0=quat(j.GetLocalRot0Attr().Get()),
            lp1=list(j.GetLocalPos1Attr().Get()), lr1=quat(j.GetLocalRot1Attr().Get()),
            lower=prim.GetAttribute('physics:lowerLimit').Get() if prim.HasAttribute('physics:lowerLimit') else None,
            upper=prim.GetAttribute('physics:upperLimit').Get() if prim.HasAttribute('physics:upperLimit') else None)

    def T(p, q):
        out = np.eye(4)
        out[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        out[:3, 3] = p
        return out

    def static_pose(link, root='base_footprint'):
        """Pose of `link` in `root` with every joint at zero."""
        if link == root:
            return np.eye(4)
        j = joints[link]
        return static_pose(j['parent'], root) @ T(j['lp0'], j['lr0']) @ np.linalg.inv(T(j['lp1'], j['lr1']))

    wrist0 = static_pose('wrist_link')
    roll_link = static_pose('wrist_roll_link')
    grasp = static_pose('grasp_center_link')
    for name in ('wrist_link', 'wrist_yaw_link', 'wrist_pitch_link', 'wrist_roll_link', 'grasp_center_link'):
        if not np.allclose(static_pose(name)[:3, :3], np.eye(3), atol=1e-5):
            raise RuntimeError(f'{name} is not axis-aligned at zero; the closed-form model does not apply')
    out = {
        'source': 'assets/custom/robots/stretch_4/stretch_4.usd',
        'frame': 'base_footprint (X forward, Y left, Z up) == base_pose_world of the challenge',
        'wrist_link_at_zero': wrist0[:3, 3].tolist(),
        'lift_axis_base': [0, 0, 1],
        'arm_axis_base': [1, 0, 0],
        'pitch_offset_in_yaw_link': joints['wrist_pitch_link']['lp0'],
        'roll_offset_in_pitch_link': joints['wrist_roll_link']['lp0'],
        'grasp_offset_in_roll_link': (np.linalg.inv(roll_link) @ grasp)[:3, 3].tolist(),
        'wrist_axes': {'yaw': 'Z', 'pitch': 'Y', 'roll': 'X'},
        'limits': {
            'lift': [joints['lift_link']['lower'], joints['lift_link']['upper']],
            'arm_total': [0.0, 4 * joints['arm_l1_link']['upper']],
            'yaw': np.radians([joints['wrist_yaw_link']['lower'], joints['wrist_yaw_link']['upper']]).tolist(),
            'pitch': np.radians([joints['wrist_pitch_link']['lower'], joints['wrist_pitch_link']['upper']]).tolist(),
            'roll': np.radians([joints['wrist_roll_link']['lower'], joints['wrist_roll_link']['upper']]).tolist(),
        },
        'camera_center_link_in_base': static_pose('camera_center_link').tolist(),
        'gripper_camera_link_in_roll_link': (np.linalg.inv(roll_link) @ static_pose('gripper_camera_link')).tolist(),
    }
    target = Path(__file__).resolve().parents[1] / 'so101_bridge/data/stretch4_kinematics.json'
    target.write_text(json.dumps(out, indent=2))
    print('wrote', target)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../PhyRC_2027_Challenge')
