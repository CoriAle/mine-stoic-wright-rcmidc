#!/usr/bin/env python3
"""Extract the Stretch 4 of the PhyRC challenge for MuJoCo, from the challenge's own USD.

  pip install usd-core
  python scripts/build_mujoco_assets.py ~/PhyRC_2027_Challenge

Writes
  so101_bridge/data/mujoco/stretch4_tree.json   kinematic tree (bodies, joints, limits)  [shipped]
  so101_bridge/data/mujoco/meshes/<link>.stl    visual meshes in each link frame        [local only]

The meshes are NOT redistributed (the challenge's robot assets keep their own
terms, see its THIRD_PARTY.md); without them the scene uses simple shapes.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parents[1] / 'so101_bridge/data/mujoco'
# colours the challenge paints on the links (Teleop_TShirt_Stretch4_Env.STRETCH4_LINK_COLORS)
LIGHT, MID, DARK = (0.9, 0.9, 0.88), (0.5, 0.5, 0.5), (0.15, 0.15, 0.15)
COLORS = {'base_link': LIGHT, 'head_link': LIGHT, 'mast_link': MID, 'lift_link': LIGHT, 'arm_l0_link': LIGHT,
          'arm_l1_link': MID, 'arm_l2_link': MID, 'arm_l3_link': MID, 'arm_l4_link': MID,
          'gripper_finger_right_link': LIGHT, 'gripper_finger_left_link': LIGHT,
          'aruco_fingertip_right_link': (1, 1, 1), 'aruco_fingertip_left_link': (1, 1, 1),
          'wrist_aruco_link': (1, 1, 1)}


def T(p, q_wxyz):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([*q_wxyz[1:], q_wxyz[0]]).as_matrix()
    out[:3, 3] = p
    return out


def quat_wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def write_stl(path, tris):
    with open(path, 'wb') as f:
        f.write(b'so101_bridge stretch4'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for a, b, c in tris:
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else n
            f.write(struct.pack('<12fH', *n, *a, *b, *c, 0))


def main(repo, meshes=True):
    stage = Usd.Stage.Open(str(Path(repo) / 'assets/custom/robots/stretch_4/stretch_4.usd'))
    root = stage.GetDefaultPrim()
    quat = lambda g: [g.GetReal(), *g.GetImaginary()]
    joints = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        child = j.GetBody1Rel().GetTargets()[0].name
        kind = {'PhysicsRevoluteJoint': 'hinge', 'PhysicsPrismaticJoint': 'slide'}.get(prim.GetTypeName(), 'fixed')
        lo = prim.GetAttribute('physics:lowerLimit').Get() if prim.HasAttribute('physics:lowerLimit') else None
        hi = prim.GetAttribute('physics:upperLimit').Get() if prim.HasAttribute('physics:upperLimit') else None
        if kind == 'hinge' and lo is not None and np.isfinite(lo):
            lo, hi = np.radians(lo), np.radians(hi)
        joints[child] = dict(joint=prim.GetName(), parent=j.GetBody0Rel().GetTargets()[0].name, type=kind,
                             axis=prim.GetAttribute('physics:axis').Get() if kind != 'fixed' else None,
                             lp0=list(j.GetLocalPos0Attr().Get()), lr0=quat(j.GetLocalRot0Attr().Get()),
                             lp1=list(j.GetLocalPos1Attr().Get()), lr1=quat(j.GetLocalRot1Attr().Get()),
                             range=None if lo is None or not np.isfinite(lo) else [float(lo), float(hi)])
    xc = UsdGeom.XformCache()
    world = lambda prim: np.array(xc.GetLocalToWorldTransform(prim)).T
    bodies = []
    for child, j in joints.items():
        rel = T(j['lp0'], j['lr0']) @ np.linalg.inv(T(j['lp1'], j['lr1']))
        e = {'X': [1, 0, 0], 'Y': [0, 1, 0], 'Z': [0, 0, 1]}.get(j['axis'])
        body = dict(name=child, parent=j['parent'], pos=rel[:3, 3].tolist(), quat=quat_wxyz(rel[:3, :3]),
                    joint=None if j['type'] == 'fixed' else dict(
                        name=j['joint'], type=j['type'], pos=j['lp1'],
                        axis=(T([0, 0, 0], j['lr1'])[:3, :3] @ e).tolist(), range=j['range']),
                    rgba=[*COLORS.get(child, DARK), 1.0])
        # consistency: joint-chain frame == USD link frame at zero
        cp, pp = root.GetChild(child), root.GetChild(j['parent'])
        if cp and pp:
            err = np.abs(np.linalg.inv(world(pp)) @ world(cp) - rel).max()
            if err > 1e-4:
                print(f'warning: {child} frame mismatch {err:.2e}')
        bodies.append(body)
    # order parents first
    names = {'base_footprint'}
    ordered = []
    while len(ordered) < len(bodies):
        for b in bodies:
            if b['name'] not in names and b['parent'] in names:
                ordered.append(b)
                names.add(b['name'])
    OUT.mkdir(parents=True, exist_ok=True)
    tree = {'source': 'assets/custom/robots/stretch_4/stretch_4.usd (PhyRC 2027)', 'root': 'base_footprint',
            'bodies': ordered}
    (OUT / 'stretch4_tree.json').write_text(json.dumps(tree, indent=1))
    print('wrote', OUT / 'stretch4_tree.json', len(ordered), 'bodies')
    if not meshes:
        return
    (OUT / 'meshes').mkdir(exist_ok=True)
    total = 0
    for link in root.GetChildren():
        vis = link.GetChild('visuals')
        if not vis:
            continue
        inv = np.linalg.inv(world(link))
        tris = []
        for p in Usd.PrimRange(vis, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get(), float)
            M = inv @ world(p)
            pts = (M[:3, :3] @ pts.T).T + M[:3, 3]
            counts = np.array(m.GetFaceVertexCountsAttr().Get())
            idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            k = 0
            for c in counts:
                face = idx[k:k + c]
                for i in range(1, c - 1):
                    tris.append((pts[face[0]], pts[face[i]], pts[face[i + 1]]))
                k += c
        if tris:
            write_stl(OUT / 'meshes' / f'{link.GetName()}.stl', tris)
            total += len(tris)
    print(f'wrote {total} triangles to {OUT / "meshes"}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../PhyRC_2027_Challenge', meshes='--no-meshes' not in sys.argv)
