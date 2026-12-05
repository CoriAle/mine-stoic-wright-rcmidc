"""SO-101 leader -> AgileX NERO (7 DoF) in MuJoCo: clutched Cartesian teleop with
damped-least-squares IK on *your* MJCF.

The IK runs on the MuJoCo model you already use (meshes, collision fixes,
actuators), so the kinematics are exactly the ones you simulate. Without a
model it builds a kinematic one from AgileX's nero_description.urdf
(piper_ros, branch humble_beta1, MIT) for testing.

IK: 6-D task (position + orientation error, weighted), 7 joints, so one
redundant DoF; the null space pulls toward a comfortable posture and away from
joint limits. Joint steps are clipped per control tick.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .clutch import RelativePoseMap, rotvec
from .so101 import GripHysteresis, LeaderKinematics

NERO_URDF = Path(__file__).parent / 'data/nero_description.urdf'
NERO_JOINTS = tuple(f'joint{i}' for i in range(1, 8))


def kinematic_nero_model(urdf=NERO_URDF):
    """Mesh-free NERO from the URDF, with capsules so it is visible. For tests / no-model use."""
    text = Path(urdf).read_text()
    text = re.sub(r'<visual>.*?</visual>', '', text, flags=re.S)
    text = re.sub(r'<collision>.*?</collision>', '', text, flags=re.S)
    text = text.replace('</robot>', '<mujoco><compiler fusestatic="false" discardvisual="true"/></mujoco></robot>', 1)
    spec = mujoco.MjSpec.from_string(text)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # draw each link as a capsule from its parent origin to its own origin
    for b in range(1, model.nbody):
        parent = model.body_parentid[b]
        body_spec = spec.body(model.body(parent).name)
        p = model.body_pos[b]
        if np.linalg.norm(p) > 1e-4:
            g = body_spec.add_geom()
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.fromto = np.r_[0, 0, 0, p]
            g.size = [0.025, 0, 0]
            g.rgba = [0.75, 0.75, 0.8, 1]
            g.contype = g.conaffinity = 0
    floor = spec.worldbody.add_geom()
    floor.type, floor.size, floor.rgba = mujoco.mjtGeom.mjGEOM_PLANE, [1, 1, 0.1], [0.3, 0.3, 0.3, 1]
    return spec.compile()


@dataclass
class IKConfig:
    damping: float = 0.03
    rot_weight: float = 0.5          # metres per radian in the task error
    max_step_rad: float = 0.06       # per joint per tick (at 100 Hz = 6 rad/s cap)
    iterations: int = 3
    nullspace_gain: float = 0.05
    limit_margin: float = 0.05


class MujocoArmIK:
    def __init__(self, model, joint_names=NERO_JOINTS, ee_site=None, ee_body='end_effector', cfg=None):
        self.m = model
        self.d = mujoco.MjData(model)
        self.cfg = cfg or IKConfig()
        self.jids = [model.joint(n).id for n in joint_names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jids])
        self.lo = model.jnt_range[self.jids, 0] + self.cfg.limit_margin
        self.hi = model.jnt_range[self.jids, 1] - self.cfg.limit_margin
        limited = model.jnt_limited[self.jids].astype(bool)
        self.lo[~limited], self.hi[~limited] = -np.inf, np.inf
        self.site = model.site(ee_site).id if ee_site else None
        self.body = None if ee_site else model.body(ee_body).id
        self.rest = np.clip(np.zeros(len(self.jids)), self.lo, self.hi)

    def ee_pose(self, q_full):
        self.d.qpos[:] = q_full
        mujoco.mj_kinematics(self.m, self.d)
        if self.site is not None:
            return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()
        return self.d.xpos[self.body].copy(), self.d.xmat[self.body].reshape(3, 3).copy()

    def solve(self, q_full, p_des, R_des):
        """Return new full qpos (only arm joints changed)."""
        q = np.array(q_full, float)
        n = len(self.jids)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        w = self.cfg.rot_weight
        for _ in range(self.cfg.iterations):
            p, R = self.ee_pose(q)
            mujoco.mj_comPos(self.m, self.d)
            if self.site is not None:
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            else:
                mujoco.mj_jacBody(self.m, self.d, jacp, jacr, self.body)
            J = np.vstack([jacp[:, self.dadr], w * jacr[:, self.dadr]])
            e = np.r_[p_des - p, w * rotvec(R_des @ R.T)]
            JJt = J @ J.T + self.cfg.damping ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            N = np.eye(n) - J.T @ np.linalg.solve(JJt, J)
            qa = q[self.qadr]
            centre = np.where(np.isfinite(self.lo + self.hi), (self.lo + self.hi) / 2, self.rest)
            dq += N @ (self.cfg.nullspace_gain * (self.rest - qa) + 0.5 * self.cfg.nullspace_gain * (centre - qa))
            dq = np.clip(dq, -self.cfg.max_step_rad, self.cfg.max_step_rad)
            q[self.qadr] = np.clip(qa + dq, self.lo, self.hi)
        return q


class NeroTeleop:
    """Clutched relative mapping leader tool pose -> NERO end effector (in the NERO base frame)."""

    def __init__(self, ik: MujocoArmIK, scale=1.5, leader_yaw_deg=0.0, rotation_scale=1.0, base_body=None):
        a = np.radians(leader_yaw_deg)
        C = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.ik = ik
        self.map = RelativePoseMap((scale,) * 3, C, rotation_scale)
        self.kin = {}
        self.grip = GripHysteresis()
        self.paused = False
        m = ik.m
        self.base = m.body(base_body).id if base_body else m.jnt_bodyid[ik.jids[0]]

    def _base_frame(self, q):
        self.ik.ee_pose(q)
        d = self.ik.d
        # parent of the first joint's body = robot base
        b = self.ik.m.body_parentid[self.base] if self.base == self.ik.m.jnt_bodyid[self.ik.jids[0]] else self.base
        return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()

    def toggle_clutch(self):
        self.paused = not self.paused
        self.map.release()

    def step(self, sample, q_full):
        """Return (q_full_cmd, grip_closed) or (None, None) when not following."""
        if sample is None or self.paused or getattr(sample, 'hold', False):
            self.map.release()
            return None, None
        kind = getattr(sample, 'kind', 'leader')
        kin = self.kin.setdefault(kind, LeaderKinematics(kind))
        T_l = kin.tool_pose(np.asarray(sample.q, float))
        pb, Rb = self._base_frame(q_full)
        p, R = self.ik.ee_pose(q_full)
        if not self.map.engaged:
            T_r = np.eye(4)
            T_r[:3, :3], T_r[:3, 3] = Rb.T @ R, Rb.T @ (p - pb)
            self.map.engage(T_l, T_r)
        T = self.map.target(T_l)
        p_des, R_des = pb + Rb @ T[:3, 3], Rb @ T[:3, :3]
        return self.ik.solve(q_full, p_des, R_des), self.grip(sample.grip)
