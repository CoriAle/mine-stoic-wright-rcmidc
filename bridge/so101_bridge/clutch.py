"""Relative (clutched) pose mapping shared by every retargeter.

On `engage` the current leader tool pose and the current robot end-effector
pose are latched. Afterwards
    p_robot = p_robot0 + S @ C @ (p_leader - p_leader0)
    R_robot = (C dR C^T) @ R_robot0,     dR = R_leader R_leader0^T
with C the rotation from the leader base frame to the robot reference frame and
S a per-axis scale (in the robot frame). Expressing dR in the base frame makes
the result independent of how the leader handle frame is defined, so the
robot's gripper rotates about the same world axis the operator rotates about.
"""
from __future__ import annotations

import numpy as np


def rotvec(R):
    """Axis-angle vector of a rotation matrix (robust near 0 and pi)."""
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        w, V = np.linalg.eigh((R + R.T) / 2)
        axis = V[:, np.argmax(w)]
        return axis * angle
    return angle / (2 * np.sin(angle)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def from_rotvec(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class RelativePoseMap:
    def __init__(self, scale=(1.0, 1.0, 1.0), leader_to_robot=np.eye(3), rotation_scale=1.0):
        self.S = np.diag(np.asarray(scale, float))
        self.C = np.asarray(leader_to_robot, float)
        self.rotation_scale = float(rotation_scale)
        self.leader0 = self.robot0 = None

    @property
    def engaged(self):
        return self.leader0 is not None

    def engage(self, T_leader, T_robot):
        self.leader0, self.robot0 = np.array(T_leader, float), np.array(T_robot, float)

    def release(self):
        self.leader0 = self.robot0 = None

    def target(self, T_leader):
        if not self.engaged:
            raise RuntimeError('engage() first')
        dp = T_leader[:3, 3] - self.leader0[:3, 3]
        dR = T_leader[:3, :3] @ self.leader0[:3, :3].T
        dR = self.C @ dR @ self.C.T
        if self.rotation_scale != 1.0:
            dR = from_rotvec(self.rotation_scale * rotvec(dR))
        out = np.eye(4)
        out[:3, 3] = self.robot0[:3, 3] + self.S @ self.C @ dp
        out[:3, :3] = dR @ self.robot0[:3, :3]
        return out
