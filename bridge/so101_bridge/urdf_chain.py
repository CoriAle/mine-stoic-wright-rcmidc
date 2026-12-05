"""Minimal serial-chain URDF kinematics (numpy only, no ROS / pinocchio).

Reads joint origins, axes and limits straight from a URDF file so the FK is the
exact one encoded in the robot description, not a hand-copied DH table.
Only what a teleop retargeter needs: forward kinematics of one chain and its
geometric Jacobian.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np


def rpy_to_matrix(rpy):
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def homogeneous(rotation=None, translation=None):
    out = np.eye(4)
    if rotation is not None:
        out[:3, :3] = rotation
    if translation is not None:
        out[:3, 3] = translation
    return out


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray            # 4x4 parent->joint frame
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    lower: float = -np.inf
    upper: float = np.inf

    def motion(self, q):
        if self.kind in ('revolute', 'continuous'):
            return homogeneous(axis_angle(self.axis, q))
        if self.kind == 'prismatic':
            return homogeneous(translation=self.axis * q)
        return np.eye(4)


class UrdfChain:
    """Serial chain from `base_link` to `tip_link` in a URDF."""

    def __init__(self, joints: list[Joint], base_link: str, tip_link: str):
        self.joints = joints
        self.base_link, self.tip_link = base_link, tip_link
        self.active = [j for j in joints if j.kind != 'fixed']
        self.names = [j.name for j in self.active]
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])

    @classmethod
    def from_urdf(cls, path, base_link, tip_link):
        root = ET.parse(path).getroot()
        by_child = {}
        for element in root.findall('joint'):
            origin = element.find('origin')
            xyz = np.array([float(v) for v in (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()])
            rpy = np.array([float(v) for v in (origin.get('rpy', '0 0 0') if origin is not None else '0 0 0').split()])
            axis_el = element.find('axis')
            axis = np.array([float(v) for v in axis_el.get('xyz').split()]) if axis_el is not None else np.array([0, 0, 1.0])
            limit = element.find('limit')
            lower = float(limit.get('lower', '-inf')) if limit is not None else -np.inf
            upper = float(limit.get('upper', 'inf')) if limit is not None else np.inf
            kind = element.get('type')
            if kind == 'continuous':
                lower, upper = -np.inf, np.inf
            joint = Joint(element.get('name'), kind, element.find('parent').get('link'),
                          element.find('child').get('link'), homogeneous(rpy_to_matrix(rpy), xyz),
                          axis if np.linalg.norm(axis) > 0 else np.array([0, 0, 1.0]), lower, upper)
            by_child[joint.child] = joint
        chain, link = [], tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f'{tip_link} is not below {base_link} in {path}')
            chain.append(by_child[link])
            link = by_child[link].parent
        return cls(chain[::-1], base_link, tip_link)

    def fk(self, q, return_frames=False):
        """Pose of tip in base (4x4). `q` follows self.names."""
        q = np.asarray(q, float)
        if q.shape != (len(self.active),):
            raise ValueError(f'expected {len(self.active)} joint values for {self.names}')
        T, frames, k = np.eye(4), [], 0
        for joint in self.joints:
            T = T @ joint.origin
            if joint.kind != 'fixed':
                frames.append((T.copy(), joint))
                T = T @ joint.motion(q[k])
                k += 1
        return (T, frames) if return_frames else T

    def jacobian(self, q):
        """6xN geometric Jacobian [v; w] of the tip origin, in base frame."""
        T, frames = self.fk(q, return_frames=True)
        p = T[:3, 3]
        J = np.zeros((6, len(frames)))
        for i, (F, joint) in enumerate(frames):
            z = F[:3, :3] @ joint.axis
            if joint.kind == 'prismatic':
                J[:3, i] = z
            else:
                J[:3, i] = np.cross(z, p - F[:3, 3])
                J[3:, i] = z
        return J
