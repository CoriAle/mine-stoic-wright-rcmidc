"""SO-101 *leader* arm kinematics, read from TheRobotStudio's
so101_leader_new_calib.urdf (bundled in data/, Apache-2.0).

Also covers an SO-101 *follower* used as a second input arm (torque off),
via so101_new_calib.urdf, tool = gripper_frame_link.

Joint convention = LeRobot `SO101Leader(use_degrees=True)`: 0 deg is the middle
of each joint's calibrated range, which is the zero of the "new_calib" URDF, and
LeRobot itself feeds these degrees straight into this URDF (placo kinematics),
so q_urdf = radians(q_lerobot). If one of your joints moves the wrong way in
`scripts/so101_check.py`, fix it with `JointCalibration` instead of editing code.

Leader base frame: +X forward (away from the clamp), +Y left, +Z up.
Tool frame ("handle"): handle_frame_link re-oriented so that at q = 0 it is
the identity, i.e. tool X points forward along the forearm, Z up — the same
convention as the Stretch gripper frame (X forward, Z up) and a typical
flange.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .urdf_chain import UrdfChain

URDF = Path(__file__).parent / 'data/so101_leader_new_calib.urdf'
# Input device kinds. A follower arm with torque off works as a second leader;
# its tool point is the gripper frame instead of the leader handle.
DEVICES = {
    'leader': (Path(__file__).parent / 'data/so101_leader_new_calib.urdf', 'handle_frame_link'),
    'follower': (Path(__file__).parent / 'data/so101_new_calib.urdf', 'gripper_frame_link'),
}
ARM_JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


@dataclass
class JointCalibration:
    """q_urdf = sign * radians(q_deg) + offset_rad, per arm joint."""
    sign: dict = field(default_factory=lambda: {j: 1.0 for j in ARM_JOINTS})
    offset_rad: dict = field(default_factory=lambda: {j: 0.0 for j in ARM_JOINTS})
    # LeRobot gripper is RANGE_0_100; for the leader trigger 0 ~ released.
    grip_released: float = 0.0
    grip_squeezed: float = 100.0

    def arm_radians(self, degrees_by_name):
        return np.array([self.sign[j] * np.radians(degrees_by_name[j]) + self.offset_rad[j] for j in ARM_JOINTS])

    def arm_degrees(self, q_urdf):
        """Inverse of arm_radians: URDF radians -> LeRobot degrees dict."""
        return {j: float(np.degrees((q - self.offset_rad[j]) / self.sign[j])) for j, q in zip(ARM_JOINTS, q_urdf)}

    def grip_fraction(self, value):
        """0 = released, 1 = fully squeezed."""
        span = self.grip_squeezed - self.grip_released
        return float(np.clip((value - self.grip_released) / span, 0.0, 1.0)) if span else 0.0


class LeaderKinematics:
    def __init__(self, kind='leader', urdf=None, tip=None):
        urdf = urdf or DEVICES[kind][0]
        tip = tip or DEVICES[kind][1]
        self.kind = kind
        self.chain = UrdfChain.from_urdf(urdf, 'base_link', tip)
        assert tuple(self.chain.names) == ARM_JOINTS, self.chain.names
        R0 = self.chain.fk(np.zeros(5))[:3, :3]
        self.tool_alignment = R0.T  # right-multiply: tool frame == identity at q = 0

    def tool_pose(self, q):
        T = self.chain.fk(q)
        T[:3, :3] = T[:3, :3] @ self.tool_alignment
        return T


class GripHysteresis:
    """Trigger fraction -> closed/open intent with hysteresis (no chatter)."""

    def __init__(self, close_above=0.6, open_below=0.4, closed=False):
        self.close_above, self.open_below, self.closed = close_above, open_below, closed

    def __call__(self, fraction):
        if not self.closed and fraction > self.close_above:
            self.closed = True
        elif self.closed and fraction < self.open_below:
            self.closed = False
        return self.closed
