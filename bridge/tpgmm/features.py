"""Whole-body feature vector for the two Stretch 4 robots and planar task frames.

Per robot r (9 values):  g_r (grasp centre, world xyz) | base_r (x, y, heading) | wrist_r (yaw, pitch, roll)
Vector: [phase, robot_0 (9), robot_1 (9)]  -> D = 19.

A task frame is planar: (x, y, psi). It rotates/translates the world-Cartesian
parts (grasp xyz, base xy, base heading) and leaves the wrist angles alone —
they are already relative to the robot base, and the base heading carries the
frame rotation.
"""
from __future__ import annotations

import numpy as np

from so101_bridge import stretch4 as s4

PER_ROBOT = 9
D = 1 + 2 * PER_ROBOT


def frame_affine(x, y, psi):
    c, s = np.cos(psi), np.sin(psi)
    R3 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    A, b = np.eye(D), np.zeros(D)
    for r in range(2):
        o = 1 + r * PER_ROBOT
        A[o:o + 3, o:o + 3] = R3                      # grasp xyz
        A[o + 3:o + 6, o + 3:o + 6] = R3              # base x, y, heading (heading row is identity)
        b[o:o + 3] = [x, y, 0.0]
        b[o + 3:o + 6] = [x, y, psi]
    return A, b


def robot_features(controller_target_row, base_pose_world_row):
    """(9,) from one robot's controller_target (9,) and base_pose_world (7,)."""
    lift, arm, yaw, pitch, roll = controller_target_row[:5]
    x, y, h = s4.planar_pose(base_pose_world_row)
    g_base = s4.fk(lift, arm, yaw, pitch, roll)[:3, 3]
    g = s4.rz(h) @ g_base + [x, y, 0.0]
    return np.r_[g, x, y, h, yaw, pitch, roll]


def unwrap_headings(F):
    """Unwrap base headings along time (columns 1+3+2 and 1+9+3+2)."""
    F = F.copy()
    for r in range(2):
        c = 1 + r * PER_ROBOT + 5
        F[:, c] = np.unwrap(F[:, c])
    return F


def desired_configuration(robot_vec, current_targets, limits=None, base_override=None):
    """GMR output for one robot -> (joint targets (5,), base target world (x, y, heading)).

    The grasp point is expressed in the *desired* base frame, solved with the
    closed-form whole-body IK, and whatever the arm/lift cannot absorb shifts the
    desired base.
    """
    g, (xd, yd, hd), ypr = robot_vec[:3], robot_vec[3:6], robot_vec[6:9]
    R_world = s4.rz(hd) @ s4.wrist_rotation(*ypr)
    if base_override is not None:               # e.g. an optimised base placement
        xd, yd, hd = base_override
    p_b = s4.rz(-hd) @ (g - [xd, yd, 0.0])
    R_b = s4.rz(-hd) @ R_world
    sol = s4.whole_body_ik(p_b, R_b, current_targets, limits=limits)
    shift = s4.rz(hd)[:2, :2] @ sol.base_shift_base
    return sol.joints(), np.array([xd + shift[0], yd + shift[1], hd])
