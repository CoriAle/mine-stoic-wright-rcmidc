"""Shared low-level tracking law: desired Stretch 4 configuration -> normalized action row.

Used by the SO-101 teleop *and* by learned policies (TP-GMM, residual RL), so the
demonstrations and the autonomous rollouts go through exactly the same
controller. Inputs are only allowed observations: `controller_target` and the
robot's own `base_pose_world`.
"""
from __future__ import annotations

import numpy as np

POLICY_DT = 0.05
DEFAULT_RATES = dict(BASE_LINEAR_RATE=0.616, BASE_ANGULAR_RATE=2.86, LIFT_RATE=1.54, ARM_RATE=1.21, WRIST_RATE=5.5)


def joint_rates(rates):
    return np.array([rates['LIFT_RATE'], rates['ARM_RATE']] + [rates['WRIST_RATE']] * 3)


def joint_action(q_des, targets, rates=DEFAULT_RATES, kp=0.6, deadband=(0.002, 0.002, 0.01, 0.01, 0.01)):
    """Columns 3..7. The challenge integrates target += a*RATE*dt, so this is a
    first-order (kp = 1: dead-beat) servo of the controller target."""
    err = np.asarray(q_des, float) - np.asarray(targets, float)
    err[np.abs(err) < np.asarray(deadband)] = 0.0
    return np.clip(kp * err / (joint_rates(rates) * POLICY_DT), -1, 1)


def base_action(err_xy_base, err_yaw=0.0, rates=DEFAULT_RATES, kp=2.5, kp_yaw=3.0, deadband=0.004,
                yaw_deadband=0.01, max_fraction=0.6, ff_xy_base=None):
    """Columns 0..2 from a base-frame position error (m), heading error (rad) and
    an optional feed-forward velocity (m/s, base frame)."""
    e = np.array(err_xy_base, float)
    e[np.abs(e) < deadband] = 0.0
    v = kp * e + (np.zeros(2) if ff_xy_base is None else np.asarray(ff_xy_base, float))
    v = v / rates['BASE_LINEAR_RATE']
    n = np.linalg.norm(v)
    if n > max_fraction:
        v *= max_fraction / n
    w = 0.0 if abs(err_yaw) < yaw_deadband else kp_yaw * err_yaw / rates['BASE_ANGULAR_RATE']
    return np.array([v[0], v[1], np.clip(w, -max_fraction, max_fraction)])


def world_to_base(xy_world, base):
    """Vector from the base origin to `xy_world`, expressed in the base frame. base = (x, y, heading)."""
    x, y, h = base
    d = np.asarray(xy_world, float) - [x, y]
    c, s = np.cos(h), np.sin(h)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
