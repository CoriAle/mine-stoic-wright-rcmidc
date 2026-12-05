"""Stretch 4 kinematics as used in the PhyRC 2027 simulator.

All constants come from the challenge USD (data/stretch4_kinematics.json,
regenerate with scripts/extract_stretch4_kinematics.py). Frame = base_footprint,
which is exactly the frame of `base_pose_world` and `grasp_pose_base`.

Structure (verified against the recorded example to micrometres):
    p_grasp_base = wrist0 + [arm, 0, lift] + Rz(yaw) (o_pitch + Ry(pitch) (o_roll + Rx(roll) o_grasp))
    R_grasp_base = Rz(yaw) Ry(pitch) Rx(roll)
The Stretch 4 arm extends along base +X and the base is holonomic, so the
grasp point is reachable in closed form: lift -> z, arm -> x, base strafe -> y.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DATA = json.loads((Path(__file__).parent / 'data/stretch4_kinematics.json').read_text())
WRIST0 = np.array(_DATA['wrist_link_at_zero'])
O_PITCH = np.array(_DATA['pitch_offset_in_yaw_link'])
O_ROLL = np.array(_DATA['roll_offset_in_pitch_link'])
O_GRASP = np.array(_DATA['grasp_offset_in_roll_link'])
LIMITS = {k: tuple(v) for k, v in _DATA['limits'].items()}
CAMERA_CENTER_IN_BASE = np.array(_DATA['camera_center_link_in_base'])
AXES = ('lift', 'arm', 'yaw', 'pitch', 'roll')


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def wrist_rotation(yaw, pitch, roll):
    return rz(yaw) @ ry(pitch) @ rx(roll)


def wrist_offset(yaw, pitch, roll):
    """Grasp centre minus wrist_link origin, in base frame."""
    return rz(yaw) @ (O_PITCH + ry(pitch) @ (O_ROLL + rx(roll) @ O_GRASP))


def fk(lift, arm, yaw, pitch, roll):
    """Grasp-centre pose (4x4) in base_footprint."""
    out = np.eye(4)
    out[:3, :3] = wrist_rotation(yaw, pitch, roll)
    out[:3, 3] = WRIST0 + np.array([arm, 0.0, lift]) + wrist_offset(yaw, pitch, roll)
    return out


def euler_candidates(R):
    """Both ZYX solutions of R = Rz(y) Ry(p) Rx(r)."""
    sp = -np.clip(R[2, 0], -1.0, 1.0)
    p1 = np.arcsin(sp)
    cp = np.cos(p1)
    if cp < 1e-6:  # gimbal lock: only yaw - sign*roll is defined
        return None
    y1 = np.arctan2(R[1, 0], R[0, 0])
    r1 = np.arctan2(R[2, 1], R[2, 2])
    return [(y1, p1, r1), (y1 + np.pi, np.pi - p1, r1 + np.pi)]


def nearest_wrist_angles(R, current, limits=None):
    """Wrist (yaw, pitch, roll) realising R, closest to `current`, inside limits.

    Considers both Euler branches and every 2*pi shift; the Stretch 4 wrist has
    ~310 deg of travel per joint so several are usually feasible. At gimbal
    lock (pitch = +-90 deg) yaw is held at its current value.
    """
    limits = limits or {k: LIMITS[k] for k in ('yaw', 'pitch', 'roll')}
    current = np.asarray(current, float)
    cands = euler_candidates(R)
    if cands is None:
        y = current[0]
        p = np.sign(-R[2, 0]) * np.pi / 2
        M = ry(-p) @ rz(-y) @ R
        cands = [(y, p, np.arctan2(M[2, 1], M[1, 1]))]
    best, best_cost = None, np.inf
    for base in cands:
        options = []
        for value, key in zip(base, ('yaw', 'pitch', 'roll')):
            lo, hi = limits[key]
            ks = np.arange(np.floor((lo - value) / (2 * np.pi)), np.ceil((hi - value) / (2 * np.pi)) + 1)
            vals = value + 2 * np.pi * ks
            vals = vals[(vals >= lo - 1e-9) & (vals <= hi + 1e-9)]
            options.append(vals)
        if any(len(o) == 0 for o in options):
            continue
        choice = np.array([o[np.argmin(np.abs(o - c))] for o, c in zip(options, current)])
        cost = np.sum((choice - current) ** 2)
        if cost < best_cost:
            best, best_cost = choice, cost
    if best is None:  # unreachable orientation: clip the closest branch
        choice = np.array(cands[0])
        for i, key in enumerate(('yaw', 'pitch', 'roll')):
            lo, hi = limits[key]
            choice[i] = np.clip(choice[i] + 2 * np.pi * np.round((current[i] - choice[i]) / (2 * np.pi)), lo, hi)
        best = choice
    return best


@dataclass
class WholeBodySolution:
    lift: float
    arm: float
    yaw: float
    pitch: float
    roll: float
    base_shift_base: np.ndarray   # (dx, dy) the base must move, in the current base frame
    saturated: bool

    def joints(self):
        return np.array([self.lift, self.arm, self.yaw, self.pitch, self.roll])


def whole_body_ik(p_des_base, R_des_base, current, limits=None, arm_margin=0.02,
                  use_base_x=True):
    """Closed-form IK for a desired grasp pose expressed in the *current* base frame.

    `current` = (lift, arm, yaw, pitch, roll). Lateral error is always assigned
    to the holonomic base; forward error goes to the arm, and whatever the arm
    cannot reach (beyond its limits minus `arm_margin`) overflows to base
    forward motion when `use_base_x`.
    """
    limits = dict(LIMITS, **(limits or {}))
    ypr = nearest_wrist_angles(R_des_base, np.asarray(current)[2:], limits)
    o = wrist_offset(*ypr)
    rel = np.asarray(p_des_base) - WRIST0 - o
    lift = float(np.clip(rel[2], *limits['lift']))
    lo, hi = limits['arm_total']
    arm_raw = rel[0]
    arm = float(np.clip(arm_raw, lo + arm_margin, hi - arm_margin)) if use_base_x else float(np.clip(arm_raw, lo, hi))
    dx = arm_raw - arm if use_base_x else 0.0
    dy = rel[1]
    saturated = abs(rel[2] - lift) > 1e-6 or (not use_base_x and abs(arm_raw - arm) > 1e-6)
    return WholeBodySolution(lift, arm, *ypr, np.array([dx, dy]), saturated)


def yaw_from_quat_wxyz(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def planar_pose(base_pose_world):
    """(x, y, heading) from a challenge base pose [x,y,z,qw,qx,qy,qz]."""
    b = np.asarray(base_pose_world, float)
    return np.array([b[0], b[1], yaw_from_quat_wxyz(b[3:7])])
