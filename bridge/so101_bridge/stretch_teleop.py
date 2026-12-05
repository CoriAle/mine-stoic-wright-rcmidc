"""SO-101 leader -> one of the two PhyRC Stretch 4 robots, as a normalized (2, 9) action.

Pure numpy and simulator-agnostic, so it is unit-tested here and runs unchanged
inside the Isaac container (phyrc_hook.py) or offline.

Control law (per 20 Hz policy step, dt = 0.05 s):
  * the challenge controller integrates `target += a * RATE * dt` for lift, arm
    and wrist, so a = kp * (q_des - target) / (RATE * dt) drives the *controller
    target* to the reference without overshoot (kp = 1 is dead-beat). It reads
    the controller target, not the measured joint, so it never fights the lag
    of the physical joint.
  * the holonomic base is a velocity servo: v = kp_base * e (base frame),
    normalised by BASE_LINEAR_RATE, with a small dead-band.
  * whole-body IK (stretch4.whole_body_ik): z -> lift, x -> arm (overflow to the
    base), y -> base strafe; orientation -> wrist yaw/pitch/roll.

Keys (handled by the caller): switch arm, clutch. Gripper intent is armed only
once the trigger agrees with the robot's current gripper state, so switching to
a robot that is holding the shirt never drops it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import stretch4 as s4
from .clutch import RelativePoseMap
from .so101 import GripHysteresis, LeaderKinematics
from .tracking import DEFAULT_RATES, POLICY_DT, base_action, joint_action, world_to_base  # noqa: F401

COLS = ('base_forward_velocity', 'base_left_velocity', 'base_yaw_velocity', 'lift_velocity',
        'arm_extension_velocity', 'wrist_yaw_velocity', 'wrist_pitch_velocity', 'wrist_roll_velocity',
        'gripper_command')


@dataclass
class RobotState:
    targets: np.ndarray            # controller targets: lift, arm(total), yaw, pitch, roll
    base: np.ndarray               # world x, y, heading
    gripper_closed: bool
    limits: dict = field(default_factory=lambda: {k: s4.LIMITS[k] for k in ('lift', 'arm_total', 'yaw', 'pitch', 'roll')})


@dataclass
class TeleopConfig:
    scale: tuple = (1.5, 1.5, 2.0)          # robot x (arm/base fwd), y (base strafe), z (lift)
    rotation_scale: float = 1.0
    leader_yaw_deg: float = 0.0             # rotation of the leader base w.r.t. the robot base (about z)
    kp_joint: float = 0.6
    kp_base: float = 2.5                    # 1/s
    base_deadband_m: float = 0.004
    max_base_fraction: float = 0.6          # of BASE_LINEAR_RATE
    use_base: bool = True                   # strafe + arm overflow; False = arm/lift/wrist only
    joint_deadband: tuple = (0.002, 0.002, 0.01, 0.01, 0.01)


def _rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


_KINEMATICS = {}


def kinematics_for(kind):
    if kind not in _KINEMATICS:
        _KINEMATICS[kind] = LeaderKinematics(kind)
    return _KINEMATICS[kind]


class StretchTeleop:
    """One input arm driving one robot. `robot` is switchable unless `fixed`."""

    def __init__(self, config: TeleopConfig | None = None, rates: dict | None = None, robot=0, fixed=False):
        self.cfg = config or TeleopConfig()
        self.rates = dict(DEFAULT_RATES, **(rates or {}))
        self.map = RelativePoseMap(self.cfg.scale, _rotz(self.cfg.leader_yaw_deg), self.cfg.rotation_scale)
        self.fixed = fixed
        self.active = robot
        self.paused = False         # clutch: True = not following
        self.grip = GripHysteresis()
        self.grip_armed = False
        self.base0 = None
        self.base_goal = None       # world (x, y, heading) from the workspace-alignment assist
        self.last_info = {}

    # ---- operator events -------------------------------------------------
    def switch(self):
        if self.fixed:
            return self.active
        self.active = 1 - self.active
        self.release()
        return self.active

    def toggle_clutch(self):
        self.paused = not self.paused
        self.release()
        return self.paused

    def release(self):
        self.map.release()
        self.base0 = None
        self.grip_armed = False
        self.base_goal = None

    def set_base_goal(self, goal):
        """Drive the base to `goal` while the IK keeps the gripper where it is (x, z and
        orientation exactly; a lateral base move shows up as gripper drift until arrival)."""
        self.base_goal = None if goal is None else np.asarray(goal, float)

    on_reset = release

    # ---- main step -------------------------------------------------------
    def _engage(self, T_leader, state: RobotState):
        self.map.engage(T_leader, s4.fk(*state.targets))
        self.base0 = np.array(state.base, float)
        self.grip.closed = bool(state.gripper_closed)
        self.grip_armed = False

    def step(self, sample, states):
        """Return (action (2,9) float32, owned mask (2,9) bool).

        `sample`: protocol.LeaderSample or None (stale/absent -> nothing owned).
        `states`: two RobotState.
        """
        action = np.zeros((2, 9), np.float32)
        owned = np.zeros((2, 9), bool)
        holding = sample is not None and getattr(sample, 'hold', False)
        if sample is None or self.paused or holding:
            if sample is None or holding:
                self.release()
            self.last_info = {'engaged': False, 'active': self.active, 'paused': self.paused, 'hold': holding}
            return action, owned
        st = states[self.active]
        T_leader = kinematics_for(getattr(sample, 'kind', 'leader')).tool_pose(np.asarray(sample.q, float))
        if not self.map.engaged:
            self._engage(T_leader, st)
        T_des_b0 = self.map.target(T_leader)

        # desired grasp pose -> current base frame (base may have moved since engage)
        x0, y0, h0 = self.base0
        x, y, h = st.base
        dh = h - h0
        c0, s0 = np.cos(h0), np.sin(h0)
        offset_b0 = np.array([c0 * (x - x0) + s0 * (y - y0), -s0 * (x - x0) + c0 * (y - y0), 0.0])
        Rcur = s4.rz(-dh)
        p_des = Rcur @ (T_des_b0[:3, 3] - offset_b0)
        R_des = Rcur @ T_des_b0[:3, :3]
        limits = dict(st.limits)
        sol = s4.whole_body_ik(p_des, R_des, st.targets, limits={
            'lift': limits['lift'], 'arm_total': limits['arm_total'], 'yaw': limits['yaw'],
            'pitch': limits['pitch'], 'roll': limits['roll']}, use_base_x=self.cfg.use_base)

        action[self.active, 3:8] = joint_action(sol.joints(), st.targets, self.rates, self.cfg.kp_joint,
                                                self.cfg.joint_deadband)
        owned[self.active, 3:8] = True
        aligning = self.base_goal is not None
        if aligning:
            err_xy = world_to_base(self.base_goal[:2], st.base)
            err_yaw = float(s4.wrap(self.base_goal[2] - st.base[2]))
            action[self.active, 0:3] = base_action(err_xy, err_yaw, self.rates, self.cfg.kp_base,
                                                   deadband=self.cfg.base_deadband_m,
                                                   max_fraction=self.cfg.max_base_fraction)
            owned[self.active, 0:3] = True
            if np.linalg.norm(err_xy) < 0.015 and abs(err_yaw) < np.radians(2):
                self.release()          # re-latch the leader at the new configuration
                self.last_info = {'engaged': False, 'active': self.active, 'aligned': True}
                action[self.active, 0:3] = 0.0
                return action, owned
        elif self.cfg.use_base:
            action[self.active, 0:3] = base_action(sol.base_shift_base, 0.0, self.rates, self.cfg.kp_base,
                                                   deadband=self.cfg.base_deadband_m,
                                                   max_fraction=self.cfg.max_base_fraction)
            owned[self.active, 0:2] = True

        want_closed = self.grip(sample.grip)
        if not self.grip_armed:
            self.grip_armed = want_closed == bool(st.gripper_closed)
        elif want_closed != bool(st.gripper_closed):
            action[self.active, 8] = 1.0 if want_closed else -1.0
        owned[self.active, 8] = self.grip_armed

        self.last_info = {'engaged': True, 'active': self.active, 'grip_armed': self.grip_armed, 'aligning': aligning,
                          'q_des': sol.joints(), 'base_err': sol.base_shift_base, 'saturated': sol.saturated}
        return action, owned
