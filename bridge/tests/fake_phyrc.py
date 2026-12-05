"""Kinematic stand-in for the PhyRC controller, reproducing its documented semantics:

* policy 20 Hz, controller 60 Hz: each normalized action is held for 3 ticks;
* lift/arm/wrist targets integrate rate*a*dt and clip to the joint limits;
* base velocity ramps toward a*BASE_LINEAR_RATE with BASE_LINEAR_ACCEL, heading held;
* gripper command > 0.5 closes, < -0.5 opens, else holds.
Joints are assumed to track their targets perfectly (they lag in the real sim).
"""
import numpy as np

from so101_bridge import stretch4 as s4
from so101_bridge.stretch_teleop import DEFAULT_RATES, RobotState

ACCEL = 1.32


class FakeStretch:
    def __init__(self, base=(0.0, 0.0, 0.0), targets=(0.6, 0.15, 0.0, 0.0, 0.0)):
        self.targets = np.array(targets, float)
        self.base = np.array(base, float)
        self.vel = np.zeros(2)
        self.wz = 0.0
        self.closed = False

    def state(self):
        lim = {k: s4.LIMITS[k] for k in ('lift', 'arm_total', 'yaw', 'pitch', 'roll')}
        return RobotState(self.targets.copy(), self.base.copy(), self.closed, lim)

    def apply(self, row, rates=DEFAULT_RATES):
        dt = 1 / 60
        rate = np.array([rates['LIFT_RATE'], rates['ARM_RATE']] + [rates['WRIST_RATE']] * 3)
        lims = [s4.LIMITS[k] for k in ('lift', 'arm_total', 'yaw', 'pitch', 'roll')]
        if row[8] > 0.5:
            self.closed = True
        elif row[8] < -0.5:
            self.closed = False
        for _ in range(3):
            self.targets = np.array([np.clip(t + a * r * dt, *l) for t, a, r, l in zip(self.targets, row[3:8], rate, lims)])
            want = np.array(row[:2]) * rates['BASE_LINEAR_RATE']
            self.vel += np.clip(want - self.vel, -ACCEL * dt, ACCEL * dt)
            want_w = row[2] * rates['BASE_ANGULAR_RATE']
            self.wz += np.clip(want_w - self.wz, -4.4 * dt, 4.4 * dt)
            self.base[2] += self.wz * dt
            c, s = np.cos(self.base[2]), np.sin(self.base[2])
            self.base[:2] += dt * np.array([c * self.vel[0] - s * self.vel[1], s * self.vel[0] + c * self.vel[1]])

    def grasp_world(self):
        T = s4.fk(*self.targets)
        x, y, h = self.base
        W = np.eye(4)
        W[:3, :3] = s4.rz(h)
        W[:3, 3] = [x, y, 0]
        return W @ T
