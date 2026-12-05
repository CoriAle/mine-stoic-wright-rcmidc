"""SO-101 leader -> the real AgileX NERO over CAN (pyAgxArm), with a log for identification.

Same mapping as ``nero_mujoco``: clutched relative pose of the leader tool -> NERO end effector, DLS IK on the
NERO model (your MJCF, or the kinematic one from the URDF). The difference is what receives the joint targets:
the real arm through pyAgxArm, with guards a simulator does not need.

Per control tick (``rate`` Hz, 50 by default):

1. read the measured joints (``get_joint_angles``, rad, with the SDK timestamp and receive rate);
2. if the leader sample is fresh and the clutch is engaged, IK gives a target; otherwise hold;
3. guards: joint-speed limit on the command, joint limits (intersection of the model's and the SDK's preset),
   and a tracking guard: if the measured joints lag the command by more than ``max_track_err_rad``, the command
   stops advancing and, after ``track_err_hold_s``, the clutch opens (collision or stall);
4. write the command (``move_j``: position-velocity mode, smoothed by the controller; ``move_js``: MIT
   passthrough, unsmoothed, only with an explicit opt-in);
5. log host timestamps around the write and the read, command, measurement, SDK timestamp/rate, arm status.

The log (``.npz``) is the input of the closed-loop identification (LSDC-FISICC/SO101-ARM-Papers, private): reference ``q_cmd`` → measured
``q_meas`` per joint, with host timestamps for the timing envelope (latency, jitter, achieved period).

Nothing here disables the arm on exit: ``disable()`` removes motor power and a raised arm would fall. Quitting
leaves the arm holding its measured position; use the hardware emergency stop or ``electronic_emergency_stop``
(slow damped descent) to stop it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# pyAgxArm ROBOT_JOINT_LIMIT_PRESET_RAD["nero"] (commit d90e234: J6 limited to -42..50 deg)
SDK_NERO_LIMITS_RAD = np.array([[-2.705261, 2.705261], [-1.745330, 1.745330], [-2.757621, 2.757621],
                                [-1.012291, 2.146755], [-2.757621, 2.757621], [-0.733039, 0.872665],
                                [-1.570797, 1.570797]])


@dataclass
class Reading:
    q: np.ndarray            # 7 joints [rad]
    t_sdk: float = np.nan    # SDK receive timestamp [s]
    hz: float = np.nan       # SDK receive rate of the joint feedback [Hz]
    status: int = -1         # arm_status code (0 = NORMAL), -1 unknown


class PyAgxArmDriver:
    """Thin wrapper around pyAgxArm for the NERO (import deferred: tests run without the SDK)."""

    def __init__(self, channel="can0", interface="socketcan", firmware="DEFAULT", mode="j", speed_percent=30,
                 gripper=False):
        from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

        if mode not in ("j", "js"):
            raise ValueError("mode must be 'j' (move_j) or 'js' (move_js)")
        cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=getattr(NeroFW, firmware),
                                    interface=interface, channel=channel)
        self.robot = AgxArmFactory.create_arm(cfg)
        self.gripper = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER) if gripper else None
        self.mode, self.speed_percent = mode, int(speed_percent)

    def connect(self) -> None:
        self.robot.connect()

    def enable(self, timeout_s: float = 5.0) -> bool:
        t0 = time.monotonic()
        while not self.robot.enable():
            if time.monotonic() - t0 > timeout_s:
                return False
            time.sleep(0.01)
        if self.mode == "j":
            self.robot.set_speed_percent(self.speed_percent)
        return True

    def read(self) -> Reading | None:
        ja = self.robot.get_joint_angles()
        if ja is None:
            return None
        st = self.robot.get_arm_status()
        status = int(getattr(st.msg, "arm_status", -1)) if st is not None else -1
        return Reading(np.asarray(ja.msg, float), float(ja.timestamp), float(ja.hz), status)

    def flange_pose(self):
        fp = self.robot.get_flange_pose()
        return None if fp is None else np.asarray(fp.msg, float)

    def command(self, q: np.ndarray) -> None:
        (self.robot.move_j if self.mode == "j" else self.robot.move_js)([float(v) for v in q])

    def grip(self, width_m: float, force_n: float) -> None:
        if self.gripper is not None:
            self.gripper.move_gripper_m(value=float(width_m), force=float(force_n))

    def estop(self) -> None:
        self.robot.electronic_emergency_stop()

    def close(self) -> None:
        if hasattr(self.robot, "disconnect"):
            self.robot.disconnect()


class FakeNero:
    """Stand-in for dry runs and tests: first-order lag with a transport delay on each joint."""

    def __init__(self, q0=(0.0, 0.6, 0.0, 1.3, 0.0, 0.3, 0.0), tau_s=0.05, delay_s=0.02, rate_hz=200.0):
        self.q = np.asarray(q0, float).copy()
        self.tau, self.delay, self.dt = tau_s, delay_s, 1.0 / rate_hz
        self.queue: list[tuple[float, np.ndarray]] = []
        self.target = self.q.copy()
        self.t = time.monotonic()
        self.commands, self.grips, self.stopped = [], [], False
        self.blocked: set[int] = set()  # joints that do not move (simulated collision)

    def connect(self):
        pass

    def enable(self, timeout_s=5.0):
        return True

    def _advance(self):
        now = time.monotonic()
        while self.t < now:
            self.t += self.dt
            while self.queue and self.queue[0][0] <= self.t:
                self.target = self.queue.pop(0)[1]
            a = self.dt / (self.tau + self.dt)
            moving = np.array([j not in self.blocked for j in range(7)])
            self.q = np.where(moving, self.q + a * (self.target - self.q), self.q)

    def read(self):
        self._advance()
        return Reading(self.q.copy(), self.t, 1.0 / self.dt, 0)

    def flange_pose(self):
        return None

    def command(self, q):
        self.commands.append(np.asarray(q, float).copy())
        self.queue.append((time.monotonic() + self.delay, np.asarray(q, float).copy()))

    def grip(self, width_m, force_n):
        self.grips.append(width_m)

    def estop(self):
        self.stopped = True

    def close(self):
        pass


@dataclass
class SafetyConfig:
    max_joint_speed: float = 1.0      # [rad/s] on every joint command
    max_track_err: float = 0.35       # [rad] |command - measured| before the command stops advancing
    track_err_hold_s: float = 0.5     # then the clutch opens
    limit_margin: float = 0.03        # [rad] inside the joint limits


@dataclass
class Log:
    rows: dict = field(default_factory=lambda: {k: [] for k in (
        "t", "t_write0", "t_write1", "t_read0", "t_read1", "t_sdk", "sdk_hz", "status", "engaged", "leader_seq",
        "leader_stamp", "leader_q", "leader_grip", "q_target", "q_cmd", "q_meas", "grip_closed")})

    def add(self, **kw):
        for k, v in kw.items():
            self.rows[k].append(v)

    def save(self, path, meta: dict):
        import json

        arrays = {k: np.asarray(v, float) for k, v in self.rows.items()}
        np.savez(path, meta=json.dumps(meta), **arrays)


class RealNeroTeleop:
    """One control tick at a time; ``run`` loops it in real time."""

    def __init__(self, driver, tele, joint_limits, safety: SafetyConfig | None = None, rate_hz=50.0,
                 grip_open_m=0.08, grip_force_n=10.0):
        self.d, self.tele = driver, tele
        self.s = safety or SafetyConfig()
        lim = np.asarray(joint_limits, float)
        self.lo, self.hi = lim[:, 0] + self.s.limit_margin, lim[:, 1] - self.s.limit_margin
        self.dt = 1.0 / rate_hz
        self.grip_open_m, self.grip_force_n = grip_open_m, grip_force_n
        self.log = Log()
        self.q_cmd = None
        self.q_model = None          # full model qpos the IK works on (arm joints = last command)
        self.qadr = tele.ik.qadr
        self.track_bad_since = None
        self.last_grip = None

    def sync(self, reading: Reading):
        """Latch the measured posture as the current command (no jump at the first tick) and as the null-space
        rest posture of the IK: otherwise, with the leader still, the null-space term slowly reconfigures the
        redundant joints toward the model's rest posture (measured: up to 3 deg in 2 s, end effector still)."""
        self.q_cmd = np.clip(reading.q, self.lo, self.hi)
        ik = self.tele.ik
        ik.rest = np.clip(self.q_cmd, ik.lo, ik.hi)
        self.q_model = np.zeros(self.tele.ik.m.nq)
        self.q_model[self.qadr] = self.q_cmd

    def tick(self, sample, now=None):
        now = time.monotonic() if now is None else now
        t_r0 = time.monotonic()
        r = self.d.read()
        t_r1 = time.monotonic()
        if r is None:
            return None
        if self.q_cmd is None:
            self.sync(r)
        q_target, closed = self.tele.step(sample, self.q_model)
        engaged = q_target is not None
        target = q_target[self.qadr] if engaged else self.q_cmd
        step = np.clip(target - self.q_cmd, -self.s.max_joint_speed * self.dt, self.s.max_joint_speed * self.dt)
        q_new = np.clip(self.q_cmd + step, self.lo, self.hi)
        err = np.abs(q_new - r.q).max()
        if err > self.s.max_track_err:  # the arm does not follow: do not run away from it
            q_new = self.q_cmd
            self.track_bad_since = self.track_bad_since or now
            if now - self.track_bad_since > self.s.track_err_hold_s and not self.tele.paused:
                self.tele.toggle_clutch()  # open the clutch; the operator re-engages with N
                print(f"[nero] tracking error {np.degrees(err):.1f} deg for {self.s.track_err_hold_s} s: clutch OPEN")
        else:
            self.track_bad_since = None
        t_w0 = time.monotonic()
        self.d.command(q_new)
        t_w1 = time.monotonic()
        if closed is not None and closed != self.last_grip:
            self.d.grip(0.0 if closed else self.grip_open_m, self.grip_force_n)
            self.last_grip = closed
        self.q_cmd = q_new
        self.q_model[self.qadr] = q_new
        self.log.add(t=now, t_write0=t_w0, t_write1=t_w1, t_read0=t_r0, t_read1=t_r1, t_sdk=r.t_sdk, sdk_hz=r.hz,
                     status=r.status, engaged=float(engaged), leader_seq=getattr(sample, "seq", -1) if sample else -1,
                     leader_stamp=getattr(sample, "stamp", np.nan) if sample else np.nan,
                     leader_q=list(sample.q) if sample else [np.nan] * 5,
                     leader_grip=sample.grip if sample else np.nan, q_target=list(target), q_cmd=list(q_new),
                     q_meas=list(r.q), grip_closed=np.nan if closed is None else float(closed))
        return q_new

    def run(self, receiver, arm=0, should_stop=lambda: False, duration_s=None):
        t_end = None if duration_s is None else time.monotonic() + duration_s
        next_t = time.monotonic()
        while not should_stop() and (t_end is None or time.monotonic() < t_end):
            self.tick(receiver.latest(arm))
            next_t += self.dt
            time.sleep(max(0.0, next_t - time.monotonic()))


def multisine(t, amp, f_lo, f_hi, n=8, seed=0):
    """Sum of n sines log-spaced in [f_lo, f_hi] Hz with Schroeder phases (low crest factor), scaled so its peak is
    ``amp``, faded in and out over 1 s."""
    f = np.geomspace(f_lo, f_hi, n)
    k = np.arange(1, n + 1)
    phi = -np.pi * k * (k - 1) / n
    u = np.sin(2 * np.pi * np.outer(t, f) + phi).sum(axis=1)
    u *= amp / np.abs(u).max()
    fade = np.clip(np.minimum(t - t[0], t[-1] - t) / 1.0, 0, 1)
    return u * fade


def excite(loop: "RealNeroTeleop", joint: int, amp_rad: float, f_lo: float, f_hi: float, duration_s: float, seed=0):
    """Identification experiment (X2): multisine on one joint around the measured posture, the others held.
    Goes through the same guards and log as teleoperation (``loop.tick`` with a fixed target)."""
    r = None
    while r is None:
        r = loop.d.read()
    loop.sync(r)
    q0 = loop.q_cmd.copy()
    t = np.arange(0, duration_s, loop.dt)
    u = multisine(t, amp_rad, f_lo, f_hi, seed=seed)

    class Fixed:  # a stand-in for the teleoperation mapping: the target is the excitation
        paused = False
        ik = loop.tele.ik

        def __init__(self):
            self.k = 0

        def step(self, sample, q_model):
            q = q_model.copy()
            q[loop.qadr] = q0
            q[loop.qadr[joint]] = q0[joint] + u[min(self.k, len(u) - 1)]
            self.k += 1
            return q, None

        def toggle_clutch(self):
            self.paused = True

    tele, loop.tele = loop.tele, Fixed()
    next_t = time.monotonic()
    try:
        for _ in range(len(t)):
            if loop.tele.paused:
                break
            loop.tick(None)
            next_t += loop.dt
            time.sleep(max(0.0, next_t - time.monotonic()))
    finally:
        loop.tele = tele


def joint_limits(ik, sdk_limits=SDK_NERO_LIMITS_RAD):
    """Intersection of the model's joint ranges and the SDK preset."""
    m = ik.m
    lim = np.array([m.jnt_range[j] for j in ik.jids], float)
    limited = m.jnt_limited[ik.jids].astype(bool)
    lim[~limited] = [-np.inf, np.inf]
    return np.c_[np.maximum(lim[:, 0], sdk_limits[:, 0]), np.minimum(lim[:, 1], sdk_limits[:, 1])]
