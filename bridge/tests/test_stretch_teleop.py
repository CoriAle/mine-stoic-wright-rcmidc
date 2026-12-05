import numpy as np
import pytest

from fake_phyrc import FakeStretch
from so101_bridge import stretch4 as s4
from so101_bridge.protocol import LeaderSample
from so101_bridge.so101 import LeaderKinematics
from so101_bridge.stretch_teleop import StretchTeleop, TeleopConfig

KIN = LeaderKinematics('leader')
Q0 = np.array([0.0, -0.4, 0.6, 0.3, 0.0])


def run(teleop, robots, q, grip=0.0, steps=80):
    for _ in range(steps):
        a, owned = teleop.step(LeaderSample(list(q), grip), [r.state() for r in robots])
        assert a.dtype == np.float32 and np.all(np.abs(a) <= 1) and np.isfinite(a).all()
        for r, row in zip(robots, a):
            r.apply(row)
    return a, owned


def test_relative_cartesian_tracking_with_base():
    robots = [FakeStretch(base=(-0.5, 1.0, np.radians(270))), FakeStretch(base=(0.5, 1.0, np.radians(270)))]
    tele = StretchTeleop(TeleopConfig(scale=(1.5, 1.5, 2.0)))
    run(tele, robots, Q0, steps=2)                       # engage
    G0 = robots[0].grasp_world()
    L0 = KIN.tool_pose(Q0)
    q1 = Q0 + np.array([0.35, 0.25, -0.2, 0.1, 0.4])     # pan (lateral), reach, wrist, roll
    run(tele, robots, q1, steps=120)
    L1 = KIN.tool_pose(q1)
    dl = L1[:3, 3] - L0[:3, 3]
    # expected displacement, in the robot's base frame at engage, rotated to world
    expected = G0[:3, 3] + s4.rz(np.radians(270)) @ (np.diag([1.5, 1.5, 2.0]) @ dl)
    got = robots[0].grasp_world()
    assert np.linalg.norm(got[:3, 3] - expected) < 0.01, (got[:3, 3], expected)
    dR = L1[:3, :3] @ L0[:3, :3].T
    R_exp = s4.rz(np.radians(270)) @ dR @ s4.rz(np.radians(270)).T @ G0[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R_exp.T @ got[:3, :3]) - 1) / 2, -1, 1)))
    assert ang < 1.0
    # the other robot never moved
    assert np.allclose(robots[1].base, (0.5, 1.0, np.radians(270))) and np.allclose(robots[1].targets, (0.6, 0.15, 0, 0, 0))


def test_switch_and_gripper_arming():
    robots = [FakeStretch(), FakeStretch(base=(1.0, 0, 0))]
    robots[1].closed = True                       # robot_1 is holding the shirt
    tele = StretchTeleop()
    run(tele, robots, Q0, grip=1.0, steps=5)       # squeeze: robot_0 armed? trigger closed != open -> not armed
    assert robots[0].closed is False and not tele.grip_armed
    run(tele, robots, Q0, grip=0.0, steps=2)       # release -> agrees -> armed
    assert tele.grip_armed
    run(tele, robots, Q0, grip=1.0, steps=2)
    assert robots[0].closed is True
    tele.switch()
    a, owned = run(tele, robots, Q0, grip=0.0, steps=5)   # trigger released but robot_1 holds: must NOT open
    assert robots[1].closed is True and not owned[1, 8]
    run(tele, robots, Q0, grip=1.0, steps=2)
    run(tele, robots, Q0, grip=0.0, steps=2)              # now a deliberate release opens it
    assert robots[1].closed is False


def test_stale_stream_stops_everything():
    tele = StretchTeleop()
    a, owned = tele.step(None, [FakeStretch().state(), FakeStretch().state()])
    assert not owned.any() and not a.any() and not tele.map.engaged


def test_no_jump_on_engage():
    robots = [FakeStretch(targets=(0.9, 0.3, 0.5, -0.4, 0.2)), FakeStretch()]
    tele = StretchTeleop()
    before = robots[0].targets.copy(), robots[0].base.copy()
    run(tele, robots, Q0 + 0.3, steps=10)
    assert np.allclose(robots[0].targets, before[0], atol=1e-6) and np.allclose(robots[0].base, before[1], atol=1e-6)


def test_dual_arms_follower_as_second_leader():
    robots = [FakeStretch(base=(-0.5, 1.0, np.radians(270))), FakeStretch(base=(0.5, 1.0, np.radians(270)))]
    left = StretchTeleop(robot=0, fixed=True)
    right = StretchTeleop(robot=1, fixed=True)
    fk_f = LeaderKinematics('follower')
    g0 = [r.grasp_world()[:3, 3].copy() for r in robots]
    q1 = Q0 + np.array([0.0, 0.2, -0.1, 0.0, 0.0])
    for step in range(120):
        qa = Q0 if step < 2 else q1
        sa = LeaderSample(list(qa), 0.0, arm=0, kind='leader')
        sb = LeaderSample(list(qa), 0.0, arm=1, kind='follower')
        states = [r.state() for r in robots]
        a0, m0 = left.step(sa, states)
        a1, m1 = right.step(sb, states)
        assert not (m0 & m1).any()            # each arm owns only its own robot row
        act = np.where(m0, a0, a1)
        for r, row in zip(robots, act):
            r.apply(row)
    assert left.switch() == 0                 # fixed binding ignores the switch key
    d_leader = KIN.tool_pose(q1)[:3, 3] - KIN.tool_pose(Q0)[:3, 3]
    d_follow = fk_f.tool_pose(q1)[:3, 3] - fk_f.tool_pose(Q0)[:3, 3]
    for r, g, d in zip(robots, g0, (d_leader, d_follow)):
        exp = g + s4.rz(np.radians(270)) @ (np.diag([1.5, 1.5, 2.0]) @ d)
        assert np.linalg.norm(r.grasp_world()[:3, 3] - exp) < 0.01


def test_hold_flag_disengages():
    tele = StretchTeleop()
    robots = [FakeStretch(), FakeStretch()]
    run(tele, robots, Q0, steps=2)
    assert tele.map.engaged
    a, owned = tele.step(LeaderSample(list(Q0), 0.0, buttons={'hold': True}), [r.state() for r in robots])
    assert not owned.any() and not tele.map.engaged
