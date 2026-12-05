"""End-to-end through the *real* challenge code path (no Isaac needed):

leader datagram -> UDP -> hook -> Policy.training_deferred.DeferredTrainingTeleop.before_control
-> recorded action -> Policy.contract.decode_action -> integrated like drive_robot does.

Checks that the recorded action is what moves the robot, with the challenge's own
sign conventions (backend strafe is right-positive), and the switch/clutch keys.
"""
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(os.environ.get('PHYRC_REPO', Path(__file__).resolve().parents[2] / 'PhyRC_2027_Challenge'))
pytestmark = pytest.mark.skipif(not (REPO / 'src/PhyRC_Sim/Policy/training_deferred.py').exists(),
                                reason='challenge repo not available')

KEYMAPS = (
    {"base_fwd_pos": "I", "base_fwd_neg": "K", "base_strafe_pos": "L", "base_strafe_neg": "J",
     "base_turn_pos": "U", "base_turn_neg": "O", "lift_pos": "W", "lift_neg": "S", "arm_pos": "D", "arm_neg": "A",
     "yaw_pos": "E", "yaw_neg": "Q", "pitch_pos": "V", "pitch_neg": "R", "roll_pos": "C", "roll_neg": "Z"},
    {"base_fwd_pos": "UP", "base_fwd_neg": "DOWN", "base_strafe_pos": "RIGHT", "base_strafe_neg": "LEFT",
     "base_turn_pos": "NUMPAD_DIVIDE", "base_turn_neg": "NUMPAD_MULTIPLY", "lift_pos": "NUMPAD_8",
     "lift_neg": "NUMPAD_2", "arm_pos": "NUMPAD_6", "arm_neg": "NUMPAD_4", "yaw_pos": "NUMPAD_9",
     "yaw_neg": "NUMPAD_7", "pitch_pos": "NUMPAD_ADD", "pitch_neg": "NUMPAD_SUBTRACT", "roll_pos": "NUMPAD_3",
     "roll_neg": "NUMPAD_1"})


class FakeRobot:
    def __init__(self, x, y, heading):
        self.pose = np.array([x, y, heading], float)

    def get_world_pose(self):
        h = self.pose[2]
        return np.array([self.pose[0], self.pose[1], 0.0]), np.array([np.cos(h / 2), 0, 0, np.sin(h / 2)])


def make_rig(x, heading):
    from so101_bridge import stretch4 as s4
    lim = s4.LIMITS
    rig = {'state': dict(lift=0.6, arm=0.15, yaw=0.0, pitch=0.0, roll=0.0, gripper_closed=False),
           'robot': FakeRobot(x, 1.0, heading)}
    for k, key in (('lift', 'lift'), ('arm', 'arm_total'), ('yaw', 'yaw'), ('pitch', 'pitch'), ('roll', 'roll')):
        rig[k + '_lo'], rig[k + '_hi'] = lim[key]
    return rig


def integrate(rig, command):
    st, v = rig['state'], command['velocity_commands']
    for axis in ('lift', 'arm', 'yaw', 'pitch', 'roll'):
        st[axis] = float(np.clip(st[axis] + v[axis + '_rate'] * 0.05, rig[axis + '_lo'], rig[axis + '_hi']))
    x, y, h = rig['robot'].pose
    fwd, left = v['base_fwd'], -v['base_strafe']       # backend strafe is right-positive
    rig['robot'].pose += 0.05 * np.array([np.cos(h) * fwd - np.sin(h) * left, np.sin(h) * fwd + np.cos(h) * left,
                                          v['base_turn']])


@pytest.fixture()
def hooked(monkeypatch):
    monkeypatch.setenv('STRETCH4_SO101', '1')
    monkeypatch.setenv('STRETCH4_TRAINING_RECORD', '1')
    monkeypatch.setenv('STRETCH4_SO101_PORT', '50191')
    monkeypatch.setenv('STRETCH4_SO101_FEEDBACK_PORT', '50192')
    monkeypatch.syspath_prepend(str(REPO / 'src/PhyRC_Sim'))
    for name in [m for m in sys.modules if m == 'Policy' or m.startswith('Policy.')]:
        del sys.modules[name]
    from so101_bridge import phyrc_hook
    phyrc_hook._BRIDGE = None
    phyrc_hook.install()
    module = importlib.import_module('Policy.training_deferred')
    yield module, phyrc_hook
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, phyrc_hook._Finder)]
    if phyrc_hook._BRIDGE:
        phyrc_hook._BRIDGE.receiver.close()
    phyrc_hook._BRIDGE = None


def make_teleop(module):
    from Policy.contract import load_contract

    class Recorder:
        tick = 0

        def event(self, *a, **k):
            pass

    class M:
        ROBOT1_KEYMAP, ROBOT2_KEYMAP = KEYMAPS

    t = module.DeferredTrainingTeleop.__new__(module.DeferredTrainingTeleop)
    t.rigs = (make_rig(-0.5, np.radians(270)), make_rig(0.5, np.radians(270)))
    t.M, t.recorder, t.path, t.samples = M, Recorder(), Path('/tmp/x'), 0
    t.contract = load_contract(REPO / 'config/policy_interface.json')
    t.runtime = dict(BASE_LINEAR_RATE=0.616, BASE_ANGULAR_RATE=2.86, LIFT_RATE=1.54, ARM_RATE=1.21, WRIST_RATE=5.5)
    t.pending_toggles, t.phase, t.active = [0, 0], 0, True

    def toggler(i):
        def toggle():
            t.rigs[i]['state']['gripper_closed'] = not t.rigs[i]['state']['gripper_closed']
        return toggle
    t.toggles = (toggler(0), toggler(1))
    return t


def step(t, held=()):
    commands = t.before_control(set(held))
    action = t.action.copy()
    for rig, c in zip(t.rigs, commands):
        integrate(rig, c)
    t.inflight = False
    return action


def test_leader_drives_robot_through_real_recorder(hooked):
    module, hook = hooked
    from so101_bridge import stretch4 as s4
    from so101_bridge.protocol import LeaderSample, UdpSender
    from so101_bridge.so101 import LeaderKinematics
    t = make_teleop(module)
    tx = UdpSender(port=50191)
    q0 = np.array([0.0, -0.4, 0.6, 0.3, 0.0])
    q1 = q0 + np.array([0.3, 0.25, -0.15, 0.1, 0.3])
    seq = 0

    def send(q, grip=0.0):
        nonlocal seq
        seq += 1
        tx.send(LeaderSample(list(q), grip, seq))
        time.sleep(0.002)

    send(q0)
    step(t)                                         # engage robot_0
    rig0 = t.rigs[0]

    def grasp_world(rig):
        st = rig['state']
        T = s4.fk(st['lift'], st['arm'], st['yaw'], st['pitch'], st['roll'])
        x, y, h = rig['robot'].pose
        return s4.rz(h) @ T[:3, 3] + [x, y, 0]

    g0 = grasp_world(rig0)
    recorded = []
    for _ in range(100):
        send(q1)
        recorded.append(step(t))
    kin = LeaderKinematics('leader')
    d = kin.tool_pose(q1)[:3, 3] - kin.tool_pose(q0)[:3, 3]
    expected = g0 + s4.rz(np.radians(270)) @ (np.diag([1.5, 1.5, 2.0]) @ d)
    assert np.linalg.norm(grasp_world(rig0) - expected) < 0.01
    rec = np.array(recorded)
    assert rec.dtype == np.float32 and np.abs(rec).max() <= 1 and np.abs(rec[:, 0, 1]).max() > 0  # base strafe used; continuous, not just -1/0/1
    assert np.any((np.abs(rec) > 0.01) & (np.abs(rec) < 0.99))

    # keyboard override on the active robot wins, then the leader re-latches without a jump
    a = step(t, held={'W'})
    assert a[0, 3] == 1.0
    before = dict(t.rigs[0]['state'])
    send(q1)
    step(t)
    send(q1)
    step(t)
    assert abs(t.rigs[0]['state']['lift'] - before['lift']) < 1e-6

    # switch to robot_1 with B: robot_0 stays put, robot_1 follows from where it is
    r0 = (dict(t.rigs[0]['state']), t.rigs[0]['robot'].pose.copy())
    g1_start = grasp_world(t.rigs[1])
    send(q1)
    step(t, held={'B'})
    for _ in range(40):
        send(q0)
        step(t)
    assert all(abs(t.rigs[0]['state'][k] - r0[0][k]) < 1e-9 for k in ('lift', 'arm', 'yaw', 'pitch', 'roll'))
    assert np.allclose(t.rigs[0]['robot'].pose, r0[1])
    d10 = kin.tool_pose(q0)[:3, 3] - kin.tool_pose(q1)[:3, 3]
    exp1 = g1_start + s4.rz(np.radians(270)) @ (np.diag([1.5, 1.5, 2.0]) @ d10)
    assert np.linalg.norm(grasp_world(t.rigs[1]) - exp1) < 0.01   # robot_1 followed relatively, no jump

    # gripper: trigger squeeze closes robot_1 via the recorded action column 8
    for _ in range(3):
        send(q0, grip=1.0)
        a = step(t)
    assert t.rigs[1]['state']['gripper_closed'] is True


@pytest.fixture()
def hooked_dual(monkeypatch):
    monkeypatch.setenv('STRETCH4_SO101_MODE', 'dual')
    monkeypatch.setenv('STRETCH4_SO101_RESYNC', '1')
    monkeypatch.setenv('STRETCH4_SO101_RESYNC_TIMEOUT', '5')
    yield from _hooked(monkeypatch)


def _hooked(monkeypatch):
    monkeypatch.setenv('STRETCH4_SO101', '1')
    monkeypatch.setenv('STRETCH4_TRAINING_RECORD', '1')
    monkeypatch.setenv('STRETCH4_SO101_PORT', '50191')
    monkeypatch.setenv('STRETCH4_SO101_FEEDBACK_PORT', '50192')
    monkeypatch.syspath_prepend(str(REPO / 'src/PhyRC_Sim'))
    for name in [m for m in sys.modules if m == 'Policy' or m.startswith('Policy.')]:
        del sys.modules[name]
    from so101_bridge import phyrc_hook
    phyrc_hook._BRIDGE = None
    phyrc_hook.install()
    module = importlib.import_module('Policy.training_deferred')
    yield module, phyrc_hook
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, phyrc_hook._Finder)]
    if phyrc_hook._BRIDGE:
        phyrc_hook._BRIDGE.receiver.close()
    phyrc_hook._BRIDGE = None


def test_dual_swap_with_motorised_resync(hooked_dual):
    module, hook = hooked_dual
    from so101_bridge.protocol import EventChannel, LeaderSample, UdpSender
    t = make_teleop(module)
    tx = UdpSender(port=50191)
    host = {arm: EventChannel(bind_port=50192 + arm) for arm in (0, 1)}
    qa = np.array([0.1, -0.4, 0.6, 0.3, 0.0])         # leader posture while driving robot_0
    qb = np.array([-0.2, -0.2, 0.4, 0.5, 0.2])        # follower posture while driving robot_1
    seq = {0: 0, 1: 0}

    def send(arm, q, **buttons):
        seq[arm] += 1
        tx.send(LeaderSample(list(q), 0.0, seq[arm], arm=arm, kind='leader' if arm == 0 else 'follower',
                             buttons=buttons))

    for _ in range(3):
        send(0, qa), send(1, qb)
        time.sleep(0.003)
        step(t)
    assert [tl.active for tl in hook._BRIDGE.teleops] == [0, 1]
    send(0, qa), send(1, qb)
    time.sleep(0.003)
    step(t, held={'B'})                               # swap: arm0 -> robot_1, arm1 -> robot_0
    assert [tl.active for tl in hook._BRIDGE.teleops] == [1, 0]
    time.sleep(0.01)
    ev = {arm: host[arm].poll() for arm in (0, 1)}
    # each arm is asked to move to the posture the *other* arm had with its new robot
    assert np.allclose(ev[0][-1]['q'], qb) and ev[0][-1]['robot'] == 1
    assert np.allclose(ev[1][-1]['q'], qa) and ev[1][-1]['robot'] == 0
    snapshot = [dict(r['state']) for r in t.rigs], [r['robot'].pose.copy() for r in t.rigs]
    for k in range(20):                               # arms travel while 'hold' -> robots must not move
        w = k / 19
        send(0, (1 - w) * qa + w * qb, hold=True), send(1, (1 - w) * qb + w * qa, hold=True)
        time.sleep(0.002)
        step(t)
    for r, st, pose in zip(t.rigs, *snapshot):
        assert all(abs(r['state'][k] - st[k]) < 1e-9 for k in ('lift', 'arm', 'yaw', 'pitch', 'roll'))
        assert np.allclose(r['robot'].pose, pose)
    for _ in range(3):                                # acked: following resumes, still no jump
        send(0, qb, synced=ev[0][-1]['id']), send(1, qa, synced=ev[1][-1]['id'])
        time.sleep(0.002)
        step(t)
    assert not hook._BRIDGE.awaiting
    assert all(tl.map.engaged for tl in hook._BRIDGE.teleops)
    for r, st in zip(t.rigs, snapshot[0]):
        assert abs(r['state']['lift'] - st['lift']) < 1e-6


def test_align_key_moves_base_to_optimal_pose(hooked, monkeypatch):
    module, hook = hooked
    sys.path.insert(0, str(Path(__file__).parent))
    from test_perception import render
    from so101_bridge import stretch4 as s4
    from so101_bridge.base_placement import optimize
    from so101_bridge.body import BodyModel
    from so101_bridge.protocol import LeaderSample, UdpSender
    t = make_teleop(module)
    for rig, (x, y) in zip(t.rigs, ((-1.067, -0.139), (1.067, -0.139))):
        rig['robot'].pose[:] = [x, y, np.radians(270)]
    rgb, d, m = render((0.0, 0.0, 0.0))
    z = np.zeros((4,) + d.shape, d.dtype)
    t.current = ({'rgb': np.concatenate([rgb[None], np.zeros((4,) + rgb.shape, rgb.dtype)]),
                  'depth': np.concatenate([d[None], z]), 'depth_valid': np.concatenate([m[None], z.astype(bool)])},)
    tx = UdpSender(port=50191)
    q0 = np.array([0.0, -0.4, 0.6, 0.3, 0.0])
    for i in range(400):
        tx.send(LeaderSample(list(q0), 0.0, i + 1))
        time.sleep(0.001)
        step(t, held={'M'} if i == 2 else ())
        if i == 2:
            goal = hook._BRIDGE.teleops[0].base_goal.copy()
        if hook._BRIDGE.teleops[0].last_info.get('aligned'):
            break
    pose = t.rigs[0]['robot'].pose
    assert np.linalg.norm(pose[:2] - goal[:2]) < 0.02 and abs(s4.wrap(pose[2] - goal[2])) < np.radians(3)
    assert np.linalg.norm(pose[:2] - [-1.067, -0.139]) > 0.1          # it actually moved
