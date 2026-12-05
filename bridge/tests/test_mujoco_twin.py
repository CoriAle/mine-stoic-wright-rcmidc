"""MuJoCo kinematic twin: kinematics vs the challenge's PhysX recording, action semantics,
the SO-101 Bridge running on it, and perception on its rendered overview camera."""
import csv
import os
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
from so101_bridge.mujoco_phyrc import PhyRCMujoco  # noqa: E402

REPO = Path(os.environ.get('PHYRC_REPO', Path(__file__).resolve().parents[2] / 'PhyRC_2027_Challenge'))
CSV = REPO / 'docs/examples/teleop/demo_0_obs.csv'


def _quat_err_deg(a, b):
    d = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return np.degrees(2 * np.arccos(min(1.0, d)))


@pytest.mark.skipif(not CSV.exists(), reason='challenge repo not available')
def test_twin_kinematics_match_physx_recording():
    sim = PhyRCMujoco()
    rows = list(csv.DictReader(open(CSV, encoding='utf-8-sig')))
    wp = wr = wf = 0.0
    for r in rows[::5]:
        jp = [float(r[f'joint_position[{i}]']) for i in range(26)]
        bp = [float(r[f'base_pose_world[{i}]']) for i in range(14)]
        sim.set_state(bp, joint_position=jp)
        o = sim.observation()
        g = np.array([float(r[f'grasp_pose_base[{i}]']) for i in range(14)]).reshape(2, 7)
        f = np.array([float(r[f'fingertip_position_base[{i}]']) for i in range(12)]).reshape(2, 2, 3)
        wp = max(wp, np.abs(o['grasp_pose_base'][:, :3] - g[:, :3]).max())
        wr = max(wr, max(_quat_err_deg(o['grasp_pose_base'][k, 3:], g[k, 3:]) for k in range(2)))
        wf = max(wf, np.abs(o['fingertip_position_base'] - f).max())
    assert wp < 1e-5 and wr < 0.05 and wf < 1e-5          # wr limited by float32 quaternions


def test_action_semantics_match_the_challenge():
    sim = PhyRCMujoco(joint_tau=0)
    a = np.zeros((2, 9), np.float32)
    a[0, 3] = 1.0                       # lift up
    a[1, 1] = 1.0                       # robot_1 strafe LEFT (policy convention)
    a[0, 8] = 1.0                       # close robot_0
    x1 = sim.base[1].copy()
    sim.step(a)
    assert sim.rigs[0]['state']['lift'] == pytest.approx(1.54 * 0.05, rel=1e-6)
    assert sim.rigs[0]['state']['gripper_closed'] is True
    assert sim.rigs[1]['state']['base_strafe'] < 0                 # backend strafe is right-positive
    for _ in range(20):
        sim.step(a)
    left = np.array([-np.sin(x1[2]), np.cos(x1[2])])               # heading 270 deg -> left is +x world
    d = sim.base[1, :2] - x1[:2]
    assert d @ left > 0.1 and abs(left[0] * d[1] - left[1] * d[0]) < 1e-6
    o = sim.observation()
    assert o['joint_position'].shape == (2, 13) and o['controller_target'].shape == (2, 9)
    assert o['previous_action'].dtype == np.float32 and np.array_equal(o['previous_action'], a)


def test_bridge_drives_the_twin(monkeypatch):
    monkeypatch.setenv('STRETCH4_SO101_PORT', '50181')
    monkeypatch.setenv('STRETCH4_SO101_FEEDBACK_PORT', '50182')
    monkeypatch.setenv('STRETCH4_SO101_MODE', 'single')
    from so101_bridge import stretch4 as s4
    from so101_bridge.phyrc_hook import Bridge
    from so101_bridge.protocol import LeaderSample, UdpSender
    from so101_bridge.so101 import LeaderKinematics
    sim = PhyRCMujoco(joint_tau=0)
    bridge = Bridge()
    bridge.attach(sim)
    tx = UdpSender(port=50181)
    kin = LeaderKinematics('leader')
    q0 = np.array([0.0, -0.4, 0.6, 0.3, 0.0])
    q1 = q0 + np.array([0.2, 0.2, -0.1, 0.1, 0.2])

    def grasp_world():
        x, y, h = sim.base[0]
        return s4.rz(h) @ s4.fk(*[sim.rigs[0]['state'][k] for k in ('lift', 'arm', 'yaw', 'pitch', 'roll')])[:3, 3] + [x, y, 0]

    try:
        for i in range(160):
            tx.send(LeaderSample(list(q0 if i < 3 else q1), 0.0, i + 1))
            time.sleep(0.001)
            closed = [r['state']['gripper_closed'] for r in sim.rigs]
            if i == 2:
                g0 = grasp_world()
            sim.step(bridge.merge(np.zeros((2, 9), np.float32), set(), closed))
        d = kin.tool_pose(q1)[:3, 3] - kin.tool_pose(q0)[:3, 3]
        expected = g0 + s4.rz(sim.base[0, 2]) @ (np.diag([1.5, 1.5, 2.0]) @ d)
        assert np.linalg.norm(grasp_world() - expected) < 0.015
    finally:
        bridge.receiver.close()


def _renderer_ok():
    try:
        sim = PhyRCMujoco(render=True)
        sim.render_policy_cameras()
        return True
    except Exception:  # noqa: BLE001  (no OpenGL backend: set MUJOCO_GL=egl or osmesa)
        return False


@pytest.mark.skipif(not _renderer_ok(), reason='no offscreen OpenGL (MUJOCO_GL=egl/osmesa)')
def test_perception_on_twin_render():
    from tpgmm.perception import FrameCalibration, calibrate, estimate_frames
    sim = PhyRCMujoco(render=True, seed=11)
    obs = sim.reset(randomize=False)
    assert obs['rgb'].shape == (5, 256, 256, 3) and obs['depth'].shape == (5, 256, 256, 1)
    cal = calibrate(obs['depth'][0], obs['depth_valid'][0], FrameCalibration())
    for _ in range(4):
        obs = sim.reset(randomize=True)
        frames, info = estimate_frames(obs['rgb'][0], obs['depth'][0], obs['depth_valid'][0], cal)
        err = frames['manikin'] - sim.manikin
        assert info['spawn_ok'] and np.linalg.norm(err[:2]) < 0.06
        assert abs((err[2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(1.5)
