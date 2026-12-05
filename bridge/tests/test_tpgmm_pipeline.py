"""Whole TP-GMM pipeline on synthetic recordings in the challenge's HDF5 layout:

scripted bimanual 'demonstrations' (pick shirt in the shirt frame, carry, release
in the manikin frame) -> policy.hdf5 -> phyrc_data -> train.build -> TPGMMPolicy
closed loop on the fake controller with *unseen* frame poses.
"""
import numpy as np
import pytest

from fake_phyrc import FakeStretch
from so101_bridge import stretch4 as s4
from so101_bridge.tracking import base_action, joint_action, world_to_base
from tpgmm.features import desired_configuration, frame_affine, robot_features
from tpgmm.phyrc_data import load_hdf5
from tpgmm.policy import TPGMMPolicy
from tpgmm.train import build

h5py = pytest.importorskip('h5py')
SPAWN = [(-1.067, -0.139, np.radians(270)), (1.067, -0.139, np.radians(270))]


def local_waypoints():
    """Per robot: (grasp xyz, base x y heading, wrist ypr) in task-frame coordinates."""
    above = [np.r_[0.25, 0, 0.75, 0.25, 0.75, -np.pi / 2, 0, -0.6, 0], np.r_[-0.25, 0, 0.75, -0.25, 0.75, -np.pi / 2, 0, -0.6, 0]]
    grasp = [np.r_[0.25, 0, 0.62, 0.25, 0.75, -np.pi / 2, 0, -0.9, 0], np.r_[-0.25, 0, 0.62, -0.25, 0.75, -np.pi / 2, 0, -0.9, 0]]
    dress = [np.r_[0.30, 0.35, 1.05, 0.30, 1.05, -np.pi / 2, 0.0, 0.0, 0], np.r_[-0.30, 0.35, 1.05, -0.30, 1.05, -np.pi / 2, 0.0, 0.0, 0]]
    return above, grasp, dress


def to_world(vec, frame):
    A, b = frame_affine(*frame)
    full = np.zeros(19)
    full[1:10] = vec
    return (A @ full + b)[1:10]


def run_expert(shirt, manikin, rng):
    robots = [FakeStretch(base=b) for b in SPAWN]
    above, grasp, dress = local_waypoints()
    plan = [('shirt', above, None), ('shirt', grasp, ('close', 0)), ('shirt', grasp, ('close', 1)),
            ('shirt', above, None), ('manikin', dress, ('open', 0)), ('manikin', dress, ('open', 1))]
    log = {k: [] for k in ('controller_target', 'base_pose_world', 'gripper_close_command', 'simulation_time_s')}
    t = 0.0
    frames = {'shirt': shirt, 'manikin': manikin}
    for frame_name, wps, event in plan:
        goal = [to_world(w, frames[frame_name]) for w in wps]
        speed = rng.uniform(0.8, 1.2)
        for step in range(400):
            act = np.zeros((2, 9), np.float32)
            done = True
            for r, rob in enumerate(robots):
                q_des, b_des = desired_configuration(goal[r], rob.targets)
                act[r, 3:8] = speed * joint_action(q_des, rob.targets)
                exy, eyaw = world_to_base(b_des[:2], rob.base), float(s4.wrap(b_des[2] - rob.base[2]))
                act[r, :3] = speed * base_action(exy, eyaw)
                done &= np.linalg.norm(exy) < 0.012 and abs(eyaw) < 0.02 and np.all(np.abs(q_des - rob.targets) < 0.012)
            if done and step > 5:
                break
            _record(log, robots, t)
            for rob, row in zip(robots, act):
                rob.apply(np.clip(row, -1, 1))
            t += 0.05
        if event:
            kind, r = event
            robots[r].closed = kind == 'close'
            for _ in range(6):
                _record(log, robots, t)
                t += 0.05
    return {k: np.array(v) for k, v in log.items()}, robots


def _record(log, robots, t):
    log['controller_target'].append(np.concatenate([np.r_[r.targets, 0, 0, 0, 0] for r in robots]))
    log['base_pose_world'].append(np.concatenate([np.r_[r.base[0], r.base[1], 0, np.cos(r.base[2] / 2), 0, 0,
                                                        np.sin(r.base[2] / 2)] for r in robots]))
    log['gripper_close_command'].append([r.closed for r in robots])
    log['simulation_time_s'].append([t])


def write_hdf5(path, episodes):
    with h5py.File(path, 'w') as f:
        for i, (log, _) in enumerate(episodes):
            g = f.create_group(f'data/demo_{i}')
            g.attrs.update(complete=True, num_samples=len(log['simulation_time_s']))
            g.create_dataset('actions', data=np.zeros((len(log['simulation_time_s']), 18), np.float32))
            for k, v in log.items():
                g.create_dataset(f'obs/{k}', data=v)


@pytest.mark.parametrize('base_mode', ['demo', 'optimized'])
def test_pipeline_generalizes(tmp_path, base_mode):
    rng = np.random.default_rng(7)
    episodes, frames = [], []
    for _ in range(8):
        shirt = (rng.choice([-1.4, 0.0, 1.4]) + rng.uniform(-0.05, 0.05), -1.35, 0.0)
        manikin = (rng.uniform(-0.1, 0.1), 0.45 + rng.uniform(-0.1, 0.1), np.pi / 2 + np.radians(rng.uniform(-30, 30)))
        episodes.append(run_expert(shirt, manikin, rng))
        frames.append({'world': np.zeros(3), 'shirt': np.array(shirt), 'manikin': np.array(manikin)})
    write_hdf5(tmp_path / 'policy.hdf5', episodes)
    it = iter(frames)
    demos = load_hdf5(tmp_path / 'policy.hdf5', frames_fn=lambda g: (next(it), {}))
    assert [len(d.events) for d in demos] == [4] * 8
    ck = build(demos, ('world', 'shirt', 'manikin'))
    assert len(ck['phases']) == 5

    shirt, manikin = (0.7, -1.35, 0.0), (0.05, 0.40, np.pi / 2 - np.radians(20))   # unseen
    pol = TPGMMPolicy(ck, speed=1.0, frames_override={'world': np.zeros(3), 'shirt': shirt, 'manikin': manikin},
                      base_mode=base_mode)
    robots = [FakeStretch(base=b) for b in SPAWN]
    closed_log = []
    for _ in range(2500):
        obs = {'controller_target': np.array([np.r_[r.targets, 0, 0, 0, 0] for r in robots]),
               'base_pose_world': np.array([[r.base[0], r.base[1], 0, np.cos(r.base[2] / 2), 0, 0, np.sin(r.base[2] / 2)]
                                            for r in robots])}
        a = pol(obs)
        assert a.shape == (2, 9) and a.dtype == np.float32 and np.abs(a).max() <= 1
        for r, (rob, row) in enumerate(zip(robots, a)):
            rob.apply(row)
        closed_log.append([r.closed for r in robots])
        if pol.phase >= len(ck['phases']):
            break
    closed_log = np.array(closed_log)
    assert closed_log[:, 0].any() and closed_log[:, 1].any()      # both grasped at some point
    assert not robots[0].closed and not robots[1].closed           # and released at the end
    _, _, dress = local_waypoints()
    for r, rob in enumerate(robots):
        goal = to_world(dress[r], manikin)
        err = np.linalg.norm(rob.grasp_world()[:3, 3] - goal[:3])
        print(f"[{base_mode}] robot_{r} final grasp error {err*100:.1f} cm, base {np.round(rob.base, 2)}")
        assert err < 0.05, r
