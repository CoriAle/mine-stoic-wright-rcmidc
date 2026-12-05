"""Stretch 4 FK/IK against the challenge's own recorded example (ground truth from PhysX)."""
import csv
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from so101_bridge import stretch4 as s4

REPO = Path(os.environ.get('PHYRC_REPO', Path(__file__).resolve().parents[2] / 'PhyRC_2027_Challenge'))
CSV = REPO / 'docs/examples/teleop/demo_0_obs.csv'


@pytest.mark.skipif(not CSV.exists(), reason='challenge repo not next to this package')
def test_fk_matches_recorded_grasp_pose():
    rows = list(csv.DictReader(open(CSV, encoding='utf-8-sig')))
    worst_p = worst_r = 0.0
    for row in rows:
        for rb in (0, 1):
            q = [float(row[f'joint_position[{13 * rb + i}]']) for i in range(13)]
            lift, arm, yaw, pitch, roll = q[3], sum(q[4:8]), q[8], q[9], q[10]
            T = s4.fk(lift, arm, yaw, pitch, roll)
            g = np.array([float(row[f'grasp_pose_base[{7 * rb + i}]']) for i in range(7)])
            Rg = Rotation.from_quat([*g[4:], g[3]]).as_matrix()
            worst_p = max(worst_p, np.linalg.norm(T[:3, 3] - g[:3]))
            worst_r = max(worst_r, np.linalg.norm(Rotation.from_matrix(Rg.T @ T[:3, :3]).as_rotvec()))
    assert worst_p < 1e-5 and worst_r < 1e-5


def test_ik_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = np.array([rng.uniform(0.05, 1.1), rng.uniform(0.05, 0.47), rng.uniform(-1, 4),
                      rng.uniform(-4, 1), rng.uniform(-1, 4)])
        T = s4.fk(*q)
        sol = s4.whole_body_ik(T[:3, 3], T[:3, :3], q + rng.normal(0, 0.05, 5))
        T2 = s4.fk(*sol.joints())
        T2[:3, 3] += np.r_[sol.base_shift_base, 0]
        assert np.allclose(T2, T, atol=1e-8)
        assert np.allclose(sol.base_shift_base, 0, atol=1e-8)


def test_arm_overflow_goes_to_base():
    T = s4.fk(0.6, 0.30, 0, 0, 0)
    sol = s4.whole_body_ik(T[:3, 3] + [0.5, 0.1, 0], T[:3, :3], [0.6, 0.3, 0, 0, 0])
    assert sol.arm == pytest.approx(0.5)  # arm_total max 0.52 minus margin
    assert sol.base_shift_base == pytest.approx([0.30, 0.1])
