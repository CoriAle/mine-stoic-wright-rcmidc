import numpy as np

from so101_bridge.clutch import rotvec
from so101_bridge.nero_mujoco import NERO_URDF, MujocoArmIK, NeroTeleop, kinematic_nero_model
from so101_bridge.protocol import LeaderSample
from so101_bridge.so101 import LeaderKinematics
from so101_bridge.urdf_chain import UrdfChain

MODEL = kinematic_nero_model()


def test_mujoco_fk_equals_urdf_fk():
    ik = MujocoArmIK(MODEL)
    chain = UrdfChain.from_urdf(NERO_URDF, 'base_link', 'end_effector')
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(chain.lower, chain.upper)
        p, R = ik.ee_pose(q)
        T = chain.fk(q)
        assert np.allclose(p, T[:3, 3], atol=1e-10) and np.allclose(R, T[:3, :3], atol=1e-10)


def test_leader_motion_reproduced_on_nero():
    ik = MujocoArmIK(MODEL)
    tele = NeroTeleop(ik, scale=1.5)
    q = np.array([0.0, 0.6, 0.0, 1.3, 0.0, 0.3, 0.0])
    kin = LeaderKinematics('leader')
    l0 = np.array([0.0, -0.4, 0.6, 0.3, 0.0])
    p0, R0 = ik.ee_pose(q)
    q, _ = tele.step(LeaderSample(list(l0), 0.0), q)
    rng = np.random.default_rng(3)
    for trial in range(5):
        l1 = l0 + rng.uniform(-0.25, 0.25, 5)
        for _ in range(150):                     # 1.5 s at 100 Hz
            q, closed = tele.step(LeaderSample(list(l1), 0.0), q)
        d = kin.tool_pose(l1)[:3, 3] - kin.tool_pose(l0)[:3, 3]
        dR = kin.tool_pose(l1)[:3, :3] @ kin.tool_pose(l0)[:3, :3].T
        p, R = ik.ee_pose(q)
        assert np.linalg.norm(p - (p0 + 1.5 * d)) < 0.005, trial
        assert np.degrees(np.linalg.norm(rotvec((dR @ R0).T @ R))) < 2.0, trial
