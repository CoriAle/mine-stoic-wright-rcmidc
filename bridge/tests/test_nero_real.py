"""SO-101 -> real NERO loop on a simulated arm: no jump at start, speed and limits respected, the clutch opens
when the arm stops following, and the log has what the identification needs."""
import time

import numpy as np

from so101_bridge.nero_mujoco import MujocoArmIK, NeroTeleop, kinematic_nero_model
from so101_bridge.nero_real import SDK_NERO_LIMITS_RAD, FakeNero, RealNeroTeleop, SafetyConfig, joint_limits
from so101_bridge.protocol import LeaderSample

MODEL = kinematic_nero_model()
L0 = [0.0, -0.4, 0.6, 0.3, 0.0]


def make(driver=None, rate=100.0, **safety):
    ik = MujocoArmIK(MODEL)
    tele = NeroTeleop(ik, scale=1.0)
    d = driver or FakeNero(tau_s=0.01, delay_s=0.0)
    loop = RealNeroTeleop(d, tele, joint_limits(ik), SafetyConfig(**safety), rate_hz=rate)
    return loop, d


def run(loop, samples, rate=100.0):
    for s in samples:
        loop.tick(s)
        time.sleep(1.0 / rate)


def test_limits_are_the_intersection_with_the_sdk():
    lim = joint_limits(MujocoArmIK(MODEL))
    assert np.all(lim[:, 0] >= SDK_NERO_LIMITS_RAD[:, 0] - 1e-9) and np.all(lim[:, 1] <= SDK_NERO_LIMITS_RAD[:, 1] + 1e-9)
    assert abs(lim[5, 1] - 0.872665) < 1e-6  # J6: SDK 50 deg is tighter than the URDF 0.95 rad


def test_no_jump_at_engagement_and_speed_limit():
    loop, d = make(max_joint_speed=np.radians(30))
    q0 = d.q.copy()
    run(loop, [LeaderSample(L0, 0.0, seq=i) for i in range(5)])
    assert np.abs(d.commands[0] - q0).max() < np.radians(30) / 100 + 1e-9  # within one speed-limited step
    run(loop, [LeaderSample(L0, 0.0, seq=5 + i) for i in range(100)])  # leader still for 1 s
    assert np.abs(d.commands[-1] - q0).max() < np.radians(1.0)  # no null-space reconfiguration
    far = list(np.array(L0) + [0.4, 0.2, -0.2, 0.2, 0.0])
    run(loop, [LeaderSample(far, 0.0, seq=10 + i) for i in range(60)])
    steps = np.abs(np.diff(np.array(d.commands), axis=0)).max(axis=0)
    assert np.all(steps <= np.radians(30) / 100 + 1e-9)
    assert np.abs(d.commands[-1] - q0).max() > 0.05  # it did follow


def test_stale_leader_holds():
    loop, d = make()
    run(loop, [LeaderSample(L0, 0.0, seq=i) for i in range(5)] + [None] * 20)
    held = np.array(d.commands[-20:])
    assert np.allclose(held, held[0])


def test_tracking_guard_opens_the_clutch():
    loop, d = make(max_track_err=np.radians(3), track_err_hold_s=0.1, max_joint_speed=np.radians(90))
    d.blocked = {0, 1, 2, 3}  # the arm is stuck
    far = list(np.array(L0) + [0.5, 0.3, -0.3, 0.2, 0.0])
    run(loop, [LeaderSample(L0, 0.0, seq=0)] + [LeaderSample(far, 0.0, seq=1 + i) for i in range(60)])
    assert loop.tele.paused
    err = np.abs(np.array(d.commands)[:, :4] - d.q[:4]).max()
    assert err <= np.radians(3) + np.radians(90) / 100 + 1e-6  # never ran away from the stuck arm


def test_log_has_identification_fields(tmp_path):
    loop, d = make()
    run(loop, [LeaderSample(L0, 0.0, seq=i) for i in range(20)])
    path = tmp_path / "log.npz"
    loop.log.save(path, {"rate_hz": 100})
    z = np.load(path)
    for k in ("t", "t_write0", "t_write1", "t_read0", "t_read1", "q_cmd", "q_meas", "t_sdk"):
        assert k in z.files
    assert z["q_cmd"].shape == (20, 7) and z["q_meas"].shape == (20, 7)
    assert np.all(z["t_write1"] >= z["t_write0"])


def test_multisine_identifies_the_simulated_arm():
    """With a designed multisine the summary recovers the fake arm (first-order lag 0.05 s + 0.02 s delay at
    50 Hz: pole 0.683, two periods from command to reading); slow teleoperation motion would not separate the
    delay from the pole."""
    import importlib.util
    from pathlib import Path

    from so101_bridge.nero_real import excite

    loop, d = make(driver=FakeNero(tau_s=0.05, delay_s=0.02), rate=50.0)
    excite(loop, 2, np.radians(3), 0.1, 4.0, 12.0)
    spec = importlib.util.spec_from_file_location("s", Path(__file__).parents[1] / "scripts/nero_log_summary.py")
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    q, r = np.array(loop.log.rows["q_meas"])[:, 2], np.array(loop.log.rows["q_cmd"])[:, 2]
    m = s.identify(q, r)
    assert m["fit"] > 95
    assert abs(max(m["poles"]) - 0.683) < 0.05
    assert m["d"] + (m["order"] - 1) * (min(m["poles"]) < 0.05) in (2, 3)  # two periods (+ one of read timing)
