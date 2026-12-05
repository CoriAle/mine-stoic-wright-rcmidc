#!/usr/bin/env python3
"""Drive the REAL AgileX NERO (CAN, pyAgxArm) with an SO-101, and log reference vs measured joints.

  # terminal 1: the SO-101 (leader, or follower used as leader), as for MuJoCo / PhyRC
  python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader
  # terminal 2, first time: check that the model and the arm agree on the joint conventions (no motion)
  python scripts/nero_real_teleop.py --check-fk --channel can0 --firmware V120
  # then teleoperate (50 Hz, move_j at 30 % speed), logging to nero_log.npz
  python scripts/nero_real_teleop.py --channel can0 --firmware V120 --model ~/nero/scene.xml --ee-site tcp \
         --log nero_log.npz
  # identification (experiment X2): multisine on one joint, no leader; then summarize the log
  python scripts/nero_real_teleop.py --channel can0 --firmware V120 --excite 2 --amp-deg 3 --band-hz 0.1 2 \
         --duration 30 --rate 50 --log nero_j2.npz
  python scripts/nero_log_summary.py nero_j2.npz
  # no robot: the same loop on a simulated arm (first-order lag + delay)
  python scripts/nero_real_teleop.py --dry-run --duration 10

Keys (type the letter and Enter in this terminal): n = clutch (hold the robot, re-centre the leader),
e = electronic emergency stop (slow damped descent), q = quit (the arm keeps holding its position: it is NOT
disabled, a disabled raised arm falls). Start with the clutch OPEN: press n to engage once the leader is in a
comfortable pose. If the measured joints lag the command by more than --max-track-err-deg for 0.5 s the clutch
opens by itself.

--firmware: DEFAULT (<= 1.10), V111, V112, V120, V121 (pyAgxArm NeroFW). --mode js (MIT passthrough, no
smoothing) needs --allow-js: AgileX classifies it as extremely high risk.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_bridge.nero_mujoco import NERO_JOINTS, MujocoArmIK, NeroTeleop, kinematic_nero_model  # noqa: E402
from so101_bridge.nero_real import (FakeNero, PyAgxArmDriver, RealNeroTeleop, SafetyConfig,  # noqa: E402
                                    joint_limits)
from so101_bridge.protocol import DEFAULT_PORT, UdpReceiver  # noqa: E402


def check_fk(driver, ik, model):
    """Model FK at the measured joints vs the arm's own flange pose: a joint offset, sign or order mismatch
    between the model and the SDK shows up here as centimetres."""
    for _ in range(100):
        r = driver.read()
        if r is not None:
            break
        time.sleep(0.02)
    if r is None:
        sys.exit("no joint feedback: check CAN, power and (firmware <= 1.11) CAN push in the web UI")
    pose = None
    for _ in range(100):
        pose = driver.flange_pose()
        if pose is not None:
            break
        time.sleep(0.02)
    print("measured joints [deg]:", np.round(np.degrees(r.q), 2).tolist(), f"(feedback {r.hz:.0f} Hz)")
    if pose is None:
        sys.exit("no flange pose from the arm")
    q = np.zeros(model.nq)
    q[ik.qadr] = r.q
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    base = model.body_parentid[model.jnt_bodyid[ik.jids[0]]]
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    print("arm flange position [m]:", np.round(pose[:3], 4).tolist())
    best = None
    for b in range(1, model.nbody):
        p = Rb.T @ (d.xpos[b] - pb)
        e = np.linalg.norm(p - pose[:3])
        if best is None or e < best[0]:
            best = (e, model.body(b).name, p)
    e, name, p = best
    print(f"closest model body: {name} at {np.round(p, 4).tolist()} -> {e * 1000:.1f} mm")
    print("OK: conventions agree" if e < 0.01 else "MISMATCH: do not teleoperate before fixing the model/joint mapping")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--interface", default="socketcan", help="socketcan (Linux), agx_cando (Windows), slcan (macOS)")
    ap.add_argument("--firmware", default="DEFAULT", choices=["DEFAULT", "V111", "V112", "V120", "V121"])
    ap.add_argument("--mode", default="j", choices=["j", "js"])
    ap.add_argument("--allow-js", action="store_true")
    ap.add_argument("--speed", type=int, default=30, help="move_j speed percent")
    ap.add_argument("--rate", type=float, default=50.0, help="control rate [Hz] (sweep it for the timing envelope)")
    ap.add_argument("--model", help="NERO MJCF/scene; default = kinematic model from the URDF")
    ap.add_argument("--joints", default=",".join(NERO_JOINTS))
    ap.add_argument("--ee-site")
    ap.add_argument("--ee-body", default="end_effector")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--leader-yaw-deg", type=float, default=0.0)
    ap.add_argument("--arm", type=int, default=0)
    ap.add_argument("--udp-port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gripper", action="store_true", help="AgileX gripper on the flange")
    ap.add_argument("--grip-open-mm", type=float, default=80.0)
    ap.add_argument("--grip-force", type=float, default=10.0)
    ap.add_argument("--max-speed-deg", type=float, default=60.0, help="joint command speed limit [deg/s]")
    ap.add_argument("--max-track-err-deg", type=float, default=20.0)
    ap.add_argument("--log", default="nero_log.npz")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--dry-run", action="store_true", help="simulated arm (no CAN)")
    ap.add_argument("--check-fk", action="store_true", help="only compare model FK with the arm's flange pose")
    ap.add_argument("--excite", type=int, default=None, metavar="JOINT",
                    help="identification: multisine on joint JOINT (1-7) around the current posture, no leader")
    ap.add_argument("--amp-deg", type=float, default=3.0, help="multisine peak amplitude [deg]")
    ap.add_argument("--band-hz", type=float, nargs=2, default=[0.1, 2.0], help="multisine band [Hz]")
    args = ap.parse_args()
    if args.mode == "js" and not args.allow_js:
        sys.exit("--mode js sends unsmoothed targets (MIT passthrough); add --allow-js if you really mean it")

    model = mujoco.MjModel.from_xml_path(args.model) if args.model else kinematic_nero_model()
    ik = MujocoArmIK(model, args.joints.split(","), ee_site=args.ee_site, ee_body=args.ee_body)
    tele = NeroTeleop(ik, scale=args.scale, leader_yaw_deg=args.leader_yaw_deg)
    tele.toggle_clutch()  # start with the clutch open: the operator engages with n

    driver = FakeNero() if args.dry_run else PyAgxArmDriver(args.channel, args.interface, args.firmware, args.mode,
                                                           args.speed, args.gripper)
    driver.connect()
    if args.check_fk:
        if args.dry_run:
            sys.exit("--check-fk needs the arm")
        check_fk(driver, ik, model)
        return
    if not driver.enable():
        sys.exit("enable failed (emergency stop pressed? joints in error?)")
    safety = SafetyConfig(max_joint_speed=np.radians(args.max_speed_deg), max_track_err=np.radians(args.max_track_err_deg))
    loop = RealNeroTeleop(driver, tele, joint_limits(ik), safety, args.rate, args.grip_open_mm / 1000, args.grip_force)
    if args.excite is not None:
        from so101_bridge.nero_real import excite

        dur = args.duration or 30.0
        print(f"[nero] multisine on joint{args.excite}: +-{args.amp_deg} deg, {args.band_hz[0]}-{args.band_hz[1]} Hz, "
              f"{dur:.0f} s at {args.rate:.0f} Hz")
        try:
            excite(loop, args.excite - 1, np.radians(args.amp_deg), *args.band_hz, dur)
        finally:
            r = driver.read()
            if r is not None and not args.dry_run:
                driver.command(r.q)
            meta = dict(rate_hz=args.rate, mode=args.mode, speed_percent=args.speed, firmware=args.firmware,
                        dry_run=args.dry_run, excite_joint=args.excite, amp_deg=args.amp_deg, band_hz=args.band_hz)
            loop.log.save(args.log, meta)
            print(f"[nero] {len(loop.log.rows['t'])} ticks saved to {args.log}")
            driver.close()
        return
    rx = UdpReceiver(args.udp_port)
    stop = threading.Event()

    if args.dry_run:  # no leader needed: a slow synthetic leader motion
        from so101_bridge.protocol import LeaderSample

        class Synthetic:
            t0 = time.monotonic()

            def latest(self, arm=0):
                t = time.monotonic() - self.t0
                return LeaderSample([0.3 * np.sin(0.5 * t), -0.4 + 0.2 * np.sin(0.3 * t), 0.6, 0.3, 0.0], 0.0,
                                    seq=int(t * 100))

        rx = Synthetic()
        tele.toggle_clutch()

    def keys():
        for line in sys.stdin:
            c = line.strip().lower()
            if c == "n":
                tele.toggle_clutch()
                print("[nero] clutch", "OPEN" if tele.paused else "ENGAGED")
            elif c == "e":
                driver.estop()
                print("[nero] ELECTRONIC EMERGENCY STOP")
                stop.set()
            elif c == "q":
                stop.set()
            if stop.is_set():
                return

    if not args.dry_run:
        threading.Thread(target=keys, daemon=True).start()
    print(f"[nero] {'DRY RUN' if args.dry_run else args.channel} | mode move_{args.mode} | {args.rate:.0f} Hz | "
          f"clutch {'OPEN (n to engage)' if tele.paused else 'ENGAGED'} | log {args.log}")
    try:
        loop.run(rx, args.arm, should_stop=stop.is_set, duration_s=args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        r = driver.read()
        if r is not None and not args.dry_run:
            driver.command(r.q)  # hold where it is
        meta = dict(rate_hz=args.rate, mode=args.mode, speed_percent=args.speed, firmware=args.firmware,
                    channel=args.channel, dry_run=args.dry_run, model=args.model, scale=args.scale,
                    joints=args.joints.split(","))
        loop.log.save(args.log, meta)
        n = len(loop.log.rows["t"])
        if n > 1:
            per = np.diff(loop.log.rows["t"])
            print(f"[nero] {n} ticks saved to {args.log}; period median {np.median(per) * 1e3:.1f} ms, "
                  f"p99 {np.percentile(per, 99) * 1e3:.1f} ms")
        driver.close()


if __name__ == "__main__":
    main()
