#!/usr/bin/env python3
"""Stream an SO-101 arm (leader, or follower with torque off) to the simulator.

Runs on the HOST (where the USB arm is plugged in), in the Python env that has
LeRobot. Sends ~100 Hz UDP datagrams to 127.0.0.1:50101.

  # one leader, B switches robots, motorised posture re-sync:
  python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader --resync

  # two arms at once (bimanual): leader -> robot_0, follower-as-leader -> robot_1;
  # B exchanges them and both re-sync to the posture each robot had:
  python scripts/so101_stream.py --kind leader   --port /dev/ttyACM0 --id my_leader   --arm 0 --resync
  python scripts/so101_stream.py --kind follower --port /dev/ttyACM1 --id my_follower --arm 1 --resync

  # check the kinematics / joint signs without a simulator:
  python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader --check

  # no hardware at all (pipeline test):
  python scripts/so101_stream.py --mock
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_bridge.protocol import DEFAULT_PORT, FEEDBACK_PORT, EventChannel, LeaderSample, UdpSender  # noqa: E402
from so101_bridge.so101 import ARM_JOINTS, JointCalibration, LeaderKinematics  # noqa: E402


class LeRobotArm:
    """Thin wrapper over LeRobot's SO-101 leader/follower bus (degrees mode)."""

    def __init__(self, kind, port, arm_id, calibration_dir=None):
        kwargs = dict(port=port, id=arm_id, use_degrees=True)
        if calibration_dir:
            kwargs['calibration_dir'] = Path(calibration_dir)
        if kind == 'leader':
            try:
                from lerobot.teleoperators.so_leader import SO101Leader as Dev, SO101LeaderConfig as Cfg
            except ImportError:
                from lerobot.teleoperators.so101_leader import SO101Leader as Dev, SO101LeaderConfig as Cfg
        else:
            try:
                from lerobot.robots.so_follower import SO101Follower as Dev, SO101FollowerConfig as Cfg
            except ImportError:
                from lerobot.robots.so101_follower import SO101Follower as Dev, SO101FollowerConfig as Cfg
        self.dev = Dev(Cfg(**kwargs))
        self.dev.connect(calibrate=True)
        self.bus = self.dev.bus
        self.bus.disable_torque()          # a follower used as input must be back-drivable
        self.kind = kind

    def read(self):
        try:
            return self.bus.sync_read('Present_Position', num_retry=2)
        except TypeError:
            return self.bus.sync_read('Present_Position')

    def move_to(self, start, goal, seconds, on_tick):
        """Minimum-jerk move of the 5 arm joints (degrees), torque on, then torque off again."""
        joints = list(ARM_JOINTS)
        self.bus.sync_write('Goal_Position', {j: start[j] for j in joints})  # no jump when torque comes on
        self.bus.enable_torque(joints)
        steps = max(2, int(seconds * 50))
        for k in range(steps + 1):
            s = k / steps
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.bus.sync_write('Goal_Position', {j: start[j] + s * (goal[j] - start[j]) for j in joints})
            on_tick()
            time.sleep(1 / 50)
        time.sleep(0.15)
        self.bus.disable_torque(joints)

    def close(self):
        try:
            self.bus.disable_torque()
            self.dev.disconnect()
        except Exception:  # noqa: BLE001
            pass


class MockArm:
    """Slow Lissajous motion so the whole pipeline can be tested without hardware."""
    kind = 'leader'

    def __init__(self):
        self.t0 = time.monotonic()
        self.override = None

    def read(self):
        if self.override is not None:
            return dict(self.override)
        t = time.monotonic() - self.t0
        return {'shoulder_pan': 15 * np.sin(0.3 * t), 'shoulder_lift': -20 + 10 * np.sin(0.4 * t),
                'elbow_flex': 30 + 10 * np.sin(0.5 * t), 'wrist_flex': 20, 'wrist_roll': 10 * np.sin(0.2 * t),
                'gripper': 50 + 50 * np.sign(np.sin(0.1 * t))}

    def move_to(self, start, goal, seconds, on_tick):
        for k in range(int(seconds * 50) + 1):
            s = k / max(1, int(seconds * 50))
            self.override = {j: start[j] + s * (goal[j] - start[j]) for j in ARM_JOINTS} | {'gripper': 0.0}
            on_tick()
            time.sleep(1 / 50)

    def close(self):
        pass


def rpy(R):
    return np.degrees([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kind', choices=('leader', 'follower'), default='leader')
    ap.add_argument('--port', help='serial port, e.g. /dev/ttyACM0')
    ap.add_argument('--id', default='my_leader', help='LeRobot calibration id')
    ap.add_argument('--calibration-dir')
    ap.add_argument('--arm', type=int, default=0, help='arm id in the datagrams (dual mode: 0 and 1)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--udp-port', type=int, default=DEFAULT_PORT)
    ap.add_argument('--rate', type=float, default=100.0)
    ap.add_argument('--resync', action='store_true',
                    help='move the arm (torque on) to the posture the simulator asks for when it changes robot')
    ap.add_argument('--resync-seconds', type=float, default=0.8)
    ap.add_argument('--feedback-port', type=int, default=None, help=f'default {FEEDBACK_PORT} + arm id')
    ap.add_argument('--sign', default='1,1,1,1,1', help='per-joint sign fix (pan,lift,elbow,wrist_flex,roll)')
    ap.add_argument('--grip-released', type=float, default=None, help='raw 0..100 value with the trigger released')
    ap.add_argument('--grip-squeezed', type=float, default=None, help='raw 0..100 value with the trigger squeezed')
    ap.add_argument('--check', action='store_true', help='print joints and tool pose, do not send')
    ap.add_argument('--mock', action='store_true')
    args = ap.parse_args()

    calib = JointCalibration()
    for j, sgn in zip(ARM_JOINTS, args.sign.split(',')):
        calib.sign[j] = float(sgn)
    # defaults: leader trigger 0 = released; follower jaw 0 = closed, so squeezing it shut means "close"
    calib.grip_released = args.grip_released if args.grip_released is not None else (0.0 if args.kind == 'leader' else 100.0)
    calib.grip_squeezed = args.grip_squeezed if args.grip_squeezed is not None else (100.0 if args.kind == 'leader' else 0.0)

    arm = MockArm() if args.mock else LeRobotArm(args.kind, args.port, args.id, args.calibration_dir)
    kin = LeaderKinematics(arm.kind)
    sender = UdpSender(args.host, args.udp_port)
    events = EventChannel(bind_port=args.feedback_port or FEEDBACK_PORT + args.arm) if args.resync else None
    synced = 0
    seq = 0
    last_print = 0.0
    period = 1.0 / args.rate

    def send(deg, buttons):
        nonlocal seq
        seq += 1
        q = calib.arm_radians(deg)
        sender.send(LeaderSample(q.tolist(), calib.grip_fraction(deg['gripper']), seq, args.arm, arm.kind,
                                 buttons=buttons))
        return q

    print(f'[so101_stream] {arm.kind} arm id={args.arm} -> udp://{args.host}:{args.udp_port} at {args.rate:.0f} Hz'
          f'{" | resync on" if args.resync else ""}. Ctrl+C to stop.')
    try:
        while True:
            t = time.monotonic()
            deg = arm.read()
            for ev in (events.poll() if events else []):
                if ev.get('event') != 'resync' or int(ev.get('arm', -1)) != args.arm:
                    continue
                goal = calib.arm_degrees(np.asarray(ev['q'], float))
                print(f'[so101_stream] re-sync to the posture used with robot_{ev.get("robot")}')
                arm.move_to(deg, goal, args.resync_seconds, on_tick=lambda: send(arm.read(), {'hold': True}))
                deg = arm.read()
                synced = int(ev.get('id', 0))
            if args.check:
                q = calib.arm_radians(deg)
                T = kin.tool_pose(q)
                if t - last_print > 0.2:
                    last_print = t
                    print('deg ' + ' '.join(f'{j[:6]}={deg[j]:+7.1f}' for j in ARM_JOINTS) +
                          f' grip={calib.grip_fraction(deg["gripper"]):.2f} | tool xyz[m]={np.round(T[:3, 3], 3)}'
                          f' rpy[deg]={np.round(rpy(T[:3, :3]), 1)}', flush=True)
            else:
                send(deg, {'synced': synced} if synced else {})
            time.sleep(max(0.0, period - (time.monotonic() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        arm.close()


if __name__ == '__main__':
    main()
