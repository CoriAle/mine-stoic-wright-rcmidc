#!/usr/bin/env python3
"""Drive the AgileX NERO in MuJoCo with an SO-101 (leader or follower-as-leader).

  # terminal 1: the arm
  python scripts/so101_stream.py --kind leader --port /dev/ttyACM0 --id my_leader
  # terminal 2: your NERO scene (the MJCF you already use)
  python scripts/nero_mujoco_teleop.py --model ~/nero_ws/nero_scene.xml --ee-site ee_site
  # or, without a model, a mesh-free NERO built from AgileX's URDF:
  python scripts/nero_mujoco_teleop.py

In the viewer: N = clutch (hold the robot, re-centre the leader).
If the model has position actuators on joint1..7 they receive the IK targets
(physics runs); otherwise qpos is set kinematically. `--gripper-actuator NAME`
maps the trigger to that actuator's ctrlrange.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_bridge.nero_mujoco import NERO_JOINTS, MujocoArmIK, NeroTeleop, kinematic_nero_model  # noqa: E402
from so101_bridge.protocol import DEFAULT_PORT, UdpReceiver  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', help='your NERO MJCF/scene; default = kinematic model from the URDF')
    ap.add_argument('--joints', default=','.join(NERO_JOINTS))
    ap.add_argument('--ee-site', help='end-effector site name (preferred)')
    ap.add_argument('--ee-body', default='end_effector', help='used when --ee-site is not given (e.g. link7)')
    ap.add_argument('--gripper-actuator')
    ap.add_argument('--scale', type=float, default=1.5)
    ap.add_argument('--leader-yaw-deg', type=float, default=0.0, help='leader base yaw w.r.t. NERO base')
    ap.add_argument('--arm', type=int, default=0, help='which streamed arm id to follow')
    ap.add_argument('--udp-port', type=int, default=DEFAULT_PORT)
    ap.add_argument('--rate', type=float, default=100.0)
    ap.add_argument('--home', default='0,0.6,0,1.3,0,0.3,0', help='start posture (rad), away from singularities')
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.model) if args.model else kinematic_nero_model()
    data = mujoco.MjData(model)
    joints = args.joints.split(',')
    ik = MujocoArmIK(model, joints, ee_site=args.ee_site, ee_body=args.ee_body)
    tele = NeroTeleop(ik, scale=args.scale, leader_yaw_deg=args.leader_yaw_deg)
    data.qpos[ik.qadr] = [float(v) for v in args.home.split(',')]
    mujoco.mj_forward(model, data)

    # position actuators acting on the arm joints, if any
    act_for = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[a, 0] in ik.jids:
            act_for[int(model.actuator_trnid[a, 0])] = a
    physics = len(act_for) == len(ik.jids)
    for j, a in act_for.items():
        data.ctrl[a] = data.qpos[model.jnt_qposadr[j]]
    grip_act = model.actuator(args.gripper_actuator).id if args.gripper_actuator else None
    rx = UdpReceiver(args.udp_port)
    print(f'[nero] {"actuated (physics)" if physics else "kinematic"} mode | EE '
          f'{args.ee_site or args.ee_body} | listening udp:{args.udp_port} arm {args.arm} | N = clutch')

    q_cmd = data.qpos.copy()

    def on_key(key):
        if key == ord('N'):
            tele.toggle_clutch()
            print('[nero] clutch', 'OPEN' if tele.paused else 'CLOSED')

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        period = 1.0 / args.rate
        while viewer.is_running():
            t0 = time.monotonic()
            sample = rx.latest(args.arm)
            q_new, closed = tele.step(sample, q_cmd)
            if q_new is not None:
                q_cmd = q_new
            if physics:
                for j, a in act_for.items():
                    data.ctrl[a] = q_cmd[model.jnt_qposadr[j]]
                if grip_act is not None and closed is not None:
                    lo, hi = model.actuator_ctrlrange[grip_act]
                    data.ctrl[grip_act] = lo if closed else hi
                steps = max(1, int(round(period / model.opt.timestep)))
                for _ in range(steps):
                    mujoco.mj_step(model, data)
            else:
                data.qpos[ik.qadr] = q_cmd[ik.qadr]
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


if __name__ == '__main__':
    main()
