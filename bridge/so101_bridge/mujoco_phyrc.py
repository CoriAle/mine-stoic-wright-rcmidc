"""Kinematic twin of the PhyRC 2027 environment in MuJoCo.

Same interface as the challenge where it matters:
  * `step(action)` takes the normalized (2, 9) action and applies the challenge's
    controller semantics (Teleop_TShirt_Stretch4_Env.drive_robot): 20 Hz policy, 3 ticks
    at 60 Hz; lift/arm/wrist *targets* integrate a*RATE*dt and clip to the joint limits;
    base velocity ramps toward a*RATE with BASE_LINEAR_ACCEL / BASE_ANGULAR_ACCEL; the
    backend strafe is right-positive; gripper intent > 0.5 close, < -0.5 open, else hold;
    finger angle moves at GRIPPER_RATE between GRIPPER_OPEN and GRIPPER_CLOSED.
  * `observation()` returns the runtime observation keys and shapes of the challenge
    (joint_position (2,13) in its joint order, base_pose_world, controller_target, ...,
    rgb/depth/depth_valid (5,H,W,.) in the order overview, robot_0 wrist, robot_1 wrist,
    robot_0 head, robot_1 head).
  * `rigs` / `runtime` look like the challenge's rig dicts, so the SO-101 Bridge
    (phyrc_hook.Bridge) runs unchanged on this twin.
Joints follow their targets with a first-order lag `joint_tau` (the real joints lag too).
No cloth, no contacts: a twin for teleop, kinematics, policies and perception only.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

from . import stretch4 as s4
from .mujoco_scene import CAMERA_ORDER, MANIKIN_REF, ROBOT_SPAWNS, TABLE_SIZE, TABLE_XS, TABLE_Y, scene_xml

RATES = dict(BASE_LINEAR_RATE=0.616, BASE_ANGULAR_RATE=2.86, LIFT_RATE=1.54, ARM_RATE=1.21, WRIST_RATE=5.5)
BASE_LINEAR_ACCEL, BASE_ANGULAR_ACCEL = 1.32, 4.4
GRIPPER_OPEN, GRIPPER_CLOSED = 0.5, 0.103
GRIPPER_RATE = (GRIPPER_OPEN - GRIPPER_CLOSED) / 0.4
JOINT_ORDER = ('wheel_0_joint', 'wheel_1_joint', 'wheel_2_joint', 'lift_joint', 'arm_l1_joint', 'arm_l2_joint',
               'arm_l3_joint', 'arm_l4_joint', 'wrist_yaw_joint', 'wrist_pitch_joint', 'wrist_roll_joint',
               'gripper_finger_left_joint', 'gripper_finger_right_joint')
CONTROL_DT = 1 / 60


class _Robot:
    """Duck-types the challenge's articulation for get_world_pose()."""

    def __init__(self, twin, i):
        self.twin, self.i = twin, i

    def get_world_pose(self):
        x, y, h = self.twin.base[self.i]
        return np.array([x, y, 0.0]), np.array([np.cos(h / 2), 0, 0, np.sin(h / 2)])


class PhyRCMujoco:
    def __init__(self, xml=None, render=False, width=256, height=256, joint_tau=0.08, seed=None, rates=None):
        self.model = mujoco.MjModel.from_xml_string(xml or scene_xml())
        self.data = mujoco.MjData(self.model)
        self.runtime = dict(RATES, **(rates or {}))
        self.rng = np.random.default_rng(seed)
        self.joint_tau = joint_tau
        m = self.model
        self.qadr = [{n: m.jnt_qposadr[m.joint(f'r{i}_{n}').id] for n in JOINT_ORDER + ('base_x', 'base_y', 'base_yaw')}
                     for i in range(2)]
        lim = lambda i, n: tuple(m.jnt_range[m.joint(f'r{i}_{n}').id])
        self.rigs = []
        for i in range(2):
            rig = {'robot': _Robot(self, i), 'state': {}}
            rig['lift_lo'], rig['lift_hi'] = lim(i, 'lift_joint')
            lo, hi = lim(i, 'arm_l1_joint')
            rig['arm_lo'], rig['arm_hi'] = 4 * lo, 4 * hi
            for k, n in (('yaw', 'wrist_yaw_joint'), ('pitch', 'wrist_pitch_joint'), ('roll', 'wrist_roll_joint')):
                rig[k + '_lo'], rig[k + '_hi'] = lim(i, n)
            self.rigs.append(rig)
        self.renderer = None
        if render:
            self.renderer = mujoco.Renderer(self.model, height, width)
        self.width, self.height = width, height
        self.current = None          # (obs,) after reset when rendering, for the Bridge's align key
        self.reset(randomize=False)

    # ------------------------------------------------------------------ episode
    def reset(self, randomize=True, manikin=None, table=None):
        """Manikin/stool/overview camera: <= 10 cm disk and +-30 deg (as in the challenge);
        shirt: uniform table choice. Robots always start at the same spawn."""
        if manikin is None:
            if randomize:
                r, a = 0.10 * np.sqrt(self.rng.random()), self.rng.uniform(0, 2 * np.pi)
                yaw = np.radians(self.rng.uniform(-30, 30))
                # rotate about the manikin origin then offset (the challenge pivots about the figure)
                manikin = (MANIKIN_REF[0] + r * np.cos(a), MANIKIN_REF[1] + r * np.sin(a), MANIKIN_REF[2] + yaw)
            else:
                manikin = MANIKIN_REF
        self.manikin = np.array(manikin, float)
        self.table = int(self.rng.integers(4)) if (table is None and randomize) else (2 if table is None else table)
        d, m = self.data, self.model
        mid = m.body('manikin').mocapid[0]
        d.mocap_pos[mid] = [self.manikin[0], self.manikin[1], 0]
        d.mocap_quat[mid] = [np.cos(self.manikin[2] / 2), 0, 0, np.sin(self.manikin[2] / 2)]
        sid = m.body('shirt').mocapid[0]
        d.mocap_pos[sid] = [TABLE_XS[self.table], TABLE_Y, TABLE_SIZE[2] + 0.006]
        self.base = np.array(ROBOT_SPAWNS, float)
        self.base_vel = np.zeros((2, 3))          # fwd, strafe(right), turn  (the challenge's ramped state)
        self.joints = np.zeros((2, 5))            # measured lift, arm, yaw, pitch, roll
        self.grip = np.full((2, 2), GRIPPER_OPEN)       # left, right finger angle
        for rig in self.rigs:
            rig['state'].clear()
            rig['state'].update(lift=0.0, arm=0.0, yaw=0.0, pitch=0.0, roll=0.0, grip_pos=GRIPPER_OPEN,
                                base_fwd=0.0, base_strafe=0.0, base_turn=0.0, gripper_closed=False)
        self.previous = np.zeros((2, 9), np.float32)
        self.time = 0.0
        self._prev_q = None
        self._sync()
        if self.renderer is not None:
            self.current = (self.observation(images=True),)
        return self.observation(images=self.renderer is not None)

    # ------------------------------------------------------------------ dynamics
    def step(self, action):
        a = np.asarray(action, np.float32).reshape(2, 9)
        if not np.isfinite(a).all() or np.abs(a).max() > 1:
            raise ValueError('action must be finite and inside [-1, 1]')
        R = self.runtime
        self._prev_q = self._measured()
        for i, rig in enumerate(self.rigs):
            st = rig['state']
            if a[i, 8] > 0.5:
                st['gripper_closed'] = True
            elif a[i, 8] < -0.5:
                st['gripper_closed'] = False
            want = np.array([a[i, 0] * R['BASE_LINEAR_RATE'], -a[i, 1] * R['BASE_LINEAR_RATE'],
                             a[i, 2] * R['BASE_ANGULAR_RATE']])
            rates = [R['LIFT_RATE'], R['ARM_RATE'], R['WRIST_RATE'], R['WRIST_RATE'], R['WRIST_RATE']]
            for _ in range(3):
                for k, key in enumerate(('base_fwd', 'base_strafe', 'base_turn')):
                    acc = (BASE_LINEAR_ACCEL if k < 2 else BASE_ANGULAR_ACCEL) * CONTROL_DT
                    st[key] += float(np.clip(want[k] - st[key], -acc, acc))
                for axis, rate, act in zip(('lift', 'arm', 'yaw', 'pitch', 'roll'), rates, a[i, 3:8]):
                    st[axis] = float(np.clip(st[axis] + act * rate * CONTROL_DT, rig[axis + '_lo'], rig[axis + '_hi']))
                goal = GRIPPER_CLOSED if st['gripper_closed'] else GRIPPER_OPEN
                st['grip_pos'] += float(np.clip(goal - st['grip_pos'], -GRIPPER_RATE * CONTROL_DT, GRIPPER_RATE * CONTROL_DT))
                x, y, h = self.base[i]
                fwd, right = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
                self.base[i, :2] += CONTROL_DT * (fwd * st['base_fwd'] + right * st['base_strafe'])
                self.base[i, 2] += CONTROL_DT * st['base_turn']
                tgt = np.array([st[k] for k in ('lift', 'arm', 'yaw', 'pitch', 'roll')])
                alpha = 1.0 if self.joint_tau <= 0 else 1 - np.exp(-CONTROL_DT / self.joint_tau)
                self.joints[i] += alpha * (tgt - self.joints[i])
                self.grip[i] += alpha * (st['grip_pos'] - self.grip[i])
        self.previous = a.copy()
        self.time += 0.05
        self._sync()

    def _sync(self):
        q = self.data.qpos
        for i in range(2):
            ad = self.qadr[i]
            q[ad['base_x']], q[ad['base_y']], q[ad['base_yaw']] = self.base[i]
            lift, arm, yaw, pitch, roll = self.joints[i]
            q[ad['lift_joint']] = lift
            for n in ('arm_l1_joint', 'arm_l2_joint', 'arm_l3_joint', 'arm_l4_joint'):
                q[ad[n]] = arm / 4
            q[ad['wrist_yaw_joint']], q[ad['wrist_pitch_joint']], q[ad['wrist_roll_joint']] = yaw, pitch, roll
            q[ad['gripper_finger_left_joint']], q[ad['gripper_finger_right_joint']] = self.grip[i]
        mujoco.mj_forward(self.model, self.data)

    def _measured(self):
        return np.array([[self.data.qpos[self.qadr[i][n]] for n in JOINT_ORDER] for i in range(2)])

    # ------------------------------------------------------------------ observations
    def _pose_in_base(self, i, body):
        x, y, h = self.base[i]
        p = self.data.xpos[self.model.body(f'r{i}_{body}').id]
        R = self.data.xmat[self.model.body(f'r{i}_{body}').id].reshape(3, 3)
        Rb = s4.rz(-h)
        pb, Rl = Rb @ (p - [x, y, 0]), Rb @ R
        return pb, Rl

    def observation(self, images=False):
        q = self._measured()
        qd = np.zeros_like(q) if self._prev_q is None else (q - self._prev_q) / 0.05
        obs = {'joint_position': q.astype(np.float32), 'joint_velocity': qd.astype(np.float32)}
        bp, bt, gp, ft, fd, ct, gc = [], [], [], [], [], [], []
        for i, rig in enumerate(self.rigs):
            x, y, h = self.base[i]
            st = rig['state']
            bp.append([x, y, 0.029, np.cos(h / 2), 0, 0, np.sin(h / 2)])
            fwd, right = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
            v = fwd * st['base_fwd'] + right * st['base_strafe']
            bt.append([v[0], v[1], 0, 0, 0, st['base_turn']])
            p, R = self._pose_in_base(i, 'grasp_center_link')
            gp.append([*p, *s4_quat(R)])
            fl, _ = self._pose_in_base(i, 'gripper_fingertip_left_link')
            fr, _ = self._pose_in_base(i, 'gripper_fingertip_right_link')
            ft.append([fl, fr])
            fd.append([np.linalg.norm(fl - fr)])
            ct.append([st[k] for k in ('lift', 'arm', 'yaw', 'pitch', 'roll', 'grip_pos', 'base_fwd', 'base_strafe',
                                       'base_turn')])
            gc.append([st['gripper_closed']])
        obs.update(base_pose_world=np.array(bp, np.float32), base_twist_world=np.array(bt, np.float32),
                   grasp_pose_base=np.array(gp, np.float32), fingertip_position_base=np.array(ft, np.float32),
                   fingertip_origin_distance=np.array(fd, np.float32), controller_target=np.array(ct, np.float32),
                   gripper_close_command=np.array(gc, bool), previous_action=self.previous.copy(),
                   simulation_time_s=np.float64(self.time))
        if images:
            obs.update(self.render_policy_cameras())
        return obs

    def render_policy_cameras(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        r = self.renderer
        rgb = np.zeros((5, self.height, self.width, 3), np.uint8)
        depth = np.zeros((5, self.height, self.width, 1), np.float32)
        clip = {'overview': 10.0, 'r0_wrist': 3.0, 'r1_wrist': 3.0, 'r0_head': 5.0, 'r1_head': 5.0}
        for k, cam in enumerate(CAMERA_ORDER):
            r.disable_depth_rendering()
            r.update_scene(self.data, camera=cam)
            rgb[k] = r.render()
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=cam)
            dep = r.render()
            r.disable_depth_rendering()
            valid = (dep > 0.03) & (dep < clip[cam])
            depth[k, ..., 0] = np.where(valid, dep, 0.0)
        return {'rgb': rgb, 'depth': depth, 'depth_valid': depth > 0}

    def render(self, camera='free_overview', width=960, height=720):
        r = mujoco.Renderer(self.model, height, width)
        r.update_scene(self.data, camera=camera)
        img = r.render()
        r.close()
        return img

    # ------------------------------------------------------------------ replay
    def set_state(self, base_pose_world, controller_target=None, joint_position=None):
        """Show a recorded state (challenge arrays, either (2,7)/(2,9)/(2,13) or flattened)."""
        bp = np.asarray(base_pose_world, float).reshape(2, 7)
        for i in range(2):
            self.base[i] = s4.planar_pose(bp[i])
            if joint_position is not None:
                jp = np.asarray(joint_position, float).reshape(2, 13)[i]
                self.joints[i] = [jp[3], jp[4:8].sum(), jp[8], jp[9], jp[10]]
                self.grip[i] = jp[11:13]
            elif controller_target is not None:
                ct = np.asarray(controller_target, float).reshape(2, 9)[i]
                self.joints[i] = ct[:5]
                self.grip[i] = ct[5]
        self._sync()


def s4_quat(R):
    from .mujoco_scene import _quat
    return _quat(R)


def default_gl():
    """Offscreen backend hint: EGL on NVIDIA machines, OSMesa elsewhere."""
    os.environ.setdefault('MUJOCO_GL', 'egl')
