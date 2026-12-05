"""Inject the SO-101 leader into the PhyRC 2027 teleop *without editing the challenge code*.

Activated by `sitecustomize` (docker/sitecustomize.py) when STRETCH4_SO101=1.
It waits for `Policy.training_deferred` / `Policy.training_teleop` to be
imported and wraps, in those modules only:

  * keyboard_action(...)   -> keyboard action merged with the leader action;
  * TrainingTeleop.before_control / boundary / close -> access to the rigs,
    disengage on reset (P, F-slots), optional practice mode.

So the recorded `policy.hdf5` contains exactly the normalized (2, 9) action that
was applied, through the official decode/controller path. Nothing touches the
physics, the scene, or the evaluator.

Keys inside the Isaac window (configurable):
  STRETCH4_SO101_SWITCH_KEY  (default B)  switch the leader between robot_0 and robot_1
  STRETCH4_SO101_CLUTCH_KEY  (default N)  pause / resume following (re-centre the leader)
Keyboard keys for the active robot still work and override the leader on the
channels they touch; the leader re-latches when they are released.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
import time

import numpy as np

TARGET_MODULES = ('Policy.training_deferred', 'Policy.training_teleop')
_BRIDGE = None


def _env_float_tuple(name, default):
    raw = os.environ.get(name)
    return tuple(float(v) for v in raw.split(',')) if raw else default


def _to_np(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float).reshape(-1)


class Bridge:
    """Merges one or two SO-101 input arms with the keyboard.

    STRETCH4_SO101_MODE=single (default): one arm (id 0); SWITCH key moves it to the other robot.
    STRETCH4_SO101_MODE=dual: arm 0 -> robot_0, arm 1 -> robot_1 (STRETCH4_SO101_ARM_MAP="1,0"
        swaps); the SWITCH key exchanges the two arms between the robots.

    Motorised re-sync (STRETCH4_SO101_RESYNC=1, streamer started with --resync): the bridge
    remembers, per robot, the joint posture of the arm that last drove it. When an arm is
    given a robot it drove before, the bridge sends that posture to the arm's streamer
    (UDP 50102 + arm id); the streamer moves the arm there with torque on, releases it and
    acks. Until the ack (or a timeout) the arm is not followed, so the re-sync motion never
    reaches the robot.

    ALIGN key (default M): workspace-alignment assist. Estimates the person's body from the
    overview RGB-D of the episode start (allowed observations; needs --training-render live,
    the deferred recorder renders no images while you drive), picks the sub-task nearest to
    the active gripper (left/right sleeve, head, torso), optimises the base pose for it
    (so101_bridge.base_placement) and drives the base there while the gripper is held.
    """

    def __init__(self):
        from .protocol import DEFAULT_PORT, FEEDBACK_PORT, EventChannel, UdpReceiver
        from .stretch_teleop import StretchTeleop, TeleopConfig
        self.cfg = TeleopConfig(
            scale=_env_float_tuple('STRETCH4_SO101_SCALE', (1.5, 1.5, 2.0)),
            rotation_scale=float(os.environ.get('STRETCH4_SO101_ROT_SCALE', '1.0')),
            leader_yaw_deg=float(os.environ.get('STRETCH4_SO101_LEADER_YAW_DEG', '0')),
            kp_joint=float(os.environ.get('STRETCH4_SO101_KP', '0.6')),
            kp_base=float(os.environ.get('STRETCH4_SO101_KP_BASE', '2.5')),
            use_base=os.environ.get('STRETCH4_SO101_USE_BASE', '1') == '1')
        self.mode = os.environ.get('STRETCH4_SO101_MODE', 'single')
        if self.mode not in ('single', 'dual'):
            raise ValueError('STRETCH4_SO101_MODE must be single or dual')
        arm_map = [int(v) for v in os.environ.get('STRETCH4_SO101_ARM_MAP', '0,1').split(',')]
        self.arms = [0] if self.mode == 'single' else [arm_map[0], arm_map[1]]
        self.start_robot = [0] if self.mode == 'single' else [0, 1]
        self.receiver = UdpReceiver(int(os.environ.get('STRETCH4_SO101_PORT', DEFAULT_PORT)))
        fb = int(os.environ.get('STRETCH4_SO101_FEEDBACK_PORT', FEEDBACK_PORT))
        self.events = {arm: EventChannel(peer=('127.0.0.1', fb + arm)) for arm in self.arms}
        self.teleop_cls = StretchTeleop
        self.teleops = None
        self.switch_key = os.environ.get('STRETCH4_SO101_SWITCH_KEY', 'B')
        self.clutch_key = os.environ.get('STRETCH4_SO101_CLUTCH_KEY', 'N')
        self.align_key = os.environ.get('STRETCH4_SO101_ALIGN_KEY', 'M')
        self.prev_held = set()
        self.owner = None           # the TrainingTeleop instance (rigs, runtime rates)
        self.last_print = 0.0
        self.resync = os.environ.get('STRETCH4_SO101_RESYNC', '0') == '1'
        self.resync_timeout = float(os.environ.get('STRETCH4_SO101_RESYNC_TIMEOUT', '3.0'))
        self.posture = {}           # robot -> arm joints (rad) when its arm last left it
        self.awaiting = {}          # arm -> (event id, deadline)
        self.event_id = 0
        self.body = None
        print(f'[SO101] mode={self.mode} arms={self.arms} UDP {self.receiver.sock.getsockname()} | '
              f'switch={self.switch_key} clutch={self.clutch_key} align={self.align_key} resync={self.resync} '
              f'scale={self.cfg.scale} base={self.cfg.use_base}', flush=True)

    def attach(self, owner):
        if self.owner is not owner:
            self.owner = owner
            fixed = self.mode == 'dual'
            self.teleops = [self.teleop_cls(self.cfg, rates=owner.runtime, robot=r, fixed=fixed)
                            for r in self.start_robot]

    def _robot_states(self, gripper_closed):
        from .stretch_teleop import RobotState
        states = []
        for rig, closed in zip(self.owner.rigs, gripper_closed):
            st = rig['state']
            pos, quat = rig['robot'].get_world_pose()
            pos, quat = _to_np(pos), _to_np(quat)
            heading = np.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
            limits = {'lift': (rig['lift_lo'], rig['lift_hi']), 'arm_total': (rig['arm_lo'], rig['arm_hi']),
                      'yaw': (rig['yaw_lo'], rig['yaw_hi']), 'pitch': (rig['pitch_lo'], rig['pitch_hi']),
                      'roll': (rig['roll_lo'], rig['roll_hi'])}
            states.append(RobotState(np.array([st[k] for k in ('lift', 'arm', 'yaw', 'pitch', 'roll')], float),
                                     np.array([pos[0], pos[1], heading]), bool(closed),
                                     {k: tuple(float(x) for x in v) for k, v in limits.items()}))
        return states

    def on_reset(self):
        self.body = None
        for t in self.teleops or ():
            t.on_reset()

    # ---- arm <-> robot reassignment with motorised re-sync ----------------
    def _last_q(self, arm):
        entry = self.receiver.samples.get(arm)
        return None if entry is None else list(entry[0].q)

    def reassign(self, new_robots):
        """Give arm i the robot new_robots[i]; remember postures; request re-syncs."""
        for arm, tele in zip(self.arms, self.teleops):
            q = self._last_q(arm)
            if q is not None:
                self.posture[tele.active] = q
        for arm, tele, robot in zip(self.arms, self.teleops, new_robots):
            tele.active = robot
            tele.release()
            target = self.posture.get(robot)
            if self.resync and target is not None:
                self.event_id += 1
                self.events[arm].send(event='resync', arm=arm, robot=robot, q=target, id=self.event_id, t=time.time())
                self.awaiting[arm] = (self.event_id, time.monotonic() + self.resync_timeout)
            print(f'[SO101] arm {arm} now drives robot_{robot}'
                  f'{" (re-syncing the arm to its posture for that robot)" if arm in self.awaiting else ""}', flush=True)

    # ---- workspace alignment ---------------------------------------------
    def _estimate_body(self):
        current = getattr(self.owner, 'current', None)
        obs = current[0] if isinstance(current, tuple) and current else None
        if not obs or 'depth' not in obs:
            print('[SO101] alignment needs camera observations: record with --training-render live', flush=True)
            return None
        from tpgmm.perception import FrameCalibration, estimate_frames
        from .body import BodyModel, load_template
        cal_path = os.environ.get('STRETCH4_SO101_FRAMES_CAL')
        cal = FrameCalibration.load(cal_path) if cal_path and os.path.exists(cal_path) else FrameCalibration()
        frames, info = estimate_frames(obs['rgb'][0], obs['depth'][0], obs['depth_valid'][0], cal)
        if not info['spawn_ok']:
            print('[SO101] could not estimate the manikin pose from the overview depth', flush=True)
            return None
        tpl_path = os.environ.get('STRETCH4_SO101_BODY_TEMPLATE')
        template = load_template(tpl_path) if tpl_path and os.path.exists(tpl_path) else None
        return BodyModel.from_template(frames['manikin'], template)

    def align(self, tele, states, extra_others=()):
        from . import stretch4 as s4
        from .base_placement import optimize
        if self.body is None:
            self.body = self._estimate_body()
            if self.body is None:
                return
        st = states[tele.active]
        T = s4.fk(*st.targets)
        x, y, h = st.base
        grip = s4.rz(h) @ T[:3, 3] + [x, y, 0.0]
        task = self.body.nearest_task(grip)
        path = self.body.task_path(task)
        others = (states[1 - tele.active].base, *extra_others)
        res = optimize(path, body=self.body, others=others, prior=st.base)
        i = int(np.argmin(np.linalg.norm(path - grip, axis=1)))
        goal = res.base_for_sample(i)
        tele.set_base_goal(goal)
        print(f'[SO101] align robot_{tele.active} for {task}: base -> ({goal[0]:.2f}, {goal[1]:.2f}, '
              f'{np.degrees(goal[2]):.0f} deg), min clearance {res.terms["min_clearance"]:.2f} m', flush=True)

    # ---- per policy step ----------------------------------------------------
    def merge(self, keyboard, held, gripper_closed):
        if not self.teleops:
            return keyboard
        pressed = set(held) - self.prev_held
        self.prev_held = set(held)
        if self.switch_key in pressed:
            if self.mode == 'single':
                self.reassign([1 - self.teleops[0].active])
            else:
                self.reassign([t.active for t in reversed(self.teleops)])
        if self.clutch_key in pressed:
            for t in self.teleops:
                paused = t.toggle_clutch()
            print(f'[SO101] clutch {"OPEN (robots hold, move the leader freely)" if paused else "CLOSED (following)"}',
                  flush=True)
        states = None
        if self.align_key in pressed:
            states = self._robot_states(gripper_closed)
            # single: the active robot; dual: both, the second one avoiding the first one's goal
            goals = []
            for t in self.teleops:
                self.align(t, states, goals)
                if t.base_goal is not None:
                    goals.append(t.base_goal)
        merged = keyboard.copy()
        status = []
        for arm, tele in zip(self.arms, self.teleops):
            sample = self.receiver.latest(arm)
            if arm in self.awaiting:
                event_id, deadline = self.awaiting[arm]
                if (sample is not None and sample.buttons.get('synced') == event_id) or time.monotonic() > deadline:
                    del self.awaiting[arm]
                else:
                    tele.release()
                    status.append(f'arm{arm}: re-syncing')
                    continue
            if np.any(keyboard[tele.active, :8] != 0):   # keyboard wins on that robot; re-latch on release
                tele.release()
                status.append(f'robot_{tele.active}: keyboard')
                continue
            states = states or self._robot_states(gripper_closed)
            action, owned = tele.step(sample, states)
            merged = np.where(owned, action, merged)
            info = tele.last_info
            if sample is None:
                status.append(f'arm{arm}: no stream')
            elif info.get('hold'):
                status.append(f'arm{arm}: holding')
            elif info.get('aligning'):
                status.append(f'arm{arm}->robot_{tele.active} aligning base')
            elif info.get('engaged'):
                grip = 'grip armed' if info.get('grip_armed') else 'grip waits for trigger = gripper'
                status.append(f'arm{arm}->robot_{tele.active} {grip}{" LIMIT" if info.get("saturated") else ""}')
            else:
                status.append(f'arm{arm}: clutch open')
        now = time.monotonic()
        if now - self.last_print > 2.0:
            self.last_print = now
            print('[SO101] ' + ' | '.join(status), flush=True)
        return np.clip(merged, -1, 1).astype(np.float32)


def _wrap_module(module):
    global _BRIDGE
    if _BRIDGE is None:          # created lazily: only the teleop process opens the UDP port
        _BRIDGE = Bridge()
    original = module.keyboard_action

    def keyboard_action(held, keymaps, gripper_closed, toggles):
        action = original(held, keymaps, gripper_closed, toggles)
        return _BRIDGE.merge(action, held, gripper_closed) if _BRIDGE else action

    module.keyboard_action = keyboard_action
    cls = getattr(module, 'DeferredTrainingTeleop', None) or getattr(module, 'TrainingTeleop')
    before, boundary, close = cls.before_control, cls.boundary, cls.close

    def before_control(self, held):
        if _BRIDGE:
            _BRIDGE.attach(self)
        return before(self, held)

    def boundary_(self, reason, valid=True):
        if _BRIDGE:
            _BRIDGE.on_reset()
        return boundary(self, reason, valid)

    def close_(self, complete=True):
        if os.environ.get('STRETCH4_SO101_PRACTICE') == '1':
            os.environ.pop('STRETCH4_TRAINING_EXPORT_REQUEST', None)
            print('[SO101] practice mode: no dataset export requested', flush=True)
        return close(self, complete)

    cls.before_control, cls.boundary, cls.close = before_control, boundary_, close_
    print(f'[SO101] hooked {module.__name__}', flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _wrap_module(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGET_MODULES:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target) if hasattr(finder, 'find_spec') else None
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    if os.environ.get('STRETCH4_TRAINING_RECORD') != '1':
        print('[SO101] the leader is injected through the training recorder: run with --training-record 1 '
              '(add STRETCH4_SO101_PRACTICE=1 to skip the export when just practising)', flush=True)
    sys.meta_path.insert(0, _Finder())
