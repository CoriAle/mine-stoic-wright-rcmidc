"""PhyRC policy that executes a phase-wise TP-GMM with whole-body tracking.

Per 20 Hz step: GMR(phase) in the episode's task frames -> per robot desired
grasp point, base pose and wrist angles -> closed-form Stretch 4 whole-body IK ->
the same tracking law as the SO-101 teleop -> normalized (2, 9) action.
At the end of a phase it waits until both robots have converged, fires the
recorded gripper event, lets the grasp settle, and starts the next phase.

`speed` > 1 replays faster than the demonstrations (the ranking is points per
second); the tracking still respects the actuator rates.

This is the *base* behaviour; `residual` lets a learned model (ACT, SAC, ...)
add a correction on top of the action: a = clip(a_tpgmm + residual(obs, info)).

base_mode:
  'demo'       the base follows the demonstrated base trajectory (GMR);
  'optimized'  at the start of every phase the GMR grasp paths of both robots are
               handed to so101_bridge.base_placement.optimize_pair together with the
               person's body model (manikin frame + template): each base is placed so
               its arm stroke is aligned with the path, clear of the person and of the
               other robot, close to the demonstrated pose (prior). The arm/lift/wrist
               then follow the GMR grasp path from that base.
"""
from __future__ import annotations

import numpy as np

from so101_bridge import stretch4 as s4
from so101_bridge.tracking import POLICY_DT, base_action, joint_action, world_to_base

from so101_bridge.base_placement import PlacementParams, optimize_pair
from so101_bridge.body import BodyModel

from .features import PER_ROBOT, desired_configuration, frame_affine
from .model import TPGMM
from .perception import FrameCalibration, estimate_frames


class TPGMMPolicy:
    def __init__(self, checkpoint: dict, speed=1.2, lookahead_steps=2, settle_steps=12, converge_timeout_s=2.5,
                 rates=None, residual=None, frames_override=None, base_mode='demo', body_template=None,
                 placement_params=None, placement_samples=8):
        self.ck = checkpoint
        self.models = [TPGMM.from_dict(p['model']) for p in checkpoint['phases']]
        self.cal = FrameCalibration(**{k: tuple(v) if isinstance(v, list) else v
                                       for k, v in (checkpoint.get('calibration') or {}).items()})
        self.speed, self.lookahead, self.settle = speed, lookahead_steps, settle_steps
        self.timeout = converge_timeout_s
        self.rates = rates or dict(BASE_LINEAR_RATE=0.616, BASE_ANGULAR_RATE=2.86, LIFT_RATE=1.54, ARM_RATE=1.21,
                                   WRIST_RATE=5.5)
        self.residual = residual
        self.frames_override = frames_override
        self.base_mode = base_mode
        self.body_template = body_template or checkpoint.get('body_template')
        self.placement_params = placement_params or PlacementParams()
        self.placement_samples = placement_samples
        self.reset()

    def reset(self):
        self.phase, self.s, self.wait, self.hold_time = 0, 0.0, 0, 0.0
        self.frames, self.gmm, self.fired = None, {}, False
        self.body, self.placements = None, {}
        if self.residual is not None and hasattr(self.residual, 'reset'):
            self.residual.reset()

    # ------------------------------------------------------------------
    def _frames(self, obs):
        if self.frames_override is not None:
            frames = self.frames_override
        else:
            frames, _ = estimate_frames(obs['rgb'][0], obs['depth'][0], obs['depth_valid'][0], self.cal)
        if frames.get('manikin') is not None:
            tpl = None if self.body_template is None else {k: np.asarray(v, float) for k, v in self.body_template.items()}
            self.body = BodyModel.from_template(frames['manikin'], tpl)
        fallback = {'shirt': frames.get('world')}
        return [frame_affine(*(frames.get(n) if frames.get(n) is not None else fallback.get(n, np.zeros(3))))
                for n in self.ck['frames']]

    def _placements(self, k):
        """Optimised base poses for phase k (both robots), cached."""
        if k not in self.placements:
            if k not in self.gmm:
                self.gmm[k] = self.models[k].product(self.frames)
            s = np.linspace(0, 1, self.placement_samples)
            out, _ = self.models[k].reproduce(s, None, self.gmm[k])
            paths, Rs, priors = [], [], []
            for r in range(2):
                v = out[:, r * PER_ROBOT:(r + 1) * PER_ROBOT]
                paths.append(v[:, :3])
                Rs.append(np.array([s4.rz(b[5]) @ s4.wrist_rotation(*b[6:9]) for b in v]))
                priors.append(np.array([v[:, 3].mean(), v[:, 4].mean(), v[0, 5]]))
            self.placements[k] = optimize_pair(paths, Rs, self.body, priors, self.placement_params)
        return self.placements[k]

    def _reference(self, s):
        k = min(self.phase, len(self.models) - 1)
        if k not in self.gmm:
            self.gmm[k] = self.models[k].product(self.frames)
        out, _ = self.models[k].reproduce([min(s, 1.0)], None, self.gmm[k])
        return out[0]

    def __call__(self, obs):
        if self.frames is None:
            self.frames = self._frames(obs)
        targets = np.asarray(obs['controller_target'], float).reshape(2, 9)
        bases = [s4.planar_pose(b) for b in np.asarray(obs['base_pose_world'], float).reshape(2, 7)]
        last = self.phase >= len(self.models)
        ref = self._reference(1.0 if last else self.s + self.lookahead * self.speed * POLICY_DT /
                              max(self.ck['phases'][self.phase]['duration_s'], 1e-3))
        action = np.zeros((2, 9), np.float32)
        converged = True
        placements = None
        if self.base_mode == 'optimized' and not last and self.body is not None:
            placements = self._placements(self.phase)
            idx = int(round(min(self.s, 1.0) * (self.placement_samples - 1)))
        for r in range(2):
            vec = ref[r * PER_ROBOT:(r + 1) * PER_ROBOT]
            override = None if placements is None else placements[r].base_for_sample(idx)
            q_des, base_des = desired_configuration(vec, targets[r, :5], base_override=override)
            action[r, 3:8] = joint_action(q_des, targets[r, :5], self.rates)
            err_xy = world_to_base(base_des[:2], bases[r])
            err_yaw = float(s4.wrap(base_des[2] - bases[r][2]))
            action[r, 0:3] = base_action(err_xy, err_yaw, self.rates)
            converged &= bool(np.all(np.abs(q_des - targets[r, :5]) < [0.01, 0.01, 0.05, 0.05, 0.05])
                              and np.linalg.norm(err_xy) < 0.02 and abs(err_yaw) < 0.05)
        self._advance(action, converged)
        if self.residual is not None:
            action = action + np.asarray(self.residual(obs, {'phase': self.phase, 's': self.s}), np.float32)
        return np.clip(np.nan_to_num(action), -1, 1).astype(np.float32)

    def _advance(self, action, converged):
        if self.phase >= len(self.models):
            return
        if self.wait > 0:                      # settling after a gripper event
            self.wait -= 1
            if self.wait == 0:
                self.phase, self.s, self.fired, self.hold_time = self.phase + 1, 0.0, False, 0.0
            return
        if self.s < 1.0:
            self.s += self.speed * POLICY_DT / max(self.ck['phases'][self.phase]['duration_s'], 1e-3)
            return
        self.hold_time += POLICY_DT
        event = self.ck['phases'][self.phase]['event_after']
        if event is None:
            self.phase += 1
            return
        if converged or self.hold_time > self.timeout:
            robot, close = event
            action[robot, 8] = 1.0 if close else -1.0
            self.wait = self.settle


def load_policy(checkpoint, observation_space=None, action_space=None):
    """Challenge entry point (participant/policy.py re-exports this)."""
    import pickle
    from pathlib import Path
    ck = pickle.loads(Path(checkpoint).read_bytes())
    return TPGMMPolicy(ck)
