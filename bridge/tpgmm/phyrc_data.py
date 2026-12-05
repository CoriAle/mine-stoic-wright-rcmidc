"""Turn PhyRC `policy.hdf5` recordings into TP-GMM training data.

Only allowed observations are read: controller_target, base_pose_world,
gripper_close_command, simulation_time_s and the overview RGB-D of the first
step (for the task frames). `audit.hdf5` is read *only* for the success flag,
which RULES.md allows for selecting demonstrations.

Segmentation: every change of a gripper command (either robot) is an event;
phases are the intervals between events. Demos are kept when they share the
most common event sequence, so phase k means the same thing in all of them.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import D, robot_features, unwrap_headings
from .perception import FrameCalibration, estimate_frames


@dataclass
class Demo:
    name: str
    time: np.ndarray                 # (N,) simulation seconds
    features: np.ndarray             # (N, D), column 0 unused here (phase filled per segment)
    events: list                     # [(index, robot, closed_after)]
    frames: dict                     # name -> (x, y, psi) or None
    success: bool | None = None
    info: dict = field(default_factory=dict)

    @property
    def signature(self):
        return tuple((r, c) for _, r, c in self.events)


def features_from_arrays(controller_target, base_pose_world):
    """controller_target (N, 18), base_pose_world (N, 14) -> (N, D)."""
    ct = np.asarray(controller_target, float).reshape(-1, 2, 9)
    bp = np.asarray(base_pose_world, float).reshape(-1, 2, 7)
    F = np.zeros((len(ct), D))
    for i in range(len(ct)):
        F[i, 1:10] = robot_features(ct[i, 0], bp[i, 0])
        F[i, 10:19] = robot_features(ct[i, 1], bp[i, 1])
    return unwrap_headings(F)


def gripper_events(grip):
    g = np.asarray(grip, bool).reshape(-1, 2)
    events = []
    for i in range(1, len(g)):
        for r in range(2):
            if g[i, r] != g[i - 1, r]:
                events.append((i, r, bool(g[i, r])))
    return events


def load_hdf5(path, calibration: FrameCalibration | None = None, frames_fn=None):
    import h5py
    path = Path(path)
    audit_path = path.with_name('audit.hdf5')
    demos = []
    with h5py.File(path, 'r') as f, (h5py.File(audit_path, 'r') if audit_path.exists() else _Null()) as audit:
        for name in sorted(f['data'], key=lambda n: int(n.split('_')[1])):
            g = f['data'][name]
            if not g.attrs.get('complete', True) or int(g.attrs.get('num_samples', len(g['actions']))) < 10:
                continue
            obs = g['obs']
            F = features_from_arrays(obs['controller_target'][:], obs['base_pose_world'][:])
            t = np.asarray(obs['simulation_time_s'][:], float).reshape(-1)
            if frames_fn is not None:
                frames, info = frames_fn(g)
            else:
                frames, info = estimate_frames(obs['overview_rgb'][0], obs['overview_depth'][0],
                                               obs['overview_depth_valid'][0], calibration)
            success = None
            if audit is not None and name in audit and audit[name].attrs.get('success_known', False):
                success = bool(audit[name].attrs['success'])
            demos.append(Demo(f'{path.parent.name}/{name}', t, F, gripper_events(obs['gripper_close_command'][:]),
                              frames, success, info))
    return demos


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def motion_end(F, eps=2e-3):
    """Last index where anything still moves (trims idle tails)."""
    d = np.abs(np.diff(F[:, 1:], axis=0)).max(1)
    moving = np.nonzero(d > eps)[0]
    return int(moving[-1] + 1) if len(moving) else len(F) - 1


def select_and_segment(demos, only_success=False):
    """Keep demos with the dominant event signature; return (kept, signature, segments)."""
    pool = [d for d in demos if not only_success or d.success]
    if not pool:
        raise ValueError('no demonstrations left after filtering')
    signature, _ = Counter(d.signature for d in pool).most_common(1)[0]
    kept = [d for d in pool if d.signature == signature]
    segments = []                     # per demo: list of (start, end) index pairs, one per phase
    for d in kept:
        cuts = [0] + [i for i, _, _ in d.events] + [motion_end(d.features)]
        segments.append([(cuts[k], max(cuts[k] + 2, cuts[k + 1])) for k in range(len(cuts) - 1)])
    return kept, signature, segments
