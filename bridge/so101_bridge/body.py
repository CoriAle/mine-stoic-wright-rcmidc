"""Person/manikin body model: 3-D keypoints -> capsules, for workspace alignment and clearance.

Keypoints can come from
  * a template in the manikin frame (the PhyRC manikin is rigid; only its spawn
    pose changes) mapped with the frame estimated by tpgmm.perception, or
  * any 2-D pose estimator on an RGB-D camera, lifted with `lift_keypoints`
    (also what you would use in Phase 2 with a real person).

Manikin frame convention: origin on the floor under the seat centre, +x = the
direction the person faces, +y = the person's LEFT, +z up. In the PhyRC scene
the manikin sits at (0, 0.45) facing -Y (towards the robots and tables).

DEFAULT_TEMPLATE is an anthropometric guess for the seated 1.6 m manikin with
the arms raised 20 deg and spread 10 deg (the scene's HUMAN_ARM_ELEVATION_DEG /
HUMAN_ARM_SPREAD_DEG defaults). Measure your own with scripts/annotate_body.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _arm(side, elev_deg=20.0, spread_deg=10.0, shoulder=(0.0, 0.18, 0.97), upper=0.28, fore=0.25, hand=0.09):
    s = 1.0 if side == 'l' else -1.0
    e, sp = np.radians(elev_deg), np.radians(spread_deg)
    d = np.array([np.cos(e) * np.cos(sp), s * np.cos(e) * np.sin(sp), np.sin(e)])
    sh = np.array([shoulder[0], s * shoulder[1], shoulder[2]])
    return {f'{side}_shoulder': sh, f'{side}_elbow': sh + upper * d, f'{side}_wrist': sh + (upper + fore) * d,
            f'{side}_hand': sh + (upper + fore + hand) * d}


DEFAULT_TEMPLATE = {
    'pelvis': np.array([0.0, 0.0, 0.55]), 'chest': np.array([0.0, 0.0, 0.86]),
    'neck': np.array([0.0, 0.0, 1.02]), 'head': np.array([0.02, 0.0, 1.15]),
    'l_hip': np.array([0.0, 0.09, 0.50]), 'r_hip': np.array([0.0, -0.09, 0.50]),
    'l_knee': np.array([0.40, 0.10, 0.50]), 'r_knee': np.array([0.40, -0.10, 0.50]),
    'l_ankle': np.array([0.42, 0.10, 0.08]), 'r_ankle': np.array([0.42, -0.10, 0.08]),
    'seat': np.array([0.0, 0.0, 0.45]), 'seat_floor': np.array([0.0, 0.0, 0.0]),
    **_arm('l'), **_arm('r'),
}

# (keypoint a, keypoint b, radius [m])
CAPSULES = [
    ('seat_floor', 'seat', 0.21), ('pelvis', 'chest', 0.16), ('chest', 'neck', 0.12), ('neck', 'head', 0.06),
    ('head', 'head', 0.10),
    ('l_hip', 'l_knee', 0.08), ('r_hip', 'r_knee', 0.08), ('l_knee', 'l_ankle', 0.06), ('r_knee', 'r_ankle', 0.06),
    ('l_shoulder', 'l_elbow', 0.055), ('l_elbow', 'l_wrist', 0.045), ('l_wrist', 'l_hand', 0.05),
    ('r_shoulder', 'r_elbow', 0.055), ('r_elbow', 'r_wrist', 0.045), ('r_wrist', 'r_hand', 0.05),
    ('l_shoulder', 'r_shoulder', 0.07),
]


def planar_transform(points, frame):
    x, y, psi = frame
    c, s = np.cos(psi), np.sin(psi)
    P = np.atleast_2d(points)
    out = P.copy()
    out[:, 0] = c * P[:, 0] - s * P[:, 1] + x
    out[:, 1] = s * P[:, 0] + c * P[:, 1] + y
    return out


def planar_inverse(points, frame):
    x, y, psi = frame
    c, s = np.cos(psi), np.sin(psi)
    P = np.atleast_2d(points)
    out = P.copy()
    dx, dy = P[:, 0] - x, P[:, 1] - y
    out[:, 0] = c * dx + s * dy
    out[:, 1] = -s * dx + c * dy
    return out


def segment_distance(p1, q1, p2, q2):
    """Vectorised closest distance between segments [p1,q1] (N,3) and [p2,q2] (M,3) -> (N, M)."""
    p1, q1, p2, q2 = (np.atleast_2d(a)[:, None, :] if i < 2 else np.atleast_2d(a)[None, :, :]
                      for i, a in enumerate((p1, q1, p2, q2)))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.sum(d1 * d1, -1)
    e = np.sum(d2 * d2, -1)
    f = np.sum(d2 * r, -1)
    c = np.sum(d1 * r, -1)
    b = np.sum(d1 * d2, -1)
    denom = a * e - b * b
    eps = 1e-12
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0, 1), 0.0)
    s = np.where(a > eps, s, 0.0)
    t = np.where(e > eps, (b * s + f) / np.maximum(e, eps), 0.0)
    t_c = np.clip(t, 0, 1)
    s = np.where(t != t_c, np.where(a > eps, np.clip((b * t_c - c) / np.maximum(a, eps), 0, 1), 0.0), s)
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t_c[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)


@dataclass
class BodyModel:
    keypoints: dict                     # name -> world xyz

    @classmethod
    def from_template(cls, manikin_frame, template=None):
        template = template or DEFAULT_TEMPLATE
        return cls({k: planar_transform(np.asarray(v, float), manikin_frame)[0] for k, v in template.items()})

    def capsules(self, exclude=()):
        a, b, r = [], [], []
        for ka, kb, rad in CAPSULES:
            if ka in self.keypoints and kb in self.keypoints and ka not in exclude and kb not in exclude:
                a.append(self.keypoints[ka])
                b.append(self.keypoints[kb])
                r.append(rad)
        return np.array(a), np.array(b), np.array(r)

    def clearance(self, seg_a, seg_b, radius, exclude=()):
        """Signed clearance (m) between robot capsules (N) and the body: min over body capsules."""
        A, B, R = self.capsules(exclude)
        if len(A) == 0:
            return np.full(len(np.atleast_2d(seg_a)), np.inf)
        d = segment_distance(seg_a, seg_b, A, B) - R[None, :] - np.atleast_1d(radius)[:, None]
        return d.min(1)

    def task_path(self, task, n=8, overshoot=0.10):
        """Grasp-point path (n,3) for typical dressing sub-tasks."""
        k = self.keypoints
        if task in ('left_sleeve', 'right_sleeve'):
            s = task[0]
            hand, shoulder = k[f'{s}_hand'], k[f'{s}_shoulder']
            d = (hand - shoulder) / np.linalg.norm(hand - shoulder)
            start, end = hand + overshoot * d, shoulder + 0.06 * d
        elif task == 'head':
            up = np.array([0, 0, 1.0])
            start, end = k['head'] + 0.22 * up, k['neck'] + 0.02 * up
        elif task == 'torso':
            start, end = k['chest'] + np.array([0, 0, 0.10]), k['pelvis'] + np.array([0, 0, 0.05])
        else:
            raise ValueError(task)
        return start + np.linspace(0, 1, n)[:, None] * (end - start)

    def nearest_task(self, point, tasks=('left_sleeve', 'right_sleeve', 'head', 'torso')):
        best = min(tasks, key=lambda t: np.min(np.linalg.norm(self.task_path(t) - point, axis=1)))
        return best

    def to_template(self, manikin_frame):
        return {k: planar_inverse(v, manikin_frame)[0] for k, v in self.keypoints.items()}


def save_template(template, path):
    Path(path).write_text(json.dumps({k: np.asarray(v).tolist() for k, v in template.items()}, indent=2))


def load_template(path):
    return {k: np.asarray(v, float) for k, v in json.loads(Path(path).read_text()).items()}


# ---------------------------------------------------------------- 2-D pose -> 3-D
MEDIAPIPE_NAMES = {0: 'nose', 11: 'l_shoulder', 12: 'r_shoulder', 13: 'l_elbow', 14: 'r_elbow', 15: 'l_wrist',
                   16: 'r_wrist', 19: 'l_hand', 20: 'r_hand', 23: 'l_hip', 24: 'r_hip', 25: 'l_knee',
                   26: 'r_knee', 27: 'l_ankle', 28: 'r_ankle'}
LIMB_DEPTH = {'l_shoulder': 0.05, 'r_shoulder': 0.05, 'l_elbow': 0.04, 'r_elbow': 0.04, 'l_wrist': 0.03,
              'r_wrist': 0.03, 'l_hand': 0.03, 'r_hand': 0.03, 'l_hip': 0.08, 'r_hip': 0.08, 'l_knee': 0.05,
              'r_knee': 0.05, 'l_ankle': 0.04, 'r_ankle': 0.04, 'nose': 0.09, 'head': 0.09}


def lift_keypoints(kp_uv, depth, valid, K, world_from_optical, patch=3):
    """Pixel keypoints {name: (u, v)} -> world xyz using the median valid depth around each
    pixel, pushed `LIMB_DEPTH` along the viewing ray (the joint is inside the limb)."""
    depth = np.asarray(depth, float).reshape(np.asarray(depth).shape[:2])
    valid = np.asarray(valid, bool).reshape(depth.shape) & (depth > 0)
    H, W = depth.shape
    out = {}
    for name, (u, v) in kp_uv.items():
        u0, v0 = int(round(u)), int(round(v))
        sl = (slice(max(0, v0 - patch), min(H, v0 + patch + 1)), slice(max(0, u0 - patch), min(W, u0 + patch + 1)))
        z = depth[sl][valid[sl]]
        if z.size == 0:
            continue
        z = float(np.median(z))
        ray = np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0])
        p = ray * z
        p += LIMB_DEPTH.get(name, 0.04) * ray / np.linalg.norm(ray)
        out[name] = (world_from_optical @ np.r_[p, 1.0])[:3]
    if 'nose' in out and 'head' not in out:
        out['head'] = out['nose']
    for s in 'lr':                                     # derived points the capsules need
        if f'{s}_hand' not in out and f'{s}_wrist' in out and f'{s}_elbow' in out:
            out[f'{s}_hand'] = out[f'{s}_wrist'] + 0.35 * (out[f'{s}_wrist'] - out[f'{s}_elbow'])
    if 'l_shoulder' in out and 'r_shoulder' in out:
        out.setdefault('neck', (out['l_shoulder'] + out['r_shoulder']) / 2 + [0, 0, 0.05])
    if 'l_hip' in out and 'r_hip' in out:
        out.setdefault('pelvis', (out['l_hip'] + out['r_hip']) / 2)
    if 'pelvis' in out and 'neck' in out:
        out.setdefault('chest', 0.4 * out['pelvis'] + 0.6 * out['neck'])
    return out


def mediapipe_keypoints(rgb):
    """2-D keypoints with MediaPipe Pose (optional dependency, host side)."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    H, W = rgb.shape[:2]
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        res = pose.process(rgb)
    if not res.pose_landmarks:
        return {}
    lm = res.pose_landmarks.landmark
    return {name: (lm[i].x * W, lm[i].y * H) for i, name in MEDIAPIPE_NAMES.items() if lm[i].visibility > 0.5}
