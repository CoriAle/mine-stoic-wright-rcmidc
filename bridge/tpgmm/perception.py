"""Task frames from *allowed* observations only (no simulator ground truth).

Key fact of the PhyRC scene (config/policy_interface.json): the overview camera
is mounted on the manikin's spawn transform — every episode it is the public
reference pose (eye (0, 2.8, 2.25) -> target (0, 0.45, 1.0)) moved by the same
random planar transform D (offset <= 10 cm, yaw +-30 deg) as the manikin and
chair. The robots, instead, always start at the same world pose.

So, back-projecting the overview depth with the *reference* pose gives points
y = D^-1 (world). The two robot heads are the only things above ~1.47 m, they
are at fixed world positions w_i at t = 0, hence D maps their observed
centroids y_i back to w_i. Solving that 2-D rigid fit gives D, i.e. the manikin
pose, from one depth image. The shirt is found as the blue pixels of the
overview RGB (single blue garment, yellow hem), back-projected with D.

Allowed by RULES.md: estimating object poses from allowed images; static camera
calibration (the public reference pose and FOV). Not used: the simulator's
camera world matrices, spawn seeds, or any audit data. Confirm with the
organisers on the forum before relying on it for a submission.

Heuristic thresholds (z band, colour) are parameters: check them with
scripts/inspect_frames.py on your own recordings.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REF_EYE = np.array([0.0, 2.8, 2.25])
REF_TARGET = np.array([0.0, 0.45, 1.0])
OVERVIEW_FOV_DEG = 60.0
# t = 0 robot heads, world xy. Default = head_link origin from the USD at the
# public spawn (+-1.067, -0.139, yaw 270 deg). Replace with a calibration from a
# --no-randomization recording (scripts/inspect_frames.py --calibrate) for the
# exact visible-surface centroids.
DEFAULT_HEADS_XY = ((-1.165, -0.046), (0.969, -0.046))


def look_at(eye, target, up=(0, 0, 1)):
    """Same convention as the challenge's sensors.look_at (USD camera: -Z forward)."""
    back = np.asarray(eye, float) - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    out = np.eye(4)
    out[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    out[:3, 3] = eye
    return out


def reference_world_from_optical():
    return look_at(REF_EYE, REF_TARGET) @ np.diag([1.0, -1.0, -1.0, 1.0])


def intrinsics(width=256, height=256, fov_deg=OVERVIEW_FOV_DEG):
    f = width / (2 * np.tan(np.radians(fov_deg) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


def backproject(depth, valid, K, world_from_optical, mask=None):
    depth = np.asarray(depth, float).reshape(depth.shape[0], depth.shape[1])
    ok = np.asarray(valid, bool).reshape(depth.shape) & (depth > 0)
    if mask is not None:
        ok &= mask
    v, u = np.nonzero(ok)
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z, np.ones_like(z)], 0)
    return (world_from_optical @ P)[:3].T


def planar(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(3)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 2] = [x, y]
    return T


def rigid_2d(src, dst):
    """Least-squares rotation+translation mapping src (N,2) onto dst (N,2)."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = np.cos(yaw), np.sin(yaw)
    t = md - np.array([[c, -s], [s, c]]) @ ms
    return np.array([t[0], t[1], yaw])


@dataclass
class FrameCalibration:
    heads_xy: tuple = DEFAULT_HEADS_XY
    # visible-surface bias of each head centroid as seen from the overview camera,
    # in the camera's reference orientation. It rotates with the camera, so it is
    # calibrated once from a --no-randomization frame (calibrate()).
    head_bias: tuple = ((0.0, 0.0), (0.0, 0.0))
    head_band_z: tuple = (1.47, 1.85)
    head_region_abs_x: tuple = (0.4, 1.9)
    head_region_y: tuple = (-0.8, 0.8)
    manikin_ref: tuple = (0.0, 0.45, -np.pi / 2)      # manikin frame at zero spawn: seat centre, facing -Y (see so101_bridge.body)
    shirt_rgb_min_blue: int = 110
    shirt_rgb_max_rg: int = 90
    min_head_points: int = 15
    head_top_band_m: float = 0.03
    extra: dict = field(default_factory=dict)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def head_centroids(points, cal: FrameCalibration):
    """Two robot-head centroids (sorted by x) from reference-frame points, or None."""
    z, x, y = points[:, 2], points[:, 0], points[:, 1]
    sel = ((z > cal.head_band_z[0]) & (z < cal.head_band_z[1]) & (np.abs(x) > cal.head_region_abs_x[0])
           & (np.abs(x) < cal.head_region_abs_x[1]) & (y > cal.head_region_y[0]) & (y < cal.head_region_y[1]))
    p = points[sel]
    out = []
    for side in (p[p[:, 0] < 0], p[p[:, 0] >= 0]):
        if len(side) < cal.min_head_points:
            return None
        # top cap only: the camera (2.25 m) looks down on the heads, so the top is
        # visible from every spawn yaw and its centroid is viewpoint independent
        top = side[side[:, 2] > side[:, 2].max() - cal.head_top_band_m]
        out.append(np.median(top[:, :2] if len(top) >= cal.min_head_points // 2 else side[:, :2], 0))
    return np.array(out)


def estimate_spawn(depth, valid, cal: FrameCalibration):
    """Planar transform D = (x, y, yaw) of the manikin/overview spawn, or None."""
    pts = backproject(depth, valid, intrinsics(*np.asarray(depth).shape[1::-1]), reference_world_from_optical())
    c = head_centroids(pts, cal)
    if c is None:
        return None
    return rigid_2d(c - np.asarray(cal.head_bias, float), np.asarray(cal.heads_xy, float))


def calibrate(depth, valid, cal: FrameCalibration | None = None):
    """From an overview frame recorded with --no-randomization (spawn = identity)."""
    cal = cal or FrameCalibration()
    pts = backproject(depth, valid, intrinsics(*np.asarray(depth).shape[1::-1]), reference_world_from_optical())
    c = head_centroids(pts, cal)
    if c is None:
        raise ValueError('robot heads not found in the overview depth; check head_band_z / regions')
    cal.head_bias = tuple(map(tuple, (c - np.asarray(cal.heads_xy, float)).tolist()))
    return cal


def shirt_position(rgb, depth, valid, spawn, cal: FrameCalibration):
    """World xyz of the blue shirt seen by the overview camera, or None."""
    rgb = np.asarray(rgb)
    mask = (rgb[..., 2] >= cal.shirt_rgb_min_blue) & (rgb[..., 0] <= cal.shirt_rgb_max_rg) & \
           (rgb[..., 1] <= cal.shirt_rgb_max_rg)
    if mask.sum() < 20:
        return None
    pts = backproject(depth, valid, intrinsics(*np.asarray(depth).shape[1::-1]), reference_world_from_optical(), mask)
    if len(pts) < 20:
        return None
    D = planar(*spawn)
    xy = (D @ np.c_[pts[:, :2], np.ones(len(pts))].T)[:2].T
    # each pixel covers an area ~ range^2: weight by it so far cloth is not under-counted
    w = np.sum((pts - REF_EYE) ** 2, 1)
    w /= w.sum()
    return np.r_[w @ xy, w @ pts[:, 2]]


def compose(a, b):
    """Planar pose a ∘ b."""
    T = planar(*a) @ planar(*b)
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


def estimate_frames(overview_rgb, overview_depth, overview_valid, cal: FrameCalibration | None = None):
    """{'world', 'manikin', 'shirt'} planar frames (x, y, psi). Missing estimates fall back to the reference."""
    cal = cal or FrameCalibration()
    spawn = estimate_spawn(overview_depth, overview_valid, cal)
    ok = spawn is not None
    spawn = spawn if ok else np.zeros(3)
    shirt = shirt_position(overview_rgb, overview_depth, overview_valid, spawn, cal)
    frames = {'world': np.zeros(3), 'manikin': compose(spawn, cal.manikin_ref),
              'shirt': np.array([shirt[0], shirt[1], 0.0]) if shirt is not None else None}
    return frames, {'spawn': spawn, 'spawn_ok': ok, 'shirt_ok': shirt is not None}
