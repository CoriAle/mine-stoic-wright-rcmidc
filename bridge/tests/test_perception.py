"""Spawn/manikin and shirt frames from a synthetic overview RGB-D render."""
import numpy as np

from tpgmm.perception import (FrameCalibration, calibrate, estimate_frames, estimate_spawn, head_centroids, backproject,
                              intrinsics, planar, reference_world_from_optical)


def box_points(center, size, n=40):
    c, s = np.asarray(center), np.asarray(size) / 2
    g = np.linspace(-1, 1, n)
    pts = []
    for axis in range(3):
        for sign in (-1, 1):
            a, b = [i for i in range(3) if i != axis]
            A, B = np.meshgrid(g, g)
            p = np.zeros((A.size, 3))
            p[:, axis] = sign
            p[:, a], p[:, b] = A.ravel(), B.ravel()
            pts.append(c + p * s)
    return np.vstack(pts)


def scene(spawn):
    """World points + colours. Robots fixed; manikin/chair moved by `spawn`."""
    heads = [box_points((-1.165, -0.046, 1.62), (0.25, 0.12, 0.12)), box_points((0.969, -0.046, 1.62), (0.25, 0.12, 0.12))]
    masts = [box_points((-1.165, -0.046, 0.8), (0.06, 0.06, 1.5)), box_points((0.969, -0.046, 0.8), (0.06, 0.06, 1.5))]
    D = planar(*spawn)
    body = box_points((0, 0.45, 0.85), (0.4, 0.25, 0.8))
    body[:, :2] = (D @ np.c_[body[:, :2], np.ones(len(body))].T)[:2].T
    shirt = box_points((0.6, -1.3, 0.58), (0.4, 0.35, 0.01))
    floor = np.c_[np.random.default_rng(0).uniform(-3, 3, (60000, 2)), np.zeros(60000)]
    parts = [(np.vstack(heads + masts), (230, 230, 225)), (body, (200, 170, 150)), (shirt, (0, 0, 255)),
             (floor, (120, 120, 120))]
    P = np.vstack([p for p, _ in parts])
    C = np.vstack([np.tile(c, (len(p), 1)) for p, c in parts])
    return P, C


def render(spawn, W=256):
    P, C = scene(spawn)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(spawn[2]), -np.sin(spawn[2]), 0], [np.sin(spawn[2]), np.cos(spawn[2]), 0], [0, 0, 1]]
    T[:2, 3] = spawn[:2]
    cam = T @ reference_world_from_optical()
    K = intrinsics(W, W)
    Q = (np.linalg.inv(cam) @ np.c_[P, np.ones(len(P))].T)[:3]
    front = Q[2] > 0.05
    Q, C = Q[:, front], C[front]
    u = np.floor(K[0, 0] * Q[0] / Q[2] + K[0, 2]).astype(int)
    v = np.floor(K[1, 1] * Q[1] / Q[2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < W)
    depth = np.full((W, W), np.inf)
    rgb = np.zeros((W, W, 3), np.uint8)
    order = np.argsort(-Q[2, ok])
    uu, vv, zz, cc = u[ok][order], v[ok][order], Q[2, ok][order], C[ok][order]
    depth[vv, uu] = zz           # nearest written last
    rgb[vv, uu] = cc
    valid = np.isfinite(depth)
    depth[~valid] = 0
    return rgb, depth[..., None].astype(np.float32), valid[..., None]


def test_spawn_and_frames_recovered():
    rgb0, d0, m0 = render((0.0, 0.0, 0.0))
    cal = calibrate(d0, m0, FrameCalibration())          # scripts/inspect_frames.py --calibrate
    rng = np.random.default_rng(4)
    for _ in range(4):
        r, a = 0.10 * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        spawn = np.array([r * np.cos(a), r * np.sin(a), np.radians(rng.uniform(-30, 30))])
        rgb, d, m = render(spawn)
        est = estimate_spawn(d, m, cal)
        assert np.linalg.norm(est[:2] - spawn[:2]) < 0.04 and abs(est[2] - spawn[2]) < np.radians(1), (est, spawn)
        frames, info = estimate_frames(rgb, d, m, cal)
        assert info['spawn_ok'] and info['shirt_ok']
        assert np.linalg.norm(frames['shirt'][:2] - [0.6, -1.3]) < 0.05
