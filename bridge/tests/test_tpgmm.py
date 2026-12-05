"""TP-GMM generalises a frame-relative motion to unseen frame poses."""
import numpy as np

from tpgmm.features import D, frame_affine
from tpgmm.model import TPGMM


def synth_demo(frame_a, frame_b, T=120, rng=None):
    """Robot 0 grasp: start near frame A, end near frame B (e.g. shirt -> manikin)."""
    s = np.linspace(0, 1, T)
    Aa, ba = frame_affine(*frame_a)
    Ab, bb = frame_affine(*frame_b)
    local_start = np.zeros(D)
    local_start[1:4] = [0.3, 0.0, 0.8]
    local_start[4:7] = [-0.4, 0.0, 0.0]
    local_start[10:13] = [-0.3, 0.0, 0.8]          # robot 1 grasps the other side of the shirt
    local_start[13:16] = [0.4, 0.0, np.pi]
    local_end = np.zeros(D)
    local_end[1:4] = [0.0, 0.25, 1.1]
    local_end[4:7] = [0.0, 0.7, -np.pi / 2]
    local_end[10:13] = [0.0, -0.25, 1.1]
    local_end[13:16] = [0.0, -0.7, np.pi / 2]
    start = Aa @ local_start + ba
    end = Ab @ local_end + bb
    w = 3 * s ** 2 - 2 * s ** 3
    X = (1 - w)[:, None] * start + w[:, None] * end
    X[:, 0] = s
    if rng is not None:
        X[:, 1:] += rng.normal(0, 0.003, (T, D - 1))
    return X


def test_tpgmm_generalizes_to_new_frames():
    rng = np.random.default_rng(0)
    demos = []
    for _ in range(8):
        fa = (rng.uniform(-1.5, 1.5), -1.2 + rng.uniform(-0.1, 0.1), 0.0)
        fb = (rng.uniform(-0.1, 0.1), 0.45 + rng.uniform(-0.1, 0.1), np.pi / 2 + rng.uniform(-0.5, 0.5))
        demos.append((synth_demo(fa, fb, rng=rng), [frame_affine(*fa), frame_affine(*fb)]))
    model = TPGMM(n_components=8).fit(demos)
    fa, fb = (0.9, -1.15, 0.0), (0.07, 0.38, np.pi / 2 - 0.45)        # unseen combination
    truth = synth_demo(fa, fb)
    out, cov = model.reproduce(truth[:, 0], [frame_affine(*fa), frame_affine(*fb)])
    err_start = np.linalg.norm(out[0, :3] - truth[0, 1:4])
    err_end = np.linalg.norm(out[-1, :3] - truth[-1, 1:4])
    assert err_start < 0.04 and err_end < 0.04, (err_start, err_end)
    assert abs(out[-1, 5] - truth[-1, 6]) < 0.05          # base heading follows the manikin frame
