import numpy as np

from so101_bridge import stretch4 as s4
from so101_bridge.base_placement import PlacementParams, evaluate, optimize, optimize_pair
from so101_bridge.body import BodyModel, segment_distance

MANIKIN = (0.03, 0.47, -np.pi / 2 + np.radians(12))      # randomized spawn
BODY = BodyModel.from_template(MANIKIN)


def test_segment_distance_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p1, q1, p2, q2 = rng.normal(size=(4, 3))
        s = np.linspace(0, 1, 301)
        brute = np.min(np.linalg.norm((p1 + s[:, None] * (q1 - p1))[:, None] - (p2 + s[:, None] * (q2 - p2))[None], axis=-1))
        d = segment_distance(p1, q1, p2, q2)[0, 0]
        assert d <= brute + 1e-9 and brute - d < 5e-3


def test_sleeve_alignment_follows_the_limb():
    for side in 'lr':
        P = BODY.task_path({'l': 'left_sleeve', 'r': 'right_sleeve'}[side])
        res = optimize(P, body=BODY)
        limb = BODY.keypoints[f'{side}_shoulder'] - BODY.keypoints[f'{side}_hand']
        limb_heading = np.arctan2(limb[1], limb[0])
        assert abs(np.degrees(s4.wrap(res.base[2] - limb_heading))) < 15     # arm axis along the limb
        assert np.ptp(res.lateral) < 0.01                                    # no strafing during the pull
        assert res.terms['min_clearance'] >= 0.05                            # robot body/arm clear of the person
        # every sample is reachable from its base pose with joints inside limits
        for i in range(len(P)):
            b = res.base_for_sample(i)
            p_b = s4.rz(-b[2]) @ (P[i] - [b[0], b[1], 0])
            sol = s4.whole_body_ik(p_b, s4.wrist_rotation(*res.wrist[i]), [0.6, 0.26, *res.wrist[i]])
            assert np.linalg.norm(sol.base_shift_base) < 0.02


def test_two_robots_keep_apart_and_clear():
    L, R = optimize_pair([BODY.task_path('left_sleeve'), BODY.task_path('right_sleeve')], body=BODY)
    assert np.hypot(*(L.base[:2] - R.base[:2])) >= PlacementParams().robot_spacing - 1e-3
    assert min(L.terms['min_clearance'], R.terms['min_clearance']) >= 0.05


def test_obstacle_robot_pushes_placement_away():
    P = BODY.task_path('left_sleeve')
    free = optimize(P, body=BODY)
    blocked = optimize(P, body=BODY, others=(free.base,))
    assert np.hypot(*(blocked.base[:2] - free.base[:2])) >= PlacementParams().robot_spacing - 1e-3


def test_body_clearance_is_penalised():
    P = BODY.task_path('head')
    inside = np.array([*BODY.keypoints['pelvis'][:2], 0.0])          # base on top of the seat
    cost, terms, _ = evaluate(inside, P, np.zeros((len(P), 3)), BODY)
    assert terms['body'] > 1.0 and terms['min_clearance'] < 0


def test_lift_keypoints_from_depth():
    """Project template keypoints into the overview camera, render a depth patch around them, lift back."""
    from so101_bridge.body import DEFAULT_TEMPLATE, lift_keypoints, planar_transform
    from tpgmm.perception import FrameCalibration, intrinsics, reference_world_from_optical
    cam, K = reference_world_from_optical(), intrinsics()
    body = BodyModel.from_template(FrameCalibration().manikin_ref)
    names = ('l_shoulder', 'r_elbow', 'l_wrist', 'r_hand')
    depth = np.zeros((256, 256, 1), np.float32)
    uv = {}
    for n in names:
        p_opt = np.linalg.inv(cam) @ np.r_[body.keypoints[n], 1]
        u, v = K[0, 0] * p_opt[0] / p_opt[2] + K[0, 2] - 0.5, K[1, 1] * p_opt[1] / p_opt[2] + K[1, 2] - 0.5
        uv[n] = (u, v)
        # surface 4 cm in front of the joint along the ray
        ray = p_opt[:3] / np.linalg.norm(p_opt[:3])
        surf_z = (p_opt[:3] - 0.04 * ray)[2]
        depth[int(round(v)) - 4:int(round(v)) + 5, int(round(u)) - 4:int(round(u)) + 5] = surf_z
    out = lift_keypoints(uv, depth, depth > 0, K, cam)
    for n in names:
        assert np.linalg.norm(out[n] - body.keypoints[n]) < 0.03, n
