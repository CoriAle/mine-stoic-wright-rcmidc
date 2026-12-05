"""Optimal Stretch 4 base pose for a grasp-point path near a person ("align the workspace").

Why it is cheap on the Stretch 4: the arm extends along base +X, the lift along
+Z, and the wrist sits on the base's x-z plane. For a heading theta and a wrist
orientation, the whole path is reachable *without moving the base* iff its
lateral coordinate in the base frame is constant; the best position for that
heading is therefore closed-form (lateral mean -> 0, arm range centred).
The search is 1-D in heading (x a few wrist pitches), then a local pattern
search refines (x, y, theta) on the full cost.

Cost terms (all in metres or radians, weights in PlacementParams):
  lateral   base strafing the path would still need (max |y| along the path)
  travel    forward/backward base travel needed when the path is longer than the
            arm stroke (cheap: a straight drive along the arm axis)
  limits    hinge on lift outside its limits minus margins
  centre    arm and lift near the middle of their range (room to correct)
  body      hinge on clearance between robot capsules (base, mast, head, arm)
            and the person's capsules
  robots    hinge on distance to the other robot(s) base
  prior     distance to a preferred pose (current base or the demonstrations)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import stretch4 as s4
from .body import BodyModel, segment_distance

# robot capsules in the base frame: (a, b, radius)
BASE_CAPSULES = [((-0.11, 0.10, 0.12), (0.11, 0.10, 0.12), 0.11), ((-0.11, -0.10, 0.12), (0.11, -0.10, 0.12), 0.11),
                 ((-0.093, -0.10, 0.25), (-0.093, -0.10, 1.50), 0.05), ((-0.18, 0.0, 1.55), (0.09, 0.0, 1.55), 0.08)]
ARM_ROOT_X = -0.12          # back end of the telescoping arm, base frame
ARM_RADIUS = 0.04
BASE_RADIUS = 0.29          # circumscribed, for robot-robot spacing


@dataclass
class PlacementParams:
    arm_margin: float = 0.03
    lift_margin: float = 0.05
    body_clearance: float = 0.06
    robot_spacing: float = 2 * BASE_RADIUS + 0.10
    pitch_options: tuple = (0.0, -0.35, -0.7)       # when the path has no orientation
    yaw_step_deg: float = 4.0
    w_lateral: float = 40.0
    w_travel: float = 4.0
    w_limits: float = 400.0
    w_centre: float = 1.0
    w_body: float = 300.0
    w_robots: float = 300.0
    w_prior: float = 0.3
    w_prior_yaw: float = 0.1
    limits: dict = field(default_factory=lambda: dict(s4.LIMITS))


@dataclass
class Placement:
    base: np.ndarray            # world x, y, heading
    cost: float
    terms: dict
    wrist: np.ndarray           # (n, 3) yaw pitch roll along the path
    arm: np.ndarray
    lift: np.ndarray
    lateral: np.ndarray
    arm_limits: tuple = (0.0, 0.52)
    arm_margin: float = 0.03

    def base_for_sample(self, i=0):
        """Base pose that makes path sample i reachable: when the path is longer than the
        arm stroke the base drives along its own x axis by the overflow."""
        lo, hi = self.arm_limits[0] + self.arm_margin, self.arm_limits[1] - self.arm_margin
        over = max(0.0, self.arm[i] - hi) - max(0.0, lo - self.arm[i])
        x, y, h = self.base
        return np.array([x + over * np.cos(h), y + over * np.sin(h), h])


def _hinge(x):
    return np.maximum(0.0, x) ** 2


def _wrist_along_path(R_world, heading, pitch, current=np.zeros(3)):
    n = len(R_world) if R_world is not None else 0
    if R_world is None:
        return None
    out, cur = np.zeros((n, 3)), np.asarray(current, float)
    for i, R in enumerate(R_world):
        cur = s4.nearest_wrist_angles(s4.rz(-heading) @ R, cur)
        out[i] = cur
    return out


def _path_terms(base, P, wrist):
    """arm, lift, lateral (n,) and wrist offsets for a base pose."""
    x, y, h = base
    p_b = (s4.rz(-h) @ (P - [x, y, 0.0]).T).T
    o = np.array([s4.wrist_offset(*w) for w in wrist])
    rel = p_b - s4.WRIST0 - o
    return rel[:, 0], rel[:, 2], rel[:, 1]


def evaluate(base, P, wrist, body: BodyModel | None, others=(), prior=None, params=PlacementParams(),
             exclude=()):
    prm = params
    arm, lift, lat = _path_terms(base, P, wrist)
    lo, hi = prm.limits['arm_total']
    llo, lhi = prm.limits['lift']
    t = {}
    t['lateral'] = prm.w_lateral * float(np.max(np.abs(lat - np.mean(lat))) + abs(np.mean(lat)))
    a_lo, a_hi = lo + prm.arm_margin, hi - prm.arm_margin
    over = np.maximum(0.0, arm - a_hi) - np.maximum(0.0, a_lo - arm)      # what the base must drive, per sample
    t['travel'] = prm.w_travel * float(np.ptp(over))
    t['limits'] = prm.w_limits * float(np.sum(_hinge(llo + prm.lift_margin - lift) + _hinge(lift - lhi + prm.lift_margin)))
    t['centre'] = prm.w_centre * float(((arm.max() + arm.min()) / 2 - (lo + hi) / 2) ** 2
                                       + ((lift.max() + lift.min()) / 2 - (llo + lhi) / 2) ** 2 * 0.1)
    x, y, h = base
    Rz = s4.rz(h)
    world = lambda pts: (Rz @ np.atleast_2d(pts).T).T + [x, y, 0.0]
    if body is not None:
        A = world([c[0] for c in BASE_CAPSULES])
        B = world([c[1] for c in BASE_CAPSULES])
        rad = np.array([c[2] for c in BASE_CAPSULES])
        clear_fixed = body.clearance(A, B, rad, exclude)
        # telescoping arm at every path sample: from its root to the wrist (gripper excluded: it must touch)
        z = s4.WRIST0[2] + lift
        a_pts = world(np.c_[np.full_like(arm, ARM_ROOT_X), np.zeros_like(arm), z])
        b_pts = world(np.c_[s4.WRIST0[0] + np.clip(arm, lo, hi), np.zeros_like(arm), z])
        clear_arm = body.clearance(a_pts, b_pts, np.full(len(arm), ARM_RADIUS), exclude)
        t['body'] = prm.w_body * float(np.sum(_hinge(prm.body_clearance - clear_fixed))
                                       + np.sum(_hinge(prm.body_clearance - clear_arm)))
        t['min_clearance'] = float(min(clear_fixed.min(), clear_arm.min()))
    else:
        t['body'], t['min_clearance'] = 0.0, np.inf
    t['robots'] = prm.w_robots * float(sum(_hinge(prm.robot_spacing - np.hypot(x - o[0], y - o[1])) for o in others))
    if prior is not None:
        t['prior'] = prm.w_prior * float(np.hypot(x - prior[0], y - prior[1]) ** 2) + \
            prm.w_prior_yaw * float(s4.wrap(h - prior[2]) ** 2)
    else:
        t['prior'] = 0.0
    cost = sum(v for k, v in t.items() if k != 'min_clearance')
    return cost, t, (arm, lift, lat)


def _closed_form_position(P, wrist, heading, arm_mid):
    """Base xy putting the path's lateral mean on the arm plane and its arm range centred."""
    o = np.array([s4.wrist_offset(*w) for w in wrist])
    local = s4.WRIST0 + o                                    # path point minus (arm, 0, lift), base frame
    Rz = s4.rz(heading)[:2, :2]
    # p = b + Rz (local + [arm, 0])  ->  b = p - Rz(local + [arm, 0]); choose arm so the range is centred
    P_b0 = (Rz.T @ (P[:, :2]).T).T - local[:, :2]           # (arm_i, lateral_i) up to the unknown base
    span_mid = (P_b0[:, 0].max() + P_b0[:, 0].min()) / 2
    lat_mid = np.mean(P_b0[:, 1])
    return Rz @ np.array([span_mid - arm_mid, lat_mid])


def optimize(P, R_world=None, body=None, others=(), prior=None, params=PlacementParams(), exclude=(),
             headings=None, refine=True):
    """Best base pose for the grasp path P (n,3) [with orientations R_world (n,3,3)]."""
    P = np.atleast_2d(np.asarray(P, float))
    prm = params
    lo, hi = prm.limits['arm_total']
    arm_mid = (lo + hi) / 2
    if headings is None:
        headings = np.radians(np.arange(-180, 180, prm.yaw_step_deg))
    best = None
    pitches = (None,) if R_world is not None else prm.pitch_options
    for h in headings:
        for pitch in pitches:
            wrist = (_wrist_along_path(R_world, h, None) if R_world is not None
                     else np.tile([0.0, pitch, 0.0], (len(P), 1)))
            xy = _closed_form_position(P, wrist, h, arm_mid)
            base = np.array([xy[0], xy[1], h])
            cost, terms, _ = evaluate(base, P, wrist, body, others, prior, prm, exclude)
            if best is None or cost < best[0]:
                best = (cost, base, wrist, pitch)
    cost, base, wrist, pitch = best
    if refine:
        step = np.array([0.04, 0.04, np.radians(prm.yaw_step_deg / 2)])
        while step[0] > 0.004:
            improved = False
            for i in range(3):
                for sgn in (-1, 1):
                    cand = base.copy()
                    cand[i] += sgn * step[i]
                    w = _wrist_along_path(R_world, cand[2], None) if R_world is not None else wrist
                    c, _, _ = evaluate(cand, P, w, body, others, prior, prm, exclude)
                    if c < cost - 1e-9:
                        cost, base, wrist, improved = c, cand, w, True
            if not improved:
                step /= 2
    cost, terms, (arm, lift, lat) = evaluate(base, P, wrist, body, others, prior, prm, exclude)
    base[2] = float(s4.wrap(base[2]))
    return Placement(base, cost, terms, wrist, arm, lift, lat, tuple(prm.limits['arm_total']), prm.arm_margin)


def optimize_pair(paths, R_worlds=(None, None), body=None, priors=(None, None), params=PlacementParams(),
                  iterations=2):
    """Two robots, block-coordinate: each optimised with the other as an obstacle."""
    res = [optimize(paths[r], R_worlds[r], body, (), priors[r], params) for r in range(2)]
    for _ in range(iterations):
        for r in range(2):
            res[r] = optimize(paths[r], R_worlds[r], body, (res[1 - r].base,), priors[r], params)
    return res
