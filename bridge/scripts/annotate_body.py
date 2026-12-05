#!/usr/bin/env python3
"""Measure the manikin's body keypoints once and save them as a template in the manikin frame.

Uses the overview RGB-D of the first step of a recording made with
  ./run.sh gui --no-randomization --training-record 1 --training-render live
(spawn = identity, so the public reference camera pose is exact). Keypoints come
from MediaPipe Pose (--mediapipe, host-side optional dependency) or from your clicks
(--manual: click each listed joint in order, right-click to skip one). They are
lifted to 3-D with the depth image and stored relative to the manikin frame, so at
run time body = template moved by the estimated spawn (tpgmm.perception).

  python scripts/annotate_body.py output/policy_datasets/<run>/policy.hdf5 --manual --out body_template.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_bridge.body import (DEFAULT_TEMPLATE, BodyModel, lift_keypoints, mediapipe_keypoints,  # noqa: E402
                               planar_inverse, save_template)
from tpgmm.perception import FrameCalibration, intrinsics, reference_world_from_optical  # noqa: E402

CLICK_ORDER = ('head', 'l_shoulder', 'l_elbow', 'l_wrist', 'l_hand', 'r_shoulder', 'r_elbow', 'r_wrist', 'r_hand',
               'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle')


def manual_keypoints(rgb):
    import matplotlib.pyplot as plt
    out = {}
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb)
    for name in CLICK_ORDER:
        ax.set_title(f'click: {name}  (right-click = skip)  — the person\'s LEFT is {name.startswith("l_")}')
        fig.canvas.draw()
        pts = plt.ginput(1, timeout=0, mouse_add=1, mouse_pop=None, mouse_stop=3)
        if pts:
            out[name] = pts[0]
            ax.plot(*pts[0], 'r+')
            ax.text(*pts[0], name, color='y', fontsize=7)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--demo', default='demo_0')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--mediapipe', action='store_true')
    group.add_argument('--manual', action='store_true')
    ap.add_argument('--out', default='body_template.json')
    args = ap.parse_args()
    import h5py
    with h5py.File(args.dataset, 'r') as f:
        obs = f['data'][args.demo]['obs']
        rgb, depth, valid = obs['overview_rgb'][0], obs['overview_depth'][0], obs['overview_depth_valid'][0]
    kp2d = mediapipe_keypoints(rgb) if args.mediapipe else manual_keypoints(rgb)
    world = lift_keypoints(kp2d, depth, valid, intrinsics(*depth.shape[1::-1]), reference_world_from_optical())
    manikin = FrameCalibration().manikin_ref
    template = {k: planar_inverse(v, manikin)[0] for k, v in world.items()}
    for k, v in DEFAULT_TEMPLATE.items():          # keep the guesses for anything not seen (e.g. seat)
        template.setdefault(k, v)
    save_template(template, args.out)
    body = BodyModel.from_template(manikin, template)
    print(f'saved {args.out}: measured {sorted(world)}')
    for k in ('head', 'l_shoulder', 'l_hand', 'r_hand'):
        print(f'  {k:11s} world {np.round(body.keypoints[k], 3)}')


if __name__ == '__main__':
    main()
