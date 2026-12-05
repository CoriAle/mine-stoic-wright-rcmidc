#!/usr/bin/env python3
"""Train a phase-wise TP-GMM from PhyRC recordings.

  python -m tpgmm.train output/policy_datasets/*/policy.hdf5 --only-success \
      --calibration frames_calibration.json --out checkpoint.pkl

One TP-GMM per phase (phases = intervals between gripper events), each in the
task frames {world, manikin, shirt} estimated from the first overview frame.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from .features import frame_affine
from .model import TPGMM
from .perception import FrameCalibration
from .phyrc_data import load_hdf5, select_and_segment

DEFAULT_FRAMES = ('world', 'manikin', 'shirt')


def build(demos, frame_names=DEFAULT_FRAMES, only_success=False, stride=2, components=None, reg=1e-4,
          calibration=None):
    usable = [d for d in demos if all(d.frames.get(n) is not None for n in frame_names)]
    dropped = len(demos) - len(usable)
    kept, signature, segments = select_and_segment(usable, only_success)
    phases = []
    for k in range(len(signature) + 1):
        data, durations = [], []
        for demo, seg in zip(kept, segments):
            a, b = seg[k]
            X = demo.features[a:b + 1:stride].copy()
            X[:, 0] = np.linspace(0.0, 1.0, len(X))
            data.append((X, [frame_affine(*demo.frames[n]) for n in frame_names]))
            durations.append(demo.time[min(b, len(demo.time) - 1)] - demo.time[a])
        duration = float(np.median(durations))
        K = components or int(np.clip(round(duration / 1.5), 3, 10))
        model = TPGMM(n_components=K, reg=reg).fit(data)
        phases.append({'model': model.to_dict(), 'duration_s': duration,
                       'event_after': signature[k] if k < len(signature) else None})
        print(f'phase {k}: {len(data)} demos, median {duration:.1f}s, K={K}, '
              f'then {"robot_%d %s" % (signature[k][0], "close" if signature[k][1] else "open") if k < len(signature) else "end"}')
    print(f'kept {len(kept)} demos (signature {signature}); {dropped} dropped for missing frames')
    return {'version': 1, 'frames': list(frame_names), 'phases': phases, 'signature': list(signature),
            'calibration': None if calibration is None else vars(calibration),
            'demos': [d.name for d in kept]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='+')
    ap.add_argument('--only-success', action='store_true')
    ap.add_argument('--frames', default=','.join(DEFAULT_FRAMES))
    ap.add_argument('--calibration', help='JSON from scripts/inspect_frames.py --calibrate')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--components', type=int)
    ap.add_argument('--body-template', help='JSON from scripts/annotate_body.py (for base_mode=optimized)')
    ap.add_argument('--out', default='checkpoint.pkl')
    args = ap.parse_args()
    cal = FrameCalibration.load(args.calibration) if args.calibration else FrameCalibration()
    demos = [d for p in args.datasets for d in load_hdf5(p, cal)]
    ckpt = build(demos, tuple(args.frames.split(',')), args.only_success, args.stride, args.components,
                 calibration=cal)
    if args.body_template:
        from so101_bridge.body import load_template
        ckpt['body_template'] = {k: v.tolist() for k, v in load_template(args.body_template).items()}
    Path(args.out).write_bytes(pickle.dumps(ckpt))
    print('saved', args.out)


if __name__ == '__main__':
    main()
