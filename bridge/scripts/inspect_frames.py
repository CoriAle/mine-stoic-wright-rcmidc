#!/usr/bin/env python3
"""Check (and calibrate) the task-frame estimator on your own recordings.

  # once, from a recording made with  ./run.sh gui --no-randomization --training-record 1
  python scripts/inspect_frames.py output/policy_datasets/<run>/policy.hdf5 --calibrate frames_calibration.json

  # then on randomized recordings: prints the frames and writes a top-view PNG per demo
  python scripts/inspect_frames.py output/policy_datasets/*/policy.hdf5 --calibration frames_calibration.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tpgmm.perception import (FrameCalibration, backproject, calibrate, estimate_frames, intrinsics,  # noqa: E402
                              planar, reference_world_from_optical)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='+')
    ap.add_argument('--calibrate', metavar='OUT_JSON')
    ap.add_argument('--calibration')
    ap.add_argument('--png-dir', default='frames_check')
    args = ap.parse_args()
    import h5py
    cal = FrameCalibration.load(args.calibration) if args.calibration else FrameCalibration()
    for path in args.datasets:
        with h5py.File(path, 'r') as f:
            for name in sorted(f['data'], key=lambda n: int(n.split('_')[1])):
                obs = f['data'][name]['obs']
                rgb, d, m = obs['overview_rgb'][0], obs['overview_depth'][0], obs['overview_depth_valid'][0]
                if args.calibrate:
                    cal = calibrate(d, m, cal)
                    cal.save(args.calibrate)
                    print('calibration written to', args.calibrate, '| head bias', cal.head_bias)
                    return
                frames, info = estimate_frames(rgb, d, m, cal)
                print(f'{path}:{name}  spawn_ok={info["spawn_ok"]} shirt_ok={info["shirt_ok"]} '
                      f'spawn={np.round(info["spawn"], 3)} manikin={np.round(frames["manikin"], 3)} '
                      f'shirt={None if frames["shirt"] is None else np.round(frames["shirt"], 3)}')
                _plot(rgb, d, m, frames, info, Path(args.png_dir) / f'{Path(path).parent.name}_{name}.png')


def _plot(rgb, d, m, frames, info, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = backproject(d, m, intrinsics(*np.asarray(d).shape[1::-1]), reference_world_from_optical())
    D = planar(*info['spawn'])
    xy = (D @ np.c_[pts[:, :2], np.ones(len(pts))].T)[:2].T
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(rgb)
    ax[0].set_title('overview (t=0)')
    keep = pts[:, 2] > 0.05
    ax[1].scatter(xy[keep, 0], xy[keep, 1], s=0.3, c=pts[keep, 2], cmap='viridis')
    for name, f in frames.items():
        if f is None:
            continue
        ax[1].arrow(f[0], f[1], 0.3 * np.cos(f[2]), 0.3 * np.sin(f[2]), width=0.02, color='r')
        ax[1].text(f[0], f[1], name, color='r')
    ax[1].set_aspect('equal')
    ax[1].set_title('world top view (estimated)')
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    main()
