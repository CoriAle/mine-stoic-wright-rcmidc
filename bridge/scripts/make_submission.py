#!/usr/bin/env python3
"""Package a TP-GMM checkpoint as a PhyRC submission zip (no extra packages needed).

  python scripts/make_submission.py checkpoint.pkl --out submission.zip [--speed 1.3]

Then, per POLICY.md, unzip into participant/ of a fresh clone and run the
organisers' check:
  ./run.sh python /scripts/evaluate_policy.py --policy /project/participant/policy.py \
      --checkpoint /project/participant/checkpoint.pkl --seeds 42 --seconds 900 --output /output/evaluation/check
"""
import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = '''"""PhyRC 2027 submission: phase-wise TP-GMM + Stretch 4 whole-body tracking."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tpgmm.policy import TPGMMPolicy  # noqa: E402

SPEED = {speed}
BASE_MODE = '{base_mode}'


def load_policy(checkpoint, observation_space, action_space):
    ck = pickle.loads(Path(checkpoint).read_bytes())
    return TPGMMPolicy(ck, speed=SPEED, base_mode=BASE_MODE)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--out', default='submission.zip')
    ap.add_argument('--speed', type=float, default=1.2)
    ap.add_argument('--base-mode', choices=('demo', 'optimized'), default='optimized')
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp) / 'submission'
        (sub / 'so101_bridge/data').mkdir(parents=True)
        for name in ('__init__.py', 'stretch4.py', 'tracking.py', 'body.py', 'base_placement.py'):
            shutil.copy(ROOT / 'so101_bridge' / name, sub / 'so101_bridge' / name)
        shutil.copy(ROOT / 'so101_bridge/data/stretch4_kinematics.json', sub / 'so101_bridge/data/')
        shutil.copytree(ROOT / 'tpgmm', sub / 'tpgmm', ignore=shutil.ignore_patterns('__pycache__', 'train.py'))
        shutil.copy(args.checkpoint, sub / 'checkpoint.pkl')
        (sub / 'policy.py').write_text(POLICY.format(speed=args.speed, base_mode=args.base_mode))
        out = Path(args.out).resolve()
        shutil.make_archive(str(out.with_suffix('')), 'zip', sub)
    print('wrote', out)


if __name__ == '__main__':
    main()
