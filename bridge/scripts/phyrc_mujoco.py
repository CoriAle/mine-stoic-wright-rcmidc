#!/usr/bin/env python3
"""PhyRC 2027 kinematic twin in MuJoCo: teleop with the SO-101, run a policy, or replay a recording.

  # (once, optional) real Stretch 4 meshes from the challenge USD:  pip install usd-core
  python scripts/build_mujoco_assets.py ~/PhyRC_2027_Challenge

  # SO-101 teleop, same Bridge as inside Isaac (B switch/swap, N clutch, M align, re-sync):
  python scripts/phyrc_mujoco.py teleop --mode single          # + so101_stream.py [--resync]
  python scripts/phyrc_mujoco.py teleop --mode dual            # + two streamers (--arm 0 / --arm 1)

  # a policy.py / checkpoint (e.g. the TP-GMM zip) on the twin (motion only: no cloth):
  python scripts/phyrc_mujoco.py policy --checkpoint checkpoint.pkl [--base-mode optimized]

  # replay a challenge recording (policy.hdf5) to look at it without Isaac:
  python scripts/phyrc_mujoco.py replay output/policy_datasets/<run>/policy.hdf5 --demo demo_0

Viewer keys: B / N / M as in Isaac, P reset (same layout), R reset with a random manikin/shirt.
--headless --frames DIR writes PNGs of the free camera instead of opening a window.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_sim(args, render_obs):
    from so101_bridge.mujoco_phyrc import PhyRCMujoco
    from so101_bridge.mujoco_scene import scene_xml
    tpl = None
    if getattr(args, 'body_template', None):
        from so101_bridge.body import load_template
        tpl = load_template(args.body_template)
    return PhyRCMujoco(scene_xml(meshes=not args.no_meshes, template=tpl), render=render_obs, seed=args.seed)


class Loop:
    """20 Hz loop in real time, with an optional passive viewer and key handling."""

    def __init__(self, sim, args):
        self.sim, self.args = sim, args
        self.keys, self.frame = set(), 0
        self.viewer = None
        if not args.headless:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=self.on_key)
        elif args.frames:
            Path(args.frames).mkdir(parents=True, exist_ok=True)

    def on_key(self, keycode):
        if 32 <= keycode < 127:
            self.keys.add(chr(keycode).upper())

    def pop_keys(self):
        keys, self.keys = self.keys, set()
        return keys

    def running(self):
        return self.viewer.is_running() if self.viewer else self.frame < self.args.steps

    def show(self):
        self.frame += 1
        if self.viewer:
            self.viewer.sync()
        elif self.args.frames and self.frame % self.args.frame_every == 0:
            from PIL import Image
            Image.fromarray(self.sim.render('free_overview', 640, 480)).save(Path(self.args.frames) / f'{self.frame:05d}.png')

    def pace(self, t0):
        if self.viewer:
            time.sleep(max(0.0, 0.05 - (time.monotonic() - t0)))


def teleop(args):
    os.environ.setdefault('STRETCH4_SO101_MODE', args.mode)
    os.environ.setdefault('STRETCH4_SO101_RESYNC', '1' if args.resync else '0')
    from so101_bridge.phyrc_hook import Bridge
    sim = make_sim(args, render_obs=True)          # renders the overview once per reset (align key)
    bridge = Bridge()
    bridge.attach(sim)                             # the twin exposes rigs / runtime / current like the recorder
    loop = Loop(sim, args)
    print('[twin] teleop ready: start scripts/so101_stream.py; keys B N M, P reset, R random reset')
    while loop.running():
        t0 = time.monotonic()
        keys = loop.pop_keys()
        if 'P' in keys or 'R' in keys:
            sim.reset(randomize='R' in keys)
            bridge.on_reset()
            print(f'[twin] reset: manikin {np.round(sim.manikin, 3)}, shirt on table {sim.table}')
        closed = [rig['state']['gripper_closed'] for rig in sim.rigs]
        held = keys & {bridge.switch_key, bridge.clutch_key, bridge.align_key}
        action = bridge.merge(np.zeros((2, 9), np.float32), held, closed)
        sim.step(action)
        loop.show()
        loop.pace(t0)


def policy(args):
    import pickle
    from tpgmm.policy import TPGMMPolicy
    sim = make_sim(args, render_obs=True)
    ck = pickle.loads(Path(args.checkpoint).read_bytes())
    pol = TPGMMPolicy(ck, speed=args.speed, base_mode=args.base_mode)
    loop = Loop(sim, args)
    obs = sim.reset(randomize=True)
    pol.reset()
    print(f'[twin] policy: manikin {np.round(sim.manikin, 3)}, shirt table {sim.table}')
    while loop.running():
        t0 = time.monotonic()
        keys = loop.pop_keys()
        if 'P' in keys or 'R' in keys:
            obs = sim.reset(randomize=True)
            pol.reset()
        a = pol(obs)
        sim.step(a)
        obs = sim.observation(images=False)
        obs.update({k: v for k, v in sim.current[0].items() if k in ('rgb', 'depth', 'depth_valid')})
        loop.show()
        loop.pace(t0)


def replay(args):
    import h5py
    sim = make_sim(args, render_obs=False)
    loop = Loop(sim, args)
    with h5py.File(args.dataset, 'r') as f:
        obs = f['data'][args.demo]['obs']
        bp = obs['base_pose_world'][:]
        jp = obs['joint_position'][:] if 'joint_position' in obs else None
        ct = obs['controller_target'][:]
        grip = obs['gripper_close_command'][:]
    print(f'[twin] replay {args.dataset}:{args.demo} ({len(bp)} steps, {len(bp) * 0.05:.1f} s simulated)')
    k = 0
    args.steps = min(args.steps, len(bp))
    while loop.running() and k < len(bp):
        t0 = time.monotonic()
        sim.set_state(bp[k], controller_target=ct[k], joint_position=None if jp is None else jp[k])
        for i, rig in enumerate(sim.rigs):
            rig['state']['gripper_closed'] = bool(grip[k, i])
        k += 1
        loop.show()
        loop.pace(t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('teleop', 'policy', 'replay'):
        p = sub.add_parser(name)
        p.add_argument('--headless', action='store_true')
        p.add_argument('--frames', help='with --headless: write PNGs here')
        p.add_argument('--frame-every', type=int, default=10)
        p.add_argument('--steps', type=int, default=1200, help='headless length (20 Hz steps)')
        p.add_argument('--no-meshes', action='store_true')
        p.add_argument('--seed', type=int)
        p.add_argument('--body-template')
        if name == 'teleop':
            p.add_argument('--mode', choices=('single', 'dual'), default='single')
            p.add_argument('--resync', action='store_true', help='streamers run with --resync')
        if name == 'policy':
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--speed', type=float, default=1.2)
            p.add_argument('--base-mode', choices=('demo', 'optimized'), default='optimized')
        if name == 'replay':
            p.add_argument('dataset')
            p.add_argument('--demo', default='demo_0')
    args = ap.parse_args()
    if args.headless:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    {'teleop': teleop, 'policy': policy, 'replay': replay}[args.cmd](args)


if __name__ == '__main__':
    main()
