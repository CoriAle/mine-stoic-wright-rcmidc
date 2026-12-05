#!/usr/bin/env python3
"""Timing envelope and per-joint delayed ARX from a log of ``nero_real_teleop.py`` (experiments X1/X2 of the
identification paper in LSDC-FISICC/SO101-ARM-Papers, private).

  python scripts/nero_log_summary.py nero_log.npz

Timing (host clock): achieved period and jitter, write and read latency (time spent in ``move_j`` /
``get_joint_angles``), SDK feedback rate. Identification (reference ``q_cmd`` → measured ``q_meas``, only joints
that moved): delay d >= 1 by validation (within 1 FIT point of the best, the larger), ARX(1,1,d) and ARX(2,2,d) with offset, estimated on the first half and
validated in free run on the second half (FIT %). Same model structure as the SO-101 identification in
LSDC-FISICC/SO101-ARM-TP-GMM (scripts/teleop_identification.py).
"""
import argparse
import json

import numpy as np


def pct(x, ps=(50, 95, 99)):
    return [float(np.percentile(x, p)) for p in ps]


def regress(q, r, d, order):
    n0 = d + order
    X = [[q[k - i] for i in range(1, order + 1)] + [r[k - d - i] for i in range(order)] + [1.0] for k in range(n0, len(q))]
    return np.array(X), q[n0:]


def simulate(th, q, r, d, order):
    qh = q.astype(float).copy()
    for k in range(d + order, len(q)):
        qh[k] = th @ ([qh[k - i] for i in range(1, order + 1)] + [r[k - d - i] for i in range(order)] + [1.0])
    return qh


def fit_pct(q, qh, n0):
    den = np.linalg.norm(q[n0:] - q[n0:].mean())
    return 100 * (1 - np.linalg.norm(q[n0:] - qh[n0:]) / den) if den > 1e-9 else np.nan


def identify(q, r, delays=range(1, 11)):
    """Delay >= 1: each tick reads the arm before writing the command, so a command can only show up in the
    next reading. Among models within 1 FIT point of the best, the larger delay (conservative for a safety
    filter), then the lower order; unstable fits are discarded."""
    h = len(q) // 2
    cands = []
    for order in (1, 2):
        for d in delays:
            X, y = regress(q[:h], r[:h], d, order)
            th, *_ = np.linalg.lstsq(X, y, rcond=None)
            a = th[:order]
            poles = np.roots(np.r_[1.0, -a]) if order == 2 else a
            if np.max(np.abs(poles)) >= 1.0:
                continue
            f = fit_pct(q[h:], simulate(th, q[h:], r[h:], d, order), d + order)
            cands.append((f, order, d, th, poles))
    f_best = max(c[0] for c in cands)
    f, order, d, th, poles = max((c for c in cands if c[0] >= f_best - 1.0), key=lambda c: (c[2], -c[1]))
    a = th[:order]
    return dict(order=order, d=d, fit=round(float(f), 1), poles=[round(float(abs(p)), 3) for p in np.atleast_1d(poles)],
                dc_gain=round(float(th[order:2 * order].sum() / (1 - a.sum())), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--min-range-deg", type=float, default=2.0, help="identify only joints that moved this much")
    args = ap.parse_args()
    z = np.load(args.log)
    meta = json.loads(str(z["meta"]))
    t = z["t"]
    T = np.diff(t) * 1e3
    print(f"log: {len(t)} ticks, {t[-1] - t[0]:.1f} s, nominal {meta.get('rate_hz')} Hz, move_{meta.get('mode')}, "
          f"dry run: {meta.get('dry_run')}")
    print("period [ms] median/p95/p99: %.2f / %.2f / %.2f, jitter (std) %.2f ms" % (*pct(T), T.std()))
    print("write latency [ms] median/p95/p99: %.3f / %.3f / %.3f" % tuple(pct((z["t_write1"] - z["t_write0"]) * 1e3)))
    print("read latency  [ms] median/p95/p99: %.3f / %.3f / %.3f" % tuple(pct((z["t_read1"] - z["t_read0"]) * 1e3)))
    hz = z["sdk_hz"][np.isfinite(z["sdk_hz"])]
    if len(hz):
        print(f"SDK joint feedback rate: median {np.median(hz):.0f} Hz")
    eng = z["engaged"] > 0.5
    print(f"engaged {100 * eng.mean():.0f} % of the ticks; arm status codes seen: {sorted(set(z['status'].astype(int)))}")
    period = np.median(np.diff(t))
    for j in range(z["q_cmd"].shape[1]):
        r, q = z["q_cmd"][:, j], z["q_meas"][:, j]
        if np.degrees(np.ptp(r)) < args.min_range_deg:
            continue
        m = identify(q, r)
        print(f"joint{j + 1}: ARX({m['order']},{m['order']},d) d = {m['d']} ({m['d'] * period * 1e3:.0f} ms), "
              f"FIT {m['fit']} %, |poles| {m['poles']}, DC gain {m['dc_gain']}")


if __name__ == "__main__":
    main()
