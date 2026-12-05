#!/usr/bin/env python
"""Identification of the plant a learned policy commands, from the teleoperation data of dataset3.

ACT (and any policy trained on LeRobot data) learns the **leader command** (``action``); the follower's
servo firmware turns it into the **measured position** (``observation.state``). Both are recorded at
30 Hz in every episode, so dataset3 already contains closed-loop input/output data of the plant
"reference → measured position" for the five arm joints, excited by the operator instead of a designed
multisine. This script, per joint:

1. picks the input delay ``d`` (command periods) by validation;
2. fits ARX(2,2,d) with an offset, ``q_k = a1 q_{k-1} + a2 q_{k-2} + b1 r_{k-d} + b2 r_{k-d-1} + c + e_k``
   (and ARX(1,1,d)), on the ACT training episodes (``configs/act_split.json``);
3. validates in **free-run simulation** on the 40 held-out episodes (FIT %, median over segments);
4. repeats on a grid of conditions: posture (tercile of the shoulder-lift angle) × payload (cube held or
   not, from the segmentation), builds the polytope of the companion-form models, the disturbance bound
   ``w̄`` (p99 of the one-step residual on validation) and checks the LMI of a common backup gain
   (minimal decay rate α by bisection; needs ``cvxpy``).

Only the active part of each episode is used (motion onset to 1 s after the release): the rest pose
carries no excitation. Timestamps in dataset3 are nominal (exactly 1/30 s), so the timing envelope
(latency, jitter) cannot be measured from it.

    python scripts/teleop_identification.py

Writes ``docs/teleop_identification.md``, ``docs/teleop_identification.json`` and
``docs/figures/teleop_ident_validation.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from so101_tpgmm.config import load_config, resolve_path  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DT = 1 / 30


def load(cfg) -> pd.DataFrame:
    root = resolve_path(cfg["dataset"]["local_dir"])
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "frame_index"])
                    for f in files]).sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    return df


def segments(df: pd.DataFrame, seg: pd.DataFrame, episodes, min_len: int = 45):
    """Active part of each episode, split into runs of constant condition (posture bin, payload)."""
    out = []
    for e in episodes:
        if e not in seg.index:
            continue
        g = df[df.episode_index == e]
        S, A = np.stack(g["observation.state"].to_numpy()), np.stack(g["action"].to_numpy())
        r = seg.loc[e]
        a, b = int(r.approach_start), min(len(S), int(r.release_end) + 30)
        held = np.zeros(len(S), bool)
        held[int(r.close_idx):int(r.open_idx)] = True
        out.append(dict(episode=e, S=S[a:b], A=A[a:b], held=held[a:b]))
    return out


def regress(q, r, d, order):
    """Rows of the ARX regression for one record: q_k on [q_{k-1..}, r_{k-d..}, 1]."""
    n0 = max(order, d + order)
    rows, ys = [], []
    for k in range(n0, len(q)):
        x = [q[k - i] for i in range(1, order + 1)] + [r[k - d - i] for i in range(order)] + [1.0]
        rows.append(x)
        ys.append(q[k])
    return np.array(rows), np.array(ys)


def fit(records, d, order):
    X, Y = zip(*[regress(q, r, d, order) for q, r in records if len(q) > d + order + 5])
    X, Y = np.vstack(X), np.concatenate(Y)
    th, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return th


def simulate(th, q, r, d, order):
    """Free-run simulation from the first measured samples."""
    n0 = max(order, d + order)
    qh = q.astype(float).copy()
    for k in range(n0, len(q)):
        x = [qh[k - i] for i in range(1, order + 1)] + [r[k - d - i] for i in range(order)] + [1.0]
        qh[k] = float(np.dot(th, x))
    return qh, n0


def fit_pct(q, qh, n0):
    q, qh = q[n0:], qh[n0:]
    den = np.linalg.norm(q - q.mean())
    return 100 * (1 - np.linalg.norm(q - qh) / den) if den > 1e-6 else np.nan


def one_step_residual(th, q, r, d, order):
    X, Y = regress(q, r, d, order)
    return Y - X @ th


def companion(th, d, order, dmax):
    """State x = [q_k, q_{k-1}, r_{k-1}, ..., r_{k-dmax-1}], input r_k (offset handled as disturbance)."""
    n = 2 + dmax + 1
    A = np.zeros((n, n))
    a = th[:order]
    b = th[order:2 * order]
    A[0, 0] = a[0]
    if order == 2:
        A[0, 1] = a[1]
    A[1, 0] = 1.0
    B = np.zeros((n, 1))
    for i, bi in enumerate(b):  # q_{k+1} uses r_{k+1-d-i} = r_{k-m}, m = d + i - 1
        m = d + i - 1
        if m == 0:
            B[0, 0] += bi
        else:
            A[0, 2 + m - 1] += bi  # r_{k-m} sits at index 2 + m - 1
    for i in range(1, dmax + 1):
        A[2 + i, 2 + i - 1] = 1.0  # shift register
    B[2, 0] = 1.0
    return A, B


def lmi_alpha(As, B, solver: str = "CLARABEL", with_gain: bool = True):
    """Smallest alpha for which a common quadratic Lyapunov function exists over all vertices, with a common
    backup gain K (``with_gain``) or with K = 0 (the firmware loop alone). Bisection; only solver status
    "optimal" counts as feasible (inaccurate or failed solves count as infeasible). X is normalized
    (I <= X <= 1e4 I): the LMI is homogeneous in (X, Y)."""
    try:
        import cvxpy as cp
    except ImportError:
        return np.nan
    n = As[0].shape[0]

    def feasible(alpha):
        X = cp.Variable((n, n), symmetric=True)
        Y = cp.Variable((1, n))
        cons = [X >> np.eye(n), X << 1e4 * np.eye(n)]
        for A in As:
            AX = A @ X + (B @ Y if with_gain else 0)
            M = cp.bmat([[alpha**2 * X, AX.T], [AX, X]])
            cons.append((M + M.T) / 2 >> 1e-6 * np.eye(2 * n))
        p = cp.Problem(cp.Minimize(0), cons)
        try:
            p.solve(solver=solver)
        except Exception:  # noqa: BLE001 - a failed solve is treated as infeasible
            return False
        return p.status == "optimal"

    lo, hi = 0.0, 0.999
    if not feasible(hi):
        return np.nan
    for _ in range(12):
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--delays", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--no-lmi", action="store_true")
    ap.add_argument("--solver", default="CLARABEL", help="cvxpy SDP solver: CLARABEL (default), MOSEK, SCS")
    args = ap.parse_args()
    cfg = load_config(args.config, [])
    df = load(cfg)
    seg = pd.read_csv(resolve_path("docs/segmentation_cycles.csv")).set_index("episode")
    seg = seg[~seg.aborted_before]
    split = json.loads(resolve_path("configs/act_split.json").read_text())
    tr, va = segments(df, seg, split["train"]), segments(df, seg, split["test"])
    lift_all = np.concatenate([s["S"][:, 1] for s in tr])
    edges = np.percentile(lift_all, [100 / 3, 200 / 3])
    post_names = ["low lift", "mid lift", "high lift"]

    def runs(records, j, cond=None):
        """(q, r) runs for joint j; with cond=(posture bin, held) only the samples of that condition."""
        out = []
        for s in records:
            q, r = s["S"][:, j], s["A"][:, j]
            if cond is None:
                out.append((q, r))
                continue
            pb = np.digitize(s["S"][:, 1], edges)
            m = (pb == cond[0]) & (s["held"] == cond[1])
            idx = np.flatnonzero(m)
            if not len(idx):
                continue
            for part in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(part) >= 45:
                    out.append((q[part], r[part]))
        return out

    res, models, fig_data = {}, {}, None
    for j, name in enumerate(JOINTS):
        cands = []
        for order in (1, 2):
            for d in args.delays:
                th = fit(runs(tr, j), d, order)
                fits = []
                for q, r in runs(va, j):
                    qh, n0 = simulate(th, q, r, d, order)
                    fits.append(fit_pct(q, qh, n0))
                cands.append((float(np.nanmedian(fits)), order, d, th))
        f_best = max(c[0] for c in cands)
        d_best_fit = max(cands, key=lambda c: c[0])[2]
        ambiguous = sorted({c[2] for c in cands if c[0] >= f_best - 1.5})
        # within 1 point of the best: the larger delay (conservative for a filter), then the lower order
        best = max((c for c in cands if c[0] >= f_best - 1.0), key=lambda c: (c[2], -c[1]))
        f, order, d, th = best
        a = th[:order]
        poles = np.roots(np.r_[1.0, -a]) if order == 2 else np.array([a[0]])
        gain = float(np.sum(th[order:2 * order]) / (1 - np.sum(a)))
        resid = np.concatenate([one_step_residual(th, q, r, d, order) for q, r in runs(va, j)])
        res[name] = dict(order=order, d=d, delay_ms=round(1000 * d * DT), fit_median=round(f, 1), d_best_fit=d_best_fit,
                         d_within_1p5=ambiguous,
                         dc_gain=round(gain, 3), poles=[complex(p) for p in poles],
                         w_p99=float(np.percentile(np.abs(resid), 99)), w_max=float(np.abs(resid).max()))
        models[name] = (th, d, order)
        if name == "elbow_flex":
            q, r = max(runs(va, j), key=lambda x: np.ptp(x[1]))
            qh, n0 = simulate(th, q, r, d, order)
            fig_data = (q, r, qh, n0, name, f)

    # condition grid: posture tercile x payload, per joint; polytope + bound + LMI
    grid = {}
    for j, name in enumerate(JOINTS):
        _, d0, order = models[name]
        cells, As, ws = [], [], []
        for pb in range(3):
            for held in (False, True):
                rt, rv = runs(tr, j, (pb, held)), runs(va, j, (pb, held))
                if len(rt) < 3 or len(rv) < 1:
                    cells.append(dict(posture=post_names[pb], held=held, n_train=len(rt), n_val=len(rv)))
                    continue
                th = fit(rt, d0, order)
                fits = [fit_pct(q, *simulate(th, q, r, d0, order)) for q, r in rv]
                resid = np.concatenate([one_step_residual(th, q, r, d0, order) for q, r in rv])
                A, B = companion(th, d0, order, max(args.delays))
                As.append(A)
                ws.append(np.abs(resid))
                cells.append(dict(posture=post_names[pb], held=held, n_train=len(rt), n_val=len(rv),
                                  fit=round(float(np.nanmedian(fits)), 1),
                                  rho_max=round(float(max(abs(np.linalg.eigvals(A)))), 4)))
        w = np.concatenate(ws) if ws else np.zeros(1)
        alpha = np.nan if args.no_lmi else lmi_alpha(As, B, args.solver)
        alpha0 = np.nan if args.no_lmi else lmi_alpha(As, B, args.solver, with_gain=False)
        grid[name] = dict(cells=cells, n_vertices=len(As), w_p99=float(np.percentile(w, 99)), w_max=float(w.max()),
                          alpha_min=float(alpha), alpha_no_gain=float(alpha0), open_loop_rho_max=float(max(max(abs(np.linalg.eigvals(A))) for A in As)))
        print(name, res[name]["d"], res[name]["fit_median"], grid[name]["n_vertices"], grid[name]["alpha_min"],
              grid[name]["alpha_no_gain"], flush=True)

    out = dict(edges_shoulder_lift_deg=[float(x) for x in edges], joints=res, grid=grid,
               n_train_episodes=len(tr), n_val_episodes=len(va))
    for v in out["joints"].values():
        v["poles"] = [[round(p.real, 4), round(p.imag, 4)] for p in v["poles"]]
    resolve_path("docs/teleop_identification.json").write_text(json.dumps(out, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q, r, qh, n0, name, f = fig_data
    t = np.arange(len(q)) * DT
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    ax.plot(t, r, color="0.6", lw=1, label="leader command $q^{ref}$")
    ax.plot(t, q, color="k", lw=1.4, label="measured $q$")
    ax.plot(t[n0:], qh[n0:], "--", color="C3", lw=1.2, label="ARX, free run")
    ax.set_xlabel("time [s]")
    ax.set_ylabel(f"{name} [deg]")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(resolve_path("docs/figures/teleop_ident_validation.png"), dpi=200)

    L = ["# Plant seen by the policy, identified from teleoperation data (dataset3)\n",
         "_Generated by `scripts/teleop_identification.py`. Input: leader command (`action`, what ACT learns); output: "
         f"follower measured position (`observation.state`); 30 Hz; estimation on {len(tr)} training episodes, free-run "
         f"validation on {len(va)} held-out episodes (`configs/act_split.json`), active part of each episode only._\n",
         "## Per joint (all conditions pooled)\n",
         "| joint | model | delay d [samples] | delay [ms] | validation FIT (median) | best-FIT d | d within 1.5 FIT points | DC gain | poles | w̄ p99 [deg] | max [deg] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in res.items():
        poles = ", ".join(f"{p[0]:.3f}{'' if abs(p[1]) < 1e-4 else f'{p[1]:+.3f}j'}" for p in v["poles"])
        L.append(f"| {n} | ARX({v['order']},{v['order']},d) | {v['d']} | {v['delay_ms']} | {v['fit_median']:.1f} % | "
                 f"{v['d_best_fit']} | {', '.join(map(str, v['d_within_1p5']))} | "
                 f"{v['dc_gain']:.3f} | {poles} | {v['w_p99']:.2f} | {v['w_max']:.2f} |")
    L += ["", "**The delay is not identifiable from these data.** Delays within 1.5 FIT points of the best trade off "
          "against the pole: the slow, smooth operator motion cannot separate a pure delay from a first-order lag. "
          "The table keeps the conservative choice (the largest delay within 1 point, an upper bound for a filter); "
          f"the best-FIT delay is {', '.join(sorted({str(v['d_best_fit']) for v in res.values()}))} period(s) "
          "depending on the joint. A designed excitation (multisine, steps) is needed to pin it down.", "", f"## Condition grid: posture (shoulder lift terciles, edges {edges[0]:.0f}° / {edges[1]:.0f}°) × payload "
          "(cube held or not)\n",
          "| joint | cells identified | FIT per cell (median, %) | w̄ p99 [deg] | max | spectral radius (max) | α, K = 0 | α_min, backup K |",
          "|---|---|---|---|---|---|---|---|"]
    for n, g in grid.items():
        fits = ", ".join(f"{c['posture']}/{'held' if c['held'] else 'empty'}: {c['fit']:.0f}" for c in g["cells"] if "fit" in c)
        L.append(f"| {n} | {g['n_vertices']} of 6 | {fits} | {g['w_p99']:.2f} | {g['w_max']:.2f} | "
                 f"{g['open_loop_rho_max']:.3f} | {g['alpha_no_gain']:.3f} | {g['alpha_min']:.3f} |")
    L += ["", "α: smallest decay rate with a common quadratic Lyapunov function over the cells of the grid (bisection, "
          f"{args.solver}); with K = 0 it certifies the firmware loop alone, with a backup K it is the LMI of the identification "
          "paper (LSDC-FISICC/SO101-ARM-Papers, private). A Schur-stable vertex set does not imply a common Lyapunov function: α with K = 0 can exceed the "
          "largest spectral radius.\n",
          "![](figures/teleop_ident_validation.png)\n", "## Limits\n",
          "- Operator excitation, not a designed multisine: the band and amplitude are those of the task, and the "
          "condition grid is whatever the operator visited (posture terciles; the payload is one 4 cm cube, mass not measured).",
          "- Timestamps are nominal (exactly 1/30 s): no latency or jitter can be measured from the dataset; the delay "
          "here includes LeRobot's read-then-write ordering within a 30 Hz cycle.",
          "- The gripper is excluded: with a cube between the jaws its output saturates on contact (measured ~20 for "
          "a command of ~1), a nonlinearity no ARX model captures."]
    text = "\n".join(L) + "\n"
    resolve_path("docs/teleop_identification.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
