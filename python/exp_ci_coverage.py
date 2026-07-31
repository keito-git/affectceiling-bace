"""Robustness experiment E-COV: empirical coverage of the 95% bootstrap CI.

This is a coverage simulation for the ceiling confidence intervals. On SYNTHETIC
data with a KNOWN ground-truth label distribution the
dataset-level ceiling C_true = mean_i (1 - max_y p_i(y)) is exactly computable
(exact Bayes error). We then draw finite annotations (n in {3,5}, matching the
GoEmotions regime, mean n_i=3.41) and run the SAME estimator + bootstrap
pipeline used in the paper: the per-instance plug-in / mixture-EB / NSB ceilings
(run_e1prime.estimator_ceilings) plus the instance-bootstrap 95% CI
(run_e1prime.bootstrap_ci, B=1000). Over M_sim independent synthetic datasets we
measure the empirical coverage: the fraction of datasets whose 95% CI contains
C_true, together with the mean CI width and the mean bias (point - C_true).

Generative prior (controlled, fully specified so C_true is reproducible):
    p_i ~ w_sharp * Dir(a0 * m_g + boost * e_d),   d ~ Categorical(m_g)   [sharp]
        + (1 - w_sharp) * Dir(tau_split * m_g)                            [split]
with K=7 (Ekman-like), a skewed base measure m_g (neutral-heavy, mimicking the
GoEmotions L2 marginal). This is an anchored sharp/split mixture of the same
FAMILY that the mixture-EB estimator assumes; C_true is estimated to negligible
MC error from N_TRUE=2,000,000 prior draws and treated as the fixed ground truth.

Honest reading: the plug-in ceiling uses 1 - max_y hat p_y; with few annotations
the empirical max is inflated, so the plug-in ceiling is NEGATIVELY biased and is
expected to UNDER-cover. The bias-corrected mixture-EB / NSB estimators are
expected to reduce that bias and improve coverage. Whatever the run returns is
reported as-is; under-coverage is itself the finding.

The estimand for R = C / Err with Err held at a fixed constant is R_true =
C_true / Err and the CI is the C-interval divided by the same constant, so the R
coverage is identical to the C coverage by construction; we therefore report the
C coverage.

CPU-only. numpy/scipy/pandas only. Read-only w.r.t. all existing files; writes
results/e_ci_coverage.csv only.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
RESULTS_DIR = os.path.join(HERE, "..", "results")

from run_e1prime import estimator_ceilings, bootstrap_ci
from mixture_eb import fit_dm_mixture, select_S

SEED = 20260729
K = 7
M_INST = 2000
N_VALUES = (3, 5)
M_SIM = 100
B_BOOT = 1000
N_TRUE = 2_000_000

M_G = np.array([0.10, 0.05, 0.05, 0.20, 0.10, 0.10, 0.40])
M_G = M_G / M_G.sum()
W_SHARP = 0.50
A0_SHARP = 0.30
BOOST_SHARP = 2.5
TAU_SPLIT = 3.0


def draw_p(n, rng):
    """Draw n label distributions p_i (n, K) from the anchored sharp/split prior."""
    is_sharp = rng.random(n) < W_SHARP
    p = np.empty((n, K))
    n_sharp = int(is_sharp.sum())
    if n_sharp:
        d = rng.choice(K, size=n_sharp, p=M_G)
        alpha = A0_SHARP * M_G[None, :] + BOOST_SHARP * np.eye(K)[d]
        g = rng.standard_gamma(alpha)
        p[is_sharp] = g / g.sum(axis=1, keepdims=True)
    n_split = n - n_sharp
    if n_split:
        g = rng.standard_gamma(np.broadcast_to(TAU_SPLIT * M_G, (n_split, K)))
        p[~is_sharp] = g / g.sum(axis=1, keepdims=True)
    return p


def draw_counts(p, n_ann, rng):
    """Multinomial(n_ann, p_i) annotation counts (M, K)."""
    M = p.shape[0]
    counts = np.empty((M, K))
    for i in range(M):
        counts[i] = rng.multinomial(n_ann, p[i])
    return counts


def ground_truth_ceiling(rng):
    """C_true = E[1 - max_y p_y] under G, pinned by a large MC draw."""
    tot = 0.0
    tot_sq = 0.0
    done = 0
    batch = 200_000
    while done < N_TRUE:
        b = min(batch, N_TRUE - done)
        p = draw_p(b, rng)
        v = 1.0 - p.max(axis=1)
        tot += v.sum()
        tot_sq += (v * v).sum()
        done += b
    mean = tot / N_TRUE
    var = tot_sq / N_TRUE - mean * mean
    se = np.sqrt(var / N_TRUE)
    return float(mean), float(se)


def run_for_n(n_ann, c_true, master_rng):
    """M_SIM replicates: returns per-estimator coverage / width / bias arrays."""
    ests = ("plugin", "mixEB", "nsb")
    key = {"plugin": "pl", "mixEB": "eb", "nsb": "ns"}
    hit = {e: 0 for e in ests}
    below = {e: 0 for e in ests}
    above = {e: 0 for e in ests}
    width = {e: [] for e in ests}
    point = {e: [] for e in ests}
    for rep in range(M_SIM):
        seed_rep = int(master_rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(seed_rep)
        p = draw_p(M_INST, rng)
        counts = draw_counts(p, n_ann, rng)
        perm = rng.permutation(M_INST)
        fit_idx = perm[: M_INST // 2]
        rep_idx = perm[M_INST // 2 :]
        counts_fit = counts[fit_idx]
        counts_rep = counts[rep_idx]
        sel = select_S(counts_fit, K, seed=seed_rep)
        mixfit = fit_dm_mixture(counts_fit, K, S=sel["chosen_S"], seed=seed_rep)
        _, C = estimator_ceilings(counts_rep, K, mixfit, seed_rep + 1, dedup=True)
        for e in ests:
            vals = C[key[e]]
            pt = float(vals.mean())
            lo, hi = bootstrap_ci(vals, B_BOOT, seed_rep + 7)
            point[e].append(pt)
            width[e].append(hi - lo)
            if lo <= c_true <= hi:
                hit[e] += 1
            elif hi < c_true:
                below[e] += 1
            else:
                above[e] += 1
    rows = []
    for e in ests:
        rows.append(dict(
            n_ann=n_ann, estimator=e, K=K, M_sim=M_SIM, M_inst=M_INST,
            B_boot=B_BOOT, C_true=c_true,
            mean_point=float(np.mean(point[e])),
            mean_bias=float(np.mean(point[e]) - c_true),
            mean_ci_width=float(np.mean(width[e])),
            coverage=hit[e] / M_SIM,
            cover_below=below[e] / M_SIM,
            cover_above=above[e] / M_SIM,
        ))
    return rows


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    gt_rng = np.random.default_rng(SEED)
    c_true, c_se = ground_truth_ceiling(gt_rng)
    print(f"[ground truth] C_true = {c_true:.5f}  (MC se {c_se:.2e}, "
          f"N={N_TRUE:,})  K={K}")
    print(f"[prior] w_sharp={W_SHARP} a0={A0_SHARP} boost={BOOST_SHARP} "
          f"tau_split={TAU_SPLIT}  m_g={np.round(M_G,3).tolist()}")
    master_rng = np.random.default_rng(SEED + 1)
    all_rows = []
    for n_ann in N_VALUES:
        print(f"\n{'='*70}\n[n={n_ann}]  {M_SIM} synthetic datasets x {M_INST} inst"
              f"  (95% nominal)\n{'='*70}")
        rows = run_for_n(n_ann, c_true, master_rng)
        for r in rows:
            print(f"  {r['estimator']:<7} coverage={r['coverage']:.3f}  "
                  f"bias={r['mean_bias']:+.4f}  width={r['mean_ci_width']:.4f}  "
                  f"[below={r['cover_below']:.3f} above={r['cover_above']:.3f}]")
        all_rows.extend(rows)
    out = pd.DataFrame(all_rows)
    path = os.path.join(RESULTS_DIR, "e_ci_coverage.csv")
    out.to_csv(path, index=False)
    print(f"\n[written] {os.path.abspath(path)}  ({len(out)} rows)  "
          f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
