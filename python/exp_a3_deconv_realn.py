"""Recovery validation of the deconvolution in the REAL GoEmotions operating regime,
checking that the conservative-end headline is not an artifact of the deconvolution.

The existing synthetic recovery (test_v2 [B]) validates eps recovery at n=3 but
only separates the H-tilde noise-removal effect from finite-sample plug-in bias at
n=15. Here we check whether the effect survives at the REAL n_i distribution
(n in {2..5}, mean ~3.41 full / ~2.08 A-side). Here we synthesise data whose
  * signal p_true ~ the mixture-EB prior fitted on REAL GoEmotions L2 counts
  * n_i ~ REAL empirical GoEmotions n distribution (full or A-side)
  * eps_a chosen to hit the REAL mean noise level (full ~0.20 / ab ~0.25)
  * K=7, nu = group-size-proportional L2 noise distribution
and measure, with eps_a KNOWN:
  (1) eps recovery MAE / corr / mean,
  (2) H-tilde bias vs true H  compared to raw plug-in H bias,
  (3) plug-in ceiling (1-max p) bias, deconv vs raw vs true Bayes error,
to decide whether at n<=5 the noise-removal effect SEPARATES from finite-sample
bias. If it does not separate, the deconv x plug-in conservative end (and hence
the 38% headline) is positioned as a CONSERVATIVE LOWER BOUND, which the sign of
the ceiling bias (C_deconv <= C_true => R is an under-estimate) makes precise.

Read-only on data; writes results/e_deconv_realn_recovery.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from deconvolution import deconvolve
from mixture_eb import fit_dm_mixture
from v2_common import (RESULTS_DIR, annotation_records, attach_side,
                       load_ab_split, load_annotations, side_mask, L2_NU)

SEED = 20260723
K = 7
N_ANNOT = 82


def _mean_H(p):
    p = np.clip(p, 1e-12, 1.0)
    return float((-(p * np.log2(p)).sum(axis=1)).mean())


def _plugin_H(counts):
    n = counts.sum(axis=1, keepdims=True)
    p = counts / np.maximum(n, 1e-12)
    return _mean_H(p)


def _plugin_ceiling(counts):
    n = counts.sum(axis=1, keepdims=True)
    p = counts / np.maximum(n, 1e-12)
    return float((1.0 - p.max(axis=1)).mean())


def _true_ceiling(p_true):
    return float((1.0 - p_true.max(axis=1)).mean())


def sample_ptrue(mixfit, M, rng):
    """Sample p_i from the fitted mixture-EB prior (realistic consensus/split)."""
    w = np.asarray(mixfit["w"], dtype=float)
    w = w / w.sum()
    comp = rng.choice(len(w), size=M, p=w)
    P = np.empty((M, K))
    for s in range(len(w)):
        m = comp == s
        if m.any():
            P[m] = rng.dirichlet(mixfit["alpha"][s], size=int(m.sum()))
    return P


def gen_data(p_true, n_i, eps_true, nu, rng):
    """Generate annotation records: annotator a noisy w.p. eps_a (y~nu) else y~p_i."""
    M = p_true.shape[0]
    rec_i, rec_a, rec_y = [], [], []
    for i in range(M):
        for _ in range(int(n_i[i])):
            a = rng.integers(0, N_ANNOT)
            if rng.random() < eps_true[a]:
                y = rng.choice(K, p=nu)
            else:
                y = rng.choice(K, p=p_true[i])
            rec_i.append(i); rec_a.append(a); rec_y.append(y)
    rec_i = np.array(rec_i); rec_a = np.array(rec_a); rec_y = np.array(rec_y)
    counts = np.zeros((M, K))
    np.add.at(counts, (rec_i, rec_y), 1.0)
    records = {"rec_i": rec_i, "rec_a": rec_a, "rec_y": rec_y, "counts": counts,
               "n_i": counts.sum(axis=1), "K": K, "nu": nu,
               "n_annotators": N_ANNOT, "example_ids": np.arange(M),
               "annotator_ids": np.arange(N_ANNOT)}
    return records


def make_eps(rng, target_mean, cap=0.5):
    """Per-annotator eps ~ scaled Uniform hitting the target mean (0<=eps<=cap)."""
    raw = rng.uniform(0.0, 1.0, N_ANNOT)
    eps = raw * (2.0 * target_mean)
    return np.clip(eps, 0.0, cap)


def run_setting(name, n_sampler, eps_mean, mixfit, nu, M, seed, out_rows):
    rng = np.random.default_rng(seed)
    p_true = sample_ptrue(mixfit, M, rng)
    n_i = n_sampler(rng, M)
    eps_true = make_eps(rng, eps_mean)
    rec = gen_data(p_true, n_i, eps_true, nu, rng)

    dec = deconvolve(rec, mixfit, estimate_eps=True)
    eps_hat = dec["eps"]
    mae = float(np.abs(eps_hat - eps_true).mean())
    corr = float(np.corrcoef(eps_hat, eps_true)[0, 1])

    trueH = _mean_H(p_true)
    rawH = _plugin_H(rec["counts"])
    decH = _plugin_H(dec["ctilde"])
    raw_bias_H = rawH - trueH
    dec_bias_H = decH - trueH

    trueC = _true_ceiling(p_true)
    rawC = _plugin_ceiling(rec["counts"])
    p_dec = dec["ctilde"] / np.maximum(dec["ctilde"].sum(1, keepdims=True), 1e-12)
    decC = float((1.0 - p_dec.max(axis=1)).mean())
    raw_bias_C = rawC - trueC
    dec_bias_C = decC - trueC

    separates_H = abs(dec_bias_H) < abs(raw_bias_H)
    mean_n = float(n_i.mean())
    out_rows.append(dict(
        setting=name, M=int(M), mean_n=mean_n, eps_true_mean=float(eps_true.mean()),
        eps_hat_mean=float(eps_hat.mean()), eps_MAE=mae, eps_corr=corr,
        trueH=trueH, rawH=rawH, decH=decH,
        raw_bias_H=raw_bias_H, dec_bias_H=dec_bias_H,
        H_separates=bool(separates_H),
        trueC=trueC, rawC=rawC, decC=decC,
        raw_bias_C=raw_bias_C, dec_bias_C=dec_bias_C,
        converged=bool(dec["converged"]), n_iter=int(dec["n_iter"])))
    print("\n[%s]  mean_n=%.2f  eps_true=%.3f" % (name, mean_n, eps_true.mean()))
    print("  eps recovery : MAE=%.4f corr=%.3f  hat_mean=%.3f (true %.3f)"
          % (mae, corr, eps_hat.mean(), eps_true.mean()))
    print("  H bias vs true: raw=%+.4f  deconv=%+.4f  -> %s"
          % (raw_bias_H, dec_bias_H,
             "SEPARATES (|deconv|<|raw|)" if separates_H else
             "NOT separated (finite-sample bias dominates)"))
    print("  ceiling(1-maxp): true=%.4f raw=%.4f deconv=%.4f  bias raw=%+.4f dec=%+.4f"
          % (trueC, rawC, decC, raw_bias_C, dec_bias_C))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)

    recFull = annotation_records(dfs[side_mask(dfs, "all")], "L2")
    nFull = recFull["n_i"]; nFull = nFull[nFull >= 2].astype(int)
    recA = annotation_records(dfs[side_mask(dfs, "A")], "L2")
    nA = recA["n_i"]; nA = nA[nA >= 2].astype(int)
    print("[real n] full mean=%.3f (n>=2)  A-side mean=%.3f (n>=2)"
          % (nFull.mean(), nA.mean()))

    counts_real = recFull["counts"]
    counts_real = counts_real[counts_real.sum(1) >= 2]
    mixfit = fit_dm_mixture(counts_real, K, S=K + 1, seed=SEED)
    print("[prior] fitted mixture on real L2 counts: S=%d  taus=%s"
          % (len(mixfit["w"]), ["%.2f" % a.sum() for a in mixfit["alpha"]]))

    nu = L2_NU
    M = 20000
    out_rows = []

    def samp_full(rng, m):
        return rng.choice(nFull, size=m)

    def samp_A(rng, m):
        return rng.choice(nA, size=m)

    def samp_n(nn):
        return lambda rng, m: np.full(m, nn)

    run_setting("real_n_full_eps0.20", samp_full, 0.20, mixfit, nu, M, SEED + 1, out_rows)
    run_setting("real_n_Aside_eps0.25", samp_A, 0.25, mixfit, nu, M, SEED + 2, out_rows)
    run_setting("real_n_full_eps0.10", samp_full, 0.10, mixfit, nu, M, SEED + 3, out_rows)
    run_setting("real_n_full_eps0.30", samp_full, 0.30, mixfit, nu, M, SEED + 4, out_rows)
    run_setting("fixed_n3_eps0.20", samp_n(3), 0.20, mixfit, nu, M, SEED + 5, out_rows)
    run_setting("fixed_n5_eps0.20", samp_n(5), 0.20, mixfit, nu, M, SEED + 6, out_rows)
    run_setting("fixed_n15_eps0.20", samp_n(15), 0.20, mixfit, nu, M, SEED + 7, out_rows)

    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e_deconv_realn_recovery.csv")
    out.to_csv(path, index=False)

    real_rows = out[out.setting.str.startswith("real_n")]
    any_sep = bool(real_rows["H_separates"].any())
    dec_below_true = bool((real_rows["dec_bias_C"] < 0).all())
    print("\n" + "=" * 78)
    print("VERDICT (real-n regimes):")
    print("  H noise-removal separates from finite-sample bias at real n<=5 ? %s"
          % ("YES" if any_sep else "NO"))
    print("  deconv plug-in ceiling <= true Bayes error at real n ? %s"
          % ("YES (C_deconv is a conservative under-estimate -> R is a LOWER "
             "bound -> 38%% headline is a conservative lower bound)" if dec_below_true
             else "NO"))
    print("[written] %s  (%d rows)" % (os.path.abspath(path), len(out)))


if __name__ == "__main__":
    main()
