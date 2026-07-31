"""Step 5: E1' integrated ceiling estimation.

Granularities L1 (K=4) / L2 (K=7), protocol P1 (exact Bayes error). For each
(track, granularity) the integrated table reports ceiling and H(Y|X) for
  {plug-in, mixture-EB, NSB} x {raw, deconvolved}
with instance-bootstrap 95% CIs. Two tracks:
  - full-annotation  : all annotators (headline estimate).
  - A/B              : side-A counts only (basis for the E2 A/B decomposition).
The order-reversal diagnostic (plug-in <= EB <= NSB) that failed at L1 in E1 is
re-checked (not enforced). The mixture-EB S selection is reported; if S=K+1 does
not beat S=1 on held-out marginal likelihood the EB point is the single
Dirichlet (claim (f)). eps is deconvolved at L2 and reused for L1 with L1's nu.

DEVIATION (documented): the bootstrap resamples instances over the precomputed
per-instance ceiling values (systematic prior fit and deconvolution held fixed),
rather than re-fitting the whole pipeline in each replicate. This captures the
dominant instance-sampling variance at tractable cost (mixture-EB + deconvolution
refit x1000 is prohibitive); the systematic bracket [plug-in, NSB] already spans
the estimator-choice uncertainty separately.

Read-only on data; writes results/e1prime_ceiling.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from deconvolution import deconvolve
from estimators import H_nsb, H_plugin, nsb_posterior_maxp
from mixture_eb import eb_mixture_posterior, fit_dm_mixture, select_S
from v2_common import (RESULTS_DIR, annotation_records, attach_side,
                       load_ab_split, load_annotations, side_mask)

SEED = 20260723
S_DRAW = 500


def _plugin_row(c):
    n = c.sum()
    p = c[c > 0] / n
    H = float(-(p * np.log2(p)).sum())
    ceil = float(1.0 - (c / n).max())
    return H, ceil


def estimator_ceilings(counts, K, mixfit, seed, dedup=True):
    """Per-instance H and Bayes-error ceiling for plug-in / mixEB / NSB.

    dedup=True caches identical integer count rows (raw path). For fractional
    (deconvolved) counts pass dedup=False.
    """
    M = counts.shape[0]
    rng = np.random.default_rng(seed)
    H = {e: np.empty(M) for e in ("pl", "eb", "ns")}
    C = {e: np.empty(M) for e in ("pl", "eb", "ns")}
    cache = {}
    for i in range(M):
        c = counts[i]
        key = tuple(np.round(c, 6)) if dedup else None
        if dedup and key in cache:
            vals = cache[key]
        else:
            H_pl, C_pl = _plugin_row(c)
            H_eb, C_eb = eb_mixture_posterior(c, mixfit, S_draw=S_DRAW, rng=rng)
            H_ns = H_nsb(c)
            C_ns = 1.0 - nsb_posterior_maxp(c, S=S_DRAW, rng=rng)
            vals = (H_pl, C_pl, H_eb, C_eb, H_ns, C_ns)
            if dedup:
                cache[key] = vals
        H["pl"][i], C["pl"][i], H["eb"][i], C["eb"][i], H["ns"][i], C["ns"][i] = vals
    return H, C


def bootstrap_ci(values, B, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    M = len(values)
    means = np.array([values[rng.integers(0, M, M)].mean() for _ in range(B)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def run_track(dfs, track, out_rows):
    side = "all" if track == "full" else "A"
    sub = dfs[side_mask(dfs, side)]

    ids_all = np.unique(sub["id"].values)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(ids_all.size)
    fit_ids = set(ids_all[perm[: ids_all.size // 2]].tolist())

    eps_by_rater = None
    for gran in ("L2", "L1"):
        rec = annotation_records(sub, gran)
        K = rec["K"]
        counts = rec["counts"]
        ex_ids = rec["example_ids"]
        fit_mask = np.array([e in fit_ids for e in ex_ids])
        rep_mask = ~fit_mask
        counts_fit = counts[fit_mask]
        counts_rep = counts[rep_mask]

        sel = select_S(counts_fit, K, seed=SEED)
        S_use = sel["chosen_S"]
        mixfit = fit_dm_mixture(counts_fit, K, S=S_use, seed=SEED)
        tau_report = [float(a.sum()) for a in mixfit["alpha"]]

        Hr, Cr = estimator_ceilings(counts_rep, K, mixfit, SEED + 1, dedup=True)

        if gran == "L2":
            dec = deconvolve(rec, mixfit, estimate_eps=True)
            eps_by_rater = dict(zip(rec["annotator_ids"].tolist(),
                                    dec["eps"].tolist()))
            eps_diag = (float(dec["eps"].mean()), float(np.median(dec["eps"])),
                        float(dec["eps"].max()), dec["converged"], dec["n_iter"])
        else:
            eps_vec = np.array([eps_by_rater.get(r, np.mean(list(eps_by_rater.values())))
                                for r in rec["annotator_ids"]])
            dec = deconvolve(rec, mixfit, estimate_eps=False, eps_fixed=eps_vec)
            eps_diag = (float(eps_vec.mean()), float(np.median(eps_vec)),
                        float(eps_vec.max()), True, 0)
        ctilde = dec["ctilde"]
        ctilde_rep = ctilde[rep_mask]
        Hd, Cd = estimator_ceilings(ctilde_rep, K, mixfit, SEED + 2, dedup=False)

        def agg(C, H, tag, B):
            row = dict(track=track, granularity=gran, K=K, deconv=(tag == "deconv"),
                       n_report=int(rep_mask.sum()), S_chosen=S_use,
                       heldout_ll_S1=sel["heldout_ll_S1"],
                       heldout_ll_SK=sel["heldout_ll_SK"],
                       eps_mean=eps_diag[0], eps_max=eps_diag[2])
            for e, name in (("pl", "plugin"), ("eb", "mixEB"), ("ns", "nsb")):
                cm = float(C[e].mean())
                lo, hi = bootstrap_ci(C[e], B, SEED + 7)
                row[f"ceil_{name}"] = cm
                row[f"ceil_{name}_lo"] = lo
                row[f"ceil_{name}_hi"] = hi
                row[f"H_{name}"] = float(H[e].mean())
            out_rows.append(row)
            return row

        row_raw = agg(Cr, Hr, "raw", 1000)
        row_dec = agg(Cd, Hd, "deconv", 200)

        print(f"\n{'='*78}\n[{track}]  {gran}  (K={K})   report N={int(rep_mask.sum()):,}"
              f"   fit N={int(fit_mask.sum()):,}\n{'='*78}")
        print(f"  mixEB S selection: heldout logML  S=1={sel['heldout_ll_S1']:.4f}  "
              f"S={K+1}={sel['heldout_ll_SK']:.4f}  -> chosen S={S_use}  "
              f"(effective components tau={['%.2f'%t for t in tau_report]})")
        print(f"  deconvolution eps: mean={eps_diag[0]:.4f} median={eps_diag[1]:.4f} "
              f"max={eps_diag[2]:.4f} converged={eps_diag[3]} iters={eps_diag[4]}")
        print(f"  ceiling (P1 Bayes error), instance-mean [95% CI]:")
        for name in ("plugin", "mixEB", "nsb"):
            print(f"    {name:<7} raw    {row_raw['ceil_'+name]:.4f} "
                  f"[{row_raw['ceil_'+name+'_lo']:.4f},{row_raw['ceil_'+name+'_hi']:.4f}]"
                  f"    deconv {row_dec['ceil_'+name]:.4f} "
                  f"[{row_dec['ceil_'+name+'_lo']:.4f},{row_dec['ceil_'+name+'_hi']:.4f}]"
                  f"    H_raw={row_raw['H_'+name]:.4f}")
        pl, eb, ns = row_raw["ceil_plugin"], row_raw["ceil_mixEB"], row_raw["ceil_nsb"]
        ok = pl <= eb <= ns
        print(f"  order plug-in<=EB<=NSB (raw): {pl:.4f} <= {eb:.4f} <= {ns:.4f}  "
              f"-> {'RESTORED/OK' if ok else 'STILL REVERSED (EB demoted to reference)'}")
        print(f"  systematic bracket [plug-in, NSB]  raw=[{pl:.4f},{ns:.4f}]  "
              f"deconv=[{row_dec['ceil_plugin']:.4f},{row_dec['ceil_nsb']:.4f}]")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    print(f"[load] {len(df):,} annotation rows (NaN-emotion rows dropped in loader)")
    out_rows = []
    run_track(dfs, "full", out_rows)
    run_track(dfs, "ab", out_rows)
    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e1prime_ceiling.csv")
    out.to_csv(path, index=False)
    print(f"\n[written] {os.path.abspath(path)}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
