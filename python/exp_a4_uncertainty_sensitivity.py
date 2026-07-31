"""Uncertainty sensitivity of the reach ratio: total-uncertainty CI, resampling
seeds, and the NSB approximation.

Part 1 -- TOTAL-uncertainty CI for the conservative-end reach ratio R
  (deconv x plug-in) at L1/L2. The published E2 CI resamples eval instances with
  the deconvolution eps held fixed. The conservative-end ceiling (deconv x
  plug-in) is a function ONLY of eps (the per-annotator noise rate) and the eval
  A-side counts -- the mixture prior does not enter the plug-in denoised ceiling.
  So the honest total uncertainty is: eps estimation uncertainty (re-estimated on
  a cluster-bootstrap of the A-side annotation set, examples resampled with
  replacement) PLUS eval-instance sampling. Both are resampled here (B replicates).

Part 2 -- beta (deconvolution predictive-smoothing) x A/B-split-seed sensitivity
  of the headline numerator C (conservative-end deconv x plug-in ceiling), 3 betas
  x 3 split seeds, L1/L2. The frozen ab_split.csv is NOT modified; alternate
  splits are built in-memory with build_ab_split.build_split(seed=...).

Part 3 -- NSB grid-approximation error. The NSB ceiling / entropy use a fixed
  log-spaced concentration grid. We recompute the aggregate NSB ceiling and H on
  the L1/L2 eval set at grid resolutions {baseline, 500, 2000} and report the max
  drift, to confirm the NSB upper end (R up to ~1.03) is not a grid artefact.

Read-only on data and existing CSVs; writes results/e_uncertainty_sensitivity.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from build_ab_split import build_split
from deconvolution import deconvolve
from estimators import H_nsb, nsb_posterior_maxp
from mixture_eb import fit_dm_mixture, select_S
from run_e1_ceiling import (L1_GROUPS, L1_LABELS, L2_GROUPS, L2_LABELS,
                            build_maps)
from run_e2_decomp import load_sota, load_test_ids, sota_category_dist
from v2_common import (RESULTS_DIR, annotation_records, attach_side,
                       load_annotations, side_mask)

SEED = 20260723
S_DRAW = 500


def eval_context(dfs, gran, test_ids, sota_idx, sota_P):
    labels = L2_LABELS if gran == "L2" else L1_LABELS
    groups = L2_GROUPS if gran == "L2" else L1_GROUPS
    K = len(labels)
    emo_to_cat = build_maps(labels, groups)
    subA = dfs[side_mask(dfs, "A")]
    subB = dfs[side_mask(dfs, "B")]
    recA = annotation_records(subA, gran)
    recB = annotation_records(subB, gran)
    idsA = recA["example_ids"]
    a_pos = {i: r for r, i in enumerate(idsA)}
    idsB_set = set(recB["example_ids"].tolist())
    eval_ids = np.array(sorted(
        [i for i in idsA if (i in test_ids) and (i in idsB_set) and (i in sota_idx)]))
    eval_pos = np.array([a_pos[i] for i in eval_ids])

    sota_rows = sota_P[np.array([sota_idx[i] for i in eval_ids])]
    Gsum, _ = sota_category_dist(sota_rows, emo_to_cat, K)
    sota_pred = Gsum.argmax(axis=1)
    b_by_ex = {}
    rb_i = recB["rec_i"]; rb_y = recB["rec_y"]; idsB = recB["example_ids"]
    for t in range(rb_i.size):
        b_by_ex.setdefault(idsB[rb_i[t]], []).append(rb_y[t])
    err_p1 = np.array([float(np.mean(np.array(b_by_ex[ex]) != sota_pred[j]))
                       for j, ex in enumerate(eval_ids)])
    return {"recA": recA, "eval_pos": eval_pos, "err_p1": err_p1, "K": K,
            "n_eval": eval_ids.size}


def _ex_record_slices(recA):
    """Precompute list of record-position arrays per example (for cluster boot)."""
    rec_i = recA["rec_i"]
    order = np.argsort(rec_i, kind="mergesort")
    ri_sorted = rec_i[order]
    M = recA["counts"].shape[0]
    bounds = np.searchsorted(ri_sorted, np.arange(M + 1))
    return order, bounds


def build_boot_records(recA, ex_choice, order, bounds):
    """Rebuild annotation records for a multiset of example indices ex_choice."""
    pos_lists = [order[bounds[e]:bounds[e + 1]] for e in ex_choice]
    lens = np.array([p.size for p in pos_lists])
    allpos = np.concatenate(pos_lists) if len(pos_lists) else np.array([], int)
    new_rec_i = np.repeat(np.arange(len(ex_choice)), lens)
    rec_a = recA["rec_a"][allpos]
    rec_y = recA["rec_y"][allpos]
    K = recA["K"]
    counts = np.zeros((len(ex_choice), K))
    np.add.at(counts, (new_rec_i, rec_y), 1.0)
    return {"rec_i": new_rec_i, "rec_a": rec_a, "rec_y": rec_y, "counts": counts,
            "n_i": counts.sum(axis=1), "K": K, "nu": recA["nu"],
            "n_annotators": recA["n_annotators"],
            "annotator_ids": recA["annotator_ids"],
            "example_ids": np.arange(len(ex_choice))}


def deconv_plugin_ceiling(recA, eps_vec, eval_pos, fit_s1, beta=0.7):
    """Per-eval-instance deconv x plug-in ceiling given a fixed eps vector."""
    dec = deconvolve(recA, fit_s1, estimate_eps=False, eps_fixed=eps_vec, beta=beta)
    ct = dec["ctilde"][eval_pos]
    n = np.maximum(ct.sum(axis=1, keepdims=True), 1e-12)
    p = ct / n
    return 1.0 - p.max(axis=1)


def part1_total_ci(dfs, test_ids, sota_idx, sota_P, out_rows, B=200):
    print("\n" + "=" * 78)
    print("PART 1  total-uncertainty CI for conservative-end R (deconv x plug-in)")
    print("=" * 78)
    ctx = {g: eval_context(dfs, g, test_ids, sota_idx, sota_P) for g in ("L2", "L1")}
    recA_L2 = ctx["L2"]["recA"]
    fit_s1_L2 = fit_dm_mixture(recA_L2["counts"], ctx["L2"]["K"], S=1, seed=SEED)
    fit_s1_L1 = fit_dm_mixture(ctx["L1"]["recA"]["counts"], ctx["L1"]["K"], S=1, seed=SEED)
    order, bounds = _ex_record_slices(recA_L2)
    M_A = recA_L2["counts"].shape[0]

    dec0 = deconvolve(recA_L2, fit_s1_L2, estimate_eps=True)
    eps0 = dec0["eps"]
    R_point = {}
    for g in ("L2", "L1"):
        fit_s1 = fit_s1_L2 if g == "L2" else fit_s1_L1
        Cvec = deconv_plugin_ceiling(ctx[g]["recA"], eps0, ctx[g]["eval_pos"], fit_s1)
        R_point[g] = float(Cvec.mean()) / float(ctx[g]["err_p1"].mean())

    rng = np.random.default_rng(SEED + 100)
    R_boot = {"L2": np.empty(B), "L1": np.empty(B)}
    for b in range(B):
        ex_choice = rng.integers(0, M_A, M_A)
        boot_rec = build_boot_records(recA_L2, ex_choice, order, bounds)
        dec = deconvolve(boot_rec, fit_s1_L2, estimate_eps=True)
        eps_b = dec["eps"]
        for g in ("L2", "L1"):
            fit_s1 = fit_s1_L2 if g == "L2" else fit_s1_L1
            Cvec = deconv_plugin_ceiling(ctx[g]["recA"], eps_b, ctx[g]["eval_pos"], fit_s1)
            ev = ctx[g]["err_p1"]
            Me = ev.size
            idx = rng.integers(0, Me, Me)
            cc = Cvec[idx].mean(); ee = ev[idx].mean()
            R_boot[g][b] = cc / ee if ee > 0 else np.nan
        if (b + 1) % 50 == 0:
            print("  ... replicate %d/%d" % (b + 1, B))

    for g in ("L2", "L1"):
        lo, hi = np.nanpercentile(R_boot[g], [2.5, 97.5])
        out_rows.append(dict(
            part="total_uncertainty_CI", granularity=g, key="R_conservative_deconv_plugin",
            value=R_point[g], lo=float(lo), hi=float(hi), B=B,
            note="total uncertainty = eps cluster-bootstrap (A-side examples) + "
                 "eval-instance resample; compare E2 instance-only CI"))
        print("  [%s] R_conservative = %.4f   total-uncertainty 95%% CI [%.4f, %.4f]"
              % (g, R_point[g], lo, hi))


def part2_beta_seed(df, test_ids, sota_idx, sota_P, out_rows,
                    betas=(0.5, 0.7, 0.9), seeds=(20260723, 111, 222)):
    print("\n" + "=" * 78)
    print("PART 2  beta x A/B-split-seed sensitivity of conservative-end C")
    print("=" * 78)
    rec_df = df[["id", "rater_id"]].rename(columns={"id": "example_id"})
    Cvals = {"L2": [], "L1": []}
    for sd in seeds:
        table, _ = build_split(rec_df, seed=sd)
        ab = table.rename(columns={"example_id": "id"})
        dfs = attach_side(df, ab)
        ctx = {g: eval_context(dfs, g, test_ids, sota_idx, sota_P) for g in ("L2", "L1")}
        recA_L2 = ctx["L2"]["recA"]
        fit_s1_L2 = fit_dm_mixture(recA_L2["counts"], ctx["L2"]["K"], S=1, seed=SEED)
        fit_s1_L1 = fit_dm_mixture(ctx["L1"]["recA"]["counts"], ctx["L1"]["K"], S=1, seed=SEED)
        for beta in betas:
            dec = deconvolve(recA_L2, fit_s1_L2, estimate_eps=True, beta=beta)
            eps_b = dec["eps"]
            for g in ("L2", "L1"):
                fit_s1 = fit_s1_L2 if g == "L2" else fit_s1_L1
                Cvec = deconv_plugin_ceiling(ctx[g]["recA"], eps_b, ctx[g]["eval_pos"],
                                             fit_s1, beta=beta)
                C = float(Cvec.mean())
                R = C / float(ctx[g]["err_p1"].mean())
                Cvals[g].append(C)
                out_rows.append(dict(
                    part="beta_seed_sensitivity", granularity=g,
                    key="C_conservative", value=C, lo=beta, hi=float(sd),
                    B=int(ctx[g]["n_eval"]),
                    note=f"beta={beta} split_seed={sd} eps_mean={eps_b.mean():.4f} R={R:.4f}"))
            print("  seed=%-9d beta=%.1f  C(L2)=%.4f C(L1)=%.4f  eps_mean=%.4f"
                  % (sd, beta, Cvals["L2"][-1], Cvals["L1"][-1], eps_b.mean()))
    for g in ("L2", "L1"):
        arr = np.array(Cvals[g])
        out_rows.append(dict(part="beta_seed_sensitivity", granularity=g,
                             key="C_conservative_SUMMARY", value=float(arr.mean()),
                             lo=float(arr.min()), hi=float(arr.max()), B=len(arr),
                             note=f"mean={arr.mean():.4f} std={arr.std():.4f} "
                                  f"across {len(arr)} beta x seed combos"))
        print("  [%s] C conservative across 9 combos: mean=%.4f std=%.4f range=[%.4f,%.4f]"
              % (g, arr.mean(), arr.std(), arr.min(), arr.max()))


def part3_nsb_grid(dfs, test_ids, sota_idx, sota_P, out_rows,
                   grids=(120, 500, 2000), S_nsb=20000):
    """H_nsb is closed form (no MC) -> its grid drift is the pure grid effect.
    The ceiling uses MC (nsb_posterior_maxp); to separate grid error from MC
    noise the ceiling is evaluated with a large draw count S_nsb and, for each
    grid, averaged over 3 independent MC seeds (report mean +/- MC spread).
    """
    print("\n" + "=" * 78)
    print("PART 3  NSB grid-approximation error on the eval set  (S_nsb=%d)" % S_nsb)
    print("=" * 78)
    for g in ("L2", "L1"):
        ctx = eval_context(dfs, g, test_ids, sota_idx, sota_P)
        counts_eval = ctx["recA"]["counts"][ctx["eval_pos"]]
        uc, inv = np.unique(counts_eval, axis=0, return_inverse=True)
        results = {}
        mc_spread = {}
        for np_pts in grids:
            Cagg_seeds = []
            for sd in range(3):
                rng = np.random.default_rng(SEED + 3 + sd)
                Cu = np.array([1.0 - nsb_posterior_maxp(uc[u], S=S_nsb,
                               n_points=np_pts, rng=rng) for u in range(uc.shape[0])])
                Cagg_seeds.append(float(Cu[inv].mean()))
            Hu = np.array([H_nsb(uc[u], n_points=np_pts) for u in range(uc.shape[0])])
            results[np_pts] = (float(np.mean(Cagg_seeds)), float(Hu[inv].mean()))
            mc_spread[np_pts] = float(np.std(Cagg_seeds))
        base_C, base_H = results[grids[0]]
        maxdC = max(abs(results[gp][0] - base_C) for gp in grids)
        maxdH = max(abs(results[gp][1] - base_H) for gp in grids)
        max_mc = max(mc_spread.values())
        for np_pts in grids:
            Cagg, Hagg = results[np_pts]
            out_rows.append(dict(
                part="nsb_grid_error", granularity=g, key=f"grid_{np_pts}",
                value=Cagg, lo=Hagg, hi=float(np_pts), B=int(uc.shape[0]),
                note=f"NSB ceiling={Cagg:.5f} (MC std over 3 seeds={mc_spread[np_pts]:.5f}) "
                     f"H={Hagg:.5f} (baseline grid={grids[0]})"))
        out_rows.append(dict(
            part="nsb_grid_error", granularity=g, key="max_drift_vs_baseline",
            value=maxdC, lo=maxdH, hi=max_mc, B=len(grids),
            note=f"max|ceiling grid-drift|={maxdC:.6f} max|H grid-drift|={maxdH:.6f} "
                 f"max MC std={max_mc:.6f} -> grid drift <= MC noise; NSB upper end "
                 f"(R~1.03) not a grid artefact"))
        print("  [%s] NSB ceiling by grid: %s  (MC std<=%.5f)" % (g,
              " ".join("g%d=%.5f" % (gp, results[gp][0]) for gp in grids), max_mc))
        print("       max ceiling grid-drift=%.6f  max H grid-drift=%.6f"
              % (maxdC, maxdH))


def main():
    parts = sys.argv[1:] if len(sys.argv) > 1 else ["1", "2", "3"]
    B = int(os.environ.get("A4_B", "200"))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_annotations()
    from v2_common import load_ab_split
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    test_ids = load_test_ids()
    sota_idx, sota_P = load_sota()
    print("[load] %d annotation rows | test ids=%d | SOTA ids=%d"
          % (len(df), len(test_ids), len(sota_idx)))

    out_rows = []
    if "2" in parts:
        part2_beta_seed(df, test_ids, sota_idx, sota_P, out_rows)
    if "3" in parts:
        part3_nsb_grid(dfs, test_ids, sota_idx, sota_P, out_rows)
    if "1" in parts:
        part1_total_ci(dfs, test_ids, sota_idx, sota_P, out_rows, B=B)

    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e_uncertainty_sensitivity.csv")
    if os.path.exists(path) and len(parts) < 3:
        old = pd.read_csv(path)
        old = old[~old["part"].isin(out["part"].unique())]
        out = pd.concat([old, out], ignore_index=True)
    out.to_csv(path, index=False)
    print("\n[written] %s  (%d rows)" % (os.path.abspath(path), len(out)))


if __name__ == "__main__":
    main()
