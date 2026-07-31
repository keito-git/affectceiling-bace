"""Baseline sufficiency: add prior-art estimators to the comparison, on the
SAME GoEmotions data, alongside the BACE bracket.

Prior methods implemented (faithful to the primary sources; simplifications
marked explicitly):

  BINARY Bayes-error floor (same binary data as binary_decomp.py, full track):
   - Ishida et al. 2023 (arXiv:2202.00395) DIRECT binary Bayes error:
       beta = E_x[ min(v, 1-v) ] with soft label v = P(Y=1|x).
     On multi-annotator hard labels the instance soft label is the empirical
     frequency v_i = c_i/n_i, so the direct estimator is
       beta_hat = (1/M) sum_i min(c_i/n_i, 1 - c_i/n_i).
     This is *exactly* our plug-in lower bracket -> reported as such (honest).
   - Ushio, Ishida & Sugiyama 2025 (arXiv:2505.20761) soft-label Bayes error
     with calibration: isotonic-calibrate the soft labels, then average
     min(v_cal, 1-v_cal). SIMPLIFIED adaptation: calibration target is the
     annotation-level 0/1 vote (PAVA isotonic of vote ~ v). On empirical
     multi-annotator soft labels this is near-identity (v is already the bin
     conditional mean), so it tracks the plug-in estimate -- reported honestly.
   - BACE Beta-Binomial EB closed-form floor (our point) and NSB K=2 (our
     upper) from binary_decomp / estimators (unchanged code, imported).

  CATEGORICAL entropy H(Y|X) (L1 K=4 / L2 K=7, same dominant-collapse counts):
   - Chao & Shen (2003) coverage-adjusted entropy (prior-style raw estimator).
   - Hausser & Strimmer (2009) James-Stein shrinkage entropy (prior-style).
     Both are the "prior-flavour raw plug-in informal ceiling" external column
     (entropy-only -> a comparable ceiling via the Fano inverse, marked informal).
   - plug-in / mixture-EB / NSB from the BACE pipeline (imported, unchanged).

Read-only on data; writes results/e_estimator_comparison.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from binary_decomp import closed_form_Emin, fit_all_labels
from estimators import (H_nsb, H_plugin, LN2, _dirichlet_posterior_mean_H_nats,
                        nsb_posterior_maxp)
from fano import fano_inverse
from mixture_eb import eb_mixture_posterior, fit_dm_mixture, select_S
from v2_common import (EMOTIONS, RESULTS_DIR, annotation_records, attach_side,
                       binary_counts, load_ab_split, load_annotations, side_mask)

SEED = 20260723
S_DRAW = 500


def H_chao_shen(c) -> float:
    """Chao & Shen (2003) coverage-adjusted entropy in bits.

    Chat = 1 - f1/n (sample coverage; f1 = # singletons), phat = c/n,
    H = -sum_{c>0} [Chat*phat*ln(Chat*phat)] / [1 - (1-Chat*phat)^n]  / ln2.
    Falls back to plug-in when coverage is degenerate (Chat<=0).
    """
    c = np.asarray(c, dtype=float)
    n = c.sum()
    if n <= 0:
        return 0.0
    nz = c[c > 0]
    f1 = float((c == 1).sum())
    Chat = 1.0 - f1 / n
    if Chat <= 0:
        return H_plugin(c)
    pa = Chat * (nz / n)
    denom = 1.0 - (1.0 - pa) ** n
    denom = np.where(denom <= 0, 1.0, denom)
    H_nats = -(pa * np.log(pa) / denom).sum()
    return float(H_nats / LN2)


def H_hausser_strimmer(c) -> float:
    """Hausser & Strimmer (2009) James-Stein shrinkage entropy in bits.

    Shrink phat_ML toward uniform target t=1/K:
      lambda* = (1 - sum phat^2) / ((n-1) sum (t - phat)^2), clipped to [0,1]
      p_shrink = lambda* t + (1-lambda*) phat_ML
      H = -sum p_shrink log2 p_shrink.
    """
    c = np.asarray(c, dtype=float)
    K = c.shape[0]
    n = c.sum()
    if n <= 0 or K <= 1:
        return 0.0
    phat = c / n
    t = 1.0 / K
    num = 1.0 - float((phat ** 2).sum())
    den = (n - 1.0) * float(((t - phat) ** 2).sum())
    lam = 1.0 if den <= 0 else num / den
    lam = float(np.clip(lam, 0.0, 1.0))
    p = lam * t + (1.0 - lam) * phat
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _pava(x, y, w):
    """Pool-adjacent-violators isotonic regression: fit monotone g(x)~y.

    Returns a callable mapping any v -> calibrated value (step interpolation).
    x sorted ascending; y averaged with weights within pooled blocks.
    """
    order = np.argsort(x, kind="mergesort")
    xs, ys, ws = x[order], y[order], w[order]
    ux = np.unique(xs)
    gy = np.empty(ux.size)
    gw = np.empty(ux.size)
    for i, xv in enumerate(ux):
        m = xs == xv
        gw[i] = ws[m].sum()
        gy[i] = (ys[m] * ws[m]).sum() / max(gw[i], 1e-12)
    vals = list(gy)
    wts = list(gw)
    xsb = list(ux)
    i = 0
    blocks = [[xsb[k], xsb[k], vals[k], wts[k]] for k in range(len(vals))]
    merged = True
    while merged:
        merged = False
        out = []
        for b in blocks:
            if out and out[-1][2] > b[2] + 1e-15:
                lo, hi, v0, w0 = out.pop()
                nw = w0 + b[3]
                nv = (v0 * w0 + b[2] * b[3]) / nw
                out.append([lo, b[1], nv, nw])
                merged = True
            else:
                out.append(b)
        blocks = out
    lefts = np.array([b[0] for b in blocks])
    rights = np.array([b[1] for b in blocks])
    fitted = np.array([b[2] for b in blocks])

    def g(v):
        v = np.asarray(v, dtype=float)
        idx = np.searchsorted(rights, v, side="left")
        idx = np.clip(idx, 0, len(fitted) - 1)
        return fitted[idx]

    return g


def binary_block(df, out_rows):
    """Binary Bayes-error floor: prior direct/soft-label methods vs BACE."""
    c_mat, n_i, ids = binary_counts(df, min_n=2)
    M, K = c_mat.shape
    a, b = fit_all_labels(c_mat, n_i)

    e_plugin = np.empty(K)
    e_ushio = np.empty(K)
    e_betabin = np.empty(K)
    e_nsb = np.empty(K)

    multihot = df[EMOTIONS].values.astype(float)
    ann_ids = df["id"].values
    uniq, inv = np.unique(ann_ids, return_inverse=True)
    id_to_pos = {i: r for r, i in enumerate(ids)}
    keep_ann = np.array([aid in id_to_pos for aid in ann_ids])

    for k in range(K):
        vk = c_mat[:, k] / n_i
        e_plugin[k] = float(np.minimum(vk, 1.0 - vk).mean())
        e_betabin[k] = float(closed_form_Emin(c_mat[:, k], n_i, a[k], b[k]).mean())
        pairs = {}
        vals = np.empty(M)
        rng = np.random.default_rng(SEED + k)
        for i in range(M):
            key = (int(c_mat[i, k]), int(n_i[i]))
            if key not in pairs:
                cc = np.array([key[0], key[1] - key[0]], dtype=float)
                pairs[key] = 1.0 - nsb_posterior_maxp(cc, S=S_DRAW, rng=rng)
            vals[i] = pairs[key]
        e_nsb[k] = float(vals.mean())
        vk_ann = vk[np.array([id_to_pos[aid] for aid in ann_ids[keep_ann]])]
        vote_ann = multihot[keep_ann, k]
        w = np.ones_like(vote_ann)
        g = _pava(vk_ann, vote_ann, w)
        v_cal = np.clip(g(vk), 0.0, 1.0)
        e_ushio[k] = float(np.minimum(v_cal, 1.0 - v_cal).mean())

    base = c_mat.sum(axis=0) / n_i.sum()
    aggs = {
        "Ishida2023_direct_plugin": e_plugin,
        "Ushio2025_softlabel_isotonic_simplified": e_ushio,
        "BACE_BetaBinomial_EB_closedform": e_betabin,
        "BACE_NSB_K2_upper": e_nsb,
    }
    for name, vec in aggs.items():
        macro = float(vec.mean())
        prev_w = float((vec * base).sum() / base.sum())
        out_rows.append(dict(
            block="binary_bayes_floor", granularity="binary28", method=name,
            H_bits=np.nan, ceiling=np.nan,
            macro=macro, prevalence_weighted=prev_w, M=int(M), n_labels=int(K),
            note=("macro==Hamming*==cell-micro. " + (
                  "Ishida direct == our plug-in lower bracket on multi-annotator "
                  "hard labels" if name.startswith("Ishida") else
                  "simplified isotonic (near-identity on empirical soft labels)"
                  if name.startswith("Ushio") else
                  "BACE bracket point (0.0369 headline)" if "closedform" in name
                  else "BACE upper bracket"))))
    print("\n[BINARY Bayes-error floor]  M=%d  (macro==Hamming*==cell-micro; "
          "prev_w=prevalence-weighted)" % M)
    for name, vec in aggs.items():
        print("  %-42s macro/Hamming*=%.4f  prev_w=%.4f" % (name, vec.mean(),
              (vec * base).sum() / base.sum()))
    ni = EMOTIONS.index("neutral")
    print("  neutral e*_k: plugin=%.4f ushio=%.4f betabin=%.4f nsb=%.4f"
          % (e_plugin[ni], e_ushio[ni], e_betabin[ni], e_nsb[ni]))


def categorical_block(dfs, out_rows):
    """Categorical H(Y|X): prior-flavour Chao-Shen / Hausser vs BACE bracket."""
    sub = dfs[side_mask(dfs, "all")]
    for gran in ("L1", "L2"):
        rec = annotation_records(sub, gran)
        K = rec["K"]
        counts = rec["counts"]
        keep = counts.sum(axis=1) >= 2
        counts = counts[keep]
        M = counts.shape[0]

        rng = np.random.default_rng(SEED)
        perm = rng.permutation(M)
        fit_idx = perm[: M // 2]
        rep_idx = perm[M // 2:]
        counts_fit = counts[fit_idx]
        counts_rep = counts[rep_idx]
        sel = select_S(counts_fit, K, seed=SEED)
        mixfit = fit_dm_mixture(counts_fit, K, S=sel["chosen_S"], seed=SEED)

        uc, inv = np.unique(counts_rep, axis=0, return_inverse=True)
        H_pl = np.empty(uc.shape[0]); H_cs = np.empty(uc.shape[0])
        H_hs = np.empty(uc.shape[0]); H_ns = np.empty(uc.shape[0])
        H_eb = np.empty(uc.shape[0])
        C_pl = np.empty(uc.shape[0]); C_ns = np.empty(uc.shape[0])
        C_eb = np.empty(uc.shape[0])
        rng2 = np.random.default_rng(SEED + 3)
        for u in range(uc.shape[0]):
            c = uc[u]
            n = c.sum()
            H_pl[u] = H_plugin(c)
            H_cs[u] = H_chao_shen(c)
            H_hs[u] = H_hausser_strimmer(c)
            H_ns[u] = H_nsb(c)
            heb, ceb = eb_mixture_posterior(c, mixfit, S_draw=S_DRAW, rng=rng2)
            H_eb[u] = heb; C_eb[u] = ceb
            C_pl[u] = 1.0 - (c / n).max()
            C_ns[u] = 1.0 - nsb_posterior_maxp(c, S=S_DRAW, rng=rng2)

        def avg(v):
            return float(v[inv].mean())

        rows = {
            "plugin_prior_informal": (avg(H_pl), avg(C_pl), "prior-style raw plug-in informal ceiling (our lower bracket)"),
            "ChaoShen2003": (avg(H_cs), None, "prior coverage-adjusted entropy; ceiling via Fano inverse (informal)"),
            "Hausser2009_shrinkage": (avg(H_hs), None, "prior JS-shrinkage entropy; ceiling via Fano inverse (informal)"),
            "BACE_mixtureEB": (avg(H_eb), avg(C_eb), "BACE point"),
            "BACE_NSB": (avg(H_ns), avg(C_ns), "BACE upper bracket"),
        }
        print("\n[CATEGORICAL %s K=%d]  H(Y|X) bits  M_report=%d  (chosen S=%d)"
              % (gran, K, rep_idx.size, sel["chosen_S"]))
        for name, (Hv, Cv, note) in rows.items():
            if Cv is None:
                Cv = float(np.mean([fano_inverse(h, K) for h in
                                    (H_cs[inv] if "Chao" in name else H_hs[inv])]))
                note = note + " [ceiling=Fano-inverse]"
            out_rows.append(dict(
                block="categorical_entropy", granularity=gran, method=name,
                H_bits=Hv, ceiling=Cv, macro=np.nan, micro=np.nan,
                M=int(rep_idx.size), n_labels=int(K), note=note))
            print("  %-26s H=%.4f  ceiling=%.4f  (%s)" % (name, Hv, Cv, note))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    print("[load] %d annotation rows" % len(df))
    out_rows = []
    binary_block(df, out_rows)
    categorical_block(dfs, out_rows)
    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e_estimator_comparison.csv")
    out.to_csv(path, index=False)
    print("\n[written] %s  (%d rows)" % (os.path.abspath(path), len(out)))


if __name__ == "__main__":
    main()
