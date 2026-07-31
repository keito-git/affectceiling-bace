"""E2: aleatoric/epistemic
decomposition of SOTA error and reach ratio R -- the paper's main result.

For the SOTA GoEmotions classifier (SamLowe/roberta-base-go_emotions, 28 sigmoid
probabilities, results/e2_sota_predictions.csv) we decompose, per granularity and
protocol, the SOTA error into

    Err_SOTA(P) = C(P) [ceiling / aleatoric] + G(P) [gap / epistemic]

and report the reach ratio  R(P) = C(P) / Err_SOTA(P)  (fraction of SOTA's error
that is irreducible). Ceilings C(P) are the report x A-side human ceilings from
the methodology-v2 pipeline (mixture-EB / plug-in / NSB, raw and deconvolved),
computed per instance so that ceiling and SOTA error are paired on the same
resampled instances in the bootstrap (v1 5.1). Reach ratios are reported with the
claim-gate conservative end = deconv x plug-in (smallest ceiling -> smallest R,
hardest to over-claim SOTA optimality; v2 claim (e)).

LEAK AUDIT (methodology 3.3-7). The SOTA is trained on the GoEmotions official
TRAIN split. To preserve instance-level unseenness the evaluation is restricted
to the official TEST split (google-research/goemotions data/test.tsv id set,
stored under data/ext/goemotions_splits/). Evaluation set =
  official-test  intersect  report-item (B-side present)  intersect  SOTA-scored.
Annotator-level overlap remains (same annotator pool) -> one Limitations line.

DEVIATIONS (documented honestly):
 - The item-split firewall for the mixture-EB / deconvolution prior is set to
   NON-TEST examples (fit) vs TEST examples (report/eval), instead of the random
   50% split of run_e1prime. This is a strictly cleaner, larger firewall that is
   also disjoint from the evaluated (test) instances, and aligns the prior-fit
   set with the leak audit. Prior and reported ceilings therefore never share an
   instance.
 - Bootstrap resamples eval instances over precomputed per-instance (ceiling,
   SOTA-error) pairs (prior fit + deconvolution held fixed), as in run_e1prime.

Read-only on data/ and on the existing results CSVs. Writes only
results/e2_decomposition.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.special import gammaln

from deconvolution import deconvolve
from mixture_eb import fit_dm_mixture, select_S
from run_e1_ceiling import EMOTIONS, L1_GROUPS, L1_LABELS, L2_GROUPS, L2_LABELS, build_maps
from run_e1prime import estimator_ceilings, bootstrap_ci
from v2_common import (RESULTS_DIR, DATA_DIR, annotation_records, attach_side,
                       binary_counts, load_ab_split, load_annotations, side_mask)

SEED = 20260723
S_DRAW = 500
B_BOOT = 1000
LN2 = np.log(2.0)
SPLITS_DIR = os.path.join(DATA_DIR, "ext", "goemotions_splits")


def load_test_ids() -> set:
    """Official GoEmotions TEST example ids (3rd tab column of test.tsv)."""
    path = os.path.join(SPLITS_DIR, "test.tsv")
    ids = set()
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                ids.add(parts[2])
    return ids


def load_sota():
    """id -> (28,) sigmoid probability vector, columns aligned to EMOTIONS."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "e2_sota_predictions.csv"))
    P = df[EMOTIONS].values.astype(float)
    idx = {i: r for r, i in enumerate(df["id"].values)}
    return idx, P


def sota_category_dist(P_rows, emo_to_cat, K):
    """Group-sum the 28 sigmoid probs into K categories, then row-normalise.

    Aggregation = within-group SUM (marginal probability mass toward a category),
    the natural analogue of the human per-group vote sum. argmax of the group sum
    = SOTA predicted category. Normalisation gives a categorical distribution for
    the P3 cross-entropy.  (max-aggregation reported as a sensitivity separately.)
    """
    G = np.zeros((P_rows.shape[0], K))
    for e in range(len(EMOTIONS)):
        G[:, emo_to_cat[e]] += P_rows[:, e]
    s = G.sum(axis=1, keepdims=True)
    q = G / np.maximum(s, 1e-12)
    return G, q


def _entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def run_granularity(dfs, gran, test_ids, sota_idx, sota_P, out_rows,
                    eps_by_rater=None):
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
    countsA = recA["counts"]

    idsB_set = set(recB["example_ids"].tolist())
    eval_ids = np.array(sorted(
        [i for i in idsA
         if (i in test_ids) and (i in idsB_set) and (i in sota_idx)]))
    eval_pos = np.array([a_pos[i] for i in eval_ids])

    fit_pos = np.array([r for r, i in enumerate(idsA) if i not in test_ids])
    counts_fit = countsA[fit_pos]

    sel = select_S(counts_fit, K, seed=SEED)
    S_use = sel["chosen_S"]
    mixfit = fit_dm_mixture(counts_fit, K, S=S_use, seed=SEED)

    if gran == "L2":
        dec = deconvolve(recA, mixfit, estimate_eps=True)
        eps_by_rater = dict(zip(recA["annotator_ids"].tolist(), dec["eps"].tolist()))
        eps_mean = float(dec["eps"].mean())
    else:
        eps_default = float(np.mean(list(eps_by_rater.values())))
        eps_vec = np.array([eps_by_rater.get(r, eps_default)
                            for r in recA["annotator_ids"]])
        dec = deconvolve(recA, mixfit, estimate_eps=False, eps_fixed=eps_vec)
        eps_mean = float(eps_vec.mean())
    ctildeA = dec["ctilde"]

    counts_eval = countsA[eval_pos]
    ctilde_eval = ctildeA[eval_pos]
    Hr, Cr = estimator_ceilings(counts_eval, K, mixfit, SEED + 1, dedup=True)
    Hd, Cd = estimator_ceilings(ctilde_eval, K, mixfit, SEED + 2, dedup=False)

    sota_rows = sota_P[np.array([sota_idx[i] for i in eval_ids])]
    Gsum, qSOTA = sota_category_dist(sota_rows, emo_to_cat, K)
    sota_pred = Gsum.argmax(axis=1)
    Gmax = np.zeros_like(Gsum)
    for e in range(len(EMOTIONS)):
        Gmax[:, emo_to_cat[e]] = np.maximum(Gmax[:, emo_to_cat[e]], sota_rows[:, e])
    sota_pred_max = Gmax.argmax(axis=1)

    b_by_ex = {}
    rb_i = recB["rec_i"]; rb_y = recB["rec_y"]; idsB = recB["example_ids"]
    for t in range(rb_i.size):
        b_by_ex.setdefault(idsB[rb_i[t]], []).append(rb_y[t])

    rng_tie = np.random.default_rng(SEED + 5)
    Me = eval_ids.size
    err_p1 = np.empty(Me)
    err_p2 = np.empty(Me)
    tie_p2 = 0
    p1_max = np.empty(Me)
    ce = np.empty(Me); Hp_pl = np.empty(Me); Hp_eb = np.empty(Me); kl = np.empty(Me)
    for j, ex in enumerate(eval_ids):
        yb = np.array(b_by_ex[ex])
        pred = sota_pred[j]
        err_p1[j] = float(np.mean(yb != pred))
        p1_max[j] = float(np.mean(yb != sota_pred_max[j]))
        vc = np.bincount(yb, minlength=K)
        mx = vc.max()
        winners = np.flatnonzero(vc == mx)
        if winners.size > 1:
            tie_p2 += 1
            maj = int(rng_tie.choice(winners))
        else:
            maj = int(winners[0])
        err_p2[j] = float(maj != pred)
        cA = counts_eval[j]
        nA = cA.sum()
        pA = cA / nA if nA > 0 else np.full(K, 1.0 / K)
        q = qSOTA[j]
        ce[j] = float(-(pA * np.log2(np.maximum(q, 1e-12))).sum())
        Hp_pl[j] = _entropy_bits(pA)
        Hp_eb[j] = Hr["eb"][j]
        nz = pA > 0
        kl[j] = float((pA[nz] * np.log2(pA[nz] / np.maximum(q[nz], 1e-12))).sum())
    tie_frac_p2 = tie_p2 / Me

    def emit(protocol, err_vec, Cdict_raw, Cdict_dec, note=""):
        Err = float(err_vec.mean())
        Elo, Ehi = bootstrap_ci(err_vec, B_BOOT, SEED + 9)
        for est, ename in (("pl", "plugin"), ("eb", "mixEB"), ("ns", "nsb")):
            for tag, Cd_ in (("raw", Cdict_raw), ("deconv", Cdict_dec)):
                Cvec = Cd_[est]
                C = float(Cvec.mean())
                G = Err - C
                R = C / Err if Err > 0 else np.nan
                rng = np.random.default_rng(SEED + 11)
                Rs = np.empty(B_BOOT)
                for b in range(B_BOOT):
                    idx = rng.integers(0, Me, Me)
                    cc = Cvec[idx].mean(); ee = err_vec[idx].mean()
                    Rs[b] = cc / ee if ee > 0 else np.nan
                Rlo, Rhi = np.nanpercentile(Rs, [2.5, 97.5])
                out_rows.append(dict(
                    granularity=gran, K=K, protocol=protocol, estimator=ename,
                    ceiling_track=tag, n_eval=Me,
                    Err_SOTA=Err, Err_lo=Elo, Err_hi=Ehi,
                    ceiling=C, gap=G, R=R, R_lo=float(Rlo), R_hi=float(Rhi),
                    G_negative=bool(G < 0), note=note))

    emit("P1", err_p1, Cr, Cd)
    emit("P2", err_p2, Cr, Cd, note=f"tie_frac={tie_frac_p2:.4f}; reference (n_B small)")

    Err3 = float(ce.mean())
    for ename, Hvec in (("plugin", Hp_pl), ("mixEB", Hp_eb)):
        C3 = float(Hvec.mean())
        R3 = C3 / Err3 if Err3 > 0 else np.nan
        rng = np.random.default_rng(SEED + 13)
        Rs = np.empty(B_BOOT)
        for b in range(B_BOOT):
            idx = rng.integers(0, Me, Me)
            Rs[b] = Hvec[idx].mean() / ce[idx].mean()
        Rlo, Rhi = np.nanpercentile(Rs, [2.5, 97.5])
        out_rows.append(dict(
            granularity=gran, K=K, protocol="P3", estimator=ename,
            ceiling_track="raw", n_eval=Me,
            Err_SOTA=Err3, Err_lo=float(np.nan), Err_hi=float(np.nan),
            ceiling=C3, gap=Err3 - C3, R=R3, R_lo=float(Rlo), R_hi=float(Rhi),
            G_negative=bool(Err3 - C3 < 0),
            note=f"CE bits; ceiling=H(p^A); mean_KL={kl.mean():.4f}"))

    print(f"\n{'='*80}\n[{gran}] K={K}  eval N={Me}  (official-test ∩ B ∩ SOTA)"
          f"   fit N(non-test A)={fit_pos.size}\n{'='*80}")
    print(f"  mixEB: S chosen={S_use} (heldout logML S=1={sel['heldout_ll_S1']:.3f} "
          f"S={K+1}={sel['heldout_ll_SK']:.3f})   eps_mean={eps_mean:.4f}")
    print(f"  SOTA pred category dist (sum-agg): "
          + " ".join(f"{labels[k]}={np.mean(sota_pred==k):.3f}" for k in range(K)))
    for proto, err_vec in (("P1", err_p1), ("P2", err_p2)):
        Err = err_vec.mean()
        extra = f"  (P2 tie_frac={tie_frac_p2:.3f})" if proto == "P2" else ""
        print(f"\n  --- {proto}  Err_SOTA = {Err:.4f}{extra}")
        for tag, Cd_ in (("raw", Cr), ("deconv", Cd)):
            print(f"      ceiling[{tag:6s}]  "
                  + "  ".join(f"{n}={Cd_[e].mean():.4f}(R={Cd_[e].mean()/Err:.3f})"
                              for e, n in (("pl", "pl"), ("eb", "EB"), ("ns", "NSB"))))
    print(f"\n  --- P3  CE={Err3:.4f} bits  H(p^A) plugin={Hp_pl.mean():.4f} "
          f"EB={Hp_eb.mean():.4f}  R_plugin={Hp_pl.mean()/Err3:.3f} "
          f"mean_KL={kl.mean():.4f}")
    return eps_by_rater, eval_ids


def run_binary_f1(dfs, test_ids, sota_idx, sota_P, out_rows):
    """Binary macro/micro-F1 reach: SOTA vs oracle marginal-thresholding floor,
    evaluated identically on B-side realised labels of the official-test eval set.

    Per-label thresholds are tuned on A-side (non-test) realised labels:
      oracle predictor  yhat_ik = 1[phatA_ik >= theta_k]  (best marginal reach)
      SOTA predictor     yhat_ik = 1[p_sota_ik >= theta]  at theta=0.5 (official)
                                    and per-label A-tuned SOTA thresholds (sens.)
    F1 reach = SOTA-F1(B) / oracle-F1(B).
    """
    subA = dfs[side_mask(dfs, "A")]
    subB = dfs[side_mask(dfs, "B")]
    cA, nA, idA = binary_counts(subA, min_n=1)
    cB, nB, idB = binary_counts(subB, min_n=1)
    posA = {i: r for r, i in enumerate(idA)}
    posB = {i: r for r, i in enumerate(idB)}

    eval_ids = np.array(sorted(
        [i for i in idB if (i in test_ids) and (i in posA) and (i in sota_idx)]))
    ia = np.array([posA[i] for i in eval_ids])
    ib = np.array([posB[i] for i in eval_ids])
    fit_mask = np.array([i not in test_ids for i in idA])
    cAf, nAf = cA[fit_mask], nA[fit_mask]
    phatAf = np.divide(cAf, nAf[:, None], out=np.zeros_like(cAf), where=nAf[:, None] > 0)

    cBe, nBe = cB[ib], nB[ib]
    sota_rows = sota_P[np.array([sota_idx[i] for i in eval_ids])]
    K = len(EMOTIONS)
    grid = np.linspace(0.0, 1.0, 101)

    def f1(tp, pp, ap):
        d = pp + ap
        return 2.0 * tp / d if d > 0 else 0.0

    theta_or = np.empty(K)
    APkA = cAf.sum(axis=0)
    for k in range(K):
        cand = np.unique(np.concatenate([grid, phatAf[:, k]]))
        best, bt = -1.0, 0.5
        for t in cand:
            pred = phatAf[:, k] >= t
            tp = float((pred * cAf[:, k]).sum()); pp = float((pred * nAf).sum())
            v = f1(tp, pp, APkA[k])
            if v > best:
                best, bt = v, t
        theta_or[k] = bt
    sota_A = sota_P[np.array([sota_idx[i] for i in idA[fit_mask]])]
    theta_sota = np.empty(K)
    for k in range(K):
        cand = np.unique(np.concatenate([grid, sota_A[:, k]]))
        best, bt = -1.0, 0.5
        for t in cand:
            pred = sota_A[:, k] >= t
            tp = float((pred * cAf[:, k]).sum()); pp = float((pred * nAf).sum())
            v = f1(tp, pp, APkA[k])
            if v > best:
                best, bt = v, t
        theta_sota[k] = bt

    phatAe = np.divide(cA[ia], nA[ia][:, None], out=np.zeros((eval_ids.size, K)),
                       where=nA[ia][:, None] > 0)

    def eval_macro_micro(pred):
        f1s = np.empty(K); tp_t = pp_t = ap_t = 0.0
        for k in range(K):
            pk = pred[:, k]
            tp = float((pk * cBe[:, k]).sum()); pp = float((pk * nBe).sum())
            ap = float(cBe[:, k].sum())
            f1s[k] = f1(tp, pp, ap)
            tp_t += tp; pp_t += pp; ap_t += ap
        macro = float(f1s.mean())
        micro = float(2.0 * tp_t / (pp_t + ap_t)) if (pp_t + ap_t) > 0 else 0.0
        return macro, micro, f1s

    pred_or = phatAe >= theta_or[None, :]
    pred_sota_05 = sota_rows >= 0.5
    pred_sota_tuned = sota_rows >= theta_sota[None, :]
    or_macro, or_micro, or_f1s = eval_macro_micro(pred_or)
    s5_macro, s5_micro, s5_f1s = eval_macro_micro(pred_sota_05)
    st_macro, st_micro, st_f1s = eval_macro_micro(pred_sota_tuned)

    print(f"\n{'='*80}\n[BINARY F1]  eval N={eval_ids.size} (official-test ∩ B ∩ SOTA)"
          f"   A-fit(non-test) N={int(fit_mask.sum())}\n{'='*80}")
    print(f"  oracle marginal-thresh floor:  macro={or_macro:.4f}  micro={or_micro:.4f}")
    print(f"  SOTA @0.5               :  macro={s5_macro:.4f}  micro={s5_micro:.4f}"
          f"   reach macro={s5_macro/or_macro:.3f} micro={s5_micro/or_micro:.3f}")
    print(f"  SOTA @A-tuned theta     :  macro={st_macro:.4f}  micro={st_micro:.4f}"
          f"   reach macro={st_macro/or_macro:.3f} micro={st_micro/or_micro:.3f}")

    for tag, (mac, mic) in (("oracle_floor", (or_macro, or_micro)),
                            ("SOTA@0.5", (s5_macro, s5_micro)),
                            ("SOTA@Atuned", (st_macro, st_micro))):
        out_rows.append(dict(granularity="binary28", K=2, protocol="F1",
                             estimator=tag, ceiling_track="oracle_marginal",
                             n_eval=int(eval_ids.size),
                             Err_SOTA=float(mic), Err_lo=np.nan, Err_hi=np.nan,
                             ceiling=float(mac), gap=np.nan,
                             R=(mac / or_macro) if tag != "oracle_floor" else 1.0,
                             R_lo=np.nan, R_hi=np.nan, G_negative=False,
                             note=f"macro={mac:.4f} micro={mic:.4f} "
                                  f"(reach vs oracle floor)"))

    reach_k = np.divide(s5_f1s, or_f1s, out=np.zeros(K), where=or_f1s > 0)
    base_k = cBe.sum(axis=0) / max(nBe.sum(), 1)
    for k in range(K):
        out_rows.append(dict(
            granularity="binary28_label", K=2, protocol="F1",
            estimator=EMOTIONS[k], ceiling_track="oracle_marginal",
            n_eval=int(eval_ids.size),
            Err_SOTA=float(s5_f1s[k]), Err_lo=np.nan, Err_hi=np.nan,
            ceiling=float(or_f1s[k]), gap=np.nan, R=float(reach_k[k]),
            R_lo=np.nan, R_hi=np.nan, G_negative=False,
            note=f"per-label: Err_SOTA=SOTA@0.5 F1, ceiling=oracle F1, R=reach, "
                 f"base_rate={base_k[k]:.4f}"))
    head = pd.DataFrame({"emotion": EMOTIONS, "oracle_f1": or_f1s,
                         "sota_f1": s5_f1s, "reach": reach_k, "base_rate": base_k})
    return head


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    test_ids = load_test_ids()
    sota_idx, sota_P = load_sota()
    print(f"[load] {len(df):,} annotation rows | official-test ids={len(test_ids):,} "
          f"| SOTA-scored ids={len(sota_idx):,}")

    out_rows = []
    eps_by_rater, _ = run_granularity(dfs, "L2", test_ids, sota_idx, sota_P, out_rows)
    run_granularity(dfs, "L1", test_ids, sota_idx, sota_P, out_rows,
                    eps_by_rater=eps_by_rater)
    head = run_binary_f1(dfs, test_ids, sota_idx, sota_P, out_rows)

    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e2_decomposition.csv")
    out.to_csv(path, index=False)

    print(f"\n{'='*80}\n[BINARY F1 headroom] per-label reach (SOTA@0.5 / oracle floor):")
    hs = head.sort_values("reach")
    print("  LOWEST reach (biggest SOTA headroom vs marginal ceiling):")
    for _, r in hs.head(6).iterrows():
        print(f"    {r.emotion:<14} sota={r.sota_f1:.3f} oracle={r.oracle_f1:.3f} "
              f"reach={r.reach:.3f} base={r.base_rate:.4f}")
    print("  HIGHEST reach (SOTA at/over the marginal ceiling -> no headroom):")
    for _, r in hs.tail(6).iloc[::-1].iterrows():
        print(f"    {r.emotion:<14} sota={r.sota_f1:.3f} oracle={r.oracle_f1:.3f} "
              f"reach={r.reach:.3f} base={r.base_rate:.4f}")
    print(f"\n[written] {os.path.abspath(path)}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
