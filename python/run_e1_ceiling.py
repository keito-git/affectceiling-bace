"""E1: first-pass ceiling estimation on GoEmotions.

Granularities (official GoEmotions groupings, defined explicitly below):
  L1 sentiment  K=4 : positive / negative / ambiguous / neutral
  L2 Ekman      K=7 : anger / disgust / fear / joy / sadness / surprise / neutral
  L3 K=28            : dataset-level aggregate only (no per-instance map)

Multi-label -> single distribution (FIRST-PASS simplification, methodology 2.3
exact binary decomposition deferred): each annotation row is collapsed to its
DOMINANT granularity category = the category holding the most of that row's
marked emotions; ties broken by a fixed priority order with `neutral` lowest
(an emotion always beats neutral). The tie fraction is reported for transparency.

Primary index = P1 exact Bayes error (1 - max_y p_y) averaged over instances.
H(Y|X) is also reported. Estimators: plug-in / Miller-Madow / NSB-approx / EB.
Ceiling systematic bracket = [plug-in (lower), EB (point), NSB (upper)] with
instance-bootstrap 95% CIs. n_i=1 instances are excluded (noted).

Read-only on the data CSVs. Writes results/e1_ceiling.csv + stdout summary.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from estimators import H_plugin, H_miller_madow, H_nsb, nsb_posterior_maxp
from fano import fano_inverse, dataset_error_lower_bounds
from hierarchical_eb import fit_dirichlet_multinomial, posterior_H_bits, \
    posterior_expected_maxp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
RESULTS_DIR = os.path.join(HERE, "..", "results")
SEED = 20260723

EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

L1_GROUPS = {
    "positive": ["amusement", "excitement", "joy", "love", "desire", "optimism",
                 "caring", "pride", "admiration", "gratitude", "relief", "approval"],
    "negative": ["fear", "nervousness", "remorse", "embarrassment", "disappointment",
                 "sadness", "grief", "disgust", "anger", "annoyance", "disapproval"],
    "ambiguous": ["realization", "surprise", "curiosity", "confusion"],
    "neutral": ["neutral"],
}
L1_LABELS = ["positive", "negative", "ambiguous", "neutral"]

L2_GROUPS = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love",
            "optimism", "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}
L2_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]


def load() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "goemotions_*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def build_maps(labels, groups):
    """emotion_index (0..27) -> category_index (0..K-1)."""
    emo_to_cat = np.full(len(EMOTIONS), -1, dtype=int)
    for ci, lab in enumerate(labels):
        for e in groups[lab]:
            emo_to_cat[EMOTIONS.index(e)] = ci
    assert (emo_to_cat >= 0).all(), "every emotion must map to a category"
    return emo_to_cat


def dominant_category(multihot: np.ndarray, emo_to_cat: np.ndarray, K: int,
                      neutral_idx: int):
    """Collapse each annotation row to one dominant category index.

    Returns (dom (nrows,), n_dropped, n_tie).
    dom = -1 for rows with no marked emotion (dropped downstream).
    Priority bonus: category order gives descending bonus; neutral forced lowest
    so any emotion outranks neutral on ties.
    """
    nrows = multihot.shape[0]
    votes = np.zeros((nrows, K), dtype=float)
    for e in range(len(EMOTIONS)):
        votes[:, emo_to_cat[e]] += multihot[:, e]
    total = votes.sum(axis=1)
    bonus = np.linspace(1e-3, 1e-4, K)
    bonus[neutral_idx] = 0.0
    scored = votes + bonus[None, :]
    dom = scored.argmax(axis=1)
    dom[total == 0] = -1
    maxv = votes.max(axis=1, keepdims=True)
    n_max = ((votes == maxv) & (votes > 0)).sum(axis=1)
    n_tie = int(((n_max >= 2) & (total > 0)).sum())
    n_dropped = int((total == 0).sum())
    return dom, n_dropped, n_tie


def counts_matrix(df: pd.DataFrame, id_col: str, dom: np.ndarray, K: int):
    """(n_examples, K) integer count matrix from per-row dominant labels."""
    mask = dom >= 0
    ct = pd.crosstab(df[id_col][mask], dom[mask])
    ct = ct.reindex(columns=range(K), fill_value=0)
    return ct.values.astype(int), ct.index.values


def per_instance_estimates(counts: np.ndarray, K: int, eb_alpha: np.ndarray,
                           seed: int):
    """Compute per-instance H (4 estimators) and Bayes-error ceilings.

    Deduplicates identical count vectors for speed (few unique at low K,n).
    Returns dict of length-M arrays.
    """
    M = counts.shape[0]
    keys = [tuple(row) for row in counts]
    rng = np.random.default_rng(seed)
    cache = {}
    for k in set(keys):
        c = np.array(k, dtype=float)
        H_pl = H_plugin(c)
        H_mm = H_miller_madow(c)
        H_ns = H_nsb(c)
        H_eb = posterior_H_bits(c, eb_alpha)
        n = c.sum()
        pmax_pl = (c / n).max()
        ceil_pl = 1.0 - pmax_pl
        ceil_eb = 1.0 - posterior_expected_maxp(c, eb_alpha, S=500, rng=rng)
        ceil_ns = 1.0 - nsb_posterior_maxp(c, S=500, rng=rng)
        cache[k] = dict(H_pl=H_pl, H_mm=H_mm, H_ns=H_ns, H_eb=H_eb,
                        ceil_pl=ceil_pl, ceil_eb=ceil_eb, ceil_ns=ceil_ns,
                        fano_pl=fano_inverse(H_pl, K),
                        fano_eb=fano_inverse(H_eb, K),
                        fano_ns=fano_inverse(H_ns, K))
    out = {key: np.array([cache[k][key] for k in keys])
           for key in next(iter(cache.values()))}
    return out


def bootstrap_ci(values: np.ndarray, B: int, seed: int, alpha: float = 0.05):
    """Percentile CI of the mean over instance resamples."""
    rng = np.random.default_rng(seed)
    M = len(values)
    means = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, M, M)
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def run_granularity(df, id_col, name, labels, groups, multihot, B, out_rows):
    K = len(labels)
    neutral_idx = labels.index("neutral")
    emo_to_cat = build_maps(labels, groups)
    dom, n_dropped, n_tie = dominant_category(multihot, emo_to_cat, K, neutral_idx)
    counts_all, ids = counts_matrix(df, id_col, dom, K)
    n_i = counts_all.sum(axis=1)

    n_total_ex = len(n_i)
    keep = n_i >= 2
    counts = counts_all[keep]
    n_kept = counts.shape[0]
    n_excl_1 = int((n_i == 1).sum())
    n_high = int((n_i[keep] == n_i[keep].max()).sum())
    n_max = int(n_i[keep].max())

    print(f"\n{'='*78}\n{name}  (K={K})\n{'='*78}")
    print(f"  labels: {labels}")
    print(f"  annotation rows: {multihot.shape[0]:,} | tie rows: {n_tie:,} "
          f"({100*n_tie/multihot.shape[0]:.1f}%) | no-emotion rows dropped: {n_dropped:,}")
    print(f"  examples total={n_total_ex:,}  n_i=1 excluded={n_excl_1:,}  "
          f"retained(n>=2)={n_kept:,}  high-n(n={n_max})={n_high:,}")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_kept)
    fit_idx = perm[: n_kept // 2]
    fit = fit_dirichlet_multinomial(counts[fit_idx])
    eb_alpha = fit["alpha"]
    print(f"  EB prior (fit on 50% item-split, {len(fit_idx):,} ex): "
          f"tau={fit['tau']:.3f}  converged={fit['converged']} iters={fit['n_iter']}")
    print("  EB base measure m: " +
          " ".join(f"{l}={mm:.3f}" for l, mm in zip(labels, fit['m'])))

    est = per_instance_estimates(counts, K, eb_alpha, SEED)

    Hbar = {e: float(est[f"H_{e}"].mean()) for e in ("pl", "mm", "ns", "eb")}
    Cbar = {e: float(est[f"ceil_{e}"].mean()) for e in ("pl", "eb", "ns")}
    ci_H = {e: bootstrap_ci(est[f"H_{e}"], B, SEED + 1) for e in ("pl", "eb", "ns")}
    ci_C = {e: bootstrap_ci(est[f"ceil_{e}"], B, SEED + 2) for e in ("pl", "eb", "ns")}
    fano_tight_eb, fano_weak_eb = dataset_error_lower_bounds(est["H_eb"], K)
    fano_tight_pl = float(est["fano_pl"].mean())
    fano_tight_ns = float(est["fano_ns"].mean())

    print(f"\n  H(Y|X) bits [instance-mean, 95% CI]:")
    print(f"    plug-in : {Hbar['pl']:.4f}  CI[{ci_H['pl'][0]:.4f},{ci_H['pl'][1]:.4f}]")
    print(f"    Mill-Mad: {Hbar['mm']:.4f}")
    print(f"    NSB     : {Hbar['ns']:.4f}  CI[{ci_H['ns'][0]:.4f},{ci_H['ns'][1]:.4f}]")
    print(f"    EB      : {Hbar['eb']:.4f}  CI[{ci_H['eb'][0]:.4f},{ci_H['eb'][1]:.4f}]")

    print(f"\n  Ceiling = P1 exact Bayes error (1-max p), instance-mean [95% CI]:")
    print(f"    plug-in (LOWER): {Cbar['pl']:.4f}  CI[{ci_C['pl'][0]:.4f},{ci_C['pl'][1]:.4f}]")
    print(f"    EB      (POINT): {Cbar['eb']:.4f}  CI[{ci_C['eb'][0]:.4f},{ci_C['eb'][1]:.4f}]")
    print(f"    NSB     (UPPER): {Cbar['ns']:.4f}  CI[{ci_C['ns'][0]:.4f},{ci_C['ns'][1]:.4f}]")
    print(f"    systematic bracket [plug-in, NSB] = [{Cbar['pl']:.4f}, {Cbar['ns']:.4f}]")

    print(f"\n  Fano model-agnostic error lower bound (from H, tight=inst-then-avg):")
    print(f"    from plug-in H: {fano_tight_pl:.4f}")
    print(f"    from EB H     : tight={fano_tight_eb:.4f}  weak={fano_weak_eb:.4f}")
    print(f"    from NSB H    : {fano_tight_ns:.4f}")

    out_rows.append(dict(
        granularity=name, K=K, n_examples_total=n_total_ex,
        n_excluded_ni1=n_excl_1, n_retained=n_kept, n_high_n=n_high, n_max=n_max,
        tie_rows=n_tie, dropped_no_emotion=n_dropped,
        H_plugin=Hbar['pl'], H_plugin_lo=ci_H['pl'][0], H_plugin_hi=ci_H['pl'][1],
        H_miller_madow=Hbar['mm'],
        H_nsb=Hbar['ns'], H_nsb_lo=ci_H['ns'][0], H_nsb_hi=ci_H['ns'][1],
        H_eb=Hbar['eb'], H_eb_lo=ci_H['eb'][0], H_eb_hi=ci_H['eb'][1],
        ceil_plugin=Cbar['pl'], ceil_plugin_lo=ci_C['pl'][0], ceil_plugin_hi=ci_C['pl'][1],
        ceil_eb=Cbar['eb'], ceil_eb_lo=ci_C['eb'][0], ceil_eb_hi=ci_C['eb'][1],
        ceil_nsb=Cbar['ns'], ceil_nsb_lo=ci_C['ns'][0], ceil_nsb_hi=ci_C['ns'][1],
        fano_lb_plugin_H=fano_tight_pl, fano_lb_eb_H=fano_tight_eb,
        fano_lb_nsb_H=fano_tight_ns,
        eb_tau=fit['tau'], eb_converged=fit['converged'],
    ))


def dataset_level_L3(df, multihot, out_rows):
    """L3 (K=28) dataset-level aggregate H only (no per-instance map)."""
    K = 28
    id_col = "id" if "id" in df.columns else df.columns[0]
    total = multihot.sum(axis=1)
    dom = multihot.argmax(axis=1)
    dom[total == 0] = -1
    counts_all, _ = counts_matrix(df, id_col, dom, K)
    n_i = counts_all.sum(axis=1)
    counts = counts_all[n_i >= 2]
    H_pl = np.array([H_plugin(c) for c in counts]).mean()
    H_ns = np.array([H_nsb(c) for c in counts]).mean()
    print(f"\n{'='*78}\nL3 K=28 (dataset-level aggregate only)\n{'='*78}")
    print(f"  retained(n>=2)={counts.shape[0]:,}")
    print(f"  H(Y|X) plug-in={H_pl:.4f}  NSB={H_ns:.4f} bits (aggregate, per methodology 1.5)")
    out_rows.append(dict(granularity="L3_dataset_agg", K=28,
                         n_retained=int(counts.shape[0]),
                         H_plugin=float(H_pl), H_nsb=float(H_ns)))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load()
    id_col = "id" if "id" in df.columns else df.columns[0]
    multihot = df[EMOTIONS].values.astype(float)
    print(f"[load] {len(df):,} annotation rows, {df[id_col].nunique():,} examples")
    B = 200
    out_rows = []
    run_granularity(df, id_col, "L1_sentiment", L1_LABELS, L1_GROUPS,
                    multihot, B, out_rows)
    run_granularity(df, id_col, "L2_ekman", L2_LABELS, L2_GROUPS,
                    multihot, B, out_rows)
    dataset_level_L3(df, multihot, out_rows)

    out = pd.DataFrame(out_rows)
    out_path = os.path.join(RESULTS_DIR, "e1_ceiling.csv")
    out.to_csv(out_path, index=False)
    print(f"\n[written] {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
