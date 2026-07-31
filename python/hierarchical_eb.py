"""Hierarchical empirical-Bayes Dirichlet-multinomial.

Model: p_i ~ Dir(tau*m),  c_i ~ Multinomial(n_i, p_i).
The base measure m in the simplex and concentration tau>0 are estimated by
maximising the Dir-multinomial (Polya) marginal likelihood over all instances
via Minka (2000) fixed-point iteration. Per-instance quantities come from the
posterior Dir(c_i + alpha_hat), alpha_hat = tau_hat * m_hat:
  - E[H_i | c_i]   : Wolpert & Wolf closed form (reuses estimators.H_dirichlet)
  - E[max_y p_iy]  : Monte-Carlo, S posterior draws (for the Bayes-error ceiling)

Cross-instance structure sharing lets low-n instances borrow strength; an
item-level split separates prior-fitting instances from reporting instances.
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma

from estimators import H_dirichlet

LN2 = np.log(2.0)


def fit_dirichlet_multinomial(counts: np.ndarray, max_iter: int = 500,
                              tol: float = 1e-8, alpha_init: float = 1.0):
    """Minka (2000) fixed-point MLE of a Dirichlet-multinomial prior.

    Parameters
    ----------
    counts : (M, K) non-negative integer count matrix (rows may have varying n_i).

    Returns
    -------
    dict with keys: alpha (K,), tau (float, sum alpha), m (K, simplex),
                    n_iter, converged (bool).

    Fixed point (Minka 2000, eq. for Polya / Dir-multinomial):
        a_k <- a_k * S_num_k / S_den ,
        S_num_k = sum_i [psi0(c_ik + a_k) - psi0(a_k)]
        S_den   = sum_i [psi0(n_i + A)  - psi0(A)] ,  A = sum_k a_k
    """
    counts = np.asarray(counts, dtype=float)
    M, K = counts.shape
    n_i = counts.sum(axis=1)
    alpha = np.full(K, float(alpha_init))
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        A = alpha.sum()
        S_den = (digamma(n_i + A) - digamma(A)).sum()
        S_num = (digamma(counts + alpha[None, :]) - digamma(alpha[None, :])).sum(axis=0)
        if S_den <= 0:
            break
        new_alpha = alpha * S_num / S_den
        new_alpha = np.clip(new_alpha, 1e-12, None)
        if np.max(np.abs(new_alpha - alpha)) < tol:
            alpha = new_alpha
            converged = True
            break
        alpha = new_alpha
    tau = float(alpha.sum())
    m = alpha / tau
    return {"alpha": alpha, "tau": tau, "m": m, "n_iter": it, "converged": converged}


def posterior_H_bits(c: np.ndarray, alpha: np.ndarray) -> float:
    """E[H_i|c_i] in bits under Dir(c_i+alpha) (closed form)."""
    return H_dirichlet(c, alpha)


def posterior_expected_maxp(c: np.ndarray, alpha: np.ndarray, S: int = 500,
                            rng: np.random.Generator | None = None) -> float:
    """E[max_y p_iy] under Dir(c_i+alpha), Monte-Carlo with S draws."""
    if rng is None:
        rng = np.random.default_rng(0)
    post = np.asarray(c, dtype=float) + np.asarray(alpha, dtype=float)
    samp = rng.dirichlet(post, size=S)
    return float(samp.max(axis=1).mean())


def eb_ceiling(counts: np.ndarray, fit_index=None, report_index=None,
               S: int = 500, seed: int = 0):
    """Full EB pipeline with optional item-level split.

    Parameters
    ----------
    counts       : (M,K) count matrix.
    fit_index    : indices used to FIT the hierarchical prior (default: all).
    report_index : indices to REPORT per-instance quantities on (default: all).
    S            : posterior MC samples for E[max p].

    Returns
    -------
    dict: fit (the fit_dirichlet_multinomial result), H_bits (array over
          report_index), ceiling (1-E[max p], array over report_index),
          report_index (array).
    """
    counts = np.asarray(counts, dtype=float)
    M = counts.shape[0]
    if fit_index is None:
        fit_index = np.arange(M)
    if report_index is None:
        report_index = np.arange(M)
    fit_index = np.asarray(fit_index)
    report_index = np.asarray(report_index)

    fit = fit_dirichlet_multinomial(counts[fit_index])
    alpha = fit["alpha"]
    rng = np.random.default_rng(seed)

    rep = counts[report_index]
    keys = [tuple(row) for row in rep.astype(int)]
    uniq: dict = {}
    for k in keys:
        if k not in uniq:
            cvec = np.array(k, dtype=float)
            uniq[k] = (posterior_H_bits(cvec, alpha),
                       1.0 - posterior_expected_maxp(cvec, alpha, S=S, rng=rng))
    H_bits = np.array([uniq[k][0] for k in keys])
    ceiling = np.array([uniq[k][1] for k in keys])
    return {"fit": fit, "H_bits": H_bits, "ceiling": ceiling,
            "report_index": report_index}
