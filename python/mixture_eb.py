"""Anchored Dirichlet-mixture empirical Bayes.

Fixes the L1 order reversal (EB point > NSB upper) documented in results_log.md
by replacing the single Dirichlet prior with a finite anchored mixture

    p_i ~ sum_s w_s Dir(tau_s m_s),  c_i ~ Multinomial(n_i, p_i)

so that "sharp / consensus" instances and "split" instances are represented by
different components instead of a single averaged prior. Component assignment is
soft (responsibilities r_is) and handled inside the marginal likelihood, so no
double-use leakage occurs. Anchors (one component per category + one global
"split" component, S=K+1) only seed the EM; EM + pruning decide the effective
number of components. Selection between S=1 and S=K+1 is by internal held-out
mean log marginal likelihood.

Reuses estimators.H_dirichlet (Wolpert-Wolf closed form) and
hierarchical_eb.fit_dirichlet_multinomial (Minka global fit / backoff base).
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln, logsumexp

from estimators import H_dirichlet
from hierarchical_eb import fit_dirichlet_multinomial

LN2 = np.log(2.0)


def _unique_counts(counts: np.ndarray):
    """Return (U unique count rows, mult multiplicities, n_u row sums)."""
    counts = np.asarray(counts, dtype=float)
    U, mult = np.unique(counts, axis=0, return_counts=True)
    return U, mult.astype(float), U.sum(axis=1)


def _log_dm(U: np.ndarray, n_u: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """log Dirichlet-multinomial (Polya) marginal for each unique count row.

    Multinomial coefficient dropped (constant in alpha; cancels in comparisons
    and in responsibilities). log DM = lnGamma(A) - lnGamma(n+A)
                                       + sum_k[lnGamma(c_k+a_k) - lnGamma(a_k)].
    """
    A = float(alpha.sum())
    term = gammaln(U + alpha[None, :]) - gammaln(alpha[None, :])
    return gammaln(A) - gammaln(n_u + A) + term.sum(axis=1)


def _weighted_minka(U, n_u, weights, alpha_init, inner: int = 20):
    """Weighted Minka fixed-point for one Dir-multinomial component.

    alpha_k <- alpha_k * [sum_u w_u (psi0(c_uk+a_k)-psi0(a_k))]
                        / [sum_u w_u (psi0(n_u+A)-psi0(A))]
    """
    alpha = np.array(alpha_init, dtype=float)
    W = np.asarray(weights, dtype=float)
    for _ in range(inner):
        A = float(alpha.sum())
        S_den = float((W * (digamma(n_u + A) - digamma(A))).sum())
        if S_den <= 0:
            break
        S_num = (W[:, None] * (digamma(U + alpha[None, :]) - digamma(alpha[None, :]))).sum(axis=0)
        new = alpha * S_num / S_den
        new = np.clip(new, 1e-12, None)
        if np.max(np.abs(new - alpha)) < 1e-8:
            alpha = new
            break
        alpha = new
    return alpha


def _init_components(U, mult, m_g, tau_g, K, S, rng, jitter=False):
    """Anchor initialisation (methodology 1.5).

    s=k: m = 0.5 e_k + 0.5 m_g, tau = tau_g.  global s=K: m=m_g, tau=tau_g.
    w: anchors = empirical dominant frequency * 0.8, global = 0.2.
    """
    n_u = U.sum(axis=1)
    dom = U.argmax(axis=1)
    freq = np.zeros(K)
    for k in range(K):
        freq[k] = mult[dom == k].sum()
    freq = freq / freq.sum()
    alphas = []
    w = np.empty(S)
    for k in range(K if S > 1 else 0):
        m0 = 0.5 * np.eye(K)[k] + 0.5 * m_g
        if jitter:
            m0 = 0.9 * m0 + 0.1 * rng.dirichlet(np.full(K, 1.0))
            m0 = m0 / m0.sum()
        alphas.append(tau_g * m0)
        w[k] = 0.8 * freq[k]
    mg0 = m_g.copy()
    if jitter:
        mg0 = 0.9 * mg0 + 0.1 * rng.dirichlet(np.full(K, 1.0))
        mg0 = mg0 / mg0.sum()
    alphas.append(tau_g * mg0)
    w[S - 1] = 0.2 if S > 1 else 1.0
    w = w / w.sum()
    return alphas, w


def _em_once(U, mult, n_u, m_g, tau_g, K, S, lam, N_min, rng, jitter,
             max_iter, tol):
    N_fit = float(mult.sum())
    alphas, w = _init_components(U, mult, m_g, tau_g, K, S, rng, jitter)
    low_cnt = np.zeros(S, dtype=int)
    prune_log = []
    prev = -np.inf
    loglik = -np.inf
    it = 0
    for it in range(1, max_iter + 1):
        Scur = len(alphas)
        logR = np.empty((U.shape[0], Scur))
        for s in range(Scur):
            logR[:, s] = np.log(max(w[s], 1e-300)) + _log_dm(U, n_u, alphas[s])
        lognorm = logsumexp(logR, axis=1)
        loglik = float((mult * lognorm).sum())
        R = np.exp(logR - lognorm[:, None])
        N_s = (mult[:, None] * R).sum(axis=0)
        w = N_s / N_fit
        for s in range(Scur):
            weights = mult * R[:, s]
            if weights.sum() <= 0:
                continue
            araw = _weighted_minka(U, n_u, weights, alphas[s], inner=20)
            tau_s = float(araw.sum())
            m_s = araw / tau_s
            m_s = (N_s[s] * m_s + lam * m_g) / (N_s[s] + lam)
            tau_s = float(np.clip(tau_s, 0.02, 50.0))
            alphas[s] = tau_s * m_s
        low_cnt = np.where(N_s < N_min, low_cnt + 1, 0)
        keep = [s for s in range(Scur) if low_cnt[s] < 3]
        if len(keep) < Scur and len(keep) >= 1:
            for s in range(Scur):
                if s not in keep:
                    prune_log.append((it, s, float(N_s[s])))
            alphas = [alphas[s] for s in keep]
            w = w[keep]
            w = w / w.sum()
            low_cnt = low_cnt[keep]
        if np.isfinite(prev) and abs(loglik - prev) < tol * max(1.0, abs(prev)):
            break
        prev = loglik
    return {"w": np.asarray(w), "alpha": [np.asarray(a) for a in alphas],
            "loglik": loglik, "n_iter": it, "pruning_log": prune_log, "S": len(alphas)}


def fit_dm_mixture(counts_fit, K, S=None, lam=50.0, N_min=500, seed=0,
                   max_iter=300, tol=1e-7, n_restarts=1):
    """Fit the anchored Dirichlet mixture (methodology 1.6 pseudo-code).

    S defaults to K+1. S=1 short-circuits to the single global Minka fit.
    Returns dict: w, alpha (list of K-vectors), loglik, S, n_iter, pruning_log.
    """
    counts_fit = np.asarray(counts_fit, dtype=float)
    if S is None:
        S = K + 1
    g = fit_dirichlet_multinomial(counts_fit)
    m_g, tau_g = g["m"], g["tau"]
    if S == 1:
        return {"w": np.array([1.0]), "alpha": [g["alpha"]], "loglik": None,
                "S": 1, "n_iter": g["n_iter"], "pruning_log": [], "global": g}
    U, mult, n_u = _unique_counts(counts_fit)
    best = None
    for r in range(n_restarts + 1):
        rng = np.random.default_rng(seed + 100 * r)
        res = _em_once(U, mult, n_u, m_g, tau_g, K, S, lam, N_min, rng,
                       jitter=(r > 0), max_iter=max_iter, tol=tol)
        if best is None or res["loglik"] > best["loglik"]:
            best = res
    best["global"] = g
    return best


def _mixture_loglik_mean(counts_val, fit) -> float:
    """Mean log marginal likelihood (1/M) sum log sum_s w_s DM(c|alpha_s)."""
    counts_val = np.asarray(counts_val, dtype=float)
    U, mult, n_u = _unique_counts(counts_val)
    w = fit["w"]
    logR = np.empty((U.shape[0], len(w)))
    for s in range(len(w)):
        logR[:, s] = np.log(max(w[s], 1e-300)) + _log_dm(U, n_u, fit["alpha"][s])
    ll = logsumexp(logR, axis=1)
    return float((mult * ll).sum() / mult.sum())


def select_S(counts_fit, K, seed=0, lam=50.0, N_min=500):
    """Internal 80/20 held-out selection between S=1 and S=K+1.

    Returns dict with held-out mean log marginal likelihoods and the chosen S.
    S=K+1 adopted only if it beats S=1 on held-out (methodology 1.4 / claim (f)).
    """
    counts_fit = np.asarray(counts_fit, dtype=float)
    M = counts_fit.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    n_tr = int(0.8 * M)
    tr, va = perm[:n_tr], perm[n_tr:]
    fit1 = fit_dm_mixture(counts_fit[tr], K, S=1, seed=seed)
    fitK = fit_dm_mixture(counts_fit[tr], K, S=K + 1, seed=seed, lam=lam, N_min=N_min)
    ll1 = _mixture_loglik_mean(counts_fit[va], fit1)
    llK = _mixture_loglik_mean(counts_fit[va], fitK)
    chosen = K + 1 if llK > ll1 else 1
    return {"heldout_ll_S1": ll1, "heldout_ll_SK": llK, "chosen_S": chosen,
            "S_full": K + 1, "improve": llK - ll1,
            "fitK_S_effective": fitK["S"], "fitK_pruning": fitK["pruning_log"]}


def eb_mixture_posterior(c, fit, S_draw=500, rng=None):
    """(H bits, ceiling=1-E[max p]) under the mixture posterior for one c.

    r_s propto w_s DM(c|alpha_s). H = sum_s r_s H_dirichlet(c,alpha_s) (closed
    form). E[max p] = sum_s r_s E_{Dir(c+alpha_s)}[max p] (MC, S_draw allocated
    proportional to r_s).
    """
    c = np.asarray(c, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)
    w = fit["w"]
    Sn = len(w)
    n_u = np.array([c.sum()])
    logr = np.array([np.log(max(w[s], 1e-300)) +
                     _log_dm(c[None, :], n_u, fit["alpha"][s])[0] for s in range(Sn)])
    logr -= logsumexp(logr)
    r = np.exp(logr)
    H = float(sum(r[s] * H_dirichlet(c, fit["alpha"][s]) for s in range(Sn)))
    draws = np.random.default_rng(0).multinomial(S_draw, r)
    tot, nd = 0.0, 0
    for s in range(Sn):
        m = int(draws[s])
        if m == 0:
            continue
        samp = rng.dirichlet(c + fit["alpha"][s], size=m)
        tot += samp.max(axis=1).sum()
        nd += m
    ceiling = 1.0 - tot / max(nd, 1)
    return H, float(ceiling)
