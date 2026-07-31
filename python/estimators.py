"""Discrete-entropy estimators for AffectCeiling.

Common interface: input is a count vector `c` (length K, non-negative integers,
sum n). Output is an entropy estimate in *bits* (log base 2). All internal
special-function math is done in nats and converted with /ln2.

Estimators
----------
- H_plugin           : MLE / plug-in (negatively biased -> lower systematic bracket)
- H_miller_madow     : plug-in + (Khat-1)/(2 n ln2) first-order correction
- H_nsb              : Nemenman-Shafee-Bialek estimator, grid-numerical APPROXIMATION
                       (see docstring; upper systematic bracket under deep undersampling)
- H_dirichlet        : Wolpert & Wolf (1995) closed-form Dirichlet posterior mean E[H|c]

References: Miller (1955); Paninski (2003); Nemenman, Shafee & Bialek (2002);
Wolpert & Wolf (1995, PRE).
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln, polygamma

LN2 = np.log(2.0)


def _as_counts(c) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    if np.any(c < 0):
        raise ValueError("counts must be non-negative")
    return c


def H_plugin(c) -> float:
    """Plug-in (MLE) entropy in bits. Negatively biased for finite n."""
    c = _as_counts(c)
    n = c.sum()
    if n <= 0:
        return 0.0
    p = c[c > 0] / n
    return float(-(p * np.log2(p)).sum())


def H_miller_madow(c) -> float:
    """Miller-Madow: plug-in + (Khat-1)/(2 n ln2), Khat = observed support."""
    c = _as_counts(c)
    n = c.sum()
    if n <= 0:
        return 0.0
    k_hat = int((c > 0).sum())
    return H_plugin(c) + (k_hat - 1) / (2.0 * n * LN2)


def _dirichlet_posterior_mean_H_nats(c: np.ndarray, alpha: np.ndarray) -> float:
    """E[H|c] under Dir(c+alpha) posterior in NATS (Wolpert & Wolf 1995)."""
    n = c.sum()
    A = alpha.sum()
    post = c + alpha
    nA = n + A
    return float(digamma(nA + 1.0) - (post * digamma(post + 1.0)).sum() / nA)


def H_dirichlet(c, alpha) -> float:
    """Wolpert & Wolf (1995) closed-form Dirichlet posterior mean E[H|c] in bits.

    alpha may be scalar (symmetric) or a length-K vector.
    E[H|c] = psi0(n+A+1) - sum_y (c_y+a_y)/(n+A) * psi0(c_y+a_y+1),  A = sum a_y.
    """
    c = _as_counts(c)
    K = c.shape[0]
    if np.isscalar(alpha):
        alpha = np.full(K, float(alpha))
    else:
        alpha = np.asarray(alpha, dtype=float)
    return _dirichlet_posterior_mean_H_nats(c, alpha) / LN2


def _nsb_alpha_grid(K: int, n_points: int = 200) -> np.ndarray:
    """Log-spaced grid of the symmetric per-category concentration alpha.

    Spans deep-undersampling (alpha -> 0, entropy -> 0 concentration) through
    the near-uniform regime (alpha large). Range chosen so the induced a-priori
    mean entropy xi(alpha) sweeps essentially the full (0, log2 K) interval.
    """
    return np.logspace(np.log10(1e-3 / K), np.log10(1e3), n_points)


def _xi_prime(alpha: np.ndarray, K: int) -> np.ndarray:
    """d xi / d alpha for xi(alpha)=psi0(K a +1)-psi0(a+1) (NSB prior Jacobian).

    Trigamma = polygamma(1, .). This weight flattens the induced prior on the
    a-priori expected entropy (Nemenman-Shafee-Bialek 2002).
    """
    return K * polygamma(1, K * alpha + 1.0) - polygamma(1, alpha + 1.0)


def _nsb_log_evidence(c: np.ndarray, alpha: np.ndarray, K: int, n: float) -> np.ndarray:
    """log P(c | symmetric Dirichlet alpha), constant multinomial term dropped.

    log ev(a) = gammaln(K a) - gammaln(n + K a) + sum_y[gammaln(c_y+a)-gammaln(a)]
    Vectorised over the alpha grid.
    """
    a = alpha[:, None]
    cc = c[None, :]
    term = gammaln(cc + a) - gammaln(a)
    logev = gammaln(K * alpha) - gammaln(n + K * alpha) + term.sum(axis=1)
    return logev


def _nsb_weights(c: np.ndarray, K: int, n: float, grid: np.ndarray):
    """Return (alpha_grid, normalised posterior weights over the grid)."""
    logev = _nsb_log_evidence(c, grid, K, n)
    jac = _xi_prime(grid, K)
    jac = np.clip(jac, 0.0, None)
    logw = logev + np.log(jac + 1e-300) + np.log(grid)
    logw -= logw.max()
    w = np.exp(logw)
    s = w.sum()
    if s <= 0:
        w = np.ones_like(w) / w.size
    else:
        w = w / s
    return grid, w


def H_nsb(c, n_points: int = 200) -> float:
    """Nemenman-Shafee-Bialek entropy estimate in bits (grid APPROXIMATION).

    This is an approximation, not the exact NSB: the marginalisation over the
    symmetric-Dirichlet concentration is done by weighted quadrature on a fixed
    log-spaced alpha grid with the NSB flat-entropy prior Jacobian
    d xi/d alpha, rather than adaptive root-finding on xi. It is designed for
    deep undersampling (small n, K>=4) where it substantially reduces the
    plug-in negative bias and serves as the UPPER systematic bracket.

        E_NSB[H|c] = sum_grid w_i * E_{Dir(c+a_i)}[H]

    Falls back gracefully for degenerate inputs.
    """
    c = _as_counts(c)
    K = c.shape[0]
    n = c.sum()
    if n <= 0 or K <= 1:
        return 0.0
    grid = _nsb_alpha_grid(K, n_points)
    grid, w = _nsb_weights(c, K, n, grid)
    Hnats = np.array([_dirichlet_posterior_mean_H_nats(c, np.full(K, a)) for a in grid])
    return float((w * Hnats).sum() / LN2)


def nsb_posterior_maxp(c, S: int = 500, n_points: int = 120,
                       rng: np.random.Generator | None = None) -> float:
    """E[max_y p_y] under the NSB mixture-of-Dirichlets posterior (MC).

    Used to form the NSB Bayes-error ceiling = 1 - E[max p]. Draws are taken
    from each grid Dirichlet Dir(c+a_i) with the NSB weights w_i.
    """
    c = _as_counts(c)
    K = c.shape[0]
    n = c.sum()
    if n <= 0 or K <= 1:
        return 1.0
    if rng is None:
        rng = np.random.default_rng(0)
    grid = _nsb_alpha_grid(K, n_points)
    grid, w = _nsb_weights(c, K, n, grid)
    counts = np.random.default_rng(0).multinomial(S, w)
    tot = 0.0
    ndraw = 0
    for a, m in zip(grid, counts):
        if m == 0:
            continue
        samp = rng.dirichlet(c + a, size=int(m))
        tot += samp.max(axis=1).sum()
        ndraw += m
    return float(tot / max(ndraw, 1))
