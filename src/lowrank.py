"""Low-rank model for an incomplete model x benchmark matrix (shared by several stages).

Scores are first standardized within each benchmark using only observed entries. The matrix is
approximated as  Z[i, j] ~ mu_j + u_i . v_j  with k latent dimensions, fitted by alternating ridge
regressions on observed cells only (no imputation enters the fit). Predictions for unobserved cells
are model outputs, always labelled as predicted.
"""
import numpy as np


def standardize(X):
    """Column-wise z-scores from observed entries. Returns Z, means, sds."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    return (X - mu) / sd, mu, sd


def fit(Z, k=1, lam=1.0, iters=200, tol=1e-6, seed=0, init=None):
    """Fit Z ~ b + U V^T on observed entries (NaN = missing). Returns (U, V, b).

    init: optional (U, V, b) warm start (used to speed up many refits on slightly different data)."""
    rng = np.random.default_rng(seed)
    n, p = Z.shape
    M = ~np.isnan(Z)
    Z0 = np.where(M, Z, 0.0)
    b = np.where(M.any(0), np.nanmean(Z, axis=0), 0.0)
    # Deterministic start: first dimension = each model's mean observed z-score (a crude general factor),
    # further dimensions small random values. Random starts occasionally converged to poor local optima.
    U = rng.normal(scale=0.1, size=(n, k))
    rm = np.nanmean(np.where(M, Z - b, np.nan), axis=1)
    U[:, 0] = np.nan_to_num(rm)
    V = rng.normal(scale=0.1, size=(p, k))
    V[:, 0] = 1.0
    if init is not None:
        U, V, b = (np.array(x, dtype=float, copy=True) for x in init)
    I = lam * np.eye(k)
    prev = np.inf
    for _ in range(iters):
        R = np.where(M, Z0 - b, 0.0)
        for i in range(n):
            m = M[i]
            if m.any():
                Vi = V[m]
                U[i] = np.linalg.solve(Vi.T @ Vi + I, Vi.T @ R[i, m])
        for j in range(p):
            m = M[:, j]
            if m.any():
                Uj = U[m]
                A = np.c_[Uj, np.ones(m.sum())]
                reg = np.diag(np.r_[np.full(k, lam), 1e-6])
                sol = np.linalg.solve(A.T @ A + reg, A.T @ Z0[m, j])
                V[j], b[j] = sol[:k], sol[k]
        P = b + U @ V.T
        loss = np.sum((Z0 - P)[M] ** 2) + lam * (np.sum(U ** 2) + np.sum(V ** 2))
        if abs(prev - loss) < tol * max(1.0, prev):
            break
        prev = loss
    return U, V, b


def predict(U, V, b):
    return b + U @ V.T
