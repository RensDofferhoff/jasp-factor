"""Pure-NumPy factor & component rotation engine (orthogonal & oblique GPArotation + Varimax + Promax).

Implements:
- `none`: unrotated (columns ordered by descending variance / positive sum orientation)
- `varimax`: Kaiser-normalized Varimax (`stats::varimax` stopping criterion)
- `quartimax`: orthogonal Quartimax via GPForth
- `equamax`: orthogonal Crawford-Ferguson (kappa = k / (2p)) via GPForth
- `parsimax`: orthogonal Crawford-Ferguson (kappa = (k - 1) / (p + k - 2)) via GPForth
- `bentlerT`: orthogonal Bentler invariant pattern simplicity via GPForth
- `geominT`: orthogonal Geomin (eps = 0.01) via GPForth
- `promax`: oblique Promax (m = 4, `psych::Promax` / `stats::varimax` base)
- `oblimin` / `quartimin`: oblique Direct Oblimin (gamma = 0) via GPFoblq
- `biquartimin`: oblique Biquartimin (gamma = 0.5) via GPFoblq
- `simplimax`: oblique Simplimax via GPFoblq
- `bentlerQ`: oblique Bentler invariant pattern simplicity via GPFoblq
- `geominQ`: oblique Geomin (eps = 0.01) via GPFoblq
- `cluster`: oblique target Procrustes toward dominant Kaiser-varimax clusters
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class RotationResult:
    loadings: np.ndarray        # (p, k) pattern matrix
    structure: np.ndarray       # (p, k) structure matrix (loadings @ phi)
    phi: np.ndarray             # (k, k) factor correlation matrix (I for orthogonal)
    rot_mat: np.ndarray         # (k, k) transformation matrix T (P = A @ T_eff)
    ss_loadings: np.ndarray     # (k,) sum of squared loadings (diag(P.T @ P) or diag(P.T @ S))
    order: np.ndarray           # (k,) permutation applied relative to original unrotated columns
    method: str


def _kaiser_weights(A: np.ndarray) -> np.ndarray:
    h = np.sqrt(np.sum(A * A, axis=1, keepdims=True))
    h[h < 1e-12] = 1.0
    return h


def _reorder_and_orient(
    P: np.ndarray,
    Phi: np.ndarray,
    T_eff: np.ndarray,
    *,
    sort_cols: bool = True,
    sort_by: str = "pattern",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order factors by descending squared loadings or VAF and orient column sums positive."""
    k = P.shape[1]
    S = P @ Phi
    if sort_by == "vaf":
        key_vec = np.sum(P * S, axis=0)
    else:
        key_vec = np.sum(P * P, axis=0)
    if sort_cols and k > 1:
        ord_idx = np.argsort(key_vec, kind="mergesort")[::-1]
        P = P[:, ord_idx].copy()
        Phi = Phi[np.ix_(ord_idx, ord_idx)].copy()
        T_eff = T_eff[:, ord_idx].copy()
    else:
        ord_idx = np.arange(k, dtype=int)
        P = P.copy()
        Phi = Phi.copy()
        T_eff = T_eff.copy()

    for j in range(k):
        if float(np.sum(P[:, j])) < 0.0:
            P[:, j] *= -1.0
            T_eff[:, j] *= -1.0
            if k > 1:
                Phi[j, :] *= -1.0
                Phi[:, j] *= -1.0
    # Guarantee clean symmetric unit diagonal on Phi
    Phi = 0.5 * (Phi + Phi.T)
    np.fill_diagonal(Phi, 1.0)
    return P, Phi, T_eff, ord_idx


# ── Criterion Functions (f, Gq) for Gradient Projection ──────────────────────


def _vgq_quartimax(L: np.ndarray) -> tuple[float, np.ndarray]:
    L2 = L * L
    f = -0.25 * float(np.sum(L2 * L2))
    Gq = -(L * L2)
    return f, Gq


def _vgq_cf(L: np.ndarray, kappa: float) -> tuple[float, np.ndarray]:
    p, k = L.shape
    L2 = L * L
    N_k = np.ones((k, k), dtype=np.float64) - np.eye(k, dtype=np.float64)
    N_p = np.ones((p, p), dtype=np.float64) - np.eye(p, dtype=np.float64)
    row_term = L2 @ N_k
    col_term = N_p @ L2
    f = 0.25 * (
        (1.0 - kappa) * float(np.sum(L2 * row_term))
        + kappa * float(np.sum(L2 * col_term))
    )
    Gq = (1.0 - kappa) * (L * row_term) + kappa * (L * col_term)
    return f, Gq


def _vgq_oblimin(L: np.ndarray, gamma: float = 0.0) -> tuple[float, np.ndarray]:
    p, k = L.shape
    L2 = L * L
    N = np.ones((k, k), dtype=np.float64) - np.eye(k, dtype=np.float64)
    if gamma == 0.0:
        X = L2 @ N
    else:
        col_means = np.mean(L2, axis=0, keepdims=True)
        X = (L2 - gamma * col_means) @ N
    f = 0.25 * float(np.sum(L2 * X))
    Gq = L * X
    return f, Gq


def _vgq_geomin(L: np.ndarray, eps: float = 0.01) -> tuple[float, np.ndarray]:
    _, k = L.shape
    L2_e = L * L + eps
    log_L2 = np.log(L2_e)
    row_geom = np.exp(np.mean(log_L2, axis=1, keepdims=True))
    f = float(np.sum(row_geom))
    Gq = (2.0 / k) * (L / L2_e) * row_geom
    return f, Gq


def _vgq_bentler(L: np.ndarray) -> tuple[float, np.ndarray]:
    L2 = L * L
    M = L2.T @ L2
    # Add tiny ridge for numerical safety if near-singular
    M_reg = M + 1e-12 * np.eye(M.shape[0])
    D_diag = np.maximum(np.diag(M_reg), 1e-12)
    _, logdet_M = np.linalg.slogdet(M_reg)
    logdet_D = float(np.sum(np.log(D_diag)))
    f = 0.25 * (logdet_D - logdet_M)
    M_inv = np.linalg.inv(M_reg)
    D_inv = np.diag(1.0 / D_diag)
    Gq = L * (L2 @ (D_inv - M_inv))
    return f, Gq


def _vgq_simplimax(L: np.ndarray, m_small: int | None = None) -> tuple[float, np.ndarray]:
    p, k = L.shape
    if m_small is None:
        m_small = p * max(1, k - 1)
    m_small = max(1, min(m_small, p * k))
    L2 = L * L
    flat = L2.ravel()
    idx = np.argpartition(flat, m_small - 1)[:m_small]
    mask = np.zeros_like(flat)
    mask[idx] = 1.0
    mask = mask.reshape((p, k))
    f = 0.5 * float(np.sum(L2 * mask))
    Gq = L * mask
    return f, Gq


def _vgq_bimin(L: np.ndarray) -> tuple[float, np.ndarray]:
    """Jennrich-Bentler bifactor oblique criterion (`psych::vgQ.bimin`)."""
    L2 = L[:, 1:]
    k2 = L2.shape[1]
    if k2 <= 1:
        return 0.0, np.zeros_like(L)
    L2_sq = L2 * L2
    N = np.ones((k2, k2), dtype=np.float64) - np.eye(k2, dtype=np.float64)
    L2N = L2_sq @ N
    f = float(np.sum(L2_sq * L2N))
    Gq = np.zeros_like(L)
    Gq[:, 1:] = 4.0 * L2 * L2N
    return f, Gq


# ── Gradient Projection Algorithms (Bernaards & Jennrich 2005) ─────────────


def _gpf_orth(
    A: np.ndarray,
    vgq_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    normalize: bool = False,
    maxit: int = 1000,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal Gradient Projection rotation (GPForth)."""
    k = A.shape[1]
    if normalize:
        h = _kaiser_weights(A)
        A_w = A / h
    else:
        A_w = A.copy()

    T = np.eye(k, dtype=np.float64)
    al = 1.0
    L = A_w @ T
    f, Gq = vgq_fn(L)
    G = A_w.T @ Gq

    for _ in range(maxit):
        M = T.T @ G
        S = 0.5 * (M + M.T)
        Gp = G - T @ S
        s = float(np.linalg.norm(Gp))
        if s < eps:
            break
        al = 2.0 * al
        accepted = False
        for _ls in range(20):
            X = T - al * Gp
            u, _, vt = np.linalg.svd(X, full_matrices=False)
            Tt = u @ vt
            L_t = A_w @ Tt
            ft, Gqt = vgq_fn(L_t)
            if ft < f - 0.5 * (s * s) * al:
                T, L, f, Gq = Tt, L_t, ft, Gqt
                G = A_w.T @ Gq
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break

    L_out = A @ T
    return L_out, T


def _gpf_oblq(
    A: np.ndarray,
    vgq_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    normalize: bool = False,
    maxit: int = 5000,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oblique Gradient Projection rotation (GPFoblq)."""
    k = A.shape[1]
    if normalize:
        h = _kaiser_weights(A)
        A_w = A / h
    else:
        A_w = A.copy()

    T = np.eye(k, dtype=np.float64)
    al = 1.0
    T_inv = np.linalg.inv(T)
    L = A_w @ T_inv.T
    f, Gq = vgq_fn(L)
    G = -(L.T @ Gq @ T_inv).T

    for _ in range(maxit):
        Gp = G - T * np.sum(T * G, axis=0, keepdims=True)
        s = float(np.linalg.norm(Gp))
        if s < eps:
            break
        al = 2.0 * al
        accepted = False
        for _ls in range(20):
            X = T - al * Gp
            col_norms = np.sqrt(np.sum(X * X, axis=0, keepdims=True))
            col_norms[col_norms < 1e-15] = 1.0
            Tt = X / col_norms
            try:
                Tt_inv = np.linalg.inv(Tt)
            except np.linalg.LinAlgError:
                al *= 0.5
                continue
            L_t = A_w @ Tt_inv.T
            ft, Gqt = vgq_fn(L_t)
            if ft < f - 0.5 * (s * s) * al:
                T, T_inv, L, f, Gq = Tt, Tt_inv, L_t, ft, Gqt
                G = -(L.T @ Gq @ T_inv).T
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break

    Phi = T.T @ T
    T_eff = np.linalg.inv(T).T
    L_out = A @ T_eff
    return L_out, Phi, T_eff


# ── Exact R `stats::varimax` & `psych::Promax` ─────────────────────────────


def _varimax_r(A: np.ndarray, *, normalize: bool = True, eps: float = 1e-5, maxit: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Kaiser-normalized Varimax matching R `stats::varimax`."""
    p, k = A.shape
    if k < 2:
        return A.copy(), np.eye(k, dtype=np.float64)
    if normalize:
        h = _kaiser_weights(A)
        X = A / h
    else:
        X = A.copy()

    TT = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(maxit):
        z = X @ TT
        col_ss = np.sum(z * z, axis=0)
        B = X.T @ (z * z * z - (1.0 / p) * (z * col_ss[None, :]))
        u, s, vt = np.linalg.svd(B, full_matrices=False)
        TT = u @ vt
        d_prev = d
        d = float(np.sum(s))
        if d < d_prev * (1.0 + eps):
            break
    return A @ TT, TT


def _promax_r(
    A: np.ndarray, *, m: int = 4, kaiser_wrap: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oblique Promax matching `psych::Promax` (PCA) and `psych::kaiser(..., rotate='Promax')` (EFA)."""
    k = A.shape[1]
    if k < 2:
        return A.copy(), np.eye(k, dtype=np.float64), np.eye(k, dtype=np.float64)
    if kaiser_wrap:
        h = _kaiser_weights(A)
        A_w = A / h
    else:
        h = None
        A_w = A
    L0, R_vm = _varimax_r(A_w, normalize=not kaiser_wrap, eps=1e-5)
    Q = L0 * (np.abs(L0) ** (m - 1))
    U, _, _, _ = np.linalg.lstsq(L0, Q, rcond=None)
    utu_inv = np.linalg.inv(U.T @ U)
    d = np.sqrt(np.maximum(np.diag(utu_inv), 1e-15))
    T = U * d[None, :]
    P = L0 @ T
    if h is not None:
        P = P * h
    Phi = np.linalg.inv(T.T @ T)
    return P, Phi, R_vm @ T


def _cluster_rotate(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oblique cluster target rotation (`psych::fa(..., rotate='cluster')`)."""
    p, k = A.shape
    if k < 2:
        return A.copy(), np.eye(k, dtype=np.float64), np.eye(k, dtype=np.float64)
    L0, R_vm = _varimax_r(A, normalize=True, eps=1e-5)
    Q = np.zeros_like(L0)
    best_j = np.argmax(np.abs(L0), axis=1)
    for i in range(p):
        j = int(best_j[i])
        Q[i, j] = np.sign(L0[i, j]) if L0[i, j] != 0.0 else 1.0
    U, _, _, _ = np.linalg.lstsq(L0, Q, rcond=None)
    try:
        utu_inv = np.linalg.inv(U.T @ U)
    except np.linalg.LinAlgError:
        return _promax_r(A, m=4)
    d = np.sqrt(np.maximum(np.diag(utu_inv), 1e-15))
    T = U * d[None, :]
    P = L0 @ T
    Phi = np.linalg.inv(T.T @ T)
    return P, Phi, R_vm @ T


# ── Unified Public Dispatcher ──────────────────────────────────────────────


def rotate_loadings(
    A: np.ndarray, method: str, *, kaiser_wrap: bool = False, sort_by: str = "pattern"
) -> RotationResult:
    """Rotate unrotated (p, k) loading matrix `A` using the requested method."""
    A = np.asarray(A, dtype=np.float64)
    p, k = A.shape
    eye_k = np.eye(k, dtype=np.float64)

    # Orient unrotated columns positively first (matches `psych::principal` / `psych::fa`)
    A_base = A.copy()
    for j in range(k):
        if float(np.sum(A_base[:, j])) < 0.0:
            A_base[:, j] *= -1.0

    if k <= 1 or method == "none":
        P, Phi, T_eff, ord_idx = _reorder_and_orient(
            A_base, eye_k, eye_k, sort_cols=False
        )
        S = P @ Phi
        ss = np.sum(P * S, axis=0)
        return RotationResult(
            loadings=P,
            structure=S,
            phi=Phi,
            rot_mat=T_eff,
            ss_loadings=ss,
            order=ord_idx,
            method="none" if k > 1 else method,
        )

    m = method.strip()
    if m == "varimax":
        L, T_eff = _varimax_r(A_base, normalize=True, eps=1e-5)
        Phi = eye_k
    elif m == "quartimax":
        L, T_eff = _gpf_orth(A_base, _vgq_quartimax, normalize=False)
        Phi = eye_k
    elif m == "equamax":
        kappa = float(k) / (2.0 * p)
        L, T_eff = _gpf_orth(A_base, lambda X: _vgq_cf(X, kappa), normalize=False)
        Phi = eye_k
    elif m == "parsimax":
        kappa = float(k - 1) / max(1.0, float(p + k - 2))
        L, T_eff = _gpf_orth(A_base, lambda X: _vgq_cf(X, kappa), normalize=False)
        Phi = eye_k
    elif m == "bentlerT":
        L, T_eff = _gpf_orth(A_base, _vgq_bentler, normalize=False)
        Phi = eye_k
    elif m == "geominT":
        L, T_eff = _gpf_orth(A_base, lambda X: _vgq_geomin(X, 0.01), normalize=False)
        Phi = eye_k
    elif m == "promax":
        L, Phi, T_eff = _promax_r(A_base, m=4, kaiser_wrap=kaiser_wrap)
    elif m in ("oblimin", "quartimin"):
        L, Phi, T_eff = _gpf_oblq(A_base, lambda X: _vgq_oblimin(X, 0.0), normalize=False)
    elif m == "biquartimin":
        L, Phi, T_eff = _gpf_oblq(A_base, _vgq_bimin, normalize=False)
    elif m == "simplimax":
        L, Phi, T_eff = _gpf_oblq(
            A_base,
            lambda X: _vgq_simplimax(X, p * max(1, k - 1)),
            normalize=False,
        )
    elif m == "bentlerQ":
        L, Phi, T_eff = _gpf_oblq(A_base, _vgq_bentler, normalize=False)
    elif m == "geominQ":
        L, Phi, T_eff = _gpf_oblq(A_base, lambda X: _vgq_geomin(X, 0.01), normalize=False)
    elif m == "cluster":
        L, Phi, T_eff = _cluster_rotate(A_base)
    else:
        raise ValueError(f"Unsupported rotation method: {method!r}")

    P, Phi, T_eff, ord_idx = _reorder_and_orient(L, Phi, T_eff, sort_cols=True, sort_by=sort_by)
    S = P @ Phi
    ss = np.sum(P * S, axis=0)
    return RotationResult(
        loadings=P,
        structure=S,
        phi=Phi,
        rot_mat=T_eff,
        ss_loadings=ss,
        order=ord_idx,
        method=m,
    )
