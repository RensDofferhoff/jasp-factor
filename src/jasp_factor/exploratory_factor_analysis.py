"""Exploratory Factor Analysis (`exploratoryFactorAnalysis`) for `jaspFactorNeo`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import optimize, stats

import jasp

from ._common import (
    _smc,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    compute_poly_cor,
    cov_to_cor,
    emit_bartlett_table,
    emit_kmo_table,
    emit_mardia_table,
    emit_matrix_table,
    emit_scores_output_columns,
    extract_var_types_from_envelope,
    nearest_pd,
    pa_suggested_count,
    pairwise_cov_cor,
    prepare_pca_efa_data,
    step_bartlett,
    step_kmo,
    step_mardia,
    step_parallel_analysis,
)
from ._plots import build_path_diagram, build_scree_plot
from ._rotations import rotate_loadings
from .principal_component_analysis import _sort_loadings_order


class ExploratoryFactorAnalysisOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list)
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    data_type: Literal["raw", "varianceCovariance"] = Field(
        default="raw", alias="dataType"
    )
    sample_size: int = Field(default=200, ge=2, alias="sampleSize")
    manual_number_of_factors: int = Field(
        default=1, ge=1, alias="manualNumberOfFactors"
    )
    factor_count_method: Literal["manual", "parallelAnalysis", "eigenAbove"] = Field(
        default="manual", alias="factorCountMethod"
    )
    eigenvalue_threshold: float = Field(default=1.0, alias="eigenvalueThreshold")
    parallel_analysis_threshold: Literal["percentile95", "mean"] = Field(
        default="percentile95", alias="parallelAnalysisThreshold"
    )
    parallel_analysis_iterations: int = Field(
        default=100, ge=2, alias="parallelAnalysisIterations"
    )
    rotation_method: Literal["orthogonal", "oblique"] = Field(
        default="oblique", alias="rotationMethod"
    )
    rotation_method_orthogonal: Literal[
        "none", "varimax", "quartimax", "bentlerT", "equamax", "geominT"
    ] = Field(default="none", alias="rotationMethodOrthogonal")
    rotation_method_oblique: Literal[
        "promax",
        "oblimin",
        "simplimax",
        "bentlerQ",
        "biquartimin",
        "cluster",
        "geominQ",
    ] = Field(default="promax", alias="rotationMethodOblique")
    base_decomposition_on: Literal[
        "correlationMatrix",
        "covarianceMatrix",
        "polychoricTetrachoricCorrelationMatrix",
    ] = Field(default="correlationMatrix", alias="baseDecompositionOn")
    na_action: Literal["pairwise", "listwise"] = Field(
        default="pairwise", alias="naAction"
    )
    factoring_method: Literal[
        "minimumResidual",
        "maximumLikelihood",
        "principalAxis",
        "ordinaryLeastSquares",
        "weightedLeastSquares",
        "generalizedLeastSquares",
        "minimumChiSquare",
        "minimumRank",
    ] = Field(default="minimumResidual", alias="factoringMethod")
    loadings_display_limit: float = Field(
        default=0.4, ge=0.0, le=1.0, alias="loadingsDisplayLimit"
    )
    loading_order: Literal["size", "variables"] = Field(
        default="size", alias="loadingOrder"
    )
    size: Any = None
    factor_structure: bool = Field(default=False, alias="factorStructure")
    factor_correlations: bool = Field(default=False, alias="factorCorrelations")
    fit_indices: bool = Field(default=False, alias="fitIndices")
    residual_matrix: bool = Field(default=False, alias="residualMatrix")
    path_diagram: bool = Field(default=False, alias="pathDiagram")
    scree_plot: bool = Field(default=False, alias="screePlot")
    scree_plot_parallel_analysis: bool = Field(
        default=True, alias="screePlotParallelAnalysis"
    )
    kaiser_meyer_olkin_test: bool = Field(default=False, alias="kaiserMeyerOlkinTest")
    bartlett_test: bool = Field(default=False, alias="bartlettTest")
    mardia_test: bool = Field(default=False, alias="mardiaTest")
    anti_image_correlation_matrix: bool = Field(
        default=False, alias="antiImageCorrelationMatrix"
    )
    score_saved_to_data: bool = Field(default=False, alias="scoreSavedToData")
    score_saved_to_data_prefix: str = Field(
        default="FA", alias="scoreSavedToDataPrefix"
    )
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")
    plot_width: int = Field(default=480, ge=100, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        out = extract_var_types_from_envelope(data, "variables")
        if isinstance(out, dict) and "loadingOrder" in out:
            lo = coerce_single_str(out["loadingOrder"])
            if lo in ("size", "variables"):
                out["loadingOrder"] = lo
        return out

    @field_validator("variables", "variables_types", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("score_saved_to_data_prefix", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("eigenvalue_threshold", "loadings_display_limit", mode="before")
    @classmethod
    def _v_flt(cls, v: Any) -> Any:
        return coerce_float(v)


_FM_PREFIX = {
    "minimumResidual": "MR",
    "maximumLikelihood": "ML",
    "principalAxis": "PA",
    "ordinaryLeastSquares": "OLS",
    "weightedLeastSquares": "WLS",
    "generalizedLeastSquares": "GLS",
    "minimumChiSquare": "MC",
    "minimumRank": "MRFA",
}


# ── Pure-NumPy/SciPy Factor Extraction Solvers ──────────────────────────────


def _eig_loadings_wls(S: np.ndarray, psi: np.ndarray, nf: int, *, floor_eps: bool = False) -> np.ndarray:
    S_star = S.copy()
    np.fill_diagonal(S_star, np.diag(S) - psi)
    evals, evecs = np.linalg.eigh(S_star)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    if floor_eps:
        eps_floor = 100.0 * float(np.finfo(np.float64).eps)
        evals = np.where(evals < float(np.finfo(np.float64).eps), eps_floor, evals)
    return evecs[:, :nf] * np.sqrt(np.maximum(evals[:nf], 0.0))[None, :]


def _faout_ml(S: np.ndarray, psi: np.ndarray, nf: int) -> np.ndarray:
    inv_s = 1.0 / np.sqrt(psi)
    S_star = (S * inv_s[:, None]) * inv_s[None, :]
    evals, evecs = np.linalg.eigh(S_star)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    L = evecs[:, :nf] * np.sqrt(np.maximum(evals[:nf] - 1.0, 0.0))[None, :]
    return np.sqrt(psi)[:, None] * L


def _reduced_evals(S: np.ndarray, L: np.ndarray) -> np.ndarray:
    S_red = S.copy()
    np.fill_diagonal(S_red, np.sum(L * L, axis=1))
    return np.linalg.eigvalsh(S_red)[::-1]


def _extract_minres(S: np.ndarray, nf: int, smc_vals: np.ndarray, upper: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = S.shape[0]
    diag_S = np.diag(S)
    parscale = 0.01
    start = np.clip(diag_S - smc_vals, 0.005, upper)
    tril = np.tril_indices(p, -1)

    def obj_grad(u_scaled: np.ndarray) -> tuple[float, np.ndarray]:
        psi = u_scaled * parscale
        L_res = _eig_loadings_wls(S, psi, nf, floor_eps=True)
        diff = S - (L_res @ L_res.T)
        val = float(np.sum(diff[tril] ** 2))
        L_gr = _eig_loadings_wls(S, psi, nf, floor_eps=False)
        grad = np.diag(L_gr @ L_gr.T) + psi - diag_S
        return val, grad * parscale

    res = optimize.minimize(
        obj_grad,
        start / parscale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.005 / parscale, upper / parscale)] * p,
        options={"ftol": 1e7 * float(np.finfo(np.float64).eps), "gtol": 0.0, "maxiter": 500},
    )
    psi = np.clip(res.x * parscale, 0.005, upper)
    L = _eig_loadings_wls(S, psi, nf)
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, _reduced_evals(S, L)


def _extract_ml(S: np.ndarray, nf: int, smc_vals: np.ndarray, upper: float, *, use_cov: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = S.shape[0]
    S_pd = S if use_cov else nearest_pd(S, corr=True, eps=1e-7)
    diag_S = np.diag(S_pd)
    parscale = 0.01
    start = np.clip(diag_S - smc_vals, 0.005, upper)

    def obj_grad(u_scaled: np.ndarray) -> tuple[float, np.ndarray]:
        psi = u_scaled * parscale
        inv_s = 1.0 / np.sqrt(psi)
        S_star = (S_pd * inv_s[:, None]) * inv_s[None, :]
        evals, evecs = np.linalg.eigh(S_star)
        idx = np.argsort(evals)[::-1]
        evals, evecs = evals[idx], evecs[:, idx]
        rem_vals = np.maximum(evals[nf:], 1e-12)
        val = float(np.sum(rem_vals - np.log(rem_vals) - 1.0))
        L_tmp = (np.sqrt(psi)[:, None] * evecs[:, :nf]) * np.sqrt(np.maximum(evals[:nf] - 1.0, 0.0))[None, :]
        g_diag = np.diag(L_tmp @ L_tmp.T) + psi - diag_S
        return val, (g_diag / (psi * psi)) * parscale

    res = optimize.minimize(
        obj_grad,
        start / parscale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.005 / parscale, upper / parscale)] * p,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
    )
    psi = np.clip(res.x * parscale, 0.005, upper)
    L = _faout_ml(S_pd, psi, nf)
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, _reduced_evals(S_pd, L)


def _extract_pa(S: np.ndarray, nf: int, smc_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diag_S = np.diag(S)
    h2 = np.maximum(smc_vals.copy(), 0.0)
    S_red = S.copy()
    L = np.zeros((S.shape[0], nf), dtype=np.float64)
    red_evals = np.zeros(S.shape[0], dtype=np.float64)
    comm = float(np.sum(h2))
    for _ in range(50):
        jasp.check_cancelled()
        np.fill_diagonal(S_red, h2)
        evals, evecs = np.linalg.eigh(S_red)
        idx = np.argsort(evals)[::-1]
        evals, evecs = evals[idx], evecs[:, idx]
        L = evecs[:, :nf] * np.sqrt(np.maximum(evals[:nf], 0.0))[None, :]
        h2_new = np.sum(L * L, axis=1)
        comm1 = float(np.sum(h2_new))
        red_evals = evals
        err = abs(comm - comm1)
        comm = comm1
        h2 = h2_new
        if err < 0.001:
            break
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, red_evals


def _extract_ols(S: np.ndarray, nf: int, smc_vals: np.ndarray, upper: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = S.shape[0]
    diag_S = np.diag(S)
    parscale = 0.01
    start = np.clip(diag_S - smc_vals, 0.005, upper)

    def obj(u_scaled: np.ndarray) -> float:
        psi = u_scaled * parscale
        L = _eig_loadings_wls(S, psi, nf, floor_eps=False)
        model = L @ L.T
        np.fill_diagonal(model, diag_S)
        diff = S - model
        return 0.5 * float(np.sum(diff * diff))

    res = optimize.minimize(
        obj,
        start / parscale,
        method="L-BFGS-B",
        bounds=[(0.005 / parscale, upper / parscale)] * p,
        options={"ftol": 1e7 * float(np.finfo(np.float64).eps), "gtol": 0.0, "maxiter": 500},
    )
    psi = np.clip(res.x * parscale, 0.005, upper)
    L = _eig_loadings_wls(S, psi, nf)
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, _reduced_evals(S, L)


def _extract_wls_gls_minchi(
    S: np.ndarray,
    nf: int,
    smc_vals: np.ndarray,
    upper: float,
    fm_kind: Literal["wls", "gls", "minchi"],
    np_obs: np.ndarray | None = None,
    *,
    use_cov: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted / Generalized Least Squares and MinChi matching `psych:::fac`."""
    p = S.shape[0]
    S_pd = S if use_cov else nearest_pd(S, corr=True, eps=1e-7)
    diag_S = np.diag(S_pd)
    try:
        S_inv = np.linalg.inv(S_pd)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.pinv(S_pd)
    sd_inv = 1.0 / np.where(np.abs(np.diag(S_inv)) > 1e-12, np.diag(S_inv), 1.0)
    parscale = 0.01
    start = np.clip(smc_vals, 0.005, upper)
    w_mat = np_obs if np_obs is not None else np.ones((p, p), dtype=np.float64)

    def obj_grad(u_scaled: np.ndarray) -> tuple[float, np.ndarray]:
        psi = u_scaled * parscale
        S_s = S_pd.copy()
        np.fill_diagonal(S_s, diag_S - psi)
        L_res = _eig_loadings_wls(S_pd, psi, nf, floor_eps=True)
        diff = S_s - (L_res @ L_res.T)
        if fm_kind == "wls":
            err = float(np.sum((sd_inv[:, None] * (diff * diff)) * sd_inv[None, :]))
        elif fm_kind == "gls":
            M = S_inv @ diff
            err = float(np.sum(M * M))
        else:
            res_mat = (diff * diff) * w_mat
            np.fill_diagonal(res_mat, 0.0)
            err = float(np.sum(res_mat))
        L_ml = _faout_ml(S_pd, psi, nf)
        g_mat = (L_ml @ L_ml.T) + np.diag(psi) - S_pd
        if fm_kind == "minchi":
            g_mat = g_mat * w_mat
        grad = np.diag(g_mat) / (psi * psi)
        return err, grad * parscale

    res = optimize.minimize(
        obj_grad,
        start / parscale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.005 / parscale, upper / parscale)] * p,
        options={"ftol": 1e7 * float(np.finfo(np.float64).eps), "gtol": 0.0, "maxiter": 500},
    )
    psi = np.clip(res.x * parscale, 0.005, upper)
    L = _faout_ml(S_pd, psi, nf) if fm_kind == "minchi" else _eig_loadings_wls(S_pd, psi, nf)
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, _reduced_evals(S_pd, L)


def _extract_minrank(S: np.ndarray, nf: int, *, use_cov: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum Rank Factor Analysis (`psych::MRFA` + `psych::glb.algebraic`)."""
    p = S.shape[0]
    S_pd = S if use_cov else nearest_pd(S, corr=True, eps=1e-7)
    diag_S = np.diag(S_pd).copy()
    ev0 = float(np.min(np.linalg.eigvalsh(S_pd)))
    psi = np.full(p, max(0.0, ev0 * 0.5), dtype=np.float64)

    for penalty in (10.0, 100.0, 1000.0, 1e4, 1e5, 1e6):
        jasp.check_cancelled()

        def obj_grad(pv: np.ndarray, pen: float = penalty) -> tuple[float, np.ndarray]:
            A = S_pd.copy()
            np.fill_diagonal(A, diag_S - pv)
            ev, ec = np.linalg.eigh(A)
            neg = np.minimum(ev, 0.0)
            val = -float(np.sum(pv)) + 0.5 * pen * float(np.sum(neg * neg))
            grad = -np.ones(p, dtype=np.float64) - pen * np.sum((ec * ec) * neg[None, :], axis=1)
            return val, grad

        res = optimize.minimize(
            obj_grad,
            psi,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, float(di)) for di in diag_S],
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 600},
        )
        psi = res.x

    L = _eig_loadings_wls(S_pd, psi, nf)
    uniq = diag_S - np.sum(L * L, axis=1)
    return L, uniq, _reduced_evals(S_pd, L)


@jasp.step(cache="auto")
def _step_efa_extract(
    mat_input: np.ndarray,
    pair_counts: np.ndarray | None,
    n_fac: int,
    fm_name: str,
    use_cov: bool,
    n_obs: int,
) -> dict[str, Any]:
    """Factor extraction step (decoupled from rotation & factor scores)."""
    M = 0.5 * (mat_input + mat_input.T)
    p = M.shape[0]
    k = min(max(1, int(n_fac)), p)

    # Factor correlation or covariance matrix directly (`psych::fa(..., covar=use_cov)`)
    R_cor = cov_to_cor(M) if use_cov else nearest_pd(M, corr=True, eps=1e-8)
    M_use = M if use_cov else R_cor

    evals_orig = np.linalg.eigvalsh(M_use)[::-1]
    if use_cov:
        try:
            M_inv_d = np.diag(np.linalg.inv(M_use))
        except np.linalg.LinAlgError:
            M_inv_d = np.diag(np.linalg.pinv(M_use))
        smc_vals = np.clip(
            np.diag(M_use) - 1.0 / np.maximum(M_inv_d, 1e-12),
            0.0,
            np.maximum(np.diag(M_use), 0.0),
        )
    else:
        smc_vals = _smc(M_use)
    upper = max(float(np.max(np.diag(M_use))), float(np.max(smc_vals)), 1.0)

    if fm_name == "minimumResidual":
        L_unrot, uniquenesses, red_evals = _extract_minres(M_use, k, smc_vals, upper)
    elif fm_name == "maximumLikelihood":
        L_unrot, uniquenesses, red_evals = _extract_ml(M_use, k, smc_vals, upper, use_cov=use_cov)
    elif fm_name == "principalAxis":
        L_unrot, uniquenesses, red_evals = _extract_pa(M_use, k, smc_vals)
    elif fm_name == "ordinaryLeastSquares":
        L_unrot, uniquenesses, red_evals = _extract_ols(M_use, k, smc_vals, upper)
    elif fm_name == "weightedLeastSquares":
        L_unrot, uniquenesses, red_evals = _extract_wls_gls_minchi(
            M_use, k, smc_vals, upper, "wls", use_cov=use_cov
        )
    elif fm_name == "generalizedLeastSquares":
        L_unrot, uniquenesses, red_evals = _extract_wls_gls_minchi(
            M_use, k, smc_vals, upper, "gls", use_cov=use_cov
        )
    elif fm_name == "minimumChiSquare":
        w_mat = pair_counts.astype(np.float64) if pair_counts is not None else np.full((p, p), float(n_obs))
        L_unrot, uniquenesses, red_evals = _extract_wls_gls_minchi(
            M_use, k, smc_vals, upper, "minchi", np_obs=w_mat, use_cov=use_cov
        )
    elif fm_name == "minimumRank":
        L_unrot, uniquenesses, red_evals = _extract_minrank(M_use, k, use_cov=use_cov)
    else:
        raise ValueError(f"Unsupported factoring method: {fm_name!r}")

    return {
        "M_use": M_use,
        "R_cor": R_cor,
        "evals_orig": evals_orig,
        "L_unrot": L_unrot,
        "uniquenesses": uniquenesses,
        "red_evals": red_evals,
        "k": k,
        "p": p,
    }


@jasp.step(cache="auto")
def _step_efa_rotate(
    ext: dict[str, Any],
    rotate: str,
    use_cov: bool,
    n_obs: int,
) -> dict[str, Any]:
    """Rotation & goodness-of-fit step (reuses cached extraction via STEP_REF; decoupled from scores)."""
    M_base = ext["M_use"]
    R_cor = ext["R_cor"]
    evals_orig = ext["evals_orig"]
    L_unrot = ext["L_unrot"]
    uniquenesses = ext["uniquenesses"]
    red_evals = ext["red_evals"]
    k = int(ext["k"])
    p = int(ext["p"])

    rot = rotate_loadings(L_unrot, rotate, kaiser_wrap=(rotate == "promax"), sort_by="vaf")
    L_pat = rot.loadings
    L_str = rot.structure
    Phi = rot.phi

    fac_names = [f"Factor {i + 1}" for i in range(k)]
    path_fac_names = [f"F{i + 1}" for i in range(k)]

    C_hat = L_pat @ Phi @ L_pat.T
    residual = M_base - C_hat

    # Fit indices matching `psych::fa.stats`
    dof = int(((p - k) ** 2 - p - k) // 2)
    C_impl = C_hat + np.diag(np.diag(residual))
    C_cor = cov_to_cor(C_impl) if use_cov else C_impl
    C_cor = nearest_pd(C_cor, corr=True, eps=1e-8)
    R_pd = nearest_pd(R_cor, corr=True, eps=1e-8)

    _, ld_r = np.linalg.slogdet(R_pd)
    _, ld_c = np.linalg.slogdet(C_cor)
    try:
        fmin = max(0.0, ld_c - ld_r + float(np.trace(R_pd @ np.linalg.inv(C_cor))) - p)
    except np.linalg.LinAlgError:
        fmin = 0.0
    if use_cov:
        S_pd = nearest_pd(M_base, corr=False, eps=1e-8)
        _, ld_s = np.linalg.slogdet(S_pd)
        f0_null = max(0.0, float(np.trace(S_pd)) - float(ld_s) - float(p))
    else:
        f0_null = max(0.0, -float(ld_r))

    bartlett_n = max(1.0, n_obs - 1.0 - (2.0 * p + 5.0) / 6.0 - (2.0 * k) / 3.0)
    null_bartlett_n = max(1.0, n_obs - 1.0 - (2.0 * p + 5.0) / 6.0)
    chisq: float | None = None
    pval: float | None = None
    rmsea: float | None = None
    rmsea_lo: float | None = None
    rmsea_hi: float | None = None
    tli: float | None = None
    cfi: float | None = None
    bic: float | None = None

    # SRMR (upper triangle including diagonal matching `exploratoryfactoranalysis.R`)
    iu = np.triu_indices(p, k=0)
    srmr = float(np.sqrt(np.mean((C_impl[iu] - M_base[iu]) ** 2)))

    if dof >= 0:
        chisq = float(max(0.0, bartlett_n * fmin))
        if dof > 0:
            pval = float(stats.chi2.sf(chisq, dof))
            null_dof = p * (p - 1) // 2
            null_chisq = float(max(0.0, null_bartlett_n * f0_null))
            M0 = float(f0_null) / float(max(null_dof, 1))
            Mm = fmin / float(dof)
            if null_dof > 0 and abs(M0 - 1.0 / bartlett_n) > 1e-12:
                tli = float((M0 - Mm) / (M0 - 1.0 / bartlett_n))
            d0 = null_chisq - null_dof
            dmod = chisq - dof
            denom_cfi = max(d0, dmod, 0.0)
            if denom_cfi > 0.0:
                cfi = float(1.0 - max(dmod, 0.0) / denom_cfi)
            bic = float(chisq - dof * math.log(max(n_obs, 2)))

            # RMSEA matching `psych::fa.stats`
            rmsea_sq = max(0.0, chisq / (n_obs * dof) - 1.0 / max(n_obs - 1, 1))
            rmsea = float(math.sqrt(rmsea_sq))

            # 90% CI via noncentral chi2 inversion over (n_obs - 1) * dof
            if stats.chi2.cdf(chisq, dof) > 0.95:
                nc_lo = float(
                    optimize.brentq(
                        lambda nc: float(stats.ncx2.cdf(chisq, dof, nc)) - 0.95,
                        0.0,
                        max(1000.0, chisq * 5.0),
                    )
                )
            else:
                nc_lo = 0.0
            if stats.chi2.cdf(chisq, dof) > 0.05:
                nc_hi = float(
                    optimize.brentq(
                        lambda nc: float(stats.ncx2.cdf(chisq, dof, nc)) - 0.05,
                        0.0,
                        max(1000.0, chisq * 5.0 + 200.0),
                    )
                )
            else:
                nc_hi = 0.0
            denom_ci = max(n_obs - 1, 1) * dof
            rmsea_lo = float(math.sqrt(max(0.0, nc_lo / denom_ci)))
            rmsea_hi = float(math.sqrt(max(0.0, nc_hi / denom_ci)))

    tot_eig = float(np.sum(evals_orig))
    if abs(tot_eig) <= 1e-12:
        tot_eig = float(p)
    unrot_eig = red_evals[:k]
    prop_unrot = unrot_eig / tot_eig
    cum_unrot = np.cumsum(prop_unrot)

    ss_rot = rot.ss_loadings
    prop_rot = ss_rot / tot_eig
    cum_rot = np.cumsum(prop_rot)

    return {
        "fac_names": fac_names,
        "path_fac_names": path_fac_names,
        "loadings": L_pat,
        "structure": L_str,
        "phi": Phi,
        "uniquenesses": uniquenesses,
        "residual": residual,
        "red_evals": red_evals,
        "unrot_eig": unrot_eig,
        "prop_unrot": prop_unrot,
        "cum_unrot": cum_unrot,
        "ss_rot": ss_rot,
        "prop_rot": prop_rot,
        "cum_rot": cum_rot,
        "dof": dof,
        "chisq": chisq,
        "pval": pval,
        "rmsea": rmsea,
        "rmsea_lo": rmsea_lo,
        "rmsea_hi": rmsea_hi,
        "tli": tli,
        "cfi": cfi,
        "bic": bic,
        "srmr": srmr,
    }


def _compute_efa_scores(
    X_raw: np.ndarray,
    M_base: np.ndarray,
    L_str: np.ndarray,
    use_cov: bool,
) -> np.ndarray | None:
    if X_raw.shape[0] == 0:
        return None
    row_any = np.any(np.isfinite(X_raw), axis=1)
    if not np.any(row_any):
        return None
    means = np.nanmean(X_raw, axis=0, keepdims=True)
    means = np.where(np.isfinite(means), means, 0.0)
    Xc = X_raw - means
    if not use_cov:
        sds = np.nanstd(X_raw, axis=0, ddof=1, keepdims=True)
        sds = np.where(np.isfinite(sds) & (sds > 1e-12), sds, 1.0)
        Xc = Xc / sds
    col_meds = np.nanmedian(Xc, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
    miss = ~np.isfinite(Xc)
    if np.any(miss):
        Xc = Xc.copy()
        r_m, c_m = np.where(miss)
        Xc[r_m, c_m] = col_meds[c_m]
    try:
        W = np.linalg.solve(nearest_pd(M_base, corr=not use_cov, eps=1e-8), L_str)
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(M_base) @ L_str
    scores = Xc @ W
    scores[~row_any, :] = np.nan
    return scores


@jasp.analysis(
    "exploratoryFactorAnalysis",
    options_model=ExploratoryFactorAnalysisOptions,
)
def exploratoryFactorAnalysis(
    data: jasp.Dataset, opts: ExploratoryFactorAnalysisOptions
) -> jasp.Report:
    report = jasp.Report()

    if len(opts.variables) < 2:
        report.callout(
            id="hint",
            content="Assign at least two variables to perform Exploratory Factor Analysis.",
            level="info",
            title="Exploratory Factor Analysis",
        )
        return report

    prep = prepare_pca_efa_data(
        data,
        opts.variables,
        declared_types=opts.variables_types,
        data_type=opts.data_type,
        na_action=opts.na_action,
        sample_size=opts.sample_size,
        manual_count=(
            opts.manual_number_of_factors
            if opts.factor_count_method == "manual"
            else None
        ),
        count_label="factors",
    )

    use_poly = (
        opts.data_type == "raw"
        and opts.base_decomposition_on == "polychoricTetrachoricCorrelationMatrix"
        and any(t in ("ordinal", "nominal") for t in prep.var_types)
    )
    use_cov = opts.base_decomposition_on == "covarianceMatrix"

    pair_counts: np.ndarray | None = None
    if use_poly:
        assert prep.X is not None
        cor_mat = compute_poly_cor(prep.X, prep.var_types, tuple(prep.amap.display))
        decomp_mat = cor_mat
    elif opts.data_type == "varianceCovariance":
        assert prep.cov_mat is not None
        cor_mat = cov_to_cor(prep.cov_mat)
        decomp_mat = prep.cov_mat if use_cov else cor_mat
    else:
        assert prep.X is not None
        cor_mat, pair_counts = pairwise_cov_cor(prep.X, corr=True)
        if use_cov:
            decomp_mat, _ = pairwise_cov_cor(prep.X, corr=False)
        else:
            decomp_mat = cor_mat

    need_pa = opts.factor_count_method == "parallelAnalysis" or (
        opts.scree_plot and opts.scree_plot_parallel_analysis
    )
    pa_res = (
        step_parallel_analysis(
            cor_mat,
            prep.n_obs,
            fa_method="fa",
            n_iter=opts.parallel_analysis_iterations,
            set_seed=opts.set_seed,
            seed=opts.seed,
        )
        if need_pa
        else None
    )

    p = len(opts.variables)
    if opts.factor_count_method == "parallelAnalysis":
        assert pa_res is not None
        n_fac = max(
            1,
            pa_suggested_count(
                pa_res["real_eig"], pa_res["thresholds"][opts.parallel_analysis_threshold]
            ),
        )
    elif opts.factor_count_method == "eigenAbove":
        ev = np.linalg.eigvalsh(cor_mat)[::-1]
        n_fac = max(1, int(np.sum(ev > opts.eigenvalue_threshold)))
    else:
        n_fac = int(opts.manual_number_of_factors)
    n_fac = min(n_fac, p)

    rotate = (
        opts.rotation_method_orthogonal
        if opts.rotation_method == "orthogonal"
        else opts.rotation_method_oblique
    )

    ext = _step_efa_extract(
        decomp_mat,
        pair_counts if opts.factoring_method == "minimumChiSquare" else None,
        n_fac,
        opts.factoring_method,
        use_cov,
        prep.n_obs,
    )
    fit_rot = _step_efa_rotate(ext, rotate, use_cov, prep.n_obs)
    scores_arr = (
        _compute_efa_scores(prep.X, ext["M_use"], fit_rot["structure"], use_cov)
        if (opts.score_saved_to_data and opts.data_type == "raw" and prep.X is not None)
        else None
    )
    fit = {**fit_rot, "scores": scores_arr}

    fac_names: list[str] = list(fit["fac_names"])
    path_fac_names: list[str] = list(fit.get("path_fac_names", [f"F{i + 1}" for i in range(len(fac_names))]))
    L_pat = np.asarray(fit["loadings"], dtype=np.float64)
    L_str = np.asarray(fit["structure"], dtype=np.float64)
    Phi = np.asarray(fit["phi"], dtype=np.float64)
    uniquenesses = np.asarray(fit["uniquenesses"], dtype=np.float64)
    residual = np.asarray(fit["residual"], dtype=np.float64)
    red_evals = np.asarray(fit["red_evals"], dtype=np.float64)
    k = L_pat.shape[1]

    # 1. Assumption checks
    if opts.kaiser_meyer_olkin_test or opts.anti_image_correlation_matrix:
        kmo_res = step_kmo(cor_mat)
        if opts.kaiser_meyer_olkin_test:
            emit_kmo_table(report, kmo_res, prep.amap.display)
        if opts.anti_image_correlation_matrix:
            emit_matrix_table(
                report,
                "assumptions/anti_image",
                "Anti-Image Correlation Matrix",
                np.asarray(kmo_res["anti_image"], dtype=np.float64),
                prep.amap.display,
                lower_tri_only=True,
            )

    if opts.bartlett_test:
        if prep.n_obs < 3:
            report.callout(
                id="assumptions/bartlett",
                title="Bartlett's Test",
                content=f"Not enough valid cases ({prep.n_obs}) to run this analysis",
                level="error",
            )
        elif p > prep.n_obs:
            report.callout(
                id="assumptions/bartlett",
                title="Bartlett's Test",
                content="Data not valid: there are more variables than observations",
                level="error",
            )
        else:
            bar_res = step_bartlett(cor_mat, prep.n_obs)
            emit_bartlett_table(report, bar_res)

    if opts.mardia_test and opts.data_type == "raw" and prep.X is not None:
        mar_res = step_mardia(prep.X)
        emit_mardia_table(report, mar_res)

    # 2. Chi-Squared Test
    gof_fn = (
        [jasp.Footnote(id="fn1", text="Degrees of freedom below 0, model is unidentified.")]
        if int(fit["dof"]) < 0
        else []
    )
    report.table(
        id="goodness_of_fit",
        title="Chi-Squared Test",
        columns=[
            jasp.TableColumn(key="model", label="", type="string"),
            jasp.TableColumn(key="chisq", label="Value", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ],
        rows=[
            {
                "model": "Model",
                "chisq": float(fit["chisq"]) if fit["chisq"] is not None else None,
                "df": int(fit["dof"]),
                "p": float(fit["pval"]) if fit["pval"] is not None else None,
            }
        ],
        footnotes=gof_fn,
    )

    # 3. Factor Loadings
    order_idx = _sort_loadings_order(
        L_pat, opts.loadings_display_limit, opts.loading_order
    )
    l_cols = [jasp.TableColumn(key="variable", label="", type="string")]
    for i, fname in enumerate(fac_names):
        l_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=fname, type="number"))
    l_cols.append(jasp.TableColumn(key="uniqueness", label="Uniqueness", type="number"))

    l_rows: list[dict[str, Any]] = []
    for ri in order_idx:
        row: dict[str, Any] = {"variable": prep.amap.display[ri]}
        for ci in range(k):
            v = float(L_pat[ri, ci])
            row[f"c{ci + 1}"] = (
                v if math.isfinite(v) and abs(v) >= opts.loadings_display_limit else None
            )
        row["uniqueness"] = float(uniquenesses[ri])
        l_rows.append(row)

    if opts.rotation_method == "orthogonal" and opts.rotation_method_orthogonal == "none":
        rot_fn = "No rotation method applied."
    elif k == 1:
        rot_fn = "No rotation applied, because there is only one factor."
    else:
        rot_fn = f"Applied rotation method is {rotate}."

    report.table(
        id="loadings",
        title=(
            "Factor Loadings (Pattern Matrix)"
            if opts.rotation_method == "oblique"
            else "Factor Loadings"
        ),
        columns=l_cols,
        rows=l_rows,
        footnotes=[jasp.Footnote(id="fn1", text=rot_fn)],
    )

    # 4. Structure Matrix (oblique only)
    if opts.factor_structure and opts.rotation_method == "oblique":
        s_cols = [jasp.TableColumn(key="variable", label="", type="string")]
        for i, fname in enumerate(fac_names):
            s_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=fname, type="number"))
        s_rows: list[dict[str, Any]] = []
        for ri in range(L_str.shape[0]):
            row = {"variable": prep.amap.display[ri]}
            for ci in range(k):
                v = float(L_str[ri, ci])
                row[f"c{ci + 1}"] = (
                    v if math.isfinite(v) and abs(v) >= opts.loadings_display_limit else None
                )
            s_rows.append(row)
        s_fn = (
            "No rotation applied, because there is only one factor."
            if k == 1
            else f"Applied rotation method is {opts.rotation_method_oblique}."
        )
        report.table(
            id="structure",
            title="Factor Loadings (Structure Matrix)",
            columns=s_cols,
            rows=s_rows,
            footnotes=[jasp.Footnote(id="fn1", text=s_fn)],
        )

    # 5. Factor Characteristics
    rotated = rotate != "none"
    e_cols = [jasp.TableColumn(key="factor", label="", type="string")]
    if rotated:
        e_cols.extend(
            [
                jasp.TableColumn(
                    key="eigenvalue_unrotated",
                    label="Eigenvalue",
                    type="number",
                    overtitle="Unrotated solution",
                ),
                jasp.TableColumn(
                    key="prop_var_unrotated",
                    label="Proportion var.",
                    type="number",
                    overtitle="Unrotated solution",
                ),
                jasp.TableColumn(
                    key="cum_var_unrotated",
                    label="Cumulative",
                    type="number",
                    overtitle="Unrotated solution",
                ),
                jasp.TableColumn(
                    key="ss_rotated",
                    label="SumSq. Loadings",
                    type="number",
                    overtitle="Rotated solution",
                ),
                jasp.TableColumn(
                    key="prop_var_rotated",
                    label="Proportion var.",
                    type="number",
                    overtitle="Rotated solution",
                ),
                jasp.TableColumn(
                    key="cum_var_rotated",
                    label="Cumulative",
                    type="number",
                    overtitle="Rotated solution",
                ),
            ]
        )
    else:
        e_cols.extend(
            [
                jasp.TableColumn(
                    key="eigenvalue_unrotated", label="SumSq. Loadings", type="number"
                ),
                jasp.TableColumn(
                    key="prop_var_unrotated", label="Proportion var.", type="number"
                ),
                jasp.TableColumn(
                    key="cum_var_unrotated", label="Cumulative", type="number"
                ),
            ]
        )

    e_rows: list[dict[str, Any]] = []
    for i in range(k):
        row = {
            "factor": fac_names[i],
            "eigenvalue_unrotated": float(fit["unrot_eig"][i]),
            "prop_var_unrotated": float(fit["prop_unrot"][i]),
            "cum_var_unrotated": float(fit["cum_unrot"][i]),
        }
        if rotated:
            row["ss_rotated"] = float(fit["ss_rot"][i])
            row["prop_var_rotated"] = float(fit["prop_rot"][i])
            row["cum_var_rotated"] = float(fit["cum_rot"][i])
        e_rows.append(row)

    e_fns = (
        [
            jasp.Footnote(
                id="fn1",
                text="With an oblique rotation, the sums of squared loadings take the factor correlations into account (sum of pattern \u00d7 structure loadings).",
            )
        ]
        if (opts.rotation_method == "oblique" and k > 1)
        else []
    )
    report.table(
        id="eigen",
        title="Factor Characteristics",
        columns=e_cols,
        rows=e_rows,
        footnotes=e_fns,
    )

    # 6. Factor Correlations (oblique only)
    if opts.factor_correlations and opts.rotation_method == "oblique":
        c_cols = [jasp.TableColumn(key="factor", label="", type="string")]
        for i, fname in enumerate(fac_names):
            c_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=fname, type="number"))
        c_rows = []
        for i, fname in enumerate(fac_names):
            row = {"factor": fname}
            for j in range(k):
                v = float(Phi[i, j])
                row[f"c{j + 1}"] = 0.0 if abs(v) < 1e-14 else v
            c_rows.append(row)
        report.table(
            id="correlations",
            title="Factor Correlations",
            columns=c_cols,
            rows=c_rows,
        )

    # 7. Additional Fit Indices
    if opts.fit_indices:
        report.table(
            id="fit",
            title="Additional fit indices",
            columns=[
                jasp.TableColumn(key="chisq", label="\u03a7\u00b2", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
                jasp.TableColumn(key="rmsea", label="RMSEA", type="number"),
                jasp.TableColumn(
                    key="rmsea_lo",
                    label="Lower",
                    type="number",
                    overtitle="RMSEA 90% CI",
                ),
                jasp.TableColumn(
                    key="rmsea_hi",
                    label="Upper",
                    type="number",
                    overtitle="RMSEA 90% CI",
                ),
                jasp.TableColumn(key="srmr", label="SRMR", type="number"),
                jasp.TableColumn(key="tli", label="TLI", type="number"),
                jasp.TableColumn(key="cfi", label="CFI", type="number"),
                jasp.TableColumn(key="bic", label="BIC", type="number"),
            ],
            rows=[
                {
                    "chisq": fit["chisq"],
                    "df": fit["dof"],
                    "p": fit["pval"],
                    "rmsea": fit["rmsea"],
                    "rmsea_lo": fit["rmsea_lo"],
                    "rmsea_hi": fit["rmsea_hi"],
                    "srmr": fit["srmr"],
                    "tli": fit["tli"],
                    "cfi": fit["cfi"],
                    "bic": fit["bic"],
                }
            ],
        )

    # 8. Residual Matrix
    if opts.residual_matrix:
        emit_matrix_table(
            report, "residual", "Residual Matrix", residual, prep.amap.display
        )

    # 9. Plots
    if opts.scree_plot:
        thr_key = opts.parallel_analysis_threshold
        sim_thr = (
            pa_res["thresholds"][thr_key]
            if (pa_res is not None and opts.scree_plot_parallel_analysis)
            else None
        )
        sim_lbl = (
            "Simulated data (mean)"
            if thr_key == "mean"
            else "Simulated data (95th percentile)"
        )
        sc_chart = build_scree_plot(
            red_evals,
            sim_eigs=sim_thr,
            sim_label=sim_lbl,
            threshold=opts.eigenvalue_threshold,
            x_label="Factor",
            width=opts.plot_width,
            height=opts.plot_height,
        )
        if sc_chart is not None:
            report.plot(
                "plots/scree",
                "Scree Plot",
                sc_chart,
                width=opts.plot_width,
                height=opts.plot_height,
            )

    if opts.path_diagram:
        fcor = Phi if (k > 1 and opts.rotation_method == "oblique") else None
        p_h = max(320, int(round(1 + 299 * (len(prep.amap.display) / 5.0))))
        p_chart = build_path_diagram(
            L_pat,
            factor_labels=path_fac_names,
            indicator_labels=prep.amap.display,
            factor_cor=fcor,
            resid_var=uniquenesses,
            cutoff=opts.loadings_display_limit,
            show_params=True,
            show_variances=True,
            rotated=True,
            width=540,
            height=p_h,
        )
        if p_chart is not None:
            report.plot(
                "plots/path", "Path Diagram", p_chart, width=540, height=p_h
            )

    # 10. Save factor scores to dataset
    if (
        opts.score_saved_to_data
        and opts.data_type == "raw"
        and fit["scores"] is not None
    ):
        scores_mat = np.asarray(fit["scores"], dtype=np.float64)
        score_mask = (
            np.ones(prep.nrow_all, dtype=bool)
            if (opts.na_action == "pairwise" and scores_mat.shape[0] == prep.nrow_all)
            else prep.complete_mask
        )
        emit_scores_output_columns(
            report,
            scores_mat,
            prefix=opts.score_saved_to_data_prefix,
            col_suffixes=[str(i + 1) for i in range(scores_mat.shape[1])],
            complete_mask=score_mask,
            nrow_all=prep.nrow_all,
            data=data,
            rids=prep.rids,
            key_prefix="fa_score",
        )

    return report
