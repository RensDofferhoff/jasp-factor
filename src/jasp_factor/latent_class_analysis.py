"""Latent Class Analysis (`latentClassAnalysis`) for `jaspFactorNeo`."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import optimize

import jasp

from ._common import (
    coerce_single_str,
    coerce_str_list,
    emit_scores_output_columns,
    make_alias_map,
    safe_std,
    series_to_numeric_array,
    unwrap_qml,
)
from ._plots import build_lca_profile_plot


class LatentClassAnalysisOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    indicators: list[str] = Field(default_factory=list)
    indicators_types: list[str] = Field(default_factory=list, alias="indicators.types")
    covariates: list[str] = Field(default_factory=list)
    number_of_classes: int = Field(default=1, ge=1, alias="numberOfClasses")
    model_selection: Literal["all", "bic", "aic", "manual"] = Field(
        default="all", alias="modelSelection"
    )
    selected_classes: int = Field(default=1, ge=1, alias="selectedClasses")
    number_of_random_starts: int = Field(
        default=1, ge=1, alias="numberOfRandomStarts"
    )
    max_iterations: int = Field(default=1000, ge=1, alias="maxIterations")
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")
    na_action: Literal["include", "listwise"] = Field(
        default="include", alias="naAction"
    )
    item_response_probabilities: bool = Field(
        default=True, alias="itemResponseProbabilities"
    )
    item_response_probabilities_plot: bool = Field(
        default=False, alias="itemResponseProbabilitiesPlot"
    )
    item_response_probabilities_plot_label_rotation: bool = Field(
        default=False, alias="itemResponseProbabilitiesPlotLabelRotation"
    )
    item_response_probabilities_plot_legend: bool = Field(
        default=False, alias="itemResponseProbabilitiesPlotLegend"
    )
    number_of_classes_saved_to_data: int = Field(
        default=1, ge=1, alias="numberOfClassesSavedToData"
    )
    class_probability_saved_to_data: bool = Field(
        default=False, alias="classProbabilitySavedToData"
    )
    class_probability_saved_to_data_prefix: str = Field(
        default="classProb", alias="classProbabilitySavedToDataPrefix"
    )
    classification_saved_to_data: bool = Field(
        default=False, alias="classificationSavedToData"
    )
    classification_saved_to_data_column: str = Field(
        default="classAssignment", alias="classificationSavedToDataColumn"
    )
    plot_width: int = Field(default=480, ge=100, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_and_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        legacy_map = {
            "nrep": "numberOfRandomStarts",
            "missingValues": "naAction",
            "rotatePlotLabels": "itemResponseProbabilitiesPlotLabelRotation",
            "showLevelsLegend": "itemResponseProbabilitiesPlotLegend",
            "saveForClasses": "numberOfClassesSavedToData",
            "saveClassProbabilities": "classProbabilitySavedToData",
            "saveClassProbabilitiesPrefix": "classProbabilitySavedToDataPrefix",
            "saveClassification": "classificationSavedToData",
            "saveClassificationColumn": "classificationSavedToDataColumn",
        }
        for old_k, new_k in legacy_map.items():
            if old_k in out and new_k not in out:
                out[new_k] = out[old_k]
        return out

    @field_validator("indicators", "indicators_types", "covariates", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "class_probability_saved_to_data_prefix",
        "classification_saved_to_data_column",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)


def _encode_indicator_series(series: pl.Series) -> tuple[np.ndarray, list[str]]:
    """Encode indicator series into 0-based integer codes (-1 for missing) and ordered level labels."""
    dt = series.dtype
    raw = series.to_list()

    if isinstance(dt, pl.Enum):
        lvls = [str(c) for c in dt.categories.to_list()]
        lvl_map = {lv: i for i, lv in enumerate(lvls)}
        codes = np.array(
            [-1 if v is None else lvl_map.get(str(v), -1) for v in raw], dtype=np.int32
        )
        return codes, lvls

    # Collect non-missing string representations
    non_miss: list[str] = []
    str_vals: list[str | None] = []
    for v in raw:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            str_vals.append(None)
        else:
            s = str(v)
            if s == "":
                str_vals.append(None)
            else:
                str_vals.append(s)
                non_miss.append(s)

    uniq = set(non_miss)
    if dt.is_integer() or dt.is_float():
        # Sort numerically if numeric column
        num_uniq = sorted(
            {float(v) for v in raw if v is not None and not (isinstance(v, float) and math.isnan(v))}
        )
        lvls = [
            str(int(x)) if x.is_integer() else str(x)
            for x in num_uniq
        ]
        num_map = {x: i for i, x in enumerate(num_uniq)}
        codes = np.array(
            [
                -1
                if (v is None or (isinstance(v, float) and math.isnan(v)))
                else num_map[float(v)]
                for v in raw
            ],
            dtype=np.int32,
        )
        return codes, lvls

    lvls = sorted(uniq)
    lvl_map = {lv: i for i, lv in enumerate(lvls)}
    codes = np.array(
        [-1 if s is None else lvl_map[s] for s in str_vals], dtype=np.int32
    )
    return codes, lvls


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _fit_concomitant_multinomial(
    X_cov: np.ndarray,
    post: np.ndarray,
    beta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """M-step multinomial logistic regression for class priors given standardized covariates (with intercept)."""
    N, D = X_cov.shape
    K = post.shape[1]
    if K <= 1:
        return np.zeros((D, 0), dtype=np.float64), np.ones((N, 1), dtype=np.float64)

    x0 = (
        beta_init.ravel()
        if beta_init is not None and beta_init.shape == (D, K - 1)
        else np.zeros(D * (K - 1), dtype=np.float64)
    )

    def obj_grad(b_flat: np.ndarray) -> tuple[float, np.ndarray]:
        B = b_flat.reshape((D, K - 1))
        logits = np.column_stack((np.zeros(N, dtype=np.float64), X_cov @ B))
        P = _softmax_rows(logits)
        # Negative log-likelihood + tiny ridge for separability safety
        nll = -float(np.sum(post * np.log(np.maximum(P, 1e-300)))) + 1e-5 * float(np.sum(B * B))
        diff = P[:, 1:] - post[:, 1:]
        grad = X_cov.T @ diff + 2e-5 * B
        return nll, grad.ravel()

    res = optimize.minimize(obj_grad, x0, jac=True, method="BFGS")
    B_opt = res.x.reshape((D, K - 1))
    logits = np.column_stack((np.zeros(N, dtype=np.float64), X_cov @ B_opt))
    return B_opt, _softmax_rows(logits)


def _deterministic_kmodes_init(
    Y: np.ndarray,
    C_list: list[int],
    K: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Deterministic spectral / k-modes warm-start over one-hot indicator matrix."""
    N, J = Y.shape
    if K <= 1 or N <= K:
        pi = np.full(K, 1.0 / max(K, 1), dtype=np.float64)
        probs = [np.full((K, cj), 1.0 / cj, dtype=np.float64) for cj in C_list]
        return pi, probs

    # One-hot encode observed categorical responses
    tot_c = sum(C_list)
    Z = np.zeros((N, tot_c), dtype=np.float64)
    col_off = 0
    for j, cj in enumerate(C_list):
        obs = Y[:, j] >= 0
        if np.any(obs):
            Z[obs, col_off + Y[obs, j]] = 1.0
        col_off += cj

    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    # Deterministic farthest-first seeding in top SVD subspace + Lloyd refinement
    try:
        U, svals, _ = np.linalg.svd(Zc, full_matrices=False)
        dim = min(K, U.shape[1])
        emb = U[:, :dim] * svals[:dim][None, :]
    except np.linalg.LinAlgError:
        emb = Zc

    norms2 = np.sum(emb * emb, axis=1)
    seeds = [int(np.argmax(norms2))]
    min_d2 = np.sum((emb - emb[seeds[0]]) ** 2, axis=1)
    for _ in range(1, K):
        nxt = int(np.argmax(min_d2))
        seeds.append(nxt)
        d2 = np.sum((emb - emb[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    centers = Z[seeds].copy()
    labels = np.zeros(N, dtype=np.int32)
    for _ in range(12):
        # Squared Euclidean distance on one-hot rows equals Hamming mismatch count
        dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k_i in range(K):
            mask = labels == k_i
            if np.any(mask):
                centers[k_i] = np.mean(Z[mask], axis=0)

    # Convert cluster assignments into Laplace-smoothed (pi, probs)
    counts_k = np.bincount(labels, minlength=K).astype(np.float64) + 1.0
    pi = counts_k / float(np.sum(counts_k))
    probs: list[np.ndarray] = []
    for j, cj in enumerate(C_list):
        pj = np.full((K, cj), 0.5, dtype=np.float64)
        m_j = Y[:, j] >= 0
        if np.any(m_j):
            for k_i in range(K):
                mk = m_j & (labels == k_i)
                if np.any(mk):
                    pj[k_i] += np.bincount(Y[mk, j], minlength=cj).astype(np.float64)
        pj /= np.sum(pj, axis=1, keepdims=True)
        probs.append(pj)
    return pi, probs


def _em_single_start(
    Y: np.ndarray,
    C_list: list[int],
    K: int,
    max_iter: int,
    rng: np.random.Generator,
    X_cov: np.ndarray | None = None,
    *,
    init_pi: np.ndarray | None = None,
    init_probs: list[np.ndarray] | None = None,
    dirichlet_alpha: float = 1.0,
) -> tuple[float, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray | None]:
    N, J = Y.shape
    obs_masks = [Y[:, j] >= 0 for j in range(J)]

    if init_pi is not None and init_probs is not None:
        pi = init_pi.copy()
        probs = [p.copy() for p in init_probs]
    else:
        pi = rng.dirichlet(np.ones(K)) if K > 1 else np.array([1.0], dtype=np.float64)
        probs = [
            rng.dirichlet(np.full(C_list[j], float(dirichlet_alpha)), size=K)
            for j in range(J)
        ]
    beta: np.ndarray | None = None
    pi_n = np.broadcast_to(pi[None, :], (N, K)).copy()
    if X_cov is not None and K > 1:
        beta = np.zeros((X_cov.shape[1], K - 1), dtype=np.float64)

    ll_prev = -math.inf
    post = np.full((N, K), 1.0 / K, dtype=np.float64)
    ll = -math.inf

    for _it in range(max_iter):
        jasp.check_cancelled()
        # E-step in log space
        log_post = np.log(np.maximum(pi_n, 1e-300)).copy()
        for j in range(J):
            lp = np.log(np.maximum(probs[j], 1e-300))  # (K, C_j)
            m_j = obs_masks[j]
            if np.all(m_j):
                log_post += lp[:, Y[:, j]].T
            elif np.any(m_j):
                log_post[m_j, :] += lp[:, Y[m_j, j]].T

        mx = np.max(log_post, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(log_post - mx), axis=1))
        ll = float(np.sum(lse))
        post = np.exp(log_post - lse[:, None])

        if abs(ll - ll_prev) < 1e-10:
            break
        ll_prev = ll

        # M-step
        if X_cov is not None and K > 1:
            beta, pi_n = _fit_concomitant_multinomial(X_cov, post, beta)
            pi = np.mean(pi_n, axis=0)
        else:
            nk = np.sum(post, axis=0)
            pi = nk / float(N)
            pi_n = np.broadcast_to(pi[None, :], (N, K))

        for j in range(J):
            m_j = obs_masks[j]
            y_j = Y[m_j, j]
            post_j = post[m_j, :]
            nk_j = np.sum(post_j, axis=0)
            counts = np.zeros((K, C_list[j]), dtype=np.float64)
            for c in range(C_list[j]):
                c_mask = y_j == c
                if np.any(c_mask):
                    counts[:, c] = np.sum(post_j[c_mask, :], axis=0)
            probs[j] = counts / np.maximum(nk_j[:, None], 1e-300)

    return ll, pi, probs, post, beta


def _empirical_pi_se(
    Y: np.ndarray,
    C_list: list[int],
    pi: np.ndarray,
    probs: list[np.ndarray],
    post: np.ndarray,
) -> np.ndarray | None:
    """Empirical observed information standard errors for class prevalences (`poLCA:::poLCA.se`)."""
    N, J = Y.shape
    K = len(pi)
    if K <= 1:
        return None
    s_cols: list[np.ndarray] = []
    # Match poLCA:::poLCA.se exact logit-score parameterization & column ordering
    for r in range(K):
        for j in range(J):
            m_j = (Y[:, j] >= 0).astype(np.float64)
            for c in range(1, C_list[j]):
                ind_c = ((Y[:, j] == c).astype(np.float64)) * m_j
                s_cols.append(post[:, r] * (ind_c - probs[j][r, c]) * m_j)
    n_lo = len(s_cols)
    for r in range(1, K):
        s_cols.append(post[:, r] - pi[r])
    if n_lo + (K - 1) <= 0:
        return None
    S_mat = np.column_stack(s_cols)
    info = S_mat.T @ S_mat
    rcond = math.sqrt(float(np.finfo(np.float64).eps))
    try:
        VCE = np.linalg.pinv(info, rcond=rcond)
    except np.linalg.LinAlgError:
        return None
    VCE_beta = VCE[n_lo:, n_lo:]
    ptp_mean = np.diag(pi) - np.outer(pi, pi)
    Jac_mix = ptp_mean[:, 1:]
    VCE_mix = Jac_mix @ VCE_beta @ Jac_mix.T
    diag_v = np.diag(VCE_mix)
    return np.array([math.sqrt(v) if v >= 0.0 else 0.0 for v in diag_v], dtype=np.float64)


def _compute_gof_stats(
    Y: np.ndarray,
    C_list: list[int],
    pi: np.ndarray,
    probs: list[np.ndarray],
    npar: int,
) -> tuple[float, float, int]:
    """Compute G^2, Pearson Chi^2, and residual df across response patterns."""
    N, J = Y.shape
    K = len(pi)
    W = int(np.prod(C_list))
    df = int(min(N, W - 1) - npar)

    # Filter complete-indicator patterns for contingency-table G^2 / X^2
    comp_mask = np.all(Y >= 0, axis=1)
    Y_c = Y[comp_mask]
    N_c = int(Y_c.shape[0])
    if N_c == 0:
        return 0.0, 0.0, df

    obs_counts: dict[tuple[int, ...], int] = {}
    for row in Y_c:
        t = tuple(int(v) for v in row)
        obs_counts[t] = obs_counts.get(t, 0) + 1

    gsq = 0.0
    if W <= 100_000:
        # Vectorized cell probability computation over all W cells
        patterns = np.array(
            list(itertools.product(*[range(c) for c in C_list])), dtype=np.int32
        )
        p_cell = np.zeros(len(patterns), dtype=np.float64)
        for k in range(K):
            pk = np.full(len(patterns), float(pi[k]), dtype=np.float64)
            for j in range(J):
                pk *= probs[j][k, patterns[:, j]]
            p_cell += pk
        exp_vec = N_c * p_cell
        obs_vec = np.array(
            [obs_counts.get(tuple(int(v) for v in pat), 0) for pat in patterns],
            dtype=np.float64,
        )
        pos_obs = (obs_vec > 0.0) & (exp_vec > 0.0)
        gsq = float(2.0 * np.sum(obs_vec[pos_obs] * np.log(obs_vec[pos_obs] / exp_vec[pos_obs])))
        pos_exp = exp_vec > 0.0
        chisq = float(np.sum(((obs_vec[pos_exp] - exp_vec[pos_exp]) ** 2) / exp_vec[pos_exp]))
    else:
        # Large-table fallback: exact G^2 on observed cells, Pearson X^2 summing residual expected mass
        sum_exp_obs = 0.0
        chisq_obs = 0.0
        for pat, obs_c in obs_counts.items():
            p_c = 0.0
            for k in range(K):
                pk = float(pi[k])
                for j, c_idx in enumerate(pat):
                    pk *= float(probs[j][k, c_idx])
                p_c += pk
            exp_c = N_c * p_c
            sum_exp_obs += exp_c
            if exp_c > 0.0:
                gsq += 2.0 * obs_c * math.log(obs_c / exp_c)
                chisq_obs += ((obs_c - exp_c) ** 2) / exp_c
        chisq = float(chisq_obs + max(0.0, N_c - sum_exp_obs))

    return gsq, chisq, df


def _lca_fit_k_impl(
    Y: np.ndarray,
    C_list: tuple[int, ...],
    X_cov: np.ndarray | None,
    k: int,
    max_iter: int,
    nrep: int,
    seed: int | None,
) -> dict[str, Any]:
    """Fit K-class LCA model via multi-start log-sum-exp EM."""
    N, J = Y.shape
    c_l = list(C_list)
    rng = np.random.default_rng(None if seed is None else int(seed))

    eff_reps = 1 if k == 1 else max(1, int(nrep))
    best_ll = -math.inf
    best_state: tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray | None] | None = None

    def _consider(res_t: tuple[float, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray | None]) -> None:
        nonlocal best_ll, best_state
        ll, pi, probs, post, beta = res_t
        if math.isfinite(ll) and ll > best_ll:
            best_ll = ll
            best_state = (pi, probs, post, beta)

    if k > 1:
        # Deterministic k-modes warm-start + Dirichlet-perturbed warm-start avoid local EM modes
        jasp.check_cancelled()
        km_pi, km_probs = _deterministic_kmodes_init(Y, c_l, k)
        _consider(
            _em_single_start(
                Y, c_l, k, max_iter, rng, X_cov=X_cov, init_pi=km_pi, init_probs=km_probs
            )
        )
        # Sharper Dirichlet perturbation around k-modes + sharp sparse Dirichlet starts
        for perturb_scale in (4.0, 1.5):
            jasp.check_cancelled()
            p_pi = rng.dirichlet(np.maximum(km_pi * perturb_scale * k, 0.25))
            p_probs = [
                np.vstack(
                    [
                        rng.dirichlet(np.maximum(km_probs[j][ci] * perturb_scale * c_l[j], 0.2))
                        for ci in range(k)
                    ]
                )
                for j in range(J)
            ]
            _consider(
                _em_single_start(
                    Y, c_l, k, max_iter, rng, X_cov=X_cov, init_pi=p_pi, init_probs=p_probs
                )
            )
        for _ in range(2):
            jasp.check_cancelled()
            _consider(
                _em_single_start(Y, c_l, k, max_iter, rng, X_cov=X_cov, dirichlet_alpha=0.35)
            )

    for _r in range(eff_reps):
        jasp.check_cancelled()
        _consider(_em_single_start(Y, c_l, k, max_iter, rng, X_cov=X_cov))

    if best_state is None:
        raise ValueError(f"LCA estimation failed to converge for {k} classes.")

    pi, probs, post, beta = best_state
    predclass = np.argmax(post, axis=1) + 1  # 1-based classes

    p_cov = X_cov.shape[1] if (X_cov is not None and k > 1) else 0
    npar = int((k - 1) * (1 + max(0, p_cov - 1)) + k * sum(c - 1 for c in c_l))
    aic = float(-2.0 * best_ll + 2.0 * npar)
    bic = float(-2.0 * best_ll + math.log(max(N, 2)) * npar)
    sabic = float(-2.0 * best_ll + math.log(max((N + 2.0) / 24.0, 1.001)) * npar)
    caic = float(-2.0 * best_ll + (math.log(max(N, 2)) + 1.0) * npar)

    gsq, chisq, df = _compute_gof_stats(Y, c_l, pi, probs, npar)

    if k > 1:
        p_safe = np.maximum(post, 1e-300)
        ent = 1.0 - float(np.sum(-post * np.log(p_safe))) / (N * math.log(k))
        entropy: float | None = max(0.0, min(1.0, ent))
    else:
        entropy = None

    nobs = int(np.sum(np.all(Y >= 0, axis=1)))
    p_se = _empirical_pi_se(Y, c_l, pi, probs, post) if X_cov is None else None
    modal_denom = float(len(predclass)) if len(predclass) > 0 else 1.0
    modal_props = np.bincount(predclass - 1, minlength=k).astype(np.float64) / modal_denom

    return {
        "k": k,
        "nobs": nobs,
        "llik": best_ll,
        "npar": npar,
        "aic": aic,
        "bic": bic,
        "sabic": sabic,
        "caic": caic,
        "gsq": gsq,
        "chisq": chisq,
        "df": df,
        "entropy": entropy,
        "pi": pi,
        "p_se": p_se,
        "modal_props": modal_props,
        "probs": probs,
        "post": post,
        "predclass": predclass,
    }


@jasp.step(cache="always")
def _step_lca_fit_k(
    Y: np.ndarray,
    C_list: tuple[int, ...],
    X_cov: np.ndarray | None,
    k: int,
    max_iter: int,
    nrep: int,
    seed: int,
) -> dict[str, Any]:
    return _lca_fit_k_impl(Y, C_list, X_cov, k, max_iter, nrep, seed=int(seed))


def _emit_lca_model_outputs(
    report: jasp.Report,
    fit: dict[str, Any],
    indicators: list[str],
    disp_names: list[str],
    lvls_by_var: list[list[str]],
    opts: LatentClassAnalysisOptions,
    *,
    section_id: str | None = None,
    section_title: str | None = None,
) -> None:
    k = int(fit["k"])
    pi = np.asarray(fit["pi"], dtype=np.float64)
    p_se = fit["p_se"]
    modal_props = np.asarray(fit["modal_props"], dtype=np.float64)

    prev_rows: list[dict[str, Any]] = []
    for ci in range(k):
        se_val: float | None = None
        if p_se is not None and ci < len(p_se) and math.isfinite(float(p_se[ci])):
            se_val = float(p_se[ci])
        prev_rows.append(
            {
                "class": f"Class {ci + 1}",
                "proportion": float(pi[ci]),
                "se": se_val,
                "modal_proportion": float(modal_props[ci]),
            }
        )

    prev_id = "prevalences" if section_id is None else f"{section_id}/prevalences"
    prev_title = (
        "Class Prevalences"
        if section_title is None
        else f"Class Prevalences ({section_title})"
    )
    report.table(
        id=prev_id,
        title=prev_title,
        columns=[
            jasp.TableColumn(key="class", label="Class", type="string"),
            jasp.TableColumn(key="proportion", label="Proportion", type="number"),
            jasp.TableColumn(key="se", label="SE", type="number"),
            jasp.TableColumn(
                key="modal_proportion", label="Modal proportion", type="number"
            ),
        ],
        rows=prev_rows,
    )

    if opts.item_response_probabilities:
        for i, dv in enumerate(disp_names):
            sv = f"v{i + 1}"
            lvls = lvls_by_var[i]
            pmat = np.asarray(fit["probs"][i], dtype=np.float64)
            cols = [jasp.TableColumn(key="class", label="Class", type="string")]
            for j, lv in enumerate(lvls):
                cols.append(jasp.TableColumn(key=f"cat{j + 1}", label=lv, type="number"))
            rows: list[dict[str, Any]] = []
            for ci in range(k):
                row: dict[str, Any] = {"class": f"Class {ci + 1}"}
                for j in range(len(lvls)):
                    row[f"cat{j + 1}"] = float(pmat[ci, j])
                rows.append(row)
            tid = f"probs/{sv}" if section_id is None else f"{section_id}/probs/{sv}"
            ttitle = dv if section_title is None else f"{dv} ({section_title})"
            report.table(id=tid, title=ttitle, columns=cols, rows=rows)

    if opts.item_response_probabilities_plot:
        all_same = len(lvls_by_var) <= 1 or all(
            lv == lvls_by_var[0] for lv in lvls_by_var[1:]
        )
        plot_rows: list[dict[str, object]] = []
        for i, dv in enumerate(disp_names):
            lvls = lvls_by_var[i]
            pmat = np.asarray(fit["probs"][i], dtype=np.float64)
            for ci in range(k):
                cls_lbl = f"Class {ci + 1}"
                for j, lv in enumerate(lvls):
                    ck = lv if all_same else f"{dv}: {lv}"
                    plot_rows.append(
                        {
                            "indicator": dv,
                            "class": cls_lbl,
                            "category": lv,
                            "category_key": ck,
                            "probability": float(pmat[ci, j]),
                        }
                    )
        class_lvls = [f"Class {ci + 1}" for ci in range(k)]
        p_w = max(
            420,
            120 * len(indicators)
            + (140 if opts.item_response_probabilities_plot_legend else 0),
        )
        pan_h = max(
            140,
            180 + (40 if opts.item_response_probabilities_plot_label_rotation else 0),
        )
        tot_h = pan_h * k
        chart = build_lca_profile_plot(
            plot_rows,
            indicator_labels=disp_names,
            class_levels=class_lvls,
            rotate_labels=opts.item_response_probabilities_plot_label_rotation,
            show_legend=opts.item_response_probabilities_plot_legend,
            width=p_w,
            panel_height=pan_h,
        )
        if chart is not None:
            pid = (
                "plots/item_probs"
                if section_id is None
                else f"plots/item_probs_{k}"
            )
            ptitle = (
                "Item-Response Probabilities"
                if section_title is None
                else f"Item-Response Probabilities ({section_title})"
            )
            report.plot(pid, ptitle, chart, width=p_w, height=tot_h)


@jasp.analysis(
    "latentClassAnalysis",
    options_model=LatentClassAnalysisOptions,
)
def latentClassAnalysis(
    data: jasp.Dataset, opts: LatentClassAnalysisOptions
) -> jasp.Report:
    report = jasp.Report()

    if len(opts.indicators) < 2:
        report.callout(
            id="hint",
            content="Assign at least two categorical indicators to perform Latent Class Analysis.",
            level="info",
            title="Latent Class Analysis",
        )
        return report

    cols_needed = list(dict.fromkeys([*opts.indicators, *opts.covariates]))
    sub = data.select(cols_needed)
    df = sub.to_polars()
    rids = sub.base_row_ids()
    amap = make_alias_map(opts.indicators, data, prefix="v")

    code_cols: list[np.ndarray] = []
    lvls_by_var: list[list[str]] = []
    for i, col in enumerate(opts.indicators):
        codes, lvls = _encode_indicator_series(df.get_column(col))
        if len(lvls) < 2:
            raise ValueError(
                f"Indicator '{amap.display[i]}' must have at least 2 distinct observed categories."
            )
        code_cols.append(codes)
        lvls_by_var.append(lvls)

    Y_all = np.column_stack(code_cols)
    nrow_all = Y_all.shape[0]
    C_list = tuple(len(lv) for lv in lvls_by_var)

    X_cov_all: np.ndarray | None = None
    cov_complete = np.ones(nrow_all, dtype=bool)
    if opts.covariates:
        cov_arrs = [series_to_numeric_array(df.get_column(c)) for c in opts.covariates]
        X_raw_cov = np.column_stack(cov_arrs)
        cov_complete = np.all(np.isfinite(X_raw_cov), axis=1)
        X_cov_all = X_raw_cov

    ind_complete = np.all(Y_all >= 0, axis=1)
    ind_any = np.any(Y_all >= 0, axis=1)
    na_rm = opts.na_action == "listwise"

    if na_rm:
        eff_mask = ind_complete & cov_complete
    else:
        eff_mask = cov_complete

    if int(np.sum(eff_mask)) < 2:
        raise ValueError("Not enough complete cases to fit Latent Class Analysis.")

    Y_fit = Y_all[eff_mask]
    X_cov_fit: np.ndarray | None = None
    if X_cov_all is not None:
        X_c = X_cov_all[eff_mask]
        means = np.mean(X_c, axis=0, keepdims=True)
        sds = np.array([[safe_std(X_c[:, j], ddof=1) for j in range(X_c.shape[1])]], dtype=np.float64)
        sds = np.where(np.isfinite(sds) & (sds > 0.0), sds, 1.0)
        X_std = (X_c - means) / sds
        X_cov_fit = np.column_stack((np.ones(len(X_c), dtype=np.float64), X_std))

    K = int(opts.number_of_classes)
    fits: list[dict[str, Any]] = []
    for k in range(1, K + 1):
        jasp.check_cancelled()
        if opts.set_seed:
            fk = _step_lca_fit_k(
                Y_fit,
                C_list,
                X_cov_fit,
                k,
                opts.max_iterations,
                opts.number_of_random_starts,
                int(opts.seed),
            )
        else:
            fk = _lca_fit_k_impl(
                Y_fit,
                C_list,
                X_cov_fit,
                k,
                opts.max_iterations,
                opts.number_of_random_starts,
                seed=None,
            )
        fits.append(fk)

    # 1. Model Fit comparison table
    fit_rows = [
        {
            "classes": int(fk["k"]),
            "aic": float(fk["aic"]),
            "bic": float(fk["bic"]),
            "llik": float(fk["llik"]),
            "gsq": float(fk["gsq"]),
            "df": int(fk["df"]),
            "nobs": int(fk["nobs"]),
        }
        for fk in fits
    ]
    report.table(
        id="fit",
        title="Model Fit",
        columns=[
            jasp.TableColumn(key="classes", label="Classes", type="int"),
            jasp.TableColumn(key="aic", label="AIC", type="number"),
            jasp.TableColumn(key="bic", label="BIC", type="number"),
            jasp.TableColumn(key="llik", label="Log-likelihood", type="number"),
            jasp.TableColumn(key="gsq", label="G\u00b2", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="nobs", label="N", type="int"),
        ],
        rows=fit_rows,
    )

    # 2. Per-model or selected-model outputs
    if opts.model_selection == "all":
        for fk in fits:
            k_i = int(fk["k"])
            sec_id = f"model_{k_i}"
            sec_title = f"{k_i} {'Class' if k_i == 1 else 'Classes'}"
            _emit_lca_model_outputs(
                report,
                fk,
                opts.indicators,
                amap.display,
                lvls_by_var,
                opts,
                section_id=sec_id,
                section_title=sec_title,
            )
    else:
        if opts.model_selection == "bic":
            best_idx = int(np.argmin([float(fk["bic"]) for fk in fits]))
        elif opts.model_selection == "aic":
            best_idx = int(np.argmin([float(fk["aic"]) for fk in fits]))
        else:
            best_idx = min(max(0, int(opts.selected_classes) - 1), K - 1)
        _emit_lca_model_outputs(
            report,
            fits[best_idx],
            opts.indicators,
            amap.display,
            lvls_by_var,
            opts,
        )

    # 3. Save class probabilities & classification to dataset
    want_probs = opts.class_probability_saved_to_data
    want_class = opts.classification_saved_to_data
    if want_probs or want_class:
        save_k = min(max(1, int(opts.number_of_classes_saved_to_data)), K)
        save_fit = fits[save_k - 1]
        post_mat = np.asarray(save_fit["post"], dtype=np.float64)
        pred_vec = np.asarray(save_fit["predclass"], dtype=np.int64)
        if post_mat.shape[0] == int(np.sum(eff_mask)):
            if want_probs:
                emit_scores_output_columns(
                    report,
                    post_mat,
                    prefix=opts.class_probability_saved_to_data_prefix,
                    col_suffixes=[f"C{c}" for c in range(1, save_k + 1)],
                    complete_mask=eff_mask,
                    nrow_all=nrow_all,
                    data=data,
                    rids=rids,
                    key_prefix="lca_prob",
                )
            if want_class:
                cls_vals: list[str | None] = [None] * nrow_all
                pred_idx = 0
                for ri in range(nrow_all):
                    if eff_mask[ri]:
                        cls_vals[ri] = f"Class {int(pred_vec[pred_idx])}"
                        pred_idx += 1
                report.output_column(
                    key="lca_class",
                    name=opts.classification_saved_to_data_column.strip() or "classAssignment",
                    values=cls_vals,
                    target=data,
                    column_type="nominal",
                    levels=[f"Class {c}" for c in range(1, save_k + 1)],
                    row_ids=rids,
                )

    return report
