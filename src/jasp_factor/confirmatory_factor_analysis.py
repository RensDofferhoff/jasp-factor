"""Confirmatory Factor Analysis (`confirmatoryFactorAnalysis`) for `jaspFactorNeo`.

Pure NumPy + SciPy analytical-gradient SEM/CFA engine supporting:
- Single-group, multi-group invariance (`configural`, `metric`, `scalar`, `strict`, `structural`)
- First-order & second-order factors, residual covariances, uncorrelated factors
- Identification via `markerVariable`, `factorVariance`, or `effectsCoding`
- Mean structure (`latent`, `manifest`, `meanManifest` intercept constraints)
- Estimators: `ML`, `GLS`, `WLS`, `ULS`, `DWLS`, `DLS`, `PML`, `MLM`, `MLMV`, `MLMVS`, `MLF`, `MLR`, `WLSM`, `WLSMV`, `ULSM`, `ULSMV`
- Missing data: `fiml` (exact pattern-grouped casewise ML), `listwise`, `pairwise`, `twoStage`, `robustTwoStage`
- Ordinal indicators via polychoric correlations + thresholds + DWLS/ULS
- Expected/observed/sandwich/bootstrap SEs, `std.lv` / `std.all` / `std.nox`
- Full `lavaan` fit indices, R^2, AVE, HTMT, McDonald's omega / Cronbach's alpha, Lagrange-multiplier MIs + EPC
- Model path diagram, misfit heatmap, lavaan syntax display, and regression factor scores
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import optimize, stats

import jasp

from ._common import (
    AliasMap,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    cov_to_cor,
    disp_name,
    emit_bartlett_table,
    emit_kmo_table,
    emit_matrix_table,
    emit_scores_output_columns,
    make_alias_map,
    nearest_pd,
    normalize_ci_level,
    pairwise_cov_cor,
    prepare_pca_efa_data,
    resolve_var_types,
    series_to_numeric_array,
    step_bartlett,
    step_kmo,
    step_poly_cor,
    unwrap_qml,
)
from ._plots import build_misfit_heatmap, build_path_diagram


class FactorSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = ""
    title: str = ""
    indicators: list[str] = Field(default_factory=list)
    indicator_types: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_ind = out.get("indicators")
        if isinstance(raw_ind, dict) and "types" in raw_ind:
            t = raw_ind.get("types")
            if isinstance(t, list) and "indicator_types" not in out:
                out["indicator_types"] = [str(x) for x in t]
        out["indicators"] = coerce_str_list(raw_ind)
        return out


class ConfirmatoryFactorAnalysisOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factors: list[FactorSpec] = Field(default_factory=list)
    data_type: Literal["raw", "varianceCovariance"] = Field(
        default="raw", alias="dataType"
    )
    sample_size: int = Field(default=200, ge=2, alias="sampleSize")
    available_factors: Any = Field(default=None, alias="availableFactors")
    second_order: list[str] = Field(default_factory=list, alias="secondOrder")
    mean_structure: bool = Field(default=False, alias="meanStructure")
    mean_structure_intercept_fixed_to_zero: Literal[
        "latent", "manifest", "meanManifest"
    ] = Field(default="latent", alias="meanStructureInterceptFixedToZero")
    factors_uncorrelated: bool = Field(default=False, alias="factorsUncorrelated")
    exogenous_covariates_fixed: bool = Field(
        default=True, alias="exogenousCovariatesFixed"
    )
    model_identification: Literal[
        "markerVariable", "factorVariance", "effectsCoding"
    ] = Field(default="markerVariable", alias="modelIdentification")
    residuals_covarying_available: Any = Field(
        default=None, alias="residualsCovaryingAvailable"
    )
    residuals_covarying: Any = Field(default_factory=list, alias="residualsCovarying")
    group: str = ""
    invariance_testing: Literal[
        "configural", "metric", "scalar", "strict", "structural", ""
    ] = Field(default="configural", alias="invarianceTesting")

    # Additional Output
    fit_measures: bool = Field(default=False, alias="fitMeasures")
    kaiser_meyer_olkin_test: bool = Field(default=False, alias="kaiserMeyerOlkinTest")
    bartlett_test: bool = Field(default=False, alias="bartlettTest")
    r_squared: bool = Field(default=False, alias="rSquared")
    average_variance_extracted: bool = Field(
        default=False, alias="averageVarianceExtracted"
    )
    heterotrait_monotrait_ratio: bool = Field(
        default=False, alias="heterotraitMonotraitRatio"
    )
    reliability: bool = Field(default=False, alias="reliability")
    implied_covariance_matrix: bool = Field(
        default=False, alias="impliedCovarianceMatrix"
    )
    residual_covariance_matrix: bool = Field(
        default=False, alias="residualCovarianceMatrix"
    )
    modification_indices: bool = Field(default=False, alias="modificationIndices")
    modification_indices_cutoff: float = Field(
        default=3.84, ge=0.0, alias="modificationIndicesCutoff"
    )
    lavaan_syntax: bool = Field(default=False, alias="lavaanSyntax")

    # Plots
    misfit_plot: bool = Field(default=False, alias="misfitPlot")
    path_plot: bool = Field(default=False, alias="pathPlot")
    path_plot_parameter: bool = Field(default=False, alias="pathPlotParameter")
    path_plot_standardized: bool = Field(default=False, alias="pathPlotStandardized")
    path_plot_font_size: float = Field(
        default=0.9, ge=0.1, le=10.0, alias="pathPlotFontSize"
    )
    path_plot_mean: bool = Field(default=False, alias="pathPlotMean")
    path_plot_variance: bool = Field(default=True, alias="pathPlotVariance")
    path_plot_rotated: bool = Field(default=False, alias="pathPlotRotated")

    # Advanced
    package_mimiced: Literal["lavaan", "mplus", "eqs"] = Field(
        default="lavaan", alias="packageMimiced"
    )
    estimator: str = Field(default="default", alias="estimator")
    se_type: Literal["default", "standard", "robust", "bootstrap"] = Field(
        default="default", alias="seType"
    )
    bootstrap_samples: int = Field(default=1000, ge=5, alias="bootstrapSamples")
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ciLevel")
    na_action: Literal[
        "fiml", "listwise", "pairwise", "twoStage", "robustTwoStage"
    ] = Field(default="fiml", alias="naAction")
    standardized: Literal[
        "none", "latentVariables", "all", "noExogenousCovariates"
    ] = Field(default="none", alias="standardized")
    factor_score_saved_to_data: bool = Field(
        default=False, alias="factorScoreSavedToData"
    )
    factor_score_saved_to_data_prefix: str = Field(
        default="FS", alias="factorScoreSavedToDataPrefix"
    )
    manifest_intercepts_fixed_to_zero: bool = Field(
        default=False, alias="manifestInterceptsFixedToZero"
    )
    latent_intercepts_fixed_to_zero: bool = Field(
        default=True, alias="latentInterceptsFixedToZero"
    )
    residual_single_indicator_omitted: bool = Field(
        default=True, alias="residualSingleIndicatorOmitted"
    )
    residual_variances: bool = Field(default=True, alias="residualVariances")
    exogenous_latents_correlated: bool = Field(
        default=True, alias="exogenousLatentsCorrelated"
    )
    thresholds: bool = Field(default=True, alias="thresholds")
    scaling_parameter: bool = Field(default=True, alias="scalingParameter")
    dependent_variables_correlated: bool = Field(
        default=True, alias="dependentVariablesCorrelated"
    )
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")
    plot_width: int = Field(default=640, ge=100, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "factors" in out:
            raw_f = unwrap_qml(out["factors"])
            if not isinstance(raw_f, list):
                out["factors"] = []
        return out

    @field_validator("second_order", mode="before")
    @classmethod
    def _v_so(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "group",
        "factor_score_saved_to_data_prefix",
        "invariance_testing",
        "estimator",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("ci_level", mode="before")
    @classmethod
    def _v_ci(cls, v: Any) -> Any:
        return normalize_ci_level(v)

    @field_validator("modification_indices_cutoff", "path_plot_font_size", mode="before")
    @classmethod
    def _v_flt(cls, v: Any) -> Any:
        return coerce_float(v)


def _parse_rescov(
    raw_rc: Any, all_indics: list[str], data: jasp.Dataset
) -> tuple[bool, list[tuple[str, str]]]:
    val = unwrap_qml(raw_rc)
    if not isinstance(val, list) or not val:
        return True, []
    disp_map = {disp_name(data, c): c for c in all_indics}
    ind_set = set(all_indics)
    pairs: list[tuple[str, str]] = []
    for el in val:
        u = unwrap_qml(el)
        if isinstance(u, dict) and "variable" in u:
            pair = coerce_str_list(u["variable"])
        else:
            pair = coerce_str_list(u)
        if not pair:
            continue
        if len(pair) < 2:
            return False, []
        mapped: list[str] = []
        for item in pair[:2]:
            if item in ind_set:
                mapped.append(item)
            else:
                dp = disp_name(data, item)
                mapped.append(disp_map.get(dp, item))
        if mapped[0] != mapped[1] and mapped[0] in ind_set and mapped[1] in ind_set:
            pairs.append((mapped[0], mapped[1]))
    return True, pairs


def _build_syntax_strings(
    factors: list[FactorSpec],
    so_indices: list[int],
    rescov_pairs: list[tuple[str, str]],
    amap: AliasMap,
    fac_safe: list[str],
    fac_titles: list[str],
    *,
    has_group: bool,
    inv: str,
    n_groups: int,
) -> dict[str, str]:
    fo_disp: list[str] = []
    is_cfg = has_group and inv == "configural" and n_groups >= 1
    for i, f in enumerate(factors):
        disp_inds = [amap.token_to_disp[ind] for ind in f.indicators]
        if not is_cfg:
            terms = [f"lambda_{i + 1}_{j + 1}*{d}" for j, d in enumerate(disp_inds)]
        else:
            terms = [
                f"c({','.join(f'lambda_{i + 1}_{j + 1}_{g + 1}' for g in range(n_groups))})*{d}"
                for j, d in enumerate(disp_inds)
            ]
        fo_disp.append(f"{fac_titles[i]} =~ " + " + ".join(terms))

    blocks = ["\n".join(["# Factors", *fo_disp])]
    if so_indices:
        so_titles = [fac_titles[idx] for idx in so_indices]
        if not is_cfg:
            terms = [f"gamma_1_{j + 1}*{t}" for j, t in enumerate(so_titles)]
        else:
            terms = [
                f"c({','.join(f'gamma_1_{j + 1}_{g + 1}' for g in range(n_groups))})*{t}"
                for j, t in enumerate(so_titles)
            ]
        blocks.append("# Second-order factor\nSecondOrder =~ " + " + ".join(terms))
    if rescov_pairs:
        rc_lines = [
            f"{amap.token_to_disp[a]} ~~ {amap.token_to_disp[b]}"
            for a, b in rescov_pairs
        ]
        blocks.append("# Residual covariances\n" + "\n".join(rc_lines))
    return {"display": "\n\n".join(blocks)}


# ── Internal SEM/CFA Representation & Optimizer ──────────────────────────────


@dataclass
class _ParamEntry:
    kind: Literal[
        "loading",
        "so_loading",
        "lv_var",
        "lv_cov",
        "ov_var",
        "ov_cov",
        "ov_int",
        "lv_int",
        "ov_th",
        "ov_scale",
    ]
    group: int
    lhs_idx: int
    rhs_idx: int
    free_idx: int     # -1 if fixed or constrained-derived; >=0 index into global theta
    fixed_val: float
    is_derived_first: bool = False  # True for effects-coding derived first element
    derived_group_id: int = -1      # Links derived element to free elements in same group


@dataclass
class _GroupData:
    n_obs: int
    S: np.ndarray                 # (p, p) ML sample cov (or poly/mix cov for ordinal)
    mean: np.ndarray              # (p,) sample means (0 for ordinal)
    X_complete: np.ndarray | None
    patterns: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]] | None  # (obs_idx, n_m, mean_m, S_m)
    gamma_cov: np.ndarray | None  # (p*(p+1)/2, p*(p+1)/2) asymptotic cov of vech(S)
    gamma_mean: np.ndarray | None # (p, p) cov(mean) = S / N
    is_ordinal: bool
    ord_mask: tuple[bool, ...] = ()
    n_thresholds: tuple[int, ...] = ()
    thresholds: tuple[np.ndarray, ...] = ()
    wls_obs: np.ndarray | None = None
    gamma_full: np.ndarray | None = None
    em_mu: np.ndarray | None = None
    em_sigma: np.ndarray | None = None
    X_raw: np.ndarray | None = None


@dataclass
class _ModelSpec:
    p: int
    m1: int
    M: int
    n_groups: int
    has_so: bool
    so_indices: list[int]
    exo_latents: list[int]
    loading_slots: list[tuple[int, int]]  # (ind_idx, fac_idx)
    rescov_slots: list[tuple[int, int]]   # (i, j) with i > j
    mean_eff: bool                        # True if Intercepts table is logically active
    entries: list[_ParamEntry]
    n_free: int
    effects_groups: list[tuple[int, list[int]]]  # (derived_entry_idx, free_entry_indices)
    effects_sum_target: dict[int, float]
    group_entries: list[list[_ParamEntry]]
    ord_mask: tuple[bool, ...] = ()
    n_thresholds: tuple[int, ...] = ()
    has_ordinal: bool = False
    scaling_parameter: bool = True        # True = delta parameterization, False = theta
    mean_eff_model: bool = False          # True if ov_int/lv_int active inside model (e.g. FIML/ordinal)
    show_thresholds: bool = True
    mean_fixed_used: str = "latent"


def _build_cfa_spec(
    p: int,
    factor_ind_idx: list[list[int]],
    so_indices: list[int],
    rescov_idx: list[tuple[int, int]],
    *,
    n_groups: int,
    inv_testing: str,
    model_id: str,
    factors_uncorr: bool,
    mean_eff: bool,
    mean_eff_model: bool,
    mean_fixed: str,
    residual_variances: bool,
    ord_mask: tuple[bool, ...] = (),
    n_thresholds: tuple[int, ...] = (),
    manifest_intercepts_fixed_to_zero: bool = False,
    latent_intercepts_fixed_to_zero: bool = True,
    residual_single_indicator_omitted: bool = True,
    exogenous_latents_correlated: bool = True,
    thresholds_flag: bool = True,
    scaling_parameter: bool = True,
    init_thresholds: list[tuple[np.ndarray, ...]] | None = None,
) -> _ModelSpec:
    m1 = len(factor_ind_idx)
    has_so = len(so_indices) > 0
    M = m1 + (1 if has_so else 0)
    so_set = set(so_indices)
    exo_latents = [f for f in range(m1) if f not in so_set] + ([m1] if has_so else [])
    ord_tup = ord_mask if len(ord_mask) == p else (False,) * p
    nth_tup = n_thresholds if len(n_thresholds) == p else (0,) * p
    has_ordinal = any(ord_tup)

    # Single-indicator factor residual fixed to 0 when auto.fix.single is active
    ind_fac_counts = [0] * p
    for inds in factor_ind_idx:
        for ind in inds:
            ind_fac_counts[ind] += 1
    single_ind_fixed: set[int] = set()
    if residual_single_indicator_omitted:
        for inds in factor_ind_idx:
            if len(inds) == 1 and ind_fac_counts[inds[0]] == 1 and not ord_tup[inds[0]]:
                single_ind_fixed.add(inds[0])

    loading_slots: list[tuple[int, int]] = []
    fac_slot_pos: list[list[int]] = []
    for f, inds in enumerate(factor_ind_idx):
        slots_f: list[int] = []
        for ind in inds:
            slots_f.append(len(loading_slots))
            loading_slots.append((ind, f))
        fac_slot_pos.append(slots_f)

    rescov_clean = sorted({(max(a, b), min(a, b)) for a, b in rescov_idx if a != b})

    inv = inv_testing if n_groups > 1 else ""
    eq_load = inv in ("metric", "scalar", "strict", "structural")
    eq_int = inv in ("scalar", "strict", "structural")
    eq_res = inv in ("strict", "structural")
    eq_lat = inv == "structural"

    # Effective mean-structure coding matching lavaan + confirmatoryfactoranalysis.R
    eff_mean_fixed = mean_fixed
    if manifest_intercepts_fixed_to_zero and eff_mean_fixed == "latent":
        eff_mean_fixed = "manifest"
    elif (not latent_intercepts_fixed_to_zero) and eff_mean_fixed == "latent":
        eff_mean_fixed = "manifest"
    if model_id == "effectsCoding" and mean_eff_model and not has_ordinal:
        eff_mean_fixed = "meanManifest"

    entries: list[_ParamEntry] = []
    effects_groups: list[tuple[int, list[int]]] = []
    effects_sum_target: dict[int, float] = {}
    free_counter = 0

    def alloc_free(shared_key: tuple[Any, ...] | None, pool: dict[tuple[Any, ...], int]) -> int:
        nonlocal free_counter
        if shared_key is not None and shared_key in pool:
            return pool[shared_key]
        idx = free_counter
        free_counter += 1
        if shared_key is not None:
            pool[shared_key] = idx
        return idx

    shared_pool: dict[tuple[Any, ...], int] = {}

    # Track effects-coding groups per factor & group
    for g in range(n_groups):
        # 1. First-order loadings
        for f, inds in enumerate(factor_ind_idx):
            eff_first_entry: int | None = None
            eff_other_entries: list[int] = []
            for pos, ind in enumerate(inds):
                if model_id == "markerVariable" and pos == 0:
                    entries.append(_ParamEntry("loading", g, f, ind, -1, 1.0))
                elif model_id == "effectsCoding" and pos == 0:
                    e_idx = len(entries)
                    entries.append(
                        _ParamEntry(
                            "loading", g, f, ind, -1, float(len(inds)),
                            is_derived_first=True,
                        )
                    )
                    eff_first_entry = e_idx
                else:
                    skey = ("loading", f, ind) if eq_load else None
                    f_idx = alloc_free(skey, shared_pool)
                    e_idx = len(entries)
                    entries.append(_ParamEntry("loading", g, f, ind, f_idx, 0.8))
                    if model_id == "effectsCoding":
                        eff_other_entries.append(e_idx)
            if model_id == "effectsCoding" and eff_first_entry is not None:
                effects_sum_target[eff_first_entry] = float(len(inds))
                effects_groups.append((eff_first_entry, eff_other_entries))

        # 2. Second-order loadings (SecondOrder =~ so_indices)
        if has_so:
            eff_first_so: int | None = None
            eff_other_so: list[int] = []
            for pos, f_idx_child in enumerate(so_indices):
                if model_id == "markerVariable" and pos == 0:
                    entries.append(_ParamEntry("so_loading", g, m1, f_idx_child, -1, 1.0))
                elif model_id == "effectsCoding" and pos == 0:
                    e_idx = len(entries)
                    entries.append(
                        _ParamEntry(
                            "so_loading", g, m1, f_idx_child, -1, float(len(so_indices)),
                            is_derived_first=True,
                        )
                    )
                    eff_first_so = e_idx
                else:
                    skey = ("so_loading", f_idx_child) if eq_load else None
                    f_idx = alloc_free(skey, shared_pool)
                    e_idx = len(entries)
                    entries.append(_ParamEntry("so_loading", g, m1, f_idx_child, f_idx, 0.7))
                    if model_id == "effectsCoding":
                        eff_other_so.append(e_idx)
            if model_id == "effectsCoding" and eff_first_so is not None:
                effects_sum_target[eff_first_so] = float(len(so_indices))
                effects_groups.append((eff_first_so, eff_other_so))

        # 3. Latent variances (std.lv fixes ALL M factor variances unless unconstrained in g > 0)
        for f in range(M):
            fixed_one = (
                model_id == "factorVariance"
                and (g == 0 or not eq_load or eq_lat)
            )
            if fixed_one:
                entries.append(_ParamEntry("lv_var", g, f, f, -1, 1.0))
            else:
                skey = ("lv_var", f) if eq_lat else None
                f_idx = alloc_free(skey, shared_pool)
                entries.append(_ParamEntry("lv_var", g, f, f, f_idx, 0.6))

        # 4. Latent covariances (among exo_latents)
        if not factors_uncorr and exogenous_latents_correlated and len(exo_latents) > 1:
            for a_i in range(len(exo_latents)):
                for b_i in range(a_i + 1, len(exo_latents)):
                    fa, fb = exo_latents[a_i], exo_latents[b_i]
                    skey = ("lv_cov", fa, fb) if eq_lat else None
                    f_idx = alloc_free(skey, shared_pool)
                    entries.append(_ParamEntry("lv_cov", g, fa, fb, f_idx, 0.15))

        # 5. Observed residual variances
        for i in range(p):
            if not residual_variances or i in single_ind_fixed:
                entries.append(_ParamEntry("ov_var", g, i, i, -1, 0.0))
            elif ord_tup[i]:
                if scaling_parameter:
                    # Delta parameterization: ordinal residual variance is 1/delta^2 - (A Psi A^T)_ii
                    entries.append(_ParamEntry("ov_var", g, i, i, -1, 0.5))
                else:
                    # Theta parameterization: fixed 1 in group 0 (or configural/metric), free in g>0 if scalar & not eq_res
                    free_th_var = (n_groups > 1 and g > 0 and eq_int and not eq_res)
                    if free_th_var:
                        f_idx = alloc_free(None, shared_pool)
                        entries.append(_ParamEntry("ov_var", g, i, i, f_idx, 1.0))
                    else:
                        entries.append(_ParamEntry("ov_var", g, i, i, -1, 1.0))
            else:
                skey = ("ov_var", i) if eq_res else None
                f_idx = alloc_free(skey, shared_pool)
                entries.append(_ParamEntry("ov_var", g, i, i, f_idx, 0.5))

        # 6. Observed residual covariances
        for a, b in rescov_clean:
            skey = ("ov_cov", a, b) if eq_res else None
            f_idx = alloc_free(skey, shared_pool)
            entries.append(_ParamEntry("ov_cov", g, a, b, f_idx, 0.0))

        # 7. Thresholds and scaling parameters for ordinal indicators
        if has_ordinal:
            for i in range(p):
                if not ord_tup[i]:
                    continue
                nth_i = nth_tup[i]
                th0 = (
                    init_thresholds[g][i]
                    if (init_thresholds is not None and g < len(init_thresholds) and len(init_thresholds[g][i]) == nth_i)
                    else np.linspace(-0.8, 0.8, nth_i)
                )
                for t in range(nth_i):
                    skey = ("ov_th", i, t) if eq_int else None
                    f_idx = alloc_free(skey, shared_pool)
                    entries.append(_ParamEntry("ov_th", g, i, t, f_idx, float(th0[t])))

            # Scaling factors (delta parameterization: fixed 1 in g==0 or not eq_int; free in g>0 under scalar+)
            for i in range(p):
                if not ord_tup[i]:
                    continue
                if scaling_parameter and n_groups > 1 and g > 0 and eq_int:
                    f_idx = alloc_free(None, shared_pool)
                    entries.append(_ParamEntry("ov_scale", g, i, i, f_idx, 1.0))
                else:
                    entries.append(_ParamEntry("ov_scale", g, i, i, -1, 1.0))

        # 8. Intercepts (when mean_eff_model: explicit mean_structure, group, ordinal, FIML, or two.stage)
        if mean_eff_model:
            if eff_mean_fixed == "manifest":
                for i in range(p):
                    entries.append(_ParamEntry("ov_int", g, i, i, -1, 0.0))
            elif eff_mean_fixed == "meanManifest":
                # Per-factor continuous indicator intercepts sum to 0 (lavaan effect.coding="intercepts")
                handled_ov: set[int] = set()
                for f, inds in enumerate(factor_ind_idx):
                    c_inds = [ind for ind in inds if not ord_tup[ind] and ind not in handled_ov]
                    if not c_inds:
                        continue
                    eff_first_int: int | None = None
                    eff_other_int: list[int] = []
                    for pos_c, ind in enumerate(c_inds):
                        handled_ov.add(ind)
                        if pos_c == 0:
                            e_idx = len(entries)
                            entries.append(
                                _ParamEntry("ov_int", g, ind, ind, -1, 0.0, is_derived_first=True)
                            )
                            eff_first_int = e_idx
                        else:
                            skey = ("ov_int", ind) if eq_int else None
                            f_idx = alloc_free(skey, shared_pool)
                            e_idx = len(entries)
                            entries.append(_ParamEntry("ov_int", g, ind, ind, f_idx, 0.0))
                            eff_other_int.append(e_idx)
                    if eff_first_int is not None:
                        effects_sum_target[eff_first_int] = 0.0
                        effects_groups.append((eff_first_int, eff_other_int))
                for i in range(p):
                    if i not in handled_ov:
                        if ord_tup[i]:
                            entries.append(_ParamEntry("ov_int", g, i, i, -1, 0.0))
                        else:
                            skey = ("ov_int", i) if eq_int else None
                            f_idx = alloc_free(skey, shared_pool)
                            entries.append(_ParamEntry("ov_int", g, i, i, f_idx, 0.0))
            else:
                # "latent": ordinal indicators fixed to 0, continuous indicators free
                for i in range(p):
                    if ord_tup[i]:
                        entries.append(_ParamEntry("ov_int", g, i, i, -1, 0.0))
                    else:
                        skey = ("ov_int", i) if eq_int else None
                        f_idx = alloc_free(skey, shared_pool)
                        entries.append(_ParamEntry("ov_int", g, i, i, f_idx, 0.0))

            # Latent intercepts
            if eff_mean_fixed == "latent":
                for f in range(M):
                    is_free_lv = n_groups > 1 and g > 0 and eq_int and not eq_lat
                    if is_free_lv:
                        f_idx = alloc_free(None, shared_pool)
                        entries.append(_ParamEntry("lv_int", g, f, f, f_idx, 0.0))
                    else:
                        entries.append(_ParamEntry("lv_int", g, f, f, -1, 0.0))
            elif eff_mean_fixed == "meanManifest":
                # Under second-order + meanManifest: child latent intercepts sum to 0, SO & non-SO exo free
                if has_so and so_indices:
                    eff_first_lv: int | None = None
                    eff_other_lv: list[int] = []
                    handled_lv: set[int] = set()
                    for pos_s, fc in enumerate(so_indices):
                        handled_lv.add(fc)
                        if pos_s == 0:
                            e_idx = len(entries)
                            entries.append(
                                _ParamEntry("lv_int", g, fc, fc, -1, 0.0, is_derived_first=True)
                            )
                            eff_first_lv = e_idx
                        else:
                            skey = ("lv_int", fc) if eq_lat else None
                            f_idx = alloc_free(skey, shared_pool)
                            e_idx = len(entries)
                            entries.append(_ParamEntry("lv_int", g, fc, fc, f_idx, 0.0))
                            eff_other_lv.append(e_idx)
                    if eff_first_lv is not None:
                        effects_sum_target[eff_first_lv] = 0.0
                        effects_groups.append((eff_first_lv, eff_other_lv))
                    for f in range(M):
                        if f not in handled_lv:
                            skey = ("lv_int", f) if eq_lat else None
                            f_idx = alloc_free(skey, shared_pool)
                            entries.append(_ParamEntry("lv_int", g, f, f, f_idx, 0.0))
                else:
                    for f in range(M):
                        skey = ("lv_int", f) if eq_lat else None
                        f_idx = alloc_free(skey, shared_pool)
                        entries.append(_ParamEntry("lv_int", g, f, f, f_idx, 0.0))
            else:
                # "manifest": all ov_int fixed 0, all lv_int free (or equal under structural)
                for f in range(M):
                    skey = ("lv_int", f) if eq_lat else None
                    f_idx = alloc_free(skey, shared_pool)
                    entries.append(_ParamEntry("lv_int", g, f, f, f_idx, 0.0))

    group_entries: list[list[_ParamEntry]] = [[] for _ in range(n_groups)]
    for e in entries:
        group_entries[e.group].append(e)

    return _ModelSpec(
        p=p,
        m1=m1,
        M=M,
        n_groups=n_groups,
        has_so=has_so,
        so_indices=so_indices,
        exo_latents=exo_latents,
        loading_slots=loading_slots,
        rescov_slots=rescov_clean,
        mean_eff=mean_eff,
        entries=entries,
        n_free=free_counter,
        effects_groups=effects_groups,
        effects_sum_target=effects_sum_target,
        group_entries=group_entries,
        ord_mask=ord_tup,
        n_thresholds=nth_tup,
        has_ordinal=has_ordinal,
        scaling_parameter=scaling_parameter,
        mean_eff_model=mean_eff_model,
        show_thresholds=thresholds_flag,
        mean_fixed_used=eff_mean_fixed,
    )


def _expand_entry_values(spec: _ModelSpec, theta: np.ndarray) -> np.ndarray:
    vals = np.empty(len(spec.entries), dtype=np.float64)
    for idx, e in enumerate(spec.entries):
        vals[idx] = theta[e.free_idx] if e.free_idx >= 0 else e.fixed_val
    for drv_idx, free_idxs in spec.effects_groups:
        target = spec.effects_sum_target[drv_idx]
        vals[drv_idx] = target - float(sum(vals[k] for k in free_idxs))
    return vals


def _assemble_group_mats(
    spec: _ModelSpec, vals: np.ndarray, g: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (L1, B, Psi_dist, Theta, nu, alpha) for group g."""
    p, m1, M = spec.p, spec.m1, spec.M
    L1 = np.zeros((p, m1), dtype=np.float64)
    B = np.zeros((M, M), dtype=np.float64)
    Psi_d = np.zeros((M, M), dtype=np.float64)
    Theta = np.zeros((p, p), dtype=np.float64)
    nu = np.zeros(p, dtype=np.float64)
    alpha = np.zeros(M, dtype=np.float64)

    for idx, e in enumerate(spec.entries):
        if e.group != g:
            continue
        v = vals[idx]
        if e.kind == "loading":
            L1[e.rhs_idx, e.lhs_idx] = v
        elif e.kind == "so_loading":
            B[e.rhs_idx, e.lhs_idx] = v
        elif e.kind == "lv_var":
            Psi_d[e.lhs_idx, e.lhs_idx] = v
        elif e.kind == "lv_cov":
            Psi_d[e.lhs_idx, e.rhs_idx] = v
            Psi_d[e.rhs_idx, e.lhs_idx] = v
        elif e.kind == "ov_var":
            Theta[e.lhs_idx, e.lhs_idx] = v
        elif e.kind == "ov_cov":
            Theta[e.lhs_idx, e.rhs_idx] = v
            Theta[e.rhs_idx, e.lhs_idx] = v
        elif e.kind == "ov_int":
            nu[e.lhs_idx] = v
        elif e.kind == "lv_int":
            alpha[e.lhs_idx] = v

    return L1, B, Psi_d, Theta, nu, alpha


def _assemble_group_ord(
    spec: _ModelSpec, vals: np.ndarray, g: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Assemble per-variable threshold arrays and scale vector for group g."""
    p = spec.p
    taus: list[np.ndarray] = [
        np.zeros(spec.n_thresholds[i], dtype=np.float64) if (spec.n_thresholds and i < len(spec.n_thresholds) and spec.n_thresholds[i] > 0)
        else np.empty(0, dtype=np.float64)
        for i in range(p)
    ]
    scales = np.ones(p, dtype=np.float64)
    for idx, e in enumerate(spec.entries):
        if e.group != g:
            continue
        if e.kind == "ov_th":
            taus[e.lhs_idx][e.rhs_idx] = vals[idx]
        elif e.kind == "ov_scale":
            scales[e.lhs_idx] = vals[idx]
    return taus, scales


def _implied_moments(
    spec: _ModelSpec, L1: np.ndarray, B: np.ndarray, Psi_d: np.ndarray, Theta: np.ndarray,
    nu: np.ndarray, alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (Sigma, mu, L_full, Psi_total, I_minus_B_inv)."""
    M = spec.M
    if spec.has_so:
        IB_inv = np.eye(M, dtype=np.float64) + B  # Exact since B^2 == 0
    else:
        IB_inv = np.eye(M, dtype=np.float64)
    L_full = np.hstack((L1, np.zeros((spec.p, M - spec.m1), dtype=np.float64))) if M > spec.m1 else L1
    A = L_full @ IB_inv
    Psi_tot = IB_inv @ Psi_d @ IB_inv.T
    Sigma = A @ Psi_d @ A.T + Theta
    Sigma = 0.5 * (Sigma + Sigma.T)
    mu = nu + A @ alpha
    return Sigma, mu, L_full, Psi_tot, IB_inv


def _accumulate_group_grad(
    spec: _ModelSpec,
    g: int,
    G_Sig: np.ndarray,
    G_mu: np.ndarray | None,
    L1: np.ndarray,
    B: np.ndarray,
    Psi_d: np.ndarray,
    nu: np.ndarray,
    alpha: np.ndarray,
    grad_entries: np.ndarray,
) -> None:
    """Backpropagate (G_Sig, G_mu) into entry-level gradient array."""
    M = spec.M
    IB_inv = np.eye(M, dtype=np.float64) + B if spec.has_so else np.eye(M, dtype=np.float64)
    L_full = np.hstack((L1, np.zeros((spec.p, M - spec.m1), dtype=np.float64))) if M > spec.m1 else L1
    A = L_full @ IB_inv
    Psi_tot = IB_inv @ Psi_d @ IB_inv.T

    # dSigma = dA Psi_d A^T + A Psi_d dA^T + A dPsi_d A^T + dTheta
    # G_A from Sigma = A Psi_d A^T + Theta:
    G_A = 2.0 * G_Sig @ A @ Psi_d
    G_Psi_d = A.T @ G_Sig @ A
    G_Th = G_Sig

    G_alpha = np.zeros(M, dtype=np.float64)
    G_nu = np.zeros(spec.p, dtype=np.float64)
    if G_mu is not None:
        G_nu = G_mu
        G_A = G_A + np.outer(G_mu, alpha)
        G_alpha = A.T @ G_mu

    # A = L_full @ (I + B) => dA = dL_full @ IB_inv + L_full @ dB
    G_L_full = G_A @ IB_inv.T
    G_L1 = G_L_full[:, : spec.m1]
    G_B = L_full.T @ G_A if spec.has_so else np.zeros((M, M), dtype=np.float64)

    for idx, e in enumerate(spec.entries):
        if e.group != g:
            continue
        if e.kind == "loading":
            grad_entries[idx] += float(G_L1[e.rhs_idx, e.lhs_idx])
        elif e.kind == "so_loading":
            grad_entries[idx] += float(G_B[e.rhs_idx, e.lhs_idx])
        elif e.kind == "lv_var":
            grad_entries[idx] += float(G_Psi_d[e.lhs_idx, e.lhs_idx])
        elif e.kind == "lv_cov":
            grad_entries[idx] += float(2.0 * G_Psi_d[e.lhs_idx, e.rhs_idx])
        elif e.kind == "ov_var":
            grad_entries[idx] += float(G_Th[e.lhs_idx, e.lhs_idx])
        elif e.kind == "ov_cov":
            grad_entries[idx] += float(2.0 * G_Th[e.lhs_idx, e.rhs_idx])
        elif e.kind == "ov_int":
            grad_entries[idx] += float(G_nu[e.lhs_idx])
        elif e.kind == "lv_int":
            grad_entries[idx] += float(G_alpha[e.lhs_idx])


def _entries_to_theta_grad(spec: _ModelSpec, grad_entries: np.ndarray) -> np.ndarray:
    g_out = np.zeros(spec.n_free, dtype=np.float64)
    # Propagate derived effects-coding derivatives back to free sibling entries
    ge = grad_entries.copy()
    for drv_idx, free_idxs in spec.effects_groups:
        g_drv = ge[drv_idx]
        for fi in free_idxs:
            ge[fi] -= g_drv
    for idx, e in enumerate(spec.entries):
        if e.free_idx >= 0:
            g_out[e.free_idx] += ge[idx]
    return g_out


def _vech(M: np.ndarray) -> np.ndarray:
    idx = np.tril_indices(M.shape[0])
    return M[idx]


def _unvech_sym_grad(g_vech: np.ndarray, p: int) -> np.ndarray:
    """Convert gradient wrt vech(Sigma) into symmetric matrix G_Sig such that <G_Sig, dSigma> = <g_vech, vech(dSigma)>."""
    G = np.zeros((p, p), dtype=np.float64)
    rows, cols = np.tril_indices(p)
    for k, (r, c) in enumerate(zip(rows, cols)):
        if r == c:
            G[r, c] = g_vech[k]
        else:
            G[r, c] = 0.5 * g_vech[k]
            G[c, r] = 0.5 * g_vech[k]
    return G


def _build_dSig_dmu_list(
    spec: _ModelSpec, vals: np.ndarray
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Compute exact linear derivatives (dSigma/dtheta_k, dmu/dtheta_k) for every group and free parameter."""
    out: list[list[tuple[np.ndarray, np.ndarray]]] = []
    # Map entry index to free index including effects-coding chain rule
    # Each theta_k shifts unit vector in entry space:
    unit_mats_g = []
    for g in range(spec.n_groups):
        L1, B, Psi_d, _, _, alpha = _assemble_group_mats(spec, vals, g)
        M = spec.M
        IB_inv = np.eye(M, dtype=np.float64) + B if spec.has_so else np.eye(M, dtype=np.float64)
        L_full = np.hstack((L1, np.zeros((spec.p, M - spec.m1), dtype=np.float64))) if M > spec.m1 else L1
        A = L_full @ IB_inv
        unit_mats_g.append((L_full, IB_inv, A, Psi_d, alpha))

    # Build basis vectors in entry space for each theta_k
    basis = np.zeros((spec.n_free, len(spec.entries)), dtype=np.float64)
    for idx, e in enumerate(spec.entries):
        if e.free_idx >= 0:
            basis[e.free_idx, idx] = 1.0
    for drv_idx, free_idxs in spec.effects_groups:
        for fi in free_idxs:
            f_idx = spec.entries[fi].free_idx
            if f_idx >= 0:
                basis[f_idx, drv_idx] -= 1.0

    for g in range(spec.n_groups):
        L_full, IB_inv, A, Psi_d, alpha = unit_mats_g[g]
        g_list: list[tuple[np.ndarray, np.ndarray]] = []
        g_entries = [(idx, e) for idx, e in enumerate(spec.entries) if e.group == g]
        for k in range(spec.n_free):
            dL1 = np.zeros((spec.p, spec.m1), dtype=np.float64)
            dB = np.zeros((spec.M, spec.M), dtype=np.float64)
            dPsi = np.zeros((spec.M, spec.M), dtype=np.float64)
            dTh = np.zeros((spec.p, spec.p), dtype=np.float64)
            dnu = np.zeros(spec.p, dtype=np.float64)
            dalpha = np.zeros(spec.M, dtype=np.float64)
            has_any = False
            for idx, e in g_entries:
                w = basis[k, idx]
                if w == 0.0:
                    continue
                has_any = True
                if e.kind == "loading":
                    dL1[e.rhs_idx, e.lhs_idx] += w
                elif e.kind == "so_loading":
                    dB[e.rhs_idx, e.lhs_idx] += w
                elif e.kind == "lv_var":
                    dPsi[e.lhs_idx, e.lhs_idx] += w
                elif e.kind == "lv_cov":
                    dPsi[e.lhs_idx, e.rhs_idx] += w
                    dPsi[e.rhs_idx, e.lhs_idx] += w
                elif e.kind == "ov_var":
                    dTh[e.lhs_idx, e.lhs_idx] += w
                elif e.kind == "ov_cov":
                    dTh[e.lhs_idx, e.rhs_idx] += w
                    dTh[e.rhs_idx, e.lhs_idx] += w
                elif e.kind == "ov_int":
                    dnu[e.lhs_idx] += w
                elif e.kind == "lv_int":
                    dalpha[e.lhs_idx] += w
            if not has_any:
                g_list.append(
                    (np.zeros((spec.p, spec.p), dtype=np.float64), np.zeros(spec.p, dtype=np.float64))
                )
            else:
                dL_full = (
                    np.hstack((dL1, np.zeros((spec.p, spec.M - spec.m1), dtype=np.float64)))
                    if spec.M > spec.m1
                    else dL1
                )
                dA = dL_full @ IB_inv + L_full @ dB
                dSig = dA @ Psi_d @ A.T + A @ Psi_d @ dA.T + A @ dPsi @ A.T + dTh
                dSig = 0.5 * (dSig + dSig.T)
                dmu = dnu + dA @ alpha + A @ dalpha
                g_list.append((dSig, dmu))
        out.append(g_list)
    return out


# ── Additional Helpers: Normal-Theory, Ordinal (Muthén 1984), Two-Stage, Std ─

_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)


def _bvn_cdf_grid(z1: np.ndarray, z2: np.ndarray, rho: float) -> np.ndarray:
    """Evaluate bivariate standard normal CDF Phi_2(z1, z2; rho) via sin(theta) quadrature."""
    r = float(np.clip(rho, -0.999999, 0.999999))
    z1_arr = np.asarray(z1, dtype=np.float64)
    z2_arr = np.asarray(z2, dtype=np.float64)
    p1 = stats.norm.cdf(z1_arr)
    p2 = stats.norm.cdf(z2_arr)
    base = p1 * p2
    if abs(r) < 1e-12:
        return base
    # Split near +/-1 smoothly if abs(r) > 0.999, sin(theta) quadrature handles up to 0.999999 well
    # Using exact transformation t = sin(theta) on [0, asin(r)]
    asr = math.asin(r)
    half = 0.5 * asr
    thetas = half * (_GL_NODES_16 + 1.0)  # (16,)
    ws = half * _GL_WEIGHTS_16            # (16,)
    sins = np.sin(thetas)
    cos2s = np.maximum(np.cos(thetas) ** 2, 1e-15)
    # Broadcast: z1_arr, z2_arr have shape (...), add trailing dim 16
    a = z1_arr[..., None]
    b = z2_arr[..., None]
    # Handle infinities cleanly: if a is +/-inf or b is +/-inf, integrand -> 0
    with np.errstate(invalid="ignore", over="ignore"):
        num = a * a - 2.0 * sins * a * b + b * b
        integrand = np.exp(-0.5 * num / cos2s)
    integrand = np.where(np.isfinite(integrand), integrand, 0.0)
    corr = (1.0 / (2.0 * math.pi)) * np.sum(integrand * ws, axis=-1)
    return np.clip(base + corr, 0.0, 1.0)


def _dbinorm(z1: np.ndarray, z2: np.ndarray, rho: float) -> np.ndarray:
    """Standard bivariate normal density phi_2(z1, z2; rho), 0 at +/-inf."""
    r = float(np.clip(rho, -0.999999, 0.999999))
    r2 = r * r
    omr2 = max(1.0 - r2, 1e-12)
    z1a = np.asarray(z1, dtype=np.float64)
    z2a = np.asarray(z2, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        expo = -(z1a * z1a - 2.0 * r * z1a * z2a + z2a * z2a) / (2.0 * omr2)
        val = (1.0 / (2.0 * math.pi * math.sqrt(omr2))) * np.exp(expo)
    return np.where(np.isfinite(z1a) & np.isfinite(z2a) & np.isfinite(val), val, 0.0)


def _normal_theory_w_matrix(M_mat: np.ndarray) -> np.ndarray:
    """Return normal-theory weight matrix 0.5 D^T (M^-1 kron M^-1) D in vech space."""
    p = M_mat.shape[0]
    vech_r, vech_c = np.tril_indices(p)
    try:
        A = np.linalg.inv(M_mat)
    except np.linalg.LinAlgError:
        A = np.linalg.pinv(M_mat)
    mult = np.where(vech_r == vech_c, 1.0, 2.0)
    W = 0.25 * np.outer(mult, mult) * (
        A[vech_r[:, None], vech_r[None, :]] * A[vech_c[:, None], vech_c[None, :]]
        + A[vech_r[:, None], vech_c[None, :]] * A[vech_c[:, None], vech_r[None, :]]
    )
    return 0.5 * (W + W.T)


def _normal_theory_gamma_matrix(M_mat: np.ndarray) -> np.ndarray:
    """Return normal-theory asymptotic covariance Gamma_NT(M) in vech space."""
    p = M_mat.shape[0]
    vech_r, vech_c = np.tril_indices(p)
    G = (
        M_mat[vech_r[:, None], vech_r[None, :]] * M_mat[vech_c[:, None], vech_c[None, :]]
        + M_mat[vech_r[:, None], vech_c[None, :]] * M_mat[vech_c[:, None], vech_r[None, :]]
    )
    return 0.5 * (G + G.T)


def _ordinal_moment_layout(
    p: int, ord_mask: tuple[bool, ...], n_thresholds: tuple[int, ...]
) -> dict[str, Any]:
    """Moment layout matching lavaan WLS.obs / muthen1984 ordering."""
    num_idx = [i for i in range(p) if not ord_mask[i]]
    ord_idx = [i for i in range(p) if ord_mask[i]]
    # Strict lower triangle in column-major order: for c in 0..p-1, r in c+1..p-1
    pair_r: list[int] = []
    pair_c: list[int] = []
    for c in range(p):
        for r in range(c + 1, p):
            pair_r.append(r)
            pair_c.append(c)

    # Part 1: per-variable thresholds (ordinal) or -mean (numeric)
    th_slices: list[tuple[int, int]] = []
    num_mean_pos: dict[int, int] = {}
    pos = 0
    for i in range(p):
        if ord_mask[i]:
            cnt = int(n_thresholds[i])
            th_slices.append((pos, pos + cnt))
            pos += cnt
        else:
            th_slices.append((pos, pos + 1))
            num_mean_pos[i] = pos
            pos += 1
    n_th_all = pos
    var_num_start = pos
    n_var_num = len(num_idx)
    pos += n_var_num
    cov_start = pos
    n_cov_strict = len(pair_r)
    m_wls = cov_start + n_cov_strict
    return {
        "p": p,
        "ord_mask": ord_mask,
        "n_thresholds": n_thresholds,
        "num_idx": num_idx,
        "ord_idx": ord_idx,
        "pair_r": np.array(pair_r, dtype=int),
        "pair_c": np.array(pair_c, dtype=int),
        "th_slices": th_slices,
        "num_mean_pos": num_mean_pos,
        "n_th_all": n_th_all,
        "var_num_start": var_num_start,
        "n_var_num": n_var_num,
        "cov_start": cov_start,
        "n_cov_strict": n_cov_strict,
        "m_wls": m_wls,
    }


def _fit_bvord_twostep(y1: np.ndarray, y2: np.ndarray, th1: np.ndarray, th2: np.ndarray) -> float:
    """Two-step MLE polychoric correlation given fixed marginal thresholds."""
    c1 = len(th1) + 1
    c2 = len(th2) + 1
    tab = np.zeros((c1, c2), dtype=np.float64)
    np.add.at(tab, (y1, y2), 1.0)
    if np.any(tab == 0.0):
        # lavaan zero.add = c(0.5, 0) for empty cells
        tab = np.where(tab == 0.0, 0.5 / max(c1 * c2, 1), tab)
    z1_u = np.concatenate((th1, [math.inf]))
    z1_l = np.concatenate(([-math.inf], th1))
    z2_u = np.concatenate((th2, [math.inf]))
    z2_l = np.concatenate(([-math.inf], th2))

    def _neg_ll(rho: float) -> float:
        F_uu = _bvn_cdf_grid(z1_u[:, None], z2_u[None, :], rho)
        F_lu = _bvn_cdf_grid(z1_l[:, None], z2_u[None, :], rho)
        F_ul = _bvn_cdf_grid(z1_u[:, None], z2_l[None, :], rho)
        F_ll = _bvn_cdf_grid(z1_l[:, None], z2_l[None, :], rho)
        pi = np.clip(F_uu - F_lu - F_ul + F_ll, 1e-15, 1.0)
        return -float(np.sum(tab * np.log(pi)))

    res = optimize.minimize_scalar(_neg_ll, bounds=(-0.995, 0.995), method="bounded")
    return float(np.clip(res.x, -0.995, 0.995))


def _fit_bvmix_twostep(y_num: np.ndarray, y_ord: np.ndarray, mu1: float, sd1: float, th2: np.ndarray) -> float:
    """Two-step MLE polyserial correlation given marginal (mu1, sd1, th2)."""
    z = (y_num - mu1) / max(sd1, 1e-12)
    z_u_all = np.concatenate((th2, [math.inf]))
    z_l_all = np.concatenate(([-math.inf], th2))
    z_u = z_u_all[y_ord]
    z_l = z_l_all[y_ord]

    def _neg_ll(rho: float) -> float:
        r = float(np.clip(rho, -0.995, 0.995))
        R = math.sqrt(1.0 - r * r)
        p_u = np.where(np.isfinite(z_u), stats.norm.cdf((z_u - r * z) / R), 1.0)
        p_l = np.where(np.isfinite(z_l), stats.norm.cdf((z_l - r * z) / R), 0.0)
        pi = np.clip(p_u - p_l, 1e-15, 1.0)
        return -float(np.sum(np.log(pi)))

    res = optimize.minimize_scalar(_neg_ll, bounds=(-0.995, 0.995), method="bounded")
    return float(np.clip(res.x, -0.995, 0.995))


def _ordinal_samplestats_and_gamma(
    X_g: np.ndarray,
    var_types: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...], np.ndarray, np.ndarray, tuple[int, ...], dict[str, Any]]:
    """Compute Muthén (1984) step1+step2 polychoric/mixed S_cov, means, thresholds, WLS.obs, and Gamma."""
    N, p = X_g.shape
    ord_mask = tuple(t == "ordinal" for t in var_types)

    # Step 1: univariate statistics + scores
    ths: list[np.ndarray] = []
    nths: list[int] = []
    means = np.zeros(p, dtype=np.float64)
    variances = np.ones(p, dtype=np.float64)
    y_ints: list[np.ndarray | None] = [None] * p
    fin_masks = [np.isfinite(X_g[:, i]) for i in range(p)]

    sc_th_cols: list[np.ndarray] = []
    sc_var_cols: list[np.ndarray] = []
    th_starts: list[int] = []
    th_ends: list[int] = []
    cur_col = 0

    for i in range(p):
        yi = X_g[:, i]
        fi = fin_masks[i]
        yv = yi[fi]
        if ord_mask[i]:
            uniq = np.unique(yv)
            if len(uniq) < 2:
                raise ValueError(f"Ordinal indicator at column {i + 1} must have at least 2 categories.")
            mapped = np.searchsorted(uniq, yv).astype(int)
            y_full = np.full(N, -1, dtype=int)
            y_full[fi] = mapped
            y_ints[i] = y_full
            c_i = len(uniq)
            counts = np.bincount(mapped, minlength=c_i).astype(np.float64)
            probs = counts / float(len(yv))
            cum_p = np.cumsum(probs)[:-1]
            th_i = stats.norm.ppf(np.clip(cum_p, 1e-7, 1.0 - 1e-7))
            ths.append(th_i)
            nths.append(c_i - 1)

            # Univariate ordered probit scores: d log pi_k / d th_t
            sc_i = np.zeros((N, c_i - 1), dtype=np.float64)
            pi_vals = np.maximum(probs[mapped], 1e-12)
            dens_th = stats.norm.pdf(th_i)
            # For obs in category k: +dens[k]/pi if k < c_i-1; -dens[k-1]/pi if k > 0
            idx_rows = np.flatnonzero(fi)
            k_lt = mapped < (c_i - 1)
            sc_i[idx_rows[k_lt], mapped[k_lt]] += dens_th[mapped[k_lt]] / pi_vals[k_lt]
            k_gt = mapped > 0
            sc_i[idx_rows[k_gt], mapped[k_gt] - 1] -= dens_th[mapped[k_gt] - 1] / pi_vals[k_gt]

            sc_th_cols.append(sc_i)
            th_starts.append(cur_col)
            cur_col += c_i - 1
            th_ends.append(cur_col)
        else:
            mu_i = float(np.mean(yv))
            yc = yv - mu_i
            var_i = max(float(np.mean(yc * yc)), 1e-12)
            means[i] = mu_i
            variances[i] = var_i
            ths.append(np.empty(0, dtype=np.float64))
            nths.append(0)

            sc_mu = np.zeros(N, dtype=np.float64)
            sc_v = np.zeros(N, dtype=np.float64)
            sc_mu[fi] = yc / var_i
            sc_v[fi] = -0.5 / var_i + 0.5 * (yc * yc) / (var_i * var_i)
            sc_th_cols.append(sc_mu[:, None])
            sc_var_cols.append(sc_v)
            th_starts.append(cur_col)
            cur_col += 1
            th_ends.append(cur_col)

    layout = _ordinal_moment_layout(p, ord_mask, tuple(nths))
    n_th_tot = layout["n_th_all"]
    num_idx = layout["num_idx"]
    pstar = layout["n_cov_strict"]
    a11_size = n_th_tot + len(num_idx)

    SC_TH = np.hstack(sc_th_cols) if sc_th_cols else np.zeros((N, 0), dtype=np.float64)
    SC_VAR = np.column_stack(sc_var_cols) if sc_var_cols else np.zeros((N, 0), dtype=np.float64)
    SC_COR = np.zeros((N, pstar), dtype=np.float64)
    A21 = np.zeros((pstar, a11_size), dtype=np.float64)
    H21 = np.zeros((pstar, a11_size), dtype=np.float64)
    H22 = np.eye(pstar, dtype=np.float64)

    COR = np.eye(p, dtype=np.float64)
    pair_r = layout["pair_r"]
    pair_c = layout["pair_c"]
    num_pos = {v: k for k, v in enumerate(num_idx)}

    for p_idx, (i, j) in enumerate(zip(pair_r, pair_c)):
        # muthen1984 loop puts j < i: pair_c[p_idx] == j, pair_r[p_idx] == i
        pair_fin = fin_masks[i] & fin_masks[j]
        th_sl_i = slice(th_starts[i], th_ends[i])
        th_sl_j = slice(th_starts[j], th_ends[j])
        if not np.any(pair_fin):
            continue

        if not ord_mask[i] and not ord_mask[j]:
            # Numeric & numeric
            yi = X_g[pair_fin, i]
            yj = X_g[pair_fin, j]
            sd_i, sd_j = math.sqrt(variances[i]), math.sqrt(variances[j])
            yi_c = yi - means[i]
            yj_c = yj - means[j]
            rho = float(np.clip(np.mean(yi_c * yj_c) / max(sd_i * sd_j, 1e-12), -0.9999, 0.9999))
            COR[i, j] = COR[j, i] = rho
            R_den = max(1.0 - rho * rho, 1e-12)

            dx_mu_i = (yi_c / variances[i] - rho * yj_c / (sd_i * sd_j)) / R_den
            dx_mu_j = -(rho * yi_c / (sd_i * sd_j) - yj_c / variances[j]) / R_den
            dx_var_i = -(0.5 / variances[i] - ((yi_c * yi_c) / (variances[i] ** 2) - rho * yi_c * yj_c / (variances[i] * sd_i * sd_j)) / (2.0 * R_den))
            dx_var_j = -(0.5 / variances[j] + (rho * yi_c * yj_c / (variances[j] * sd_i * sd_j) - (yj_c * yj_c) / (variances[j] ** 2)) / (2.0 * R_den))
            z_q = (yi_c * yi_c) / variances[i] - 2.0 * rho * yi_c * yj_c / (sd_i * sd_j) + (yj_c * yj_c) / variances[j]
            dx_rho = rho / R_den + (yi_c * yj_c / (sd_i * sd_j * R_den) - z_q * rho / (R_den * R_den))

            SC_COR[pair_fin, p_idx] = dx_rho
            vi_col = n_th_tot + num_pos[i]
            vj_col = n_th_tot + num_pos[j]
            A21[p_idx, th_sl_i] = np.sum(dx_rho * dx_mu_i)
            A21[p_idx, th_sl_j] = np.sum(dx_rho * dx_mu_j)
            A21[p_idx, vi_col] = np.sum(dx_rho * dx_var_i)
            A21[p_idx, vj_col] = np.sum(dx_rho * dx_var_j)
            H21[p_idx, vi_col] = (sd_j * rho) / (2.0 * sd_i)
            H21[p_idx, vj_col] = (sd_i * rho) / (2.0 * sd_j)
            H22[p_idx, p_idx] = sd_i * sd_j

        elif ord_mask[i] and ord_mask[j]:
            # Ordered & ordered
            yi_m = y_ints[i][pair_fin]  # type: ignore[index]
            yj_m = y_ints[j][pair_fin]  # type: ignore[index]
            rho = _fit_bvord_twostep(yi_m, yj_m, ths[i], ths[j])
            COR[i, j] = COR[j, i] = rho
            R_s = math.sqrt(max(1.0 - rho * rho, 1e-12))

            z1_u = np.concatenate((ths[i], [math.inf]))
            z1_l = np.concatenate(([-math.inf], ths[i]))
            z2_u = np.concatenate((ths[j], [math.inf]))
            z2_l = np.concatenate(([-math.inf], ths[j]))

            F_uu = _bvn_cdf_grid(z1_u[:, None], z2_u[None, :], rho)
            F_lu = _bvn_cdf_grid(z1_l[:, None], z2_u[None, :], rho)
            F_ul = _bvn_cdf_grid(z1_u[:, None], z2_l[None, :], rho)
            F_ll = _bvn_cdf_grid(z1_l[:, None], z2_l[None, :], rho)
            PI = F_uu - F_lu - F_ul + F_ll
            phi_tab = (
                _dbinorm(z1_u[:, None], z2_u[None, :], rho)
                - _dbinorm(z1_l[:, None], z2_u[None, :], rho)
                - _dbinorm(z1_u[:, None], z2_l[None, :], rho)
                + _dbinorm(z1_l[:, None], z2_l[None, :], rho)
            )
            lik = PI[yi_m, yj_m]
            bad = lik <= math.sqrt(np.finfo(np.float64).eps)
            lik_safe = np.where(bad, 1.0, lik)

            dx_rho = np.where(bad, 0.0, phi_tab[yi_m, yj_m] / lik_safe)
            SC_COR[pair_fin, p_idx] = dx_rho

            # Scores wrt thresholds of i and j
            fz1_u = z1_u[yi_m]
            fz1_l = z1_l[yi_m]
            fz2_u = z2_u[yj_m]
            fz2_l = z2_l[yj_m]

            with np.errstate(invalid="ignore"):
                p2u_g1u = np.where(np.isfinite(fz2_u) & np.isfinite(fz1_u), stats.norm.cdf((fz2_u - rho * fz1_u) / R_s), np.where(np.isposinf(fz2_u), 1.0, 0.0))
                p2l_g1u = np.where(np.isfinite(fz2_l) & np.isfinite(fz1_u), stats.norm.cdf((fz2_l - rho * fz1_u) / R_s), np.where(np.isposinf(fz2_l), 1.0, 0.0))
                p2u_g1l = np.where(np.isfinite(fz2_u) & np.isfinite(fz1_l), stats.norm.cdf((fz2_u - rho * fz1_l) / R_s), np.where(np.isposinf(fz2_u), 1.0, 0.0))
                p2l_g1l = np.where(np.isfinite(fz2_l) & np.isfinite(fz1_l), stats.norm.cdf((fz2_l - rho * fz1_l) / R_s), np.where(np.isposinf(fz2_l), 1.0, 0.0))
                y1_Z1 = np.where(np.isfinite(fz1_u), stats.norm.pdf(fz1_u) * (p2u_g1u - p2l_g1u), 0.0)
                y1_Z2 = np.where(np.isfinite(fz1_l), stats.norm.pdf(fz1_l) * (p2u_g1l - p2l_g1l), 0.0)

                p1u_g2u = np.where(np.isfinite(fz1_u) & np.isfinite(fz2_u), stats.norm.cdf((fz1_u - rho * fz2_u) / R_s), np.where(np.isposinf(fz1_u), 1.0, 0.0))
                p1l_g2u = np.where(np.isfinite(fz1_l) & np.isfinite(fz2_u), stats.norm.cdf((fz1_l - rho * fz2_u) / R_s), np.where(np.isposinf(fz1_l), 1.0, 0.0))
                p1u_g2l = np.where(np.isfinite(fz1_u) & np.isfinite(fz2_l), stats.norm.cdf((fz1_u - rho * fz2_l) / R_s), np.where(np.isposinf(fz1_u), 1.0, 0.0))
                p1l_g2l = np.where(np.isfinite(fz1_l) & np.isfinite(fz2_l), stats.norm.cdf((fz1_l - rho * fz2_l) / R_s), np.where(np.isposinf(fz1_l), 1.0, 0.0))
                y2_Z1 = np.where(np.isfinite(fz2_u), stats.norm.pdf(fz2_u) * (p1u_g2u - p1l_g2u), 0.0)
                y2_Z2 = np.where(np.isfinite(fz2_l), stats.norm.pdf(fz2_l) * (p1u_g2l - p1l_g2l), 0.0)

            ci_len = len(ths[i])
            cj_len = len(ths[j])
            dx_th_i = np.zeros((len(yi_m), ci_len), dtype=np.float64)
            dx_th_j = np.zeros((len(yi_m), cj_len), dtype=np.float64)
            rows_loc = np.arange(len(yi_m))
            m1u = (yi_m < ci_len) & (~bad)
            m1l = (yi_m > 0) & (~bad)
            dx_th_i[rows_loc[m1u], yi_m[m1u]] += y1_Z1[m1u] / lik_safe[m1u]
            dx_th_i[rows_loc[m1l], yi_m[m1l] - 1] -= y1_Z2[m1l] / lik_safe[m1l]
            m2u = (yj_m < cj_len) & (~bad)
            m2l = (yj_m > 0) & (~bad)
            dx_th_j[rows_loc[m2u], yj_m[m2u]] += y2_Z1[m2u] / lik_safe[m2u]
            dx_th_j[rows_loc[m2l], yj_m[m2l] - 1] -= y2_Z2[m2l] / lik_safe[m2l]

            A21[p_idx, th_sl_i] = dx_rho @ dx_th_i
            A21[p_idx, th_sl_j] = dx_rho @ dx_th_j

        else:
            # Mixed numeric + ordered
            if ord_mask[i]:
                o_idx, n_idx = i, j
                th_sl_o, th_sl_n = th_sl_i, th_sl_j
            else:
                o_idx, n_idx = j, i
                th_sl_o, th_sl_n = th_sl_j, th_sl_i

            y_num = X_g[pair_fin, n_idx]
            y_ord = y_ints[o_idx][pair_fin]  # type: ignore[index]
            mu_n = means[n_idx]
            var_n = variances[n_idx]
            sd_n = math.sqrt(var_n)
            th_o = ths[o_idx]
            rho = _fit_bvmix_twostep(y_num, y_ord, mu_n, sd_n, th_o)
            COR[i, j] = COR[j, i] = rho
            R_s = math.sqrt(max(1.0 - rho * rho, 1e-12))
            R3 = max(1.0 - rho * rho, 1e-12) * R_s

            Z = (y_num - mu_n) / sd_n
            z_u_all = np.concatenate((th_o, [math.inf]))
            z_l_all = np.concatenate(([-math.inf], th_o))
            zu_raw = z_u_all[y_ord]
            zl_raw = z_l_all[y_ord]
            zu_s = (zu_raw - rho * Z) / R_s
            zl_s = (zl_raw - rho * Z) / R_s

            p_u = np.where(np.isfinite(zu_raw), stats.norm.cdf(zu_s), 1.0)
            p_l = np.where(np.isfinite(zl_raw), stats.norm.cdf(zl_s), 0.0)
            py2y1 = np.maximum(p_u - p_l, np.finfo(np.float64).eps)
            pyx_inv = 1.0 / py2y1
            yZ1 = np.where(np.isfinite(zu_raw), stats.norm.pdf(zu_s), 0.0)
            yZ2 = np.where(np.isfinite(zl_raw), stats.norm.pdf(zl_s), 0.0)
            diff_yZ = yZ1 - yZ2

            dx_mu = (1.0 / sd_n) * (Z + (pyx_inv * (rho / R_s) * diff_yZ))
            dx_var = (0.5 / var_n) * ((Z * Z - 1.0) + (pyx_inv * rho * Z / R_s) * diff_yZ)
            with np.errstate(invalid="ignore", over="ignore"):
                zu_safe = np.where(np.isfinite(zu_raw), zu_raw, 0.0)
                zl_safe = np.where(np.isfinite(zl_raw), zl_raw, 0.0)
                term_u = np.where(np.isfinite(zu_raw), yZ1 * (rho * zu_safe - Z), 0.0)
                term_l = np.where(np.isfinite(zl_raw), yZ2 * (rho * zl_safe - Z), 0.0)
            dx_rho = ((term_u - term_l) / R3) * pyx_inv

            co_len = len(th_o)
            dx_th_o = np.zeros((len(y_ord), co_len), dtype=np.float64)
            rows_loc = np.arange(len(y_ord))
            mu_mask = y_ord < co_len
            ml_mask = y_ord > 0
            dx_th_o[rows_loc[mu_mask], y_ord[mu_mask]] += (yZ1[mu_mask] / R_s) * pyx_inv[mu_mask]
            dx_th_o[rows_loc[ml_mask], y_ord[ml_mask] - 1] -= (yZ2[ml_mask] / R_s) * pyx_inv[ml_mask]

            SC_COR[pair_fin, p_idx] = dx_rho
            vn_col = n_th_tot + num_pos[n_idx]
            A21[p_idx, th_sl_n] = np.sum(dx_rho * dx_mu)
            A21[p_idx, th_sl_o] = dx_rho @ dx_th_o
            A21[p_idx, vn_col] = np.sum(dx_rho * dx_var)
            H21[p_idx, vn_col] = rho / (2.0 * sd_n)
            H22[p_idx, p_idx] = sd_n

    SC = np.hstack((SC_TH, SC_VAR, SC_COR))
    INNER = SC.T @ SC
    A11 = np.zeros((a11_size, a11_size), dtype=np.float64)
    for i in range(p):
        idx_l = list(range(th_starts[i], th_ends[i]))
        if not ord_mask[i]:
            idx_l.append(n_th_tot + num_pos[i])
        if idx_l:
            A11[np.ix_(idx_l, idx_l)] = INNER[np.ix_(idx_l, idx_l)]

    try:
        A11_inv = np.linalg.inv(A11)
    except np.linalg.LinAlgError:
        A11_inv = np.linalg.pinv(A11)

    da22 = np.sum(SC_COR * SC_COR, axis=0)
    A22_inv = np.diag(np.where(da22 > 1e-15, 1.0 / np.maximum(da22, 1e-15), 0.0))
    A21_inv = -A22_inv @ A21 @ A11_inv
    B_inv = np.block([
        [A11_inv, np.zeros((a11_size, pstar), dtype=np.float64)],
        [A21_inv, A22_inv],
    ])
    WLS_W = B_inv @ INNER @ B_inv.T

    # Convert correlation to covariance for numeric variables
    sds = np.where(np.array(ord_mask), 1.0, np.sqrt(variances))
    if len(num_idx) > 0:
        S_cov = COR * np.outer(sds, sds)
        H = np.block([
            [np.eye(a11_size, dtype=np.float64), np.zeros((a11_size, pstar), dtype=np.float64)],
            [H21, H22],
        ])
        WLS_W = H @ WLS_W @ H.T
        # Flip sign on numeric intercept/mean columns to represent -mean
        num_th_cols = [layout["num_mean_pos"][i] for i in num_idx]
        sign_vec = np.ones(a11_size + pstar, dtype=np.float64)
        sign_vec[num_th_cols] = -1.0
        WLS_W = WLS_W * np.outer(sign_vec, sign_vec)
    else:
        S_cov = COR
    S_cov = 0.5 * (S_cov + S_cov.T)
    Gamma_full = 0.5 * float(N) * (WLS_W + WLS_W.T)

    # Assemble WLS.obs in exact layout order
    th_obs_parts: list[np.ndarray] = []
    for i in range(p):
        if ord_mask[i]:
            th_obs_parts.append(ths[i])
        else:
            th_obs_parts.append(np.array([-means[i]], dtype=np.float64))
    wls_parts = th_obs_parts
    if num_idx:
        wls_parts.append(variances[num_idx])
    wls_parts.append(S_cov[pair_r, pair_c])
    wls_obs = np.concatenate(wls_parts)

    return S_cov, means, tuple(ths), wls_obs, Gamma_full, tuple(nths), layout


def _implied_ord_wls_est(
    spec: _ModelSpec, vals: np.ndarray, g: int, layout: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (wls_est, Sigma_star, Theta_adj, Psi_tot, mu_unc) for ordinal/mixed group g."""
    L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals, g)
    taus, scales = _assemble_group_ord(spec, vals, g)
    Sigma_unc, mu_unc, L_full, Psi_tot, _ = _implied_moments(spec, L1, B, Psi_d, Theta, nu, alpha)

    ord_mask = layout["ord_mask"]
    ord_arr = np.array(ord_mask, dtype=bool)
    Theta_adj = Theta.copy()

    if spec.scaling_parameter:
        # Delta parameterization: diag(Sigma_star)[ord] == 1, Theta_adj[ord,ord] = 1/delta^2 - (A Psi A^T)_ii
        a_psi_a = np.diag(Sigma_unc) - np.diag(Theta)
        for i in layout["ord_idx"]:
            Theta_adj[i, i] = 1.0 / max(scales[i] ** 2, 1e-12) - float(a_psi_a[i])
        s_vec = np.where(ord_arr, scales, 1.0)
        Sigma_star = Sigma_unc * np.outer(s_vec, s_vec)
        for i in layout["ord_idx"]:
            Sigma_star[i, i] = 1.0
    else:
        # Theta parameterization: scales[ord] = 1 / sqrt(diag(Sigma_unc)[ord])
        s_vec = np.where(ord_arr, 1.0 / np.sqrt(np.maximum(np.diag(Sigma_unc), 1e-12)), 1.0)
        Sigma_star = Sigma_unc * np.outer(s_vec, s_vec)
        for i in layout["ord_idx"]:
            Sigma_star[i, i] = 1.0

    th_parts: list[np.ndarray] = []
    for i in range(spec.p):
        if ord_mask[i]:
            th_parts.append(s_vec[i] * (taus[i] - mu_unc[i]))
        else:
            th_parts.append(np.array([-mu_unc[i]], dtype=np.float64))
    est_parts = th_parts
    if layout["num_idx"]:
        est_parts.append(np.diag(Sigma_star)[layout["num_idx"]])
    est_parts.append(Sigma_star[layout["pair_r"], layout["pair_c"]])
    wls_est = np.concatenate(est_parts)
    return wls_est, Sigma_star, Theta_adj, Psi_tot, mu_unc


def _accumulate_ord_wls_grad(
    spec: _ModelSpec,
    vals: np.ndarray,
    g: int,
    g_wls_est: np.ndarray,
    layout: dict[str, Any],
    grad_entries: np.ndarray,
) -> None:
    """Exact backpropagation from dL/d(wls_est) into entry-level gradient array."""
    L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals, g)
    taus, scales = _assemble_group_ord(spec, vals, g)
    Sigma_unc, mu_unc, _, _, _ = _implied_moments(spec, L1, B, Psi_d, Theta, nu, alpha)

    p = spec.p
    ord_mask = layout["ord_mask"]
    ord_arr = np.array(ord_mask, dtype=bool)
    if spec.scaling_parameter:
        s_vec = np.where(ord_arr, scales, 1.0)
    else:
        s_vec = np.where(ord_arr, 1.0 / np.sqrt(np.maximum(np.diag(Sigma_unc), 1e-12)), 1.0)
    Sigma_star = Sigma_unc * np.outer(s_vec, s_vec)

    # Unpack g_wls_est -> G_Sig_star, G_mu_unc, G_taus, G_scales
    G_Sig_star = np.zeros((p, p), dtype=np.float64)
    num_idx = layout["num_idx"]
    if num_idx:
        g_var = g_wls_est[layout["var_num_start"] : layout["cov_start"]]
        for k, vi in enumerate(num_idx):
            G_Sig_star[vi, vi] = g_var[k]
    g_cov = g_wls_est[layout["cov_start"] :]
    pair_r, pair_c = layout["pair_r"], layout["pair_c"]
    for k, (r, c) in enumerate(zip(pair_r, pair_c)):
        G_Sig_star[r, c] = G_Sig_star[c, r] = 0.5 * g_cov[k]

    G_mu_unc = np.zeros(p, dtype=np.float64)
    g_taus: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * p
    g_scales = np.zeros(p, dtype=np.float64)
    for i in range(p):
        lo, hi = layout["th_slices"][i]
        g_th_i = g_wls_est[lo:hi]
        if ord_mask[i]:
            g_taus[i] = s_vec[i] * g_th_i
            G_mu_unc[i] -= s_vec[i] * float(np.sum(g_th_i))
            g_scales[i] += float(np.dot(taus[i] - mu_unc[i], g_th_i))
        else:
            G_mu_unc[i] -= float(g_th_i[0])

    # Sigma_star = diag(s) Sigma_unc diag(s)
    G_Sig_unc = G_Sig_star * np.outer(s_vec, s_vec)
    # Accumulate d(Sigma_star)/d(s_i)
    for i in layout["ord_idx"]:
        g_scales[i] += 2.0 * float(np.dot(G_Sig_star[i, :], Sigma_star[i, :])) / max(s_vec[i], 1e-12)

    if not spec.scaling_parameter:
        # Theta parameterization: s_i = Sigma_unc[i,i]^(-1/2)
        for i in layout["ord_idx"]:
            G_Sig_unc[i, i] -= 0.5 * (s_vec[i] ** 3) * g_scales[i]

    G_Sig_unc = 0.5 * (G_Sig_unc + G_Sig_unc.T)
    _accumulate_group_grad(spec, g, G_Sig_unc, G_mu_unc, L1, B, Psi_d, nu, alpha, grad_entries)

    for idx, e in enumerate(spec.entries):
        if e.group != g:
            continue
        if e.kind == "ov_th":
            grad_entries[idx] += float(g_taus[e.lhs_idx][e.rhs_idx])
        elif e.kind == "ov_scale" and spec.scaling_parameter:
            grad_entries[idx] += float(g_scales[e.lhs_idx])


def _build_ord_delta_mat(
    spec: _ModelSpec, vals: np.ndarray, g: int, layout: dict[str, Any]
) -> np.ndarray:
    """Compute exact Jacobian Delta_g = d(wls_est_g)/d(theta) of shape (m_wls, n_free)."""
    m_wls = layout["m_wls"]
    Delta = np.zeros((m_wls, spec.n_free), dtype=np.float64)
    for m_idx in range(m_wls):
        e_vec = np.zeros(m_wls, dtype=np.float64)
        e_vec[m_idx] = 1.0
        ge = np.zeros(len(spec.entries), dtype=np.float64)
        _accumulate_ord_wls_grad(spec, vals, g, e_vec, layout, ge)
        Delta[m_idx, :] = _entries_to_theta_grad(spec, ge)
    return Delta


def _two_stage_gamma_missing(
    X_g: np.ndarray,
    mu_em: np.ndarray,
    S_em: np.ndarray,
    robust: bool,
) -> np.ndarray:
    """Compute Savalei & Bentler (2009) / Savalei & Falk (2014) incomplete Gamma in (mu, vech(S)) space."""
    N_raw, p = X_g.shape
    fin = np.isfinite(X_g)
    valid = np.any(fin, axis=1)
    Xv = X_g[valid]
    fin_v = fin[valid]
    nv = len(Xv)
    vech_r, vech_c = np.tril_indices(p)
    m_cov = len(vech_r)
    m_sat = p + m_cov

    # Build FIML NLL gradient wrt (mu, vech(S)) using central FD for exact observed H1 Hessian Abeta
    patterns = _extract_fiml_patterns(Xv)

    def _sat_grad(mu_v: np.ndarray, Sig_v: np.ndarray) -> np.ndarray:
        _, G_Sig, G_mu = _fiml_nll_and_grad(Sig_v, mu_v, patterns)
        # n2ll = -2 logl => F_ML = -logl/N = n2ll / (2*N)
        g_mu_s = 0.5 * G_mu / float(nv)
        g_sig_s = 0.5 * np.where(vech_r == vech_c, 1.0, 2.0) * G_Sig[vech_r, vech_c] / float(nv)
        return np.concatenate((g_mu_s, g_sig_s))

    # Observed H1 info Abeta (average per-obs Hessian of -logl)
    Abeta = np.zeros((m_sat, m_sat), dtype=np.float64)
    eps = 1e-6
    for k in range(p):
        dm = np.zeros(p, dtype=np.float64)
        dm[k] = eps
        Abeta[:, k] = (_sat_grad(mu_em + dm, S_em) - _sat_grad(mu_em - dm, S_em)) / (2.0 * eps)
    for k in range(m_cov):
        dS = np.zeros((p, p), dtype=np.float64)
        r, c = vech_r[k], vech_c[k]
        dS[r, c] = dS[c, r] = eps
        Abeta[:, p + k] = (_sat_grad(mu_em, S_em + dS) - _sat_grad(mu_em, S_em - dS)) / (2.0 * eps)
    Abeta = 0.5 * (Abeta + Abeta.T)
    try:
        A_inv = np.linalg.inv(Abeta)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(Abeta)

    if not robust:
        return 0.5 * (A_inv + A_inv.T)

    # Row-wise scores for Bbeta (Savalei & Falk 2014)
    Bbeta = np.zeros((m_sat, m_sat), dtype=np.float64)
    vech_map = np.full((p, p), -1, dtype=int)
    for k, (r, c) in enumerate(zip(vech_r, vech_c)):
        vech_map[r, c] = vech_map[c, r] = k
    # Group rows by missingness pattern once
    pats_map: dict[bytes, list[int]] = {}
    for row_i in range(nv):
        pats_map.setdefault(fin_v[row_i].tobytes(), []).append(row_i)
    for row_idxs in pats_map.values():
        obs_idx = np.flatnonzero(fin_v[row_idxs[0]])
        Xm = Xv[np.ix_(row_idxs, obs_idx)]
        Sig_o = S_em[np.ix_(obs_idx, obs_idx)]
        inv_So = np.linalg.inv(Sig_o)
        diff = Xm - mu_em[obs_idx][None, :]  # (nm, ko)
        # g_mu = - inv_So @ diff.T -> wait: -d(nll)/dmu = -inv_So (x - mu); outer product sign cancels!
        Y = diff @ inv_So  # (nm, ko)
        nm = len(row_idxs)
        sc = np.zeros((nm, m_sat), dtype=np.float64)
        sc[:, obs_idx] = Y
        ko = len(obs_idx)
        for a in range(ko):
            ia = obs_idx[a]
            sc[:, p + vech_map[ia, ia]] += 0.5 * (Y[:, a] * Y[:, a] - inv_So[a, a])
            for b in range(a + 1, ko):
                ib = obs_idx[b]
                sc[:, p + vech_map[ia, ib]] += (Y[:, a] * Y[:, b] - inv_So[a, b])
        Bbeta += (sc.T @ sc) / float(nv)

    Gamma_sw = A_inv @ Bbeta @ A_inv
    return 0.5 * (Gamma_sw + Gamma_sw.T)


def _compute_std_vectors(
    spec: _ModelSpec, vals: np.ndarray, grp_data: list[_GroupData] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (std_lv, std_all) across all spec entries for parameter values `vals`."""
    std_lv = np.zeros(len(spec.entries), dtype=np.float64)
    std_all = np.zeros(len(spec.entries), dtype=np.float64)

    sd_ov_g: list[np.ndarray] = []
    sd_lv_g: list[np.ndarray] = []
    sd_th_g: list[np.ndarray] = []
    for g in range(spec.n_groups):
        L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals, g)
        Sig, _, _, Psi_tot, _ = _implied_moments(spec, L1, B, Psi_d, Theta, nu, alpha)
        if spec.has_ordinal:
            _, scales = _assemble_group_ord(spec, vals, g)
            ord_arr = np.array(spec.ord_mask, dtype=bool)
            if spec.scaling_parameter:
                sd_ov = np.where(
                    ord_arr,
                    1.0 / np.maximum(scales, 1e-12),
                    np.sqrt(np.maximum(np.diag(Sig), 1e-12)),
                )
            else:
                sd_ov = np.sqrt(np.maximum(np.diag(Sig), 1e-12))
        else:
            sd_ov = np.sqrt(np.maximum(np.diag(Sig), 1e-12))
        sd_lv = np.sqrt(np.maximum(np.diag(Psi_tot), 1e-12))
        sd_th = np.sqrt(np.maximum(np.abs(np.diag(Theta)), 1e-12))
        sd_ov_g.append(sd_ov)
        sd_lv_g.append(sd_lv)
        sd_th_g.append(sd_th)

    for idx, e in enumerate(spec.entries):
        val = float(vals[idx])
        g = e.group
        sd_ov = sd_ov_g[g]
        sd_lv = sd_lv_g[g]
        sd_th = sd_th_g[g]
        if e.kind == "loading":
            std_lv[idx] = val * sd_lv[e.lhs_idx]
            std_all[idx] = (val * sd_lv[e.lhs_idx]) / sd_ov[e.rhs_idx]
        elif e.kind == "so_loading":
            std_lv[idx] = (val * sd_lv[e.lhs_idx]) / sd_lv[e.rhs_idx]
            std_all[idx] = std_lv[idx]
        elif e.kind == "lv_var":
            std_lv[idx] = val / (sd_lv[e.lhs_idx] ** 2)
            std_all[idx] = std_lv[idx]
        elif e.kind == "lv_cov":
            std_lv[idx] = val / (sd_lv[e.lhs_idx] * sd_lv[e.rhs_idx])
            std_all[idx] = std_lv[idx]
        elif e.kind == "ov_var":
            std_lv[idx] = val
            std_all[idx] = val / (sd_ov[e.lhs_idx] ** 2)
        elif e.kind == "ov_cov":
            std_lv[idx] = val
            std_all[idx] = val / (sd_th[e.lhs_idx] * sd_th[e.rhs_idx])
        elif e.kind == "ov_int":
            std_lv[idx] = val
            std_all[idx] = val / sd_ov[e.lhs_idx]
        elif e.kind == "lv_int":
            std_lv[idx] = val / sd_lv[e.lhs_idx]
            std_all[idx] = std_lv[idx]
        elif e.kind == "ov_th":
            std_lv[idx] = val
            std_all[idx] = val / sd_ov[e.lhs_idx]
        elif e.kind == "ov_scale":
            std_lv[idx] = val
            std_all[idx] = val
    return std_lv, std_all


# ── Missing-Data Helpers (FIML Patterns & Two-Stage EM) ─────────────────────


def _extract_fiml_patterns(
    X: np.ndarray,
) -> list[tuple[np.ndarray, int, np.ndarray, np.ndarray]]:
    """Group rows by missingness pattern -> list[(obs_idx, n_m, mean_m, S_m)]."""
    N, p = X.shape
    fin = np.isfinite(X)
    patterns_map: dict[bytes, list[int]] = {}
    for r in range(N):
        if not np.any(fin[r]):
            continue
        key = fin[r].tobytes()
        patterns_map.setdefault(key, []).append(r)
    out: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []
    for rows_idx in patterns_map.values():
        obs_idx = np.flatnonzero(fin[rows_idx[0]])
        Xm = X[np.ix_(rows_idx, obs_idx)]
        n_m = len(rows_idx)
        mu_m = np.mean(Xm, axis=0)
        Xc = Xm - mu_m[None, :]
        S_m = (Xc.T @ Xc) / float(n_m)
        out.append((obs_idx, n_m, mu_m, S_m))
    return out


def _em_saturated_moments(X: np.ndarray, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray, int]:
    """Expectation-Maximization saturated (mean, ML cov) for Two-Stage CFA."""
    N, p = X.shape
    fin = np.isfinite(X)
    valid_rows = np.any(fin, axis=1)
    Xv = X[valid_rows]
    fin_v = fin[valid_rows]
    nv = len(Xv)
    if nv < 3:
        raise ValueError("Not enough valid observations for EM saturated estimation.")

    mu = np.nanmean(Xv, axis=0)
    S, _ = pairwise_cov_cor(Xv, corr=False)
    S = nearest_pd(S * (nv - 1) / nv, corr=False, eps=1e-6)

    patterns = _extract_fiml_patterns(Xv)
    for _ in range(max_iter):
        jasp.check_cancelled()
        sum_x = np.zeros(p, dtype=np.float64)
        sum_xx = np.zeros((p, p), dtype=np.float64)
        for obs_idx, n_m, mu_m, S_m in patterns:
            miss_idx = np.array([j for j in range(p) if j not in set(obs_idx.tolist())], dtype=int)
            rows_m_mask = np.all(fin_v[:, obs_idx], axis=1)
            # Identify rows matching pattern exactly
            # Actually compute directly from (mu_m, S_m) sufficient statistics!
            if len(miss_idx) == 0:
                sum_x[obs_idx] += n_m * mu_m
                exx = n_m * (S_m + np.outer(mu_m, mu_m))
                sum_xx[np.ix_(obs_idx, obs_idx)] += exx
            else:
                S_oo = S[np.ix_(obs_idx, obs_idx)]
                S_mo = S[np.ix_(miss_idx, obs_idx)]
                S_mm = S[np.ix_(miss_idx, miss_idx)]
                try:
                    B = S_mo @ np.linalg.inv(S_oo)
                except np.linalg.LinAlgError:
                    B = S_mo @ np.linalg.pinv(S_oo)
                C_cond = S_mm - B @ S_mo.T
                # Conditional expectation of X_miss given X_obs: mu[miss] + B (X_obs - mu[obs])
                delta_o = mu_m - mu[obs_idx]
                mu_miss_bar = mu[miss_idx] + B @ delta_o
                sum_x[obs_idx] += n_m * mu_m
                sum_x[miss_idx] += n_m * mu_miss_bar

                ex_o_o = n_m * (S_m + np.outer(mu_m, mu_m))
                sum_xx[np.ix_(obs_idx, obs_idx)] += ex_o_o

                # E[X_m X_o^T] = n_m * (B S_m + B (mu_m - mu_o) mu_m^T + mu_miss mu_m^T? wait):
                # X_miss_hat = (mu_miss - B mu_o) + B X_o = c + B X_o
                c_vec = mu[miss_idx] - B @ mu[obs_idx]
                ex_m_o = n_m * (np.outer(c_vec, mu_m) + B @ (S_m + np.outer(mu_m, mu_m)))
                sum_xx[np.ix_(miss_idx, obs_idx)] += ex_m_o
                sum_xx[np.ix_(obs_idx, miss_idx)] += ex_m_o.T

                ex_m_m = (
                    n_m * C_cond
                    + n_m * np.outer(c_vec, c_vec)
                    + n_m * np.outer(c_vec, B @ mu_m)
                    + n_m * np.outer(B @ mu_m, c_vec)
                    + B @ ex_o_o @ B.T
                )
                sum_xx[np.ix_(miss_idx, miss_idx)] += ex_m_m

        mu_new = sum_x / float(nv)
        S_new = sum_xx / float(nv) - np.outer(mu_new, mu_new)
        S_new = nearest_pd(S_new, corr=False, eps=1e-6)
        if (
            float(np.max(np.abs(mu_new - mu))) < 1e-8
            and float(np.max(np.abs(S_new - S))) < 1e-8
        ):
            mu, S = mu_new, S_new
            break
        mu, S = mu_new, S_new

    return mu, S, nv


def _fiml_nll_and_grad(
    Sigma: np.ndarray,
    mu: np.ndarray,
    patterns: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (-2 * logl, G_Sig, G_mu) under casewise FIML patterns (without constant sum n_m |O_m| log(2pi))."""
    p = Sigma.shape[0]
    G_Sig = np.zeros((p, p), dtype=np.float64)
    G_mu = np.zeros(p, dtype=np.float64)
    n2ll = 0.0
    for obs_idx, n_m, mu_m, S_m in patterns:
        Sig_o = Sigma[np.ix_(obs_idx, obs_idx)]
        try:
            chol = np.linalg.cholesky(Sig_o)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros((p, p)), np.zeros(p)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        inv_So = np.linalg.inv(Sig_o)
        diff_mu = mu_m - mu[obs_idx]
        T_m = S_m + np.outer(diff_mu, diff_mu)
        tr_term = float(np.sum(T_m * inv_So))
        n2ll += n_m * (logdet + tr_term)

        g_so = n_m * (inv_So - inv_So @ T_m @ inv_So)
        G_Sig[np.ix_(obs_idx, obs_idx)] += g_so
        G_mu[obs_idx] += -2.0 * n_m * (inv_So @ diff_mu)
    return n2ll, 0.5 * (G_Sig + G_Sig.T), G_mu


# ── Core Cached CFA Fit Step ─────────────────────────────────────────────────


@jasp.step(cache="auto")
def _step_cfa_fit(
    group_Xs: tuple[np.ndarray | None, ...],
    group_covs: tuple[np.ndarray | None, ...],
    group_ns: tuple[int, ...],
    var_types: tuple[str, ...],
    factor_ind_idx: tuple[tuple[int, ...], ...],
    so_indices: tuple[int, ...],
    rescov_idx: tuple[tuple[int, int], ...],
    data_type: str,
    inv_testing: str,
    mean_structure: bool,
    mean_fixed: str,
    model_id: str,
    factors_uncorr: bool,
    estimator: str,
    se_type: str,
    na_action: str,
    package_mimiced: str,
    residual_variances: bool,
    manifest_intercepts_fixed_to_zero: bool,
    latent_intercepts_fixed_to_zero: bool,
    residual_single_indicator_omitted: bool,
    exogenous_latents_correlated: bool,
    thresholds_flag: bool,
    scaling_parameter: bool,
    dependent_variables_correlated: bool,
) -> dict[str, Any]:
    p = len(var_types)
    n_groups = len(group_ns)
    has_grp = n_groups > 1
    ord_mask = tuple(t == "ordinal" for t in var_types)
    has_ordinal = any(ord_mask) and data_type == "raw"

    est_low = estimator.lower()
    if est_low == "default":
        eff_est = "wlsmv" if has_ordinal else "ml"
        eff_est_disp = "DWLS" if has_ordinal else "ML"
    else:
        eff_est = est_low
        eff_est_disp = eff_est.upper()

    if data_type == "varianceCovariance" and se_type in ("robust", "bootstrap"):
        raise ValueError(
            "Robust and bootstrap standard errors are not available for variance-covariance matrix input."
        )
    if eff_est == "gls" and se_type == "robust":
        raise ValueError("Robust standard errors are not available with the GLS estimator.")

    any_na_data = data_type == "raw" and any(
        X is not None and not np.all(np.isfinite(X)) for X in group_Xs
    )
    eff_na = na_action if any_na_data else "listwise"
    if has_ordinal and any_na_data and na_action in ("fiml", "twoStage", "robustTwoStage"):
        raise ValueError(
            f"Missing data handling '{na_action}' is not supported for categorical data."
        )
    if eff_est not in ("ml", "mlm", "mlmv", "mlmvs", "mlf", "mlr") and eff_na == "fiml":
        raise ValueError(
            "FIML missing data handling is only available with ML-type estimators."
        )

    use_fiml = (eff_na == "fiml") and not has_ordinal
    use_twostage = (eff_na in ("twoStage", "robustTwoStage")) and not has_ordinal
    inv_needs_means = bool(has_grp and inv_testing in ("scalar", "strict", "structural"))
    mean_eff = bool(mean_structure or inv_needs_means)
    mean_eff_model = bool(
        mean_structure or inv_needs_means or has_ordinal or use_fiml or use_twostage
    )

    # Resolve base estimator, SE mode, and test statistic mode
    base_est = eff_est
    if eff_est in ("mlm", "mlmv", "mlmvs", "mlf", "mlr"):
        base_est = "ml"
    elif eff_est in ("wlsm", "wlsmv"):
        base_est = "dwls"
    elif eff_est in ("ulsm", "ulsmv"):
        base_est = "uls"

    is_yuan_bentler = eff_est == "mlr"
    is_scaled_shifted = eff_est in ("mlmv", "wlsmv", "ulsmv") or (has_ordinal and est_low == "default")
    is_mean_var_adj = eff_est in ("mlmvs",) or (has_ordinal and base_est == "pml")
    is_satorra = eff_est in ("mlm", "wlsm", "ulsm", "dls") or (
        use_twostage and not (is_yuan_bentler or is_scaled_shifted or is_mean_var_adj)
    )
    want_scaled_test = is_satorra or is_yuan_bentler or is_scaled_shifted or is_mean_var_adj
    robust_est = eff_est in ("mlm", "mlmv", "mlmvs", "mlr", "wlsm", "wlsmv", "ulsm", "ulsmv", "dls")
    want_robust_se = (se_type == "robust") or (
        se_type == "default" and (robust_est or has_ordinal or eff_na == "robustTwoStage")
    )

    vech_r, vech_c = np.tril_indices(p)
    m_cov = len(vech_r)

    # Prepare group data sufficient statistics
    grp_data: list[_GroupData] = []
    ord_layout: dict[str, Any] | None = None
    init_ths_all: list[tuple[np.ndarray, ...]] = []
    nths_final: tuple[int, ...] = (0,) * p

    # Detect extreme or heterogeneous manifest scales on raw continuous data and rescale to O(1)
    # during optimization, then transform parameter estimates, SEs, covariances, and log-likelihood back.
    # No-op on normal-scale datasets (max <= 1e30, min >= 1e-30, ratio <= 1e6).
    d_scale = np.ones(p, dtype=np.float64)
    did_rescale = False
    if data_type == "raw" and not has_ordinal:
        all_X_rows = [np.asarray(Xg, dtype=np.float64) for Xg in group_Xs if Xg is not None and len(Xg) > 0]
        if all_X_rows:
            X_stack = np.vstack(all_X_rows)
            col_scales = np.ones(p, dtype=np.float64)
            for j in range(p):
                vj = X_stack[:, j]
                vj = vj[np.isfinite(vj)]
                if len(vj) >= 2:
                    dj = vj - float(np.mean(vj))
                    sc_j = float(np.max(np.abs(dj)))
                    if math.isfinite(sc_j) and sc_j > 0.0:
                        col_scales[j] = sc_j
            max_sc = float(np.max(col_scales))
            min_sc = float(np.min(col_scales))
            if max_sc > 1e30 or min_sc < 1e-30 or (min_sc > 0.0 and max_sc / min_sc > 1e6):
                if model_id == "effectsCoding":
                    d_scale = np.full(p, max_sc, dtype=np.float64)
                else:
                    d_scale = col_scales
                did_rescale = True

    for g in range(n_groups):
        if data_type == "varianceCovariance":
            S_g = np.asarray(group_covs[g], dtype=np.float64)
            S_g = 0.5 * (S_g + S_g.T)
            n_g = int(group_ns[g])
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_g,
                    mean=np.zeros(p, dtype=np.float64),
                    X_complete=None,
                    patterns=None,
                    gamma_cov=None,
                    gamma_mean=S_g / float(n_g),
                    is_ordinal=False,
                    ord_mask=ord_mask,
                )
            )
            continue

        X_g = np.asarray(group_Xs[g], dtype=np.float64)
        if did_rescale:
            X_g = X_g / d_scale[None, :]
        has_na = not np.all(np.isfinite(X_g))

        if has_ordinal:
            if eff_na == "listwise":
                X_ord = X_g[np.all(np.isfinite(X_g), axis=1)]
            else:
                X_ord = X_g[np.any(np.isfinite(X_g), axis=1)]
            n_g = X_ord.shape[0]
            if n_g <= p:
                raise ValueError("Not enough valid observations to estimate CFA model.")
            S_cov, means_o, ths_o, wls_obs_o, gamma_full_o, nths_o, layout_o = (
                _ordinal_samplestats_and_gamma(X_ord, var_types)
            )
            if ord_layout is None:
                ord_layout = layout_o
                nths_final = nths_o
            init_ths_all.append(ths_o)
            Xc_comp = X_ord[np.all(np.isfinite(X_ord), axis=1)]
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_cov,
                    mean=means_o,
                    X_complete=Xc_comp if len(Xc_comp) > 0 else None,
                    patterns=None,
                    gamma_cov=None,
                    gamma_mean=None,
                    is_ordinal=True,
                    ord_mask=ord_mask,
                    n_thresholds=nths_o,
                    thresholds=ths_o,
                    wls_obs=wls_obs_o,
                    gamma_full=gamma_full_o,
                    X_raw=X_ord,
                )
            )
            continue

        if use_fiml:
            Xv = X_g[np.any(np.isfinite(X_g), axis=1)]
            pats = _extract_fiml_patterns(Xv)
            n_g = sum(pm[1] for pm in pats)
            if n_g <= p:
                raise ValueError("Not enough valid observations for FIML CFA.")
            mu_sat, S_sat, _ = _em_saturated_moments(Xv)
            Xc_comp = Xv[np.all(np.isfinite(Xv), axis=1)]
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_sat,
                    mean=mu_sat,
                    X_complete=Xc_comp if len(Xc_comp) > 0 else None,
                    patterns=pats,
                    gamma_cov=None,
                    gamma_mean=S_sat / float(n_g),
                    is_ordinal=False,
                    ord_mask=ord_mask,
                    em_mu=mu_sat,
                    em_sigma=S_sat,
                    X_raw=Xv,
                )
            )
        elif use_twostage:
            Xv = X_g[np.any(np.isfinite(X_g), axis=1)]
            mu_em, S_em, n_g = _em_saturated_moments(Xv)
            gamma_ts = _two_stage_gamma_missing(
                Xv, mu_em, S_em, robust=(eff_na == "robustTwoStage")
            )
            Xc_comp = Xv[np.all(np.isfinite(Xv), axis=1)]
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_em,
                    mean=mu_em,
                    X_complete=Xc_comp if len(Xc_comp) > 0 else None,
                    patterns=_extract_fiml_patterns(Xv),
                    gamma_cov=gamma_ts[p:, p:],
                    gamma_mean=gamma_ts[:p, :p],
                    is_ordinal=False,
                    ord_mask=ord_mask,
                    gamma_full=gamma_ts,
                    em_mu=mu_em,
                    em_sigma=S_em,
                    X_raw=Xv,
                )
            )
        elif has_na and eff_na == "pairwise":
            Xv = X_g[np.any(np.isfinite(X_g), axis=1)]
            n_g = Xv.shape[0]
            if n_g <= p:
                raise ValueError("Not more cases than number of variables.")
            S_pw, _ = pairwise_cov_cor(Xv, corr=False)
            S_pw = nearest_pd(S_pw * max(n_g - 1, 1) / float(max(n_g, 1)), corr=False, eps=1e-7)
            mu_pw = np.nanmean(Xv, axis=0)
            Yc = Xv - mu_pw[None, :]
            Z_cov = np.nan_to_num(Yc[:, vech_r] * Yc[:, vech_c] - S_pw[vech_r, vech_c][None, :], nan=0.0)
            gamma_cov = (Z_cov.T @ Z_cov) / float(n_g)
            Z_full = np.hstack((np.nan_to_num(Yc, nan=0.0), Z_cov))
            gamma_full = (Z_full.T @ Z_full) / float(n_g)
            Xc_comp = Xv[np.all(np.isfinite(Xv), axis=1)]
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_pw,
                    mean=mu_pw,
                    X_complete=Xc_comp if len(Xc_comp) > 0 else None,
                    patterns=_extract_fiml_patterns(Xv),
                    gamma_cov=gamma_cov,
                    gamma_mean=S_pw / float(n_g),
                    is_ordinal=False,
                    ord_mask=ord_mask,
                    gamma_full=gamma_full,
                    X_raw=Xv,
                )
            )
        else:
            X_lw = X_g[np.all(np.isfinite(X_g), axis=1)]
            n_g = X_lw.shape[0]
            if n_g <= p:
                raise ValueError("Not more cases than number of variables.")
            mu_g = np.mean(X_lw, axis=0)
            Xc = X_lw - mu_g[None, :]
            s_div = float(n_g) if (base_est in ("ml", "pml") or use_fiml or use_twostage) else float(max(n_g - 1, 1))
            S_g = (Xc.T @ Xc) / s_div
            S_g = 0.5 * (S_g + S_g.T)
            Z_cov = Xc[:, vech_r] * Xc[:, vech_c] - ((Xc.T @ Xc) / float(n_g))[vech_r, vech_c][None, :]
            gamma_cov = (Z_cov.T @ Z_cov) / float(n_g)
            Z_full = np.hstack((Xc, Z_cov))
            gamma_full = (Z_full.T @ Z_full) / float(n_g)
            grp_data.append(
                _GroupData(
                    n_obs=n_g,
                    S=S_g,
                    mean=mu_g,
                    X_complete=X_lw,
                    patterns=None,
                    gamma_cov=gamma_cov,
                    gamma_mean=S_g / float(n_g),
                    is_ordinal=False,
                    ord_mask=ord_mask,
                    gamma_full=gamma_full,
                    X_raw=X_lw,
                )
            )

    spec = _build_cfa_spec(
        p,
        [list(inds) for inds in factor_ind_idx],
        list(so_indices),
        list(rescov_idx),
        n_groups=n_groups,
        inv_testing=inv_testing,
        model_id=model_id,
        factors_uncorr=factors_uncorr,
        mean_eff=mean_eff,
        mean_eff_model=mean_eff_model,
        mean_fixed=mean_fixed,
        residual_variances=residual_variances,
        ord_mask=ord_mask,
        n_thresholds=nths_final,
        manifest_intercepts_fixed_to_zero=manifest_intercepts_fixed_to_zero,
        latent_intercepts_fixed_to_zero=latent_intercepts_fixed_to_zero,
        residual_single_indicator_omitted=residual_single_indicator_omitted,
        exogenous_latents_correlated=exogenous_latents_correlated,
        thresholds_flag=thresholds_flag,
        scaling_parameter=scaling_parameter,
        init_thresholds=init_ths_all if has_ordinal else None,
    )

    N_total = sum(gd.n_obs for gd in grp_data)

    # Sensible data-driven starting values & bounds
    S_avg = np.mean([gd.S for gd in grp_data], axis=0)
    mu_avg = np.mean([gd.mean for gd in grp_data], axis=0)
    diag_avg = np.maximum(np.diag(S_avg), 1e-4)

    theta0 = np.zeros(spec.n_free, dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * spec.n_free
    for e in spec.entries:
        if e.free_idx < 0:
            continue
        fi = e.free_idx
        if e.kind == "loading":
            sd_i = math.sqrt(diag_avg[e.rhs_idx])
            theta0[fi] = 0.7 * sd_i if model_id != "markerVariable" else 0.8
            bounds[fi] = (-50.0, 50.0)
        elif e.kind == "so_loading":
            theta0[fi] = 0.7
            bounds[fi] = (-50.0, 50.0)
        elif e.kind == "lv_var":
            marker_var = 0.5 * diag_avg[factor_ind_idx[e.lhs_idx][0]] if e.lhs_idx < len(factor_ind_idx) else 0.4
            theta0[fi] = max(0.1, float(marker_var))
            bounds[fi] = (1e-5, None)
        elif e.kind == "lv_cov":
            theta0[fi] = 0.05
            bounds[fi] = (-50.0, 50.0)
        elif e.kind == "ov_var":
            theta0[fi] = 1.0 if ord_mask[e.lhs_idx] else max(0.05, 0.4 * float(diag_avg[e.lhs_idx]))
            bounds[fi] = (1e-5, None)
        elif e.kind == "ov_cov":
            theta0[fi] = 0.0
            bounds[fi] = (-50.0, 50.0)
        elif e.kind == "ov_int":
            theta0[fi] = float(mu_avg[e.lhs_idx])
            bounds[fi] = (None, None)
        elif e.kind == "lv_int":
            theta0[fi] = 0.0
            bounds[fi] = (None, None)
        elif e.kind == "ov_th":
            theta0[fi] = float(e.fixed_val)
            bounds[fi] = (-20.0, 20.0)
        elif e.kind == "ov_scale":
            theta0[fi] = 1.0
            bounds[fi] = (0.05, 20.0)

    # Precompute inverse S, logdet S, normal-theory matrices, and WLS weight matrices
    s_invs: list[np.ndarray] = []
    s_logdets: list[float] = []
    w_nt_s_mats: list[np.ndarray] = []
    gamma_nt_s_mats: list[np.ndarray] = []
    w_mats_fit: list[np.ndarray] = []      # weight matrix in optimization moment space

    for gd in grp_data:
        S_pd = nearest_pd(gd.S, corr=False, eps=1e-7)
        S_inv = np.linalg.inv(S_pd)
        s_invs.append(S_inv)
        _, ld_s = np.linalg.slogdet(S_pd)
        s_logdets.append(float(ld_s))
        w_nt = _normal_theory_w_matrix(S_pd)
        gamma_nt = _normal_theory_gamma_matrix(S_pd)
        w_nt_s_mats.append(w_nt)
        gamma_nt_s_mats.append(gamma_nt)

        if has_ordinal and gd.gamma_full is not None:
            if base_est == "wls":
                g_reg = gd.gamma_full + 1e-8 * np.eye(gd.gamma_full.shape[0])
                w_mats_fit.append(np.linalg.inv(g_reg))
            elif base_est == "dwls":
                d_w = np.maximum(np.diag(gd.gamma_full), 1e-8)
                w_mats_fit.append(np.diag(1.0 / d_w))
            else:
                w_mats_fit.append(np.eye(gd.gamma_full.shape[0]))
        elif base_est == "wls":
            g_src = gd.gamma_full if mean_eff_model else gd.gamma_cov
            if g_src is not None:
                g_reg = g_src + 1e-8 * np.eye(g_src.shape[0])
                w_mats_fit.append(np.linalg.inv(g_reg))
            else:
                w_mats_fit.append(np.eye(m_cov + (p if mean_eff_model else 0)))
        elif base_est == "dwls":
            if eff_est in ("wlsm", "wlsmv") and gd.gamma_cov is not None:
                d_cov = np.maximum(np.diag(gd.gamma_cov), 1e-8)
            else:
                # Standard continuous DWLS uses diag(Gamma_NT(S))!
                d_cov = np.maximum(np.diag(gamma_nt), 1e-8)
            if mean_eff_model:
                d_mean = np.maximum(np.diag(S_pd), 1e-8)
                w_mats_fit.append(np.diag(1.0 / np.concatenate((d_mean, d_cov))))
            else:
                w_mats_fit.append(np.diag(1.0 / d_cov))
        elif base_est == "uls":
            m_tot = m_cov + (p if mean_eff_model else 0)
            w_mats_fit.append(np.eye(m_tot))
        else:
            w_mats_fit.append(w_nt)

    fiml_sat_n2ll = 0.0
    if use_fiml:
        for gd in grp_data:
            if gd.patterns is not None:
                sat_n2ll, _, _ = _fiml_nll_and_grad(gd.S, gd.mean, gd.patterns)
                fiml_sat_n2ll += sat_n2ll

    # Note: DLS with dls.a=1.0, GammaNT="model" has exact same point estimator fixed point as ML!
    opt_est = "ml" if base_est == "dls" else base_est

    # For ordinal PML: precompute bivariate contingency tables once
    pml_pair_tabs: list[list[tuple[int, int, np.ndarray]]] = []
    if has_ordinal and opt_est == "pml":
        for g, gd in enumerate(grp_data):
            Xg = gd.X_raw if gd.X_raw is not None else gd.X_complete
            assert Xg is not None
            tabs_g: list[tuple[int, int, np.ndarray]] = []
            # Map each ordinal variable to 0..C-1 integers
            y_mapped: list[np.ndarray | None] = []
            for i in range(p):
                if ord_mask[i]:
                    yi = Xg[:, i]
                    fi = np.isfinite(yi)
                    uniq = np.unique(yi[fi])
                    m_arr = np.full(len(Xg), -1, dtype=int)
                    m_arr[fi] = np.searchsorted(uniq, yi[fi]).astype(int)
                    y_mapped.append(m_arr)
                else:
                    y_mapped.append(None)
            for i in range(p):
                for j in range(i + 1, p):
                    if ord_mask[i] and ord_mask[j]:
                        yi = y_mapped[i]
                        yj = y_mapped[j]
                        assert yi is not None and yj is not None
                        ok = (yi >= 0) & (yj >= 0)
                        tab = np.zeros((nths_final[i] + 1, nths_final[j] + 1), dtype=np.float64)
                        np.add.at(tab, (yi[ok], yj[ok]), 1.0)
                        tabs_g.append((i, j, tab))
            pml_pair_tabs.append(tabs_g)

    def _eval_obj_grad_for(theta: np.ndarray, cur_est: str = opt_est) -> tuple[float, np.ndarray]:
        jasp.check_cancelled()
        vals = _expand_entry_values(spec, theta)
        grad_entries = np.zeros(len(spec.entries), dtype=np.float64)
        total_f = 0.0

        for g, gd in enumerate(grp_data):
            if has_ordinal and ord_layout is not None:
                if cur_est == "pml" and all(ord_mask):
                    # Exact pairwise bivariate probit log-likelihood objective
                    L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals, g)
                    _, Sig_star, _, _, mu_unc = _implied_ord_wls_est(spec, vals, g, ord_layout)
                    taus, scales = _assemble_group_ord(spec, vals, g)
                    try:
                        np.linalg.cholesky(Sig_star)
                    except np.linalg.LinAlgError:
                        return 1e12, np.zeros_like(theta)
                    wt = float(gd.n_obs) / float(N_total)
                    nll_g = 0.0
                    for ii, jj, tab in pml_pair_tabs[g]:
                        rho = float(np.clip(Sig_star[ii, jj], -0.995, 0.995))
                        t1 = scales[ii] * (taus[ii] - mu_unc[ii])
                        t2 = scales[jj] * (taus[jj] - mu_unc[jj])
                        z1u = np.concatenate((t1, [math.inf]))
                        z1l = np.concatenate(([-math.inf], t1))
                        z2u = np.concatenate((t2, [math.inf]))
                        z2l = np.concatenate(([-math.inf], t2))
                        pi = (
                            _bvn_cdf_grid(z1u[:, None], z2u[None, :], rho)
                            - _bvn_cdf_grid(z1l[:, None], z2u[None, :], rho)
                            - _bvn_cdf_grid(z1u[:, None], z2l[None, :], rho)
                            + _bvn_cdf_grid(z1l[:, None], z2l[None, :], rho)
                        )
                        nll_g -= float(np.sum(tab * np.log(np.clip(pi, 1e-15, 1.0))))
                    total_f += wt * (nll_g / float(gd.n_obs))
                    continue

                wls_est, Sig_star, _, _, _ = _implied_ord_wls_est(spec, vals, g, ord_layout)
                diff_w = wls_est - gd.wls_obs  # type: ignore[operator]
                W_g = w_mats_fit[g]
                w_diff = W_g @ diff_w
                # Check PD on Sig_star mildly to keep solutions admissible
                wt = float(gd.n_obs) / float(N_total)
                fg = float(np.dot(diff_w, w_diff))
                total_f += wt * fg
                _accumulate_ord_wls_grad(spec, vals, g, 2.0 * wt * w_diff, ord_layout, grad_entries)
                continue

            L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals, g)
            Sigma, mu, _, _, _ = _implied_moments(spec, L1, B, Psi_d, Theta, nu, alpha)

            if use_fiml and gd.patterns is not None:
                n2ll, g_sig, g_mu = _fiml_nll_and_grad(Sigma, mu, gd.patterns)
                if n2ll >= 1e11:
                    return 1e12, np.zeros_like(theta)
                total_f += n2ll / float(N_total)
                _accumulate_group_grad(
                    spec, g, g_sig / float(N_total), g_mu / float(N_total),
                    L1, B, Psi_d, nu, alpha, grad_entries,
                )
                continue

            wt = float(gd.n_obs) / float(N_total)
            if cur_est in ("ml", "pml"):
                try:
                    chol = np.linalg.cholesky(Sigma)
                except np.linalg.LinAlgError:
                    return 1e12, np.zeros_like(theta)
                inv_Sig = np.linalg.inv(Sigma)
                logdet_Sig = 2.0 * float(np.sum(np.log(np.diag(chol))))
                diff_mu = (gd.mean - mu) if mean_eff_model else np.zeros(p)
                T_m = gd.S + np.outer(diff_mu, diff_mu)
                fg = logdet_Sig - s_logdets[g] + float(np.sum(T_m * inv_Sig)) - p
                g_sig = inv_Sig - inv_Sig @ T_m @ inv_Sig
                g_mu = (-2.0 * (inv_Sig @ diff_mu)) if mean_eff_model else None
            elif cur_est == "gls":
                S_inv = s_invs[g]
                D = Sigma - gd.S
                DS = D @ S_inv
                fg = 0.5 * float(np.sum(DS * DS.T))
                g_sig = S_inv @ DS
                g_mu = (-2.0 * S_inv @ (gd.mean - mu)) if mean_eff_model else None
            else:
                # Continuous ULS / DWLS / WLS over [mean, vech(Sigma)] or vech(Sigma)
                W_g = w_mats_fit[g]
                if mean_eff_model:
                    diff_v = np.concatenate((mu - gd.mean, Sigma[vech_r, vech_c] - gd.S[vech_r, vech_c]))
                    w_diff = W_g @ diff_v
                    fg = float(np.dot(diff_v, w_diff))
                    g_mu = 2.0 * w_diff[:p]
                    g_sig = _unvech_sym_grad(2.0 * w_diff[p:], p)
                else:
                    diff_v = Sigma[vech_r, vech_c] - gd.S[vech_r, vech_c]
                    w_diff = W_g @ diff_v
                    fg = float(np.dot(diff_v, w_diff))
                    g_sig = _unvech_sym_grad(2.0 * w_diff, p)
                    g_mu = None

            total_f += wt * fg
            _accumulate_group_grad(
                spec, g,
                wt * g_sig,
                (wt * g_mu) if g_mu is not None else None,
                L1, B, Psi_d, nu, alpha, grad_entries,
            )

        if has_ordinal and cur_est == "pml":
            # Finite-difference gradient for ordinal PML
            eps_fd = 1e-6
            g_fd = np.zeros(spec.n_free, dtype=np.float64)
            for k in range(spec.n_free):
                tp = theta.copy(); tp[k] += eps_fd
                tm = theta.copy(); tm[k] -= eps_fd
                vp = _expand_entry_values(spec, tp)
                vm = _expand_entry_values(spec, tm)
                def _pml_val(vs_loc: np.ndarray) -> float:
                    val_t = 0.0
                    for g_i, gd_i in enumerate(grp_data):
                        _, Sig_s, _, _, mu_u = _implied_ord_wls_est(spec, vs_loc, g_i, ord_layout)  # type: ignore[arg-type]
                        taus_i, scales_i = _assemble_group_ord(spec, vs_loc, g_i)
                        wt_i = float(gd_i.n_obs) / float(N_total)
                        nl = 0.0
                        for ii, jj, tab in pml_pair_tabs[g_i]:
                            rho = float(np.clip(Sig_s[ii, jj], -0.995, 0.995))
                            t1 = scales_i[ii] * (taus_i[ii] - mu_u[ii])
                            t2 = scales_i[jj] * (taus_i[jj] - mu_u[jj])
                            z1u = np.concatenate((t1, [math.inf])); z1l = np.concatenate(([-math.inf], t1))
                            z2u = np.concatenate((t2, [math.inf])); z2l = np.concatenate(([-math.inf], t2))
                            pi = (
                                _bvn_cdf_grid(z1u[:, None], z2u[None, :], rho)
                                - _bvn_cdf_grid(z1l[:, None], z2u[None, :], rho)
                                - _bvn_cdf_grid(z1u[:, None], z2l[None, :], rho)
                                + _bvn_cdf_grid(z1l[:, None], z2l[None, :], rho)
                            )
                            nl -= float(np.sum(tab * np.log(np.clip(pi, 1e-15, 1.0))))
                        val_t += wt_i * (nl / float(gd_i.n_obs))
                    return val_t
                g_fd[k] = (_pml_val(vp) - _pml_val(vm)) / (2.0 * eps_fd)
            return float(total_f), g_fd

        return float(total_f), _entries_to_theta_grad(spec, grad_entries)

    def _eval_obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _eval_obj_grad_for(theta, opt_est)

    def _in_bounds(x_vec: np.ndarray) -> bool:
        for xi, (lo, hi) in zip(x_vec, bounds):
            if not math.isfinite(float(xi)):
                return False
            if lo is not None and float(xi) < lo:
                return False
            if hi is not None and float(xi) > hi:
                return False
        return True

    def _clip_bounds(x_vec: np.ndarray) -> np.ndarray:
        xc = x_vec.copy()
        for idx_b, (lo, hi) in enumerate(bounds):
            if lo is not None and xc[idx_b] < lo:
                xc[idx_b] = lo
            if hi is not None and xc[idx_b] > hi:
                xc[idx_b] = hi
        return xc

    # Dense BFGS handles heterogeneous second-order / mean-structure / residual-covariance
    # curvature >15x faster than L-BFGS-B; fall back to bounded L-BFGS-B if any bound
    # becomes active or BFGS does not reach tight stationarity.
    res = None
    if spec.n_free <= 250 and not (has_ordinal and opt_est == "pml"):
        res_bfgs = optimize.minimize(
            _eval_obj_grad,
            theta0,
            jac=True,
            method="BFGS",
            options={"gtol": 1e-8, "maxiter": 600},
        )
        gmax_b = float(np.max(np.abs(res_bfgs.jac))) if len(res_bfgs.jac) else 0.0
        if (
            math.isfinite(float(res_bfgs.fun))
            and float(res_bfgs.fun) < 1e10
            and _in_bounds(res_bfgs.x)
            and gmax_b < 1e-6
        ):
            res = res_bfgs
        else:
            x_warm = _clip_bounds(res_bfgs.x) if np.all(np.isfinite(res_bfgs.x)) else theta0
            f_warm, _ = _eval_obj_grad(x_warm)
            f_init, _ = _eval_obj_grad(theta0)
            start_lbfgs = x_warm if (math.isfinite(f_warm) and f_warm < f_init) else theta0
            res = optimize.minimize(
                _eval_obj_grad,
                start_lbfgs,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2500},
            )
    else:
        res = optimize.minimize(
            _eval_obj_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2500},
        )
    if not res.success and float(res.fun) >= 1e10:
        raise ValueError(f"The model could not be estimated. ({res.message})")

    theta_hat = res.x
    vals_hat = _expand_entry_values(spec, theta_hat)

    # For delta ordinal parameterization, fill derived residual variances Theta[i,i] = 1/delta^2 - (A Psi A^T)_ii
    if has_ordinal and spec.scaling_parameter and ord_layout is not None:
        for g in range(n_groups):
            _, _, Theta_adj, _, _ = _implied_ord_wls_est(spec, vals_hat, g, ord_layout)
            for idx_e, e in enumerate(spec.entries):
                if e.group == g and e.kind == "ov_var" and ord_mask[e.lhs_idx]:
                    vals_hat[idx_e] = float(Theta_adj[e.lhs_idx, e.lhs_idx])

    # Assemble final group moments and check admissibility
    Sigmas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    L1s: list[np.ndarray] = []
    Bs: list[np.ndarray] = []
    Psi_ds: list[np.ndarray] = []
    Psi_tots: list[np.ndarray] = []
    Thetas: list[np.ndarray] = []
    nus: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    wls_ests: list[np.ndarray] = []

    for g in range(n_groups):
        L1, B, Psi_d, Theta, nu, alpha = _assemble_group_mats(spec, vals_hat, g)
        if has_ordinal and ord_layout is not None:
            wls_e_g, Sig, Theta_adj, Psi_tot, mu = _implied_ord_wls_est(spec, vals_hat, g, ord_layout)
            Theta = Theta_adj
            wls_ests.append(wls_e_g)
        else:
            Sig, mu, _, Psi_tot, _ = _implied_moments(spec, L1, B, Psi_d, Theta, nu, alpha)
            if mean_eff_model:
                wls_ests.append(np.concatenate((mu, Sig[vech_r, vech_c])))
            else:
                wls_ests.append(Sig[vech_r, vech_c])

        if np.any(np.diag(Theta) < -1e-6) or np.any(np.diag(Psi_tot) <= 1e-8):
            raise ValueError(
                "The fitted CFA model is not admissible (e.g., negative variance or non-positive definite covariance matrix)."
            )
        if np.any(np.linalg.eigvalsh(Sig) <= 1e-9):
            raise ValueError(
                "The fitted CFA model is not admissible (implied covariance matrix is not positive definite)."
            )
        Sigmas.append(Sig)
        mus.append(mu)
        L1s.append(L1)
        Bs.append(B)
        Psi_ds.append(Psi_d)
        Psi_tots.append(Psi_tot)
        Thetas.append(Theta)
        nus.append(nu)
        alphas.append(alpha)

    # Degrees of freedom
    if has_ordinal and ord_layout is not None:
        n_moments_total = n_groups * int(ord_layout["m_wls"])
        baseline_df = int(n_groups * ord_layout["n_cov_strict"])
    else:
        n_moments_total = n_groups * (p * (p + 1) // 2 + (p if mean_eff_model else 0))
        baseline_df = int(n_groups * p * (p - 1) // 2)
    df_model = int(n_moments_total - spec.n_free)
    if df_model < 0:
        raise ValueError("The model could not be estimated: no degrees of freedom left.")

    # Browne (1984) residual test helper for continuous ULS / DWLS
    def _browne_nt_stat(S_g: np.ndarray, Sig_g: np.ndarray, W_nt: np.ndarray, Delta_cov: np.ndarray | None, n_fac: float) -> float:
        r_v = Sig_g[vech_r, vech_c] - S_g[vech_r, vech_c]
        q_tot = float(r_v @ W_nt @ r_v)
        if Delta_cov is not None and Delta_cov.shape[1] > 0:
            WD = W_nt @ Delta_cov
            q_mod = float((r_v @ WD) @ np.linalg.pinv(Delta_cov.T @ WD) @ (WD.T @ r_v))
            return n_fac * max(0.0, q_tot - q_mod)
        return n_fac * max(0.0, q_tot)

    # Build Delta matrices & model weights per group in exact test/information moment space
    d_mats = _build_dSig_dmu_list(spec, vals_hat)
    Delta_test_groups: list[np.ndarray] = []
    W_test_groups: list[np.ndarray] = []
    wls_obs_list: list[np.ndarray] = []
    wls_est_gfi_list: list[np.ndarray] = []
    w_gfi_mats: list[np.ndarray] = []

    for g, gd in enumerate(grp_data):
        if has_ordinal and ord_layout is not None:
            Delta_g = _build_ord_delta_mat(spec, vals_hat, g, ord_layout)
            W_g = w_mats_fit[g]
            Delta_test_groups.append(Delta_g)
            W_test_groups.append(W_g)
            wls_obs_list.append(gd.wls_obs)  # type: ignore[arg-type]
            wls_est_gfi_list.append(wls_ests[g])
            w_gfi_mats.append(W_g)
        else:
            if mean_eff_model:
                Delta_g = np.vstack([
                    np.column_stack([dmu for _, dmu in d_mats[g]]),
                    np.column_stack([dSig[vech_r, vech_c] for dSig, _ in d_mats[g]]),
                ]) if spec.n_free > 0 else np.zeros((p + m_cov, 0), dtype=np.float64)
            else:
                Delta_g = (
                    np.column_stack([dSig[vech_r, vech_c] for dSig, _ in d_mats[g]])
                    if spec.n_free > 0
                    else np.zeros((m_cov, 0), dtype=np.float64)
                )
            Delta_test_groups.append(Delta_g)

            if base_est in ("ml", "dls"):
                inv_Sig = np.linalg.inv(Sigmas[g])
                W_sig_cov = _normal_theory_w_matrix(Sigmas[g])
                if mean_eff_model:
                    W_g = np.block([
                        [inv_Sig, np.zeros((p, m_cov), dtype=np.float64)],
                        [np.zeros((m_cov, p), dtype=np.float64), W_sig_cov],
                    ])
                else:
                    W_g = W_sig_cov
                W_test_groups.append(W_g)
            elif base_est == "gls":
                if mean_eff_model:
                    W_g = np.block([
                        [s_invs[g], np.zeros((p, m_cov), dtype=np.float64)],
                        [np.zeros((m_cov, p), dtype=np.float64), w_nt_s_mats[g]],
                    ])
                else:
                    W_g = w_nt_s_mats[g]
                W_test_groups.append(W_g)
            else:
                W_test_groups.append(w_mats_fit[g])

            # WLS vectors & V matrix matching lavaan::lav_fit_gfi
            include_mean_gfi = mean_eff_model and (
                mean_structure or inv_needs_means or use_fiml or package_mimiced == "mplus"
            )
            if include_mean_gfi:
                wls_obs_list.append(np.concatenate((gd.mean, gd.S[vech_r, vech_c])))
                wls_est_gfi_list.append(np.concatenate((mus[g], Sigmas[g][vech_r, vech_c])))
                if base_est in ("ml", "dls"):
                    inv_Sig = np.linalg.inv(Sigmas[g])
                    w_gfi_mats.append(np.block([
                        [inv_Sig, np.zeros((p, m_cov), dtype=np.float64)],
                        [np.zeros((m_cov, p), dtype=np.float64), _normal_theory_w_matrix(Sigmas[g])],
                    ]))
                elif base_est == "gls":
                    w_gfi_mats.append(np.block([
                        [s_invs[g], np.zeros((p, m_cov), dtype=np.float64)],
                        [np.zeros((m_cov, p), dtype=np.float64), w_nt_s_mats[g]],
                    ]))
                else:
                    w_gfi_mats.append(W_test_groups[g] if mean_eff_model else np.block([
                        [np.diag(1.0 / np.maximum(np.diag(gd.S), 1e-8)), np.zeros((p, m_cov))],
                        [np.zeros((m_cov, p)), w_mats_fit[g]],
                    ]))
            else:
                wls_obs_list.append(gd.S[vech_r, vech_c])
                wls_est_gfi_list.append(Sigmas[g][vech_r, vech_c])
                if base_est in ("ml", "dls"):
                    w_gfi_mats.append(_normal_theory_w_matrix(Sigmas[g]))
                elif base_est == "gls":
                    w_gfi_mats.append(w_nt_s_mats[g])
                else:
                    w_gfi_mats.append(w_mats_fit[g][:m_cov, :m_cov] if mean_eff_model else w_mats_fit[g])

    # Unscaled model & baseline chi-square
    eqs_scale = float(max(N_total - n_groups, 1)) / float(max(N_total, 1)) if package_mimiced == "eqs" else 1.0
    if use_fiml:
        mod_n2ll = sum(
            _fiml_nll_and_grad(Sigmas[g], mus[g], grp_data[g].patterns)[0]  # type: ignore[arg-type]
            for g in range(n_groups)
        )
        chisq = max(0.0, float(mod_n2ll - fiml_sat_n2ll)) * eqs_scale
        base_n2ll = 0.0
        for g, gd in enumerate(grp_data):
            Sig_0 = np.diag(np.maximum(np.diag(gd.S), 1e-6))
            b_n2ll, _, _ = _fiml_nll_and_grad(Sig_0, gd.mean, gd.patterns)  # type: ignore[arg-type]
            base_n2ll += b_n2ll
        baseline_chisq = max(0.0, float(base_n2ll - fiml_sat_n2ll)) * eqs_scale
    elif has_ordinal and ord_layout is not None:
        if base_est == "pml" and all(ord_mask):
            # Pairwise likelihood ratio vs saturated pairs (multiplied by 2 * n_g)
            chisq = 0.0
            for g, gd in enumerate(grp_data):
                taus_g, scales_g = _assemble_group_ord(spec, vals_hat, g)
                ll_mod, ll_sat = 0.0, 0.0
                for ii, jj, tab in pml_pair_tabs[g]:
                    rho = float(np.clip(Sigmas[g][ii, jj], -0.995, 0.995))
                    t1 = scales_g[ii] * (taus_g[ii] - mus[g][ii])
                    t2 = scales_g[jj] * (taus_g[jj] - mus[g][jj])
                    z1u = np.concatenate((t1, [math.inf])); z1l = np.concatenate(([-math.inf], t1))
                    z2u = np.concatenate((t2, [math.inf])); z2l = np.concatenate(([-math.inf], t2))
                    pi = (
                        _bvn_cdf_grid(z1u[:, None], z2u[None, :], rho)
                        - _bvn_cdf_grid(z1l[:, None], z2u[None, :], rho)
                        - _bvn_cdf_grid(z1u[:, None], z2l[None, :], rho)
                        + _bvn_cdf_grid(z1l[:, None], z2l[None, :], rho)
                    )
                    n_ij = float(np.sum(tab))
                    p_emp = np.where(tab > 0, tab / max(n_ij, 1.0), 1.0)
                    ll_mod += float(np.sum(tab * np.log(np.clip(pi, 1e-15, 1.0))))
                    ll_sat += float(np.sum(tab * np.log(p_emp)))
                chisq += max(0.0, 2.0 * (ll_sat - ll_mod))
            baseline_chisq = float(sum(float(gd.n_obs) * float(np.dot(
                np.concatenate((gd.wls_obs[:ord_layout["cov_start"]] - gd.wls_obs[:ord_layout["cov_start"]], gd.wls_obs[ord_layout["cov_start"]:])),
                w_mats_fit[g] @ np.concatenate((np.zeros(ord_layout["cov_start"]), gd.wls_obs[ord_layout["cov_start"]:])),
            )) for g, gd in enumerate(grp_data)))
        else:
            chisq = 0.0
            baseline_chisq = 0.0
            for g, gd in enumerate(grp_data):
                n_wls_fac = float(max(gd.n_obs - 1, 1))
                diff_m = wls_ests[g] - gd.wls_obs  # type: ignore[operator]
                chisq += n_wls_fac * max(0.0, float(diff_m @ w_mats_fit[g] @ diff_m))
                # Baseline model: free thresholds & means & num variances, zero off-diag covariances
                diff_0 = np.concatenate((
                    np.zeros(ord_layout["cov_start"], dtype=np.float64),
                    -gd.wls_obs[ord_layout["cov_start"]:],  # type: ignore[index]
                ))
                baseline_chisq += n_wls_fac * max(0.0, float(diff_0 @ w_mats_fit[g] @ diff_0))
    else:
        chisq = 0.0
        baseline_chisq = 0.0
        # Baseline diagonal index selector matrix for vech
        diag_vech_idx = [k for k, (r, c) in enumerate(zip(vech_r, vech_c)) if r == c]
        Delta_0_cov = np.zeros((m_cov, p), dtype=np.float64)
        for j, k_idx in enumerate(diag_vech_idx):
            Delta_0_cov[k_idx, j] = 1.0

        for g, gd in enumerate(grp_data):
            Sig = Sigmas[g]
            if base_est in ("ml", "pml"):
                _, ld_sig = np.linalg.slogdet(Sig)
                inv_sig = np.linalg.inv(Sig)
                diff_m = (gd.mean - mus[g]) if mean_eff_model else np.zeros(p)
                T_m = gd.S + np.outer(diff_m, diff_m)
                fg = float(ld_sig - s_logdets[g] + np.sum(T_m * inv_sig) - p)
                fg_0 = float(np.sum(np.log(np.maximum(np.diag(gd.S), 1e-12))) - s_logdets[g])
                n_fac = float(gd.n_obs) * eqs_scale
                chisq += n_fac * max(0.0, fg)
                baseline_chisq += n_fac * max(0.0, fg_0)
            elif base_est == "dls":
                W_dls = _normal_theory_w_matrix(Sig)
                r_v = Sig[vech_r, vech_c] - gd.S[vech_r, vech_c]
                chisq += float(max(gd.n_obs - 1, 1)) * max(0.0, float(r_v @ W_dls @ r_v))
                baseline_chisq += _browne_nt_stat(
                    gd.S, np.diag(np.diag(gd.S)), w_nt_s_mats[g], Delta_0_cov, float(max(gd.n_obs - 1, 1))
                )
            elif base_est == "gls":
                D = Sig - gd.S
                DS = D @ s_invs[g]
                n_wls_fac = float(max(gd.n_obs - 1, 1))
                chisq += n_wls_fac * max(0.0, 0.5 * float(np.sum(DS * DS.T)))
                baseline_chisq += _browne_nt_stat(
                    gd.S, np.diag(np.diag(gd.S)), w_nt_s_mats[g], Delta_0_cov, n_wls_fac
                )
            elif eff_est in ("dwls", "uls") and not want_scaled_test:
                # Continuous standard DWLS / ULS uses Browne normal-theory residual test
                Delta_cov_g = (
                    Delta_test_groups[g][p:, :] if mean_eff_model else Delta_test_groups[g]
                )
                n_wls_fac = float(max(gd.n_obs - 1, 1))
                chisq += _browne_nt_stat(gd.S, Sig, w_nt_s_mats[g], Delta_cov_g, n_wls_fac)
                baseline_chisq += _browne_nt_stat(
                    gd.S, np.diag(np.diag(gd.S)), w_nt_s_mats[g], Delta_0_cov, n_wls_fac
                )
            else:
                # WLS / WLSM / WLSMV / ULSM / ULSMV
                n_wls_fac = float(max(gd.n_obs - 1, 1))
                diff_v = wls_ests[g] - (
                    np.concatenate((gd.mean, gd.S[vech_r, vech_c]))
                    if mean_eff_model
                    else gd.S[vech_r, vech_c]
                )
                chisq += n_wls_fac * max(0.0, float(diff_v @ w_mats_fit[g] @ diff_v))
                diff_0_cov = np.diag(np.diag(gd.S))[vech_r, vech_c] - gd.S[vech_r, vech_c]
                if mean_eff_model:
                    diff_0 = np.concatenate((np.zeros(p), diff_0_cov))
                    D0_w = np.zeros((p + m_cov, 2 * p), dtype=np.float64)
                    D0_w[:p, :p] = np.eye(p)
                    D0_w[p:, p:] = Delta_0_cov
                else:
                    diff_0 = diff_0_cov
                    D0_w = Delta_0_cov
                W_fit_g = w_mats_fit[g]
                q0 = float(diff_0 @ W_fit_g @ diff_0)
                WD0 = W_fit_g @ D0_w
                q0_proj = float((diff_0 @ WD0) @ np.linalg.pinv(D0_w.T @ WD0) @ (WD0.T @ diff_0))
                baseline_chisq += n_wls_fac * max(0.0, q0 - q0_proj)

    pvalue = float(stats.chi2.sf(chisq, df_model)) if df_model > 0 else 1.0

    # Information matrix, Meat matrix, and Variance-Covariance (vcov)
    Info = np.zeros((spec.n_free, spec.n_free), dtype=np.float64)
    Meat = np.zeros((spec.n_free, spec.n_free), dtype=np.float64)

    if use_fiml:
        # FIML expected information across patterns
        for g, gd in enumerate(grp_data):
            if gd.patterns is None:
                continue
            for obs_idx, n_m, mu_m, S_m in gd.patterns:
                inv_Sig_o = np.linalg.inv(Sigmas[g][np.ix_(obs_idx, obs_idx)])
                As_o = [inv_Sig_o @ dSig[np.ix_(obs_idx, obs_idx)] for dSig, _ in d_mats[g]]
                dmus_o = [dmu[obs_idx] for _, dmu in d_mats[g]]
                for a in range(spec.n_free):
                    for b in range(a, spec.n_free):
                        v = 0.5 * float(np.sum(As_o[a] * As_o[b].T)) + float(dmus_o[a] @ inv_Sig_o @ dmus_o[b])
                        Info[a, b] += n_m * v
                        if a != b:
                            Info[b, a] += n_m * v
        # For robust FIML (or observed FIML Hessian) compute casewise pattern scores & observed Hessian
        if want_robust_se or is_yuan_bentler:
            for g, gd in enumerate(grp_data):
                if gd.X_raw is None:
                    continue
                Xv = gd.X_raw
                fin_v = np.isfinite(Xv)
                pats_map: dict[bytes, list[int]] = {}
                for r_i in range(len(Xv)):
                    if np.any(fin_v[r_i]):
                        pats_map.setdefault(fin_v[r_i].tobytes(), []).append(r_i)
                for row_idxs in pats_map.values():
                    obs_idx = np.flatnonzero(fin_v[row_idxs[0]])
                    Xm = Xv[np.ix_(row_idxs, obs_idx)]
                    Xc_m = Xm - mus[g][obs_idx][None, :]
                    inv_So = np.linalg.inv(Sigmas[g][np.ix_(obs_idx, obs_idx)])
                    Y_s = Xc_m @ inv_So
                    nm = len(row_idxs)
                    sc = np.empty((nm, spec.n_free), dtype=np.float64)
                    for a in range(spec.n_free):
                        dSig_a, dmu_a = d_mats[g][a]
                        dSig_o = dSig_a[np.ix_(obs_idx, obs_idx)]
                        tr_a = float(np.sum(inv_So * dSig_o))
                        quad_a = np.sum((Y_s @ dSig_o) * Y_s, axis=1)
                        sc[:, a] = 0.5 * (quad_a - tr_a) + (Y_s @ dmu_a[obs_idx])
                    Meat += sc.T @ sc
    elif use_twostage:
        for g, gd in enumerate(grp_data):
            Delta_g = Delta_test_groups[g]
            W_g = W_test_groups[g]
            Info += gd.n_obs * (Delta_g.T @ W_g @ Delta_g)
            if gd.gamma_full is not None:
                Meat += gd.n_obs * (Delta_g.T @ W_g @ gd.gamma_full @ W_g @ Delta_g)
    elif base_est in ("ml", "pml") and not has_ordinal:
        for g, gd in enumerate(grp_data):
            inv_Sig = np.linalg.inv(Sigmas[g])
            As = [inv_Sig @ dSig for dSig, _ in d_mats[g]]
            dmus = [dmu for _, dmu in d_mats[g]]
            for a in range(spec.n_free):
                for b in range(a, spec.n_free):
                    v = 0.5 * float(np.sum(As[a] * As[b].T))
                    if mean_eff_model:
                        v += float(dmus[a] @ inv_Sig @ dmus[b])
                    Info[a, b] += gd.n_obs * v
                    if a != b:
                        Info[b, a] += gd.n_obs * v

            # Always center X_complete around model means if mean_eff_model else sample means gd.mean!
            if gd.X_complete is not None and len(gd.X_complete) > 2:
                obs_mean_ref = mus[g] if mean_eff_model else gd.mean
                Xc = gd.X_complete - obs_mean_ref[None, :]
                n_c = len(Xc)
                Y_s = Xc @ inv_Sig
                scores = np.empty((n_c, spec.n_free), dtype=np.float64)
                for a in range(spec.n_free):
                    dSig_a, dmu_a = d_mats[g][a]
                    tr_a = float(np.sum(inv_Sig * dSig_a))
                    quad_a = np.sum((Y_s @ dSig_a) * Y_s, axis=1)
                    scores[:, a] = 0.5 * (quad_a - tr_a) + ((Y_s @ dmu_a) if mean_eff_model else 0.0)
                Meat += (gd.n_obs / float(n_c)) * (scores.T @ scores)
    else:
        # GLS / WLS / DWLS / ULS / DLS / Ordinal
        for g, gd in enumerate(grp_data):
            Delta_g = Delta_test_groups[g]
            W_g = W_test_groups[g]
            n_info_fac = float(gd.n_obs)
            Info += n_info_fac * (Delta_g.T @ W_g @ Delta_g)
            if has_ordinal:
                G_g = gd.gamma_full if base_est != "wls" else None
            elif base_est == "wls":
                G_g = None
            elif base_est == "gls" or (eff_est in ("dwls", "uls") and not want_robust_se):
                G_g = gamma_nt_s_mats[g] if not mean_eff_model else np.block([
                    [gd.S, np.zeros((p, m_cov))],
                    [np.zeros((m_cov, p)), gamma_nt_s_mats[g]],
                ])
            else:
                G_g = gd.gamma_full if mean_eff_model else gd.gamma_cov

            if G_g is not None:
                Meat += n_info_fac * (Delta_g.T @ W_g @ G_g @ W_g @ Delta_g)
            else:
                Meat += n_info_fac * (Delta_g.T @ W_g @ Delta_g)

    # Observed Hessian for MLR (yuan.bentler.mplus) and FIML (lavaan default information="observed")
    H_obs: np.ndarray | None = None
    if (is_yuan_bentler or use_fiml) and spec.n_free > 0 and not has_ordinal:
        eps_h = 1e-5
        H_fd = np.zeros((spec.n_free, spec.n_free), dtype=np.float64)
        for k in range(spec.n_free):
            tp = theta_hat.copy(); tp[k] += eps_h
            tm = theta_hat.copy(); tm[k] -= eps_h
            _, gp = _eval_obj_grad_for(tp, "ml")
            _, gm = _eval_obj_grad_for(tm, "ml")
            H_fd[:, k] = (gp - gm) / (2.0 * eps_h)
        H_cand = 0.25 * float(N_total) * (H_fd + H_fd.T)
        if np.all(np.isfinite(H_cand)) and np.all(np.linalg.eigvalsh(H_cand) > 1e-10):
            H_obs = H_cand

    # Invert Information -> vcov (ML/FML divide by N, others N - G matching lav_model_vcov)
    n_vcov_scale = 1.0 if (base_est in ("ml", "pml") and not has_ordinal) else (
        float(N_total) / float(max(N_total - n_groups, 1))
    )
    Info_use = H_obs if (H_obs is not None) else Info
    try:
        vcov_std = np.linalg.inv(Info_use)
    except np.linalg.LinAlgError:
        vcov_std = np.linalg.pinv(Info_use)

    if Info_use is Info:
        vcov_exp = vcov_std
    else:
        try:
            vcov_exp = np.linalg.inv(Info)
        except np.linalg.LinAlgError:
            vcov_exp = np.linalg.pinv(Info)

    if eff_est == "mlf" and np.any(Meat != 0.0):
        try:
            vcov = np.linalg.inv(Meat)
        except np.linalg.LinAlgError:
            vcov = np.linalg.pinv(Meat)
    elif use_twostage:
        vcov = vcov_std @ Meat @ vcov_std
    elif has_ordinal or base_est in ("wls", "dwls", "uls", "gls", "dls"):
        vcov = (vcov_std @ Meat @ vcov_std) * n_vcov_scale
    elif (want_robust_se or is_yuan_bentler) and np.any(Meat != 0.0):
        vcov = vcov_std @ Meat @ vcov_std
    else:
        vcov = vcov_std
    vcov = 0.5 * (vcov + vcov.T)

    # Scaled / Shifted / Yuan-Bentler test statistics
    chisq_scaled: float | None = None
    df_scaled: float | None = None
    pvalue_scaled: float | None = None
    baseline_chisq_scaled: float | None = None
    baseline_df_scaled: float | None = None
    rmsea_scl_x2: float | None = None
    rmsea_scl_df: float | None = None

    if want_scaled_test and df_model > 0 and spec.n_free > 0:
        if is_yuan_bentler and H_obs is not None and np.any(Meat != 0.0):
            # Yuan-Bentler Mplus correction: c = (tr(A1 @ Gamma) - tr(Meat @ H_obs^-1)) / df
            tr_h1 = 0.0
            tr_h0_0 = 0.0
            tr_h1_0 = 0.0
            for g, gd in enumerate(grp_data):
                G_g = gd.gamma_full if mean_eff_model else gd.gamma_cov
                if G_g is None:
                    continue
                if mean_eff_model:
                    A1_g = np.block([
                        [s_invs[g], np.zeros((p, m_cov), dtype=np.float64)],
                        [np.zeros((m_cov, p), dtype=np.float64), w_nt_s_mats[g]],
                    ])
                else:
                    A1_g = w_nt_s_mats[g]
                tr_h1 += float(np.trace(A1_g @ G_g))
                # Baseline MLR (yuan.bentler.mplus): tr(A1_g @ G_g) - tr(Meat_0 @ H_0^{-1})
                # For independent baseline model Sig_0 = diag(S), Meat_0 / H_0 reduces cleanly to diagonal terms:
                diag_v = [k for k, (r, c) in enumerate(zip(vech_r, vech_c)) if r == c]
                if mean_eff_model:
                    # Free means (tr(S_ii^-1 Var_mean_i) == sum 1) + free diagonal variances
                    diag_gamma = np.array([G_g[p + k, p + k] for k in diag_v], dtype=np.float64)
                    diag_s = np.maximum(np.diag(gd.S), 1e-12)
                    tr_h0_0_g = float(p) + float(np.sum(diag_gamma / (2.0 * diag_s * diag_s)))
                    tr_h1_0 += float(np.trace(A1_g @ G_g)) - tr_h0_0_g
                else:
                    diag_gamma = np.array([G_g[k, k] for k in diag_v], dtype=np.float64)
                    diag_s = np.maximum(np.diag(gd.S), 1e-12)
                    tr_h0_0_g = float(np.sum(diag_gamma / (2.0 * diag_s * diag_s)))
                    tr_h1_0 += float(np.trace(A1_g @ G_g)) - tr_h0_0_g
            tr_h0 = float(np.trace(Meat @ vcov_std))
            tr_ug_yb = tr_h1 - tr_h0
            c_yb = tr_ug_yb / float(df_model)
            if c_yb > 1e-8:
                chisq_scaled = max(0.0, chisq / c_yb)
                df_scaled = float(df_model)
                pvalue_scaled = float(stats.chi2.sf(chisq_scaled, df_scaled))
                rmsea_scl_x2 = chisq
                rmsea_scl_df = tr_ug_yb
            if baseline_df > 0 and tr_h1_0 > 1e-8:
                c_yb_0 = tr_h1_0 / float(baseline_df)
                baseline_chisq_scaled = max(0.0, baseline_chisq / c_yb_0)
                baseline_df_scaled = float(baseline_df)
        else:
            # Satorra-Bentler / Scaled.Shifted / Mean.Var.Adjusted over stacked multi-group U @ Gamma
            # Assemble full joint matrix so equality constraints across groups match lavaan exactly
            tr_ug = 0.0
            tr_ug2 = 0.0
            tr_ug_0 = 0.0
            tr_ug2_0 = 0.0

            sum_DtWD = np.zeros((spec.n_free, spec.n_free), dtype=np.float64)
            u_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for g, gd in enumerate(grp_data):
                G_g = gd.gamma_full if (has_ordinal or mean_eff_model) else gd.gamma_cov
                if G_g is None:
                    continue
                Delta_g = Delta_test_groups[g]
                W_g = W_test_groups[g]
                sum_DtWD += Delta_g.T @ W_g @ Delta_g
                u_blocks.append((W_g, Delta_g, G_g))

            if u_blocks and np.any(sum_DtWD != 0.0):
                inv_DtWD = np.linalg.pinv(sum_DtWD)
                # Compute tr(U @ Gamma) and tr((U @ Gamma)^2) using block cross-terms for constrained groups
                # For each group g, UG_{gg} = (W_g - W_g D_g inv_DtWD D_g^T W_g) G_g; cross term tr((U_gh G_h)(U_hg G_g))
                n_ub = len(u_blocks)
                WD_list = [W_g @ Delta_g for W_g, Delta_g, _ in u_blocks]
                UG_diag = [
                    (W_g - WD_g @ inv_DtWD @ WD_g.T) @ G_g
                    for (W_g, _, G_g), WD_g in zip(u_blocks, WD_list)
                ]
                for g_i in range(n_ub):
                    tr_ug += float(np.trace(UG_diag[g_i]))
                    tr_ug2 += float(np.trace(UG_diag[g_i] @ UG_diag[g_i]))
                    for g_j in range(g_i + 1, n_ub):
                        # Cross block: U_ij = -WD_i @ inv_DtWD @ WD_j^T
                        U_ij = -(WD_list[g_i] @ inv_DtWD @ WD_list[g_j].T)
                        G_i = u_blocks[g_i][2]
                        G_j = u_blocks[g_j][2]
                        cross_tr = float(np.sum((U_ij @ G_j) * (G_i @ U_ij).T))
                        tr_ug2 += 2.0 * cross_tr

            # Baseline scaled trace tr(U0 @ Gamma) and tr((U0 @ Gamma)^2)
            for g, gd in enumerate(grp_data):
                G_g = gd.gamma_full if (has_ordinal or mean_eff_model) else gd.gamma_cov
                if G_g is None:
                    continue
                if has_ordinal and ord_layout is not None:
                    m_tot_g = ord_layout["m_wls"]
                    n_free_0 = ord_layout["cov_start"]
                    D0 = np.zeros((m_tot_g, n_free_0), dtype=np.float64)
                    D0[:n_free_0, :n_free_0] = np.eye(n_free_0)
                    W0 = w_mats_fit[g]
                elif mean_eff_model:
                    diag_v = [k for k, (r, c) in enumerate(zip(vech_r, vech_c)) if r == c]
                    D0 = np.zeros((p + m_cov, 2 * p), dtype=np.float64)
                    D0[:p, :p] = np.eye(p)
                    for j, k_idx in enumerate(diag_v):
                        D0[p + k_idx, p + j] = 1.0
                    W0 = W_test_groups[g] if base_est in ("dwls", "uls", "wls") else np.block([
                        [np.diag(1.0 / np.maximum(np.diag(gd.S), 1e-12)), np.zeros((p, m_cov))],
                        [np.zeros((m_cov, p)), _normal_theory_w_matrix(np.diag(np.maximum(np.diag(gd.S), 1e-12)))],
                    ])
                else:
                    diag_v = [k for k, (r, c) in enumerate(zip(vech_r, vech_c)) if r == c]
                    D0 = np.zeros((m_cov, p), dtype=np.float64)
                    for j, k_idx in enumerate(diag_v):
                        D0[k_idx, j] = 1.0
                    W0 = W_test_groups[g] if base_est in ("dwls", "uls", "wls") else _normal_theory_w_matrix(
                        np.diag(np.maximum(np.diag(gd.S), 1e-12))
                    )
                U0 = W0 - W0 @ D0 @ np.linalg.pinv(D0.T @ W0 @ D0) @ D0.T @ W0
                U0G = U0 @ G_g
                tr_ug_0 += float(np.trace(U0G))
                tr_ug2_0 += float(np.trace(U0G @ U0G))

            if tr_ug > 1e-8:
                if is_scaled_shifted and tr_ug2 > 1e-10:
                    # Mplus / lavaan scaled.shifted: df = df_model, a = sqrt(df / tr_ug2), shift = df - a * tr_ug
                    a_sh = math.sqrt(float(df_model) / tr_ug2)
                    shift_p = float(df_model) - a_sh * tr_ug
                    chisq_scaled = max(0.0, chisq * a_sh + shift_p)
                    df_scaled = float(df_model)
                    pvalue_scaled = float(stats.chi2.sf(chisq_scaled, df_scaled))
                    rmsea_scl_x2 = chisq_scaled
                    rmsea_scl_df = df_scaled
                    if tr_ug2_0 > 1e-10 and baseline_df > 0:
                        a0 = math.sqrt(float(baseline_df) / tr_ug2_0)
                        sh0 = float(baseline_df) - a0 * tr_ug_0
                        baseline_chisq_scaled = max(0.0, baseline_chisq * a0 + sh0)
                        baseline_df_scaled = float(baseline_df)
                elif is_mean_var_adj and tr_ug2 > 1e-10:
                    # Satterthwaite mean.var.adjusted: df_s = tr_ug^2 / tr_ug2
                    df_s = (tr_ug * tr_ug) / tr_ug2
                    chisq_scaled = max(0.0, chisq * (df_s / tr_ug))
                    df_scaled = float(df_s)
                    pvalue_scaled = float(stats.chi2.sf(chisq_scaled, df_scaled))
                    rmsea_scl_x2 = chisq
                    rmsea_scl_df = tr_ug
                    if tr_ug2_0 > 1e-10 and tr_ug_0 > 1e-8:
                        df_s0 = (tr_ug_0 * tr_ug_0) / tr_ug2_0
                        baseline_chisq_scaled = max(0.0, baseline_chisq * (df_s0 / tr_ug_0))
                        baseline_df_scaled = float(df_s0)
                else:
                    # Classic Satorra-Bentler scaling
                    c_scale = tr_ug / float(df_model)
                    if c_scale > 1e-8:
                        chisq_scaled = max(0.0, chisq / c_scale)
                        df_scaled = float(df_model)
                        pvalue_scaled = float(stats.chi2.sf(chisq_scaled, df_scaled))
                        rmsea_scl_x2 = chisq
                        rmsea_scl_df = tr_ug
                        if tr_ug_0 > 1e-8 and baseline_df > 0:
                            c0 = tr_ug_0 / float(baseline_df)
                            baseline_chisq_scaled = max(0.0, baseline_chisq / c0)
                            baseline_df_scaled = float(baseline_df)

    # Compute standardized vectors + exact delta-method SEs for std.lv / std.all / std.nox
    std_lv, std_all = _compute_std_vectors(spec, vals_hat, grp_data)
    std_lv_se = np.zeros(len(spec.entries), dtype=np.float64)
    std_all_se = np.zeros(len(spec.entries), dtype=np.float64)
    if spec.n_free > 0:
        eps_s = 1e-6
        J_lv = np.zeros((len(spec.entries), spec.n_free), dtype=np.float64)
        J_all = np.zeros((len(spec.entries), spec.n_free), dtype=np.float64)
        for k in range(spec.n_free):
            tp = theta_hat.copy(); tp[k] += eps_s
            tm = theta_hat.copy(); tm[k] -= eps_s
            vp = _expand_entry_values(spec, tp)
            vm = _expand_entry_values(spec, tm)
            if has_ordinal and spec.scaling_parameter and ord_layout is not None:
                for gg in range(n_groups):
                    _, _, Thp, _, _ = _implied_ord_wls_est(spec, vp, gg, ord_layout)
                    _, _, Thm, _, _ = _implied_ord_wls_est(spec, vm, gg, ord_layout)
                    for idx_e, e in enumerate(spec.entries):
                        if e.group == gg and e.kind == "ov_var" and ord_mask[e.lhs_idx]:
                            vp[idx_e] = float(Thp[e.lhs_idx, e.lhs_idx])
                            vm[idx_e] = float(Thm[e.lhs_idx, e.lhs_idx])
            lv_p, all_p = _compute_std_vectors(spec, vp, grp_data)
            lv_m, all_m = _compute_std_vectors(spec, vm, grp_data)
            J_lv[:, k] = (lv_p - lv_m) / (2.0 * eps_s)
            J_all[:, k] = (all_p - all_m) / (2.0 * eps_s)
        std_lv_se = np.sqrt(np.maximum(np.sum((J_lv @ vcov) * J_lv, axis=1), 0.0))
        std_all_se = np.sqrt(np.maximum(np.sum((J_all @ vcov) * J_all, axis=1), 0.0))

    # Clamp constant/fixed standardized parameters and finite-difference cancellation noise (< 1e-8)
    so_child_set = set(spec.so_indices) if spec.has_so else set()
    for idx, e in enumerate(spec.entries):
        if e.kind == "lv_var" and e.lhs_idx not in so_child_set:
            # Exogenous latent variance is identically 1.0 under std.lv and std.all
            std_lv_se[idx] = 0.0
            std_all_se[idx] = 0.0
        elif e.free_idx < 0 and not e.is_derived_first:
            # Note: second-order child factor disturbance variances (e.kind == "lv_var" with
            # e.lhs_idx in so_child_set) may be fixed to 1.0 under factorVariance scaling while
            # still having free std.all = 1 / (1 + beta^2) that depends on free SO loadings.
            if e.kind in ("lv_cov", "lv_int", "ov_int", "ov_scale"):
                std_lv_se[idx] = 0.0
                std_all_se[idx] = 0.0
            elif e.kind in ("ov_var", "ov_cov"):
                std_lv_se[idx] = 0.0
                if abs(float(vals_hat[idx])) <= 1e-12:
                    std_all_se[idx] = 0.0
    std_lv_se = np.where(std_lv_se < 1e-8, 0.0, std_lv_se)
    std_all_se = np.where(std_all_se < 1e-8, 0.0, std_all_se)

    # Standard unstandardized SEs (bootstrap runs in a separate cached/uncached step)
    entry_se = np.zeros(len(spec.entries), dtype=np.float64)
    for idx, e in enumerate(spec.entries):
        if e.free_idx >= 0:
            v = float(vcov[e.free_idx, e.free_idx])
            entry_se[idx] = math.sqrt(v) if v >= 0.0 else 0.0
    for drv_idx, free_idxs in spec.effects_groups:
        f_indices = [spec.entries[fi].free_idx for fi in free_idxs if spec.entries[fi].free_idx >= 0]
        if f_indices:
            sub_vcov = vcov[np.ix_(f_indices, f_indices)]
            entry_se[drv_idx] = math.sqrt(max(0.0, float(np.sum(sub_vcov))))
    if has_ordinal and spec.scaling_parameter:
        # Delta parameterization ordinal residual variances are derived/fixed (SE = 0 in lavaan)
        for idx, e in enumerate(spec.entries):
            if e.kind == "ov_var" and ord_mask[e.lhs_idx]:
                entry_se[idx] = 0.0
                std_lv_se[idx] = 0.0
                # std_all_se remains non-zero via delta method!

    # Fit measures matching lavaan 0.6
    N_rmsea = float(max(N_total - n_groups, 1)) if package_mimiced == "eqs" else float(N_total)

    def _compute_fit_dict(
        c_val: float,
        d_val: float,
        b_c: float,
        b_d: float,
        *,
        rmsea_x2: float | None = None,
        rmsea_df: float | None = None,
    ) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        if d_val <= 0:
            return {k: None for k in ("cfi", "tli", "nnfi", "nfi", "pnfi", "rfi", "ifi", "rni", "rmsea", "rmsea_lo", "rmsea_hi", "rmsea_p", "cn_05", "cn_01", "mfi")}
        d0 = max(b_c - b_d, 0.0)
        dm = max(c_val - d_val, 0.0)
        denom_cfi = max(d0, dm)
        cfi = 1.0 - dm / denom_cfi if denom_cfi > 0 else 1.0
        rni = 1.0 - (c_val - d_val) / max(b_c - b_d, 1e-12)
        null_r = b_c / max(b_d, 1e-12)
        mod_r = c_val / d_val
        tli = (null_r - mod_r) / (null_r - 1.0) if abs(null_r - 1.0) > 1e-12 else 1.0
        nfi = (b_c - c_val) / max(b_c, 1e-12)
        pnfi = (d_val / max(b_d, 1e-12)) * nfi
        rfi = 1.0 - (mod_r / max(null_r, 1e-12))
        ifi = (b_c - c_val) / max(b_c - d_val, 1e-12)

        rx2 = c_val if rmsea_x2 is None else float(rmsea_x2)
        rdf = d_val if rmsea_df is None else float(rmsea_df)
        if rdf > 0.0:
            rmsea = math.sqrt(max(0.0, (rx2 - rdf) / (N_rmsea * rdf))) * math.sqrt(n_groups)
            if stats.chi2.cdf(rx2, rdf) > 0.95:
                nc_lo = float(optimize.brentq(lambda nc: float(stats.ncx2.cdf(rx2, rdf, nc)) - 0.95, 0.0, max(2000.0, rx2 * 6.0)))
            else:
                nc_lo = 0.0
            if stats.chi2.cdf(rx2, rdf) > 0.05:
                nc_hi = float(optimize.brentq(lambda nc: float(stats.ncx2.cdf(rx2, rdf, nc)) - 0.05, 0.0, max(2000.0, rx2 * 6.0 + 300.0)))
            else:
                nc_hi = 0.0
            rmsea_lo = math.sqrt(max(0.0, nc_lo / (N_rmsea * rdf))) * math.sqrt(n_groups)
            rmsea_hi = math.sqrt(max(0.0, nc_hi / (N_rmsea * rdf))) * math.sqrt(n_groups)
            rmsea_p = float(stats.ncx2.sf(rx2, rdf, (0.05 ** 2) * N_rmsea * rdf / n_groups))
        else:
            rmsea = rmsea_lo = rmsea_hi = 0.0
            rmsea_p = 1.0

        # Hoelter critical N uses N_total (not N_total - 1) in lavaan
        cn_05 = (float(N_total) * float(stats.chi2.ppf(0.95, d_val)) / max(c_val, 1e-12)) + 1.0 if c_val > 0 else None
        cn_01 = (float(N_total) * float(stats.chi2.ppf(0.99, d_val)) / max(c_val, 1e-12)) + 1.0 if c_val > 0 else None
        mfi = math.exp(-0.5 * (c_val - d_val) / float(N_total))

        return {
            "cfi": cfi,
            "tli": tli,
            "nnfi": tli,
            "nfi": nfi,
            "pnfi": pnfi,
            "rfi": rfi,
            "ifi": ifi,
            "rni": rni,
            "rmsea": rmsea,
            "rmsea_lo": rmsea_lo,
            "rmsea_hi": rmsea_hi,
            "rmsea_p": rmsea_p,
            "cn_05": cn_05,
            "cn_01": cn_01,
            "mfi": mfi,
        }

    fm_std = _compute_fit_dict(chisq, float(df_model), baseline_chisq, float(baseline_df))
    fm_scl = (
        _compute_fit_dict(
            chisq_scaled,
            df_scaled,
            baseline_chisq_scaled or baseline_chisq,
            baseline_df_scaled or float(baseline_df),
            rmsea_x2=rmsea_scl_x2,
            rmsea_df=rmsea_scl_df,
        )
        if (chisq_scaled is not None and df_scaled is not None)
        else None
    )

    # SRMR (lavaan vs Mplus) & GFI (exact lavaan::lav_fit_gfi)
    srmr_vals: list[float] = []
    gfi_group_vals: list[float] = []
    for g, gd in enumerate(grp_data):
        Sig = Sigmas[g]
        S_g = gd.S
        sd_s = np.sqrt(np.maximum(np.diag(S_g), 1e-12))
        sd_sig = np.sqrt(np.maximum(np.diag(Sig), 1e-12))
        r_obs = S_g / np.outer(sd_s, sd_s)
        if package_mimiced == "mplus":
            r_imp_m = Sig / np.outer(sd_sig, sd_sig)
            il_s = np.tril_indices(p, k=-1)
            diag_res = (np.diag(S_g) - np.diag(Sig)) / np.maximum(np.diag(S_g), 1e-12)
            ss_cor = float(np.sum((r_obs[il_s] - r_imp_m[il_s]) ** 2)) + float(np.sum(diag_res ** 2))
            if mean_eff_model:
                r_mean = (gd.mean / sd_s) - (mus[g] / sd_sig)
                e_m = p * (p + 1) // 2 + p
                srmr_g = math.sqrt((ss_cor + float(np.sum(r_mean ** 2))) / float(e_m))
            else:
                e_m = p * (p + 1) // 2
                srmr_g = math.sqrt(ss_cor / float(e_m))
        else:
            r_imp = Sig / np.outer(sd_s, sd_s)
            il = np.tril_indices(p, k=0)
            cov_res = r_obs[il] - r_imp[il]
            if mean_eff_model and not has_ordinal:
                mean_res = (gd.mean - mus[g]) / sd_s
                srmr_g = float(np.sqrt(np.mean(np.concatenate((cov_res, mean_res)) ** 2)))
            else:
                srmr_g = float(np.sqrt(np.mean(cov_res ** 2)))
        srmr_vals.append(srmr_g * (gd.n_obs / float(N_total)))

        w_obs_g = wls_obs_list[g]
        w_est_g = wls_est_gfi_list[g]
        w_v_g = w_gfi_mats[g]
        w_diff_g = w_obs_g - w_est_g
        t1_g = float(w_diff_g @ w_v_g @ w_diff_g)
        t2_g = float(w_obs_g @ w_v_g @ w_obs_g)
        gfi_group_vals.append(1.0 - t1_g / t2_g if t2_g > 0 else 1.0)

    srmr = float(sum(srmr_vals))
    gfi = float(sum(gd.n_obs * g_val for gd, g_val in zip(grp_data, gfi_group_vals)) / float(N_total))
    ecvi = None if has_ordinal else ((chisq / float(N_total)) + 2.0 * spec.n_free / float(N_total))

    logl: float | None = None
    aic: float | None = None
    bic: float | None = None
    bic2: float | None = None
    if base_est in ("ml",) and not has_ordinal:
        if use_fiml:
            const_ll = sum(
                sum(0.5 * nm * len(oi) * math.log(2.0 * math.pi) for oi, nm, _, _ in gd.patterns)  # type: ignore[union-attr]
                for gd in grp_data
            )
            logl = -0.5 * sum(
                _fiml_nll_and_grad(Sigmas[g], mus[g], grp_data[g].patterns)[0]  # type: ignore[arg-type]
                for g in range(n_groups)
            ) - const_ll
        else:
            logl_tot = 0.0
            for g, gd in enumerate(grp_data):
                Sig = Sigmas[g]
                _, ld_sig = np.linalg.slogdet(Sig)
                inv_sig = np.linalg.inv(Sig)
                dm = (gd.mean - mus[g]) if mean_eff_model else np.zeros(p)
                Tm = gd.S + np.outer(dm, dm)
                n_ll = float(max(gd.n_obs - 1, 1)) if package_mimiced == "eqs" else float(gd.n_obs)
                logl_tot += -0.5 * n_ll * (p * math.log(2.0 * math.pi) + ld_sig + float(np.sum(Tm * inv_sig)))
            logl = float(logl_tot)
        aic = float(-2.0 * logl + 2.0 * spec.n_free)
        bic = float(-2.0 * logl + math.log(max(N_total, 2)) * spec.n_free)
        bic2 = float(-2.0 * logl + math.log(max((N_total + 2.0) / 24.0, 1.001)) * spec.n_free)

    # R-squared per group (indicators + endogenous first-order factors in second-order models)
    r2_per_group: list[list[float]] = []
    for g in range(n_groups):
        sig_diag = np.maximum(np.diag(Sigmas[g]), 1e-12)
        th_diag = np.diag(Thetas[g])
        if has_ordinal and spec.scaling_parameter:
            _, scales_g = _assemble_group_ord(spec, vals_hat, g)
            r2_g = []
            for i in range(p):
                if ord_mask[i]:
                    tot_var = 1.0 / max(scales_g[i] ** 2, 1e-12)
                    r2_g.append(max(0.0, min(1.0, 1.0 - float(th_diag[i] / tot_var))))
                else:
                    r2_g.append(max(0.0, min(1.0, 1.0 - float(th_diag[i] / sig_diag[i]))))
        else:
            r2_g = [max(0.0, min(1.0, 1.0 - float(th_diag[i] / sig_diag[i]))) for i in range(p)]
        if spec.has_so:
            for f_so in so_indices:
                tot_f = max(float(Psi_tots[g][f_so, f_so]), 1e-12)
                dist_f = float(Psi_ds[g][f_so, f_so])
                r2_g.append(max(0.0, min(1.0, 1.0 - dist_f / tot_f)))
        r2_per_group.append(r2_g)

    implied_covs = [Sigmas[g] for g in range(n_groups)]
    resid_covs = [grp_data[g].S - Sigmas[g] for g in range(n_groups)]
    resid_cors = [cov_to_cor(grp_data[g].S) - cov_to_cor(Sigmas[g]) for g in range(n_groups)]

    # Modification indices
    mi_rows_by_group: list[dict[str, list[dict[str, Any]]]] = []
    assigned_pairs = set(spec.loading_slots)
    assigned_rc = set(spec.rescov_slots)
    for g, gd in enumerate(grp_data):
        inv_Sig = np.linalg.inv(Sigmas[g])
        diff_m = (gd.mean - mus[g]) if mean_eff_model else np.zeros(p)
        T_m = gd.S + np.outer(diff_m, diff_m)
        G_Sig = inv_Sig - inv_Sig @ T_m @ inv_Sig
        L1 = L1s[g]
        B = Bs[g]
        Psi_d = Psi_ds[g]
        IB_inv = np.eye(spec.M) + B if spec.has_so else np.eye(spec.M)
        L_full = np.hstack((L1, np.zeros((p, spec.M - spec.m1)))) if spec.M > spec.m1 else L1
        A = L_full @ IB_inv
        As_theta = [inv_Sig @ dSig for dSig, _ in d_mats[g]]
        cross_list: list[dict[str, Any]] = []
        rc_list: list[dict[str, Any]] = []

        def _mi_epc(dSig_cand: np.ndarray) -> tuple[float, float] | None:
            score = -0.5 * gd.n_obs * float(np.sum(G_Sig * dSig_cand))
            A_c = inv_Sig @ dSig_cand
            I_cc = 0.5 * gd.n_obs * float(np.sum(A_c * A_c.T))
            I_ct = np.array(
                [0.5 * gd.n_obs * float(np.sum(A_c * As_theta[k].T)) for k in range(spec.n_free)],
                dtype=np.float64,
            )
            eff_info = I_cc - float(I_ct @ vcov_exp @ I_ct)
            if eff_info <= 1e-8:
                return None
            return float((score * score) / eff_info), float(score / eff_info)

        for f in range(spec.m1):
            for i in range(p):
                if (i, f) in assigned_pairs:
                    continue
                dL = np.zeros((p, spec.M), dtype=np.float64)
                dL[i, f] = 1.0
                dA = dL @ IB_inv
                dSig_c = dA @ Psi_d @ A.T + A @ Psi_d @ dA.T
                dSig_c = 0.5 * (dSig_c + dSig_c.T)
                res_mi = _mi_epc(dSig_c)
                if res_mi is not None:
                    cross_list.append({"lhs_idx": f, "rhs_idx": i, "mi": res_mi[0], "epc": res_mi[1]})

        for i in range(p):
            for j in range(i):
                if (i, j) in assigned_rc:
                    continue
                dSig_c = np.zeros((p, p), dtype=np.float64)
                dSig_c[i, j] = dSig_c[j, i] = 1.0
                res_mi = _mi_epc(dSig_c)
                if res_mi is not None:
                    rc_list.append({"lhs_idx": i, "rhs_idx": j, "mi": res_mi[0], "epc": res_mi[1]})

        mi_rows_by_group.append({"cross": cross_list, "rescov": rc_list})

    # Regression factor scores (always center observed predictors by mus[g] if mean_eff_model else gd.mean!)
    scores_by_group: list[np.ndarray | None] = []
    for g, gd in enumerate(grp_data):
        X_fs_src = (
            gd.X_raw
            if (eff_na != "listwise" and gd.X_raw is not None)
            else gd.X_complete
        )
        if X_fs_src is None or len(X_fs_src) == 0:
            scores_by_group.append(None)
            continue
        inv_Sig = np.linalg.inv(Sigmas[g])
        IB_inv = np.eye(spec.M) + Bs[g] if spec.has_so else np.eye(spec.M)
        L_full = np.hstack((L1s[g], np.zeros((p, spec.M - spec.m1)))) if spec.M > spec.m1 else L1s[g]
        A = L_full @ IB_inv
        mu_ref = mus[g] if spec.mean_eff_model else gd.mean
        if np.all(np.isfinite(X_fs_src)):
            W = Psi_tots[g] @ A.T @ inv_Sig
            Xc = X_fs_src - mu_ref[None, :]
            sc = (Xc @ W.T) + alphas[g][None, :]
        else:
            sc = np.full((len(X_fs_src), spec.M), math.nan, dtype=np.float64)
            fin_fs = np.isfinite(X_fs_src)
            for row_i in range(len(X_fs_src)):
                obs_r = np.flatnonzero(fin_fs[row_i])
                if len(obs_r) == 0:
                    continue
                Sig_oo = Sigmas[g][np.ix_(obs_r, obs_r)]
                W_o = Psi_tots[g] @ A[obs_r, :].T @ np.linalg.inv(Sig_oo)
                sc[row_i] = W_o @ (X_fs_src[row_i, obs_r] - mu_ref[obs_r]) + alphas[g]
        scores_by_group.append(sc)

    obs_cors_out = [cov_to_cor(gd.S) for gd in grp_data]
    with np.errstate(divide="ignore", invalid="ignore"):
        z_vals_raw = np.where(entry_se > 1e-8, vals_hat / entry_se, np.nan)
    se_pos_mask = entry_se > 1e-8

    if did_rescale:
        # Unscale manifest-space & latent-space quantities back to original data units.
        f_scale = np.ones(spec.M, dtype=np.float64)
        if model_id == "markerVariable":
            for f_i, inds in enumerate(factor_ind_idx):
                if inds:
                    f_scale[f_i] = d_scale[inds[0]]
            if spec.has_so and so_indices:
                f_scale[spec.m1] = f_scale[so_indices[0]]
        elif model_id == "effectsCoding":
            f_scale[:] = float(d_scale[0])

        entry_mult = np.ones(len(spec.entries), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            for e_i, ent in enumerate(spec.entries):
                if ent.kind == "loading":
                    entry_mult[e_i] = d_scale[ent.rhs_idx] / f_scale[ent.lhs_idx]
                elif ent.kind == "so_loading":
                    entry_mult[e_i] = f_scale[ent.rhs_idx] / f_scale[ent.lhs_idx]
                elif ent.kind in ("lv_var", "lv_cov"):
                    entry_mult[e_i] = float(np.float64(f_scale[ent.lhs_idx]) * np.float64(f_scale[ent.rhs_idx]))
                elif ent.kind in ("ov_var", "ov_cov"):
                    entry_mult[e_i] = float(np.float64(d_scale[ent.lhs_idx]) * np.float64(d_scale[ent.rhs_idx]))
                elif ent.kind == "ov_int":
                    entry_mult[e_i] = d_scale[ent.lhs_idx]
                elif ent.kind == "lv_int":
                    entry_mult[e_i] = f_scale[ent.lhs_idx]
            vals_hat = np.where(vals_hat == 0.0, 0.0, vals_hat * entry_mult)
            entry_se = np.where(entry_se == 0.0, 0.0, entry_se * np.abs(entry_mult))

            D_outer = np.outer(d_scale, d_scale)
            F_outer = np.outer(f_scale, f_scale)
            Sigmas = [np.where(S_m == 0.0, 0.0, S_m * D_outer) for S_m in Sigmas]
            implied_covs = [np.where(C_m == 0.0, 0.0, C_m * D_outer) for C_m in implied_covs]
            resid_covs = [np.where(R_m == 0.0, 0.0, R_m * D_outer) for R_m in resid_covs]
            Thetas = [np.where(T_m == 0.0, 0.0, T_m * D_outer) for T_m in Thetas]
            Psi_tots = [np.where(P_m == 0.0, 0.0, P_m * F_outer) for P_m in Psi_tots]
            L1s = [(L_m * d_scale[:, None]) / f_scale[: spec.m1][None, :] for L_m in L1s]
            mus = [m_v * d_scale for m_v in mus]
            alphas = [a_v * f_scale for a_v in alphas]
            scores_by_group = [sc_g * f_scale[None, :] for sc_g in scores_by_group]
            obs_covs_out = [np.where(gd.S == 0.0, 0.0, gd.S * D_outer) for gd in grp_data]
        log_det_d = float(np.sum(np.log(d_scale)))
        if logl is not None and math.isfinite(logl):
            logl = float(logl - float(N_total) * log_det_d)
        if aic is not None and math.isfinite(aic):
            aic = float(aic + 2.0 * float(N_total) * log_det_d)
        if bic is not None and math.isfinite(bic):
            bic = float(bic + 2.0 * float(N_total) * log_det_d)
        if bic2 is not None and math.isfinite(bic2):
            bic2 = float(bic2 + 2.0 * float(N_total) * log_det_d)
    else:
        obs_covs_out = [gd.S for gd in grp_data]

    return {
        "spec": spec,
        "eff_na": eff_na,
        "theta_hat": theta_hat,
        "bounds": bounds,
        "w_mats_fit": w_mats_fit,
        "opt_est": opt_est,
        "mean_eff_model": mean_eff_model,
        "n_obs_list": [gd.n_obs for gd in grp_data],
        "n_total": N_total,
        "vals": vals_hat,
        "se": entry_se,
        "z_vals_raw": z_vals_raw,
        "se_pos_mask": se_pos_mask,
        "obs_cors": obs_cors_out,
        "std_lv": std_lv,
        "std_lv_se": std_lv_se,
        "std_all": std_all,
        "std_all_se": std_all_se,
        "eff_est": eff_est_disp,
        "test_type": (
            "satorra.bentler"
            if is_satorra
            else "yuan.bentler.mplus"
            if is_yuan_bentler
            else "scaled.shifted"
            if is_scaled_shifted
            else "mean.var.adjusted"
            if is_mean_var_adj
            else "standard"
        ),
        "se_type_used": "robust.sem" if want_robust_se else "standard",
        "ordered": has_ordinal,
        "ord_mask": ord_mask,
        "ord_thresholds": [gd.thresholds for gd in grp_data],
        "ord_scales": [
            _assemble_group_ord(spec, vals_hat, g)[1] if has_ordinal else np.ones(p)
            for g in range(n_groups)
        ],
        "X_raws": [gd.X_raw for gd in grp_data],
        "use_scaled": want_scaled_test and chisq_scaled is not None,
        "chisq": chisq,
        "df": df_model,
        "pvalue": pvalue,
        "baseline_chisq": baseline_chisq,
        "baseline_df": baseline_df,
        "chisq_scaled": chisq_scaled,
        "df_scaled": df_scaled,
        "pvalue_scaled": pvalue_scaled,
        "baseline_chisq_scaled": baseline_chisq_scaled,
        "baseline_df_scaled": baseline_df_scaled,
        "fm_std": fm_std,
        "fm_scl": fm_scl,
        "srmr": srmr,
        "gfi": gfi,
        "ecvi": ecvi,
        "logl": logl,
        "aic": aic,
        "bic": bic,
        "bic2": bic2,
        "r2": r2_per_group,
        "Sigmas": Sigmas,
        "obs_covs": obs_covs_out,
        "implied_covs": implied_covs,
        "resid_covs": resid_covs,
        "resid_cors": resid_cors,
        "L1s": L1s,
        "Bs": Bs,
        "Psi_tots": Psi_tots,
        "Thetas": Thetas,
        "mus": mus,
        "alphas": alphas,
        "mi_by_group": mi_rows_by_group,
        "scores_by_group": scores_by_group,
    }


def _cfa_bootstrap_impl(
    fit: dict[str, Any],
    boot_group_Xs: tuple[np.ndarray | None, ...],
    bootstrap_samples: int,
    seed: int | None,
) -> dict[str, Any]:
    """Raw CFA bootstrap parameter replicates (unstandardized, std.lv, std.all), decoupled from ci_level/standardized."""
    spec: _ModelSpec = fit["spec"]
    theta_hat: np.ndarray = fit["theta_hat"]
    bounds = fit["bounds"]
    w_mats_fit: list[np.ndarray] = fit["w_mats_fit"]
    opt_est: str = fit["opt_est"]
    mean_eff_model: bool = bool(fit["mean_eff_model"])
    n_obs_list: list[int] = fit["n_obs_list"]
    N_total: int = int(fit["n_total"])
    n_groups = len(n_obs_list)
    p = spec.p
    vech_r, vech_c = np.tril_indices(p)

    rng = np.random.default_rng(None if seed is None else int(seed))
    bt_vals_list: list[np.ndarray] = []
    bt_lv_list: list[np.ndarray] = []
    bt_all_list: list[np.ndarray] = []
    for _b in range(int(bootstrap_samples)):
        jasp.check_cancelled()
        b_Ss: list[np.ndarray] = []
        b_mus: list[np.ndarray] = []
        for g in range(n_groups):
            Xb = boot_group_Xs[g]
            if Xb is None or len(Xb) < p + 2:
                continue
            idx_b = rng.integers(0, len(Xb), size=len(Xb))
            X_sam = Xb[idx_b]
            if not np.all(np.isfinite(X_sam)):
                S_b, _ = pairwise_cov_cor(X_sam, corr=False)
                S_b = nearest_pd(S_b * (len(Xb) - 1) / float(len(Xb)), corr=False, eps=1e-7)
                mu_b = np.nanmean(X_sam, axis=0)
            else:
                mu_b = np.mean(X_sam, axis=0)
                Xc_b = X_sam - mu_b[None, :]
                S_b = (Xc_b.T @ Xc_b) / float(len(Xb))
                S_b = 0.5 * (S_b + S_b.T)
            b_Ss.append(S_b)
            b_mus.append(mu_b)
        if len(b_Ss) != n_groups:
            break

        def _b_obj(th: np.ndarray) -> tuple[float, np.ndarray]:
            vs = _expand_entry_values(spec, th)
            ge = np.zeros(len(spec.entries), dtype=np.float64)
            tf = 0.0
            for gg in range(n_groups):
                L1b, Bb, Pdb, Thb, nub, alpb = _assemble_group_mats(spec, vs, gg)
                Sigb, mub, _, _, _ = _implied_moments(spec, L1b, Bb, Pdb, Thb, nub, alpb)
                wt_g = float(n_obs_list[gg]) / float(N_total)
                if opt_est == "gls":
                    try:
                        S_inv_b = np.linalg.inv(nearest_pd(b_Ss[gg], corr=False, eps=1e-7))
                    except np.linalg.LinAlgError:
                        return 1e12, np.zeros_like(th)
                    D_b = Sigb - b_Ss[gg]
                    DS_b = D_b @ S_inv_b
                    fg_b = 0.5 * float(np.sum(DS_b * DS_b.T))
                    gs_b = S_inv_b @ DS_b
                    gm_b = (-2.0 * S_inv_b @ (b_mus[gg] - mub)) if mean_eff_model else None
                elif opt_est in ("dwls", "uls", "wls"):
                    Wg_b = w_mats_fit[gg]
                    if mean_eff_model:
                        dv = np.concatenate((mub - b_mus[gg], Sigb[vech_r, vech_c] - b_Ss[gg][vech_r, vech_c]))
                        wd = Wg_b @ dv
                        fg_b = float(np.dot(dv, wd))
                        gm_b = 2.0 * wd[:p]
                        gs_b = _unvech_sym_grad(2.0 * wd[p:], p)
                    else:
                        dv = Sigb[vech_r, vech_c] - b_Ss[gg][vech_r, vech_c]
                        wd = Wg_b @ dv
                        fg_b = float(np.dot(dv, wd))
                        gs_b = _unvech_sym_grad(2.0 * wd, p)
                        gm_b = None
                else:
                    try:
                        ch = np.linalg.cholesky(Sigb)
                    except np.linalg.LinAlgError:
                        return 1e12, np.zeros_like(th)
                    inv_Sb = np.linalg.inv(Sigb)
                    ld_b = 2.0 * float(np.sum(np.log(np.diag(ch))))
                    dm = (b_mus[gg] - mub) if mean_eff_model else np.zeros(p)
                    Tm = b_Ss[gg] + np.outer(dm, dm)
                    fg_b = ld_b + float(np.sum(Tm * inv_Sb)) - p
                    gs_b = inv_Sb - inv_Sb @ Tm @ inv_Sb
                    gm_b = (-2.0 * (inv_Sb @ dm)) if mean_eff_model else None
                tf += wt_g * fg_b
                _accumulate_group_grad(spec, gg, wt_g * gs_b, (wt_g * gm_b) if gm_b is not None else None, L1b, Bb, Pdb, nub, alpb, ge)
            return float(tf), _entries_to_theta_grad(spec, ge)

        bres = optimize.minimize(_b_obj, theta_hat, jac=True, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 400})
        if bres.success and float(bres.fun) < 1e10:
            vb = _expand_entry_values(spec, bres.x)
            slv_b, sall_b = _compute_std_vectors(spec, vb)
            bt_vals_list.append(vb)
            bt_lv_list.append(slv_b)
            bt_all_list.append(sall_b)

    n_ok = len(bt_vals_list)
    if n_ok == 0:
        n_ent = len(spec.entries)
        empty = np.empty((0, n_ent), dtype=np.float64)
        return {"bt_vals": empty, "bt_lv": empty, "bt_all": empty, "n_boot_ok": 0}
    return {
        "bt_vals": np.vstack(bt_vals_list),
        "bt_lv": np.vstack(bt_lv_list),
        "bt_all": np.vstack(bt_all_list),
        "n_boot_ok": n_ok,
    }


@jasp.step(cache="always")
def _step_cfa_bootstrap_cached(
    fit: dict[str, Any],
    boot_group_Xs: tuple[np.ndarray | None, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    return _cfa_bootstrap_impl(fit, boot_group_Xs, bootstrap_samples, seed=int(seed))


@jasp.analysis(
    "confirmatoryFactorAnalysis",
    options_model=ConfirmatoryFactorAnalysisOptions,
)
def confirmatoryFactorAnalysis(
    data: jasp.Dataset, opts: ConfirmatoryFactorAnalysisOptions
) -> jasp.Report:
    report = jasp.Report()

    factors = [f for f in opts.factors if f.indicators]
    if not factors:
        report.callout(
            id="hint",
            content="Define at least one factor with two or more indicators to run Confirmatory Factor Analysis.",
            level="info",
            title="Confirmatory Factor Analysis",
        )
        return report

    for f in factors:
        if len(f.indicators) < 2:
            raise ValueError(
                "The model could not be estimated. Ensure that factors have at least 2 observed variables."
            )

    all_indics = list(dict.fromkeys(ind for f in factors for ind in f.indicators))
    ind_to_idx = {ind: i for i, ind in enumerate(all_indics)}
    grp_tok = opts.group.strip()
    has_grp = bool(grp_tok)

    ready_rc, rescov_pairs = _parse_rescov(opts.residuals_covarying, all_indics, data)
    if not ready_rc:
        report.callout(
            id="hint",
            content="Complete every residual covariance pair to estimate the CFA model.",
            level="info",
            title="Confirmatory Factor Analysis",
        )
        return report

    cols_needed = list(dict.fromkeys([*all_indics, *([grp_tok] if has_grp else [])]))
    sub = data.select(cols_needed)
    df = sub.to_polars()
    rids = sub.base_row_ids()
    amap = make_alias_map(all_indics, data, prefix="v")

    fac_names = [f.name or f"Factor{i + 1}" for i, f in enumerate(factors)]
    fac_titles = [f.title or fac_names[i] for i, f in enumerate(factors)]
    fac_safe = [f"F{i + 1}" for i in range(len(factors))]

    # Map second-order selections (by title or name)
    so_indices: list[int] = []
    for sr in opts.second_order:
        if sr in fac_titles:
            idx = fac_titles.index(sr)
        elif sr in fac_names:
            idx = fac_names.index(sr)
        else:
            raise ValueError(
                f"Second-order factor indicator '{sr}' must correspond to a defined factor with at least 2 indicators."
            )
        if idx not in so_indices:
            so_indices.append(idx)

    # Resolve variable types across factors
    decl_type_map: dict[str, str] = {}
    for f in factors:
        for ind, t in zip(f.indicators, f.indicator_types):
            if t:
                decl_type_map[ind] = t
    decl_types = [decl_type_map.get(ind, "") for ind in all_indics]
    var_types = tuple(resolve_var_types(all_indics, decl_types, df))

    # Build per-group datasets
    group_Xs: list[np.ndarray | None] = []
    group_covs: list[np.ndarray | None] = []
    group_ns: list[int] = []
    group_labels: list[str] = []
    group_masks: list[np.ndarray] = []
    nrow_all = df.height

    if opts.data_type == "raw":
        if nrow_all <= len(all_indics):
            raise ValueError(
                "Not more cases than number of variables. Is your data a variance-covariance matrix?"
            )
        X_all = np.column_stack(
            [series_to_numeric_array(df.get_column(c)) for c in all_indics]
        )
        row_mask_base = (
            np.all(np.isfinite(X_all), axis=1)
            if opts.na_action == "listwise"
            else np.any(np.isfinite(X_all), axis=1)
        )
        if has_grp:
            g_col = df.get_column(grp_tok).cast(pl.String, strict=False).to_list()
            g_lvls = list(dict.fromkeys(str(v) for v in g_col if v is not None and str(v) != ""))
            if len(g_lvls) < 2:
                raise ValueError(
                    f"Grouping variable '{disp_name(data, grp_tok)}' must have at least 2 levels."
                )
            for gl in g_lvls:
                g_mask = np.array([v is not None and str(v) == gl for v in g_col], dtype=bool)
                group_Xs.append(X_all[g_mask])
                group_covs.append(None)
                group_ns.append(int(np.sum(g_mask)))
                group_labels.append(gl)
                group_masks.append(g_mask & row_mask_base)
        else:
            group_Xs.append(X_all)
            group_covs.append(None)
            group_ns.append(nrow_all)
            group_labels.append("")
            group_masks.append(row_mask_base)
    else:
        if has_grp:
            raise ValueError(
                "Multigroup CFA is not supported with variance-covariance matrix input."
            )
        prep_cov = prepare_pca_efa_data(
            data,
            all_indics,
            data_type="varianceCovariance",
            sample_size=opts.sample_size,
        )
        group_Xs.append(None)
        group_covs.append(prep_cov.cov_mat)
        group_ns.append(opts.sample_size)
        group_labels.append("")
        group_masks.append(np.ones(len(all_indics), dtype=bool))

    factor_ind_idx = tuple(
        tuple(ind_to_idx[ind] for ind in f.indicators) for f in factors
    )
    rescov_idx = tuple((ind_to_idx[a], ind_to_idx[b]) for a, b in rescov_pairs)

    if opts.data_type == "varianceCovariance" and opts.se_type in ("robust", "bootstrap"):
        raise ValueError(
            "Robust and bootstrap standard errors are not available for variance-covariance matrix input."
        )

    se_type_fit = "standard" if opts.se_type == "bootstrap" else opts.se_type
    fit = _step_cfa_fit(
        tuple(group_Xs),
        tuple(group_covs),
        tuple(group_ns),
        var_types,
        factor_ind_idx,
        tuple(so_indices),
        rescov_idx,
        opts.data_type,
        opts.invariance_testing,
        opts.mean_structure,
        opts.mean_structure_intercept_fixed_to_zero,
        opts.model_identification,
        opts.factors_uncorrelated,
        opts.estimator,
        se_type_fit,
        opts.na_action,
        opts.package_mimiced,
        opts.residual_variances,
        opts.manifest_intercepts_fixed_to_zero,
        opts.latent_intercepts_fixed_to_zero,
        opts.residual_single_indicator_omitted,
        opts.exogenous_latents_correlated,
        opts.thresholds,
        opts.scaling_parameter,
        opts.dependent_variables_correlated,
    )

    spec: _ModelSpec = fit["spec"]
    use_scaled = bool(fit["use_scaled"])
    ordered_vars = bool(fit["ordered"])
    p = len(all_indics)

    # Separate bootstrap step: cached with cache="always" when set_seed=True, uncached when set_seed=False
    n_boot_ok = 0
    bt_raw: dict[str, Any] | None = None
    if opts.se_type == "bootstrap" and opts.data_type == "raw" and not ordered_vars:
        boot_group_Xs_list: list[np.ndarray | None] = []
        eff_na_fit = str(fit["eff_na"])
        for X_g in group_Xs:
            if X_g is None:
                boot_group_Xs_list.append(None)
            elif eff_na_fit == "listwise":
                boot_group_Xs_list.append(X_g[np.all(np.isfinite(X_g), axis=1)])
            else:
                Xv = X_g[np.any(np.isfinite(X_g), axis=1)]
                Xc = Xv[np.all(np.isfinite(Xv), axis=1)]
                boot_group_Xs_list.append(Xc if len(Xc) > 0 else Xv)
        boot_group_Xs = tuple(boot_group_Xs_list)
        if opts.set_seed:
            bt_raw = _step_cfa_bootstrap_cached(fit, boot_group_Xs, opts.bootstrap_samples, int(opts.seed))
        else:
            bt_raw = _cfa_bootstrap_impl(fit, boot_group_Xs, opts.bootstrap_samples, seed=None)
        n_boot_ok = int(bt_raw["n_boot_ok"])

    se_type_disp = "bootstrap" if opts.se_type == "bootstrap" else fit["se_type_used"]

    # 1. Chi-square test table
    fn_main = (
        f"The estimator is {fit['eff_est']}. The test statistic is {fit['test_type']}. "
        f"The standard error method is {se_type_disp}."
    )
    if use_scaled and opts.se_type == "standard" and ordered_vars:
        fn_main = "You may consider changing the standard error method to 'robust'. " + fn_main

    if use_scaled:
        chi_rows = [
            {
                "model": "Baseline model",
                "chisq": float(fit["baseline_chisq_scaled"] or fit["baseline_chisq"]),
                "df": int(round(float(fit["baseline_df_scaled"] or fit["baseline_df"]))),
                "pvalue": None,
            },
            {
                "model": "Factor model",
                "chisq": float(fit["chisq_scaled"]),
                "df": int(round(float(fit["df_scaled"]))),
                "pvalue": float(fit["pvalue_scaled"]),
            },
        ]
    else:
        chi_rows = [
            {
                "model": "Baseline model",
                "chisq": float(fit["baseline_chisq"]),
                "df": int(fit["baseline_df"]),
                "pvalue": None,
            },
            {
                "model": "Factor model",
                "chisq": float(fit["chisq"]),
                "df": int(fit["df"]),
                "pvalue": float(fit["pvalue"]),
            },
        ]

    report.table(
        id="fit/chisq",
        title="Chi-square test",
        columns=[
            jasp.TableColumn(key="model", label="Model", type="string"),
            jasp.TableColumn(key="chisq", label="\u03a7\u00b2", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
        ],
        rows=chi_rows,
        footnotes=[jasp.Footnote(id="fn1", text=fn_main)],
    )

    # 2. Additional Fit Measures
    if opts.fit_measures:
        fm_use = fit["fm_scl"] if (use_scaled and fit["fm_scl"] is not None) else fit["fm_std"]
        fm_std = fit["fm_std"]
        idx_rows = [
            {"index": "Comparative Fit Index (CFI)", "value": fm_use["cfi"]},
            {"index": "Tucker-Lewis Index (TLI)", "value": fm_use["tli"]},
            {"index": "Bentler-Bonett Non-normed Fit Index (NNFI)", "value": fm_use["nnfi"]},
            {"index": "Bentler-Bonett Normed Fit Index (NFI)", "value": fm_use["nfi"]},
            {"index": "Parsimony Normed Fit Index (PNFI)", "value": fm_std["pnfi"]},
            {"index": "Bollen's Relative Fit Index (RFI)", "value": fm_use["rfi"]},
            {"index": "Bollen's Incremental Fit Index (IFI)", "value": fm_use["ifi"]},
            {"index": "Relative Noncentrality Index (RNI)", "value": fm_use["rni"]},
        ]
        idx_fns = (
            [
                jasp.Footnote(
                    id="fn1",
                    text=(
                        "Except for the PNFI, the fit indices are scaled because of categorical variables in the data."
                        if ordered_vars
                        else "Except for the PNFI, the fit indices are scaled because a robust estimator was used."
                    ),
                )
            ]
            if use_scaled
            else []
        )
        report.table(
            id="fit/indices",
            title="Fit indices",
            columns=[
                jasp.TableColumn(key="index", label="Index", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=idx_rows,
            footnotes=idx_fns,
        )

        ic_rows = [
            {"index": "Log-likelihood", "value": fit["logl"]},
            {"index": "Number of free parameters", "value": float(spec.n_free)},
            {"index": "Akaike (AIC)", "value": fit["aic"]},
            {"index": "Bayesian (BIC)", "value": fit["bic"]},
            {"index": "Sample-size adjusted Bayesian (SSABIC)", "value": fit["bic2"]},
        ]
        ic_fns = (
            [
                jasp.Footnote(
                    id="fn1",
                    text="Information criteria are only available with ML-type estimators.",
                )
            ]
            if fit["logl"] is None
            else []
        )
        report.table(
            id="fit/ic",
            title="Information criteria",
            columns=[
                jasp.TableColumn(key="index", label="", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=ic_rows,
            footnotes=ic_fns,
        )

        oth_rows = [
            {"index": "Root mean square error of approximation (RMSEA)", "value": fm_use["rmsea"]},
            {"index": "RMSEA 90% CI lower bound", "value": fm_use["rmsea_lo"]},
            {"index": "RMSEA 90% CI upper bound", "value": fm_use["rmsea_hi"]},
            {"index": "RMSEA p-value", "value": fm_use["rmsea_p"]},
            {"index": "Standardized root mean square residual (SRMR)", "value": fit["srmr"]},
            {"index": "Hoelter's critical N (\u03b1 = .05)", "value": fm_std["cn_05"]},
            {"index": "Hoelter's critical N (\u03b1 = .01)", "value": fm_std["cn_01"]},
            {"index": "Goodness of fit index (GFI)", "value": fit["gfi"]},
            {"index": "McDonald fit index (MFI)", "value": fm_std["mfi"]},
            {"index": "Expected cross validation index (ECVI)", "value": fit["ecvi"]},
        ]
        oth_fns = (
            [
                jasp.Footnote(
                    id="fn1",
                    text=(
                        "The RMSEA results are scaled because of categorical variables in the data."
                        if ordered_vars
                        else "The RMSEA results are scaled because a robust estimator was used."
                    ),
                )
            ]
            if use_scaled
            else []
        )
        report.table(
            id="fit/others",
            title="Other fit measures",
            columns=[
                jasp.TableColumn(key="index", label="Metric", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
            ],
            rows=oth_rows,
            footnotes=oth_fns,
        )

    # 3. KMO & Bartlett's Tests
    if opts.kaiser_meyer_olkin_test or opts.bartlett_test:
        if has_grp:
            if opts.kaiser_meyer_olkin_test:
                kmo_cols = [jasp.TableColumn(key="indicator", label="Indicator", type="string")]
                for gi, gl in enumerate(group_labels):
                    kmo_cols.append(
                        jasp.TableColumn(
                            key=f"g{gi + 1}", label=gl, type="number", overtitle="MSA"
                        )
                    )
                kmo_vecs = [
                    step_kmo(fit["obs_cors"][gi])
                    for gi in range(len(group_labels))
                ]
                kmo_rows = []
                for ii, lbl in enumerate(amap.display):
                    row = {"indicator": lbl}
                    for gi in range(len(group_labels)):
                        row[f"g{gi + 1}"] = float(kmo_vecs[gi]["msai"][ii])
                    kmo_rows.append(row)
                overall_row = {"indicator": "Overall"}
                for gi in range(len(group_labels)):
                    overall_row[f"g{gi + 1}"] = float(kmo_vecs[gi]["overall"])
                kmo_rows.append(overall_row)
                report.table(
                    id="assumptions/kmo",
                    title="Kaiser-Meyer-Olkin (KMO) test",
                    columns=kmo_cols,
                    rows=kmo_rows,
                )
            if opts.bartlett_test:
                b_cols = []
                b_row = {}
                for gi, gl in enumerate(group_labels):
                    br = step_bartlett(
                        fit["obs_cors"][gi], fit["n_obs_list"][gi]
                    )
                    b_cols.extend(
                        [
                            jasp.TableColumn(
                                key=f"chisq_{gi + 1}",
                                label="\u03a7\u00b2",
                                type="number",
                                overtitle=gl,
                            ),
                            jasp.TableColumn(
                                key=f"df_{gi + 1}", label="df", type="int", overtitle=gl
                            ),
                            jasp.TableColumn(
                                key=f"p_{gi + 1}", label="p", type="pvalue", overtitle=gl
                            ),
                        ]
                    )
                    b_row[f"chisq_{gi + 1}"] = float(br["chisq"])
                    b_row[f"df_{gi + 1}"] = int(br["df"])
                    b_row[f"p_{gi + 1}"] = float(br["p"])
                report.table(
                    id="assumptions/bartlett",
                    title="Bartlett's test of sphericity",
                    columns=b_cols,
                    rows=[b_row],
                )
        else:
            obs_cor = fit["obs_cors"][0]
            if opts.kaiser_meyer_olkin_test:
                kr = step_kmo(obs_cor)
                emit_kmo_table(report, kr, amap.display, overall_label="Overall", overall_last=True)
            if opts.bartlett_test:
                br = step_bartlett(obs_cor, fit["n_obs_list"][0])
                emit_bartlett_table(report, br)

    # 4. R-Squared table
    if opts.r_squared:
        r2_labels = list(amap.display) + ([fac_titles[fi] for fi in so_indices] if spec.has_so else [])
        if has_grp:
            r2_cols = [jasp.TableColumn(key="variable", label="Variable", type="string")]
            for gi, gl in enumerate(group_labels):
                r2_cols.append(
                    jasp.TableColumn(
                        key=f"g{gi + 1}", label=gl, type="number", overtitle="R\u00b2"
                    )
                )
            r2_rows = []
            for ri, lbl in enumerate(r2_labels):
                row = {"variable": lbl}
                for gi in range(len(group_labels)):
                    row[f"g{gi + 1}"] = float(fit["r2"][gi][ri])
                r2_rows.append(row)
        else:
            r2_cols = [
                jasp.TableColumn(key="variable", label="Variable", type="string"),
                jasp.TableColumn(key="r2", label="R\u00b2", type="number"),
            ]
            r2_rows = [
                {"variable": lbl, "r2": float(fit["r2"][0][ri])}
                for ri, lbl in enumerate(r2_labels)
            ]
        report.table(id="r_squared", title="R-Squared", columns=r2_cols, rows=r2_rows)

    # 5. Parameter Estimates Tables (compute CIs & bootstrap summaries outside resampling step)
    ci_lvl = opts.ci_level
    ci_ot = f"{round(ci_lvl * 100.0, 2):g}% Confidence Interval"
    want_std = opts.standardized != "none"
    z_crit = float(stats.norm.ppf(0.5 + 0.5 * ci_lvl))
    vals_arr = fit["vals"]

    if bt_raw is not None and n_boot_ok >= 3:
        lo_q = 100.0 * 0.5 * (1.0 - ci_lvl)
        hi_q = 100.0 * (1.0 - 0.5 * (1.0 - ci_lvl))
        bt_v = bt_raw["bt_vals"]
        bt_l = bt_raw["bt_lv"]
        bt_a = bt_raw["bt_all"]

        if want_std and opts.standardized == "latentVariables":
            vals_use = fit["std_lv"]
            se_use = np.std(bt_l, axis=0, ddof=1)
            ci_lo_use = np.percentile(bt_l, lo_q, axis=0)
            ci_hi_use = np.percentile(bt_l, hi_q, axis=0)
        elif want_std:
            vals_use = fit["std_all"]
            se_use = np.std(bt_a, axis=0, ddof=1)
            ci_lo_use = np.percentile(bt_a, lo_q, axis=0)
            ci_hi_use = np.percentile(bt_a, hi_q, axis=0)
        else:
            vals_use = vals_arr
            se_use = np.std(bt_v, axis=0, ddof=1).copy()
            ci_lo_use = np.percentile(bt_v, lo_q, axis=0).copy()
            ci_hi_use = np.percentile(bt_v, hi_q, axis=0).copy()
            for idx_e, e in enumerate(spec.entries):
                if e.free_idx < 0 and not e.is_derived_first:
                    se_use[idx_e] = 0.0
                    ci_lo_use[idx_e] = ci_hi_use[idx_e] = float(vals_arr[idx_e])
    else:
        if want_std and opts.standardized == "latentVariables":
            vals_use = fit["std_lv"]
            se_use = fit["std_lv_se"]
        elif want_std:
            vals_use = fit["std_all"]
            se_use = fit["std_all_se"]
        else:
            vals_use = vals_arr
            se_use = fit["se"]
        with np.errstate(invalid="ignore"):
            ci_lo_use = vals_use - z_crit * se_use
            ci_hi_use = vals_use + z_crit * se_use

    latent_disp = [*fac_titles, "Second-Order"] if spec.has_so else list(fac_titles)
    boot_fns = (
        [
            jasp.Footnote(
                id="fn1",
                text=f"Not all bootstrap samples were successful: CI based on {n_boot_ok} samples.",
            )
        ]
        if (opts.se_type == "bootstrap" and n_boot_ok > 0 and n_boot_ok < opts.bootstrap_samples)
        else []
    )
    est_col_title = "Std. estimate" if want_std else "Estimate"

    def _pe_cols(
        include_rhs: bool = True,
        lhs_title: str = "Factor",
        rhs_title: str = "Indicator",
        include_op: bool = False,
    ) -> list[jasp.TableColumn]:
        cols: list[jasp.TableColumn] = []
        if has_grp:
            cols.append(
                jasp.TableColumn(key="group", label="Group", type="string", combineAbove=True)
            )
        cols.append(
            jasp.TableColumn(
                key="lhs",
                label=lhs_title,
                type="string",
                combineAbove=(not include_op and include_rhs),
            )
        )
        if include_op:
            cols.append(jasp.TableColumn(key="op", label="", type="string"))
        if include_rhs:
            cols.append(jasp.TableColumn(key="rhs", label=rhs_title, type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="est", label=est_col_title, type="number"),
                jasp.TableColumn(key="se", label="Std. Error", type="number"),
                jasp.TableColumn(key="z", label="z-value", type="number"),
                jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
                jasp.TableColumn(
                    key="ci_lower", label="Lower", type="number", overtitle=ci_ot
                ),
                jasp.TableColumn(
                    key="ci_upper", label="Upper", type="number", overtitle=ci_ot
                ),
            ]
        )
        return cols

    def _build_pe_rows(kind_filter: str, op_sym: str | None = None, include_rhs: bool = True) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, e in enumerate(spec.entries):
            if e.kind != kind_filter:
                continue
            est = float(vals_use[idx])
            se = float(se_use[idx])
            raw_pos = (
                bool(fit["se_pos_mask"][idx])
                if (not want_std and opts.se_type != "bootstrap" and "se_pos_mask" in fit)
                else (se > 1e-8)
            )
            if raw_pos and (e.free_idx >= 0 or e.is_derived_first or want_std):
                if (not want_std and opts.se_type != "bootstrap" and "z_vals_raw" in fit and math.isfinite(float(fit["z_vals_raw"][idx]))):
                    z_val: float | None = float(fit["z_vals_raw"][idx])
                else:
                    z_val = est / se if (math.isfinite(est) and math.isfinite(se) and se > 0.0) else float("nan")
                p_val: float | None = float(2.0 * stats.norm.sf(abs(z_val))) if (z_val is not None and math.isfinite(z_val)) else float("nan")
                ci_lo = float(ci_lo_use[idx]) if math.isfinite(float(ci_lo_use[idx])) else (est if math.isinf(est) else float("nan"))
                ci_hi = float(ci_hi_use[idx]) if math.isfinite(float(ci_hi_use[idx])) else (est if math.isinf(est) else float("nan"))
            else:
                se = 0.0
                z_val = None
                p_val = None
                ci_lo = est
                ci_hi = est

            if e.kind == "loading":
                lhs_l = fac_titles[e.lhs_idx]
                rhs_l = amap.display[e.rhs_idx]
            elif e.kind == "so_loading":
                lhs_l = "SecondOrder"
                rhs_l = fac_titles[e.rhs_idx]
            elif e.kind in ("lv_var", "lv_int"):
                lhs_l = latent_disp[e.lhs_idx]
                rhs_l = lhs_l
            elif e.kind == "lv_cov":
                lhs_l = latent_disp[e.lhs_idx]
                rhs_l = latent_disp[e.rhs_idx]
            elif e.kind in ("ov_var", "ov_int"):
                lhs_l = amap.display[e.lhs_idx]
                rhs_l = lhs_l
            elif e.kind == "ov_th":
                lhs_l = amap.display[e.lhs_idx]
                rhs_l = f"t{e.rhs_idx + 1}"
            else:
                lhs_l = amap.display[e.lhs_idx]
                rhs_l = amap.display[e.rhs_idx]

            row: dict[str, Any] = {}
            if has_grp:
                row["group"] = group_labels[e.group]
            row["lhs"] = lhs_l
            if op_sym is not None:
                row["op"] = op_sym
            if include_rhs:
                row["rhs"] = rhs_l
            row["est"] = est
            row["se"] = se
            row["z"] = z_val
            row["pvalue"] = p_val
            row["ci_lower"] = ci_lo
            row["ci_upper"] = ci_hi
            rows.append(row)
        return rows

    # First-order factor loadings
    report.table(
        id="estimates/loadings",
        title="Factor loadings",
        columns=_pe_cols(include_rhs=True, lhs_title="Factor", rhs_title="Indicator"),
        rows=_build_pe_rows("loading", include_rhs=True),
        footnotes=boot_fns,
    )

    if spec.has_so:
        report.table(
            id="estimates/second_order_loadings",
            title="Second-order factor loadings",
            columns=_pe_cols(include_rhs=True, lhs_title="Factor", rhs_title="Indicator"),
            rows=_build_pe_rows("so_loading", include_rhs=True),
            footnotes=boot_fns,
        )

    # Factor variances (show residual variances after latent factor variances? Match `cfa.R` order!)
    report.table(
        id="estimates/factor_variances",
        title="Factor variances",
        columns=_pe_cols(include_rhs=False, lhs_title="Factor"),
        rows=_build_pe_rows("lv_var", include_rhs=False),
        footnotes=boot_fns,
    )

    fc_rows = _build_pe_rows("lv_cov", op_sym="\u2194", include_rhs=True)
    if not opts.factors_uncorrelated and fc_rows:
        report.table(
            id="estimates/factor_covariances",
            title="Factor covariances",
            columns=_pe_cols(include_rhs=True, lhs_title="", rhs_title="", include_op=True),
            rows=fc_rows,
            footnotes=boot_fns,
        )

    report.table(
        id="estimates/residual_variances",
        title="Residual variances",
        columns=_pe_cols(include_rhs=False, lhs_title="Indicator"),
        rows=_build_pe_rows("ov_var", include_rhs=False),
        footnotes=boot_fns,
    )

    rc_rows = _build_pe_rows("ov_cov", op_sym="\u2194", include_rhs=True)
    if rc_rows:
        report.table(
            id="estimates/residual_covariances",
            title="Residual covariances",
            columns=_pe_cols(include_rhs=True, lhs_title="", rhs_title="", include_op=True),
            rows=rc_rows,
            footnotes=boot_fns,
        )

    if spec.mean_eff:
        if has_grp:
            fi_rows = _build_pe_rows("lv_int", include_rhs=False)
            if fi_rows:
                report.table(
                    id="estimates/factor_intercepts",
                    title="Factor Intercepts",
                    columns=_pe_cols(include_rhs=False, lhs_title="Factor"),
                    rows=fi_rows,
                    footnotes=boot_fns,
                )
        vi_rows = _build_pe_rows("ov_int", include_rhs=False)
        if vi_rows:
            report.table(
                id="estimates/intercepts",
                title="Intercepts",
                columns=_pe_cols(include_rhs=False, lhs_title="Indicator"),
                rows=vi_rows,
                footnotes=boot_fns,
            )

    if spec.has_ordinal and spec.show_thresholds:
        th_rows = _build_pe_rows("ov_th", include_rhs=True)
        if th_rows:
            report.table(
                id="estimates/thresholds",
                title="Thresholds",
                columns=_pe_cols(include_rhs=True, lhs_title="Indicator", rhs_title="Threshold"),
                rows=th_rows,
                footnotes=boot_fns,
            )

    # 6. AVE / HTMT / Reliability
    if opts.average_variance_extracted:
        ave_rows: list[dict[str, Any]] = []
        for gi in range(len(group_labels)):
            # semTools::AVE(object, obs.var=TRUE): denominator uses observed S_g (rescaled by 1/scales if ordinal)
            S_g_ave = fit["obs_covs"][gi].copy()
            if spec.has_ordinal:
                sc_inv = 1.0 / np.maximum(fit["ord_scales"][gi], 1e-12)
                S_g_ave = S_g_ave * np.outer(sc_inv, sc_inv)
            sd_ov = np.sqrt(np.maximum(np.diag(S_g_ave), 1e-12))
            sd_lv = np.sqrt(np.maximum(np.diag(fit["Psi_tots"][gi]), 1e-12))
            L1_g = fit["L1s"][gi]
            for fi, inds in enumerate(factor_ind_idx):
                common_var = float(sum(L1_g[ii, fi] ** 2 for ii in inds) * float(fit["Psi_tots"][gi][fi, fi]))
                obs_var_sum = float(sum(S_g_ave[ii, ii] for ii in inds))
                ave_v = common_var / obs_var_sum if obs_var_sum > 0 else 0.0
                row = {"factor": fac_titles[fi], "ave": ave_v}
                if has_grp:
                    row = {"group": group_labels[gi], **row}
                ave_rows.append(row)
        ave_cols = (
            [jasp.TableColumn(key="group", label="Group", type="string", combineAbove=True)]
            if has_grp
            else []
        ) + [
            jasp.TableColumn(key="factor", label="Factor", type="string"),
            jasp.TableColumn(key="ave", label="AVE", type="number"),
        ]
        report.table(
            id="ave",
            title="Average variance extracted",
            columns=ave_cols,
            rows=ave_rows,
        )

    if opts.heterotrait_monotrait_ratio and len(factors) >= 2:
        def _compute_htmt(S_g: np.ndarray) -> np.ndarray:
            R_g = cov_to_cor(S_g)
            nf = len(factor_ind_idx)
            ht = np.full((nf, nf), np.nan, dtype=np.float64)
            np.fill_diagonal(ht, 1.0)
            # HTMT2 (Roemer et al., 2021; default htmt2=TRUE in semTools::htmt): geometric mean
            monotrait: list[float] = []
            for fi, inds in enumerate(factor_ind_idx):
                sub_r = R_g[np.ix_(inds, inds)]
                m_f = len(inds)
                vals_m = [abs(sub_r[a, b]) for a in range(m_f) for b in range(a)]
                if vals_m:
                    arr_m = np.maximum(np.asarray(vals_m, dtype=np.float64), 1e-12)
                    monotrait.append(float(np.exp(np.mean(np.log(arr_m)))))
                else:
                    monotrait.append(1.0)
            for a in range(nf):
                for b in range(a):
                    sub_ab = np.abs(R_g[np.ix_(factor_ind_idx[a], factor_ind_idx[b])])
                    hetero = float(np.exp(np.mean(np.log(np.maximum(sub_ab, 1e-12)))))
                    denom = math.sqrt(max(monotrait[a] * monotrait[b], 1e-12))
                    ht[a, b] = hetero / denom
            return ht

        if has_grp:
            ht_cols = [
                jasp.TableColumn(key="group", label="Group", type="string", combineAbove=True),
                jasp.TableColumn(key="factor", label="", type="string"),
                *[
                    jasp.TableColumn(key=f"f{fi + 1}", label=ft, type="number")
                    for fi, ft in enumerate(fac_titles)
                ],
            ]
            ht_rows = []
            for gi, gl in enumerate(group_labels):
                hr = _compute_htmt(fit["obs_covs"][gi])
                for ri, ft in enumerate(fac_titles):
                    row: dict[str, Any] = {"group": gl, "factor": ft}
                    for ci in range(len(fac_titles)):
                        v = float(hr[ri, ci])
                        row[f"f{ci + 1}"] = v if math.isfinite(v) else None
                    ht_rows.append(row)
            report.table(
                id="htmt",
                title="Heterotrait-monotrait ratio",
                columns=ht_cols,
                rows=ht_rows,
            )
        else:
            hr = _compute_htmt(fit["obs_covs"][0])
            emit_matrix_table(
                report,
                "htmt",
                "Heterotrait-monotrait ratio",
                hr,
                fac_titles,
                lower_tri_only=True,
            )

    if opts.reliability:
        rel_cols = (
            [jasp.TableColumn(key="group", label="Group", type="string", combineAbove=True)]
            if has_grp
            else []
        ) + [
            jasp.TableColumn(key="factor", label="", type="string"),
            jasp.TableColumn(key="omega", label="Coefficient \u03c9", type="number"),
            jasp.TableColumn(key="alpha", label="Coefficient \u03b1", type="number"),
        ]

        def _omega_cat(
            truevar_sub: np.ndarray,
            ths_sub: list[np.ndarray],
            scales_sub: np.ndarray,
            denom_sub: np.ndarray,
        ) -> float:
            R_t = truevar_sub * np.outer(scales_sub, scales_sub)
            D_c = cov_to_cor(denom_sub)
            n_it = len(ths_sub)
            sumnum = 0.0
            addden = 0.0
            for j in range(n_it):
                t1 = ths_sub[j] * scales_sub[j]
                s1 = float(np.sum(stats.norm.cdf(t1)))
                for jp in range(n_it):
                    t2 = ths_sub[jp] * scales_sub[jp]
                    s2 = float(np.sum(stats.norm.cdf(t2)))
                    r_mod = float(np.clip(R_t[j, jp], -0.999999, 0.999999))
                    r_den = float(np.clip(D_c[j, jp], -0.999999, 0.999999))
                    if abs(R_t[j, jp] - 1.0) < 1e-10:
                        F_mod = stats.norm.cdf(np.minimum(t1[:, None], t2[None, :]))
                    else:
                        F_mod = _bvn_cdf_grid(t1[:, None], t2[None, :], r_mod)
                    if abs(D_c[j, jp] - 1.0) < 1e-10:
                        F_den = stats.norm.cdf(np.minimum(t1[:, None], t2[None, :]))
                    else:
                        F_den = _bvn_cdf_grid(t1[:, None], t2[None, :], r_den)
                    sumnum += float(np.sum(F_mod)) - s1 * s2
                    addden += float(np.sum(F_den)) - s1 * s2
            return (sumnum / addden) if addden > 1e-12 else math.nan

        rel_rows: list[dict[str, Any]] = []
        for gi, gl in enumerate(group_labels):
            S_g = fit["obs_covs"][gi]
            L1_g = fit["L1s"][gi]
            Psi_g = fit["Psi_tots"][gi]
            L_full = np.hstack((L1_g, np.zeros((p, spec.M - spec.m1)))) if spec.M > spec.m1 else L1_g
            IB_inv = np.eye(spec.M) + fit["Bs"][gi] if spec.has_so else np.eye(spec.M)
            A_g = L_full @ IB_inv

            all_ord = bool(spec.has_ordinal and all(spec.ord_mask))
            X_raw_g = fit["X_raws"][gi]
            ths_g = fit["ord_thresholds"][gi]
            scales_g = fit["ord_scales"][gi]

            for fi, inds in enumerate(factor_ind_idx):
                if len(inds) < 2:
                    continue
                idx_l = list(inds)
                if all_ord:
                    truevar_f = np.outer(L1_g[idx_l, fi], L1_g[idx_l, fi]) * float(Psi_g[fi, fi])
                    omega_f = _omega_cat(
                        truevar_f,
                        [ths_g[ii] for ii in idx_l],
                        scales_g[idx_l],
                        S_g[np.ix_(idx_l, idx_l)],
                    )
                    if X_raw_g is not None:
                        S_raw, _ = pairwise_cov_cor(X_raw_g[:, idx_l], corr=False)
                        m_i = len(idx_l)
                        s_sum = float(np.sum(S_raw))
                        alpha_f = (m_i / (m_i - 1.0)) * (1.0 - float(np.trace(S_raw)) / s_sum) if s_sum > 0 else math.nan
                    else:
                        alpha_f = math.nan
                else:
                    # semTools::compRelSEM / confFactorAnalysis: observed covariance denominator
                    S_sub = S_g[np.ix_(idx_l, idx_l)]
                    tot_obs = float(np.sum(S_sub))
                    lam_sum = float(np.sum(L1_g[idx_l, fi]))
                    omega_f = (lam_sum * lam_sum * float(Psi_g[fi, fi])) / tot_obs if tot_obs > 0 else math.nan
                    m_i = len(idx_l)
                    alpha_f = (m_i / (m_i - 1.0)) * (1.0 - float(np.trace(S_sub)) / tot_obs) if tot_obs > 0 else math.nan
                r = {"factor": fac_titles[fi], "omega": omega_f if math.isfinite(omega_f) else None, "alpha": alpha_f if math.isfinite(alpha_f) else None}
                if has_grp:
                    r = {"group": gl, **r}
                rel_rows.append(r)

            if len(factors) > 1:
                if all_ord:
                    truevar_tot = L1_g @ Psi_g[: spec.m1, : spec.m1] @ L1_g.T
                    omega_tot = _omega_cat(truevar_tot, list(ths_g), scales_g, S_g)
                    if X_raw_g is not None:
                        S_raw_all, _ = pairwise_cov_cor(X_raw_g, corr=False)
                        s_sum_raw = float(np.sum(S_raw_all))
                        alpha_tot = (p / (p - 1.0)) * (1.0 - float(np.trace(S_raw_all)) / s_sum_raw) if s_sum_raw > 0 else math.nan
                    else:
                        alpha_tot = math.nan
                else:
                    tot_obs_all = float(np.sum(S_g))
                    common_all = float(np.sum(L1_g @ Psi_g[: spec.m1, : spec.m1] @ L1_g.T))
                    omega_tot = common_all / tot_obs_all if tot_obs_all > 0 else math.nan
                    alpha_tot = (p / (p - 1.0)) * (1.0 - float(np.trace(S_g)) / tot_obs_all) if tot_obs_all > 0 else math.nan
                r_tot = {"factor": "total", "omega": omega_tot if math.isfinite(omega_tot) else None, "alpha": alpha_tot if math.isfinite(alpha_tot) else None}
                if has_grp:
                    r_tot = {"group": gl, **r_tot}
                rel_rows.append(r_tot)

            if spec.has_so:
                so_inds = sorted({ii for fi in so_indices for ii in factor_ind_idx[fi]})
                if len(so_inds) >= 2:
                    if all_ord:
                        so_load = A_g[so_inds, spec.m1]
                        truevar_so = np.outer(so_load, so_load) * float(Psi_g[spec.m1, spec.m1])
                        omega_so = _omega_cat(
                            truevar_so,
                            [ths_g[ii] for ii in so_inds],
                            scales_g[so_inds],
                            S_g[np.ix_(so_inds, so_inds)],
                        )
                    else:
                        tot_so = float(np.sum(S_g[np.ix_(so_inds, so_inds)]))
                        so_load = A_g[so_inds, spec.m1]
                        so_sum = float(np.sum(so_load))
                        omega_so = (so_sum * so_sum * float(Psi_g[spec.m1, spec.m1])) / tot_so if tot_so > 0 else math.nan
                    r_so = {"factor": "SecondOrder", "omega": omega_so if math.isfinite(omega_so) else None, "alpha": None}
                    if has_grp:
                        r_so = {"group": gl, **r_so}
                    rel_rows.append(r_so)

        report.table(id="reliability", title="Reliability", columns=rel_cols, rows=rel_rows)

    # 7. Implied & Residual Covariance Matrices
    if opts.implied_covariance_matrix:
        if has_grp:
            for gi, gl in enumerate(group_labels):
                emit_matrix_table(
                    report,
                    f"implied_cov/g{gi + 1}",
                    f"Implied covariance matrix \u2014 {gl}",
                    fit["implied_covs"][gi],
                    amap.display,
                    lower_tri_only=True,
                )
        else:
            emit_matrix_table(
                report,
                "implied_cov",
                "Implied covariance matrix",
                fit["implied_covs"][0],
                amap.display,
                lower_tri_only=True,
            )

    if opts.residual_covariance_matrix:
        if has_grp:
            for gi, gl in enumerate(group_labels):
                emit_matrix_table(
                    report,
                    f"residual_cov/g{gi + 1}",
                    f"Residual covariance matrix \u2014 {gl}",
                    fit["resid_covs"][gi],
                    amap.display,
                    lower_tri_only=True,
                )
        else:
            emit_matrix_table(
                report,
                "residual_cov",
                "Residual covariance matrix",
                fit["resid_covs"][0],
                amap.display,
                lower_tri_only=True,
            )

    # 8. Modification Indices
    if opts.modification_indices:
        cutoff = float(opts.modification_indices_cutoff)

        def _emit_mi_grp(g_idx: int, id_pref: str, title_suff: str = "") -> None:
            mi_g = fit["mi_by_group"][g_idx]
            foc = sorted(
                [r for r in mi_g["cross"] if r["mi"] > cutoff],
                key=lambda r: r["mi"],
                reverse=True,
            )
            rec = sorted(
                [r for r in mi_g["rescov"] if r["mi"] > cutoff],
                key=lambda r: r["mi"],
                reverse=True,
            )
            any_emitted = False
            if foc:
                report.table(
                    id=f"{id_pref}/cross_loadings",
                    title=f"Cross-loadings{title_suff}",
                    columns=[
                        jasp.TableColumn(key="lhs", label="", type="string"),
                        jasp.TableColumn(key="op", label="", type="string"),
                        jasp.TableColumn(key="rhs", label="", type="string"),
                        jasp.TableColumn(key="mi", label="Mod. Ind.", type="number"),
                        jasp.TableColumn(key="epc", label="EPC", type="number"),
                    ],
                    rows=[
                        {
                            "lhs": fac_titles[r["lhs_idx"]],
                            "op": "\u2192",
                            "rhs": amap.display[r["rhs_idx"]],
                            "mi": r["mi"],
                            "epc": r["epc"],
                        }
                        for r in foc
                    ],
                )
                any_emitted = True
            if rec:
                report.table(
                    id=f"{id_pref}/residual_cov",
                    title=f"Residual covariances{title_suff}",
                    columns=[
                        jasp.TableColumn(key="lhs", label="", type="string"),
                        jasp.TableColumn(key="op", label="", type="string"),
                        jasp.TableColumn(key="rhs", label="", type="string"),
                        jasp.TableColumn(key="mi", label="Mod. Ind.", type="number"),
                        jasp.TableColumn(key="epc", label="EPC", type="number"),
                    ],
                    rows=[
                        {
                            "lhs": amap.display[r["lhs_idx"]],
                            "op": "\u2194",
                            "rhs": amap.display[r["rhs_idx"]],
                            "mi": r["mi"],
                            "epc": r["epc"],
                        }
                        for r in rec
                    ],
                )
                any_emitted = True
            if not any_emitted:
                report.callout(
                    id=f"{id_pref}/none",
                    content=f"No modification index was above the cutoff ({cutoff:.2f}).",
                    level="info",
                    title=f"Modification Indices{title_suff}",
                )

        if has_grp:
            for gi, gl in enumerate(group_labels):
                _emit_mi_grp(gi, f"mod_indices/g{gi + 1}", f" \u2014 {gl}")
        else:
            _emit_mi_grp(0, "mod_indices")

    # 9. Plots: Model Plot & Misfit Plot
    if opts.path_plot:
        use_arr = fit["std_all"] if opts.path_plot_standardized else vals_arr

        def _build_grp_path(gi: int) -> tuple[Any, int, int]:
            L_mat = np.zeros((p, len(factors)), dtype=np.float64)
            allow_fcor = not opts.factors_uncorrelated and (
                (len(factors) >= 2 and not spec.has_so) or len(spec.exo_latents) >= 2
            )
            fcor = np.eye(len(factors), dtype=np.float64) if allow_fcor else None
            so_cors: list[tuple[int, float]] = []
            rvec = np.full(p, math.nan, dtype=np.float64)
            ivec = np.full(p, math.nan, dtype=np.float64) if (opts.path_plot_mean and spec.mean_eff_model) else None
            lvar = np.full(spec.M, math.nan, dtype=np.float64)
            lmean = np.full(spec.M, math.nan, dtype=np.float64) if (opts.path_plot_mean and spec.mean_eff_model) else None
            so_ind_l: list[int] = []
            so_w_l: list[float] = []

            for idx, e in enumerate(spec.entries):
                if e.group != gi:
                    continue
                v = float(use_arr[idx])
                if e.kind == "loading":
                    L_mat[e.rhs_idx, e.lhs_idx] = v
                elif e.kind == "ov_var":
                    rvec[e.lhs_idx] = v
                elif e.kind == "lv_var":
                    lvar[e.lhs_idx] = v
                elif e.kind == "ov_int" and ivec is not None:
                    ivec[e.lhs_idx] = v
                elif e.kind == "lv_int" and lmean is not None:
                    lmean[e.lhs_idx] = v
                elif e.kind == "lv_cov" and allow_fcor:
                    if opts.path_plot_standardized:
                        cv = v
                    else:
                        psi_g = fit["Psi_tots"][gi]
                        cv = float(
                            psi_g[e.lhs_idx, e.rhs_idx]
                            / math.sqrt(max(psi_g[e.lhs_idx, e.lhs_idx] * psi_g[e.rhs_idx, e.rhs_idx], 1e-12))
                        )
                    if e.lhs_idx < len(factors) and e.rhs_idx < len(factors) and fcor is not None:
                        fcor[e.lhs_idx, e.rhs_idx] = fcor[e.rhs_idx, e.lhs_idx] = cv
                    elif spec.has_so:
                        other = e.lhs_idx if e.rhs_idx == spec.m1 else (e.rhs_idx if e.lhs_idx == spec.m1 else -1)
                        if 0 <= other < len(factors):
                            so_cors.append((other, cv))
                elif e.kind == "so_loading":
                    so_ind_l.append(e.rhs_idx)
                    so_w_l.append(v)

            so_arg = (
                {"label": "Second-Order", "indices": so_ind_l, "weights": so_w_l, "cors": so_cors}
                if so_ind_l
                else None
            )
            pw = max(540, int(opts.plot_width))
            ph = 460 if (spec.has_so and not opts.path_plot_rotated) else 360
            chart = build_path_diagram(
                L_mat,
                factor_labels=fac_titles,
                indicator_labels=amap.display,
                factor_cor=fcor,
                resid_var=rvec,
                latent_var=lvar,
                second_order=so_arg,
                intercepts=ivec,
                latent_means=lmean,
                cutoff=1e-6,
                show_params=opts.path_plot_parameter,
                show_variances=opts.path_plot_variance,
                show_means=opts.path_plot_mean,
                rotated=opts.path_plot_rotated,
                font_size=round(10.0 * opts.path_plot_font_size),
                reorder_indicators=False,
                width=pw,
                height=ph,
            )
            return chart, pw, ph

        if has_grp:
            for gi, gl in enumerate(group_labels):
                ch, pw, ph = _build_grp_path(gi)
                if ch is not None:
                    report.plot(f"plots/path_g{gi + 1}", f"Model plot \u2014 {gl}", ch, width=pw, height=ph)
        else:
            ch, pw, ph = _build_grp_path(0)
            if ch is not None:
                report.plot("plots/path", "Model plot", ch, width=pw, height=ph)

    if opts.misfit_plot:
        wh = max(320, 50 + 50 * p)
        if has_grp:
            for gi, gl in enumerate(group_labels):
                hm = build_misfit_heatmap(
                    fit["resid_cors"][gi], amap.display, width=wh, height=wh
                )
                if hm is not None:
                    report.plot(f"plots/misfit_g{gi + 1}", f"Misfit plot \u2014 {gl}", hm, width=wh, height=wh)
        else:
            hm = build_misfit_heatmap(
                fit["resid_cors"][0], amap.display, width=wh, height=wh
            )
            if hm is not None:
                report.plot("plots/misfit", "Misfit plot", hm, width=wh, height=wh)

    # 10. Lavaan syntax display
    if opts.lavaan_syntax:
        syn = _build_syntax_strings(
            factors,
            so_indices,
            rescov_pairs,
            amap,
            fac_safe,
            fac_titles,
            has_group=has_grp,
            inv=opts.invariance_testing,
            n_groups=len(group_labels),
        )
        report.code("syntax", syn["display"], language="r", title="Model syntax")

    # 11. Save factor scores to dataset
    if opts.factor_score_saved_to_data and opts.data_type == "raw":
        lat_names = [*fac_titles, "Second-Order"] if spec.has_so else list(fac_titles)
        if has_grp:
            for gi, gl in enumerate(group_labels):
                sc_mat = fit["scores_by_group"][gi]
                if sc_mat is not None:
                    emit_scores_output_columns(
                        report,
                        np.asarray(sc_mat, dtype=np.float64),
                        prefix=f"{gl}_{opts.factor_score_saved_to_data_prefix}",
                        col_suffixes=lat_names,
                        complete_mask=group_masks[gi],
                        nrow_all=nrow_all,
                        data=data,
                        rids=rids,
                        key_prefix=f"cfa_fs_g{gi + 1}",
                    )
        else:
            sc_mat = fit["scores_by_group"][0]
            if sc_mat is not None:
                emit_scores_output_columns(
                    report,
                    np.asarray(sc_mat, dtype=np.float64),
                    prefix=opts.factor_score_saved_to_data_prefix,
                    col_suffixes=lat_names,
                    complete_mask=group_masks[0],
                    nrow_all=nrow_all,
                    data=data,
                    rids=rids,
                    key_prefix="cfa_fs",
                )

    return report
