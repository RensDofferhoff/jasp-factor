"""Principal Component Analysis (`principalComponentAnalysis`) for `jaspFactorNeo`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator
from scipy import stats

import jasp

from ._common import (
    compute_poly_cor,
    cov_to_cor,
    emit_bartlett_table,
    emit_kmo_table,
    emit_mardia_table,
    emit_matrix_table,
    emit_scores_output_columns,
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


class PrincipalComponentAnalysisOptions(jasp.OptionsModel):
    variables: jasp.QmlVars = Field(default_factory=list)
    data_type: Literal["raw", "varianceCovariance"] = "raw"
    sample_size: jasp.QmlInt = Field(default=200, ge=2)
    manual_number_of_components: jasp.QmlInt = Field(default=1, ge=1)
    component_count_method: Literal["manual", "parallelAnalysis", "eigenAbove"] = "manual"
    eigenvalue_threshold: jasp.QmlFloat = 1.0
    parallel_analysis_threshold: Literal["percentile95", "mean"] = "percentile95"
    parallel_analysis_iterations: jasp.QmlInt = Field(default=100, ge=2)
    rotation_method: Literal["orthogonal", "oblique"] = "oblique"
    rotation_method_orthogonal: Literal[
        "none", "varimax", "quartimax", "bentlerT", "equamax", "geominT"
    ] = "none"
    rotation_method_oblique: Literal[
        "promax",
        "oblimin",
        "simplimax",
        "bentlerQ",
        "biquartimin",
        "cluster",
        "geominQ",
    ] = "promax"
    base_decomposition_on: Literal[
        "correlationMatrix",
        "covarianceMatrix",
        "polychoricTetrachoricCorrelationMatrix",
    ] = "correlationMatrix"
    na_action: Literal["pairwise", "listwise"] = "pairwise"
    factoring_method: jasp.QmlStr = "minimumResidual"
    loadings_display_limit: jasp.QmlFloat = Field(default=0.4, ge=0.0, le=1.0)
    loading_order: Literal["size", "variables"] = "size"
    size: Any = None
    component_structure: jasp.QmlBool = False
    component_correlations: jasp.QmlBool = False
    fit_indices: jasp.QmlBool = False
    residual_matrix: jasp.QmlBool = False
    path_diagram: jasp.QmlBool = False
    scree_plot: jasp.QmlBool = False
    scree_plot_parallel_analysis: jasp.QmlBool = True
    kaiser_meyer_olkin_test: jasp.QmlBool = False
    bartlett_test: jasp.QmlBool = False
    mardia_test: jasp.QmlBool = False
    anti_image_correlation_matrix: jasp.QmlBool = False
    score_saved_to_data: jasp.QmlBool = False
    score_saved_to_data_prefix: jasp.QmlStr = "PC"
    set_seed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1
    plot_width: jasp.QmlInt = Field(default=480, ge=100)
    plot_height: jasp.QmlInt = Field(default=320, ge=100)

    @field_validator("loading_order", mode="before")
    @classmethod
    def _v_loading_order(cls, v: Any) -> Any:
        lo = jasp.qml.coerce_single_str(v)
        return lo if lo in ("size", "variables") else v


def _sort_loadings_order(L: np.ndarray, limit: float, mode: str) -> list[int]:
    p, k = L.shape
    if mode == "variables" or p <= 1:
        return list(range(p))

    def _key(ri: int) -> tuple[Any, ...]:
        abs_row = np.abs(L[ri, :])
        return tuple(
            (1, 0.0) if (not math.isfinite(float(v)) or float(v) < limit - 1e-12) else (0, -float(v))
            for v in abs_row
        ) + (ri,)

    return sorted(range(p), key=_key)


@jasp.step(cache="auto")
def _step_pca_extract(
    mat_input: np.ndarray,
    n_comp: int,
) -> dict[str, Any]:
    """PCA eigendecomposition step (decoupled from rotation & component scores)."""
    M = 0.5 * (mat_input + mat_input.T)
    p = M.shape[0]
    k = min(max(1, int(n_comp)), p)

    evals, evecs = np.linalg.eigh(M)
    idx_desc = np.argsort(evals)[::-1]
    evals = evals[idx_desc]
    evecs = evecs[:, idx_desc]

    pos_evals = np.maximum(evals[:k], 0.0)
    A = evecs[:, :k] * np.sqrt(pos_evals)[None, :]

    tot_var = float(np.sum(np.maximum(evals, 0.0)))
    if tot_var <= 0.0:
        tot_var = float(p)
    unrot_eig = evals[:k]
    prop_unrot = unrot_eig / tot_var
    cum_unrot = np.cumsum(prop_unrot)

    return {
        "M": M,
        "A": A,
        "evals_all": evals,
        "tot_var": tot_var,
        "unrot_eig": unrot_eig,
        "prop_unrot": prop_unrot,
        "cum_unrot": cum_unrot,
        "k": k,
        "p": p,
    }


@jasp.step(cache="auto")
def _step_pca_rotate(
    ext: dict[str, Any],
    rotate: str,
    use_cov: bool,
    n_obs: int,
) -> dict[str, Any]:
    """PCA rotation + residual matrix + goodness-of-fit step (reuses extraction via STEP_REF)."""
    M = ext["M"]
    A = ext["A"]
    tot_var = float(ext["tot_var"])
    k = int(ext["k"])
    p = int(ext["p"])

    rot = rotate_loadings(A, rotate, sort_by="pattern")
    L_pat = rot.loadings
    L_str = rot.structure
    Phi = rot.phi

    diag_M = np.diag(M)
    comm = np.sum(L_pat * L_str, axis=1)
    uniquenesses = np.maximum(diag_M - comm, 0.0)
    C_hat = L_pat @ Phi @ L_pat.T
    residual = M - C_hat

    # Component naming matching `psych::principal`: PC1..PCk if unrotated, RC1..RCk sequentially if rotated
    is_rot = rotate != "none" and k > 1
    base_prefix = "RC" if is_rot else "PC"
    comp_names = [f"{base_prefix}{i + 1}" for i in range(k)]
    comp_char_names = [f"Component {i + 1}" for i in range(k)]

    # Goodness-of-fit (chi-square on residual correlations, matching `psych::principal` dof)
    dof = int(((p - k) ** 2 - p - k) // 2)
    chisq: float | None = None
    pval: float | None = None
    if dof >= 0:
        R_cor = cov_to_cor(M) if use_cov else M
        R_cor = nearest_pd(R_cor, corr=True, eps=1e-8)
        C_full = C_hat + np.diag(uniquenesses)
        C_cor = cov_to_cor(C_full) if use_cov else C_full
        C_cor = nearest_pd(C_cor, corr=True, eps=1e-8)
        _, ld_r = np.linalg.slogdet(R_cor)
        _, ld_c = np.linalg.slogdet(C_cor)
        try:
            fmin = max(0.0, ld_c - ld_r + float(np.trace(R_cor @ np.linalg.inv(C_cor))) - p)
        except np.linalg.LinAlgError:
            fmin = 0.0
        chisq = float(max(0.0, (n_obs - 1.0 - (2.0 * p + 5.0) / 6.0 - (2.0 * k) / 3.0) * fmin))
        if dof > 0:
            pval = float(stats.chi2.sf(chisq, dof))

    ss_rot = rot.ss_loadings
    prop_rot = ss_rot / tot_var
    cum_rot = np.cumsum(prop_rot)

    return {
        "comp_names": comp_names,
        "comp_char_names": comp_char_names,
        "loadings": L_pat,
        "structure": L_str,
        "phi": Phi,
        "uniquenesses": uniquenesses,
        "residual": residual,
        "evals_all": ext["evals_all"],
        "unrot_eig": ext["unrot_eig"],
        "prop_unrot": ext["prop_unrot"],
        "cum_unrot": ext["cum_unrot"],
        "ss_rot": ss_rot,
        "prop_rot": prop_rot,
        "cum_rot": cum_rot,
        "dof": dof,
        "chisq": chisq,
        "pval": pval,
    }


def _compute_pca_scores(
    X_raw: np.ndarray,
    M: np.ndarray,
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
        W = np.linalg.solve(nearest_pd(M, corr=not use_cov, eps=1e-8), L_str)
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(M) @ L_str
    scores = Xc @ W
    scores[~row_any, :] = np.nan
    return scores


@jasp.analysis(
    "principalComponentAnalysis",
    options_model=PrincipalComponentAnalysisOptions,
)
def principalComponentAnalysis(
    data: jasp.Dataset, opts: PrincipalComponentAnalysisOptions
) -> jasp.Report:
    report = jasp.Report()

    if len(opts.variables) < 2:
        report.callout(
            id="hint",
            content="Assign at least two variables to perform Principal Component Analysis.",
            level="info",
            title="Principal Component Analysis",
        )
        return report

    prep = prepare_pca_efa_data(
        data,
        opts.variables,
        declared_types=opts.qml_types_for("variables"),
        data_type=opts.data_type,
        na_action=opts.na_action,
        sample_size=opts.sample_size,
        manual_count=(
            opts.manual_number_of_components
            if opts.component_count_method == "manual"
            else None
        ),
        count_label="components",
    )

    use_poly = (
        opts.data_type == "raw"
        and opts.base_decomposition_on == "polychoricTetrachoricCorrelationMatrix"
        and any(t in ("ordinal", "nominal") for t in prep.var_types)
    )
    use_cov = opts.base_decomposition_on == "covarianceMatrix"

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
        cor_mat, _ = pairwise_cov_cor(prep.X, corr=True)
        if use_cov:
            decomp_mat, _ = pairwise_cov_cor(prep.X, corr=False)
        else:
            decomp_mat = cor_mat

    need_pa = opts.component_count_method == "parallelAnalysis" or (
        opts.scree_plot and opts.scree_plot_parallel_analysis
    )
    pa_res = (
        step_parallel_analysis(
            cor_mat,
            prep.n_obs,
            fa_method="pc",
            n_iter=opts.parallel_analysis_iterations,
            set_seed=opts.set_seed,
            seed=opts.seed,
        )
        if need_pa
        else None
    )

    p = len(opts.variables)
    if opts.component_count_method == "parallelAnalysis":
        assert pa_res is not None
        n_comp = max(
            1,
            pa_suggested_count(
                pa_res["real_eig"], pa_res["thresholds"][opts.parallel_analysis_threshold]
            ),
        )
    elif opts.component_count_method == "eigenAbove":
        ev = np.linalg.eigvalsh(cor_mat)[::-1]
        n_comp = max(1, int(np.sum(ev > opts.eigenvalue_threshold)))
    else:
        n_comp = int(opts.manual_number_of_components)
    n_comp = min(n_comp, p)

    rotate = (
        opts.rotation_method_orthogonal
        if opts.rotation_method == "orthogonal"
        else opts.rotation_method_oblique
    )

    ext = _step_pca_extract(decomp_mat, n_comp)
    fit_rot = _step_pca_rotate(ext, rotate, use_cov, prep.n_obs)
    scores_arr = (
        _compute_pca_scores(prep.X, ext["M"], fit_rot["structure"], use_cov)
        if (opts.score_saved_to_data and opts.data_type == "raw" and prep.X is not None)
        else None
    )
    fit = {**fit_rot, "scores": scores_arr}

    comp_names: list[str] = list(fit["comp_names"])
    comp_char_names: list[str] = list(fit["comp_char_names"])
    L_pat = np.asarray(fit["loadings"], dtype=np.float64)
    L_str = np.asarray(fit["structure"], dtype=np.float64)
    Phi = np.asarray(fit["phi"], dtype=np.float64)
    uniquenesses = np.asarray(fit["uniquenesses"], dtype=np.float64)
    residual = np.asarray(fit["residual"], dtype=np.float64)
    evals_all = np.asarray(fit["evals_all"], dtype=np.float64)
    k = L_pat.shape[1]

    # 1. Chi-Squared Test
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

    # 2. Component Loadings
    order_idx = _sort_loadings_order(
        L_pat, opts.loadings_display_limit, opts.loading_order
    )
    l_cols = [jasp.TableColumn(key="variable", label="", type="string")]
    for i, cname in enumerate(comp_names):
        l_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=cname, type="number"))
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
        rot_fn = "No rotation applied, because there is only one component."
    else:
        rot_fn = f"Applied rotation method is {rotate}."

    report.table(
        id="loadings",
        title=(
            "Component Loadings (Pattern Matrix)"
            if opts.rotation_method == "oblique"
            else "Component Loadings"
        ),
        columns=l_cols,
        rows=l_rows,
        footnotes=[jasp.Footnote(id="fn1", text=rot_fn)],
    )

    # 3. Structure Matrix (oblique only)
    if opts.component_structure and opts.rotation_method == "oblique":
        s_cols = [jasp.TableColumn(key="variable", label="", type="string")]
        for i, cname in enumerate(comp_names):
            s_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=cname, type="number"))
        s_rows: list[dict[str, Any]] = []
        for ri in order_idx:
            row = {"variable": prep.amap.display[ri]}
            for ci in range(k):
                v = float(L_str[ri, ci])
                row[f"c{ci + 1}"] = (
                    v if math.isfinite(v) and abs(v) >= opts.loadings_display_limit else None
                )
            s_rows.append(row)
        s_fns = [
            jasp.Footnote(
                id="fn1",
                text=(
                    f"Applied rotation method is {opts.rotation_method_oblique}."
                    if k > 1
                    else "No rotation applied, because there is only one component; the structure matrix equals the component loadings."
                ),
            )
        ]
        if use_cov:
            s_fns.append(
                jasp.Footnote(
                    id="fn2",
                    text="Based on the covariance matrix: the values are covariances between the variables and the components, not correlations.",
                )
            )
        report.table(
            id="structure",
            title="Component Loadings (Structure Matrix)",
            columns=s_cols,
            rows=s_rows,
            footnotes=s_fns,
        )

    # 4. Component Characteristics
    rotated = rotate != "none"
    e_cols = [jasp.TableColumn(key="component", label="", type="string")]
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
                    key="eigenvalue_unrotated", label="Eigenvalue", type="number"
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
            "component": comp_char_names[i],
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
                text="With an oblique rotation, the sums of squared loadings take the component correlations into account (sum of pattern \u00d7 structure loadings).",
            )
        ]
        if (opts.rotation_method == "oblique" and k > 1)
        else []
    )
    report.table(
        id="eigen",
        title="Component Characteristics",
        columns=e_cols,
        rows=e_rows,
        footnotes=e_fns,
    )

    # 5. Component Correlations (oblique only)
    if opts.component_correlations and opts.rotation_method == "oblique":
        c_cols = [jasp.TableColumn(key="component", label="", type="string")]
        for i, cname in enumerate(comp_char_names):
            c_cols.append(jasp.TableColumn(key=f"c{i + 1}", label=cname, type="number"))
        c_rows = []
        for i, cname in enumerate(comp_char_names):
            row = {"component": cname}
            for j in range(k):
                v = float(Phi[i, j])
                row[f"c{j + 1}"] = 0.0 if abs(v) < 1e-14 else v
            c_rows.append(row)
        report.table(
            id="correlations",
            title="Component Correlations",
            columns=c_cols,
            rows=c_rows,
        )

    # 6. Residual Matrix
    if opts.residual_matrix:
        emit_matrix_table(
            report, "residual", "Residual Matrix", residual, prep.amap.display
        )

    # 7. Assumption Checks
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

    # 8. Plots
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
            evals_all,
            sim_eigs=sim_thr,
            sim_label=sim_lbl,
            threshold=opts.eigenvalue_threshold,
            x_label="Component",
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
            factor_labels=comp_names,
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

    # 9. Save component scores to dataset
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
            key_prefix="pc_score",
        )

    return report
