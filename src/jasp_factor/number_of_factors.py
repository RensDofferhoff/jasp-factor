"""Number of Factors / Components analysis (`numberOfFactors`) for `jaspFactorNeo`."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

import jasp

from ._common import (
    bic_sabic_seq_chisq,
    compute_poly_cor,
    cov_to_cor,
    ekc_criterion,
    hull_criterion,
    pa_suggested_count,
    pairwise_cov_cor,
    prepare_pca_efa_data,
    step_parallel_analysis,
    velicer_map,
    vss_criterion,
)
from ._plots import build_scree_plot


class NumberOfFactorsOptions(jasp.OptionsModel):
    variables: jasp.QmlVars = Field(default_factory=list)
    data_type: Literal["raw", "varianceCovariance"] = "raw"
    sample_size: jasp.QmlInt = Field(default=200, ge=2)
    eigenvalue_method: Literal["principalComponents", "factors"] = "principalComponents"
    eigenvalue_threshold: jasp.QmlFloat = 1.0
    parallel_analysis_threshold: Literal["percentile95", "mean"] = "percentile95"
    parallel_analysis_iterations: jasp.QmlInt = Field(default=100, ge=2)
    set_seed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1
    correlation_matrix: Literal["pearson", "polychoricTetrachoric"] = "pearson"
    na_action: Literal["pairwise", "listwise"] = "pairwise"
    parallel_analysis_table: jasp.QmlBool = True
    map_table: jasp.QmlBool = False
    scree_plot: jasp.QmlBool = True
    scree_plot_parallel_analysis: jasp.QmlBool = True
    plot_width: jasp.QmlInt = Field(default=480, ge=100)
    plot_height: jasp.QmlInt = Field(default=320, ge=100)

    # Optional extra retention criteria (off by default to preserve Classic summary parity)
    additional_criteria: jasp.QmlBool = False


@jasp.step(cache="auto")
def _step_nof_cor_and_map(R: np.ndarray) -> dict[str, Any]:
    map_vals, map_sug = velicer_map(R)
    return {"map_values": map_vals, "map_suggested": map_sug}


@jasp.step(cache="auto")
def _step_nof_additional_criteria(R: np.ndarray, n_obs: int) -> dict[str, Any]:
    ekc_k, _ = ekc_criterion(R, n_obs)
    hull_k = hull_criterion(R, n_obs)
    vss1_k = vss_criterion(R, complexity=1)
    vss2_k = vss_criterion(R, complexity=2)
    ic_k = bic_sabic_seq_chisq(R, n_obs)
    return {
        "ekc": ekc_k,
        "hull": hull_k,
        "vss1": vss1_k,
        "vss2": vss2_k,
        "bic": ic_k["bic"],
        "sabic": ic_k["sabic"],
        "seq_chisq": ic_k["seq_chisq"],
    }


@jasp.analysis(
    "numberOfFactors",
    options_model=NumberOfFactorsOptions,
)
def numberOfFactors(data: jasp.Dataset, opts: NumberOfFactorsOptions) -> jasp.Report:
    report = jasp.Report()

    if len(opts.variables) < 2:
        report.callout(
            id="hint",
            content="Assign at least two variables to determine the suggested number of factors or components.",
            level="info",
            title="Number of Factors/Components",
        )
        return report

    prep = prepare_pca_efa_data(
        data,
        opts.variables,
        declared_types=opts.qml_types_for("variables"),
        data_type=opts.data_type,
        na_action=opts.na_action,
        sample_size=opts.sample_size,
    )

    use_poly = (
        opts.data_type == "raw"
        and opts.correlation_matrix == "polychoricTetrachoric"
        and any(t in ("ordinal", "nominal") for t in prep.var_types)
    )

    if use_poly:
        assert prep.X is not None
        cor_mat = compute_poly_cor(prep.X, prep.var_types, tuple(prep.amap.display))
    elif opts.data_type == "varianceCovariance":
        assert prep.cov_mat is not None
        cor_mat = cov_to_cor(prep.cov_mat)
    else:
        assert prep.X is not None
        cor_mat, _ = pairwise_cov_cor(prep.X, corr=True)

    fa_method = "pc" if opts.eigenvalue_method == "principalComponents" else "fa"
    pa_res = step_parallel_analysis(
        cor_mat,
        prep.n_obs,
        fa_method=fa_method,
        n_iter=opts.parallel_analysis_iterations,
        set_seed=opts.set_seed,
        seed=opts.seed,
    )
    map_res = _step_nof_cor_and_map(cor_mat)

    pc_based = opts.eigenvalue_method == "principalComponents"
    real_eig = list(pa_res["real_eig"])
    thr_key = opts.parallel_analysis_threshold
    sim_thr = list(pa_res["thresholds"][thr_key])
    pa_count = pa_suggested_count(real_eig, sim_thr)
    eig_count = int(sum(1 for v in real_eig if v > opts.eigenvalue_threshold))

    thr_text = "mean" if thr_key == "mean" else "95th percentile"
    eig_type = "principal component" if pc_based else "factor"
    thr_str = f"{opts.eigenvalue_threshold:g}"

    sum_rows = [
        {
            "method": "Parallel analysis (PC-based)" if pc_based else "Parallel analysis (FA-based)",
            "n": pa_count,
        },
        {
            "method": f"Eigenvalue criterion (above {thr_str})",
            "n": eig_count,
        },
        {
            "method": "Velicer's MAP",
            "n": int(map_res["map_suggested"]),
        },
    ]
    sum_footnotes = [
        jasp.Footnote(
            id="fn1",
            text=f"Parallel analysis compares against the {thr_text} of the simulated eigenvalues.",
        ),
        jasp.Footnote(
            id="fn2",
            text=f"Eigenvalue criterion based on {eig_type} eigenvalues.",
        ),
    ]
    if (
        opts.data_type == "raw"
        and opts.correlation_matrix == "polychoricTetrachoric"
        and not use_poly
    ):
        sum_footnotes.append(
            jasp.Footnote(
                id="fn3",
                text=(
                    "Polychoric/tetrachoric correlations require ordinal or nominal variables. "
                    "No variable is ordinal or nominal, so all results are based on Pearson correlations."
                ),
            )
        )

    report.table(
        id="summary",
        title="Suggested Number of Factors/Components",
        columns=[
            jasp.TableColumn(key="method", label="Method", type="string"),
            jasp.TableColumn(key="n", label="Suggested number", type="int"),
        ],
        rows=sum_rows,
        footnotes=sum_footnotes,
    )

    if opts.additional_criteria:
        add_res = _step_nof_additional_criteria(cor_mat, prep.n_obs)
        add_rows = [
            {"method": "Empirical Kaiser Criterion (EKC)", "n": int(add_res["ekc"])},
            {"method": "Hull method (CFI)", "n": int(add_res["hull"])},
            {"method": "Very Simple Structure (VSS complexity 1)", "n": int(add_res["vss1"])},
            {"method": "Very Simple Structure (VSS complexity 2)", "n": int(add_res["vss2"])},
            {"method": "BIC (ML factor analysis)", "n": int(add_res["bic"])},
            {"method": "Sample-size adjusted BIC (SABIC)", "n": int(add_res["sabic"])},
            {"method": "Sequential \u03c7\u00b2 test (\u03b1 = .05)", "n": int(add_res["seq_chisq"])},
        ]
        report.table(
            id="additional_criteria",
            title="Additional Retention Criteria",
            columns=[
                jasp.TableColumn(key="method", label="Method", type="string"),
                jasp.TableColumn(key="n", label="Suggested number", type="int"),
            ],
            rows=add_rows,
        )

    if opts.parallel_analysis_table:
        row_prefix = "Component" if pc_based else "Factor"
        eig_title = (
            "Real data component eigenvalues"
            if pc_based
            else "Real data factor eigenvalues"
        )
        sim_title = (
            "Simulated data mean eigenvalues"
            if thr_key == "mean"
            else "Simulated data 95th percentile eigenvalues"
        )
        pa_rows = []
        for idx_i, (rv, sv) in enumerate(zip(real_eig, sim_thr), start=1):
            retained = idx_i <= pa_count
            pa_rows.append(
                {
                    "col": f"{row_prefix} {idx_i}*" if retained else f"{row_prefix} {idx_i}",
                    "val1": float(rv),
                    "val2": float(sv),
                }
            )
        report.table(
            id="parallel",
            title="Parallel Analysis",
            columns=[
                jasp.TableColumn(key="col", label="", type="string"),
                jasp.TableColumn(key="val1", label=eig_title, type="number"),
                jasp.TableColumn(key="val2", label=sim_title, type="number"),
            ],
            rows=pa_rows,
            footnotes=[
                jasp.Footnote(
                    id="fn1",
                    text=(
                        f"'*' = {row_prefix} should be retained, as its eigenvalue exceeds the {thr_text} "
                        f"of the simulated eigenvalues; counting stops at the first eigenvalue that does not. "
                        f"Results from {'PC' if pc_based else 'FA'}-based parallel analysis."
                    ),
                )
            ],
        )

    if opts.map_table:
        m_vals = list(map_res["map_values"])
        sug = int(map_res["map_suggested"])
        map_rows = [
            {
                "col": f"{m}*" if m == sug else str(m),
                "val": float(val),
            }
            for m, val in enumerate(m_vals)
        ]
        report.table(
            id="map",
            title="Velicer's Minimum Average Partial (MAP)",
            columns=[
                jasp.TableColumn(
                    key="col", label="Components partialled out", type="string"
                ),
                jasp.TableColumn(
                    key="val", label="Average squared partial correlation", type="number"
                ),
            ],
            rows=map_rows,
            footnotes=[
                jasp.Footnote(
                    id="fn1",
                    text=(
                        "'*' = number of components suggested for retention, i.e., with the lowest "
                        "average squared partial correlation. MAP is always based on principal components."
                    ),
                )
            ],
        )

    if opts.scree_plot:
        sim_label = (
            "Simulated data (mean)"
            if thr_key == "mean"
            else "Simulated data (95th percentile)"
        )
        chart = build_scree_plot(
            real_eig,
            sim_eigs=sim_thr if opts.scree_plot_parallel_analysis else None,
            sim_label=sim_label,
            threshold=opts.eigenvalue_threshold,
            x_label="Component" if pc_based else "Factor",
            width=opts.plot_width,
            height=opts.plot_height,
        )
        if chart is not None:
            report.plot(
                "plots/scree",
                "Scree Plot",
                chart,
                width=opts.plot_width,
                height=opts.plot_height,
            )

    return report
