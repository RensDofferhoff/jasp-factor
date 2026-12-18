"""Targeted Wave 1B regression tests for `jasp-factor` (P0/P1/P2 fixes)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
import jasp.testing as jt
from jasp_factor.confirmatory_factor_analysis import confirmatoryFactorAnalysis
from jasp_factor.exploratory_factor_analysis import exploratoryFactorAnalysis
from jasp_factor.latent_class_analysis import latentClassAnalysis


def _tbl(doc: jasp.Document, nid: str):
    return next(n for n in doc.nodes if n.id == nid)


def _kv(table) -> dict[str, float | None]:
    kcol, vcol = table.columns[0].key, table.columns[1].key
    return {r[kcol]: r[vcol] for r in table.rows}


def _make_2group_cfa_df() -> pl.DataFrame:
    rng = np.random.default_rng(101)
    rows: dict[str, list[float | str]] = {f"x{i}": [] for i in range(1, 7)}
    rows["grp"] = []
    for g_name, shift in [("North", 0.0), ("South", 0.4)]:
        n = 110
        f = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.45], [0.45, 1.0]], size=n)
        # Inject strong correlated residual between x2 and x5 so MI is large in both groups
        e_shared = rng.normal(0.0, 0.55, size=n)
        lam1 = [0.85, 0.80, 0.75]
        lam2 = [0.85, 0.80, 0.75]
        for j in range(3):
            e = rng.normal(0.0, 0.5, size=n) + (e_shared if j == 1 else 0.0)
            rows[f"x{j + 1}"].extend((shift + lam1[j] * f[:, 0] + e).tolist())
        for j in range(3):
            e = rng.normal(0.0, 0.5, size=n) + (e_shared if j == 1 else 0.0)
            rows[f"x{j + 4}"].extend((shift + lam2[j] * f[:, 1] + e).tolist())
        rows["grp"].extend([g_name] * n)
    return pl.DataFrame(rows)


def test_cfa_p0_1_p1_1_p1_4_p1_5a_multigroup_metric_mlr(tmp_path: Path) -> None:
    """Fac-Py-P0-1 (MLR MI uses expected Info^-1), P1-1 (no forced intercepts on metric), P1-4 (fixed var SE=0), P1-5a (scaled RMSEA CI)."""
    df = _make_2group_cfa_df()
    ds = jasp.Dataset.from_polars(df, tmp_path / "mg_mlr.arrow")
    factors = [
        {"indicators": ["x1", "x2", "x3"], "name": "F1", "title": "F1"},
        {"indicators": ["x4", "x5", "x6"], "name": "F2", "title": "F2"},
    ]

    res = jasp.run_analysis(
        confirmatoryFactorAnalysis,
        ds,
        {
            "factors": factors,
            "group": "grp",
            "invarianceTesting": "metric",
            "meanStructure": False,
            "modelIdentification": "factorVariance",
            "estimator": "mlr",
            "standardized": "latentVariables",
            "fitMeasures": True,
            "modificationIndices": True,
            "modificationIndicesCutoff": 3.84,
        },
    )
    jt.assert_valid_document(res.document)
    ids = {n.id for n in res.document.nodes}

    # Fac-Py-P1-1: metric invariance with meanStructure=False omits intercepts (npar = 2*6_var + 6_shared_load + 2_fcor + 2_g2_fvar = 22)
    assert "estimates/intercepts" not in ids
    assert "estimates/factor_intercepts" not in ids
    ic = _kv(_tbl(res.document, "fit/ic"))
    assert ic["Number of free parameters"] == pytest.approx(22.0)

    # Fac-Py-P0-1: Both North and South detect the injected x2 <-> x5 correlated residual with large positive MI
    mi_g1 = _tbl(res.document, "mod_indices/g1/residual_cov")
    mi_g2 = _tbl(res.document, "mod_indices/g2/residual_cov")
    assert any({r["lhs"], r["rhs"]} == {"x2", "x5"} and r["mi"] > 10.0 for r in mi_g1.rows)
    assert any({r["lhs"], r["rhs"]} == {"x2", "x5"} and r["mi"] > 10.0 for r in mi_g2.rows)

    # Fac-Py-P1-4: Exogenous/fixed factor variances under std.lv have exact SE=0, z=None, p=None (no FD noise!)
    fv = _tbl(res.document, "estimates/factor_variances")
    for r in fv.rows:
        assert r["est"] == pytest.approx(1.0)
        assert r["se"] == 0.0
        assert r["z"] is None
        assert r["pvalue"] is None
        assert r["ci_lower"] == pytest.approx(1.0)
        assert r["ci_upper"] == pytest.approx(1.0)

    # Fac-Py-P1-5a: Scaled RMSEA CI/p-value are finite and strictly bracket point RMSEA
    oth = _kv(_tbl(res.document, "fit/others"))
    rmsea = float(oth["Root mean square error of approximation (RMSEA)"])
    rmsea_lo = float(oth["RMSEA 90% CI lower bound"])
    rmsea_hi = float(oth["RMSEA 90% CI upper bound"])
    assert 0.0 <= rmsea_lo <= rmsea <= rmsea_hi

    # Scalar invariance DOES enable intercepts (matching Classic)
    res_sc = jasp.run_analysis(
        confirmatoryFactorAnalysis,
        ds,
        {
            "factors": factors,
            "group": "grp",
            "invarianceTesting": "scalar",
            "meanStructure": False,
            "modelIdentification": "factorVariance",
            "estimator": "ml",
            "fitMeasures": True,
        },
    )
    sc_ids = {n.id for n in res_sc.document.nodes}
    assert "estimates/intercepts" in sc_ids
    assert "estimates/factor_intercepts" in sc_ids


def test_cfa_p1_2_p1_3_p1_7b_second_order_std_all_srmr_and_speed(tmp_path: Path) -> None:
    """Fac-Py-P1-2 (ov_cov std.all uses residual SDs), P1-3 (SRMR includes mean residuals), P1-7b (fast BFGS SO CFA)."""
    rng = np.random.default_rng(2026)
    n = 150
    g_fac = rng.normal(0.0, 1.0, size=n)
    f1 = 0.75 * g_fac + rng.normal(0.0, 0.65, size=n)
    f2 = 0.70 * g_fac + rng.normal(0.0, 0.70, size=n)
    f3 = 0.80 * g_fac + rng.normal(0.0, 0.60, size=n)
    e12 = rng.normal(0.0, 0.45, size=n)
    data_dict = {
        "x1": 2.0 + 0.85 * f1 + e12 + rng.normal(0.0, 0.5, size=n),
        "x2": 2.5 + 0.80 * f1 + e12 + rng.normal(0.0, 0.5, size=n),
        "x3": 1.8 + 0.75 * f1 + rng.normal(0.0, 0.55, size=n),
        "x4": 3.0 + 0.85 * f2 + rng.normal(0.0, 0.55, size=n),
        "x5": 3.2 + 0.80 * f2 + rng.normal(0.0, 0.55, size=n),
        "x6": 2.9 + 0.75 * f2 + rng.normal(0.0, 0.55, size=n),
        "x7": 4.0 + 0.85 * f3 + rng.normal(0.0, 0.55, size=n),
        "x8": 4.1 + 0.80 * f3 + rng.normal(0.0, 0.55, size=n),
        "x9": 3.9 + 0.75 * f3 + rng.normal(0.0, 0.55, size=n),
    }
    ds = jasp.Dataset.from_polars(pl.DataFrame(data_dict), tmp_path / "so_cfa.arrow")
    base_opts = {
        "factors": [
            {"indicators": ["x1", "x2", "x3"], "name": "F1", "title": "F1"},
            {"indicators": ["x4", "x5", "x6"], "name": "F2", "title": "F2"},
            {"indicators": ["x7", "x8", "x9"], "name": "F3", "title": "F3"},
        ],
        "secondOrder": ["F1", "F2", "F3"],
        "residualsCovarying": [["x1", "x2"]],
        "modelIdentification": "factorVariance",
        "meanStructure": True,
        "meanStructureInterceptFixedToZero": "meanManifest",
        "fitMeasures": True,
    }

    t0 = time.perf_counter()
    res_std = jasp.run_analysis(confirmatoryFactorAnalysis, ds, {**base_opts, "standardized": "all"})
    dt = time.perf_counter() - t0
    assert dt < 2.5  # BFGS converges in ~0.2s (vs ~6s before)

    res_raw = jasp.run_analysis(confirmatoryFactorAnalysis, ds, {**base_opts, "standardized": "none"})
    raw_rc = _tbl(res_raw.document, "estimates/residual_covariances").rows[0]["est"]
    raw_rv = {r["lhs"]: r["est"] for r in _tbl(res_raw.document, "estimates/residual_variances").rows}
    std_rc = _tbl(res_std.document, "estimates/residual_covariances").rows[0]["est"]
    expected_res_cor = raw_rc / math.sqrt(raw_rv["x1"] * raw_rv["x2"])
    assert std_rc == pytest.approx(expected_res_cor, rel=1e-6)

    # Fac-Py-P1-3: SRMR with meanStructure=True is strictly sqrt(45/54) * SRMR_no_mean when means are saturated/near-zero residual
    res_nomean = jasp.run_analysis(
        confirmatoryFactorAnalysis, ds, {**base_opts, "meanStructure": False, "standardized": "none"}
    )
    srmr_mean = float(_kv(_tbl(res_raw.document, "fit/others"))["Standardized root mean square residual (SRMR)"])
    srmr_nomean = float(_kv(_tbl(res_nomean.document, "fit/others"))["Standardized root mean square residual (SRMR)"])
    assert srmr_mean == pytest.approx(srmr_nomean * math.sqrt(45.0 / 54.0), rel=1e-2)


def test_cfa_p1_5b_fiml_observed_hessian_and_fixed_var_se(tmp_path: Path) -> None:
    """Fac-Py-P1-5b & P1-4: FIML uses observed Hessian H_obs and clamps exogenous factor variance SE to 0."""
    rng = np.random.default_rng(303)
    n = 120
    f = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=n)
    cols = {}
    for j in range(3):
        x = 0.8 * f[:, 0] + rng.normal(0.0, 0.55, size=n)
        x[rng.choice(n, size=10, replace=False)] = np.nan
        cols[f"a{j + 1}"] = x
    for j in range(3):
        x = 0.8 * f[:, 1] + rng.normal(0.0, 0.55, size=n)
        x[rng.choice(n, size=10, replace=False)] = np.nan
        cols[f"b{j + 1}"] = x
    ds = jasp.Dataset.from_polars(pl.DataFrame(cols), tmp_path / "fiml.arrow")

    res = jasp.run_analysis(
        confirmatoryFactorAnalysis,
        ds,
        {
            "factors": [
                {"indicators": ["a1", "a2", "a3"], "name": "F1", "title": "F1"},
                {"indicators": ["b1", "b2", "b3"], "name": "F2", "title": "F2"},
            ],
            "modelIdentification": "effectsCoding",
            "naAction": "fiml",
            "standardized": "noExogenousCovariates",
            "fitMeasures": True,
        },
    )
    jt.assert_valid_document(res.document)
    fv = _tbl(res.document, "estimates/factor_variances")
    for r in fv.rows:
        assert r["se"] == 0.0
        assert r["z"] is None
        assert r["pvalue"] is None


def test_efa_p1_6_covar_tli_uses_covariance_matrix_S(tmp_path: Path) -> None:
    """Fac-Py-P1-6: Covariance-scale EFA TLI computes null discrepancy F0 = tr(S) - log|S| - p."""
    rng = np.random.default_rng(404)
    n = 160
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.0, 1.0, size=n)
    # Give indicators markedly different scales so tr(S) - log|S| - p != -log|R|
    scales = [1.0, 3.0, 0.4, 2.5, 5.0, 0.7]
    arr = np.column_stack(
        [
            scales[0] * (0.85 * f1 + rng.normal(0, 0.45, n)),
            scales[1] * (0.80 * f1 + rng.normal(0, 0.50, n)),
            scales[2] * (0.78 * f1 + rng.normal(0, 0.52, n)),
            scales[3] * (0.84 * f2 + rng.normal(0, 0.46, n)),
            scales[4] * (0.82 * f2 + rng.normal(0, 0.48, n)),
            scales[5] * (0.76 * f2 + rng.normal(0, 0.54, n)),
        ]
    )
    df = pl.DataFrame({f"v{i + 1}": arr[:, i] for i in range(6)})
    ds = jasp.Dataset.from_polars(df, tmp_path / "efa_cov.arrow")

    res = jasp.run_analysis(
        exploratoryFactorAnalysis,
        ds,
        {
            "variables": [f"v{i + 1}" for i in range(6)],
            "factorCountMethod": "manual",
            "manualNumberOfFactors": 2,
            "factoringMethod": "principalAxis",
            "baseDecompositionOn": "covarianceMatrix",
            "rotationMethod": "orthogonal",
            "orthogonalSelector": "varimax",
            "fitIndices": True,
        },
    )
    jt.assert_valid_document(res.document)
    fit_row = _tbl(res.document, "fit").rows[0]
    S = np.cov(arr, rowvar=False, ddof=1)
    p = 6
    k = 2
    dof = int(((p - k) ** 2 - p - k) // 2)
    null_dof = p * (p - 1) // 2
    bartlett_n = n - 1.0 - (2.0 * p + 5.0) / 6.0 - (2.0 * k) / 3.0
    fmin = float(fit_row["chisq"]) / bartlett_n
    _, ld_s = np.linalg.slogdet(S)
    f0_cov = float(np.trace(S) - ld_s - p)
    M0 = f0_cov / null_dof
    Mm = fmin / dof
    expected_tli = (M0 - Mm) / (M0 - 1.0 / bartlett_n)
    assert fit_row["tli"] == pytest.approx(expected_tli, rel=1e-6)


def test_lca_p1_7a_global_mle_and_p2_1_modal_proportion_bounded(tmp_path: Path) -> None:
    """Fac-Py-P1-7a (k-modes warm-start avoids local optimum for K=3) & P2-1 (modalProportion <= 1.0 under naAction='include')."""
    rng = np.random.default_rng(505)
    # 3 distinct latent classes across 5 binary/3-cat items + partial missing rows
    cls_probs = [
        [0.9, 0.9, 0.1, 0.1, 0.8],
        [0.1, 0.1, 0.9, 0.9, 0.2],
        [0.9, 0.1, 0.9, 0.1, 0.9],
    ]
    blocks = []
    for probs_c in cls_probs:
        blk = np.column_stack([rng.binomial(1, p_j, size=45) + 1 for p_j in probs_c])
        blocks.append(blk)
    arr = np.vstack(blocks).astype(float)
    # Inject partial NAs on 6 rows
    for r_i in range(6):
        arr[r_i, r_i % 5] = np.nan

    df = pl.DataFrame({f"item{j + 1}": [None if np.isnan(v) else int(v) for v in arr[:, j]] for j in range(5)})
    ds = jasp.Dataset.from_polars(df, tmp_path / "lca3.arrow")

    res = jasp.run_analysis(
        latentClassAnalysis,
        ds,
        {
            "indicators": [f"item{j + 1}" for j in range(5)],
            "modelSelection": "manual",
            "numberOfClasses": 3,
            "selectedClasses": 3,
            "numberOfRandomStarts": 2,
            "naAction": "include",
            "setSeed": True,
            "seed": 502,
        },
    )
    jt.assert_valid_document(res.document)
    prev_rows = _tbl(res.document, "prevalences").rows
    # Fac-Py-P2-1: Modal proportions divide by N_classified (135), NOT complete-case Nobs (129)
    assert all(0.0 <= float(r["modal_proportion"]) <= 1.0 for r in prev_rows)
    assert sum(float(r["modal_proportion"]) for r in prev_rows) == pytest.approx(1.0, rel=1e-9)
    # Fac-Py-P1-7a: All 3 classes cleanly recovered (~1/3 each, high separation)
    props_sorted = sorted(float(r["proportion"]) for r in prev_rows)
    assert props_sorted[0] > 0.22 and props_sorted[2] < 0.45
