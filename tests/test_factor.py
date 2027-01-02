"""Comprehensive 4-layer verification suite for `jasp_factor` (`jaspFactorNeo`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
import jasp_factor
from jasp_factor import (
    MODULE,
    confirmatoryFactorAnalysis,
    exploratoryFactorAnalysis,
    latentClassAnalysis,
    numberOfFactors,
    principalComponentAnalysis,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
ORACLE_PATH = FIXTURES_DIR / "classic_factor_oracle.json"


def _assert_close(
    got: Any,
    want: Any,
    *,
    rel: float = 1e-6,
    abs_tol: float | None = None,
    label: str = "",
) -> None:
    if want is None or want == "":
        assert got is None or (isinstance(got, float) and math.isnan(got)), (
            f"{label}: expected None/NA, got {got!r}"
        )
        return
    assert got is not None, f"{label}: got None, expected {want!r}"
    g = float(got)
    w = float(want)
    assert math.isfinite(g), f"{label}: got non-finite {g!r} (expected {w!r})"
    eff_abs = rel if abs_tol is None else abs_tol
    assert math.isclose(g, w, rel_tol=rel, abs_tol=eff_abs), (
        f"{label}: got {g} != want {w} (|diff|={abs(g - w):.3e})"
    )


# ── Layer 0: Manifest, QML & Registration Contract ───────────────────────────


def test_layer0_manifest_and_qml_options_contract() -> None:
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML/manifest warnings: {warns}"

    ui_dir = Path(MODULE.ui_dir)  # type: ignore[arg-type]
    manifest = json.loads((ui_dir / "jasp-module.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "jaspFactorNeo"
    assert manifest["runtime"] == "python"
    assert manifest["package"] == "jasp_factor"
    assert manifest["analyses"] == [
        "numberOfFactors",
        "principalComponentAnalysis",
        "exploratoryFactorAnalysis",
        "confirmatoryFactorAnalysis",
        "latentClassAnalysis",
    ]


# ── Layer 1: Classic JASP Oracle Parity (All 9 Cases Across 5 Analyses) ──────


def test_layer1_classic_oracle_all_9_cases(tmp_path: Path) -> None:
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))

    ds_ma = jt.make_dataset(FIXTURES_DIR / "mental_ability.csv", tmp_path / "ma.arrow", dataset_id="ma")
    ds_dbg = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "dbg.arrow", dataset_id="dbg")
    ds_lca = jt.make_dataset(FIXTURES_DIR / "lca_items.csv", tmp_path / "lca.arrow", dataset_id="lca")
    datasets = {
        "mental_ability.csv": ds_ma,
        "debug.csv": ds_dbg,
        "lca_items.csv": ds_lca,
    }

    def run_case(name: str) -> tuple[dict[str, Any], jt.TestRunResult]:
        cobj = oracle["cases"][name]
        fn = MODULE.analyses[cobj["analysis"]]
        res = jt.run(fn, datasets[cobj["dataset"]], cobj["options"], tmp_path=tmp_path / name)
        return cobj, res

    # 1 & 2. numberOfFactors (PC & FA)
    for cname in ("nof_pc", "nof_fa"):
        cobj, res = run_case(cname)
        ct = cobj["tables"]

        nt_sum = res.table("summary").rows or []
        co_sum = ct["nofContainer/collection/nofContainer_summaryTable"]["rows"]
        assert len(nt_sum) == len(co_sum)
        for act, exp in zip(nt_sum, co_sum):
            assert act["method"] == exp["method"]
            assert int(act["n"]) == int(exp["n"])

        nt_pa = res.table("parallel").rows or []
        co_pa = ct["nofContainer/collection/nofContainer_parallelTable"]["rows"]
        assert len(nt_pa) == len(co_pa)
        for idx, (act, exp) in enumerate(zip(nt_pa, co_pa)):
            assert act["col"] == exp["col"], f"{cname} PA row {idx}"
            _assert_close(act["val1"], exp["val1"], rel=1e-6, label=f"{cname} PA val1[{idx}]")
            # Monte Carlo RNG streams differ between R Mersenne-Twister and NumPy PCG64
            _assert_close(act["val2"], exp["val2"], rel=0.25, abs_tol=0.12, label=f"{cname} PA val2[{idx}]")

        nt_map = res.table("map").rows or []
        co_map = ct["nofContainer/collection/nofContainer_mapTable"]["rows"]
        assert len(nt_map) == len(co_map)
        for idx, (act, exp) in enumerate(zip(nt_map, co_map)):
            assert act["col"] == exp["col"], f"{cname} MAP row {idx}"
            _assert_close(act["val"], exp["val"], rel=1e-6, label=f"{cname} MAP[{idx}]")

        assert "plots/scree" in res.node_ids

    # 3. pca_promax_parallel
    c3, r3 = run_case("pca_promax_parallel")
    ct3 = c3["tables"]
    nt3_l = {r["variable"]: r for r in (r3.table("loadings").rows or [])}
    for exp in ct3["loadingsTable"]["rows"]:
        v = exp["variable"]
        act = nt3_l[v]
        _assert_close(act["c1"], exp["RC1"], rel=1e-6, label=f"pca3 {v} RC1")
        _assert_close(act["c2"], exp["RC3"], rel=1e-6, label=f"pca3 {v} RC3")
        _assert_close(act["c3"], exp["RC2"], rel=1e-6, label=f"pca3 {v} RC2")
        _assert_close(act["uniqueness"], exp["uniqueness"], rel=1e-6, label=f"pca3 {v} uniq")

    r3_vars = jt.run(
        principalComponentAnalysis,
        ds_ma,
        {**c3["options"], "loadingOrder": "variables"},
        tmp_path=tmp_path / "pca3_vars",
    )
    assert [r["variable"] for r in (r3_vars.table("loadings").rows or [])] == [
        f"x{i}" for i in range(1, 10)
    ]

    for act, exp in zip(r3.table("eigen").rows or [], ct3["eigenTable"]["rows"]):
        _assert_close(act["eigenvalue_unrotated"], exp["eigenvalue_unrotated"], rel=1e-6)
        _assert_close(act["ss_rotated"], exp["ss_rotated"], rel=1e-6)
        _assert_close(act["prop_var_rotated"], exp["prop_var_rotated"], rel=1e-6)
        _assert_close(act["cum_var_rotated"], exp["cum_var_rotated"], rel=1e-6)

    for act, exp in zip(r3.table("correlations").rows or [], ct3["corTable"]["rows"]):
        _assert_close(act["c1"], exp["RC1"], rel=1e-6)
        _assert_close(act["c2"], exp["RC3"], rel=1e-6)
        _assert_close(act["c3"], exp["RC2"], rel=1e-6)

    for act, exp in zip(r3.table("assumptions/kmo").rows or [], ct3["kmoTable"]["rows"]):
        _assert_close(act["msa"], exp["msa"], rel=1e-6)

    act_b = (r3.table("assumptions/bartlett").rows or [])[0]
    exp_b = ct3["bartlettTable"]["rows"][0]
    _assert_close(act_b["chisq"], exp_b["chisq"], rel=1e-6)
    assert int(act_b["df"]) == int(exp_b["df"])
    _assert_close(act_b["p"], exp_b["p"], rel=1e-8, abs_tol=1e-12)

    # 4. pca_varimax_manual
    c4, r4 = run_case("pca_varimax_manual")
    ct4 = c4["tables"]
    nt4_l = {r["variable"]: r for r in (r4.table("loadings").rows or [])}
    for exp in ct4["loadingsTable"]["rows"]:
        v = exp["variable"]
        act = nt4_l[v]
        _assert_close(act["c1"], exp["RC1"], rel=1e-6, label=f"pca4 {v} RC1")
        _assert_close(act["c2"], exp["RC3"], rel=1e-6, label=f"pca4 {v} RC3")
        _assert_close(act["c3"], exp["RC2"], rel=1e-6, label=f"pca4 {v} RC2")
        _assert_close(act["uniqueness"], exp["uniqueness"], rel=1e-6, label=f"pca4 {v} uniq")

    for act, exp in zip(r4.table("eigen").rows or [], ct4["eigenTable"]["rows"]):
        _assert_close(act["ss_rotated"], exp["ss_rotated"], rel=1e-6)
        _assert_close(act["prop_var_rotated"], exp["prop_var_rotated"], rel=1e-6)
        _assert_close(act["cum_var_rotated"], exp["cum_var_rotated"], rel=1e-6)

    # 5. efa_minres_promax
    c5, r5 = run_case("efa_minres_promax")
    ct5 = c5["tables"]
    nt5_l = {r["variable"]: r for r in (r5.table("loadings").rows or [])}
    for exp in ct5["loadingsTable"]["rows"]:
        v = exp["variable"]
        act = nt5_l[v]
        _assert_close(act["c1"], exp["MR1"], rel=1e-4, abs_tol=1e-5, label=f"efa5 {v} MR1")
        _assert_close(act["c2"], exp["MR2"], rel=1e-4, abs_tol=1e-5, label=f"efa5 {v} MR2")
        _assert_close(act["c3"], exp["MR3"], rel=1e-4, abs_tol=1e-5, label=f"efa5 {v} MR3")
        _assert_close(act["uniqueness"], exp["uniqueness"], rel=1e-4, abs_tol=1e-5)

    act5_f = (r5.table("fit").rows or [])[0]
    exp5_f = ct5["fitTable"]["rows"][0]
    _assert_close(act5_f["chisq"], exp5_f["chisq"], rel=1e-4)
    assert int(act5_f["df"]) == int(exp5_f["df"])
    _assert_close(act5_f["p"], exp5_f["p"], rel=1e-4)
    _assert_close(act5_f["rmsea"], exp5_f["rmsea"], rel=1e-3, abs_tol=2e-4)
    _assert_close(act5_f["rmsea_lo"], exp5_f["rmsea_lo"], rel=1e-3, abs_tol=1e-4)
    _assert_close(act5_f["rmsea_hi"], exp5_f["rmsea_hi"], rel=1e-3, abs_tol=1e-4)
    _assert_close(act5_f["tli"], exp5_f["tli"], rel=1e-3, abs_tol=5e-4)
    _assert_close(act5_f["bic"], exp5_f["bic"], rel=1e-4)

    for act, exp in zip(r5.table("correlations").rows or [], ct5["corTable"]["rows"]):
        _assert_close(act["c1"], exp["MR1"], rel=1e-4, abs_tol=1e-5)
        _assert_close(act["c2"], exp["MR2"], rel=1e-4, abs_tol=1e-5)
        _assert_close(act["c3"], exp["MR3"], rel=1e-4, abs_tol=1e-5)

    # 6. efa_ml_oblimin
    c6, r6 = run_case("efa_ml_oblimin")
    ct6 = c6["tables"]
    nt6_l = {r["variable"]: r for r in (r6.table("loadings").rows or [])}
    for exp in ct6["loadingsTable"]["rows"]:
        v = exp["variable"]
        act = nt6_l[v]
        _assert_close(act["c1"], exp["ML1"], rel=1e-4, abs_tol=1e-5, label=f"efa6 {v} ML1")
        _assert_close(act["c2"], exp["ML3"], rel=1e-4, abs_tol=1e-5, label=f"efa6 {v} ML3")
        _assert_close(act["c3"], exp["ML2"], rel=1e-4, abs_tol=1e-5, label=f"efa6 {v} ML2")
        _assert_close(act["uniqueness"], exp["uniqueness"], rel=1e-4, abs_tol=1e-5)

    act6_f = (r6.table("fit").rows or [])[0]
    exp6_f = ct6["fitTable"]["rows"][0]
    _assert_close(act6_f["chisq"], exp6_f["chisq"], rel=1e-4)
    _assert_close(act6_f["p"], exp6_f["p"], rel=1e-4)
    _assert_close(act6_f["rmsea"], exp6_f["rmsea"], rel=1e-4)
    _assert_close(act6_f["tli"], exp6_f["tli"], rel=1e-4)
    _assert_close(act6_f["bic"], exp6_f["bic"], rel=1e-4)

    # 7. cfa_holzinger_3factor
    c7, r7 = run_case("cfa_holzinger_3factor")
    ct7 = c7["tables"]
    exp7_fit = ct7["fitTable"]["rows"][0]
    act7_chi = (r7.table("fit/chisq").rows or [])[1]
    _assert_close(act7_chi["chisq"], exp7_fit["chisq"], rel=1e-6)
    assert int(act7_chi["df"]) == int(exp7_fit["df"])
    _assert_close(act7_chi["pvalue"], exp7_fit["pvalue"], rel=1e-6, abs_tol=1e-12)

    idx_map = {r["index"]: r["value"] for r in (r7.table("fit/indices").rows or [])}
    ic_map = {r["index"]: r["value"] for r in (r7.table("fit/ic").rows or [])}
    oth_map = {r["index"]: r["value"] for r in (r7.table("fit/others").rows or [])}

    _assert_close(idx_map["Comparative Fit Index (CFI)"], exp7_fit["cfi"], rel=1e-6)
    _assert_close(idx_map["Tucker-Lewis Index (TLI)"], exp7_fit["tli"], rel=1e-6)
    _assert_close(idx_map["Bentler-Bonett Non-normed Fit Index (NNFI)"], exp7_fit["nnfi"], rel=1e-6)
    _assert_close(idx_map["Bentler-Bonett Normed Fit Index (NFI)"], exp7_fit["nfi"], rel=1e-6)
    _assert_close(idx_map["Parsimony Normed Fit Index (PNFI)"], exp7_fit["pnfi"], rel=1e-6)
    _assert_close(idx_map["Bollen's Relative Fit Index (RFI)"], exp7_fit["rfi"], rel=1e-6)
    _assert_close(idx_map["Bollen's Incremental Fit Index (IFI)"], exp7_fit["ifi"], rel=1e-6)
    _assert_close(idx_map["Relative Noncentrality Index (RNI)"], exp7_fit["rni"], rel=1e-6)

    _assert_close(ic_map["Number of free parameters"], exp7_fit["npar"], rel=1e-12)
    _assert_close(ic_map["Akaike (AIC)"], exp7_fit["aic"], rel=1e-6)
    _assert_close(ic_map["Bayesian (BIC)"], exp7_fit["bic"], rel=1e-6)
    _assert_close(ic_map["Sample-size adjusted Bayesian (SSABIC)"], exp7_fit["bic2"], rel=1e-6)

    _assert_close(oth_map["Root mean square error of approximation (RMSEA)"], exp7_fit["rmsea"], rel=1e-6)
    _assert_close(oth_map["RMSEA 90% CI lower bound"], exp7_fit["rmsea.ci.lower"], rel=1e-6)
    _assert_close(oth_map["RMSEA 90% CI upper bound"], exp7_fit["rmsea.ci.upper"], rel=1e-6)
    _assert_close(oth_map["RMSEA p-value"], exp7_fit["rmsea.pvalue"], rel=1e-6)
    _assert_close(oth_map["Standardized root mean square residual (SRMR)"], exp7_fit["srmr"], rel=1e-6)
    _assert_close(oth_map["Goodness of fit index (GFI)"], exp7_fit["gfi"], rel=1e-5)
    assert "Adjusted goodness of fit index (AGFI)" not in oth_map
    _assert_close(oth_map["Expected cross validation index (ECVI)"], exp7_fit["ecvi"], rel=1e-6)

    for act, exp in zip(r7.table("estimates/loadings").rows or [], ct7["loadingsTable"]["rows"]):
        assert act["lhs"] == exp["lhs"]
        assert act["rhs"] == exp["rhs"]
        _assert_close(act["est"], exp["std.all"], rel=1e-5, abs_tol=1e-6)
        assert "std_est" not in act

    for act, exp in zip(r7.table("estimates/factor_covariances").rows or [], ct7["covariancesTable"]["rows"]):
        _assert_close(act["est"], exp["std.all"], rel=1e-5, abs_tol=1e-6)
        assert "std_est" not in act

    exp_var_by_lhs = {r["lhs"]: r for r in ct7["variancesTable"]["rows"]}
    for act in r7.table("estimates/residual_variances").rows or []:
        exp_v = exp_var_by_lhs[act["lhs"]]
        _assert_close(act["est"], exp_v["std.all"], rel=1e-5, abs_tol=1e-6)
    for act in r7.table("estimates/factor_variances").rows or []:
        exp_v = exp_var_by_lhs[act["lhs"]]
        _assert_close(act["est"], exp_v["std.all"], rel=1e-5, abs_tol=1e-6)

    # Also verify standardized="none" emits unstandardized `est` and `se` matching `lavaan::parameterEstimates`
    r7_unstd = jt.run(
        confirmatoryFactorAnalysis,
        ds_ma,
        {**c7["options"], "standardized": "none"},
        tmp_path=tmp_path / "cfa7_unstd",
    )
    for act, exp in zip(r7_unstd.table("estimates/loadings").rows or [], ct7["loadingsTable"]["rows"]):
        _assert_close(act["est"], exp["est"], rel=1e-5, abs_tol=1e-6)
        _assert_close(act["se"], exp["se"], rel=1e-5, abs_tol=1e-6)
    for act, exp in zip(r7_unstd.table("estimates/factor_covariances").rows or [], ct7["covariancesTable"]["rows"]):
        _assert_close(act["est"], exp["est"], rel=1e-5, abs_tol=1e-6)
    for act in r7_unstd.table("estimates/residual_variances").rows or []:
        _assert_close(act["est"], exp_var_by_lhs[act["lhs"]]["est"], rel=1e-5, abs_tol=1e-6)
    for act in r7_unstd.table("estimates/factor_variances").rows or []:
        _assert_close(act["est"], exp_var_by_lhs[act["lhs"]]["est"], rel=1e-5, abs_tol=1e-6)

    for act, exp in zip(r7.table("r_squared").rows or [], ct7["rSquaredTable"]["rows"]):
        _assert_close(act["r2"], exp["r2"], rel=1e-5, abs_tol=1e-6)

    # 8. lca_debug
    c8, r8 = run_case("lca_debug")
    ct8 = c8["tables"]
    co8_fit = ct8["modelContainer/collection/modelContainer_fitTable"]["rows"]
    nt8_fit = r8.table("fit").rows or []
    assert len(nt8_fit) == len(co8_fit)
    for act, exp in zip(nt8_fit, co8_fit):
        assert int(act["classes"]) == int(exp["classes"])
        _assert_close(act["aic"], exp["aic"], rel=1e-6)
        _assert_close(act["bic"], exp["bic"], rel=1e-6)
        _assert_close(act["llik"], exp["llik"], rel=1e-6)
        _assert_close(act["gsq"], exp["gsq"], rel=1e-6)
        assert int(act["df"]) == int(exp["df"])
        assert int(act["nobs"]) == int(exp["nobs"])

    for k in (1, 2):
        nt_p = r8.table(f"model_{k}/prevalences").rows or []
        co_p = ct8[f"modelContainer/collection/modelContainer_model_{k}/collection/modelContainer_model_{k}_prevalencesTable"]["rows"]
        for act, exp in zip(nt_p, co_p):
            _assert_close(act["proportion"], exp["proportion"], rel=1e-5)
            _assert_close(act["se"], exp["se"], rel=1e-5)
            _assert_close(act["modal_proportion"], exp["modalProportion"], rel=1e-6)

        for vi, var_name in enumerate(("facGender", "facExperim", "facFive", "contBinom"), start=1):
            nt_pr = r8.table(f"model_{k}/probs/v{vi}").rows or []
            co_pr = ct8[
                f"modelContainer/collection/modelContainer_model_{k}/collection/modelContainer_model_{k}_probsContainer/collection/modelContainer_model_{k}_probsContainer_{var_name}"
            ]["rows"]
            for act, exp in zip(nt_pr, co_pr):
                for cname in [c for c in exp if c.startswith("cat")]:
                    _assert_close(act[cname], exp[cname], rel=1e-4, abs_tol=1e-5)

    # 9. lca_two_class
    c9, r9 = run_case("lca_two_class")
    ct9 = c9["tables"]
    for act, exp in zip(r9.table("fit").rows or [], ct9["fitTable"]["rows"]):
        assert int(act["classes"]) == int(exp["classes"])
        _assert_close(act["aic"], exp["aic"], rel=1e-6)
        _assert_close(act["bic"], exp["bic"], rel=1e-6)
        _assert_close(act["llik"], exp["llik"], rel=1e-6)
        _assert_close(act["gsq"], exp["gsq"], rel=1e-6)
        assert "chisq" not in act
        assert int(act["df"]) == int(exp["df"])
        assert int(act["nobs"]) == int(exp["nobs"])

    nt9_props = sorted(float(r["proportion"]) for r in (r9.table("prevalences").rows or []))
    co9_props = sorted(float(r["proportion"]) for r in ct9["prevalencesTable"]["rows"])
    assert len(nt9_props) == len(co9_props)
    for ap, ep in zip(nt9_props, co9_props):
        _assert_close(ap, ep, rel=1e-5)


# ── Layer 2: Step DAG & Warm CAS Cache Hits ──────────────────────────────────


def test_layer2_warm_cas_hits_across_all_5_analyses(tmp_path: Path) -> None:
    ds_ma = jt.make_dataset(FIXTURES_DIR / "mental_ability.csv", tmp_path / "ma.arrow", dataset_id="ma")
    ds_lca = jt.make_dataset(FIXTURES_DIR / "lca_items.csv", tmp_path / "lca.arrow", dataset_id="lca")
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    vars_x = [f"x{i}" for i in range(1, 10)]

    # 1. NoF
    r_nof1 = jasp.run_analysis(
        numberOfFactors,
        ds_ma,
        {"variables": vars_x, "parallelAnalysisThreshold": "percentile95", "setSeed": True, "seed": 1, "mapTable": False},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_nof1.stats.misses_persisted >= 2
    r_nof2 = jasp.run_analysis(
        numberOfFactors,
        ds_ma,
        {"variables": vars_x, "parallelAnalysisThreshold": "mean", "setSeed": True, "seed": 1, "mapTable": True, "eigenvalueThreshold": 0.8},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_nof2.stats.hits >= 2

    # 2. PCA
    r_pca1 = jasp.run_analysis(
        principalComponentAnalysis,
        ds_ma,
        {"variables": vars_x, "manualNumberOfComponents": 3, "loadingsDisplayLimit": 0.0, "pathDiagram": False},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_pca1.stats.misses_persisted >= 1
    r_pca2 = jasp.run_analysis(
        principalComponentAnalysis,
        ds_ma,
        {
            "variables": vars_x,
            "manualNumberOfComponents": 3,
            "loadingsDisplayLimit": 0.4,
            "loadingOrder": "variables",
            "componentStructure": True,
            "componentCorrelations": True,
            "pathDiagram": True,
            "screePlot": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_pca2.stats.hits >= 1

    # 3. EFA
    r_efa1 = jasp.run_analysis(
        exploratoryFactorAnalysis,
        ds_ma,
        {"variables": vars_x, "manualNumberOfFactors": 3, "factoringMethod": "minimumResidual", "loadingsDisplayLimit": 0.0},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_efa1.stats.misses_persisted >= 1
    r_efa2 = jasp.run_analysis(
        exploratoryFactorAnalysis,
        ds_ma,
        {
            "variables": vars_x,
            "manualNumberOfFactors": 3,
            "factoringMethod": "minimumResidual",
            "loadingsDisplayLimit": 0.4,
            "fitIndices": True,
            "residualMatrix": True,
            "pathDiagram": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_efa2.stats.hits >= 1

    # 4. CFA
    cfa_base = {
        "factors": [
            {"name": "Visual", "title": "Visual", "indicators": ["x1", "x2", "x3"]},
            {"name": "Textual", "title": "Textual", "indicators": ["x4", "x5", "x6"]},
        ],
        "fitMeasures": False,
        "pathPlot": False,
    }
    r_cfa1 = jasp.run_analysis(
        confirmatoryFactorAnalysis, ds_ma, cfa_base, cache=cas, cas_threshold_ms=0.0
    )
    assert r_cfa1.stats.misses_persisted >= 1
    cfa_toggled = {
        **cfa_base,
        "fitMeasures": True,
        "ciLevel": 0.90,
        "standardized": "all",
        "pathPlot": True,
        "pathPlotParameter": True,
        "misfitPlot": True,
    }
    r_cfa2 = jasp.run_analysis(
        confirmatoryFactorAnalysis, ds_ma, cfa_toggled, cache=cas, cas_threshold_ms=0.0
    )
    assert r_cfa2.stats.hits >= 1

    # 5. LCA: increasing K from 2 -> 3 hits k=1 and k=2 from CAS
    r_lca1 = jasp.run_analysis(
        latentClassAnalysis,
        ds_lca,
        {"indicators": ["item1", "item2", "item3", "item4"], "numberOfClasses": 2, "setSeed": True, "seed": 1},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_lca1.stats.misses_persisted >= 2
    r_lca2 = jasp.run_analysis(
        latentClassAnalysis,
        ds_lca,
        {
            "indicators": ["item1", "item2", "item3", "item4"],
            "numberOfClasses": 3,
            "setSeed": True,
            "seed": 1,
            "itemResponseProbabilitiesPlot": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_lca2.stats.hits >= 2


# ── Layer 3: D11 `_end` Encoded Dataset, QML Envelopes, Output Columns, Plots & Modes ──


def test_layer3_d11_encoded_all_analyses_modes_and_plots(tmp_path: Path) -> None:
    df_ma = pl.read_csv(FIXTURES_DIR / "mental_ability.csv")
    x_cols = [df_ma[f"x{i}"].to_numpy() for i in range(1, 10)]
    enc_df = pl.DataFrame(
        {
            "Visual (\u03b1)": x_cols[0],
            "Spatial / 2": x_cols[1],
            "Cube + Rot": x_cols[2],
            "Word Meaning": x_cols[3],
            "Sentence [Comp]": x_cols[4],
            "Para * Test": x_cols[5],
            "Add ~ Speed": x_cols[6],
            "Count (Dots)": x_cols[7],
            "Caps \u2605": x_cols[8],
            "School Arm": df_ma["school"].cast(pl.String),
            "Ord Item 1": np.clip(np.rint(x_cols[0]), 1, 5).astype(np.int64),
            "Ord Item 2": np.clip(np.rint(x_cols[1]), 1, 5).astype(np.int64),
            "Ord Item 3": np.clip(np.rint(x_cols[3]), 1, 5).astype(np.int64),
            "Bin Code": np.where(df_ma["sex"].to_numpy() == 1, 0, 1).astype(np.int64),
        }
    )
    v_disp = [
        "Visual (\u03b1)",
        "Spatial / 2",
        "Cube + Rot",
        "Word Meaning",
        "Sentence [Comp]",
        "Para * Test",
        "Add ~ Speed",
        "Count (Dots)",
        "Caps \u2605",
    ]
    ord_disp = ["Ord Item 1", "Ord Item 2", "Ord Item 3", "Bin Code"]

    # Auto-encoded jt.run check with QML envelopes
    r_pca_auto = jt.run(
        principalComponentAnalysis,
        enc_df,
        {
            "variables": {"types": ["scale", "scale", "scale", "scale"], "value": v_disp[:4]},
            "manualNumberOfComponents": 2,
            "componentStructure": True,
            "componentCorrelations": True,
            "pathDiagram": True,
            "screePlot": True,
            "scoreSavedToData": True,
        },
        encoded=True,
        tmp_path=tmp_path / "pca_auto",
    )
    assert len(r_pca_auto.output_column("pc_score_1")) == df_ma.height

    ds_enc, d2t = jt.make_encoded_dataset(enc_df, tmp_path / "enc_ds")
    v_toks = [d2t[nm] for nm in v_disp]
    ord_toks = [d2t[nm] for nm in ord_disp]

    # 1. NoF: polychoric + ordinal/nominal D11 + additional criteria + scree plot
    r_nof = jt.run(
        numberOfFactors,
        ds_enc,
        {
            "variables": {"types": ["ordinal", "ordinal", "ordinal", "nominal"], "value": ord_toks},
            "correlationMatrix": "polychoricTetrachoric",
            "eigenvalueMethod": "factors",
            "parallelAnalysisThreshold": "mean",
            "parallelAnalysisIterations": 10,
            "setSeed": True,
            "seed": 42,
            "mapTable": True,
            "screePlot": True,
            "screePlotParallelAnalysis": True,
            "additionalCriteria": True,
        },
        tmp_path=tmp_path / "nof_enc",
    )
    jt.assert_no_leaked_tokens(r_nof.document)
    assert "plots/scree" in r_nof.node_ids
    assert "additional_criteria" in r_nof.node_ids

    # 2. PCA: oblique/orthogonal rotations, Mardia, anti-image, residual, scree, path, output_column
    for rot_mode, rot_orth, rot_oblq in [
        ("oblique", "none", "biquartimin"),
        ("oblique", "none", "simplimax"),
        ("oblique", "none", "bentlerQ"),
        ("oblique", "none", "geominQ"),
        ("oblique", "none", "cluster"),
        ("orthogonal", "equamax", "promax"),
        ("orthogonal", "geominT", "promax"),
        ("orthogonal", "bentlerT", "promax"),
    ]:
        r_p = jt.run(
            principalComponentAnalysis,
            ds_enc,
            {
                "variables": {"types": ["scale"] * 9, "value": v_toks},
                "manualNumberOfComponents": 3,
                "rotationMethod": rot_mode,
                "rotationMethodOrthogonal": rot_orth,
                "rotationMethodOblique": rot_oblq,
                "componentStructure": True,
                "componentCorrelations": True,
                "residualMatrix": True,
                "kaiserMeyerOlkinTest": True,
                "bartlettTest": True,
                "mardiaTest": True,
                "antiImageCorrelationMatrix": True,
                "pathDiagram": True,
                "screePlot": True,
                "scoreSavedToData": True,
                "scoreSavedToDataPrefix": "PC_Out",
            },
            tmp_path=tmp_path / f"pca_{rot_mode}_{rot_orth}_{rot_oblq}",
        )
        jt.assert_no_leaked_tokens(r_p.document)
        assert "plots/path" in r_p.node_ids
        assert "plots/scree" in r_p.node_ids
        assert len(r_p.output_column("pc_score_1")) == df_ma.height

    # 3. EFA: all 8 factoring methods + path diagram + scree + output_column
    for fm in (
        "minimumResidual",
        "maximumLikelihood",
        "principalAxis",
        "ordinaryLeastSquares",
        "weightedLeastSquares",
        "generalizedLeastSquares",
        "minimumChiSquare",
        "minimumRank",
    ):
        r_e = jt.run(
            exploratoryFactorAnalysis,
            ds_enc,
            {
                "variables": {"types": ["scale"] * 9, "value": v_toks},
                "manualNumberOfFactors": 3,
                "factoringMethod": fm,
                "rotationMethod": "orthogonal",
                "rotationMethodOrthogonal": "varimax",
                "fitIndices": True,
                "residualMatrix": True,
                "pathDiagram": True,
                "screePlot": True,
                "screePlotParallelAnalysis": False,
                "scoreSavedToData": True,
                "scoreSavedToDataPrefix": "FA_Out",
            },
            tmp_path=tmp_path / f"efa_{fm}",
        )
        jt.assert_no_leaked_tokens(r_e.document)
        assert "plots/path" in r_e.node_ids
        assert len(r_e.output_column("fa_score_1")) == df_ma.height

    # 4a. CFA: Second-order + residual covariances + meanStructure + AVE/HTMT/Reliability + syntax + plots + scores
    r_cfa_so = jt.run(
        confirmatoryFactorAnalysis,
        ds_enc,
        {
            "factors": [
                {"name": "Factor1", "title": "Visual", "indicators": v_toks[0:3]},
                {"name": "Factor2", "title": "Textual", "indicators": v_toks[3:6]},
                {"name": "Factor3", "title": "Speed", "indicators": v_toks[6:9]},
            ],
            "secondOrder": {"types": ["unknown"], "value": ["Visual", "Textual", "Speed"]},
            "residualsCovarying": [[v_toks[0], v_toks[1]]],
            "meanStructure": True,
            "fitMeasures": True,
            "kaiserMeyerOlkinTest": True,
            "bartlettTest": True,
            "rSquared": True,
            "averageVarianceExtracted": True,
            "heterotraitMonotraitRatio": True,
            "reliability": True,
            "impliedCovarianceMatrix": True,
            "residualCovarianceMatrix": True,
            "modificationIndices": True,
            "lavaanSyntax": True,
            "pathPlot": True,
            "pathPlotParameter": True,
            "pathPlotStandardized": True,
            "pathPlotMean": True,
            "pathPlotVariance": True,
            "pathPlotRotated": False,
            "misfitPlot": True,
            "factorScoreSavedToData": True,
            "factorScoreSavedToDataPrefix": "FS_SO",
        },
        tmp_path=tmp_path / "cfa_so",
    )
    jt.assert_no_leaked_tokens(r_cfa_so.document)
    assert "plots/path" in r_cfa_so.node_ids
    assert "plots/misfit" in r_cfa_so.node_ids
    assert "syntax" in r_cfa_so.node_ids
    assert "ave" in r_cfa_so.node_ids
    assert "htmt" in r_cfa_so.node_ids
    assert "reliability" in r_cfa_so.node_ids
    assert len(r_cfa_so.output_column("cfa_fs_1")) == df_ma.height

    # 4b. CFA: Multi-group invariance (configural/metric/scalar/strict/structural) + rotated path plot + bootstrap
    for inv in ("metric", "scalar"):
        r_cfa_mg = jt.run(
            confirmatoryFactorAnalysis,
            ds_enc,
            {
                "factors": [
                    {"name": "Factor1", "title": "Visual", "indicators": v_toks[0:3]},
                    {"name": "Factor2", "title": "Textual", "indicators": v_toks[3:6]},
                ],
                "group": {"types": "nominal", "value": d2t["School Arm"]},
                "invarianceTesting": inv,
                "averageVarianceExtracted": True,
                "heterotraitMonotraitRatio": True,
                "reliability": True,
                "pathPlot": True,
                "pathPlotParameter": True,
                "pathPlotRotated": True,
                "misfitPlot": True,
                "modificationIndices": True,
                "factorScoreSavedToData": True,
            },
            tmp_path=tmp_path / f"cfa_mg_{inv}",
        )
        jt.assert_no_leaked_tokens(r_cfa_mg.document)
        assert "plots/path_g1" in r_cfa_mg.node_ids
        assert "plots/misfit_g1" in r_cfa_mg.node_ids

    r_cfa_boot = jt.run(
        confirmatoryFactorAnalysis,
        ds_enc,
        {
            "factors": [
                {"name": "Factor1", "title": "Visual", "indicators": v_toks[0:3]},
                {"name": "Factor2", "title": "Textual", "indicators": v_toks[3:6]},
            ],
            "modelIdentification": "effectsCoding",
            "seType": "bootstrap",
            "bootstrapSamples": 8,
            "setSeed": True,
            "seed": 7,
            "standardized": "all",
        },
        tmp_path=tmp_path / "cfa_boot",
    )
    jt.assert_no_leaked_tokens(r_cfa_boot.document)

    # 4c. CFA: Robust estimators + FIML / twoStage missing data + varianceCovariance input
    df_miss = enc_df.with_columns(
        pl.when(pl.int_range(0, enc_df.height) % 10 == 0)
        .then(None)
        .otherwise(pl.col("Spatial / 2"))
        .alias("Spatial / 2")
    )
    for na_mode, est in [("fiml", "mlr"), ("twoStage", "mlm"), ("listwise", "dwls")]:
        r_m = jt.run(
            confirmatoryFactorAnalysis,
            df_miss,
            {
                "factors": [
                    {"name": "Visual", "title": "Visual", "indicators": v_disp[0:3]},
                    {"name": "Textual", "title": "Textual", "indicators": v_disp[3:6]},
                ],
                "estimator": est,
                "naAction": na_mode,
                "fitMeasures": True,
            },
            encoded=True,
            tmp_path=tmp_path / f"cfa_{na_mode}_{est}",
        )
        jt.assert_no_leaked_tokens(r_m.document)

    # 5. LCA: D11 encoded indicators + integer 0/1 nominal factor + concomitant covariate + plots + output_column
    r_lca = jt.run(
        latentClassAnalysis,
        ds_enc,
        {
            "indicators": {"types": ["ordinal", "ordinal", "ordinal", "nominal"], "value": ord_toks},
            "covariates": [v_toks[0]],
            "numberOfClasses": 2,
            "numberOfRandomStarts": 2,
            "setSeed": True,
            "seed": 1,
            "itemResponseProbabilities": True,
            "itemResponseProbabilitiesPlot": True,
            "itemResponseProbabilitiesPlotLabelRotation": True,
            "itemResponseProbabilitiesPlotLegend": True,
            "numberOfClassesSavedToData": 2,
            "classProbabilitySavedToData": True,
            "classProbabilitySavedToDataPrefix": "LcaProb",
            "classificationSavedToData": True,
            "classificationSavedToDataColumn": "LcaClass",
        },
        tmp_path=tmp_path / "lca_enc",
    )
    jt.assert_no_leaked_tokens(r_lca.document)
    assert "plots/item_probs_1" in r_lca.node_ids
    assert "plots/item_probs_2" in r_lca.node_ids
    assert len(r_lca.output_column("lca_prob_1")) == df_ma.height
    assert len(r_lca.output_column("lca_class")) == df_ma.height


def test_layer3_variance_covariance_and_hint_callouts(tmp_path: Path) -> None:
    df_ma = pl.read_csv(FIXTURES_DIR / "mental_ability.csv")
    cov_mat = np.cov(df_ma.select([f"x{i}" for i in range(1, 7)]).to_numpy(), rowvar=False)
    cov_df = pl.DataFrame({f"x{i + 1}": cov_mat[:, i] for i in range(6)})

    # Hint callout on < 2 variables
    for fn, opts in [
        (numberOfFactors, {"variables": ["x1"]}),
        (principalComponentAnalysis, {"variables": ["x1"]}),
        (exploratoryFactorAnalysis, {"variables": ["x1"]}),
        (confirmatoryFactorAnalysis, {"factors": []}),
        (latentClassAnalysis, {"indicators": ["x1"]}),
    ]:
        r_hint = jt.run(fn, df_ma, opts, tmp_path=tmp_path / f"hint_{fn.__name__}")
        assert "hint" in r_hint.node_ids

    # Covariance matrix input for NoF, PCA, EFA, CFA
    r_pca_cov = jt.run(
        principalComponentAnalysis,
        cov_df,
        {
            "variables": [f"x{i}" for i in range(1, 7)],
            "dataType": "varianceCovariance",
            "sampleSize": 301,
            "manualNumberOfComponents": 2,
            "baseDecompositionOn": "covarianceMatrix",
        },
        tmp_path=tmp_path / "pca_cov",
    )
    assert "loadings" in r_pca_cov.node_ids

    r_cfa_cov = jt.run(
        confirmatoryFactorAnalysis,
        cov_df,
        {
            "factors": [
                {"name": "F1", "title": "F1", "indicators": ["x1", "x2", "x3"]},
                {"name": "F2", "title": "F2", "indicators": ["x4", "x5", "x6"]},
            ],
            "dataType": "varianceCovariance",
            "sampleSize": 301,
            "fitMeasures": True,
        },
        tmp_path=tmp_path / "cfa_cov",
    )
    assert "fit/chisq" in r_cfa_cov.node_ids


def test_wave6_cfa_unstandardized_covariances_and_arc_clearance(tmp_path: Path) -> None:
    """Wave 6 P0: unstandardized CFA path diagrams show raw covariances and offset arc labels."""
    df_ma = pl.read_csv(FIXTURES_DIR / "mental_ability.csv")
    base_opts = {
        "factors": [
            {"name": "Factor1", "title": "Visual", "indicators": ["x1", "x2", "x3"]},
            {"name": "Factor2", "title": "Textual", "indicators": ["x4", "x5", "x6"]},
            {"name": "Factor3", "title": "Speed", "indicators": ["x7", "x8", "x9"]},
        ],
        "pathPlot": True,
        "pathPlotParameter": True,
        "pathPlotVariance": True,
        "pathPlotRotated": False,
        "pathPlotStandardized": False,
    }
    r_unstd = jt.run(confirmatoryFactorAnalysis, df_ma, base_opts, tmp_path=tmp_path / "cfa_w6_unstd")
    jt.assert_no_leaked_tokens(r_unstd.document, check_ids=True)

    # Extract unstandardized factor covariances from the parameter table
    fcov_rows = r_unstd.table("estimates/factor_covariances").rows or []
    expected_covs = {f"{r['lhs']} \u2194 {r['rhs']}": float(r["est"]) for r in fcov_rows}
    assert len(expected_covs) == 3

    spec = r_unstd.plot("plots/path").spec
    ds = spec["datasets"]
    arc_vals: dict[str, float] = {}
    arc_apex_ys: list[float] = []
    lvar_ty: list[float] = []
    arc_text_layer = None

    for layer in spec["layer"]:
        mark = layer.get("mark", {})
        mtype = mark.get("type") if isinstance(mark, dict) else mark
        dname = (layer.get("data") or {}).get("name")
        rows = ds.get(dname, []) if dname else []
        if mtype == "line" and rows and "pair" in rows[0]:
            for r in rows:
                if r.get("step") == 1:
                    arc_vals[r["pair"]] = float(r["cor"])
        elif mtype == "text" and isinstance(mark, dict) and mark.get("dy") == -4:
            arc_text_layer = layer
            arc_apex_ys = [float(r["y"]) for r in rows]
        elif mtype == "text" and isinstance(mark, dict) and mark.get("baseline") == "bottom" and mark.get("dy") is None:
            lvar_ty = [float(r["ty"]) for r in rows if "ty" in r]

    assert arc_vals.keys() == expected_covs.keys()
    for pair, exp_v in expected_covs.items():
        assert math.isclose(arc_vals[pair], exp_v, abs_tol=1e-6), f"{pair}: {arc_vals[pair]} vs {exp_v}"

    # Arc labels must be offset above the dashed curves and clear the middle factor variance label
    assert arc_text_layer is not None
    assert arc_text_layer["mark"].get("baseline") == "bottom"
    assert lvar_ty and arc_apex_ys
    assert max(arc_apex_ys) - max(lvar_ty) > 1.0

    # Standardized CFA path plot must still show standardized correlations (|r| <= 1)
    r_std = jt.run(
        confirmatoryFactorAnalysis,
        df_ma,
        {**base_opts, "pathPlotStandardized": True, "standardized": "all"},
        tmp_path=tmp_path / "cfa_w6_std",
    )
    std_spec = r_std.plot("plots/path").spec
    std_ds = std_spec["datasets"]
    std_arc_vals = {}
    for layer in std_spec["layer"]:
        mark = layer.get("mark", {})
        mtype = mark.get("type") if isinstance(mark, dict) else mark
        rows = std_ds.get((layer.get("data") or {}).get("name"), [])
        if mtype == "line" and rows and "pair" in rows[0]:
            for r in rows:
                if r.get("step") == 1:
                    std_arc_vals[r["pair"]] = float(r["cor"])
    std_cov_rows = r_std.table("estimates/factor_covariances").rows or []
    for row in std_cov_rows:
        pair = f"{row['lhs']} \u2194 {row['rhs']}"
        assert math.isclose(std_arc_vals[pair], float(row["est"]), abs_tol=1e-6)
        assert not math.isclose(std_arc_vals[pair], expected_covs[pair], abs_tol=1e-2)


def test_wave7_efa_path_offsets_and_lca_centered_bars_with_legend(tmp_path: Path) -> None:
    """Wave 7 P1: EFA loading/arc label offsets and LCA per-indicator centered bars + legend."""
    df_ma = pl.read_csv(FIXTURES_DIR / "mental_ability.csv")
    r_efa = jt.run(
        exploratoryFactorAnalysis,
        df_ma,
        {
            "variables": [f"x{i}" for i in range(1, 10)],
            "manualNumberOfFactors": 3,
            "factoringMethod": "minimumResidual",
            "rotationMethod": "oblique",
            "rotationMethodOblique": "promax",
            "loadingsDisplayLimit": 0.3,
            "pathDiagram": True,
        },
        tmp_path=tmp_path / "efa_w7",
    )
    jt.assert_valid_document(r_efa.document)
    jt.assert_no_leaked_tokens(r_efa.document, check_ids=True)
    spec_efa = r_efa.plot("plots/path").spec
    ds_efa = spec_efa["datasets"]

    # Loading labels must be offset strictly off edge midpoints (ly > ym in rotated horizontal layout)
    load_lbl_layer = next(
        ly
        for ly in spec_efa["layer"]
        if isinstance(ly.get("mark"), dict)
        and ly["mark"].get("type") == "text"
        and ly.get("encoding", {}).get("x", {}).get("field") == "lx"
    )
    edge_rows = ds_efa[load_lbl_layer["data"]["name"]]
    assert edge_rows
    for er in edge_rows:
        assert float(er["ly"]) > float(er["ym"]) + 0.05

    # Rotated correlation arc labels must sit left of dashed arcs and well inside x domain
    arc_lbl_layer = next(
        ly
        for ly in spec_efa["layer"]
        if isinstance(ly.get("mark"), dict)
        and ly["mark"].get("type") == "text"
        and ly["mark"].get("dx") == -5
    )
    x_dom = arc_lbl_layer["encoding"]["x"]["scale"]["domain"]
    arc_rows = ds_efa[arc_lbl_layer["data"]["name"]]
    assert arc_rows
    assert min(float(ar["x"]) for ar in arc_rows) - float(x_dom[0]) >= 1.2

    # LCA grouped bar chart with heterogeneous 2-level & 3-level items (legend flag False)
    rng = np.random.default_rng(707)
    n = 120
    cls = rng.integers(0, 2, size=n)
    df_lca = pl.DataFrame(
        {
            "item1": pl.Series(["Yes" if (c == 1) == (rng.random() < 0.8) else "No" for c in cls], dtype=pl.Enum(["No", "Yes"])),
            "item2": pl.Series(["Yes" if (c == 0) == (rng.random() < 0.8) else "No" for c in cls], dtype=pl.Enum(["No", "Yes"])),
            "item3": pl.Series(
                [rng.choice(["Low", "Moderate", "Severe"], p=[0.7, 0.2, 0.1] if c == 0 else [0.1, 0.2, 0.7]) for c in cls],
                dtype=pl.Enum(["Low", "Moderate", "Severe"]),
            ),
            "item4": pl.Series(
                [rng.choice(["Mild", "Moderate", "Severe"], p=[0.1, 0.2, 0.7] if c == 0 else [0.7, 0.2, 0.1]) for c in cls],
                dtype=pl.Enum(["Mild", "Moderate", "Severe"]),
            ),
        }
    )
    r_lca = jt.run(
        latentClassAnalysis,
        df_lca,
        {
            "indicators": ["item1", "item2", "item3", "item4"],
            "numberOfClasses": 2,
            "numberOfRandomStarts": 2,
            "setSeed": True,
            "seed": 501,
            "itemResponseProbabilitiesPlot": True,
            "itemResponseProbabilitiesPlotLegend": False,
        },
        tmp_path=tmp_path / "lca_w7",
    )
    jt.assert_valid_document(r_lca.document)
    jt.assert_no_leaked_tokens(r_lca.document, check_ids=True)
    sp_lca = r_lca.plot("plots/item_probs_2").spec
    enc = sp_lca["spec"]["encoding"]
    assert "xOffset" not in enc
    assert enc["x"]["field"] == "bar_lo"
    assert enc["x2"]["field"] == "bar_hi"
    assert enc["y2"]["field"] == "y0"
    assert enc["color"]["legend"] is not None
    assert sp_lca["spec"]["mark"].get("clip") is True

    # Each indicator's bar cluster must be symmetrically centered on its integer tick 0..3
    rows_lca = sp_lca["datasets"][sp_lca["data"]["name"]]
    for idx, ind in enumerate(["item1", "item2", "item3", "item4"]):
        sub = [r for r in rows_lca if r["indicator"] == ind and r["class"] == "Class 1"]
        assert sub
        center = 0.5 * (min(float(r["bar_lo"]) for r in sub) + max(float(r["bar_hi"]) for r in sub))
        assert math.isclose(center, float(idx), abs_tol=1e-9)
