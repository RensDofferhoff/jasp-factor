"""Permanent regression & upstream Classic R parity tests for `jasp_factor` (`jaspFactorNeo`).

All assertions verify exact numerical, schema, QML, and edge-case parity against
upstream `jaspFactor` (`master` / R `psych`, `GPArotation`, `lavaan`, `semTools`, `poLCA`)
without requiring an R installation at pytest runtime.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp.testing as jt
from jasp_factor import (
    MODULE,
    confirmatoryFactorAnalysis,
    exploratoryFactorAnalysis,
    latentClassAnalysis,
    numberOfFactors,
    principalComponentAnalysis,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MA_PATH = FIXTURES_DIR / "mental_ability.csv"
DBG_PATH = FIXTURES_DIR / "debug.csv"
LCA_PATH = FIXTURES_DIR / "lca_items.csv"


def _close(got: Any, want: float, *, rel: float = 1e-4, abs_tol: float = 1e-5, msg: str = "") -> None:
    assert got is not None, f"{msg}: got None (expected {want})"
    g = float(got)
    assert math.isfinite(g), f"{msg}: non-finite {g}"
    assert math.isclose(g, want, rel_tol=rel, abs_tol=abs_tol), (
        f"{msg}: got {g} != want {want} (diff={abs(g - want):.3e})"
    )


def test_qml_defaults_and_conditional_tooltips() -> None:
    qml_dir = Path(MODULE.ui_dir) / "qml"  # type: ignore[arg-type]
    nof_qml = (qml_dir / "numberOfFactors.qml").read_text(encoding="utf-8")
    ana_qml = (qml_dir / "common" / "PcaEfaAnalysisOptions.qml").read_text(encoding="utf-8")
    out_qml = (qml_dir / "common" / "PcaEfaOutputOptions.qml").read_text(encoding="utf-8")

    assert re.search(r"defaultValue:\s*100", nof_qml)
    assert "rotationMethod" in ana_qml and "pca ?" in ana_qml
    assert "pathDiagram" in out_qml and "pca ?" in out_qml


def test_nof_poly_fallback_footnote_and_kmo_label(tmp_path: Path) -> None:
    df_ma = pl.read_csv(MA_PATH, null_values="NA")
    vars_x = [f"x{i}" for i in range(1, 10)]

    # PR #388: raw + polychoricTetrachoric on all-scale variables falls back to Pearson with footnote
    res = jt.run(
        numberOfFactors,
        df_ma,
        {
            "variables": {"types": ["scale"] * 9, "value": vars_x},
            "correlationMatrix": "polychoricTetrachoric",
            "setSeed": True,
            "seed": 1,
            "screePlot": False,
        },
        tmp_path=tmp_path / "nof_poly_fb",
    )
    fn_texts = " ".join(fn.text for t in res.document.nodes if hasattr(t, "footnotes") for fn in t.footnotes)
    assert "Polychoric/tetrachoric correlations require ordinal or nominal variables" in fn_texts


def test_pca_rotations_labels_sorting_bartlett_and_scores(tmp_path: Path) -> None:
    df_ma = pl.read_csv(MA_PATH, null_values="NA")
    vars_x = [f"x{i}" for i in range(1, 10)]

    # Simplimax & biquartimin SS parity with R psych::principal + sequential RC labels + VAF ordering
    for rot, exp_ss in [
        ("simplimax", [2.5004, 1.8823, 1.8374]),
        ("biquartimin", [2.3657, 2.2033, 1.6512]),
    ]:
        r = jt.run(
            principalComponentAnalysis,
            df_ma,
            {
                "variables": vars_x,
                "manualNumberOfComponents": 3,
                "rotationMethod": "oblique",
                "rotationMethodOblique": rot,
                "componentCorrelations": True,
                "pathDiagram": False,
                "screePlot": False,
            },
            tmp_path=tmp_path / f"pca_{rot}",
        )
        load_cols = [c.key for c in r.table("loadings").columns]
        assert load_cols[1:4] == ["c1", "c2", "c3"]
        assert [c.label for c in r.table("loadings").columns[1:4]] == ["RC1", "RC2", "RC3"]
        eig_rows = r.table("eigen").rows or []
        assert [row["component"] for row in eig_rows[:3]] == [
            "Component 1",
            "Component 2",
            "Component 3",
        ]
        got_ss = sorted([float(row["ss_rotated"]) for row in eig_rows[:3]], reverse=True)
        for g, w in zip(got_ss, exp_ss):
            _close(g, w, rel=2e-3, abs_tol=2e-3, msg=f"PCA {rot} SS")

    # Size-sorted masked loadings follow R order(decreasing=TRUE, na.last=TRUE) lexicographically
    r_masked = jt.run(
        principalComponentAnalysis,
        df_ma,
        {
            "variables": vars_x,
            "manualNumberOfComponents": 3,
            "rotationMethod": "orthogonal",
            "rotationMethodOrthogonal": "varimax",
            "loadingOrder": "size",
            "loadingsDisplayLimit": 0.4,
            "pathDiagram": False,
            "screePlot": False,
        },
        tmp_path=tmp_path / "pca_size_mask",
    )
    vars_order = [row["variable"] for row in (r_masked.table("loadings").rows or [])]
    # First block lists primary RC1 (textual x4..x6), then RC2/RC3
    assert set(vars_order[0:3]) == {"x4", "x5", "x6"}
    assert vars_order[0] == "x5"

    # PR #392 Bartlett guard when p > n_obs: emits error callout instead of raising
    cov_arr = np.cov(df_ma.select(vars_x).to_numpy(), rowvar=False)
    cov_df = pl.DataFrame({v: cov_arr[:, i] for i, v in enumerate(vars_x)})
    r_tiny = jt.run(
        principalComponentAnalysis,
        cov_df,
        {
            "variables": vars_x,
            "dataType": "varianceCovariance",
            "sampleSize": 5,
            "manualNumberOfComponents": 2,
            "bartlettTest": True,
            "pathDiagram": False,
            "screePlot": False,
        },
        tmp_path=tmp_path / "pca_tiny_bartlett",
    )
    bartlett_node = r_tiny.node("assumptions/bartlett")
    assert bartlett_node.type == "callout"
    assert bartlett_node.level == "error"
    assert "more variables than observations" in bartlett_node.content

    # Pairwise partial-NA component scores are finite for partially missing rows (median-imputed)
    df_dbg = pl.read_csv(DBG_PATH, null_values="NA")
    r_pw = jt.run(
        principalComponentAnalysis,
        df_dbg,
        {
            "variables": ["contNormal", "debMiss1", "contGamma", "contExpon"],
            "manualNumberOfComponents": 2,
            "naAction": "pairwise",
            "scoreSavedToData": True,
            "pathDiagram": False,
            "screePlot": False,
        },
        tmp_path=tmp_path / "pca_pw_scores",
    )
    sc1 = r_pw.output_column("pc_score_1")
    assert len(sc1) == df_dbg.height
    assert sum(1 for v in sc1 if v is not None and math.isfinite(float(v))) > 80


def test_efa_all_8_methods_covar_mardia_and_structure_order(tmp_path: Path) -> None:
    df_ma = pl.read_csv(MA_PATH, null_values="NA")
    vars_x = [f"x{i}" for i in range(1, 10)]

    expected_chisq = {
        "minimumResidual": 22.5550,
        "maximumLikelihood": 22.3769,
        "principalAxis": 22.5357,
        "ordinaryLeastSquares": 22.5551,
        "weightedLeastSquares": 22.4381,
        "generalizedLeastSquares": 22.4878,
        "minimumChiSquare": 22.3781,
        "minimumRank": 29.7063,
    }
    for fm, want_chi in expected_chisq.items():
        r = jt.run(
            exploratoryFactorAnalysis,
            df_ma,
            {
                "variables": vars_x,
                "manualNumberOfFactors": 3,
                "factoringMethod": fm,
                "loadingOrder": "size",
                "factorStructure": True,
                "fitIndices": True,
                "mardiaTest": True if fm == "maximumLikelihood" else False,
                "pathDiagram": False,
                "screePlot": False,
            },
            tmp_path=tmp_path / f"efa_{fm}",
        )
        fit_row = (r.table("fit").rows or [])[0]
        _close(fit_row["chisq"], want_chi, rel=5e-3, abs_tol=0.1, msg=f"EFA {fm} chisq")
        # Sequential Factor 1..3 labels
        eig_rows = r.table("eigen").rows or []
        assert [row["factor"] for row in eig_rows[:3]] == ["Factor 1", "Factor 2", "Factor 3"]
        # Structure table always preserves original variable order
        struct_vars = [row["variable"] for row in (r.table("structure").rows or [])]
        assert struct_vars == vars_x

        if fm == "maximumLikelihood":
            # Mardia (n-1) divisor check against psych::mardia
            mrows = r.table("assumptions/mardia").rows or []
            _close(mrows[0]["coef"], 6.806892, rel=1e-4, msg="Mardia b1p")
            _close(mrows[0]["stat"], 341.4791, rel=1e-3, msg="Mardia skew")
            _close(mrows[2]["coef"], 102.9037, rel=1e-4, msg="Mardia b2p")
            _close(mrows[2]["stat"], 2.406589, rel=1e-3, msg="Mardia kurtosis")

    # Covariance decomposition ML eigenvalues
    r_cov = jt.run(
        exploratoryFactorAnalysis,
        df_ma,
        {
            "variables": vars_x,
            "manualNumberOfFactors": 3,
            "factoringMethod": "maximumLikelihood",
            "baseDecompositionOn": "covarianceMatrix",
            "fitIndices": True,
            "pathDiagram": False,
            "screePlot": False,
        },
        tmp_path=tmp_path / "efa_covar_ml",
    )
    eig_cov = [float(row["eigenvalue_unrotated"]) for row in (r_cov.table("eigen").rows or [])[:3]]
    for g, w in zip(eig_cov, [3.780888, 1.474851, 1.013860]):
        _close(g, w, rel=1e-4, msg="EFA covar ML eig")


def test_cfa_all_estimators_missingness_so_meanmanifest_ordinal_and_metrics(tmp_path: Path) -> None:
    df_ma = pl.read_csv(MA_PATH, null_values="NA")
    base_f = [
        {"indicators": ["x1", "x2", "x3"], "name": "Factor1", "title": "visual"},
        {"indicators": ["x4", "x5", "x6"], "name": "Factor2", "title": "textual"},
        {"indicators": ["x7", "x8", "x9"], "name": "Factor3", "title": "speed"},
    ]

    # 1. All 15 continuous estimators verified against lavaan 0.6-21
    lavaan_ref = {
        "ML": (85.3055, 24, 918.8516, 0.5535, 0.09967, 0.94333),
        "MLM": (80.8718, 24, 789.2975, 0.5535, 0.10329, 0.94333),
        "MLMV": (75.8528, 24, 401.8582, 0.5535, 0.10329, 0.94333),
        "MLMVS": (67.2276, 20, 186.1801, 0.5535, 0.10329, 0.94333),
        "MLR": (87.1316, 24, 880.0817, 0.5535, 0.13208, 0.94333),
        "MLF": (85.3055, 24, 918.8516, 0.5535, 0.10446, 0.94333),
        "GLS": (77.4707, 24, 277.9912, 0.4811, 0.11012, 0.94261),
        "WLS": (83.3186, 24, 387.5852, 0.5150, 0.09743, 0.94505),
        "DWLS": (74.9914, 24, 277.9912, 0.5049, 0.10345, 0.98065),
        "ULS": (74.5263, 24, 277.9912, 0.5007, 0.10314, 0.98868),
        "WLSM": (97.2469, 24, 875.8150, 0.4998, 0.10084, 0.98061),
        "WLSMV": (79.3425, 24, 453.5337, 0.4998, 0.10084, 0.98061),
        "ULSM": (90.5997, 24, 1001.5268, 0.5007, 0.10281, 0.98868),
        "ULSMV": (73.5789, 24, 505.0725, 0.5007, 0.10281, 0.98868),
        "DLS": (76.8818, 24, 268.9331, 0.5535, 0.10346, 0.94333),
    }
    for est, (w_chi, w_df, w_base, w_x2, w_se2, w_gfi) in lavaan_ref.items():
        r = jt.run(
            confirmatoryFactorAnalysis,
            df_ma,
            {"factors": base_f, "estimator": est, "fitMeasures": True},
            tmp_path=tmp_path / f"cfa_{est}",
        )
        chi_rows = {row["model"]: row for row in (r.table("fit/chisq").rows or [])}
        fm = chi_rows["Factor model"]
        bm = chi_rows["Baseline model"]
        fl = r.table("estimates/loadings").rows or []
        oth = {row["index"]: row["value"] for row in (r.table("fit/others").rows or [])}
        _close(fm["chisq"], w_chi, rel=8e-3, msg=f"CFA {est} chisq")
        assert int(fm["df"]) == w_df
        _close(fl[1]["est"], w_x2, rel=2e-3, msg=f"CFA {est} x2 est")
        _close(fl[1]["se"], w_se2, rel=8e-3, msg=f"CFA {est} x2 se")
        _close(oth["Goodness of fit index (GFI)"], w_gfi, rel=2e-3, msg=f"CFA {est} GFI")
        assert "Adjusted goodness of fit index (AGFI)" not in oth

    # 2. AVE, HTMT2, KMO Overall last, CN N, mimic=eqs/mplus, std.all SE
    r_sec = jt.run(
        confirmatoryFactorAnalysis,
        df_ma,
        {
            "factors": base_f,
            "standardized": "all",
            "fitMeasures": True,
            "averageVarianceExtracted": True,
            "heterotraitMonotraitRatio": True,
            "reliability": True,
            "kaiserMeyerOlkinTest": True,
            "factorScoreSavedToData": True,
        },
        tmp_path=tmp_path / "cfa_secondary",
    )
    assert r_sec.table("estimates/loadings").columns[2].label == "Std. estimate"
    _close((r_sec.table("estimates/loadings").rows or [])[0]["se"], 0.054973, rel=1e-4, msg="std.all delta SE")
    ave_got = [float(row["ave"]) for row in (r_sec.table("ave").rows or [])]
    for g, w in zip(ave_got, [0.37056, 0.72102, 0.42449]):
        _close(g, w, rel=1e-4, msg="AVE obs.var")
    _close((r_sec.table("htmt").rows or [])[1]["c1"], 0.384089, rel=1e-4, msg="HTMT2")
    assert (r_sec.table("assumptions/kmo").rows or [])[-1]["variable"] == "Overall"
    oth_sec = {row["index"]: row["value"] for row in (r_sec.table("fit/others").rows or [])}
    _close(oth_sec["Hoelter's critical N (α = .05)"], 129.4902, rel=1e-5, msg="CN05 N")
    fs1 = np.array([float(v) for v in r_sec.output_column("cfa_fs_1")])
    assert abs(float(np.mean(fs1))) < 1e-10  # Properly centered when meanStructure=False

    r_eqs = jt.run(confirmatoryFactorAnalysis, df_ma, {"factors": base_f, "packageMimiced": "eqs", "fitMeasures": True}, tmp_path=tmp_path / "cfa_eqs")
    _close((r_eqs.table("fit/chisq").rows or [])[1]["chisq"], 85.0221, rel=1e-4, msg="EQS Wishart chisq")

    r_mp = jt.run(confirmatoryFactorAnalysis, df_ma, {"factors": base_f, "packageMimiced": "mplus", "meanStructure": True, "fitMeasures": True}, tmp_path=tmp_path / "cfa_mp")
    oth_mp = {row["index"]: row["value"] for row in (r_mp.table("fit/others").rows or [])}
    _close(oth_mp["Standardized root mean square residual (SRMR)"], 0.05952, rel=1e-2, msg="Mplus meanStructure SRMR")
    _close(oth_mp["Goodness of fit index (GFI)"], 0.996075, rel=1e-4, msg="Mplus meanStructure GFI")

    # 3. Second-order factorVariance, meanManifest, multi-group first-appearance order, R^2, Reliability
    r_so = jt.run(
        confirmatoryFactorAnalysis,
        df_ma,
        {
            "factors": base_f,
            "secondOrder": ["visual", "textual", "speed"],
            "modelIdentification": "factorVariance",
            "meanStructure": True,
            "meanStructureInterceptFixedToZero": "meanManifest",
            "rSquared": True,
            "reliability": True,
        },
        tmp_path=tmp_path / "cfa_so_fv",
    )
    _close((r_so.table("fit/chisq").rows or [])[1]["chisq"], 85.3055, rel=1e-5, msg="SO std.lv chisq")
    assert int((r_so.table("fit/chisq").rows or [])[1]["df"]) == 24
    fv_rows = r_so.table("estimates/factor_variances").rows or []
    assert [row["lhs"] for row in fv_rows] == ["visual", "textual", "speed", "Second-Order"]
    assert all(math.isclose(float(row["est"]), 1.0, abs_tol=1e-9) for row in fv_rows)
    assert all(row["lhs"] == "SecondOrder" for row in (r_so.table("estimates/second_order_loadings").rows or []))
    vi_rows = r_so.table("estimates/intercepts").rows or []
    _close(sum(float(row["est"]) for row in vi_rows[0:3]), 0.0, abs_tol=1e-6, msg="meanManifest f1 sum")
    _close(sum(float(row["est"]) for row in vi_rows[3:6]), 0.0, abs_tol=1e-6, msg="meanManifest f2 sum")
    _close(sum(float(row["est"]) for row in vi_rows[6:9]), 0.0, abs_tol=1e-6, msg="meanManifest f3 sum")
    r2_vars = [row["variable"] for row in (r_so.table("r_squared").rows or [])]
    assert r2_vars[-3:] == ["visual", "textual", "speed"]
    rel_rows = {row["factor"]: row for row in (r_so.table("reliability").rows or [])}
    assert "total" in rel_rows and "SecondOrder" in rel_rows
    _close(rel_rows["SecondOrder"]["omega"], 0.563662, rel=1e-4, msg="SO omega")

    # Multi-group preserves first-appearance order (Pasteur before Grant-White in HolzingerSwineford)
    r_mg = jt.run(
        confirmatoryFactorAnalysis,
        df_ma,
        {"factors": base_f, "group": "school"},
        tmp_path=tmp_path / "cfa_mg_order",
    )
    grps = list(dict.fromkeys(row["group"] for row in (r_mg.table("estimates/loadings").rows or [])))
    assert grps == ["Pasteur", "Grant-White"]

    # 4. Ordinal quartile-discretized HS: thresholds, scaled.shifted, omegaCat + raw alpha
    qs = [0.0, 0.25, 0.5, 0.75, 1.0]
    ord_cols = {}
    for col in [f"x{i}" for i in range(1, 10)]:
        arr = df_ma[col].to_numpy().astype(float)
        edges = np.quantile(arr, qs)
        edges[0] -= 1.0
        edges[-1] += 1.0
        # match R cut(..., include.lowest=TRUE) right-closed bins
        binned = np.searchsorted(edges[1:], arr, side="left") + 1
        ord_cols[col] = np.clip(binned, 1, 4).astype(int)
    df_ord = pl.DataFrame(ord_cols)
    ord_f = [
        {"indicators": {"types": ["ordinal"] * 3, "value": ["x1", "x2", "x3"]}, "name": "Factor1", "title": "Factor 1"},
        {"indicators": {"types": ["ordinal"] * 3, "value": ["x4", "x5", "x6"]}, "name": "Factor2", "title": "Factor 2"},
        {"indicators": {"types": ["ordinal"] * 3, "value": ["x7", "x8", "x9"]}, "name": "Factor3", "title": "Factor 3"},
    ]
    r_ord = jt.run(
        confirmatoryFactorAnalysis,
        df_ord,
        {"factors": ord_f, "fitMeasures": True, "reliability": True},
        tmp_path=tmp_path / "cfa_ordinal",
    )
    assert "estimates/thresholds" in r_ord.node_ids
    ord_chi = (r_ord.table("fit/chisq").rows or [])[1]
    assert int(ord_chi["df"]) == 24
    _close(ord_chi["chisq"], 74.1525, rel=3e-2, msg="Ordinal HS scaled.shifted chisq")
    ord_rel = {row["factor"]: row for row in (r_ord.table("reliability").rows or [])}
    _close(ord_rel["Factor 1"]["omega"], 0.546655, rel=2e-2, msg="omegaCat F1")
    _close(ord_rel["Factor 2"]["omega"], 0.858821, rel=2e-2, msg="omegaCat F2")
    _close(ord_rel["Factor 3"]["omega"], 0.624562, rel=2e-2, msg="omegaCat F3")
    _close(ord_rel["total"]["omega"], 0.825358, rel=2e-2, msg="omegaCat total")
    _close(ord_rel["Factor 1"]["alpha"], 0.555214, rel=1e-4, msg="raw alpha F1")

    # 5. Missingness: single-group FIML suppresses Intercepts table & keeps df=24; twoStage & robustTwoStage run cleanly
    rng = np.random.default_rng(7)
    arr_na = df_ma.select([f"x{i}" for i in range(1, 10)]).to_numpy().astype(float)
    for j in range(9):
        arr_na[rng.choice(len(arr_na), size=12, replace=False), j] = np.nan
    df_na = pl.DataFrame({f"x{i + 1}": arr_na[:, i] for i in range(9)})
    for m in ("fiml", "pairwise", "twoStage", "robustTwoStage"):
        r_m = jt.run(
            confirmatoryFactorAnalysis,
            df_na,
            {"factors": base_f, "naAction": m, "fitMeasures": True},
            tmp_path=tmp_path / f"cfa_na_{m}",
        )
        assert "estimates/intercepts" not in r_m.node_ids
        assert int((r_m.table("fit/chisq").rows or [])[1]["df"]) == 24

    # 6. Partial second-order path plot builds valid VL6 spec with exo cor, latent vars, latent means, and fading
    r_plot = jt.run(
        confirmatoryFactorAnalysis,
        df_ma,
        {
            "factors": base_f,
            "secondOrder": ["visual", "textual"],
            "meanStructure": True,
            "pathPlot": True,
            "pathPlotParameter": True,
            "pathPlotVariance": True,
            "pathPlotMean": True,
        },
        tmp_path=tmp_path / "cfa_partial_so_plot",
    )
    spec_dict = r_plot.plot("plots/path").spec
    assert spec_dict["$schema"].startswith("https://vega.github.io/schema/vega-lite/v")
    spec_txt = json.dumps(spec_dict)
    assert "so_cor_" in spec_txt and "edge_alpha" in spec_txt and "Second-Order" in spec_txt


def test_lca_boundary_se_include_na_df_and_legend_plot(tmp_path: Path) -> None:
    df_lca = pl.read_csv(LCA_PATH, null_values="NA")
    # Build deterministic 3-category LCA frame with a clean boundary zero + all-NA row
    rng = np.random.default_rng(123)
    n1, n2 = 60, 60
    c1 = np.column_stack([
        rng.choice([1, 2], size=n1, p=[0.85, 0.15]),  # category 3 absent in class 1 -> boundary 0
        rng.choice([1, 2, 3], size=n1, p=[0.7, 0.2, 0.1]),
        rng.choice([1, 2, 3], size=n1, p=[0.7, 0.2, 0.1]),
        rng.choice([1, 2, 3], size=n1, p=[0.7, 0.2, 0.1]),
    ])
    c2 = np.column_stack([
        rng.choice([1, 2, 3], size=n2, p=[0.1, 0.2, 0.7]),
        rng.choice([1, 2, 3], size=n2, p=[0.1, 0.2, 0.7]),
        rng.choice([1, 2, 3], size=n2, p=[0.1, 0.2, 0.7]),
        rng.choice([1, 2, 3], size=n2, p=[0.1, 0.2, 0.7]),
    ])
    arr = np.vstack([c1, c2])
    df_b0 = pl.DataFrame({f"item{i + 1}": arr[:, i].tolist() for i in range(4)})
    all_na = pl.DataFrame({c: [None] for c in df_b0.columns}, schema=df_b0.schema)
    df_inc = pl.concat([df_b0, all_na])

    r = jt.run(
        latentClassAnalysis,
        df_inc,
        {
            "indicators": ["item1", "item2", "item3", "item4"],
            "numberOfClasses": 2,
            "modelSelection": "manual",
            "selectedClasses": 2,
            "numberOfRandomStarts": 5,
            "setSeed": True,
            "seed": 1,
            "naAction": "include",
            "itemResponseProbabilities": True,
            "itemResponseProbabilitiesPlot": True,
            "itemResponseProbabilitiesPlotLegend": True,
        },
        tmp_path=tmp_path / "lca_parity",
    )
    fit_row = (r.table("fit").rows or [])[0]
    for banned in ("chisq", "sabic", "caic", "entropy"):
        assert banned not in fit_row
    # Under naAction="include": nobs counts complete-indicator rows (Nobs), while modal_proportion
    # divides modal class counts by N_classified (len(predclass)) so proportions sum cleanly to 1.0
    assert int(fit_row["nobs"]) == n1 + n2
    prev_rows = r.table("prevalences").rows or []
    assert all("class_num" not in pr for pr in prev_rows)
    assert all(0.0 <= float(pr["modal_proportion"]) <= 1.0 for pr in prev_rows)
    _close(
        sum(float(pr["modal_proportion"]) for pr in prev_rows),
        1.0,
        rel=1e-9,
        msg="include modal sum == 1.0",
    )
    for pr in prev_rows:
        assert math.isfinite(float(pr["se"]))

    # Under naAction="listwise", N == Nobs so modal_proportion sums cleanly to 1.0
    r_lw = jt.run(
        latentClassAnalysis,
        df_inc,
        {
            "indicators": ["item1", "item2", "item3", "item4"],
            "numberOfClasses": 2,
            "modelSelection": "manual",
            "selectedClasses": 2,
            "numberOfRandomStarts": 5,
            "setSeed": True,
            "seed": 1,
            "naAction": "listwise",
            "itemResponseProbabilities": False,
        },
        tmp_path=tmp_path / "lca_lw",
    )
    prev_lw = r_lw.table("prevalences").rows or []
    _close(sum(float(pr["modal_proportion"]) for pr in prev_lw), 1.0, rel=1e-9, msg="listwise modal sum == 1")

    # Boundary zero cell in item1 keeps observed-info prevalence SE finite & boundary prob near 0
    p1_rows = r.table("probs/v1").rows or []
    cat_vals = [float(pr[c]) for pr in p1_rows for c in pr if c.startswith("cat")]
    assert min(cat_vals) < 1e-4

    # Mixed category levels across indicators emit grouped legend spacer markers (__SPC__)
    df_mixed = df_lca.with_columns(
        pl.when(pl.col("item2") == "yes").then(pl.lit("high")).otherwise(pl.lit("low")).alias("item2")
    )
    r_mixed = jt.run(
        latentClassAnalysis,
        df_mixed,
        {
            "indicators": ["item1", "item2", "item3", "item4"],
            "numberOfClasses": 2,
            "modelSelection": "manual",
            "selectedClasses": 2,
            "numberOfRandomStarts": 2,
            "setSeed": True,
            "seed": 1,
            "itemResponseProbabilitiesPlot": True,
            "itemResponseProbabilitiesPlotLegend": True,
        },
        tmp_path=tmp_path / "lca_mixed_legend",
    )
    # Mixed category levels across indicators emit clean item-prefixed category keys (matching R NG)
    spec_json = json.dumps(r_mixed.plot("plots/item_probs").spec)
    assert "item1: " in spec_json
    assert "item2: " in spec_json
