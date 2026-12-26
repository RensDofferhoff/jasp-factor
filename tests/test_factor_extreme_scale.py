"""Regression tests for extreme-scale invariance in jasp-factor (PCA, EFA, CFA, Number of Factors)."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_factor


def _make_extreme_factor_df() -> pl.DataFrame:
    rng = np.random.default_rng(404)
    n = 80
    f = rng.normal(size=n)
    x1 = 0.8 * f + rng.normal(scale=0.6, size=n)
    x2 = 0.7 * f + rng.normal(scale=0.7, size=n)
    x3 = 0.9 * f + rng.normal(scale=0.5, size=n)
    return pl.DataFrame(
        {
            "x1": x1.tolist(),
            "x2": x2.tolist(),
            "x3": x3.tolist(),
            "x1_1e200": (x1 * 1e200).tolist(),
            "x2_1e200": (x2 * 1e200).tolist(),
            "x3_1e200": (x3 * 1e200).tolist(),
            "x1_1e_200": (x1 * 1e-200).tolist(),
            "x2_1e_200": (x2 * 1e-200).tolist(),
            "x3_1e_200": (x3 * 1e-200).tolist(),
            "x1_mix": (x1 * 1e-12).tolist(),
            "x2_mix": (x2 * 1e6).tolist(),
            "x3_mix": x3.tolist(),
        }
    )


def test_factor_nof_pca_efa_cfa_scale_invariance(tmp_path: Path) -> None:
    df = _make_extreme_factor_df()
    ds = jt.make_dataset(df, tmp_path / "fac_ext.manifest.json")

    base_vars = ["x1", "x2", "x3"]
    ext_sets = [
        (["x1_1e200", "x2_1e200", "x3_1e200"], 1e200),
        (["x1_1e_200", "x2_1e_200", "x3_1e_200"], 1e-200),
    ]

    # Number of Factors
    nof_fn = jasp_factor.MODULE.analyses["numberOfFactors"]
    for vs, _ in ext_sets:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", RuntimeWarning)
            res = jt.run(nof_fn, ds, {"variables": vs, "parallelAnalysisIterations": 15, "setSeed": True, "seed": 1}, record_stream=False)
        assert not [w for w in wlist if "jasp_factor" in (w.filename or "")]
        jt.assert_valid_document(res.document)

    # PCA & EFA (including KMO, Bartlett, Mardia multivariate normality)
    for ana_name, count_opts in [
        ("principalComponentAnalysis", {"componentCountMethod": "manual", "manualNumberOfComponents": 1}),
        ("exploratoryFactorAnalysis", {"factorCountMethod": "manual", "manualNumberOfFactors": 1}),
    ]:
        fn = jasp_factor.MODULE.analyses[ana_name]
        opts = {**count_opts, "kaiserMeyerOlkinTest": True, "bartlettTest": True, "mardiaTest": True}
        r_base = jt.run(fn, ds, {"variables": base_vars, **opts}, record_stream=False)
        kmo_base = float(r_base.table("assumptions/kmo").rows[0]["msa"])
        for vs, _ in ext_sets:
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always", RuntimeWarning)
                res = jt.run(fn, ds, {"variables": vs, **opts}, record_stream=False)
            assert not [w for w in wlist if "jasp_factor" in (w.filename or "")]
            jt.assert_valid_document(res.document)
            assert math.isclose(float(res.table("assumptions/kmo").rows[0]["msa"]), kmo_base, rel_tol=1e-10)

    # CFA (1e200, 1e-200, and mixed extreme dynamic range 1e-12..1e6)
    cfa_fn = jasp_factor.MODULE.analyses["confirmatoryFactorAnalysis"]
    cfa_base = jt.run(
        cfa_fn,
        ds,
        {"factors": [{"name": "F1", "title": "F1", "indicators": base_vars}], "fitMeasures": True, "kaiserMeyerOlkinTest": True, "bartlettTest": True},
        record_stream=False,
    )
    chi_base = float(cfa_base.table("fit/chisq").rows[0]["chisq"])
    for vs in (["x1_1e200", "x2_1e200", "x3_1e200"], ["x1_1e_200", "x2_1e_200", "x3_1e_200"], ["x1_mix", "x2_mix", "x3_mix"]):
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", RuntimeWarning)
            res_cfa = jt.run(
                cfa_fn,
                ds,
                {"factors": [{"name": "F1", "title": "F1", "indicators": vs}], "fitMeasures": True, "kaiserMeyerOlkinTest": True, "bartlettTest": True},
                record_stream=False,
            )
        assert not [w for w in wlist if "jasp_factor" in (w.filename or "")]
        jt.assert_valid_document(res_cfa.document)
        assert math.isclose(float(res_cfa.table("fit/chisq").rows[0]["chisq"]), chi_base, rel_tol=1e-4, abs_tol=1e-4)
