"""Targeted CAS step-caching boundary unit tests for `jasp-factor`."""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_factor import (
    _common as fc_mod,
    confirmatory_factor_analysis as cfa_mod,
    confirmatoryFactorAnalysis,
    exploratoryFactorAnalysis,
    latent_class_analysis as lca_mod,
    latentClassAnalysis,
    principalComponentAnalysis,
)


def _factor_df() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    n = 90
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    return pl.DataFrame(
        {
            "x1": 0.8 * f1 + rng.normal(scale=0.5, size=n),
            "x2": 0.8 * f1 + rng.normal(scale=0.5, size=n),
            "x3": 0.8 * f1 + rng.normal(scale=0.5, size=n),
            "y1": 0.8 * f2 + rng.normal(scale=0.5, size=n),
            "y2": 0.8 * f2 + rng.normal(scale=0.5, size=n),
            "y3": 0.8 * f2 + rng.normal(scale=0.5, size=n),
            "g": np.where(np.arange(n) < 45, "G1", "G2"),
        }
    )


def _lca_df() -> pl.DataFrame:
    rng = np.random.default_rng(13)
    n = 80
    cls = rng.integers(0, 2, size=n)
    return pl.DataFrame(
        {
            f"i{j}": np.where(rng.random(n) < np.where(cls == 0, 0.8, 0.2), "yes", "no")
            for j in range(1, 5)
        }
    )


def test_factor_step_signatures_and_cache_policies() -> None:
    assert "disp_names" not in inspect.signature(fc_mod.step_poly_cor).parameters
    assert "group_labels" not in inspect.signature(cfa_mod._step_cfa_fit).parameters
    for p in ("bootstrap_samples", "standardized", "ci_level", "set_seed", "seed"):
        assert p not in inspect.signature(cfa_mod._step_cfa_fit).parameters
    assert fc_mod._step_parallel_analysis_cached.__jasp_step_policy__ == "always"
    assert lca_mod._step_lca_fit_k.__jasp_step_policy__ == "always"
    assert cfa_mod._step_cfa_bootstrap_cached.__jasp_step_policy__ == "always"


def test_poly_cor_formats_display_names_outside_step() -> None:
    # Constant ordinal column forces failure and exercises display-name formatting outside step_poly_cor
    X = np.column_stack([np.ones(20), np.tile([1.0, 2.0, 3.0, 4.0], 5)])
    with pytest.raises(ValueError, match="My Item A"):
        fc_mod.compute_poly_cor(X, ("ordinal", "ordinal"), ("My Item A", "My Item B"))


def test_parallel_analysis_unseeded_bypasses_cas_and_seeded_hits(tmp_path: Path) -> None:
    df = _factor_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    opts_u = {
        "variables": ["x1", "x2", "x3", "y1", "y2", "y3"],
        "factorCountMethod": "parallelAnalysis",
        "parallelAnalysisIterations": 10,
        "setSeed": False,
        "seed": 1,
    }
    with patch.object(
        fc_mod, "_step_parallel_analysis_cached", wraps=fc_mod._step_parallel_analysis_cached
    ) as spy:
        jt.run(exploratoryFactorAnalysis, df, opts_u, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "pa_u")
        assert spy.call_count == 0

    opts_s = {**opts_u, "setSeed": True, "seed": 5}
    r1 = jt.run(exploratoryFactorAnalysis, df, opts_s, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "pa_s1")
    r2 = jt.run(exploratoryFactorAnalysis, df, opts_s, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "pa_s2")
    assert r1.stats.misses_persisted == 1
    assert r2.stats.misses_persisted == 0 and r2.stats.hits == r1.stats.hits + r1.stats.misses_persisted


def test_efa_and_pca_decouple_rotation_and_scores(tmp_path: Path) -> None:
    df = _factor_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    vars6 = ["x1", "x2", "x3", "y1", "y2", "y3"]

    efa_opts = {
        "variables": vars6,
        "factorCountMethod": "manual",
        "manualNumberOfFactors": 2,
        "rotationMethod": "orthogonal",
        "rotationMethodOrthogonal": "varimax",
        "scoreSavedToData": False,
    }
    r_efa1 = jt.run(exploratoryFactorAnalysis, df, efa_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "efa1")
    assert r_efa1.stats.misses_persisted == 2  # extract + rotate

    # Changing rotation hits extract, misses only rotate
    r_efa_rot = jt.run(
        exploratoryFactorAnalysis,
        df,
        {**efa_opts, "rotationMethodOrthogonal": "none"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "efa2",
    )
    assert r_efa_rot.stats.hits == 1 and r_efa_rot.stats.misses_persisted == 1

    # Toggling saved scores hits BOTH extract and rotate (0 misses)
    r_efa_sc = jt.run(
        exploratoryFactorAnalysis,
        df,
        {**efa_opts, "scoreSavedToData": True, "scoreSavedToDataColumn": "efa_sc"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "efa3",
    )
    assert r_efa_sc.stats.hits == 2 and r_efa_sc.stats.misses_persisted == 0

    pca_opts = {
        "variables": vars6,
        "componentCountMethod": "manual",
        "manualNumberOfComponents": 2,
        "rotationMethod": "orthogonal",
        "rotationMethodOrthogonal": "varimax",
        "scoreSavedToData": False,
    }
    r_pca1 = jt.run(principalComponentAnalysis, df, pca_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "pca1")
    assert r_pca1.stats.misses_persisted == 2  # extract + rotate

    r_pca_rot = jt.run(
        principalComponentAnalysis,
        df,
        {**pca_opts, "rotationMethodOrthogonal": "none"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "pca2",
    )
    assert r_pca_rot.stats.hits == 1 and r_pca_rot.stats.misses_persisted == 1

    r_pca_sc = jt.run(
        principalComponentAnalysis,
        df,
        {**pca_opts, "scoreSavedToData": True, "scoreSavedToDataColumn": "pca_sc"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "pca3",
    )
    assert r_pca_sc.stats.hits == 2 and r_pca_sc.stats.misses_persisted == 0


def test_lca_seeded_always_and_unseeded_bypass(tmp_path: Path) -> None:
    df = _lca_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    base = {"indicators": ["i1", "i2", "i3", "i4"], "numberOfClasses": 2, "setSeed": False, "seed": 1}

    with patch.object(lca_mod, "_step_lca_fit_k", wraps=lca_mod._step_lca_fit_k) as spy:
        r_u = jt.run(latentClassAnalysis, df, base, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "lca_u")
        assert spy.call_count == 0
        assert r_u.stats.hits == 0 and r_u.stats.misses_persisted == 0

    seeded = {**base, "setSeed": True, "seed": 3}
    r_s1 = jt.run(latentClassAnalysis, df, seeded, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "lca_s1")
    assert r_s1.stats.misses_persisted == 2
    r_k3 = jt.run(
        latentClassAnalysis,
        df,
        {**seeded, "numberOfClasses": 3},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "lca_s2",
    )
    assert r_k3.stats.hits == 2 and r_k3.stats.misses_persisted == 1


def test_cfa_fit_bootstrap_split_and_unseeded_bypass(tmp_path: Path) -> None:
    df = _factor_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    base = {
        "factors": [
            {"name": "F1", "title": "F1", "indicators": ["x1", "x2", "x3"]},
            {"name": "F2", "title": "F2", "indicators": ["y1", "y2", "y3"]},
        ],
        "seType": "standard",
        "bootstrapSamples": 8,
        "ciLevel": 0.95,
        "standardized": "none",
        "setSeed": True,
        "seed": 1,
    }
    r_std = jt.run(confirmatoryFactorAnalysis, df, base, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "cfa_std")
    assert r_std.stats.misses_persisted == 1

    # Switching to seeded bootstrap hits _step_cfa_fit, misses only bootstrap step
    r_boot1 = jt.run(
        confirmatoryFactorAnalysis,
        df,
        {**base, "seType": "bootstrap"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "cfa_b1",
    )
    assert r_boot1.stats.hits == 1 and r_boot1.stats.misses_persisted == 1

    # Changing ciLevel and standardized hits BOTH _step_cfa_fit AND _step_cfa_bootstrap_cached
    r_boot2 = jt.run(
        confirmatoryFactorAnalysis,
        df,
        {**base, "seType": "bootstrap", "ciLevel": 0.90, "standardized": "all"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "cfa_b2",
    )
    assert r_boot2.stats.hits == 2 and r_boot2.stats.misses_persisted == 0

    # Unseeded bootstrap bypasses CAS completely (hits fit, 0 bootstrap misses persisted)
    with patch.object(
        cfa_mod, "_step_cfa_bootstrap_cached", wraps=cfa_mod._step_cfa_bootstrap_cached
    ) as spy_bt:
        r_bu = jt.run(
            confirmatoryFactorAnalysis,
            df,
            {**base, "seType": "bootstrap", "setSeed": False, "seed": 99},
            cache=cas,
            cas_threshold_ms=0.0,
            tmp_path=tmp_path / "cfa_bu",
        )
        assert spy_bt.call_count == 0
        assert r_bu.stats.hits == 1 and r_bu.stats.misses_persisted == 0
