# Methods Card: Confirmatory Factor Analysis (`confirmatoryFactorAnalysis`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, first-/second-order measurement models, multi-group invariance constraints, 16 SEM estimators (ML/GLS/WLS/DWLS/ULS/DLS/PML and robust scaled variants), FIML/Two-Stage missing-data methods, ordinal Muthén (1984) threshold estimation, fit indices, AVE/HTMT/reliability, modification indices, tables, plots, and footnotes in `jasp-factor` (`confirmatory_factor_analysis.py`) onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 2: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)) and `jasp-graphs`.

- **Analysis ID(s):** `confirmatoryFactorAnalysis`
- **Source:** `python/modules/jasp-factor/src/jasp_factor/confirmatory_factor_analysis.py`, `_common.py`, `_plots.py`
- **Core Engines:** Pure NumPy/SciPy analytical-gradient CFA/SEM engine (`_step_cfa_fit`, `_cfa_bootstrap_impl`), `jasp_stats` (`moments`, `correlations`), `jasp_graphs` (`heatmap`)
- **Reference R Implementation:** `jaspFactor` + `lavaan 0.6` (`cfa`, `fitMeasures`, `parameterEstimates`, `standardizedSolution`, `modindices`, `lavPredict`), `semTools` (`AVE`, `htmt`, `compRelSEM`), `semPlot`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Measurement, Second-Order & Mean Structure (`_implied_moments`)

For each group $g \in \lbrace 1, \dots, G \rbrace$ with $p$ observed indicators, $m_1$ first-order factors, and optional second-order factor ($M = m_1 + 1$ with $B^2 = 0$, so $(I_M - B)^{-1} = I_M + B$), let $\Lambda_g = [\Lambda_{1,g}, 0] \in \mathbb{R}^{p \times M}$ and $A_g = \Lambda_g (I_M + B_g)$. The model-implied covariance matrix $\Sigma_g(\theta)$ and mean vector $\mu_g(\theta)$ are:

```math
\Psi_{\mathrm{tot},g} = (I_M + B_g)\Psi_{d,g}(I_M + B_g)^{\top}, \qquad \Sigma_g(\theta) = A_g \Psi_{d,g} A_g^{\top} + \Theta_g, \qquad \mu_g(\theta) = \nu_g + A_g \alpha_g, \tag{1.1}
```

where $\Theta_g$ holds residual variances and optional user-specified residual covariances (`residualsCovarying`).

- **Identification (`modelIdentification`):**
  - `markerVariable`: Fixes the first loading of each factor (and first second-order loading) to $1$.
  - `factorVariance`: Fixes latent variances to $1$ (in group 1, or across all groups under configural or structural invariance).
  - `effectsCoding`: Constrains each factor's loadings to sum to the number of indicators on that factor ($\lambda_{1} = k_f - \sum_{j > 1}\lambda_j$), propagating the chain rule analytically through gradients and standard errors; when mean structure is active on continuous data, indicator intercepts per factor sum to $0$.
- **Multi-group invariance (`invarianceTesting`):** Progressive cross-group equality constraints: `configural` (same structure), `metric` (equal loadings), `scalar` (plus equal intercepts/thresholds; frees latent means in $g > 1$ under `"latent"`), `strict` (plus equal residual variances/covariances), and `structural` (plus equal latent variances, covariances, and means).
- **Mean structure (`meanStructure`, `meanStructureInterceptFixedToZero`):** Fixes latent intercepts to $0$ (`"latent"`, freeing manifest intercepts), fixes manifest intercepts to $0$ (`"manifest"`, freeing latent intercepts), or applies effects coding to continuous manifest intercepts (`"meanManifest"`).

### 1.2 Estimators, Missing Data & Ordinal Muthén (1984) Engine (`_step_cfa_fit`)

The optimizer minimizes the sample-size-weighted multi-group discrepancy via dense BFGS (for $n_{\mathrm{free}} \le 250$ with automatic fallback to bounded L-BFGS-B) using exact analytical backpropagation (`_accumulate_group_grad`, `_accumulate_ord_wls_grad`), with automatic column rescaling when manifest scales fall outside $[10^{-30}, 10^{30}]$ or span a ratio $> 10^6$:

- **ML / MLM / MLMV / MLMVS / MLF / MLR (`base_est = "ml"`):** Minimizes Wishart discrepancy $F_{\mathrm{ML},g} = \ln\lvert \Sigma_g \rvert - \ln\lvert S_g \rvert + \mathrm{tr}((S_g + (\bar{x}_g - \mu_g)(\bar{x}_g - \mu_g)^{\top})\Sigma_g^{-1}) - p$. Under `naAction = "fiml"`, evaluates exact pattern-grouped casewise negative log-likelihood (`_fiml_nll_and_grad`). Under `"twoStage"` / `"robustTwoStage"`, estimates EM saturated moments $(\hat{\mu}_{\mathrm{EM}}, \hat{S}_{\mathrm{EM}})$ (`_em_saturated_moments`) and computes Savalei–Bentler / Savalei–Falk incomplete asymptotic covariance $\Gamma$ (`_two_stage_gamma_missing`).
- **GLS, WLS, DWLS, ULS, DLS, and scaled variants (`WLSM`, `WLSMV`, `ULSM`, `ULSMV`):** Minimizes quadratic forms $(w_{\mathrm{est}} - w_{\mathrm{obs}})^{\top} W_g (w_{\mathrm{est}} - w_{\mathrm{obs}})$ with $W_{\mathrm{GLS}} = \frac{1}{2} D^{\top}(S_g^{-1} \otimes S_g^{-1})D$, $W_{\mathrm{WLS}} = \Gamma_g^{-1}$, $W_{\mathrm{DWLS}} = \mathrm{diag}(\Gamma_g)^{-1}$ (using $\Gamma_{\mathrm{NT}}(S_g)$ for standard continuous DWLS and empirical $\Gamma_g$ for `WLSM`/`WLSMV`/ordinal), $W_{\mathrm{ULS}} = I$, and DLS sharing the ML fixed point with normal-theory $\Sigma$ weighted test.
- **Ordinal indicators (`has_ordinal`, `_ordinal_samplestats_and_gamma`):** Implements Muthén (1984) two-step ordered-probit thresholds $\tau_{i,t}$, polychoric/polyserial correlations (16-point Gauss–Legendre sin-transformed bivariate normal CDF `_bvn_cdf_grid`), and full empirical score asymptotic covariance $\Gamma_{\mathrm{full}}$ under either **Delta** (`scalingParameter = True`, derived residual variances $\theta_{ii} = \delta_i^{-2} - (A\Psi A^{\top})_{ii}$) or **Theta** (`scalingParameter = False`) parameterization; also supports pairwise bivariate probit likelihood (`PML`).

### 1.3 Robust Standard Errors & Scaled Test Statistics

With information matrix $I$ (expected or observed Hessian $H_{\mathrm{obs}}$ for `MLR`/`FIML`) and empirical outer-product meat $M$:
- **Standard errors:** Model-based $I^{-1}$ (`standard`), first-order outer product $M^{-1}$ (`MLF`), Huber–White sandwich $I^{-1} M I^{-1}$ (`robust`, robust estimators, ordinal, two-stage), or nonparametric case resampling (`bootstrap` via `_cfa_bootstrap_impl` with `ddof=1` SD and percentile CIs). Standardized estimates (`std.lv`, `std.all` / `std.nox`) obtain SEs via central-difference delta-method Jacobians (`J_lv`, `J_all`).
- **Scaled $\chi^2$ tests:** With $U_g = W_g - W_g \Delta_g (\sum_h \Delta_h^{\top} W_h \Delta_h)^{+} \Delta_g^{\top} W_g$:
  - **Satorra–Bentler (`MLM`, `WLSM`, `ULSM`, `DLS`):** $c = \mathrm{tr}(U\Gamma)/\mathrm{df}$, $\chi^2_{\mathrm{SB}} = \chi^2 / c$.
  - **Yuan–Bentler (`MLR`):** $c_{\mathrm{YB}} = (\mathrm{tr}(A_1\Gamma) - \mathrm{tr}(M H_{\mathrm{obs}}^{-1})) / \mathrm{df}$, $\chi^2_{\mathrm{YB}} = \chi^2 / c_{\mathrm{YB}}$.
  - **Scaled & shifted (`WLSMV`, `ULSMV`, `MLMV`):** $a = \sqrt{\mathrm{df} / \mathrm{tr}((U\Gamma)^2)}$, $b = \mathrm{df} - a \mathrm{tr}(U\Gamma)$, $\chi^2_{\mathrm{SS}} = a\chi^2 + b$ on $\mathrm{df}$.
  - **Mean- and variance-adjusted (`MLMVS`, ordinal `PML`):** Satterthwaite $\mathrm{df}_{\mathrm{S}} = \mathrm{tr}(U\Gamma)^2 / \mathrm{tr}((U\Gamma)^2)$, $\chi^2_{\mathrm{MVA}} = \chi^2 (\mathrm{df}_{\mathrm{S}} / \mathrm{tr}(U\Gamma))$.

### 1.4 Fit Indices, Reliability, Validity & Modification Indices

- **Incremental & absolute fit indices (`_compute_fit_dict`):** Computes `lavaan 0.6` CFI, TLI/NNFI, NFI, PNFI, RFI, IFI, RNI, Hoelter's critical $N$ ($\alpha = 0.05, 0.01$), McDonald's MFI $\exp(-(\chi^2 - \mathrm{df})/(2N))$, GFI $1 - \frac{(w_{\mathrm{obs}} - w_{\mathrm{est}})^{\top} V (w_{\mathrm{obs}} - w_{\mathrm{est}})}{w_{\mathrm{obs}}^{\top} V w_{\mathrm{obs}}}$, ECVI $(\chi^2 + 2 n_{\mathrm{free}})/N$, SRMR (`lavaan` or `Mplus` normalization), ML log-likelihood, AIC, BIC, SSABIC ($\ln((N + 2)/24)$), and multi-group RMSEA with 90% noncentral $\chi^2$ CI and close-fit $p$ value ($H_0: \mathrm{RMSEA} \le 0.05$):

```math
\mathrm{RMSEA} = \sqrt{G} \sqrt{\max\!\left(0,\; \frac{\chi^2 - \mathrm{df}}{N_{\mathrm{RMSEA}}\,\mathrm{df}}\right)}. \tag{1.2}
```

- **$R^2$, AVE, HTMT2 & Composite Reliability:**
  - $R_i^2 = 1 - \theta_{ii} / \Sigma_{ii}$ for indicators (and $1 - \Psi_{d,ff} / \Psi_{\mathrm{tot},ff}$ for endogenous first-order factors in second-order models).
  - **AVE (`semTools::AVE(..., obs.var=TRUE)`):** $\mathrm{AVE}_f = \frac{\Psi_{ff}\sum_{i \in f}\lambda_{if}^2}{\sum_{i \in f} S_{ii}}$.
  - **HTMT2 (Roemer et al., 2021):** Ratio of geometric mean of absolute heterotrait correlations to geometric mean of pairwise monotrait geometric means.
  - **Reliability (`semTools::compRelSEM`):** Continuous factor $\omega_f = \frac{(\sum_{i \in f}\lambda_{if})^2 \Psi_{ff}}{\mathbf{1}^{\top} S_f \mathbf{1}}$, total $\omega = \frac{\mathbf{1}^{\top} \Lambda_1 \Psi_1 \Lambda_1^{\top} \mathbf{1}}{\mathbf{1}^{\top} S \mathbf{1}}$, second-order $\omega$, Cronbach's $\alpha$, and Green–Yang (2009) categorical $\omega_{\mathrm{cat}}$ (`_omega_cat`) via bivariate normal threshold integration when all indicators are ordinal.
- **Modification indices & EPC:** Exact score-test Lagrange multipliers for every omitted cross-loading and residual covariance using expected information $I_{\mathrm{eff}} = I_{cc} - I_{c\theta} I_{\theta\theta}^{-1} I_{\theta c}$:

```math
\mathrm{MI}_c = \frac{s_c^2}{I_{\mathrm{eff}}}, \qquad \mathrm{EPC}_c = \frac{s_c}{I_{\mathrm{eff}}}. \tag{1.3}
```

- **Regression factor scores:** $\hat{\eta}_i = \Psi_{\mathrm{tot}} A^{\top} \Sigma^{-1}(x_i - \mu_{\mathrm{ref}}) + \alpha$ (evaluated on each row's observed subset under missing data).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `factors`, `secondOrder`, `residualsCovarying` | `factors`, `second_order`, `residuals_covarying` | `[]` | First-order factor indicator lists ($\ge 2$ indicators each), optional second-order factor, residual covariance pairs. |
| `dataType`, `sampleSize`, `group`, `invarianceTesting` | Matching `snake_case` | `"raw"`, `200`, `""`, `"configural"` | Raw data vs. covariance input; multi-group invariance (`configural`/`metric`/`scalar`/`strict`/`structural`). |
| `modelIdentification`, `factorsUncorrelated`, `meanStructure`, `meanStructureInterceptFixedToZero` | Matching `snake_case` | `"markerVariable"`, `False`, `False`, `"latent"` | Scaling constraint, orthogonal factors toggle, and mean/intercept structure. |
| `estimator`, `seType`, `bootstrapSamples`, `ciLevel`, `naAction`, `packageMimiced` | Matching `snake_case` | `"default"`, `"default"`, `1000`, `0.95`, `"fiml"`, `"lavaan"` | Default selects `WLSMV` (`DWLS`) for ordinal and `ML` for continuous; supports `lavaan`/`mplus`/`eqs` conventions. |
| `standardized`, `fitMeasures`, `rSquared`, `averageVarianceExtracted`, `heterotraitMonotraitRatio`, `reliability` | Matching `snake_case` | `"none"`, all `False` | `std.lv` (`latentVariables`) or `std.all` (`all`/`noExogenousCovariates`) parameter reporting + diagnostic tables. |
| `impliedCovarianceMatrix`, `residualCovarianceMatrix`, `modificationIndices`, `modificationIndicesCutoff`, `lavaanSyntax` | Matching `snake_case` | `False`, cutoff `3.84` | Lower-triangle covariance tables, MI + EPC tables filtered above cutoff, R `lavaan` syntax block. |
| `kaiserMeyerOlkinTest`, `bartlettTest`, `misfitPlot`, `pathPlot*`, `factorScoreSavedToData*` | Matching `snake_case` | All `False` (`path_plot_variance=True`, prefix `"FS"`) | Assumption checks, residual correlation heatmap, path diagram, and saved factor score columns. |
| `manifestInterceptsFixedToZero`, `latentInterceptsFixedToZero`, `residualSingleIndicatorOmitted`, `residualVariances`, `exogenousLatentsCorrelated`, `thresholds`, `scalingParameter`, `setSeed`, `seed` | Matching `snake_case` | `False`, `True`, `True`, `True`, `True`, `True`, `True`, `False`, `1` | Fine-grained `lavaan` auto-fix flags, Delta vs. Theta ordinal parameterization, and bootstrap seed control. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Validation guardrails:** Requires at least 1 factor with $\ge 2$ indicators, complete residual covariance pairs, $n > p$ in raw mode, $\ge 2$ observed levels for `group` (multigroup disallowed on covariance input), $\mathrm{df} \ge 0$, and admissible estimates (non-negative residual variances, positive latent variances, positive definite $\hat{\Sigma}_g$). Rejects `fiml`/`twoStage`/`robustTwoStage` on ordinal data, `fiml` with non-ML estimators, `robust`/`bootstrap` SEs on covariance input, and `robust` SEs with `GLS`.
2. **Factor/ordinal ordering:** Preserves Polars `Enum` / `jasp.factor_levels` order for ordinal indicators (`series_to_numeric_array`) and observed group order for `group`.
3. **CAS granularity (`@jasp.step`):** `_step_cfa_fit` caches the entire SEM optimization independently of display-only options (`ci_level`, `standardized`, `modification_indices_cutoff`, `path_plot*`, `lavaan_syntax`). Bootstrap resampling is isolated in `_step_cfa_bootstrap_cached` (`cache="always"` when `set_seed=True`, uncached `_cfa_bootstrap_impl` when `set_seed=False`) and does not depend on `ci_level` or `standardized`.

---

## 4. Output Tables, Plots & Footnotes

- **Core tables:** `Chi-square test` (Baseline & Factor models, noting estimator, test type, and SE method; suggests `robust` SEs if `standard` is selected on ordinal data), `Factor loadings`, optional `Second-order factor loadings`, `Factor variances`, `Factor covariances` (omitted when uncorrelated), `Residual variances`, optional `Residual covariances`, optional `Factor Intercepts` & `Intercepts`, and `Thresholds` (ordinal). Incomplete bootstrap replicates append a footnote with successful sample count.
- **Additional output tables:** `Fit indices` (CFI, TLI, NNFI, NFI, PNFI, RFI, IFI, RNI; scaled footnote when applicable), `Information criteria` (Log-likelihood, free parameters, AIC, BIC, SSABIC; ML-only footnote), `Other fit measures` (RMSEA + 90% CI + $p$, SRMR, Hoelter's $N$, GFI, MFI, ECVI), `Kaiser-Meyer-Olkin (KMO) test`, `Bartlett's test of sphericity`, `R-Squared`, `Average variance extracted`, `Heterotrait-monotrait ratio`, `Reliability` ($\omega$, $\alpha$), `Implied covariance matrix`, `Residual covariance matrix`, `Modification Indices` (`Cross-loadings` and `Residual covariances` above cutoff), and R `Model syntax`.
- **Plots:** Theme-free Vega-Lite v6 `Model plot` (`build_path_diagram` supporting first-/second-order layouts, variances, means, rotation, and standardized weights) and lower-triangle $\lvert \text{Residual } r \rvert$ `Misfit plot` (`build_misfit_heatmap`).

---

## 5. Known Differences vs. `jaspFactor` R & `lavaan` / `semTools`

| Area | `jaspFactor` R + `lavaan 0.6` / `semTools` | `jasp-factor` (Python NEO) |
|---|---|---|
| **Optimizer & Extreme Scaling** | `nlminb` in `lavaan` operating on raw sample variances (can struggle on $10^{\pm 100}$ manifest scales). | Dense BFGS with bounded L-BFGS-B fallback (`_step_cfa_fit`) plus automatic scale-invariant column normalization and exact back-transformation for extreme/heterogeneous scales. |
| **Bootstrap Resampling** | `lavaan(..., se="bootstrap")` supports ordinal and FIML bootstrap. | `_cfa_bootstrap_impl` runs nonparametric case resampling on continuous raw data (ML/GLS/WLS/DWLS/ULS); ordinal data uses Muthén asymptotic sandwich SEs. |
| **Modification Indices Under Robust Estimators** | `lavaan::modindices` evaluates score tests using the active estimator's weight matrix. | `_step_cfa_fit` evaluates ML expected-information Lagrange multipliers (`_mi_epc`) across all estimators. |
| **Path Diagram** | Static `semPlot::semPaths` graphics. | Theme-free Vega-Lite v6 SEM diagram (`_plots.py`) with interactive tooltips and per-group rendering. |
