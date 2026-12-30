# Methods Card: Exploratory Factor Analysis & Number of Factors (`exploratoryFactorAnalysis`, `numberOfFactors`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, 8 factor extraction solvers, rotation criteria, goodness-of-fit indices, retention diagnostics (PA, MAP, EKC, Hull, VSS, BIC/SABIC/sequential $\chi^2$), tables, plots, and footnotes in `jasp-factor` onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 2: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)) and `jasp-graphs`.

- **Analysis ID(s):** `exploratoryFactorAnalysis`, `numberOfFactors`
- **Source:** `python/modules/jasp-factor/src/jasp_factor/exploratory_factor_analysis.py`, `number_of_factors.py`, `_common.py`, `_rotations.py`, `_plots.py`
- **Core Engines:** `jasp_stats` (`moments`, `correlations`, `normality.mardia_test`), `jasp_graphs` (`scree_plot`), pure NumPy/SciPy L-BFGS-B EFA extraction & GPArotation kernels (`exploratory_factor_analysis.py`, `_rotations.py`, `_common.py`)
- **Reference R Implementation:** `jaspFactor` + `psych` (`fa`, `fa.parallel`, `fa.stats`, `MRFA`, `KMO`, `cortest.bartlett`, `mardia`, `mixedCor`, `kaiser`, `Promax`), `EFAtools`, `parameters`, `GPArotation`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Common Factor Model & Eight Extraction Solvers (`_step_efa_extract`)

Given $p \ge 2$ observed variables with target symmetric association matrix $S \in \mathbb{R}^{p \times p}$ (correlation, covariance, or Olsson two-step polychoric/tetrachoric/polyserial matrix `step_poly_cor` projected via `nearest_pd`), the $k$ factor model decomposes $S \approx \Lambda \Lambda^{\top} + \Psi$, where $\Lambda \in \mathbb{R}^{p \times k}$ is the unrotated loading matrix and $\Psi = \mathrm{diag}(\psi_1, \dots, \psi_p)$ holds unique variances. Initial communalities use squared multiple correlations $\mathrm{SMC}_i = 1 - 1 / (R^{-1})_{ii}$ (or $S_{ii} - 1 / (S^{-1})_{ii}$ on covariance matrices), and uniquenesses are box-constrained to $[0.005, u_{\max}]$ with `parscale = 0.01` under L-BFGS-B:

- **Minimum Residual (`minimumResidual`, `_extract_minres`):** Minimizes off-diagonal squared residuals $\sum_{i > j} (S_{ij} - (\Lambda(\psi)\Lambda(\psi)^{\top})_{ij})^2$ where $\Lambda(\psi)$ consists of the top $k$ eigenpairs of $S - \mathrm{diag}(\psi)$, with analytic diagonal gradient $\mathrm{diag}(\Lambda\Lambda^{\top}) + \psi - \mathrm{diag}(S)$.
- **Maximum Likelihood (`maximumLikelihood`, `_extract_ml`):** Minimizes the profiled Wishart discrepancy over uniquenesses $\psi$ via eigendecomposition of the scaled matrix $S^{\ast} = \Psi^{-1/2} S \Psi^{-1/2}$ with eigenvalues $\gamma_1 \ge \dots \ge \gamma_p$:

```math
F_{\mathrm{ML}}(\psi) = \sum_{j=k+1}^p \left(\gamma_j - \ln\gamma_j - 1\right), \qquad \Lambda_{\mathrm{ML}} = \Psi^{1/2} V_{:, 1:k}\,\mathrm{diag}\!\left(\sqrt{\max(\gamma_j - 1, 0)}\right). \tag{1.1}
```

- **Principal Axis Factoring (`principalAxis`, `_extract_pa`):** Iteratively replaces $\mathrm{diag}(S)$ with current communalities $h_i^2 = \sum_{j=1}^k \Lambda_{ij}^2$ (starting from SMC) and extracts the top $k$ eigenpairs for up to 50 iterations until $\lvert \sum h_{\mathrm{new}}^2 - \sum h_{\mathrm{old}}^2 \rvert < 10^{-3}$.
- **Ordinary / Unweighted Least Squares (`ordinaryLeastSquares`, `_extract_ols`):** Minimizes $\frac{1}{2}\lVert S - (\Lambda\Lambda^{\top} \text{ with diag } S) \rVert_F^2$ via L-BFGS-B.
- **Weighted Least Squares (`weightedLeastSquares`), Generalized Least Squares (`generalizedLeastSquares`), and Minimum Chi-Square (`minimumChiSquare`, `_extract_wls_gls_minchi`):** Minimize weighted residuals of $S^{\ast} - \Lambda\Lambda^{\top}$ with weights $D^{-1} = \mathrm{diag}(1 / (S^{-1})_{ii})$ (`wls`), $\lVert S^{-1}(S^{\ast} - \Lambda\Lambda^{\top}) \rVert_F^2$ (`gls`), or pairwise sample counts $N_{ij}$ (`minchi`, off-diagonal).
- **Minimum Rank Factor Analysis (`minimumRank`, `_extract_minrank`):** Maximizes $\sum_i \psi_i$ subject to $S - \mathrm{diag}(\psi) \succeq 0$ via sequential quadratic eigenvalue-negativity penalties $\rho \in \lbrace 10, 10^2, \dots, 10^6 \rbrace$, then extracts top $k$ eigenloadings of $S - \mathrm{diag}(\hat{\psi})$.

### 1.2 Rotations, Variance Accounted For & Factor Scores (`_step_efa_rotate`)

Applies `rotate_loadings(L_unrot, rotate, kaiser_wrap=(rotate == "promax"), sort_by="vaf")`:
- Supports the exact same 6 orthogonal and 7 oblique criteria documented in `PrincipalComponentAnalysis.md`, with Kaiser row-normalization wrapped around `promax` (matching `psych::kaiser(..., rotate='Promax')`) and rotated columns ordered by descending variance accounted for $\mathrm{SS}_j = \sum_{i=1}^p P_{ij} S_{ij}$ where $S = P\Phi$.
- **Regression factor scores (`_compute_efa_scores`):** Centers (and standardizes on correlation scale) raw data, imputes isolated missing cells with column medians, and evaluates $\hat{F} = X_c M^{-1} S$.

### 1.3 Goodness-of-Fit Indices (`_step_efa_rotate`)

Let $\mathrm{df} = ((p - k)^2 - p - k) / 2$, $\mathrm{df}_0 = p(p - 1)/2$, $C_{\mathrm{impl}} = P\Phi P^{\top} + \mathrm{diag}(\mathrm{diag}(S - P\Phi P^{\top}))$, and $F_{\min} = \max(0, \ln\lvert C_{\mathrm{cor}}\rvert - \ln\lvert R\rvert + \mathrm{tr}(R C_{\mathrm{cor}}^{-1}) - p)$. With Bartlett multipliers $c_m = n - 1 - (2p + 5)/6 - 2k/3$ and $c_0 = n - 1 - (2p + 5)/6$, $\chi^2 = c_m F_{\min}$ and $\chi^2_0 = c_0 F_0$ (where $F_0 = -\ln\lvert R\rvert$ for correlation and $\mathrm{tr}(S) - \ln\lvert S\rvert - p$ for covariance):

```math
\mathrm{SRMR} = \sqrt{\frac{2}{p(p + 1)} \sum_{i \le j} \left((C_{\mathrm{impl}})_{ij} - S_{ij}\right)^2}, \qquad \mathrm{BIC} = \chi^2 - \mathrm{df}\ln n, \tag{1.2}
```

```math
\mathrm{TLI} = \frac{F_0 / \mathrm{df}_0 - F_{\min} / \mathrm{df}}{F_0 / \mathrm{df}_0 - 1 / c_m}, \qquad \mathrm{CFI} = 1 - \frac{\max(\chi^2 - \mathrm{df}, 0)}{\max(\chi^2_0 - \mathrm{df}_0,\; \chi^2 - \mathrm{df},\; 0)}, \qquad \mathrm{RMSEA} = \sqrt{\max\!\left(0,\; \frac{\chi^2}{n\,\mathrm{df}} - \frac{1}{n - 1}\right)}. \tag{1.3}
```

The 90% RMSEA confidence interval inverts the noncentral $\chi^2_{\mathrm{df}}(\lambda)$ CDF at probabilities $0.95$ and $0.05$ via Brent's root finder (`scipy.optimize.brentq`) and divides by $(n - 1)\mathrm{df}$.

### 1.4 Factor Retention Criteria (`numberOfFactors` & `_common.py`)

- **FA-based and PC-based Parallel Analysis (`step_parallel_analysis`, `fa_one_factor_eigenvalues`):** For PC-based PA, compares correlation eigenvalues against $B$ normal Monte Carlo datasets. For FA-based PA (used in `exploratoryFactorAnalysis` and `numberOfFactors` with `eigenvalueMethod = "factors"`), extracts eigenvalues of the 1-factor MinRes reduced correlation matrix $R - \mathrm{diag}(\hat{\psi}_1)$ on both real and simulated data (matching `psych::fa.parallel`). Stops at the first eigenvalue not exceeding the 95th percentile or mean simulated curve.
- **Velicer's Minimum Average Partial (`velicer_map`):** For $m = 0, \dots, p - 1$ principal components partialled out, computes partial covariance $C_m = R - L_m L_m^{\top}$, converts to partial correlation $P_m$, and selects $m^{\ast} = \arg\min_m \frac{1}{p(p-1)}\sum_{i \ne j} P_{m,ij}^2$.
- **Optional additional criteria (`additionalCriteria = True` in `numberOfFactors`):**
  - **Empirical Kaiser Criterion (`ekc_criterion`, Braeken & van Assen 2017):** Sequential reference thresholds $\ell_j^{\mathrm{ref}} = \max(1, \frac{p - \sum_{i < j}\lambda_i}{p - j}(1 + \sqrt{p/n})^2)$ with $\ell_1^{\mathrm{ref}} = \max(1, (1 + \sqrt{p/n})^2)$.
  - **Hull method (`hull_criterion`, Lorenzo-Seva et al. 2011):** Evaluates CFI vs. free parameter count $p k - k(k-1)/2$ over $k = 0, \dots, \min(p - 1, \lfloor (p-1)/2 \rfloor)$ and selects the interior point maximizing the scree-test ratio above the linear hull chord.
  - **Very Simple Structure (`vss_criterion`, complexity 1 and 2):** Retains the top 1 or 2 loadings per row in $L_{\mathrm{simp}}$ and maximizes $1 - \sum_{i \ne j}(R - L_{\mathrm{simp}} L_{\mathrm{simp}}^{\top})_{ij}^2 / \sum_{i \ne j} R_{ij}^2$ over $k \le \min(p - 1, 8)$.
  - **ML EFA BIC, SABIC, and Sequential $\chi^2$ (`bic_sabic_seq_chisq`):** Fits ML EFA across $k = 1, \dots, \lfloor p + 0.5 - \sqrt{2p + 0.25} \rfloor$ with $\mathrm{df}_k > 0$, minimizing $\chi^2_k - \mathrm{df}_k \ln n$ (BIC), $\chi^2_k - \mathrm{df}_k \ln((n + 2)/24)$ (SABIC), and selecting the first $k$ with $p > 0.05$ (sequential $\chi^2$).

---

## 2. QML Option Mapping & Defaults

| Analysis | UI / QML Option(s) | Python Field(s) | Default | Role & Engine Dispatch |
|---|---|---|---|---|
| `exploratoryFactorAnalysis` | `variables`, `dataType`, `sampleSize`, `naAction` | Matching `snake_case` | `[]`, `"raw"`, `200`, `"pairwise"` | Input data or symmetric PSD covariance matrix; pairwise vs. listwise deletion. |
| `exploratoryFactorAnalysis` | `factorCountMethod`, `manualNumberOfFactors`, `eigenvalueThreshold`, `parallelAnalysisThreshold`, `parallelAnalysisIterations` | Matching `snake_case` | `"manual"`, `1`, `1.0`, `"percentile95"`, `100` | Factor count selection via manual count, correlation eigenvalue threshold, or FA-based parallel analysis. |
| `exploratoryFactorAnalysis` | `factoringMethod` | `factoring_method` | `"minimumResidual"` | Dispatches to `minimumResidual`, `maximumLikelihood`, `principalAxis`, `ordinaryLeastSquares`, `weightedLeastSquares`, `generalizedLeastSquares`, `minimumChiSquare`, or `minimumRank`. |
| `exploratoryFactorAnalysis` | `rotationMethod`, `rotationMethodOrthogonal`, `rotationMethodOblique` | `rotation_method*` | `"oblique"`, `"none"`, `"promax"` | Orthogonal (6 methods) or oblique (7 methods); Kaiser-wrapped `promax` sorted by VAF. |
| `exploratoryFactorAnalysis` | `baseDecompositionOn` | `base_decomposition_on` | `"correlationMatrix"` | Correlation, covariance, or polychoric/tetrachoric correlation matrix. |
| `exploratoryFactorAnalysis` | `loadingsDisplayLimit`, `loadingOrder`, `factorStructure`, `factorCorrelations`, `fitIndices`, `residualMatrix` | Matching `snake_case` | `0.4`, `"size"`, others `False` | Loading suppression threshold, ordering, optional structure/$\Phi$/fit/residual tables. |
| `exploratoryFactorAnalysis` | `kaiserMeyerOlkinTest`, `bartlettTest`, `mardiaTest`, `antiImageCorrelationMatrix`, `screePlot`, `screePlotParallelAnalysis`, `pathDiagram`, `scoreSavedToData*` | Matching `snake_case` | `scree_plot_parallel_analysis=True`, prefix `"FA"`, others `False` | Assumption checks, reduced-eigenvalue scree plot, bipartite path diagram, and regression factor scores. |
| `numberOfFactors` | `variables`, `dataType`, `sampleSize`, `eigenvalueMethod`, `eigenvalueThreshold`, `parallelAnalysisThreshold`, `parallelAnalysisIterations`, `correlationMatrix`, `naAction` | Matching `snake_case` | `"principalComponents"`, `1.0`, `"percentile95"`, `100`, `"pearson"`, `"pairwise"` | Core retention configuration for PA, eigenvalue threshold, and MAP. |
| `numberOfFactors` | `parallelAnalysisTable`, `mapTable`, `screePlot`, `screePlotParallelAnalysis`, `additionalCriteria`, `setSeed`, `seed` | Matching `snake_case` | `parallel_analysis_table=True`, `scree_plot=True`, `scree_plot_parallel_analysis=True`, `map_table=False`, `additional_criteria=False`, `set_seed=False`, `seed=1` | Controls detailed PA/MAP tables, scree plot, and optional 7-method additional criteria table. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Shared preprocessing (`prepare_pca_efa_data`):** Identical validation to PCA (requires $p \ge 2$, finite values, $n \ge 3$, $n > p$ in raw mode, non-zero item/row variance, non-collinear correlation matrix, and symmetric PSD input in `varianceCovariance` mode). When `polychoricTetrachoric` is requested on purely scale variables, `numberOfFactors` emits a footnote noting fallback to Pearson correlations.
2. **Factor/category ordering:** Non-numeric ordinal/nominal variables retain `jasp.factor_levels` ordering when coded to 1-based integers for polychoric/polyserial estimation.
3. **CAS step boundaries:** `_step_efa_extract` is cached separately from `_step_efa_rotate` (connected via `STEP_REF`) and from score computation, assumption checks (`step_kmo`, `step_bartlett`, `step_mardia`), and parallel analysis (`_step_parallel_analysis_cached` only when `set_seed=True`). In `numberOfFactors`, `_step_nof_cor_and_map` and `_step_nof_additional_criteria` are isolated cached steps.

---

## 4. Output Tables, Plots & Footnotes

- **`exploratoryFactorAnalysis`:** Optional assumption tables (`Kaiser-Meyer-Olkin Test`, `Anti-Image Correlation Matrix`, `Bartlett's Test`, `Mardia's Test of Multivariate Normality`), `Chi-Squared Test` (with $\mathrm{df} < 0$ unidentifiability footnote), `Factor Loadings` / `Factor Loadings (Pattern Matrix)` + `Uniqueness`, optional `Factor Loadings (Structure Matrix)`, `Factor Characteristics` (unrotated reduced eigenvalues + rotated `SumSq. Loadings` with oblique pattern $\times$ structure footnote), optional `Factor Correlations`, `Additional fit indices` ($\chi^2$, $\mathrm{df}$, $p$, RMSEA + 90% CI, SRMR, TLI, CFI, BIC), `Residual Matrix`, theme-free `Scree Plot` (reduced factor eigenvalues vs. FA PA threshold), and rotated `Path Diagram`.
- **`numberOfFactors`:** `Suggested Number of Factors/Components` (PA, Eigenvalue criterion, Velicer's MAP with threshold/eigenvalue-type footnotes), optional `Additional Retention Criteria` (EKC, Hull CFI, VSS 1/2, BIC, SABIC, Sequential $\chi^2$), `Parallel Analysis` table (asterisk marks retained components/factors up to first failure), optional `Velicer's Minimum Average Partial (MAP)` table, and `Scree Plot`.

---

## 5. Known Differences vs. `jaspFactor` R & `psych` / `EFAtools`

| Area | `jaspFactor` R + `psych` / `EFAtools` / `parameters` | `jasp-factor` (Python NEO) |
|---|---|---|
| **SRMR Definition in EFA** | `psych::fa` reports `rms` (off-diagonal RMSR); `jaspFactor` computes SRMR over the upper triangle including the diagonal. | `_step_efa_rotate` matches `jaspFactor` (`triu_indices(p, k=0)` over $C_{\mathrm{impl}} - S$). |
| **Additional Criteria in `numberOfFactors`** | `jaspFactor` exposes PA, Eigenvalue, and MAP directly; `EFAtools`/`parameters` compute Hull via full PAF/ML sweeps. | `numberOfFactors` keeps PA/Eigenvalue/MAP as the default summary table and provides `additionalCriteria` (EKC, eigen-based Hull CFI, VSS 1/2, ML BIC/SABIC/sequential $\chi^2$) behind an opt-in flag. |
| **Minimum Rank FA (`minimumRank`)** | `psych::MRFA` / `psych::glb.algebraic` solves an SDP via `csdp`/`Rcsdp`. | `_extract_minrank` solves the PSD trace-maximization via sequential quadratic penalty L-BFGS-B ($\rho = 10 \dots 10^6$). |
| **Biquartimin Rotation** | `GPArotation::oblimin(..., gam = 0.5)`. | `_rotations.py` uses `_vgq_bimin` (Jennrich–Bentler oblique bifactor criterion). |
