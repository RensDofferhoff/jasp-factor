# Methods Card: Principal Component Analysis (`principalComponentAnalysis`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, eigendecomposition, rotation criteria, assumption checks, parallel analysis, component scoring, tables, plots, and footnotes in `jasp-factor` (`principal_component_analysis.py`) onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 2: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)) and `jasp-graphs`.

- **Analysis ID(s):** `principalComponentAnalysis`
- **Source:** `python/modules/jasp-factor/src/jasp_factor/principal_component_analysis.py`, `_common.py`, `_rotations.py`, `_plots.py`
- **Core Engines:** `jasp_stats` (`moments`, `correlations`, `normality.mardia_test`), `jasp_graphs` (`scree_plot`), pure NumPy/SciPy rotation & polychoric kernels (`_rotations.py`, `_common.py`)
- **Reference R Implementation:** `jaspFactor` + `psych` (`principal`, `fa.parallel`, `KMO`, `cortest.bartlett`, `mardia`, `mixedCor`, `Promax`), `stats::varimax`, `GPArotation`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Association Matrix & Eigendecomposition (`_step_pca_extract`)

Given $p \ge 2$ variables and $n$ observations (or a user-supplied symmetric positive semi-definite $p \times p$ variance-covariance matrix with nominal `sampleSize`), PCA decomposes $M \in \mathbb{R}^{p \times p}$ chosen by `baseDecompositionOn`:
- **Correlation matrix (default):** Pairwise or listwise Pearson correlation matrix (`pairwise_cov_cor`).
- **Covariance matrix:** Sample variance-covariance matrix ($n - 1$ denominator).
- **Polychoric / tetrachoric / polyserial matrix (`step_poly_cor`):** For raw data containing ordinal or nominal indicators, computes Pearson correlations for scale–scale pairs, two-step polyserial correlations (`_polyserial_pair`) for scale–discrete pairs, and two-step Olsson (1979) MLE polychoric/tetrachoric correlations (`_polychoric_pair`, 20-point Gauss–Legendre bivariate normal CDF `bvn_cdf`, $0.5$ continuity adjustment on zero-cell $2 \times 2$ tables) for discrete–discrete pairs, followed by nearest positive-definite projection (`nearest_pd`, eigenvalue floor $10^{-6}$).

Symmetric eigendecomposition $M = V \Lambda V^{\top}$ with eigenvalues $\lambda_1 \ge \dots \ge \lambda_p$ yields the $p \times k$ unrotated component loading matrix $A$ (columns oriented with non-negative column sum):

```math
A = V_{:, 1:k}\,\mathrm{diag}\!\left(\sqrt{\max(\lambda_1, 0)}, \dots, \sqrt{\max(\lambda_k, 0)}\right), \qquad \mathrm{PropVar}_j = \frac{\lambda_j}{\sum_{m=1}^p \max(\lambda_m, 0)}. \tag{1.1}
```

### 1.2 Component Retention (`componentCountMethod`)

- **Manual (`"manual"`):** Extracts `manualNumberOfComponents` ($1 \le k \le p$).
- **Eigenvalue threshold (`"eigenAbove"`):** Retains $k = \max(1, \sum_{j=1}^p \mathbb{I}(\lambda_j^{\mathrm{cor}} > \tau))$ on the correlation matrix (default $\tau = 1.0$).
- **Horn's Parallel Analysis (`"parallelAnalysis"`, `_parallel_analysis_impl`):** Simulates $B = \mathrm{parallelAnalysisIterations}$ independent $n \times p$ standard normal datasets $Z^{(b)} \sim \mathcal{N}(0, 1)$, computes correlation eigenvalues $\lambda_1^{(b)} \ge \dots \ge \lambda_p^{(b)}$, and compares observed correlation eigenvalues $\lambda_j$ against either the empirical 95th percentile (`"percentile95"`, default) or mean (`"mean"`) threshold, stopping at the first $j$ where $\lambda_j \le \lambda_j^{\mathrm{sim}}$ (clamped to $k \ge 1$).

### 1.3 Orthogonal & Oblique Rotations (`_rotations.py`)

For $k \ge 2$, `rotate_loadings(A, method, sort_by="pattern")` transforms unrotated loadings $A$ into pattern matrix $P = A T_{\mathrm{eff}}$, component correlation matrix $\Phi$ ($\Phi = I_k$ for orthogonal), and structure matrix $S = P \Phi$:
- **Orthogonal:** `none`, Kaiser-normalized `varimax` (R `stats::varimax` SVD iteration, $\varepsilon = 10^{-5}$), `quartimax`, Crawford–Ferguson `equamax` ($\kappa = k / (2p)$) and `parsimax` ($\kappa = (k-1)/(p+k-2)$), `bentlerT` (invariant pattern simplicity), and `geominT` ($\varepsilon = 0.01$) via Bernaards & Jennrich (2005) `GPForth`.
- **Oblique:** `promax` ($m = 4$ power target $Q_{ij} = L_{0,ij} \lvert L_{0,ij} \rvert^{m-1}$ on Kaiser-normalized Varimax base, matching `psych::Promax`), Direct `oblimin` ($\gamma = 0$), Jennrich–Bentler `biquartimin`, `simplimax` ($m = p(k-1)$ smallest squared loadings), `bentlerQ`, `geominQ` ($\varepsilon = 0.01$) via `GPFoblq`, and `cluster` (target Procrustes toward dominant Kaiser–Varimax clusters).

Rotated columns are sorted by descending pattern sum of squares (`sort_by="pattern"`), oriented so $\sum_i P_{ij} \ge 0$, and evaluated for variance accounted for, uniqueness, and residual matrix:

```math
\mathrm{SS}_j = \sum_{i=1}^p P_{ij} S_{ij}, \qquad h_i^2 = \sum_{j=1}^k P_{ij} S_{ij}, \qquad u_i = \max(M_{ii} - h_i^2,\; 0), \qquad E = M - P \Phi P^{\top}. \tag{1.2}
```

### 1.4 Goodness-of-Fit, Component Scores & Assumption Checks

- **Model chi-square (`_step_pca_rotate`):** With $\mathrm{df} = ((p - k)^2 - p - k) / 2 \ge 0$, forms $C_{\mathrm{full}} = P\Phi P^{\top} + \mathrm{diag}(u)$, rescales to correlation matrices $R_{\mathrm{cor}}$ and $C_{\mathrm{cor}}$ (projected via `nearest_pd`), and evaluates Bartlett-corrected discrepancy:

```math
F_{\min} = \max\!\left(0,\; \ln\lvert C_{\mathrm{cor}} \rvert - \ln\lvert R_{\mathrm{cor}} \rvert + \mathrm{tr}\!\left(R_{\mathrm{cor}} C_{\mathrm{cor}}^{-1}\right) - p\right), \qquad \chi^2 = \left(n - 1 - \frac{2p + 5}{6} - \frac{2k}{3}\right) F_{\min}. \tag{1.3}
```

- **Component scores (`_compute_pca_scores`):** Centers raw data (and scales by sample SD when using a correlation matrix), imputes isolated missing cells with column medians (leaving all-missing rows as `NaN`), and applies regression weights $W = M^{-1} S$, $\hat{F} = X_c W$.
- **KMO & Anti-Image (`step_kmo`):** Computes $Q = R^{-1}$, anti-image correlation $P_{ij} = Q_{ij} / \sqrt{Q_{ii} Q_{jj}}$, item $\mathrm{MSA}_i = \sum_{j \ne i} r_{ij}^2 / (\sum_{j \ne i} r_{ij}^2 + \sum_{j \ne i} P_{ij}^2)$, and overall KMO over all $i \ne j$.
- **Bartlett's test of sphericity (`step_bartlett`):** $\chi^2 = -(n - 1 - (2p + 5)/6)\ln\lvert R \rvert$ with $\mathrm{df} = p(p - 1)/2$.
- **Mardia's multivariate normality (`step_mardia`):** Delegates affine-invariant Mahalanobis computation to `jasp_stats.mardia_test` and rescales $b_{1,p}$ by $((n-1)/n)^3$ and $b_{2,p}$ by $((n-1)/n)^2$ to match `psych::mardia`'s $(n-1)$ divisor, reporting asymptotic skewness $\chi^2 = n b_{1,p}/6$, small-sample skewness $\chi^2$ correction with $\mathrm{df} = p(p+1)(p+2)/6$, and standard normal kurtosis $z = (b_{2,p} - p(p+2)) / \sqrt{8p(p+2)/n}$.

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `variables`, `dataType`, `sampleSize` | `variables`, `data_type`, `sample_size` | `[]`, `"raw"`, `200` | Input columns ($p \ge 2$), raw vs. square symmetric covariance matrix mode. |
| `componentCountMethod`, `manualNumberOfComponents`, `eigenvalueThreshold` | `component_count_method`, `manual_number_of_components`, `eigenvalue_threshold` | `"manual"`, `1`, `1.0` | Selects manual count, Kaiser/custom eigenvalue threshold, or Horn parallel analysis. |
| `parallelAnalysisThreshold`, `parallelAnalysisIterations`, `setSeed`, `seed` | `parallel_analysis_*`, `set_seed`, `seed` | `"percentile95"`, `100`, `False`, `1` | Parallel analysis quantile/mean cutoff, Monte Carlo replications, and optional CAS-cached seed. |
| `rotationMethod`, `rotationMethodOrthogonal`, `rotationMethodOblique` | `rotation_method*` | `"oblique"`, `"none"`, `"promax"` | Orthogonal (`none`, `varimax`, `quartimax`, `bentlerT`, `equamax`, `geominT`) vs. oblique (`promax`, `oblimin`, `simplimax`, `bentlerQ`, `biquartimin`, `cluster`, `geominQ`). |
| `baseDecompositionOn`, `naAction` | `base_decomposition_on`, `na_action` | `"correlationMatrix"`, `"pairwise"` | Correlation, covariance, or polychoric/tetrachoric matrix; pairwise vs. listwise missing handling. |
| `loadingsDisplayLimit`, `loadingOrder` | `loadings_display_limit`, `loading_order` | `0.4`, `"size"` | Blanks loadings with $\lvert \lambda \rvert < \text{limit}$; orders variables by dominant loading or input order. |
| `componentStructure`, `componentCorrelations`, `residualMatrix` | Matching `snake_case` fields | `False` | Optional structure matrix (oblique only), component correlation matrix $\Phi$ (oblique only), and residual matrix $E$. |
| `kaiserMeyerOlkinTest`, `bartlettTest`, `mardiaTest`, `antiImageCorrelationMatrix` | Matching `snake_case` fields | `False` | Assumption-check tables (Mardia runs only on raw data complete cases). |
| `screePlot`, `screePlotParallelAnalysis`, `pathDiagram` | Matching `snake_case` fields | `False`, `True`, `False` | Vega-Lite v6 scree plot (with optional PA overlay and threshold rule) and bipartite path diagram. |
| `scoreSavedToData`, `scoreSavedToDataPrefix` | `score_saved_to_data*` | `False`, `"PC"` | Appends regression component scores `"{prefix}_{1..k}"` to dataset (raw data only). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Data validation (`prepare_pca_efa_data`):** Rejects fewer than 2 variables, infinite values, $n < 3$, $n \le p$ in raw mode, variables with fewer than $p$ valid observations or zero variance, constant rows, non-finite pairwise correlations, collinear correlation matrices, and non-square/asymmetric/non-PSD covariance inputs.
2. **Ordinal / nominal encoding (`series_to_numeric_array`):** Preserves Polars `Enum` / `jasp.factor_levels` order when mapping non-numeric categories to 1-based ordinal codes for polychoric/polyserial estimation.
3. **CAS granularity (`@jasp.step`):** Extraction (`_step_pca_extract`) is decoupled from rotation (`_step_pca_rotate`), polychoric estimation (`step_poly_cor`), assumption checks (`step_kmo`, `step_bartlett`, `step_mardia`), and parallel analysis (`_step_parallel_analysis_cached` uses `cache="always"` when `set_seed=True` and bypasses cache when `set_seed=False`). Changing rotation, display cutoff, or loading order reuses cached extraction and polychoric matrices instantaneously.

---

## 4. Output Tables, Plots & Footnotes

- **Chi-Squared Test (`goodness_of_fit`):** Model discrepancy $\chi^2$, $\mathrm{df}$, and $p$ value (with unidentifiability footnote when $\mathrm{df} < 0$).
- **Component Loadings (`loadings`):** Pattern matrix (`PC1..PCk` unrotated, `RC1..RCk` rotated) plus `Uniqueness` column, blanking values below `loadingsDisplayLimit` and noting the applied rotation.
- **Component Loadings (Structure Matrix) (`structure`):** Shown when oblique and requested; notes covariance-scale interpretation when `baseDecompositionOn = "covarianceMatrix"`.
- **Component Characteristics (`eigen`):** Unrotated eigenvalues, proportion of variance, cumulative proportion, plus rotated `SumSq. Loadings` (noting pattern $\times$ structure product under oblique rotation), proportion, and cumulative variance.
- **Component Correlations (`correlations`) & Residual Matrix (`residual`):** Oblique factor correlation matrix $\Phi$ and symmetric residual matrix $M - P\Phi P^{\top}$.
- **Assumption Checks:** `Kaiser-Meyer-Olkin Test`, `Anti-Image Correlation Matrix` (lower triangle), `Bartlett's Test`, and 3-row `Mardia's Test of Multivariate Normality`.
- **Plots:** Theme-free Vega-Lite v6 `Scree Plot` (`jasp_graphs.scree_plot`) and rotated bipartite `Path Diagram` (`build_path_diagram`, showing loadings $\ge$ display limit, residual stubs, and dashed quadratic Bezier arcs for oblique correlations).

---

## 5. Known Differences vs. `jaspFactor` R & `psych`

| Area | `jaspFactor` R + `psych` / `GPArotation` | `jasp-factor` (Python NEO) |
|---|---|---|
| **Biquartimin Rotation** | `GPArotation::oblimin(..., gam = 0.5)` (`biquartimin` oblique criterion). | `_rotations.py` dispatches `"biquartimin"` to `_vgq_bimin` (Jennrich–Bentler bifactor oblique criterion on columns $2..k$). |
| **Polychoric Estimation** | `psych::mixedCor` using C/Fortran bivariate normal CDF and two-step smoothing. | `_common.py` uses 20-point Gauss–Legendre `bvn_cdf` (accuracy $< 10^{-12}$), bounded scalar MLE, and eigenvalue-floored `nearest_pd`. |
| **Parallel Analysis PRNG** | R Mersenne-Twister (`psych::fa.parallel`), with `setSeed` controlling `set.seed()`. | NumPy PCG64 `default_rng` (`cache="always"` when seeded, uncached fresh draws when unseeded). |
| **Path Diagram** | Static `semPlot::semPaths` layout. | Theme-free Vega-Lite v6 bipartite diagram (`_plots.py`) with interactive tooltips and edge-weight transparency. |
