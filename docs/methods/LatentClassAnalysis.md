# Methods Card: Latent Class Analysis (`latentClassAnalysis`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, multi-start log-space EM estimation, concomitant multinomial covariate regression, information criteria, contingency-table goodness-of-fit, empirical prevalence standard errors, tables, plots, and saved outputs in `jasp-factor` (`latent_class_analysis.py`) onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)) and `jasp-graphs`.

- **Analysis ID(s):** `latentClassAnalysis`
- **Source:** `python/modules/jasp-factor/src/jasp_factor/latent_class_analysis.py`, `_common.py`, `_plots.py`
- **Core Engines:** Pure NumPy/SciPy log-sum-exp EM & BFGS concomitant multinomial regression (`_lca_fit_k_impl`, `_em_single_start`, `_fit_concomitant_multinomial`), `jasp_stats.moments` (`safe_std`)
- **Reference R Implementation:** `jaspFactor` + `poLCA` (`poLCA`, `poLCA.se`)

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Polytomous Latent Class Model (`_em_single_start`)

Let $Y_{ij} \in \lbrace 0, \dots, C_j - 1 \rbrace$ denote the response of subject $i \in \lbrace 1, \dots, N \rbrace$ on categorical indicator $j \in \lbrace 1, \dots, J \rbrace$ ($J \ge 2$, $C_j \ge 2$), with missing entries encoded as $-1$. Under conditional independence given latent class $c \in \lbrace 1, \dots, K \rbrace$, the marginal log-likelihood over observed responses $\mathcal{O}_i = \lbrace j : Y_{ij} \ge 0 \rbrace$ is:

```math
\ell(\pi, \rho) = \sum_{i=1}^N \ln\!\left(\sum_{c=1}^K \pi_{ic} \prod_{j \in \mathcal{O}_i} \rho_{j, c, Y_{ij}}\right), \qquad \sum_{c=1}^K \pi_{ic} = 1, \qquad \sum_{m=0}^{C_j - 1} \rho_{j, c, m} = 1. \tag{1.1}
```

- **Without covariates:** $\pi_{ic} = \pi_c$ is constant across observations.
- **Concomitant-variable LCA (`covariates` non-empty, `_fit_concomitant_multinomial`):** Covariates $X$ are standardized column-wise using `safe_std(ddof=1)` and augmented with an intercept ($D = 1 + p_{\mathrm{cov}}$). Class-1 serves as the reference category ($\beta_1 = 0$), and class priors follow multinomial logistic regression optimized in the M-step via BFGS with a tiny $10^{-5}\lVert B \rVert_F^2$ ridge penalty for separation stability:

```math
\pi_{ic} = \frac{\exp(x_i^{\top}\beta_c)}{1 + \sum_{r=2}^K \exp(x_i^{\top}\beta_r)}, \qquad c = 2, \dots, K. \tag{1.2}
```

### 1.2 Multi-Start Initialization & EM Algorithm (`_lca_fit_k_impl`)

For each model $k \in \lbrace 1, \dots, K \rbrace$:
- **Warm starts ($k > 1$):** Runs (1) a deterministic SVD + farthest-first k-modes Lloyd warm-start with Laplace smoothing (`_deterministic_kmodes_init`), (2) two Dirichlet perturbations around the k-modes solution (scales `4.0` and `1.5`), (3) two sparse $\mathrm{Dirichlet}(0.35)$ starts, plus (4) `numberOfRandomStarts` uniform $\mathrm{Dirichlet}(1)$ starts, retaining the highest converged log-likelihood.
- **E-step (log-sum-exp stabilized):** Evaluates posterior class membership probabilities $\gamma_{ic} = P(Z_i = c \mid Y_i, x_i)$ using observed indicators only (`naAction = "include"` handles missing indicators via FIML-style ignorable missingness; `"listwise"` removes incomplete rows beforehand). Terminates when $\lvert \ell^{(t)} - \ell^{(t-1)} \rvert < 10^{-10}$ or after `maxIterations`.
- **M-step:** Updates $\rho_{j,c,m} = \frac{\sum_{i : Y_{ij} = m} \gamma_{ic}}{\sum_{i : Y_{ij} \ge 0} \gamma_{ic}}$ and either $\pi_c = \frac{1}{N}\sum_{i=1}^N \gamma_{ic}$ or $\hat{B}$ via `_fit_concomitant_multinomial`.
- **Modal classification:** Assigns each observation to $\hat{c}_i = \arg\max_c \gamma_{ic}$ and reports modal class proportions $\frac{1}{N}\sum_i \mathbb{I}(\hat{c}_i = c)$.

### 1.3 Information Criteria, Goodness-of-Fit, Entropy & Prevalence SEs

With free parameter count $n_{\mathrm{par}} = (K - 1)(1 + p_{\mathrm{cov}}) + K \sum_{j=1}^J (C_j - 1)$ and total cells $W = \prod_{j=1}^J C_j$:

```math
\mathrm{AIC} = -2\ell + 2 n_{\mathrm{par}}, \qquad \mathrm{BIC} = -2\ell + n_{\mathrm{par}} \ln N, \tag{1.3}
```

```math
\mathrm{SABIC} = -2\ell + n_{\mathrm{par}} \ln\!\left(\frac{N + 2}{24}\right), \qquad \mathrm{CAIC} = -2\ell + n_{\mathrm{par}}(\ln N + 1). \tag{1.4}
```

- **Contingency-table $G^2$ and Pearson $\chi^2$ (`_compute_gof_stats`):** Evaluated over complete-indicator response patterns ($N_c$ cases) with residual degrees of freedom $\mathrm{df} = \min(N, W - 1) - n_{\mathrm{par}}$ (using exact full-table enumeration for $W \le 100000$ and observed-pattern summation with remaining expected mass for $W > 100000$):

```math
G^2 = 2 \sum_{r : O_r > 0} O_r \ln\frac{O_r}{E_r}, \qquad \chi^2 = \sum_{r : E_r > 0} \frac{(O_r - E_r)^2}{E_r}. \tag{1.5}
```

- **Relative classification entropy ($K > 1$):** $R_{\mathrm{ent}}^2 = 1 - \frac{-\sum_{i=1}^N \sum_{c=1}^K \gamma_{ic} \ln \gamma_{ic}}{N \ln K} \in [0, 1]$ (computed internally; `None` for $K = 1$).
- **Class prevalence standard errors (`_empirical_pi_se`):** Matches `poLCA:::poLCA.se` for models without covariates ($K > 1$, `None` when covariates are present) by forming the empirical outer-product score information matrix $I = S^{\top} S$ in logit parameterization, inverting via Moore–Penrose pseudoinverse (`rcond = sqrt(eps)`), and applying the softmax Jacobian $J_{\pi} = (\mathrm{diag}(\pi) - \pi\pi^{\top})_{:, 2:K}$: $\mathrm{SE}(\hat{\pi}_c) = \sqrt{(J_{\pi} V_{\beta} J_{\pi}^{\top})_{cc}}$.

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `indicators`, `covariates` | `indicators`, `covariates` | `[]`, `[]` | Categorical manifest items ($J \ge 2$, $\ge 2$ observed categories each) and optional concomitant predictors. |
| `numberOfClasses`, `modelSelection`, `selectedClasses` | `number_of_classes`, `model_selection`, `selected_classes` | `1`, `"all"`, `1` | Fits $k = 1, \dots, K$; displays all models, lowest-BIC, lowest-AIC, or manually selected $k$. |
| `numberOfRandomStarts` (`nrep`), `maxIterations`, `setSeed`, `seed` | `number_of_random_starts`, `max_iterations`, `set_seed`, `seed` | `1`, `1000`, `False`, `1` | Multi-start EM budget, convergence iteration cap, and optional CAS-cached RNG seed. |
| `naAction` (`missingValues`) | `na_action` | `"include"` | `"include"` uses observed indicators per row (covs still require complete rows); `"listwise"` drops any incomplete row. |
| `itemResponseProbabilities`, `itemResponseProbabilitiesPlot*` | Matching `snake_case` fields | Table `True`, Plot `False`, rotation/legend `False` | Per-indicator conditional response probability tables and faceted profile bar charts. |
| `numberOfClassesSavedToData`, `classProbabilitySavedToData*`, `classificationSavedToData*` | Matching `snake_case` fields | `1`, `False`, `"classProb"`, `False`, `"classAssignment"` | Appends posterior class probabilities `"{prefix}_C{1..k}"` (scale) and modal class column (nominal) to dataset. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Indicator encoding & level ordering (`_encode_indicator_series`):** Preserves Polars `Enum` category order verbatim; sorts distinct numeric values numerically and plain string categories lexicographically; encodes missing values as `-1`. Requires $J \ge 2$ indicators, each with $\ge 2$ observed categories, and $\ge 2$ eligible cases.
2. **Covariate handling:** Rows with missing covariates are excluded regardless of `naAction`; retained covariates are z-standardized with `safe_std(ddof=1)` (zero-SD columns scaled by `1.0`).
3. **CAS granularity (`@jasp.step`):** Loops over $k = 1, \dots, K$ **outside** `_step_lca_fit_k` so increasing `numberOfClasses` from $K$ to $K + 1$ reuses cached models $1, \dots, K$ when `set_seed = True` (`cache="always"`). When `set_seed = False`, calls uncached `_lca_fit_k_impl` with fresh entropy. Toggling `modelSelection`, `selectedClasses`, tables, or plots never refits any EM model.

---

## 4. Output Tables, Plots & Footnotes

- **Model Fit (`fit`):** Comparison table across $k = 1, \dots, K$ reporting `Classes`, `AIC`, `BIC`, `Log-likelihood`, $G^2$, `df`, and complete-indicator `N`.
- **Class Prevalences (`prevalences` or `model_k/prevalences`):** Per-class `Proportion` ($\hat{\pi}_c$), empirical `SE` (blank when $k = 1$ or covariates are active), and `Modal proportion`.
- **Item-Response Probabilities (`probs/v{i}`):** One table per indicator (decoded via `data.display_name`) with rows `Class 1..k` and columns for each ordered response category.
- **Item-Response Probabilities Plot (`plots/item_probs`):** Theme-free Vega-Lite v6 faceted grouped bar chart (`build_lca_profile_plot`) stratified by class row, with `[0, 1]` probability scale, optional $-45^{\circ}$ x-label rotation, and optional category legend.
- **Saved dataset columns:** Scale columns `{prefix}_C1..C{k}` (posterior probabilities) and nominal column `{classificationSavedToDataColumn}` with levels `Class 1..k`.

---

## 5. Known Differences vs. `jaspFactor` R & `poLCA`

| Area | `jaspFactor` R + `poLCA` | `jasp-factor` (Python NEO) |
|---|---|---|
| **Initialization & Local Optima** | `poLCA` uses random uniform Dirichlet starts (`nrep` starts, default 1), which can land in local EM maxima on multi-class models. | `_lca_fit_k_impl` augments `numberOfRandomStarts` uniform starts with a deterministic SVD/k-modes warm-start, two Dirichlet perturbations around it, and two sparse starts (`alpha = 0.35`) for $k > 1$. |
| **Concomitant Multinomial M-Step** | `poLCA` uses Newton–Raphson without regularization, which can diverge under quasi-complete separation. | `_fit_concomitant_multinomial` uses BFGS with a $10^{-5}\lVert B \rVert_F^2$ ridge penalty on standardized covariates. |
| **Additional Fit Metrics & LMR / BLRT** | `jaspFactor` displays AIC, BIC, Log-likelihood, $G^2$, df, and $N$ in the Model Fit table (no LMR or BLRT test). | `latent_class_analysis.py` computes `SABIC`, `CAIC`, Pearson $\chi^2$, and relative entropy internally alongside the exact `jaspFactor` 7-column `Model Fit` table (no LMR/BLRT). |
| **Profile Plot** | Static `ggplot2` faceted bar chart. | Theme-free Vega-Lite v6 faceted grouped bar chart (`_plots.py`) with interactive tooltips. |
