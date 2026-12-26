"""Shared utilities, QML coercion, D11 `_end` safety, correlations, assumptions, and PA/MAP steps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from scipy import optimize, stats

import jasp

VarMeasureType = Literal["scale", "ordinal", "nominal"]

# 20-point Gauss-Legendre nodes/weights on [-1, 1] for vectorized bivariate normal CDF
_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)


# ── QML Unwrapping & Coercion Helpers ────────────────────────────────────────


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML variable/list payloads like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val
    ):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(unwrap_qml(v[0]) or "") if v else ""
    return str(v)


def coerce_float(val: Any, default: float | None = None) -> Any:
    v = unwrap_qml(val)
    if v is None or v == "":
        return default
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return default
    return val


def normalize_ci_level(val: Any) -> Any:
    v = coerce_float(val, val)
    if isinstance(v, (int, float)) and 1.0 < float(v) <= 100.0:
        return float(v) / 100.0
    return v


def extract_var_types_from_envelope(data: Any, field_name: str = "variables") -> Any:
    """Populate `<field>_types` from QML `{'value': [...], 'types': [...]}` envelope."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    raw = out.get(field_name)
    types_key = f"{field_name}.types"
    snake_types_key = f"{field_name}_types"
    if (
        isinstance(raw, dict)
        and "types" in raw
        and types_key not in out
        and snake_types_key not in out
    ):
        t_raw = raw.get("types")
        if isinstance(t_raw, list):
            out[types_key] = [str(t) for t in t_raw]
        elif isinstance(t_raw, str):
            out[types_key] = [t_raw]
    return out


# ── D11 Display Names & Safe Alias Mapping ───────────────────────────────────


def disp_name(data: jasp.Dataset, col: str) -> str:
    if not col:
        return ""
    try:
        out = data.display_name(col)
    except Exception:
        out = col
    if out.startswith("jasp_enc_hex_"):
        dec = jasp.decode_jasp_token(out)
        if dec:
            return dec
    return out


@dataclass
class AliasMap:
    tokens: list[str]
    safe: list[str]
    display: list[str]
    token_to_safe: dict[str, str]
    safe_to_token: dict[str, str]
    safe_to_display: dict[str, str]
    token_to_disp: dict[str, str]


def make_alias_map(cols: Sequence[str], data: jasp.Dataset, prefix: str = "v") -> AliasMap:
    uniq = list(dict.fromkeys(str(c) for c in cols if c))
    safe = [f"{prefix}{i + 1}" for i in range(len(uniq))]
    display = [disp_name(data, c) for c in uniq]
    return AliasMap(
        tokens=uniq,
        safe=safe,
        display=display,
        token_to_safe=dict(zip(uniq, safe)),
        safe_to_token=dict(zip(safe, uniq)),
        safe_to_display=dict(zip(safe, display)),
        token_to_disp=dict(zip(uniq, display)),
    )


def resolve_var_types(
    cols: Sequence[str],
    declared_types: Sequence[str],
    df: pl.DataFrame,
) -> list[VarMeasureType]:
    resolved: list[VarMeasureType] = []
    for idx, col in enumerate(cols):
        decl = declared_types[idx].lower() if idx < len(declared_types) else ""
        if decl in ("scale", "ordinal", "nominal"):
            resolved.append(decl)  # type: ignore[arg-type]
        elif col.endswith("_ordinal"):
            resolved.append("ordinal")
        elif col.endswith("_nominal"):
            resolved.append("nominal")
        elif col.endswith("_scale"):
            resolved.append("scale")
        else:
            dt = df.schema.get(col)
            if dt is not None and (
                isinstance(dt, (pl.Categorical, pl.Enum))
                or dt in (pl.String, pl.Utf8, pl.Boolean)
            ):
                resolved.append("nominal")
            else:
                resolved.append("scale")
    return resolved


def series_to_numeric_array(series: pl.Series) -> np.ndarray:
    """Convert a Polars Series (numeric, boolean, categorical/enum, or numeric-string) to float64 with NaN for nulls."""
    dt = series.dtype
    if dt.is_float() or dt.is_integer():
        arr = series.cast(pl.Float64, strict=False).to_numpy()
        return np.asarray(arr, dtype=np.float64)
    if dt == pl.Boolean:
        vals = [np.nan if v is None else (1.0 if v else 0.0) for v in series.to_list()]
        return np.asarray(vals, dtype=np.float64)

    raw_list = series.cast(pl.String, strict=False).to_list()
    out = np.full(len(raw_list), np.nan, dtype=np.float64)
    non_miss_idx: list[int] = []
    non_miss_str: list[str] = []
    all_numeric = True
    parsed_nums: list[float] = []

    for i, val in enumerate(raw_list):
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        non_miss_idx.append(i)
        non_miss_str.append(s)
        if all_numeric:
            try:
                parsed_nums.append(float(s))
            except ValueError:
                all_numeric = False

    if not non_miss_idx:
        return out

    if all_numeric:
        for i, fv in zip(non_miss_idx, parsed_nums):
            out[i] = fv
        return out

    if isinstance(dt, pl.Enum):
        cats = [str(c) for c in dt.categories.to_list()]
        lvls = cats
    else:
        lvls = sorted(set(non_miss_str))
    code_map = {lv: float(idx + 1) for idx, lv in enumerate(lvls)}
    for i, s in zip(non_miss_idx, non_miss_str):
        out[i] = code_map[s]
    return out


# ── Pairwise Covariance/Correlation & Nearest-PD ─────────────────────────────


def nearest_pd(mat: np.ndarray, *, corr: bool = True, eps: float = 1e-8) -> np.ndarray:
    """Project a symmetric matrix onto the positive definite cone (Higham / eigenvalue clip + unit diag)."""
    A = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(A)
    if np.all(evals > eps):
        if corr:
            d = np.sqrt(np.maximum(np.diag(A), 1e-12))
            A = A / np.outer(d, d)
            np.fill_diagonal(A, 1.0)
        return A
    evals_clip = np.maximum(evals, eps)
    A_pd = (evecs * evals_clip[None, :]) @ evecs.T
    A_pd = 0.5 * (A_pd + A_pd.T)
    if corr:
        d = np.sqrt(np.maximum(np.diag(A_pd), 1e-12))
        A_pd = A_pd / np.outer(d, d)
        np.fill_diagonal(A_pd, 1.0)
    return A_pd


def safe_std(arr: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-invariant standard deviation avoiding overflow on 1e200 and underflow on 1e-200."""
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    if n <= ddof or not bool(np.all(np.isfinite(a))):
        return float("nan")
    if bool(np.all(a == a[0])):
        return 0.0
    mu = float(np.mean(a))
    if not math.isfinite(mu):
        s_abs = float(np.max(np.abs(a)))
        if s_abs == 0.0 or not math.isfinite(s_abs):
            return float("nan")
        mu = float(np.mean(a / s_abs)) * s_abs
    d = a - mu
    sc = float(np.max(np.abs(d)))
    if sc == 0.0:
        return 0.0
    if not math.isfinite(sc):
        return float("nan")
    ds = d / sc
    return float(sc * math.sqrt(float(np.dot(ds, ds)) / float(n - ddof)))


def safe_var(arr: np.ndarray, *, ddof: int = 1) -> float:
    sd = safe_std(arr, ddof=ddof)
    if not math.isfinite(sd):
        return float("nan")
    with np.errstate(over="ignore"):
        return float(np.float64(sd) ** 2)


def pairwise_cov_cor(
    X: np.ndarray, *, corr: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise complete-observations correlation or covariance matrix and pair count matrix."""
    n, p = X.shape
    finite = np.isfinite(X)
    if np.all(finite):
        Xc = X - np.mean(X, axis=0, keepdims=True)
        counts = np.full((p, p), n, dtype=np.int64)
        if not corr:
            cov = (Xc.T @ Xc) / max(n - 1, 1)
            cov = 0.5 * (cov + cov.T)
            return cov, counts
        col_scale = np.max(np.abs(Xc), axis=0, keepdims=True)
        col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
        Xc_s = Xc / col_scale
        gram = Xc_s.T @ Xc_s
        gram = 0.5 * (gram + gram.T)
        d = np.diag(gram)
        zero = d <= 0.0
        sd = np.sqrt(np.where(zero, 1.0, d))
        R = gram / np.outer(sd, sd)
        if np.any(zero):
            R[zero, :] = np.nan
            R[:, zero] = np.nan
        np.fill_diagonal(R, 1.0)
        return np.clip(R, -1.0, 1.0), counts

    mat = np.full((p, p), np.nan, dtype=np.float64)
    counts = np.zeros((p, p), dtype=np.int64)
    for i in range(p):
        valid_i = finite[:, i]
        counts[i, i] = int(np.sum(valid_i))
        if counts[i, i] >= 2:
            xi = X[valid_i, i]
            mat[i, i] = 1.0 if corr else safe_var(xi, ddof=1)
        for j in range(i + 1, p):
            both = valid_i & finite[:, j]
            m = int(np.sum(both))
            counts[i, j] = counts[j, i] = m
            if m < 2:
                continue
            xi = X[both, i]
            xj = X[both, j]
            xi_c = xi - np.mean(xi)
            xj_c = xj - np.mean(xj)
            if corr:
                sx = float(np.max(np.abs(xi_c)))
                sy = float(np.max(np.abs(xj_c)))
                if sx <= 0.0 or sy <= 0.0:
                    v = np.nan
                else:
                    xi_s = xi_c / sx
                    xj_s = xj_c / sy
                    denom = math.sqrt(float(np.dot(xi_s, xi_s))) * math.sqrt(float(np.dot(xj_s, xj_s)))
                    v = (float(np.dot(xi_s, xj_s)) / denom) if denom > 0.0 else np.nan
                if math.isfinite(v):
                    v = max(-1.0, min(1.0, v))
            else:
                v = float(np.dot(xi_c, xj_c)) / max(m - 1, 1)
            mat[i, j] = mat[j, i] = v
    return mat, counts


def cov_to_cor(S: np.ndarray) -> np.ndarray:
    S = 0.5 * (S + S.T)
    d = np.diag(S)
    zero = d <= 0.0
    sd = np.sqrt(np.where(zero, 1.0, d))
    R = S / np.outer(sd, sd)
    R = 0.5 * (R + R.T)
    if np.any(zero):
        R[zero, :] = 0.0
        R[:, zero] = 0.0
    np.fill_diagonal(R, 1.0)
    return np.clip(R, -1.0, 1.0)


# ── Polychoric / Tetrachoric / Polyserial Correlation (Olsson 1979) ──────────


def bvn_cdf(a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
    """Vectorized bivariate normal CDF P(X <= a, Y <= b; rho) accurate to < 1e-12."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    a_fin = np.isfinite(a_arr)
    b_fin = np.isfinite(b_arr)
    a_safe = np.where(a_fin, a_arr, 0.0)
    b_safe = np.where(b_fin, b_arr, 0.0)

    r_clip = float(np.clip(rho, -0.9999999, 0.9999999))
    asin_r = math.asin(r_clip)
    theta = 0.5 * asin_r * (_GL_X + 1.0)
    sin_t = np.sin(theta)
    cos2_t = np.cos(theta) ** 2

    a_ex = a_safe[..., None]
    b_ex = b_safe[..., None]
    exponent = -(a_ex * a_ex + b_ex * b_ex - 2.0 * a_ex * b_ex * sin_t) / (2.0 * cos2_t)
    integral = 0.5 * asin_r * np.sum(_GL_W * np.exp(exponent), axis=-1) / (2.0 * math.pi)

    pa = np.where(a_arr == -np.inf, 0.0, np.where(a_arr == np.inf, 1.0, stats.norm.cdf(a_safe)))
    pb = np.where(b_arr == -np.inf, 0.0, np.where(b_arr == np.inf, 1.0, stats.norm.cdf(b_safe)))
    res = pa * pb + integral
    res = np.where((a_arr == -np.inf) | (b_arr == -np.inf), 0.0, res)
    res = np.where((a_arr == np.inf) & (b_arr == np.inf), 1.0, res)
    res = np.where((a_arr == np.inf) & b_fin, pb, res)
    res = np.where((b_arr == np.inf) & a_fin, pa, res)
    return np.clip(res, 0.0, 1.0)


def _polychoric_pair(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 3:
        raise ValueError("Insufficient pairwise observations for polychoric correlation.")
    ux, ix = np.unique(xv, return_inverse=True)
    uy, iy = np.unique(yv, return_inverse=True)
    r_cnt, c_cnt = len(ux), len(uy)
    if r_cnt < 2 or c_cnt < 2:
        raise ValueError("Variables must have at least 2 observed response categories.")

    tab = np.zeros((r_cnt, c_cnt), dtype=np.float64)
    np.add.at(tab, (ix, iy), 1.0)
    # Apply 0.5 continuity correction on 2x2 tables with zero cells (psych::tetrachoric convention)
    if r_cnt == 2 and c_cnt == 2 and np.any(tab == 0.0):
        tab = np.where(tab == 0.0, 0.5, tab)

    tot = float(np.sum(tab))
    row_p = np.cumsum(np.sum(tab, axis=1) / tot)[:-1]
    col_p = np.cumsum(np.sum(tab, axis=0) / tot)[:-1]
    row_p = np.clip(row_p, 1e-6, 1.0 - 1e-6)
    col_p = np.clip(col_p, 1e-6, 1.0 - 1e-6)

    tau_x = np.concatenate(([-np.inf], stats.norm.ppf(row_p), [np.inf]))
    tau_y = np.concatenate(([-np.inf], stats.norm.ppf(col_p), [np.inf]))

    a_hi = tau_x[1:][:, None]
    a_lo = tau_x[:-1][:, None]
    b_hi = tau_y[1:][None, :]
    b_lo = tau_y[:-1][None, :]
    nz = tab > 0.0
    tab_nz = tab[nz]

    def neg_ll(rho: float) -> float:
        p_cell = (
            bvn_cdf(a_hi, b_hi, rho)
            - bvn_cdf(a_lo, b_hi, rho)
            - bvn_cdf(a_hi, b_lo, rho)
            + bvn_cdf(a_lo, b_lo, rho)
        )
        p_nz = np.maximum(p_cell[nz], 1e-15)
        return -float(np.sum(tab_nz * np.log(p_nz)))

    res = optimize.minimize_scalar(neg_ll, bounds=(-0.999, 0.999), method="bounded")
    return float(res.x)


def _polyserial_pair(x_cont: np.ndarray, y_ord: np.ndarray) -> float:
    """Two-step polyserial correlation matching `psych::polyserial`."""
    y_fin = np.isfinite(y_ord)
    yv_all = y_ord[y_fin]
    n_cases = int(len(y_ord))
    if len(yv_all) < 3 or n_cases < 2:
        raise ValueError("Insufficient observations for polyserial correlation.")
    sd_y = safe_std(yv_all, ddof=1)
    if not math.isfinite(sd_y) or sd_y <= 0.0:
        raise ValueError("Ordinal variable has zero variance.")

    uy, counts = np.unique(yv_all, return_counts=True)
    if len(uy) < 2:
        raise ValueError("Ordinal variable must have at least 2 observed categories.")
    if np.all(np.abs(uy - np.round(uy)) < 1e-12):
        lo_k = int(round(float(uy[0])))
        hi_k = int(round(float(uy[-1])))
        if 1 <= (hi_k - lo_k + 1) <= 10000:
            full_counts = np.zeros(hi_k - lo_k + 1, dtype=np.float64)
            for val, cnt in zip(uy, counts):
                full_counts[int(round(float(val))) - lo_k] = float(cnt)
        else:
            full_counts = counts.astype(np.float64)
    else:
        full_counts = counts.astype(np.float64)

    freq = np.cumsum(full_counts / float(len(yv_all)))[:-1]
    freq = np.clip(freq, 1e-12, 1.0 - 1e-12)
    stau = float(np.sum(stats.norm.pdf(stats.norm.ppf(freq))))
    if stau <= 0.0:
        raise ValueError("Degenerate ordinal thresholds in polyserial correlation.")

    mask = np.isfinite(x_cont) & y_fin
    if int(np.sum(mask)) < 3:
        raise ValueError("Insufficient pairwise observations for polyserial correlation.")
    xv = x_cont[mask]
    yv = y_ord[mask]
    xc = xv - float(np.mean(xv))
    yc = yv - float(np.mean(yv))
    sx = float(np.max(np.abs(xc)))
    sy = float(np.max(np.abs(yc)))
    if sx <= 0.0 or sy <= 0.0:
        raise ValueError("Continuous or ordinal variable has zero variance.")
    xcs = xc / sx
    ycs = yc / sy
    denom = math.sqrt(float(np.dot(xcs, xcs))) * math.sqrt(float(np.dot(ycs, ycs)))
    rxy = float(np.dot(xcs, ycs) / denom) if denom > 0.0 else 0.0
    rps = rxy * math.sqrt((n_cases - 1.0) / float(n_cases)) * (sd_y / stau)
    return max(-1.0, min(1.0, rps))


class PolyCorError(ValueError):
    """Structured polychoric/tetrachoric failure carrying failing column indices instead of UI labels."""

    def __init__(self, detail: str, missing_cat_indices: tuple[int, ...] = ()) -> None:
        super().__init__(detail)
        self.detail = detail
        self.missing_cat_indices = missing_cat_indices


@jasp.step(cache="auto")
def step_poly_cor(
    X: np.ndarray,
    var_types: tuple[str, ...],
) -> np.ndarray:
    """Compute mixed/polychoric/tetrachoric correlation matrix (`psych::mixedCor`, UI-label-free)."""
    p = X.shape[1]
    R = np.eye(p, dtype=np.float64)
    try:
        for i in range(p):
            ti = var_types[i]
            for j in range(i + 1, p):
                jasp.check_cancelled()
                tj = var_types[j]
                if ti == "scale" and tj == "scale":
                    sub = X[:, [i, j]]
                    ok = np.all(np.isfinite(sub), axis=1)
                    if np.sum(ok) < 3:
                        raise ValueError("Insufficient pairwise complete observations.")
                    xc = sub[ok, 0] - float(np.mean(sub[ok, 0]))
                    yc = sub[ok, 1] - float(np.mean(sub[ok, 1]))
                    sx = float(np.max(np.abs(xc)))
                    sy = float(np.max(np.abs(yc)))
                    if sx <= 0.0 or sy <= 0.0:
                        raise ValueError("Zero variance in scale pair.")
                    xcs = xc / sx
                    ycs = yc / sy
                    rho = float(
                        np.dot(xcs, ycs)
                        / (math.sqrt(float(np.dot(xcs, xcs))) * math.sqrt(float(np.dot(ycs, ycs))))
                    )
                elif ti == "scale" and tj in ("ordinal", "nominal"):
                    rho = _polyserial_pair(X[:, i], X[:, j])
                elif ti in ("ordinal", "nominal") and tj == "scale":
                    rho = _polyserial_pair(X[:, j], X[:, i])
                else:
                    rho = _polychoric_pair(X[:, i], X[:, j])
                if not math.isfinite(rho):
                    raise ValueError("Non-finite correlation estimate.")
                R[i, j] = R[j, i] = max(-1.0, min(1.0, rho))
    except Exception as exc:
        ord_idx = [idx for idx, t in enumerate(var_types) if t in ("ordinal", "nominal")]
        missing_idx: tuple[int, ...] = ()
        if ord_idx:
            n_lvls = [len(np.unique(X[np.isfinite(X[:, idx]), idx])) for idx in ord_idx]
            max_l = max(n_lvls)
            missing_idx = tuple(idx for idx, nl in zip(ord_idx, n_lvls) if nl < max_l)
        raise PolyCorError(str(exc), missing_cat_indices=missing_idx) from exc

    return nearest_pd(R, corr=True, eps=1e-6)


def compute_poly_cor(
    X: np.ndarray,
    var_types: tuple[str, ...],
    disp_names: Sequence[str],
) -> np.ndarray:
    """Call UI-label-free `step_poly_cor` and format display names only on error."""
    try:
        return step_poly_cor(X, var_types)
    except PolyCorError as exc:
        if exc.missing_cat_indices:
            missing_cats = [disp_names[idx] for idx in exc.missing_cat_indices]
            raise ValueError(
                "Unfortunately, the estimation of the polychoric/tetrachoric correlation "
                f"matrix failed. This might be due to variable(s) {', '.join(missing_cats)} "
                f"not having the full range of response categories. ({exc.detail})"
            ) from exc
        raise ValueError(
            "Unfortunately, the estimation of the polychoric/tetrachoric correlation "
            f"matrix failed. This is likely due to a small sample size. ({exc.detail})"
        ) from exc


# ── PCA / EFA / NoF Shared Data Preparation ────────────────────────────────


@dataclass
class PreparedMatrixData:
    X: np.ndarray | None
    cov_mat: np.ndarray | None
    var_types: tuple[str, ...]
    amap: AliasMap
    n_obs: int
    complete_mask: np.ndarray
    nrow_all: int
    rids: list[int] | None


def prepare_pca_efa_data(
    data: jasp.Dataset,
    vars_list: Sequence[str],
    *,
    declared_types: Sequence[str] = (),
    data_type: str = "raw",
    na_action: str = "pairwise",
    sample_size: int = 200,
    manual_count: int | None = None,
    count_label: str = "components",
) -> PreparedMatrixData:
    sub = data.select(list(vars_list))
    df = sub.to_polars()
    var_types = tuple(resolve_var_types(vars_list, declared_types, df))
    amap = make_alias_map(vars_list, data, prefix="v")

    if data_type == "varianceCovariance":
        p = len(vars_list)
        if df.height != p:
            all_cols = list(data.columns)
            # Match by token or display name
            col_lookup = {c: i for i, c in enumerate(all_cols)}
            idx = [col_lookup.get(v, -1) for v in vars_list]
            if df.height == len(all_cols) and all(i >= 0 for i in idx):
                df = df[idx]
            else:
                raise ValueError(
                    "Input data does not seem to be a square matrix. "
                    "Please check the format of the input data."
                )
        cols_num = [series_to_numeric_array(df.get_column(v)) for v in vars_list]
        mat = np.column_stack(cols_num)
        if not np.all(np.isfinite(mat)):
            raise ValueError(
                "Input covariance matrix contains missing or non-finite values."
            )
        if float(np.max(np.abs(mat - mat.T))) > 1e-8:
            raise ValueError(
                "Input data does not seem to be a symmetric matrix. "
                "Please check the format of the input data and the order of the variables."
            )
        mat = 0.5 * (mat + mat.T)
        if np.any(np.diag(mat) <= 0.0):
            raise ValueError(
                "Variance-covariance matrix has non-positive diagonal variances."
            )
        ev = np.linalg.eigvalsh(mat)
        if np.any(ev < -1e-7):
            raise ValueError("Variance-covariance matrix is not positive semi-definite.")
        if manual_count is not None and manual_count > p:
            raise ValueError(
                f"Too many {count_label} requested ({manual_count}) for the amount of included variables ({p})."
            )
        return PreparedMatrixData(
            X=None,
            cov_mat=mat,
            var_types=var_types,
            amap=amap,
            n_obs=int(sample_size),
            complete_mask=np.ones(p, dtype=bool),
            nrow_all=p,
            rids=None,
        )

    rids = sub.base_row_ids()
    cols_num = [series_to_numeric_array(df.get_column(v)) for v in vars_list]
    X = np.column_stack(cols_num)

    for j in range(X.shape[1]):
        if np.any(np.isinf(X[:, j])):
            raise ValueError(
                f"Variable '{amap.display[j]}' contains infinite values."
            )

    complete_mask = np.all(np.isfinite(X), axis=1)
    nrow_all = X.shape[0]
    if na_action == "listwise":
        X = X[complete_mask]

    n, p = X.shape
    if manual_count is not None and manual_count > p:
        raise ValueError(
            f"Too many {count_label} requested ({manual_count}) for the amount of included variables ({p})."
        )
    if n < 3:
        raise ValueError(f"Not enough valid cases ({n}) to run this analysis.")
    if n <= p:
        raise ValueError(
            "Not more cases than number of variables. Is your data a variance-covariance matrix?"
        )

    for j in range(p):
        col = X[:, j]
        valid = col[np.isfinite(col)]
        if len(valid) < p:
            raise ValueError(
                f"Data not valid: too many missing values in variable '{amap.display[j]}'."
            )
        sd_col = safe_std(valid, ddof=1)
        if not math.isfinite(sd_col) or sd_col == 0.0:
            raise ValueError(
                f"Data not valid: variable '{amap.display[j]}' has zero variance."
            )

    # Check row variance
    row_has_nonconst = False
    for r_i in range(n):
        row_v = X[r_i, :]
        fv = row_v[np.isfinite(row_v)]
        if len(fv) >= 2 and safe_std(fv, ddof=1) > 0.0:
            row_has_nonconst = True
            break
    if not row_has_nonconst:
        raise ValueError("Data not valid: variance is zero in each row.")

    cor_chk, _ = pairwise_cov_cor(X, corr=True)
    if not np.all(np.isfinite(cor_chk)):
        raise ValueError(
            "Correlation matrix could not be computed due to missing pairwise overlap or zero variance."
        )
    if float(np.max(np.abs(cor_chk - 1.0))) < 1e-12:
        raise ValueError("Data not valid: all variables are collinear.")

    return PreparedMatrixData(
        X=X,
        cov_mat=None,
        var_types=var_types,
        amap=amap,
        n_obs=int(n),
        complete_mask=complete_mask,
        nrow_all=int(nrow_all),
        rids=rids,
    )


# ── Assumption Checks (KMO, Bartlett, Mardia) ────────────────────────────────


@jasp.step(cache="auto")
def step_kmo(R: np.ndarray) -> dict[str, Any]:
    """Kaiser-Meyer-Olkin Measure of Sampling Adequacy & Anti-Image Correlation Matrix."""
    R_clean = np.asarray(R, dtype=np.float64)
    p = R_clean.shape[0]
    try:
        Q = np.linalg.inv(R_clean)
    except np.linalg.LinAlgError:
        Q = np.linalg.pinv(R_clean)
    d = np.sqrt(np.maximum(np.diag(Q), 1e-15))
    P_anti = Q / np.outer(d, d)
    P_anti = 0.5 * (P_anti + P_anti.T)
    np.fill_diagonal(P_anti, 1.0)

    R2 = R_clean * R_clean
    P2 = P_anti * P_anti
    np.fill_diagonal(R2, 0.0)
    np.fill_diagonal(P2, 0.0)

    r_sum_i = np.sum(R2, axis=1)
    p_sum_i = np.sum(P2, axis=1)
    denom_i = r_sum_i + p_sum_i
    msai = [
        float(r_sum_i[i] / denom_i[i]) if denom_i[i] > 0.0 else 0.0
        for i in range(p)
    ]
    r_tot = float(np.sum(R2))
    p_tot = float(np.sum(P2))
    overall = (r_tot / (r_tot + p_tot)) if (r_tot + p_tot) > 0.0 else 0.0
    return {
        "overall": float(overall),
        "msai": msai,
        "anti_image": P_anti.tolist(),
    }


@jasp.step(cache="auto")
def step_bartlett(R: np.ndarray, n_obs: int) -> dict[str, Any]:
    """Bartlett's test of sphericity (`psych::cortest.bartlett`)."""
    R_clean = np.asarray(R, dtype=np.float64)
    p = R_clean.shape[0]
    if n_obs < 3:
        raise ValueError(f"Not enough valid cases ({n_obs}) to run this analysis")
    if p > n_obs:
        raise ValueError("Data not valid: there are more variables than observations")
    sign, logdet = np.linalg.slogdet(R_clean)
    if sign <= 0:
        # Floor tiny eigenvalues for near-singular matrices
        evals = np.maximum(np.linalg.eigvalsh(R_clean), 1e-12)
        logdet = float(np.sum(np.log(evals)))
    chisq = float(-(n_obs - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet)
    chisq = max(0.0, chisq)
    df = int(p * (p - 1) // 2)
    pval = float(stats.chi2.sf(chisq, df)) if df > 0 else 1.0
    return {"chisq": chisq, "df": df, "p": pval}


@jasp.step(cache="auto")
def step_mardia(X_all: np.ndarray) -> dict[str, Any]:
    """Mardia's multivariate skewness and kurtosis tests on complete cases (`psych::mardia`)."""
    mask = np.all(np.isfinite(X_all), axis=1)
    X = X_all[mask]
    n, k = X.shape
    if n <= k + 1:
        raise ValueError("Not enough complete cases for Mardia's test.")
    Xc = X - np.mean(X, axis=0, keepdims=True)
    # Mardia's multivariate skewness and kurtosis are strictly affine-invariant;
    # scale columns to O(1) so extreme scales (1e200 / 1e-200) never overflow or underflow.
    col_sc = np.max(np.abs(Xc), axis=0, keepdims=True)
    col_sc = np.where((col_sc > 0.0) & np.isfinite(col_sc), col_sc, 1.0)
    Xcs = Xc / col_sc
    S = (Xcs.T @ Xcs) / float(n - 1)
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.pinv(S)
    D = Xcs @ S_inv @ Xcs.T
    b1p = float(np.sum(D * D * D) / (n * n))
    b2p = float(np.mean(np.diag(D) ** 2))
    df_skew = int((k * (k + 1) * (k + 2)) // 6)
    skew = float(n * b1p / 6.0)
    k_corr = ((k + 1.0) * (n + 1.0) * (n + 3.0)) / (
        n * ((n + 1.0) * (k + 1.0) - 6.0)
    )
    small_skew = float(n * k_corr * b1p / 6.0)
    p_skew = float(stats.chi2.sf(skew, df_skew))
    p_small = float(stats.chi2.sf(small_skew, df_skew))
    kurt_stat = float((b2p - k * (k + 2)) / math.sqrt(8.0 * k * (k + 2) / n))
    p_kurt = float(2.0 * stats.norm.sf(abs(kurt_stat)))
    return {
        "b1p": b1p,
        "skew": skew,
        "df_skew": df_skew,
        "p_skew": p_skew,
        "small_skew": small_skew,
        "p_small": p_small,
        "b2p": b2p,
        "kurtosis": kurt_stat,
        "p_kurt": p_kurt,
    }


def emit_kmo_table(
    report: jasp.Report,
    kmo_res: dict[str, Any],
    disp_labels: Sequence[str],
    *,
    node_id: str = "assumptions/kmo",
    overall_label: str = "Overall MSA",
    overall_last: bool = False,
) -> None:
    overall_row = {"variable": overall_label, "msa": float(kmo_res["overall"])}
    item_rows = [
        {"variable": lbl, "msa": float(val)}
        for lbl, val in zip(disp_labels, kmo_res["msai"])
    ]
    rows: list[dict[str, Any]] = (
        [*item_rows, overall_row] if overall_last else [overall_row, *item_rows]
    )
    report.table(
        id=node_id,
        title="Kaiser-Meyer-Olkin Test",
        columns=[
            jasp.TableColumn(key="variable", label="", type="string"),
            jasp.TableColumn(key="msa", label="MSA", type="number"),
        ],
        rows=rows,
    )


def emit_bartlett_table(
    report: jasp.Report,
    bar_res: dict[str, Any],
    *,
    node_id: str = "assumptions/bartlett",
) -> None:
    report.table(
        id=node_id,
        title="Bartlett's Test",
        columns=[
            jasp.TableColumn(key="chisq", label="\u03a7\u00b2", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ],
        rows=[
            {
                "chisq": float(bar_res["chisq"]),
                "df": int(bar_res["df"]),
                "p": float(bar_res["p"]),
            }
        ],
    )


def emit_mardia_table(
    report: jasp.Report,
    mar_res: dict[str, Any],
    *,
    node_id: str = "assumptions/mardia",
) -> None:
    rows = [
        {
            "test": "Skewness",
            "coef": float(mar_res["b1p"]),
            "stat": float(mar_res["skew"]),
            "df": int(mar_res["df_skew"]),
            "p": float(mar_res["p_skew"]),
        },
        {
            "test": "Small Sample Skewness",
            "coef": float(mar_res["b1p"]),
            "stat": float(mar_res["small_skew"]),
            "df": int(mar_res["df_skew"]),
            "p": float(mar_res["p_small"]),
        },
        {
            "test": "Kurtosis",
            "coef": float(mar_res["b2p"]),
            "stat": float(mar_res["kurtosis"]),
            "df": None,
            "p": float(mar_res["p_kurt"]),
        },
    ]
    report.table(
        id=node_id,
        title="Mardia's Test of Multivariate Normality",
        columns=[
            jasp.TableColumn(key="test", label="", type="string"),
            jasp.TableColumn(key="coef", label="Value", type="number"),
            jasp.TableColumn(key="stat", label="Statistic", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ],
        rows=rows,
        footnotes=[
            jasp.Footnote(
                id="fn1",
                text=(
                    "The statistic for skewness is assumed to be Chi-squared distributed "
                    "and the statistic for kurtosis standard normal."
                ),
            )
        ],
    )


def emit_matrix_table(
    report: jasp.Report,
    node_id: str,
    title: str,
    mat: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str] | None = None,
    *,
    lower_tri_only: bool = False,
) -> None:
    c_labels = list(col_labels) if col_labels is not None else list(row_labels)
    p = len(c_labels)
    cols = [jasp.TableColumn(key="var", label="", type="string")]
    for j in range(p):
        cols.append(jasp.TableColumn(key=f"c{j + 1}", label=c_labels[j], type="number"))
    rows: list[dict[str, Any]] = []
    for i, r_lbl in enumerate(row_labels):
        row: dict[str, Any] = {"var": r_lbl}
        for j in range(p):
            if lower_tri_only and j > i:
                row[f"c{j + 1}"] = None
            else:
                v = float(mat[i, j])
                row[f"c{j + 1}"] = v if math.isfinite(v) else None
        rows.append(row)
    report.table(id=node_id, title=title, columns=cols, rows=rows)


def emit_scores_output_columns(
    report: jasp.Report,
    scores_mat: np.ndarray,
    *,
    prefix: str,
    col_suffixes: Sequence[str],
    complete_mask: np.ndarray,
    nrow_all: int,
    data: jasp.Dataset,
    rids: Sequence[int] | None = None,
    key_prefix: str = "score",
) -> None:
    if scores_mat.ndim != 2 or scores_mat.shape[1] == 0:
        return
    k = scores_mat.shape[1]
    eff_prefix = prefix.strip() or "Score"
    for j in range(k):
        suf = col_suffixes[j] if j < len(col_suffixes) else str(j + 1)
        cname = f"{eff_prefix}_{suf}"
        full_vals = np.full(nrow_all, np.nan, dtype=np.float64)
        full_vals[complete_mask] = scores_mat[:, j]
        clean_vals = [float(v) if math.isfinite(float(v)) else None for v in full_vals]
        report.output_column(
            key=f"{key_prefix}_{j + 1}",
            name=cname,
            values=clean_vals,
            target=data,
            column_type="scale",
            row_ids=rids,
        )


# ── Factor Eigenvalues, Parallel Analysis, MAP & Additional Retention Criteria ──


def _smc(R: np.ndarray) -> np.ndarray:
    try:
        R_inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        R_inv = np.linalg.pinv(R)
    diag_inv = np.maximum(np.diag(R_inv), 1.0 + 1e-8)
    return np.clip(1.0 - 1.0 / diag_inv, 0.0, 0.995)


def fa_one_factor_eigenvalues(R: np.ndarray) -> np.ndarray:
    """Compute factor eigenvalues from 1-factor `minres` reduced correlation matrix (`psych::fa.parallel`)."""
    p = R.shape[0]
    psi0 = np.clip(1.0 - _smc(R), 0.005, 1.0)

    def obj_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
        R_red = R.copy()
        np.fill_diagonal(R_red, 1.0 - psi)
        evals, evecs = np.linalg.eigh(R_red)
        idx = np.argsort(evals)[::-1]
        evals = evals[idx]
        evecs = evecs[:, idx]
        rem_vals = evals[1:]
        rem_vecs = evecs[:, 1:]
        val = 0.5 * float(np.sum(rem_vals * rem_vals))
        grad = -np.sum((rem_vecs * rem_vecs) * rem_vals[None, :], axis=1)
        return val, grad

    res = optimize.minimize(
        obj_grad,
        psi0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.005, 1.0)] * p,
        options={"ftol": 1e-13, "gtol": 1e-10},
    )
    R_red = R.copy()
    np.fill_diagonal(R_red, 1.0 - res.x)
    return np.linalg.eigvalsh(R_red)[::-1]


def _parallel_analysis_impl(
    R: np.ndarray,
    n_obs: int,
    *,
    fa_method: str = "pc",
    n_iter: int = 20,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compute real & simulated eigenvalues for Horn's Parallel Analysis (PC or FA)."""
    R_clean = nearest_pd(np.asarray(R, dtype=np.float64), corr=True, eps=1e-8)
    p = R_clean.shape[0]

    pc_vals = np.linalg.eigvalsh(R_clean)[::-1]
    fa_vals = fa_one_factor_eigenvalues(R_clean) if fa_method != "pc" else None

    rng = np.random.default_rng(None if seed is None else int(seed))
    sims = np.empty((n_iter, p), dtype=np.float64)
    for it in range(n_iter):
        jasp.check_cancelled()
        Z = rng.standard_normal((n_obs, p))
        R_sim = np.corrcoef(Z, rowvar=False)
        R_sim = 0.5 * (R_sim + R_sim.T)
        np.fill_diagonal(R_sim, 1.0)
        if fa_method == "pc":
            sims[it, :] = np.linalg.eigvalsh(R_sim)[::-1]
        else:
            sims[it, :] = fa_one_factor_eigenvalues(R_sim)

    real_eig = pc_vals if fa_method == "pc" else fa_vals
    assert real_eig is not None
    thr_mean = np.mean(sims, axis=0)
    thr_p95 = np.quantile(sims, 0.95, axis=0)
    return {
        "real_eig": real_eig.tolist(),
        "pc_values": pc_vals.tolist(),
        "thresholds": {
            "mean": thr_mean.tolist(),
            "percentile95": thr_p95.tolist(),
        },
    }


@jasp.step(cache="always")
def _step_parallel_analysis_cached(
    R: np.ndarray,
    n_obs: int,
    *,
    fa_method: str = "pc",
    n_iter: int = 20,
    seed: int = 1,
) -> dict[str, Any]:
    return _parallel_analysis_impl(
        R,
        n_obs,
        fa_method=fa_method,
        n_iter=n_iter,
        seed=int(seed),
    )


def step_parallel_analysis(
    R: np.ndarray,
    n_obs: int,
    *,
    fa_method: str = "pc",
    n_iter: int = 20,
    set_seed: bool = False,
    seed: int = 1,
) -> dict[str, Any]:
    """Dispatch seeded PA to CAS (`cache="always"`); bypass CAS when `set_seed=False`."""
    if set_seed:
        return _step_parallel_analysis_cached(
            R,
            n_obs,
            fa_method=fa_method,
            n_iter=n_iter,
            seed=int(seed),
        )
    return _parallel_analysis_impl(
        R,
        n_obs,
        fa_method=fa_method,
        n_iter=n_iter,
        seed=None,
    )


def pa_suggested_count(real_eig: Sequence[float], sim_thr: Sequence[float]) -> int:
    for i, (r, s) in enumerate(zip(real_eig, sim_thr)):
        if not (r > s):
            return i
    return len(real_eig)


def velicer_map(R: np.ndarray) -> tuple[list[float], int]:
    """Velicer's Minimum Average Partial (MAP) test over 0..(p-1) components."""
    p = R.shape[0]
    evals, evecs = np.linalg.eigh(R)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    evecs = evecs[:, idx]
    loadings = evecs * np.sqrt(evals)[None, :]

    map_vals: list[float] = []
    for m in range(p):
        if m == 0:
            partial_cov = R.copy()
        else:
            Lm = loadings[:, :m]
            partial_cov = R - Lm @ Lm.T
        d = np.diag(partial_cov)
        if np.any(d <= 1e-12):
            break
        partial_cor = partial_cov / np.sqrt(np.outer(d, d))
        np.fill_diagonal(partial_cor, 0.0)
        map_vals.append(float(np.sum(partial_cor * partial_cor) / (p * (p - 1))))

    if not map_vals:
        return [0.0], 0
    best_m = int(np.argmin(map_vals))
    return map_vals, best_m


def ekc_criterion(R: np.ndarray, n_obs: int) -> tuple[int, list[float]]:
    """Empirical Kaiser Criterion (Braeken & van Assen 2017)."""
    p = R.shape[0]
    evals = np.linalg.eigvalsh(R)[::-1]
    gamma = p / float(n_obs)
    marchenko_upper = (1.0 + math.sqrt(gamma)) ** 2
    refs: list[float] = []
    count = 0
    cum_eig = 0.0
    for j in range(p):
        if j == 0:
            ref = max(1.0, marchenko_upper)
        else:
            remaining = max(0.0, p - cum_eig)
            ref = max(1.0, (remaining / max(1, p - j)) * marchenko_upper)
        refs.append(ref)
        cum_eig += float(evals[j])
    for ev, ref in zip(evals, refs):
        if ev > ref:
            count += 1
        else:
            break
    return count, refs


def hull_criterion(R: np.ndarray, n_obs: int) -> int:
    """Hull method (Lorenzo-Seva, Timmerman & Kiers 2011) using CFI vs free parameters."""
    p = R.shape[0]
    evals = np.linalg.eigvalsh(R)[::-1]
    max_f = min(p - 1, max(1, (p - 1) // 2))
    # Baseline chisq & df
    _, logdet_R = np.linalg.slogdet(nearest_pd(R, corr=True))
    chi0 = -(n_obs - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet_R
    df0 = p * (p - 1) / 2.0
    pts: list[tuple[int, float, float]] = [(0, 0.0, 0.0)]
    for k in range(1, max_f + 1):
        dfk = ((p - k) ** 2 - p - k) / 2.0
        if dfk <= 0:
            break
        # Explained common variance proxy & ML/ULS CFI fit
        V_k = np.linalg.eigh(R)[1][:, -k:]
        L_k = V_k * np.sqrt(np.maximum(evals[:k], 0.0))[None, :]
        C_k = L_k @ L_k.T
        np.fill_diagonal(C_k, 1.0)
        C_k = nearest_pd(C_k, corr=True)
        _, ld_c = np.linalg.slogdet(C_k)
        fmin = max(0.0, ld_c - logdet_R + float(np.trace(R @ np.linalg.inv(C_k))) - p)
        chik = (n_obs - 1.0 - (2.0 * p + 5.0) / 6.0 - 2.0 * k / 3.0) * fmin
        cfi_k = 1.0 - max(0.0, chik - dfk) / max(chi0 - df0, chik - dfk, 1e-12)
        npar_k = p * k - k * (k - 1) / 2.0
        pts.append((k, float(npar_k), float(cfi_k)))
    if len(pts) < 3:
        return 1
    best_k = 1
    best_st = -1.0
    for idx in range(1, len(pts) - 1):
        k_i, x_i, f_i = pts[idx]
        _, x_prev, f_prev = pts[idx - 1]
        _, x_next, f_next = pts[idx + 1]
        dx = max(x_next - x_prev, 1e-9)
        f_pred = f_prev + (f_next - f_prev) * ((x_i - x_prev) / dx)
        if f_i > f_pred and (f_next - f_i) < 1e-12:
            return k_i
        if f_i > f_pred:
            st = (f_i - f_pred) / max(f_next - f_i, 1e-6)
            if st > best_st:
                best_st = st
                best_k = k_i
    return best_k


def vss_criterion(R: np.ndarray, complexity: int = 1) -> int:
    """Revelle & Rocklin (1979) Very Simple Structure criterion."""
    p = R.shape[0]
    max_k = min(p - 1, 8)
    best_k = 1
    best_vss = -1.0
    evals, evecs = np.linalg.eigh(R)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    r_off = R.copy()
    np.fill_diagonal(r_off, 0.0)
    denom = float(np.sum(r_off * r_off))
    if denom <= 1e-12:
        return 1
    for k in range(1, max_k + 1):
        L = evecs[:, :k] * np.sqrt(np.maximum(evals[:k], 0.0))[None, :]
        L_simp = np.zeros_like(L)
        for i in range(p):
            top = np.argsort(np.abs(L[i, :]))[::-1][: min(complexity, k)]
            L_simp[i, top] = L[i, top]
        res = R - L_simp @ L_simp.T
        np.fill_diagonal(res, 0.0)
        vss = 1.0 - float(np.sum(res * res)) / denom
        if vss > best_vss:
            best_vss = vss
            best_k = k
    return best_k


def bic_sabic_seq_chisq(
    R: np.ndarray, n_obs: int
) -> dict[str, int]:
    """Compute BIC, SABIC, and Sequential Chi-Square factor counts via ML EFA."""
    p = R.shape[0]
    max_k = max(1, min(p - 1, int(math.floor(p + 0.5 - math.sqrt(2 * p + 0.25)))))
    smc_v = _smc(R)
    _, ld_r = np.linalg.slogdet(nearest_pd(R, corr=True))

    best_bic = math.inf
    best_sabic = math.inf
    k_bic = 1
    k_sabic = 1
    k_seq = max_k

    found_ns = False
    for k in range(1, max_k + 1):
        df_k = ((p - k) ** 2 - p - k) // 2
        if df_k <= 0:
            break
        psi0 = np.clip(1.0 - smc_v, 0.005, 1.0)

        def _obj_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
            inv_s = 1.0 / np.sqrt(psi)
            S_s = (R * inv_s[:, None]) * inv_s[None, :]
            ev, ec = np.linalg.eigh(S_s)
            ord_i = np.argsort(ev)[::-1]
            ev, ec = ev[ord_i], ec[:, ord_i]
            rv = np.maximum(ev[k:], 1e-12)
            rc = ec[:, k:]
            val = float(np.sum(rv - np.log(rv) - 1.0))
            grad = np.sum((1.0 - rv)[None, :] * (rc * rc), axis=1) / psi
            return val, grad

        res = optimize.minimize(
            _obj_grad,
            psi0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.005, 1.0)] * p,
        )
        chisq = max(0.0, (n_obs - 1.0 - (2.0 * p + 5.0) / 6.0 - 2.0 * k / 3.0) * float(res.fun))
        bic = chisq - df_k * math.log(max(n_obs, 2))
        sabic = chisq - df_k * math.log(max((n_obs + 2.0) / 24.0, 1.001))
        if bic < best_bic:
            best_bic = bic
            k_bic = k
        if sabic < best_sabic:
            best_sabic = sabic
            k_sabic = k
        if not found_ns and float(stats.chi2.sf(chisq, df_k)) > 0.05:
            k_seq = k
            found_ns = True
    return {
        "bic": k_bic,
        "sabic": k_sabic,
        "seq_chisq": k_seq if found_ns else max_k,
    }
