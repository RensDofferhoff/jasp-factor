"""Theme-free Vega-Lite v6 / Altair chart builders for `jasp_factor`."""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp_graphs as jg


def build_scree_plot(
    real_eigs: Sequence[float] | np.ndarray,
    *,
    sim_eigs: Sequence[float] | np.ndarray | None = None,
    sim_label: str = "Simulated data (95th percentile)",
    threshold: float | None = 1.0,
    x_label: str = "Component",
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | None:
    """Build a theme-free Scree Plot via `jasp_graphs.scree_plot`."""
    eig = np.asarray(real_eigs, dtype=np.float64)
    if len(eig) == 0:
        return None
    sim = np.asarray(sim_eigs, dtype=np.float64) if sim_eigs is not None else None
    if sim is not None and len(sim) != len(eig):
        sim = None
    return jg.scree_plot(
        eig,
        simulated_eigenvalues=sim,
        kaiser_threshold=threshold,
        component_label=x_label,
        y_label="Eigenvalue",
        data_label="Data",
        sim_label=sim_label,
        width=int(width),
        height=int(height),
    )


def _trunc_label(s: str, max_ch: int = 16) -> str:
    txt = jg.decode_label(str(s))
    return (txt[: max_ch - 1] + "\u2026") if len(txt) > max_ch else txt


def build_path_diagram(
    loadings_mat: np.ndarray,
    *,
    factor_labels: Sequence[str],
    indicator_labels: Sequence[str],
    factor_cor: np.ndarray | None = None,
    resid_var: Sequence[float] | np.ndarray | None = None,
    latent_var: Sequence[float] | np.ndarray | None = None,
    second_order: dict[str, object] | None = None,
    intercepts: Sequence[float] | np.ndarray | None = None,
    latent_means: Sequence[float] | np.ndarray | None = None,
    cutoff: float = 0.0,
    show_params: bool = True,
    show_variances: bool = True,
    show_means: bool = False,
    rotated: bool = True,
    font_size: float = 10.0,
    reorder_indicators: bool = True,
    cor_is_cov: bool = False,
    width: int = 560,
    height: int | None = None,
) -> alt.LayerChart | None:
    """Build a theme-free Vega-Lite v6 bipartite / SEM path diagram."""
    L = np.asarray(loadings_mat, dtype=np.float64)
    if L.ndim != 2:
        return None
    n_ind, n_fac = L.shape
    if n_ind < 1 or n_fac < 1:
        return None

    fac_lbls = [jg.decode_label(str(f)) for f in factor_labels]
    ind_lbls = [jg.decode_label(str(v)) for v in indicator_labels]
    rvar = np.asarray(resid_var, dtype=np.float64) if resid_var is not None else None
    lvar = np.asarray(latent_var, dtype=np.float64) if latent_var is not None else None
    mu_vec = np.asarray(intercepts, dtype=np.float64) if intercepts is not None else None
    lmu_vec = np.asarray(latent_means, dtype=np.float64) if latent_means is not None else None

    if reorder_indicators and n_fac > 1:
        strongest = np.argmax(np.abs(L), axis=1)
        ord_idx = np.argsort(strongest, kind="mergesort")
        L = L[ord_idx, :]
        ind_lbls = [ind_lbls[i] for i in ord_idx]
        if rvar is not None:
            rvar = rvar[ord_idx]
        if mu_vec is not None:
            mu_vec = mu_vec[ord_idx]

    so_indices: list[int] = []
    so_weights: list[float] = []
    so_cors: list[tuple[int, float]] = []
    so_label = "Second-Order"
    if second_order is not None:
        so_indices = [int(x) for x in (second_order.get("indices") or [])]  # type: ignore[union-attr]
        so_weights = [float(x) for x in (second_order.get("weights") or [])]  # type: ignore[union-attr]
        raw_cors = second_order.get("cors") or []  # type: ignore[union-attr]
        so_cors = [(int(a), float(c)) for a, c in raw_cors]  # type: ignore[misc]
        if second_order.get("label"):
            so_label = jg.decode_label(str(second_order["label"]))
    has_so = len(so_indices) > 0 and len(so_weights) == len(so_indices)

    fcor_arr: np.ndarray | None = (
        np.asarray(factor_cor, dtype=np.float64)
        if (factor_cor is not None and n_fac >= 2)
        else None
    )
    has_fac_arcs = False
    if fcor_arr is not None:
        for a in range(n_fac - 1):
            for b in range(a + 1, n_fac):
                cv = float(fcor_arr[a, b])
                if math.isfinite(cv) and abs(cv) >= 1e-6:
                    has_fac_arcs = True
                    break
            if has_fac_arcs:
                break
    has_any_arcs = has_fac_arcs or (
        has_so and any(math.isfinite(cv) and abs(cv) >= 1e-6 for _, cv in so_cors)
    )

    if height is None:
        if rotated:
            height = max(300, 48 * max(n_ind, n_fac) + 70)
        else:
            height = 460 if has_so else 360

    def _spread(k: int, lo: float, hi: float) -> np.ndarray:
        if k == 1:
            return np.array([0.5 * (lo + hi)], dtype=np.float64)
        return np.linspace(hi, lo, k)

    if rotated:
        x_so = 1.0
        x_fac = 3.8 if has_so else (3.2 if has_any_arcs else 2.4)
        x_ind = 8.2 if has_so else 7.8
        fac_x = np.full(n_fac, x_fac, dtype=np.float64)
        fac_y = _spread(n_fac, 1.5, 8.5)
        ind_x = np.full(n_ind, x_ind, dtype=np.float64)
        ind_y = _spread(n_ind, 0.8, 9.2)
        so_x = [x_so] if has_so else []
        so_y = [5.0] if has_so else []
    else:
        y_so = 8.6
        y_fac = 5.4 if has_so else 6.6
        y_ind = 2.2
        fac_x = _spread(n_fac, 8.2, 1.8)
        fac_y = np.full(n_fac, y_fac, dtype=np.float64)
        ind_x = _spread(n_ind, 9.1, 0.9)
        ind_y = np.full(n_ind, y_ind, dtype=np.float64)
        so_x = [5.0] if has_so else []
        so_y = [y_so] if has_so else []

    ind_step = (
        (9.2 - 0.8) / max(n_ind - 1, 1) if rotated else (9.1 - 0.9) / max(n_ind - 1, 1)
    )
    bw = 0.85 if rotated else min(0.42, 0.42 * ind_step)
    bh = min(0.34, 0.38 * ind_step) if rotated else 0.42

    edge_rows: list[dict[str, object]] = []
    for j in range(n_fac):
        for i in range(n_ind):
            w = float(L[i, j])
            if not math.isfinite(w) or abs(w) < cutoff:
                continue
            x0, y0 = float(fac_x[j]), float(fac_y[j])
            x1, y1 = float(ind_x[i]), float(ind_y[i])
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 1e-6:
                ux, uy = dx / dist, dy / dist
                xs, ys = x0 + ux * 0.55, y0 + uy * 0.55
                tx = (bw + 0.08) / abs(ux) if abs(ux) > 1e-6 else float("inf")
                ty = (bh + 0.08) / abs(uy) if abs(uy) > 1e-6 else float("inf")
                back_end = min(tx, ty, dist * 0.45)
                xe, ye = x1 - ux * back_end, y1 - uy * back_end
            else:
                xs, ys, xe, ye = x0, y0, x1, y1
            edge_rows.append(
                {
                    "from": fac_lbls[j],
                    "to": ind_lbls[i],
                    "x": xs,
                    "y": ys,
                    "x2": xe,
                    "y2": ye,
                    "xm": xs + 0.58 * (xe - xs),
                    "ym": ys + 0.58 * (ye - ys),
                    "weight": w,
                    "abs_w": min(1.5, abs(w)),
                    "edge_alpha": max(0.18, min(0.92, 0.18 + 0.74 * min(1.0, abs(w)))),
                    "sign": "Positive" if w >= 0 else "Negative",
                    "lbl": f"{w:.2f}",
                }
            )

    if has_so:
        for fi, w in zip(so_indices, so_weights):
            if not math.isfinite(w) or not (0 <= fi < n_fac):
                continue
            x0, y0 = so_x[0], so_y[0]
            x1, y1 = float(fac_x[fi]), float(fac_y[fi])
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 0.0)
            xs, ys = x0 + ux * 0.55, y0 + uy * 0.55
            xe, ye = x1 - ux * 0.55, y1 - uy * 0.55
            edge_rows.append(
                {
                    "from": so_label,
                    "to": fac_lbls[fi],
                    "x": xs,
                    "y": ys,
                    "x2": xe,
                    "y2": ye,
                    "xm": xs + 0.5 * (xe - xs),
                    "ym": ys + 0.5 * (ye - ys),
                    "weight": w,
                    "abs_w": min(1.5, abs(w)),
                    "edge_alpha": max(0.18, min(0.92, 0.18 + 0.74 * min(1.0, abs(w)))),
                    "sign": "Positive" if w >= 0 else "Negative",
                    "lbl": f"{w:.2f}",
                }
            )

    # Precompute factor correlation / covariance Bezier arcs so domain bounds expand cleanly
    arc_rows: list[dict[str, object]] = []
    arc_lbl_rows: list[dict[str, object]] = []
    if has_any_arcs:
        t_seq = np.linspace(0.0, 1.0, 21)
        mid_idx = 10
        if fcor_arr is not None:
            for a in range(n_fac - 1):
                for b in range(a + 1, n_fac):
                    cv = float(fcor_arr[a, b])
                    if not math.isfinite(cv) or abs(cv) < 1e-6:
                        continue
                    span = b - a
                    if rotated:
                        bulge = 1.50 + 2.75 * (span - 1)
                        p0x, p0y = float(fac_x[a]) - 0.50, float(fac_y[a]) - 0.16
                        p2x, p2y = float(fac_x[b]) - 0.50, float(fac_y[b]) + 0.16
                        cx, cy = min(p0x, p2x) - bulge, 0.5 * (p0y + p2y)
                    else:
                        bulge = 1.80 + 2.60 * (span - 1)
                        p0x, p0y = float(fac_x[a]) + 0.16, float(fac_y[a]) + 0.58
                        p2x, p2y = float(fac_x[b]) - 0.16, float(fac_y[b]) + 0.58
                        cx, cy = 0.5 * (p0x + p2x), max(p0y, p2y) + bulge
                    bx = (1.0 - t_seq) ** 2 * p0x + 2.0 * (1.0 - t_seq) * t_seq * cx + t_seq**2 * p2x
                    by = (1.0 - t_seq) ** 2 * p0y + 2.0 * (1.0 - t_seq) * t_seq * cy + t_seq**2 * p2y
                    aid = f"cor_{a}_{b}"
                    pair_lbl = f"{fac_lbls[a]} \u2194 {fac_lbls[b]}"
                    for step_i, (px, py) in enumerate(zip(bx.tolist(), by.tolist()), start=1):
                        arc_rows.append(
                            {
                                "arc_id": aid,
                                "step": step_i,
                                "x": px,
                                "y": py,
                                "cor": cv,
                                "pair": pair_lbl,
                            }
                        )
                    arc_lbl_rows.append(
                        {"x": float(bx[mid_idx]), "y": float(by[mid_idx]), "lbl": f"{cv:.2f}"}
                    )

        if has_so and so_cors:
            for other_idx, cv in so_cors:
                if not math.isfinite(cv) or abs(cv) < 1e-6 or not (0 <= other_idx < n_fac):
                    continue
                if rotated:
                    p0x, p0y = float(so_x[0]), float(so_y[0]) - 0.55
                    p2x, p2y = float(fac_x[other_idx]) - 0.50, float(fac_y[other_idx])
                    cx, cy = min(p0x, p2x) - 1.40, 0.5 * (p0y + p2y) - 0.4
                else:
                    p0x, p0y = float(so_x[0]) - 0.45, float(so_y[0]) + 0.35
                    p2x, p2y = float(fac_x[other_idx]), float(fac_y[other_idx]) + 0.58
                    cx, cy = 0.5 * (p0x + p2x) - 0.4, max(p0y, p2y) + 1.40
                bx = (1.0 - t_seq) ** 2 * p0x + 2.0 * (1.0 - t_seq) * t_seq * cx + t_seq**2 * p2x
                by = (1.0 - t_seq) ** 2 * p0y + 2.0 * (1.0 - t_seq) * t_seq * cy + t_seq**2 * p2y
                aid = f"so_cor_{other_idx}"
                pair_lbl = f"{so_label} \u2194 {fac_lbls[other_idx]}"
                for step_i, (px, py) in enumerate(zip(bx.tolist(), by.tolist()), start=1):
                    arc_rows.append(
                        {
                            "arc_id": aid,
                            "step": step_i,
                            "x": px,
                            "y": py,
                            "cor": cv,
                            "pair": pair_lbl,
                        }
                    )
                arc_lbl_rows.append(
                    {"x": float(bx[mid_idx]), "y": float(by[mid_idx]), "lbl": f"{cv:.2f}"}
                )

    x_lo, x_hi = -0.4, 10.6
    y_lo, y_hi = -0.4, 10.4
    if arc_lbl_rows:
        if rotated:
            min_ax = min(float(r["x"]) for r in arc_lbl_rows)
            x_lo = min(x_lo, min_ax - 1.30)
        else:
            max_ay = max(float(r["y"]) for r in arc_lbl_rows)
            y_hi = max(y_hi, max_ay + 0.95)

    # Offset loading labels perpendicularly in pixel space so numbers never sit on path strokes
    px_per_x = max(float(width) / max(x_hi - x_lo, 1e-6), 1.0)
    px_per_y = max(float(height) / max(y_hi - y_lo, 1e-6), 1.0)
    for row in edge_rows:
        dx_px = (float(row["x2"]) - float(row["x"])) * px_per_x
        dy_px = (float(row["y2"]) - float(row["y"])) * px_per_y
        len_px = math.hypot(dx_px, dy_px)
        xm = float(row["xm"])
        ym = float(row["ym"])
        if len_px > 1e-6:
            ux_p = dx_px / len_px
            uy_p = dy_px / len_px
            nx_p, ny_p = -uy_p, ux_p
            if rotated:
                if ny_p < 0.0:
                    nx_p, ny_p = -nx_p, -ny_p
            else:
                if nx_p < 0.0:
                    nx_p, ny_p = -nx_p, -ny_p
            off_p = 9.0 + 5.0 * abs(uy_p)
            row["lx"] = xm + (nx_p * off_p) / px_per_x
            row["ly"] = ym + (ny_p * off_p) / px_per_y
        else:
            row["lx"] = xm
            row["ly"] = ym

    sc_x = alt.Scale(domain=[x_lo, x_hi], nice=False, zero=False)
    sc_y = alt.Scale(domain=[y_lo, y_hi], nice=False, zero=False)

    def _x(f: str) -> alt.X:
        return alt.X(f"{f}:Q", title=None, axis=None, scale=sc_x)

    def _y(f: str) -> alt.Y:
        return alt.Y(f"{f}:Q", title=None, axis=None, scale=sc_y)

    layers: list[alt.Chart] = []

    if edge_rows:
        edge_df = pl.DataFrame(edge_rows)
        sign_enc = alt.Color(
            "sign:N",
            title="Path Sign",
            sort=["Positive", "Negative"],
            legend=alt.Legend(title="Path Sign"),
        )
        layers.append(
            alt.Chart(edge_df)
            .mark_rule(clip=True)
            .encode(
                x=_x("x"),
                y=_y("y"),
                x2="x2:Q",
                y2="y2:Q",
                strokeWidth=alt.StrokeWidth(
                    "abs_w:Q",
                    scale=alt.Scale(domain=[0.0, 1.5], range=[0.8, 3.0]),
                    legend=None,
                ),
                opacity=alt.Opacity("edge_alpha:Q", scale=None, legend=None),
                color=sign_enc,
                tooltip=[
                    alt.Tooltip("from:N", title="From"),
                    alt.Tooltip("to:N", title="To"),
                    alt.Tooltip("weight:Q", format=".3f", title="Loading"),
                ],
            )
        )
        layers.append(
            alt.Chart(edge_df)
            .mark_point(filled=True, size=34, clip=True)
            .encode(
                x=_x("x2"),
                y=_y("y2"),
                color=sign_enc,
                opacity=alt.Opacity("edge_alpha:Q", scale=None, legend=None),
            )
        )
        if show_params:
            layers.append(
                alt.Chart(edge_df)
                .mark_text(
                    fontSize=max(8.0, float(font_size) - 1.0),
                    fontWeight="bold",
                    align="center",
                    baseline="middle",
                    clip=True,
                )
                .encode(x=_x("lx"), y=_y("ly"), text="lbl:N")
            )

    # Factor correlation / covariance Bezier arcs & offset labels
    if arc_rows:
        arc_df = pl.DataFrame(arc_rows)
        cor_pair_title = "Covariance" if cor_is_cov else "Correlation"
        cor_val_title = "Cov" if cor_is_cov else "r"
        layers.append(
            alt.Chart(arc_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.4, opacity=0.72, clip=True)
            .encode(
                x=_x("x"),
                y=_y("y"),
                detail="arc_id:N",
                order="step:Q",
                tooltip=[
                    alt.Tooltip("pair:N", title=cor_pair_title),
                    alt.Tooltip("cor:Q", format=".3f", title=cor_val_title),
                ],
            )
        )
        if show_params and arc_lbl_rows:
            al_df = pl.DataFrame(arc_lbl_rows)
            arc_txt_mark = (
                alt.Chart(al_df).mark_text(
                    fontSize=max(8.0, float(font_size) - 1.0),
                    align="right",
                    baseline="middle",
                    dx=-5,
                    clip=True,
                )
                if rotated
                else alt.Chart(al_df).mark_text(
                    fontSize=max(8.0, float(font_size) - 1.0),
                    align="center",
                    baseline="bottom",
                    dy=-4,
                    clip=True,
                )
            )
            layers.append(arc_txt_mark.encode(x=_x("x"), y=_y("y"), text="lbl:N"))

    # Latent nodes (circles)
    lat_names = list(fac_lbls) + ([so_label] if has_so else [])
    lat_x = fac_x.tolist() + so_x
    lat_y = fac_y.tolist() + so_y
    lat_df = pl.DataFrame(
        {
            "x": lat_x,
            "y": lat_y,
            "label": [_trunc_label(nm, 14) for nm in lat_names],
            "full": lat_names,
            "kind": ["Latent Factor"] * len(lat_names),
        }
    )
    layers.append(
        alt.Chart(lat_df)
        .mark_point(
            shape="circle", size=1800, filled=True, fillOpacity=0.12, strokeWidth=1.8, clip=True
        )
        .encode(
            x=_x("x"),
            y=_y("y"),
            tooltip=[
                alt.Tooltip("full:N", title="Factor"),
                alt.Tooltip("kind:N", title="Node Type"),
            ],
        )
    )
    layers.append(
        alt.Chart(lat_df)
        .mark_text(fontSize=float(font_size), fontWeight="bold", clip=True)
        .encode(x=_x("x"), y=_y("y"), text="label:N")
    )

    # Indicator nodes (rectangles)
    ind_rows: list[dict[str, object]] = []
    for i in range(n_ind):
        rv = float(rvar[i]) if (rvar is not None and math.isfinite(float(rvar[i]))) else None
        ind_rows.append(
            {
                "x": float(ind_x[i]),
                "y": float(ind_y[i]),
                "x_lo": float(ind_x[i]) - bw,
                "x_hi": float(ind_x[i]) + bw,
                "y_lo": float(ind_y[i]) - bh,
                "y_hi": float(ind_y[i]) + bh,
                "label": _trunc_label(ind_lbls[i], 14),
                "full": ind_lbls[i],
                "resid": rv,
            }
        )
    ind_df = pl.DataFrame(ind_rows)
    ind_tt = [alt.Tooltip("full:N", title="Indicator")]
    if rvar is not None:
        ind_tt.append(alt.Tooltip("resid:Q", format=".3f", title="Residual / Uniqueness"))
    layers.append(
        alt.Chart(ind_df)
        .mark_rect(cornerRadius=3, fillOpacity=0.08, strokeWidth=1.4, clip=True)
        .encode(x=_x("x_lo"), x2="x_hi:Q", y=_y("y_lo"), y2="y_hi:Q", tooltip=ind_tt)
    )
    layers.append(
        alt.Chart(ind_df)
        .mark_text(fontSize=float(font_size), clip=True)
        .encode(x=_x("x"), y=_y("y"), text="label:N")
    )

    # Residual variance stubs
    if show_variances and rvar is not None:
        res_rows: list[dict[str, object]] = []
        for i in range(n_ind):
            rv = float(rvar[i])
            if not math.isfinite(rv):
                continue
            if rotated:
                res_rows.append(
                    {
                        "x": float(ind_x[i]) + bw,
                        "x2": float(ind_x[i]) + bw + 0.55,
                        "y": float(ind_y[i]),
                        "y2": float(ind_y[i]),
                        "tx": float(ind_x[i]) + bw + 0.70,
                        "ty": float(ind_y[i]),
                        "lbl": f"{rv:.2f}",
                    }
                )
            else:
                res_rows.append(
                    {
                        "x": float(ind_x[i]),
                        "x2": float(ind_x[i]),
                        "y": float(ind_y[i]) - bh,
                        "y2": float(ind_y[i]) - bh - 0.55,
                        "tx": float(ind_x[i]),
                        "ty": float(ind_y[i]) - bh - 0.75,
                        "lbl": f"{rv:.2f}",
                    }
                )
        if res_rows:
            res_df = pl.DataFrame(res_rows)
            layers.append(
                alt.Chart(res_df)
                .mark_rule(strokeDash=[3, 2], strokeWidth=1.2, opacity=0.7, clip=True)
                .encode(x=_x("x"), y=_y("y"), x2="x2:Q", y2="y2:Q")
            )
            if show_params:
                layers.append(
                    alt.Chart(res_df)
                    .mark_text(
                        fontSize=max(8.0, float(font_size) - 1.0),
                        align="left" if rotated else "center",
                        clip=True,
                    )
                    .encode(x=_x("tx"), y=_y("ty"), text="lbl:N")
                )

    # Latent factor variance stubs (dashed outward stubs)
    if show_variances and lvar is not None:
        lres_up: list[dict[str, object]] = []
        lres_side: list[dict[str, object]] = []
        for idx_l, (lx, ly) in enumerate(zip(lat_x, lat_y)):
            if idx_l >= len(lvar):
                continue
            lv = float(lvar[idx_l])
            if not math.isfinite(lv):
                continue
            if rotated:
                lres_side.append(
                    {
                        "x": float(lx) - 0.52,
                        "x2": float(lx) - 0.92,
                        "y": float(ly),
                        "y2": float(ly),
                        "tx": float(lx) - 1.00,
                        "ty": float(ly),
                        "lbl": f"{lv:.2f}",
                    }
                )
            elif has_so and idx_l < n_fac:
                # First-order factor under second-order: avoid colliding with incoming SO arrow from top
                lres_side.append(
                    {
                        "x": float(lx) + 0.52,
                        "x2": float(lx) + 0.88,
                        "y": float(ly),
                        "y2": float(ly),
                        "tx": float(lx) + 0.96,
                        "ty": float(ly),
                        "lbl": f"{lv:.2f}",
                    }
                )
            else:
                lres_up.append(
                    {
                        "x": float(lx),
                        "x2": float(lx),
                        "y": float(ly) + 0.58,
                        "y2": float(ly) + 0.96,
                        "tx": float(lx),
                        "ty": float(ly) + 1.04,
                        "lbl": f"{lv:.2f}",
                    }
                )
        if lres_up:
            lres_df = pl.DataFrame(lres_up)
            layers.append(
                alt.Chart(lres_df)
                .mark_rule(strokeDash=[3, 2], strokeWidth=1.2, opacity=0.7, clip=True)
                .encode(x=_x("x"), y=_y("y"), x2="x2:Q", y2="y2:Q")
            )
            if show_params:
                layers.append(
                    alt.Chart(lres_df)
                    .mark_text(
                        fontSize=max(8.0, float(font_size) - 1.0),
                        align="center",
                        baseline="bottom",
                        clip=True,
                    )
                    .encode(x=_x("tx"), y=_y("ty"), text="lbl:N")
                )
        if lres_side:
            lres_s_df = pl.DataFrame(lres_side)
            layers.append(
                alt.Chart(lres_s_df)
                .mark_rule(strokeDash=[3, 2], strokeWidth=1.2, opacity=0.7, clip=True)
                .encode(x=_x("x"), y=_y("y"), x2="x2:Q", y2="y2:Q")
            )
            if show_params:
                layers.append(
                    alt.Chart(lres_s_df)
                    .mark_text(
                        fontSize=max(8.0, float(font_size) - 1.0),
                        align="right" if rotated else "left",
                        baseline="middle",
                        clip=True,
                    )
                    .encode(x=_x("tx"), y=_y("ty"), text="lbl:N")
                )

    # Indicator & latent means / intercepts
    if show_means and (mu_vec is not None or lmu_vec is not None):
        if mu_vec is not None:
            ind_m_rows: list[dict[str, object]] = []
            for i in range(n_ind):
                mv = float(mu_vec[i])
                if not math.isfinite(mv):
                    continue
                ind_m_rows.append(
                    {
                        "x": float(ind_x[i]) + bw + 0.15 if rotated else float(ind_x[i]),
                        "y": float(ind_y[i]) + bh + 0.20 if rotated else float(ind_y[i]) - bh - 1.25,
                        "lbl": f"\u03bc={mv:.2f}",
                    }
                )
            if ind_m_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(ind_m_rows))
                    .mark_text(
                        fontSize=max(8.0, float(font_size) - 1.5),
                        align="left" if rotated else "center",
                        clip=True,
                    )
                    .encode(x=_x("x"), y=_y("y"), text="lbl:N")
                )
        if lmu_vec is not None:
            lat_m_rows: list[dict[str, object]] = []
            for idx_l, (lx, ly) in enumerate(zip(lat_x, lat_y)):
                if idx_l >= len(lmu_vec):
                    continue
                lmv = float(lmu_vec[idx_l])
                if not math.isfinite(lmv):
                    continue
                is_so_node = has_so and idx_l >= n_fac
                x_off = 0.85 if is_so_node else 0.65
                lat_m_rows.append(
                    {
                        "x": float(lx) - 0.55 if rotated else float(lx) - x_off,
                        "y": float(ly) + 0.62 if rotated else float(ly) + 0.18,
                        "lbl": f"\u03bc={lmv:.2f}",
                    }
                )
            if lat_m_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(lat_m_rows))
                    .mark_text(
                        fontSize=max(8.0, float(font_size) - 1.5),
                        align="right",
                        baseline="middle",
                        clip=True,
                    )
                    .encode(x=_x("x"), y=_y("y"), text="lbl:N")
                )

    chart = alt.layer(*layers)
    if edge_rows:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=int(width), height=int(height))


def build_misfit_heatmap(
    res_cor: np.ndarray,
    labels: Sequence[str],
    *,
    width: int = 460,
    height: int = 420,
) -> alt.LayerChart | alt.Chart | None:
    """Build a theme-free lower-triangle |Residual r| heatmap via `jasp_graphs.heatmap`."""
    mat = np.abs(np.asarray(res_cor, dtype=np.float64))
    n = len(labels)
    if n < 2 or mat.shape != (n, n):
        return None
    # Mask upper triangle as NaN so `jg.heatmap` renders only lower triangle cleanly
    masked = mat.copy()
    iu = np.triu_indices(n, k=1)
    masked[iu] = np.nan
    return jg.heatmap(
        labels,
        labels,
        masked,
        value_label="|Residual r|",
        annotate=True,
        value_format=".2f",
        color_scheme="blues",
        domain_mid=None,
        width=int(width),
        height=int(height),
    )


def build_lca_profile_plot(
    rows: Sequence[dict[str, object]],
    *,
    indicator_labels: Sequence[str],
    class_levels: Sequence[str],
    rotate_labels: bool = False,
    show_legend: bool = False,
    levels_by_indicator: Sequence[tuple[str, Sequence[str]]] | None = None,
    width: int = 520,
    panel_height: int = 170,
) -> alt.FacetChart | None:
    """Build a theme-free faceted grouped bar chart of LCA item-response probabilities.

    Computes exact per-indicator bar bounds centered over each indicator tick so indicators
    with heterogeneous category counts (e.g. 2-level and 3-level items) render wide,
    symmetrically centered bar groups without global `xOffset` drift.
    """
    del levels_by_indicator  # kept for backwards compatibility; category order comes from rows
    if not rows:
        return None
    ind_lbls = [jg.decode_label(str(x)) for x in indicator_labels]
    ind_idx_map = {lbl: idx for idx, lbl in enumerate(ind_lbls)}

    # Collect per-indicator ordered categories preserving observed / factor level order
    cats_by_ind: dict[str, list[str]] = {lbl: [] for lbl in ind_lbls}
    for r in rows:
        ind_v = jg.decode_label(str(r["indicator"]))
        cat_v = jg.decode_label(str(r["category"]))
        lst = cats_by_ind.setdefault(ind_v, [])
        if cat_v not in lst:
            lst.append(cat_v)

    group_w = 0.78
    enriched: list[dict[str, object]] = []
    for r in rows:
        ind_v = jg.decode_label(str(r["indicator"]))
        cat_v = jg.decode_label(str(r["category"]))
        ck_v = jg.decode_label(str(r["category_key"]))
        idx = ind_idx_map.get(ind_v, 0)
        cats = cats_by_ind.get(ind_v, [cat_v])
        n_c = max(len(cats), 1)
        pos = cats.index(cat_v) if cat_v in cats else 0
        slot_w = group_w / n_c
        gap = min(0.03, 0.10 * slot_w)
        bar_lo = (float(idx) - 0.5 * group_w) + pos * slot_w + 0.5 * gap
        bar_hi = (float(idx) - 0.5 * group_w) + (pos + 1) * slot_w - 0.5 * gap
        enriched.append(
            {
                "indicator": ind_v,
                "class": jg.decode_label(str(r["class"])),
                "category": cat_v,
                "category_key": ck_v,
                "probability": float(r["probability"]),
                "y0": 0.0,
                "bar_lo": bar_lo,
                "bar_hi": bar_hi,
            }
        )

    df = pl.DataFrame(enriched)
    color_field = "category_key" if show_legend else "category"
    color_dom = list(dict.fromkeys(str(r[color_field]) for r in enriched))
    n_ind = len(ind_lbls)
    tick_vals = list(range(n_ind))
    ax_x = alt.Axis(
        title=None,
        values=tick_vals,
        labelExpr=jg.build_label_expr(ind_lbls),
        labelAngle=-45 if rotate_labels else 0,
        labelAlign="right" if rotate_labels else "center",
        grid=False,
    )
    sc_x = alt.Scale(domain=[-0.55, max(n_ind - 1, 0) + 0.55], nice=False, zero=False)
    color_enc = alt.Color(
        f"{color_field}:N",
        title="Response Category",
        sort=color_dom,
        legend=alt.Legend(title="Response Category"),
    )

    base = (
        alt.Chart(df)
        .mark_bar(opacity=0.88, clip=True)
        .encode(
            x=alt.X("bar_lo:Q", title=None, scale=sc_x, axis=ax_x),
            x2="bar_hi:Q",
            y=alt.Y("probability:Q", title="Probability", scale=alt.Scale(domain=[0.0, 1.0])),
            y2="y0:Q",
            color=color_enc,
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("indicator:N", title="Indicator"),
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("probability:Q", format=".3f", title="Probability"),
            ],
        )
        .properties(width=int(width), height=int(panel_height))
    )
    return base.facet(
        row=alt.Row("class:N", title=None, sort=list(class_levels)),
        spacing=12,
    )
