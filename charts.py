import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

APPLE_THEMES = {
    "dark": {
        "bg": "#000000",
        "panel": "#111113",
        "grid": "#262629",
        "text": "#FFFFFF",
        "muted": "#8E8E93",
        "green": "#30D158",
        "red": "#FF453A",
        "blue": "#0A84FF",
        "orange": "#FF9F0A",
        "purple": "#BF5AF2",
        "green_fill": "rgba(48, 209, 88, 0.14)",
        "red_fill": "rgba(255, 69, 58, 0.14)",
        "shock_fill": "rgba(255, 69, 58, 0.11)",
        "pair_ghost": "rgba(142, 142, 147, 0.30)",
        "hover_bg": "#1C1C1E",
        "heatmap_text": "#000000",
        "oos_bg": "rgba(0, 0, 0, 0.85)",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F9F9FB",
        "grid": "#E5E5EA",
        "text": "#000000",
        "muted": "#6C6C70",
        "green": "#34C759",
        "red": "#FF3B30",
        "blue": "#007AFF",
        "orange": "#FF9500",
        "purple": "#AF52DE",
        "green_fill": "rgba(52, 199, 89, 0.14)",
        "red_fill": "rgba(255, 59, 48, 0.14)",
        "shock_fill": "rgba(255, 59, 48, 0.09)",
        "pair_ghost": "rgba(108, 108, 112, 0.30)",
        "hover_bg": "#FFFFFF",
        "heatmap_text": "#000000",
        "oos_bg": "rgba(255, 255, 255, 0.90)",
    },
}


def _palette(theme: str) -> dict:
    return APPLE_THEMES.get(theme, APPLE_THEMES["dark"])


def _apply_apple_layout(
    fig: go.Figure,
    p: dict,
    height: int,
    margin: dict,
    hovermode: str = "x unified",
) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=p["bg"],
        plot_bgcolor=p["panel"],
        font=dict(
            color=p["text"],
            family='-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", sans-serif',
            size=12,
        ),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor=p["hover_bg"], bordercolor=p["grid"], font=dict(color=p["text"], size=11)),
        margin=margin,
    )
    fig.update_xaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        linecolor=p["grid"],
        tickfont=dict(color=p["muted"], size=10),
        showspikes=True,
        spikecolor=p["muted"],
        spikethickness=1,
    )
    fig.update_yaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        linecolor=p["grid"],
        tickfont=dict(color=p["muted"], size=10),
    )
    return fig


def _add_oos_line(fig: go.Figure, oos_start: pd.Timestamp | None, row_yrefs: list[str], p: dict) -> None:
    if oos_start is None:
        return
    oos_iso = pd.Timestamp(oos_start).strftime("%Y-%m-%dT%H:%M:%S")
    for i, yref in enumerate(row_yrefs):
        fig.add_shape(
            type="line",
            x0=oos_iso,
            x1=oos_iso,
            y0=0,
            y1=1,
            yref=yref,
            line=dict(color=p["muted"], width=1.1, dash="dot"),
            opacity=0.85,
        )
        if i == 0:
            fig.add_annotation(
                x=oos_iso,
                y=0.96,
                yref=yref,
                text="OOS",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(color=p["text"], size=10),
                bgcolor=p["oos_bg"],
                bordercolor=p["grid"],
                borderwidth=1,
                borderpad=3,
            )


def _extract_shock_intervals(index: pd.Index, mask: pd.Series, max_intervals: int = 250) -> list[tuple[str, str]]:
    vals = mask.reindex(index).fillna(False).to_numpy(dtype=bool)
    intervals: list[tuple[str, str]] = []
    start_idx = None
    half_day = pd.Timedelta(hours=12)
    for i, flag in enumerate(vals):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            t0 = (pd.Timestamp(index[start_idx]) - half_day).strftime("%Y-%m-%dT%H:%M:%S")
            t1 = (pd.Timestamp(index[i - 1]) + half_day).strftime("%Y-%m-%dT%H:%M:%S")
            intervals.append((t0, t1))
            start_idx = None
    if start_idx is not None:
        t0 = (pd.Timestamp(index[start_idx]) - half_day).strftime("%Y-%m-%dT%H:%M:%S")
        t1 = (pd.Timestamp(index[-1]) + half_day).strftime("%Y-%m-%dT%H:%M:%S")
        intervals.append((t0, t1))
    if len(intervals) > max_intervals:
        intervals = intervals[-max_intervals:]
    return intervals


def make_apple_equity_fig(
    bt_df: pd.DataFrame,
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    fig = go.Figure()

    filt_ser = bt_df["cum_filtered"].dropna() * 100.0
    base_ser = bt_df["cum_base"].dropna() * 100.0
    final_val = float(filt_ser.iloc[-1]) if not filt_ser.empty else 0.0
    line_color = p["green"] if final_val >= 0 else p["red"]
    fill_color = p["green_fill"] if final_val >= 0 else p["red_fill"]

    if not base_ser.empty:
        fig.add_trace(
            go.Scatter(
                x=base_ser.index,
                y=base_ser,
                mode="lines",
                name="Baz (%)" if tr else "Base (%)",
                line=dict(color=p["muted"], width=1.4, dash="dash"),
            )
        )
    if not filt_ser.empty:
        fig.add_trace(
            go.Scatter(
                x=filt_ser.index,
                y=filt_ser,
                mode="lines",
                name="Tam Filtreli (%)" if tr else "Full Filtered (%)",
                line=dict(color=line_color, width=2.4),
                fill="tozeroy",
                fillcolor=fill_color,
            )
        )

    fig.add_hline(y=0.0, line=dict(color=p["muted"], width=1.0, dash="dot"), opacity=0.55)
    _apply_apple_layout(fig, p, height=300, margin=dict(l=12, r=52, t=26, b=28))
    fig.update_layout(
        plot_bgcolor=p["bg"],
        legend=dict(
            orientation="h",
            x=0.0,
            y=1.10,
            xanchor="left",
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        ),
    )
    fig.update_xaxes(showgrid=False, showline=False)
    fig.update_yaxes(side="right", showline=False, ticksuffix="%", gridcolor=p["grid"])
    return fig


def make_pair_diagnostic_fig(
    kf_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    title_prefix: str = "",
    z_entry: float = 2.2,
    z_stop: float = 3.8,
    oos_start: pd.Timestamp | None = None,
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    subplot_titles = (
        (
            "Kalman Z-Skoru, Şok Bantları ve İşlem Noktaları",
            "Walk-Forward ML ve Markov Yüksek Volatilite Olasılıkları",
            "OOS Kümülatif Getiri (%) — Baz vs Tam Filtreli",
        )
        if tr
        else (
            "Kalman Z-Score, Shock Bands & Trade Markers",
            "Walk-Forward ML & Markov High-Volatility Probabilities",
            "OOS Cumulative Return (%) — Base vs Full Filtered",
        )
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.42, 0.26, 0.32],
        subplot_titles=subplot_titles,
    )

    kf_clean = kf_df.dropna(subset=["kalman_zscore"]) if "kalman_zscore" in kf_df.columns else kf_df
    z_ser = kf_clean["kalman_zscore"]

    fig.add_trace(
        go.Scatter(
            x=z_ser.index,
            y=z_ser,
            mode="lines",
            name="Z-Skor" if tr else "Z-Score",
            line=dict(color=p["blue"], width=1.7),
            legendgroup="z",
            hovertemplate="%{y:+.2f}<extra>Z</extra>",
        ),
        row=1,
        col=1,
    )
    for lvl, color, dash in [
        (0.0, p["muted"], "dot"),
        (z_entry, p["orange"], "dash"),
        (-z_entry, p["orange"], "dash"),
        (z_stop, p["red"], "dot"),
        (-z_stop, p["red"], "dot"),
    ]:
        fig.add_hline(y=lvl, line=dict(color=color, width=1.0, dash=dash), opacity=0.65, row=1, col=1)

    if "any_shock" in bt_df.columns:
        for t0, t1 in _extract_shock_intervals(bt_df.index, bt_df["any_shock"]):
            fig.add_shape(
                type="rect",
                x0=t0,
                x1=t1,
                y0=0,
                y1=1,
                yref="y domain",
                fillcolor=p["shock_fill"],
                line=dict(width=0),
                layer="below",
            )

    if "raw_pos_filtered" in bt_df.columns and "z" in bt_df.columns:
        pos = bt_df["raw_pos_filtered"]
        prev_pos = pos.shift(1).fillna(0.0)
        long_in = (prev_pos == 0) & (pos == 1)
        short_in = (prev_pos == 0) & (pos == -1)
        exits = (prev_pos != 0) & (pos == 0)

        markers = [
            (long_in, "Long", "triangle-up", p["green"]),
            (short_in, "Short", "triangle-down", p["red"]),
            (exits, "Çıkış" if tr else "Exit", "diamond", p["orange"]),
        ]
        for mask, label, symbol, color in markers:
            pts = bt_df.loc[mask]
            if not pts.empty:
                fig.add_trace(
                    go.Scatter(
                        x=pts.index,
                        y=pts["z"],
                        mode="markers",
                        name=label,
                        marker=dict(symbol=symbol, size=8, color=color, line=dict(color=p["bg"], width=0.8)),
                        legendgroup="z",
                        hovertemplate=f"{label}: %{{y:+.2f}}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    if "ml_shock_prob" in bt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["ml_shock_prob"],
                mode="lines",
                name="ML Şok" if tr else "ML Shock",
                line=dict(color=p["red"], width=1.5),
                legendgroup="prob",
                hovertemplate="%{y:.2f}<extra>" + ("ML Şok" if tr else "ML Shock") + "</extra>",
            ),
            row=2,
            col=1,
        )
    if "ml_quality_prob" in bt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["ml_quality_prob"],
                mode="lines",
                name="ML Kalite" if tr else "ML Qual",
                line=dict(color=p["green"], width=1.5),
                legendgroup="prob",
                hovertemplate="%{y:.2f}<extra>" + ("ML Kalite" if tr else "ML Qual") + "</extra>",
            ),
            row=2,
            col=1,
        )
    if "high_vol_prob" in bt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["high_vol_prob"],
                mode="lines",
                name="Markov HV",
                line=dict(color=p["orange"], width=1.3, dash="dot"),
                legendgroup="prob",
                hovertemplate="%{y:.2f}<extra>Markov HV</extra>",
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0.5, line=dict(color=p["muted"], width=1.0, dash="dot"), opacity=0.5, row=2, col=1)
    fig.update_yaxes(
        range=[0, 1.05],
        title_text="Olasılık" if tr else "Probability",
        title_font=dict(size=11, color=p["muted"]),
        row=2,
        col=1,
    )

    if "cum_base" in bt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["cum_base"] * 100.0,
                mode="lines",
                name="Baz %" if tr else "Base %",
                line=dict(color=p["muted"], width=1.5, dash="dash"),
                legendgroup="ret",
                hovertemplate="%{y:+.2f}%<extra>" + ("Baz" if tr else "Base") + "</extra>",
            ),
            row=3,
            col=1,
        )
    if "cum_filtered" in bt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=bt_df.index,
                y=bt_df["cum_filtered"] * 100.0,
                mode="lines",
                name="Filtreli %" if tr else "Filtered %",
                line=dict(color=p["green"], width=2.2),
                fill="tozeroy",
                fillcolor=p["green_fill"],
                legendgroup="ret",
                hovertemplate="%{y:+.2f}%<extra>" + ("Filtreli" if tr else "Filtered") + "</extra>",
            ),
            row=3,
            col=1,
        )
    fig.add_hline(y=0.0, line=dict(color=p["muted"], width=1.0, dash="dot"), opacity=0.5, row=3, col=1)
    fig.update_yaxes(title_text="Z-Skoru" if tr else "Z-Score", title_font=dict(size=11, color=p["muted"]), row=1, col=1)
    fig.update_yaxes(title_text="Getiri (%)" if tr else "Return (%)", title_font=dict(size=11, color=p["muted"]), row=3, col=1)

    _add_oos_line(fig, oos_start, ["y domain", "y2 domain", "y3 domain"], p)
    _apply_apple_layout(fig, p, height=880, margin=dict(l=54, r=22, t=44, b=126))
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.0,
            y=-0.08,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        )
    )
    for ann in fig.layout.annotations:
        if ann.text != "OOS":
            ann.font = dict(color=p["text"], size=11.5)
    return fig


def make_ablation_fig(
    curves_df: pd.DataFrame,
    pair_label: str = "",
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    fig = go.Figure()
    plot_df = curves_df.dropna(how="all") if not curves_df.empty else curves_df
    if plot_df.empty:
        plot_df = curves_df
    palette = [
        (p["muted"], "dot", 1.5),
        (p["blue"], "dash", 1.8),
        (p["orange"], "dashdot", 1.8),
        (p["purple"], "solid", 2.0),
        (p["green"], "solid", 2.6),
    ]
    cols = list(plot_df.columns)
    for idx, col in enumerate(cols):
        color, dash, width = palette[idx % len(palette)]
        is_final = idx == len(cols) - 1
        ser = plot_df[col].dropna()
        fig.add_trace(
            go.Scatter(
                x=ser.index,
                y=ser * 100.0,
                mode="lines",
                name=col,
                line=dict(color=color, dash=dash, width=width),
                fill="tozeroy" if is_final else None,
                fillcolor=p["green_fill"] if is_final else None,
            )
        )
    fig.add_hline(y=0.0, line=dict(color=p["muted"], width=1.0, dash="dot"), opacity=0.5)
    fig.update_yaxes(title_text="OOS Getiri (%)" if tr else "OOS Return (%)", title_font=dict(size=11, color=p["muted"]))
    _apply_apple_layout(fig, p, height=465, margin=dict(l=56, r=24, t=28, b=128))
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.0,
            y=-0.18,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        )
    )
    return fig


def make_xai_fig(
    xai_df: pd.DataFrame,
    pair_label: str = "",
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    ordered = xai_df.sort_values(by="Quality_Imp_%", ascending=True)
    fig = go.Figure()
    custom = np.stack([ordered["Latest_Value"], ordered["Latest_ZScore"]], axis=1)

    shock_hover = (
        "<b>%{y}</b><br>Şok Önemi: %{x:.2f}%<br>Güncel: %{customdata[0]:.4f}<br>Z-Skor: %{customdata[1]:+.2f}<extra></extra>"
        if tr
        else "<b>%{y}</b><br>Shock Imp: %{x:.2f}%<br>Latest: %{customdata[0]:.4f}<br>Z-Score: %{customdata[1]:+.2f}<extra></extra>"
    )
    qual_hover = (
        "<b>%{y}</b><br>Kalite Önemi: %{x:.2f}%<br>Güncel: %{customdata[0]:.4f}<br>Z-Skor: %{customdata[1]:+.2f}<extra></extra>"
        if tr
        else "<b>%{y}</b><br>Quality Imp: %{x:.2f}%<br>Latest: %{customdata[0]:.4f}<br>Z-Score: %{customdata[1]:+.2f}<extra></extra>"
    )

    fig.add_trace(
        go.Bar(
            y=ordered["Feature"],
            x=ordered["Shock_Imp_%"],
            orientation="h",
            name="Şok/Kırılım Modeli (%)" if tr else "Shock/Break Model (%)",
            marker=dict(color=p["red"], opacity=0.90),
            customdata=custom,
            hovertemplate=shock_hover,
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered["Feature"],
            x=ordered["Quality_Imp_%"],
            orientation="h",
            name="Meta-Label Kalite (%)" if tr else "Meta-Label Quality (%)",
            marker=dict(color=p["green"], opacity=0.90),
            customdata=custom,
            hovertemplate=qual_hover,
        )
    )

    max_val = max(
        float(ordered["Shock_Imp_%"].max()) if not ordered.empty else 0.0,
        float(ordered["Quality_Imp_%"].max()) if not ordered.empty else 0.0,
        5.0,
    )
    fig.update_xaxes(
        range=[0, max_val * 1.18],
        title_text="Özellik Önemi (%)" if tr else "Feature Importance (%)",
        title_font=dict(size=11, color=p["muted"]),
    )
    fig.update_yaxes(tickfont=dict(color=p["text"], size=11))
    _apply_apple_layout(
        fig,
        p,
        height=460,
        margin=dict(l=185, r=32, t=44, b=44),
        hovermode="y unified",
    )
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.10,
        legend=dict(
            orientation="h",
            x=1.0,
            y=1.06,
            xanchor="right",
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        ),
    )
    return fig


def make_portfolio_fig(
    portfolio_res: dict,
    market_label: str = "",
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    raw_avg = float(portfolio_res["avg_pairwise_corr"])
    avg_c = 0.0 if abs(raw_avg) < 0.005 else raw_avg
    corr = portfolio_res["corr_matrix"]
    labels = corr.columns.tolist()
    is_single_pair = len(labels) <= 1

    if is_single_pair:
        corr_title = "OOS Korelasyon Matrisi (Tek Çift)" if tr else "OOS Correlation Matrix (Single Pair)"
    else:
        corr_title = f"OOS Korelasyon Matrisi (Ort: {avg_c:.2f})" if tr else f"OOS Correlation Matrix (Avg: {avg_c:.2f})"

    subplot_titles = (
        ("OOS Kümülatif Portföy Eğrileri (%)", corr_title)
        if tr
        else ("OOS Cumulative Portfolio Curves (%)", corr_title)
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.18,
        row_heights=[0.66, 0.34] if is_single_pair else [0.46, 0.54],
        subplot_titles=subplot_titles,
    )

    pair_cum_df = portfolio_res["pair_cum_df"].dropna(how="all")
    for col in pair_cum_df.columns:
        ser = pair_cum_df[col].dropna()
        if ser.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=ser.index,
                y=ser * 100.0,
                mode="lines",
                name=col,
                line=dict(color=p["pair_ghost"], width=1.0),
                showlegend=False,
                hovertemplate=f"{col}: %{{y:+.2f}}%<extra></extra>",
            ),
            row=1,
            col=1,
        )

    cum_ew = portfolio_res["cum_ew"].dropna()
    cum_rp = portfolio_res["cum_rp"].dropna()

    fig.add_trace(
        go.Scatter(
            x=cum_ew.index,
            y=cum_ew * 100.0,
            mode="lines",
            name="Eşit Ağırlık (1/N)" if tr else "Equal-Weight (1/N)",
            line=dict(color=p["blue"], width=1.9, dash="dash"),
            hovertemplate="%{y:+.2f}%<extra>1/N</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cum_rp.index,
            y=cum_rp * 100.0,
            mode="lines",
            name="Inverse-Vol Risk Parity",
            line=dict(color=p["green"], width=2.5),
            fill="tozeroy",
            fillcolor=p["green_fill"],
            hovertemplate="%{y:+.2f}%<extra>Risk Parity</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line=dict(color=p["muted"], width=1.0, dash="dot"), opacity=0.5, row=1, col=1)
    fig.update_yaxes(title_text="Getiri (%)" if tr else "Return (%)", title_font=dict(size=11, color=p["muted"]), row=1, col=1)

    if is_single_pair and theme == "dark":
        corr_scale = [[0.0, "#1C1C1E"], [1.0, "#1F3A5F"]]
    elif theme == "dark":
        corr_scale = [
            [0.0, "#0A84FF"],
            [0.25, "#123C69"],
            [0.5, "#1C1C1E"],
            [0.75, "#7A232E"],
            [1.0, "#D9383A"],
        ]
    else:
        corr_scale = "RdBu_r"

    fig.add_trace(
        go.Heatmap(
            z=corr.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=corr_scale,
            texttemplate="%{z:.2f}",
            textfont=dict(color="#FFFFFF" if theme == "dark" else "#000000", size=11),
            showscale=not is_single_pair,
            colorbar=dict(x=1.02, y=0.22, len=0.44, thickness=12, tickfont=dict(color=p["muted"], size=10)),
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(tickangle=0 if is_single_pair else -22, tickfont=dict(size=10, color=p["muted"]), row=2, col=1)
    fig.update_yaxes(tickfont=dict(size=10, color=p["text"]), autorange="reversed", row=2, col=1)

    _apply_apple_layout(
        fig,
        p,
        height=540 if is_single_pair else 740,
        margin=dict(l=145, r=42, t=68, b=56),
        hovermode="closest",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.0,
            y=1.055,
            xanchor="left",
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        )
    )
    for ann in fig.layout.annotations:
        ann.font = dict(color=p["text"], size=12)
    return fig


def make_stress_test_fig(
    stress_df: pd.DataFrame,
    lang: str = "TR",
    theme: str = "dark",
) -> go.Figure:
    p = _palette(theme)
    tr = lang == "TR"
    fig = go.Figure()

    if stress_df is None or stress_df.empty:
        _apply_apple_layout(fig, p, height=300, margin=dict(l=48, r=24, t=28, b=40))
        return fig

    def _wrap_scenario(text: str, max_len: int = 18) -> str:
        words = str(text).split()
        lines: list[str] = []
        curr: list[str] = []
        curr_len = 0
        for w in words:
            if curr and curr_len + 1 + len(w) > max_len:
                lines.append(" ".join(curr))
                curr = [w]
                curr_len = len(w)
            else:
                curr.append(w)
                curr_len += len(w) + (1 if curr_len > 0 else 0)
        if curr:
            lines.append(" ".join(curr))
        return "<br>".join(lines[:3])

    scenarios = [_wrap_scenario(s) for s in stress_df["Scenario"].tolist()]
    base_dd = stress_df["Base_MaxDD_%"].abs()
    filt_dd = stress_df["Filt_MaxDD_%"].abs()
    custom = np.stack(
        [
            stress_df["Base_Ret_%"],
            stress_df["Filt_Ret_%"],
            stress_df["DD_Saved_%"],
            stress_df["Shock_Days"],
            stress_df["Blocked_Days"],
        ],
        axis=1,
    )

    base_hover = (
        "<b>%{x}</b><br>Baz Maks. Düşüş: %{y:.2f}%<br>Baz Getiri: %{customdata[0]:+.2f}%<br>Şok Günü: %{customdata[3]:.0f}<extra></extra>"
        if tr
        else "<b>%{x}</b><br>Base MaxDD: %{y:.2f}%<br>Base Ret: %{customdata[0]:+.2f}%<br>Shock Days: %{customdata[3]:.0f}<extra></extra>"
    )
    filt_hover = (
        "<b>%{x}</b><br>Filtreli Maks. Düşüş: %{y:.2f}%<br>Filtreli Getiri: %{customdata[1]:+.2f}%<br>Korunan DD: %{customdata[2]:+.2f}%<br>Engellenen Gün: %{customdata[4]:.0f}<extra></extra>"
        if tr
        else "<b>%{x}</b><br>Filtered MaxDD: %{y:.2f}%<br>Filtered Ret: %{customdata[1]:+.2f}%<br>DD Saved: %{customdata[2]:+.2f}%<br>Blocked Days: %{customdata[4]:.0f}<extra></extra>"
    )

    fig.add_trace(
        go.Bar(
            x=scenarios,
            y=base_dd,
            name="Baz Maks. Düşüş (%)" if tr else "Base Max Drawdown (%)",
            marker=dict(color=p["red"], opacity=0.85),
            customdata=custom,
            hovertemplate=base_hover,
        )
    )
    fig.add_trace(
        go.Bar(
            x=scenarios,
            y=filt_dd,
            name="Tam Filtreli Maks. Düşüş (%)" if tr else "Full Filtered Drawdown (%)",
            marker=dict(color=p["green"], opacity=0.90),
            customdata=custom,
            hovertemplate=filt_hover,
        )
    )

    fig.update_yaxes(
        title_text="Kayıp Derinliği (% — düşük = iyi)" if tr else "Drawdown Depth (% — lower is better)",
        title_font=dict(size=11, color=p["muted"]),
        ticksuffix="%",
    )
    fig.update_xaxes(tickangle=0, tickfont=dict(color=p["text"], size=10))
    _apply_apple_layout(fig, p, height=420, margin=dict(l=66, r=24, t=32, b=110), hovermode="closest")
    fig.update_layout(
        barmode="group",
        bargap=0.30,
        bargroupgap=0.10,
        legend=dict(
            orientation="h",
            x=0.0,
            y=-0.22,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
        ),
    )
    return fig
