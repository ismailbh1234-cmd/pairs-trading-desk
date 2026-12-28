import ast
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import charts
import global_pairs_trading as gpt


def _make_synthetic_cointegrated_data(T: int = 320, beta_true: float = 1.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=T)
    log_x = np.cumsum(rng.normal(0, 0.015, T)) + 4.0
    ou = np.zeros(T)
    for t in range(1, T):
        ou[t] = 0.76 * ou[t - 1] + rng.normal(0, 0.011)
    log_y = 1.5 + beta_true * log_x + ou
    log_z = np.cumsum(rng.normal(0, 0.02, T)) + 3.5

    prices = pd.DataFrame({"Y": np.exp(log_y), "X": np.exp(log_x), "Z": np.exp(log_z)}, index=dates)
    volumes = pd.DataFrame(rng.uniform(1e5, 2e5, size=(T, 3)), columns=prices.columns, index=dates)
    macro = pd.Series(20.0 * np.exp(np.cumsum(rng.normal(0, 0.02, T))), index=dates)
    return dates, prices, volumes, macro


def test_zero_lookahead_kalman_shocks_backtest():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=300, beta_true=1.5, seed=42)
    cut = len(dates) - 80
    prices_p = prices.copy()
    volumes_p = volumes.copy()
    macro_p = macro.copy()
    prices_p.iloc[cut:] *= 2.5
    volumes_p.iloc[cut:] *= 10.0
    macro_p.iloc[cut:] *= 3.0

    kf_1 = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    kf_2 = gpt.fit_kalman_hedge(np.log(prices_p["Y"]), np.log(prices_p["X"]))
    for col in ("kalman_spread", "kalman_pred_std", "kalman_innov_z", "kalman_zscore", "hedge_beta"):
        assert np.allclose(kf_1[col].iloc[:cut].to_numpy(), kf_2[col].iloc[:cut].to_numpy(), equal_nan=True)

    sh_1 = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X", macro_shock_mode="positive")
    sh_2 = gpt.compute_macro_and_micro_shocks(prices_p, volumes_p, macro_p, {"Y": [], "X": []}, "Y", "X", macro_shock_mode="positive")
    for col in ("macro_z", "macro_shock", "news_shock", "low_liquidity", "any_shock"):
        assert (sh_1[col].iloc[:cut] == sh_2[col].iloc[:cut]).all()

    reg_1 = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    reg_2 = reg_1.copy()
    reg_2.iloc[cut:] = 0.9

    bt_1 = gpt.run_full_backtest(prices, "Y", "X", kf_1, reg_1, sh_1, ml_df=None, use_ml_gate=False)["backtest_df"]
    bt_2 = gpt.run_full_backtest(prices_p, "Y", "X", kf_2, reg_2, sh_2, ml_df=None, use_ml_gate=False)["backtest_df"]
    for col in ("raw_pos_base", "raw_pos_filtered", "rolling_cvar", "pos_scale", "ret_base", "ret_filtered"):
        assert np.allclose(bt_1[col].iloc[:cut].to_numpy(), bt_2[col].iloc[:cut].to_numpy(), equal_nan=True)


def test_zero_lookahead_walk_forward_markov():
    rng = np.random.default_rng(7)
    n = 700
    dates = pd.bdate_range("2023-01-01", periods=n)
    changes = np.concatenate([rng.normal(0, 0.01, 280), rng.normal(0, 0.035, 200), rng.normal(0, 0.01, 220)])
    spread = pd.Series(np.cumsum(changes), index=dates)
    spread_p = spread.copy()
    spread_p.iloc[600:] += np.cumsum(rng.normal(0, 0.08, 100))

    r1 = gpt.fit_markov_regime(spread)
    r2 = gpt.fit_markov_regime(spread_p)
    assert np.allclose(r1["high_vol_prob"].iloc[:599].to_numpy(), r2["high_vol_prob"].iloc[:599].to_numpy(), equal_nan=True)
    assert float(r1["high_vol_prob"].iloc[290:480].mean()) > float(r1["high_vol_prob"].iloc[120:280].mean())


def test_zero_lookahead_walk_forward_ml_and_xai():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=360, beta_true=1.1, seed=19)
    cut = len(dates) - 80
    prices_p = prices.copy()
    volumes_p = volumes.copy()
    macro_p = macro.copy()
    prices_p.iloc[cut:] *= 2.2
    volumes_p.iloc[cut:] *= 6.0
    macro_p.iloc[cut:] *= 2.5

    reg_1 = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    reg_2 = reg_1.copy()
    reg_2.iloc[cut:] = 0.9

    kf_1 = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    kf_2 = gpt.fit_kalman_hedge(np.log(prices_p["Y"]), np.log(prices_p["X"]))
    sh_1 = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")
    sh_2 = gpt.compute_macro_and_micro_shocks(prices_p, volumes_p, macro_p, {"Y": [], "X": []}, "Y", "X")

    ml_1 = gpt.fit_ml_shock_and_signal_quality(prices, "Y", "X", kf_1, reg_1, sh_1)
    ml_2 = gpt.fit_ml_shock_and_signal_quality(prices_p, "Y", "X", kf_2, reg_2, sh_2)

    assert ml_1["ml_shock_prob"].iloc[:120].isna().all()
    assert ml_1["ml_quality_prob"].iloc[:120].isna().all()
    assert np.allclose(ml_1["ml_shock_prob"].iloc[:cut].to_numpy(), ml_2["ml_shock_prob"].iloc[:cut].to_numpy(), equal_nan=True)
    assert np.allclose(ml_1["ml_quality_prob"].iloc[:cut].to_numpy(), ml_2["ml_quality_prob"].iloc[:cut].to_numpy(), equal_nan=True)

    xai_tr = gpt.build_ml_explanation(ml_1, lang="TR")
    xai_en = gpt.build_ml_explanation(ml_1, lang="EN")
    assert len(xai_tr) == 12 and len(xai_en) == 12
    assert abs(xai_tr["Shock_Imp_%"].sum() - 100.0) <= 0.5
    assert abs(xai_en["Quality_Imp_%"].sum() - 100.0) <= 0.5
    assert xai_tr["Feature"].iloc[0] in gpt.FEATURE_DISPLAY_NAMES_TR.values()
    assert xai_en["Feature"].iloc[0] in gpt.FEATURE_DISPLAY_NAMES.values()


def test_whipsaw_stoploss_lock():
    w_dates = pd.bdate_range("2024-01-01", periods=6)
    w_prices = pd.DataFrame({"Y": np.full(6, 100.0), "X": np.full(6, 100.0)}, index=w_dates)
    w_kf = pd.DataFrame({"kalman_zscore": [0.0, 2.5, 4.0, 3.0, 0.1, 2.5], "hedge_beta": [1.0] * 6}, index=w_dates)
    w_reg = pd.DataFrame({"high_vol_prob": [0.1] * 6}, index=w_dates)
    w_sh = pd.DataFrame({"macro_shock": [False] * 6, "micro_shock": [False] * 6, "any_shock": [False] * 6}, index=w_dates)

    bt = gpt.run_full_backtest(
        w_prices, "Y", "X", w_kf, w_reg, w_sh, ml_df=None, use_ml_gate=False,
        z_entry=2.2, z_exit=0.25, z_stop=3.8,
    )["backtest_df"]
    assert bt["raw_pos_base"].tolist() == [0.0, -1.0, 0.0, 0.0, 0.0, -1.0]
    assert bt["raw_pos_filtered"].tolist() == [0.0, -1.0, 0.0, 0.0, 0.0, -1.0]


def test_capital_normalization_and_two_leg_costs():
    # Positive beta = 3.0: Y +10%, X 0% -> gross = 0.10 / 4.0 = 0.025, entry turnover = 1.0, fee=10bps -> net = 0.024
    c_dates = pd.bdate_range("2024-01-01", periods=5)
    c_prices = pd.DataFrame({"Y": [100.0, 100.0, 110.0, 110.0, 110.0], "X": [100.0] * 5}, index=c_dates)
    c_kf = pd.DataFrame({"kalman_zscore": [0.0, -3.0, -3.0, 0.0, 0.0], "hedge_beta": [3.0] * 5}, index=c_dates)
    c_reg = pd.DataFrame({"high_vol_prob": [0.0] * 5}, index=c_dates)
    c_sh = pd.DataFrame({"macro_shock": [False] * 5, "micro_shock": [False] * 5, "any_shock": [False] * 5}, index=c_dates)
    bt_pos = gpt.run_full_backtest(
        c_prices, "Y", "X", c_kf, c_reg, c_sh, ml_df=None, use_ml_gate=False,
        z_entry=2.2, z_exit=0.25, z_stop=5.0, fee_bps=10.0, cvar_limit=0.05,
    )["backtest_df"]
    assert np.isclose(bt_pos["ret_base"].iloc[2], 0.024, atol=1e-9)

    # Negative beta = -1.5: Y +5%, X -10% -> gross = (0.05 - (-1.5)*(-0.10)) / 2.5 = -0.04, fee=2bps -> net = -0.0402
    nb_dates = pd.bdate_range("2024-01-01", periods=4)
    nb_prices = pd.DataFrame({"Y": [100.0, 100.0, 105.0, 105.0], "X": [100.0, 100.0, 90.0, 90.0]}, index=nb_dates)
    nb_kf = pd.DataFrame({"kalman_zscore": [0.0, -3.0, -3.0, 0.0], "hedge_beta": [-1.5] * 4}, index=nb_dates)
    nb_reg = pd.DataFrame({"high_vol_prob": [0.0] * 4}, index=nb_dates)
    nb_sh = pd.DataFrame({"macro_shock": [False] * 4, "micro_shock": [False] * 4, "any_shock": [False] * 4}, index=nb_dates)
    bt_neg = gpt.run_full_backtest(
        nb_prices, "Y", "X", nb_kf, nb_reg, nb_sh, ml_df=None, use_ml_gate=False,
        z_entry=2.2, z_exit=0.25, z_stop=5.0, fee_bps=2.0, cvar_limit=0.05,
    )["backtest_df"]
    assert np.isclose(bt_neg["ret_base"].iloc[2], -0.0402, atol=1e-9)


def test_bidirectional_cointegration_and_fdr():
    _, prices, _, _ = _make_synthetic_cointegrated_data(T=300, beta_true=1.5, seed=42)
    r_xy = gpt.scan_cointegrated_pairs(
        prices, "SYNTH", "Relaxed", pvalue_threshold=0.08, min_half_life=1.0, max_half_life=50.0, max_hurst=0.60, min_kpss_pvalue=0.01
    )
    r_yx = gpt.scan_cointegrated_pairs(
        prices[["X", "Y", "Z"]], "SYNTH", "Relaxed", pvalue_threshold=0.08, min_half_life=1.0, max_half_life=50.0, max_hurst=0.60, min_kpss_pvalue=0.01
    )
    p1 = next(p for p in r_xy if {p["leg_y"], p["leg_x"]} == {"X", "Y"})
    p2 = next(p for p in r_yx if {p["leg_y"], p["leg_x"]} == {"X", "Y"})
    assert (p1["leg_y"], p1["leg_x"]) == (p2["leg_y"], p2["leg_x"])
    assert p1["coint_qvalue"] >= p1["coint_pvalue"] - 1e-12


def test_causal_fx_to_usd_normalization():
    fx_dates = pd.bdate_range("2024-01-01", periods=10)
    p_in = pd.DataFrame({"THYAO.IS": [300.0] * 10, "LHA.DE": [10.0] * 10, "XOM": [100.0] * 10}, index=fx_dates)
    h_in = p_in * 1.02
    l_in = p_in * 0.98
    usdtry = pd.Series([np.nan, np.nan] + [30.0] * 8, index=fx_dates)
    eurusd = pd.Series([1.10] * 10, index=fx_dates)

    np_df, nh_df, nl_df, cmap = gpt.normalize_ohlc_to_usd(p_in, h_in, l_in, {"TRY": usdtry, "EUR": eurusd})
    assert len(np_df) == 8
    assert np.isclose(np_df["THYAO.IS"].iloc[0], 10.0)
    assert np.isclose(np_df["LHA.DE"].iloc[0], 11.0)
    assert np.isclose(np_df["XOM"].iloc[0], 100.0)
    assert cmap == {"THYAO.IS": "TRY", "LHA.DE": "EUR"}

    usdtry_p = usdtry.copy()
    usdtry_p.iloc[6:] = 50.0
    np_df2, nh_df2, nl_df2, _ = gpt.normalize_ohlc_to_usd(p_in, h_in, l_in, {"TRY": usdtry_p, "EUR": eurusd})
    assert np.allclose(np_df.iloc[:4].to_numpy(), np_df2.iloc[:4].to_numpy())
    assert np.allclose(nh_df.iloc[:4].to_numpy(), nh_df2.iloc[:4].to_numpy())
    assert np.allclose(nl_df.iloc[:4].to_numpy(), nl_df2.iloc[:4].to_numpy())


def test_ohlc_parkinson_micro_shock_for_volumeless_fx():
    rng = np.random.default_rng(123)
    T = 120
    dates = pd.bdate_range("2024-01-01", periods=T)
    close = pd.DataFrame({
        "EURUSD=X": 1.10 * np.exp(np.cumsum(rng.normal(0, 0.004, T))),
        "GBPUSD=X": 1.27 * np.exp(np.cumsum(rng.normal(0, 0.004, T))),
    }, index=dates)
    high = close * 1.004
    low = close * 0.996
    vol = pd.DataFrame(0.0, index=dates, columns=close.columns)
    macro = pd.Series(104.0 * np.exp(np.cumsum(rng.normal(0, 0.003, T))), index=dates)

    high.loc[dates[60], "EURUSD=X"] = close.loc[dates[60], "EURUSD=X"] * 1.04
    low.loc[dates[60], "EURUSD=X"] = close.loc[dates[60], "EURUSD=X"] * 0.96
    high.loc[dates[80], "GBPUSD=X"] = close.loc[dates[80], "GBPUSD=X"]
    low.loc[dates[80], "GBPUSD=X"] = close.loc[dates[80], "GBPUSD=X"]

    sh = gpt.compute_macro_and_micro_shocks(
        close, vol, macro, {"EURUSD=X": [], "GBPUSD=X": []}, "EURUSD=X", "GBPUSD=X", highs=high, lows=low
    )
    assert bool(sh["uses_ohlc_proxy"].iloc[-1]) is True
    assert bool(sh["news_shock"].iloc[60]) is True
    assert bool(sh["low_liquidity"].iloc[80]) is True


def test_directional_macro_shocks_and_tz_safe_events():
    dates = pd.bdate_range("2024-01-01", periods=80, tz="America/New_York")
    prices = pd.DataFrame({"Y": np.full(80, 100.0), "X": np.full(80, 100.0)}, index=dates)
    vols = pd.DataFrame({"Y": np.full(80, 1000.0), "X": np.full(80, 1000.0)}, index=dates)
    m_ser = pd.Series(np.full(80, 20.0), index=dates)
    m_ser.iloc[:60] += np.sin(np.arange(60)) * 0.2
    m_ser.iloc[65] = 40.0
    m_ser.iloc[72] = 10.0

    ev_naive = pd.Timestamp("2024-02-15")
    sh_pos = gpt.compute_macro_and_micro_shocks(prices, vols, m_ser, {"Y": [ev_naive], "X": []}, "Y", "X", macro_shock_mode="positive")
    sh_neg = gpt.compute_macro_and_micro_shocks(prices, vols, m_ser, {"Y": [ev_naive], "X": []}, "Y", "X", macro_shock_mode="negative")
    assert bool(sh_pos["macro_shock"].iloc[65]) is True
    assert bool(sh_pos["macro_shock"].iloc[72]) is False
    assert bool(sh_neg["macro_shock"].iloc[65]) is False
    assert bool(sh_neg["macro_shock"].iloc[72]) is True
    assert int(sh_pos["event_window"].sum()) > 0


def test_ablation_study_oos_and_causal_ols():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=300, beta_true=1.2, seed=99)
    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    sh = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")
    ml = gpt.fit_ml_shock_and_signal_quality(prices, "Y", "X", kf, reg, sh)
    eval_start = dates[150]

    ab_df, curves = gpt.run_ablation_study(prices, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start, lang="TR")
    assert len(ab_df) == 5
    assert "Statik OLS" in ab_df["Stage"].iloc[0]
    assert curves.loc[curves.index < eval_start].isna().all().all()
    assert curves.loc[curves.index >= eval_start].notna().all().all()

    prices_p = prices.copy()
    prices_p.iloc[165:] *= 3.0
    _, curves_p = gpt.run_ablation_study(prices_p, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start, lang="TR")
    s1 = ab_df["Stage"].iloc[0]
    assert np.allclose(curves[s1].loc[dates[150:160]].to_numpy(), curves_p[s1].loc[dates[150:160]].to_numpy())


def test_multi_pair_portfolio_causal_risk_parity():
    rng = np.random.default_rng(5)
    T = 260
    dates = pd.bdate_range("2023-01-02", periods=T)
    p_rets = {
        "A": pd.Series(rng.normal(0.0005, 0.008, T), index=dates),
        "B": pd.Series(rng.normal(0.0003, 0.015, T), index=dates),
    }
    eval_start = dates[130]
    port = gpt.build_multi_pair_portfolio(p_rets, eval_start=eval_start)
    assert np.allclose(port["weights_rp"].sum(axis=1).to_numpy(), 1.0)

    cut = T - 50
    p_rets_p = {k: v.copy() for k, v in p_rets.items()}
    p_rets_p["A"].iloc[cut:] += 0.08
    port_p = gpt.build_multi_pair_portfolio(p_rets_p, eval_start=eval_start)
    assert np.allclose(port["weights_rp"].iloc[:cut].to_numpy(), port_p["weights_rp"].iloc[:cut].to_numpy())
    assert np.allclose(port["port_rp_ret"].iloc[:cut].to_numpy(), port_p["port_rp_ret"].iloc[:cut].to_numpy())


def test_crisis_stress_test_and_custom_pair_stats():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=480, beta_true=1.3, seed=21)
    stats = gpt.evaluate_single_pair_stats(prices.iloc[:240], "Y", "X", market_label="CUSTOM", profile_name="Custom")
    assert stats["coint_pvalue"] < 0.05
    assert stats["passes_relaxed"] is True
    assert "coint_qvalue" in stats

    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    sh = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")
    bt = gpt.run_full_backtest(prices, "Y", "X", kf, reg, sh, ml_df=None, use_ml_gate=False, eval_start=dates[240])

    stress_tr = gpt.run_crisis_stress_test(bt["backtest_df"], eval_start=dates[240], lang="TR")
    stress_en = gpt.run_crisis_stress_test(bt["backtest_df"], eval_start=dates[240], lang="EN")
    expected_cols = [
        "Scenario", "Window", "Period", "Days",
        "Base_Ret_%", "Filt_Ret_%", "Base_MaxDD_%", "Filt_MaxDD_%",
        "DD_Saved_%", "Shock_Days", "Blocked_Days",
    ]
    assert list(stress_tr.columns) == expected_cols
    assert len(stress_tr) >= 1 and len(stress_en) == len(stress_tr)
    assert any("Volatilite" in s for s in stress_tr["Scenario"].tolist())
    assert any("Volatility" in s for s in stress_en["Scenario"].tolist())


def test_all_plotly_charts_tr_en_and_anti_overlap():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=320, beta_true=1.1, seed=11)
    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    sh = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")
    ml = gpt.fit_ml_shock_and_signal_quality(prices, "Y", "X", kf, reg, sh)
    eval_start = dates[160]
    bt = gpt.run_full_backtest(prices, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start)
    stress_df = gpt.run_crisis_stress_test(bt["backtest_df"], eval_start=eval_start, lang="TR")
    port = gpt.build_multi_pair_portfolio({"Y/X": bt["backtest_df"]["ret_filtered"]}, eval_start=eval_start)

    for lang in ("TR", "EN"):
        _, ab_curves = gpt.run_ablation_study(prices, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start, lang=lang)
        xai_df = gpt.build_ml_explanation(ml, lang=lang)
        f_eq = charts.make_apple_equity_fig(bt["backtest_df"], lang=lang, theme="dark")
        f_diag = charts.make_pair_diagnostic_fig(kf, bt["backtest_df"], "Y/X", oos_start=eval_start, lang=lang, theme="dark")
        f_ab = charts.make_ablation_fig(ab_curves, "Y/X", lang=lang, theme="dark")
        f_xai = charts.make_xai_fig(xai_df, "Y/X", lang=lang, theme="dark")
        f_port = charts.make_portfolio_fig(port, "SYNTH", lang=lang, theme="dark")
        f_st = charts.make_stress_test_fig(stress_df, lang=lang, theme="dark")

        assert f_eq.layout.yaxis.side == "right"
        assert f_diag.layout.legend.orientation == "h" and f_diag.layout.legend.y < 0 and f_diag.layout.margin.b >= 70
        assert f_xai.layout.barmode == "group" and f_xai.layout.margin.l >= 160
        assert f_ab.layout.legend.y < 0 and f_port.layout.legend.y > 1.0 and f_st.layout.legend.y < 0
        hm_trace = [tr for tr in f_port.data if isinstance(tr, go.Heatmap)][0]
        assert hm_trace.yaxis == "y2"
        for fig in (f_eq, f_diag, f_ab, f_xai, f_port, f_st):
            assert isinstance(fig, go.Figure) and len(fig.to_json()) > 400


def test_readable_labels_and_app_imports():
    assert gpt.format_ticker_label("GC=F", "TR") == "Altın (GC=F)"
    assert gpt.format_ticker_label("GC=F", "EN") == "Gold (GC=F)"
    assert gpt.format_pair_label("GC=F", "BZ=F", "TR") == "Altın (GC=F) / Brent Petrol (BZ=F)"
    assert gpt.describe_pair_type("GC=F", "SI=F", "TR") == "Emtia"
    assert gpt.is_equity_ticker("GDX") is False
    assert gpt.is_equity_ticker("THYAO.IS") is True

    app_path = os.path.join(PROJECT_ROOT, "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=app_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("global_pairs_trading", "charts"):
            mod = gpt if node.module == "global_pairs_trading" else charts
            for alias in node.names:
                assert hasattr(mod, alias.name), f"Missing {alias.name} in {node.module}"


def test_kpss_rejects_linear_trend_and_no_future_warnings():
    import warnings as _warnings

    rng = np.random.default_rng(77)
    t = np.arange(200, dtype=float)
    trending_spread = pd.Series(0.04 * t + rng.normal(0, 0.05, len(t)))
    stationary_spread = pd.Series(rng.normal(0, 0.1, len(t)))

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        p_trend = gpt.check_kpss_pvalue(trending_spread)
        p_stat = gpt.check_kpss_pvalue(stationary_spread)
        _ = gpt._safe_adfuller_pval(stationary_spread)

    future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warns) == 0
    assert p_trend < 0.05
    assert p_stat >= 0.05


def test_cvar_all_positive_window_and_ablation_ml_gate_off():
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=300, beta_true=1.2, seed=55)
    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    sh = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")
    ml = gpt.fit_ml_shock_and_signal_quality(prices, "Y", "X", kf, reg, sh)
    eval_start = dates[150]

    bt_no_ml = gpt.run_full_backtest(
        prices, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start, use_ml_gate=False
    )
    ab_no_ml, ab_curves = gpt.run_ablation_study(
        prices, "Y", "X", kf, reg, sh, ml_df=ml, eval_start=eval_start, use_ml_gate=False, lang="TR"
    )
    assert round(bt_no_ml["filtered"]["total_return"] * 100, 2) == ab_no_ml["OOS_Ret_%"].iloc[-1]
    assert bt_no_ml["filtered"]["n_trades"] == ab_no_ml["Trades"].iloc[-1]

    # Single-day shock interval must have strictly positive time width (t0 < t1)
    one_day_mask = pd.Series(False, index=dates)
    one_day_mask.iloc[100] = True
    intervals = charts._extract_shock_intervals(dates, one_day_mask)
    assert len(intervals) == 1 and intervals[0][0] < intervals[0][1]

    # OOS-only charts trim leading Formation NaNs
    f_ab = charts.make_ablation_fig(ab_curves, "Y/X", lang="TR", theme="dark")
    assert pd.Timestamp(f_ab.data[0].x[0]) >= eval_start

    # Positive returns window must not slash pos_scale to 0.1
    pos_dates = pd.bdate_range("2024-01-01", periods=70)
    p_up = pd.DataFrame({
        "Y": 100.0 * (1.002 ** np.arange(70)),
        "X": np.full(70, 100.0),
    }, index=pos_dates)
    kf_up = pd.DataFrame({"kalman_zscore": [-3.0] * 70, "hedge_beta": [1.0] * 70}, index=pos_dates)
    reg_up = pd.DataFrame({"high_vol_prob": [0.0] * 70}, index=pos_dates)
    sh_up = pd.DataFrame({"macro_shock": [False] * 70, "micro_shock": [False] * 70, "any_shock": [False] * 70}, index=pos_dates)
    bt_up = gpt.run_full_backtest(p_up, "Y", "X", kf_up, reg_up, sh_up, ml_df=None, use_ml_gate=False)
    assert np.isclose(bt_up["backtest_df"]["pos_scale"].iloc[-1], 1.0)


def test_missing_fx_drops_unconvertible_symbol():
    fx_dates = pd.bdate_range("2024-01-01", periods=10)
    p_in = pd.DataFrame({"THYAO.IS": [300.0] * 10, "XOM": [100.0] * 10}, index=fx_dates)
    np_df, _, _, cmap = gpt.normalize_ohlc_to_usd(p_in, p_in * 1.01, p_in * 0.99, {})
    assert "THYAO.IS" not in np_df.columns
    assert list(np_df.columns) == ["XOM"]
    assert cmap == {}


def test_app_ui_language_and_custom_pair_no_keyerror(monkeypatch):
    from streamlit.testing.v1 import AppTest

    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=320, beta_true=1.2, seed=42)
    synth_prices = pd.DataFrame(
        {
            "KO": prices["Y"],
            "PEP": prices["X"],
            "GC=F": prices["Y"] * 10.0,
            "SI=F": prices["X"] * 2.0,
        },
        index=dates,
    )
    synth_vols = pd.DataFrame(1e5, index=dates, columns=synth_prices.columns)
    synth_highs = synth_prices * 1.005
    synth_lows = synth_prices * 0.995

    def _fake_fetch(tickers, macro_ticker, start, end, fx_normalize_to_usd=False, macro_fallback="^VIX"):
        cols = [c for c in tickers if c in synth_prices.columns]
        if not cols:
            cols = ["KO", "PEP"]
        p = synth_prices[cols].copy()
        p.attrs["missing_fx_currencies"] = []
        return (
            p,
            synth_vols[cols].copy(),
            synth_highs[cols].copy(),
            synth_lows[cols].copy(),
            macro.copy(),
            {c: [] for c in cols},
        )

    monkeypatch.setattr(gpt, "fetch_market_data", _fake_fetch)

    app_path = os.path.join(PROJECT_ROOT, "app.py")
    at = AppTest.from_file(app_path, default_timeout=30).run()
    assert len(at.exception) == 0

    # Sequential filter profile and date range switches must stick on the first click
    at.selectbox(key="sb_profile_TR").select("Strict").run()
    assert len(at.exception) == 0
    assert at.selectbox(key="sb_profile_TR").value == "Strict"

    at.selectbox(key="sb_profile_TR").select("Exploratory").run()
    assert len(at.exception) == 0
    assert at.selectbox(key="sb_profile_TR").value == "Exploratory"

    at.button_group(key="sb_range_TR").select("1Y").run()
    assert len(at.exception) == 0
    assert at.button_group(key="sb_range_TR").value == "1Y"

    at.button_group(key="sb_range_TR").select("5Y").run()
    assert len(at.exception) == 0
    assert at.button_group(key="sb_range_TR").value == "5Y"

    # Enable Custom Pair in TR, switch TR -> EN -> TR and verify zero exceptions
    at.toggle(key="sb_custom_mode").set_value(True).run()
    assert len(at.exception) == 0

    at.button_group(key="lang_ctrl").select("EN").run()
    assert len(at.exception) == 0
    assert at.toggle(key="sb_custom_mode").value is True

    at.button_group(key="lang_ctrl").select("TR").run()
    assert len(at.exception) == 0
    assert at.toggle(key="sb_custom_mode").value is True


def test_futures_uses_ohlc_parkinson_and_median_volume():
    dates, prices, _, macro = _make_synthetic_cointegrated_data(T=260, beta_true=1.1, seed=31)
    # 1. Commodity futures (=F) with rollover-corrupted volume + clean OHLC must auto-use Parkinson proxy
    f_prices = pd.DataFrame({"GC=F": prices["Y"] * 10.0, "SI=F": prices["X"]}, index=dates)
    f_highs = f_prices * 1.006
    f_lows = f_prices * 0.994
    f_vols = pd.DataFrame(100.0, index=dates, columns=["GC=F", "SI=F"])
    f_vols.iloc[50, 1] = 50000.0
    f_vols.iloc[120, 1] = 60000.0
    f_sh = gpt.compute_macro_and_micro_shocks(
        f_prices, f_vols, macro, {"GC=F": [], "SI=F": []}, "SI=F", "GC=F", highs=f_highs, lows=f_lows
    )
    assert bool(f_sh["uses_ohlc_proxy"].iloc[-1]) is True
    assert int(f_sh["low_liquidity"].iloc[51:70].sum()) == 0
    assert int(f_sh["low_liquidity"].iloc[121:140].sum()) == 0

    # 2. Equity tickers with a single 100x spike day must not falsely flag next 19 normal days as low_liquidity
    e_vols = pd.DataFrame(1000.0, index=dates, columns=["Y", "X"])
    e_vols.iloc[60, 0] = 100000.0
    e_sh = gpt.compute_macro_and_micro_shocks(prices, e_vols, macro, {"Y": [], "X": []}, "Y", "X")
    assert bool(e_sh["uses_ohlc_proxy"].iloc[-1]) is False
    assert int(e_sh["low_liquidity"].iloc[61:80].sum()) == 0

    # 3. ML shock target ignores frequent low_liquidity so ml_shock_prob does not saturate >0.60 everywhere
    sat_sh = e_sh.copy()
    sat_sh["macro_shock"] = False
    sat_sh["news_shock"] = False
    sat_sh["low_liquidity"] = True
    sat_sh["any_shock"] = True
    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    ml = gpt.fit_ml_shock_and_signal_quality(prices, "Y", "X", kf, reg, sat_sh)
    valid_probs = ml["ml_shock_prob"].dropna()
    assert not valid_probs.empty
    assert float((valid_probs > 0.60).mean()) < 0.25


def test_kalman_spread_preserves_ou_persistence_and_scale_invariance():
    rng = np.random.default_rng(101)
    T = 500
    dates = pd.bdate_range("2023-01-02", periods=T)
    dx = np.cumsum(rng.normal(0, 0.012, T))
    ou = np.zeros(T)
    for t in range(1, T):
        ou[t] = 0.90 * ou[t - 1] + rng.normal(0, 0.010)

    # FX scale (x0 ~ 0.1) vs Commodity/Gold scale (x0 ~ 8.0)
    lx_fx = 0.10 + dx
    ly_fx = 0.05 + 1.25 * lx_fx + ou
    lx_au = 8.00 + dx
    ly_au = 1.50 + 1.25 * lx_au + ou

    kf_fx = gpt.fit_kalman_hedge(pd.Series(ly_fx, index=dates), pd.Series(lx_fx, index=dates))
    kf_au = gpt.fit_kalman_hedge(pd.Series(ly_au, index=dates), pd.Series(lx_au, index=dates))

    # Origin-centered Kalman spread & Z-score must be invariant to log-price offset
    assert np.allclose(kf_fx["kalman_spread"].to_numpy(), kf_au["kalman_spread"].to_numpy(), atol=1e-10)
    assert np.allclose(kf_fx["kalman_zscore"].to_numpy(), kf_au["kalman_zscore"].to_numpy(), equal_nan=True, atol=1e-10)

    # Spread autocorrelation and Z-score correlation with true OU spread must remain high
    sp = kf_fx["kalman_spread"].iloc[80:].to_numpy()
    ac_kalman = float(np.corrcoef(sp[1:], sp[:-1])[0, 1])
    ou_ser = pd.Series(ou, index=dates)
    z_true = ((ou_ser - ou_ser.rolling(60, min_periods=20).mean()) / ou_ser.rolling(60, min_periods=20).std()).iloc[80:]
    z_corr = float(np.corrcoef(kf_fx["kalman_zscore"].iloc[80:].to_numpy(), z_true.to_numpy())[0, 1])
    assert ac_kalman > 0.80
    assert z_corr > 0.85

    # Reported half-life and Hurst in scan_cointegrated_pairs match the traded Kalman spread diagnostics
    p_df = pd.DataFrame({"Y": np.exp(ly_fx), "X": np.exp(lx_fx)}, index=dates)
    scanned = gpt.scan_cointegrated_pairs(
        p_df.iloc[:250], "SYNTH", "Strict", pvalue_threshold=0.05, fdr_q_threshold=0.05
    )
    assert len(scanned) == 1
    _, _, exp_hl, exp_hurst = gpt._traded_spread_diagnostics(
        np.log(p_df["Y"].iloc[:250]), np.log(p_df["X"].iloc[:250])
    )
    assert np.isclose(scanned[0]["half_life"], exp_hl)
    assert np.isclose(scanned[0]["hurst"], exp_hurst)


def test_sidak_fdr_active_filtering_and_custom_nan_qvalue(monkeypatch):
    # 1. Sidak two-way p-value adjustment
    assert np.isclose(gpt._sidak_two_way_pvalue(0.025), 1.0 - 0.975 ** 2)

    # 2. Custom single-pair mode sets coint_qvalue to NaN (not raw p-value)
    _, prices, _, _ = _make_synthetic_cointegrated_data(T=260, beta_true=1.2, seed=42)
    c_stats = gpt.evaluate_single_pair_stats(prices.iloc[:150], "Y", "X")
    assert np.isnan(c_stats["coint_qvalue"])
    assert c_stats["coint_pvalue"] >= c_stats["coint_pvalue_raw"]

    # 3. BH-FDR q-value threshold actively filters out borderline p-values diluted by multiple testing
    rng = np.random.default_rng(77)
    T = 220
    dates = pd.bdate_range("2023-01-02", periods=T)
    # 6 independent random walks -> 15 candidate pairs
    cols = {f"S{i}": np.exp(np.cumsum(rng.normal(0, 0.015, T)) + 4.0) for i in range(6)}
    ou = np.zeros(T)
    for t in range(1, T):
        ou[t] = 0.80 * ou[t - 1] + rng.normal(0, 0.01)
    cols["S1"] = np.exp(1.1 * np.log(cols["S0"]) + ou)
    u_df = pd.DataFrame(cols, index=dates)

    # Force pair (S0, S1) to have raw p = 0.015 -> Sidak p ~ 0.0298 (< 0.05), while other 14 pairs have p = 0.60
    # Across 15 pairs, BH-FDR q for (S0, S1) = 15 * 0.0298 = 0.447 (> 0.05, <= 0.50)
    def _mock_coint(s1, s2):
        if {s1.name, s2.name} == {"S0", "S1"}:
            return -3.5, 0.015, [-3.9, -3.3, -3.0]
        return -1.0, 0.60, [-3.9, -3.3, -3.0]

    monkeypatch.setattr(gpt, "coint", _mock_coint)
    strict_res = gpt.scan_cointegrated_pairs(
        u_df, "SYNTH", "Strict", pvalue_threshold=0.05, fdr_q_threshold=0.05,
        min_half_life=0.5, max_half_life=80.0, max_hurst=0.70, min_kpss_pvalue=0.0,
    )
    wide_q_res = gpt.scan_cointegrated_pairs(
        u_df, "SYNTH", "Relaxed", pvalue_threshold=0.05, fdr_q_threshold=0.50,
        min_half_life=0.5, max_half_life=80.0, max_hurst=0.70, min_kpss_pvalue=0.0,
    )
    assert len(strict_res) == 0
    assert len(wide_q_res) == 1


def test_watchlist_ranked_by_formation_metrics_not_oos_sharpe():
    sample = pd.DataFrame([
        {
            "Pair": "KO / PEP",
            "Hurst": 0.46,
            "Coint_q(FDR)": 0.04,
            "Coint_p": 0.02,
            "FiltSharpe": 2.45,
        },
        {
            "Pair": "XOM / CVX",
            "Hurst": 0.28,
            "Coint_q(FDR)": 0.01,
            "Coint_p": 0.005,
            "FiltSharpe": -0.35,
        },
        {
            "Pair": "V / MA",
            "Hurst": 0.28,
            "Coint_q(FDR)": 0.03,
            "Coint_p": 0.015,
            "FiltSharpe": 3.10,
        },
    ])
    ranked = gpt.sort_backtest_table_by_formation(sample)
    # Must rank strictly by Formation (Hurst, Coint_q(FDR), Coint_p) ascending, ignoring OOS FiltSharpe
    assert ranked["Pair"].tolist() == ["XOM / CVX", "V / MA", "KO / PEP"]

    # Custom mode NaN q-value must not crash sorting
    custom_df = pd.DataFrame([
        {"Pair": "GC=F / SI=F", "Hurst": 0.34, "Coint_q(FDR)": np.nan, "Coint_p": 0.012, "FiltSharpe": 1.1}
    ])
    ranked_custom = gpt.sort_backtest_table_by_formation(custom_df)
    assert len(ranked_custom) == 1 and np.isnan(ranked_custom["Coint_q(FDR)"].iloc[0])


def test_negative_prices_pairwise_missing_data_and_event_error_logging(monkeypatch):
    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=300, beta_true=1.2, seed=64)

    # 1. Negative price (WTI Apr 2020 style) + late IPO column with 240 leading NaNs
    dirty = prices.copy()
    dirty.loc[dates[45], "Y"] = -37.63
    dirty.loc[dates[90], "X"] = 0.0
    dirty["LATE_IPO"] = np.nan
    dirty.loc[dates[240:], "LATE_IPO"] = 50.0

    scanned = gpt.scan_cointegrated_pairs(
        dirty.iloc[:200], "COMMODITIES", "Relaxed",
        pvalue_threshold=0.08, fdr_q_threshold=0.20, min_half_life=1.0, max_half_life=50.0, max_hurst=0.55,
    )
    assert any({p["leg_y"], p["leg_x"]} == {"Y", "X"} for p in scanned)

    c_stats = gpt.evaluate_single_pair_stats(dirty.iloc[:200], "Y", "X")
    assert np.isfinite(c_stats["coint_pvalue"])

    # normalize_ohlc_to_usd must not truncate older symbols because LATE_IPO has leading NaNs
    usd_p, _, _, _ = gpt.normalize_ohlc_to_usd(dirty, dirty * 1.01, dirty * 0.99, {})
    assert len(usd_p) == len(dirty)

    # 2. Earnings fetch failure must be recorded in prices.attrs["failed_event_symbols"]
    raw_cols = pd.MultiIndex.from_product([["Close", "Volume", "High", "Low"], ["KO", "PEP"]])
    raw_df = pd.DataFrame(100.0, index=dates[:50], columns=raw_cols)

    class _BrokenTicker:
        def __init__(self, sym):
            self.sym = sym

        def get_earnings_dates(self, limit=24):
            raise RuntimeError("Yahoo rate limit")

        @property
        def calendar(self):
            raise RuntimeError("Calendar endpoint down")

    monkeypatch.setattr(gpt.yf, "download", lambda *a, **kw: raw_df)
    monkeypatch.setattr(gpt.yf, "Ticker", _BrokenTicker)
    p_out, _, _, _, _, ev_map = gpt.fetch_market_data(["KO", "PEP"], "^VIX", "2023-01-01", "2023-04-01")
    assert p_out.attrs.get("failed_event_symbols") == ["KO", "PEP"]
    assert ev_map == {"KO": [], "PEP": []}


def test_async_close_robustness_execution_lag_and_devcontainer():
    assert gpt.is_async_market_pair("THYAO.IS", "LHA.DE") is True
    assert gpt.is_async_market_pair("GC=F", "XOM") is True
    assert gpt.is_async_market_pair("KO", "PEP") is False

    dates, prices, volumes, macro = _make_synthetic_cointegrated_data(T=320, beta_true=1.2, seed=88)
    kf = gpt.fit_kalman_hedge(np.log(prices["Y"]), np.log(prices["X"]))
    reg = pd.DataFrame({"high_vol_prob": 0.1}, index=dates)
    sh = gpt.compute_macro_and_micro_shocks(prices, volumes, macro, {"Y": [], "X": []}, "Y", "X")

    rob_df = gpt.run_async_close_robustness_check(
        prices, "Y", "X", kf, reg, sh, ml_df=None, eval_start=dates[160], use_ml_gate=False, lang="TR"
    )
    assert len(rob_df) == 3
    assert list(rob_df.columns) == ["Mode", "OOS_Ret_%", "Sharpe", "Calmar", "MaxDD_%", "Trades"]

    # Verify .devcontainer/devcontainer.json does not disable CORS or XSRF protection
    devc_path = os.path.join(PROJECT_ROOT, ".devcontainer", "devcontainer.json")
    with open(devc_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "enableCORS" not in content
    assert "enableXsrfProtection" not in content




