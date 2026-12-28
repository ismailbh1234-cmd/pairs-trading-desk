from datetime import date, timedelta
import html
import importlib

import numpy as np
import pandas as pd
import streamlit as st

import charts as _charts_mod
import global_pairs_trading as _gpt_mod

# Streamlit Community Cloud hot-reloads app.py on git push without reloading imported helper
# modules already cached in sys.modules; reload automatically when an older module revision is in RAM.
if getattr(_gpt_mod, "_ENGINE_REV", 0) < 3 or not hasattr(_gpt_mod, "sort_backtest_table_by_formation"):
    _gpt_mod = importlib.reload(_gpt_mod)
    _charts_mod = importlib.reload(_charts_mod)

from charts import (
    make_ablation_fig,
    make_apple_equity_fig,
    make_pair_diagnostic_fig,
    make_portfolio_fig,
    make_stress_test_fig,
    make_xai_fig,
)
from global_pairs_trading import (
    _ENGINE_REV,
    FILTER_PROFILES,
    MARKET_CONFIGS,
    build_ml_explanation,
    build_multi_pair_portfolio,
    compute_macro_and_micro_shocks,
    describe_pair_type,
    evaluate_single_pair_stats,
    fetch_market_data,
    fit_kalman_hedge,
    fit_markov_regime,
    fit_ml_shock_and_signal_quality,
    format_pair_label,
    format_ticker_label,
    is_async_market_pair,
    run_ablation_study,
    run_async_close_robustness_check,
    run_crisis_stress_test,
    run_full_backtest,
    scan_cointegrated_pairs,
    sort_backtest_table_by_formation,
)

_init_lang = st.session_state.get("lang_ctrl", "TR")
st.set_page_config(
    page_title="Borsa — Pairs Trading" if _init_lang == "TR" else "Stocks — Pairs Trading",
    layout="wide",
    initial_sidebar_state="expanded",
)

APPLE_CSS_TOKENS = {
    "dark": {
        "bg": "#000000",
        "surface": "#1C1C1E",
        "surface_alt": "#2C2C2E",
        "border": "#2C2C2E",
        "text": "#FFFFFF",
        "muted": "#8E8E93",
        "green": "#30D158",
        "red": "#FF453A",
        "blue": "#0A84FF",
        "orange": "#FF9F0A",
        "active_bg": "rgba(10, 132, 255, 0.16)",
        "input_bg": "#1C1C1E",
    },
    "light": {
        "bg": "#FFFFFF",
        "surface": "#F2F2F7",
        "surface_alt": "#E5E5EA",
        "border": "#D1D1D6",
        "text": "#000000",
        "muted": "#6C6C70",
        "green": "#34C759",
        "red": "#FF3B30",
        "blue": "#007AFF",
        "orange": "#FF9500",
        "active_bg": "rgba(0, 122, 255, 0.10)",
        "input_bg": "#FFFFFF",
    },
}

TEXTS = {
    "TR": {
        "watchlist": "İzleme Listesi",
        "sidebar_params": "Parametreler",
        "market_universe": "Piyasa Evreni",
        "filter_profile": "Filtre Profili",
        "date_range": "Tarih Aralığı",
        "range_custom": "Özel",
        "start_date": "Başlangıç Tarihi",
        "end_date": "Bitiş Tarihi",
        "err_short_window": "Eşbütünleşme ve OOS testi için en az 6 aylık (180 gün) bir tarih aralığı seçin.",
        "formation_ratio": "Formation (Eğitim) Oranı",
        "max_pairs": "Maks. Çift Sayısı",
        "sidebar_signal": "Sinyal ve Risk",
        "fee_bps": "Maliyet (bps / bacak)",
        "z_entry": "Z-Skoru Giriş",
        "z_exit": "Z-Skoru Çıkış",
        "z_stop": "Z-Skoru Stop-Loss",
        "max_hv": "Maks. Yüksek-Vol Olasılığı",
        "cvar_limit": "Günlük %95 CVaR Limiti",
        "sidebar_ml": "ML Katmanı",
        "use_ml": "Walk-Forward ML Kapısı",
        "max_ml_shock": "Maks. ML Şok Olasılığı",
        "min_ml_qual": "Min. ML Kalite (Meta-Label)",
        "err_dates": "Başlangıç tarihi bitiş tarihinden önce olmalıdır.",
        "spin_scan": "Formation penceresinde eşbütünleşik çiftler taranıyor...",
        "no_pairs": "Formation penceresinde filtreyi geçen çift bulunamadı. 'Esnek (Relaxed)' veya 'Geniş (Exploratory)' profilini deneyin.",
        "progress_init": "Modeller hazırlanıyor",
        "progress_item": "Hazırlanıyor",
        "fx_on": "USD-Düzeltmeli",
        "fx_off": "Yerel Para",
        "shock_ohlc": "OHLC Parkinson",
        "shock_vol": "Hacim Oranı",
        "tabs": ["Genel Bakış", "Katman & Stres", "Açıklanabilir AI (XAI)", "Portföy ve Tablo"],
        "custom_toggle": "Özel Çift Analizi (Custom Pair)",
        "custom_y": "1. Varlık (Y)",
        "custom_x": "2. Varlık (X)",
        "custom_macro": "Makro Gösterge",
        "custom_fx": "Fiyatları USD'ye normalize et",
        "custom_hint": "Örn: GC=F / SI=F, THYAO.IS / PGSUS.IS, EURUSD=X / GBPUSD=X, BTC-USD / ETH-USD",
        "custom_err_same": "Lütfen iki farklı varlık kodu girin.",
        "custom_err_data": "Girilen semboller için yeterli ortak veri indirilemedi. Yahoo Finance kodlarını kontrol edin.",
        "custom_swapped_note": "Eşbütünleşme testi daha güçlü p-değeri verdiği için bacak yönü otomatik olarak optimize edildi.",
        "custom_coint_pass": "Seçili filtre profilindeki eşbütünleşme kriterlerini geçti.",
        "custom_coint_warn": "Uyarı: Bu çift seçili filtre profilindeki eşbütünleşme/durağanlık eşiklerini geçemedi; sonuçlar keşif amaçlıdır.",
        "missing_fx_warn": "Bazı döviz kurları indirilemediği için USD'ye çevrilemeyen semboller hariç tutuldu:",
        "failed_events_warn": "Bilanço takvimi alınamayan semboller (bilanço mikro-şok penceresi bu sembollerde devre dışı):",
        "wl_rank_note": "Sıralama: Formation (Hurst & FDR q)",
        "use_fdr_gate": "Katı BH-FDR q Filtresi",
        "max_fdr_q": "Maks. BH-FDR q Eşiği",
        "exec_lag": "Ek Yürütme Gecikmesi (Gün)",
        "async_sub": "Asenkron Borsa Kapanışı Sağlamlık Kontrolü",
        "async_cap": "Farklı zaman dilimlerinde kapanan bacaklar için Standart Günlük (T+1), +1 Gün Gecikmeli (T+2) ve Haftalık (W-FRI) yürütme karşılaştırması.",
        "cost_note": "Maliyet notu: Komisyon/spread ve günlük beta dengelemesi dahildir; açığa satış ödünç, fonlama ve vadeli kontrat vade geçiş (roll) maliyetleri hariçtir.",
        "stress_sub": "Kriz Stres Testi",
        "stress_cap": "Tarihsel şok dönemlerinde ve en yüksek volatiliteli 30 günlük OOS penceresinde Baz vs Tam Filtreli koruma karşılaştırması (DD Koruma % > 0 = daha az kayıp).",
        "stress_empty": "Bu tarih aralığında örtüşen bir stres dönemi bulunamadı.",
        "stress_dl": "Stres Testi CSV İndir",
        "base_lbl": "Baz",
        "diag_sub": "Teknik Tanı Grafiği",
        "stat_z": "Kalman Z",
        "stat_beta": "Kalman Beta",
        "stat_cp": "Eşbütünleşme p (Šidák)",
        "stat_cq": "FDR q (Bilgi)",
        "stat_hl": "Yarı Ömür (Gün)",
        "stat_hurst": "Hurst Üssü",
        "stat_trades": "OOS İşlem",
        "stat_hv": "Markov Yüksek-Vol",
        "stat_sharpe": "OOS Sharpe",
        "stat_calmar": "Calmar",
        "stat_dd": "Maks. Düşüş",
        "stat_cvar": "CVaR %95",
        "stat_ml_shk": "ML Şok",
        "stat_ml_q": "ML Kalite",
        "stat_reason": "Durum",
        "ab_sub": "Katman Analizi (Ablation) — Katman Katman Katkı",
        "ab_cap": "Statik OLS → Kalman → Walk-Forward Markov → Makro/Mikro Şok → Meta-Label ML + CVaR.",
        "ab_dl": "Ablation CSV İndir",
        "xai_sub": "Özellik Önemi ve Aktif Etkenler",
        "xai_empty": "Bu çift için henüz ML özellik önem verisi üretilemedi.",
        "xai_cap": "Son gün kararını en çok etkileyen 3 aktif faktör",
        "port_sub": "Çoklu-Çift OOS Portföyü",
        "port_empty": "Portföy oluşturmak için yeterli çift verisi bulunamadı.",
        "p_pairs": "Çift",
        "p_corr": "Ort. Kor.",
        "p_sharpe": "RP Sharpe",
        "p_alloc_ew": "Eşit Ağırlık (1/N)",
        "p_alloc_rp": "Inverse-Vol Risk Parity",
        "p_weights_cap": "Güncel Risk-Parity ağırlıkları",
        "full_table_sub": "Tüm Taranan Çiftler",
        "dl_csv": "CSV İndir",
        "markets": {
            "BIST": "BIST (Borsa İstanbul)",
            "SP500": "SP500 (ABD)",
            "EUROPE": "EUROPE (Avrupa)",
            "FOREX": "FOREX (Döviz)",
            "COMMODITIES": "COMMODITIES (Emtialar)",
            "CROSS_MARKET": "CROSS_MARKET (Çapraz Piyasa)",
            "CROSS_ASSET": "CROSS_ASSET (Çapraz Varlık)",
        },
        "profiles": {
            "Strict": "Katı (Strict)",
            "Relaxed": "Esnek (Relaxed)",
            "Exploratory": "Geniş (Exploratory)",
        },
        "cols": {
            "Pair": "Çift",
            "Type": "Tür",
            "Signal": "Sinyal",
            "Reason": "Gerekçe",
            "Trades": "İşlem",
            "ML_Shock%": "ML Şok %",
            "ML_Qual%": "ML Kalite %",
            "BaseRet_%": "Baz Getiri %",
            "FiltRet_%": "Filtreli Getiri %",
            "FiltSharpe": "Sharpe",
            "FiltMaxDD_%": "Maks. Düşüş %",
            "Stage": "Aşama",
            "OOS_Ret_%": "OOS Getiri %",
            "Feature": "Özellik",
            "Shock_Imp_%": "Şok Önemi %",
            "Quality_Imp_%": "Kalite Önemi %",
            "Latest_Value": "Güncel Değer",
            "Latest_ZScore": "Z-Skoru",
            "Active_Driver_Score": "Aktif Etki",
            "Allocation": "Dağılım",
            "Latest_RP_Weight_%": "Güncel RP Ağırlığı %",
            "Scenario": "Senaryo",
            "Window": "Dönem",
            "Period": "Bölüm",
            "Days": "Gün",
            "Base_MaxDD_%": "Baz MaxDD %",
            "Filt_MaxDD_%": "Filtreli MaxDD %",
            "DD_Saved_%": "DD Koruma %",
            "Shock_Days": "Şok Günü",
            "Blocked_Days": "Engellenen",
            "Mode": "Yürütme Modu",
        },
    },
    "EN": {
        "watchlist": "Watchlist",
        "sidebar_params": "Parameters",
        "market_universe": "Market Universe",
        "filter_profile": "Filter Profile",
        "date_range": "Date Range",
        "range_custom": "Custom",
        "start_date": "Start Date",
        "end_date": "End Date",
        "err_short_window": "Select at least a 6-month (180-day) date range for cointegration and OOS evaluation.",
        "formation_ratio": "Formation Split Ratio",
        "max_pairs": "Max Pairs to Model",
        "sidebar_signal": "Signal & Risk",
        "fee_bps": "Fee (bps / leg)",
        "z_entry": "Z-Score Entry",
        "z_exit": "Z-Score Exit",
        "z_stop": "Z-Score Stop-Loss",
        "max_hv": "Max High-Vol Regime Prob",
        "cvar_limit": "Daily 95% CVaR Limit",
        "sidebar_ml": "ML Layer",
        "use_ml": "Walk-Forward ML Gate",
        "max_ml_shock": "Max ML Shock Prob",
        "min_ml_qual": "Min ML Quality (Meta-Label)",
        "err_dates": "Start Date must be earlier than End Date.",
        "spin_scan": "Scanning cointegrated pairs in formation window...",
        "no_pairs": "No pairs passed the formation-window filter profile. Try 'Relaxed' or 'Exploratory'.",
        "progress_init": "Preparing models",
        "progress_item": "Fitting",
        "fx_on": "USD-Normalized",
        "fx_off": "Native Currency",
        "shock_ohlc": "OHLC Parkinson",
        "shock_vol": "Volume Ratio",
        "tabs": ["Overview", "Ablation & Stress", "XAI", "Portfolio & Table"],
        "custom_toggle": "Custom Pair Analyzer",
        "custom_y": "Asset 1 (Y)",
        "custom_x": "Asset 2 (X)",
        "custom_macro": "Macro Factor",
        "custom_fx": "Normalize prices to USD",
        "custom_hint": "Ex: GC=F / SI=F, THYAO.IS / PGSUS.IS, EURUSD=X / GBPUSD=X, BTC-USD / ETH-USD",
        "custom_err_same": "Please enter two distinct ticker symbols.",
        "custom_err_data": "Insufficient overlapping data for these symbols. Check Yahoo Finance ticker codes.",
        "custom_swapped_note": "Leg order was automatically optimized for stronger Engle-Granger cointegration p-value.",
        "custom_coint_pass": "Passed cointegration criteria for the selected filter profile.",
        "custom_coint_warn": "Note: This pair did not pass the selected cointegration/stationarity profile thresholds; results are exploratory.",
        "missing_fx_warn": "Some FX rates could not be fetched; non-convertible symbols were excluded:",
        "failed_events_warn": "Earnings calendar unavailable for symbols (earnings micro-shock window inactive for these):",
        "wl_rank_note": "Ranked by Formation (Hurst & FDR q)",
        "use_fdr_gate": "Enforce BH-FDR q Cutoff",
        "max_fdr_q": "Max BH-FDR q Threshold",
        "exec_lag": "Extra Execution Lag (Days)",
        "async_sub": "Asynchronous Market Close Robustness Check",
        "async_cap": "Standard Daily (T+1), +1-Day Lagged (T+2), and Weekly (W-FRI) execution comparison across different market closing hours.",
        "cost_note": "Cost note: Includes two-leg execution/spread and daily beta rebalancing; excludes short-borrow, margin funding, and futures roll costs.",
        "stress_sub": "Crisis Stress Test",
        "stress_cap": "Base vs Full Filtered protection during historical shocks and peak 30-day OOS volatility (DD Saved % > 0 = smaller drawdown).",
        "stress_empty": "No stress windows overlap with the selected date range.",
        "stress_dl": "Download Stress Test CSV",
        "base_lbl": "Base",
        "diag_sub": "Technical Diagnostic Chart",
        "stat_z": "Kalman Z",
        "stat_beta": "Kalman Beta",
        "stat_cp": "Coint p (Šidák)",
        "stat_cq": "FDR q (Info)",
        "stat_hl": "Half-Life (Days)",
        "stat_hurst": "Hurst Exp.",
        "stat_trades": "OOS Trades",
        "stat_hv": "Markov High-Vol",
        "stat_sharpe": "OOS Sharpe",
        "stat_calmar": "Calmar",
        "stat_dd": "Max Drawdown",
        "stat_cvar": "CVaR 95%",
        "stat_ml_shk": "ML Shock",
        "stat_ml_q": "ML Quality",
        "stat_reason": "Status",
        "ab_sub": "Ablation Study",
        "ab_cap": "Static OLS → Kalman → Walk-Forward Markov → Macro/Micro Shock → Meta-Label ML + CVaR.",
        "ab_dl": "Download Ablation CSV",
        "xai_sub": "Feature Importance & Active Drivers",
        "xai_empty": "ML feature importance data is not available for this pair yet.",
        "xai_cap": "Top 3 active factors driving the latest decision",
        "port_sub": "Multi-Pair OOS Portfolio",
        "port_empty": "Insufficient pair data to construct a portfolio.",
        "p_pairs": "Pairs",
        "p_corr": "Avg Corr",
        "p_sharpe": "RP Sharpe",
        "p_alloc_ew": "Equal-Weight (1/N)",
        "p_alloc_rp": "Causal Inverse-Vol Risk Parity",
        "p_weights_cap": "Latest Risk-Parity weights",
        "full_table_sub": "All Screened Pairs",
        "dl_csv": "Download CSV",
        "markets": {
            "BIST": "BIST (Borsa Istanbul)",
            "SP500": "SP500 (US)",
            "EUROPE": "EUROPE (EU)",
            "FOREX": "FOREX (FX)",
            "COMMODITIES": "COMMODITIES",
            "CROSS_MARKET": "CROSS_MARKET (FX-Adjusted)",
            "CROSS_ASSET": "CROSS_ASSET (Multi-Asset)",
        },
        "profiles": {
            "Strict": "Strict",
            "Relaxed": "Relaxed",
            "Exploratory": "Exploratory",
        },
        "cols": {
            "Pair": "Pair",
            "Type": "Type",
            "Signal": "Signal",
            "Reason": "Reason",
            "Trades": "Trades",
            "ML_Shock%": "ML Shock %",
            "ML_Qual%": "ML Quality %",
            "BaseRet_%": "Base Ret %",
            "FiltRet_%": "Filtered Ret %",
            "FiltSharpe": "Sharpe",
            "FiltMaxDD_%": "Max DD %",
            "Stage": "Stage",
            "OOS_Ret_%": "OOS Ret %",
            "Feature": "Feature",
            "Shock_Imp_%": "Shock Imp %",
            "Quality_Imp_%": "Quality Imp %",
            "Latest_Value": "Latest Value",
            "Latest_ZScore": "Z-Score",
            "Active_Driver_Score": "Driver Score",
            "Allocation": "Allocation",
            "Latest_RP_Weight_%": "Latest RP Weight %",
            "Scenario": "Scenario",
            "Window": "Window",
            "Period": "Period",
            "Days": "Days",
            "Base_MaxDD_%": "Base MaxDD %",
            "Filt_MaxDD_%": "Filtered MaxDD %",
            "DD_Saved_%": "DD Saved %",
            "Shock_Days": "Shock Days",
            "Blocked_Days": "Blocked",
            "Mode": "Execution Mode",
        },
    },
}


def _infer_custom_fee_bps(y_sym: str, x_sym: str) -> float:
    yu, xu = y_sym.strip().upper(), x_sym.strip().upper()
    if yu.endswith("=X") and xu.endswith("=X"):
        return 2.0
    if yu.endswith("=F") or xu.endswith("=F"):
        return 6.0
    if yu.endswith(".IS") or xu.endswith(".IS"):
        return 15.0
    return 10.0


def _canonicalize_choice(val: str | None, valid_keys: list[str], dict_field: str, fallback: str) -> str:
    if val in valid_keys:
        return str(val)
    for lg_dict in TEXTS.values():
        mapping = lg_dict.get(dict_field, {})
        for k, label in mapping.items():
            if val == label and k in valid_keys:
                return k
    return fallback


def inject_apple_css(theme: str = "dark") -> None:
    c = APPLE_CSS_TOKENS.get(theme, APPLE_CSS_TOKENS["dark"])

    st.markdown(
        f"""
        <style>
        html, body, .stApp {{
            background-color: {c['bg']} !important;
            color: {c['text']} !important;
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", sans-serif !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: {c['bg']} !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #141416 !important;
            border-right: 1px solid #262629 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding-top: 1.2rem !important;
        }}
        .apple-sb-brand {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid #262629;
        }}
        .apple-sb-brand-title {{
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #FFFFFF;
        }}
        .apple-sb-brand-tag {{
            font-size: 0.70rem;
            font-weight: 600;
            color: #8E8E93;
            letter-spacing: 0.02em;
        }}
        .apple-sb-section {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            color: #8E8E93;
            text-transform: uppercase;
            margin: 14px 0 6px 2px;
        }}
        /* macOS Segmented Control (Language & Date Range) */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            background-color: #242426 !important;
            border: 1px solid #2C2C2E !important;
            border-radius: 9px !important;
            padding: 3px 8px !important;
            gap: 10px !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] {{
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 3px !important;
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSegmentedControl"] button,
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button,
        section[data-testid="stSidebar"] button[kind*="segmented_control"] {{
            background-color: #1C1C1E !important;
            border: 1px solid #2C2C2E !important;
            color: #AEAEB2 !important;
            border-radius: 7px !important;
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            padding: 4px 7px !important;
            min-width: 0 !important;
            flex: 1 1 auto !important;
            white-space: nowrap !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSegmentedControl"] button[aria-checked="true"],
        section[data-testid="stSidebar"] [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"],
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
        section[data-testid="stSidebar"] button[kind="segmented_controlActive"] {{
            background-color: #0A84FF !important;
            border-color: #0A84FF !important;
            color: #FFFFFF !important;
        }}
        .apple-driver-card {{
            background-color: #141416;
            border: 1px solid #262629;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
            font-variant-numeric: tabular-nums;
        }}
        .apple-driver-label {{
            font-size: 0.74rem;
            color: #8E8E93;
            margin-bottom: 4px;
        }}
        .apple-driver-val {{
            font-size: 1.35rem;
            font-weight: 600;
            color: #FFFFFF;
            line-height: 1.15;
            margin-bottom: 4px;
        }}
        .apple-driver-sub {{
            font-size: 0.73rem;
            color: #AEAEB2;
            white-space: normal;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }}
        .apple-date-pill {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background-color: #1C1C1E;
            border: 1px solid #2C2C2E;
            border-radius: 8px;
            padding: 7px 10px;
            margin: 6px 0 10px 0;
            font-size: 0.75rem;
            color: #FFFFFF;
            font-variant-numeric: tabular-nums;
        }}
        .apple-date-pill span.muted {{
            color: #8E8E93;
        }}
        /* macOS Dark Form Controls */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
        section[data-testid="stSidebar"] input {{
            background-color: #1C1C1E !important;
            border-color: #2C2C2E !important;
            border-radius: 8px !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within {{
            border-color: #0A84FF !important;
            box-shadow: 0 0 0 1px rgba(10, 132, 255, 0.35) !important;
        }}
        /* macOS Slider */
        [data-testid="stSlider"] [role="slider"] {{
            background-color: #FFFFFF !important;
            border: 2px solid #0A84FF !important;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.45) !important;
        }}
        [data-testid="stSlider"] [data-testid="stThumbValue"] {{
            color: #E5E5EA !important;
            font-variant-numeric: tabular-nums;
            font-size: 0.72rem !important;
        }}
        /* macOS Disclosure Groups (Expander) */
        section[data-testid="stSidebar"] [data-testid="stExpander"] {{
            background-color: #1C1C1E !important;
            border: 1px solid #2C2C2E !important;
            border-radius: 10px !important;
            margin-top: 8px !important;
            overflow: hidden;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{
            color: #E5E5EA !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            padding: 8px 12px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{
            background-color: #242426 !important;
        }}
        .block-container {{
            padding-top: 4.2rem !important;
            padding-bottom: 2rem !important;
            max-width: 1480px;
        }}
        .apple-wl-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 10px;
            margin-bottom: 10px;
            border-bottom: 1px solid #2C2C2E;
        }}
        .apple-wl-title {{
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {c['text']};
            margin: 0;
        }}
        .apple-wl-count {{
            font-size: 0.72rem;
            font-weight: 600;
            color: #8E8E93;
            background-color: #1C1C1E;
            border: 1px solid #2C2C2E;
            border-radius: 999px;
            padding: 2px 8px;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        .apple-wl-sub {{
            font-size: 0.76rem;
            color: {c['muted']};
            margin-bottom: 10px;
        }}
        .apple-pair-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            border-bottom: 1px solid {c['border']};
            padding-bottom: 12px;
            margin-bottom: 12px;
            gap: 16px;
        }}
        .apple-pair-name {{
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: {c['text']};
            line-height: 1.15;
        }}
        .apple-pair-meta {{
            font-size: 0.80rem;
            color: {c['muted']};
            margin-top: 4px;
        }}
        .apple-price-block {{
            text-align: right;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .apple-return-big {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}
        .apple-signal-pill {{
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            margin-top: 4px;
            letter-spacing: 0.02em;
        }}
        .apple-stat-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0 28px;
            margin-top: 8px;
            margin-bottom: 12px;
        }}
        .apple-stat-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            padding: 7px 0;
            border-bottom: 1px solid {c['border']};
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
        }}
        .apple-stat-k {{
            color: {c['muted']};
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            min-width: 0;
        }}
        .apple-stat-v {{
            color: {c['text']};
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        @media (max-width: 1050px) {{
            .apple-stat-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0 18px;
            }}
        }}
        .apple-mini-box {{
            background-color: #141416;
            border: 1px solid #262629;
            border-radius: 12px;
            padding: 10px 14px;
            margin-top: 14px;
        }}
        [data-testid="stMetric"] {{
            background-color: {c['surface']} !important;
            border: 1px solid {c['border']} !important;
            border-radius: 10px !important;
            padding: 12px 14px !important;
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stMetricLabel"] {{
            color: {c['muted']} !important;
            font-size: 0.74rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {c['text']} !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums;
        }}
        /* Watchlist row buttons */
        div[data-testid="stButton"] > button {{
            text-align: left !important;
            justify-content: flex-start !important;
            border-radius: 10px !important;
            padding: 9px 12px !important;
            line-height: 1.35 !important;
            font-variant-numeric: tabular-nums;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        div[data-testid="stButton"] > button[kind="secondary"] {{
            background-color: #0F0F11 !important;
            border: 1px solid #222225 !important;
            color: {c['text']} !important;
        }}
        div[data-testid="stButton"] > button[kind="secondary"]:hover {{
            background-color: #1C1C1E !important;
            border-color: #3A3A3C !important;
        }}
        div[data-testid="stButton"] > button[kind="primary"] {{
            background-color: #1C1C1E !important;
            border: 1px solid rgba(10, 132, 255, 0.45) !important;
            border-left: 3px solid #0A84FF !important;
            color: {c['text']} !important;
        }}
        div[data-testid="stButton"] > button p {{
            text-align: left !important;
            margin: 0 !important;
            color: {c['text']} !important;
            font-size: 0.84rem !important;
        }}
        button[data-baseweb="tab"] {{
            background-color: transparent !important;
            color: {c['muted']} !important;
            font-weight: 500 !important;
            padding: 8px 14px !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {c['text']} !important;
            border-bottom: 2px solid {c['blue']} !important;
        }}
        hr {{
            border-color: {c['border']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _nz(val: float, tol: float = 5e-5) -> float:
    return 0.0 if (not np.isnan(val) and abs(val) < tol) else float(val)


def _signal_color(sig: str, theme: str = "dark") -> tuple[str, str]:
    c = APPLE_CSS_TOKENS.get(theme, APPLE_CSS_TOKENS["dark"])
    s = str(sig)
    if "LONG" in s:
        return c["green"], ("rgba(48,209,88,0.16)" if theme == "dark" else "rgba(52,199,89,0.15)")
    if "SHORT" in s:
        return c["red"], ("rgba(255,69,58,0.16)" if theme == "dark" else "rgba(255,59,48,0.14)")
    if "BLOCKED" in s or "STOP" in s or "LOCKED" in s or "REJECTED" in s:
        return c["orange"], ("rgba(255,159,10,0.16)" if theme == "dark" else "rgba(255,149,0,0.15)")
    if "EXIT" in s:
        return c["blue"], ("rgba(10,132,255,0.16)" if theme == "dark" else "rgba(0,122,255,0.12)")
    return c["muted"], ("rgba(142,142,147,0.16)" if theme == "dark" else "rgba(108,108,112,0.12)")


def _signed_style(val: object, green: str, red: str, muted: str = "", bold: bool = False) -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return ""
    num = float(val)
    if np.isnan(num):
        return ""
    weight = " font-weight: 600;" if bold else ""
    if num > 0:
        return f"color: {green};{weight}"
    if num < 0:
        return f"color: {red};{weight}"
    return f"color: {muted};{weight}" if muted else ""


def _style_results_table(df: pd.DataFrame, theme: str = "dark"):
    c = APPLE_CSS_TOKENS.get(theme, APPLE_CSS_TOKENS["dark"])

    def _color_signal(val):
        fg, _ = _signal_color(val, theme=theme)
        return f"color: {fg}; font-weight: 600;"

    def _color_signed(val):
        return _signed_style(val, c["green"], c["red"], muted=c["muted"])

    return (
        df.style
        .map(_color_signal, subset=["Signal"])
        .map(_color_signed, subset=["FiltRet_%", "BaseRet_%", "FiltSharpe", "Calmar"])
    )


def build_latest_signal_label(
    z_val: float,
    hv_prob: float,
    is_shock: bool,
    ml_shock_prob: float,
    ml_qual_prob: float,
    curr_pos: float,
    prev_pos: float,
    stopped_out: bool,
    z_entry: float,
    z_exit: float,
    z_stop: float,
    max_hv_prob: float,
    max_ml_shock: float,
    min_ml_qual: float,
    use_ml_gate: bool,
    lang: str = "EN",
) -> tuple[str, str]:
    tr = lang == "TR"
    shock_txt = "N/A" if np.isnan(ml_shock_prob) else f"{ml_shock_prob:.2f}"
    qual_txt = "N/A" if np.isnan(ml_qual_prob) else f"{ml_qual_prob:.2f}"

    if np.isnan(z_val):
        return "FLAT", ("Yetersiz Kalman Z-skoru penceresi" if tr else "Insufficient Kalman Z-score window")
    if abs(z_val) > z_stop:
        msg = f"|Z|={abs(z_val):.2f} > {z_stop:.1f} (|Z|<={z_exit:.2f} olana dek kilitli)" if tr else f"|Z|={abs(z_val):.2f} > {z_stop:.1f} (Locked until |Z|<={z_exit:.2f})"
        return "STOP_LOSS", msg
    if stopped_out:
        msg = f"Stop sonrası bekleme aktif (|Z|={abs(z_val):.2f} > {z_exit:.2f})" if tr else f"Post-stop cooldown active (|Z|={abs(z_val):.2f} > {z_exit:.2f})"
        return "LOCKED_POST_STOP", msg
    if hv_prob > max_hv_prob:
        msg = f"Yüksek-Vol Olasılığı={hv_prob:.2f} > {max_hv_prob:.2f}" if tr else f"High-Vol Prob={hv_prob:.2f} > {max_hv_prob:.2f}"
        return "BLOCKED_HIGH_VOL", msg
    if is_shock:
        return "BLOCKED_SHOCK", ("Kural bazlı makro/mikro şok aktif" if tr else "Rule-based macro/micro shock active")
    if use_ml_gate and (not np.isnan(ml_shock_prob)) and ml_shock_prob > max_ml_shock:
        msg = f"ML Şok Olasılığı={shock_txt} > {max_ml_shock:.2f}" if tr else f"ML Shock Prob={shock_txt} > {max_ml_shock:.2f}"
        return "BLOCKED_ML_SHOCK", msg
    if curr_pos == 1:
        label = "ENTER_LONG" if prev_pos == 0 else "HOLD_LONG"
        return label, f"Z={z_val:.2f} | ML {'Kalite' if tr else 'Qual'}={qual_txt}"
    if curr_pos == -1:
        label = "ENTER_SHORT" if prev_pos == 0 else "HOLD_SHORT"
        return label, f"Z={z_val:.2f} | ML {'Kalite' if tr else 'Qual'}={qual_txt}"
    if prev_pos != 0 and curr_pos == 0:
        msg = f"Pozisyon kapatıldı (|Z|={abs(z_val):.2f} <= {z_exit:.2f})" if tr else f"Closed position (|Z|={abs(z_val):.2f} <= {z_exit:.2f})"
        return "EXIT_FLAT", msg
    if abs(z_val) > z_entry and use_ml_gate and (not np.isnan(ml_qual_prob)) and ml_qual_prob < min_ml_qual:
        msg = f"Z={z_val:.2f}, ML {'Kalite' if tr else 'Qual'}={qual_txt} < {min_ml_qual:.2f}"
        return "REJECTED_LOW_ML_QUAL", msg
    return "FLAT / WATCH", f"Z={z_val:.2f} | ML {'Kalite' if tr else 'Qual'}={qual_txt}"


@st.cache_data(ttl=3600, show_spinner=False)
def cached_market_data(market_name: str, start_str: str, end_str: str, _rev: int = _ENGINE_REV):
    cfg = MARKET_CONFIGS[market_name]
    return fetch_market_data(
        cfg["tickers"],
        macro_ticker=cfg["macro"],
        start=start_str,
        end=end_str,
        fx_normalize_to_usd=cfg["fx_normalize_to_usd"],
        macro_fallback=cfg["macro_fallback"],
    )


@st.cache_data(ttl=1800, show_spinner=False)
def cached_screened_pairs(
    market_name: str,
    profile_name: str,
    start_str: str,
    end_str: str,
    formation_ratio: float,
    fdr_q_override: float | None = None,
    _rev: int = _ENGINE_REV,
):
    prices_df, volumes_df, highs_df, lows_df, macro_ser, event_map = cached_market_data(
        market_name, start_str, end_str, _rev=_rev
    )
    f_cfg = FILTER_PROFILES[profile_name]

    split_idx = int(len(prices_df) * formation_ratio)
    missing_fx = prices_df.attrs.get("missing_fx_currencies", [])
    failed_events = prices_df.attrs.get("failed_event_symbols", [])
    if split_idx < 40 or (len(prices_df) - split_idx) < 40:
        return [], None, missing_fx, failed_events

    formation_prices = prices_df.iloc[:split_idx]
    oos_start = prices_df.index[split_idx]

    eff_fdr_q = fdr_q_override if fdr_q_override is not None else f_cfg.get("fdr_q_threshold")
    pairs = scan_cointegrated_pairs(
        formation_prices,
        market_label=market_name,
        profile_name=profile_name,
        pvalue_threshold=f_cfg["pvalue_threshold"],
        min_half_life=f_cfg["min_half_life"],
        max_half_life=f_cfg["max_half_life"],
        max_hurst=f_cfg["max_hurst"],
        min_kpss_pvalue=f_cfg["min_kpss_pvalue"],
        fdr_q_threshold=eff_fdr_q,
    )
    return pairs, oos_start, missing_fx, failed_events


@st.cache_data(ttl=1800, show_spinner=False)
def cached_single_pair_model(
    market_name: str,
    profile_name: str,
    start_str: str,
    end_str: str,
    y_sym: str,
    x_sym: str,
    _rev: int = _ENGINE_REV,
):
    prices_df, volumes_df, highs_df, lows_df, macro_ser, event_map = cached_market_data(
        market_name, start_str, end_str, _rev=_rev
    )
    f_cfg = FILTER_PROFILES[profile_name]
    m_cfg = MARKET_CONFIGS[market_name]

    pair_prices = prices_df[[y_sym, x_sym]].where(prices_df[[y_sym, x_sym]] > 0).dropna()
    pair_vols = volumes_df[[y_sym, x_sym]].reindex(pair_prices.index).fillna(0.0)
    pair_highs = highs_df[[y_sym, x_sym]].reindex(pair_prices.index).fillna(pair_prices)
    pair_lows = lows_df[[y_sym, x_sym]].reindex(pair_prices.index).fillna(pair_prices)

    kf_df = fit_kalman_hedge(np.log(pair_prices[y_sym]), np.log(pair_prices[x_sym]))
    regime_df = fit_markov_regime(kf_df["kalman_spread"])
    shock_df = compute_macro_and_micro_shocks(
        pair_prices,
        pair_vols,
        macro_ser,
        event_map,
        y_sym,
        x_sym,
        highs=pair_highs,
        lows=pair_lows,
        macro_shock_mode=m_cfg["macro_shock_mode"],
        ret_z_thresh=f_cfg["ret_z_thresh"],
        low_liq_ratio_thresh=f_cfg["low_liq_ratio_thresh"],
    )
    ml_df = fit_ml_shock_and_signal_quality(
        pair_prices, y_sym, x_sym, kf_df, regime_df, shock_df
    )

    return {
        "pair_prices": pair_prices,
        "kf_df": kf_df,
        "regime_df": regime_df,
        "shock_df": shock_df,
        "ml_df": ml_df,
        "uses_ohlc_proxy": bool(shock_df["uses_ohlc_proxy"].iloc[-1]),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def cached_custom_pair_bundle(
    y_sym: str,
    x_sym: str,
    macro_ticker: str,
    fx_norm: bool,
    profile_name: str,
    start_str: str,
    end_str: str,
    formation_ratio: float,
    _rev: int = _ENGINE_REV,
):
    macro_modes = {
        "^VIX": ("positive", "SPY"),
        "USDTRY=X": ("abs", "^VIX"),
        "DX-Y.NYB": ("abs", "UUP"),
        "^STOXX50E": ("negative", "^VIX"),
    }
    macro_mode, macro_fb = macro_modes.get(macro_ticker, ("abs", "^VIX"))

    prices_df, volumes_df, highs_df, lows_df, macro_ser, event_map = fetch_market_data(
        [y_sym, x_sym],
        macro_ticker=macro_ticker,
        start=start_str,
        end=end_str,
        fx_normalize_to_usd=fx_norm,
        macro_fallback=macro_fb,
    )
    missing_fx_currs = prices_df.attrs.get("missing_fx_currencies", [])
    failed_event_syms = prices_df.attrs.get("failed_event_symbols", [])
    if prices_df.empty or y_sym not in prices_df.columns or x_sym not in prices_df.columns:
        return [], None, False, 10.0, missing_fx_currs, failed_event_syms

    pair_prices = prices_df[[y_sym, x_sym]].where(prices_df[[y_sym, x_sym]] > 0).dropna()
    split_idx = int(len(pair_prices) * formation_ratio)
    if split_idx < 40 or (len(pair_prices) - split_idx) < 40:
        return [], None, False, 10.0, missing_fx_currs, failed_event_syms

    formation_prices = pair_prices.iloc[:split_idx]
    oos_start = pair_prices.index[split_idx]

    pair_meta = evaluate_single_pair_stats(
        formation_prices, y_sym, x_sym, market_label="CUSTOM", profile_name=profile_name
    )
    py, px = pair_meta["leg_y"], pair_meta["leg_x"]
    pair_prices = pair_prices[[py, px]]
    pair_vols = volumes_df[[py, px]].reindex(pair_prices.index).fillna(0.0)
    pair_highs = highs_df[[py, px]].reindex(pair_prices.index).fillna(pair_prices)
    pair_lows = lows_df[[py, px]].reindex(pair_prices.index).fillna(pair_prices)

    f_cfg = FILTER_PROFILES[profile_name]
    kf_df = fit_kalman_hedge(np.log(pair_prices[py]), np.log(pair_prices[px]))
    regime_df = fit_markov_regime(kf_df["kalman_spread"])
    shock_df = compute_macro_and_micro_shocks(
        pair_prices,
        pair_vols,
        macro_ser,
        event_map,
        py,
        px,
        highs=pair_highs,
        lows=pair_lows,
        macro_shock_mode=macro_mode,
        ret_z_thresh=f_cfg["ret_z_thresh"],
        low_liq_ratio_thresh=f_cfg["low_liq_ratio_thresh"],
    )
    ml_df = fit_ml_shock_and_signal_quality(
        pair_prices, py, px, kf_df, regime_df, shock_df
    )

    fee_default = _infer_custom_fee_bps(py, px)

    bundle = [{
        "pair": pair_meta,
        "pair_prices": pair_prices,
        "kf_df": kf_df,
        "regime_df": regime_df,
        "shock_df": shock_df,
        "ml_df": ml_df,
    }]
    return (
        bundle,
        oos_start,
        bool(shock_df["uses_ohlc_proxy"].iloc[-1]),
        fee_default,
        missing_fx_currs,
        failed_event_syms,
    )


def evaluate_market_backtests(
    model_bundles: list[dict],
    oos_start: pd.Timestamp | None,
    z_entry: float,
    z_exit: float,
    z_stop: float,
    max_hv_prob: float,
    max_ml_shock: float,
    min_ml_qual: float,
    use_ml_gate: bool,
    cvar_limit: float,
    fee_bps: float,
    lang: str = "TR",
    execution_lag: int = 0,
):
    rows = []
    details_map = {}
    pair_returns_map = {}

    for bundle in model_bundles:
        pair = bundle["pair"]
        y_sym, x_sym = pair["leg_y"], pair["leg_x"]
        pair_key = format_pair_label(y_sym, x_sym, lang=lang, include_code=True)
        pair_short = format_pair_label(y_sym, x_sym, lang=lang, include_code=False)
        pair_prices = bundle["pair_prices"]
        kf_df = bundle["kf_df"]
        regime_df = bundle["regime_df"]
        shock_df = bundle["shock_df"]
        ml_df = bundle["ml_df"]

        bt = run_full_backtest(
            pair_prices,
            y_sym,
            x_sym,
            kf_df,
            regime_df,
            shock_df,
            ml_df=ml_df,
            eval_start=oos_start,
            z_entry=z_entry,
            z_exit=z_exit,
            z_stop=z_stop,
            max_high_vol_prob=max_hv_prob,
            max_ml_shock_prob=max_ml_shock,
            min_ml_quality_prob=min_ml_qual,
            use_ml_gate=use_ml_gate,
            cvar_limit=cvar_limit,
            fee_bps=fee_bps,
            execution_lag=execution_lag,
        )

        bt_df = bt["backtest_df"]
        latest_z = float(bt_df["z"].iloc[-1])
        latest_beta = float(bt_df["beta"].iloc[-1])
        latest_hv = float(bt_df["high_vol_prob"].iloc[-1])
        latest_shock = bool(bt_df["any_shock"].iloc[-1])
        latest_ml_shock = float(bt_df["ml_shock_prob"].iloc[-1])
        latest_ml_qual = float(bt_df["ml_quality_prob"].iloc[-1])
        latest_pos = float(bt_df["raw_pos_filtered"].iloc[-1])
        prev_pos = float(bt_df["raw_pos_filtered"].iloc[-2]) if len(bt_df) >= 2 else 0.0
        latest_stopped = bool(bt_df["stopped_out_filtered"].iloc[-1])

        sig_status, sig_reason = build_latest_signal_label(
            latest_z,
            latest_hv,
            latest_shock,
            latest_ml_shock,
            latest_ml_qual,
            latest_pos,
            prev_pos,
            latest_stopped,
            z_entry,
            z_exit,
            z_stop,
            max_hv_prob,
            max_ml_shock,
            min_ml_qual,
            use_ml_gate,
            lang=lang,
        )

        p_type = describe_pair_type(y_sym, x_sym, lang=lang)
        coint_q_raw = float(pair["coint_qvalue"])
        rows.append({
            "Pair": pair_key,
            "ShortName": pair_short,
            "Type": p_type,
            "Signal": sig_status,
            "Reason": sig_reason,
            "Coint_p": round(pair["coint_pvalue"], 4),
            "Coint_q(FDR)": np.nan if np.isnan(coint_q_raw) else round(coint_q_raw, 4),
            "HalfLife": round(pair["half_life"], 1),
            "Hurst": round(pair["hurst"], 3),
            "Trades": bt["filtered"]["n_trades"],
            "ML_Shock%": np.nan if np.isnan(latest_ml_shock) else round(latest_ml_shock * 100, 1),
            "ML_Qual%": np.nan if np.isnan(latest_ml_qual) else round(latest_ml_qual * 100, 1),
            "BaseRet_%": round(bt["base"]["total_return"] * 100, 2),
            "FiltRet_%": round(bt["filtered"]["total_return"] * 100, 2),
            "FiltSharpe": round(bt["filtered"]["sharpe"], 2),
            "Calmar": round(bt["filtered"]["calmar"], 2),
            "FiltMaxDD_%": round(bt["filtered"]["max_dd"] * 100, 2),
            "CVaR95_%": round(bt["filtered"]["cvar_95"] * 100, 3),
        })

        details_map[pair_key] = {
            "leg_y": y_sym,
            "leg_x": x_sym,
            "short_name": pair_short,
            "pair_type": p_type,
            "signal": sig_status,
            "reason": sig_reason,
            "pair_prices": pair_prices,
            "kf_df": kf_df,
            "regime_df": regime_df,
            "shock_df": shock_df,
            "ml_df": ml_df,
            "bt_df": bt_df,
            "latest_z": latest_z,
            "latest_beta": latest_beta,
            "latest_hv": latest_hv,
            "latest_shock": latest_shock,
            "latest_ml_shock": latest_ml_shock,
            "latest_ml_qual": latest_ml_qual,
            "coint_p": pair["coint_pvalue"],
            "coint_q": pair["coint_qvalue"],
            "half_life": pair["half_life"],
            "hurst": pair["hurst"],
            "trades": bt["filtered"]["n_trades"],
            "base_ret": bt["base"]["total_return"] * 100.0,
            "filt_ret": bt["filtered"]["total_return"] * 100.0,
            "sharpe": bt["filtered"]["sharpe"],
            "calmar": bt["filtered"]["calmar"],
            "max_dd": bt["filtered"]["max_dd"] * 100.0,
            "cvar_95": bt["filtered"]["cvar_95"] * 100.0,
        }
        ret_key = pair_short if pair_short not in pair_returns_map else pair_key
        pair_returns_map[ret_key] = bt_df["ret_filtered"]

    table_df = sort_backtest_table_by_formation(pd.DataFrame(rows))
    return table_df, details_map, pair_returns_map


with st.sidebar:
    lang = st.segmented_control(
        "Dil / Language",
        options=["TR", "EN"],
        default="TR",
        selection_mode="single",
        key="lang_ctrl",
    ) or "TR"
    if lang not in TEXTS:
        lang = "TR"
    theme_choice = "dark"
    t = TEXTS[lang]
    cols_t = t["cols"]

    market_keys = list(MARKET_CONFIGS.keys())
    profile_keys = list(FILTER_PROFILES.keys())
    range_keys = ["1Y", "2Y", "3Y", "5Y", "CUSTOM"]

    st.session_state.setdefault("canon_market", "SP500")
    st.session_state.setdefault("canon_profile", "Relaxed")
    st.session_state.setdefault("canon_range", "3Y")
    st.session_state.setdefault("active_tab_idx", 0)

    prev_lang = st.session_state.get("_prev_lang", lang)
    if prev_lang != lang:
        st.session_state[f"sb_market_{lang}"] = st.session_state["canon_market"]
        st.session_state[f"sb_profile_{lang}"] = st.session_state["canon_profile"]
        st.session_state[f"sb_range_{lang}"] = st.session_state["canon_range"]
        idx_clamped = max(0, min(int(st.session_state["active_tab_idx"]), len(t["tabs"]) - 1))
        st.session_state[f"detail_tabs_{lang}"] = t["tabs"][idx_clamped]
        st.session_state["_prev_lang"] = lang
    st.session_state.setdefault(f"sb_market_{lang}", st.session_state["canon_market"])
    st.session_state.setdefault(f"sb_profile_{lang}", st.session_state["canon_profile"])
    st.session_state.setdefault(f"sb_range_{lang}", st.session_state["canon_range"])

    brand_name = "Borsa" if lang == "TR" else "Stocks"
    market_sec_lbl = "Piyasa ve Dönem" if lang == "TR" else "Market & Window"
    st.markdown(
        f"""
        <div class="apple-sb-brand">
            <span class="apple-sb-brand-title">{brand_name}</span>
            <span class="apple-sb-brand-tag">Pairs Trading</span>
        </div>
        <div class="apple-sb-section">{market_sec_lbl}</div>
        """,
        unsafe_allow_html=True,
    )

    custom_mode = st.toggle(t["custom_toggle"], value=False, key="sb_custom_mode")
    if custom_mode:
        selected_market = "CUSTOM"
        custom_y = st.text_input(t["custom_y"], value="GC=F", key="sb_custom_y").strip().upper()
        custom_x = st.text_input(t["custom_x"], value="SI=F", key="sb_custom_x").strip().upper()
        custom_macro = st.selectbox(
            t["custom_macro"], ["^VIX", "USDTRY=X", "DX-Y.NYB", "^STOXX50E"], index=2, key="sb_custom_macro"
        )
        custom_fx = st.checkbox(t["custom_fx"], value=False, key="sb_custom_fx")
        st.caption(t["custom_hint"])
        auto_custom_fee = _infer_custom_fee_bps(custom_y, custom_x)
        m_cfg = {
            "asset_class": "custom",
            "macro": custom_macro,
            "fee_bps": auto_custom_fee,
            "fx_normalize_to_usd": custom_fx,
        }
        fee_widget_key = f"fee_bps_CUSTOM_{custom_y}_{custom_x}"
    else:
        custom_y, custom_x, custom_macro, custom_fx = "", "", "", False
        raw_market = st.selectbox(
            t["market_universe"],
            market_keys,
            index=1,
            format_func=lambda k: t["markets"].get(k, k),
            key=f"sb_market_{lang}",
        )
        selected_market = _canonicalize_choice(raw_market, market_keys, "markets", "SP500")
        st.session_state["canon_market"] = selected_market
        m_cfg = MARKET_CONFIGS[selected_market]
        macro_readable = format_ticker_label(m_cfg["macro"], lang=lang, include_code=False)
        fx_tag = t["fx_on"] if m_cfg["fx_normalize_to_usd"] else t["fx_off"]
        st.caption(f"{m_cfg['asset_class'].upper()} · {'Makro' if lang == 'TR' else 'Macro'}: {macro_readable} · {fx_tag}")
        fee_widget_key = f"fee_bps_{selected_market}"

    raw_profile = st.selectbox(
        t["filter_profile"],
        profile_keys,
        index=1,
        format_func=lambda k: t["profiles"].get(k, k),
        key=f"sb_profile_{lang}",
    )
    selected_profile = _canonicalize_choice(raw_profile, profile_keys, "profiles", "Relaxed")
    st.session_state["canon_profile"] = selected_profile

    today = date.today()
    min_allowed = date(2015, 1, 1)
    raw_range = st.segmented_control(
        t["date_range"],
        options=range_keys,
        default="3Y",
        selection_mode="single",
        format_func=lambda v: t["range_custom"] if v == "CUSTOM" else v,
        key=f"sb_range_{lang}",
    ) or st.session_state["canon_range"]
    if raw_range in (TEXTS["TR"]["range_custom"], TEXTS["EN"]["range_custom"]):
        range_preset = "CUSTOM"
    elif raw_range in range_keys:
        range_preset = raw_range
    else:
        range_preset = "3Y"
    st.session_state["canon_range"] = range_preset

    disp_fmt = "DD.MM.YYYY" if lang == "TR" else "YYYY-MM-DD"
    py_fmt = "%d.%m.%Y" if lang == "TR" else "%Y-%m-%d"
    if range_preset == "CUSTOM":
        start_date = st.date_input(
            t["start_date"],
            value=date(2023, 1, 1),
            min_value=min_allowed,
            max_value=today,
            format=disp_fmt,
            key="sb_start_date",
        )
        end_date = st.date_input(
            t["end_date"],
            value=today,
            min_value=min_allowed,
            max_value=today,
            format=disp_fmt,
            key="sb_end_date",
        )
    else:
        years = int(range_preset[0])
        end_date = today
        start_date = max(min_allowed, today - timedelta(days=365 * years))

    span_days = (end_date - start_date).days
    span_yrs = span_days / 365.0
    yr_unit = "yıl" if lang == "TR" else "yr"
    st.markdown(
        f"""
        <div class="apple-date-pill">
            <span>{start_date.strftime(py_fmt)} <span class="muted">&rarr;</span> {end_date.strftime(py_fmt)}</span>
            <span class="muted">{span_yrs:.1f} {yr_unit}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    formation_ratio = st.slider(
        t["formation_ratio"], min_value=0.30, max_value=0.70, value=0.50, step=0.05, key="sb_formation_ratio"
    )
    if custom_mode:
        max_pairs = 1
    else:
        max_pairs = st.slider(
            t["max_pairs"], min_value=2, max_value=15, value=5, step=1, key="sb_max_pairs"
        )

    with st.expander(t["sidebar_signal"], expanded=False):
        fee_bps = st.number_input(
            t["fee_bps"],
            min_value=0.0,
            max_value=50.0,
            value=float(m_cfg["fee_bps"]),
            step=1.0,
            key=fee_widget_key,
        )
        z_entry = st.slider(t["z_entry"], min_value=1.5, max_value=3.0, value=2.2, step=0.1, key="sb_z_entry")
        z_exit = st.slider(t["z_exit"], min_value=0.0, max_value=1.0, value=0.25, step=0.05, key="sb_z_exit")
        z_stop = st.slider(t["z_stop"], min_value=3.0, max_value=5.0, value=3.8, step=0.1, key="sb_z_stop")
        max_hv_prob = st.slider(t["max_hv"], min_value=0.2, max_value=0.8, value=0.45, step=0.05, key="sb_max_hv")
        cvar_limit = st.slider(t["cvar_limit"], min_value=0.01, max_value=0.06, value=0.025, step=0.005, key="sb_cvar")
        execution_lag = st.selectbox(t["exec_lag"], options=[0, 1], index=0, key="sb_exec_lag")
        use_fdr_gate = st.checkbox(t["use_fdr_gate"], value=False, key="sb_use_fdr_gate")
        fdr_q_override = (
            float(st.slider(t["max_fdr_q"], min_value=0.05, max_value=0.50, value=0.25, step=0.05, key="sb_max_fdr_q"))
            if use_fdr_gate
            else None
        )

    with st.expander(t["sidebar_ml"], expanded=False):
        use_ml_gate = st.checkbox(t["use_ml"], value=True, key="sb_use_ml")
        max_ml_shock = st.slider(t["max_ml_shock"], min_value=0.30, max_value=0.90, value=0.60, step=0.05, key="sb_ml_shock")
        min_ml_qual = st.slider(t["min_ml_qual"], min_value=0.30, max_value=0.75, value=0.48, step=0.02, key="sb_ml_qual")

inject_apple_css(theme_choice)
palette = APPLE_CSS_TOKENS[theme_choice]

if start_date >= end_date:
    st.error(t["err_dates"])
    st.stop()
if (end_date - start_date).days < 180:
    st.warning(t["err_short_window"])
    st.stop()

if custom_mode:
    if not custom_y or not custom_x or custom_y == custom_x:
        st.error(t["custom_err_same"])
        st.stop()
    with st.spinner(t["spin_scan"]):
        (
            model_bundles,
            oos_start,
            uses_ohlc_proxy,
            _,
            missing_fx_currs,
            failed_event_syms,
        ) = cached_custom_pair_bundle(
            custom_y,
            custom_x,
            custom_macro,
            bool(custom_fx),
            selected_profile,
            str(start_date),
            str(end_date),
            float(formation_ratio),
            _rev=_ENGINE_REV,
        )
    if missing_fx_currs:
        st.warning(f"{t['missing_fx_warn']} {', '.join(missing_fx_currs)}")
    if failed_event_syms:
        st.warning(f"{t['failed_events_warn']} {', '.join(failed_event_syms)}")
    if not model_bundles:
        st.warning(t["custom_err_data"])
        st.stop()
    pairs = [model_bundles[0]["pair"]]
else:
    with st.spinner(t["spin_scan"]):
        pairs, oos_start, missing_fx_currs, failed_event_syms = cached_screened_pairs(
            selected_market,
            selected_profile,
            str(start_date),
            str(end_date),
            float(formation_ratio),
            fdr_q_override=fdr_q_override,
            _rev=_ENGINE_REV,
        )
    if missing_fx_currs:
        st.warning(f"{t['missing_fx_warn']} {', '.join(missing_fx_currs)}")
    if failed_event_syms:
        st.warning(f"{t['failed_events_warn']} {', '.join(failed_event_syms)}")

    if not pairs:
        st.warning(t["no_pairs"])
        st.stop()

    top_pairs = pairs[: int(max_pairs)]
    model_bundles = []
    uses_ohlc_proxy = False
    progress_bar = st.progress(0.0, text=f"{t['progress_init']} (0/{len(top_pairs)})...")
    for i, pair in enumerate(top_pairs):
        y_sym, x_sym = pair["leg_y"], pair["leg_x"]
        disp_pair = format_pair_label(y_sym, x_sym, lang=lang, include_code=False)
        progress_bar.progress(
            i / len(top_pairs),
            text=f"{t['progress_item']} ({i + 1}/{len(top_pairs)}): {disp_pair}",
        )
        single_model = cached_single_pair_model(
            selected_market,
            selected_profile,
            str(start_date),
            str(end_date),
            y_sym,
            x_sym,
            _rev=_ENGINE_REV,
        )
        if single_model["uses_ohlc_proxy"]:
            uses_ohlc_proxy = True
        model_bundles.append({
            "pair": pair,
            "pair_prices": single_model["pair_prices"],
            "kf_df": single_model["kf_df"],
            "regime_df": single_model["regime_df"],
            "shock_df": single_model["shock_df"],
            "ml_df": single_model["ml_df"],
        })
    progress_bar.empty()

table_df, details_map, pair_returns_map = evaluate_market_backtests(
    model_bundles,
    oos_start,
    float(z_entry),
    float(z_exit),
    float(z_stop),
    float(max_hv_prob),
    float(max_ml_shock),
    float(min_ml_qual),
    bool(use_ml_gate),
    float(cvar_limit),
    float(fee_bps),
    lang=lang,
    execution_lag=int(execution_lag),
)

pair_options = table_df["Pair"].tolist()
legs_to_key = {
    (det["leg_y"], det["leg_x"]): p_k for p_k, det in details_map.items()
}
saved_legs = st.session_state.get("selected_pair_legs")
if saved_legs in legs_to_key:
    active_pair = legs_to_key[saved_legs]
elif st.session_state.get("selected_pair") in pair_options:
    active_pair = st.session_state["selected_pair"]
else:
    active_pair = pair_options[0]

st.session_state["selected_pair"] = active_pair
active_det = details_map[active_pair]
st.session_state["selected_pair_legs"] = (active_det["leg_y"], active_det["leg_x"])

port_res = build_multi_pair_portfolio(pair_returns_map, eval_start=oos_start)
shock_mode_txt = t["shock_ohlc"] if uses_ohlc_proxy else t["shock_vol"]
fx_txt = t["fx_on"] if m_cfg["fx_normalize_to_usd"] else t["fx_off"]

# Apple Stocks 2-Column Layout: Watchlist (Left) + Detail View (Right)
col_watch, col_detail = st.columns([0.27, 0.73], gap="medium")

with col_watch:
    st.markdown(
        f"""
        <div class="apple-wl-header">
            <span class="apple-wl-title">{html.escape(t['watchlist'])}</span>
            <span class="apple-wl-count">{len(table_df)} / {len(pairs)}</span>
        </div>
        <div class="apple-wl-sub">{html.escape(t['markets'].get(selected_market, selected_market))} · {html.escape(t['wl_rank_note'])}</div>
        """,
        unsafe_allow_html=True,
    )

    for idx, r in table_df.iterrows():
        p_key = r["Pair"]
        ret_v = _nz(float(r["FiltRet_%"]))
        ret_str = f"+{ret_v:.2f}%" if ret_v > 0 else f"{ret_v:.2f}%"
        det_r = details_map[p_key]
        is_active = p_key == active_pair
        btn_label = (
            f"**{r['ShortName']}**  \n"
            f"{ret_str} · S {_nz(float(r['FiltSharpe'])):.2f} · Z {_nz(det_r['latest_z']):+.2f}"
        )
        if st.button(
            btn_label,
            key=f"wl_{selected_market}_{idx}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["selected_pair"] = p_key
            st.session_state["selected_pair_legs"] = (det_r["leg_y"], det_r["leg_x"])
            st.rerun()

    if not port_res.get("empty"):
        rp_m = port_res["risk_parity"]
        ew_m = port_res["equal_weight"]
        rp_ret = _nz(rp_m["total_return"] * 100.0)
        avg_corr_disp = _nz(port_res["avg_pairwise_corr"], tol=0.005)
        rp_sh_disp = _nz(rp_m["sharpe"], tol=0.005)
        ew_sh_disp = _nz(ew_m["sharpe"], tol=0.005)
        rp_color = palette["green"] if rp_ret >= 0 else palette["red"]
        port_box_lbl = "Portföy Özeti" if lang == "TR" else "Portfolio Summary"
        st.markdown(
            f"""
            <div class="apple-mini-box">
                <div class="apple-sb-section" style="margin:0 0 6px 0;">{port_box_lbl}</div>
                <div class="apple-stat-row" style="padding-top:2px;">
                    <span class="apple-stat-k">{html.escape(t['p_pairs'])}</span>
                    <span class="apple-stat-v">{port_res['n_pairs']}</span>
                </div>
                <div class="apple-stat-row">
                    <span class="apple-stat-k">{html.escape(t['p_corr'])}</span>
                    <span class="apple-stat-v">{avg_corr_disp:.2f}</span>
                </div>
                <div class="apple-stat-row">
                    <span class="apple-stat-k">{html.escape(t['p_sharpe'])}</span>
                    <span class="apple-stat-v">{rp_sh_disp:.2f} (EW {ew_sh_disp:.2f})</span>
                </div>
                <div class="apple-stat-row" style="border-bottom:none; padding-bottom:2px;">
                    <span class="apple-stat-k">OOS RP</span>
                    <span class="apple-stat-v" style="color:{rp_color};">{rp_ret:+.2f}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_detail:
    ret_val = _nz(active_det["filt_ret"])
    ret_color = palette["green"] if ret_val >= 0 else palette["red"]
    sig_fg, sig_bg = _signal_color(active_det["signal"], theme=theme_choice)
    oos_date_obj = oos_start.date() if oos_start is not None else start_date
    st.markdown(
        f"""
        <div class="apple-pair-header">
            <div>
                <div class="apple-pair-name">{html.escape(active_pair)}</div>
                <div class="apple-pair-meta">
                    {html.escape(active_det['pair_type'])} ·
                    Formation {start_date.strftime(py_fmt)} &rarr; {oos_date_obj.strftime(py_fmt)} ·
                    OOS &rarr; {end_date.strftime(py_fmt)} ·
                    {fee_bps:.1f} bps · {html.escape(fx_txt)} · {html.escape(shock_mode_txt)}
                </div>
            </div>
            <div class="apple-price-block">
                <div class="apple-return-big" style="color:{ret_color};">{ret_val:+.2f}%</div>
                <div class="apple-pair-meta" style="margin-top:2px;">{html.escape(t['base_lbl'])}: {_nz(active_det['base_ret']):+.2f}%</div>
                <span class="apple-signal-pill" style="color:{sig_fg}; background:{sig_bg};">{html.escape(active_det['signal'])}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if custom_mode and pairs:
        c_meta = pairs[0]
        notes = []
        if c_meta.get("swapped_order"):
            notes.append(t["custom_swapped_note"])
        if c_meta.get("passes_profile", c_meta.get("passes_relaxed", True)):
            notes.append(f"✓ {t['custom_coint_pass']}")
        else:
            notes.append(f"⚠ {t['custom_coint_warn']}")
        st.caption(" · ".join(notes))

    tabs_key = f"detail_tabs_{lang}"
    saved_tab_idx = max(0, min(int(st.session_state.get("active_tab_idx", 0)), len(t["tabs"]) - 1))
    if tabs_key not in st.session_state:
        st.session_state[tabs_key] = t["tabs"][saved_tab_idx]
    try:
        tab_overview, tab_ablation, tab_xai, tab_portfolio = st.tabs(
            t["tabs"],
            default=t["tabs"][0],
            key=tabs_key,
            on_change="rerun",
        )
        curr_lbl = st.session_state.get(tabs_key, t["tabs"][0])
        if curr_lbl in t["tabs"]:
            st.session_state["active_tab_idx"] = t["tabs"].index(curr_lbl)
    except TypeError:
        tab_overview, tab_ablation, tab_xai, tab_portfolio = st.tabs(t["tabs"])

    with tab_overview:
        eq_fig = make_apple_equity_fig(active_det["bt_df"], lang=lang, theme=theme_choice)
        st.plotly_chart(eq_fig, use_container_width=True)

        ml_shk_txt = "Warm-up" if np.isnan(active_det["latest_ml_shock"]) else f"{active_det['latest_ml_shock'] * 100:.1f}%"
        ml_q_txt = "Warm-up" if np.isnan(active_det["latest_ml_qual"]) else f"{active_det['latest_ml_qual'] * 100:.1f}%"
        coint_q_txt = "—" if np.isnan(active_det["coint_q"]) else f"{_nz(active_det['coint_q']):.4f}"
        stat_items = [
            (t["stat_z"], f"{_nz(active_det['latest_z']):+.2f}"),
            (t["stat_beta"], f"{_nz(active_det['latest_beta']):.4f}"),
            (t["stat_sharpe"], f"{_nz(active_det['sharpe']):.2f}"),
            (t["stat_cp"], f"{_nz(active_det['coint_p']):.4f}"),
            (t["stat_cq"], coint_q_txt),
            (t["stat_calmar"], f"{_nz(active_det['calmar']):.2f}"),
            (t["stat_hl"], f"{active_det['half_life']:.1f}"),
            (t["stat_hurst"], f"{active_det['hurst']:.3f}"),
            (t["stat_dd"], f"{_nz(active_det['max_dd']):.2f}%"),
            (t["stat_trades"], f"{active_det['trades']}"),
            (t["stat_hv"], f"{_nz(active_det['latest_hv']):.2f}"),
            (t["stat_cvar"], f"{_nz(active_det['cvar_95']):.3f}%"),
            (t["stat_ml_shk"], ml_shk_txt),
            (t["stat_ml_q"], ml_q_txt),
            (t["stat_reason"], active_det["signal"]),
        ]
        rows_html = "".join(
            f'<div class="apple-stat-row"><span class="apple-stat-k">{html.escape(k)}</span>'
            f'<span class="apple-stat-v">{html.escape(str(v))}</span></div>'
            for k, v in stat_items
        )
        st.markdown(f'<div class="apple-stat-grid">{rows_html}</div>', unsafe_allow_html=True)
        st.caption(f"{t['stat_reason']}: {active_det['reason']}")
        st.caption(t["cost_note"])

        st.divider()
        st.subheader(t["diag_sub"])
        diag_fig = make_pair_diagnostic_fig(
            active_det["kf_df"],
            active_det["bt_df"],
            title_prefix=active_pair,
            z_entry=float(z_entry),
            z_stop=float(z_stop),
            oos_start=oos_start,
            lang=lang,
            theme=theme_choice,
        )
        st.plotly_chart(diag_fig, use_container_width=True)

    with tab_ablation:
        st.subheader(t["ab_sub"])
        st.caption(t["ab_cap"])
        ab_df, ab_curves = run_ablation_study(
            active_det["pair_prices"],
            active_det["leg_y"],
            active_det["leg_x"],
            active_det["kf_df"],
            active_det["regime_df"],
            active_det["shock_df"],
            ml_df=active_det["ml_df"],
            eval_start=oos_start,
            z_entry=float(z_entry),
            z_exit=float(z_exit),
            z_stop=float(z_stop),
            max_high_vol_prob=float(max_hv_prob),
            max_ml_shock_prob=float(max_ml_shock),
            min_ml_quality_prob=float(min_ml_qual),
            use_ml_gate=bool(use_ml_gate),
            cvar_limit=float(cvar_limit),
            fee_bps=float(fee_bps),
            lang=lang,
            execution_lag=int(execution_lag),
        )
        st.dataframe(
            ab_df.style.map(
                lambda v: _signed_style(v, palette["green"], palette["red"]),
                subset=["OOS_Ret_%", "Sharpe", "Calmar"],
            ),
            use_container_width=True,
            hide_index=True,
            height=38 + 35 * len(ab_df),
            column_config={
                "Stage": st.column_config.TextColumn(cols_t["Stage"]),
                "OOS_Ret_%": st.column_config.NumberColumn(cols_t["OOS_Ret_%"], format="%.2f%%"),
                "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
                "MaxDD_%": st.column_config.NumberColumn(cols_t["FiltMaxDD_%"], format="%.2f%%"),
                "CVaR95_%": st.column_config.NumberColumn("CVaR95%", format="%.3f%%"),
                "Trades": st.column_config.NumberColumn(cols_t["Trades"], format="%d"),
            },
        )
        st.download_button(
            label=t["ab_dl"],
            data=ab_df.to_csv(index=False).encode("utf-8"),
            file_name=f"ablation_{selected_market}_{active_det['leg_y']}_{active_det['leg_x']}.csv",
            mime="text/csv",
        )
        ab_fig = make_ablation_fig(ab_curves, pair_label=active_pair, lang=lang, theme=theme_choice)
        st.plotly_chart(ab_fig, use_container_width=True)

        if is_async_market_pair(active_det["leg_y"], active_det["leg_x"]):
            st.divider()
            st.subheader(t["async_sub"])
            st.caption(t["async_cap"])
            async_df = run_async_close_robustness_check(
                active_det["pair_prices"],
                active_det["leg_y"],
                active_det["leg_x"],
                active_det["kf_df"],
                active_det["regime_df"],
                active_det["shock_df"],
                ml_df=active_det["ml_df"],
                eval_start=oos_start,
                z_entry=float(z_entry),
                z_exit=float(z_exit),
                z_stop=float(z_stop),
                max_high_vol_prob=float(max_hv_prob),
                max_ml_shock_prob=float(max_ml_shock),
                min_ml_quality_prob=float(min_ml_qual),
                use_ml_gate=bool(use_ml_gate),
                cvar_limit=float(cvar_limit),
                fee_bps=float(fee_bps),
                lang=lang,
            )
            st.dataframe(
                async_df.style.map(
                    lambda v: _signed_style(v, palette["green"], palette["red"]),
                    subset=["OOS_Ret_%", "Sharpe", "Calmar"],
                ),
                use_container_width=True,
                hide_index=True,
                height=38 + 35 * len(async_df),
                column_config={
                    "Mode": st.column_config.TextColumn(cols_t["Mode"]),
                    "OOS_Ret_%": st.column_config.NumberColumn(cols_t["OOS_Ret_%"], format="%.2f%%"),
                    "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                    "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
                    "MaxDD_%": st.column_config.NumberColumn(cols_t["FiltMaxDD_%"], format="%.2f%%"),
                    "Trades": st.column_config.NumberColumn(cols_t["Trades"], format="%d"),
                },
            )

        st.divider()
        st.subheader(t["stress_sub"])
        st.caption(t["stress_cap"])
        stress_df = run_crisis_stress_test(active_det["bt_df"], eval_start=oos_start, lang=lang)
        if stress_df.empty:
            st.info(t["stress_empty"])
        else:
            stress_order = [
                "Scenario", "Period", "Base_Ret_%", "Filt_Ret_%",
                "Base_MaxDD_%", "Filt_MaxDD_%", "DD_Saved_%",
                "Blocked_Days", "Shock_Days", "Days", "Window",
            ]
            stress_disp = stress_df[[c_col for c_col in stress_order if c_col in stress_df.columns]]
            st.dataframe(
                stress_disp.style.map(
                    lambda v: _signed_style(v, palette["green"], palette["red"], bold=True),
                    subset=["DD_Saved_%"],
                ),
                use_container_width=True,
                hide_index=True,
                height=38 + 35 * len(stress_disp),
                column_config={
                    "Scenario": st.column_config.TextColumn(cols_t["Scenario"]),
                    "Period": st.column_config.TextColumn(cols_t["Period"]),
                    "Base_Ret_%": st.column_config.NumberColumn("Baz %" if lang == "TR" else "Base %", format="%.2f%%"),
                    "Filt_Ret_%": st.column_config.NumberColumn("Filt. %" if lang == "TR" else "Filt. %", format="%.2f%%"),
                    "Base_MaxDD_%": st.column_config.NumberColumn("Baz MaxDD" if lang == "TR" else "Base MaxDD", format="%.2f%%"),
                    "Filt_MaxDD_%": st.column_config.NumberColumn("Filt. MaxDD" if lang == "TR" else "Filt. MaxDD", format="%.2f%%"),
                    "DD_Saved_%": st.column_config.NumberColumn("Koruma %" if lang == "TR" else "Saved %", format="%+.2f%%"),
                    "Blocked_Days": st.column_config.NumberColumn(cols_t["Blocked_Days"], format="%d"),
                    "Shock_Days": st.column_config.NumberColumn(cols_t["Shock_Days"], format="%d"),
                    "Days": st.column_config.NumberColumn(cols_t["Days"], format="%d"),
                    "Window": st.column_config.TextColumn(cols_t["Window"]),
                },
            )
            st.download_button(
                label=t["stress_dl"],
                data=stress_df.to_csv(index=False).encode("utf-8"),
                file_name=f"stress_test_{selected_market}_{active_det['leg_y']}_{active_det['leg_x']}.csv",
                mime="text/csv",
            )
            st_fig = make_stress_test_fig(stress_df, lang=lang, theme=theme_choice)
            st.plotly_chart(st_fig, use_container_width=True)

    with tab_xai:
        st.subheader(t["xai_sub"])
        xai_df = build_ml_explanation(active_det["ml_df"], lang=lang)
        if xai_df.empty:
            st.warning(t["xai_empty"])
        else:
            top_drivers = xai_df.sort_values(by="Active_Driver_Score", ascending=False).head(3)
            st.caption(t["xai_cap"])
            d_cols = st.columns(len(top_drivers))
            for d_col, (_, row) in zip(d_cols, top_drivers.iterrows()):
                if lang == "TR":
                    sub_txt = f"Z {row['Latest_ZScore']:+.2f} · Şok %{row['Shock_Imp_%']:.0f} · Kalite %{row['Quality_Imp_%']:.0f}"
                else:
                    sub_txt = f"Z {row['Latest_ZScore']:+.2f} · Shock {row['Shock_Imp_%']:.0f}% · Qual {row['Quality_Imp_%']:.0f}%"
                d_col.markdown(
                    f"""
                    <div class="apple-driver-card">
                        <div class="apple-driver-label">{html.escape(str(row['Feature']))}</div>
                        <div class="apple-driver-val">{row['Latest_Value']:.4f}</div>
                        <div class="apple-driver-sub">{html.escape(sub_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            xai_fig = make_xai_fig(xai_df, pair_label=active_pair, lang=lang, theme=theme_choice)
            st.plotly_chart(xai_fig, use_container_width=True)
            xai_disp = xai_df.drop(columns=["Feature_Key"])
            st.dataframe(
                xai_disp,
                use_container_width=True,
                hide_index=True,
                height=38 + 35 * len(xai_disp),
                column_config={
                    "Feature": st.column_config.TextColumn(cols_t["Feature"]),
                    "Shock_Imp_%": st.column_config.NumberColumn(cols_t["Shock_Imp_%"], format="%.2f%%"),
                    "Quality_Imp_%": st.column_config.NumberColumn(cols_t["Quality_Imp_%"], format="%.2f%%"),
                    "Latest_Value": st.column_config.NumberColumn(cols_t["Latest_Value"], format="%.4f"),
                    "Latest_ZScore": st.column_config.NumberColumn(cols_t["Latest_ZScore"], format="%+.2f"),
                    "Active_Driver_Score": st.column_config.NumberColumn(cols_t["Active_Driver_Score"], format="%.2f"),
                },
            )

    with tab_portfolio:
        st.subheader(t["port_sub"])
        if port_res.get("empty"):
            st.warning(t["port_empty"])
        else:
            ew = port_res["equal_weight"]
            rp = port_res["risk_parity"]
            comp_df = pd.DataFrame([
                {
                    "Allocation": t["p_alloc_ew"],
                    "OOS_Ret_%": round(_nz(ew["total_return"] * 100), 2),
                    "Sharpe": round(_nz(ew["sharpe"]), 2),
                    "Calmar": round(_nz(ew["calmar"]), 2),
                    "MaxDD_%": round(_nz(ew["max_dd"] * 100), 2),
                    "CVaR95_%": round(_nz(ew["cvar_95"] * 100), 3),
                },
                {
                    "Allocation": t["p_alloc_rp"],
                    "OOS_Ret_%": round(_nz(rp["total_return"] * 100), 2),
                    "Sharpe": round(_nz(rp["sharpe"]), 2),
                    "Calmar": round(_nz(rp["calmar"]), 2),
                    "MaxDD_%": round(_nz(rp["max_dd"] * 100), 2),
                    "CVaR95_%": round(_nz(rp["cvar_95"] * 100), 3),
                },
            ])
            st.dataframe(
                comp_df,
                use_container_width=True,
                hide_index=True,
                height=38 + 35 * len(comp_df),
                column_config={
                    "Allocation": st.column_config.TextColumn(cols_t["Allocation"]),
                    "OOS_Ret_%": st.column_config.NumberColumn(cols_t["OOS_Ret_%"], format="%.2f%%"),
                    "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                    "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
                    "MaxDD_%": st.column_config.NumberColumn(cols_t["FiltMaxDD_%"], format="%.2f%%"),
                    "CVaR95_%": st.column_config.NumberColumn("CVaR95%", format="%.3f%%"),
                },
            )

            p_fig = make_portfolio_fig(port_res, market_label=selected_market, lang=lang, theme=theme_choice)
            st.plotly_chart(p_fig, use_container_width=True)

            latest_w = (port_res["weights_rp"].iloc[-1] * 100.0).sort_values(ascending=False)
            w_df = pd.DataFrame({"Pair": latest_w.index, "Latest_RP_Weight_%": latest_w.round(2).values})
            st.caption(t["p_weights_cap"])
            st.dataframe(
                w_df,
                use_container_width=True,
                hide_index=True,
                height=38 + 35 * len(w_df),
                column_config={
                    "Pair": st.column_config.TextColumn(cols_t["Pair"]),
                    "Latest_RP_Weight_%": st.column_config.ProgressColumn(
                        cols_t["Latest_RP_Weight_%"], format="%.2f%%", min_value=0.0, max_value=100.0
                    ),
                },
            )

        st.divider()
        st.subheader(t["full_table_sub"])
        table_order = [
            "Pair", "Signal", "FiltRet_%", "FiltSharpe", "FiltMaxDD_%", "CVaR95_%",
            "ML_Qual%", "ML_Shock%", "Trades", "Coint_p", "Coint_q(FDR)",
            "HalfLife", "Hurst", "Calmar", "BaseRet_%", "Type", "Reason",
        ]
        disp_table = table_df[[c_col for c_col in table_order if c_col in table_df.columns]]
        st.dataframe(
            _style_results_table(disp_table, theme=theme_choice),
            use_container_width=True,
            hide_index=True,
            height=38 + 35 * len(disp_table),
            column_config={
                "Pair": st.column_config.TextColumn(cols_t["Pair"]),
                "Signal": st.column_config.TextColumn(cols_t["Signal"]),
                "FiltRet_%": st.column_config.NumberColumn(cols_t["FiltRet_%"], format="%.2f%%"),
                "FiltSharpe": st.column_config.NumberColumn(cols_t["FiltSharpe"], format="%.2f"),
                "FiltMaxDD_%": st.column_config.NumberColumn(cols_t["FiltMaxDD_%"], format="%.2f%%"),
                "CVaR95_%": st.column_config.NumberColumn("CVaR95%", format="%.3f%%"),
                "ML_Qual%": st.column_config.ProgressColumn(
                    cols_t["ML_Qual%"], format="%.1f%%", min_value=0.0, max_value=100.0
                ),
                "ML_Shock%": st.column_config.ProgressColumn(
                    cols_t["ML_Shock%"], format="%.1f%%", min_value=0.0, max_value=100.0
                ),
                "Trades": st.column_config.NumberColumn(cols_t["Trades"], format="%d"),
                "Coint_p": st.column_config.NumberColumn("Coint_p", format="%.4f"),
                "Coint_q(FDR)": st.column_config.NumberColumn("Coint_q(FDR)", format="%.4f"),
                "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
                "BaseRet_%": st.column_config.NumberColumn(cols_t["BaseRet_%"], format="%.2f%%"),
                "Type": st.column_config.TextColumn(cols_t["Type"]),
                "Reason": st.column_config.TextColumn(cols_t["Reason"]),
            },
        )
        st.download_button(
            label=t["dl_csv"],
            data=disp_table.to_csv(index=False).encode("utf-8"),
            file_name=f"pairs_scan_{selected_market}_{selected_profile}.csv",
            mime="text/csv",
        )
