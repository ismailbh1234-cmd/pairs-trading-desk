from concurrent.futures import ThreadPoolExecutor
import logging
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import adfuller, coint, kpss
import yfinance as yf

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
_ENGINE_REV = 2


def is_async_market_pair(leg_y: str, leg_x: str) -> bool:
    """Return True when two legs trade across different market timezones or asset classes."""
    c_y, c_x = infer_ticker_currency(leg_y), infer_ticker_currency(leg_x)
    a_y, a_x = classify_ticker_asset(leg_y), classify_ticker_asset(leg_x)
    return (c_y != c_x) or (a_y != a_x)

def infer_ticker_currency(symbol: str) -> str:
    s = symbol.upper()
    if s.endswith(".IS"):
        return "TRY"
    if s.endswith((".DE", ".PA", ".AS", ".MC", ".MI", ".BR")):
        return "EUR"
    if s.endswith(".L"):
        return "GBP"
    return "USD"


def classify_ticker_asset(symbol: str) -> str:
    s = symbol.upper()
    if s.endswith("=X"):
        return "FX"
    if s.endswith("=F"):
        return "Commodity"
    if s.startswith("^") or s == "DX-Y.NYB":
        return "Index"
    return "Equity"


KNOWN_ETFS = {"GDX", "SPY", "UUP", "GLD", "SLV", "QQQ", "IWM", "TLT", "USO"}


def is_equity_ticker(symbol: str) -> bool:
    return classify_ticker_asset(symbol) == "Equity" and symbol.upper() not in KNOWN_ETFS


TICKER_NAMES_TR = {
    # Emtialar (Commodities)
    "GC=F": "Altın",
    "SI=F": "Gümüş",
    "PL=F": "Platin",
    "HG=F": "Bakır",
    "CL=F": "WTI Petrol",
    "BZ=F": "Brent Petrol",
    "NG=F": "Doğalgaz",
    "ZC=F": "Mısır",
    "ZW=F": "Buğday",
    # Forex
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "AUDUSD=X": "AUD/USD",
    "NZDUSD=X": "NZD/USD",
    "USDCHF=X": "USD/CHF",
    "USDCAD=X": "USD/CAD",
    "EURJPY=X": "EUR/JPY",
    "GBPJPY=X": "GBP/JPY",
    "USDTRY=X": "USD/TRY",
    # Makro / ETF
    "DX-Y.NYB": "Dolar Endeksi (DXY)",
    "^VIX": "VIX",
    "^STOXX50E": "EURO STOXX 50",
    "GDX": "Altın Maden ETF",
    # Öne Çıkan Hisseler
    "THYAO.IS": "THY",
    "PGSUS.IS": "Pegasus",
    "TUPRS.IS": "Tüpraş",
    "AKBNK.IS": "Akbank",
    "GARAN.IS": "Garanti",
    "YKBNK.IS": "Yapı Kredi",
    "ISCTR.IS": "İş Bankası",
    "KCHOL.IS": "Koç Holding",
    "SAHOL.IS": "Sabancı",
    "FROTO.IS": "Ford Otosan",
    "LHA.DE": "Lufthansa",
    "TTE.PA": "TotalEnergies",
    "BMW.DE": "BMW",
    "XOM": "ExxonMobil",
    "CVX": "Chevron",
    "F": "Ford",
}

TICKER_NAMES_EN = {
    # Commodities
    "GC=F": "Gold",
    "SI=F": "Silver",
    "PL=F": "Platinum",
    "HG=F": "Copper",
    "CL=F": "WTI Crude",
    "BZ=F": "Brent Crude",
    "NG=F": "Natural Gas",
    "ZC=F": "Corn",
    "ZW=F": "Wheat",
    # Forex
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "AUDUSD=X": "AUD/USD",
    "NZDUSD=X": "NZD/USD",
    "USDCHF=X": "USD/CHF",
    "USDCAD=X": "USD/CAD",
    "EURJPY=X": "EUR/JPY",
    "GBPJPY=X": "GBP/JPY",
    "USDTRY=X": "USD/TRY",
    # Macro / ETF
    "DX-Y.NYB": "US Dollar Index (DXY)",
    "^VIX": "VIX",
    "^STOXX50E": "EURO STOXX 50",
    "GDX": "Gold Miners ETF",
    # Key Equities
    "THYAO.IS": "THY",
    "PGSUS.IS": "Pegasus",
    "TUPRS.IS": "Tüpraş",
    "AKBNK.IS": "Akbank",
    "GARAN.IS": "Garanti",
    "YKBNK.IS": "Yapı Kredi",
    "ISCTR.IS": "İş Bankası",
    "KCHOL.IS": "Koç Holding",
    "SAHOL.IS": "Sabancı",
    "FROTO.IS": "Ford Otosan",
    "LHA.DE": "Lufthansa",
    "TTE.PA": "TotalEnergies",
    "BMW.DE": "BMW",
    "XOM": "ExxonMobil",
    "CVX": "Chevron",
    "F": "Ford",
}


def format_ticker_label(symbol: str, lang: str = "TR", include_code: bool = True) -> str:
    names_map = TICKER_NAMES_TR if lang == "TR" else TICKER_NAMES_EN
    name = names_map.get(symbol) or names_map.get(symbol.upper())
    if not name:
        return symbol
    if symbol.upper().endswith("=X") or symbol.upper() in ("DX-Y.NYB", "^VIX", "^STOXX50E"):
        return name
    if include_code and name != symbol and symbol not in name:
        return f"{name} ({symbol})"
    return name


def format_pair_label(leg_y: str, leg_x: str, lang: str = "TR", include_code: bool = True) -> str:
    return f"{format_ticker_label(leg_y, lang, include_code)} / {format_ticker_label(leg_x, lang, include_code)}"


def describe_pair_type(leg_y: str, leg_x: str, lang: str = "EN") -> str:
    a_y, a_x = classify_ticker_asset(leg_y), classify_ticker_asset(leg_x)
    c_y, c_x = infer_ticker_currency(leg_y), infer_ticker_currency(leg_x)
    if lang == "TR":
        tr_map = {"FX": "Döviz", "Commodity": "Emtia", "Equity": "Hisse", "Index": "Endeks"}
        ty, tx = tr_map.get(a_y, a_y), tr_map.get(a_x, a_x)
        if a_y != a_x:
            return f"Çapraz Varlık ({ty}/{tx})"
        if a_y == "Equity" and c_y != c_x:
            return f"Çapraz Piyasa ({c_y}/{c_x})"
        return ty
    if a_y != a_x:
        return f"Cross-Asset ({a_y}/{a_x})"
    if a_y == "Equity" and c_y != c_x:
        return f"Cross-Market ({c_y}/{c_x})"
    return a_y


FX_USD_TICKERS = {
    "TRY": "USDTRY=X",
    "EUR": "EURUSD=X",
    "GBP": "GBPUSD=X",
}

MARKET_CONFIGS = {
    "BIST": {
        "tickers": [
            "AKBNK.IS", "GARAN.IS", "YKBNK.IS", "ISCTR.IS",
            "THYAO.IS", "PGSUS.IS", "TUPRS.IS", "KCHOL.IS", "SAHOL.IS",
        ],
        "macro": "USDTRY=X",
        "macro_fallback": "^VIX",
        "macro_shock_mode": "abs",
        "asset_class": "equity",
        "fee_bps": 15.0,
        "fx_normalize_to_usd": False,
    },
    "SP500": {
        "tickers": ["KO", "PEP", "JPM", "BAC", "XOM", "CVX", "MSFT", "AAPL", "V", "MA"],
        "macro": "^VIX",
        "macro_fallback": "SPY",
        "macro_shock_mode": "positive",
        "asset_class": "equity",
        "fee_bps": 8.0,
        "fx_normalize_to_usd": False,
    },
    "EUROPE": {
        "tickers": ["SAP.DE", "SIE.DE", "ALV.DE", "BAS.DE", "MC.PA", "TTE.PA", "SAN.PA", "ASML.AS"],
        "macro": "^STOXX50E",
        "macro_fallback": "^VIX",
        "macro_shock_mode": "negative",
        "asset_class": "equity",
        "fee_bps": 10.0,
        "fx_normalize_to_usd": False,
    },
    "FOREX": {
        "tickers": [
            "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X",
            "USDCHF=X", "USDCAD=X", "EURJPY=X", "GBPJPY=X",
        ],
        "macro": "DX-Y.NYB",
        "macro_fallback": "UUP",
        "macro_shock_mode": "abs",
        "asset_class": "forex",
        "fee_bps": 2.0,
        "fx_normalize_to_usd": False,
    },
    "COMMODITIES": {
        "tickers": [
            "GC=F", "SI=F", "PL=F", "HG=F",
            "CL=F", "BZ=F", "NG=F", "ZC=F", "ZW=F",
        ],
        "macro": "DX-Y.NYB",
        "macro_fallback": "UUP",
        "macro_shock_mode": "abs",
        "asset_class": "commodity",
        "fee_bps": 6.0,
        "fx_normalize_to_usd": False,
    },
    "CROSS_MARKET": {
        "tickers": [
            "THYAO.IS", "LHA.DE", "TUPRS.IS", "TTE.PA", "XOM",
            "GARAN.IS", "BBVA", "FROTO.IS", "BMW.DE", "F",
        ],
        "macro": "^VIX",
        "macro_fallback": "SPY",
        "macro_shock_mode": "positive",
        "asset_class": "cross_market",
        "fee_bps": 12.0,
        "fx_normalize_to_usd": True,
    },
    "CROSS_ASSET": {
        "tickers": [
            "BZ=F", "CL=F", "GC=F", "HG=F",
            "USDCAD=X", "AUDUSD=X", "XOM", "CVX", "GDX", "TUPRS.IS",
        ],
        "macro": "^VIX",
        "macro_fallback": "SPY",
        "macro_shock_mode": "positive",
        "asset_class": "cross_asset",
        "fee_bps": 8.0,
        "fx_normalize_to_usd": True,
    },
}

FILTER_PROFILES = {
    "Strict": {
        "pvalue_threshold": 0.05,
        "fdr_q_threshold": 0.05,
        "min_half_life": 2.0,
        "max_half_life": 25.0,
        "max_hurst": 0.48,
        "min_kpss_pvalue": 0.05,
        "ret_z_thresh": 2.5,
        "low_liq_ratio_thresh": 0.50,
    },
    "Relaxed": {
        "pvalue_threshold": 0.08,
        "fdr_q_threshold": 0.15,
        "min_half_life": 1.5,
        "max_half_life": 35.0,
        "max_hurst": 0.50,
        "min_kpss_pvalue": 0.02,
        "ret_z_thresh": 3.0,
        "low_liq_ratio_thresh": 0.35,
    },
    "Exploratory": {
        "pvalue_threshold": 0.10,
        "fdr_q_threshold": 0.25,
        "min_half_life": 1.5,
        "max_half_life": 45.0,
        "max_hurst": 0.52,
        "min_kpss_pvalue": 0.01,
        "ret_z_thresh": 3.0,
        "low_liq_ratio_thresh": 0.30,
    },
}

FEATURE_DISPLAY_NAMES = {
    "abs_z": "|Kalman Z-Score|",
    "z_signed": "Kalman Z-Score (Signed)",
    "z_vel_1d": "Z-Score 1D Velocity",
    "z_vel_3d": "Z-Score 3D Velocity",
    "spread_vol_10d": "Spread Volatility (10D)",
    "spread_vol_30d": "Spread Volatility (30D)",
    "beta_drift_5d": "Kalman Beta Drift (5D)",
    "hv_prob": "Markov High-Vol Prob",
    "macro_z": "Macro Shock |Z|",
    "max_leg_ret_z": "Max Leg Return |Z|",
    "min_leg_vol_ratio": "Min Leg Activity/Vol Ratio",
    "max_leg_vol_ratio": "Max Leg Activity/Vol Ratio",
}

FEATURE_DISPLAY_NAMES_TR = {
    "abs_z": "|Kalman Z-Skoru|",
    "z_signed": "Kalman Z-Skoru (İşaretli)",
    "z_vel_1d": "Z-Skoru 1G Değişim Hızı",
    "z_vel_3d": "Z-Skoru 3G Değişim Hızı",
    "spread_vol_10d": "Spread Volatilitesi (10G)",
    "spread_vol_30d": "Spread Volatilitesi (30G)",
    "beta_drift_5d": "Kalman Beta Kayması (5G)",
    "hv_prob": "Markov Yüksek-Vol Olasılığı",
    "macro_z": "Makro Şok |Z|",
    "max_leg_ret_z": "Maks. Bacak Getiri |Z|",
    "min_leg_vol_ratio": "Min. Bacak Aktivite/Hacim",
    "max_leg_vol_ratio": "Maks. Bacak Aktivite/Hacim",
}


def normalize_ohlc_to_usd(
    prices: pd.DataFrame,
    highs: pd.DataFrame,
    lows: pd.DataFrame,
    fx_rates: dict[str, pd.Series],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    norm_prices = prices.copy()
    norm_highs = highs.copy()
    norm_lows = lows.copy()
    converted_map: dict[str, str] = {}
    missing_fx_syms: list[str] = []

    for sym in list(norm_prices.columns):
        curr = infer_ticker_currency(sym)
        if curr == "USD":
            continue
        if curr not in fx_rates:
            missing_fx_syms.append(sym)
            continue

        # Strictly causal alignment: forward-fill only, never backfill
        rate = fx_rates[curr].reindex(norm_prices.index).ffill().replace(0.0, np.nan)
        if rate.isna().all():
            missing_fx_syms.append(sym)
            continue

        if curr == "TRY":
            # USDTRY=X quotes TRY per 1 USD -> divide by rate
            norm_prices[sym] = norm_prices[sym] / rate
            if sym in norm_highs.columns:
                norm_highs[sym] = norm_highs[sym] / rate
            if sym in norm_lows.columns:
                norm_lows[sym] = norm_lows[sym] / rate
        elif curr in ("EUR", "GBP"):
            # EURUSD=X and GBPUSD=X quote USD per 1 unit -> multiply by rate
            norm_prices[sym] = norm_prices[sym] * rate
            if sym in norm_highs.columns:
                norm_highs[sym] = norm_highs[sym] * rate
            if sym in norm_lows.columns:
                norm_lows[sym] = norm_lows[sym] * rate
        converted_map[sym] = curr

    if missing_fx_syms:
        norm_prices = norm_prices.drop(columns=[c for c in missing_fx_syms if c in norm_prices.columns])
        norm_highs = norm_highs.drop(columns=[c for c in missing_fx_syms if c in norm_highs.columns])
        norm_lows = norm_lows.drop(columns=[c for c in missing_fx_syms if c in norm_lows.columns])

    if norm_prices.empty or norm_prices.shape[1] == 0:
        empty_df = pd.DataFrame(index=norm_prices.index[:0])
        return empty_df, empty_df.copy(), empty_df.copy(), converted_map

    # Drop only leading/missing FX dates on converted symbols without truncating
    # the entire universe to the newest IPO symbol.
    fx_valid_mask = pd.Series(True, index=norm_prices.index)
    for sym, curr in converted_map.items():
        rate = fx_rates[curr].reindex(norm_prices.index).ffill().replace(0.0, np.nan)
        fx_valid_mask = fx_valid_mask & rate.notna()
    norm_prices = norm_prices.loc[fx_valid_mask].dropna(axis=0, how="all")
    norm_highs = norm_highs.reindex(index=norm_prices.index, columns=norm_prices.columns)
    norm_lows = norm_lows.reindex(index=norm_prices.index, columns=norm_prices.columns)
    return norm_prices, norm_highs, norm_lows, converted_map


def _extract_ohlcv_field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            return raw[field].copy()
        return pd.DataFrame(index=raw.index)
    if field in raw.columns:
        col_name = tickers[0] if tickers else field
        return raw[[field]].set_axis([col_name], axis=1).copy()
    return pd.DataFrame(index=raw.index)


def fetch_market_data(
    tickers: list[str],
    macro_ticker: str,
    start: str,
    end: str,
    fx_normalize_to_usd: bool = False,
    macro_fallback: str | None = "^VIX",
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    dict[str, list[pd.Timestamp]],
]:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = _extract_ohlcv_field(raw, "Close", tickers)
    volumes = _extract_ohlcv_field(raw, "Volume", tickers)
    highs = _extract_ohlcv_field(raw, "High", tickers)
    lows = _extract_ohlcv_field(raw, "Low", tickers)

    # Filter non-positive prices (e.g. Apr 2020 negative WTI) before forward-fill / log transforms,
    # and keep partial symbol histories for pairwise alignment rather than truncating all tickers.
    prices = prices.where(prices > 0).dropna(axis=1, how="all").ffill().dropna(axis=0, how="all")
    volumes = volumes.reindex(columns=prices.columns, index=prices.index).fillna(0.0)
    highs = highs.where(highs > 0).reindex(columns=prices.columns, index=prices.index).fillna(prices)
    lows = lows.where(lows > 0).reindex(columns=prices.columns, index=prices.index).fillna(prices)

    missing_fx_currs: list[str] = []
    if fx_normalize_to_usd and not prices.empty:
        needed_currs = {
            infer_ticker_currency(sym)
            for sym in prices.columns
            if infer_ticker_currency(sym) in FX_USD_TICKERS
        }
        fx_rates: dict[str, pd.Series] = {}
        for curr in sorted(needed_currs):
            fx_tkr = FX_USD_TICKERS[curr]
            try:
                fx_raw = yf.download(fx_tkr, start=start, end=end, auto_adjust=True, progress=False)
                fx_close = _extract_ohlcv_field(fx_raw, "Close", [fx_tkr])
                if not fx_close.empty and fx_close.iloc[:, 0].notna().any():
                    fx_rates[curr] = fx_close.iloc[:, 0]
                else:
                    missing_fx_currs.append(curr)
            except Exception:
                missing_fx_currs.append(curr)
        if needed_currs:
            prices, highs, lows, _ = normalize_ohlc_to_usd(prices, highs, lows, fx_rates)
            volumes = volumes.reindex(columns=prices.columns, index=prices.index).fillna(0.0)
    prices.attrs["missing_fx_currencies"] = missing_fx_currs

    macro_series = pd.Series(np.nan, index=prices.index, dtype=float)
    macro_candidates = [macro_ticker]
    if macro_fallback and macro_fallback != macro_ticker:
        macro_candidates.append(macro_fallback)

    for m_tkr in macro_candidates:
        try:
            macro_raw = yf.download(m_tkr, start=start, end=end, auto_adjust=True, progress=False)
            macro_df = _extract_ohlcv_field(macro_raw, "Close", [m_tkr])
            if not macro_df.empty and macro_df.iloc[:, 0].notna().any():
                macro_series = macro_df.iloc[:, 0].reindex(prices.index).ffill()
                break
        except Exception:
            continue

    def _normalize_ts(val) -> pd.Timestamp | None:
        ts = pd.to_datetime(val, errors="coerce")
        if pd.isna(ts):
            return None
        if ts.tzinfo is not None:
            ts = ts.tz_convert(None)
        return ts.normalize()

    def _fetch_single_symbol_events(sym: str) -> tuple[str, list[pd.Timestamp], bool]:
        dates_list: list[pd.Timestamp] = []
        errs: list[str] = []
        tkr = yf.Ticker(sym)
        try:
            ed = tkr.get_earnings_dates(limit=24)
            if isinstance(ed, pd.DataFrame) and not ed.empty:
                for d in ed.index:
                    ts = _normalize_ts(d)
                    if ts is not None:
                        dates_list.append(ts)
        except Exception as exc:
            errs.append(f"earnings_dates: {exc}")
        try:
            cal = tkr.calendar
            if isinstance(cal, dict):
                for val in cal.values():
                    items = val if isinstance(val, (list, pd.Index, pd.Series)) else [val]
                    for d in items:
                        ts = _normalize_ts(d)
                        if ts is not None:
                            dates_list.append(ts)
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                for val in cal.values.flatten():
                    ts = _normalize_ts(val)
                    if ts is not None:
                        dates_list.append(ts)
        except Exception as exc:
            errs.append(f"calendar: {exc}")
        had_failure = bool(errs) and not dates_list
        if had_failure:
            logger.warning("Earnings event fetch failed for %s (%s)", sym, "; ".join(errs))
        return sym, sorted(set(dates_list)), had_failure

    event_dates_map: dict[str, list[pd.Timestamp]] = {}
    failed_event_symbols: list[str] = []
    equity_syms = []
    for sym in prices.columns:
        if is_equity_ticker(sym):
            equity_syms.append(sym)
        else:
            event_dates_map[sym] = []

    if equity_syms:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for sym, dlist, had_err in ex.map(_fetch_single_symbol_events, equity_syms):
                event_dates_map[sym] = dlist
                if had_err:
                    failed_event_symbols.append(sym)
    prices.attrs["failed_event_symbols"] = sorted(failed_event_symbols)

    return prices, volumes, highs, lows, macro_series, event_dates_map


def compute_half_life(spread: pd.Series) -> float:
    s = spread.dropna()
    if len(s) < 30:
        return np.inf
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    aligned = pd.concat({"lag": lagged, "delta": delta}, axis=1).dropna()
    if len(aligned) < 20 or aligned["lag"].std() == 0:
        return np.inf
    slope = float(np.polyfit(aligned["lag"], aligned["delta"], 1)[0])
    if slope >= 0:
        return np.inf
    return float(-np.log(2.0) / slope)


def compute_hurst_exponent(spread: pd.Series, max_lag: int = 20) -> float:
    ts = spread.dropna().to_numpy(dtype=float)
    if len(ts) < max_lag + 5:
        return 0.5
    lags = list(range(2, max_lag))
    taus = []
    valid_lags = []
    for lag in lags:
        std_val = float(np.std(np.subtract(ts[lag:], ts[:-lag])))
        if std_val > 0:
            taus.append(std_val)
            valid_lags.append(lag)
    if len(valid_lags) < 3:
        return 0.5
    return float(np.polyfit(np.log(valid_lags), np.log(taus), 1)[0])


def _safe_adfuller_pval(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 15:
        return 1.0
    try:
        res = adfuller(s, result_object=False)
    except TypeError:
        res = adfuller(s)
    return float(res.pvalue) if hasattr(res, "pvalue") else float(res[1])


def _safe_kpss_pval(series: pd.Series, regression: str = "c") -> float:
    s = series.dropna()
    if len(s) < 20:
        return 0.0
    try:
        res = kpss(s, regression=regression, nlags="auto", result_object=False)
    except TypeError:
        res = kpss(s, regression=regression, nlags="auto")
    return float(res.pvalue) if hasattr(res, "pvalue") else float(res[1])


def check_kpss_pvalue(spread: pd.Series) -> float:
    s = spread.dropna()
    if len(s) < 20:
        return 0.0
    try:
        return _safe_kpss_pval(s, regression="c")
    except Exception:
        return 0.0


def _sidak_two_way_pvalue(raw_min_p: float) -> float:
    p_clamped = float(np.clip(raw_min_p, 0.0, 1.0))
    return float(min(1.0, 1.0 - (1.0 - p_clamped) ** 2))


def _traded_spread_diagnostics(log_y: pd.Series, log_x: pd.Series) -> tuple[float, float, float, float]:
    kf_form = fit_kalman_hedge(log_y, log_x)
    burn_in = min(20, max(0, len(kf_form) // 5))
    traded_spread = kf_form["kalman_spread"].iloc[burn_in:]
    if len(traded_spread) < 25:
        traded_spread = kf_form["kalman_spread"]
    adf_pval = _safe_adfuller_pval(traded_spread)
    kpss_pval = check_kpss_pvalue(traded_spread)
    half_life = compute_half_life(traded_spread)
    hurst = compute_hurst_exponent(traded_spread)
    return float(adf_pval), float(kpss_pval), float(half_life), float(hurst)


def scan_cointegrated_pairs(
    prices: pd.DataFrame,
    market_label: str,
    profile_name: str,
    pvalue_threshold: float = 0.05,
    min_half_life: float = 2.0,
    max_half_life: float = 25.0,
    max_hurst: float = 0.48,
    min_kpss_pvalue: float = 0.05,
    fdr_q_threshold: float | None = None,
    min_obs: int = 40,
) -> list[dict]:
    pos_prices = prices.where(prices > 0)
    cols = pos_prices.columns.tolist()
    candidates = []

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            pair_pos = pos_prices[[a, b]].dropna()
            if len(pair_pos) < min_obs:
                continue
            log_pair = np.log(pair_pos).replace([np.inf, -np.inf], np.nan).dropna()
            if len(log_pair) < min_obs:
                continue
            if log_pair[a].std() == 0 or log_pair[b].std() == 0:
                continue

            _, p_ab, _ = coint(log_pair[a], log_pair[b])
            _, p_ba, _ = coint(log_pair[b], log_pair[a])

            p_ab_val = 1.0 if np.isnan(p_ab) else float(p_ab)
            p_ba_val = 1.0 if np.isnan(p_ba) else float(p_ba)
            if p_ab_val < p_ba_val or (p_ab_val == p_ba_val and a <= b):
                leg_y, leg_x, raw_p = a, b, p_ab_val
            else:
                leg_y, leg_x, raw_p = b, a, p_ba_val

            # Two-direction Sidak adjustment for min(p_ab, p_ba)
            p_val = _sidak_two_way_pvalue(raw_p)

            x_const = sm.add_constant(log_pair[leg_x])
            ols = sm.OLS(log_pair[leg_y], x_const).fit()
            beta = float(ols.params.iloc[1])
            ols_spread = log_pair[leg_y] - beta * log_pair[leg_x]

            # Measure stationarity, half-life, and Hurst directly on the traded Kalman spread series
            adf_pval, kpss_pval, half_life, hurst = _traded_spread_diagnostics(
                log_pair[leg_y], log_pair[leg_x]
            )

            candidates.append({
                "Profile": profile_name,
                "Market": market_label,
                "pair_type": describe_pair_type(leg_y, leg_x),
                "leg_y": leg_y,
                "leg_x": leg_x,
                "coint_pvalue_raw": float(raw_p),
                "coint_pvalue": float(p_val),
                "adf_pvalue": adf_pval,
                "kpss_pvalue": kpss_pval,
                "half_life": half_life,
                "hurst": hurst,
                "ols_beta": beta,
                "ols_half_life": float(compute_half_life(ols_spread)),
                "ols_hurst": float(compute_hurst_exponent(ols_spread)),
                "n_formation_obs": int(len(log_pair)),
            })

    if not candidates:
        return []

    adj_pvals = [c["coint_pvalue"] for c in candidates]
    _, q_vals, _, _ = multipletests(adj_pvals, method="fdr_bh")
    eff_q_thresh = pvalue_threshold if fdr_q_threshold is None else float(fdr_q_threshold)

    valid_pairs = []
    for cand, q_val in zip(candidates, q_vals):
        cand["coint_qvalue"] = float(q_val)
        passed = (
            (cand["coint_pvalue"] < pvalue_threshold)
            and (cand["coint_qvalue"] <= eff_q_thresh)
            and (cand["adf_pvalue"] < 0.05)
            and (cand["kpss_pvalue"] >= min_kpss_pvalue)
            and (min_half_life <= cand["half_life"] <= max_half_life)
            and (cand["hurst"] <= max_hurst)
        )
        if passed:
            valid_pairs.append(cand)

    ranked = sorted(valid_pairs, key=lambda x: (x["hurst"], x["coint_qvalue"], x["coint_pvalue"]))
    for rank_idx, item in enumerate(ranked, start=1):
        item["formation_rank"] = rank_idx
    return ranked


def fit_kalman_hedge(
    log_y: pd.Series | np.ndarray,
    log_x: pd.Series | np.ndarray,
    delta: float = 5e-6,
    obs_var: float = 1e-2,
    z_window: int = 60,
    p_init_scale: float = 10.0,
) -> pd.DataFrame:
    aligned = pd.concat(
        {
            "y": log_y if isinstance(log_y, pd.Series) else pd.Series(log_y),
            "x": log_x if isinstance(log_x, pd.Series) else pd.Series(log_x),
        },
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(aligned)
    cols = [
        "intercept_alpha",
        "hedge_beta",
        "kalman_spread",
        "kalman_pred_std",
        "kalman_innov_z",
        "kalman_zscore",
    ]
    if n == 0:
        return pd.DataFrame(columns=cols, index=aligned.index, dtype=float)

    y_vals = aligned["y"].to_numpy(dtype=float)
    x_vals = aligned["x"].to_numpy(dtype=float)

    # Strictly causal origin centering at t=0 makes Kalman adaptation speed invariant to
    # asset log-price level (FX ~0.1 vs Gold ~8.0) and eliminates t=0 cold-start offset spikes,
    # while low Q/R preserves the persistent OU equilibrium spread level rather than 1-day noise.
    y0 = float(y_vals[0])
    x0 = float(x_vals[0])

    state_dim = 2
    theta_centered = np.zeros((n, state_dim), dtype=float)
    alpha_uncentered = np.zeros(n, dtype=float)
    p_cov = np.zeros((n, state_dim, state_dim), dtype=float)
    r_cov = np.zeros((n, state_dim, state_dim), dtype=float)
    spread = np.zeros(n, dtype=float)
    pred_std = np.zeros(n, dtype=float)
    innov_z = np.zeros(n, dtype=float)

    theta_init = np.array([0.0, 1.0])
    p_init = float(p_init_scale) * np.eye(state_dim)
    trans_cov = (delta / (1.0 - delta)) * np.eye(state_dim)

    for t in range(n):
        if t > 0:
            theta_pred = theta_centered[t - 1]
            r_cov[t] = p_cov[t - 1] + trans_cov
        else:
            theta_pred = theta_init
            r_cov[t] = p_init + trans_cov

        h_t = np.array([1.0, x_vals[t] - x0])
        err = (y_vals[t] - y0) - float(h_t @ theta_pred)
        f_t = float(h_t @ r_cov[t] @ h_t.T + obs_var)
        k_t = (r_cov[t] @ h_t.T) / f_t

        theta_centered[t] = theta_pred + k_t * err
        p_cov[t] = r_cov[t] - np.outer(k_t, h_t) @ r_cov[t]
        alpha_uncentered[t] = y0 + theta_centered[t, 0] - theta_centered[t, 1] * x0

        spread[t] = err
        pred_std[t] = np.sqrt(f_t)
        innov_z[t] = err / pred_std[t]

    df = pd.DataFrame(index=aligned.index)
    df["intercept_alpha"] = alpha_uncentered
    df["hedge_beta"] = theta_centered[:, 1]
    df["kalman_spread"] = spread
    df["kalman_pred_std"] = pred_std
    df["kalman_innov_z"] = innov_z

    roll_mean = df["kalman_spread"].rolling(window=z_window, min_periods=20).mean()
    roll_std = df["kalman_spread"].rolling(window=z_window, min_periods=20).std()
    df["kalman_zscore"] = (df["kalman_spread"] - roll_mean) / roll_std.replace(0.0, np.nan)

    return df


def fit_markov_regime(
    spread_series: pd.Series,
    min_train_samples: int = 120,
    retrain_step: int = 90,
) -> pd.DataFrame:
    spread_changes = spread_series.diff().dropna()
    n = len(spread_changes)
    if n == 0:
        return pd.DataFrame(columns=["high_vol_prob", "low_vol_prob", "markov_active"])

    # Causal rolling volatility-ratio fallback for warm-up and degenerate windows
    short_vol = spread_changes.rolling(10, min_periods=5).std()
    long_vol = spread_changes.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    vol_ratio = (short_vol / long_vol).fillna(1.0)
    fallback_prob = (1.0 / (1.0 + np.exp(-4.0 * (vol_ratio - 1.35)))).clip(0.0, 1.0).to_numpy(dtype=float)

    probs_out = fallback_prob.copy()
    markov_active = np.zeros(n, dtype=bool)
    last_params = None

    for start in range(min_train_samples, n, retrain_step):
        end = min(start + retrain_step, n)
        train = spread_changes.iloc[:start]
        sample_var = float(train.var())
        try:
            mod_tr = MarkovRegression(train, k_regimes=2, trend="c", switching_variance=True)
            res_tr = mod_tr.fit(start_params=last_params, em_iter=2, maxiter=35, disp=False)
            v0 = float(res_tr.params["sigma2[0]"])
            v1 = float(res_tr.params["sigma2[1]"])
            hv = 1 if v1 > v0 else 0
            v_low, v_high = min(v0, v1), max(v0, v1)
            train_hv_share = float(res_tr.filtered_marginal_probabilities[hv].mean())

            # Guard against degenerate variance collapse in single-regime calm windows
            valid_regimes = (
                sample_var > 0
                and v_low >= 0.15 * sample_var
                and v_high >= 1.5 * sample_var
                and (v_high / v_low) >= 2.0
                and 0.05 <= train_hv_share <= 0.70
            )
            if valid_regimes:
                last_params = res_tr.params
                mod_f = MarkovRegression(
                    spread_changes.iloc[:end], k_regimes=2, trend="c", switching_variance=True
                )
                res_f = mod_f.filter(res_tr.params)
                block_probs = res_f.filtered_marginal_probabilities[hv].iloc[start:end].to_numpy(dtype=float)
                if np.all(np.isfinite(block_probs)):
                    probs_out[start:end] = np.clip(block_probs, 0.0, 1.0)
                    markov_active[start:end] = True
            else:
                last_params = None
        except Exception:
            last_params = None

    out = pd.DataFrame(index=spread_changes.index)
    out["high_vol_prob"] = probs_out
    out["low_vol_prob"] = 1.0 - out["high_vol_prob"]
    out["markov_active"] = markov_active
    return out


def compute_macro_and_micro_shocks(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    macro_series: pd.Series,
    event_dates_map: dict[str, list[pd.Timestamp]],
    leg_y: str,
    leg_x: str,
    highs: pd.DataFrame | None = None,
    lows: pd.DataFrame | None = None,
    macro_z_thresh: float = 2.0,
    macro_shock_mode: str = "abs",
    ret_z_thresh: float = 2.5,
    vol_spike_thresh: float = 2.0,
    low_liq_ratio_thresh: float = 0.5,
    event_pre_days: int = 3,
    event_post_days: int = 2,
) -> pd.DataFrame:
    df = pd.DataFrame(index=prices.index)

    macro_ret = macro_series.pct_change().fillna(0.0)
    m_mean = macro_ret.rolling(60, min_periods=20).mean()
    m_std = macro_ret.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    macro_z_signed = ((macro_ret - m_mean) / m_std).fillna(0.0)
    df["macro_z"] = macro_z_signed.abs()

    if macro_shock_mode == "positive":
        df["macro_shock"] = macro_z_signed > macro_z_thresh
    elif macro_shock_mode == "negative":
        df["macro_shock"] = macro_z_signed < -macro_z_thresh
    else:
        df["macro_shock"] = macro_z_signed.abs() > macro_z_thresh

    news_flags = pd.Series(False, index=prices.index)
    low_liq_flags = pd.Series(False, index=prices.index)
    event_flags = pd.Series(False, index=prices.index)
    idx_dt = pd.to_datetime(prices.index)
    if idx_dt.tz is not None:
        idx_dt = idx_dt.tz_convert(None)
    norm_index = idx_dt.normalize()

    v_ratios = []
    r_zs = []
    any_ohlc_proxy = False

    for sym in [leg_y, leg_x]:
        r = prices[sym].pct_change().fillna(0.0)
        r_std = r.rolling(60, min_periods=20).std().replace(0.0, np.nan)
        r_z = (r.abs() / r_std).fillna(0.0)
        r_zs.append(r_z)

        has_volume = (sym in volumes.columns) and bool((volumes[sym] > 0).mean() >= 0.20)
        has_ohlc = (
            highs is not None
            and lows is not None
            and sym in highs.columns
            and sym in lows.columns
        )

        prefer_ohlc = has_ohlc and (classify_ticker_asset(sym) == "Commodity")

        if has_volume and not prefer_ohlc:
            v = volumes[sym]
            # Robust rolling median prevents single-day rebalance/rollover spikes from poisoning 19 quiet days
            v_base = v.rolling(20, min_periods=5).median().replace(0.0, np.nan)
            v_ratio = (v / v_base).fillna(1.0)
            v_ratios.append(v_ratio)

            news_flags = news_flags | ((r_z > ret_z_thresh) & (v_ratio > vol_spike_thresh))
            low_liq_flags = low_liq_flags | (v_ratio < low_liq_ratio_thresh)
        elif has_ohlc:
            # OHLC Parkinson range volatility proxy for volume-less FX / Commodity markets
            any_ohlc_proxy = True
            hl_ratio = (highs[sym] / lows[sym].replace(0.0, np.nan)).clip(lower=1.0)
            parkinson_vol = (np.log(hl_ratio) / (2.0 * np.sqrt(np.log(2.0)))).fillna(0.0)
            p_mean = parkinson_vol.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
            activity_ratio = (parkinson_vol / p_mean).fillna(1.0)
            v_ratios.append(activity_ratio)

            news_flags = news_flags | (
                ((r_z > ret_z_thresh) & (activity_ratio > vol_spike_thresh))
                | (activity_ratio > vol_spike_thresh * 1.5)
            )
            low_liq_flags = low_liq_flags | (activity_ratio < (low_liq_ratio_thresh * 0.4))
        else:
            activity_ratio = pd.Series(1.0, index=prices.index)
            v_ratios.append(activity_ratio)
            news_flags = news_flags | (r_z > ret_z_thresh * 1.2)

        for ev_date in event_dates_map.get(sym, []):
            ev_ts = pd.to_datetime(ev_date, errors="coerce")
            if pd.isna(ev_ts):
                continue
            if ev_ts.tzinfo is not None:
                ev_ts = ev_ts.tz_convert(None)
            ev_ts = ev_ts.normalize()
            window_mask = (norm_index >= (ev_ts - pd.Timedelta(days=event_pre_days))) & (
                norm_index <= (ev_ts + pd.Timedelta(days=event_post_days))
            )
            event_flags = event_flags | pd.Series(window_mask, index=prices.index)

    df["max_leg_ret_z"] = pd.concat(r_zs, axis=1).max(axis=1)
    df["min_leg_vol_ratio"] = pd.concat(v_ratios, axis=1).min(axis=1)
    df["max_leg_vol_ratio"] = pd.concat(v_ratios, axis=1).max(axis=1)
    df["uses_ohlc_proxy"] = any_ohlc_proxy
    df["news_shock"] = news_flags
    df["low_liquidity"] = low_liq_flags
    df["event_window"] = event_flags
    df["micro_shock"] = df["news_shock"] | df["low_liquidity"] | df["event_window"]
    df["any_shock"] = df["macro_shock"] | df["micro_shock"]
    return df


def fit_ml_shock_and_signal_quality(
    prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    kf_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    shock_df: pd.DataFrame,
    horizon: int = 5,
    min_train_samples: int = 120,
    retrain_step: int = 60,
    candidate_z_thresh: float = 1.25,
    n_estimators: int = 40,
) -> pd.DataFrame:
    idx = prices.index
    z = kf_df["kalman_zscore"].reindex(idx).fillna(0.0)
    spread = kf_df["kalman_spread"].reindex(idx).ffill().fillna(0.0)
    beta = kf_df["hedge_beta"].reindex(idx).ffill().fillna(1.0)
    hv_prob = regime_df["high_vol_prob"].reindex(idx).ffill().fillna(0.0)

    ret_y = prices[leg_y].pct_change().fillna(0.0)
    ret_x = prices[leg_x].pct_change().fillna(0.0)
    beta_prev = beta.shift(1).fillna(1.0)
    pair_ret = (ret_y - beta_prev * ret_x) / (1.0 + beta_prev.abs())

    feat = pd.DataFrame(index=idx)
    feat["abs_z"] = z.abs()
    feat["z_signed"] = z
    feat["z_vel_1d"] = z.diff(1).fillna(0.0)
    feat["z_vel_3d"] = z.diff(3).fillna(0.0)
    feat["spread_vol_10d"] = spread.diff().rolling(10, min_periods=3).std().fillna(0.0)
    feat["spread_vol_30d"] = spread.diff().rolling(30, min_periods=5).std().fillna(0.0)
    feat["beta_drift_5d"] = beta.diff(5).abs().fillna(0.0)
    feat["hv_prob"] = hv_prob
    feat["macro_z"] = shock_df["macro_z"].reindex(idx).fillna(0.0)
    feat["max_leg_ret_z"] = shock_df["max_leg_ret_z"].reindex(idx).fillna(0.0)
    feat["min_leg_vol_ratio"] = shock_df["min_leg_vol_ratio"].reindex(idx).fillna(1.0)
    feat["max_leg_vol_ratio"] = shock_df["max_leg_vol_ratio"].reindex(idx).fillna(1.0)
    feat = feat.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    if "macro_shock" in shock_df.columns and "news_shock" in shock_df.columns:
        shock_target_src = (
            shock_df["macro_shock"].reindex(idx).fillna(False).astype(bool)
            | shock_df["news_shock"].reindex(idx).fillna(False).astype(bool)
        )
    else:
        shock_target_src = shock_df["any_shock"].reindex(idx).fillna(False).astype(bool)

    future_shock = (
        shock_target_src
        .rolling(horizon, min_periods=1)
        .max()
        .shift(-horizon)
        .fillna(0.0)
    )
    future_extreme_z = (
        (z.abs() > 3.5)
        .rolling(horizon, min_periods=1)
        .max()
        .shift(-horizon)
        .fillna(0.0)
    )
    y_shock = ((future_shock > 0) | (future_extreme_z > 0)).astype(int)

    signal_dir = np.where(z > 0, -1.0, 1.0)
    fwd_cum_pair_ret = pair_ret.rolling(horizon, min_periods=1).sum().shift(-horizon).fillna(0.0)
    directional_pnl = signal_dir * fwd_cum_pair_ret
    y_quality = (directional_pnl > 0.002).astype(int)

    n = len(idx)
    ml_shock_prob = np.full(n, np.nan, dtype=float)
    ml_quality_prob = np.full(n, np.nan, dtype=float)

    clf_shock = None
    clf_qual = None
    x_mat = feat.to_numpy(dtype=float)
    abs_z_arr = feat["abs_z"].to_numpy(dtype=float)
    ys_arr = y_shock.to_numpy(dtype=int)
    yq_arr = y_quality.to_numpy(dtype=int)

    for block_start in range(min_train_samples, n, retrain_step):
        block_end = min(block_start + retrain_step, n)
        train_end = block_start - horizon
        if train_end < 60:
            continue

        x_tr = x_mat[:train_end]
        ys_tr = ys_arr[:train_end]
        yq_tr = yq_arr[:train_end]
        az_tr = abs_z_arr[:train_end]

        if len(np.unique(ys_tr)) > 1:
            clf_shock = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=1
            )
            clf_shock.fit(x_tr, ys_tr)
            ml_shock_prob[block_start:block_end] = clf_shock.predict_proba(x_mat[block_start:block_end])[:, 1]
        else:
            ml_shock_prob[block_start:block_end] = float(np.mean(ys_tr))

        # True meta-labeling: train signal-quality classifier on stretched-spread candidate events
        cand_mask = az_tr >= candidate_z_thresh
        if int(cand_mask.sum()) >= 25:
            if len(np.unique(yq_tr[cand_mask])) > 1:
                clf_qual = RandomForestClassifier(
                    n_estimators=n_estimators, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=1
                )
                clf_qual.fit(x_tr[cand_mask], yq_tr[cand_mask])
                ml_quality_prob[block_start:block_end] = clf_qual.predict_proba(x_mat[block_start:block_end])[:, 1]
            else:
                ml_quality_prob[block_start:block_end] = float(np.mean(yq_tr[cand_mask]))
        else:
            q60 = float(np.quantile(az_tr, 0.60))
            top_mask = az_tr >= q60
            if int(top_mask.sum()) >= 20:
                if len(np.unique(yq_tr[top_mask])) > 1:
                    clf_qual = RandomForestClassifier(
                        n_estimators=n_estimators, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=1
                    )
                    clf_qual.fit(x_tr[top_mask], yq_tr[top_mask])
                    ml_quality_prob[block_start:block_end] = clf_qual.predict_proba(x_mat[block_start:block_end])[:, 1]
                else:
                    ml_quality_prob[block_start:block_end] = float(np.mean(yq_tr[top_mask]))
            elif clf_qual is not None:
                ml_quality_prob[block_start:block_end] = clf_qual.predict_proba(x_mat[block_start:block_end])[:, 1]

    out = pd.DataFrame(index=idx)
    out["ml_shock_prob"] = ml_shock_prob
    out["ml_quality_prob"] = ml_quality_prob
    out.attrs["feature_names"] = list(feat.columns)
    out.attrs["shock_importances"] = clf_shock.feature_importances_.tolist() if clf_shock is not None else None
    out.attrs["quality_importances"] = clf_qual.feature_importances_.tolist() if clf_qual is not None else None

    if len(feat) > 0:
        f_mean = feat.mean()
        f_std = feat.std().replace(0.0, np.nan)
        latest_z = ((feat.iloc[-1] - f_mean) / f_std).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        out.attrs["latest_features"] = feat.iloc[-1].to_dict()
        out.attrs["latest_feature_z"] = latest_z.to_dict()
    else:
        out.attrs["latest_features"] = {}
        out.attrs["latest_feature_z"] = {}
    return out


def run_full_backtest(
    prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    kf_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    shock_df: pd.DataFrame,
    ml_df: pd.DataFrame | None = None,
    eval_start: pd.Timestamp | None = None,
    z_entry: float = 2.2,
    z_exit: float = 0.25,
    z_stop: float = 3.8,
    max_high_vol_prob: float = 0.45,
    max_ml_shock_prob: float = 0.60,
    min_ml_quality_prob: float = 0.48,
    use_ml_gate: bool = True,
    cvar_alpha: float = 0.05,
    cvar_limit: float = 0.025,
    use_cvar_scaling: bool = True,
    fee_bps: float = 10.0,
    execution_lag: int = 0,
) -> dict:
    clean_prices = prices[[leg_y, leg_x]].where(prices[[leg_y, leg_x]] > 0)
    ret_y = clean_prices[leg_y].pct_change().fillna(0.0)
    ret_x = clean_prices[leg_x].pct_change().fillna(0.0)

    df = pd.DataFrame(index=prices.index)
    df["z"] = kf_df["kalman_zscore"].reindex(prices.index)
    df["beta"] = kf_df["hedge_beta"].reindex(prices.index).ffill().fillna(1.0)
    df["high_vol_prob"] = regime_df["high_vol_prob"].reindex(prices.index).ffill().fillna(0.0)
    df["macro_shock"] = shock_df["macro_shock"].reindex(prices.index).fillna(False).astype(bool)
    df["micro_shock"] = shock_df["micro_shock"].reindex(prices.index).fillna(False).astype(bool)
    df["any_shock"] = shock_df["any_shock"].reindex(prices.index).fillna(False).astype(bool)

    if ml_df is not None:
        df["ml_shock_prob"] = ml_df["ml_shock_prob"].reindex(prices.index)
        df["ml_quality_prob"] = ml_df["ml_quality_prob"].reindex(prices.index)
    else:
        df["ml_shock_prob"] = 0.0
        df["ml_quality_prob"] = 1.0

    def simulate_positions(use_shock_filter: bool, enable_ml: bool) -> tuple[pd.Series, pd.Series]:
        positions = []
        stopped_flags = []
        pos = 0
        stopped_out = False
        for z, hv_prob, is_shock, ml_shk, ml_qual in zip(
            df["z"],
            df["high_vol_prob"],
            df["any_shock"],
            df["ml_shock_prob"],
            df["ml_quality_prob"],
        ):
            ml_shock_hit = enable_ml and (not np.isnan(ml_shk)) and (ml_shk > max_ml_shock_prob)
            if np.isnan(z):
                pos = 0
            elif abs(z) > z_stop:
                pos = 0
                stopped_out = True
            else:
                if stopped_out and abs(z) <= z_exit:
                    stopped_out = False

                if hv_prob > max_high_vol_prob:
                    pos = 0
                elif use_shock_filter and is_shock:
                    pos = 0
                elif ml_shock_hit:
                    pos = 0
                elif pos == 0:
                    qual_ok = (not enable_ml) or np.isnan(ml_qual) or (ml_qual >= min_ml_quality_prob)
                    if (not stopped_out) and qual_ok and z > z_entry:
                        pos = -1
                    elif (not stopped_out) and qual_ok and z < -z_entry:
                        pos = 1
                elif pos == -1 and z <= z_exit:
                    pos = 0
                elif pos == 1 and z >= -z_exit:
                    pos = 0
            positions.append(pos)
            stopped_flags.append(stopped_out)
        return (
            pd.Series(positions, index=df.index, dtype=float),
            pd.Series(stopped_flags, index=df.index, dtype=bool),
        )

    df["raw_pos_base"], df["stopped_out_base"] = simulate_positions(use_shock_filter=False, enable_ml=False)
    df["raw_pos_filtered"], df["stopped_out_filtered"] = simulate_positions(use_shock_filter=True, enable_ml=use_ml_gate)

    eff_shift = 1 + max(0, int(execution_lag))
    beta_prev = df["beta"].shift(eff_shift).fillna(1.0)
    gross_exposure = 1.0 + beta_prev.abs()
    pair_gross_ret = (ret_y - beta_prev * ret_x) / gross_exposure
    base_unit_ret = df["raw_pos_base"].shift(eff_shift).fillna(0.0) * pair_gross_ret

    def _rolling_tail_loss(s: np.ndarray) -> float:
        if len(s) == 0:
            return np.nan
        tail = s[s <= np.quantile(s, cvar_alpha)]
        return max(0.0, float(-tail.mean())) if len(tail) > 0 else 0.0

    rolling_cvar = base_unit_ret.rolling(60, min_periods=20).apply(_rolling_tail_loss, raw=True)
    df["rolling_cvar"] = rolling_cvar.fillna(cvar_limit)
    if use_cvar_scaling:
        df["pos_scale"] = np.clip(cvar_limit / df["rolling_cvar"].replace(0.0, np.nan), 0.1, 1.0).fillna(1.0)
    else:
        df["pos_scale"] = 1.0

    if eval_start is not None:
        eval_mask = df.index >= eval_start
        if int(eval_mask.sum()) < 5:
            eval_mask = pd.Series(True, index=df.index)
    else:
        eval_mask = pd.Series(True, index=df.index)

    def evaluate_stream(raw_pos_col: str) -> tuple[pd.Series, pd.Series, dict]:
        scaled = df[raw_pos_col] * df["pos_scale"]
        held_pos = scaled.shift(eff_shift).fillna(0.0)

        w_y = held_pos / gross_exposure
        w_x = -held_pos * beta_prev / gross_exposure
        turnover = w_y.diff().abs().fillna(w_y.abs()) + w_x.diff().abs().fillna(w_x.abs())
        costs = turnover * (fee_bps / 10000.0)
        strat_ret = held_pos * pair_gross_ret - costs

        eval_ret = strat_ret.loc[eval_mask]
        eval_cum = (1.0 + eval_ret).cumprod() - 1.0
        cum_ret = pd.Series(np.nan, index=df.index, dtype=float)
        cum_ret.loc[eval_mask] = eval_cum

        var_95 = float(np.quantile(eval_ret, cvar_alpha))
        tail_losses = eval_ret[eval_ret <= var_95]
        cvar_95 = max(0.0, float(-tail_losses.mean())) if len(tail_losses) > 0 else 0.0
        sharpe = float((eval_ret.mean() / eval_ret.std()) * np.sqrt(252)) if eval_ret.std() > 0 else 0.0
        cum_curve = 1.0 + eval_cum
        max_dd = float(((cum_curve / cum_curve.cummax()) - 1.0).min())
        total_ret = float(eval_cum.iloc[-1])
        n_eval = max(len(eval_ret), 1)
        ann_ret = float((1.0 + total_ret) ** (252.0 / n_eval) - 1.0) if (1.0 + total_ret) > 0 else -1.0
        calmar = float(ann_ret / abs(max_dd)) if max_dd < -1e-9 else 0.0

        raw_eval = df[raw_pos_col].loc[eval_mask]
        prev_raw_eval = df[raw_pos_col].shift(1).fillna(0.0).loc[eval_mask]
        n_trades = int(((prev_raw_eval == 0) & (raw_eval != 0)).sum())

        metrics = {
            "total_return": total_ret,
            "sharpe": sharpe,
            "calmar": calmar,
            "max_dd": max_dd,
            "cvar_95": cvar_95,
            "n_trades": n_trades,
        }
        return strat_ret, cum_ret, metrics

    df["ret_base"], df["cum_base"], base_metrics = evaluate_stream("raw_pos_base")
    df["ret_filtered"], df["cum_filtered"], filt_metrics = evaluate_stream("raw_pos_filtered")

    ml_blocked_days = (
        int((df.loc[eval_mask, "ml_shock_prob"] > max_ml_shock_prob).fillna(False).sum()) if use_ml_gate else 0
    )

    return {
        "backtest_df": df,
        "base": base_metrics,
        "filtered": filt_metrics,
        "eval_start": eval_start,
        "macro_shock_days": int(df.loc[eval_mask, "macro_shock"].sum()),
        "micro_shock_days": int(df.loc[eval_mask, "micro_shock"].sum()),
        "ml_blocked_days": ml_blocked_days,
    }


def plot_comparison(
    kf_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    title_prefix: str,
    z_entry: float = 2.2,
    oos_start: pd.Timestamp | None = None,
):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(kf_df.index, kf_df["kalman_zscore"], label="Kalman Z-Score")
    axes[0].axhline(0, linestyle="--", alpha=0.5)
    axes[0].axhline(z_entry, linestyle="--", label=f"Entry (+{z_entry})")
    axes[0].axhline(-z_entry, linestyle="--", label=f"Entry (-{z_entry})")
    if oos_start is not None:
        axes[0].axvline(oos_start, color="black", linestyle=":", alpha=0.7, label="Out-of-Sample Start")
    axes[0].set_title(f"{title_prefix} - Kalman Z-Score, ML Probabilities & Filtered Return")
    axes[0].legend(loc="upper left")

    if "ml_shock_prob" in bt_df.columns and "ml_quality_prob" in bt_df.columns:
        axes[1].plot(bt_df.index, bt_df["ml_shock_prob"], color="crimson", alpha=0.85, label="ML Shock/Break Prob")
        axes[1].plot(bt_df.index, bt_df["ml_quality_prob"], color="seagreen", alpha=0.85, label="ML Signal Quality (Meta-Label)")
        axes[1].axhline(0.5, linestyle=":", alpha=0.5)
        if oos_start is not None:
            axes[1].axvline(oos_start, color="black", linestyle=":", alpha=0.7)
        axes[1].set_ylabel("ML Probability")
        axes[1].legend(loc="upper left")

    axes[2].plot(bt_df.index, bt_df["cum_base"] * 100.0, linestyle="--", alpha=0.75, label="Base: Kalman + Markov + CVaR (%)")
    axes[2].plot(bt_df.index, bt_df["cum_filtered"] * 100.0, label="Full: + Macro/Micro Shocks + ML Gate (%)")
    axes[2].axhline(0, linestyle="--", alpha=0.5)
    if oos_start is not None:
        axes[2].axvline(oos_start, color="black", linestyle=":", alpha=0.7, label="Out-of-Sample Start")
    axes[2].set_ylabel("OOS Cumulative Return (%)")
    axes[2].legend(loc="upper left")

    plt.tight_layout()
    return fig


def _compute_stream_metrics(strat_ret: pd.Series, eval_mask: pd.Series, cvar_alpha: float = 0.05) -> tuple[pd.Series, dict]:
    eval_ret = strat_ret.loc[eval_mask]
    eval_cum = (1.0 + eval_ret).cumprod() - 1.0
    cum_full = pd.Series(np.nan, index=strat_ret.index, dtype=float)
    cum_full.loc[eval_mask] = eval_cum

    var_95 = float(np.quantile(eval_ret, cvar_alpha))
    tail_losses = eval_ret[eval_ret <= var_95]
    cvar_95 = max(0.0, float(-tail_losses.mean())) if len(tail_losses) > 0 else 0.0
    sharpe = float((eval_ret.mean() / eval_ret.std()) * np.sqrt(252)) if eval_ret.std() > 0 else 0.0
    cum_curve = 1.0 + eval_cum
    max_dd = float(((cum_curve / cum_curve.cummax()) - 1.0).min())
    total_ret = float(eval_cum.iloc[-1])
    n_eval = max(len(eval_ret), 1)
    ann_ret = float((1.0 + total_ret) ** (252.0 / n_eval) - 1.0) if (1.0 + total_ret) > 0 else -1.0
    calmar = float(ann_ret / abs(max_dd)) if max_dd < -1e-9 else 0.0

    return cum_full, {
        "total_return": total_ret,
        "sharpe": sharpe,
        "calmar": calmar,
        "max_dd": max_dd,
        "cvar_95": cvar_95,
    }


def run_ablation_study(
    prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    kf_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    shock_df: pd.DataFrame,
    ml_df: pd.DataFrame | None = None,
    eval_start: pd.Timestamp | None = None,
    z_entry: float = 2.2,
    z_exit: float = 0.25,
    z_stop: float = 3.8,
    max_high_vol_prob: float = 0.45,
    max_ml_shock_prob: float = 0.60,
    min_ml_quality_prob: float = 0.48,
    use_ml_gate: bool = True,
    cvar_limit: float = 0.025,
    fee_bps: float = 10.0,
    z_window: int = 60,
    lang: str = "EN",
    execution_lag: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_p = prices[[leg_y, leg_x]].where(prices[[leg_y, leg_x]] > 0).dropna()
    log_y = np.log(clean_p[leg_y])
    log_x = np.log(clean_p[leg_x])

    if eval_start is not None and int((clean_p.index < eval_start).sum()) >= 30:
        train_idx = clean_p.index[clean_p.index < eval_start]
    else:
        split = max(30, len(clean_p) // 2)
        train_idx = clean_p.index[:split]

    ols = sm.OLS(log_y.loc[train_idx], sm.add_constant(log_x.loc[train_idx])).fit()
    ols_alpha = float(ols.params.iloc[0])
    ols_beta = float(ols.params.iloc[1])
    ols_spread = (log_y - (ols_alpha + ols_beta * log_x)).reindex(prices.index)
    rm = ols_spread.rolling(window=z_window, min_periods=20).mean()
    rs = ols_spread.rolling(window=z_window, min_periods=20).std().replace(0.0, np.nan)

    ols_kf_df = pd.DataFrame(index=prices.index)
    ols_kf_df["kalman_spread"] = ols_spread
    ols_kf_df["hedge_beta"] = ols_beta
    ols_kf_df["kalman_zscore"] = (ols_spread - rm) / rs

    ml_enabled = bool(use_ml_gate) and (ml_df is not None)
    eff_ml_df = ml_df if ml_enabled else None

    if lang == "TR":
        stage5_lbl = "5. + Meta-Label ML + CVaR (Tam)" if ml_enabled else "5. + CVaR Ölçekleme (ML Kapalı)"
        stages = [
            ("1. Statik OLS (Baz)", ols_kf_df, 1.01, None, False, False, "base"),
            ("2. + Kalman Dinamik Hedge", kf_df, 1.01, None, False, False, "base"),
            ("3. + Walk-Forward Markov Rejim", kf_df, max_high_vol_prob, None, False, False, "base"),
            ("4. + Makro/Mikro Şok Filtresi", kf_df, max_high_vol_prob, None, False, False, "filtered"),
            (stage5_lbl, kf_df, max_high_vol_prob, eff_ml_df, ml_enabled, True, "filtered"),
        ]
    else:
        stage5_lbl = "5. + Meta-Label ML + CVaR (Full)" if ml_enabled else "5. + CVaR Scaling (ML Off)"
        stages = [
            ("1. Static OLS (Baseline)", ols_kf_df, 1.01, None, False, False, "base"),
            ("2. + Kalman Dynamic Hedge", kf_df, 1.01, None, False, False, "base"),
            ("3. + Walk-Forward Markov Regime", kf_df, max_high_vol_prob, None, False, False, "base"),
            ("4. + Macro/Micro Shock Filter", kf_df, max_high_vol_prob, None, False, False, "filtered"),
            (stage5_lbl, kf_df, max_high_vol_prob, eff_ml_df, ml_enabled, True, "filtered"),
        ]

    rows = []
    curves = {}
    for label, use_kf, hv_cap, use_ml_df, use_ml, use_cvar, stream in stages:
        bt = run_full_backtest(
            prices,
            leg_y,
            leg_x,
            use_kf,
            regime_df,
            shock_df,
            ml_df=use_ml_df,
            eval_start=eval_start,
            z_entry=z_entry,
            z_exit=z_exit,
            z_stop=z_stop,
            max_high_vol_prob=hv_cap,
            max_ml_shock_prob=max_ml_shock_prob,
            min_ml_quality_prob=min_ml_quality_prob,
            use_ml_gate=use_ml,
            cvar_limit=cvar_limit,
            use_cvar_scaling=use_cvar,
            fee_bps=fee_bps,
            execution_lag=execution_lag,
        )
        m = bt[stream]
        cum_col = "cum_base" if stream == "base" else "cum_filtered"
        curves[label] = bt["backtest_df"][cum_col]
        rows.append({
            "Stage": label,
            "OOS_Ret_%": round(m["total_return"] * 100, 2),
            "Sharpe": round(m["sharpe"], 2),
            "Calmar": round(m["calmar"], 2),
            "MaxDD_%": round(m["max_dd"] * 100, 2),
            "CVaR95_%": round(m["cvar_95"] * 100, 3),
            "Trades": m["n_trades"],
        })

    return pd.DataFrame(rows), pd.DataFrame(curves, index=prices.index)


def plot_ablation_curves(curves_df: pd.DataFrame, pair_label: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    styles = [
        ("gray", ":"),
        ("tab:blue", "--"),
        ("tab:orange", "-."),
        ("tab:purple", "-"),
        ("seagreen", "-"),
    ]
    for idx, col in enumerate(curves_df.columns):
        color, ls = styles[idx % len(styles)]
        lw = 2.6 if idx == len(curves_df.columns) - 1 else 1.5
        ax.plot(curves_df.index, curves_df[col] * 100.0, label=col, color=color, linestyle=ls, linewidth=lw)
    ax.axhline(0, linestyle="--", color="black", alpha=0.4)
    ax.set_title(f"{pair_label} — OOS Ablation Study (Katman Katman Katkı)")
    ax.set_ylabel("OOS Cumulative Return (%)")
    ax.legend(loc="best")
    plt.tight_layout()
    return fig


def build_ml_explanation(ml_df: pd.DataFrame, lang: str = "EN") -> pd.DataFrame:
    feature_names = ml_df.attrs.get("feature_names") or []
    if not feature_names:
        return pd.DataFrame()

    display_map = FEATURE_DISPLAY_NAMES_TR if lang == "TR" else FEATURE_DISPLAY_NAMES
    shock_imps = ml_df.attrs.get("shock_importances")
    qual_imps = ml_df.attrs.get("quality_importances")
    latest_vals = ml_df.attrs.get("latest_features") or {}
    latest_z = ml_df.attrs.get("latest_feature_z") or {}

    rows = []
    for i, key in enumerate(feature_names):
        s_imp = float(shock_imps[i]) if shock_imps is not None and i < len(shock_imps) else 0.0
        q_imp = float(qual_imps[i]) if qual_imps is not None and i < len(qual_imps) else 0.0
        val = float(latest_vals.get(key, 0.0))
        z_v = float(latest_z.get(key, 0.0))
        driver_score = max(s_imp, q_imp) * abs(z_v) * 100.0
        rows.append({
            "Feature_Key": key,
            "Feature": display_map.get(key, key),
            "Shock_Imp_%": round(s_imp * 100.0, 2),
            "Quality_Imp_%": round(q_imp * 100.0, 2),
            "Latest_Value": round(val, 4),
            "Latest_ZScore": round(z_v, 2),
            "Active_Driver_Score": round(driver_score, 2),
        })

    return pd.DataFrame(rows).sort_values(by="Quality_Imp_%", ascending=False).reset_index(drop=True)


def plot_xai_importances(xai_df: pd.DataFrame, pair_label: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    s_df = xai_df.sort_values(by="Shock_Imp_%", ascending=True)
    axes[0].barh(s_df["Feature"], s_df["Shock_Imp_%"], color="crimson", alpha=0.85)
    axes[0].set_title(f"{pair_label}\nML Shock/Break Model — Feature Importance (%)")
    axes[0].set_xlabel("Importance (%)")

    q_df = xai_df.sort_values(by="Quality_Imp_%", ascending=True)
    axes[1].barh(q_df["Feature"], q_df["Quality_Imp_%"], color="seagreen", alpha=0.85)
    axes[1].set_title(f"{pair_label}\nML Signal Quality (Meta-Label) — Feature Importance (%)")
    axes[1].set_xlabel("Importance (%)")

    plt.tight_layout()
    return fig


def build_multi_pair_portfolio(
    pair_returns_map: dict[str, pd.Series],
    eval_start: pd.Timestamp | None = None,
    cvar_alpha: float = 0.05,
    vol_floor: float = 0.002,
) -> dict:
    if not pair_returns_map:
        return {"empty": True}

    ret_df = pd.DataFrame(pair_returns_map).sort_index().fillna(0.0)
    if ret_df.empty:
        return {"empty": True}

    k = ret_df.shape[1]
    w_ew = pd.DataFrame(1.0 / k, index=ret_df.index, columns=ret_df.columns)

    # Strictly causal Inverse-Vol Risk Parity weights shifted by 1 bar
    vol_prev = ret_df.rolling(60, min_periods=20).std().shift(1)
    eff_vol = vol_prev.clip(lower=vol_floor)
    inv_vol = 1.0 / eff_vol
    row_sum = inv_vol.sum(axis=1)
    w_rp = inv_vol.div(row_sum.replace(0.0, np.nan), axis=0)
    bad_rows = w_rp.isna().any(axis=1)
    w_rp.loc[bad_rows] = 1.0 / k
    w_rp = w_rp.div(w_rp.sum(axis=1), axis=0)

    port_ew = (w_ew * ret_df).sum(axis=1)
    port_rp = (w_rp * ret_df).sum(axis=1)

    if eval_start is not None:
        eval_mask = ret_df.index >= eval_start
        if int(eval_mask.sum()) < 5:
            eval_mask = pd.Series(True, index=ret_df.index)
    else:
        eval_mask = pd.Series(True, index=ret_df.index)

    cum_ew, ew_metrics = _compute_stream_metrics(port_ew, eval_mask, cvar_alpha=cvar_alpha)
    cum_rp, rp_metrics = _compute_stream_metrics(port_rp, eval_mask, cvar_alpha=cvar_alpha)

    pair_cum_df = pd.DataFrame(np.nan, index=ret_df.index, columns=ret_df.columns, dtype=float)
    for col in ret_df.columns:
        pair_cum_df.loc[eval_mask, col] = (1.0 + ret_df.loc[eval_mask, col]).cumprod() - 1.0

    corr_matrix = ret_df.loc[eval_mask].corr().fillna(0.0)
    for diag_i in range(k):
        corr_matrix.iloc[diag_i, diag_i] = 1.0
    if k >= 2:
        tri_idx = np.triu_indices(k, k=1)
        avg_corr = float(corr_matrix.to_numpy()[tri_idx].mean())
    else:
        avg_corr = 0.0

    return {
        "empty": False,
        "equal_weight": ew_metrics,
        "risk_parity": rp_metrics,
        "weights_rp": w_rp,
        "cum_ew": cum_ew,
        "cum_rp": cum_rp,
        "pair_cum_df": pair_cum_df,
        "port_ew_ret": port_ew,
        "port_rp_ret": port_rp,
        "corr_matrix": corr_matrix,
        "avg_pairwise_corr": avg_corr,
        "n_pairs": k,
    }


def plot_portfolio_summary(portfolio_res: dict, market_label: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    pair_cum_df = portfolio_res["pair_cum_df"]
    for col in pair_cum_df.columns:
        axes[0].plot(pair_cum_df.index, pair_cum_df[col] * 100.0, color="gray", alpha=0.35, linewidth=1.0)
    axes[0].plot(
        portfolio_res["cum_ew"].index,
        portfolio_res["cum_ew"] * 100.0,
        linestyle="--",
        color="navy",
        linewidth=2.0,
        label="Equal-Weight Portfolio",
    )
    axes[0].plot(
        portfolio_res["cum_rp"].index,
        portfolio_res["cum_rp"] * 100.0,
        color="seagreen",
        linewidth=2.5,
        label="Inverse-Vol Risk Parity Portfolio",
    )
    axes[0].axhline(0, linestyle="--", color="black", alpha=0.4)
    axes[0].set_title(f"{market_label} — Multi-Pair OOS Portfolio Curves")
    axes[0].set_ylabel("OOS Cumulative Return (%)")
    axes[0].legend(loc="best")

    corr = portfolio_res["corr_matrix"]
    im = axes[1].imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = corr.columns.tolist()
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes[1].set_yticklabels(labels, fontsize=8)
    for r in range(len(labels)):
        for c in range(len(labels)):
            axes[1].text(c, r, f"{corr.iloc[r, c]:.2f}", ha="center", va="center", color="black", fontsize=8)
    axes[1].set_title(f"{market_label} — OOS Return Correlation (Avg: {portfolio_res['avg_pairwise_corr']:.2f})")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig


CRISIS_WINDOWS = [
    ("2023-03-01", "2023-04-30", "2023 ABD Bankacılık Stresi (SVB)", "2023 US Banking Stress (SVB)"),
    ("2023-05-01", "2023-07-31", "2023 Seçim & Kur Volatilitesi", "2023 Election & FX Volatility"),
    ("2024-07-15", "2024-09-15", "Ağustos 2024 Yen Carry Şoku", "Aug 2024 Yen Carry Unwind"),
    ("2025-03-01", "2025-05-15", "2025 Küresel Tarife / VIX Şoku", "2025 Global Tariff / VIX Shock"),
]


def run_async_close_robustness_check(
    prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    kf_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    shock_df: pd.DataFrame,
    ml_df: pd.DataFrame | None = None,
    eval_start: pd.Timestamp | None = None,
    z_entry: float = 2.2,
    z_exit: float = 0.25,
    z_stop: float = 3.8,
    max_high_vol_prob: float = 0.45,
    max_ml_shock_prob: float = 0.60,
    min_ml_quality_prob: float = 0.48,
    use_ml_gate: bool = True,
    cvar_limit: float = 0.025,
    fee_bps: float = 10.0,
    lang: str = "TR",
) -> pd.DataFrame:
    """Compare T+1 daily, T+2 (1-day lagged) daily, and weekly (W-FRI) execution to test asynchronous close effects."""
    tr = lang == "TR"
    rows = []

    for lag_val, lbl in [
        (0, "1. Günlük Standart (T+1)" if tr else "1. Daily Standard (T+1)"),
        (1, "2. Günlük +1G Gecikmeli (T+2, Asenkron Koruma)" if tr else "2. Daily +1D Lagged (T+2, Async Guard)"),
    ]:
        bt = run_full_backtest(
            prices,
            leg_y,
            leg_x,
            kf_df,
            regime_df,
            shock_df,
            ml_df=ml_df,
            eval_start=eval_start,
            z_entry=z_entry,
            z_exit=z_exit,
            z_stop=z_stop,
            max_high_vol_prob=max_high_vol_prob,
            max_ml_shock_prob=max_ml_shock_prob,
            min_ml_quality_prob=min_ml_quality_prob,
            use_ml_gate=use_ml_gate,
            cvar_limit=cvar_limit,
            fee_bps=fee_bps,
            execution_lag=lag_val,
        )
        m = bt["filtered"]
        rows.append({
            "Mode": lbl,
            "OOS_Ret_%": round(m["total_return"] * 100.0, 2),
            "Sharpe": round(m["sharpe"], 2),
            "Calmar": round(m["calmar"], 2),
            "MaxDD_%": round(m["max_dd"] * 100.0, 2),
            "Trades": int(m["n_trades"]),
        })

    clean_p = prices[[leg_y, leg_x]].where(prices[[leg_y, leg_x]] > 0).dropna()
    wk_p = clean_p.resample("W-FRI").last().dropna()
    if len(wk_p) >= 35:
        wk_kf = fit_kalman_hedge(np.log(wk_p[leg_y]), np.log(wk_p[leg_x]), z_window=20)
        wk_reg = pd.DataFrame(
            {"high_vol_prob": regime_df["high_vol_prob"].resample("W-FRI").last().reindex(wk_p.index).ffill().fillna(0.0)},
            index=wk_p.index,
        )
        wk_sh = pd.DataFrame(
            {
                "macro_shock": shock_df["macro_shock"].resample("W-FRI").max().reindex(wk_p.index).fillna(False).astype(bool),
                "micro_shock": shock_df["micro_shock"].resample("W-FRI").max().reindex(wk_p.index).fillna(False).astype(bool),
                "any_shock": shock_df["any_shock"].resample("W-FRI").max().reindex(wk_p.index).fillna(False).astype(bool),
            },
            index=wk_p.index,
        )
        wk_bt = run_full_backtest(
            wk_p,
            leg_y,
            leg_x,
            wk_kf,
            wk_reg,
            wk_sh,
            ml_df=None,
            eval_start=eval_start,
            z_entry=z_entry,
            z_exit=z_exit,
            z_stop=z_stop,
            max_high_vol_prob=max_high_vol_prob,
            use_ml_gate=False,
            cvar_limit=cvar_limit * 2.0,
            fee_bps=fee_bps,
            execution_lag=0,
        )
        # Annualize weekly Sharpe from 252-bar default inside run_full_backtest to 52 weeks/yr
        wk_eval_mask = (wk_p.index >= eval_start) if (eval_start is not None and int((wk_p.index >= eval_start).sum()) >= 5) else pd.Series(True, index=wk_p.index)
        wk_ret = wk_bt["backtest_df"]["ret_filtered"].loc[wk_eval_mask]
        wk_sharpe = float((wk_ret.mean() / wk_ret.std()) * np.sqrt(52.0)) if wk_ret.std() > 0 else 0.0
        wm = wk_bt["filtered"]
        rows.append({
            "Mode": "3. Haftalık Kapanış (W-FRI, Asenkron Koruma)" if tr else "3. Weekly Close (W-FRI, Async Guard)",
            "OOS_Ret_%": round(wm["total_return"] * 100.0, 2),
            "Sharpe": round(wk_sharpe, 2),
            "Calmar": round(wm["calmar"], 2),
            "MaxDD_%": round(wm["max_dd"] * 100.0, 2),
            "Trades": int(wm["n_trades"]),
        })

    return pd.DataFrame(rows)


def sort_backtest_table_by_formation(table_df: pd.DataFrame) -> pd.DataFrame:
    """Rank pair summary rows strictly by Formation-window diagnostics to prevent OOS selection bias."""
    if table_df is None or table_df.empty:
        return table_df
    sort_cols = [c for c in ("Hurst", "Coint_q(FDR)", "Coint_p") if c in table_df.columns]
    if not sort_cols:
        return table_df.reset_index(drop=True)
    return table_df.sort_values(
        by=sort_cols,
        ascending=[True] * len(sort_cols),
        na_position="last",
    ).reset_index(drop=True)


def evaluate_single_pair_stats(
    formation_prices: pd.DataFrame,
    leg_y: str,
    leg_x: str,
    market_label: str = "CUSTOM",
    profile_name: str = "Custom",
) -> dict:
    pos_p = formation_prices[[leg_y, leg_x]].where(formation_prices[[leg_y, leg_x]] > 0).dropna()
    log_p = np.log(pos_p).replace([np.inf, -np.inf], np.nan).dropna()
    _, p_ab, _ = coint(log_p[leg_y], log_p[leg_x])
    _, p_ba, _ = coint(log_p[leg_x], log_p[leg_y])

    p_ab_val = 1.0 if np.isnan(p_ab) else float(p_ab)
    p_ba_val = 1.0 if np.isnan(p_ba) else float(p_ba)
    if p_ab_val <= p_ba_val:
        y_opt, x_opt, raw_p = leg_y, leg_x, p_ab_val
    else:
        y_opt, x_opt, raw_p = leg_x, leg_y, p_ba_val

    p_val = _sidak_two_way_pvalue(raw_p)

    ols = sm.OLS(log_p[y_opt], sm.add_constant(log_p[x_opt])).fit()
    beta = float(ols.params.iloc[1])
    ols_spread = log_p[y_opt] - beta * log_p[x_opt]

    adf_pval, kpss_pval, half_life, hurst = _traded_spread_diagnostics(log_p[y_opt], log_p[x_opt])

    def _check_cfg(cfg: dict) -> bool:
        return bool(
            (p_val < cfg["pvalue_threshold"])
            and (float(adf_pval) < 0.05)
            and (kpss_pval >= cfg["min_kpss_pvalue"])
            and (cfg["min_half_life"] <= half_life <= cfg["max_half_life"])
            and (hurst <= cfg["max_hurst"])
        )

    passes_relaxed = _check_cfg(FILTER_PROFILES["Relaxed"])
    active_cfg = FILTER_PROFILES.get(profile_name, FILTER_PROFILES["Relaxed"])
    passes_profile = _check_cfg(active_cfg)

    return {
        "Profile": profile_name,
        "Market": market_label,
        "pair_type": describe_pair_type(y_opt, x_opt),
        "leg_y": y_opt,
        "leg_x": x_opt,
        "coint_pvalue_raw": float(raw_p),
        "coint_pvalue": float(p_val),
        "coint_qvalue": float("nan"),
        "adf_pvalue": adf_pval,
        "kpss_pvalue": kpss_pval,
        "half_life": half_life,
        "hurst": hurst,
        "ols_beta": beta,
        "ols_half_life": float(compute_half_life(ols_spread)),
        "ols_hurst": float(compute_hurst_exponent(ols_spread)),
        "passes_relaxed": passes_relaxed,
        "passes_profile": passes_profile,
        "swapped_order": bool(y_opt != leg_y),
    }


def _window_stats(ret_ser: pd.Series) -> tuple[float, float]:
    cum_curve = (1.0 + ret_ser.fillna(0.0)).cumprod()
    tot_ret = float((cum_curve.iloc[-1] - 1.0) * 100.0)
    max_dd = float(((cum_curve / cum_curve.cummax()) - 1.0).min() * 100.0)
    return tot_ret, max_dd


def run_crisis_stress_test(
    bt_df: pd.DataFrame,
    eval_start: pd.Timestamp | None = None,
    lang: str = "TR",
) -> pd.DataFrame:
    cols = [
        "Scenario", "Window", "Period", "Days",
        "Base_Ret_%", "Filt_Ret_%", "Base_MaxDD_%", "Filt_MaxDD_%",
        "DD_Saved_%", "Shock_Days", "Blocked_Days",
    ]
    if bt_df is None or bt_df.empty:
        return pd.DataFrame(columns=cols)

    idx = pd.to_datetime(bt_df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    work = bt_df.copy()
    work.index = idx

    eval_ts = None
    if eval_start is not None:
        eval_ts = pd.Timestamp(eval_start)
        if eval_ts.tzinfo is not None:
            eval_ts = eval_ts.tz_convert(None)

    def _period_tag(w_start: pd.Timestamp, w_end: pd.Timestamp) -> str:
        tr = lang == "TR"
        if eval_ts is None:
            return "Tam" if tr else "Full"
        if w_start >= eval_ts:
            return "OOS"
        if w_end < eval_ts:
            return "Eğitim" if tr else "Formation"
        return "Karma" if tr else "Mixed"

    candidates: list[tuple[str, pd.Timestamp, pd.Timestamp, pd.DataFrame]] = []

    for s_str, e_str, name_tr, name_en in CRISIS_WINDOWS:
        s_ts, e_ts = pd.Timestamp(s_str), pd.Timestamp(e_str)
        sub = work.loc[(work.index >= s_ts) & (work.index <= e_ts)]
        if len(sub) >= 10:
            label = name_tr if lang == "TR" else name_en
            candidates.append((label, sub.index[0], sub.index[-1], sub))

    # Dynamic Peak Volatility 30-day window inside OOS (or full series)
    pool = work.loc[work.index >= eval_ts] if eval_ts is not None else work
    if len(pool) >= 30:
        vol_series = pool["ret_base"].rolling(30).std()
        if vol_series.isna().all() or float(vol_series.max()) == 0.0:
            vol_series = pool["z"].diff().rolling(30).std()
        if vol_series.notna().any():
            end_pos = int(np.nanargmax(vol_series.to_numpy(dtype=float)))
            start_pos = max(0, end_pos - 29)
            sub_peak = pool.iloc[start_pos : end_pos + 1]
            peak_lbl = "En Yüksek Volatilite (30G OOS)" if lang == "TR" else "Peak Volatility (30D OOS)"
            candidates.append((peak_lbl, sub_peak.index[0], sub_peak.index[-1], sub_peak))

    rows = []
    for label, ws, we, sub in candidates:
        base_ret, base_dd = _window_stats(sub["ret_base"])
        filt_ret, filt_dd = _window_stats(sub["ret_filtered"])
        shock_days = int(sub["any_shock"].fillna(False).sum()) if "any_shock" in sub.columns else 0
        blocked_days = (
            int(((sub["raw_pos_base"] != 0) & (sub["raw_pos_filtered"] == 0)).sum())
            if "raw_pos_base" in sub.columns and "raw_pos_filtered" in sub.columns
            else 0
        )
        rows.append({
            "Scenario": label,
            "Window": f"{ws.strftime('%Y-%m-%d')} → {we.strftime('%Y-%m-%d')}",
            "Period": _period_tag(ws, we),
            "Days": int(len(sub)),
            "Base_Ret_%": round(base_ret, 2),
            "Filt_Ret_%": round(filt_ret, 2),
            "Base_MaxDD_%": round(base_dd, 2),
            "Filt_MaxDD_%": round(filt_dd, 2),
            "DD_Saved_%": round(filt_dd - base_dd, 2),
            "Shock_Days": shock_days,
            "Blocked_Days": blocked_days,
        })

    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    start_date = "2023-01-01"
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    formation_ratio = 0.50

    summary_rows = []
    best_run = None

    for m_name, cfg in MARKET_CONFIGS.items():
        prices_df, volumes_df, highs_df, lows_df, macro_ser, event_map = fetch_market_data(
            cfg["tickers"],
            macro_ticker=cfg["macro"],
            start=start_date,
            end=end_date,
            fx_normalize_to_usd=cfg["fx_normalize_to_usd"],
            macro_fallback=cfg["macro_fallback"],
        )
        split_idx = int(len(prices_df) * formation_ratio)
        if split_idx < 40 or (len(prices_df) - split_idx) < 40:
            continue
        formation_prices = prices_df.iloc[:split_idx]
        oos_start = prices_df.index[split_idx]

        for prof_name, f_cfg in FILTER_PROFILES.items():
            pairs = scan_cointegrated_pairs(
                formation_prices,
                market_label=m_name,
                profile_name=prof_name,
                pvalue_threshold=f_cfg["pvalue_threshold"],
                min_half_life=f_cfg["min_half_life"],
                max_half_life=f_cfg["max_half_life"],
                max_hurst=f_cfg["max_hurst"],
                min_kpss_pvalue=f_cfg["min_kpss_pvalue"],
                fdr_q_threshold=f_cfg["fdr_q_threshold"],
            )

            for pair in pairs:
                y_sym, x_sym = pair["leg_y"], pair["leg_x"]
                pair_prices = prices_df[[y_sym, x_sym]].where(prices_df[[y_sym, x_sym]] > 0).dropna()
                if len(pair_prices) < 60:
                    continue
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
                    macro_shock_mode=cfg["macro_shock_mode"],
                    ret_z_thresh=f_cfg["ret_z_thresh"],
                    low_liq_ratio_thresh=f_cfg["low_liq_ratio_thresh"],
                )
                ml_df = fit_ml_shock_and_signal_quality(
                    pair_prices, y_sym, x_sym, kf_df, regime_df, shock_df
                )
                bt = run_full_backtest(
                    pair_prices,
                    y_sym,
                    x_sym,
                    kf_df,
                    regime_df,
                    shock_df,
                    ml_df=ml_df,
                    eval_start=oos_start,
                    fee_bps=cfg["fee_bps"],
                )

                summary_rows.append({
                    "Profile": prof_name,
                    "Market": m_name,
                    "Type": pair["pair_type"],
                    "Pair": f"{y_sym}/{x_sym}",
                    "Coint_p": round(pair["coint_pvalue"], 4),
                    "Coint_q": round(pair["coint_qvalue"], 4),
                    "HalfLife": round(pair["half_life"], 1),
                    "Hurst": round(pair["hurst"], 3),
                    "Trades": bt["filtered"]["n_trades"],
                    "BaseRet_%": round(bt["base"]["total_return"] * 100, 2),
                    "FiltRet_%": round(bt["filtered"]["total_return"] * 100, 2),
                    "FiltSharpe": round(bt["filtered"]["sharpe"], 2),
                    "FiltMaxDD_%": round(bt["filtered"]["max_dd"] * 100, 2),
                    "CVaR95_%": round(bt["filtered"]["cvar_95"] * 100, 3),
                    "MacroShk": bt["macro_shock_days"],
                    "MicroShk": bt["micro_shock_days"],
                    "MLBlk": bt["ml_blocked_days"],
                })

                # Select representative run strictly by formation-window score (zero OOS selection bias)
                form_score = (pair["hurst"], pair["coint_qvalue"], pair["coint_pvalue"])
                if best_run is None or form_score < best_run["form_score"]:
                    best_run = {
                        "form_score": form_score,
                        "sharpe": bt["filtered"]["sharpe"],
                        "label": f"[{prof_name} | {m_name}] {y_sym} vs {x_sym}",
                        "kf_df": kf_df.dropna(),
                        "bt_df": bt["backtest_df"],
                        "oos_start": oos_start,
                    }

    if summary_rows:
        results_table = pd.DataFrame(summary_rows).sort_values(
            by=["Profile", "Hurst", "Coint_q", "Coint_p"],
            ascending=[True, True, True, True],
        )
        print("\n=== FULL OOS ML + REGIME + MACRO/MICRO SHOCK PIPELINE SUMMARY (RANKED BY FORMATION METRICS) ===")
        print(results_table.to_string(index=False))

        if best_run is not None:
            fig = plot_comparison(
                best_run["kf_df"],
                best_run["bt_df"],
                best_run["label"],
                oos_start=best_run["oos_start"],
            )
            plt.show()
    else:
        print("No pairs passed the formation-window selection filters.")