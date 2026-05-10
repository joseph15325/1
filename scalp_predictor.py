#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ═══════════════════════════════════════════════════════════════════════════════
#   SCALP PREDICTION ENGINE  -  Binance Futures Public Streams
# ═══════════════════════════════════════════════════════════════════════════════
#
#   ANALYSIS + PREDICTION + SIGNAL ONLY
#   لا توجد أوامر تداول تلقائية. لا API keys. البيانات من public WebSocket فقط.
#
#   Install:
#       pip install aiohttp websockets numpy pandas scikit-learn rich colorama joblib
#
#   Usage:
#       python scalp_predictor.py           # LIVE  (Binance Futures public streams)
#       python scalp_predictor.py --mock    # MOCK  (synthetic data, no internet)
#
#   Architecture overview:
#       1. Data layer      : WebSocket + REST snapshot  -> rolling candles + book
#       2. Feature layer   : 50+ engineered features from OHLCV + book + trades
#       3. Model layer     : Online (SGD/PA) + Ensemble (GB+RF+LR) + Rule Engine
#       4. Meta layer      : Weighted voting   -> direction, confidence, move%
#       5. Scoring layer   : Prediction * 0.5 + Technical * 0.5  -> Final Score
#       6. UI layer        : Rich Live dashboard refreshed every 0.5s
#
#   This file is intentionally monolithic. There are no local imports.
#
# ═══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import queue
import random
import signal
import statistics
import sys
import threading
import time
import traceback
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

warnings.filterwarnings("ignore")

# --- Third-party libraries -----------------------------------------------------
try:
    import numpy as np
    import pandas as pd
except Exception as exc:  # pragma: no cover
    print("[FATAL] numpy/pandas are required:", exc)
    sys.exit(2)

try:
    from sklearn.linear_model import (
        LogisticRegression,
        PassiveAggressiveClassifier,
        SGDClassifier,
    )
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        RandomForestClassifier,
        VotingClassifier,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import NotFittedError
    _SKLEARN_OK = True
except Exception as exc:  # pragma: no cover
    print("[WARN] scikit-learn not available; falling back to rule-engine only:", exc)
    _SKLEARN_OK = False

try:
    import aiohttp
    _AIOHTTP_OK = True
except Exception:
    _AIOHTTP_OK = False

try:
    import websockets
    _WEBSOCKETS_OK = True
except Exception:
    _WEBSOCKETS_OK = False

# Rich (UI)
try:
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.align import Align
    from rich.progress_bar import ProgressBar
    from rich.box import ROUNDED, SIMPLE, HEAVY, DOUBLE
    _RICH_OK = True
except Exception as exc:  # pragma: no cover
    print("[FATAL] rich is required:", exc)
    sys.exit(2)

# colorama is optional (rich covers coloring) but imported so the requirement holds.
try:
    import colorama  # noqa: F401
    colorama.init()
except Exception:
    pass

try:
    import joblib  # noqa: F401
except Exception:
    joblib = None  # type: ignore


# ═══════════════════════════════════════════════════════════════════════════════
#                             CONSTANTS / CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

APP_NAME = "SCALP PREDICTION ENGINE"
APP_VERSION = "1.0.0"

SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "DOGEUSDT", "XRPUSDT",
    "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "MATICUSDT",
    "SUIUSDT", "APTUSDT", "TONUSDT", "NEARUSDT", "FILUSDT", "INJUSDT",
    "ARBUSDT", "OPUSDT", "TIAUSDT", "SEIUSDT", "JUPUSDT", "WIFUSDT",
    "PEPEUSDT", "SHIBUSDT", "BONKUSDT", "RENDERUSDT", "ENAUSDT", "NOTUSDT",
    "FLOKIUSDT", "ETCUSDT", "TRXUSDT", "BCHUSDT", "UNIUSDT", "AAVEUSDT",
    "LDOUSDT", "STXUSDT",
]

# Binance Futures public endpoints (NO API KEYS REQUIRED)
BINANCE_WS_BASE = "wss://fstream.binance.com/stream?streams="
BINANCE_REST_KLINES = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_REST_DEPTH = "https://fapi.binance.com/fapi/v1/depth"
BINANCE_REST_PING = "https://fapi.binance.com/fapi/v1/ping"

# Rolling-window sizes
MAX_CANDLES = 400           # keep 400 closed candles per timeframe per symbol
HISTORY_BOOTSTRAP = 200     # bootstrap candles fetched on start
ORDER_BOOK_LEVELS = 20

TIMEFRAMES = ("1m", "3m", "5m", "15m")
PRIMARY_TF = "1m"

# Model thresholds
ONLINE_RETRAIN_EVERY = 50         # closed candles between online partial_fit passes
ENSEMBLE_RETRAIN_SECONDS = 1800   # 30 minutes
MIN_TRAIN_SAMPLES = 40            # lowered so models train quickly after bootstrap

# Meta-ensemble weights
META_WEIGHTS = {"online": 0.35, "ensemble": 0.45, "rules": 0.20}

# Score constants
PROGRESS_TARGET_SIGNALS = 10      # progress bar uses this denominator
STRONG_SIGNAL_SCORE = 75
PREDICTION_SCORE_WEIGHT = 0.50
TECHNICAL_SCORE_WEIGHT = 0.50

# Technical score sub-weights
TECH_WEIGHTS = {
    "structure": 0.20,
    "trend":     0.20,
    "momentum":  0.15,
    "volatility":0.15,
    "orderflow": 0.15,
    "volume":    0.10,
    "vwap":      0.05,
}

# Setup 1.5% / 1.5%
SETUP_MOVE_PCT = 1.5
SETUP_RISK_PCT = 1.5

# UI refresh cadence — 4 Hz so price flashes feel real-time
UI_REFRESH_SECONDS = 0.25
TOP_N_VISIBLE = 15

# Reconnect policy
RECONNECT_BACKOFF = [1, 2, 4, 8, 16, 30]
WS_PING_INTERVAL = 30
WS_RECV_TIMEOUT = 60

# Runtime flags (populated in main)
RUNTIME_MODE: str = "live"        # "live" | "mock"
VERBOSE_LOG: bool = False
LOG_RING: Deque[str] = deque(maxlen=300)


# ═══════════════════════════════════════════════════════════════════════════════
#                                 LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def log(level: str, *parts: Any) -> None:
    """Lightweight logger that also feeds the in-UI log panel."""
    msg = f"[{_ts()}] [{level}] " + " ".join(str(p) for p in parts)
    LOG_RING.append(msg)
    if VERBOSE_LOG:
        print(msg, file=sys.stderr)


def log_info(*parts: Any) -> None:
    log("INFO", *parts)


def log_warn(*parts: Any) -> None:
    log("WARN", *parts)


def log_err(*parts: Any) -> None:
    log("ERR ", *parts)


def log_dbg(*parts: Any) -> None:
    if VERBOSE_LOG:
        log("DBG ", *parts)


# ═══════════════════════════════════════════════════════════════════════════════
#                           NUMERIC UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def to_np(a: Sequence[float]) -> np.ndarray:
    """Safe conversion to float ndarray."""
    if isinstance(a, np.ndarray):
        return a.astype(float, copy=False)
    return np.asarray(list(a), dtype=float)


def safe_div(n: float, d: float, default: float = 0.0) -> float:
    try:
        if d == 0 or math.isnan(d) or math.isinf(d):
            return default
        v = n / d
        if math.isnan(v) or math.isinf(v):
            return default
        return float(v)
    except Exception:
        return default


def clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return float(x)


def pct(x: float) -> str:
    try:
        return f"{x:+.2f}%"
    except Exception:
        return "n/a"


def fmt_price(p: float) -> str:
    if p <= 0 or math.isnan(p) or math.isinf(p):
        return "   -   "
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 1:
        return f"{p:,.4f}"
    if p >= 0.01:
        return f"{p:.5f}"
    return f"{p:.8f}"


def zscore(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    m = float(np.mean(arr))
    s = float(np.std(arr))
    if s == 0:
        return np.zeros_like(arr)
    return (arr - m) / s


def rolling_window(a: np.ndarray, w: int) -> np.ndarray:
    """Return a 2D view of rolling windows of length w over a 1D array."""
    if w <= 0 or a.size < w:
        return np.empty((0, w))
    shape = (a.size - w + 1, w)
    strides = (a.strides[0], a.strides[0])
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


def ewma(a: np.ndarray, alpha: float) -> np.ndarray:
    """Exponentially weighted moving average, recursive, NaN-safe."""
    if a.size == 0:
        return a
    out = np.empty_like(a, dtype=float)
    out[0] = a[0]
    for i in range(1, a.size):
        v = a[i]
        if math.isnan(v):
            out[i] = out[i - 1]
        else:
            out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def nan_tail(arr: np.ndarray, default: float = 0.0) -> float:
    if arr.size == 0:
        return default
    v = arr[-1]
    if math.isnan(v) or math.isinf(v):
        return default
    return float(v)


# ═══════════════════════════════════════════════════════════════════════════════
#        26 TECHNICAL INDICATORS  (every function is independent, numpy-only)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Contract:
#   Each indicator takes numpy arrays of floats and returns numpy arrays (or a
#   tuple of arrays) aligned to the input length (left-padded with NaNs where
#   data is insufficient) so callers can always read `arr[-1]` safely.
#
# ═══════════════════════════════════════════════════════════════════════════════


def ind_sma(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[1] Simple Moving Average."""
    n = close.size
    out = np.full(n, np.nan)
    if n < period or period <= 0:
        return out
    csum = np.cumsum(close, dtype=float)
    out[period - 1] = csum[period - 1] / period
    out[period:] = (csum[period:] - csum[:-period]) / period
    return out


def ind_ema(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[2] Exponential Moving Average."""
    n = close.size
    out = np.full(n, np.nan)
    if n == 0 or period <= 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = close[0]
    for i in range(1, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    # left pad: hide first (period-1) as NaN to be conservative
    if period > 1:
        out[: period - 1] = np.nan
    return out


def ind_wma(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[3] Weighted Moving Average."""
    n = close.size
    out = np.full(n, np.nan)
    if n < period or period <= 0:
        return out
    w = np.arange(1, period + 1, dtype=float)
    denom = w.sum()
    for i in range(period - 1, n):
        window = close[i - period + 1 : i + 1]
        out[i] = float(np.dot(window, w) / denom)
    return out


def ind_dema(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[4] Double Exponential Moving Average."""
    e1 = ind_ema(close, period)
    e2 = ind_ema(np.nan_to_num(e1, nan=close[0] if close.size else 0.0), period)
    return 2.0 * e1 - e2


def ind_tema(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[5] Triple Exponential Moving Average."""
    e1 = ind_ema(close, period)
    seed = close[0] if close.size else 0.0
    e2 = ind_ema(np.nan_to_num(e1, nan=seed), period)
    e3 = ind_ema(np.nan_to_num(e2, nan=seed), period)
    return 3.0 * e1 - 3.0 * e2 + e3


def ind_hull(close: np.ndarray, period: int = 20) -> np.ndarray:
    """[6] Hull Moving Average = WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    if period < 2 or close.size < period:
        return np.full(close.size, np.nan)
    half = max(2, period // 2)
    sq = max(2, int(math.sqrt(period)))
    w_half = ind_wma(close, half)
    w_full = ind_wma(close, period)
    diff = 2.0 * w_half - w_full
    # WMA on the diff (NaN-safe: replace leading NaNs with first valid value)
    valid = ~np.isnan(diff)
    if not valid.any():
        return np.full(close.size, np.nan)
    first_valid = np.argmax(valid)
    filled = diff.copy()
    filled[:first_valid] = diff[first_valid]
    return ind_wma(filled, sq)


def ind_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """[7] Relative Strength Index (Wilder smoothing)."""
    n = close.size
    out = np.full(n, np.nan)
    if n <= period:
        return out
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = float(np.mean(gains[1 : period + 1]))
    avg_loss = float(np.mean(losses[1 : period + 1]))
    for i in range(period, n):
        if i > period:
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def ind_macd(
    close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[8] MACD line, signal line, histogram."""
    ema_fast = ind_ema(close, fast)
    ema_slow = ind_ema(close, slow)
    macd_line = ema_fast - ema_slow
    seed = close[0] if close.size else 0.0
    sig = ind_ema(np.nan_to_num(macd_line, nan=seed), signal)
    hist = macd_line - sig
    return macd_line, sig, hist


def ind_bollinger(
    close: np.ndarray, period: int = 20, k: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[9] Bollinger Bands (upper, middle, lower)."""
    n = close.size
    mid = ind_sma(close, period)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    if n < period:
        return upper, mid, lower
    for i in range(period - 1, n):
        window = close[i - period + 1 : i + 1]
        std = float(np.std(window))
        upper[i] = mid[i] + k * std
        lower[i] = mid[i] - k * std
    return upper, mid, lower


def ind_atr(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> np.ndarray:
    """[10] Average True Range (Wilder smoothing)."""
    n = close.size
    out = np.full(n, np.nan)
    if n < 2:
        return out
    prev_close = np.concatenate(([close[0]], close[:-1]))
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    if n < period:
        return out
    atr_val = float(np.mean(tr[1 : period + 1]))
    out[period] = atr_val
    for i in range(period + 1, n):
        atr_val = (atr_val * (period - 1) + tr[i]) / period
        out[i] = atr_val
    return out


def ind_vwap(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray
) -> np.ndarray:
    """[11] Running VWAP over the whole series."""
    n = close.size
    if n == 0:
        return np.array([])
    typ = (high + low + close) / 3.0
    cum_vp = np.cumsum(typ * volume)
    cum_v = np.cumsum(volume)
    out = np.where(cum_v > 0, cum_vp / np.where(cum_v == 0, 1.0, cum_v), typ)
    return out


def ind_stoch_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """[12] Stochastic RSI (0..1)."""
    rsi = ind_rsi(close, period)
    n = rsi.size
    out = np.full(n, np.nan)
    for i in range(period, n):
        window = rsi[i - period + 1 : i + 1]
        if np.isnan(window).any():
            continue
        lo = float(np.min(window))
        hi = float(np.max(window))
        if hi == lo:
            out[i] = 0.5
        else:
            out[i] = (rsi[i] - lo) / (hi - lo)
    return out


def ind_cci(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20
) -> np.ndarray:
    """[13] Commodity Channel Index."""
    n = close.size
    out = np.full(n, np.nan)
    if n < period:
        return out
    typ = (high + low + close) / 3.0
    for i in range(period - 1, n):
        window = typ[i - period + 1 : i + 1]
        sma = float(np.mean(window))
        md = float(np.mean(np.abs(window - sma)))
        if md == 0:
            out[i] = 0.0
        else:
            out[i] = (typ[i] - sma) / (0.015 * md)
    return out


def ind_williams_r(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> np.ndarray:
    """[14] Williams %R (-100..0)."""
    n = close.size
    out = np.full(n, np.nan)
    if n < period:
        return out
    for i in range(period - 1, n):
        hh = float(np.max(high[i - period + 1 : i + 1]))
        ll = float(np.min(low[i - period + 1 : i + 1]))
        if hh == ll:
            out[i] = -50.0
        else:
            out[i] = -100.0 * (hh - close[i]) / (hh - ll)
    return out


def ind_supertrend(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    period: int = 10, mult: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """[15] SuperTrend. Returns (line, direction in {-1,+1})."""
    n = close.size
    atr = ind_atr(high, low, close, period)
    upper_basic = (high + low) / 2.0 + mult * atr
    lower_basic = (high + low) / 2.0 - mult * atr
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    trend = np.zeros(n, dtype=int)
    for i in range(n):
        if i == 0 or np.isnan(atr[i]):
            upper[i] = upper_basic[i]
            lower[i] = lower_basic[i]
            trend[i] = 1
            continue
        upper[i] = (
            upper_basic[i]
            if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1])
            else upper[i - 1]
        )
        lower[i] = (
            lower_basic[i]
            if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1])
            else lower[i - 1]
        )
        if trend[i - 1] == 1 and close[i] < lower[i]:
            trend[i] = -1
        elif trend[i - 1] == -1 and close[i] > upper[i]:
            trend[i] = 1
        else:
            trend[i] = trend[i - 1] if trend[i - 1] != 0 else 1
    line = np.where(trend == 1, lower, upper)
    return line, trend


def ind_adx(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[16] ADX + +DI + -DI."""
    n = close.size
    adx = np.full(n, np.nan)
    plus_di = np.full(n, np.nan)
    minus_di = np.full(n, np.nan)
    if n < period + 2:
        return adx, plus_di, minus_di
    up = high[1:] - high[:-1]
    dn = low[:-1] - low[1:]
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    # Wilder smoothing
    atr_w = np.zeros(n - 1)
    pdm_w = np.zeros(n - 1)
    mdm_w = np.zeros(n - 1)
    atr_w[period - 1] = tr[:period].sum()
    pdm_w[period - 1] = plus_dm[:period].sum()
    mdm_w[period - 1] = minus_dm[:period].sum()
    for i in range(period, n - 1):
        atr_w[i] = atr_w[i - 1] - (atr_w[i - 1] / period) + tr[i]
        pdm_w[i] = pdm_w[i - 1] - (pdm_w[i - 1] / period) + plus_dm[i]
        mdm_w[i] = mdm_w[i - 1] - (mdm_w[i - 1] / period) + minus_dm[i]
    pdi = np.where(atr_w > 0, 100.0 * pdm_w / np.where(atr_w == 0, 1.0, atr_w), 0.0)
    mdi = np.where(atr_w > 0, 100.0 * mdm_w / np.where(atr_w == 0, 1.0, atr_w), 0.0)
    dx = np.where((pdi + mdi) > 0, 100.0 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, 1.0, (pdi + mdi)), 0.0)
    adx_core = np.full(n - 1, np.nan)
    # seed ADX after 2*period
    if n - 1 >= 2 * period:
        adx_core[2 * period - 1] = float(np.mean(dx[period - 1 : 2 * period]))
        for i in range(2 * period, n - 1):
            adx_core[i] = (adx_core[i - 1] * (period - 1) + dx[i]) / period
    # shift by 1 to align with original indexing (since we used diffs)
    adx[1:] = adx_core
    plus_di[1:] = pdi
    minus_di[1:] = mdi
    return adx, plus_di, minus_di


def ind_parabolic_sar(
    high: np.ndarray, low: np.ndarray, af_start: float = 0.02,
    af_step: float = 0.02, af_max: float = 0.2,
) -> np.ndarray:
    """[17] Parabolic SAR."""
    n = high.size
    psar = np.full(n, np.nan)
    if n < 3:
        return psar
    trend = 1  # 1 up, -1 down
    af = af_start
    ep = high[0]
    psar[0] = low[0]
    for i in range(1, n):
        prev = psar[i - 1]
        if trend == 1:
            psar[i] = prev + af * (ep - prev)
            psar[i] = min(psar[i], low[i - 1], low[max(0, i - 2)])
            if high[i] > ep:
                ep = high[i]
                af = min(af + af_step, af_max)
            if low[i] < psar[i]:
                trend = -1
                psar[i] = ep
                ep = low[i]
                af = af_start
        else:
            psar[i] = prev + af * (ep - prev)
            psar[i] = max(psar[i], high[i - 1], high[max(0, i - 2)])
            if low[i] < ep:
                ep = low[i]
                af = min(af + af_step, af_max)
            if high[i] > psar[i]:
                trend = 1
                psar[i] = ep
                ep = high[i]
                af = af_start
    return psar


def ind_obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """[18] On-Balance Volume."""
    n = close.size
    out = np.zeros(n)
    if n == 0:
        return out
    for i in range(1, n):
        if close[i] > close[i - 1]:
            out[i] = out[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            out[i] = out[i - 1] - volume[i]
        else:
            out[i] = out[i - 1]
    return out


def ind_donchian(
    high: np.ndarray, low: np.ndarray, period: int = 20
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[19] Donchian Channel (upper, mid, lower)."""
    n = high.size
    up = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    for i in range(period - 1, n):
        up[i] = float(np.max(high[i - period + 1 : i + 1]))
        lo[i] = float(np.min(low[i - period + 1 : i + 1]))
    mid = (up + lo) / 2.0
    return up, mid, lo


def ind_keltner(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    period: int = 20, mult: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[20] Keltner Channel."""
    mid = ind_ema(close, period)
    atr = ind_atr(high, low, close, period)
    up = mid + mult * atr
    lo = mid - mult * atr
    return up, mid, lo


def ind_pivots_classic(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> Dict[str, float]:
    """[21a] Classic pivot points (last full candle)."""
    if high.size == 0:
        return {"PP": 0.0, "R1": 0.0, "S1": 0.0, "R2": 0.0, "S2": 0.0}
    h, l, c = float(high[-1]), float(low[-1]), float(close[-1])
    pp = (h + l + c) / 3.0
    return {
        "PP": pp,
        "R1": 2 * pp - l, "S1": 2 * pp - h,
        "R2": pp + (h - l), "S2": pp - (h - l),
    }


def ind_pivots_fib(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> Dict[str, float]:
    """[21b] Fibonacci pivots."""
    if high.size == 0:
        return {}
    h, l, c = float(high[-1]), float(low[-1]), float(close[-1])
    pp = (h + l + c) / 3.0
    rng = h - l
    return {
        "PP": pp,
        "R1": pp + 0.382 * rng, "S1": pp - 0.382 * rng,
        "R2": pp + 0.618 * rng, "S2": pp - 0.618 * rng,
        "R3": pp + 1.000 * rng, "S3": pp - 1.000 * rng,
    }


def ind_pivots_camarilla(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> Dict[str, float]:
    """[21c] Camarilla pivots."""
    if high.size == 0:
        return {}
    h, l, c = float(high[-1]), float(low[-1]), float(close[-1])
    rng = h - l
    return {
        "H4": c + rng * 1.1 / 2,  "L4": c - rng * 1.1 / 2,
        "H3": c + rng * 1.1 / 4,  "L3": c - rng * 1.1 / 4,
        "H2": c + rng * 1.1 / 6,  "L2": c - rng * 1.1 / 6,
        "H1": c + rng * 1.1 / 12, "L1": c - rng * 1.1 / 12,
    }


def ind_roc(close: np.ndarray, period: int = 10) -> np.ndarray:
    """[22] Rate of Change."""
    n = close.size
    out = np.full(n, np.nan)
    if n <= period:
        return out
    for i in range(period, n):
        prev = close[i - period]
        if prev == 0:
            out[i] = 0.0
        else:
            out[i] = 100.0 * (close[i] - prev) / prev
    return out


def ind_momentum(close: np.ndarray, period: int = 10) -> np.ndarray:
    """[23] Momentum (simple close-diff)."""
    n = close.size
    out = np.full(n, np.nan)
    if n <= period:
        return out
    out[period:] = close[period:] - close[:-period]
    return out


def ind_ichimoku(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    tenkan: int = 9, kijun: int = 26, senkou_b: int = 52,
) -> Dict[str, np.ndarray]:
    """[24] Ichimoku Cloud (Tenkan, Kijun, Span A, Span B, Chikou)."""
    n = close.size

    def _mid(arr_h: np.ndarray, arr_l: np.ndarray, p: int) -> np.ndarray:
        out = np.full(n, np.nan)
        for i in range(p - 1, n):
            out[i] = (float(np.max(arr_h[i - p + 1 : i + 1])) +
                      float(np.min(arr_l[i - p + 1 : i + 1]))) / 2.0
        return out

    ten = _mid(high, low, tenkan)
    kij = _mid(high, low, kijun)
    span_a = (ten + kij) / 2.0
    span_b = _mid(high, low, senkou_b)
    chikou = np.concatenate((close[kijun:], np.full(kijun, np.nan)))
    return {"tenkan": ten, "kijun": kij, "span_a": span_a, "span_b": span_b, "chikou": chikou}


def ind_volume_ma(volume: np.ndarray, period: int = 20) -> np.ndarray:
    """[25] Volume Moving Average."""
    return ind_sma(volume, period)


def ind_relative_volume(volume: np.ndarray, period: int = 20) -> np.ndarray:
    """[26] Relative Volume (volume / SMA(volume))."""
    ma = ind_volume_ma(volume, period)
    out = np.full(volume.size, np.nan)
    for i in range(volume.size):
        if np.isnan(ma[i]) or ma[i] == 0:
            continue
        out[i] = volume[i] / ma[i]
    return out



# ═══════════════════════════════════════════════════════════════════════════════
#                       MARKET STRUCTURE / PRICE ACTION
# ═══════════════════════════════════════════════════════════════════════════════


def ms_swings(
    high: np.ndarray, low: np.ndarray, left: int = 3, right: int = 3
) -> Tuple[List[int], List[int]]:
    """Return (swing_high_indices, swing_low_indices) using fractal logic."""
    sh: List[int] = []
    sl: List[int] = []
    n = high.size
    for i in range(left, n - right):
        win_h = high[i - left : i + right + 1]
        win_l = low[i - left : i + right + 1]
        if high[i] == float(np.max(win_h)) and np.argmax(win_h) == left:
            sh.append(i)
        if low[i] == float(np.min(win_l)) and np.argmin(win_l) == left:
            sl.append(i)
    return sh, sl


def ms_bos(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    left: int = 3, right: int = 3,
) -> Dict[str, Any]:
    """Break of Structure: last swing break direction."""
    sh, sl = ms_swings(high, low, left, right)
    last_close = float(close[-1]) if close.size else 0.0
    last_sh = high[sh[-1]] if sh else None
    last_sl = low[sl[-1]] if sl else None
    direction = "NONE"
    if last_sh is not None and last_close > last_sh:
        direction = "BULL_BOS"
    elif last_sl is not None and last_close < last_sl:
        direction = "BEAR_BOS"
    return {
        "bos": direction,
        "last_swing_high": float(last_sh) if last_sh is not None else None,
        "last_swing_low": float(last_sl) if last_sl is not None else None,
    }


def ms_choch(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> str:
    """Change of Character: requires 2 pivots per side. Coarse heuristic."""
    sh, sl = ms_swings(high, low, 3, 3)
    if len(sh) < 2 or len(sl) < 2:
        return "NONE"
    hh = high[sh[-1]] > high[sh[-2]]
    hl = low[sl[-1]] > low[sl[-2]]
    lh = high[sh[-1]] < high[sh[-2]]
    ll = low[sl[-1]] < low[sl[-2]]
    if hh and hl:
        return "BULL_TREND"
    if lh and ll:
        return "BEAR_TREND"
    if hh and ll:
        return "EXPANSION"
    if lh and hl:
        return "CONTRACTION"
    return "NONE"


def ms_fair_value_gap(
    high: np.ndarray, low: np.ndarray
) -> Optional[Dict[str, float]]:
    """Detect the most recent FVG in the last 30 candles."""
    if high.size < 5:
        return None
    start = max(2, high.size - 30)
    for i in range(high.size - 1, start, -1):
        # bullish FVG: low[i] > high[i-2]
        if low[i] > high[i - 2]:
            return {"type": "BULL", "top": float(low[i]), "bottom": float(high[i - 2]), "index": i}
        # bearish FVG: high[i] < low[i-2]
        if high[i] < low[i - 2]:
            return {"type": "BEAR", "top": float(low[i - 2]), "bottom": float(high[i]), "index": i}
    return None


def ms_order_block(
    open_: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> Optional[Dict[str, Any]]:
    """Very coarse order-block heuristic: last opposite candle before a strong move."""
    n = close.size
    if n < 6:
        return None
    for i in range(n - 2, max(n - 20, 1), -1):
        body = abs(close[i] - open_[i])
        rng = max(1e-12, high[i] - low[i])
        if body / rng < 0.4:  # small body
            continue
        bullish_prev = close[i] > open_[i]
        # impulse after i
        move = close[min(i + 3, n - 1)] - close[i]
        if abs(move) < body:
            continue
        if (not bullish_prev) and move > 0:
            return {"type": "BULL_OB", "top": float(high[i]), "bottom": float(low[i]), "index": i}
        if bullish_prev and move < 0:
            return {"type": "BEAR_OB", "top": float(high[i]), "bottom": float(low[i]), "index": i}
    return None


def ms_hh_hl_lh_ll(high: np.ndarray, low: np.ndarray) -> str:
    """Return a structural label HH/HL/LH/LL/MIXED based on last 2 swings each side."""
    sh, sl = ms_swings(high, low, 3, 3)
    if len(sh) < 2 or len(sl) < 2:
        return "MIXED"
    hh = high[sh[-1]] > high[sh[-2]]
    lh = high[sh[-1]] < high[sh[-2]]
    hl = low[sl[-1]] > low[sl[-2]]
    ll = low[sl[-1]] < low[sl[-2]]
    if hh and hl:
        return "HH_HL"
    if lh and ll:
        return "LH_LL"
    if hh and ll:
        return "HH_LL"
    if lh and hl:
        return "LH_HL"
    return "MIXED"


def pa_engulfing(
    open_: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> str:
    """Detect engulfing pattern on the last candle."""
    n = close.size
    if n < 2:
        return "NONE"
    o1, c1 = open_[-2], close[-2]
    o2, c2 = open_[-1], close[-1]
    bull_prev = c1 > o1
    bear_prev = c1 < o1
    bull_now = c2 > o2
    bear_now = c2 < o2
    body2 = abs(c2 - o2)
    body1 = abs(c1 - o1)
    if bear_prev and bull_now and body2 > body1 and c2 > o1 and o2 < c1:
        return "BULL_ENG"
    if bull_prev and bear_now and body2 > body1 and c2 < o1 and o2 > c1:
        return "BEAR_ENG"
    return "NONE"


def pa_pin_bar(
    open_: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> str:
    """Pin bar (long wick) detection on the last candle."""
    if close.size == 0:
        return "NONE"
    o, c, h, l = open_[-1], close[-1], high[-1], low[-1]
    rng = max(1e-12, h - l)
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    if body / rng < 0.35 and lower / rng > 0.55:
        return "BULL_PIN"
    if body / rng < 0.35 and upper / rng > 0.55:
        return "BEAR_PIN"
    return "NONE"


def pa_doji(
    open_: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> bool:
    if close.size == 0:
        return False
    rng = max(1e-12, high[-1] - low[-1])
    return abs(close[-1] - open_[-1]) / rng < 0.1


def pa_hammer(
    open_: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray
) -> str:
    """Hammer / Inverted Hammer detection on the last candle."""
    if close.size == 0:
        return "NONE"
    o, c, h, l = open_[-1], close[-1], high[-1], low[-1]
    rng = max(1e-12, h - l)
    body = abs(c - o)
    lower = min(o, c) - l
    upper = h - max(o, c)
    if body / rng < 0.4 and lower > 2 * body and upper < body:
        return "HAMMER"
    if body / rng < 0.4 and upper > 2 * body and lower < body:
        return "INV_HAMMER"
    return "NONE"


# ═══════════════════════════════════════════════════════════════════════════════
#                          FEATURE ENGINEERING (50+)
# ═══════════════════════════════════════════════════════════════════════════════
#
# The FeatureVector dataclass stores named features so they can be logged, shown
# in the "explainability" panel, and shipped to the ML models consistently.
#
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class FeatureVector:
    symbol: str
    ts: float
    values: Dict[str, float] = field(default_factory=dict)

    def as_array(self, names: Sequence[str]) -> np.ndarray:
        return np.array([float(self.values.get(k, 0.0)) for k in names], dtype=float)


FEATURE_NAMES: List[str] = [
    # --- price changes
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    # --- moving averages distances
    "ema9_dist", "ema21_dist", "ema50_dist",
    "ema9_slope", "ema21_slope", "ema50_slope",
    "ema9_above_21", "ema21_above_50",
    # --- oscillators
    "rsi", "rsi_slope",
    "stoch_rsi",
    "williams_r",
    "cci",
    # --- macd
    "macd", "macd_signal", "macd_hist", "macd_accel",
    # --- bollinger / volatility
    "bb_pos", "bb_width",
    "atr_pct",
    # --- volume
    "vol_ratio", "rel_volume",
    "obv_slope",
    # --- adx / trend strength
    "adx", "plus_di", "minus_di", "adx_dir",
    # --- vwap / position
    "vwap_dist",
    # --- candle geometry
    "body_norm", "upper_shadow", "lower_shadow",
    # --- patterns
    "engulfing", "pin_bar", "doji", "hammer",
    # --- structure
    "bos_bull", "bos_bear", "choch_bull", "choch_bear",
    "swing_break",
    # --- order flow / book
    "book_imbalance", "spread_norm", "trade_freq",
    # --- roc / momentum
    "roc", "momentum",
    # --- supertrend / ichimoku
    "supertrend_dir", "cloud_above",
    # --- donchian / keltner
    "donchian_pos", "keltner_pos",
]


def compute_feature_vector(
    symbol: str,
    candles: "CandleSeries",
    book: "OrderBook",
    trade_stats: "TradeStats",
) -> FeatureVector:
    """Build a 50+ dim feature vector from the rolling candle buffer."""
    fv = FeatureVector(symbol=symbol, ts=time.time())
    if candles.length() < 30:
        return fv

    o = candles.open_arr()
    h = candles.high_arr()
    l = candles.low_arr()
    c = candles.close_arr()
    v = candles.vol_arr()

    last = float(c[-1])

    # --- price change features (log-ish returns in %)
    def _ret(n: int) -> float:
        if c.size <= n or c[-1 - n] == 0:
            return 0.0
        return 100.0 * (c[-1] / c[-1 - n] - 1.0)

    fv.values["ret_1"] = _ret(1)
    fv.values["ret_3"] = _ret(3)
    fv.values["ret_5"] = _ret(5)
    fv.values["ret_10"] = _ret(10)
    fv.values["ret_20"] = _ret(20)

    # --- EMAs
    ema9 = ind_ema(c, 9)
    ema21 = ind_ema(c, 21)
    ema50 = ind_ema(c, 50)
    fv.values["ema9_dist"] = safe_div(last - nan_tail(ema9, last), last) * 100.0
    fv.values["ema21_dist"] = safe_div(last - nan_tail(ema21, last), last) * 100.0
    fv.values["ema50_dist"] = safe_div(last - nan_tail(ema50, last), last) * 100.0

    def _slope(arr: np.ndarray, n: int = 5) -> float:
        if arr.size < n + 1:
            return 0.0
        y = arr[-n:]
        if np.isnan(y).any():
            return 0.0
        return float(y[-1] - y[0]) / n

    fv.values["ema9_slope"] = _slope(ema9)
    fv.values["ema21_slope"] = _slope(ema21)
    fv.values["ema50_slope"] = _slope(ema50)
    fv.values["ema9_above_21"] = 1.0 if nan_tail(ema9) > nan_tail(ema21) else -1.0
    fv.values["ema21_above_50"] = 1.0 if nan_tail(ema21) > nan_tail(ema50) else -1.0

    # --- RSI
    rsi = ind_rsi(c, 14)
    fv.values["rsi"] = nan_tail(rsi, 50.0)
    fv.values["rsi_slope"] = _slope(rsi, 3)

    # --- Stoch RSI / Williams %R / CCI
    srsi = ind_stoch_rsi(c, 14)
    wr = ind_williams_r(h, l, c, 14)
    cci = ind_cci(h, l, c, 20)
    fv.values["stoch_rsi"] = nan_tail(srsi, 0.5)
    fv.values["williams_r"] = nan_tail(wr, -50.0)
    fv.values["cci"] = nan_tail(cci, 0.0)

    # --- MACD
    macd_line, macd_sig, macd_hist = ind_macd(c)
    fv.values["macd"] = nan_tail(macd_line, 0.0)
    fv.values["macd_signal"] = nan_tail(macd_sig, 0.0)
    fv.values["macd_hist"] = nan_tail(macd_hist, 0.0)
    fv.values["macd_accel"] = (
        macd_hist[-1] - macd_hist[-2] if macd_hist.size >= 2 and not np.isnan(macd_hist[-2]) else 0.0
    )

    # --- Bollinger
    bb_up, bb_mid, bb_lo = ind_bollinger(c, 20, 2.0)
    up_v = nan_tail(bb_up, last)
    lo_v = nan_tail(bb_lo, last)
    width = max(1e-12, up_v - lo_v)
    fv.values["bb_pos"] = clamp((last - lo_v) / width, -0.5, 1.5)
    fv.values["bb_width"] = 100.0 * width / max(1e-12, last)

    # --- ATR
    atr = ind_atr(h, l, c, 14)
    atr_v = nan_tail(atr, 0.0)
    fv.values["atr_pct"] = 100.0 * atr_v / max(1e-12, last)

    # --- Volume
    vol_ma = ind_sma(v, 20)
    fv.values["vol_ratio"] = safe_div(v[-1], nan_tail(vol_ma, v[-1] if v.size else 1.0), 1.0)
    fv.values["rel_volume"] = nan_tail(ind_relative_volume(v, 20), 1.0)
    obv = ind_obv(c, v)
    fv.values["obv_slope"] = _slope(obv, 5)

    # --- ADX
    adx, pdi, mdi = ind_adx(h, l, c, 14)
    fv.values["adx"] = nan_tail(adx, 0.0)
    fv.values["plus_di"] = nan_tail(pdi, 0.0)
    fv.values["minus_di"] = nan_tail(mdi, 0.0)
    fv.values["adx_dir"] = 1.0 if nan_tail(pdi) > nan_tail(mdi) else -1.0

    # --- VWAP
    vwap = ind_vwap(h, l, c, v)
    fv.values["vwap_dist"] = 100.0 * (last - nan_tail(vwap, last)) / max(1e-12, last)

    # --- candle geometry
    rng = max(1e-12, h[-1] - l[-1])
    body = abs(c[-1] - o[-1])
    fv.values["body_norm"] = body / rng
    fv.values["upper_shadow"] = (h[-1] - max(o[-1], c[-1])) / rng
    fv.values["lower_shadow"] = (min(o[-1], c[-1]) - l[-1]) / rng

    # --- patterns
    eng = pa_engulfing(o, c, h, l)
    fv.values["engulfing"] = 1.0 if eng == "BULL_ENG" else (-1.0 if eng == "BEAR_ENG" else 0.0)
    pin = pa_pin_bar(o, c, h, l)
    fv.values["pin_bar"] = 1.0 if pin == "BULL_PIN" else (-1.0 if pin == "BEAR_PIN" else 0.0)
    fv.values["doji"] = 1.0 if pa_doji(o, c, h, l) else 0.0
    ham = pa_hammer(o, c, h, l)
    fv.values["hammer"] = 1.0 if ham == "HAMMER" else (-1.0 if ham == "INV_HAMMER" else 0.0)

    # --- structure
    bos = ms_bos(h, l, c)
    fv.values["bos_bull"] = 1.0 if bos["bos"] == "BULL_BOS" else 0.0
    fv.values["bos_bear"] = 1.0 if bos["bos"] == "BEAR_BOS" else 0.0
    choch = ms_choch(h, l, c)
    fv.values["choch_bull"] = 1.0 if choch == "BULL_TREND" else 0.0
    fv.values["choch_bear"] = 1.0 if choch == "BEAR_TREND" else 0.0
    swing_hi = bos.get("last_swing_high") or last
    swing_lo = bos.get("last_swing_low") or last
    if last > swing_hi:
        fv.values["swing_break"] = 1.0
    elif last < swing_lo:
        fv.values["swing_break"] = -1.0
    else:
        fv.values["swing_break"] = 0.0

    # --- order flow / book
    fv.values["book_imbalance"] = book.imbalance()
    fv.values["spread_norm"] = book.spread_pct()
    fv.values["trade_freq"] = trade_stats.trades_per_minute()

    # --- ROC / momentum
    roc = ind_roc(c, 10)
    mom = ind_momentum(c, 10)
    fv.values["roc"] = nan_tail(roc, 0.0)
    fv.values["momentum"] = nan_tail(mom, 0.0)

    # --- SuperTrend + Ichimoku cloud
    st_line, st_dir = ind_supertrend(h, l, c)
    fv.values["supertrend_dir"] = float(st_dir[-1]) if st_dir.size else 0.0
    ich = ind_ichimoku(h, l, c)
    span_a = nan_tail(ich["span_a"], last)
    span_b = nan_tail(ich["span_b"], last)
    fv.values["cloud_above"] = 1.0 if last > max(span_a, span_b) else (-1.0 if last < min(span_a, span_b) else 0.0)

    # --- Donchian / Keltner positions
    dch_up, dch_mid, dch_lo = ind_donchian(h, l, 20)
    up_d = nan_tail(dch_up, last)
    lo_d = nan_tail(dch_lo, last)
    wd = max(1e-12, up_d - lo_d)
    fv.values["donchian_pos"] = clamp((last - lo_d) / wd, -0.5, 1.5)
    k_up, k_mid, k_lo = ind_keltner(h, l, c, 20, 2.0)
    up_k = nan_tail(k_up, last)
    lo_k = nan_tail(k_lo, last)
    wk = max(1e-12, up_k - lo_k)
    fv.values["keltner_pos"] = clamp((last - lo_k) / wk, -0.5, 1.5)

    return fv


# ═══════════════════════════════════════════════════════════════════════════════
#                         CANDLE / TICK / BOOK BUFFERS
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class Candle:
    ts: int         # open time (ms)
    open: float
    high: float
    low: float
    close: float
    volume: float
    closed: bool = False


class CandleSeries:
    """Rolling buffer of recent candles for a given symbol/timeframe."""

    def __init__(self, maxlen: int = MAX_CANDLES) -> None:
        self.maxlen = maxlen
        self._buf: Deque[Candle] = deque(maxlen=maxlen)

    # --- mutation -----------------------------------------------------------
    def upsert(self, c: Candle) -> bool:
        """Insert or update; returns True if a NEW closed candle was added."""
        if self._buf and self._buf[-1].ts == c.ts:
            # update in place
            old = self._buf[-1]
            was_closed = old.closed
            self._buf[-1] = c
            return (not was_closed) and c.closed
        self._buf.append(c)
        return c.closed

    def last(self) -> Optional[Candle]:
        return self._buf[-1] if self._buf else None

    def length(self) -> int:
        return len(self._buf)

    # --- views --------------------------------------------------------------
    def open_arr(self) -> np.ndarray:
        return np.array([x.open for x in self._buf], dtype=float)

    def high_arr(self) -> np.ndarray:
        return np.array([x.high for x in self._buf], dtype=float)

    def low_arr(self) -> np.ndarray:
        return np.array([x.low for x in self._buf], dtype=float)

    def close_arr(self) -> np.ndarray:
        return np.array([x.close for x in self._buf], dtype=float)

    def vol_arr(self) -> np.ndarray:
        return np.array([x.volume for x in self._buf], dtype=float)


class OrderBook:
    """Top-N bids/asks snapshot."""

    def __init__(self) -> None:
        self.bids: List[Tuple[float, float]] = []
        self.asks: List[Tuple[float, float]] = []
        self.last_update_ms: int = 0

    def set(self, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]) -> None:
        self.bids = sorted(bids, key=lambda x: -x[0])[:ORDER_BOOK_LEVELS]
        self.asks = sorted(asks, key=lambda x: x[0])[:ORDER_BOOK_LEVELS]
        self.last_update_ms = int(time.time() * 1000)

    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    def mid(self) -> float:
        b, a = self.best_bid(), self.best_ask()
        if b <= 0 or a <= 0:
            return max(b, a)
        return (a + b) / 2.0

    def spread_pct(self) -> float:
        b, a = self.best_bid(), self.best_ask()
        if b <= 0 or a <= 0:
            return 0.0
        return 100.0 * (a - b) / ((a + b) / 2.0)

    def imbalance(self) -> float:
        """(sum(bids) - sum(asks)) / (sum(bids) + sum(asks))  in [-1, +1]."""
        bs = sum(q for _, q in self.bids) if self.bids else 0.0
        as_ = sum(q for _, q in self.asks) if self.asks else 0.0
        if (bs + as_) <= 0:
            return 0.0
        return (bs - as_) / (bs + as_)


class TradeStats:
    """Rolling trade-frequency / buy-sell imbalance tracker."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window = window_seconds
        self._trades: Deque[Tuple[float, float, bool]] = deque()  # (ts, qty, is_buy)

    def add(self, ts: float, qty: float, is_buy: bool) -> None:
        self._trades.append((ts, qty, is_buy))
        self._prune()

    def _prune(self) -> None:
        cutoff = time.time() - self.window
        while self._trades and self._trades[0][0] < cutoff:
            self._trades.popleft()

    def trades_per_minute(self) -> float:
        self._prune()
        return float(len(self._trades)) * (60.0 / self.window)

    def buy_ratio(self) -> float:
        self._prune()
        if not self._trades:
            return 0.5
        buys = sum(1 for _, _, b in self._trades if b)
        return buys / len(self._trades)


# ═══════════════════════════════════════════════════════════════════════════════
#                               ML MODELS
# ═══════════════════════════════════════════════════════════════════════════════
#
# Three-layer prediction stack:
#   1) OnlineModel     : SGDClassifier + PassiveAggressiveClassifier (partial_fit)
#   2) EnsembleModel   : GradientBoosting + RandomForest + LogisticRegression
#   3) RuleEngine      : deterministic EMA+RSI+MACD+Volume vote
#
# All three output {prob_down, prob_flat, prob_up} and a scalar confidence.
#
# ═══════════════════════════════════════════════════════════════════════════════


class BaseModel:
    """Common interface."""

    CLASSES = (-1, 0, 1)   # DOWN, FLAT, UP

    def __init__(self) -> None:
        self.fitted: bool = False
        self.accuracy: float = 0.0
        self.samples_seen: int = 0
        self._correct: int = 0

    def predict_proba(self, x: np.ndarray) -> Dict[str, float]:
        """Return {'down','flat','up'} probabilities summing to 1."""
        return {"down": 1 / 3, "flat": 1 / 3, "up": 1 / 3}

    def record_outcome(self, predicted: int, actual: int) -> None:
        self.samples_seen += 1
        if predicted == actual:
            self._correct += 1
        self.accuracy = self._correct / max(1, self.samples_seen)


class OnlineModel(BaseModel):
    """SGD + PassiveAggressive with partial_fit, soft-averaged probabilities."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self._scaler_mean = np.zeros(feature_dim)
        self._scaler_var = np.ones(feature_dim)
        self._scaler_n = 0
        if _SKLEARN_OK:
            self.sgd = SGDClassifier(
                loss="log_loss", alpha=1e-4, learning_rate="optimal",
                random_state=42, warm_start=True,
            )
            self.pa = PassiveAggressiveClassifier(C=0.05, random_state=42, warm_start=True)
        else:
            self.sgd = None
            self.pa = None

    def _update_scaler(self, x: np.ndarray) -> None:
        """Welford-style running mean/var update."""
        self._scaler_n += 1
        delta = x - self._scaler_mean
        self._scaler_mean += delta / self._scaler_n
        self._scaler_var += delta * (x - self._scaler_mean)

    def _scale(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(self._scaler_var / max(1, self._scaler_n - 1))
        std = np.where(std <= 1e-9, 1.0, std)
        return (x - self._scaler_mean) / std

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if not _SKLEARN_OK or X.size == 0:
            return
        for row in X:
            self._update_scaler(row)
        Xs = np.vstack([self._scale(r) for r in X])
        try:
            self.sgd.partial_fit(Xs, y, classes=np.array([-1, 0, 1]))
            self.pa.partial_fit(Xs, y, classes=np.array([-1, 0, 1]))
            self.fitted = True
        except Exception as exc:
            log_warn("OnlineModel.partial_fit failed:", exc)

    def predict_proba(self, x: np.ndarray) -> Dict[str, float]:
        if not _SKLEARN_OK or not self.fitted:
            return super().predict_proba(x)
        xs = self._scale(x).reshape(1, -1)
        # SGD gives proper probabilities, PA gives decision_function -> softmax.
        try:
            p_sgd = self.sgd.predict_proba(xs)[0]
            classes_sgd = self.sgd.classes_
            p_sgd_map = {int(c): float(p_sgd[i]) for i, c in enumerate(classes_sgd)}
        except Exception:
            p_sgd_map = {-1: 1 / 3, 0: 1 / 3, 1: 1 / 3}
        try:
            df = self.pa.decision_function(xs)
            if df.ndim == 1:
                df = np.array([[-df[0], 0.0, df[0]]])
            ex = np.exp(df[0] - np.max(df[0]))
            ex /= ex.sum()
            classes_pa = getattr(self.pa, "classes_", np.array([-1, 0, 1]))
            p_pa_map = {int(c): float(ex[i]) for i, c in enumerate(classes_pa)}
        except Exception:
            p_pa_map = {-1: 1 / 3, 0: 1 / 3, 1: 1 / 3}

        def _g(m: Dict[int, float], k: int) -> float:
            return float(m.get(k, 0.0))

        avg = {
            "down": (_g(p_sgd_map, -1) + _g(p_pa_map, -1)) / 2.0,
            "flat": (_g(p_sgd_map, 0) + _g(p_pa_map, 0)) / 2.0,
            "up":   (_g(p_sgd_map, 1) + _g(p_pa_map, 1)) / 2.0,
        }
        s = sum(avg.values())
        if s <= 0:
            return {"down": 1 / 3, "flat": 1 / 3, "up": 1 / 3}
        return {k: v / s for k, v in avg.items()}


class EnsembleModel(BaseModel):
    """GradientBoosting + RandomForest + LogisticRegression (soft VotingClassifier)."""

    def __init__(self) -> None:
        super().__init__()
        self.voter: Optional[Any] = None
        self.scaler: Optional[Any] = None
        self.last_trained_ts: float = 0.0
        self.last_oob_acc: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if not _SKLEARN_OK or X.shape[0] < MIN_TRAIN_SAMPLES:
            return
        try:
            self.scaler = StandardScaler()
            Xs = self.scaler.fit_transform(X)
            gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
            rf = RandomForestClassifier(
                n_estimators=50, max_depth=4, random_state=42, n_jobs=1,
            )
            lr = LogisticRegression(C=0.1, max_iter=500, multi_class="ovr")
            vote = VotingClassifier(
                estimators=[("gb", gb), ("rf", rf), ("lr", lr)],
                voting="soft",
            )
            vote.fit(Xs, y)
            # oob-style accuracy: last 20% slice
            split = int(Xs.shape[0] * 0.8)
            if split < Xs.shape[0] - 1:
                pred = vote.predict(Xs[split:])
                self.last_oob_acc = float(np.mean(pred == y[split:]))
                self.accuracy = self.last_oob_acc
            self.voter = vote
            self.fitted = True
            self.last_trained_ts = time.time()
        except Exception as exc:
            log_warn("EnsembleModel.fit failed:", exc)
            self.fitted = False

    def predict_proba(self, x: np.ndarray) -> Dict[str, float]:
        if not _SKLEARN_OK or not self.fitted or self.voter is None or self.scaler is None:
            return super().predict_proba(x)
        try:
            xs = self.scaler.transform(x.reshape(1, -1))
            p = self.voter.predict_proba(xs)[0]
            classes = self.voter.classes_
            m = {int(c): float(p[i]) for i, c in enumerate(classes)}
            return {
                "down": float(m.get(-1, 0.0)),
                "flat": float(m.get(0, 0.0)),
                "up":   float(m.get(1, 0.0)),
            }
        except Exception:
            return super().predict_proba(x)


class RuleEngine(BaseModel):
    """Deterministic voting engine based on classic indicators."""

    def __init__(self) -> None:
        super().__init__()
        self.fitted = True  # rule engine is always "ready"

    def predict_from_features(self, f: Dict[str, float]) -> Dict[str, float]:
        score = 0.0
        # EMAs
        if f.get("ema9_above_21", 0) > 0:
            score += 1
        else:
            score -= 1
        if f.get("ema21_above_50", 0) > 0:
            score += 1
        else:
            score -= 1
        # RSI zones
        rsi = f.get("rsi", 50.0)
        if rsi > 55:
            score += 1
        elif rsi < 45:
            score -= 1
        if f.get("rsi_slope", 0.0) > 0:
            score += 0.5
        else:
            score -= 0.5
        # MACD
        if f.get("macd_hist", 0.0) > 0:
            score += 1
        else:
            score -= 1
        if f.get("macd_accel", 0.0) > 0:
            score += 0.5
        else:
            score -= 0.5
        # ADX direction
        adx = f.get("adx", 0.0)
        if adx > 18 and f.get("adx_dir", 0) > 0:
            score += 1
        elif adx > 18 and f.get("adx_dir", 0) < 0:
            score -= 1
        # Volume confirmation
        if f.get("vol_ratio", 1.0) > 1.2:
            score += 0.5 if score > 0 else -0.5
        # Order book imbalance
        bi = f.get("book_imbalance", 0.0)
        if bi > 0.15:
            score += 0.5
        elif bi < -0.15:
            score -= 0.5
        # VWAP context
        if f.get("vwap_dist", 0.0) > 0:
            score += 0.25
        else:
            score -= 0.25
        # Normalize score -> probabilities
        max_score = 6.25
        norm = clamp(score / max_score, -1.0, 1.0)
        # Map to soft probabilities around a triangular split
        if norm >= 0:
            p_up = 0.33 + 0.5 * norm
            p_down = 0.33 - 0.25 * norm
        else:
            p_down = 0.33 + 0.5 * (-norm)
            p_up = 0.33 - 0.25 * (-norm)
        p_flat = max(0.01, 1.0 - p_up - p_down)
        s = p_up + p_down + p_flat
        return {"down": p_down / s, "flat": p_flat / s, "up": p_up / s}

    def predict_proba(self, x: np.ndarray) -> Dict[str, float]:
        # Not used directly; the orchestrator calls predict_from_features.
        return super().predict_proba(x)


# ═══════════════════════════════════════════════════════════════════════════════
#                            META-ENSEMBLE + LABELS
# ═══════════════════════════════════════════════════════════════════════════════


def label_from_future_return(future_ret_pct: float, threshold: float = 0.10) -> int:
    """Map a future return (in %) to {-1, 0, +1} with a dead-band threshold."""
    if future_ret_pct > threshold:
        return 1
    if future_ret_pct < -threshold:
        return -1
    return 0


def build_training_matrix(
    candles: CandleSeries,
    feature_fn: Callable[[int], FeatureVector],
    horizon: int = 3,
    label_threshold: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Walk the candle buffer and build (X, y) using future horizon returns.

    `feature_fn(i)` must return the FeatureVector as-of candle index i.
    """
    n = candles.length()
    if n < horizon + 40:
        return np.empty((0, len(FEATURE_NAMES))), np.empty((0,), dtype=int)
    c = candles.close_arr()
    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    for i in range(30, n - horizon):
        fv = feature_fn(i)
        if not fv.values:
            continue
        future = 100.0 * (c[i + horizon] / c[i] - 1.0)
        X_rows.append(fv.as_array(FEATURE_NAMES))
        y_rows.append(label_from_future_return(future, label_threshold))
    if not X_rows:
        return np.empty((0, len(FEATURE_NAMES))), np.empty((0,), dtype=int)
    return np.vstack(X_rows), np.array(y_rows, dtype=int)


@dataclass
class Prediction:
    direction: str           # "LONG" | "SHORT" | "NEUTRAL"
    confidence: float        # 0..100
    predicted_move_pct: float
    target_price: float
    invalidation_price: float
    time_horizon: str
    prediction_score: float  # 0..100
    model_agreement: float   # 0..1
    per_model: Dict[str, Dict[str, float]] = field(default_factory=dict)
    explain: Dict[str, Any] = field(default_factory=dict)


def meta_ensemble(
    online: Dict[str, float],
    ensemble: Dict[str, float],
    rules: Dict[str, float],
    weights: Dict[str, float] = META_WEIGHTS,
) -> Tuple[str, float, Dict[str, float], float]:
    """Weighted soft vote across the three models.

    Returns:
        direction: "UP"/"DOWN"/"FLAT"
        confidence: 0..1 margin of top class over runner-up
        blended: blended probability dict
        agreement: fraction of models agreeing with top class (0..1)
    """
    blended = {
        "down": weights["online"] * online["down"]
                + weights["ensemble"] * ensemble["down"]
                + weights["rules"] * rules["down"],
        "flat": weights["online"] * online["flat"]
                + weights["ensemble"] * ensemble["flat"]
                + weights["rules"] * rules["flat"],
        "up":   weights["online"] * online["up"]
                + weights["ensemble"] * ensemble["up"]
                + weights["rules"] * rules["up"],
    }
    total = sum(blended.values())
    if total > 0:
        for k in blended:
            blended[k] /= total
    top = max(blended, key=blended.get)  # type: ignore[arg-type]
    sorted_vals = sorted(blended.values(), reverse=True)
    margin = sorted_vals[0] - sorted_vals[1] if len(sorted_vals) >= 2 else sorted_vals[0]
    confidence = clamp(margin * 2.0, 0.0, 1.0)
    # per-model individual top choice
    def _top(d: Dict[str, float]) -> str:
        return max(d, key=d.get)  # type: ignore[arg-type]
    tops = [_top(online), _top(ensemble), _top(rules)]
    agreement = sum(1 for t in tops if t == top) / 3.0
    direction = {"up": "UP", "down": "DOWN", "flat": "FLAT"}[top]
    return direction, confidence, blended, agreement



# ═══════════════════════════════════════════════════════════════════════════════
#                    PRICE TARGET ESTIMATOR + TECHNICAL SCORE
# ═══════════════════════════════════════════════════════════════════════════════


def estimate_price_targets(
    candles: CandleSeries,
    direction: str,
    confidence: float,
) -> Tuple[float, float, float, str]:
    """Derive predicted_move_pct, target, invalidation from ATR and confidence.

    Returns (predicted_move_pct, target_price, invalidation_price, time_horizon).
    """
    if candles.length() < 20:
        return 0.0, 0.0, 0.0, "n/a"
    c = candles.close_arr()
    h = candles.high_arr()
    l = candles.low_arr()
    last = float(c[-1])
    atr = ind_atr(h, l, c, 14)
    atr_v = nan_tail(atr, 0.0)
    atr_pct = 100.0 * atr_v / max(1e-12, last)
    # confidence factor scales atr from ~0.8x up to ~2.5x
    conf_factor = 0.8 + 1.7 * clamp(confidence, 0.0, 1.0)
    predicted = atr_pct * conf_factor
    if direction == "UP":
        target = last * (1 + predicted / 100.0)
        invalid = last * (1 - atr_pct / 100.0)
        horizon = "next 1-3 candles"
        return +predicted, target, invalid, horizon
    if direction == "DOWN":
        target = last * (1 - predicted / 100.0)
        invalid = last * (1 + atr_pct / 100.0)
        horizon = "next 1-3 candles"
        return -predicted, target, invalid, horizon
    return 0.0, last, last, "n/a"


def setup_valid_1_to_1(
    candles: CandleSeries,
    direction: str,
    move_pct: float = SETUP_MOVE_PCT,
    risk_pct: float = SETUP_RISK_PCT,
) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate whether a 1.5% / 1.5% setup is structurally plausible.

    NOTE: This is *analysis only* — no entries, no sizing, no order placement.
    """
    if candles.length() < 30:
        return False, {"reason": "insufficient_data"}
    c = candles.close_arr()
    h = candles.high_arr()
    l = candles.low_arr()
    last = float(c[-1])
    atr = ind_atr(h, l, c, 14)
    atr_pct = 100.0 * nan_tail(atr, 0.0) / max(1e-12, last)
    # Condition A: volatility must allow a 1.5% move (roughly)
    cond_vol = atr_pct * 3.0 >= move_pct       # a few ATRs inside the target
    # Condition B: nearest S/R must not block the target on the move side
    swing_hi, swing_lo = ms_swings(h, l, 3, 3)
    nearest_up = min(
        [h[i] for i in swing_hi if h[i] > last] + [last * (1 + 10.0 / 100.0)]
    )
    nearest_dn = max(
        [l[i] for i in swing_lo if l[i] < last] + [last * (1 - 10.0 / 100.0)]
    )
    clearance_up_pct = 100.0 * (nearest_up - last) / last
    clearance_dn_pct = 100.0 * (last - nearest_dn) / last
    cond_struct = True
    reason = "ok"
    if direction == "LONG":
        cond_struct = clearance_up_pct >= move_pct * 0.8
        if not cond_struct:
            reason = "near_resistance"
    elif direction == "SHORT":
        cond_struct = clearance_dn_pct >= move_pct * 0.8
        if not cond_struct:
            reason = "near_support"
    else:
        reason = "no_direction"
        cond_struct = False
    valid = bool(cond_vol and cond_struct and direction in ("LONG", "SHORT"))
    return valid, {
        "atr_pct": atr_pct,
        "clearance_up_pct": clearance_up_pct,
        "clearance_dn_pct": clearance_dn_pct,
        "cond_vol": cond_vol,
        "cond_struct": cond_struct,
        "reason": reason,
    }


def score_structure(f: Dict[str, float]) -> float:
    """0..100 market-structure score."""
    s = 50.0
    if f.get("bos_bull", 0) > 0:
        s += 20
    if f.get("bos_bear", 0) > 0:
        s -= 20
    if f.get("choch_bull", 0) > 0:
        s += 10
    if f.get("choch_bear", 0) > 0:
        s -= 10
    s += 10 * f.get("swing_break", 0.0)
    return clamp(s, 0.0, 100.0)


def score_trend(f: Dict[str, float]) -> float:
    s = 50.0
    s += 10 * f.get("ema9_above_21", 0.0)
    s += 10 * f.get("ema21_above_50", 0.0)
    s += 5 * (1 if f.get("ema9_slope", 0.0) > 0 else -1)
    s += 5 * (1 if f.get("ema21_slope", 0.0) > 0 else -1)
    s += 5 * f.get("supertrend_dir", 0.0)
    s += 5 * f.get("cloud_above", 0.0)
    return clamp(s, 0.0, 100.0)


def score_momentum(f: Dict[str, float]) -> float:
    s = 50.0
    rsi = f.get("rsi", 50.0)
    s += (rsi - 50.0) * 0.8
    s += 5 * (1 if f.get("rsi_slope", 0.0) > 0 else -1)
    if f.get("macd_hist", 0.0) > 0:
        s += 8
    else:
        s -= 8
    if f.get("macd_accel", 0.0) > 0:
        s += 4
    else:
        s -= 4
    return clamp(s, 0.0, 100.0)


def score_volatility(f: Dict[str, float]) -> float:
    """Higher score when ATR% supports tradable movement (not too dead, not chaotic)."""
    a = f.get("atr_pct", 0.0)
    # sweet spot ~0.5..2.0%
    if a < 0.05:
        return 20.0
    if a < 0.2:
        return 45.0
    if a < 0.5:
        return 65.0
    if a < 1.5:
        return 85.0
    if a < 3.0:
        return 70.0
    return 55.0


def score_orderflow(f: Dict[str, float]) -> float:
    bi = f.get("book_imbalance", 0.0)
    tf = f.get("trade_freq", 0.0)
    s = 50.0 + 40.0 * clamp(bi, -1.0, 1.0)
    if tf > 30:
        s += 5
    return clamp(s, 0.0, 100.0)


def score_volume(f: Dict[str, float]) -> float:
    r = f.get("vol_ratio", 1.0)
    if r > 2.5:
        return 90.0
    if r > 1.5:
        return 80.0
    if r > 1.1:
        return 65.0
    if r > 0.8:
        return 55.0
    return 35.0


def score_vwap(f: Dict[str, float]) -> float:
    d = f.get("vwap_dist", 0.0)
    # reward being aligned with VWAP (not too far, not below when long)
    return clamp(55.0 + 10.0 * math.tanh(d), 0.0, 100.0)


def technical_score(f: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    parts = {
        "structure":  score_structure(f),
        "trend":      score_trend(f),
        "momentum":   score_momentum(f),
        "volatility": score_volatility(f),
        "orderflow":  score_orderflow(f),
        "volume":     score_volume(f),
        "vwap":       score_vwap(f),
    }
    total = sum(parts[k] * TECH_WEIGHTS[k] for k in parts)
    return total, parts


def prediction_score(
    confidence: float,
    agreement: float,
    recent_accuracy: float,
    signal_quality: float,
) -> float:
    """Blend into a 0..100 score."""
    return clamp(
        100.0 * (
            0.35 * confidence
            + 0.25 * agreement
            + 0.20 * recent_accuracy
            + 0.20 * signal_quality
        ),
        0.0, 100.0,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#                          PER-SYMBOL ENGINE (glue)
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class SymbolState:
    symbol: str
    candles_1m: CandleSeries = field(default_factory=CandleSeries)
    candles_3m: CandleSeries = field(default_factory=CandleSeries)
    candles_5m: CandleSeries = field(default_factory=CandleSeries)
    candles_15m: CandleSeries = field(default_factory=CandleSeries)
    book: OrderBook = field(default_factory=OrderBook)
    trades: TradeStats = field(default_factory=TradeStats)
    last_price: float = 0.0
    prev_price: float = 0.0
    last_trade_ts: float = 0.0
    tick_count: int = 0
    last_tick_ts: float = 0.0
    last_tick_src: str = ""
    # models
    online: Optional[OnlineModel] = None
    ensemble: Optional[EnsembleModel] = None
    rules: Optional[RuleEngine] = None
    # scoring/state
    last_feature: Optional[FeatureVector] = None
    last_prediction: Optional[Prediction] = None
    final_score: float = 0.0
    direction: str = "NEUTRAL"
    prediction_confidence: float = 0.0
    predicted_move_pct: float = 0.0
    target_price: float = 0.0
    invalidation_price: float = 0.0
    setup_valid: bool = False
    setup_details: Dict[str, Any] = field(default_factory=dict)
    explain: Dict[str, Any] = field(default_factory=dict)
    # counters
    closed_candles_seen: int = 0
    last_online_retrain: int = 0
    last_ensemble_retrain: float = 0.0
    recent_accuracy: float = 0.0
    prediction_history: Deque[Tuple[float, str, float]] = field(default_factory=lambda: deque(maxlen=200))
    noise_level: float = 0.0
    flash: int = 0  # +1 tick up, -1 tick down, 0 unchanged (for UI flash)

    def get_candles(self, tf: str) -> CandleSeries:
        return {
            "1m": self.candles_1m,
            "3m": self.candles_3m,
            "5m": self.candles_5m,
            "15m": self.candles_15m,
        }[tf]

    def tick_price(self, p: float) -> None:
        self.prev_price = self.last_price
        self.last_price = p
        if self.prev_price == 0:
            self.flash = 0
        elif p > self.prev_price:
            self.flash = 1
        elif p < self.prev_price:
            self.flash = -1
        else:
            self.flash = 0


# ═══════════════════════════════════════════════════════════════════════════════
#                              MAIN ENGINE
# ═══════════════════════════════════════════════════════════════════════════════


class ScalpEngine:
    """Coordinates data ingestion, feature engineering, models and scoring."""

    def __init__(self, symbols: List[str]) -> None:
        self.symbols = symbols
        self.states: Dict[str, SymbolState] = {s: SymbolState(symbol=s) for s in symbols}
        self.feature_dim = len(FEATURE_NAMES)
        for s in self.states.values():
            s.online = OnlineModel(self.feature_dim)
            s.ensemble = EnsembleModel()
            s.rules = RuleEngine()
        self.start_ts = time.time()
        self.ws_status: str = "INIT"
        self.ws_last_msg_ts: float = 0.0
        self.ws_reconnects: int = 0
        self.ws_latency_ms: float = 0.0
        self.ws_connections_open: int = 0
        self.stream_counts: Dict[str, int] = defaultdict(int)
        self.signals_count: int = 0
        self.long_signals: int = 0
        self.short_signals: int = 0
        self.strong_signals: int = 0
        self.bootstrap_done: int = 0
        self.bootstrap_total: int = len(symbols)
        self.last_errors: Deque[str] = deque(maxlen=10)
        self._tick_times: Deque[float] = deque(maxlen=1000)
        self._lock = threading.RLock()

    # -- Data ingestion --------------------------------------------------------

    def update_candle(self, symbol: str, tf: str, c: Candle) -> None:
        with self._lock:
            st = self.states.get(symbol)
            if st is None:
                return
            series = st.get_candles(tf)
            was_new_closed = series.upsert(c)
            if tf == PRIMARY_TF and was_new_closed:
                st.closed_candles_seen += 1
                # Retrain online every 50 closed candles
                if (st.closed_candles_seen - st.last_online_retrain) >= ONLINE_RETRAIN_EVERY:
                    try:
                        self._retrain_online(symbol)
                    except Exception as exc:
                        log_warn(f"online retrain scheduling {symbol} failed:", exc)
                    st.last_online_retrain = st.closed_candles_seen

    def update_book(self, symbol: str, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]) -> None:
        with self._lock:
            st = self.states.get(symbol)
            if st is None:
                return
            st.book.set(bids, asks)

    def update_book_top(self, symbol: str, best_bid: float, best_ask: float) -> None:
        """Fast path: update just the top-of-book from bookTicker stream."""
        with self._lock:
            st = self.states.get(symbol)
            if st is None:
                return
            # Merge into existing book: keep depth, replace top 1
            if st.book.bids:
                st.book.bids[0] = (best_bid, st.book.bids[0][1])
            else:
                st.book.bids = [(best_bid, 0.0)]
            if st.book.asks:
                st.book.asks[0] = (best_ask, st.book.asks[0][1])
            else:
                st.book.asks = [(best_ask, 0.0)]
            st.book.last_update_ms = int(time.time() * 1000)

    def update_trade(self, symbol: str, qty: float, is_buy: bool) -> None:
        with self._lock:
            st = self.states.get(symbol)
            if st is None:
                return
            st.trades.add(time.time(), qty, is_buy)
            st.last_trade_ts = time.time()

    def update_mark_price(self, symbol: str, p: float) -> None:
        self.update_tick_price(symbol, p, src="mark")

    def update_tick_price(self, symbol: str, p: float, src: str = "tick") -> None:
        """Unified tick path: every price update goes through here.

        Triggered from bookTicker (sub-ms), aggTrade (every trade), kline
        (every ~250ms), or markPrice. The UI uses `last_price` and reads
        `flash` to animate up/down arrows.
        """
        if p <= 0 or math.isnan(p) or math.isinf(p):
            return
        with self._lock:
            st = self.states.get(symbol)
            if st is None:
                return
            st.tick_price(p)
            st.tick_count += 1
            st.last_tick_ts = time.time()
            st.last_tick_src = src
            self._tick_times.append(time.time())

    def ticks_per_second(self) -> float:
        now = time.time()
        recent = [t for t in self._tick_times if now - t < 1.0]
        return float(len(recent))

    # -- Training --------------------------------------------------------------

    def _features_at(self, symbol: str, i: int) -> FeatureVector:
        """Build a feature vector using the candles window [:i+1]."""
        st = self.states[symbol]
        tmp = CandleSeries(maxlen=MAX_CANDLES)
        for c in list(st.candles_1m._buf)[: i + 1]:
            tmp.upsert(c)
        return compute_feature_vector(symbol, tmp, st.book, st.trades)

    def bootstrap_train(self, symbol: str) -> None:
        """Train ensemble + online model from the initial historical buffer."""
        st = self.states[symbol]
        if st.candles_1m.length() < MIN_TRAIN_SAMPLES:
            return
        X, y = build_training_matrix(
            st.candles_1m,
            feature_fn=lambda i: self._features_at(symbol, i),
            horizon=3,
            label_threshold=0.10,
        )
        if X.shape[0] == 0:
            return
        # Ensemble fit
        try:
            if st.ensemble is not None:
                st.ensemble.fit(X, y)
        except Exception as exc:
            log_warn(f"{symbol} ensemble fit failed:", exc)
        # Online partial fit (batched)
        try:
            if st.online is not None:
                st.online.partial_fit(X, y)
        except Exception as exc:
            log_warn(f"{symbol} online fit failed:", exc)
        st.last_ensemble_retrain = time.time()
        st.last_online_retrain = st.closed_candles_seen
        log_info(f"bootstrap trained {symbol}  samples={X.shape[0]}  "
                 f"ens_acc={st.ensemble.accuracy:.2f}  "
                 f"cls_dist={dict(zip(*np.unique(y, return_counts=True)))}")

    def _retrain_online(self, symbol: str) -> None:
        st = self.states[symbol]
        if st.online is None or st.candles_1m.length() < MIN_TRAIN_SAMPLES:
            return
        X, y = build_training_matrix(
            st.candles_1m,
            feature_fn=lambda i: self._features_at(symbol, i),
            horizon=3,
        )
        if X.shape[0] == 0:
            return
        try:
            # Feed only the last ONLINE_RETRAIN_EVERY rows (the "new" data)
            X_new = X[-ONLINE_RETRAIN_EVERY:]
            y_new = y[-ONLINE_RETRAIN_EVERY:]
            st.online.partial_fit(X_new, y_new)
            log_dbg(f"online refit {symbol} rows={X_new.shape[0]}")
        except Exception as exc:
            log_warn(f"{symbol} online refit failed:", exc)

    def maybe_retrain_ensemble(self, symbol: str) -> None:
        st = self.states[symbol]
        now = time.time()
        if st.ensemble is None:
            return
        if (now - st.last_ensemble_retrain) < ENSEMBLE_RETRAIN_SECONDS:
            return
        if st.candles_1m.length() < MIN_TRAIN_SAMPLES:
            return
        X, y = build_training_matrix(
            st.candles_1m,
            feature_fn=lambda i: self._features_at(symbol, i),
            horizon=3,
        )
        if X.shape[0] == 0:
            return
        try:
            st.ensemble.fit(X, y)
            st.last_ensemble_retrain = now
            log_info(f"ensemble retrained {symbol}  rows={X.shape[0]}  acc={st.ensemble.accuracy:.2f}")
        except Exception as exc:
            log_warn(f"{symbol} ensemble retrain failed:", exc)

    # -- Prediction ------------------------------------------------------------

    def predict_symbol(self, symbol: str) -> None:
        st = self.states[symbol]
        if st.candles_1m.length() < 40:
            return
        fv = compute_feature_vector(symbol, st.candles_1m, st.book, st.trades)
        if not fv.values:
            return
        st.last_feature = fv
        x = fv.as_array(FEATURE_NAMES)

        online_p = st.online.predict_proba(x) if st.online else {"down": 1/3, "flat": 1/3, "up": 1/3}
        ensemble_p = st.ensemble.predict_proba(x) if st.ensemble else {"down": 1/3, "flat": 1/3, "up": 1/3}
        rules_p = st.rules.predict_from_features(fv.values) if st.rules else {"down": 1/3, "flat": 1/3, "up": 1/3}

        direction_raw, confidence, blended, agreement = meta_ensemble(online_p, ensemble_p, rules_p)
        # map to LONG/SHORT/NEUTRAL
        if direction_raw == "UP" and confidence >= 0.15 and agreement >= 2/3:
            direction = "LONG"
        elif direction_raw == "DOWN" and confidence >= 0.15 and agreement >= 2/3:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        # Price targets
        move_pct, target, invalid, horizon = estimate_price_targets(
            st.candles_1m,
            "UP" if direction == "LONG" else ("DOWN" if direction == "SHORT" else "FLAT"),
            confidence,
        )
        setup_ok, setup_info = setup_valid_1_to_1(st.candles_1m, direction)

        # Scoring
        tech_total, tech_parts = technical_score(fv.values)
        rec_acc = self._recent_accuracy(st)
        # signal_quality: heuristic combination of ADX, bb_width, vol_ratio
        sq = clamp(
            0.4 * (fv.values.get("adx", 0.0) / 40.0)
            + 0.3 * clamp(fv.values.get("bb_width", 0.0) / 3.0, 0.0, 1.0)
            + 0.3 * clamp(fv.values.get("vol_ratio", 1.0) / 2.5, 0.0, 1.0),
            0.0, 1.0,
        )
        pred_score = prediction_score(
            confidence=confidence, agreement=agreement,
            recent_accuracy=rec_acc, signal_quality=sq,
        )
        final_score = PREDICTION_SCORE_WEIGHT * pred_score + TECHNICAL_SCORE_WEIGHT * tech_total

        # Noise level (for UI)
        atr_pct_v = fv.values.get("atr_pct", 0.0)
        vol_ratio_v = fv.values.get("vol_ratio", 1.0)
        noise = clamp(60.0 - 15.0 * atr_pct_v - 10.0 * (vol_ratio_v - 1.0), 0.0, 100.0)

        # Build the Prediction object
        pred = Prediction(
            direction=direction,
            confidence=100.0 * confidence,
            predicted_move_pct=move_pct,
            target_price=target,
            invalidation_price=invalid,
            time_horizon=horizon,
            prediction_score=pred_score,
            model_agreement=agreement,
            per_model={
                "online": online_p,
                "ensemble": ensemble_p,
                "rules": rules_p,
                "blended": blended,
            },
            explain={
                "technical_total": tech_total,
                "technical_parts": tech_parts,
                "signal_quality": sq,
                "recent_accuracy": rec_acc,
                "setup": setup_info,
            },
        )

        # Persist to state
        st.last_prediction = pred
        st.direction = direction
        st.prediction_confidence = pred.confidence
        st.predicted_move_pct = move_pct
        st.target_price = target
        st.invalidation_price = invalid
        st.setup_valid = setup_ok
        st.setup_details = setup_info
        st.final_score = final_score
        st.noise_level = noise
        st.explain = {
            "technical_parts": tech_parts,
            "per_model": pred.per_model,
            "prediction_score": pred_score,
            "technical_score": tech_total,
            "signal_quality": sq,
            "recent_accuracy": rec_acc,
            "agreement": agreement,
            "setup": setup_info,
        }
        st.prediction_history.append((time.time(), direction, final_score))
        # Counters
        if final_score >= STRONG_SIGNAL_SCORE and direction in ("LONG", "SHORT"):
            self.signals_count += 1
            if final_score >= STRONG_SIGNAL_SCORE:
                self.strong_signals += 1
            if direction == "LONG":
                self.long_signals += 1
            else:
                self.short_signals += 1

    def _recent_accuracy(self, st: SymbolState) -> float:
        """Blend of online + ensemble accuracies (0..1)."""
        accs = []
        if st.online is not None and st.online.samples_seen > 0:
            accs.append(st.online.accuracy)
        if st.ensemble is not None and st.ensemble.accuracy > 0:
            accs.append(st.ensemble.accuracy)
        return float(np.mean(accs)) if accs else 0.5

    def evaluate_past_predictions(self) -> None:
        """Close the feedback loop: grade old predictions against realized moves."""
        for st in self.states.values():
            if st.candles_1m.length() < 6:
                continue
            c = st.candles_1m.close_arr()
            # Grade predictions made 3 candles ago
            now_price = float(c[-1])
            # heuristic grading window: last 3 closes
            for hist in list(st.prediction_history)[-40:]:
                ts, direction, score = hist
                if time.time() - ts < 60 * 2:
                    continue  # too recent
                # find close at that time index (approximate by latency)
                if st.ensemble is not None and st.ensemble.fitted:
                    actual = label_from_future_return(
                        100.0 * (now_price / c[-3] - 1.0) if c.size >= 3 else 0.0
                    )
                    predicted = {"LONG": 1, "SHORT": -1, "NEUTRAL": 0}[direction]
                    st.ensemble.record_outcome(predicted, actual)

    # -- Orchestration --------------------------------------------------------

    def run_prediction_pass(self) -> None:
        for sym in self.symbols:
            try:
                self.predict_symbol(sym)
                self.maybe_retrain_ensemble(sym)
            except Exception as exc:
                self.last_errors.append(f"predict {sym}: {exc}")
                log_warn(f"predict_symbol({sym}) failed:", exc)

    def ranked(self) -> List[SymbolState]:
        rows = list(self.states.values())
        rows.sort(key=lambda s: s.final_score, reverse=True)
        return rows


# ═══════════════════════════════════════════════════════════════════════════════
#                     BINANCE FUTURES (PUBLIC) DATA FEEDER
# ═══════════════════════════════════════════════════════════════════════════════
#
# NO API KEYS. ONLY PUBLIC ENDPOINTS. NO TRADING CAPABILITY.
# Streams per symbol:
#   - aggTrade                (tape / buy-sell pressure)
#   - markPrice@1s            (mark price ticker)
#   - depth20@100ms           (order book top 20)
#   - kline_1m / kline_3m / kline_5m  (live candles)
# REST:
#   - /fapi/v1/klines         (bootstrap historical 200 candles)
#   - /fapi/v1/depth          (book snapshot for initial state)
#
# ═══════════════════════════════════════════════════════════════════════════════


def _stream_names_for(symbol: str) -> List[str]:
    """Streams we subscribe to per symbol.

    bookTicker  -> every best bid/ask change (sub-millisecond, the source of
                   the real-time price)
    aggTrade    -> every aggregated trade (tape + tick price + flow)
    depth20@100ms -> top-20 book every 100ms (for proper imbalance)
    kline_1m/3m/5m -> live candles updated every 250ms by Binance
    """
    sl = symbol.lower()
    return [
        f"{sl}@bookTicker",
        f"{sl}@aggTrade",
        f"{sl}@depth20@100ms",
        f"{sl}@kline_1m",
        f"{sl}@kline_3m",
        f"{sl}@kline_5m",
    ]


def _ws_url_for(symbols: List[str]) -> str:
    """Build a combined-stream URL for a single WS connection (chunk)."""
    streams: List[str] = []
    for s in symbols:
        streams.extend(_stream_names_for(s))
    return BINANCE_WS_BASE + "/".join(streams)


def _chunk_symbols(symbols: List[str], per_chunk: int = 8) -> List[List[str]]:
    """Split symbols into chunks.

    Binance combined-streams URL has a practical length limit (~8KB) and each
    connection is limited to 1024 streams. With 6 streams per symbol we keep
    chunk size small so the URL stays short and subscriptions all register.
    """
    per_chunk = max(1, min(per_chunk, 12))
    return [symbols[i : i + per_chunk] for i in range(0, len(symbols), per_chunk)]


async def _rest_json(session: "aiohttp.ClientSession", url: str, params: Dict[str, Any]) -> Any:
    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
        resp.raise_for_status()
        return await resp.json()


async def bootstrap_symbol(session: "aiohttp.ClientSession", engine: ScalpEngine, symbol: str) -> None:
    """Fetch HISTORY_BOOTSTRAP candles and an order-book snapshot for one symbol.

    Runs fully async and never blocks the WS loop — training is pushed to a
    thread executor so heavy sklearn fits don't stall the event loop.
    """
    for tf in TIMEFRAMES:
        try:
            klines = await _rest_json(
                session, BINANCE_REST_KLINES,
                {"symbol": symbol, "interval": tf, "limit": HISTORY_BOOTSTRAP},
            )
            for k in klines:
                c = Candle(
                    ts=int(k[0]),
                    open=float(k[1]),
                    high=float(k[2]),
                    low=float(k[3]),
                    close=float(k[4]),
                    volume=float(k[5]),
                    closed=True,
                )
                engine.update_candle(symbol, tf, c)
            # As soon as we have 1m candles, seed last_price so the UI shows
            # something before the first WS tick arrives.
            if tf == PRIMARY_TF and klines:
                try:
                    seed = float(klines[-1][4])
                    if seed > 0:
                        engine.update_tick_price(symbol, seed, src="seed")
                except Exception:
                    pass
        except Exception as exc:
            log_warn(f"bootstrap {symbol} {tf} failed:", exc)
    # order book
    try:
        depth = await _rest_json(session, BINANCE_REST_DEPTH, {"symbol": symbol, "limit": 20})
        bids = [(float(p), float(q)) for p, q in depth.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in depth.get("asks", [])]
        engine.update_book(symbol, bids, asks)
    except Exception as exc:
        log_warn(f"depth bootstrap {symbol} failed:", exc)
    # Train models with the historical data we just loaded — OFF THE EVENT LOOP
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, engine.bootstrap_train, symbol)
    except Exception as exc:
        log_warn(f"bootstrap_train {symbol} failed:", exc)
    engine.bootstrap_done += 1


async def binance_bootstrap_all(engine: ScalpEngine) -> None:
    if not _AIOHTTP_OK:
        log_warn("aiohttp not available; skipping REST bootstrap")
        return
    timeout = aiohttp.ClientTimeout(total=20, connect=10)
    conn = aiohttp.TCPConnector(limit=10, ttl_dns_cache=300)
    async with aiohttp.ClientSession(
        headers={"User-Agent": "scalp-predictor/1.0"},
        timeout=timeout, connector=conn,
    ) as session:
        sem = asyncio.Semaphore(6)

        async def _one(sym: str) -> None:
            async with sem:
                try:
                    await bootstrap_symbol(session, engine, sym)
                except Exception as exc:
                    log_warn(f"bootstrap outer {sym} failed:", exc)
                    engine.bootstrap_done += 1

        await asyncio.gather(*[_one(s) for s in engine.symbols])
    log_info(f"bootstrap complete: {engine.bootstrap_done}/{engine.bootstrap_total}")


def _parse_kline_event(msg: Dict[str, Any]) -> Tuple[str, str, Candle]:
    data = msg.get("data", {})
    k = data.get("k", {})
    symbol = data.get("s", "")
    tf = k.get("i", "")
    c = Candle(
        ts=int(k.get("t", 0)),
        open=float(k.get("o", 0) or 0),
        high=float(k.get("h", 0) or 0),
        low=float(k.get("l", 0) or 0),
        close=float(k.get("c", 0) or 0),
        volume=float(k.get("v", 0) or 0),
        closed=bool(k.get("x", False)),
    )
    return symbol, tf, c


def _parse_agg_trade(msg: Dict[str, Any]) -> Tuple[str, float, bool]:
    data = msg.get("data", {})
    symbol = data.get("s", "")
    qty = float(data.get("q", 0) or 0)
    # m = true  => the buyer is the market maker, so the aggressive side is SELL
    is_buy = not bool(data.get("m", True))
    return symbol, qty, is_buy


def _parse_depth20(msg: Dict[str, Any]) -> Tuple[str, List[Tuple[float, float]], List[Tuple[float, float]]]:
    data = msg.get("data", {})
    symbol = data.get("s", "")
    bids = [(float(p), float(q)) for p, q in data.get("b", [])]
    asks = [(float(p), float(q)) for p, q in data.get("a", [])]
    return symbol, bids, asks


def _parse_mark_price(msg: Dict[str, Any]) -> Tuple[str, float]:
    data = msg.get("data", {})
    symbol = data.get("s", "")
    price = float(data.get("p", 0) or 0)
    return symbol, price


def _parse_book_ticker(msg: Dict[str, Any]) -> Tuple[str, float, float, float]:
    """bookTicker: every best bid/ask change. This is our TICK SOURCE.

    Returns (symbol, best_bid, best_ask, mid).
    """
    data = msg.get("data", {})
    symbol = data.get("s", "")
    try:
        b = float(data.get("b", 0) or 0)
        a = float(data.get("a", 0) or 0)
    except Exception:
        b, a = 0.0, 0.0
    mid = (a + b) / 2.0 if (a > 0 and b > 0) else max(a, b)
    return symbol, b, a, mid


async def _binance_ws_connection(
    engine: ScalpEngine,
    chunk: List[str],
    chunk_id: int,
    stop_evt: asyncio.Event,
) -> None:
    """One WebSocket connection handling a chunk of symbols.

    Each connection subscribes to ~8 symbols × 6 streams = ~48 streams, which
    keeps the URL small and every subscription registers reliably.
    """
    url = _ws_url_for(chunk)
    backoff_i = 0
    while not stop_evt.is_set():
        try:
            log_info(f"WS[{chunk_id}] connecting  syms={len(chunk)}  streams={len(chunk)*6}")
            async with websockets.connect(
                url,
                ping_interval=WS_PING_INTERVAL,
                ping_timeout=WS_PING_INTERVAL,
                max_size=2 ** 22,
                open_timeout=15,
                close_timeout=5,
            ) as ws:
                # mark connection "open" only if we see real messages
                backoff_i = 0
                got_first = False
                while not stop_evt.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=WS_RECV_TIMEOUT)
                    except asyncio.TimeoutError:
                        log_warn(f"WS[{chunk_id}] recv timeout; pinging")
                        try:
                            pong = await ws.ping()
                            await asyncio.wait_for(pong, timeout=10)
                            continue
                        except Exception:
                            raise
                    if not got_first:
                        got_first = True
                        engine.ws_connections_open += 1
                        if engine.ws_connections_open >= 1:
                            engine.ws_status = "OPEN"
                        log_info(f"WS[{chunk_id}] first message received")
                    now = time.time()
                    engine.ws_last_msg_ts = now
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    stream = msg.get("stream", "")
                    tag = stream.split("@", 1)[-1] if "@" in stream else stream
                    engine.stream_counts[tag] = engine.stream_counts.get(tag, 0) + 1
                    try:
                        if "kline" in stream:
                            sym, tf, c = _parse_kline_event(msg)
                            engine.update_candle(sym, tf, c)
                            # price also updates from kline.close (tick)
                            if c.close > 0:
                                engine.update_tick_price(sym, c.close, src="kline")
                        elif "bookTicker" in stream:
                            sym, b, a, mid = _parse_book_ticker(msg)
                            if mid > 0:
                                engine.update_book_top(sym, b, a)
                                # bookTicker is the fastest tick source
                                engine.update_tick_price(sym, mid, src="book")
                        elif "aggTrade" in stream:
                            data = msg.get("data", {})
                            sym = data.get("s", "")
                            qty = float(data.get("q", 0) or 0)
                            price = float(data.get("p", 0) or 0)
                            is_buy = not bool(data.get("m", True))
                            if qty > 0:
                                engine.update_trade(sym, qty, is_buy)
                            if price > 0:
                                engine.update_tick_price(sym, price, src="trade")
                        elif "depth" in stream:
                            sym, bids, asks = _parse_depth20(msg)
                            engine.update_book(sym, bids, asks)
                    except Exception as exc:
                        engine.last_errors.append(f"ws[{chunk_id}] dispatch: {exc}")
                        log_warn(f"WS[{chunk_id}] dispatch error:", exc)
                # after `while` exits we close normally
                engine.ws_connections_open = max(0, engine.ws_connections_open - 1)
        except Exception as exc:
            engine.ws_reconnects += 1
            engine.ws_connections_open = max(0, engine.ws_connections_open - 1)
            if engine.ws_connections_open == 0:
                engine.ws_status = "RECONNECTING"
            engine.last_errors.append(f"ws[{chunk_id}]: {exc}")
            log_warn(f"WS[{chunk_id}] error:", exc)
            delay = RECONNECT_BACKOFF[min(backoff_i, len(RECONNECT_BACKOFF) - 1)]
            backoff_i += 1
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass


async def binance_ws_loop(engine: ScalpEngine, stop_evt: asyncio.Event) -> None:
    """Spawn one WS connection per chunk of symbols and run them in parallel."""
    if not _WEBSOCKETS_OK:
        log_err("websockets library is not available; cannot stream live data")
        engine.ws_status = "DISABLED"
        return
    chunks = _chunk_symbols(engine.symbols, per_chunk=8)
    engine.ws_status = "CONNECTING"
    log_info(f"WS starting {len(chunks)} parallel connections "
             f"(~{len(chunks[0]) if chunks else 0} syms each)")
    tasks = [
        asyncio.create_task(_binance_ws_connection(engine, ch, i, stop_evt))
        for i, ch in enumerate(chunks)
    ]
    try:
        await stop_evt.wait()
    finally:
        for t in tasks:
            t.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
        engine.ws_status = "STOPPED"


# ═══════════════════════════════════════════════════════════════════════════════
#                              MOCK DATA FEEDER
# ═══════════════════════════════════════════════════════════════════════════════


class MockFeeder:
    """Synthetic OHLCV + book + trades generator for offline testing."""

    def __init__(self, engine: ScalpEngine, seed: int = 42) -> None:
        self.engine = engine
        self.rng = random.Random(seed)
        self.prices: Dict[str, float] = {}
        for s in engine.symbols:
            # deterministic starting price
            h = int(hashlib.sha1(s.encode()).hexdigest(), 16)
            self.prices[s] = 0.1 + (h % 900) * 0.5
        self.trend: Dict[str, float] = {s: 0.0 for s in engine.symbols}
        self.vol_scale: Dict[str, float] = {s: 0.001 + self.rng.random() * 0.004 for s in engine.symbols}
        self.candle_ts: Dict[Tuple[str, str], int] = {}
        self.current_candle: Dict[Tuple[str, str], Candle] = {}

    def _gbm_step(self, sym: str) -> float:
        # drift walk with occasional regime changes
        drift = self.trend[sym]
        vol = self.vol_scale[sym]
        shock = self.rng.gauss(0, 1) * vol
        # regime flip
        if self.rng.random() < 0.001:
            self.trend[sym] *= -0.7
        # small mean-reverting drift
        self.trend[sym] = 0.98 * self.trend[sym] + 0.002 * self.rng.gauss(0, 1)
        pct = drift + shock
        self.prices[sym] = max(1e-8, self.prices[sym] * (1 + pct))
        return self.prices[sym]

    def bootstrap_history(self) -> None:
        """Generate HISTORY_BOOTSTRAP candles for every tf for every symbol."""
        now = int(time.time() // 60 * 60) * 1000
        for sym in self.engine.symbols:
            for tf, tf_ms in (("1m", 60_000), ("3m", 180_000), ("5m", 300_000), ("15m", 900_000)):
                price = self.prices[sym]
                start_ts = now - tf_ms * HISTORY_BOOTSTRAP
                for i in range(HISTORY_BOOTSTRAP):
                    # simulate one closed candle by taking multiple sub-steps
                    o = price
                    h = price
                    l = price
                    for _ in range(6):
                        price = max(1e-8, price * (1 + self.rng.gauss(0, self.vol_scale[sym])))
                        h = max(h, price)
                        l = min(l, price)
                    c = price
                    vol = 500 + self.rng.random() * 5000
                    cdl = Candle(
                        ts=start_ts + i * tf_ms, open=o, high=h, low=l, close=c, volume=vol, closed=True,
                    )
                    self.engine.update_candle(sym, tf, cdl)
                self.prices[sym] = price
            # book snapshot
            mid = self.prices[sym]
            bids = [(mid * (1 - 0.0005 * (i + 1)), self.rng.random() * 100) for i in range(20)]
            asks = [(mid * (1 + 0.0005 * (i + 1)), self.rng.random() * 100) for i in range(20)]
            self.engine.update_book(sym, bids, asks)
            # Train on historical data
            try:
                self.engine.bootstrap_train(sym)
            except Exception as exc:
                log_warn(f"mock bootstrap_train {sym} failed:", exc)

    async def run(self, stop_evt: asyncio.Event) -> None:
        """Drive the engine with synthetic ticks every ~100 ms."""
        self.engine.ws_status = "MOCK"
        tick = 0
        while not stop_evt.is_set():
            tick += 1
            now_ms = int(time.time() * 1000)
            for sym in self.engine.symbols:
                p = self._gbm_step(sym)
                self.engine.update_mark_price(sym, p)
                # trade
                if self.rng.random() < 0.6:
                    self.engine.update_trade(
                        sym, self.rng.random() * 10,
                        self.rng.random() < 0.5 + 0.3 * math.tanh(self.trend[sym] * 20),
                    )
                # book jitter
                if tick % 5 == 0:
                    mid = p
                    bids = [(mid * (1 - 0.0005 * (i + 1)), self.rng.random() * 100) for i in range(20)]
                    asks = [(mid * (1 + 0.0005 * (i + 1)), self.rng.random() * 100) for i in range(20)]
                    self.engine.update_book(sym, bids, asks)
                # rolling candle for 1m / 3m / 5m / 15m
                for tf, tf_ms in (("1m", 60_000), ("3m", 180_000), ("5m", 300_000), ("15m", 900_000)):
                    ts = (now_ms // tf_ms) * tf_ms
                    key = (sym, tf)
                    cur = self.current_candle.get(key)
                    if cur is None or cur.ts != ts:
                        if cur is not None:
                            cur.closed = True
                            self.engine.update_candle(sym, tf, cur)
                        cur = Candle(ts=ts, open=p, high=p, low=p, close=p, volume=0.0)
                    cur.high = max(cur.high, p)
                    cur.low = min(cur.low, p)
                    cur.close = p
                    cur.volume += self.rng.random() * 5
                    self.current_candle[key] = cur
                    self.engine.update_candle(sym, tf, cur)
            self.engine.ws_last_msg_ts = time.time()
            await asyncio.sleep(0.1)


# ═══════════════════════════════════════════════════════════════════════════════
#                             UI  (Rich Live)
# ═══════════════════════════════════════════════════════════════════════════════


class DashboardUI:
    """Renders the dashboard every UI_REFRESH_SECONDS."""

    def __init__(self, engine: ScalpEngine) -> None:
        self.engine = engine
        self.console = Console()
        self.start_ts = time.time()
        self.mode = "FULL"            # FULL | MINIMAL
        self.focus_symbol: Optional[str] = None
        self.sort_mode = "score"      # "score" | "move" | "confidence"
        self._last_prices: Dict[str, float] = {}

    # --- helpers ------------------------------------------------------------
    def _uptime(self) -> str:
        s = int(time.time() - self.start_ts)
        return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

    def _ws_health_text(self) -> Text:
        e = self.engine
        age = time.time() - e.ws_last_msg_ts if e.ws_last_msg_ts > 0 else 9999
        status = e.ws_status
        color = {
            "OPEN": "bright_green", "MOCK": "cyan", "CONNECTING": "yellow",
            "RECONNECTING": "red", "INIT": "grey50", "DISABLED": "red",
            "STOPPED": "grey50",
        }.get(status, "white")
        t = Text()
        t.append(f"WS:{status}", style=f"bold {color}")
        t.append(f"  conn {e.ws_connections_open}", style="white")
        t.append(f"  age:{age:4.1f}s", style="white")
        t.append(f"  recs:{e.ws_reconnects}", style="yellow")
        t.append(f"  ticks/s:{e.ticks_per_second():4.0f}", style="bright_cyan")
        t.append(f"  boot:{e.bootstrap_done}/{e.bootstrap_total}",
                 style="bright_green" if e.bootstrap_done >= e.bootstrap_total else "yellow")
        return t

    def _score_bar(self, score: float, width: int = 14) -> Text:
        filled = int(round(width * clamp(score / 100.0, 0.0, 1.0)))
        bar = "█" * filled + "░" * (width - filled)
        color = (
            "bright_green" if score >= 80 else
            "green" if score >= 65 else
            "yellow" if score >= 50 else
            "red"
        )
        t = Text()
        t.append(bar, style=color)
        t.append(f" {score:5.1f}", style="white")
        return t

    def _direction_cell(self, d: str) -> Text:
        if d == "LONG":
            return Text("LONG ", style="bold bright_green")
        if d == "SHORT":
            return Text("SHORT", style="bold bright_red")
        return Text("NEUTR", style="bold grey62")

    def _price_cell(self, sym: str, price: float, flash: int) -> Text:
        prev = self._last_prices.get(sym)
        self._last_prices[sym] = price
        s = fmt_price(price)
        if flash > 0 or (prev is not None and price > prev):
            arrow = " ↑"
            style = "bold bright_green"
        elif flash < 0 or (prev is not None and price < prev):
            arrow = " ↓"
            style = "bold bright_red"
        else:
            arrow = "  "
            style = "white"
        return Text(f"{s}{arrow}", style=style)



    # --- panels -------------------------------------------------------------

    def header_panel(self) -> Panel:
        e = self.engine
        t = Text()
        t.append(f"{APP_NAME} ", style="bold bright_white")
        t.append(f"v{APP_VERSION}  ", style="grey66")
        t.append(f"[{RUNTIME_MODE.upper()}] ", style="bold magenta")
        t.append(f"  uptime={self._uptime()}  ", style="cyan")
        t.append(f"now={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ", style="white")
        t.append("   ")
        t.append(self._ws_health_text())
        t.append(f"   latency={e.ws_latency_ms:4.0f}ms", style="yellow")
        return Panel(Align.left(t), border_style="bright_blue", box=DOUBLE, padding=(0, 1))

    def _change_pct(self, st: SymbolState) -> float:
        if st.candles_1m.length() < 2:
            return 0.0
        c = st.candles_1m.close_arr()
        if c[-2] == 0:
            return 0.0
        return 100.0 * (c[-1] / c[-2] - 1.0)

    def main_table(self) -> Table:
        sort_key = {
            "score": lambda s: s.final_score,
            "move":  lambda s: abs(s.predicted_move_pct),
            "confidence": lambda s: s.prediction_confidence,
        }.get(self.sort_mode, lambda s: s.final_score)
        # Sort: symbols that already have price first (real data), then the rest
        rows = sorted(
            self.engine.states.values(),
            key=lambda s: (s.last_price <= 0, -sort_key(s)),
        )
        rows = rows[:TOP_N_VISIBLE]
        tbl = Table(
            title=f"TOP {TOP_N_VISIBLE} SETUPS  (sort: {self.sort_mode})",
            box=ROUNDED, border_style="bright_blue",
            title_style="bold bright_cyan", header_style="bold white on grey11",
            show_lines=False, expand=True,
        )
        tbl.add_column("Symbol", style="bold bright_white", width=10)
        tbl.add_column("Price", justify="right", width=14)
        tbl.add_column("Δ%", justify="right", width=8)
        tbl.add_column("Score", justify="left", width=20)
        tbl.add_column("Dir", justify="center", width=6)
        tbl.add_column("Conf%", justify="right", width=6)
        tbl.add_column("Move", justify="right", width=8)
        tbl.add_column("Target", justify="right", width=13)
        tbl.add_column("1:1", justify="center", width=4)
        tbl.add_column("Ticks", justify="right", width=6)
        for st in rows:
            # Use last_price; if zero, fall back to book mid so the UI is never empty
            px = st.last_price if st.last_price > 0 else st.book.mid()
            ch = self._change_pct(st)
            ch_style = "bright_green" if ch >= 0 else "bright_red"
            move_style = (
                "bright_green" if st.predicted_move_pct > 0 else
                "bright_red" if st.predicted_move_pct < 0 else "grey62"
            )
            tbl.add_row(
                st.symbol,
                self._price_cell(st.symbol, px, st.flash),
                Text(f"{ch:+.2f}%", style=ch_style),
                self._score_bar(st.final_score),
                self._direction_cell(st.direction),
                Text(f"{st.prediction_confidence:4.0f}", style="white"),
                Text(pct(st.predicted_move_pct), style=move_style),
                Text(fmt_price(st.target_price), style="cyan"),
                Text("YES", style="bold bright_green") if st.setup_valid else Text("—", style="grey50"),
                Text(f"{st.tick_count}", style="bright_cyan"),
            )
        return tbl

    def focus_panel(self) -> Panel:
        # pick focus symbol
        if self.focus_symbol and self.focus_symbol in self.engine.states:
            st = self.engine.states[self.focus_symbol]
        else:
            rows = sorted(
                self.engine.states.values(),
                key=lambda s: (s.last_price <= 0, -s.final_score),
            )
            st = rows[0] if rows else None
        if st is None:
            return Panel(Text("No data yet"), title="FOCUS", border_style="grey62")
        px = st.last_price if st.last_price > 0 else st.book.mid()
        age_ms = int((time.time() - st.last_tick_ts) * 1000) if st.last_tick_ts > 0 else -1
        body = Table.grid(expand=True, padding=(0, 2))
        body.add_column(justify="left", style="bold bright_white", width=18)
        body.add_column(justify="left", style="white")
        body.add_row("Symbol:", Text(st.symbol, style="bold bright_cyan"))
        body.add_row("Price:", self._price_cell(st.symbol, px, st.flash))
        body.add_row("Best Bid/Ask:",
                     Text(f"{fmt_price(st.book.best_bid())} / {fmt_price(st.book.best_ask())}",
                          style="grey74"))
        body.add_row("Tick Age:",
                     Text(f"{age_ms} ms  (src: {st.last_tick_src or '-'})",
                          style="bright_green" if 0 <= age_ms < 1000 else "yellow"))
        body.add_row("Tick Count:", Text(f"{st.tick_count}", style="bright_cyan"))
        body.add_row("Direction:", self._direction_cell(st.direction))
        body.add_row("Confidence:", Text(f"{st.prediction_confidence:5.1f}%", style="bright_white"))
        body.add_row("Predicted Move:",
                     Text(pct(st.predicted_move_pct),
                          style="bright_green" if st.predicted_move_pct > 0 else "bright_red"))
        body.add_row("Target Price:", Text(fmt_price(st.target_price), style="bright_cyan"))
        body.add_row("Invalidation:", Text(fmt_price(st.invalidation_price), style="bright_magenta"))
        body.add_row("Time Horizon:",
                     Text(st.last_prediction.time_horizon if st.last_prediction else "-",
                          style="yellow"))
        body.add_row("Final Score:", self._score_bar(st.final_score, width=20))
        body.add_row("1.5%/1.5% Setup:",
                     Text("VALID", style="bold bright_green") if st.setup_valid else
                     Text("not valid", style="grey58"))
        if st.setup_details:
            reason = st.setup_details.get("reason", "-")
            body.add_row("Setup Reason:", Text(str(reason), style="grey74"))
            body.add_row("Clearance Up/Dn:",
                Text(f"{st.setup_details.get('clearance_up_pct',0):.2f}% / {st.setup_details.get('clearance_dn_pct',0):.2f}%"))
        return Panel(body, title=f"FOCUS — {st.symbol}", border_style="bright_magenta", box=ROUNDED)

    def prediction_panel(self) -> Panel:
        if self.focus_symbol and self.focus_symbol in self.engine.states:
            st = self.engine.states[self.focus_symbol]
        else:
            rows = sorted(self.engine.states.values(), key=lambda s: s.final_score, reverse=True)
            st = rows[0] if rows else None
        if st is None or st.last_prediction is None:
            return Panel(Text("awaiting prediction..."), title="PREDICTION", border_style="grey62")
        p = st.last_prediction
        t = Table.grid(expand=True, padding=(0, 1))
        t.add_column(justify="left", style="bold bright_white")
        t.add_column(justify="left", style="white")
        t.add_row("Direction", self._direction_cell(p.direction))
        t.add_row("Confidence", Text(f"{p.confidence:5.1f}%", style="bright_white"))
        t.add_row("Predicted Move", Text(pct(p.predicted_move_pct), style=
            "bright_green" if p.predicted_move_pct > 0 else "bright_red"))
        t.add_row("Target", Text(fmt_price(p.target_price), style="bright_cyan"))
        t.add_row("Invalidation", Text(fmt_price(p.invalidation_price), style="bright_magenta"))
        t.add_row("Agreement", Text(f"{100.0*p.model_agreement:4.0f}%", style="yellow"))
        t.add_row("Pred Score", self._score_bar(p.prediction_score, width=18))
        return Panel(t, title="PREDICTION (analysis only — no orders)",
                     border_style="bright_green", box=ROUNDED)

    def explain_panel(self) -> Panel:
        if self.focus_symbol and self.focus_symbol in self.engine.states:
            st = self.engine.states[self.focus_symbol]
        else:
            rows = sorted(self.engine.states.values(), key=lambda s: s.final_score, reverse=True)
            st = rows[0] if rows else None
        if st is None or not st.explain:
            return Panel(Text("no explainability yet"), title="EXPLAIN", border_style="grey62")
        e = st.explain
        t = Table.grid(expand=True, padding=(0, 1))
        t.add_column(justify="left", style="bold white")
        t.add_column(justify="left", style="white")
        tp = e.get("technical_parts", {})
        t.add_row("Structure", Text(f"{tp.get('structure',0):5.1f}"))
        t.add_row("Trend", Text(f"{tp.get('trend',0):5.1f}"))
        t.add_row("Momentum", Text(f"{tp.get('momentum',0):5.1f}"))
        t.add_row("Volatility", Text(f"{tp.get('volatility',0):5.1f}"))
        t.add_row("OrderFlow", Text(f"{tp.get('orderflow',0):5.1f}"))
        t.add_row("Volume", Text(f"{tp.get('volume',0):5.1f}"))
        t.add_row("VWAP", Text(f"{tp.get('vwap',0):5.1f}"))
        pm = e.get("per_model", {})
        if pm:
            def _fmt(d: Dict[str, float]) -> str:
                return f"dn={d.get('down',0):.2f}  ft={d.get('flat',0):.2f}  up={d.get('up',0):.2f}"
            t.add_row("Online", Text(_fmt(pm.get("online", {})), style="cyan"))
            t.add_row("Ensemble", Text(_fmt(pm.get("ensemble", {})), style="bright_blue"))
            t.add_row("Rules", Text(_fmt(pm.get("rules", {})), style="magenta"))
            t.add_row("Blended", Text(_fmt(pm.get("blended", {})), style="bold bright_white"))
        t.add_row("Pred Score", Text(f"{e.get('prediction_score',0):5.1f}"))
        t.add_row("Tech Score", Text(f"{e.get('technical_score',0):5.1f}"))
        t.add_row("Signal Qual", Text(f"{e.get('signal_quality',0):5.2f}"))
        t.add_row("Recent Acc", Text(f"{e.get('recent_accuracy',0):5.2f}"))
        return Panel(t, title="EXPLAINABILITY", border_style="bright_yellow", box=ROUNDED)

    def progress_panel(self) -> Panel:
        strong = sum(
            1 for s in self.engine.states.values()
            if s.final_score >= STRONG_SIGNAL_SCORE and s.direction in ("LONG", "SHORT")
        )
        pct_val = clamp(100.0 * strong / PROGRESS_TARGET_SIGNALS, 0.0, 100.0)
        width = 40
        filled = int(round(width * pct_val / 100.0))
        bar = "█" * filled + "░" * (width - filled)
        if pct_val < 25:
            color = "red"
        elif pct_val < 60:
            color = "yellow"
        elif pct_val < 100:
            color = "blue"
        else:
            color = "bright_green"
        t = Text()
        t.append("GOAL ", style="bold bright_white")
        t.append(bar, style=color)
        t.append(f"  {pct_val:5.1f}%  ", style="bold white")
        t.append(f"({strong}/{PROGRESS_TARGET_SIGNALS} strong signals)", style="grey66")
        if pct_val >= 100:
            t.append("  ", style="white")
            t.append("[OK]", style="bold bright_green")
        return Panel(Align.center(t), border_style=color, box=HEAVY, padding=(0, 2))

    def model_status_panel(self) -> Panel:
        tbl = Table.grid(expand=True, padding=(0, 1))
        tbl.add_column(justify="left", style="bold white", width=9)
        tbl.add_column(justify="left", style="white", width=14)
        tbl.add_column(justify="left", style="white", width=14)
        tbl.add_column(justify="left", style="white", width=14)
        tbl.add_row("MODEL", "FITTED", "SAMPLES", "ACC")
        # aggregate counts
        online_fit = sum(1 for s in self.engine.states.values() if s.online and s.online.fitted)
        ens_fit = sum(1 for s in self.engine.states.values() if s.ensemble and s.ensemble.fitted)
        online_acc = float(np.mean([s.online.accuracy for s in self.engine.states.values()
                                     if s.online and s.online.samples_seen > 0] or [0.0]))
        ens_acc = float(np.mean([s.ensemble.accuracy for s in self.engine.states.values()
                                  if s.ensemble and s.ensemble.accuracy > 0] or [0.0]))
        online_samples = sum(s.online.samples_seen for s in self.engine.states.values() if s.online)
        tbl.add_row("Online",   f"{online_fit}/{len(self.engine.states)}",
                    f"{online_samples}", f"{online_acc:.2f}")
        tbl.add_row("Ensemble", f"{ens_fit}/{len(self.engine.states)}",
                    "—", f"{ens_acc:.2f}")
        tbl.add_row("Rules",    f"{len(self.engine.states)}/{len(self.engine.states)}",
                    "deterministic", "—")
        return Panel(tbl, title="MODEL STATUS", border_style="bright_cyan", box=ROUNDED)

    def stats_panel(self) -> Panel:
        e = self.engine
        quality = 0.0
        if e.signals_count > 0:
            quality = 100.0 * e.strong_signals / e.signals_count
        tbl = Table.grid(expand=True, padding=(0, 1))
        tbl.add_column(style="bold white")
        tbl.add_column(style="white")
        tbl.add_row("Total Signals", f"{e.signals_count}")
        tbl.add_row("LONG / SHORT", f"{e.long_signals} / {e.short_signals}")
        tbl.add_row("Strong (≥75)", f"{e.strong_signals}")
        tbl.add_row("Quality Rate", f"{quality:5.1f}%")
        tbl.add_row("Symbols", f"{len(e.symbols)}")
        return Panel(tbl, title="SESSION STATS", border_style="bright_magenta", box=ROUNDED)

    def stream_health_panel(self) -> Panel:
        e = self.engine
        tbl = Table.grid(expand=True, padding=(0, 1))
        tbl.add_column(style="bold white")
        tbl.add_column(style="white")
        tbl.add_row("Status", e.ws_status)
        tbl.add_row("Reconnects", f"{e.ws_reconnects}")
        total_msgs = sum(e.stream_counts.values()) or 1
        for k in sorted(e.stream_counts.keys())[:8]:
            v = e.stream_counts[k]
            tbl.add_row(k, f"{v}  ({100*v/total_msgs:4.1f}%)")
        # CPU (approximate via loadavg)
        try:
            la = os.getloadavg()
            tbl.add_row("Load(1m)", f"{la[0]:.2f}")
        except Exception:
            pass
        return Panel(tbl, title="STREAM HEALTH", border_style="bright_yellow", box=ROUNDED)

    def logs_panel(self) -> Panel:
        lines = list(LOG_RING)[-8:]
        body = "\n".join(lines) if lines else "(no logs)"
        return Panel(Text(body, style="grey70"), title="LOGS", border_style="grey39", box=SIMPLE)

    def footer_panel(self) -> Panel:
        t = Text()
        t.append(" Hotkeys: ", style="bold white")
        t.append("q=quit  ", style="bright_red")
        t.append("f=focus  ", style="bright_cyan")
        t.append("m=minimal  ", style="yellow")
        t.append("s=sort  ", style="bright_green")
        t.append("r=refresh  ", style="bright_magenta")
        t.append("l=logs", style="bright_white")
        t.append("   |   ")
        t.append("ANALYSIS + PREDICTION ONLY — NO AUTO TRADING, NO API KEYS",
                 style="bold on grey19")
        return Panel(Align.center(t), border_style="grey46", box=SIMPLE)

    # --- layout -------------------------------------------------------------

    def render(self) -> Layout:
        layout = Layout()
        layout.split(
            Layout(self.header_panel(), name="header", size=3),
            Layout(name="body"),
            Layout(self.progress_panel(), name="progress", size=3),
            Layout(self.footer_panel(), name="footer", size=3),
        )
        body = layout["body"]
        if self.mode == "MINIMAL":
            body.update(self.main_table())
        else:
            body.split_row(
                Layout(self.main_table(), name="table", ratio=3),
                Layout(name="side", ratio=2),
            )
            body["side"].split(
                Layout(self.focus_panel(), name="focus", ratio=3),
                Layout(self.prediction_panel(), name="pred", ratio=2),
                Layout(self.explain_panel(), name="explain", ratio=3),
                Layout(name="bottom", ratio=3),
            )
            body["side"]["bottom"].split_row(
                Layout(self.model_status_panel(), name="mstatus"),
                Layout(self.stats_panel(), name="stats"),
                Layout(self.stream_health_panel(), name="stream"),
            )
        return layout


# ═══════════════════════════════════════════════════════════════════════════════
#                             HOTKEY LISTENER (best-effort)
# ═══════════════════════════════════════════════════════════════════════════════


def _install_hotkey_thread(ui: DashboardUI, stop_evt: asyncio.Event) -> None:
    """Background thread reading stdin for single-char hotkeys.

    Falls back silently if stdin is not a TTY (e.g. piped).
    """
    def _reader() -> None:
        try:
            import tty
            import termios
            fd = sys.stdin.fileno()
            if not os.isatty(fd):
                return
            old = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while not stop_evt.is_set():
                    ch = sys.stdin.read(1)
                    if not ch:
                        time.sleep(0.1)
                        continue
                    ch = ch.lower()
                    if ch == "q":
                        stop_evt.set()
                        break
                    elif ch == "m":
                        ui.mode = "MINIMAL" if ui.mode == "FULL" else "FULL"
                    elif ch == "s":
                        modes = ["score", "move", "confidence"]
                        ui.sort_mode = modes[(modes.index(ui.sort_mode) + 1) % len(modes)]
                    elif ch == "r":
                        LOG_RING.append(f"[{_ts()}] [INFO] manual refresh requested")
                    elif ch == "l":
                        LOG_RING.append(f"[{_ts()}] [INFO] logs toggle (always-on in this build)")
                    elif ch == "f":
                        # Cycle focus through top 5 scored symbols
                        rows = sorted(
                            ui.engine.states.values(),
                            key=lambda s: s.final_score, reverse=True,
                        )[:5]
                        if rows:
                            if ui.focus_symbol is None:
                                ui.focus_symbol = rows[0].symbol
                            else:
                                symbols = [r.symbol for r in rows]
                                try:
                                    idx = symbols.index(ui.focus_symbol)
                                except ValueError:
                                    idx = -1
                                ui.focus_symbol = symbols[(idx + 1) % len(symbols)]
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception as exc:
            log_dbg("hotkey thread disabled:", exc)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()


# ═══════════════════════════════════════════════════════════════════════════════
#                         PREDICTION + EVAL LOOP
# ═══════════════════════════════════════════════════════════════════════════════


async def prediction_loop(engine: ScalpEngine, stop_evt: asyncio.Event) -> None:
    """Periodically run a full prediction pass for every symbol.

    The pass runs inside a thread executor so sklearn computations don't block
    the event loop and the WebSocket can keep ingesting ticks at full speed.
    """
    loop = asyncio.get_event_loop()
    while not stop_evt.is_set():
        t0 = time.time()
        try:
            await loop.run_in_executor(None, engine.run_prediction_pass)
            await loop.run_in_executor(None, engine.evaluate_past_predictions)
        except Exception as exc:
            engine.last_errors.append(f"prediction_loop: {exc}")
            log_warn("prediction_loop error:", exc)
        engine.ws_latency_ms = (
            max(0.0, (time.time() - engine.ws_last_msg_ts) * 1000.0)
            if engine.ws_last_msg_ts > 0 else 0.0
        )
        elapsed = time.time() - t0
        # Target: one full pass per ~1.5 seconds. UI is independent at 2Hz.
        await asyncio.sleep(max(0.3, 1.5 - elapsed))


async def ui_loop(engine: ScalpEngine, ui: DashboardUI, stop_evt: asyncio.Event) -> None:
    # 8 Hz so price flashes are silky and ticks/sec counter looks alive
    with Live(ui.render(), console=ui.console, refresh_per_second=8, screen=True) as live:
        while not stop_evt.is_set():
            try:
                live.update(ui.render())
            except Exception as exc:
                log_warn("ui render failed:", exc)
            await asyncio.sleep(UI_REFRESH_SECONDS)


# ═══════════════════════════════════════════════════════════════════════════════
#                                MAIN / CLI
# ═══════════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"{APP_NAME} — Binance Futures public streams, analysis + prediction only."
    )
    p.add_argument("--mock", action="store_true", help="use synthetic data (no internet required)")
    p.add_argument("--verbose", action="store_true", help="verbose logging to stderr")
    p.add_argument("--symbols", type=str, default="", help="comma-separated override for symbol list")
    p.add_argument("--no-ui", action="store_true", help="skip Rich UI (headless text output)")
    return p.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    global RUNTIME_MODE, VERBOSE_LOG
    RUNTIME_MODE = "mock" if args.mock else "live"
    VERBOSE_LOG = bool(args.verbose)

    symbols = SYMBOLS
    if args.symbols.strip():
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    engine = ScalpEngine(symbols)
    ui = DashboardUI(engine)
    stop_evt = asyncio.Event()

    # signals (SIGINT / SIGTERM -> graceful shutdown)
    loop = asyncio.get_event_loop()

    def _handle_sig(*_: Any) -> None:
        loop.call_soon_threadsafe(stop_evt.set)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _handle_sig)
        except (NotImplementedError, RuntimeError):
            pass

    # hotkeys (only useful when attached to a TTY)
    if not args.no_ui:
        _install_hotkey_thread(ui, stop_evt)

    tasks: List[asyncio.Task] = []
    try:
        if args.mock:
            log_info("MOCK mode: bootstrapping synthetic history …")
            feeder = MockFeeder(engine)
            feeder.bootstrap_history()
            engine.bootstrap_done = engine.bootstrap_total
            tasks.append(asyncio.create_task(feeder.run(stop_evt)))
        else:
            if not _AIOHTTP_OK or not _WEBSOCKETS_OK:
                log_err("Live mode requires aiohttp and websockets.")
                log_err("pip install aiohttp websockets")
                return 2
            # CRITICAL: start the WebSocket BEFORE waiting for REST bootstrap so
            # the UI starts showing live prices within seconds, not minutes.
            log_info("LIVE mode: launching WebSocket + REST bootstrap in parallel …")
            tasks.append(asyncio.create_task(binance_ws_loop(engine, stop_evt)))
            tasks.append(asyncio.create_task(binance_bootstrap_all(engine)))

        tasks.append(asyncio.create_task(prediction_loop(engine, stop_evt)))
        if not args.no_ui:
            tasks.append(asyncio.create_task(ui_loop(engine, ui, stop_evt)))
        else:
            tasks.append(asyncio.create_task(_headless_loop(engine, stop_evt)))

        await stop_evt.wait()
    finally:
        for t in tasks:
            t.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
        log_info("shutdown complete")
    return 0


async def _headless_loop(engine: ScalpEngine, stop_evt: asyncio.Event) -> None:
    """Headless text output (for piped / no-tty environments)."""
    while not stop_evt.is_set():
        rows = sorted(engine.states.values(), key=lambda s: s.final_score, reverse=True)[:10]
        header = (
            f"{_ts()}  WS={engine.ws_status}  "
            f"rec={engine.ws_reconnects}  signals={engine.signals_count}"
        )
        lines = [header, "-" * len(header)]
        for s in rows:
            lines.append(
                f"{s.symbol:10s}  {fmt_price(s.last_price):>14s}  "
                f"{s.direction:5s}  conf={s.prediction_confidence:5.1f}%  "
                f"move={pct(s.predicted_move_pct):>7s}  score={s.final_score:5.1f}"
            )
        print("\n".join(lines), flush=True)
        await asyncio.sleep(2.0)


def main() -> int:
    args = parse_args()
    try:
        return asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # pragma: no cover
        traceback.print_exc()
        print(f"[FATAL] {exc}", file=sys.stderr)
        return 1


# ═══════════════════════════════════════════════════════════════════════════════
#                          SELF-TESTS (sanity checks)
# ═══════════════════════════════════════════════════════════════════════════════
#
# These light-weight checks are invoked only when the module is executed with
# the env variable SCALP_SELFTEST=1. They exercise the indicator math and the
# feature-engineering pipeline against a deterministic mock candle series.
#
# ═══════════════════════════════════════════════════════════════════════════════


def _selftest() -> int:
    log_info("Running self-tests…")
    rng = np.random.default_rng(0)
    close = np.cumsum(rng.standard_normal(300)) + 100.0
    high = close + rng.random(300)
    low = close - rng.random(300)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = rng.random(300) * 1000

    # indicator sanity
    assert ind_sma(close, 20).shape == close.shape
    assert ind_ema(close, 21).shape == close.shape
    assert ind_rsi(close).shape == close.shape
    m, s, h = ind_macd(close)
    assert m.shape == close.shape
    u, mid, lo = ind_bollinger(close)
    assert u.shape == close.shape
    atr = ind_atr(high, low, close)
    assert atr.shape == close.shape
    vwap = ind_vwap(high, low, close, vol)
    assert vwap.shape == close.shape
    assert ind_stoch_rsi(close).shape == close.shape
    assert ind_cci(high, low, close).shape == close.shape
    assert ind_williams_r(high, low, close).shape == close.shape
    assert ind_supertrend(high, low, close)[0].shape == close.shape
    assert ind_adx(high, low, close)[0].shape == close.shape
    assert ind_parabolic_sar(high, low).shape == close.shape
    assert ind_obv(close, vol).shape == close.shape
    assert ind_donchian(high, low)[0].shape == close.shape
    assert ind_keltner(high, low, close)[0].shape == close.shape
    _ = ind_pivots_classic(high, low, close)
    _ = ind_pivots_fib(high, low, close)
    _ = ind_pivots_camarilla(high, low, close)
    assert ind_roc(close).shape == close.shape
    assert ind_momentum(close).shape == close.shape
    ich = ind_ichimoku(high, low, close)
    assert ich["span_a"].shape == close.shape
    assert ind_volume_ma(vol).shape == vol.shape
    assert ind_relative_volume(vol).shape == vol.shape

    # market structure
    assert isinstance(ms_bos(high, low, close), dict)
    assert isinstance(ms_choch(high, low, close), str)
    assert isinstance(ms_hh_hl_lh_ll(high, low), str)
    assert pa_engulfing(open_, close, high, low) in ("BULL_ENG", "BEAR_ENG", "NONE")
    assert pa_pin_bar(open_, close, high, low) in ("BULL_PIN", "BEAR_PIN", "NONE")
    assert isinstance(pa_doji(open_, close, high, low), bool)
    assert pa_hammer(open_, close, high, low) in ("HAMMER", "INV_HAMMER", "NONE")

    # feature engineering end-to-end
    series = CandleSeries()
    for i in range(300):
        series.upsert(Candle(
            ts=i * 60_000, open=float(open_[i]), high=float(high[i]),
            low=float(low[i]), close=float(close[i]), volume=float(vol[i]), closed=True,
        ))
    book = OrderBook()
    book.set(
        [(close[-1] - 0.01 * i, 1.0) for i in range(20)],
        [(close[-1] + 0.01 * i, 1.0) for i in range(20)],
    )
    stats = TradeStats()
    for _ in range(100):
        stats.add(time.time(), 1.0, True)
    fv = compute_feature_vector("TESTUSDT", series, book, stats)
    assert fv.values, "empty feature vector"
    missing = [k for k in FEATURE_NAMES if k not in fv.values]
    assert not missing, f"missing features: {missing}"

    # rule engine probabilities
    rules = RuleEngine()
    probs = rules.predict_from_features(fv.values)
    assert abs(sum(probs.values()) - 1.0) < 1e-6

    # meta-ensemble
    d, c, b, a = meta_ensemble(
        {"down": 0.2, "flat": 0.2, "up": 0.6},
        {"down": 0.1, "flat": 0.2, "up": 0.7},
        probs,
    )
    assert d in ("UP", "DOWN", "FLAT")
    assert 0.0 <= c <= 1.0

    # scoring
    ts_, parts = technical_score(fv.values)
    assert 0 <= ts_ <= 100
    assert all(0 <= parts[k] <= 100 for k in parts)

    log_info("Self-tests OK")
    return 0


if __name__ == "__main__":
    if os.environ.get("SCALP_SELFTEST") == "1":
        sys.exit(_selftest())
    sys.exit(main())

# ═══════════════════════════════════════════════════════════════════════════════
#                           END OF scalp_predictor.py
# ═══════════════════════════════════════════════════════════════════════════════
