"""Time-window aggregation and feature engineering with Pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd

ML_FEATURE_COLUMNS = [
    "request_count",
    "requests_per_sec",
    "error_4xx_count",
    "error_5xx_count",
    "error_rate",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_max_ms",
    "latency_std_ms",
    "unique_endpoints",
    "unique_ips",
    "error_rate_delta",
    "latency_p95_ratio",
    "traffic_ratio",
]

OUTPUT_COLUMNS = [
    "window_start",
    "service",
    *ML_FEATURE_COLUMNS,
    "error_level_count",
    "error_count",
    "bytes_mean",
    "rolling_error_rate_mean",
    "rolling_latency_p95_mean",
    "rolling_request_count_mean",
]


def _window_seconds(window_size: str) -> float:
    td = pd.to_timedelta(window_size)
    return max(td.total_seconds(), 1.0)


def _add_rolling_baseline_features(
    features: pd.DataFrame,
    rolling_windows: int,
) -> pd.DataFrame:
    """Compute causal rolling baseline comparisons per service without leakage."""
    df = features.sort_values(["service", "window_start"]).copy()

    grouped = df.groupby("service", sort=False)

    # Shift by 1 so the current window is compared strictly against prior windows
    df["rolling_error_rate_mean"] = grouped["error_rate"].transform(
        lambda s: s.shift(1).rolling(rolling_windows, min_periods=1).mean()
    )
    df["rolling_latency_p95_mean"] = grouped["latency_p95_ms"].transform(
        lambda s: s.shift(1).rolling(rolling_windows, min_periods=1).mean()
    )
    df["rolling_request_count_mean"] = grouped["request_count"].transform(
        lambda s: s.shift(1).rolling(rolling_windows, min_periods=1).mean()
    )

    df["rolling_error_rate_mean"] = df["rolling_error_rate_mean"].fillna(df["error_rate"])
    df["rolling_latency_p95_mean"] = df["rolling_latency_p95_mean"].fillna(df["latency_p95_ms"])
    df["rolling_request_count_mean"] = df["rolling_request_count_mean"].fillna(df["request_count"])

    df["error_rate_delta"] = df["error_rate"] - df["rolling_error_rate_mean"]
    df["latency_p95_ratio"] = (df["latency_p95_ms"] + 1.0) / (df["rolling_latency_p95_mean"] + 1.0)
    df["traffic_ratio"] = (df["request_count"] + 1.0) / (df["rolling_request_count_mean"] + 1.0)
    return df


def build_window_features(
    logs_df: pd.DataFrame,
    window_size: str = "1min",
    group_by_service: bool = True,
    rolling_baseline_windows: int = 10,
) -> pd.DataFrame:
    """Aggregate normalized log records into time-window feature vectors.

    Parameters
    ----------
    logs_df:
        Normalized log DataFrame produced by ``parser.parse_log_lines``.
    window_size:
        Pandas frequency offset string (e.g. ``'30s'``, ``'1min'``, ``'5min'``).
    group_by_service:
        If True, windows are grouped per ``service``; otherwise all logs are
        aggregated under ``service='all'``.
    rolling_baseline_windows:
        Lookback window count for causal rolling baseline ratios and deltas.
    """
    if logs_df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    work = logs_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    if not group_by_service or "service" not in work.columns:
        work["service"] = "all"

    work["is_4xx"] = ((work["status"] >= 400) & (work["status"] < 500)).astype("int64")
    work["is_5xx"] = (work["status"] >= 500).astype("int64")
    work["is_error_level"] = work["level"].isin(["ERROR", "CRITICAL", "FATAL"]).astype("int64")
    work["is_error"] = ((work["is_5xx"] == 1) | (work["is_error_level"] == 1)).astype("int64")
    work["window_start"] = work["timestamp"].dt.floor(window_size)

    window_secs = _window_seconds(window_size)

    grouped = work.groupby(["service", "window_start"], sort=True, as_index=False)
    agg = grouped.agg(
        request_count=("status", "count"),
        error_4xx_count=("is_4xx", "sum"),
        error_5xx_count=("is_5xx", "sum"),
        error_level_count=("is_error_level", "sum"),
        error_count=("is_error", "sum"),
        latency_mean_ms=("latency_ms", "mean"),
        latency_p50_ms=("latency_ms", lambda s: float(np.percentile(s, 50))),
        latency_p95_ms=("latency_ms", lambda s: float(np.percentile(s, 95))),
        latency_p99_ms=("latency_ms", lambda s: float(np.percentile(s, 99))),
        latency_max_ms=("latency_ms", "max"),
        latency_std_ms=("latency_ms", lambda s: float(s.std(ddof=0))),
        bytes_mean=("bytes_sent", "mean"),
        unique_endpoints=("endpoint", "nunique"),
        unique_ips=("ip", lambda s: int(s[s != ""].nunique())),
    )

    agg["requests_per_sec"] = agg["request_count"] / window_secs
    agg["error_rate"] = np.where(
        agg["request_count"] > 0,
        agg["error_count"] / agg["request_count"],
        0.0,
    )

    agg = _add_rolling_baseline_features(agg, rolling_windows=rolling_baseline_windows)
    agg = agg.sort_values(["window_start", "service"]).reset_index(drop=True)
    return agg[OUTPUT_COLUMNS]
