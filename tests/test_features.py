"""Tests for Pandas time-window feature engineering."""

import pandas as pd

from log_anomaly_detector.features import ML_FEATURE_COLUMNS, build_window_features
from log_anomaly_detector.parser import parse_log_lines


def test_build_window_features_aggregations_and_causal_rolling() -> None:
    lines = [
        # Minute 1: healthy
        '{"timestamp": "2026-12-12T10:00:05Z", "service": "api", "status": 200, "latency_ms": 20.0, "endpoint": "/a", "ip": "1.1.1.1"}',
        '{"timestamp": "2026-12-12T10:00:25Z", "service": "api", "status": 200, "latency_ms": 40.0, "endpoint": "/b", "ip": "1.1.1.2"}',
        '{"timestamp": "2026-12-12T10:00:45Z", "service": "api", "status": 404, "latency_ms": 60.0, "endpoint": "/c", "ip": "1.1.1.1"}',
        # Minute 2: error + latency spike
        '{"timestamp": "2026-12-12T10:01:05Z", "service": "api", "status": 500, "latency_ms": 1000.0, "endpoint": "/a", "ip": "1.1.1.3"}',
        '{"timestamp": "2026-12-12T10:01:35Z", "service": "api", "status": 502, "latency_ms": 2000.0, "endpoint": "/a", "ip": "1.1.1.3"}',
    ]
    logs_df, _ = parse_log_lines(lines, log_format="json")
    features = build_window_features(logs_df, window_size="1min", group_by_service=True)

    assert len(features) == 2
    for col in ML_FEATURE_COLUMNS:
        assert col in features.columns

    w0 = features.iloc[0]
    assert w0["request_count"] == 3
    assert w0["error_4xx_count"] == 1
    assert w0["error_5xx_count"] == 0
    assert w0["error_rate"] == 0.0
    assert w0["unique_endpoints"] == 3
    assert w0["unique_ips"] == 2

    w1 = features.iloc[1]
    assert w1["request_count"] == 2
    assert w1["error_5xx_count"] == 2
    assert w1["error_rate"] == 1.0
    # Causal rolling baseline for minute 2 should equal minute 1's error_rate (0.0)
    assert w1["rolling_error_rate_mean"] == 0.0
    assert w1["error_rate_delta"] == 1.0
    assert w1["latency_p95_ms"] > 1900.0


def test_build_window_features_empty_input() -> None:
    empty_logs = pd.DataFrame(
        columns=["timestamp", "service", "level", "method", "endpoint", "status", "latency_ms", "ip", "bytes_sent", "message"]
    )
    features = build_window_features(empty_logs)
    assert features.empty
    for col in ML_FEATURE_COLUMNS:
        assert col in features.columns
