"""Tests for multi-format log parsing."""

from log_anomaly_detector.parser import parse_log_lines


def test_parse_json_lines() -> None:
    lines = [
        '{"timestamp": "2026-12-12T10:00:01Z", "service": "api", "level": "INFO", "method": "GET", "endpoint": "/users", "status": 200, "latency_ms": 24.5, "ip": "10.0.0.1"}',
        '{"@timestamp": "2026-12-12T10:00:05Z", "app": "checkout", "severity": "ERROR", "path": "/pay", "status_code": 502, "duration": "1.25s", "error": "upstream down"}',
    ]
    df, stats = parse_log_lines(lines, log_format="json")
    assert stats.total_lines == 2
    assert stats.parsed_lines == 2
    assert stats.failed_lines == 0
    assert list(df["service"]) == ["api", "checkout"]
    assert list(df["status"]) == [200, 502]
    assert df.loc[1, "latency_ms"] == 1250.0
    assert df.loc[1, "message"] == "upstream down"


def test_parse_nginx_extended_and_standard_lines() -> None:
    lines = [
        '10.0.0.2 - - [12/Dec/2026:10:01:00 +0000] "GET /health HTTP/1.1" 200 128 "-" "kube-probe/1.28" 0.015',
        '10.0.0.3 - - [12/Dec/2026:10:01:05 +0000] "POST /checkout/pay HTTP/1.1" 503 512 "-" "curl/8.4" rt=1.420 service=checkout-service',
    ]
    df, stats = parse_log_lines(lines, log_format="nginx")
    assert stats.parsed_lines == 2
    assert df.loc[0, "service"] == "nginx"
    assert df.loc[0, "latency_ms"] == 15.0
    assert df.loc[1, "service"] == "checkout-service"
    assert df.loc[1, "status"] == 503
    assert df.loc[1, "latency_ms"] == 1420.0


def test_parse_auto_handles_mixed_and_malformed_lines() -> None:
    lines = [
        "",
        "not a valid log line at all",
        '{"timestamp": "2026-12-12T10:00:00Z", "service": "auth", "status": 200, "latency_ms": 18.0}',
        '2026-12-12T10:00:10Z ERROR [auth] POST /oauth/token status=500 latency=950.2ms ip=10.1.2.3 db timeout',
        '10.1.2.4 - - [12/Dec/2026:10:00:15 +0000] "GET /items HTTP/1.1" 404 64 "-" "Mozilla/5.0" 0.030',
    ]
    df, stats = parse_log_lines(lines, log_format="auto")
    assert stats.total_lines == 5
    assert stats.empty_lines == 1
    assert stats.failed_lines == 1
    assert stats.parsed_lines == 3
    assert list(df["service"]) == ["auth", "auth", "nginx"]
    assert list(df["status"]) == [200, 500, 404]


def test_parse_empty_returns_empty_dataframe() -> None:
    df, stats = parse_log_lines([], log_format="auto")
    assert df.empty
    assert stats.total_lines == 0
    assert stats.success_rate == 1.0
