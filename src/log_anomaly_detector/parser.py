"""Multi-format server log parser into normalized Pandas DataFrames."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

LogFormat = Literal["auto", "nginx", "json", "syslog"]

# Matches Nginx/Apache combined logs with optional trailing latency fields such as:
#   127.0.0.1 - - [12/Dec/2026:10:00:01 +0000] "GET /api/items HTTP/1.1" 200 512 "-" "curl/8.0" 0.045
#   127.0.0.1 - user [12/Dec/2026:10:00:01 +0000] "POST /pay HTTP/1.1" 502 120 "-" "Mozilla" rt=1.420 service=checkout
NGINX_PATTERN = re.compile(
    r'^(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<timestamp>[^\]]+)\]\s+'
    r'"(?P<method>[A-Z]+)\s+(?P<endpoint>\S+)(?:\s+HTTP/[\d.]+)?"\s+'
    r'(?P<status>\d{3})\s+(?P<bytes>\d+|-)'
    r'(?:\s+"[^"]*"\s+"[^"]*")?'
    r'(?P<extra>.*)$'
)

# Matches structured application / syslog lines:
#   2026-12-12T10:15:30Z ERROR [checkout-service] POST /api/pay status=502 latency=1420.5ms ip=10.0.0.5 timeout
#   2026-12-12 10:15:30,123 INFO api-gateway GET /health 200 12.4ms
SYSLOG_PATTERN = re.compile(
    r'^(?P<timestamp>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+'
    r'(?P<level>DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\s+'
    r'(?:\[(?P<service>[^\]]+)\]\s+)?'
    r'(?P<rest>.+)$',
    re.IGNORECASE,
)

KV_LATENCY_RE = re.compile(
    r'(?:latency_ms|latency|rt|request_time|duration_ms|duration)\s*=\s*(?P<val>\d+(?:\.\d+)?)(?P<unit>ms|s)?',
    re.IGNORECASE,
)
KV_STATUS_RE = re.compile(r'(?:status|code)\s*=\s*(?P<val>\d{3})', re.IGNORECASE)
KV_SERVICE_RE = re.compile(r'(?:service|svc|app)\s*=\s*(?P<val>[A-Za-z0-9_.-]+)', re.IGNORECASE)
KV_IP_RE = re.compile(r'(?:ip|client_ip)\s*=\s*(?P<val>\S+)', re.IGNORECASE)
METHOD_ENDPOINT_RE = re.compile(r'\b(?P<method>GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(?P<endpoint>/\S*)')
INLINE_LATENCY_RE = re.compile(r'(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>ms|s)\b', re.IGNORECASE)
TRAILING_SECONDS_RE = re.compile(r'^\s*(?P<val>\d+(?:\.\d+)?)\s*$')

NORMALIZED_COLUMNS = [
    "timestamp",
    "service",
    "level",
    "method",
    "endpoint",
    "status",
    "latency_ms",
    "ip",
    "bytes_sent",
    "message",
]


@dataclass(slots=True)
class ParseStats:
    """Summary statistics from a log parsing pass."""

    total_lines: int = 0
    parsed_lines: int = 0
    failed_lines: int = 0
    empty_lines: int = 0

    @property
    def success_rate(self) -> float:
        non_empty = self.total_lines - self.empty_lines
        return self.parsed_lines / non_empty if non_empty > 0 else 1.0


def _status_to_level(status: int) -> str:
    if status >= 500:
        return "ERROR"
    if status >= 400:
        return "WARNING"
    return "INFO"


def _level_to_status(level: str) -> int:
    normalized = level.upper()
    if normalized in {"ERROR", "CRITICAL", "FATAL"}:
        return 500
    if normalized in {"WARN", "WARNING"}:
        return 400
    return 200


def _to_ms(value: float, unit: str | None) -> float:
    if unit and unit.lower() == "s":
        return value * 1000.0
    if unit and unit.lower() == "ms":
        return value
    # Heuristic for Nginx request_time when unit is omitted (typically seconds < 60, or >= 100 if ms)
    return value * 1000.0 if value < 60.0 else value


def _parse_timestamp(raw_ts: str | int | float) -> pd.Timestamp:
    if isinstance(raw_ts, (int, float)):
        unit = "ms" if raw_ts > 1e12 else "s"
        return pd.to_datetime(raw_ts, unit=unit, utc=True)

    cleaned = str(raw_ts).strip()
    # Nginx timestamp format: 12/Dec/2026:10:00:01 +0000
    if "/" in cleaned and ":" in cleaned and cleaned[:2].isdigit():
        return pd.to_datetime(cleaned, format="%d/%b/%Y:%H:%M:%S %z", utc=True)

    # Handle comma milliseconds like 2026-12-12 10:15:30,123
    if "," in cleaned and "T" not in cleaned:
        cleaned = cleaned.replace(",", ".")

    ts = pd.to_datetime(cleaned, utc=True)
    if pd.isna(ts):
        raise ValueError(f"Unparseable timestamp: {raw_ts!r}")
    return ts


def _parse_json_line(line: str) -> dict | None:
    payload = json.loads(line)
    if not isinstance(payload, dict):
        return None

    raw_ts = (
        payload.get("timestamp")
        or payload.get("@timestamp")
        or payload.get("ts")
        or payload.get("time")
    )
    if raw_ts is None:
        return None

    ts = _parse_timestamp(raw_ts)
    level = str(payload.get("level") or payload.get("severity") or "").upper()
    raw_status = payload.get("status") if payload.get("status") is not None else payload.get("status_code")

    if raw_status is not None:
        status = int(raw_status)
        if not level:
            level = _status_to_level(status)
    else:
        level = level or "INFO"
        status = _level_to_status(level)

    if level == "WARN":
        level = "WARNING"

    latency_ms = 0.0
    for key in ("latency_ms", "duration_ms", "response_time_ms"):
        if payload.get(key) is not None:
            latency_ms = float(payload[key])
            break
    else:
        for key in ("latency", "duration", "request_time", "response_time"):
            if payload.get(key) is not None:
                val = payload[key]
                if isinstance(val, str):
                    m = INLINE_LATENCY_RE.search(val)
                    if m:
                        latency_ms = _to_ms(float(m.group("val")), m.group("unit"))
                    else:
                        latency_ms = float(val)
                else:
                    latency_ms = float(val)
                break

    service = str(payload.get("service") or payload.get("app") or payload.get("logger") or "default")
    method = str(payload.get("method") or "").upper()
    endpoint = str(payload.get("endpoint") or payload.get("path") or payload.get("url") or "/")
    ip = str(payload.get("ip") or payload.get("client_ip") or "")
    bytes_sent = int(payload.get("bytes_sent") or payload.get("bytes") or 0)
    message = str(payload.get("message") or payload.get("msg") or payload.get("error") or "")

    return {
        "timestamp": ts,
        "service": service,
        "level": level,
        "method": method,
        "endpoint": endpoint,
        "status": status,
        "latency_ms": max(0.0, latency_ms),
        "ip": ip,
        "bytes_sent": max(0, bytes_sent),
        "message": message,
    }


def _parse_nginx_line(line: str) -> dict | None:
    match = NGINX_PATTERN.match(line)
    if not match:
        return None

    ts = _parse_timestamp(match.group("timestamp"))
    status = int(match.group("status"))
    raw_bytes = match.group("bytes")
    bytes_sent = 0 if raw_bytes == "-" else int(raw_bytes)
    extra = match.group("extra") or ""

    latency_ms = 0.0
    if kv := KV_LATENCY_RE.search(extra):
        unit = kv.group("unit")
        if unit is None and "ms" in kv.group(0).lower():
            unit = "ms"
        elif unit is None and "request_time" in kv.group(0).lower():
            unit = "s"
        latency_ms = _to_ms(float(kv.group("val")), unit)
    elif inline := INLINE_LATENCY_RE.search(extra):
        latency_ms = _to_ms(float(inline.group("val")), inline.group("unit"))
    elif trailing := TRAILING_SECONDS_RE.match(extra):
        # Nginx $request_time is logged in seconds (e.g., 0.042)
        latency_ms = float(trailing.group("val")) * 1000.0

    service = "nginx"
    if svc := KV_SERVICE_RE.search(extra):
        service = svc.group("val")

    return {
        "timestamp": ts,
        "service": service,
        "level": _status_to_level(status),
        "method": match.group("method").upper(),
        "endpoint": match.group("endpoint"),
        "status": status,
        "latency_ms": max(0.0, latency_ms),
        "ip": match.group("ip"),
        "bytes_sent": max(0, bytes_sent),
        "message": f"{match.group('method')} {match.group('endpoint')} -> {status}",
    }


def _parse_syslog_line(line: str) -> dict | None:
    match = SYSLOG_PATTERN.match(line)
    if not match:
        return None

    ts = _parse_timestamp(match.group("timestamp"))
    level = match.group("level").upper()
    if level == "WARN":
        level = "WARNING"

    rest = match.group("rest")
    service = match.group("service")
    if not service:
        if svc_m := KV_SERVICE_RE.search(rest):
            service = svc_m.group("val")
        else:
            first_tok = rest.split()[0] if rest.split() else "app"
            if first_tok.isupper() or first_tok.startswith("/"):
                service = "app"
            else:
                service = first_tok.rstrip(":")

    status = _level_to_status(level)
    if st_m := KV_STATUS_RE.search(rest):
        status = int(st_m.group("val"))

    latency_ms = 0.0
    if kv := KV_LATENCY_RE.search(rest):
        unit = kv.group("unit") or ("ms" if "ms" in kv.group(0).lower() else "ms")
        latency_ms = _to_ms(float(kv.group("val")), unit)
    elif inline := INLINE_LATENCY_RE.search(rest):
        latency_ms = _to_ms(float(inline.group("val")), inline.group("unit"))

    method = ""
    endpoint = "/"
    if me := METHOD_ENDPOINT_RE.search(rest):
        method = me.group("method")
        endpoint = me.group("endpoint")

    ip = ""
    if ip_m := KV_IP_RE.search(rest):
        ip = ip_m.group("val")

    return {
        "timestamp": ts,
        "service": service,
        "level": level,
        "method": method,
        "endpoint": endpoint,
        "status": status,
        "latency_ms": max(0.0, latency_ms),
        "ip": ip,
        "bytes_sent": 0,
        "message": rest.strip(),
    }


def parse_line(line: str, log_format: LogFormat = "auto") -> dict | None:
    """Parse a single log line into a normalized dict, or return None if invalid."""
    stripped = line.strip()
    if not stripped:
        return None

    try:
        if log_format == "json":
            return _parse_json_line(stripped)
        if log_format == "nginx":
            return _parse_nginx_line(stripped)
        if log_format == "syslog":
            return _parse_syslog_line(stripped)

        # Auto-detect format per line
        if stripped.startswith("{"):
            return _parse_json_line(stripped)
        if parsed := _parse_nginx_line(stripped):
            return parsed
        return _parse_syslog_line(stripped)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def parse_log_lines(
    lines: Iterable[str],
    log_format: LogFormat = "auto",
) -> tuple[pd.DataFrame, ParseStats]:
    """Parse an iterable of raw log lines into a sorted Pandas DataFrame."""
    stats = ParseStats()
    records: list[dict] = []

    for line in lines:
        stats.total_lines += 1
        if not line.strip():
            stats.empty_lines += 1
            continue
        record = parse_line(line, log_format=log_format)
        if record is None:
            stats.failed_lines += 1
            continue
        stats.parsed_lines += 1
        records.append(record)

    if not records:
        empty_df = pd.DataFrame(columns=NORMALIZED_COLUMNS)
        empty_df["timestamp"] = pd.to_datetime(empty_df["timestamp"], utc=True)
        return empty_df, stats

    df = pd.DataFrame.from_records(records, columns=NORMALIZED_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["status"] = df["status"].astype("int64")
    df["latency_ms"] = df["latency_ms"].astype("float64")
    df["bytes_sent"] = df["bytes_sent"].astype("int64")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df, stats


def parse_log_file(
    path: str | Path,
    log_format: LogFormat = "auto",
    encoding: str = "utf-8",
) -> tuple[pd.DataFrame, ParseStats]:
    """Parse a server log file from disk into a normalized DataFrame."""
    file_path = Path(path)
    with file_path.open("r", encoding=encoding, errors="replace") as handle:
        return parse_log_lines(handle, log_format=log_format)


def parse_logs(lines: Iterable[str], log_format: LogFormat = "auto") -> pd.DataFrame:
    """Convenience wrapper returning only the parsed DataFrame."""
    df, _ = parse_log_lines(lines, log_format=log_format)
    return df
