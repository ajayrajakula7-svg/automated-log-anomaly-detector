"""Synthetic distributed-system log generator for baseline training and anomaly demos."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import numpy as np

SERVICES: dict[str, list[str]] = {
    "api-gateway": ["/api/v1/users", "/api/v1/products", "/api/v1/search", "/health"],
    "auth-service": ["/oauth/token", "/auth/verify", "/auth/refresh"],
    "checkout-service": ["/checkout/cart", "/checkout/pay", "/checkout/confirm"],
}

ERROR_MESSAGES = {
    "api-gateway": "Upstream gateway timeout (504) while proxying request",
    "auth-service": "Redis session store connection refused (503)",
    "checkout-service": "Payment processor 502 Bad Gateway: connection pool exhausted",
}


def generate_synthetic_logs(
    output_path: str | Path,
    *,
    minutes: int = 30,
    requests_per_minute: int = 60,
    log_format: Literal["json", "nginx", "syslog"] = "json",
    inject_anomalies: bool = True,
    seed: int = 42,
) -> Path:
    """Write synthetic server logs with optional error spikes and latency anomalies."""
    rng = np.random.default_rng(seed)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    start_time = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    lines: list[str] = []

    error_spike_minute = max(4, minutes // 3)
    latency_spike_minute = max(8, (2 * minutes) // 3)

    for minute_idx in range(minutes):
        window_base = start_time + timedelta(minutes=minute_idx)
        for _ in range(requests_per_minute):
            offset_sec = float(rng.uniform(0, 59.9))
            ts = window_base + timedelta(seconds=offset_sec)
            service = str(rng.choice(list(SERVICES.keys())))
            endpoint = str(rng.choice(SERVICES[service]))
            method = "POST" if "pay" in endpoint or "token" in endpoint or "confirm" in endpoint else "GET"
            ip = f"10.24.{int(rng.integers(1, 10))}.{int(rng.integers(10, 240))}"

            status = 200
            level = "INFO"
            latency_ms = float(rng.lognormal(mean=3.6, sigma=0.35))  # ~35-55ms median
            msg = f"{method} {endpoint} completed"

            # Normal background noise (~1.5% 4xx, ~0.5% 5xx)
            roll = float(rng.random())
            if roll < 0.005:
                status = 500
                level = "ERROR"
                msg = ERROR_MESSAGES[service]
            elif roll < 0.02:
                status = 404 if method == "GET" else 400
                level = "WARNING"
                msg = f"Client error {status} on {endpoint}"

            if inject_anomalies:
                # Scenario 1: Checkout error spike
                if (
                    service == "checkout-service"
                    and error_spike_minute <= minute_idx <= error_spike_minute + 1
                    and float(rng.random()) < 0.65
                ):
                    status = int(rng.choice([500, 502, 503]))
                    level = "ERROR"
                    latency_ms *= 2.5
                    msg = ERROR_MESSAGES["checkout-service"]

                # Scenario 2: Auth-service latency degradation
                if (
                    service == "auth-service"
                    and latency_spike_minute <= minute_idx <= latency_spike_minute + 1
                ):
                    latency_ms = float(rng.uniform(1400.0, 3200.0))
                    if float(rng.random()) < 0.15:
                        status = 504
                        level = "ERROR"
                        msg = "Auth token verification timed out waiting on downstream DB"

            bytes_sent = int(rng.integers(180, 4096))

            if log_format == "json":
                lines.append(
                    json.dumps(
                        {
                            "timestamp": ts.isoformat(),
                            "service": service,
                            "level": level,
                            "method": method,
                            "endpoint": endpoint,
                            "status": status,
                            "latency_ms": round(latency_ms, 2),
                            "ip": ip,
                            "bytes_sent": bytes_sent,
                            "message": msg,
                        }
                    )
                )
            elif log_format == "nginx":
                nginx_ts = ts.strftime("%d/%b/%Y:%H:%M:%S +0000")
                lines.append(
                    f'{ip} - - [{nginx_ts}] "{method} {endpoint} HTTP/1.1" '
                    f'{status} {bytes_sent} "-" "DemoClient/1.0" rt={latency_ms / 1000.0:.3f} service={service}'
                )
            else:
                lines.append(
                    f"{ts.isoformat()} {level} [{service}] {method} {endpoint} "
                    f"status={status} latency={latency_ms:.2f}ms ip={ip} {msg}"
                )

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
