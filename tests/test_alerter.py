"""Tests for Slack/Telegram webhook alerters and cooldown deduplication."""

from unittest.mock import MagicMock

import requests

from log_anomaly_detector.alerter import (
    AlertManager,
    DryRunAlerter,
    SlackWebhookAlerter,
    TelegramWebhookAlerter,
    format_slack_payload,
    format_telegram_message,
)
from log_anomaly_detector.detector import AnomalyEvent


def _sample_event(window_start: str = "2026-12-12T10:05:00+00:00") -> AnomalyEvent:
    return AnomalyEvent(
        window_start=window_start,
        service="checkout-service",
        anomaly_types=["ERROR_SPIKE"],
        severity="critical",
        anomaly_score=-0.1823,
        request_count=40,
        error_count=22,
        error_rate=0.55,
        latency_p50_ms=85.0,
        latency_p95_ms=420.0,
        latency_max_ms=980.0,
        reasons=["error_rate=55.0% (22/40 reqs, z=9.40)"],
        top_endpoints=[{"endpoint": "/checkout/pay", "count": 25, "errors": 20, "p95_ms": 480.0}],
        sample_errors=["Payment processor 502 Bad Gateway"],
    )


def test_slack_alerter_formats_and_retries() -> None:
    event = _sample_event()
    payload = format_slack_payload(event)
    assert "checkout-service" in payload["text"]
    assert payload["blocks"][0]["type"] == "header"

    fail_resp = MagicMock()
    fail_resp.status_code = 500
    fail_resp.raise_for_status.side_effect = requests.HTTPError("500")

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status.return_value = None

    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [fail_resp, ok_resp]

    alerter = SlackWebhookAlerter("https://hooks.slack.com/services/T00/B00/XXX", session=session, max_retries=2)
    assert alerter.send(event) is True
    assert session.post.call_count == 2
    assert session.post.call_args[1]["json"]["blocks"]


def test_telegram_alerter_formats_html_and_posts() -> None:
    event = _sample_event()
    html_text = format_telegram_message(event)
    assert "<b>[CRITICAL] Log Anomaly Detected</b>" in html_text
    assert "/checkout/pay" in html_text

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status.return_value = None

    session = MagicMock(spec=requests.Session)
    session.post.return_value = ok_resp

    alerter = TelegramWebhookAlerter(bot_token="123:ABC", chat_id="-100999", session=session)
    assert alerter.send(event) is True
    called_url = session.post.call_args[0][0]
    called_json = session.post.call_args[1]["json"]
    assert called_url == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert called_json["chat_id"] == "-100999"
    assert called_json["parse_mode"] == "HTML"


def test_alert_manager_cooldown_deduplication() -> None:
    dry = DryRunAlerter()
    manager = AlertManager(alerters=[dry], cooldown_seconds=300)

    ev1 = _sample_event("2026-12-12T10:05:00+00:00")
    ev2 = _sample_event("2026-12-12T10:06:00+00:00")  # within 300s cooldown
    ev3 = _sample_event("2026-12-12T10:11:00+00:00")  # outside 300s cooldown

    summary = manager.dispatch([ev1, ev2, ev3])
    assert summary["dispatched"] == 2
    assert summary["suppressed"] == 1
    assert len(dry.sent_events) == 2
