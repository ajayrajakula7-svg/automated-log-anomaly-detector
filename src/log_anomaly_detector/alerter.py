"""Automated alert formatting, cooldown deduplication, and Slack/Telegram webhook dispatchers."""

from __future__ import annotations

import html
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

import requests

from log_anomaly_detector.config import AlertConfig
from log_anomaly_detector.detector import AnomalyEvent

logger = logging.getLogger(__name__)


class Alerter(Protocol):
    """Protocol implemented by notification dispatchers."""

    name: str

    def send(self, event: AnomalyEvent) -> bool:
        """Send an alert for the given anomaly event."""
        ...


def _post_with_retries(
    url: str,
    payload: dict[str, Any],
    *,
    session: requests.Session,
    timeout: float,
    max_retries: int,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                resp.raise_for_status()
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
    assert last_exc is not None
    raise last_exc


def format_slack_payload(event: AnomalyEvent) -> dict[str, Any]:
    """Build a Slack Block Kit webhook payload for an anomaly event."""
    badge = "[CRITICAL]" if event.severity == "critical" else "[WARNING]"
    types_str = ", ".join(event.anomaly_types) or "ANOMALY"
    headline = f"{badge} Log Anomaly Detected in {event.service}: {types_str}"

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": headline[:150],
                "emoji": False,
            },
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Service:*\n`{event.service}`"},
                {"type": "mrkdwn", "text": f"*Window (UTC):*\n`{event.window_start}`"},
                {
                    "type": "mrkdwn",
                    "text": f"*Error Rate:*\n`{event.error_rate:.1%}` ({event.error_count}/{event.request_count})",
                },
                {
                    "type": "mrkdwn",
                    "text": f"*Latency P95 / Max:*\n`{event.latency_p95_ms:.1f}ms` / `{event.latency_max_ms:.1f}ms`",
                },
            ],
        },
    ]

    if event.reasons:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Trigger Signals:*\n• " + "\n• ".join(event.reasons),
                },
            }
        )

    if event.top_endpoints:
        ep_lines = [
            f"`{ep['endpoint']}` — {ep['errors']}/{ep['count']} errors, P95 `{ep['p95_ms']}ms`"
            for ep in event.top_endpoints
        ]
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Top Impacted Endpoints:*\n• " + "\n• ".join(ep_lines),
                },
            }
        )

    if event.sample_errors:
        sample_block = "\n".join(event.sample_errors)
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Sample Errors:*\n```{sample_block[:800]}```",
                },
            }
        )

    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": f"ML Anomaly Score: `{event.anomaly_score:.4f}` | Severity: `{event.severity}`",
                }
            ],
        }
    )

    return {"text": headline, "blocks": blocks}


def format_telegram_message(event: AnomalyEvent) -> str:
    """Build an HTML-formatted Telegram message for an anomaly event."""
    severity_label = "CRITICAL" if event.severity == "critical" else "WARNING"
    types_str = html.escape(", ".join(event.anomaly_types) or "ANOMALY")
    service = html.escape(event.service)
    window = html.escape(event.window_start)

    lines = [
        f"<b>[{severity_label}] Log Anomaly Detected</b>",
        f"<b>Service:</b> <code>{service}</code>",
        f"<b>Type:</b> {types_str}",
        f"<b>Window:</b> <code>{window}</code>",
        f"<b>Error Rate:</b> {event.error_rate:.1%} ({event.error_count}/{event.request_count} reqs)",
        f"<b>Latency:</b> P50={event.latency_p50_ms:.1f}ms | P95={event.latency_p95_ms:.1f}ms | Max={event.latency_max_ms:.1f}ms",
        f"<b>ML Score:</b> <code>{event.anomaly_score:.4f}</code>",
    ]

    if event.reasons:
        lines.append("<b>Signals:</b>")
        for reason in event.reasons:
            lines.append(f"• {html.escape(reason)}")

    if event.top_endpoints:
        lines.append("<b>Top Endpoints:</b>")
        for ep in event.top_endpoints:
            lines.append(
                f"• <code>{html.escape(str(ep['endpoint']))}</code>: "
                f"{ep['errors']}/{ep['count']} errs, P95={ep['p95_ms']}ms"
            )

    if event.sample_errors:
        sample = html.escape(event.sample_errors[0])
        lines.append(f"<b>Sample Error:</b>\n<pre>{sample}</pre>")

    return "\n".join(lines)


class SlackWebhookAlerter:
    """Dispatches anomaly alerts to a Slack Incoming Webhook URL."""

    name = "slack"

    def __init__(
        self,
        webhook_url: str,
        *,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        if not webhook_url:
            raise ValueError("Slack webhook_url must not be empty.")
        self.webhook_url = webhook_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()

    def send(self, event: AnomalyEvent) -> bool:
        payload = format_slack_payload(event)
        _post_with_retries(
            self.webhook_url,
            payload,
            session=self.session,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )
        return True


class TelegramWebhookAlerter:
    """Dispatches anomaly alerts via Telegram Bot API or a custom Telegram webhook relay."""

    name = "telegram"

    def __init__(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        webhook_url: str | None = None,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        if webhook_url:
            self.endpoint = webhook_url
            self.chat_id = chat_id
        elif bot_token and chat_id:
            self.endpoint = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            self.chat_id = chat_id
        else:
            raise ValueError("Provide either webhook_url or both bot_token and chat_id.")

        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()

    def send(self, event: AnomalyEvent) -> bool:
        message_html = format_telegram_message(event)
        payload: dict[str, Any] = {
            "text": message_html,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if self.chat_id:
            payload["chat_id"] = self.chat_id

        _post_with_retries(
            self.endpoint,
            payload,
            session=self.session,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )
        return True


@dataclass(slots=True)
class DryRunAlerter:
    """Captures alerts locally without making external HTTP requests."""

    name: str = "dry-run"
    sent_events: list[AnomalyEvent] = field(default_factory=list)
    printer: Callable[[str], None] | None = None

    def send(self, event: AnomalyEvent) -> bool:
        self.sent_events.append(event)
        if self.printer is not None:
            types_str = ",".join(event.anomaly_types)
            self.printer(
                f"[ALERT:{event.severity.upper()}] {event.window_start} | "
                f"service={event.service} | type={types_str} | "
                f"err_rate={event.error_rate:.1%} | p95={event.latency_p95_ms:.1f}ms"
            )
        return True


class AlertManager:
    """Coordinates configured alerters with cooldown-based deduplication."""

    def __init__(
        self,
        alerters: list[Alerter] | None = None,
        cooldown_seconds: int = 300,
    ) -> None:
        self.alerters: list[Alerter] = alerters or []
        self.cooldown_seconds = cooldown_seconds
        self._last_sent: dict[tuple[str, str], float] = {}

    @classmethod
    def from_config(
        cls,
        config: AlertConfig,
        *,
        printer: Callable[[str], None] | None = None,
    ) -> AlertManager:
        alerters: list[Alerter] = []
        if config.dry_run:
            alerters.append(DryRunAlerter(printer=printer))
        else:
            if config.slack_webhook_url:
                alerters.append(
                    SlackWebhookAlerter(
                        config.slack_webhook_url,
                        timeout_seconds=config.timeout_seconds,
                        max_retries=config.max_retries,
                    )
                )
            if config.telegram_webhook_url or (config.telegram_bot_token and config.telegram_chat_id):
                alerters.append(
                    TelegramWebhookAlerter(
                        bot_token=config.telegram_bot_token,
                        chat_id=config.telegram_chat_id,
                        webhook_url=config.telegram_webhook_url,
                        timeout_seconds=config.timeout_seconds,
                        max_retries=config.max_retries,
                    )
                )
            if not alerters:
                alerters.append(DryRunAlerter(name="console", printer=printer))
        return cls(alerters=alerters, cooldown_seconds=config.cooldown_seconds)

    def _event_epoch(self, event: AnomalyEvent) -> float:
        try:
            dt = datetime.fromisoformat(event.window_start)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return time.time()

    def should_alert(self, event: AnomalyEvent) -> bool:
        if self.cooldown_seconds <= 0:
            return True
        key = (event.service, ",".join(sorted(event.anomaly_types)))
        now_ts = self._event_epoch(event)
        prev_ts = self._last_sent.get(key)
        if prev_ts is not None and (now_ts - prev_ts) < self.cooldown_seconds:
            return False
        self._last_sent[key] = now_ts
        return True

    def dispatch(self, events: list[AnomalyEvent]) -> dict[str, int]:
        """Send non-deduplicated events to every configured alerter."""
        summary = {"total_events": len(events), "dispatched": 0, "suppressed": 0, "failures": 0}
        for event in events:
            if not self.should_alert(event):
                summary["suppressed"] += 1
                continue
            dispatched_any = False
            for alerter in self.alerters:
                try:
                    if alerter.send(event):
                        dispatched_any = True
                except Exception as exc:  # noqa: BLE001
                    summary["failures"] += 1
                    logger.error("Failed sending alert via %s: %s", alerter.name, exc)
            if dispatched_any:
                summary["dispatched"] += 1
        return summary
