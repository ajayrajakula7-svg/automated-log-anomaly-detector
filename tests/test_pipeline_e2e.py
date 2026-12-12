"""End-to-end integration tests for batch and streaming log anomaly pipelines."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import requests

from log_anomaly_detector.alerter import AlertManager, SlackWebhookAlerter, TelegramWebhookAlerter
from log_anomaly_detector.config import PipelineConfig
from log_anomaly_detector.generator import generate_synthetic_logs
from log_anomaly_detector.pipeline import run_batch, train_model_from_file, watch_log_file


def test_e2e_train_analyze_and_dispatch_webhooks(tmp_path: Path) -> None:
    baseline_log = tmp_path / "baseline.jsonl"
    live_log = tmp_path / "nginx_incident.log"
    model_file = tmp_path / "detector.joblib"
    report_json = tmp_path / "report.json"
    report_csv = tmp_path / "scored.csv"

    generate_synthetic_logs(
        baseline_log,
        minutes=20,
        requests_per_minute=60,
        log_format="json",
        inject_anomalies=False,
        seed=7,
    )
    generate_synthetic_logs(
        live_log,
        minutes=15,
        requests_per_minute=60,
        log_format="nginx",
        inject_anomalies=True,
        seed=8,
    )

    cfg = PipelineConfig(window_size="1min")
    train_model_from_file(baseline_log, model_file, config=cfg)

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status.return_value = None
    session = MagicMock(spec=requests.Session)
    session.post.return_value = ok_resp

    manager = AlertManager(
        alerters=[
            SlackWebhookAlerter("https://hooks.slack.com/services/T/B/X", session=session),
            TelegramWebhookAlerter(bot_token="tok", chat_id="123", session=session),
        ],
        cooldown_seconds=60,
    )

    result = run_batch(
        live_log,
        config=cfg,
        model_path=model_file,
        alert_manager=manager,
        report_json_path=report_json,
        report_csv_path=report_csv,
    )

    assert result.parse_stats.failed_lines == 0
    assert len(result.events) >= 2
    assert result.alert_summary["dispatched"] >= 2
    assert session.post.call_count >= 4  # both Slack and Telegram called per dispatched event

    report_data = json.loads(report_json.read_text(encoding="utf-8"))
    assert report_data["anomalous_windows"] == len(result.events)
    assert report_csv.exists()


def test_watch_log_file_detects_appended_anomalies(tmp_path: Path) -> None:
    stream_log = tmp_path / "stream.jsonl"
    generate_synthetic_logs(
        stream_log,
        minutes=8,
        requests_per_minute=30,
        log_format="json",
        inject_anomalies=True,
        seed=15,
    )

    events = watch_log_file(
        stream_log,
        config=PipelineConfig(window_size="1min"),
        poll_interval_seconds=0.05,
        max_iterations=1,
        from_beginning=True,
    )
    assert len(events) >= 1
