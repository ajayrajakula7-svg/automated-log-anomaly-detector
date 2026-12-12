"""Command-line interface for Automated Log Anomaly Detector."""

from __future__ import annotations

from pathlib import Path
import click
from dotenv import load_dotenv

from log_anomaly_detector.config import AlertConfig, DetectorConfig, PipelineConfig
from log_anomaly_detector.generator import generate_synthetic_logs
from log_anomaly_detector.pipeline import run_batch, train_model_from_file, watch_log_file


@click.group()
def main() -> None:
    """Automated Log Anomaly Detector CLI."""
    load_dotenv()


@main.command()
@click.option("--output", "-o", default="data/sample_logs.jsonl", show_default=True, help="Output log file path.")
@click.option("--minutes", default=30, show_default=True, type=int, help="Duration of simulated logs in minutes.")
@click.option("--rpm", default=60, show_default=True, type=int, help="Requests per minute.")
@click.option(
    "--format",
    "log_format",
    default="json",
    type=click.Choice(["json", "nginx", "syslog"]),
    show_default=True,
)
@click.option("--baseline-only", is_flag=True, help="Generate clean baseline logs without injected anomalies.")
@click.option("--seed", default=42, show_default=True, type=int)
def generate(
    output: str,
    minutes: int,
    rpm: int,
    log_format: str,
    baseline_only: bool,
    seed: int,
) -> None:
    """Generate synthetic microservice logs for training or anomaly demos."""
    path = generate_synthetic_logs(
        output,
        minutes=minutes,
        requests_per_minute=rpm,
        log_format=log_format,  # type: ignore[arg-type]
        inject_anomalies=not baseline_only,
        seed=seed,
    )
    click.echo(f"Generated synthetic logs at {path}")


@main.command()
@click.argument("log_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model-out", "-m", default="models/detector.joblib", show_default=True)
@click.option("--window", default="1min", show_default=True, help="Pandas window frequency (e.g. 30s, 1min, 5min).")
@click.option("--format", "log_format", default="auto", type=click.Choice(["auto", "json", "nginx", "syslog"]), show_default=True)
@click.option("--contamination", default=0.05, show_default=True, type=float)
@click.option("--algorithm", default="isolation_forest", type=click.Choice(["isolation_forest", "lof", "ensemble"]), show_default=True)
def train(
    log_file: Path,
    model_out: str,
    window: str,
    log_format: str,
    contamination: float,
    algorithm: str,
) -> None:
    """Train a Scikit-Learn anomaly detection model on healthy baseline logs."""
    cfg = PipelineConfig(
        log_format=log_format,  # type: ignore[arg-type]
        window_size=window,
        detector=DetectorConfig(contamination=contamination, algorithm=algorithm),  # type: ignore[arg-type]
    )
    _, stats, features_df = train_model_from_file(log_file, model_out, config=cfg)
    click.echo(
        f"Trained {algorithm} model on {stats.parsed_lines} log lines "
        f"({len(features_df)} windows) -> saved to {model_out}"
    )


@main.command()
@click.argument("log_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", "-m", "model_path", default=None, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--window", default="1min", show_default=True)
@click.option("--format", "log_format", default="auto", type=click.Choice(["auto", "json", "nginx", "syslog"]), show_default=True)
@click.option("--contamination", default=0.05, show_default=True, type=float)
@click.option("--error-threshold", default=0.10, show_default=True, type=float)
@click.option("--latency-threshold-ms", default=1000.0, show_default=True, type=float)
@click.option("--slack-webhook", default=None, help="Slack Incoming Webhook URL (overrides SLACK_WEBHOOK_URL).")
@click.option("--telegram-token", default=None, help="Telegram Bot Token (overrides TELEGRAM_BOT_TOKEN).")
@click.option("--telegram-chat-id", default=None, help="Telegram Chat ID (overrides TELEGRAM_CHAT_ID).")
@click.option("--telegram-webhook", default=None, help="Custom Telegram webhook URL.")
@click.option("--cooldown", default=300, show_default=True, type=int, help="Alert cooldown in seconds.")
@click.option("--dry-run", is_flag=True, help="Print alerts locally without calling Slack/Telegram.")
@click.option("--report-json", default=None, help="Write JSON anomaly report to path.")
@click.option("--report-csv", default=None, help="Write scored window features CSV to path.")
def analyze(
    log_file: Path,
    model_path: Path | None,
    window: str,
    log_format: str,
    contamination: float,
    error_threshold: float,
    latency_threshold_ms: float,
    slack_webhook: str | None,
    telegram_token: str | None,
    telegram_chat_id: str | None,
    telegram_webhook: str | None,
    cooldown: int,
    dry_run: bool,
    report_json: str | None,
    report_csv: str | None,
) -> None:
    """Parse logs, detect anomalies, and send Slack/Telegram alerts."""
    alert_cfg = AlertConfig(cooldown_seconds=cooldown, dry_run=dry_run)
    if slack_webhook:
        alert_cfg.slack_webhook_url = slack_webhook
    if telegram_token:
        alert_cfg.telegram_bot_token = telegram_token
    if telegram_chat_id:
        alert_cfg.telegram_chat_id = telegram_chat_id
    if telegram_webhook:
        alert_cfg.telegram_webhook_url = telegram_webhook

    cfg = PipelineConfig(
        log_format=log_format,  # type: ignore[arg-type]
        window_size=window,
        detector=DetectorConfig(
            contamination=contamination,
            error_rate_threshold=error_threshold,
            latency_p95_threshold_ms=latency_threshold_ms,
        ),
        alerts=alert_cfg,
    )

    result = run_batch(
        log_file,
        config=cfg,
        model_path=model_path,
        report_json_path=report_json,
        report_csv_path=report_csv,
        printer=click.echo,
    )
    click.echo(
        f"Parsed {result.parse_stats.parsed_lines}/{result.parse_stats.total_lines} lines | "
        f"Windows: {len(result.scored_df)} | Anomalies: {len(result.events)} | "
        f"Alerts dispatched: {result.alert_summary['dispatched']} "
        f"(suppressed: {result.alert_summary['suppressed']}, failures: {result.alert_summary['failures']})"
    )


@main.command()
@click.argument("log_file", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--model", "-m", "model_path", default=None, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--window", default="1min", show_default=True)
@click.option("--format", "log_format", default="auto", type=click.Choice(["auto", "json", "nginx", "syslog"]), show_default=True)
@click.option("--poll-interval", default=2.0, show_default=True, type=float)
@click.option("--from-beginning", is_flag=True, help="Process existing file contents before tailing new lines.")
@click.option("--dry-run", is_flag=True, help="Print alerts locally instead of posting webhooks.")
def watch(
    log_file: Path,
    model_path: Path | None,
    window: str,
    log_format: str,
    poll_interval: float,
    from_beginning: bool,
    dry_run: bool,
) -> None:
    """Continuously tail a live log file and alert on anomalous windows."""
    cfg = PipelineConfig(
        log_format=log_format,  # type: ignore[arg-type]
        window_size=window,
        alerts=AlertConfig(dry_run=dry_run),
    )
    click.echo(f"Watching {log_file} (window={window}, poll={poll_interval}s)...")
    watch_log_file(
        log_file,
        config=cfg,
        model_path=model_path,
        poll_interval_seconds=poll_interval,
        from_beginning=from_beginning,
        printer=click.echo,
    )


if __name__ == "__main__":
    main()
