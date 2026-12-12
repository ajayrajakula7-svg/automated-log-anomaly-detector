"""End-to-end batch and real-time streaming log anomaly detection pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from log_anomaly_detector.alerter import AlertManager
from log_anomaly_detector.config import PipelineConfig
from log_anomaly_detector.detector import AnomalyEvent, LogAnomalyDetector
from log_anomaly_detector.features import build_window_features
from log_anomaly_detector.parser import ParseStats, parse_log_file, parse_log_lines


@dataclass(slots=True)
class PipelineResult:
    """Result returned by a batch detection run."""

    parse_stats: ParseStats
    features_df: pd.DataFrame
    scored_df: pd.DataFrame
    events: list[AnomalyEvent]
    alert_summary: dict[str, int]


def train_model_from_file(
    log_path: str | Path,
    model_output_path: str | Path,
    config: PipelineConfig | None = None,
) -> tuple[LogAnomalyDetector, ParseStats, pd.DataFrame]:
    """Parse baseline healthy logs, engineer window features, fit detector, and save model."""
    cfg = config or PipelineConfig()
    logs_df, stats = parse_log_file(log_path, log_format=cfg.log_format)
    if logs_df.empty:
        raise ValueError(f"No valid log entries found in {log_path}.")

    features_df = build_window_features(
        logs_df,
        window_size=cfg.window_size,
        group_by_service=cfg.group_by_service,
        rolling_baseline_windows=cfg.rolling_baseline_windows,
    )
    detector = LogAnomalyDetector(cfg.detector)
    detector.fit(features_df, baseline=True)
    detector.save(model_output_path)
    return detector, stats, features_df


def run_batch(
    log_path: str | Path,
    *,
    config: PipelineConfig | None = None,
    model_path: str | Path | None = None,
    alert_manager: AlertManager | None = None,
    report_json_path: str | Path | None = None,
    report_csv_path: str | Path | None = None,
    printer: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Execute the full parse -> feature -> detect -> alert pipeline on a log file."""
    cfg = config or PipelineConfig()
    logs_df, stats = parse_log_file(log_path, log_format=cfg.log_format)

    features_df = build_window_features(
        logs_df,
        window_size=cfg.window_size,
        group_by_service=cfg.group_by_service,
        rolling_baseline_windows=cfg.rolling_baseline_windows,
    )

    if model_path is not None:
        detector = LogAnomalyDetector.load(model_path)
        scored_df, events = detector.detect(
            features_df,
            logs_df=logs_df,
            window_size=cfg.window_size,
        )
    else:
        detector = LogAnomalyDetector(cfg.detector)
        if features_df.empty:
            scored_df = detector.score_windows(features_df)
            events = []
        else:
            scored_df, events = detector.fit_detect(
                features_df,
                logs_df=logs_df,
                window_size=cfg.window_size,
            )

    manager = alert_manager or AlertManager.from_config(cfg.alerts, printer=printer)
    alert_summary = manager.dispatch(events)

    if report_json_path is not None:
        out_json = Path(report_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parse_stats": {
                "total_lines": stats.total_lines,
                "parsed_lines": stats.parsed_lines,
                "failed_lines": stats.failed_lines,
                "empty_lines": stats.empty_lines,
            },
            "total_windows": int(len(scored_df)),
            "anomalous_windows": int(len(events)),
            "alert_summary": alert_summary,
            "events": [e.to_dict() for e in events],
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if report_csv_path is not None:
        out_csv = Path(report_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        scored_df.to_csv(out_csv, index=False)

    return PipelineResult(
        parse_stats=stats,
        features_df=features_df,
        scored_df=scored_df,
        events=events,
        alert_summary=alert_summary,
    )


def run_batch_lines(
    lines: Iterable[str],
    *,
    config: PipelineConfig | None = None,
    detector: LogAnomalyDetector | None = None,
    alert_manager: AlertManager | None = None,
) -> PipelineResult:
    """In-memory variant of ``run_batch`` for streaming chunks or tests."""
    cfg = config or PipelineConfig()
    logs_df, stats = parse_log_lines(lines, log_format=cfg.log_format)
    features_df = build_window_features(
        logs_df,
        window_size=cfg.window_size,
        group_by_service=cfg.group_by_service,
        rolling_baseline_windows=cfg.rolling_baseline_windows,
    )
    det = detector or LogAnomalyDetector(cfg.detector)
    if features_df.empty:
        scored_df = det.score_windows(features_df)
        events: list[AnomalyEvent] = []
    elif det.is_fitted:
        scored_df, events = det.detect(features_df, logs_df=logs_df, window_size=cfg.window_size)
    else:
        scored_df, events = det.fit_detect(features_df, logs_df=logs_df, window_size=cfg.window_size)

    manager = alert_manager or AlertManager.from_config(cfg.alerts)
    alert_summary = manager.dispatch(events)
    return PipelineResult(
        parse_stats=stats,
        features_df=features_df,
        scored_df=scored_df,
        events=events,
        alert_summary=alert_summary,
    )


def watch_log_file(
    log_path: str | Path,
    *,
    config: PipelineConfig | None = None,
    model_path: str | Path | None = None,
    alert_manager: AlertManager | None = None,
    poll_interval_seconds: float = 2.0,
    max_buffer_rows: int = 20000,
    max_iterations: int | None = None,
    from_beginning: bool = False,
    printer: Callable[[str], None] | None = None,
) -> list[AnomalyEvent]:
    """Continuously tail a growing log file, score newly completed windows, and alert."""
    cfg = config or PipelineConfig()
    path = Path(log_path)
    detector = LogAnomalyDetector.load(model_path) if model_path else LogAnomalyDetector(cfg.detector)
    manager = alert_manager or AlertManager.from_config(cfg.alerts, printer=printer)

    buffer_df = pd.DataFrame()
    emitted_events: list[AnomalyEvent] = []
    seen_windows: set[tuple[str, str]] = set()
    offset = 0

    if not from_beginning and path.exists():
        offset = path.stat().st_size

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        if path.exists():
            current_size = path.stat().st_size
            if current_size < offset:
                # Handle log rotation
                offset = 0
            if current_size > offset:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(offset)
                    new_lines = handle.readlines()
                    offset = handle.tell()

                new_df, _ = parse_log_lines(new_lines, log_format=cfg.log_format)
                if not new_df.empty:
                    buffer_df = pd.concat([buffer_df, new_df], ignore_index=True)
                    if len(buffer_df) > max_buffer_rows:
                        buffer_df = buffer_df.iloc[-max_buffer_rows:].reset_index(drop=True)

                    features_df = build_window_features(
                        buffer_df,
                        window_size=cfg.window_size,
                        group_by_service=cfg.group_by_service,
                        rolling_baseline_windows=cfg.rolling_baseline_windows,
                    )

                    if not features_df.empty:
                        if detector.is_fitted:
                            scored_df, events = detector.detect(
                                features_df,
                                logs_df=buffer_df,
                                window_size=cfg.window_size,
                            )
                        elif len(features_df) >= 5:
                            scored_df, events = detector.fit_detect(
                                features_df,
                                logs_df=buffer_df,
                                window_size=cfg.window_size,
                            )
                        else:
                            events = []

                        fresh_events = [
                            ev
                            for ev in events
                            if (ev.service, ev.window_start) not in seen_windows
                        ]
                        for ev in fresh_events:
                            seen_windows.add((ev.service, ev.window_start))
                        if fresh_events:
                            manager.dispatch(fresh_events)
                            emitted_events.extend(fresh_events)

        if max_iterations is not None and iteration >= max_iterations:
            break
        time.sleep(poll_interval_seconds)

    return emitted_events
