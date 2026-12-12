"""Tests for Scikit-Learn anomaly detection, diagnostics, and model persistence."""

from pathlib import Path

from log_anomaly_detector.config import DetectorConfig
from log_anomaly_detector.detector import LogAnomalyDetector
from log_anomaly_detector.features import build_window_features
from log_anomaly_detector.generator import generate_synthetic_logs
from log_anomaly_detector.parser import parse_log_file


def test_detector_baseline_fit_save_load_and_detect(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.jsonl"
    incident_path = tmp_path / "incident.jsonl"
    model_path = tmp_path / "model.joblib"

    generate_synthetic_logs(
        baseline_path,
        minutes=20,
        requests_per_minute=60,
        log_format="json",
        inject_anomalies=False,
        seed=10,
    )
    generate_synthetic_logs(
        incident_path,
        minutes=15,
        requests_per_minute=60,
        log_format="json",
        inject_anomalies=True,
        seed=20,
    )

    base_logs, _ = parse_log_file(baseline_path)
    base_feats = build_window_features(base_logs, window_size="1min")

    detector = LogAnomalyDetector(DetectorConfig(algorithm="ensemble", contamination=0.05))
    detector.fit(base_feats, baseline=True)
    detector.save(model_path)
    assert model_path.exists()

    loaded = LogAnomalyDetector.load(model_path)
    inc_logs, _ = parse_log_file(incident_path)
    inc_feats = build_window_features(inc_logs, window_size="1min")
    scored_df, events = loaded.detect(inc_feats, logs_df=inc_logs, window_size="1min")

    assert len(scored_df) == len(inc_feats)
    assert len(events) >= 2

    types_by_service: dict[str, set[str]] = {}
    for ev in events:
        types_by_service.setdefault(ev.service, set()).update(ev.anomaly_types)
    assert "ERROR_SPIKE" in types_by_service.get("checkout-service", set())
    assert "LATENCY_ANOMALY" in types_by_service.get("auth-service", set())

    checkout_events = [e for e in events if e.service == "checkout-service" and "ERROR_SPIKE" in e.anomaly_types]
    assert checkout_events[0].top_endpoints
    assert checkout_events[0].sample_errors


def test_unsupervised_healthy_logs_avoid_false_positives(tmp_path: Path) -> None:
    healthy_path = tmp_path / "healthy.jsonl"
    generate_synthetic_logs(
        healthy_path,
        minutes=15,
        requests_per_minute=60,
        log_format="json",
        inject_anomalies=False,
        seed=99,
    )
    logs, _ = parse_log_file(healthy_path)
    feats = build_window_features(logs, window_size="1min")

    detector = LogAnomalyDetector(DetectorConfig(contamination=0.05))
    _, events = detector.fit_detect(feats, logs_df=logs, window_size="1min")
    assert len(events) == 0
