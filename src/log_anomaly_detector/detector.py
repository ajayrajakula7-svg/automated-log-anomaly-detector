"""Scikit-Learn & statistical anomaly detection pipeline for windowed log features."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from log_anomaly_detector.config import DetectorConfig
from log_anomaly_detector.features import ML_FEATURE_COLUMNS


@dataclass(slots=True)
class AnomalyEvent:
    """Actionable anomaly report for a single service time-window."""

    window_start: str
    service: str
    anomaly_types: list[str]
    severity: str
    anomaly_score: float
    request_count: int
    error_count: int
    error_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_max_ms: float
    reasons: list[str] = field(default_factory=list)
    top_endpoints: list[dict[str, Any]] = field(default_factory=list)
    sample_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_robust_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, tuple[float, float]]:
    """Compute (median, robust_scale) per column for modified z-score diagnostics."""
    stats: dict[str, tuple[float, float]] = {}
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            stats[col] = (0.0, 1.0)
            continue
        med = float(series.median())
        mad = float(np.median(np.abs(series - med)))
        # Consistent MAD scale factor for normal distribution: 1.4826 * MAD
        scale = 1.4826 * mad
        if scale <= 1e-9:
            std = float(series.std(ddof=0))
            scale = std if std > 1e-9 else 1.0
        stats[col] = (med, scale)
    return stats


def _modified_zscore(value: float, median: float, scale: float) -> float:
    return (value - median) / max(scale, 1e-9)


class LogAnomalyDetector:
    """Scikit-Learn anomaly detector combining IsolationForest/LOF with MAD diagnostics."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.feature_columns = list(ML_FEATURE_COLUMNS)
        self.pipeline: Pipeline | None = None
        self.lof_pipeline: Pipeline | None = None
        self.baseline_stats: dict[str, tuple[float, float]] = {}
        self.is_fitted: bool = False
        self.trained_on_baseline: bool = False

    def _build_iforest_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=self.config.n_estimators,
                        contamination=self.config.contamination,
                        random_state=self.config.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def _build_lof_pipeline(self, n_samples: int) -> Pipeline:
        n_neighbors = max(2, min(20, n_samples - 1))
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "model",
                    LocalOutlierFactor(
                        n_neighbors=n_neighbors,
                        contamination=self.config.contamination,
                        novelty=True,
                    ),
                ),
            ]
        )

    def _prepare_matrix(self, features_df: pd.DataFrame) -> np.ndarray:
        frame = features_df.reindex(columns=self.feature_columns).copy()
        return frame.to_numpy(dtype=float)

    def fit(self, features_df: pd.DataFrame, *, baseline: bool = True) -> LogAnomalyDetector:
        """Train the Scikit-Learn preprocessing and outlier detection pipeline."""
        if features_df.empty:
            raise ValueError("Cannot fit LogAnomalyDetector on an empty features DataFrame.")

        x = self._prepare_matrix(features_df)
        self.baseline_stats = _fit_robust_stats(features_df, self.feature_columns)

        algo = self.config.algorithm
        if algo in ("isolation_forest", "ensemble"):
            self.pipeline = self._build_iforest_pipeline()
            self.pipeline.fit(x)
        else:
            self.pipeline = None

        if algo in ("lof", "ensemble") and len(features_df) >= 3:
            self.lof_pipeline = self._build_lof_pipeline(len(features_df))
            self.lof_pipeline.fit(x)
        else:
            self.lof_pipeline = None

        if self.pipeline is None and self.lof_pipeline is None:
            self.pipeline = self._build_iforest_pipeline()
            self.pipeline.fit(x)

        self.is_fitted = True
        self.trained_on_baseline = baseline
        return self

    def score_windows(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Score feature windows and classify error spikes and latency anomalies."""
        if features_df.empty:
            out = features_df.copy()
            for col, default in [
                ("ml_score", 0.0),
                ("ml_anomaly", False),
                ("error_rate_z", 0.0),
                ("latency_p95_z", 0.0),
                ("traffic_z", 0.0),
                ("is_anomaly", False),
                ("anomaly_types", ""),
                ("severity", "normal"),
                ("reasons", ""),
            ]:
                out[col] = default
            return out

        if not self.is_fitted:
            raise RuntimeError("LogAnomalyDetector must be fitted before calling score_windows().")

        x = self._prepare_matrix(features_df)
        scores_list: list[np.ndarray] = []
        preds_list: list[np.ndarray] = []

        if self.pipeline is not None:
            scores_list.append(self.pipeline.decision_function(x))
            preds_list.append(self.pipeline.predict(x) == -1)

        if self.lof_pipeline is not None:
            scores_list.append(self.lof_pipeline.decision_function(x))
            preds_list.append(self.lof_pipeline.predict(x) == -1)

        ml_score = np.mean(scores_list, axis=0)
        ml_anomaly = np.any(preds_list, axis=0)

        scored = features_df.copy().reset_index(drop=True)
        scored["ml_score"] = ml_score
        scored["ml_anomaly"] = ml_anomaly

        err_med, err_scale = self.baseline_stats.get("error_rate", (0.0, 1.0))
        lat_med, lat_scale = self.baseline_stats.get("latency_p95_ms", (0.0, 1.0))
        req_med, req_scale = self.baseline_stats.get("request_count", (0.0, 1.0))

        err_z_list: list[float] = []
        lat_z_list: list[float] = []
        req_z_list: list[float] = []
        is_anomaly_list: list[bool] = []
        types_list: list[str] = []
        severity_list: list[str] = []
        reasons_list: list[str] = []

        cfg = self.config

        for row in scored.itertuples(index=False):
            err_z = _modified_zscore(float(row.error_rate), err_med, err_scale)
            lat_z = _modified_zscore(float(row.latency_p95_ms), lat_med, lat_scale)
            req_z = _modified_zscore(float(row.request_count), req_med, req_scale)

            err_z_list.append(err_z)
            lat_z_list.append(lat_z)
            req_z_list.append(req_z)

            detected_types: list[str] = []
            reasons: list[str] = []

            enough_traffic = int(row.request_count) >= cfg.min_requests_per_window

            # 1. Error Spike detection
            if enough_traffic and (
                float(row.error_rate) >= cfg.error_rate_threshold
                or (err_z >= cfg.zscore_threshold and int(row.error_count) >= 2)
                or float(row.error_rate_delta) >= cfg.error_rate_threshold
            ):
                detected_types.append("ERROR_SPIKE")
                reasons.append(
                    f"error_rate={row.error_rate:.1%} ({int(row.error_count)}/{int(row.request_count)} reqs, z={err_z:.2f})"
                )

            # 2. Latency Anomaly detection
            if (
                float(row.latency_p95_ms) >= cfg.latency_p95_threshold_ms
                or (enough_traffic and lat_z >= cfg.zscore_threshold and float(row.latency_p95_ms) > lat_med * 1.5)
                or (enough_traffic and float(row.latency_p95_ratio) >= 2.5 and float(row.latency_p95_ms) > 100.0)
            ):
                detected_types.append("LATENCY_ANOMALY")
                reasons.append(
                    f"p95={row.latency_p95_ms:.1f}ms (max={row.latency_max_ms:.1f}ms, z={lat_z:.2f})"
                )

            # 3. Traffic Surge detection
            if enough_traffic and float(row.traffic_ratio) >= 3.0 and req_z >= cfg.zscore_threshold:
                detected_types.append("TRAFFIC_SURGE")
                reasons.append(
                    f"requests={int(row.request_count)} (ratio={row.traffic_ratio:.2f}x, z={req_z:.2f})"
                )

            # 4. Multivariate ML Outlier fallback
            ml_flagged = bool(row.ml_anomaly)
            if ml_flagged and not detected_types:
                # Guard against normal 1-error, low-latency boundary noise, or post-incident recovery windows.
                meaningful_error = int(row.error_count) >= 2 and err_z >= 2.0
                meaningful_latency = float(row.latency_p95_ms) >= max(lat_med * 1.8, 120.0) and lat_z >= 2.0
                meaningful_traffic = float(row.traffic_ratio) >= 2.5 and req_z >= 2.5
                has_elevated_metric = (
                    int(row.error_count) >= 2
                    or float(row.latency_p95_ms) >= max(lat_med * 1.5, 100.0)
                    or float(row.traffic_ratio) >= 2.5
                )
                strong_ml_outlier = float(row.ml_score) < -0.08 and has_elevated_metric
                if (
                    (self.trained_on_baseline and float(row.ml_score) < -0.08 and has_elevated_metric)
                    or meaningful_error
                    or meaningful_latency
                    or meaningful_traffic
                    or strong_ml_outlier
                ):
                    detected_types.append("MULTIVARIATE_OUTLIER")
                    reasons.append(f"ml_score={row.ml_score:.4f}")

            is_anom = len(detected_types) > 0
            if not is_anom:
                severity = "normal"
            elif (
                ("ERROR_SPIKE" in detected_types and float(row.error_rate) >= max(cfg.error_rate_threshold * 2.0, 0.25))
                or ("LATENCY_ANOMALY" in detected_types and float(row.latency_p95_ms) >= cfg.latency_p95_threshold_ms * 2.0)
                or len(detected_types) >= 2
            ):
                severity = "critical"
            else:
                severity = "warning"

            is_anomaly_list.append(is_anom)
            types_list.append(",".join(detected_types))
            severity_list.append(severity)
            reasons_list.append("; ".join(reasons))

        scored["error_rate_z"] = err_z_list
        scored["latency_p95_z"] = lat_z_list
        scored["traffic_z"] = req_z_list
        scored["is_anomaly"] = is_anomaly_list
        scored["anomaly_types"] = types_list
        scored["severity"] = severity_list
        scored["reasons"] = reasons_list
        return scored

    def fit_detect(
        self,
        features_df: pd.DataFrame,
        logs_df: pd.DataFrame | None = None,
        window_size: str = "1min",
    ) -> tuple[pd.DataFrame, list[AnomalyEvent]]:
        """Unsupervised fit + detect on a batch of window features."""
        self.fit(features_df, baseline=False)
        return self.detect(features_df, logs_df=logs_df, window_size=window_size)

    def detect(
        self,
        features_df: pd.DataFrame,
        logs_df: pd.DataFrame | None = None,
        window_size: str = "1min",
    ) -> tuple[pd.DataFrame, list[AnomalyEvent]]:
        """Detect anomalies and build contextualized AnomalyEvent instances."""
        scored = self.score_windows(features_df)
        events = self.extract_events(scored, logs_df=logs_df, window_size=window_size)
        return scored, events

    def extract_events(
        self,
        scored_df: pd.DataFrame,
        logs_df: pd.DataFrame | None = None,
        window_size: str = "1min",
    ) -> list[AnomalyEvent]:
        """Build rich AnomalyEvent objects for each anomalous window."""
        anomalous = scored_df[scored_df["is_anomaly"]]
        if anomalous.empty:
            return []

        indexed_logs: pd.DataFrame | None = None
        if logs_df is not None and not logs_df.empty:
            indexed_logs = logs_df.copy()
            indexed_logs["timestamp"] = pd.to_datetime(indexed_logs["timestamp"], utc=True)
            indexed_logs["window_start"] = indexed_logs["timestamp"].dt.floor(window_size)

        events: list[AnomalyEvent] = []
        for row in anomalous.itertuples(index=False):
            top_endpoints: list[dict[str, Any]] = []
            sample_errors: list[str] = []

            if indexed_logs is not None:
                mask = indexed_logs["window_start"] == row.window_start
                if row.service != "all" and "service" in indexed_logs.columns:
                    mask = mask & (indexed_logs["service"] == row.service)
                win_logs = indexed_logs[mask]

                if not win_logs.empty:
                    ep_stats = (
                        win_logs.assign(
                            is_err=(
                                (win_logs["status"] >= 500)
                                | win_logs["level"].isin(["ERROR", "CRITICAL", "FATAL"])
                            ).astype(int)
                        )
                        .groupby("endpoint", as_index=False)
                        .agg(
                            count=("status", "count"),
                            errors=("is_err", "sum"),
                            p95_ms=("latency_ms", lambda s: float(np.percentile(s, 95))),
                        )
                        .sort_values(["errors", "p95_ms", "count"], ascending=False)
                        .head(3)
                    )
                    top_endpoints = [
                        {
                            "endpoint": str(ep.endpoint),
                            "count": int(ep.count),
                            "errors": int(ep.errors),
                            "p95_ms": round(float(ep.p95_ms), 2),
                        }
                        for ep in ep_stats.itertuples(index=False)
                    ]

                    err_logs = win_logs[
                        (win_logs["status"] >= 500)
                        | win_logs["level"].isin(["ERROR", "CRITICAL", "FATAL"])
                    ]
                    if err_logs.empty:
                        err_logs = win_logs.sort_values("latency_ms", ascending=False)
                    sample_errors = [
                        str(msg)[:200]
                        for msg in err_logs["message"].dropna().unique()[:3]
                        if str(msg).strip()
                    ]

            events.append(
                AnomalyEvent(
                    window_start=pd.Timestamp(row.window_start).isoformat(),
                    service=str(row.service),
                    anomaly_types=[t for t in str(row.anomaly_types).split(",") if t],
                    severity=str(row.severity),
                    anomaly_score=round(float(row.ml_score), 4),
                    request_count=int(row.request_count),
                    error_count=int(row.error_count),
                    error_rate=round(float(row.error_rate), 4),
                    latency_p50_ms=round(float(row.latency_p50_ms), 2),
                    latency_p95_ms=round(float(row.latency_p95_ms), 2),
                    latency_max_ms=round(float(row.latency_max_ms), 2),
                    reasons=[r.strip() for r in str(row.reasons).split(";") if r.strip()],
                    top_endpoints=top_endpoints,
                    sample_errors=sample_errors,
                )
            )
        return events

    def save(self, path: str | Path) -> Path:
        """Persist trained pipeline and baseline statistics with joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted LogAnomalyDetector.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.model_dump(),
            "feature_columns": self.feature_columns,
            "pipeline": self.pipeline,
            "lof_pipeline": self.lof_pipeline,
            "baseline_stats": self.baseline_stats,
            "trained_on_baseline": self.trained_on_baseline,
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> LogAnomalyDetector:
        """Load a previously saved detector artifact."""
        payload = joblib.load(Path(path))
        detector = cls(config=DetectorConfig(**payload["config"]))
        detector.feature_columns = payload["feature_columns"]
        detector.pipeline = payload["pipeline"]
        detector.lof_pipeline = payload["lof_pipeline"]
        detector.baseline_stats = payload["baseline_stats"]
        detector.trained_on_baseline = bool(payload.get("trained_on_baseline", True))
        detector.is_fitted = True
        return detector
