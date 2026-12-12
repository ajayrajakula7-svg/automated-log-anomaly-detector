"""Configuration models for the Automated Log Anomaly Detector."""

from __future__ import annotations

from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DetectorConfig(BaseSettings):
    """Configuration for Scikit-Learn and statistical anomaly detection."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    contamination: float = Field(
        default=0.05,
        gt=0.0,
        le=0.5,
        description="Expected proportion of outliers for IsolationForest.",
    )
    n_estimators: int = Field(
        default=150,
        ge=10,
        description="Number of base estimators in IsolationForest.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for reproducible model training.",
    )
    algorithm: Literal["isolation_forest", "lof", "ensemble"] = Field(
        default="isolation_forest",
        description="Scikit-Learn anomaly detection estimator strategy.",
    )
    error_rate_threshold: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Absolute 5xx/error rate threshold to flag an error spike.",
    )
    latency_p95_threshold_ms: float = Field(
        default=1000.0,
        gt=0.0,
        description="Absolute P95 latency (ms) threshold to flag a latency anomaly.",
    )
    zscore_threshold: float = Field(
        default=3.5,
        gt=1.0,
        description="Modified MAD z-score threshold for interpretable feature alerts.",
    )
    min_requests_per_window: int = Field(
        default=5,
        ge=1,
        description="Minimum requests in a window before flagging rate-based spikes.",
    )


class AlertConfig(BaseSettings):
    """Configuration for Slack and Telegram webhook alerting."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    slack_webhook_url: str | None = Field(default=None, alias="SLACK_WEBHOOK_URL")
    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(default=None, alias="TELEGRAM_CHAT_ID")
    telegram_webhook_url: str | None = Field(default=None, alias="TELEGRAM_WEBHOOK_URL")
    cooldown_seconds: int = Field(
        default=300,
        ge=0,
        alias="COOLDOWN_SECONDS",
        description="Minimum seconds between duplicate alerts per (service, anomaly_type).",
    )
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1)
    dry_run: bool = Field(default=False, alias="DRY_RUN")


class PipelineConfig(BaseSettings):
    """Top-level pipeline configuration."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_format: Literal["auto", "nginx", "json", "syslog"] = Field(
        default="auto",
        alias="LOG_FORMAT",
    )
    window_size: str = Field(
        default="1min",
        alias="WINDOW_SIZE",
        description="Pandas resample frequency string (e.g., '30s', '1min', '5min').",
    )
    rolling_baseline_windows: int = Field(
        default=10,
        ge=2,
        description="Number of prior windows used for rolling baseline statistics.",
    )
    group_by_service: bool = Field(
        default=True,
        description="Compute window features independently per service when present.",
    )
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    alerts: AlertConfig = Field(default_factory=AlertConfig)
