# Automated Log Anomaly Detector

An AI, Data & Distributed Systems pipeline built with **Pandas** and **Scikit-Learn** that parses multi-format server logs, aggregates windowed telemetry metrics, detects error spikes, latency anomalies, and multivariate outliers, and dispatches deduplicated alerts to **Slack** and **Telegram** webhooks.

## Architecture

```
  Raw Server Logs (JSONL / Nginx / Syslog)
                  │
                  ▼
     [1] Multi-Format Log Parser (parser.py)
         Regex + JSON normalization -> Pandas DataFrame
                  │
                  ▼
     [2] Time-Window Feature Pipeline (features.py)
         Tumbling windows per service (error_rate, P50/P95/P99 latency,
         RPS, unique endpoints/IPs, causal rolling baseline deltas & ratios)
                  │
                  ▼
     [3] Scikit-Learn Anomaly Detector (detector.py)
         SimpleImputer -> RobustScaler -> IsolationForest / LOF
         + Modified MAD Z-score attribution (ERROR_SPIKE, LATENCY_ANOMALY,
           TRAFFIC_SURGE, MULTIVARIATE_OUTLIER) + top offending endpoints
                  │
                  ▼
     [4] Automated Webhook Alerter (alerter.py)
         Cooldown deduplication -> Slack Block Kit & Telegram Bot API
```

## Quickstart

### 1. Setup Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Configure webhooks in `.env` (see `.env.example`):

```env
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/XXX/YYY/ZZZ
TELEGRAM_BOT_TOKEN=123456:ABC-DEF
TELEGRAM_CHAT_ID=-1001234567890
```

### 2. Generate Synthetic Distributed-System Logs

```powershell
# Healthy baseline logs for training
log-detector generate -o data/baseline.jsonl --minutes 20 --rpm 60 --baseline-only

# Incident logs with injected error spikes & latency degradation
log-detector generate -o data/incident.jsonl --minutes 15 --rpm 60 --format json
```

### 3. Train & Persist Baseline Model

```powershell
log-detector train data/baseline.jsonl -m models/detector.joblib --algorithm ensemble
```

### 4. Analyze Logs & Dispatch Alerts

```powershell
# Dry-run preview
log-detector analyze data/incident.jsonl -m models/detector.joblib --dry-run --report-json data/report.json --report-csv data/scored.csv

# Live Slack / Telegram webhook alerting
log-detector analyze data/incident.jsonl -m models/detector.joblib
```

### 5. Real-Time Log Tailing (`watch`)

```powershell
log-detector watch data/incident.jsonl -m models/detector.joblib --from-beginning --poll-interval 2 --dry-run
```

## Running Tests

```powershell
pytest -v
```

> **Windows Note:** If Windows Application Control blocks the generated `log-detector.exe` shim, invoke the CLI via `python -m log_anomaly_detector.cli ...` instead.

