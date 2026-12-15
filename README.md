# Bangkok & Multi-City Hourly PM2.5 Forecast & Drift Observability Ops

CPU-only, zero-credit-card MLOps pipeline that forecasts hourly ambient $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) at **`+6h`** and **`+24h`** horizons across Thailand — starting with a reproducible **Level 1 Bangkok** vertical slice and designed to scale to **Chiang Mai** (Level 2) and a **5-city fleet** (Level 3).

See [`framing-dossier.md`](./framing-dossier.md) for the complete technical framing, data compliance matrix, benchmark ladder, Golden Reference Events, and Level 1–3 ADRs.

---

## Architecture Overview (Level 1)

```text
Open-Meteo Air Quality (CAMS Global 0.4°) ──┐
Open-Meteo Historical Forecast & Weather  ──┼──► Pandera Contracts ──► DuckDB + Parquet
python-holidays ("TH", 100% offline)      ──┘            │
                                                         ▼
                                      Expanding-Window CV + Feature Pipeline
                                    (Baselines, Ridge, LightGBM / CAMS-residual)
                                                         │
                                                         ▼
                                       MLflow Tracking & Model Registry (:5000)
                                                         │
                                                         ▼
                                        FastAPI + Uvicorn Inference API (:8000)
```

### Repository Structure

- `configs/cities.yaml` — Multi-city coordinates (`bangkok` active in L1; `chiang_mai` L2-ready; `khon_kaen`, `hat_yai`, `rayong` L3 placeholders).
- `configs/thresholds.yaml` — Thai PCD (`37.5` / `75.1` µg/m³), US EPA (`55.4` µg/m³), alert hysteresis (`2h` persistence / `6h` cooldown), and dual-gate drift thresholds (`1.25x` MAE, `SS_CAMS < 0` for `72h`).
- `src/pm25_ops/` — Core Python package (`config.py`, `ingestion/`, `storage/`, `features/`, `modeling/`, `serving/`).
- `docker/` — `Dockerfile.api` (lean CPU Python 3.11) and `docker-compose.yml` (`mlflow` + `api`).
- `.github/workflows/ci.yml` — Automated lint (`ruff`), quota verification (`research/quota_check.py`), and `pytest` suite.
- `research/` — Verified framing artifacts and quota assertions.

---

## Level 1 Day-1 Quickstart

### 1. Verify Open-Meteo Quota Gate

```bash
python research/quota_check.py
```

### 2. Create Environment & Install Package

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
```

*(No API keys are required for Levels 1–2.)*

### 3. Run Schema & Leakage Tests

```bash
pytest tests/test_schemas.py tests/test_leakage.py -v
```

### 4. Run One-Time Bangkok Backfill: CAMS + Weather, Then Station Ground Truth

```bash
python -m pm25_ops.ingestion.open_meteo --city bangkok --days 730 --pace-sec 1.0
python -m pm25_ops.ingestion.stations backfill --city bangkok --days 75
python -m pm25_ops.ingestion.stations build-dataset --city bangkok
```

The forecast **target is measured PM2.5**: the hourly median across the Thai PCD
reference monitors listed in [`configs/stations.yaml`](configs/stations.yaml).
CAMS stays in the model as a covariate and as the `SS_CAMS` reference forecast.
`build-dataset` writes `data/processed/bangkok.parquet`, which the training,
multi-city, and continuous-training CLIs read. See *Ground-Truth Station Target* below.

### 5. Train & Benchmark Baselines + LightGBM in MLflow

```bash
mlflow ui --port 5000
python -m pm25_ops.modeling.train --city bangkok --horizons 6 24
```

### 6. Replay Bangkok Golden Reference Events

```bash
pytest tests/test_golden_events.py -k bangkok -v
```

### 7. Launch Local Docker Stack & Verify API SLA

```bash
docker compose -f docker/docker-compose.yml up --build -d
pytest tests/test_api.py -v
```

Target Level 1 gates:
- `GET /health` returns HTTP `200` with active model/run metadata.
- `POST /predict` passes schema validation with local `p95 < 250 ms`.
- Winning `LightGBM` achieves `SS_CAMS > 0` and beats Persistence and 24h Seasonal Naive overall and on peak episodes (`> 37.5` and `> 55.4 µg/m³`).

---

## Level 2: Multi-City, Hourly Scoring & Live Dashboard

Level 2 activates **Bangkok + Chiang Mai** (`0.96%` of the Open-Meteo daily cap), compares a global multi-city LightGBM model against per-city fleet models, automates hourly live scoring & delayed-actual reconciliation, and serves a public **Streamlit** observability dashboard.

### 1. Multi-City Benchmark (Global vs. Per-City Fleet)

```bash
python -m pm25_ops.modeling.multicity --cities bangkok chiang_mai --horizons 6 24
# Offline synthetic smoke test (no network required):
python -m pm25_ops.modeling.multicity --cities bangkok chiang_mai --horizons 6 24 --synthetic-smoke
```

### 2. Automated Hourly Scoring, Reconciliation & Alert Episodes

```bash
python -m pm25_ops.scoring.hourly_job --cities bangkok chiang_mai --horizons 6 24
# Offline synthetic smoke test writing Parquet ledgers to data/ledgers/:
python -m pm25_ops.scoring.hourly_job --cities bangkok chiang_mai --synthetic-smoke
```

In production, `.github/workflows/hourly_score.yml` runs this job on an hourly cron (`15 * * * *`) and optionally syncs `data/ledgers/` to a free Hugging Face Dataset repo (`HF_DATASET_REPO`).

### 3. Local Streamlit Dashboard & Docker Compose

```bash
pip install -e ".[dev,dashboard]"
streamlit run app/dashboard.py
# Or launch MLflow (:5000) + FastAPI (:8000) + Streamlit (:8501) together:
docker compose -f docker/docker-compose.yml up --build -d
```

### 4. Opt-In Local-Only Observability (Prometheus + Grafana)

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.observability.yml up -d
```

- **Prometheus** (`Apache-2.0`, `http://localhost:9090`) scrapes `api:8000/metrics` every `15s`.
- **Grafana** (`AGPL-3.0-only`, `http://localhost:3000`) is strictly isolated to this local-only opt-in compose file and excluded from public deployment.

### 5. Zero-CC Public Dashboard Deployment (2026 Policy-Compliant)

> **Policy Note (2026):** Hugging Face Spaces now requires a paid **PRO (\$9/mo)** subscription for `SDK: Docker` Spaces, while `SDK: Static` remains 100% free. `docker/Dockerfile.space` is retained for self-hosted Docker or PRO accounts, and two **100% free, zero-credit-card** deployment paths are built in:

1. **Streamlit Community Cloud (Interactive Dashboard — Free, Zero CC)**:
   - Push this repository to GitHub and deploy directly at [share.streamlit.io](https://share.streamlit.io/) with **Main file path** set to `app/dashboard.py`.
   - Root `requirements.txt` and `.streamlit/config.toml` are preconfigured to install `pm25_ops`, `streamlit`, and `plotly` automatically.
   - Optionally add `HF_DATASET_REPO = "<org>/<dataset>"` in Streamlit Cloud **App Settings -> Secrets** to hydrate live hourly Parquet ledgers synced by `.github/workflows/hourly_score.yml`.

2. **GitHub Pages & Hugging Face `SDK: Static` (Always-On Static HTML — Free, Zero CC)**:
   - Run the zero-dependency static builder locally or via `.github/workflows/deploy_pages.yml`:
     ```bash
     python -m app.build_static --ledger-dir data/ledgers --report-dir data/reports --output-dir site
     ```
   - Enable **Settings -> Pages -> Source: GitHub Actions** in your GitHub repo to publish `site/index.html` + `site/evidently_report.html` automatically every hour.
   - Optionally set `HF_TOKEN` (secret) and `HF_STATIC_SPACE_REPO` (variable) to mirror `site/` (`sdk: static`) to a free Hugging Face Static Space.

---

## Level 3: Drift Observability, Conformal Intervals & Continuous Training

Level 3 closes the MLOps loop with **dual-gate drift monitoring**, **80%/90% conformal prediction intervals**, automated **Continuous Training (CT)** with **MLflow Model Registry** promotion/rollback, and optional ground-station calibration.

### 1. Dual-Gate Drift & Evidently Reporting (`pm25_ops.monitoring.drift`)

```bash
pip install -e ".[dev,dashboard,monitoring]"
python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers --output-dir data/reports
# Offline synthetic smoke test (generates data/reports/drift_status.json & evidently_report.html):
python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers --output-dir data/reports --synthetic-smoke
```

- **Dual-Gate Invariant**: Raw covariate PSI/Wasserstein shifts alone (e.g., Typhoon Yagi rain washout) emit an **Informational Regime Shift — No Retrain** badge. Automated retraining triggers only on **true model degradation**: `7-day rolling MAE > 1.25x` validation baseline **OR** `SS_CAMS < 0` for `72` consecutive hours.
- **Dashboard Integration**: `app/dashboard.py` organizes live observability into three tabs — **Live Forecast vs Actual** (with shaded **80% & 90% Conformal Prediction Interval bands**), **Drift & Dual-Gate** (Dual-Gate badge, covariate PSI, regime-stratified residuals, and embedded `evidently_report.html`), and **Alerts & HITL Log** (active episodes + DuckDB-backed operator incident qualification log via `pm25_ops.monitoring.hitl`).

### 2. Conformal Intervals & Continuous Training (`pm25_ops.modeling.continuous_train`)

```bash
python -m pm25_ops.modeling.continuous_train --cities bangkok chiang_mai --horizons 6 24
# Force an offline synthetic smoke retrain + conformal calibration + registry promotion:
python -m pm25_ops.modeling.continuous_train --cities bangkok chiang_mai --horizons 6 24 --force --synthetic-smoke
```

- **Uncertainty Calibration (`pm25_ops.modeling.conformal`)**: Computes distribution-free non-negative `80%` (`pred_lower_80`/`pred_upper_80`) and `90%` (`pred_lower_90`/`pred_upper_90`) split conformal bounds plus `EnbPI`/`ACI` online adaptive conformal updates.
- **MLflow Model Registry Promotion & Rollback (`pm25_ops.modeling.registry`)**: Registers each retrained candidate under alias `Challenger`, validates against Golden Reference Events and `SS_CAMS > 0` / MAE gates, promotes to `Champion` (preserving the prior model as `PreviousChampion`), and supports instant one-call rollback via `rollback_to_previous_champion()`.
- **Scheduled CT Workflow**: `.github/workflows/continuous_train.yml` runs a daily drift-gate check (`30 2 * * *`), a monthly safe refresh (`0 3 1 * *`), and manual `workflow_dispatch` (`force_retrain`).

### 3. Ground-Truth Station Target (Air4Thai / OpenAQ)

Training, hourly scoring, alerts, reconciliation and drift all use **measured
station PM2.5**, not the CAMS model value (`pm25_ops.ingestion.stations`).

- **Target definition**: hourly median of Thai PCD reference monitors (Air4Thai
  `stationType: GROUND`) per city in `configs/stations.yaml`. BMA (`bkp*`) and
  mobile (`o*`) units are excluded. Hours with fewer than `min_stations` readings
  have no target.
- **Primary feed — Air4Thai history** (`Air4ThaiClient.fetch_history`, keyless):
  hourly values, local Bangkok time converted to UTC, about **75 days of
  retention**. The hourly job pulls the last 10 days on every run for lag
  features. Note that the Air4Thai *snapshot* endpoint reports a 24-hour mean,
  not an hourly value.
- **Multi-year history — OpenAQ archive** (keyless HTTPS reads of
  `s3://openaq-data-archive/`): needs each monitor's OpenAQ location ID. Find
  them once with a free key, add them to `openaq_location_ids`, then backfill:
  ```bash
  OPENAQ_API_KEY=... python -m pm25_ops.ingestion.stations discover-openaq --city bangkok
  python -m pm25_ops.ingestion.stations backfill --city bangkok --days 730 --source openaq
  ```
  Air4Thai wins wherever both sources cover the same hour, so a monitor is never
  counted twice.
- **CAMS as a feature**: `cams_pm2_5` (CAMS at each hour) yields
  `cams_pm2_5_forecast` (CAMS at the target hour), `cams_pm2_5_current`, and a
  causal station-minus-CAMS bias (`station_cams_bias_current`, 24h rolling mean).
- **Gaps**: station outages of 3 hours or less are linearly interpolated for lag
  features only. Interpolated hours are never used as training targets or
  reconciliation actuals. Longer outages stay missing.
- **Fallbacks and legacy mode**: if no station data arrives for a city, the
  hourly job warns and scores that city on CAMS, and those predictions are not
  reconciled. `--target-source cams` (hourly job) and `build-dataset
  --target-source cams` reproduce the old CAMS-as-target behaviour.
- **TLS caveat**: Air4Thai's history host serves an incomplete certificate chain
  that OpenSSL rejects. Like the existing snapshot client, the history client
  retries once without verification (read-only public data, no credentials)
  and logs a warning.
