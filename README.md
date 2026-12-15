# Bangkok & Multi-City Hourly PM2.5 Forecast & Drift Observability Ops

CPU-only, zero-credit-card MLOps pipeline that forecasts hourly ambient $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) at **`+6h`** and **`+24h`** horizons across Thailand — starting with a reproducible **Level 1 Bangkok** vertical slice then **Chiang Mai** (Level 2), and now serving a **7-city fleet** (Level 3): Bangkok, Chiang Mai, Chiang Rai, Nan, Khon Kaen, Hat Yai and Rayong.

See [`framing-dossier.md`](./framing-dossier.md) (English) or [`docs_th/framing-dossier.md`](./docs_th/framing-dossier.md) (ภาษาไทย / Thai) for the complete technical framing, data compliance matrix, benchmark ladder, Golden Reference Events, and Level 1–3 ADRs.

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

- `configs/cities.yaml` — Multi-city coordinates for the 7 active Thai cities (`bangkok`, `chiang_mai`, `chiang_rai`, `nan`, `khon_kaen`, `hat_yai`, `rayong`).
- `configs/thresholds.yaml` — Thai PCD (`37.5` / `75.1` µg/m³), US EPA (`55.4` µg/m³), alert hysteresis (`2h` persistence / `6h` cooldown), and dual-gate drift thresholds (`1.25x` MAE, `SS_CAMS < 0` for `72h`).
- `src/pm25_ops/` — Core Python package (`config.py`, `ingestion/`, `storage/`, `features/`, `modeling/`, `scoring/`, `serving/`, `monitoring/`).
- `docker/` — `Dockerfile.api` (lean CPU Python 3.11), `Dockerfile.space`, `docker-compose.yml` (`mlflow` + `api` + `streamlit`), and opt-in `docker-compose.observability.yml`.
- `docs_th/` — Thai translations of the framing dossier ([`docs_th/framing-dossier.md`](./docs_th/framing-dossier.md)) and research documents.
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

In production, `.github/workflows/hourly_score.yml` runs this job on an hourly cron (`15 * * * *`). With `HF_DATASET_REPO` set, it restores the accumulated history from a free Hugging Face Dataset before scoring and writes history and `data/ledgers/` back afterwards (Level 3 §6).

### 3. Local Streamlit Dashboard & Docker Compose

The dashboard (`app/dashboard.py`, copy in `app/content.py`, Thai/English) is written for
people who do not know the project:

- **Headline**: the latest station measurement, the forecast 6 h and 24 h ahead with its
  likely range, each with its Thai PCD color level, plus health advice for the peak of the
  next 24 h.
- **Timeline**: the last 48 h measured, joined to the next 24 h forecast. Each future hour
  uses the most recent issue covering it (+6 h model for the first 6 h, +24 h after that).
- **Detail tabs (5 tabs, Thai/English)**: **Why this forecast?**, **Where the numbers come from**, **How accurate?**, **How it works**, and **For operators** (drift, alerts, HITL log, and quota).
- It states which model is serving — the published Hugging Face Hub champion (e.g. `ridge@<date>+<rev>` or `lightgbm@<date>+<rev>`) when `PM25_MODEL_REPO` is configured (Level 3 §5), or the CAMS + persistence fallback when no champion is deployed or a city lacks sufficient ground-truth history.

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
   - Root `requirements.txt` holds only what the dashboard imports (`streamlit`, `plotly`, `pandas`, `numpy`, `pyarrow`). The dashboard reads Parquet ledgers and never imports `pm25_ops`, so the training stack (mlflow, LightGBM, scikit-learn, FastAPI, DuckDB) is not installed. That cuts a cold install from 119 packages / 712 MB / 86 s to 35 / 333 MB / 30 s (uv, clean venv), which speeds up redeploys and waking from sleep. A test keeps the file in step with the dashboard's imports. For training or serving, use `pip install -e .`.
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
- **Dashboard Integration**: `app/dashboard.py` is a bilingual (Thai/English) dashboard with a live headline + 72 h timeline (with shaded **80% & 90% Conformal Prediction Interval bands**) above **five detail tabs**: **Why this forecast?** (additive driver waterfall & feature breakdown), **Where the numbers come from** (per-station Air4Thai readings & condition indicator cards), **How accurate?** (plain-language MAE vs. raw CAMS, color-band accuracy, and historical Forecast vs. Actuals), **How it works** (purpose, data, pipeline, and limits), and **For operators** (Dual-Gate drift badge, covariate PSI, regime-stratified residuals, embedded `evidently_report.html`, active alert episodes, quota health, and DuckDB-backed HITL incident log via `pm25_ops.monitoring.hitl`).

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

### 4. Emission-Source Features (FIRMS Fires, Back-Trajectory, AOD, Traffic Proxy)

These features describe where the particles come from (`pm25_ops.ingestion.firms`,
`pm25_ops.features.fire`). Everything at issue time `t` uses only data available by `t`.

| Feature group | Columns | Source |
|---|---|---|
| Nearby fires | `fire_count_{50,100,200}km_24h`, `fire_frp_200km_24h` | NASA FIRMS VIIRS NOAA-20 + MODIS, detections acquired by `t − 3h` (NRT latency); low-confidence detections excluded |
| Upwind fires | `fire_upwind_count_200km_24h`, `fire_upwind_frp_200km_24h` | Same fires weighted by `max(0, cos(bearing − wind_from(t)))` |
| Transboundary transport | `traj_dx_km_24h`, `traj_dy_km_24h`, `traj_fire_count_48h`, `traj_fire_frp_48h` | 48h back-trajectory from the city's hourly 10 m wind; fires within 50 km of the path (catches smoke from Myanmar/Laos only when the air came that way) |
| Aerosol load | `cams_aod_current`, `cams_dust_current` | Open-Meteo CAMS `aerosol_optical_depth`, `dust` (same Air Quality call, quota unchanged) |
| Traffic / combustion | `cams_no2_current`, `cams_co_current`, `is_working_day_target`, `is_rush_hour_target` | CAMS NO2/CO plus a Bangkok-calendar rush-hour proxy (07–09, 16–19 local, working days) |

```bash
# Live: keyless rolling 7-day FIRMS feeds (the hourly job does this every run)
python -m pm25_ops.ingestion.firms live
# History for training: free MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/map_key/
FIRMS_MAP_KEY=... python -m pm25_ops.ingestion.firms backfill --days 730
python -m pm25_ops.ingestion.stations build-dataset --city chiang_mai
```

Caveats:
- **Unknown, not zero.** Hours whose 48h fire window starts before stored hotspot coverage
  get `NaN` fire features, never `0`. Without a FIRMS backfill, `build-dataset` skips fire
  features and logs a warning.
- **Crude trajectory.** It uses wind at the city point only: no spatial wind field, no
  vertical motion. Treat it as a direction-of-arrival proxy, not HYSPLIT. Country
  attribution of fires (Myanmar vs Laos vs Thailand) is not done; the FIRMS `country`
  endpoint is not available.
- **AOD is modelled.** It is CAMS AOD (assimilates MODIS/VIIRS AOD), not raw satellite
  retrievals (MAIAC needs NASA Earthdata and per-granule processing).
- **No real traffic data.** No free, keyless hourly Bangkok traffic feed was found; NO2/CO
  and the calendar proxy stand in.
- **No measured gain yet.** On 75 days of real Oct–Dec data the AOD/NO2/CO/traffic
  features moved CV MAE by only ±0.1–0.17 µg/m³. Fire features need a FIRMS backfill and a
  burning season (Feb–Apr, Golden Events #2/#4) to be evaluated.

### 5. Model Registry on Hugging Face (`pm25_ops.modeling.hub_registry`)

How a trained model reaches the hourly job. Before this, training wrote pickles into a local
`mlruns/` that nothing deployed, so live scoring always used the CAMS + persistence fallback.

```bash
# 1. Train: CV every servable candidate, keep the lowest out-of-fold MAE, refit on all data
python -m pm25_ops.modeling.hub_registry train --cities bangkok chiang_mai
# 2. Publish to a Hugging Face model repo (needs `hf auth login` or HF_TOKEN with write access)
python -m pm25_ops.modeling.hub_registry push --repo-id <user>/thailand-pm25-models
# 3. Serve: set the repository variable PM25_MODEL_REPO=<user>/thailand-pm25-models.
#    The hourly job pulls the champions (no token for a public repo) before scoring.
python -m pm25_ops.scoring.hourly_job --model-repo <user>/thailand-pm25-models
```

- **Champion = lowest CV MAE among every servable model**: persistence, same hour yesterday,
  raw CAMS, ridge, LightGBM direct and LightGBM CAMS-residual. A simple model wins when it is
  genuinely better. On 75 days of real Oct–Dec data that is ridge for all four city/horizon
  pairs (e.g. Bangkok +6h CV MAE 5.72 vs raw CAMS 7.83 µg/m³).
- **No pickle.** `model.json` holds features, CV results of all candidates, training window
  and ridge coefficients. LightGBM boosters are saved in LightGBM's text format. Nothing
  executes code when loaded, so downloading from a public hub is safe.
- **Calibrated range.** The forecast band is split-conformal: the 80%/90% quantiles of the
  champion's out-of-fold absolute errors. It replaces the fixed ±15%.
- **Fails safe.** If the download fails, a required feature is missing or a row cannot be
  scored (e.g. CAMS missing for a residual model), that row uses the fallback blend.
  Predictions record the model as `ridge@2026-12-15+<revision>`.
- Each pull is pinned to the commit sha the Hub reports and written to
  `artifacts/models/.registry_revision`.
- **Retrained weekly in CI** by `.github/workflows/retrain_champions.yml` (Mondays 03:00 UTC,
  or run it by hand). It restores the history dataset (§6), rebuilds the per-city training
  frames, trains and pushes. A city with under three weeks of ground truth is skipped, so its
  published model stays in place.

### 6. Persistent History in a Hugging Face Dataset (`pm25_ops.storage.hf_history`)

GitHub Actions runners start with an empty disk. Without persisted history every hourly run
began from a blank DuckDB. Ground truth never accumulated past Air4Thai's ~75-day window, CI
had nothing to retrain on, and a re-run could re-issue an old forecast with data that arrived
after it. The hourly workflow therefore:

1. **pulls** `history/` from the dataset repo `HF_DATASET_REPO` into DuckDB (public repo, no
   token). Rows are added with `INSERT OR IGNORE`, so a pull never overwrites fresher data;
2. scores and reconciles as before. Forecasts are **write-once** per issue time: an hour that
   was already scored keeps its original forecast;
3. **pushes** the database back as `history/{table}/{YYYY-MM}.parquet`, plus the dashboard
   `ledgers/` and a dataset card. This runs only after a successful pull. Monthly files are
   byte-deterministic, so only the current month's files change each hour.

```bash
python -m pm25_ops.storage.hf_history pull --repo-id <user>/thailand-pm25-data
python -m pm25_ops.storage.hf_history push --repo-id <user>/thailand-pm25-data --ledger-dir data/ledgers
```

`push` refuses a database that never pulled an existing history, because that would replace
remote months with smaller ones. Tables: station PM2.5, CAMS air quality, weather, FIRMS
hotspots and issued predictions. The dataset card lists row counts, coverage and source
attribution. Pushing needs the `HF_TOKEN` repository secret (a write token); pulling and the
Streamlit dashboard do not.

### 7. Explainability: why this forecast, and where the numbers come from (`pm25_ops.modeling.explain`)

Each hourly run explains the newest +6 h and +24 h forecast of every city and writes the
result to `data/ledgers/explanations.parquet`. The breakdown is exact and additive:
`base_value + sum(contribution) == y_pred`.

| Model serving | How the contributions are computed |
|---|---|
| Ridge | `coef × (x − training mean) / scale`; base = intercept (the forecast under average training conditions). This is the exact SHAP value of a linear model. |
| LightGBM | TreeSHAP from LightGBM itself (`pred_contrib=True`), so no extra dependency. A CAMS-residual model adds the CAMS forecast as a `cams_anchor` term. |
| Persistence / raw CAMS | The model passes one input straight through, so that input is the whole forecast. |
| CAMS + persistence fallback | Fixed weights × values (the weights are shared with the blend itself). |

Each input maps to a driver group: recent measurements, CAMS, weather, fires and air-mass
origin, CAMS haze/combustion gases, and season/time/traffic. Inputs the champion does not use
(for example fire features for a model trained before FIRMS history existed) are still recorded
with `in_model = False`, so the dashboard can show current conditions without implying they
moved the forecast. `station_readings.parquet` holds the last 72 h of each configured
monitor, with names from `configs/stations.yaml`.

The dashboard turns these files into two tabs:

- **Why this forecast?** A waterfall from the baseline (gray) through each driver group
  (orange pushes the forecast up, green pulls it down) to the forecast (blue). It comes with
  plain-language sentences naming the strongest inputs and their values, and a table of every
  input. Calendar sin/cos pairs are folded into the real target month, weekday and hour.
- **Where the numbers come from:**
  - **The measured value.** The city value is the median of the Air4Thai stations that
    reported in that hour. A bar per station shows each reading and the median, and the
    tab lists stations that did not report.
  - **Conditions behind it.** Indicator cards cover fires within 200 km and upwind, where the
    air was 24 h ago, ventilation (mixing height and wind), rain, traffic and combustion gases,
    and regional haze. Each card shows the model's contribution from exactly its own inputs,
    or says the current model does not use them.

Contributions describe what the model relied on, not proven physical causes. The dashboard
says this in both languages.

### 8. The City Fleet: Adding a City

`configs/cities.yaml` is the single switch: every city marked `active: true` is scored by the
hourly job, retrained by the weekly workflow and listed on the dashboard. No workflow names
cities. The fleet now covers seven cities, at 3.36 % of the Open-Meteo daily cap (`research/quota_check.py`
asserts the active fleet stays under 20 %):

| City | Why it is in the fleet | Air4Thai monitors |
|---|---|---|
| Bangkok, Chiang Mai | Original Level 1–2 cities | 6, 2 |
| Chiang Rai, Nan | Northern burning season; transboundary smoke from Myanmar and Laos | 57t, 67t |
| Khon Kaen | Northeast; sugarcane and rice-straw burning | 46t |
| Rayong | Eastern Seaboard industry (Map Ta Phut) | 30t, 74t |
| Hat Yai | South; peat-fire haze from Sumatra and Borneo | 44t |

To add a city:

1. Add it to `configs/cities.yaml` with `active: true`, and its Air4Thai `GROUND` monitors (with
   display names) to `configs/stations.yaml`. `tests/test_cities.py` fails until both exist.
2. Add its Thai and English names to `CITY_NAMES` in `app/content.py`.
3. After merging, run the **Backfill City History** workflow (Actions → Run workflow) with the
   new city IDs. It adds two years of CAMS and weather history plus the ~75 days that Air4Thai
   keeps to the Hugging Face Dataset. It shares the hourly job's concurrency group, so the two
   never push over each other.

Until the weekly retraining has at least three weeks of station readings for a new city, that
city is served by the CAMS + persistence fallback, and its explanations say so. A city with a
single monitor (Chiang Rai, Nan, Khon Kaen, Hat Yai) is only as current as that monitor: when
it reports late, that city's newest forecast is older than the others.

