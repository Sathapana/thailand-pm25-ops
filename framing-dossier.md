# Technical Framing Dossier: Bangkok & Multi-City Hourly PM2.5 Forecast & Live Drift Observability Ops

> **Document Role:** Execution-ready R&D and MLOps architecture blueprint synthesized from verified artifacts in [`research/`](./research/). Designed for Day-1 implementation by an intermediate (`05-06/10`) learner fluent in Python/`pandas`/`scikit-learn` who is building Docker, FastAPI, MLflow, Pandera, Evidently, CI/CD, and live observability from scratch on CPU-only, zero-credit-card infrastructure.

---

## 1. Executive Framing

- **Track & Difficulty**: `MLOps & Production Deployment (Observability & Live Dashboard Focus)` — `05-06/10`
- **Operational Objective**: Build a reproducible, CPU-friendly, end-to-end MLOps system that forecasts hourly ambient $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) at **`+6h`** and **`+24h`** horizons across Thailand — starting with **Bangkok** in Level 1, expanding to **Bangkok + Chiang Mai** in Level 2, and now serving an active **7-city fleet** in Level 3 (**Bangkok, Chiang Mai, Chiang Rai, Nan, Khon Kaen, Hat Yai, Rayong**) against measured Thai PCD ground-station medians (ADR-4). The system serves predictions via a containerized **FastAPI** service and hourly **GitHub Actions** jobs, reconciles delayed station actuals automatically, retrains pickle-free champions weekly to **Hugging Face Hub**, and monitors **live Prediction-vs-Actual performance, additive forecast explanations, peak-episode safety, and dual-gate drift** on public zero-CC dashboards.
- **Target Operational SLAs**:
  - **Inference Latency**: FastAPI `POST /predict` **`p95 < 250 ms`** locally (`< 500 ms` on free CPU container).
  - **Pipeline Freshness & Runtime**: Hourly GitHub Actions ingestion + scoring job completes in **`< 3 min`** with **`<= 15 min`** data freshness lag after the top of the hour.
  - **Data Contract Integrity**: **`0`** Pandera schema violations persisted into feature or prediction stores.
  - **API Quota Safety**: Steady-state Open-Meteo usage strictly **`< 20%`** of the `10,000` weighted calls/day free cap (`0.96%` for 2 cities; `2.40%` for 5 cities; **`3.36%`** for the active **7-city** fleet).
  - **Forecast Value Gate**: Deployed models must beat **Persistence**, **24h Seasonal Naive**, and **Open-Meteo raw CAMS Global** ($SS_{\text{CAMS}} > 0$) overall with non-degradation on hazardous episodes (`PM2.5 > 37.5 µg/m³` and `> 55.4 µg/m³`).
- **Free-Access & Open-Source Guarantee**:
  - **100% Free-Access / Open Data (Zero Credit Cards)**: Primary live & historical feeds use keyless **Open-Meteo APIs** (`FREE_API_NO_CC`, CC BY 4.0 non-commercial), **Air4Thai PCD Thailand** (`OPEN_DATA`, keyless ground-station target), **OpenAQ AWS Open Data Archive** (`OPEN_DATA`, `--no-sign-request`) / **OpenAQ API v3** (`FREE_API_NO_CC`, free email key), **NASA FIRMS** (`OPEN_DATA`, keyless rolling 7-day live feeds / free `MAP_KEY` backfill), and offline **`python-holidays`** (`OPEN_DATA`, `MIT`).
  - **100% Open-Access Literature**: Every foundational textbook, paper, and engineering guide is openly readable (`OPEN_ACCESS`: FPP3, Google Rules of ML, Google Cloud MLOps, NeurIPS/arXiv/PMC/official docs; zero paywalled links).
  - **100% Permissive OSI Core Stack + Local-First / Zero-CC Deployment (2026 Policy-Compliant)**: Runs locally on CPU via Python + Docker Compose, with automated hourly scoring, weekly champion retraining, and CI/CT on **GitHub Actions**, persistent monthly Parquet history & pickle-free champion artifacts on **Hugging Face Dataset & Model Hub**, and zero-CC public dashboard hosting on **Streamlit Community Cloud** (interactive 5-tab bilingual UI) plus **GitHub Pages & Hugging Face Spaces (`SDK: Static`)** *(note: HF `SDK: Docker` Spaces became PRO-only in 2026; `docker/Dockerfile.space` is retained for self-hosted/PRO use)*. All core libraries use permissive OSI licenses (`MIT`, `BSD-3-Clause`, `Apache-2.0`); optional local-only **`Grafana`** (`AGPL-3.0-only`) is strictly isolated in an opt-in local compose profile.

---

## 2. Data Dictionary & Ingestion Blueprint

### 2.1 Verified Data Sources & Compliance Matrix

| Role | Source / Endpoint | Cadence & Spatial Reality | Access & License | Auth & Rate Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Live & Historical AQ** | [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (`https://air-quality-api.open-meteo.com/v1/air-quality`, `domains=cams_global` / `auto`) | Updated every **12h** (`00:00`/`12:00 UTC`); native **3-hourly** CAMS Global **`0.4°` (~45 km)** interpolated to hourly; archive from **Aug 2022**; `past_days` up to 92; 5-day forecast | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | Keyless; shared **10,000 weighted calls/day**, 5,000/hr, 600/min |
| **Primary Live Weather Covariate** | [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs) (`https://api.open-meteo.com/v1/forecast`) | Hourly continuous operational NWP runs; `past_days` up to 92, `forecast_days` up to 16 | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | Keyless; shared Open-Meteo free tier |
| **Skew-Free Historical Weather Training** | [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) (`https://historical-forecast-api.open-meteo.com/v1/forecast`) | Hourly archive of past operational NWP forecast runs since **~2021–2022** (matches live forecast noise profile) | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | Keyless; shared Open-Meteo free tier |
| **Historical Weather Reference (Diagnostic Only)** | [Open-Meteo Historical Weather / Archive API](https://open-meteo.com/en/docs/historical-weather-api) (`https://archive-api.open-meteo.com/v1/archive`, ERA5 `0.25°` / ERA5-Land `0.1°`) | Hourly reanalysis since 1940; **~5-day minimum latency** and up to **~2 months** for full ECMWF quality-controlled consolidation | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | Keyless; shared Open-Meteo free tier |
| **Calendar Enrichment (Offline)** | [`python-holidays`](https://github.com/vacanza/python-holidays) (`holidays.country_holidays("TH")`) | Static/versioned offline Python package supporting Thai Buddhist lunar-solar & royal holidays | `OPEN_DATA (MIT License)` | None (100% offline, zero network calls) |
| **Optional L3 Ground Truth (Live Stations)** | [OpenAQ API v3](https://docs.openaq.org/) (`https://api.openaq.org/v3/`, Thai PCD / Air4Thai monitors) | Hourly station telemetry; REST pagination hard-capped at `limit=1000` rows/page | `FREE_API_NO_CC (Provider Open Data; PCD / OpenAQ attribution)` | Free email registration at [OpenAQ Explorer](https://explore.openaq.org/register); `X-API-Key` header required (v1/v2 retired); **60 req/min, 2,000 req/hr** |
| **Optional L3 Ground Truth (Bulk History)** | [OpenAQ AWS Open Data Archive](https://registry.opendata.aws/openaq/) (`s3://openaq-data-archive/records/csv.gz/locationid={id}/year={year}/`) | Daily `.csv.gz` partitions (bypasses v3 REST pagination caps) | `OPEN_DATA (Provider Open Data / AWS Open Data Registry)` | Keyless (`--no-sign-request`, no AWS account required) |
| **Optional L3 Ground Truth (Direct PCD)** | [Air4Thai PCD Thailand](http://air4thai.pcd.go.th/services/getNewAQI_JSON.php) | Hourly snapshot of **current readings only** (no historical query params) | `OPEN_DATA (Thai Government Open Data; PCD attribution)` | Keyless; polite hourly polling; encodes missing pollutants as numeric **`-1`** (requires `-1 -> NaN` Pandera coercion); watch strict TLS cert-chain issues in minimal containers |

#### Audited & Rejected Sources
- **WAQI / AQICN (`https://api.waqi.info/`) — Rejected**: Although a free email token is offered (~1,000 req/min), its Terms of Service strictly prohibit bulk caching, archiving, or redistribution without explicit written permission and provide no open bulk historical backfill on the free tier.
- **Nager.Date (`https://date.nager.at/api/v3/`) — Rejected**: Thailand (`TH`) exists only as an enum stub (`CountryCode.cs`) and returns *"No public holidays for Thailand available"* due to Buddhist lunar-solar calendar calculations. Offline `python-holidays` (`MIT`) eliminates both empty-calendar errors and API fragility.

### 2.2 Target Cities, Coordinates & Core Feature Schema

- **Level 1 Single-City Slice**: **Bangkok** (`13.7563°N, 100.5018°E`)
- **Level 2 Core Pair (2 Cities)**: **Bangkok** + **Chiang Mai** (`18.7883°N, 98.9853°E`)
- **Level 3 Active Fleet (7 Cities in `configs/cities.yaml`)**: **Bangkok**, **Chiang Mai**, **Chiang Rai** (`19.9105°N, 99.8406°E`), **Nan** (`18.7756°N, 100.7730°E`), **Khon Kaen** (`16.4322°N, 102.8236°E`), **Hat Yai** (`7.0086°N, 100.4747°E`), **Rayong** (`12.6814°N, 101.2816°E`)

| Group | Exact Column / Variable Names | Units & Constraints (Pandera Contract) |
| :--- | :--- | :--- |
| **Lineage Keys** | `city_id`, `timestamp_utc`, `forecast_issue_time_utc`, `target_time_utc`, `horizon_h` | Strict UTC ISO-8601 (`timezone=UTC` in API params); `horizon_h in {6, 24}`; composite primary key `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` |
| **Air Quality (9 vars, `<= 10` weight floor)** | `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `ozone`, `us_aqi`, `european_aqi`, `aerosol_optical_depth`, `dust` | `pm2_5 >= 0`, `pm10 >= 0`, non-negative pollutants/aerosols; null-rate guard per batch; CAMS `pm2_5` is covariate & `SS_CAMS` reference (station median is target `y` per ADR-4) |
| **Meteorology (7 vars, `<= 10` weight floor)** | `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `boundary_layer_height`, `surface_pressure` | `0 <= relative_humidity_2m <= 100`, `precipitation >= 0`, `wind_speed_10m >= 0`, `0 <= wind_direction_10m <= 360`, `boundary_layer_height >= 0` (available under Additional Variables across Forecast, Historical Forecast & ERA5 Archive) |
| **Calendar & Derived Features** | `is_th_holiday`, `hour_bkk_sin/cos`, `dow_bkk_sin/cos`, `doy_sin/cos`, `pm2_5_lag_{1,3,6,24,48,168}h`, `pm2_5_roll_mean_24h`, `wind_u`, `wind_v`, `cams_pm2_5_forecast` | Derived strictly from timestamps `<= forecast_issue_time_utc` (for lags) and target-hour weather/CAMS forecasts issued at `<= forecast_issue_time_utc` (zero future leakage) |

### 2.3 Live Polling vs. Historical Backfill Strategy

1. **Live Hourly Polling (Production Loop)**:
   - Query `air-quality-api.open-meteo.com/v1/air-quality` (`7` AQ vars) and `api.open-meteo.com/v1/forecast` (`7` weather vars) with `past_days=2&forecast_days=2&timezone=UTC` (`4`-day window `<= 14`, `7` vars `<= 10` $\rightarrow$ exactly **`1.0` weighted call/city/endpoint**).
   - Never query ERA5 (`archive-api`) for recent 0–5 day actuals due to its ~5-day minimum publication lag (up to ~2 months consolidation).
   - Store both the newly issued `+6h`/`+24h` forecasts and the `past_days=2` realized hourly `pm2_5` values to reconcile prior predictions automatically via idempotent DuckDB `UPSERT`s.
2. **One-Time 2-Year Historical Backfill (`730` Days)**:
   - Backfill **3 Open-Meteo streams** over `730` days (safely within CAMS Global Aug 2022+ and Historical Forecast 2021+ coverage): (a) **Air Quality API**, (b) **Historical Forecast API** (primary skew-free training covariates), and (c) **ERA5 Archive API** (offline training-serving skew ablation reference only).
   - Chunk each city and stream into **8 quarterly requests** (`6 × 91` + `2 × 92` days = `730` days) so every chunk exceeds `14` days (zero call-weight floor rounding) and avoids HTTP timeouts.
   - Enforce **`1 req/s` polite pacing** (`time.sleep(1.0)` + exponential backoff on HTTP 429/5xx) and persist locally to partitioned Parquet + DuckDB so backfills execute once.
   - For optional Level 3 ground-station history, bypass OpenAQ v3 REST (`limit=1000`) and pull daily `.csv.gz` partitions directly from `s3://openaq-data-archive/` via `--no-sign-request`; respect `x-ratelimit-used` and `x-ratelimit-reset` headers on live OpenAQ v3 queries.
3. **CAMS `0.4°` 3h-Native / 12h-Update Reality**:
   - Open-Meteo interpolates native 3-hourly CAMS Global (`~45 km`) runs updated at `00:00` and `12:00 UTC` into smooth hourly arrays. This captures regional thermal inversions and monsoon washout cleanly for deterministic Level 1–2 pipelines, but attenuates localized street-level peaks and creates minor assimilation step discontinuities at `00:00`/`12:00 UTC` (explicitly guarded via Golden Event #8 and optional Level 3 OpenAQ/Air4Thai calibration).

### 2.4 Code-Verified Quota Budget (`research/quota_check.py`)

Open-Meteo charges weighted calls against its free limits (`10,000/day`, `5,000/hr`, `600/min`, `310,000/31-day month`) using:

$$\text{weight} = n_{\text{locations}} \times \max\left(1.0, \frac{n_{\text{days}}}{14}\right) \times \max\left(1.0, \frac{n_{\text{variables}}}{10}\right) \times n_{\text{models}}$$

All calculations below are programmatically asserted in [`research/quota_check.py`](./research/quota_check.py) (exit code `0`):

| Workload Scenario | Weighted Calls / HTTP Requests | % of Free Tier Cap | Storage / Safety Verification |
| :--- | :--- | :--- | :--- |
| **Steady-State Hourly (2 Core Cities: Bangkok + Chiang Mai)** | `4.0`/hr, **`96`/day**, **`2,976`/31-day mo** | **`0.96%`** daily & monthly (`< 20%` gate) | Well inside `5,000/hr` and `10,000/day` limits |
| **Steady-State Hourly (5 Cities: + Khon Kaen, Hat Yai, Rayong)** | `10.0`/hr, **`240`/day**, **`7,440`/31-day mo** | **`2.40%`** daily & monthly (`< 20%` gate) | Scales cleanly with zero quota risk |
| **Steady-State Hourly (7 Active Cities: Full Fleet in `configs/cities.yaml`)** | `14.0`/hr, **`336`/day**, **`10,416`/31-day mo** | **`3.36%`** daily & monthly (`< 20%` gate) | Verified by `research/quota_check.py`; +5-city one-off backfill = `782` weighted calls (`< 50%` daily cap combined) |
| **Optional L3 OpenAQ v3 Live (4 PCD Stations)** | `4` req/hr (2 stations/city) | **`0.20%`** of `2,000 req/hr` cap | Leaves >99% headroom |
| **2-Year Backfill (2 Cities, 730d × 3 Streams, 8 Quarterly Chunks)** | **`312.86`** weighted calls (**`48`** HTTP reqs); **`408.86`** w/ same-day polling | **`4.09%`** of daily cap | **`35,040`** rows (`17,520`/city), `~1.15 MB` Parquet, `~12.03 MB` DuckDB |
| **2-Year Backfill (5 Cities, 730d × 3 Streams, 8 Quarterly Chunks)** | **`782.14`** weighted calls (**`120`** HTTP reqs); **`1,022.14`** w/ same-day polling | **`10.22%`** of daily cap | **`87,600`** rows, `~2.86 MB` Parquet, `~30.08 MB` DuckDB |
| **Minutely Burst Pacing Check (5-City Backfill)** | Unpaced `<1 min` = `782.14 > 600/min` (breach); **`1 req/s` pacing** = **`394.29`/min** (`60 × 92/14`) | **`65.7%`** of `600/min` cap (safe) | **Mandatory `1 req/s` backfill pacing** enforced |
| **Naive Buggy Tight-Loop Trap (`1 req/s` on 2-City Live Bundle)** | `4.0` weighted calls/sec | Exhausts `5,000/hr` in **`20.8 min`**, `10,000/day` in **`41.7 min`** (single-city 1 req/s exhausts daily in **`2.78 hr`**) | Proves why scheduled hourly cron + local DuckDB caching is mandatory |

---

## 3. Baseline-to-SOTA Selection Matrix

### 3.1 Selected Active OSI Open-Source Stack

| Stage | Selected Method / OSS Tool | License & Health | Why Selected (and Grounded References) |
| :--- | :--- | :--- | :--- |
| **Zero-ML Baselines** | Persistence ($y_{t+h}=y_t$), 24h Seasonal Naive ($y_{t+h-24}$), & Open-Meteo raw CAMS Global `pm2_5` forecast | N/A (`OPEN_ACCESS` via [FPP3](https://otexts.com/fpp3/)) | Mandatory Level 1 floor: exposes diurnal persistence and proves ML beats the upstream atmospheric physics forecast before deployment. |
| **Linear Sanity Baseline** | [`scikit-learn`](https://github.com/scikit-learn/scikit-learn) (`Ridge` / `ElasticNet`, `TimeSeriesSplit`, `Pipeline`) | `OSS (BSD-3-Clause)` / `ACTIVE` | <2s CPU additive baseline (per [Zeng et al., arXiv:2205.13504](https://arxiv.org/abs/2205.13504) & [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)); serializing preprocessing inside `Pipeline` eliminates feature skew. |
| **Statistical Benchmark** | [`Nixtla/statsforecast`](https://github.com/Nixtla/statsforecast) (`SeasonalNaive`, `MSTL`, `AutoETS`) | `OSS (Apache-2.0)` / `ACTIVE` | Fast multi-city CPU statistical baselines and decomposition benchmarks; replaces heavy Stan-based libraries. |
| **Level 1–2 Production Winner** | [`LightGBM`](https://github.com/microsoft/LightGBM) (direct multi-horizon & CAMS-residual $\Delta_{t+h}$ regressor; optional [`skforecast`](https://github.com/skforecast/skforecast) wrapper) | `OSS (MIT)` / `ACTIVE` (`skforecast`: `BSD-3-Clause`) | 5–30s CPU retrain, `<5 MB` artifact, captures nonlinear weather-pollution thresholds (`wind_speed_10m` × `boundary_layer_height` × `precipitation`). Grounded in [Ke et al. (NeurIPS 2017)](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf), [Elsayed et al. (arXiv:2101.02118)](https://arxiv.org/abs/2101.02118), and [Zhong et al. (PMC8566180)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8566180/). |
| **Data Storage & Validation** | [`DuckDB`](https://github.com/duckdb/duckdb) + [`Pandera`](https://github.com/unionai-oss/pandera) + `pandas` / `httpx` | `OSS (MIT)` / `ACTIVE` (`pandas`/`httpx`: `BSD-3-Clause`) | Zero-server embedded OLAP SQL/Parquet ([DuckDB Docs](https://duckdb.org/docs/)) with lightweight DataFrame schema contracts and clean `pytest` integration (chosen over `Great Expectations` to avoid multi-file Data Context overhead for `05-06/10` learners). |
| **Experiment Tracking & Registry** | [`MLflow`](https://github.com/mlflow/mlflow) (Tracking + Model Registry `Champion`/`Challenger` aliases) | `OSS (Apache-2.0)` / `ACTIVE` | Canonical parameter, metric, artifact lineage, and alias-based model promotion/rollback ([MLflow Docs](https://mlflow.org/docs/latest/model-registry.html)). |
| **Serving & Packaging** | [`FastAPI`](https://github.com/fastapi/fastapi) + `Uvicorn` + Docker / Docker Compose + `pytest` | `OSS (MIT)` / `ACTIVE` (`Uvicorn`: `BSD-3-Clause`) | Lean typed Python REST API (`/predict`, `/health`, `/metrics`) with strict Pydantic contracts ([FastAPI Docker Guide](https://fastapi.tiangolo.com/deployment/docker/)). |
| **Observability & Public UI** | [`Evidently`](https://github.com/evidentlyai/evidently) + [`Streamlit`](https://github.com/streamlit/streamlit) | `OSS (Apache-2.0)` / `ACTIVE` | Automated `DataDriftPreset` / `RegressionPreset` HTML reports embedded directly inside a public live Prediction-vs-Actual Streamlit UI on zero-CC [Hugging Face Spaces (Docker SDK)](https://huggingface.co/docs/hub/spaces-sdks-docker). |
| **Level 3 Uncertainty & Streaming** | Conformal Intervals (`EnbPI` [arXiv:2010.09107](https://arxiv.org/abs/2010.09107) / `ACI` [arXiv:2106.00170](https://arxiv.org/abs/2106.00170)) & [`online-ml/river`](https://github.com/online-ml/river) (`ADWIN`, `PageHinkley`) | `OPEN_ACCESS` / `OSS (BSD-3-Clause)` / `ACTIVE` | Distribution-free 80%/90% prediction intervals under non-exchangeable shift without retraining overhead; `River` is the active OSI successor to `scikit-multiflow`. |
| **Level 3 Optional Deep Benchmarks** | `TFT` ([arXiv:1912.09363](https://arxiv.org/abs/1912.09363)), `PatchTST` ([arXiv:2211.14730](https://arxiv.org/abs/2211.14730)), `Chronos` ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)) | `OPEN_ACCESS` | Benchmarked *only* after Level 3 CT/drift ops are battle-tested; GPU-heavy images (>2 GB) and univariate limitations (`PatchTST`/`Chronos` ignore live rain/wind forecasts) make them poor Level 1–2 production fits. |
| **Optional Local-Only Telemetry** | [`Prometheus`](https://github.com/prometheus/prometheus) (`prometheus-client`) + Optional [`Grafana`](https://github.com/grafana/grafana) | `Prometheus`: `OSS (Apache-2.0)` / `ACTIVE`; **`Grafana`: `OSS (AGPL-3.0-only)`** / `ACTIVE` | **License Boundary:** Grafana switched from `Apache-2.0` to **`AGPL-3.0-only`** in v8.0. Keep public core 100% permissive (`Streamlit` + `Evidently` + `Prometheus`); isolate `Grafana` strictly in an opt-in local-only `docker-compose.observability.yml` profile. |

### 3.2 Legacy & Non-OSI Watchlist (Explicitly Rejected)

| Rejected Tool | License & Health Status | Reason Rejected & Active Replacement |
| :--- | :--- | :--- |
| [`SeldonIO/alibi-detect`](https://github.com/SeldonIO/alibi-detect) | `NON_OSI (BSL-1.1 since v0.11.5)` / Watchlist | Relicensed from `Apache-2.0` to Business Source License 1.1 (source-available, not OSI open source). **Replaced by:** `evidentlyai/evidently` (`Apache-2.0`, `ACTIVE`). |
| [`scikit-multiflow`](https://github.com/scikit-multiflow/scikit-multiflow) | `OSS (BSD-3-Clause)` / `LEGACY_UNMAINTAINED` | Deprecated/unmaintained; merged with `creme` into `online-ml/river`. **Replaced by:** `evidentlyai/evidently` (`Apache-2.0`) for batch/windowed drift and `online-ml/river` (`BSD-3-Clause`) for streaming drift. |
| [`facebook/prophet`](https://github.com/facebook/prophet) | `OSS (MIT)` / `MAINTENANCE_MODE` | Maintenance mode only; adds heavy CmdStan/C++ Docker image bloat and underperforms on sharp nonlinear weather shocks. **Replaced by:** `LightGBM` (`MIT`) + `Nixtla/statsforecast` (`Apache-2.0`). |
| [`uber/orbit`](https://github.com/uber/orbit) | `OSS (Apache-2.0)` / `LEGACY_UNMAINTAINED` | Wound-down cadence and slow Stan/Pyro Bayesian sampling unsuited for hourly CPU loops. **Replaced by:** `Nixtla/statsforecast` (`Apache-2.0`) + `LightGBM` (`MIT`). |

---

## 4. Core Trap & Evaluation Protocol

### 4.1 Central Methodological Trap (Dual Failure Mode)

Grounded in [Sculley et al. (NeurIPS 2015)](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) and [Lu et al. (arXiv:2004.05785)](https://arxiv.org/abs/2004.05785), a naive hourly $\text{PM}_{2.5}$ MLOps system in Thailand fails silently through **two coupled mechanisms**:

1. **Training-Serving Skew (ERA5 Reanalysis vs. Live NWP Forecasts) & CAMS Smoothing**:
   - *Reanalysis vs. Forecast Skew*: Training on clean, retrospectively assimilated **ERA5 reanalysis** (`archive-api`, ~5-day to 2-month lag) while serving noisy live operational weather forecasts (`api.open-meteo.com/v1/forecast`) causes models to over-weight crisp `boundary_layer_height`, `wind_speed_10m`, and `precipitation` signals that exhibit forecast error at `+24h` during convective storms or rapid inversion breakup. **Mitigation:** Train and validate on archived operational NWP runs from **Open-Meteo Historical Forecast API** (`historical-forecast-api`), retaining ERA5 strictly for a Level 1 offline skew-ablation benchmark.
   - *CAMS 3h-Native / 12h-Update Artifact*: Because Open-Meteo temporally interpolates `0.4°` (~45 km) 3-hourly `cams_global` runs updated at `00:00`/`12:00 UTC`, naive autoregressive lag models overfit smooth inter-hour interpolation, mistake 12h assimilation adjustments for physical shocks, and under-predict extreme upper-tail haze unless framed against the CAMS baseline (via residual target $\Delta_{t+h} = y_{t+h} - \hat{y}^{\text{CAMS}}_{t+h}$).
2. **Meteorological Regime Shifts vs. True Model Degradation**:
   - Thailand swings abruptly between **dry-season nocturnal thermal inversions & agricultural burning haze** (Nov–Apr: shallow boundary layer, calm winds, $\text{PM}_{2.5} > 75.1\ \mu\text{g/m}^3$) and **sudden tropical rain washout / Southwest Monsoon flushing** (May–Oct + violent April pre-monsoon storms collapsing $\text{PM}_{2.5}$ by `> 50%` within hours), plus **national holiday traffic troughs** (Songkran, New Year).
   - *False Drift Alarms*: Monitoring raw covariate drift (PSI / Wasserstein / KS on `pm2_5`, `precipitation`, `boundary_layer_height`) triggers constant red alerts at every monsoon storm or haze onset—even when the model predicts the weather-driven shift accurately—causing alert fatigue and destructive retraining on short transient windows.
   - *Asymmetric Peak Blindness*: Reporting only annual or aggregate rolling MAE allows a model to look strong across clean monsoon hours (`5–15 µg/m³`) while severely under-predicting dangerous smog episodes (`> 37.5 µg/m³` and `> 55.4 µg/m³`).

### 4.2 Quantitative Baselines, Validation Protocol & Promotion Gates

- **Validation Discipline**: Strict **expanding-window / rolling-origin time-series cross-validation** (no random k-fold splits). Every training and scoring join enforces **point-in-time alignment** on `forecast_issue_time_utc`, evaluated separately for **`+6h`** and **`+24h`** horizons and per city.
- **Mandatory 4-Tier Benchmark Ladder**:
  1. **Zero-ML Floor 1 — Persistence**: $\hat{y}_{t+h} = y_t$ (tough floor at `+6h` during stagnant inversions).
  2. **Zero-ML Floor 2 — 24h Seasonal Naive**: $\hat{y}_{t+h} = y_{t+h-24}$ (isolates weather skill from diurnal rush-hour/boundary-layer memorization).
  3. **Zero-ML Floor 3 — Open-Meteo Raw CAMS Global**: $\hat{y}_{t+h} = \hat{y}^{\text{CAMS}}_{t+h \mid t}$ (the **production justification bar**).
  4. **Linear Sanity Baseline — Regularized `Ridge`**: `scikit-learn` additive model over lags + weather forecast + cyclical time + `python-holidays` (`TH`) flags (proves nonlinear `LightGBM` interactions add real gain).

| Evaluation Dimension | Metric / Formula | Operational Gate & Rationale |
| :--- | :--- | :--- |
| **Overall Accuracy** | Hourly **MAE ($\mu\text{g/m}^3$)** & **RMSE ($\mu\text{g/m}^3$)** per city & horizon (`+6h`, `+24h`) | Must beat Persistence, 24h Seasonal Naive, and raw CAMS Global on rolling-origin CV and rolling 7-day live windows. |
| **Peak-Episode Safety** | **Sliced MAE** & **Threshold-Exceedance F1** at **`PM2.5 > 37.5 µg/m³`** (Thai PCD 24h legal limit / Thai AQI 100, effective June 2023) and **`PM2.5 > 55.4 µg/m³`** (US EPA 2024 Red "Unhealthy" onset, `>= 55.5 µg/m³`) | Prevents clean monsoon hours from masking missed hazardous smog warnings. |
| **Physics Skill Gate** | $SS_{\text{CAMS}} = 1 - \dfrac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{CAMS}}}$ | Promotion requires **`SS_CAMS > 0`** overall and non-degradation on `> 37.5 µg/m³` episodes. |
| **Uncertainty Calibration (L3)** | Empirical **80% / 90% Prediction-Interval Coverage** & Mean Interval Width (`EnbPI` / `ACI`) | Verifies interval reliability during severe haze spikes and storm washouts. |
| **Serving & Ops SLAs** | `/predict` **`p95 < 250 ms`** local (`< 500 ms` free CPU); hourly Actions **`< 3 min`** & **`<= 15 min`** lag; **`0`** Pandera violations; Open-Meteo quota **`< 20%`** daily cap | Keeps the system production-shaped and ban-free on zero-CC compute. |

### 4.3 Golden Reference Events (8 Curated Validation Windows)

All 8 events lie within the verified **Open-Meteo Air Quality archive window (August 2022 – present)** and pair **true-positive severe haze regimes** with **hard negatives / confounders**:

| # | Golden Reference Event | City / Scope | Date / Window | Expected Ground-Truth & Pass Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Bangkok Emergency Smog Crisis & 352-School Closure** | Bangkok | `2025-01-20` to `2025-01-31` (peak closures Jan 23–24; free transit Jan 25–31) | **True-Positive Severe Haze + Policy Shock:** Prolonged stagnant thermal inversion pushing $\text{PM}_{2.5} > 75.1\ \mu\text{g/m}^3$, followed by an exogenous 7-day free-transit intervention. *Pass:* Beats CAMS/Persistence on `+6h/+24h` peak MAE and logs residual shift during transit shock for operator tagging. |
| **2** | **Chiang Mai Historic Burning-Season Global Peak** | Chiang Mai | `2023-03-25` to `2023-04-15` (#1 globally Mar 30–Apr 1; Apr mean `104.2 µg/m³`) | **True-Positive Extreme Biomass Haze:** Valley-trapped wildfire/agricultural smoke sustaining hazardous levels while Bangkok stays much lower. *Pass:* CAMS-residual framing prevents tree extrapolation flattening at upper tails; validates multi-city heterogeneity. |
| **3** | **Bangkok BMA Mandatory WFH Inversion Episode** | Bangkok | `2024-02-13` to `2024-02-17` (WFH order Feb 15–16) | **True-Positive Rapid Inversion Onset:** Sharp climb past `37.5–55.4 µg/m³` under weak winds and shallow `boundary_layer_height`. *Pass:* Weather-conditioned `LightGBM` anticipates onset ahead of lagging Persistence and 24h Seasonal Naive. |
| **4** | **Chiang Mai Cross-Year Burning Peak Recurrence** | Chiang Mai | `2024-03-10` to `2024-03-20` (#1 globally Mar 15, 2024) | **True-Positive Out-of-Time Recurrence:** Severe northern burning haze repeating one year post-2023. *Pass:* Strong out-of-time generalization without misclassifying recurring dry-season haze as silent model rot. |
| **5** | **Songkran Holiday Traffic Drop & Severe Summer Storm Washout** | Bangkok & Chiang Mai | `2025-04-12` to `2025-04-15` (TMD storm warnings Apr 12–14; Songkran Apr 13–15) | **Hard Negative / Dual Confounder:** Holiday urban exodus (`python-holidays` `TH`) coincides with sudden thunderstorms scrubbing $\text{PM}_{2.5}$ sharply downward within hours. *Pass:* Accurately tracks washout via `precipitation`/`wind_speed_10m`/holiday flags; **0 false drift retrains**. |
| **6** | **Typhoon Yagi Remnants & Southwest Monsoon Heavy Washout** | Chiang Mai & Bangkok | `2024-09-07` to `2024-09-16` (Yagi moisture surge & northern floods Sep 8–12) | **Hard Negative / Benign Regime Shift:** Extreme covariate shift in `precipitation`/`relative_humidity_2m` pinning $\text{PM}_{2.5} < 15\ \mu\text{g/m}^3$. *Pass:* Evidently flags informational covariate shift only; **weather-conditioned residuals stay small -> 0 automated retraining triggers**. |
| **7** | **New Year Public Holiday Urban Emission Trough** | Bangkok | `2024-12-31` to `2025-01-02` | **Hard Negative / Calendar Confounder:** Mid-dry-season weather favors haze while holiday commuter/industrial traffic collapses. *Pass:* Offline `python-holidays` (`TH`) reduces Jan 1 morning rush-hour over-prediction vs. 24h Seasonal Naive. |
| **8** | **CAMS Global 12h Forecast Run Update Boundary** | Bangkok & Chiang Mai | Recurring daily `00:00 UTC` / `12:00 UTC` (audited `2025-01-22` to `2025-01-25`) | **Hard Negative / Upstream Feed Artifact:** Assimilation step-changes when Copernicus refreshes 3h-interpolated runs across steep gradients. *Pass:* Point-in-time `forecast_issue_time_utc` lineage + alert hysteresis prevents false anomaly alerts. |

---

## 5. Progressive Architecture (Levels 1-3)

Following [Google Cloud's MLOps maturity framework](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), each level delivers a complete, tested vertical slice before introducing scale or closed-loop automation.

### 5.1 Architecture Decision Records (ADRs)

#### ADR-1 (Level 1 Thin Slice — Local Reproducible Pipeline for Bangkok)
- **Decision**: Build an end-to-end single-city (**Bangkok**) pipeline ingesting 2 years (`730` days, 8 quarterly chunks/stream at `1 req/s`) from **Open-Meteo Air Quality** + **Historical Forecast API** (plus ERA5 strictly for an offline skew-ablation notebook/script), storing validated data in **DuckDB + Parquet** with **Pandera** contracts, benchmarking **3 Zero-ML baselines + `Ridge` + `LightGBM`** (evaluating direct `pm2_5` vs. CAMS-residual $\Delta_{t+h}$) in **MLflow Tracking**, and serving predictions via a Dockerized **FastAPI + Uvicorn** container (`POST /predict`, `GET /health`) verified by `pytest` and Bangkok Golden Events (#1, #3, #5, #7).
- **Consequences & Trade-offs**: Eliminates multi-city orchestration complexity on Day 1 while enforcing production discipline early (point-in-time joins, serialized `scikit-learn` Pipelines, schema checks, containerization). Limiting to 1 city defers global-vs-fleet modeling until Level 2 but proves skew mitigation and $SS_{\text{CAMS}} > 0$ quickly on CPU.

#### ADR-2 (Level 2 Scale, Storage & Zero-CC Live Observability Ops)
- **Decision**: Expand to **Bangkok + Chiang Mai** (`96 weighted calls/day` = `0.96%` cap) with YAML-driven city coordinates ready for **5 cities** (`240/day` = `2.40%` cap). Run a controlled MLflow experiment comparing **1 global multi-city `LightGBM`** (shared meteorology + lat/lon/elevation/city ID) vs. **per-city fleet models** (verifying Chiang Mai burning peaks, Golden Events #2 & #4). Automate hourly live scoring via **GitHub Actions** writing idempotent `UPSERT`s keyed on `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` into partitioned Parquet/DuckDB, automatically reconciling delayed realized actuals at `+6h`/`+24h`. Publish a **Streamlit** live Prediction-vs-Actual & quota-health dashboard on zero-CC **Hugging Face Spaces (Docker SDK, port `7860`)**, enforcing **episode-level alert deduplication & hysteresis** (`6h` cooldown, `2h` minimum persistence near `37.5`/`55.5 µg/m³` and CAMS 12h boundaries). Provide an opt-in local-only `docker-compose.observability.yml` profile for `Prometheus` (`Apache-2.0`) + `Grafana` (`AGPL-3.0-only`).
- **Consequences & Trade-offs**: GitHub Actions + Hugging Face Spaces provide 24/7 zero-CC public observability; because Space containers have ephemeral local disks, partitioned Parquet snapshots and prediction logs must be persisted to a dedicated Hugging Face Dataset repo (free, keyless read / free token write) or versioned GitHub branch/artifact so restarts never wipe live Pred-vs-Actual history.

#### ADR-3 (Level 3 Closed-Loop Drift Observability, Uncertainty & Automated Retraining)
- **Decision**: Embed scheduled **Evidently** (`DataDriftPreset` + `RegressionPreset`) HTML reports into Streamlit tabs and pair raw covariate drift (PSI/Wasserstein on `boundary_layer_height`, `precipitation`, `wind_speed_10m`, `pm2_5`) with **regime-stratified residual drift** (`dry-stagnant`, `rain-washout`, `public-holiday`, per-city). Enforce a **dual-gate retraining trigger**: raw covariate drift alone (e.g., Typhoon Yagi washout, Golden Event #6) renders an *informational regime-shift badge* only; GitHub Actions **Continuous Training (CT)** triggers only if **7-day rolling live MAE exceeds `1.25x` validation baseline OR $SS_{\text{CAMS}} < 0$ for `72` consecutive hours** (plus a safe monthly scheduled refresh). Wrap `LightGBM` predictions with **split conformal / `EnbPI` / `ACI`** 80%/90% intervals, validate every `Challenger` against rolling-origin CV + all **8 Golden Reference Events**, and promote/rollback via **MLflow Model Registry** aliases (`Champion` / `Challenger`). Optionally add an **OpenAQ v3** (`4` stations = `0.20%` hr cap) + `s3://openaq-data-archive/` / **Air4Thai** (`-1 -> NaN` coercion) ground-truth calibration track and a DuckDB **human-in-the-loop incident qualification log**.
- **Consequences & Trade-offs**: Dual-gate triggering eliminates retraining thrash during monsoon storms while protecting against real distribution/emission shifts. Maintaining `Champion`/`Challenger` aliases and conformal calibration adds modest metadata complexity (~100 lines of Python) but guarantees safe zero-downtime rollback and honest uncertainty communication during extreme smog events.

#### ADR-4 (Ground-Truth Target: Station Median Replaces CAMS as `y`)
- **Context**: Levels 1–3 trained and reconciled against Open-Meteo `pm2_5`, i.e. the CAMS 0.4° model value. Models therefore learned to reproduce CAMS, and live `SS_CAMS` compared CAMS forecasts with later CAMS values.
- **Decision**: The target `y` is now the hourly median PM2.5 across Thai PCD reference monitors per city (`configs/stations.yaml`; Air4Thai `GROUND` stations only). Air4Thai's keyless history API (~75-day retention) is the primary feed. The keyless OpenAQ archive supplies multi-year history once location IDs are mapped, and Air4Thai takes priority wherever both cover an hour. CAMS remains a covariate (`cams_pm2_5_forecast` at the target hour, `cams_pm2_5_current`, causal station−CAMS bias) and the `SS_CAMS` reference. Gaps of 3 hours or less are interpolated for features only and never scored.
- **Consequences & Trade-offs**: `SS_CAMS > 0` now means beating CAMS at predicting what monitors measure. Without OpenAQ IDs, training history is capped at about 75 days, so the 2-year benchmark depends on the archive mapping. Live station history originally did not accumulate beyond 10-day pulls in ephemeral CI runners *(superseded/resolved by **ADR-7** via persistent monthly Parquet history in a Hugging Face Dataset)*. Air4Thai and OpenAQ hour-stamp conventions are not yet cross-checked against each other.

#### ADR-5 (Emission-Source Features: Fires, Back-Trajectory, Aerosol, Traffic Proxy)
- **Context**: Risk #5 (GBDT extrapolation ceiling on burning-season peaks > 100 µg/m³) cannot be fixed by meteorology and lags alone. The model needs a signal for the emission source.
- **Decision**: Ingest NASA FIRMS detections (VIIRS NOAA-20 + MODIS) for 92–110°E, 5–24°N. Live scoring uses the keyless rolling 7-day feeds; history uses the MAP_KEY area API (Standard Product, then NRT, with no overlap). Derive radius, upwind-weighted and 48h back-trajectory fire features with a 3h availability lag. Add CAMS AOD and dust to the existing Air Quality call (9 vars, still 1 weighted call), plus CAMS NO2/CO and a Bangkok calendar rush-hour proxy. Fire features are `NaN` outside hotspot coverage.
- **Consequences & Trade-offs**: No quota or CI secret is needed for live scoring, but training history needs a free FIRMS key. The single-point trajectory ignores spatial wind variation and vertical transport. Fires are not attributed to countries. AOD is model (CAMS), not raw satellite. Real traffic data is not available for free. On 75 days of low-season data the non-fire features showed no measurable gain; fire features stay unevaluated until a burning-season backfill exists.

#### ADR-6 (Champion Distribution via Hugging Face Hub, Pickle-Free)
- **Context**: Trained models were pickled into a local, git-ignored `mlruns/` under names the hourly job never looked for, so live scoring always used the CAMS + persistence fallback. Champion selection only compared the two LightGBM variants, although ridge, and at +24h even persistence, scored better on real data.
- **Decision**: `pm25_ops.modeling.hub_registry` cross-validates every servable candidate and keeps the lowest out-of-fold MAE. It refits on all data and calibrates split-conformal 80%/90% bands from out-of-fold errors. Models are exported as `model.json` plus LightGBM text, never pickle, and published to a Hugging Face model repo. The hourly job pulls the repo named by `PM25_MODEL_REPO`, pinned to the reported commit sha, and falls back per row when a model cannot serve. MLflow (`pm25_ops.modeling.registry`) remains the local experiment tracker.
- **Consequences & Trade-offs**: A public repo needs no CI secret for serving. Publishing needs a write token held by the maintainer. Retraining was manual at first, because CI had no persisted history (resolved by ADR-7). Champion choice on a few weeks of low-season data can flip once burning-season data arrives, and the registry records each candidate's CV metrics so that shift is visible.

#### ADR-7 (Persistent History in a Hugging Face Dataset)
- **Context**: GitHub Actions runners are ephemeral, so every hourly run started from an empty DuckDB. Station history could not outgrow Air4Thai's ~75-day window, CI could not retrain, and a re-run could re-issue an old forecast using data that arrived after it.
- **Decision**: `pm25_ops.storage.hf_history` pulls `history/{table}/{YYYY-MM}.parquet` from a public Hugging Face Dataset (`HF_DATASET_REPO`) into DuckDB before scoring with `INSERT OR IGNORE`, and pushes byte-deterministic monthly files back after scoring, together with the dashboard ledgers. Predictions are write-once per `(city, issue time, horizon)`. A push is refused unless the database pulled the existing history, and the workflow pushes only after a successful pull. A weekly workflow retrains the champions from this history and publishes them (ADR-6).
- **Consequences & Trade-offs**: Monthly Parquet keeps each hourly commit to the current month, which Git-LFS deduplicates, at the cost of rewriting that month's file every hour. One hourly writer (workflow concurrency group) avoids lost updates; a second writer would need the same lock. The dataset is public, which suits open data sources (PCD, CAMS via Open-Meteo, NASA FIRMS), and the dataset card carries their attribution.

#### ADR-8 (Exact, Additive Forecast Explanations)
- **Context**: The public dashboard showed what was forecast but not why, and the measured city value appeared as a single number without its stations. Visitors could not tell whether a high forecast came from recent readings, the CAMS model, stagnant weather or fires.
- **Decision**: `pm25_ops.modeling.explain` produces per-input contributions that sum exactly to each forecast. Ridge uses its closed form (linear SHAP), LightGBM uses its built-in TreeSHAP (`pred_contrib=True`), and column models and the fallback use their weights. The hourly job explains the newest forecast per city and horizon into `explanations.parquet`. It also records candidate inputs the champion does not use with zero contribution, and writes per-station readings to `station_readings.parquet`. The dashboard groups inputs into six drivers and renders a waterfall, plain-language sentences, station bars around the median, and condition cards whose effect sums only their own inputs.
- **Consequences & Trade-offs**: There is no new dependency (no `shap` package), and explanations stay consistent with the served model, because the same exported parameters produce both. Contributions are associations under the model, not causal attribution, and correlated inputs (lags, rolling means) share credit somewhat arbitrarily. The copy says so, and the cards are labelled as indicators rather than a chemical source apportionment. Only the newest forecast is explained. Historical explanations are not stored, which keeps the persisted history small.

### 5.2 Concrete Repository Layout

```text
MLOps-project-1/
├── configs/
│   ├── cities.yaml                 # 7 active Thai cities (Bangkok, Chiang Mai, Chiang Rai, Nan, Khon Kaen, Hat Yai, Rayong)
│   ├── stations.yaml               # Thai PCD Air4Thai GROUND reference monitors & OpenAQ location IDs
│   └── thresholds.yaml             # 37.5 / 55.4 / 75.1 ug/m3, hysteresis (2h persist, 6h cooldown), drift gates
├── research/                       # Verified framing artifacts (do not break quota_check.py)
│   ├── concept-charter.md
│   ├── data-audit.md
│   ├── quota_check.py
│   ├── sota-review.md
│   └── methodology.md
├── docs_th/                        # Thai translations of framing-dossier.md & research artifacts
├── src/pm25_ops/
│   ├── config.py                   # YAML config loaders & active_city_ids() single source of truth
│   ├── ingestion/
│   │   ├── open_meteo.py           # Keyless httpx client, quarterly chunker, 1 req/s pacer, retry/backoff
│   │   ├── stations.py             # Air4Thai keyless history + OpenAQ S3 archive station median builder (ADR-4)
│   │   ├── openaq_air4thai.py      # OpenAQ v3 / Air4Thai snapshot & -1 -> NaN coercion
│   │   ├── firms.py                # NASA FIRMS keyless 7d live & MAP_KEY historical hotspot ingestion (ADR-5)
│   │   └── schemas.py              # Pandera DataFrameModels (AQ, Weather, Predictions, Actuals)
│   ├── storage/
│   │   ├── duckdb_store.py         # Idempotent UPSERTs, point-in-time joins, Parquet export/sync
│   │   └── hf_history.py           # Monthly Parquet pull/push persistence to Hugging Face Dataset (ADR-7)
│   ├── features/
│   │   ├── pipeline.py             # Lags, cyclical BKK time, python-holidays("TH"), wind u/v, CAMS bias/residual
│   │   └── fire.py                 # Radius/upwind fire counts, 48h back-trajectory, AOD/NO2/CO & traffic proxy
│   ├── modeling/
│   │   ├── baselines.py            # Persistence, 24h Seasonal Naive, raw CAMS Global, Ridge
│   │   ├── train.py                # Expanding-window CV, LightGBM, MLflow Tracking
│   │   ├── multicity.py            # Global vs. per-city fleet LightGBM benchmark
│   │   ├── conformal.py            # Split conformal + EnbPI / ACI 80% & 90% prediction intervals
│   │   ├── continuous_train.py     # Dual-gate CT orchestrator + Golden Event validation
│   │   ├── hub_registry.py         # Pickle-free champion CV selection, export & Hugging Face Hub push/pull (ADR-6)
│   │   ├── registry.py             # Local MLflow Model Registry Champion / Challenger / rollback helpers
│   │   ├── explain.py              # Exact additive forecast explanations (linear SHAP / TreeSHAP, ADR-8)
│   │   └── golden_events.py        # Automated replay harness for all 8 dated Golden Reference Events
│   ├── scoring/
│   │   └── hourly_job.py           # Hourly ingestion, HF champion scoring, explanations, reconciliation & alerts
│   ├── serving/
│   │   └── api.py                  # FastAPI (/predict, /health, /metrics) + Pydantic schemas + model loader
│   └── monitoring/
│       ├── drift.py                # Evidently DataDriftPreset + RegressionPreset + dual-gate evaluator
│       ├── alerts.py               # Episode grouping, 2h persistence, 6h cooldown
│       └── hitl.py                 # DuckDB-backed human-in-the-loop incident qualification log
├── app/
│   ├── dashboard.py                # Public 5-tab bilingual Streamlit UI (Streamlit Community Cloud & local)
│   ├── content.py                  # Thai/English copy, city names, health advice & driver labels
│   └── build_static.py             # Zero-dependency Static HTML + inline SVG builder (GH Pages & HF Static)
├── docker/
│   ├── Dockerfile.api              # Lean CPU Python 3.11 + FastAPI/Uvicorn
│   ├── Dockerfile.space            # Retained for self-hosted Docker or HF PRO Spaces (port 7860)
│   ├── docker-compose.yml          # Local stack: mlflow + api + streamlit
│   └── docker-compose.observability.yml  # Opt-in local-only: Prometheus (Apache-2.0) + Grafana (AGPL-3.0-only)
├── .github/workflows/
│   ├── ci.yml                      # Ruff (app/src/tests), quota_check.py, pytest & static build smoke check
│   ├── hourly_score.yml            # Hourly cron: HF history pull -> score 7 cities -> reconcile -> HF push
│   ├── retrain_champions.yml       # Weekly cron: HF history pull -> retrain champions -> HF Model Hub push
│   ├── backfill_history.yml        # Manual dispatch: backfill 2yr CAMS/weather + 75d Air4Thai for new cities
│   ├── deploy_pages.yml            # Hourly static dashboard build -> GitHub Pages (+ optional HF Static Space)
│   └── continuous_train.yml        # L3 CT: drift gate check -> retrain Challenger -> Golden Events -> promote
├── tests/
│   ├── test_schemas.py             # Pandera negative/null/sentinel -1 & UTC tests
│   ├── test_leakage.py             # Point-in-time forecast_issue_time_utc leakage guards
│   ├── test_cities.py              # Active city & station registry consistency checks
│   ├── test_api.py                 # FastAPI schema & p95 < 250 ms latency SLA test
│   └── test_golden_events.py       # Regression suite across the 8 Golden Reference Events (+ unit/e2e suites)
└── framing-dossier.md
```

### 5.3 Service Topology (Local Docker Compose + Zero-CC Cloud)

```mermaid
flowchart LR
    subgraph Sources["Free Open Data Sources (Zero CC)"]
        OM_AQ["Open-Meteo Air Quality API<br/>(CAMS Global 0.4 deg, 9 vars, keyless)"]
        OM_WX["Open-Meteo Weather &<br/>Historical Forecast APIs (keyless)"]
        STN["Air4Thai PCD History &<br/>OpenAQ AWS S3 Archive (Station Target)"]
        FIRMS["NASA FIRMS Hotspots<br/>(Keyless 7d live / MAP_KEY history)"]
        HOL["python-holidays TH<br/>(MIT, 100% offline)"]
    end

    subgraph LocalOrCI["Local Docker Compose & GitHub Actions (CPU, 7 Active Cities)"]
        ING["Ingestors + Pandera Guard<br/>(1 req/s backfill; hourly live)"]
        DB[("DuckDB + Monthly Parquet<br/>(Idempotent UPSERT Store)")]
        SCORE["Hourly Scoring & Explainability<br/>(hourly_job.py + exact SHAP)"]
        TRAIN["Weekly Retrain & CT Pipeline<br/>(Baselines, Ridge, LightGBM + Conformal)"]
        MLF["MLflow Tracking & Local Registry<br/>(Champion / Challenger)"]
        API["FastAPI + Uvicorn Container<br/>(/predict, /health, /metrics)"]
        MON["Evidently Drift + Dual-Gate<br/>(Covariate vs Regime Residuals)"]
    end

    subgraph PublicCloud["Zero-CC Persistence & Public Dashboards (2026 Policy-Compliant)"]
        HF_DS[("HF Dataset Repo (HF_DATASET_REPO)<br/>Monthly History + Parquet Ledgers")]
        HF_MOD[("HF Model Hub (PM25_MODEL_REPO)<br/>Pickle-Free JSON/Text Champions")]
        ST_CLOUD["Streamlit Community Cloud<br/>(Interactive 5-Tab Bilingual Dashboard)"]
        PAGES["GitHub Pages / HF Static Space<br/>(Always-On Static HTML + SVG)"]
    end

    subgraph OptLocal["Opt-In Local-Only Profile"]
        PROM["Prometheus (Apache-2.0)"]
        GRAF["Grafana (AGPL-3.0-only, Local Only)"]
    end

    OM_AQ --> ING
    OM_WX --> ING
    STN --> ING
    FIRMS --> ING
    HOL --> ING
    ING --> DB
    HF_DS <-->|"Pull / Push Monthly Parquet"| DB
    DB --> SCORE
    HF_MOD -->|"Pinned SHA Pull"| SCORE
    SCORE --> HF_DS
    DB --> TRAIN
    TRAIN --> MLF
    TRAIN -->|"Weekly Champion Push"| HF_MOD
    MLF --> API
    DB --> API
    DB --> MON
    MON -->|"Dual-Gate Breach"| TRAIN
    MON --> HF_DS
    HF_DS --> ST_CLOUD
    HF_DS --> PAGES
    API -.-> PROM
    PROM -.-> GRAF
```

---

## 6. Risk & Failure-Mode Register

| Risk | Trigger | Operational Impact | Concrete Mitigation |
| :--- | :--- | :--- | :--- |
| **1. Open-Meteo Quota or Burst Ban** | Unpaced 5-city backfill (`782.14 > 600/min`) or buggy `1s` polling loop (`41.7 min` daily exhaustion) | HTTP `429` lockouts; missing live forecast hours | Enforce `1 req/s` backfill pacing (`394.29/min < 600`), keep live window at `4d × 7 vars = 1.0 call/city/endpoint`, run hourly cron only, and gate CI with `research/quota_check.py`. |
| **2. Reanalysis-vs-Forecast Training-Serving Skew** | Training on clean ERA5 (`archive-api`) while serving noisy live NWP forecasts (`forecast`) | Silent live MAE spike at `+24h` during storms and inversions | Train/validate exclusively on `historical-forecast-api`; keep ERA5 strictly for an offline skew ablation study and never query ERA5 for 0–5 day live actuals. |
| **3. CAMS `0.4°` Attenuation & 12h Update Steps** | Localized Bangkok/Chiang Mai street spikes or `00:00`/`12:00 UTC` CAMS assimilation jumps | Under-predicted urban extremes or spurious step alerts | Frame `LightGBM` against CAMS residuals ($\Delta_{t+h}$), log `forecast_issue_time_utc`, enforce `2h` alert persistence + `6h` cooldown, and add optional L3 OpenAQ/Air4Thai calibration. |
| **4. False Drift Alarms & Retraining Thrash** | Monsoon washout (Typhoon Yagi, Event #6) or Songkran/New Year drops (Events #5, #7) spike raw PSI/KS | Alert fatigue; retraining on short clean windows degrades dry-season haze skill | Separate raw covariate drift (informational badge) from **regime-stratified residual drift**; trigger CT only when 7-day MAE `> 1.25x` baseline OR $SS_{\text{CAMS}} < 0$ for `72h`. |
| **5. GBDT Extrapolation Ceiling on Extreme Haze** | Unprecedented burning peaks (`> 100 µg/m³`, Chiang Mai Event #2) exceeding training range | Flatlined predictions missing Red/Hazardous alerts | Benchmark CAMS-residual target $\Delta_{t+h} = y_{t+h} - \hat{y}^{\text{CAMS}}_{t+h}$ (allowing CAMS physics to carry unbounded levels) and add `EnbPI`/`ACI` uncertainty bands in Level 3. |
| **6. Delayed Ground-Truth Join Leakage or Duplicates** | GitHub Actions retry reruns or naive timestamp join using future weather forecasts | Optimistic offline CV; duplicate rows skewing rolling MAE | Enforce idempotent `UPSERT`s on `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` and automated `test_leakage.py` point-in-time checks. |
| **7. Optional Ground-Truth Ingestion Traps** | OpenAQ v3 `limit=1000` truncation / `429`, or Air4Thai `-1` missing sentinel / TLS cert error | Corrupted calibration metrics (`-1 µg/m³` residuals) or failed L3 sync | Pull multi-year OpenAQ via `s3://openaq-data-archive/` (`--no-sign-request`), honor `x-ratelimit-*` headers, coerce Air4Thai `-1 -> NaN` in Pandera, and keep L3 ground truth non-blocking. |
| **8. License Contamination of Public Stack** | Bundling `Grafana` (`AGPL-3.0-only`) into HF Space or adopting `alibi-detect` (`BSL-1.1`) | Breaks permissive OSI open-source guarantee | Pin public UI to `Streamlit` + `Evidently` (`Apache-2.0`); isolate `Grafana` to opt-in local-only `docker-compose.observability.yml`; enforce Legacy Watchlist in PR reviews. |
| **9. Ephemeral Container Disk Reset** | Hugging Face Space rebuild/sleep or GitHub Actions runner teardown | Loss of historical live Pred-vs-Actual ledger and drift trends | Persist partitioned Parquet ledgers & Evidently HTML reports to a free Hugging Face Dataset repo (or versioned Git artifact) after every hourly Action run; hydrate DuckDB on Space boot. |

---

## 7. Day-1 Implementation Kickoff Checklist

Execute these steps sequentially to go from framing to a working, tested **Level 1 (Bangkok)** vertical slice on Day 1:

- [ ] **Step 1 — Verify Quota & Framing Workspace Gate (2 min)**
  Run the verified quota assertions and workspace QA script:
  ```bash
  python research/quota_check.py
  ```
  *Pass Gate:* Exits `0` and prints `QUOTA_OK: 2-city steady=96/10000/day (0.96%)...`.

- [ ] **Step 2 — Bootstrap Python Environment & Repository Skeleton (10 min)**
  Create a Python 3.11 virtual environment, install the core permissive OSS dependencies (`duckdb`, `pandas`, `pyarrow`, `pandera`, `httpx`, `holidays`, `scikit-learn`, `lightgbm`, `statsforecast`, `mlflow`, `fastapi`, `uvicorn`, `evidently`, `streamlit`, `pytest`), and scaffold the `src/pm25_ops/`, `configs/`, `docker/`, and `tests/` directories from Section 5.2.
  *(No API key is required for Levels 1–2. If planning Level 3 OpenAQ v3 calibration, optionally register a free email key at [OpenAQ Explorer](https://explore.openaq.org/register) and store it as `OPENAQ_API_KEY` in `.env`.)*

- [ ] **Step 3 — Implement Pandera Contracts & Unit Tests First (15 min)**
  Author `src/pm25_ops/ingestion/schemas.py` enforcing UTC timestamps, non-negative pollutants (`pm2_5 >= 0`), `0 <= relative_humidity_2m <= 100`, `boundary_layer_height >= 0`, and explicit null-rate bounds, plus `tests/test_schemas.py` and `tests/test_leakage.py`.
  ```bash
  pytest tests/test_schemas.py tests/test_leakage.py -v
  ```
  *Pass Gate:* All contract and point-in-time leakage tests pass (`0` violations).

- [ ] **Step 4 — Execute One-Time Bangkok 2-Year Chunked Backfill (15 min)**
  Implement `src/pm25_ops/ingestion/open_meteo.py` with 8 quarterly chunks (`6×91` + `2×92` days) and **`1 req/s` pacing**, pulling **Air Quality**, **Historical Forecast**, and **ERA5 Archive** (diagnostic only) for Bangkok (`13.7563°N, 100.5018°E`) into DuckDB + Parquet (`24` HTTP requests, `156.43` weighted calls = `1.56%` daily cap, `17,520` hourly rows).
  ```bash
  python -m pm25_ops.ingestion.open_meteo --city bangkok --days 730 --pace-sec 1.0
  ```
  *Pass Gate:* `17,520` validated Bangkok rows persisted in DuckDB/Parquet with `0` Pandera errors and `python-holidays("TH")` joined offline.

- [ ] **Step 5 — Benchmark Baselines, Skew Ablation & LightGBM in MLflow (30 min)**
  Implement expanding-window CV for `+6h` and `+24h` horizons logging **Persistence**, **24h Seasonal Naive**, **raw CAMS Global**, **`Ridge`**, and **`LightGBM`** (direct vs. CAMS-residual $\Delta_{t+h}$, plus a 1-run ERA5-vs-Historical-Forecast skew ablation) to local MLflow Tracking:
  ```bash
  mlflow ui --port 5000
  python -m pm25_ops.modeling.train --city bangkok --horizons 6 24
  ```
  *Pass Gate:* Winning `LightGBM` pipeline achieves **`SS_CAMS > 0`** overall and beats Persistence + 24h Seasonal Naive on both overall MAE and peak-episode MAE (`> 37.5 µg/m³` and `> 55.4 µg/m³`).

- [ ] **Step 6 — Replay Level 1 Bangkok Golden Reference Events (15 min)**
  Run `tests/test_golden_events.py` covering Bangkok Events **#1** (Jan 2025 smog crisis), **#3** (Feb 2024 WFH inversion), **#5** (Apr 2025 Songkran storm washout), **#7** (Dec 2024–Jan 2025 New Year trough), and **#8** (CAMS 12h update boundary).
  ```bash
  pytest tests/test_golden_events.py -k bangkok -v
  ```
  *Pass Gate:* Peak buildup anticipated ahead of naive baselines on Events #1/#3; washout/holiday troughs tracked cleanly without false anomaly flags on Events #5/#7/#8.

- [ ] **Step 7 — Containerize & Verify FastAPI Inference Service SLA (20 min)**
  Build and launch local Docker Compose (`api` + `mlflow`), verify `GET /health` returns active MLflow run metadata, and run `tests/test_api.py`:
  ```bash
  docker compose -f docker/docker-compose.yml up --build -d
  pytest tests/test_api.py -v
  ```
  *Pass Gate:* `GET /health` returns HTTP `200` with MLflow run ID & latest UTC timestamp; `POST /predict` passes schema checks with **`p95 < 250 ms`** locally—completing the Level 1 vertical slice ready for Level 2 multi-city GitHub Actions + Hugging Face Spaces deployment.
