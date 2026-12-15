# Concept Charter: Bangkok & Multi-City Hourly PM2.5 Forecast & Live Drift Observability Ops

- **Track**: MLOps & Production Deployment (Observability & Live Dashboard Focus)
- **Target Difficulty**: 05-06/10 (MLOps Fundamentals to Production-Shaped Deployment)
- **Language**: English

## Candidate Comparison Matrix

| Candidate | Primary Open Data Stream | Access & License | Central Methodological Trap | Level 1-3 Headroom | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bangkok & Multi-City Hourly PM2.5 Forecast & Drift Ops** | Open-Meteo Air Quality API + Weather Forecast / Historical Weather API (hourly cadence, global coordinates including Bangkok & Chiang Mai) | `FREE_API_NO_CC (CC BY 4.0, non-commercial free tier up to 10,000 calls/day, no API key)` | **Training-Serving Skew & Meteorological Regime Shifts:** Historical weather reanalysis used during training differs from noisy live weather forecasts at serving time; dry-season thermal inversions/haze episodes vs. sudden rain washout cause severe covariate drift and asymmetric error spikes. | L1: Reproducible hourly pipeline, zero-ML baseline, MLflow + FastAPI/Docker -> L2: Live Prediction-vs-Actual dashboard + GitHub Actions hourly scoring -> L3: Evidently drift monitoring + conditional automated retraining & model promotion. | **Selected** |
| UK Grid Carbon Intensity Forecaster & Live Ops | UK NESO Carbon Intensity API (`api.carbonintensity.org.uk`, 30-minute cadence with `actual`, official `forecast`, and generation mix) | `OPEN_DATA (CC BY 4.0, no API key)` | **Wind Regime Shifts:** Calendar/lag models fail sharply during sudden calm-wind periods when gas peakers ramp up and carbon intensity spikes 2-3x. | L1: Baseline + MLflow + FastAPI/Docker -> L2: Live Pred-vs-Actual vs. official benchmark -> L3: Drift alerts + automated retraining. | Rejected (Strong runner-up; user preferred Thai air-quality domain) |
| France Power Grid Load Monitor (éCO2mix) | ODRÉ `eco2mix-national-tr` (`odre.opendatasoft.com`, 15-minute cadence + bulk CSV/JSON exports) | `OPEN_DATA (Etalab Open Licence 2.0, no API key, 50k calls/month fair use)` | **Multi-Scale Seasonality & Provisional Nulls:** Holidays and cold snaps trigger prolonged false alerts; real-time 15-minute telemetry contains provisional nulls and delayed consolidation revisions. | L1: Pandera validation + baseline + MLflow -> L2: Live load observability -> L3: Drift & anomaly ops. | Rejected |
| Live Bike-Share Station Shortage Predictor | Citi Bike NYC GBFS (`gbfs.citibikenyc.com/gbfs/en/station_status.json`, 1-5 minute cadence) | `OPEN_DATA (GBFS / NYCBS Data Use Policy, no API key)` | **Censored Demand & Rebalancing Shocks:** Empty stations mask true demand at zero, while manual truck rebalancing causes instantaneous stock jumps that fool naive models and drift detectors. | L1: Snapshot collector + baseline -> L2: Multi-station live map -> L3: Rebalancing-aware retraining. | Rejected (Slightly higher data-engineering overhead for 05-06/10) |

## Selected Concept Charter

- **Operational Objective**: Build a reproducible, CPU-friendly, end-to-end MLOps system that forecasts hourly PM2.5 concentrations (e.g., +6h and +24h horizons) for Bangkok and Chiang Mai using live meteorological and air-quality feeds, exposes predictions via a containerized API, and continuously monitors **live Prediction vs. Actual performance and data/residual drift** on a publicly accessible dashboard.
- **Primary Free-Access Data Stream**:
  - **Open-Meteo Air Quality API** (hourly `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `ozone`, `us_aqi`, `european_aqi`) — `https://air-quality-api.open-meteo.com/v1/air-quality` (`FREE_API_NO_CC`, CC BY 4.0 non-commercial, no API key, 10,000 calls/day).
  - **Open-Meteo Weather Forecast & Historical Weather APIs** (hourly `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `boundary_layer_height` / `surface_pressure`) — `https://api.open-meteo.com/v1/forecast` and `https://archive-api.open-meteo.com/v1/archive` (`FREE_API_NO_CC`, CC BY 4.0 non-commercial, no API key).
- **Target Constraints & Deployment Profile**:
  - **Learner Profile**: Comfortable with Python, `pandas`, and `scikit-learn`; learning Docker, FastAPI, MLflow, data validation, drift monitoring, CI/CD, and live observability from scratch.
  - **Local-First & Zero-CC Cloud**: Runs 100% locally on CPU via Python + Docker Compose, with automated hourly scoring/testing via GitHub Actions and free public dashboard deployment on Hugging Face Spaces (Docker/Streamlit SDK) or GitHub Pages without requiring a credit card.
- **Open-Source Stack (100% OSI-Approved)**:
  - **Data & Validation**: `DuckDB` (`MIT`), `pandas` (`BSD-3-Clause`), `Pandera` (`MIT`), `httpx` (`BSD-3-Clause`)
  - **Modeling & Experiment Tracking**: `scikit-learn` (`BSD-3-Clause`), `LightGBM` (`MIT`), `MLflow` (`Apache-2.0`)
  - **Serving & Packaging**: `FastAPI` (`MIT`), `Uvicorn` (`BSD-3-Clause`), `Docker` / Docker Compose, `pytest` (`MIT`)
  - **Observability, Drift & Dashboard**: `Evidently` (`Apache-2.0`), `Streamlit` (`Apache-2.0`) for public live Prediction-vs-Actual dashboard, and optional local `Prometheus` + `Grafana` (`Apache-2.0`) stack
- **Next Skills**: Run `research-data-resources` and `survey-sota-and-references` in parallel to audit exact Open-Meteo endpoint parameters, historical backfill/quota math (`research/quota_check.py`), and open-access references before designing the Level 1-3 methodology and writing the final Framing Dossier or Project Brief.
