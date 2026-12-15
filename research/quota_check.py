#!/usr/bin/env python3
"""Verified API quota, dynamic call-weighting, polling cadence, and backfill sizing assertions.

Project: Bangkok & Multi-City Hourly PM2.5 Forecast & Live Drift Observability Ops
All assertions verify strict 100% Free-Access / Open Data compliance (zero credit card).
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# 1. Open-Meteo Free Non-Commercial Tier Limits & Dynamic Call-Weighting Model
# ---------------------------------------------------------------------------
# Official Open-Meteo non-commercial free tier (keyless, CC BY 4.0 data license):
#   - 10,000 weighted API calls / day
#   -  5,000 weighted API calls / hour
#   -    600 weighted API calls / minute
OPEN_METEO_DAILY_CAP = 10_000
OPEN_METEO_HOURLY_CAP = 5_000
OPEN_METEO_MINUTELY_CAP = 600
DAYS_IN_MAX_MONTH = 31
OPEN_METEO_MONTHLY_CAP_EFFECTIVE = OPEN_METEO_DAILY_CAP * DAYS_IN_MAX_MONTH  # 310,000

BASE_DAYS_UNIT = 14.0
BASE_VARS_UNIT = 10.0


def open_meteo_weighted_calls(
    n_locations: int,
    n_days: int,
    n_variables: int,
    n_models: int = 1,
) -> float:
    """Compute Open-Meteo weighted API call cost.

    Official Open-Meteo weighting formula:
      weight = n_locations * max(1.0, n_days / 14) * max(1.0, n_variables / 10) * n_models
    A baseline request (1 location, <=14 days, <=10 variables, 1 model) equals 1.0 call;
    requests exceeding 14 days or 10 variables scale proportionally (including fractional values).
    """
    assert n_locations >= 1 and n_days >= 1 and n_variables >= 1 and n_models >= 1
    day_factor = max(1.0, n_days / BASE_DAYS_UNIT)
    var_factor = max(1.0, n_variables / BASE_VARS_UNIT)
    return n_locations * day_factor * var_factor * n_models


# Verify official Open-Meteo documentation worked examples:
assert math.isclose(open_meteo_weighted_calls(1, 14, 10), 1.0)
assert math.isclose(open_meteo_weighted_calls(1, 14, 15), 1.5)
assert math.isclose(open_meteo_weighted_calls(1, 28, 15), 3.0)
assert math.isclose(open_meteo_weighted_calls(2, 4, 7), 2.0)

# ---------------------------------------------------------------------------
# 2. Steady-State Hourly Polling (2 Cities: Bangkok & Chiang Mai; 5-City Scale)
# ---------------------------------------------------------------------------
# Hourly pipeline fetches two Open-Meteo endpoints per cycle:
#   (a) Air Quality API: 9 hourly vars (pm2_5, pm10, carbon_monoxide, nitrogen_dioxide,
#       ozone, us_aqi, european_aqi, aerosol_optical_depth, dust),
#       window = past_days=2 + forecast_days=2 (4 days <= 14).
#   (b) Weather Forecast API: 7 hourly vars (temperature_2m, relative_humidity_2m,
#       precipitation, wind_speed_10m, wind_direction_10m, boundary_layer_height,
#       surface_pressure), window = past_days=2 + forecast_days=2 (4 days <= 14).
AQ_HOURLY_VARS = 9  # 7 pollutant/AQI vars + aerosol_optical_depth + dust (still <= 10)
WX_HOURLY_VARS = 7
LIVE_WINDOW_DAYS = 4  # 2 past days + 2 forecast days (covers +6h/+24h horizons + recent actuals)
POLLS_PER_DAY = 24


def steady_state_daily_weight(n_cities: int) -> float:
    aq_per_poll = open_meteo_weighted_calls(n_cities, LIVE_WINDOW_DAYS, AQ_HOURLY_VARS)
    wx_per_poll = open_meteo_weighted_calls(n_cities, LIVE_WINDOW_DAYS, WX_HOURLY_VARS)
    return (aq_per_poll + wx_per_poll) * POLLS_PER_DAY


# Level 1-2 Core: 2 Cities (Bangkok, Chiang Mai)
CITIES_CORE = 2
core_calls_per_hour = steady_state_daily_weight(CITIES_CORE) / 24.0
core_calls_per_day = steady_state_daily_weight(CITIES_CORE)
core_calls_per_month = core_calls_per_day * DAYS_IN_MAX_MONTH

core_daily_pct = (core_calls_per_day / OPEN_METEO_DAILY_CAP) * 100.0
core_monthly_pct = (core_calls_per_month / OPEN_METEO_MONTHLY_CAP_EFFECTIVE) * 100.0

assert math.isclose(core_calls_per_hour, 4.0)
assert math.isclose(core_calls_per_day, 96.0)
assert math.isclose(core_calls_per_month, 2_976.0)
assert core_daily_pct < 20.0, f"2-city daily quota usage too high: {core_daily_pct:.2f}%"
assert core_monthly_pct < 20.0, f"2-city monthly quota usage too high: {core_monthly_pct:.2f}%"
assert core_calls_per_hour < OPEN_METEO_HOURLY_CAP

# Level 2-3 Expansion: 5 Cities (Bangkok, Chiang Mai, Khon Kaen, Hat Yai, Rayong)
CITIES_SCALED = 5
scaled_calls_per_hour = steady_state_daily_weight(CITIES_SCALED) / 24.0
scaled_calls_per_day = steady_state_daily_weight(CITIES_SCALED)
scaled_calls_per_month = scaled_calls_per_day * DAYS_IN_MAX_MONTH

scaled_daily_pct = (scaled_calls_per_day / OPEN_METEO_DAILY_CAP) * 100.0
scaled_monthly_pct = (scaled_calls_per_month / OPEN_METEO_MONTHLY_CAP_EFFECTIVE) * 100.0

assert math.isclose(scaled_calls_per_hour, 10.0)
assert math.isclose(scaled_calls_per_day, 240.0)
assert math.isclose(scaled_calls_per_month, 7_440.0)
assert scaled_daily_pct < 20.0, f"5-city daily quota usage too high: {scaled_daily_pct:.2f}%"
assert scaled_monthly_pct < 20.0, f"5-city monthly quota usage too high: {scaled_monthly_pct:.2f}%"

# Optional Ground-Station Truth Covariate (OpenAQ v3 free tier: 60 req/min, 2,000 req/hr)
OPENAQ_HOURLY_CAP = 2_000
OPENAQ_MINUTELY_CAP = 60
openaq_stations_core = 4  # 2 representative PCD/Air4Thai stations per city (Bangkok + Chiang Mai)
openaq_calls_per_hour = openaq_stations_core * 1
openaq_hourly_pct = (openaq_calls_per_hour / OPENAQ_HOURLY_CAP) * 100.0
assert openaq_calls_per_hour == 4
assert openaq_hourly_pct < 1.0

# ---------------------------------------------------------------------------
# 3. Naive Tight-Loop Exhaustion Trap Check
# ---------------------------------------------------------------------------
# A buggy 1-second polling loop running the 2-city live bundle (4.0 weighted calls/sec):
naive_1s_weight_per_sec = core_calls_per_hour  # 4.0 weighted calls per iteration
seconds_to_exhaust_hourly_cap = OPEN_METEO_HOURLY_CAP / naive_1s_weight_per_sec
minutes_to_exhaust_hourly_cap = seconds_to_exhaust_hourly_cap / 60.0
seconds_to_exhaust_daily_cap = OPEN_METEO_DAILY_CAP / naive_1s_weight_per_sec
minutes_to_exhaust_daily_cap = seconds_to_exhaust_daily_cap / 60.0

assert math.isclose(minutes_to_exhaust_hourly_cap, 20.833333333333332)
assert math.isclose(minutes_to_exhaust_daily_cap, 41.666666666666664)
assert minutes_to_exhaust_daily_cap < 45.0

# Even a single-endpoint 1-location 1-second tight loop (1.0 call/sec):
single_1s_hours_to_exhaust_daily = OPEN_METEO_DAILY_CAP / 3_600.0
assert single_1s_hours_to_exhaust_daily < 3.0  # ~2.78 hours

# ---------------------------------------------------------------------------
# 4. 2-Year Historical Backfill Weighted Call Budget & Chunking
# ---------------------------------------------------------------------------
# 2 years = 730 days (within CAMS Global Aug 2022+ and Historical Forecast 2021+ coverage).
# Chunked into 8 quarterly batches per city (6 x 91 days + 2 x 92 days = 730 days) so every
# chunk exceeds 14 days (zero rounding penalty) and avoids HTTP timeouts or burst limits.
BACKFILL_DAYS = 730
BACKFILL_CHUNKS = [91, 91, 91, 91, 91, 91, 92, 92]
assert sum(BACKFILL_CHUNKS) == BACKFILL_DAYS

# Three historical Open-Meteo endpoints backfilled once:
#   1) Air Quality API (CAMS Global interpolated hourly, AQ_HOURLY_VARS)
#   2) Historical Forecast API (archived NWP forecasts to mitigate training-serving skew, WX_HOURLY_VARS)
#   3) Historical Weather / Archive API (ERA5 reanalysis reference, WX_HOURLY_VARS)
BACKFILL_STREAM_VAR_COUNTS = (
    AQ_HOURLY_VARS,  # Air Quality API
    WX_HOURLY_VARS,  # Historical Forecast API
    WX_HOURLY_VARS,  # Historical Weather / Archive API (ERA5)
)
BACKFILL_STREAMS = len(BACKFILL_STREAM_VAR_COUNTS)


def backfill_weighted_calls(n_cities: int) -> float:
    per_city = sum(
        open_meteo_weighted_calls(1, chunk_days, stream_vars)
        for stream_vars in BACKFILL_STREAM_VAR_COUNTS
        for chunk_days in BACKFILL_CHUNKS
    )
    return n_cities * per_city


backfill_weight_core = backfill_weighted_calls(CITIES_CORE)
backfill_weight_scaled = backfill_weighted_calls(CITIES_SCALED)

expected_aq_city = (BACKFILL_DAYS / BASE_DAYS_UNIT) * max(1.0, AQ_HOURLY_VARS / BASE_VARS_UNIT)
expected_wx_city = (BACKFILL_DAYS / BASE_DAYS_UNIT) * max(1.0, WX_HOURLY_VARS / BASE_VARS_UNIT)
expected_all_streams_city = expected_aq_city + 2 * expected_wx_city
assert math.isclose(backfill_weight_core, CITIES_CORE * expected_all_streams_city)
assert math.isclose(backfill_weight_scaled, CITIES_SCALED * expected_all_streams_city)

# Verify backfill + same-day steady polling stays well below the 10,000/day free cap
core_backfill_day_total = backfill_weight_core + core_calls_per_day
scaled_backfill_day_total = backfill_weight_scaled + scaled_calls_per_day
assert core_backfill_day_total < OPEN_METEO_DAILY_CAP * 0.10  # 408.86 / 10,000 (4.09%)
assert scaled_backfill_day_total < OPEN_METEO_DAILY_CAP * 0.15  # 1,022.14 / 10,000 (10.22%)

# Total HTTP requests and weighted minutely burst check for 2-year chunked backfill
core_backfill_http_requests = CITIES_CORE * BACKFILL_STREAMS * len(BACKFILL_CHUNKS)
scaled_backfill_http_requests = CITIES_SCALED * BACKFILL_STREAMS * len(BACKFILL_CHUNKS)
assert core_backfill_http_requests == 48
assert scaled_backfill_http_requests == 120

# Unpaced 5-city burst in <1 min breaches the 600 weighted calls/min cap (782.14 > 600),
# whereas polite 1 req/s pacing (60 reqs/min) stays safely below the minutely cap (394.29 < 600).
max_chunk_weight = open_meteo_weighted_calls(
    1, max(BACKFILL_CHUNKS), max(BACKFILL_STREAM_VAR_COUNTS)
)
paced_1rps_peak_weight_per_min = 60 * max_chunk_weight
assert backfill_weight_scaled > OPEN_METEO_MINUTELY_CAP  # 782.14 > 600 -> pacing is mandatory
assert math.isclose(paced_1rps_peak_weight_per_min, 60 * (92 / 14))  # 394.29 weighted calls/min
assert paced_1rps_peak_weight_per_min < OPEN_METEO_MINUTELY_CAP

# ---------------------------------------------------------------------------
# 5. Historical Backfill Row Count & Parquet / DuckDB Disk Volume Sizing
# ---------------------------------------------------------------------------
HOURS_PER_DAY = 24
rows_per_city_2yr = BACKFILL_DAYS * HOURS_PER_DAY  # 17,520 hourly rows/city
core_rows_2yr = rows_per_city_2yr * CITIES_CORE  # 35,040 rows
scaled_rows_2yr = rows_per_city_2yr * CITIES_SCALED  # 87,600 rows

assert rows_per_city_2yr == 17_520
assert core_rows_2yr == 35_040
assert scaled_rows_2yr == 87_600

# Estimated feature schema: 24 columns (timestamp, city_id, 7 AQ + 7 forecast wx + 7 ERA5 wx + holiday flag)
BYTES_PER_ROW_UNCOMPRESSED = 120
PARQUET_COMPRESSION_RATIO = 3.5  # conservative Snappy/ZSTD compression on smooth hourly floats
DUCKDB_OVERHEAD_MULTIPLIER = 3.0  # tables + indexes + 1 year of prediction/drift logs

core_raw_mb = (core_rows_2yr * BYTES_PER_ROW_UNCOMPRESSED) / (1024 * 1024)
core_parquet_mb = core_raw_mb / PARQUET_COMPRESSION_RATIO
core_duckdb_mb = core_raw_mb * DUCKDB_OVERHEAD_MULTIPLIER

scaled_raw_mb = (scaled_rows_2yr * BYTES_PER_ROW_UNCOMPRESSED) / (1024 * 1024)
scaled_parquet_mb = scaled_raw_mb / PARQUET_COMPRESSION_RATIO
scaled_duckdb_mb = scaled_raw_mb * DUCKDB_OVERHEAD_MULTIPLIER

assert core_parquet_mb < 5.0
assert core_duckdb_mb < 25.0
assert scaled_parquet_mb < 10.0
assert scaled_duckdb_mb < 50.0

# Active fleet: every city marked active in configs/cities.yaml (what the hourly job serves),
# plus the one-off 2-year backfill of the cities beyond the original two.
import re  # noqa: E402
from pathlib import Path  # noqa: E402

_cities_yaml = (Path(__file__).resolve().parents[1] / "configs" / "cities.yaml").read_text(encoding="utf-8")
CITIES_ACTIVE = len(re.findall(r"^\s+active:\s*true\s*$", _cities_yaml, flags=re.MULTILINE))
active_calls_per_day = steady_state_daily_weight(CITIES_ACTIVE)
active_daily_pct = active_calls_per_day / OPEN_METEO_DAILY_CAP * 100.0
active_monthly_pct = active_calls_per_day * DAYS_IN_MAX_MONTH / OPEN_METEO_MONTHLY_CAP_EFFECTIVE * 100.0
new_city_backfill_weight = backfill_weighted_calls(max(CITIES_ACTIVE - CITIES_CORE, 0))
assert CITIES_ACTIVE >= 1
assert active_daily_pct < 20.0, f"{CITIES_ACTIVE}-city daily quota usage too high: {active_daily_pct:.2f}%"
assert active_monthly_pct < 20.0, f"{CITIES_ACTIVE}-city monthly quota usage too high: {active_monthly_pct:.2f}%"
assert steady_state_daily_weight(CITIES_ACTIVE) / 24.0 < OPEN_METEO_HOURLY_CAP
# The backfill workflow runs once on top of a normal day; together they must stay well under the cap.
assert active_calls_per_day + new_city_backfill_weight < OPEN_METEO_DAILY_CAP * 0.5

print(
    "QUOTA_OK: "
    f"active {CITIES_ACTIVE}-city steady={active_calls_per_day:.0f}/{OPEN_METEO_DAILY_CAP}/day ({active_daily_pct:.2f}%), "
    f"new-city backfill={new_city_backfill_weight:.0f} weighted calls; "
    f"2-city steady={core_calls_per_day:.0f}/{OPEN_METEO_DAILY_CAP}/day ({core_daily_pct:.2f}%), "
    f"{core_calls_per_month:,.0f}/{OPEN_METEO_MONTHLY_CAP_EFFECTIVE:,}/mo ({core_monthly_pct:.2f}%); "
    f"5-city steady={scaled_calls_per_day:.0f}/{OPEN_METEO_DAILY_CAP}/day ({scaled_daily_pct:.2f}%); "
    f"naive_1s_2city_exhaustion={minutes_to_exhaust_daily_cap:.1f}m (daily) / {minutes_to_exhaust_hourly_cap:.1f}m (hourly); "
    f"2yr_backfill_2city={backfill_weight_core:.2f} weighted calls ({core_backfill_http_requests} HTTP reqs, "
    f"{core_rows_2yr:,} rows, ~{core_parquet_mb:.2f} MB Parquet, ~{core_duckdb_mb:.2f} MB DuckDB); "
    f"2yr_backfill_5city={backfill_weight_scaled:.2f} weighted calls ({scaled_backfill_http_requests} HTTP reqs, "
    f"{scaled_rows_2yr:,} rows, ~{scaled_parquet_mb:.2f} MB Parquet, ~{scaled_duckdb_mb:.2f} MB DuckDB)."
)
