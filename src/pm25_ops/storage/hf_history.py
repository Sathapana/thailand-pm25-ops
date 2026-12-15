"""Persist the DuckDB history in a Hugging Face Dataset so CI runs build on each other.

GitHub Actions runners start empty. Without this every hourly run began from a blank
database: no accumulated station history to retrain on, no long-term forecast ledger, and
forecasts re-issued with data that arrived later. Now the hourly workflow pulls the history
before scoring and pushes it back afterwards, together with the dashboard ledgers.

Layout in the dataset repo::

    history/{table}/{YYYY-MM}.parquet   one file per table and UTC month, rows sorted
    ledgers/*.parquet, quota_status.json  flat files read by the Streamlit dashboard
    README.md                             dataset card with coverage and attribution

Monthly files are written deterministically, so months that did not change are skipped
by the upload (the Hub compares content hashes) and each hourly commit stays small.

CLI::

    python -m pm25_ops.storage.hf_history pull --repo-id <user>/thailand-pm25-data
    python -m pm25_ops.storage.hf_history push --repo-id <user>/thailand-pm25-data --ledger-dir data/ledgers
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pm25_ops.storage.duckdb_store import _ALLOWED_TABLES, DuckDBStore

logger = logging.getLogger(__name__)

HISTORY_DIR = "history"
LEDGER_DIR = "ledgers"
HISTORY_TABLES: tuple[str, ...] = (
    "station_pm25_hourly",
    "air_quality_hourly",
    "weather_hourly",
    "fire_hotspots",
    "predictions_hourly",
)
LEDGER_FILES: tuple[str, ...] = (
    "predictions.parquet",
    "reconciled.parquet",
    "alerts.parquet",
    "station_target.parquet",
    "station_readings.parquet",
    "explanations.parquet",
    "quota_status.json",
)


def _quote_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _table_columns(store: DuckDBStore, table: str) -> list[str]:
    return [row[0] for row in store.conn.execute(f"DESCRIBE {table}").fetchall()]


# --------------------------------------------------------------------------- local export/import


def export_history(store: DuckDBStore, out_dir: str | Path) -> dict[str, list[Path]]:
    """Write every history table as ``history/{table}/{YYYY-MM}.parquet`` under ``out_dir``."""
    root = Path(out_dir) / HISTORY_DIR
    written: dict[str, list[Path]] = {}
    for table in HISTORY_TABLES:
        ts_col = _ALLOWED_TABLES[table]
        months = store.conn.execute(
            f"""
            SELECT DISTINCT strftime({ts_col} AT TIME ZONE 'UTC', '%Y-%m') AS ym
            FROM {table} WHERE {ts_col} IS NOT NULL ORDER BY ym
            """
        ).fetchall()
        table_dir = root / table
        table_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        for (ym,) in months:
            dest = table_dir / f"{ym}.parquet"
            store.conn.execute(
                f"""
                COPY (
                    SELECT * FROM {table}
                    WHERE strftime({ts_col} AT TIME ZONE 'UTC', '%Y-%m') = '{ym}'
                    ORDER BY ALL
                ) TO '{_quote_path(dest)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            files.append(dest)
        written[table] = files
    return written


def import_history(store: DuckDBStore, in_dir: str | Path) -> dict[str, int]:
    """Insert rows from ``history/{table}/*.parquet`` that the store does not have yet.

    Existing rows win (``INSERT OR IGNORE``), so importing into a database that already
    holds newer values never overwrites them. Columns are matched by name: a column added
    to the schema later is NULL for older files, and an unknown file column is ignored.
    """
    root = Path(in_dir) / HISTORY_DIR
    inserted: dict[str, int] = {}
    for table in HISTORY_TABLES:
        files = sorted((root / table).glob("*.parquet"))
        if not files:
            inserted[table] = 0
            continue
        file_list = "[" + ", ".join(f"'{_quote_path(f)}'" for f in files) + "]"
        file_cols = {
            row[0]
            for row in store.conn.execute(
                f"DESCRIBE SELECT * FROM read_parquet({file_list}, union_by_name = true)"
            ).fetchall()
        }
        cols = [c for c in _table_columns(store, table) if c in file_cols]
        col_sql = ", ".join(cols)
        before = store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        store.conn.execute(
            f"""
            INSERT OR IGNORE INTO {table} ({col_sql})
            SELECT {col_sql} FROM read_parquet({file_list}, union_by_name = true)
            """
        )
        after = store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        inserted[table] = int(after - before)
    return inserted


def history_summary(store: DuckDBStore) -> dict[str, dict[str, Any]]:
    """Row counts and UTC coverage per table (for the dataset card and logs)."""
    out: dict[str, dict[str, Any]] = {}
    for table in HISTORY_TABLES:
        ts_col = _ALLOWED_TABLES[table]
        n, lo, hi = store.conn.execute(
            f"SELECT COUNT(*), MIN({ts_col} AT TIME ZONE 'UTC'), MAX({ts_col} AT TIME ZONE 'UTC') FROM {table}"
        ).fetchone()
        out[table] = {
            "rows": int(n),
            "start_utc": lo.isoformat() if lo is not None else None,
            "end_utc": hi.isoformat() if hi is not None else None,
        }
    return out


TABLE_DESCRIPTIONS: dict[str, str] = {
    "station_pm25_hourly": "Hourly PM2.5 per Thai PCD ground station (Air4Thai; OpenAQ archive for older hours). The forecast target is the city median.",
    "air_quality_hourly": "CAMS global model air quality per city via Open-Meteo: PM2.5/PM10, CO, NO2, O3, AQI, aerosol optical depth, dust.",
    "weather_hourly": "Open-Meteo weather per city: temperature, humidity, precipitation, wind, boundary layer height, pressure.",
    "fire_hotspots": "NASA FIRMS active-fire detections (VIIRS NOAA-20, MODIS) over 92-110E, 5-24N.",
    "predictions_hourly": "Forecasts as issued (+6 h / +24 h), write-once per issue time, with model name and 80% range.",
}


def dataset_card(summary: dict[str, dict[str, Any]]) -> str:
    rows = "\n".join(
        f"| `{t}` | {TABLE_DESCRIPTIONS[t]} | {s['rows']:,} | {str(s['start_utc'])[:16]} → {str(s['end_utc'])[:16]} |"
        for t, s in summary.items()
    )
    updated = datetime.now(UTC).replace(microsecond=0).isoformat()
    return f"""---
license: cc-by-4.0
pretty_name: Thailand hourly PM2.5 history (Bangkok, Chiang Mai)
tags:
- air-quality
- pm2.5
- time-series
- thailand
configs:
- config_name: station_pm25_hourly
  data_files: "history/station_pm25_hourly/*.parquet"
- config_name: air_quality_hourly
  data_files: "history/air_quality_hourly/*.parquet"
- config_name: weather_hourly
  data_files: "history/weather_hourly/*.parquet"
- config_name: fire_hotspots
  data_files: "history/fire_hotspots/*.parquet"
- config_name: predictions_hourly
  data_files: "history/predictions_hourly/*.parquet"
---

# Thailand hourly PM2.5 history

Accumulated inputs, ground truth and issued forecasts of an hourly PM2.5 forecasting
pipeline for Bangkok and Chiang Mai. Updated every hour by GitHub Actions, which restores
this history before scoring and writes it back afterwards. Times are UTC.

| Table | Content | Rows | Coverage (UTC) |
|---|---|---|---|
{rows}

`ledgers/` holds the flat files the public dashboard reads (predictions, reconciled
forecast-vs-actual, alerts, city station target, API quota status).

## Sources and attribution

- Station PM2.5: Pollution Control Department, Thailand (Air4Thai); older hours via the
  OpenAQ archive.
- CAMS air quality and weather: Open-Meteo (CC BY 4.0), based on Copernicus Atmosphere
  Monitoring Service data.
- Fire detections: NASA FIRMS (LANCE). Use of FIRMS data should acknowledge NASA FIRMS.

Forecasts in `predictions_hourly` are model output for demonstration, not official
advisories. Updated {updated}.
"""


# --------------------------------------------------------------------------- hub


def _token(token: str | None) -> str | None:
    return token or os.getenv("HF_TOKEN") or None


SYNC_TABLE = "history_sync"


def _record_sync(store: DuckDBStore, repo_id: str, revision: str | None) -> None:
    store.conn.execute(
        f"CREATE TABLE IF NOT EXISTS {SYNC_TABLE} (repo_id VARCHAR, revision VARCHAR, pulled_at_utc TIMESTAMPTZ)"
    )
    store.conn.execute(
        f"INSERT INTO {SYNC_TABLE} VALUES (?, ?, ?)", [repo_id, revision or "", datetime.now(UTC)]
    )


def _was_synced(store: DuckDBStore, repo_id: str) -> bool:
    tables = {row[0] for row in store.conn.execute("SHOW TABLES").fetchall()}
    if SYNC_TABLE not in tables:
        return False
    n = store.conn.execute(f"SELECT COUNT(*) FROM {SYNC_TABLE} WHERE repo_id = ?", [repo_id]).fetchone()[0]
    return n > 0


class UnsyncedPushError(RuntimeError):
    """Pushing a database that never pulled the remote history would overwrite it."""


def pull_history(
    repo_id: str,
    store: DuckDBStore,
    *,
    token: str | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download ``history/`` from the dataset repo and import it into ``store``.

    Returns ``{"revision", "inserted"}``. A repo that does not exist yet, or has no history,
    imports nothing and returns ``revision=None``.
    """
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    tok = _token(token)
    try:
        sha = HfApi(token=tok).dataset_info(repo_id).sha
    except RepositoryNotFoundError:
        logger.warning("Dataset %s not found; starting without history.", repo_id)
        _record_sync(store, repo_id, None)
        return {"revision": None, "inserted": {t: 0 for t in HISTORY_TABLES}}
    tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="pm25_history_"))
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=sha,
            local_dir=str(tmp),
            token=tok,
            allow_patterns=[f"{HISTORY_DIR}/*/*.parquet"],
        )
        inserted = import_history(store, tmp)
        _record_sync(store, repo_id, sha)
    finally:
        if work_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    logger.info("Pulled history %s @ %s: %s", repo_id, str(sha)[:7], inserted)
    return {"revision": sha, "inserted": inserted}


def push_history(
    repo_id: str,
    store: DuckDBStore,
    *,
    ledger_dir: str | Path | None = None,
    token: str | None = None,
    private: bool = False,
    commit_message: str = "Hourly PM2.5 history and ledger sync",
    allow_unsynced: bool = False,
) -> str | None:
    """Export history (+ ledgers) and upload them to the dataset repo in one commit.

    Monthly files replace the remote ones, so a database that never pulled the remote
    history would shrink it. Unless ``allow_unsynced``, pushing is refused when the repo
    already holds history and ``store`` has not pulled from it. Returns the commit URL.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(token=_token(token))
    if not allow_unsynced and not _was_synced(store, repo_id):
        try:
            remote = api.list_repo_files(repo_id, repo_type="dataset")
        except RepositoryNotFoundError:
            remote = []
        if any(f.startswith(f"{HISTORY_DIR}/") for f in remote):
            raise UnsyncedPushError(
                f"{repo_id} already has history but this database never pulled it; run"
                " `hf_history pull` first (or pass allow_unsynced=True to overwrite)."
            )
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pm25_push_") as tmp:
        root = Path(tmp)
        export_history(store, root)
        if ledger_dir is not None:
            (root / LEDGER_DIR).mkdir(exist_ok=True)
            for name in LEDGER_FILES:
                src = Path(ledger_dir) / name
                if src.exists():
                    shutil.copy2(src, root / LEDGER_DIR / name)
        summary = history_summary(store)
        (root / "README.md").write_text(dataset_card(summary), encoding="utf-8")
        info = api.upload_folder(
            folder_path=str(root),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_message,
            allow_patterns=[f"{HISTORY_DIR}/*/*.parquet", f"{LEDGER_DIR}/*", "README.md"],
        )
    url = getattr(info, "commit_url", None)
    logger.info("Pushed history to %s: %s", repo_id, url)
    return str(url) if url else None


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync the DuckDB history with a Hugging Face Dataset.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("pull", "Download the dataset history and import it into DuckDB."),
        ("push", "Export DuckDB history (+ ledgers) and upload it to the dataset."),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument(
            "--repo-id",
            default=os.getenv("HF_DATASET_REPO", ""),
            help="Dataset repo, e.g. user/thailand-pm25-data (default: env HF_DATASET_REPO).",
        )
        cmd.add_argument("--db-path", default="data/pm25_ops.duckdb")
        if name == "push":
            cmd.add_argument("--ledger-dir", default=None, help="Also upload these dashboard ledgers.")
            cmd.add_argument("--private", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from huggingface_hub.utils import disable_progress_bars
    except ImportError:
        disable_progress_bars = None
    if disable_progress_bars is not None:
        disable_progress_bars()  # one line per file per hourly run would flood the CI log
    args = parse_args(argv)
    if not args.repo_id:
        logger.warning("No dataset repo given (--repo-id or HF_DATASET_REPO); nothing to do.")
        return 0
    Path(args.db_path).parent.mkdir(parents=True, exist_ok=True)
    with DuckDBStore(args.db_path) as store:
        if args.command == "pull":
            result: Any = pull_history(args.repo_id, store)
        else:
            result = {"commit": push_history(args.repo_id, store, ledger_dir=args.ledger_dir, private=args.private)}
        result["summary"] = history_summary(store)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HISTORY_TABLES",
    "export_history",
    "history_summary",
    "import_history",
    "pull_history",
    "push_history",
]
