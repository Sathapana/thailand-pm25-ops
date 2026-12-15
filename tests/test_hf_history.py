"""History persistence in a Hugging Face Dataset (offline: the Hub is mocked)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from pm25_ops.storage import hf_history
from pm25_ops.storage.duckdb_store import DuckDBStore
from pm25_ops.storage.hf_history import (
    UnsyncedPushError,
    export_history,
    history_summary,
    import_history,
    pull_history,
    push_history,
)

T0 = datetime(2026, 10, 31, 20, tzinfo=UTC)  # spans the Oct -> Nov month boundary


def _stations(hours: int = 8, value: float = 30.0, start: datetime = T0) -> pd.DataFrame:
    ts = [start + timedelta(hours=i) for i in range(hours)]
    return pd.DataFrame(
        {
            "city_id": "bangkok",
            "station_id": "10t",
            "source": "air4thai",
            "timestamp_utc": ts,
            "pm2_5": [value + i for i in range(hours)],
        }
    )


def _predictions(model: str, y: float, issue: datetime = T0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city_id": ["bangkok", "bangkok"],
            "forecast_issue_time_utc": [issue, issue],
            "target_time_utc": [issue + timedelta(hours=6), issue + timedelta(hours=24)],
            "horizon_h": [6, 24],
            "model_name": [model, model],
            "y_pred": [y, y + 1],
            "cams_pm2_5_forecast": [25.0, 26.0],
            "y_pred_lower": [y - 5, y - 4],
            "y_pred_upper": [y + 5, y + 6],
            "created_at_utc": [issue, issue],
        }
    )


def _digest(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.parquet"))
    }


def test_export_writes_one_deterministic_file_per_month(tmp_path: Path) -> None:
    with DuckDBStore(tmp_path / "a.duckdb") as store:
        store.upsert_station_pm25(_stations())
        written = export_history(store, tmp_path / "x")
        export_history(store, tmp_path / "y")

    assert [p.name for p in written["station_pm25_hourly"]] == ["2026-10.parquet", "2026-11.parquet"]
    assert written["predictions_hourly"] == []
    # Identical bytes on re-export, so unchanged months are no-ops for the Hub upload.
    assert _digest(tmp_path / "x") == _digest(tmp_path / "y")


def test_import_round_trip_is_idempotent_and_keeps_newer_local_rows(tmp_path: Path) -> None:
    with DuckDBStore(tmp_path / "src.duckdb") as src:
        src.upsert_station_pm25(_stations(value=30.0))
        export_history(src, tmp_path / "snap")

    with DuckDBStore(tmp_path / "dst.duckdb") as dst:
        dst.upsert_station_pm25(_stations(hours=1, value=99.0))  # a fresher local value for hour 0
        first = import_history(dst, tmp_path / "snap")
        second = import_history(dst, tmp_path / "snap")
        rows = dst.conn.execute(
            "SELECT pm2_5 FROM station_pm25_hourly ORDER BY timestamp_utc"
        ).fetchall()

    assert first["station_pm25_hourly"] == 7
    assert second["station_pm25_hourly"] == 0
    assert rows[0][0] == 99.0  # remote history never overwrites what the run already has
    assert [r[0] for r in rows[1:]] == [31.0 + i for i in range(7)]


def test_import_tolerates_files_missing_newer_columns(tmp_path: Path) -> None:
    old = tmp_path / "old" / "history" / "air_quality_hourly"
    old.mkdir(parents=True)
    pd.DataFrame(
        {
            "city_id": ["bangkok"],
            "timestamp_utc": [T0],
            "source": ["cams_forecast"],
            "pm2_5": [41.0],
            "ingested_at_utc": [T0],
        }
    ).to_parquet(old / "2026-10.parquet")

    with DuckDBStore(tmp_path / "db.duckdb") as store:
        n = import_history(store, tmp_path / "old")
        row = store.conn.execute(
            "SELECT pm2_5, aerosol_optical_depth FROM air_quality_hourly"
        ).fetchone()

    assert n["air_quality_hourly"] == 1
    assert row == (41.0, None)


def test_predictions_are_write_once_per_issue_time(tmp_path: Path) -> None:
    with DuckDBStore(tmp_path / "db.duckdb") as store:
        assert store.upsert_predictions(_predictions("ridge@a", 40.0), keep_existing=True) == 2
        # Same issue time again (a re-run, or another model): the original forecast stays.
        assert store.upsert_predictions(_predictions("ridge@a", 55.0), keep_existing=True) == 0
        assert store.upsert_predictions(_predictions("fallback", 70.0), keep_existing=True) == 0
        later = T0 + timedelta(hours=1)
        assert store.upsert_predictions(_predictions("fallback", 70.0, issue=later), keep_existing=True) == 2
        # The default keeps the old revise-in-place behaviour.
        assert store.upsert_predictions(_predictions("ridge@a", 55.0)) == 2
        rows = store.conn.execute(
            "SELECT model_name, y_pred FROM predictions_hourly WHERE horizon_h = 6 ORDER BY forecast_issue_time_utc"
        ).fetchall()

    assert rows == [("ridge@a", 55.0), ("fallback", 70.0)]


class _FakeHub:
    """Stands in for HfApi/snapshot_download, backed by a local folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.exists = False
        self.uploads: list[dict] = []

    def api(self, token=None):  # noqa: ANN001 - matches HfApi(token=...)
        hub = self

        class Api:
            def dataset_info(self, repo_id):  # noqa: ANN001
                from huggingface_hub.errors import RepositoryNotFoundError

                if not hub.exists:
                    # Bypass __init__: its signature (response required or not) varies by version.
                    err = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
                    Exception.__init__(err, "missing")
                    raise err
                return type("Info", (), {"sha": f"sha{len(hub.uploads)}"})()

            def list_repo_files(self, repo_id, repo_type=None):  # noqa: ANN001
                return [p.relative_to(hub.root).as_posix() for p in hub.root.rglob("*") if p.is_file()]

            def create_repo(self, **kw):  # noqa: ANN003
                hub.exists = True

            def upload_folder(self, *, folder_path, allow_patterns, **kw):  # noqa: ANN001, ANN003
                src = Path(folder_path)
                for p in src.rglob("*"):
                    if p.is_file():
                        dest = hub.root / p.relative_to(src)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(p.read_bytes())
                hub.uploads.append({"allow_patterns": allow_patterns, **kw})
                return type("Commit", (), {"commit_url": f"https://hf/commit/{len(hub.uploads)}"})()

        return Api()

    def snapshot_download(self, *, local_dir, revision, allow_patterns, **kw):  # noqa: ANN001, ANN003
        self.last_download = {"revision": revision, "allow_patterns": allow_patterns}
        for p in self.root.rglob("*.parquet"):
            dest = Path(local_dir) / p.relative_to(self.root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
        return local_dir


@pytest.fixture()
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeHub:
    import huggingface_hub

    fake = _FakeHub(tmp_path / "remote")
    fake.root.mkdir()
    monkeypatch.setattr(huggingface_hub, "HfApi", fake.api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake.snapshot_download)
    return fake


def test_ci_cycle_accumulates_history_across_fresh_runners(tmp_path: Path, hub: _FakeHub) -> None:
    ledgers = tmp_path / "ledgers"
    ledgers.mkdir()
    (ledgers / "predictions.parquet").write_bytes(b"x")
    (ledgers / "notes.txt").write_text("not a ledger")

    # Run 1: the dataset does not exist yet.
    with DuckDBStore(tmp_path / "run1.duckdb") as store:
        assert pull_history("u/data", store)["revision"] is None
        store.upsert_station_pm25(_stations(hours=4))
        assert push_history("u/data", store, ledger_dir=ledgers) == "https://hf/commit/1"

    # Run 2: a fresh runner restores run 1, adds an hour, pushes the union.
    with DuckDBStore(tmp_path / "run2.duckdb") as store:
        pulled = pull_history("u/data", store)
        store.upsert_station_pm25(_stations(hours=1, start=T0 + timedelta(hours=4)))
        push_history("u/data", store)
        summary = history_summary(store)

    assert pulled["revision"] == "sha1"
    assert hub.last_download == {"revision": "sha1", "allow_patterns": ["history/*/*.parquet"]}
    assert pulled["inserted"]["station_pm25_hourly"] == 4
    assert summary["station_pm25_hourly"]["rows"] == 5
    assert (hub.root / "ledgers" / "predictions.parquet").exists()
    assert not (hub.root / "ledgers" / "notes.txt").exists()
    card = (hub.root / "README.md").read_text(encoding="utf-8")
    assert "config_name: station_pm25_hourly" in card and "| `station_pm25_hourly` |" in card


def test_push_refuses_a_database_that_never_pulled_existing_history(tmp_path: Path, hub: _FakeHub) -> None:
    with DuckDBStore(tmp_path / "seed.duckdb") as store:
        store.upsert_station_pm25(_stations(hours=8))
        push_history("u/data", store)

    with DuckDBStore(tmp_path / "stray.duckdb") as store:
        store.upsert_station_pm25(_stations(hours=1))
        with pytest.raises(UnsyncedPushError):
            push_history("u/data", store)
        push_history("u/data", store, allow_unsynced=True)  # explicit overwrite still possible

    assert len(hub.uploads) == 2


def test_cli_without_repo_is_a_no_op(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    db = tmp_path / "db.duckdb"
    assert hf_history.main(["pull", "--db-path", str(db)]) == 0
    assert not db.exists()
