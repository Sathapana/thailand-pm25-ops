"""Workspace setup, read-only Hugging Face snapshot sync, and Google Drive persistence.

Works identically on Google Colab (auto-mounting ``/content/drive``) and on local
developer machines (falling back to ``<local_root>/.drive_mock/<drive_subdir>``
or the ``PM25_DRIVE_ROOT`` environment variable).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pm25_ops.config import active_city_ids
from pm25_ops.ingestion.stations import export_training_dataset
from pm25_ops.storage.duckdb_store import DuckDBStore
from pm25_ops.storage.hf_history import pull_history

logger = logging.getLogger(__name__)

_DRIVE_SUBDIRS: tuple[str, ...] = ("datasets", "processed", "results", "optuna", "mlruns")
_SNAPSHOT_META_FILE = "snapshot_meta.json"
_DB_FILENAME = "pm25_ops.duckdb"


@dataclass
class WorkspacePaths:
    """Resolved local and Google Drive paths for a research session."""

    local_root: Path
    drive_root: Path
    data_dir: Path
    processed_dir: Path
    results_dir: Path
    optuna_db_path: Path
    mlruns_uri: str
    is_colab: bool


def is_colab() -> bool:
    """Return ``True`` when executing inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return sys.modules["google.colab"] is not None
    return importlib.util.find_spec("google.colab") is not None


def _safe_copy_file(src: Path, dst: Path) -> bool:
    """Copy ``src`` to ``dst``, skipping gracefully when both refer to the same file."""
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.resolve() == dst.resolve() or os.path.samefile(src, dst):
                return False
        except OSError:
            pass
    shutil.copy2(src, dst)
    return True


def setup_workspace(
    drive_subdir: str = "pm25_research",
    local_root: str | Path = ".",
    mount_drive: bool = True,
) -> WorkspacePaths:
    """Create local and Drive-backed research directories and return ``WorkspacePaths``.

    On Google Colab, mounts ``/content/drive`` automatically when ``mount_drive=True``
    and stores persistent outputs under ``/content/drive/MyDrive/<drive_subdir>``.
    Locally (or when ``PM25_DRIVE_ROOT`` is set), uses a local directory so notebooks
    and scripts run without Colab dependencies.
    """
    colab = is_colab()
    local_root_path = Path(local_root).expanduser().resolve()

    env_drive = os.environ.get("PM25_DRIVE_ROOT", "").strip()
    if env_drive:
        drive_root = Path(env_drive).expanduser().resolve()
    elif colab:
        drive_mount = Path("/content/drive")
        my_drive = drive_mount / "MyDrive"
        if mount_drive and not my_drive.exists():
            from google.colab import drive  # type: ignore[import-not-found]

            drive.mount(str(drive_mount))
        drive_root = my_drive / drive_subdir
    else:
        drive_root = local_root_path / ".drive_mock" / drive_subdir

    for sub in _DRIVE_SUBDIRS:
        (drive_root / sub).mkdir(parents=True, exist_ok=True)

    data_dir = local_root_path / "datasets"
    processed_dir = local_root_path / "processed"
    results_dir = local_root_path / "results"
    for local_dir in (data_dir, processed_dir, results_dir):
        local_dir.mkdir(parents=True, exist_ok=True)

    optuna_db_path = drive_root / "optuna" / "studies.db"
    mlruns_db_path = drive_root / "mlruns" / "mlflow.db"
    mlruns_uri = f"sqlite:///{mlruns_db_path.as_posix()}"

    return WorkspacePaths(
        local_root=local_root_path,
        drive_root=drive_root,
        data_dir=data_dir,
        processed_dir=processed_dir,
        results_dir=results_dir,
        optuna_db_path=optuna_db_path,
        mlruns_uri=mlruns_uri,
        is_colab=colab,
    )


def _lookup_remote_revision(repo_id: str, token: str | None) -> str | None:
    """Best-effort read-only Hub revision SHA lookup (returns ``None`` when offline)."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        logger.debug("huggingface_hub is not installed; skipping remote revision check.")
        return None

    tok = token or os.environ.get("HF_TOKEN") or None
    try:
        info = HfApi(token=tok).repo_info(repo_id=repo_id, repo_type="dataset")
        sha = getattr(info, "sha", None)
        return str(sha) if sha else None
    except Exception as exc:  # pragma: no cover - network/offline fallback
        logger.warning("Could not query remote revision for %s: %s", repo_id, exc)
        return None


def _load_snapshot_meta(meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable snapshot metadata %s: %s", meta_path, exc)
        return None


def sync_hf_dataset_snapshot(
    paths: WorkspacePaths,
    hf_dataset_repo: str,
    hf_token: str | None = None,
    revision: str | None = None,
    force_refresh: bool = False,
    cities: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only snapshot sync from a Hugging Face Dataset repo into local + Drive cache.

    Never pushes to Hugging Face Hub. Checks ``<drive_root>/datasets/snapshot_meta.json``
    first when ``force_refresh=False`` and reuses cached parquets/DuckDB when the repo,
    revision, and requested cities all match.
    """
    if not hf_dataset_repo or not hf_dataset_repo.strip():
        raise ValueError("hf_dataset_repo must be a non-empty '<owner>/<dataset>' repo ID.")

    target_cities = [c.lower() for c in (cities if cities is not None else active_city_ids())]
    drive_datasets_dir = paths.drive_root / "datasets"
    drive_processed_dir = paths.drive_root / "processed"
    drive_datasets_dir.mkdir(parents=True, exist_ok=True)
    drive_processed_dir.mkdir(parents=True, exist_ok=True)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)

    meta_path = drive_datasets_dir / _SNAPSHOT_META_FILE
    drive_db_path = drive_datasets_dir / _DB_FILENAME
    local_db_path = paths.data_dir / _DB_FILENAME

    if not force_refresh:
        meta = _load_snapshot_meta(meta_path)
        if meta is not None and meta.get("repo_id") == hf_dataset_repo:
            cached_rev = meta.get("revision")
            desired_rev = revision or _lookup_remote_revision(hf_dataset_repo, hf_token)
            revision_matches = desired_rev is None or cached_rev == desired_rev
            cached_parquets_ok = all(
                (drive_processed_dir / f"{city}.parquet").exists() for city in target_cities
            )
            if revision_matches and cached_parquets_ok and drive_db_path.exists():
                _safe_copy_file(drive_db_path, local_db_path)
                for city in target_cities:
                    _safe_copy_file(
                        drive_processed_dir / f"{city}.parquet",
                        paths.processed_dir / f"{city}.parquet",
                    )
                logger.info(
                    "Using cached HF snapshot %s @ %s for cities=%s",
                    hf_dataset_repo,
                    str(cached_rev)[:7] if cached_rev else "unknown",
                    target_cities,
                )
                return {
                    "repo_id": hf_dataset_repo,
                    "revision": cached_rev,
                    "db_path": str(local_db_path),
                    "processed_dir": str(paths.processed_dir),
                    "cities_built": list(target_cities),
                    "cached": True,
                    "synced_at_utc": meta.get("synced_at_utc"),
                }

    # Fresh read-only pull from Hugging Face Hub into DuckDB
    if force_refresh and local_db_path.exists():
        local_db_path.unlink()

    cities_built: list[str] = []
    with DuckDBStore(local_db_path) as store:
        pull_result = pull_history(hf_dataset_repo, store, token=hf_token)
        resolved_revision = pull_result.get("revision") or revision

        for city in target_cities:
            built = False
            for target_source in ("station", "cams"):
                try:
                    export_training_dataset(
                        store,
                        city,
                        output_dir=paths.processed_dir,
                        target_source=target_source,
                    )
                    built = True
                    break
                except RuntimeError as exc:
                    logger.warning(
                        "Could not build %s dataset with target_source=%s: %s",
                        city,
                        target_source,
                        exc,
                    )
            if built:
                cities_built.append(city)

    # Mirror DuckDB + processed parquets to Drive cache
    _safe_copy_file(local_db_path, drive_db_path)
    for city in cities_built:
        _safe_copy_file(
            paths.processed_dir / f"{city}.parquet",
            drive_processed_dir / f"{city}.parquet",
        )

    synced_at_utc = datetime.now(UTC).replace(microsecond=0).isoformat()
    meta_payload = {
        "repo_id": hf_dataset_repo,
        "revision": resolved_revision,
        "cities_built": cities_built,
        "synced_at_utc": synced_at_utc,
        "db_filename": _DB_FILENAME,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return {
        "repo_id": hf_dataset_repo,
        "revision": resolved_revision,
        "db_path": str(local_db_path),
        "processed_dir": str(paths.processed_dir),
        "cities_built": cities_built,
        "cached": False,
        "synced_at_utc": synced_at_utc,
    }


def sync_results_to_drive(paths: WorkspacePaths) -> list[str]:
    """Copy files from ``paths.results_dir`` into ``paths.drive_root / 'results'``.

    Safely avoids ``shutil.SameFileError`` when local and Drive result directories
    resolve to the same filesystem path. Returns sorted relative filenames copied.
    """
    src_dir = paths.results_dir
    dst_dir = paths.drive_root / "results"
    dst_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        return []

    if src_dir.resolve() == dst_dir.resolve():
        return []

    copied: list[str] = []
    for src_file in sorted(src_dir.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_dir)
        dst_file = dst_dir / rel
        if _safe_copy_file(src_file, dst_file):
            copied.append(rel.as_posix())
    return copied


__all__ = [
    "WorkspacePaths",
    "is_colab",
    "setup_workspace",
    "sync_hf_dataset_snapshot",
    "sync_results_to_drive",
]
