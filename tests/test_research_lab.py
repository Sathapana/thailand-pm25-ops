"""Offline unit and integration tests for ``research_lab/src_exp``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from research_lab.src_exp import drive_sync
from research_lab.src_exp.drive_sync import (
    WorkspacePaths,
    setup_workspace,
    sync_hf_dataset_snapshot,
    sync_results_to_drive,
)
from research_lab.src_exp.eval_harness import (
    LEADERBOARD_COLUMNS,
    ExperimentSpec,
    load_city_dataset,
    run_benchmark,
)
from research_lab.src_exp.features_exp import add_experimental_features
from research_lab.src_exp.models_exp import build_experimental_specs

from pm25_ops.modeling.train import generate_synthetic_bangkok_data


def test_setup_workspace_local_fallback_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_test", local_root=tmp_path, mount_drive=True)
    assert isinstance(paths, WorkspacePaths)
    assert paths.is_colab is False
    assert paths.local_root == tmp_path.resolve()
    assert paths.drive_root == (tmp_path / ".drive_mock" / "pm25_test").resolve()

    for sub in ("datasets", "processed", "results", "optuna", "mlruns"):
        assert (paths.drive_root / sub).is_dir()

    assert paths.data_dir.is_dir()
    assert paths.processed_dir.is_dir()
    assert paths.results_dir.is_dir()
    assert paths.optuna_db_path == paths.drive_root / "optuna" / "studies.db"
    assert paths.mlruns_uri.startswith("sqlite:///")

    # Explicit PM25_DRIVE_ROOT override
    custom_drive = tmp_path / "external_drive_root"
    monkeypatch.setenv("PM25_DRIVE_ROOT", str(custom_drive))
    paths_override = setup_workspace(drive_subdir="ignored", local_root=tmp_path)
    assert paths_override.drive_root == custom_drive.resolve()
    assert (custom_drive / "results").is_dir()


def test_sync_results_to_drive_copies_and_handles_same_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_sync", local_root=tmp_path)
    (paths.results_dir / "leaderboard.csv").write_text("col\n1\n", encoding="utf-8")
    nested = paths.results_dir / "plots" / "mae.png"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_bytes(b"fake-png")

    copied = sync_results_to_drive(paths)
    assert sorted(copied) == ["leaderboard.csv", "plots/mae.png"]
    assert (paths.drive_root / "results" / "leaderboard.csv").read_text(encoding="utf-8") == "col\n1\n"
    assert (paths.drive_root / "results" / "plots" / "mae.png").read_bytes() == b"fake-png"

    # When local_root == drive_root (results_dir resolves to drive_root / "results"), no SameFileError
    monkeypatch.setenv("PM25_DRIVE_ROOT", str(tmp_path))
    same_paths = setup_workspace(local_root=tmp_path)
    assert same_paths.results_dir.resolve() == (same_paths.drive_root / "results").resolve()
    copied_same = sync_results_to_drive(same_paths)
    assert copied_same == []
    assert (same_paths.results_dir / "leaderboard.csv").exists()


def test_sync_hf_dataset_snapshot_mocked_pull_and_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_hf", local_root=tmp_path)
    pull_calls: list[dict[str, Any]] = []

    def fake_pull_history(repo_id: str, store: Any, *, token: str | None = None, **_: Any) -> dict[str, Any]:
        pull_calls.append({"repo_id": repo_id, "token": token})
        return {"revision": "abc1234567890", "inserted": {"station_pm25_hourly": 48}}

    def fake_export_training_dataset(
        store: Any,
        city_id: str,
        *,
        output_dir: str | Path = "data/processed",
        target_source: str = "station",
        **_: Any,
    ) -> Path:
        df = generate_synthetic_bangkok_data(n_hours=48, city_id=city_id, seed=7)
        out_path = Path(output_dir) / f"{city_id}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
        return out_path

    monkeypatch.setattr(drive_sync, "pull_history", fake_pull_history)
    monkeypatch.setattr(drive_sync, "export_training_dataset", fake_export_training_dataset)
    monkeypatch.setattr(drive_sync, "_lookup_remote_revision", lambda repo_id, token: "abc1234567890")

    # 1. Initial pull (cache miss)
    res1 = sync_hf_dataset_snapshot(
        paths,
        hf_dataset_repo="Sathapana/thailand-pm25-data",
        hf_token="hf_readonly_token",
        cities=["bangkok", "chiang_mai"],
    )
    assert res1["cached"] is False
    assert res1["repo_id"] == "Sathapana/thailand-pm25-data"
    assert res1["revision"] == "abc1234567890"
    assert res1["cities_built"] == ["bangkok", "chiang_mai"]
    assert Path(res1["db_path"]).exists()
    assert len(pull_calls) == 1

    meta_path = paths.drive_root / "datasets" / "snapshot_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["revision"] == "abc1234567890"
    assert (paths.drive_root / "processed" / "bangkok.parquet").exists()
    assert (paths.drive_root / "processed" / "chiang_mai.parquet").exists()

    # 2. Remove local parquets to verify cache hit restores from Drive without calling pull_history
    (paths.processed_dir / "bangkok.parquet").unlink()
    (paths.processed_dir / "chiang_mai.parquet").unlink()

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("pull_history should not be called on cache hit")

    monkeypatch.setattr(drive_sync, "pull_history", fail_if_called)

    res2 = sync_hf_dataset_snapshot(
        paths,
        hf_dataset_repo="Sathapana/thailand-pm25-data",
        cities=["bangkok", "chiang_mai"],
        force_refresh=False,
    )
    assert res2["cached"] is True
    assert res2["revision"] == "abc1234567890"
    assert (paths.processed_dir / "bangkok.parquet").exists()
    assert (paths.processed_dir / "chiang_mai.parquet").exists()

    # 3. force_refresh=True bypasses cache
    monkeypatch.setattr(drive_sync, "pull_history", fake_pull_history)
    res3 = sync_hf_dataset_snapshot(
        paths,
        hf_dataset_repo="Sathapana/thailand-pm25-data",
        cities=["bangkok"],
        force_refresh=True,
    )
    assert res3["cached"] is False
    assert len(pull_calls) == 2


def test_add_experimental_features_causality_and_column_preservation() -> None:
    df = generate_synthetic_bangkok_data(n_hours=24 * 10, seed=11)
    orig_cols = list(df.columns)

    feat_a = add_experimental_features(df, horizon_h=6)
    # Original columns preserved and untouched
    for col in orig_cols:
        assert col in feat_a.columns
    pd.testing.assert_frame_equal(feat_a[orig_cols], df[orig_cols])

    new_cols = [c for c in feat_a.columns if c not in orig_cols]
    assert "exp_pm25_momentum_3h" in new_cols
    assert "exp_pm25_ratio_24h" in new_cols
    assert "exp_ventilation_index" in new_cols

    # Strict causality: mutate all rows strictly after cutoff index t0
    cutoff = 120
    df_mutated = df.copy()
    df_mutated.loc[cutoff + 1 :, "pm2_5"] = 450.0
    df_mutated.loc[cutoff + 1 :, "wind_speed_10m"] = 0.05
    df_mutated.loc[cutoff + 1 :, "boundary_layer_height"] = 50.0
    df_mutated.loc[cutoff + 1 :, "relative_humidity_2m"] = 99.0

    feat_b = add_experimental_features(df_mutated, horizon_h=6)
    pd.testing.assert_frame_equal(
        feat_a.iloc[: cutoff + 1][new_cols],
        feat_b.iloc[: cutoff + 1][new_cols],
        check_exact=False,
        rtol=0.0,
        atol=0.0,
    )


def test_build_experimental_specs() -> None:
    specs = build_experimental_specs()
    assert len(specs) >= 3
    names = [s.name for s in specs]
    assert len(names) == len(set(names))
    assert {"exp_ridge_alpha_10", "exp_lgbm_huber", "exp_lgbm_huber_plus_features"}.issubset(
        set(names)
    )
    for spec in specs:
        assert isinstance(spec, ExperimentSpec)
        assert callable(spec.model_factory)


def test_run_benchmark_end_to_end_and_leaderboard_drive_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_bench", local_root=tmp_path)
    raw_df = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=42, city_id="bangkok")
    parquet_path = paths.processed_dir / "bangkok.parquet"
    raw_df.to_parquet(parquet_path, index=False)

    loaded_df = load_city_dataset(paths.processed_dir, "bangkok")
    assert len(loaded_df) == len(raw_df)

    exp_specs = build_experimental_specs()
    res = run_benchmark(
        loaded_df,
        city_id="bangkok",
        horizon_h=6,
        experiments=exp_specs,
        include_production_baselines=True,
        include_conformal=True,
        paths=paths,
        experiment_group="smoke_h6",
    )

    assert list(res.columns) == list(LEADERBOARD_COLUMNS)
    assert res["cv_mae"].is_monotonic_increasing
    assert (~res["is_experimental"]).any()
    assert res["is_experimental"].any()
    assert set(res["city_id"]) == {"bangkok"}
    assert set(res["horizon_h"]) == {6}
    assert set(res["experiment_group"]) == {"smoke_h6"}

    # All metrics finite where expected and conformal coverage in [0, 1]
    assert np.all(np.isfinite(res["cv_mae"]))
    assert np.all(np.isfinite(res["cv_rmse"]))
    assert np.all((res["conformal_coverage_90"] >= 0.0) & (res["conformal_coverage_90"] <= 1.0))

    prod_champion_mae = float(res.loc[~res["is_experimental"], "cv_mae"].min())
    np.testing.assert_allclose(
        res["delta_vs_prod_champion_mae"].to_numpy(dtype=float),
        res["cv_mae"].to_numpy(dtype=float) - prod_champion_mae,
        atol=1e-12,
    )
    expected_beats = res["cv_mae"] < prod_champion_mae
    assert res["beats_prod_champion"].tolist() == expected_beats.tolist()

    # Leaderboard written locally and synced to Drive
    local_lb = paths.results_dir / "leaderboard.csv"
    drive_lb = paths.drive_root / "results" / "leaderboard.csv"
    assert local_lb.exists()
    assert drive_lb.exists()
    saved_first = pd.read_csv(drive_lb)
    assert len(saved_first) == len(res)

    # Second run appends to leaderboard rather than overwriting
    res2 = run_benchmark(
        loaded_df,
        city_id="bangkok",
        horizon_h=24,
        experiments=[exp_specs[0]],
        include_production_baselines=False,
        include_conformal=False,
        paths=paths,
        experiment_group="smoke_h24_exp_only",
    )
    assert len(res2) == 1
    assert res2["conformal_coverage_90"].isna().all()
    assert res2["delta_vs_prod_champion_mae"].isna().all()
    assert not bool(res2["beats_prod_champion"].iloc[0])

    saved_second = pd.read_csv(drive_lb)
    assert len(saved_second) == len(res) + len(res2)
    assert set(saved_second["experiment_group"]) == {"smoke_h6", "smoke_h24_exp_only"}
