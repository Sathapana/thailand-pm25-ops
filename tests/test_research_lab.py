"""Offline unit and integration tests for ``research_lab/src_exp``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import research_lab.src_exp as src_exp
from research_lab.src_exp import drive_sync, gpu_models, models_exp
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
from research_lab.src_exp.gpu_models import (
    CatBoostForecaster,
    PyTorchTimeSeriesForecaster,
    XGBoostForecaster,
    build_gpu_experimental_specs,
    build_multicity_pooled_dataset,
    detect_gpu,
    evaluate_multicity_pooled,
)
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


def test_models_exp_n_jobs_and_package_exports() -> None:
    assert models_exp._HUBER_LGBM_PARAMS["n_jobs"] == -1
    for symbol in (
        "detect_gpu",
        "XGBoostForecaster",
        "CatBoostForecaster",
        "PyTorchTimeSeriesForecaster",
        "build_gpu_experimental_specs",
        "build_multicity_pooled_dataset",
        "evaluate_multicity_pooled",
    ):
        assert hasattr(src_exp, symbol)


def test_detect_gpu_cpu_fallback_torch_and_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. No torch and no nvidia-smi -> clean CPU fallback, never raises
    monkeypatch.setitem(sys.modules, "torch", None)

    def _raise_missing(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(subprocess, "run", _raise_missing)
    cpu_info = detect_gpu()
    assert cpu_info["has_cuda"] is False
    assert cpu_info["device_name"] is None
    assert cpu_info["vram_gb"] is None
    assert cpu_info["cuda_version"] is None
    assert isinstance(cpu_info["cpu_count"], int) and cpu_info["cpu_count"] >= 1

    # 2. Fallback to nvidia-smi when torch is unavailable
    def _fake_nvidia_smi(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--query-gpu=name,memory.total" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="NVIDIA L4, 23034\n", stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout="| NVIDIA-SMI 535.104  Driver Version: 535.104  CUDA Version: 12.2 |", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_nvidia_smi)
    smi_info = detect_gpu()
    assert smi_info["has_cuda"] is True
    assert smi_info["device_name"] == "NVIDIA L4"
    assert smi_info["vram_gb"] == round(23034 / 1024.0, 2)
    assert smi_info["cuda_version"] == "12.2"

    # 3. Preferred torch.cuda path when torch is present
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA A100-SXM4-40GB",
            get_device_properties=lambda idx: types.SimpleNamespace(
                total_memory=int(40.0 * (1024**3))
            ),
        ),
        version=types.SimpleNamespace(cuda="12.1"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    torch_info = detect_gpu()
    assert torch_info["has_cuda"] is True
    assert torch_info["device_name"] == "NVIDIA A100-SXM4-40GB"
    assert torch_info["vram_gb"] == 40.0
    assert torch_info["cuda_version"] == "12.1"


def test_build_gpu_experimental_specs_optional_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No optional GPU backends installed -> empty list, never crashes
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert build_gpu_experimental_specs(use_gpu=False) == []

    # All three mocked installed -> 3 specs with expected names and GPU/CPU notes
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in {"xgboost", "catboost", "torch"} else None,
    )
    gpu_specs = build_gpu_experimental_specs(use_gpu=True, include_pytorch=True)
    assert [s.name for s in gpu_specs] == [
        "exp_xgb_huber_gpu",
        "exp_catboost_huber_gpu",
        "exp_pytorch_resmlp_gpu",
    ]
    assert all("GPU" in s.notes for s in gpu_specs)

    cpu_specs_no_torch = build_gpu_experimental_specs(use_gpu=False, include_pytorch=False)
    assert [s.name for s in cpu_specs_no_torch] == [
        "exp_xgb_huber_gpu",
        "exp_catboost_huber_gpu",
    ]
    assert all("CPU" in s.notes for s in cpu_specs_no_torch)


def test_gpu_forecasters_fallback_and_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        gpu_models,
        "detect_gpu",
        lambda: {
            "has_cuda": False,
            "device_name": None,
            "vram_gb": None,
            "cuda_version": None,
            "cpu_count": 4,
        },
    )

    # Auto-detect CPU defaults
    xgb_cpu = XGBoostForecaster()
    assert xgb_cpu.use_gpu is False
    assert xgb_cpu.params["tree_method"] == "hist"
    assert xgb_cpu.params["device"] == "cpu"
    assert xgb_cpu.params["n_jobs"] == -1
    assert xgb_cpu.params["objective"] == "reg:pseudohubererror"

    cb_cpu = CatBoostForecaster()
    assert cb_cpu.use_gpu is False
    assert cb_cpu.params["task_type"] == "CPU"
    assert cb_cpu.params["loss_function"] == "Huber:delta=5.0"
    assert cb_cpu.params["verbose"] == 0

    pt_cpu = PyTorchTimeSeriesForecaster()
    assert pt_cpu.use_gpu is False
    assert pt_cpu.device_str == "cpu"

    # Explicit GPU request sets GPU params
    assert XGBoostForecaster(use_gpu=True).params["device"] == "cuda"
    assert CatBoostForecaster(use_gpu=True).params["task_type"] == "GPU"
    assert PyTorchTimeSeriesForecaster(use_gpu=True).device_str == "cuda"

    # Validation errors
    with pytest.raises(ValueError, match="mode"):
        XGBoostForecaster(mode="invalid")
    with pytest.raises(ValueError, match="mode"):
        CatBoostForecaster(mode="invalid")
    with pytest.raises(ValueError, match="mode"):
        PyTorchTimeSeriesForecaster(mode="invalid")

    X_small = pd.DataFrame(
        {
            "pm2_5_current": [20.0, 30.0, 40.0, 50.0],
            "cams_pm2_5_forecast": [18.0, 28.0, 45.0, 48.0],
        }
    )
    y_small = np.array([22.0, 31.0, 39.0, 52.0])

    with pytest.raises(RuntimeError, match="fitted"):
        xgb_cpu.predict(X_small)
    with pytest.raises(RuntimeError, match="fitted"):
        cb_cpu.predict(X_small)
    with pytest.raises(RuntimeError, match="fitted"):
        pt_cpu.predict(X_small)

    # Missing libraries raise informative ImportError on fit()
    monkeypatch.setitem(sys.modules, "xgboost", None)
    monkeypatch.setitem(sys.modules, "catboost", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="xgboost"):
        xgb_cpu.fit(X_small, y_small)
    with pytest.raises(ImportError, match="catboost"):
        cb_cpu.fit(X_small, y_small)
    with pytest.raises(ImportError, match="PyTorch"):
        pt_cpu.fit(X_small, y_small)

    # Mock xgboost & catboost to verify direct, cams_residual, and CUDA->CPU runtime fallback
    class _FakeRegressor:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.mean_ = 0.0

        def fit(self, X: pd.DataFrame, y: np.ndarray) -> _FakeRegressor:
            if self.kwargs.get("device") == "cuda" or self.kwargs.get("task_type") == "GPU":
                raise RuntimeError("CUDA driver version is insufficient for GPU device")
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), self.mean_, dtype=float)

    monkeypatch.setitem(
        sys.modules, "xgboost", types.SimpleNamespace(XGBRegressor=_FakeRegressor)
    )
    monkeypatch.setitem(
        sys.modules, "catboost", types.SimpleNamespace(CatBoostRegressor=_FakeRegressor)
    )

    xgb_res = XGBoostForecaster(mode="cams_residual", use_gpu=True)
    xgb_res.fit(X_small, y_small)
    assert xgb_res.use_gpu is False  # fell back cleanly to CPU
    assert xgb_res.device == "cpu"
    xgb_preds = xgb_res.predict(X_small)
    expected_resid = float(np.mean(y_small - X_small["cams_pm2_5_forecast"].to_numpy()))
    np.testing.assert_allclose(
        xgb_preds, np.clip(X_small["cams_pm2_5_forecast"].to_numpy() + expected_resid, 0.0, None)
    )

    cb_dir = CatBoostForecaster(mode="direct", use_gpu=True)
    cb_dir.fit(X_small, y_small)
    assert cb_dir.use_gpu is False
    assert cb_dir.task_type == "CPU"
    np.testing.assert_allclose(cb_dir.predict(X_small), np.full(len(X_small), np.mean(y_small)))


def test_build_multicity_pooled_dataset(tmp_path: Path) -> None:
    bkk = generate_synthetic_bangkok_data(n_hours=48, seed=1, city_id="bangkok")
    cnx = generate_synthetic_bangkok_data(n_hours=48, seed=2, city_id="chiang_mai")
    hkt = generate_synthetic_bangkok_data(n_hours=48, seed=3, city_id="phuket")
    bkk.to_parquet(tmp_path / "bangkok.parquet", index=False)
    cnx.to_parquet(tmp_path / "chiang_mai.parquet", index=False)
    hkt.to_parquet(tmp_path / "phuket.parquet", index=False)

    # Load all cities with one-hot indicators
    pooled_all = build_multicity_pooled_dataset(tmp_path)
    assert len(pooled_all) == 48 * 3
    assert set(pooled_all["city_id"]) == {"bangkok", "chiang_mai", "phuket"}
    assert pooled_all["timestamp_utc"].is_monotonic_increasing
    for cid in ("bangkok", "chiang_mai", "phuket"):
        col = f"city_is_{cid}"
        assert col in pooled_all.columns
        assert pd.api.types.is_numeric_dtype(pooled_all[col])
        assert set(pooled_all[col].unique()) == {0, 1}
        assert int(pooled_all[col].sum()) == 48

    # Filter subset of cities without one-hot columns
    pooled_sub = build_multicity_pooled_dataset(
        tmp_path, cities=["bangkok", "chiang_mai"], add_city_onehot=False
    )
    assert len(pooled_sub) == 48 * 2
    assert set(pooled_sub["city_id"]) == {"bangkok", "chiang_mai"}
    assert not any(c.startswith("city_is_") for c in pooled_sub.columns)

    with pytest.raises(FileNotFoundError):
        build_multicity_pooled_dataset(tmp_path, cities=["unknown_city"])


def test_evaluate_multicity_pooled_zero_leakage_and_drive_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_pooled", local_root=tmp_path)
    bkk = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=10, city_id="bangkok")
    cnx = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=20, city_id="chiang_mai")
    bkk.to_parquet(paths.processed_dir / "bangkok.parquet", index=False)
    cnx.to_parquet(paths.processed_dir / "chiang_mai.parquet", index=False)

    pooled_df = build_multicity_pooled_dataset(paths.processed_dir, add_city_onehot=True)

    # Spy model that records exact train/val timestamps & cities on every CV fold
    fold_records: list[dict[str, Any]] = []

    class _LeakageSpyEstimator:
        accepts_dataframe = True

        def __init__(self) -> None:
            self.train_mean = 0.0
            self.fold_info: dict[str, Any] = {}

        def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> _LeakageSpyEstimator:
            self.train_mean = float(np.mean(y))
            self.fold_info = {
                "train_cities": set(X["city_id"].unique()),
                "train_n_rows": len(X),
                "train_max_issue_ts": pd.to_datetime(X["timestamp_utc"], utc=True).max(),
                "train_max_target_ts": pd.to_datetime(X["target_time_utc"], utc=True).max(),
                "train_mean": self.train_mean,
            }
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            self.fold_info["val_cities"] = set(X["city_id"].unique())
            self.fold_info["val_min_issue_ts"] = pd.to_datetime(X["timestamp_utc"], utc=True).min()
            fold_records.append(self.fold_info)
            return np.full(len(X), self.train_mean, dtype=float)

    exp_specs = [
        ExperimentSpec(
            name="exp_pooled_spy",
            model_factory=_LeakageSpyEstimator,
            feature_fn=None,
            notes="Leakage audit spy estimator",
        ),
        ExperimentSpec(
            name="exp_pooled_lgbm_plus_feat",
            model_factory=None,
            feature_fn=add_experimental_features,
            notes="Pooled LightGBM + causal features",
        ),
    ]

    res = evaluate_multicity_pooled(
        pooled_df,
        target_city="bangkok",
        horizon_h=6,
        experiments=exp_specs,
        include_conformal=True,
        paths=paths,
        experiment_group="multicity_pooled_test",
    )

    # 1. Exact leaderboard schema & finite metrics
    assert list(res.columns) == list(LEADERBOARD_COLUMNS)
    assert len(res) == 2
    assert res["is_experimental"].all()
    assert set(res["city_id"]) == {"bangkok"}
    assert set(res["horizon_h"]) == {6}
    assert set(res["experiment_group"]) == {"multicity_pooled_test"}
    assert np.all(np.isfinite(res["cv_mae"]))
    assert np.all(np.isfinite(res["cv_rmse"]))
    assert np.all(np.isfinite(res["delta_vs_prod_champion_mae"]))
    assert np.all((res["conformal_coverage_90"] >= 0.0) & (res["conformal_coverage_90"] <= 1.0))

    # 2. Cross-check delta_vs_prod_champion_mae matches single-city run_benchmark production champion
    single_city_bench = run_benchmark(
        bkk,
        city_id="bangkok",
        horizon_h=6,
        experiments=[],
        include_production_baselines=True,
        include_conformal=False,
        paths=None,
    )
    expected_prod_champion_mae = float(single_city_bench["cv_mae"].min())
    np.testing.assert_allclose(
        res["delta_vs_prod_champion_mae"].to_numpy(dtype=float),
        res["cv_mae"].to_numpy(dtype=float) - expected_prod_champion_mae,
        atol=1e-12,
    )

    # 3. Strict zero temporal leakage proof across ALL cities on EVERY fold
    assert len(fold_records) == 3
    for rec in fold_records:
        assert rec["train_cities"] == {"bangkok", "chiang_mai"}
        assert rec["val_cities"] == {"bangkok"}
        assert rec["train_max_issue_ts"] < rec["val_min_issue_ts"]
        assert rec["train_max_target_ts"] < rec["val_min_issue_ts"]

    # 4. Future-mutation invariance on fold 0 across BOTH cities
    fold0_cutoff = fold_records[0]["train_max_target_ts"]
    fold0_mean_before = fold_records[0]["train_mean"]
    mutated_pooled = pooled_df.copy()
    mutated_pooled.loc[
        pd.to_datetime(mutated_pooled["timestamp_utc"], utc=True) > fold0_cutoff, "pm2_5"
    ] = 999.0
    fold_records.clear()
    evaluate_multicity_pooled(
        mutated_pooled,
        target_city="bangkok",
        horizon_h=6,
        experiments=[exp_specs[0]],
        include_conformal=False,
        paths=None,
    )
    assert fold_records[0]["train_mean"] == pytest.approx(fold0_mean_before, abs=1e-12)

    # 5. Leaderboard persisted locally and synced to Drive
    local_lb = paths.results_dir / "leaderboard.csv"
    drive_lb = paths.drive_root / "results" / "leaderboard.csv"
    assert local_lb.exists()
    assert drive_lb.exists()
    saved_df = pd.read_csv(drive_lb)
    assert len(saved_df) == 2
    assert set(saved_df["experiment_group"]) == {"multicity_pooled_test"}
