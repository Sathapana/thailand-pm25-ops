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
from research_lab.src_exp import ablation, drive_sync, gpu_models, models_exp
from research_lab.src_exp.ablation import (
    ABLATION_DETAIL_COLUMNS,
    ABLATION_SUMMARY_COLUMNS,
    LightGBMDeltaForecaster,
    compute_oof_aci_coverage_90,
    run_7city_ablation,
)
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
    REGIONAL_FEATURE_COLUMNS,
    CatBoostForecaster,
    PyTorchTimeSeriesForecaster,
    RidgeResidualHybridForecaster,
    XGBoostForecaster,
    add_causal_regional_features,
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
        "RidgeResidualHybridForecaster",
        "add_causal_regional_features",
        "build_gpu_experimental_specs",
        "build_multicity_pooled_dataset",
        "evaluate_multicity_pooled",
        "LightGBMDeltaForecaster",
        "compute_oof_aci_coverage_90",
        "run_7city_ablation",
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
    # No optional GPU backends installed -> only LightGBM hybrid when include_hybrid=True
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert [s.name for s in build_gpu_experimental_specs(use_gpu=False)] == [
        "exp_ridge_lgbm_hybrid"
    ]
    assert build_gpu_experimental_specs(use_gpu=False, include_hybrid=False) == []

    # All three mocked installed -> all 7 Round-2 specs with expected names and GPU/CPU notes
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in {"xgboost", "catboost", "torch"} else None,
    )
    gpu_specs = build_gpu_experimental_specs(
        use_gpu=True, include_pytorch=True, include_hybrid=True, has_cams=True
    )
    assert [s.name for s in gpu_specs] == [
        "exp_ridge_lgbm_hybrid",
        "exp_ridge_xgb_hybrid_gpu",
        "exp_xgb_delta_gpu",
        "exp_xgb_cams_resid_gpu",
        "exp_ridge_catboost_hybrid_gpu",
        "exp_catboost_delta_gpu",
        "exp_pytorch_delta_gpu",
    ]
    assert all("GPU" in s.notes for s in gpu_specs if s.name != "exp_ridge_lgbm_hybrid")

    cpu_specs_no_torch_no_cams = build_gpu_experimental_specs(
        use_gpu=False, include_pytorch=False, include_hybrid=False, has_cams=False
    )
    assert [s.name for s in cpu_specs_no_torch_no_cams] == [
        "exp_xgb_delta_gpu",
        "exp_catboost_delta_gpu",
    ]
    assert all("CPU" in s.notes for s in cpu_specs_no_torch_no_cams)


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

    # Auto-detect CPU defaults (including Round-2 regularization & early stopping)
    xgb_cpu = XGBoostForecaster()
    assert xgb_cpu.use_gpu is False
    assert xgb_cpu.params["tree_method"] == "hist"
    assert xgb_cpu.params["device"] == "cpu"
    assert xgb_cpu.params["n_jobs"] == -1
    assert xgb_cpu.params["objective"] == "reg:pseudohubererror"
    assert xgb_cpu.params["max_depth"] == 4
    assert xgb_cpu.params["min_child_weight"] == 20
    assert xgb_cpu.params["reg_alpha"] == 1.0
    assert xgb_cpu.params["reg_lambda"] == 10.0
    assert xgb_cpu.params["learning_rate"] == 0.03
    assert xgb_cpu.params["n_estimators"] == 600
    assert xgb_cpu.params["early_stopping_rounds"] == 30

    cb_cpu = CatBoostForecaster()
    assert cb_cpu.use_gpu is False
    assert cb_cpu.params["task_type"] == "CPU"
    assert cb_cpu.params["loss_function"] == "Huber:delta=5.0"
    assert cb_cpu.params["verbose"] == 0
    assert cb_cpu.params["depth"] == 4
    assert cb_cpu.params["l2_leaf_reg"] == 15.0
    assert cb_cpu.params["learning_rate"] == 0.03
    assert cb_cpu.params["iterations"] == 800
    assert cb_cpu.params["early_stopping_rounds"] == 40

    pt_cpu = PyTorchTimeSeriesForecaster()
    assert pt_cpu.use_gpu is False
    assert pt_cpu.device_str == "cpu"
    assert pt_cpu.hidden_dim == 64
    assert pt_cpu.epochs == 60
    assert pt_cpu.dropout == 0.2
    assert pt_cpu.weight_decay == 1e-2
    assert pt_cpu.patience == 8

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

    # Mock xgboost & catboost to verify direct, cams_residual, persistence_delta,
    # chronological early stopping, and CUDA->CPU runtime fallback
    class _FakeRegressor:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.mean_ = 0.0
            self.last_eval_set: Any = None
            self.train_len_: int = 0

        def fit(
            self,
            X: pd.DataFrame,
            y: np.ndarray,
            eval_set: Any = None,
            **_: Any,
        ) -> _FakeRegressor:
            if self.kwargs.get("device") == "cuda" or self.kwargs.get("task_type") == "GPU":
                raise RuntimeError("CUDA driver version is insufficient for GPU device")
            self.last_eval_set = eval_set
            self.train_len_ = len(X)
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
    assert xgb_res.model.last_eval_set is None  # len < 60 skips early stopping
    xgb_preds = xgb_res.predict(X_small)
    expected_resid = float(np.mean(y_small - X_small["cams_pm2_5_forecast"].to_numpy()))
    np.testing.assert_allclose(
        xgb_preds, np.clip(X_small["cams_pm2_5_forecast"].to_numpy() + expected_resid, 0.0, None)
    )

    # persistence_delta mode reconstruction & non-negative clipping
    xgb_delta = XGBoostForecaster(mode="persistence_delta", use_gpu=False)
    xgb_delta.fit(X_small, y_small)
    expected_delta = float(np.mean(y_small - X_small["pm2_5_current"].to_numpy()))
    np.testing.assert_allclose(
        xgb_delta.predict(X_small),
        np.clip(X_small["pm2_5_current"].to_numpy() + expected_delta, 0.0, None),
    )

    # persistence_delta gracefully falls back to direct if pm2_5_current is missing or all-NaN
    X_no_anchor = pd.DataFrame({"cams_pm2_5_forecast": [18.0, 28.0, 45.0, 48.0]})
    xgb_delta_fb = XGBoostForecaster(mode="persistence_delta", use_gpu=False)
    xgb_delta_fb.fit(X_no_anchor, y_small)
    np.testing.assert_allclose(
        xgb_delta_fb.predict(X_no_anchor), np.full(len(X_no_anchor), np.mean(y_small))
    )

    X_nan_anchor = pd.DataFrame(
        {
            "pm2_5_current": [np.nan, np.nan, np.nan, np.nan],
            "cams_pm2_5_forecast": [18.0, 28.0, 45.0, 48.0],
        }
    )
    cb_delta_fb = CatBoostForecaster(mode="persistence_delta", use_gpu=False)
    cb_delta_fb.fit(X_nan_anchor, y_small)
    np.testing.assert_allclose(
        cb_delta_fb.predict(X_nan_anchor), np.full(len(X_nan_anchor), np.mean(y_small))
    )

    # Chronological in-fold early stopping activates when len(X) >= 60 (no shuffling)
    n_long = 80
    X_long = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2025-01-01", periods=n_long, freq="h", tz="UTC"),
            "pm2_5_current": np.arange(10.0, 10.0 + n_long, dtype=float),
            "cams_pm2_5_forecast": np.arange(12.0, 12.0 + n_long, dtype=float),
        }
    )
    y_long = X_long["pm2_5_current"].to_numpy() + 3.0
    xgb_es = XGBoostForecaster(mode="persistence_delta", use_gpu=False)
    xgb_es.fit(X_long, y_long)
    assert xgb_es.model.last_eval_set is not None
    eval_X, eval_y = xgb_es.model.last_eval_set[0]
    assert xgb_es.model.train_len_ + len(eval_X) == n_long
    assert len(eval_X) == n_long - int(n_long * 0.85)
    # Tail slice must be strictly the chronologically largest pm2_5_current values (unshuffled)
    assert float(eval_X["pm2_5_current"].min()) > float(
        X_long["pm2_5_current"].iloc[xgb_es.model.train_len_ - 1]
    )
    np.testing.assert_allclose(eval_y, np.full(len(eval_X), 3.0))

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

    # Load all cities with one-hot indicators and causal regional features (default)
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
    for reg_col in REGIONAL_FEATURE_COLUMNS:
        assert reg_col in pooled_all.columns

    # Filter subset of cities without one-hot or regional columns
    pooled_sub = build_multicity_pooled_dataset(
        tmp_path,
        cities=["bangkok", "chiang_mai"],
        add_city_onehot=False,
        add_regional_features=False,
    )
    assert len(pooled_sub) == 48 * 2
    assert set(pooled_sub["city_id"]) == {"bangkok", "chiang_mai"}
    assert not any(c.startswith("city_is_") for c in pooled_sub.columns)
    assert not any(c in pooled_sub.columns for c in REGIONAL_FEATURE_COLUMNS)

    # Single-city load does not attach regional features (requires >= 2 cities)
    pooled_single = build_multicity_pooled_dataset(
        tmp_path, cities=["bangkok"], add_regional_features=True
    )
    assert len(pooled_single) == 48
    assert not any(c in pooled_single.columns for c in REGIONAL_FEATURE_COLUMNS)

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


def test_ridge_residual_hybrid_forecaster_lightgbm_and_mocked_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="backend"):
        RidgeResidualHybridForecaster(backend="invalid")

    unfitted = RidgeResidualHybridForecaster(backend="lightgbm")
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.predict(pd.DataFrame({"pm2_5_current": [10.0, 20.0]}))

    from pm25_ops.features.pipeline import TARGET_COL, build_features, select_trainable_rows

    raw = generate_synthetic_bangkok_data(n_hours=24 * 15, seed=77, city_id="bangkok")
    feat = select_trainable_rows(build_features(raw, horizon_h=6, include_target=True))
    train_df = feat.iloc[:220].reset_index(drop=True)
    val_df = feat.iloc[220:260].reset_index(drop=True)

    hybrid = RidgeResidualHybridForecaster(backend="lightgbm", ridge_alpha=10.0)
    hybrid.fit(train_df, train_df[TARGET_COL])
    preds = hybrid.predict(val_df)

    assert preds.shape == (len(val_df),)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)
    assert 0.0 <= hybrid.shrinkage_weight_ <= 1.0
    assert hybrid.shrinkage_weight_ in {0.0, 0.25, 0.5, 0.75, 1.0}
    assert hybrid.best_iteration_ is not None and hybrid.best_iteration_ >= 1

    # Small fold (len < 60) fits conservatively without raising
    small_hybrid = RidgeResidualHybridForecaster(backend="lightgbm")
    small_hybrid.fit(train_df.iloc[:30], train_df[TARGET_COL].iloc[:30])
    small_preds = small_hybrid.predict(val_df.iloc[:10])
    assert small_preds.shape == (10,)
    assert np.all(np.isfinite(small_preds))
    assert np.all(small_preds >= 0.0)

    # Mocked xgboost backend with CUDA->CPU runtime fallback
    class _FakeHybridXGB:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.best_iteration = 12
            self.mean_ = 0.0

        def fit(self, X: pd.DataFrame, y: np.ndarray, **_: Any) -> _FakeHybridXGB:
            if self.kwargs.get("device") == "cuda":
                raise RuntimeError("CUDA error: no kernel image available")
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), self.mean_, dtype=float)

    monkeypatch.setitem(
        sys.modules, "xgboost", types.SimpleNamespace(XGBRegressor=_FakeHybridXGB)
    )
    xgb_hybrid = RidgeResidualHybridForecaster(backend="xgboost", use_gpu=True)
    xgb_hybrid.fit(train_df, train_df[TARGET_COL])
    assert xgb_hybrid.use_gpu is False
    xgb_preds = xgb_hybrid.predict(val_df)
    assert np.all(np.isfinite(xgb_preds)) and np.all(xgb_preds >= 0.0)


def test_add_causal_regional_features_strict_causality_loo_and_gaps() -> None:
    # Hours 0..11, then a gap (missing 12..14), then 15..23
    ts_part1 = pd.date_range("2025-02-01T00:00:00Z", periods=12, freq="h", tz="UTC")
    ts_part2 = pd.date_range("2025-02-01T15:00:00Z", periods=9, freq="h", tz="UTC")
    all_ts = ts_part1.append(ts_part2)

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(all_ts):
        rows.append({"city_id": "bangkok", "timestamp_utc": ts, "pm2_5": 20.0 + i})
        rows.append({"city_id": "chiang_mai", "timestamp_utc": ts, "pm2_5": 50.0 + 2.0 * i})
        rows.append({"city_id": "chiang_rai", "timestamp_utc": ts, "pm2_5": 80.0 + 3.0 * i})
        rows.append({"city_id": "phuket", "timestamp_utc": ts, "pm2_5": 10.0 + 0.5 * i})

    base_df = pd.DataFrame(rows)
    reg_a = add_causal_regional_features(base_df)

    for col in REGIONAL_FEATURE_COLUMNS:
        assert col in reg_a.columns

    # 1. Exact leave-one-city-out math at timestamp index 8 (08:00Z)
    t8 = all_ts[8]
    bkk_t8 = reg_a[(reg_a["city_id"] == "bangkok") & (reg_a["timestamp_utc"] == t8)].iloc[0]
    cm_v = 50.0 + 2.0 * 8
    cr_v = 80.0 + 3.0 * 8
    hkt_v = 10.0 + 0.5 * 8
    bkk_v = 20.0 + 8
    expected_mean = (cm_v + cr_v + hkt_v) / 3.0
    assert bkk_t8["regional_pm25_mean_t"] == pytest.approx(expected_mean)
    assert bkk_t8["regional_pm25_max_t"] == pytest.approx(cr_v)
    assert bkk_t8["pm25_diff_vs_regional_t"] == pytest.approx(bkk_v - expected_mean)
    assert bkk_t8["north_basin_pm25_t"] == pytest.approx((cm_v + cr_v) / 2.0)

    # Exact t - 6h lag at 08:00Z (looks up 02:00Z = index 2)
    cm_2 = 50.0 + 2.0 * 2
    cr_2 = 80.0 + 3.0 * 2
    hkt_2 = 10.0 + 0.5 * 2
    expected_mean_2 = (cm_2 + cr_2 + hkt_2) / 3.0
    assert bkk_t8["north_basin_pm25_lag6"] == pytest.approx((cm_2 + cr_2) / 2.0)
    assert bkk_t8["regional_pm25_change_6h"] == pytest.approx(expected_mean - expected_mean_2)

    # 2. Leave-one-city-out excludes self: mutating bangkok's pm2_5 at t8 must NOT alter
    #    bangkok's regional_pm25_mean_t or regional_pm25_max_t at t8
    self_mut = base_df.copy()
    self_mut.loc[
        (self_mut["city_id"] == "bangkok") & (self_mut["timestamp_utc"] == t8), "pm2_5"
    ] = 999.0
    reg_self_mut = add_causal_regional_features(self_mut)
    bkk_t8_mut = reg_self_mut[
        (reg_self_mut["city_id"] == "bangkok") & (reg_self_mut["timestamp_utc"] == t8)
    ].iloc[0]
    assert bkk_t8_mut["regional_pm25_mean_t"] == pytest.approx(bkk_t8["regional_pm25_mean_t"])
    assert bkk_t8_mut["regional_pm25_max_t"] == pytest.approx(bkk_t8["regional_pm25_max_t"])

    # 3. Time-indexed 6h lag respects gaps: 18:00Z - 6h = 12:00Z (missing!) -> NaN
    t18 = pd.Timestamp("2025-02-01T18:00:00Z")
    bkk_t18 = reg_a[(reg_a["city_id"] == "bangkok") & (reg_a["timestamp_utc"] == t18)].iloc[0]
    assert np.isnan(bkk_t18["north_basin_pm25_lag6"])
    assert np.isnan(bkk_t18["regional_pm25_change_6h"])

    # 4. Strict causality: perturbing ALL cities strictly after cutoff T must NOT change t <= T
    cutoff = all_ts[9]
    future_mut = base_df.copy()
    future_mut.loc[future_mut["timestamp_utc"] > cutoff, "pm2_5"] = 888.0
    reg_b = add_causal_regional_features(future_mut)

    mask_le = reg_a["timestamp_utc"] <= cutoff
    pd.testing.assert_frame_equal(
        reg_a.loc[mask_le, list(REGIONAL_FEATURE_COLUMNS)].reset_index(drop=True),
        reg_b.loc[mask_le, list(REGIONAL_FEATURE_COLUMNS)].reset_index(drop=True),
        check_exact=False,
        rtol=0.0,
        atol=0.0,
    )


def test_evaluate_multicity_pooled_with_regional_features_and_hybrid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)

    paths = setup_workspace(drive_subdir="pm25_pooled_v2", local_root=tmp_path)
    bkk = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=101, city_id="bangkok")
    cnx = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=102, city_id="chiang_mai")
    cri = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=103, city_id="chiang_rai")
    bkk.to_parquet(paths.processed_dir / "bangkok.parquet", index=False)
    cnx.to_parquet(paths.processed_dir / "chiang_mai.parquet", index=False)
    cri.to_parquet(paths.processed_dir / "chiang_rai.parquet", index=False)

    pooled_df = build_multicity_pooled_dataset(
        paths.processed_dir, add_city_onehot=True, add_regional_features=True
    )
    for col in REGIONAL_FEATURE_COLUMNS:
        assert col in pooled_df.columns

    captured_cols: list[list[str]] = []

    class _FeatureAuditHybrid(RidgeResidualHybridForecaster):
        def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> _FeatureAuditHybrid:
            if self.feature_cols is not None:
                captured_cols.append(list(self.feature_cols))
            return super().fit(X, y)

    specs = [
        ExperimentSpec(
            name="exp_ridge_lgbm_hybrid_pooled",
            model_factory=lambda: _FeatureAuditHybrid(backend="lightgbm", ridge_alpha=10.0),
            feature_fn=None,
            notes="Pooled Ridge + LGBM residual hybrid with causal regional features",
        )
    ]

    res = evaluate_multicity_pooled(
        pooled_df,
        target_city="bangkok",
        horizon_h=6,
        experiments=specs,
        include_conformal=True,
        paths=paths,
        experiment_group="multicity_pooled_v2_test",
    )

    assert list(res.columns) == list(LEADERBOARD_COLUMNS)
    assert len(res) == 1
    assert np.isfinite(float(res["cv_mae"].iloc[0]))
    assert np.isfinite(float(res["cv_rmse"].iloc[0]))
    assert np.isfinite(float(res["delta_vs_prod_champion_mae"].iloc[0]))
    cov = float(res["conformal_coverage_90"].iloc[0])
    assert 0.0 <= cov <= 1.0

    # Verify regional features AND city indicators were preserved and passed to the hybrid model
    assert len(captured_cols) == 3
    for cols in captured_cols:
        for reg_col in REGIONAL_FEATURE_COLUMNS:
            assert reg_col in cols
        for cid in ("bangkok", "chiang_mai", "chiang_rai"):
            assert f"city_is_{cid}" in cols


def test_lightgbm_delta_forecaster_early_stopping_and_fallback() -> None:
    from pm25_ops.features.pipeline import TARGET_COL, build_features, select_trainable_rows

    unfitted = LightGBMDeltaForecaster()
    assert unfitted.params["objective"] == "huber"
    assert unfitted.params["alpha"] == 5.0
    assert unfitted.val_fraction == 0.15
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.predict(pd.DataFrame({"pm2_5_current": [15.0, 25.0]}))

    raw = generate_synthetic_bangkok_data(n_hours=24 * 15, seed=88, city_id="bangkok")
    feat = select_trainable_rows(build_features(raw, horizon_h=6, include_target=True))
    train_df = feat.iloc[:220].reset_index(drop=True)
    val_df = feat.iloc[220:260].reset_index(drop=True)

    model = LightGBMDeltaForecaster(params={"n_estimators": 80})
    model.fit(train_df, train_df[TARGET_COL])
    preds = model.predict(val_df)

    assert model._effective_mode == "persistence_delta"
    assert model.best_iteration_ is not None and 1 <= model.best_iteration_ <= 80
    assert preds.shape == (len(val_df),)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)

    # Small fold (len < 60) skips early stopping cleanly
    small_model = LightGBMDeltaForecaster(params={"n_estimators": 30})
    small_model.fit(train_df.iloc[:30], train_df[TARGET_COL].iloc[:30])
    small_preds = small_model.predict(val_df.iloc[:10])
    assert small_model.best_iteration_ == 30
    assert small_preds.shape == (10,)
    assert np.all(np.isfinite(small_preds)) and np.all(small_preds >= 0.0)

    # Graceful fallback to direct mode when pm2_5_current is missing or all-NaN
    X_no_anchor = train_df.drop(columns=["pm2_5_current"]).iloc[:80].reset_index(drop=True)
    y_no_anchor = train_df[TARGET_COL].iloc[:80].to_numpy(dtype=float)
    fb_missing = LightGBMDeltaForecaster(params={"n_estimators": 25})
    fb_missing.fit(X_no_anchor, y_no_anchor)
    assert fb_missing._effective_mode == "direct"
    fb_preds = fb_missing.predict(val_df.drop(columns=["pm2_5_current"]))
    assert fb_preds.shape == (len(val_df),)
    assert np.all(np.isfinite(fb_preds)) and np.all(fb_preds >= 0.0)

    X_nan_anchor = train_df.iloc[:80].copy()
    X_nan_anchor["pm2_5_current"] = np.nan
    fb_nan = LightGBMDeltaForecaster(params={"n_estimators": 25})
    fb_nan.fit(X_nan_anchor, y_no_anchor)
    assert fb_nan._effective_mode == "direct"
    val_nan = val_df.copy()
    val_nan["pm2_5_current"] = np.nan
    fb_nan_preds = fb_nan.predict(val_nan)
    assert np.all(np.isfinite(fb_nan_preds)) and np.all(fb_nan_preds >= 0.0)


def test_compute_oof_aci_coverage_90_regime_shift_and_edge_cases() -> None:
    # Empty folds -> all NaN
    empty_res = compute_oof_aci_coverage_90([], [])
    assert set(empty_res.keys()) == {
        "split_coverage_90",
        "split_mean_width_90",
        "aci_coverage_90",
        "aci_mean_width_90",
    }
    assert all(np.isnan(v) for v in empty_res.values())

    # Mismatched fold lengths raise ValueError
    with pytest.raises(ValueError, match="equal length"):
        compute_oof_aci_coverage_90([np.array([1.0, 2.0])], [])

    # Single-fold chronological 50/50 split
    rng = np.random.default_rng(123)
    y_pred_single = np.full(200, 40.0)
    y_true_single = np.clip(y_pred_single + rng.normal(0.0, 4.0, size=200), 0.0, None)
    single_res = compute_oof_aci_coverage_90([y_true_single], [y_pred_single], alpha=0.10, gamma=0.05)
    assert 0.75 <= single_res["split_coverage_90"] <= 1.0
    assert 0.75 <= single_res["aci_coverage_90"] <= 1.0
    assert single_res["split_mean_width_90"] > 0.0
    assert single_res["aci_mean_width_90"] > 0.0

    # Regime-shift synthetic series:
    # Fold 0 has tiny noise (std=1.5), Folds 1 & 2 jump to severe smoke-episode volatility (std=18.0).
    # Static SplitConformal calibrates on Fold 0 and under-covers severely on Fold 1,
    # while online ACI adapts alpha_t and rolling residuals to recover near-90% coverage.
    rng_shift = np.random.default_rng(2025)
    p0 = np.full(180, 50.0)
    y0 = np.clip(p0 + rng_shift.normal(0.0, 1.5, size=180), 0.0, None)

    p1 = np.full(260, 50.0)
    y1 = np.clip(p1 + rng_shift.normal(0.0, 18.0, size=260), 0.0, None)

    p2 = np.full(260, 50.0)
    y2 = np.clip(p2 + rng_shift.normal(0.0, 18.0, size=260), 0.0, None)

    shift_res = compute_oof_aci_coverage_90(
        [y0, y1, y2], [p0, p1, p2], alpha=0.10, gamma=0.05
    )
    # On fold 1 (calibrated only on low-noise fold 0), static split under-covers badly;
    # overall ACI should widen and achieve noticeably better coverage than static split.
    assert shift_res["aci_coverage_90"] > shift_res["split_coverage_90"] + 0.10
    assert shift_res["aci_coverage_90"] >= 0.80
    assert shift_res["aci_mean_width_90"] > shift_res["split_mean_width_90"]

    # Two-fold pure regime shift (fold 0 calm -> fold 1 volatile) shows dramatic gap
    two_fold_shift = compute_oof_aci_coverage_90(
        [y0, y1], [p0, p1], alpha=0.10, gamma=0.05
    )
    assert two_fold_shift["split_coverage_90"] < 0.35
    assert two_fold_shift["aci_coverage_90"] >= 0.78
    assert two_fold_shift["aci_mean_width_90"] > two_fold_shift["split_mean_width_90"] * 3.0


def test_run_7city_ablation_multicity_skip_short_city_and_drive_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PM25_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(drive_sync, "is_colab", lambda: False)
    # Force core-only 4 arms (no optional xgboost/catboost)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    paths = setup_workspace(drive_subdir="pm25_ablation", local_root=tmp_path)
    bkk = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=301, city_id="bangkok")
    cnx = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=302, city_id="chiang_mai")
    cri = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=303, city_id="chiang_rai")
    tiny = generate_synthetic_bangkok_data(n_hours=24, seed=304, city_id="tiny_city")

    bkk.to_parquet(paths.processed_dir / "bangkok.parquet", index=False)
    cnx.to_parquet(paths.processed_dir / "chiang_mai.parquet", index=False)
    cri.to_parquet(paths.processed_dir / "chiang_rai.parquet", index=False)
    tiny.to_parquet(paths.processed_dir / "tiny_city.parquet", index=False)

    detail_df, summary_df = run_7city_ablation(
        processed_dir=paths.processed_dir,
        horizons=(6,),
        use_gpu=False,
        include_gpu_delta=True,
        aci_gamma=0.05,
        paths=paths,
        experiment_group="ablation_smoke",
        n_splits=3,
    )

    # 1. Exact schema contracts
    assert list(detail_df.columns) == list(ABLATION_DETAIL_COLUMNS)
    assert list(summary_df.columns) == list(ABLATION_SUMMARY_COLUMNS)

    # 2. Short city skipped cleanly; 3 valid cities x 4 core arms = 12 detail rows, 4 summary rows
    assert set(detail_df["city_id"]) == {"bangkok", "chiang_mai", "chiang_rai"}
    expected_arms = {
        "arm1_pooled_ridge_no_regional",
        "arm2_pooled_ridge_plus_regional",
        "arm3_pooled_ridge_lgbm_hybrid",
        "arm4_pooled_lgbm_delta",
    }
    assert set(detail_df["arm_name"]) == expected_arms
    assert len(detail_df) == 3 * 4
    assert len(summary_df) == 4
    assert set(detail_df["experiment_group"]) == {"ablation_smoke"}
    assert set(detail_df["horizon_h"]) == {6}

    # Regional feature flag isolation
    arm1_rows = detail_df[detail_df["arm_name"] == "arm1_pooled_ridge_no_regional"]
    other_rows = detail_df[detail_df["arm_name"] != "arm1_pooled_ridge_no_regional"]
    assert (~arm1_rows["uses_regional_features"]).all()
    assert other_rows["uses_regional_features"].all()

    # 3. Exact production champion alignment against single-city run_benchmark on bangkok
    single_bench = run_benchmark(
        bkk,
        city_id="bangkok",
        horizon_h=6,
        experiments=[],
        include_production_baselines=True,
        include_conformal=False,
        paths=None,
        n_splits=3,
    )
    expected_champ_row = single_bench.iloc[0]
    bkk_rows = detail_df[detail_df["city_id"] == "bangkok"]
    assert set(bkk_rows["prod_champ_name"]) == {str(expected_champ_row["model_name"])}
    np.testing.assert_allclose(
        bkk_rows["prod_champ_mae"].to_numpy(dtype=float),
        float(expected_champ_row["cv_mae"]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        detail_df["delta_vs_prod_mae"].to_numpy(dtype=float),
        detail_df["cv_mae"].to_numpy(dtype=float)
        - detail_df["prod_champ_mae"].to_numpy(dtype=float),
        atol=1e-12,
    )
    assert detail_df["beats_prod_mae"].tolist() == (
        detail_df["cv_mae"] < detail_df["prod_champ_mae"]
    ).tolist()

    # Conformal metrics finite and bounded
    assert np.all(
        (detail_df["split_coverage_90"] >= 0.0) & (detail_df["split_coverage_90"] <= 1.0)
    )
    assert np.all(
        (detail_df["aci_coverage_90"] >= 0.0) & (detail_df["aci_coverage_90"] <= 1.0)
    )
    assert np.all(detail_df["split_mean_width_90"] >= 0.0)
    assert np.all(detail_df["aci_mean_width_90"] >= 0.0)

    # 4. Summary aggregation invariants
    assert (summary_df["n_cities"] == 3).all()
    np.testing.assert_allclose(
        summary_df["win_rate_mae"].to_numpy(dtype=float),
        summary_df["n_cities_beat_prod"].to_numpy(dtype=float) / 3.0,
        atol=1e-12,
    )
    expected_promo = (summary_df["win_rate_mae"] >= 0.70) & (summary_df["mean_delta_mae"] < 0.0)
    assert summary_df["promotion_ready"].tolist() == expected_promo.tolist()

    # 5. CSV export locally AND synced to Drive
    for fname in ("ablation_7city_detail.csv", "ablation_7city_summary.csv"):
        local_csv = paths.results_dir / fname
        drive_csv = paths.drive_root / "results" / fname
        assert local_csv.exists()
        assert drive_csv.exists()
    assert len(pd.read_csv(paths.drive_root / "results" / "ablation_7city_detail.csv")) == 12
    assert len(pd.read_csv(paths.drive_root / "results" / "ablation_7city_summary.csv")) == 4

    # 6. Optional GPU delta arms included when xgboost/catboost are available & include_gpu_delta=True
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in {"xgboost", "catboost"} else None,
    )
    arms_with_gpu = ablation._build_ablation_arms(use_gpu=True, include_gpu_delta=True)
    assert [a.name for a in arms_with_gpu] == [
        "arm1_pooled_ridge_no_regional",
        "arm2_pooled_ridge_plus_regional",
        "arm3_pooled_ridge_lgbm_hybrid",
        "arm4_pooled_lgbm_delta",
        "arm5_pooled_xgb_delta_gpu",
        "arm6_pooled_catboost_delta_gpu",
    ]
    arms_no_gpu = ablation._build_ablation_arms(use_gpu=True, include_gpu_delta=False)
    assert [a.name for a in arms_no_gpu] == [
        "arm1_pooled_ridge_no_regional",
        "arm2_pooled_ridge_plus_regional",
        "arm3_pooled_ridge_lgbm_hybrid",
        "arm4_pooled_lgbm_delta",
    ]
