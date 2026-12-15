"""Offline tests for Level 3 Conformal Intervals, MLflow Registry, and Continuous Training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlflow  # type: ignore[import-untyped]
import numpy as np
import pytest
import yaml

from pm25_ops.config import active_city_ids
from pm25_ops.modeling.conformal import (
    AdaptiveConformalInterval,
    SplitConformalInterval,
    compute_interval_coverage,
)
from pm25_ops.modeling.continuous_train import (
    _calibrate_and_check_golden_events,
    _city_seed,
    _cleanup_tmp_artifacts,
    _json_safe,
    _load_city_dataset,
)
from pm25_ops.modeling.continuous_train import main as ct_main
from pm25_ops.modeling.continuous_train import parse_args as ct_parse_args
from pm25_ops.modeling.hub_registry import load_registry_model
from pm25_ops.modeling.registry import (
    ALIAS_CHALLENGER,
    ALIAS_CHAMPION,
    ALIAS_PREVIOUS_CHAMPION,
    ModelRegistryManager,
    resolve_tracking_uri,
)
from pm25_ops.modeling.train import generate_synthetic_bangkok_data, train_and_evaluate_horizon

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_split_conformal_bounds_and_coverage() -> None:
    """SplitConformalInterval guarantees 0 <= lo90 <= lo80 <= pred <= hi80 <= hi90 and valid coverage."""
    rng = np.random.default_rng(123)
    n_calib = 400
    n_test = 400

    pred_calib = rng.uniform(5.0, 90.0, size=n_calib)
    true_calib = np.clip(pred_calib + rng.normal(0.0, 4.0, size=n_calib), 0.0, None)

    pred_test = np.concatenate(([0.2, 1.5], rng.uniform(5.0, 90.0, size=n_test - 2)))
    true_test = np.clip(pred_test + rng.normal(0.0, 4.0, size=n_test), 0.0, None)

    conformal = SplitConformalInterval(alphas=(0.20, 0.10)).fit(true_calib, pred_calib)
    intervals = conformal.predict(pred_test)

    expected_cols = ["pred_lower_80", "pred_upper_80", "pred_lower_90", "pred_upper_90"]
    assert list(intervals.columns) == expected_cols

    lo90 = intervals["pred_lower_90"].to_numpy()
    lo80 = intervals["pred_lower_80"].to_numpy()
    hi80 = intervals["pred_upper_80"].to_numpy()
    hi90 = intervals["pred_upper_90"].to_numpy()

    assert np.all(lo90 >= 0.0)
    assert np.all(lo90 <= lo80)
    assert np.all(lo80 <= pred_test)
    assert np.all(pred_test <= hi80)
    assert np.all(hi80 <= hi90)

    cov_80 = compute_interval_coverage(true_test, lo80, hi80)
    cov_90 = compute_interval_coverage(true_test, lo90, hi90)

    assert 0.72 <= cov_80["empirical_coverage"] <= 0.90
    assert 0.84 <= cov_90["empirical_coverage"] <= 0.98
    assert cov_90["mean_width"] >= cov_80["mean_width"] > 0.0


def test_adaptive_conformal_interval_adapts_under_residual_shift() -> None:
    """ACI lowers alpha_t and widens intervals to recover coverage after a residual regime shift."""
    rng = np.random.default_rng(7)
    n_init = 120
    pred_init = np.full(n_init, 30.0)
    true_init = np.clip(pred_init + rng.normal(0.0, 1.5, size=n_init), 0.0, None)

    aci = AdaptiveConformalInterval(alpha=0.10, gamma=0.05, window=168).fit(true_init, pred_init)
    pre_shift_radius = aci.current_radius()

    # Sudden 6x residual variance jump (e.g., severe burning-season shock)
    n_shift = 200
    pred_shift = np.full(n_shift, 45.0)
    true_shift = np.clip(pred_shift + rng.normal(0.0, 9.0, size=n_shift), 0.0, None)

    out = aci.predict_and_update_batch(true_shift, pred_shift)

    assert np.all(out["pred_lower"] >= 0.0)
    assert np.all(out["pred_lower"] <= out["pred_upper"])
    assert np.all((out["alpha_t"] >= 0.005) & (out["alpha_t"] <= 0.5))

    # During the onset of the shift, alpha_t drops below nominal 0.10 to tighten coverage
    assert float(out["alpha_t"].min()) < 0.10
    # Radius expands substantially relative to pre-shift regime
    assert float(out["radius"].iloc[-1]) > pre_shift_radius * 2.5

    # Late-window coverage recovers near 90% (well above static pre-shift interval)
    late = out.iloc[60:]
    aci_cov = compute_interval_coverage(late["y_true"], late["pred_lower"], late["pred_upper"])
    static_cov = compute_interval_coverage(
        late["y_true"],
        np.clip(late["y_pred"] - pre_shift_radius, 0.0, None),
        late["y_pred"] + pre_shift_radius,
    )
    assert aci_cov["empirical_coverage"] >= 0.80
    assert aci_cov["empirical_coverage"] > static_cov["empirical_coverage"] + 0.30


def _create_dummy_mlflow_run(
    tracking_dir: Path,
    run_name: str,
    metrics: dict[str, float],
) -> str:
    uri = resolve_tracking_uri(str(tracking_dir))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("test-registry-lifecycle")
    art_file = tracking_dir / f"{run_name}_artifact.txt"
    art_file.write_text(f"dummy-model-{run_name}", encoding="utf-8")
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(art_file), artifact_path="model")
        return str(run.info.run_id)


def test_model_registry_lifecycle_promote_reject_and_rollback(tmp_path: Path) -> None:
    """End-to-end SQLite MLflow Registry test: v1 Champion -> reject v2 -> promote v3 -> rollback v1."""
    mlruns_dir = tmp_path / "mlruns"
    mgr = ModelRegistryManager(tracking_uri=str(mlruns_dir))
    assert (mlruns_dir / "mlflow.db").exists() or mgr.tracking_uri.startswith("sqlite:///")

    model_name = "pm25_bangkok_h6"

    # 1. Register v1 and promote to Champion (no prior champion)
    run_v1 = _create_dummy_mlflow_run(mlruns_dir, "v1", {"mae": 5.0, "ss_cams": 0.25})
    ver_v1 = mgr.register_challenger(run_v1, model_name, artifact_path="model")
    assert ver_v1 == "1"
    assert mgr.get_alias_version(model_name, ALIAS_CHALLENGER) == "1"

    res_v1 = mgr.evaluate_and_promote(
        model_name,
        ver_v1,
        challenger_metrics={"mae": 5.0, "ss_cams": 0.25},
        champion_metrics=None,
        golden_events_passed=True,
    )
    assert res_v1["promoted"] is True
    assert mgr.get_alias_version(model_name, ALIAS_CHAMPION) == "1"

    # 2. Register degraded v2 (MAE > 5.0 * 1.01) -> rejected, Champion stays v1
    run_v2 = _create_dummy_mlflow_run(mlruns_dir, "v2", {"mae": 6.2, "ss_cams": 0.10})
    ver_v2 = mgr.register_challenger(run_v2, model_name, artifact_path="model")
    assert ver_v2 == "2"

    res_v2 = mgr.evaluate_and_promote(
        model_name,
        ver_v2,
        challenger_metrics={"mae": 6.2, "ss_cams": 0.10},
        champion_metrics={"mae": 5.0, "ss_cams": 0.25},
        golden_events_passed=True,
    )
    assert res_v2["promoted"] is False
    assert "mae_degradation_gate_failed" in res_v2["reason"]
    assert mgr.get_alias_version(model_name, ALIAS_CHAMPION) == "1"

    # Also verify Golden Events and SS_CAMS gates block promotion
    res_ge_fail = mgr.evaluate_and_promote(
        model_name,
        ver_v2,
        challenger_metrics={"mae": 4.0, "ss_cams": 0.30},
        champion_metrics={"mae": 5.0, "ss_cams": 0.25},
        golden_events_passed=False,
    )
    assert res_ge_fail["promoted"] is False
    assert res_ge_fail["reason"] == "golden_events_gate_failed"

    res_ss_fail = mgr.evaluate_and_promote(
        model_name,
        ver_v2,
        challenger_metrics={"mae": 4.0, "ss_cams": -0.05},
        champion_metrics={"mae": 5.0, "ss_cams": 0.25},
        golden_events_passed=True,
    )
    assert res_ss_fail["promoted"] is False
    assert "ss_cams_gate_failed" in res_ss_fail["reason"]

    # 3. Register improved v3 -> promoted to Champion; v1 moves to PreviousChampion
    run_v3 = _create_dummy_mlflow_run(mlruns_dir, "v3", {"mae": 4.2, "ss_cams": 0.38})
    ver_v3 = mgr.register_challenger(run_v3, model_name, artifact_path="model")
    assert ver_v3 == "3"

    res_v3 = mgr.evaluate_and_promote(
        model_name,
        ver_v3,
        challenger_metrics={"mae": 4.2, "ss_cams": 0.38},
        champion_metrics={"mae": 5.0, "ss_cams": 0.25},
        golden_events_passed=True,
    )
    assert res_v3["promoted"] is True
    assert res_v3["previous_champion_version"] == "1"
    assert mgr.get_alias_version(model_name, ALIAS_CHAMPION) == "3"
    assert mgr.get_alias_version(model_name, ALIAS_PREVIOUS_CHAMPION) == "1"

    # 4. Rollback restores v1 as Champion
    restored = mgr.rollback_to_previous_champion(model_name)
    assert restored == "1"
    assert mgr.get_alias_version(model_name, ALIAS_CHAMPION) == "1"


def test_continuous_train_cli_skip_and_force_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CT skips when drift_status.json says should_retrain=False and retrains/promotes with --force."""
    report_dir = tmp_path / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    mlruns_dir = tmp_path / "mlruns"

    (report_dir / "drift_status.json").write_text(
        json.dumps({"should_retrain": False, "reason": "monsoon_washout_benign_shift"}),
        encoding="utf-8",
    )

    # 1. Without --force: skips cleanly
    rc_skip = ct_main(
        [
            "--cities",
            "bangkok",
            "--horizons",
            "6",
            "--synthetic-smoke",
            "--mlflow-tracking-uri",
            str(mlruns_dir),
            "--report-dir",
            str(report_dir),
        ]
    )
    assert rc_skip == 0
    skip_out = json.loads(capsys.readouterr().out)
    assert skip_out["status"] == "skipped_no_degradation"
    assert skip_out["models"] == []

    # 2. With --force: retrains, calibrates conformal intervals, checks Golden Events, promotes
    model_dir = tmp_path / "models"
    rc_force = ct_main(
        [
            "--cities",
            "bangkok",
            "chiang_mai",
            "--horizons",
            "6",
            "--force",
            "--synthetic-smoke",
            "--mlflow-tracking-uri",
            str(mlruns_dir),
            "--report-dir",
            str(report_dir),
            "--model-dir",
            str(model_dir),
        ]
    )
    assert rc_force == 0
    force_out = json.loads(capsys.readouterr().out)
    assert force_out["status"] == "completed"
    assert len(force_out["models"]) == 2

    mgr = ModelRegistryManager(tracking_uri=str(mlruns_dir))
    for entry in force_out["models"]:
        assert entry["conformal"]["q_90"] >= entry["conformal"]["q_80"] >= 0.0
        assert entry["golden_events"]["passed"] is True
        assert entry["promotion"]["promoted"] is True
        assert mgr.get_alias_version(entry["model_name"], ALIAS_CHAMPION) == "1"
        assert entry["exported_artifact_dir"] is not None
        loaded = load_registry_model(model_dir, entry["city_id"], entry["horizon_h"])
        assert loaded is not None
        assert loaded.metadata["champion"] == entry["winner_model"]

    assert (model_dir / "registry.json").exists()
    assert not list(model_dir.rglob("*.pkl"))
    assert not list((mlruns_dir / "_tmp_artifacts").glob("*.pkl"))


def test_continuous_train_deterministic_seed_and_tmp_artifact_cleanup(tmp_path: Path) -> None:
    """Synthetic city seed uses deterministic sha256 matching hourly_job, and tmp pickles are cleaned."""
    from pm25_ops.scoring.hourly_job import _city_seed as hourly_city_seed

    expected_seed = int.from_bytes(hashlib.sha256(b"42:chiang_mai").digest()[:4], "little")
    assert _city_seed("chiang_mai") == expected_seed
    assert _city_seed("chiang_mai") == hourly_city_seed("chiang_mai")
    assert _city_seed("bangkok") != _city_seed("chiang_mai")

    df1 = _load_city_dataset("chiang_mai", synthetic_smoke=True)
    df2 = _load_city_dataset("chiang_mai", synthetic_smoke=True)
    assert df1.equals(df2)

    mlruns_dir = tmp_path / "mlruns"
    tmp_art_dir = mlruns_dir / "_tmp_artifacts"
    tmp_art_dir.mkdir(parents=True)
    stale_pkl = tmp_art_dir / "bangkok_h6_lgbm_direct.pkl"
    stale_pkl.write_bytes(b"stale")
    removed = _cleanup_tmp_artifacts(str(mlruns_dir))
    assert removed == 1
    assert not stale_pkl.exists()
    assert not tmp_art_dir.exists()


def test_train_and_ct_support_all_candidates_json_safe_and_active_cities_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Champion selection allows Ridge/all candidates, CT defaults to active cities, and NaN is JSON-safe."""
    # Default --cities is None so run_continuous_training resolves active_city_ids().
    parsed = ct_parse_args([])
    assert parsed.cities is None
    assert len(active_city_ids()) >= 2

    # _json_safe strips NaN / Inf so strict JSON serialization never fails.
    sanitized = _json_safe({"mae": float("nan"), "rmse": float("inf"), "nested": [1.5, float("-inf")]})
    assert sanitized == {"mae": None, "rmse": None, "nested": [1.5, None]}
    assert json.dumps(sanitized, allow_nan=False)

    # Force Ridge to have the lowest CV MAE and verify train_and_evaluate_horizon picks it.
    raw_df = generate_synthetic_bangkok_data(n_hours=24 * 30, city_id="bangkok", seed=7)
    import pm25_ops.modeling.train as train_mod

    orig_cv = train_mod.cross_validate_models

    def _cv_with_ridge_best(*args, **kwargs):
        res = orig_cv(*args, **kwargs)
        res["ridge"]["metrics"]["mae"] = 0.001
        return res

    monkeypatch.setattr(train_mod, "cross_validate_models", _cv_with_ridge_best)
    out = train_and_evaluate_horizon(
        raw_df,
        horizon_h=6,
        city_id="bangkok",
        n_splits=2,
        tracking_uri=str(tmp_path / "mlruns"),
        lgbm_params={"n_estimators": 10, "num_leaves": 7},
    )
    assert out["winner_model"] == "ridge"
    assert out["ranking"][0] == "ridge"

    # Calibration & Golden Events also work cleanly for Ridge winner.
    conformal_summary, golden_summary = _calibrate_and_check_golden_events(
        raw_df,
        city_id="bangkok",
        horizon_h=6,
        winner_mode="ridge",
        lgbm_params={"n_estimators": 10, "num_leaves": 7},
    )
    assert conformal_summary["q_90"] >= conformal_summary["q_80"] >= 0.0
    assert isinstance(golden_summary["passed"], bool)


def test_continuous_train_workflow_yaml_valid() -> None:
    """Verify .github/workflows/continuous_train.yml parses cleanly and defines required triggers."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "continuous_train.yml"
    assert wf_path.exists(), f"Missing workflow file: {wf_path}"

    raw_text = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict)

    # PyYAML parses top-level `on:` as boolean True
    triggers = parsed.get("on", parsed.get(True))
    assert isinstance(triggers, dict)

    schedules = [item["cron"] for item in triggers["schedule"]]
    assert "30 2 * * *" in schedules
    assert "0 3 1 * *" in schedules

    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert "force_retrain" in dispatch_inputs
    assert dispatch_inputs["force_retrain"]["type"] == "boolean"

    assert "pm25_ops.monitoring.drift" in raw_text
    assert "pm25_ops.modeling.continuous_train" in raw_text
