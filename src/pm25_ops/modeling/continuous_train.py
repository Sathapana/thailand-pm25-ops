"""Level 3 Continuous Training (CT) pipeline with drift gate, conformal calibration,
Golden Events verification, and MLflow Champion/Challenger promotion.

CLI usage:
    python -m pm25_ops.modeling.continuous_train \
        --cities bangkok chiang_mai \
        --horizons 6 24 \
        [--force] [--synthetic-smoke] \
        [--mlflow-tracking-uri ./mlruns] \
        [--report-dir data/reports]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.config import active_city_ids
from pm25_ops.features.pipeline import (
    CAMS_COL,
    TARGET_COL,
    build_features,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.modeling.baselines import PersistenceBaseline, SeasonalNaive24hBaseline
from pm25_ops.modeling.conformal import SplitConformalInterval, compute_interval_coverage
from pm25_ops.modeling.golden_events import GOLDEN_EVENTS, evaluate_golden_events
from pm25_ops.modeling.hub_registry import (
    DEFAULT_MODEL_DIR,
    DISPLAY_NAMES,
    SCHEMA_VERSION,
    ChampionResult,
    _git_commit,
    _json_safe,
    export_champion,
    write_registry_index,
)
from pm25_ops.modeling.registry import ALIAS_CHAMPION, ModelRegistryManager
from pm25_ops.modeling.train import (
    build_model_factories,
    expanding_window_splits,
    generate_synthetic_bangkok_data,
    train_and_evaluate_horizon,
)

logger = logging.getLogger(__name__)


def _read_drift_status(report_dir: Path) -> dict[str, Any] | None:
    status_path = report_dir / "drift_status.json"
    if not status_path.exists():
        return None
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse %s (%s); treating as absent.", status_path, exc)
        return None


def _city_seed(city_id: str, base_seed: int = 42) -> int:
    digest = hashlib.sha256(f"{base_seed}:{city_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _cleanup_tmp_artifacts(tracking_uri: str) -> int:
    """Remove temporary pickle artifacts staged for ``mlflow.log_artifact``."""
    tmp_dir = (
        Path(tracking_uri) / "_tmp_artifacts"
        if "://" not in tracking_uri
        else Path("./mlruns/_tmp_artifacts")
    )
    if not tmp_dir.is_dir():
        return 0
    removed = 0
    for pkl_path in tmp_dir.glob("*.pkl"):
        try:
            pkl_path.unlink()
            removed += 1
        except OSError as exc:
            logger.warning("Failed to remove temporary artifact %s: %s", pkl_path, exc)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return removed


def _load_city_dataset(city: str, synthetic_smoke: bool) -> pd.DataFrame:
    if synthetic_smoke:
        seed = _city_seed(city)
        return generate_synthetic_bangkok_data(n_hours=24 * 45, city_id=city, seed=seed)

    default_parquet = Path("data") / "processed" / f"{city}.parquet"
    if default_parquet.exists():
        return pd.read_parquet(default_parquet)

    raise FileNotFoundError(
        f"No dataset found at {default_parquet}. Run ingestion first or pass --synthetic-smoke."
    )


def _calibrate_and_check_golden_events(
    raw_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    winner_mode: str,
    lgbm_params: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit out-of-sample SplitConformalInterval (80%/90%) and evaluate Golden Events."""
    feat_df = build_features(raw_df, horizon_h=horizon_h, include_target=True)
    feat_df = select_trainable_rows(feat_df)
    feature_cols = get_feature_columns(feat_df, include_cams=True)

    folds = list(expanding_window_splits(feat_df, n_splits=3, gap_hours=horizon_h))
    last_fold = folds[-1]
    train_df = feat_df.iloc[last_fold.train_idx]
    calib_df = feat_df.iloc[last_fold.val_idx].copy()

    has_cams = CAMS_COL in feat_df.columns and feat_df[CAMS_COL].notna().all()
    factories = build_model_factories(feature_cols, has_cams=has_cams, lgbm_params=lgbm_params)
    if winner_mode not in factories:
        raise ValueError(
            f"Unsupported winner model {winner_mode!r} (available: {sorted(factories)})"
        )
    calib_model = factories[winner_mode]()
    calib_model.fit(train_df, train_df[TARGET_COL])
    calib_preds = calib_model.predict(calib_df)
    calib_true = calib_df[TARGET_COL].to_numpy(dtype=float)

    # Split calibration fold into conformal fit (first half) & coverage check (second half)
    mid = max(10, len(calib_true) // 2)
    conformal = SplitConformalInterval(alphas=(0.20, 0.10))
    conformal.fit(calib_true[:mid], calib_preds[:mid])
    eval_true = calib_true[mid:] if mid < len(calib_true) else calib_true
    eval_preds = calib_preds[mid:] if mid < len(calib_preds) else calib_preds
    intervals = conformal.predict(eval_preds)

    cov_80 = compute_interval_coverage(
        eval_true, intervals["pred_lower_80"], intervals["pred_upper_80"]
    )
    cov_90 = compute_interval_coverage(
        eval_true, intervals["pred_lower_90"], intervals["pred_upper_90"]
    )
    conformal_summary = {
        "n_calib": conformal.n_calib_,
        "q_80": conformal.quantiles_[0.20],
        "q_90": conformal.quantiles_[0.10],
        "coverage_80": cov_80,
        "coverage_90": cov_90,
    }

    # Build replay frame for Golden Events gate
    pers_pred = PersistenceBaseline().predict(calib_df)
    seas_pred = SeasonalNaive24hBaseline().predict(calib_df)
    replay_df = pd.DataFrame(
        {
            "city_id": city_id,
            "forecast_issue_time_utc": calib_df["forecast_issue_time_utc"].to_numpy(),
            "target_time_utc": calib_df["target_time_utc"].to_numpy(),
            "target_pm2_5": calib_true,
            "predicted_pm2_5": calib_preds,
            "persistence_pred": np.asarray(pers_pred, dtype=float),
            "seasonal_naive_pred": np.asarray(seas_pred, dtype=float),
        }
    )
    if CAMS_COL in calib_df.columns:
        replay_df["cams_pm2_5_forecast"] = calib_df[CAMS_COL].to_numpy(dtype=float)

    city_events = tuple(ev for ev in GOLDEN_EVENTS if city_id.lower() in ev.target_cities)
    ge_results = evaluate_golden_events(replay_df, events=city_events)
    covered = [r for r in ge_results.values() if r["n_rows"] > 0]
    golden_passed = all(bool(r["passed"]) for r in covered) if covered else True

    golden_summary = {
        "passed": golden_passed,
        "events_evaluated": len(covered),
        "events_passed": sum(1 for r in covered if r["passed"]),
        "event_statuses": {str(k): v["status"] for k, v in ge_results.items()},
    }
    return conformal_summary, golden_summary


def run_continuous_training(
    *,
    cities: list[str] | None = None,
    horizons: list[int],
    force: bool = False,
    synthetic_smoke: bool = False,
    mlflow_tracking_uri: str = "./mlruns",
    report_dir: str | Path = "data/reports",
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Execute the dual-gated Continuous Training workflow and return structured summary."""
    resolved_cities = list(cities) if cities else active_city_ids()
    report_path = Path(report_dir)
    drift_status = _read_drift_status(report_path)

    if not force and drift_status is not None and not bool(drift_status.get("should_retrain", False)):
        summary: dict[str, Any] = {
            "status": "skipped_no_degradation",
            "force": False,
            "drift_status_found": True,
            "should_retrain": False,
            "cities": resolved_cities,
            "horizons": [int(h) for h in horizons],
            "models": [],
        }
        return _json_safe(summary)

    registry = ModelRegistryManager(tracking_uri=mlflow_tracking_uri)
    lgbm_params = {"n_estimators": 40, "num_leaves": 15} if synthetic_smoke else None
    model_summaries: list[dict[str, Any]] = []
    exported_any = False

    for city in resolved_cities:
        raw_df = _load_city_dataset(city, synthetic_smoke=synthetic_smoke)
        for h in horizons:
            horizon_h = int(h)
            try:
                train_res = train_and_evaluate_horizon(
                    raw_df,
                    horizon_h=horizon_h,
                    city_id=city,
                    n_splits=3,
                    tracking_uri=mlflow_tracking_uri,
                    experiment_name="pm25-ops-continuous-train",
                    lgbm_params=lgbm_params,
                )
            finally:
                _cleanup_tmp_artifacts(mlflow_tracking_uri)
            winner_name = str(train_res["winner_model"])
            winner_run_id = str(train_res["winner_run_id"])
            challenger_metrics = dict(train_res["cv_results"][winner_name]["metrics"])

            conformal_summary, golden_summary = _calibrate_and_check_golden_events(
                raw_df,
                city_id=city,
                horizon_h=horizon_h,
                winner_mode=winner_name,
                lgbm_params=lgbm_params,
            )

            model_name = f"pm25_{city}_h{horizon_h}"
            champion_metrics = registry.get_alias_metrics(model_name, ALIAS_CHAMPION)
            challenger_version = registry.register_challenger(
                run_id=winner_run_id,
                model_name=model_name,
                artifact_path="model",
            )
            promotion = registry.evaluate_and_promote(
                model_name=model_name,
                challenger_version=challenger_version,
                challenger_metrics=challenger_metrics,
                champion_metrics=champion_metrics,
                golden_events_passed=bool(golden_summary["passed"]),
            )

            exported_artifact_dir: str | None = None
            if promotion.get("promoted"):
                champion_meta = {
                    "schema_version": SCHEMA_VERSION,
                    "city_id": city,
                    "horizon_h": horizon_h,
                    "champion": winner_name,
                    "display_name": DISPLAY_NAMES.get(winner_name, winner_name),
                    "ranking": list(train_res.get("ranking", [winner_name])),
                    "cv": {name: res["metrics"] for name, res in train_res["cv_results"].items()},
                    "cv_n_folds": int(train_res["n_folds"]),
                    "conformal": {
                        "q80": conformal_summary["q_80"],
                        "q90": conformal_summary["q_90"],
                        "n_calib": conformal_summary["n_calib"],
                    },
                    "n_train_rows": int(train_res["n_train_rows"]),
                    "train_start_utc": train_res["train_start_utc"],
                    "train_end_utc": train_res["train_end_utc"],
                    "target_source": train_res["target_source"],
                    "trained_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
                    "git_commit": _git_commit(),
                    "mlflow_run_id": winner_run_id,
                    "challenger_version": challenger_version,
                }
                champion_result = ChampionResult(
                    city_id=city,
                    horizon_h=horizon_h,
                    champion=winner_name,
                    model=train_res["winner_estimator"],
                    feature_columns=list(train_res["feature_cols"]),
                    metadata=champion_meta,
                )
                exported_artifact_dir = str(export_champion(champion_result, model_dir))
                exported_any = True

            model_summaries.append(
                {
                    "city_id": city,
                    "horizon_h": horizon_h,
                    "model_name": model_name,
                    "winner_model": winner_name,
                    "run_id": winner_run_id,
                    "challenger_version": challenger_version,
                    "metrics": challenger_metrics,
                    "conformal": conformal_summary,
                    "golden_events": golden_summary,
                    "promotion": promotion,
                    "exported_artifact_dir": exported_artifact_dir,
                }
            )

    if exported_any:
        write_registry_index(model_dir)

    summary = _json_safe(
        {
            "status": "completed",
            "force": bool(force),
            "synthetic_smoke": bool(synthetic_smoke),
            "drift_status_found": drift_status is not None,
            "should_retrain": True if force else bool(drift_status.get("should_retrain", True))
            if drift_status is not None
            else True,
            "cities": resolved_cities,
            "horizons": [int(h) for h in horizons],
            "models": model_summaries,
        }
    )

    report_path.mkdir(parents=True, exist_ok=True)
    (report_path / "continuous_train_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Level 3 Continuous Training (CT) pipeline with drift gate, conformal intervals, and MLflow registry."
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=None,
        help="Target city IDs (default: every city marked active in configs/cities.yaml)",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[6, 24],
        help="Forecast horizons in hours (default: 6 24)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass drift_status.json gate and force Challenger retraining.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline smoke test using synthetic hourly PM2.5 data.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default="./mlruns",
        help="MLflow tracking URI or local directory (default: ./mlruns)",
    )
    parser.add_argument(
        "--report-dir",
        default="data/reports",
        help="Directory containing drift_status.json and CT outputs (default: data/reports)",
    )
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Directory for exported pickle-free RegistryModel artifacts (default: artifacts/models)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = run_continuous_training(
        cities=args.cities,
        horizons=args.horizons,
        force=args.force,
        synthetic_smoke=args.synthetic_smoke,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        report_dir=args.report_dir,
        model_dir=args.model_dir,
    )
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
