"""Model registry on the Hugging Face Hub: train a champion, export it without pickle, serve it.

This is the distribution layer between training and the hourly job. It complements
``pm25_ops.modeling.registry`` (MLflow Champion/Challenger aliases on the training machine):
MLflow tracks experiments locally, the Hub ships the chosen model to wherever scoring runs.

Why not pickle: a pickle runs arbitrary code when it is loaded, so a model downloaded from a
public hub must not be one. Each champion is stored as plain files instead:

``{city}/h{horizon}/model.json``
    Metadata: champion name, model kind, feature columns, cross-validation metrics of every
    candidate, split-conformal interval widths, training window and library versions. Ridge
    coefficients (imputer medians, scaler, weights) are stored here too.
``{city}/h{horizon}/model.lgb.txt``
    LightGBM booster in LightGBM's own text format (only for LightGBM champions).
``registry.json`` / ``README.md``
    Index of all models and an auto-generated model card.

The champion is the candidate with the lowest out-of-fold MAE among every model the hourly
job can serve: persistence, seasonal naive, raw CAMS, ridge and both LightGBM modes. A
zero-ML floor wins when it is genuinely better; that is reported, not hidden.

CLI::

    python -m pm25_ops.modeling.hub_registry train --cities bangkok chiang_mai
    python -m pm25_ops.modeling.hub_registry push --repo-id <user>/thailand-pm25-models
    python -m pm25_ops.modeling.hub_registry pull --repo-id <user>/thailand-pm25-models
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25_ops.features.fire import FIRE_FEATURE_COLUMNS
from pm25_ops.features.pipeline import (
    CAMS_COMPOSITION_SOURCES,
    build_features,
    describe_target_source,
    get_feature_columns,
    select_trainable_rows,
)
from pm25_ops.modeling.conformal import SplitConformalInterval
from pm25_ops.modeling.train import (
    CAMS_COL,
    TARGET_COL,
    LightGBMForecaster,
    build_model_factories,
    cross_validate_models,
    expanding_window_splits,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_MODEL_DIR = Path("artifacts/models")
DEFAULT_DATA_DIR = Path("data/processed")
REVISION_FILE = ".registry_revision"

# Columns whose absence at serving time is tolerated (the model sees NaN): they come from
# optional upstream feeds (FIRMS, CAMS composition) that can be briefly unavailable.
OPTIONAL_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {*FIRE_FEATURE_COLUMNS, *CAMS_COMPOSITION_SOURCES}
)

# Zero-ML candidates served by reading one feature column (first present wins).
COLUMN_MODELS: dict[str, tuple[str, ...]] = {
    "persistence": ("pm2_5_current",),
    "seasonal_naive_24h": ("pm2_5_seasonal_naive_24h", "pm2_5_lag_24h"),
    "raw_cams": (CAMS_COL,),
}

DISPLAY_NAMES: dict[str, str] = {
    "persistence": "Persistence (latest value)",
    "seasonal_naive_24h": "Seasonal naive (same hour yesterday)",
    "raw_cams": "Raw CAMS",
    "ridge": "Ridge regression",
    "lgbm_direct": "LightGBM (direct)",
    "lgbm_cams_residual": "LightGBM (CAMS residual)",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------- training


@dataclass
class ChampionResult:
    """A refitted champion plus everything needed to export and explain it."""

    city_id: str
    horizon_h: int
    champion: str
    model: Any
    feature_columns: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def train_champion(
    raw_df: pd.DataFrame,
    *,
    city_id: str,
    horizon_h: int,
    n_splits: int = 3,
    lgbm_params: dict[str, Any] | None = None,
) -> ChampionResult:
    """Cross-validate every servable candidate, refit the best on all data, calibrate intervals."""
    feat_df = select_trainable_rows(build_features(raw_df, horizon_h=horizon_h, include_target=True))
    if feat_df.empty:
        raise RuntimeError(f"No trainable rows for {city_id} +{horizon_h}h.")
    feature_cols = get_feature_columns(feat_df, include_cams=True)
    has_cams = CAMS_COL in feat_df.columns and feat_df[CAMS_COL].notna().all()
    folds = list(expanding_window_splits(feat_df, n_splits=n_splits, gap_hours=horizon_h))
    if not folds:
        raise RuntimeError(f"No CV folds for {city_id} +{horizon_h}h.")

    factories = build_model_factories(feature_cols, has_cams=has_cams, lgbm_params=lgbm_params)
    cv = cross_validate_models(feat_df, folds, factories, has_cams=has_cams)
    ranked = sorted(
        (name for name in cv if math.isfinite(float(cv[name]["metrics"]["mae"]))),
        key=lambda n: float(cv[n]["metrics"]["mae"]),
    )
    champion = ranked[0]
    model = factories[champion]()
    model.fit(feat_df, feat_df[TARGET_COL])

    conformal = SplitConformalInterval(alphas=(0.20, 0.10)).fit(
        cv[champion]["oof_true"], cv[champion]["oof_pred"]
    )
    ts = pd.to_datetime(feat_df["forecast_issue_time_utc"], utc=True)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "city_id": city_id,
        "horizon_h": int(horizon_h),
        "champion": champion,
        "display_name": DISPLAY_NAMES.get(champion, champion),
        "ranking": ranked,
        "cv": {name: cv[name]["metrics"] for name in cv},
        "cv_n_folds": len(folds),
        "conformal": {
            "q80": conformal.quantiles_[0.20],
            "q90": conformal.quantiles_[0.10],
            "n_calib": conformal.n_calib_,
        },
        "n_train_rows": int(len(feat_df)),
        "train_start_utc": ts.min().isoformat(),
        "train_end_utc": ts.max().isoformat(),
        "target_source": describe_target_source(raw_df),
        "trained_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "git_commit": _git_commit(),
    }
    logger.info(
        "%s +%dh champion=%s MAE=%.2f (ranking: %s)",
        city_id,
        horizon_h,
        champion,
        cv[champion]["metrics"]["mae"],
        ", ".join(f"{n}={cv[n]['metrics']['mae']:.2f}" for n in ranked),
    )
    return ChampionResult(city_id, int(horizon_h), champion, model, feature_cols, metadata)


# --------------------------------------------------------------------------- export / load


def _model_subdir(root: Path, city_id: str, horizon_h: int) -> Path:
    return Path(root) / city_id / f"h{int(horizon_h)}"


def export_champion(result: ChampionResult, model_root: str | Path) -> Path:
    """Write ``model.json`` (+ ``model.lgb.txt``) for one champion; returns its folder."""
    import lightgbm

    out = _model_subdir(Path(model_root), result.city_id, result.horizon_h)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("model.*"):
        stale.unlink()

    meta = dict(result.metadata)
    meta["feature_columns"] = list(result.feature_columns)
    meta["required_columns"] = [c for c in result.feature_columns if c not in OPTIONAL_FEATURE_COLUMNS]
    meta["library_versions"] = {"lightgbm": lightgbm.__version__, "pandas": pd.__version__}

    model = result.model
    if isinstance(model, LightGBMForecaster):
        meta["model_kind"] = "lightgbm"
        meta["target_mode"] = model.mode
        meta["feature_columns"] = list(model.feature_cols)
        model.model.booster_.save_model(str(out / "model.lgb.txt"))
    elif result.champion == "ridge":
        pipe = model.pipeline
        imputer, scaler, ridge = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["ridge"]
        stats = np.asarray(imputer.statistics_, dtype=float)
        kept = [c for c, s in zip(model.feature_cols, stats, strict=True) if np.isfinite(s)]
        meta["model_kind"] = "ridge"
        meta["feature_columns"] = list(model.feature_cols)
        meta["ridge"] = {
            "columns": kept,
            "medians": stats[np.isfinite(stats)].tolist(),
            "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
            "coef": np.asarray(ridge.coef_, dtype=float).tolist(),
            "intercept": float(ridge.intercept_),
        }
    elif result.champion in COLUMN_MODELS:
        meta["model_kind"] = "column"
        meta["source_columns"] = list(COLUMN_MODELS[result.champion])
        meta["feature_columns"] = list(COLUMN_MODELS[result.champion])
        meta["required_columns"] = list(COLUMN_MODELS[result.champion][:1])
    else:  # pragma: no cover - every factory is covered above
        raise ValueError(f"Cannot export champion {result.champion!r}.")

    (out / "model.json").write_text(json.dumps(_json_safe(meta), indent=2) + "\n", encoding="utf-8")
    return out


class RegistryModel:
    """A champion loaded from ``model.json`` (+ LightGBM text); no pickle involved."""

    def __init__(self, metadata: dict[str, Any], booster: Any | None = None, revision: str | None = None):
        self.metadata = metadata
        self.booster = booster
        self.revision = revision

    @classmethod
    def load(cls, folder: str | Path, revision: str | None = None) -> RegistryModel:
        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        if int(meta.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported registry schema {meta.get('schema_version')!r} in {folder}.")
        booster = None
        if meta["model_kind"] == "lightgbm":
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(folder / "model.lgb.txt"))
        return cls(meta, booster=booster, revision=revision)

    @property
    def name(self) -> str:
        """Short identifier stored with each prediction, e.g. ``lgbm_cams_residual@2026-12-15``."""
        trained = str(self.metadata.get("trained_at_utc", ""))[:10]
        tag = f"{self.metadata['champion']}@{trained}"
        return f"{tag}+{self.revision[:7]}" if self.revision else tag

    def missing_required(self, df: pd.DataFrame) -> list[str]:
        return [c for c in self.metadata.get("required_columns", []) if c not in df.columns]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Point forecasts (µg/m³, clipped at 0). Missing optional columns are passed as NaN."""
        missing = self.missing_required(df)
        if missing:
            raise KeyError(f"Missing required feature columns: {missing}")
        kind = self.metadata["model_kind"]
        if kind == "column":
            for col in self.metadata["source_columns"]:
                if col in df.columns:
                    return np.clip(df[col].to_numpy(dtype=float), 0.0, None)
            raise KeyError(f"None of {self.metadata['source_columns']} present.")
        x = df.reindex(columns=self.metadata["feature_columns"]).astype(float)
        if kind == "lightgbm":
            raw = np.asarray(self.booster.predict(x), dtype=float)
            if self.metadata.get("target_mode") == "cams_residual":
                raw = df[CAMS_COL].to_numpy(dtype=float) + raw
            return np.clip(raw, 0.0, None)
        if kind == "ridge":
            r = self.metadata["ridge"]
            xm = x[r["columns"]].to_numpy(dtype=float)
            medians = np.asarray(r["medians"], dtype=float)
            xm = np.where(np.isnan(xm), medians, xm)
            z = (xm - np.asarray(r["mean"])) / np.asarray(r["scale"])
            return np.clip(z @ np.asarray(r["coef"]) + float(r["intercept"]), 0.0, None)
        raise ValueError(f"Unknown model_kind {kind!r}.")

    def intervals(self, y_pred: np.ndarray) -> pd.DataFrame:
        """Split-conformal 80% / 90% bands from the champion's out-of-fold residuals."""
        conf = self.metadata["conformal"]
        y = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
        return pd.DataFrame(
            {
                "pred_lower_80": np.clip(y - conf["q80"], 0.0, None),
                "pred_upper_80": y + conf["q80"],
                "pred_lower_90": np.clip(y - conf["q90"], 0.0, None),
                "pred_upper_90": y + conf["q90"],
            }
        )


def load_registry_model(model_root: str | Path | None, city_id: str, horizon_h: int) -> RegistryModel | None:
    """Load the champion for ``(city_id, horizon_h)`` if the registry folder has one."""
    if model_root is None:
        return None
    root = Path(model_root)
    folder = _model_subdir(root, city_id, horizon_h)
    if not (folder / "model.json").exists():
        return None
    rev_file = root / REVISION_FILE
    revision = rev_file.read_text(encoding="utf-8").strip() if rev_file.exists() else None
    return RegistryModel.load(folder, revision=revision)


def write_registry_index(model_root: str | Path) -> dict[str, Any]:
    """Write ``registry.json`` and a model card ``README.md`` describing every exported model."""
    root = Path(model_root)
    entries: dict[str, dict[str, Any]] = {}
    for meta_path in sorted(root.glob("*/h*/model.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cv = meta.get("cv", {})
        entries.setdefault(meta["city_id"], {})[str(meta["horizon_h"])] = {
            "path": meta_path.parent.relative_to(root).as_posix(),
            "champion": meta["champion"],
            "model_kind": meta["model_kind"],
            "cv_mae": cv.get(meta["champion"], {}).get("mae"),
            "raw_cams_cv_mae": cv.get("raw_cams", {}).get("mae"),
            "persistence_cv_mae": cv.get("persistence", {}).get("mae"),
            "interval_80_halfwidth": meta.get("conformal", {}).get("q80"),
            "n_train_rows": meta.get("n_train_rows"),
            "train_start_utc": meta.get("train_start_utc"),
            "train_end_utc": meta.get("train_end_utc"),
            "trained_at_utc": meta.get("trained_at_utc"),
            "target_source": meta.get("target_source"),
        }
    index = {"schema_version": SCHEMA_VERSION, "updated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(), "models": entries}
    (root / "registry.json").write_text(json.dumps(_json_safe(index), indent=2) + "\n", encoding="utf-8")
    (root / "README.md").write_text(_model_card(index), encoding="utf-8")
    return index


def _fmt(v: Any) -> str:
    return "–" if v is None else f"{float(v):.2f}"


def _model_card(index: dict[str, Any]) -> str:
    rows = []
    for city, by_h in index["models"].items():
        for h, e in sorted(by_h.items(), key=lambda kv: int(kv[0])):
            rows.append(
                f"| {city} | +{h}h | {DISPLAY_NAMES.get(e['champion'], e['champion'])} | {_fmt(e['cv_mae'])} "
                f"| {_fmt(e['raw_cams_cv_mae'])} | {_fmt(e['persistence_cv_mae'])} | ±{_fmt(e['interval_80_halfwidth'])} "
                f"| {e['n_train_rows']} | {str(e['train_start_utc'])[:10]} → {str(e['train_end_utc'])[:10]} |"
            )
    table = "\n".join(rows) or "| – | – | – | – | – | – | – | – | – |"
    kinds = {e["model_kind"] for by_h in index["models"].values() for e in by_h.values()}
    extra_tags = "".join(f"- {k}\n" for k in sorted(kinds & {"lightgbm", "ridge"}))
    return f"""---
license: mit
tags:
- air-quality
- pm2.5
- time-series-forecasting
- thailand
{extra_tags}---

# Thailand hourly PM2.5 forecast models

Champion models for forecasting the hourly PM2.5 measured by Thai Pollution Control
Department ground stations (city median) 6 and 24 hours ahead. Served every hour by the
GitHub Actions job in the source repository.

Each city/horizon folder holds `model.json` (features, cross-validation results,
calibrated interval widths, training window) and, for LightGBM, `model.lgb.txt` in
LightGBM's text format. **No pickle files**: nothing here executes code when loaded.

The champion is the lowest out-of-fold MAE among persistence, seasonal naive, raw CAMS,
ridge and two LightGBM variants (expanding-window CV with a gap equal to the horizon).

| City | Horizon | Champion | CV MAE (µg/m³) | Raw CAMS MAE | Persistence MAE | 80% band | Train rows | Training window |
|---|---|---|---|---|---|---|---|---|
{table}

Updated {index['updated_at_utc']}. Limits: short training history (weeks, not years); no
burning-season data unless stated by the training window; forecasts are a city-wide median,
not a street-level value; not an official advisory.
"""


# --------------------------------------------------------------------------- hub


def push_registry(
    model_root: str | Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str = "Update PM2.5 champion models",
) -> str:
    """Create the model repo if needed and upload the registry folder. Returns the commit URL."""
    root = Path(model_root)
    if not any(root.glob("*/h*/model.json")):
        # Pushing an empty folder would publish an index that lists no models.
        raise FileNotFoundError(f"No exported models under {root}; nothing to publish.")
    if not (root / "registry.json").exists():
        write_registry_index(root)
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.getenv("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(root),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=["registry.json", "README.md", "*/h*/model.json", "*/h*/model.lgb.txt"],
        ignore_patterns=[REVISION_FILE],
    )
    return str(getattr(info, "commit_url", info))


def pull_registry(
    repo_id: str,
    model_root: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> str:
    """Download the registry into ``model_root``; returns the commit sha that was fetched."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(model_root)
    root.mkdir(parents=True, exist_ok=True)
    tok = token or os.getenv("HF_TOKEN") or None
    sha = HfApi(token=tok).model_info(repo_id, revision=revision).sha
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=sha,
        local_dir=str(root),
        token=tok,
        allow_patterns=["registry.json", "README.md", "*/h*/model.json", "*/h*/model.lgb.txt"],
    )
    (root / REVISION_FILE).write_text(f"{sha}\n", encoding="utf-8")
    return str(sha)


# --------------------------------------------------------------------------- CLI


def _cmd_train(args: argparse.Namespace) -> int:
    from pm25_ops.config import active_city_ids

    for city in args.cities or active_city_ids():
        path = Path(args.data_dir) / f"{city}.parquet"
        if not path.exists() and args.skip_missing:
            # A newly added city with no history yet keeps serving the fallback.
            print(f"{city}: no dataset at {path}; skipped")
            continue
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Build it with `python -m pm25_ops.ingestion.stations build-dataset --city {city}`."
            )
        raw = pd.read_parquet(path)
        n_target = int(raw["pm2_5"].notna().sum()) if "pm2_5" in raw.columns else 0
        if n_target < args.min_target_hours:
            # Keep whatever model is already published for this city rather than train on too little.
            print(f"{city}: only {n_target} target hours (< {args.min_target_hours}); skipped")
            continue
        for h in args.horizons:
            result = train_champion(raw, city_id=city, horizon_h=int(h), n_splits=args.n_splits)
            folder = export_champion(result, args.model_dir)
            print(f"{city} +{h}h -> {result.champion} ({folder})")
    if not any(Path(args.model_dir).glob("*/h*/model.json")):
        print("No model trained or present; registry index not written.")
        return 0
    index = write_registry_index(args.model_dir)
    print(json.dumps(index["models"], indent=2))
    return 0


def _cmd_push(args: argparse.Namespace) -> int:
    write_registry_index(args.model_dir)
    print(push_registry(args.model_dir, args.repo_id, private=args.private))
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    print(pull_registry(args.repo_id, args.model_dir, revision=args.revision))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PM2.5 champion model registry (Hugging Face Hub).")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train and export champions from processed datasets.")
    train.add_argument(
        "--cities", nargs="+", default=None, help="Default: every city marked active in configs/cities.yaml."
    )
    train.add_argument("--horizons", nargs="+", type=int, default=[6, 24])
    train.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    train.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    train.add_argument("--n-splits", type=int, default=3)
    train.add_argument(
        "--min-target-hours",
        type=int,
        default=24 * 21,
        help="Skip a city with fewer hours of ground truth (default: 504 = 3 weeks).",
    )
    train.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip a city without a processed dataset instead of failing.",
    )
    train.set_defaults(func=_cmd_train)

    push = sub.add_parser("push", help="Upload the registry folder to a Hugging Face model repo.")
    push.add_argument("--repo-id", required=True)
    push.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    push.add_argument("--private", action="store_true")
    push.set_defaults(func=_cmd_push)

    pull = sub.add_parser("pull", help="Download the registry from a Hugging Face model repo.")
    pull.add_argument("--repo-id", required=True)
    pull.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    pull.add_argument("--revision", default=None)
    pull.set_defaults(func=_cmd_pull)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # one line per file per hourly run would flood the CI log
    except ImportError:
        pass
    args = parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ChampionResult",
    "RegistryModel",
    "export_champion",
    "load_registry_model",
    "pull_registry",
    "push_registry",
    "train_champion",
    "write_registry_index",
]
