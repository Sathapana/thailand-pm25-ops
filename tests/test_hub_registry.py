"""Hugging Face model registry: champion selection, pickle-free export, serving, hub sync."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25_ops.features.pipeline import build_features, get_feature_columns, select_trainable_rows
from pm25_ops.modeling import hub_registry
from pm25_ops.modeling.hub_registry import (
    REVISION_FILE,
    ChampionResult,
    RegistryModel,
    export_champion,
    load_registry_model,
    pull_registry,
    push_registry,
    train_champion,
    write_registry_index,
)
from pm25_ops.modeling.train import (
    TARGET_COL,
    LightGBMForecaster,
    generate_synthetic_bangkok_data,
)
from pm25_ops.scoring.hourly_job import _predict_with_artifact_or_fallback


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return generate_synthetic_bangkok_data(n_hours=24 * 30, city_id="bangkok")


@pytest.fixture(scope="module")
def champion(raw: pd.DataFrame) -> ChampionResult:
    return train_champion(raw, city_id="bangkok", horizon_h=6, n_splits=3)


@pytest.fixture(scope="module")
def feats(raw: pd.DataFrame) -> pd.DataFrame:
    return select_trainable_rows(build_features(raw, horizon_h=6, include_target=True))


def test_champion_is_lowest_cv_mae_among_all_servable_candidates(champion: ChampionResult) -> None:
    meta = champion.metadata
    cv = meta["cv"]
    assert {"persistence", "seasonal_naive_24h", "raw_cams", "ridge", "lgbm_direct", "lgbm_cams_residual"} <= set(cv)
    assert meta["champion"] == min(cv, key=lambda n: cv[n]["mae"])
    assert meta["ranking"][0] == meta["champion"]
    assert 0 < meta["conformal"]["q80"] <= meta["conformal"]["q90"]
    assert meta["n_train_rows"] > 0 and meta["train_start_utc"] < meta["train_end_utc"]


def test_ridge_export_reproduces_pipeline_without_pickle(
    champion: ChampionResult, feats: pd.DataFrame, raw: pd.DataFrame, tmp_path: Path
) -> None:
    from pm25_ops.modeling.baselines import RidgeBaseline

    cols = get_feature_columns(feats, include_cams=True)
    ridge = RidgeBaseline(alpha=10.0, feature_cols=cols).fit(feats, feats[TARGET_COL])
    result = ChampionResult("bangkok", 6, "ridge", ridge, cols, dict(champion.metadata, champion="ridge"))
    folder = export_champion(result, tmp_path)
    model = RegistryModel.load(folder)

    probe = feats.copy()
    probe.iloc[::7, probe.columns.get_indexer([cols[0]])] = np.nan  # imputation path
    np.testing.assert_allclose(model.predict(probe), ridge.predict(probe), rtol=1e-9, atol=1e-9)
    assert not list(tmp_path.rglob("*.pkl")) and not list(tmp_path.rglob("*.pickle"))


def test_lightgbm_export_reproduces_model(champion: ChampionResult, feats: pd.DataFrame, tmp_path: Path) -> None:
    cols = get_feature_columns(feats, include_cams=True)
    lgbm = LightGBMForecaster(mode="cams_residual", feature_cols=cols).fit(feats, feats[TARGET_COL])
    result = ChampionResult("bangkok", 6, "lgbm_cams_residual", lgbm, cols, dict(champion.metadata, champion="lgbm_cams_residual"))
    folder = export_champion(result, tmp_path)
    assert (folder / "model.lgb.txt").read_text(encoding="utf-8").startswith("tree")
    model = RegistryModel.load(folder)
    np.testing.assert_allclose(model.predict(feats), lgbm.predict(feats), rtol=1e-9, atol=1e-9)
    assert model.metadata["target_mode"] == "cams_residual"


def test_column_champion_and_intervals(champion: ChampionResult, feats: pd.DataFrame, tmp_path: Path) -> None:
    from pm25_ops.modeling.baselines import PersistenceBaseline

    meta = dict(champion.metadata, champion="persistence", conformal={"q80": 2.0, "q90": 3.0, "n_calib": 10})
    folder = export_champion(ChampionResult("bangkok", 6, "persistence", PersistenceBaseline(), [], meta), tmp_path)
    model = RegistryModel.load(folder)
    np.testing.assert_allclose(model.predict(feats), feats["pm2_5_current"].clip(lower=0))
    bands = model.intervals(np.array([1.0, 10.0]))
    assert bands["pred_lower_80"].tolist() == [0.0, 8.0]  # clipped at zero
    assert bands["pred_upper_90"].tolist() == [4.0, 13.0]


def test_missing_required_vs_optional_columns(champion: ChampionResult, feats: pd.DataFrame, tmp_path: Path) -> None:
    model = RegistryModel.load(export_champion(champion, tmp_path))
    required = model.metadata["required_columns"]
    if model.metadata["model_kind"] != "column":
        assert set(required) <= set(model.metadata["feature_columns"])
    with pytest.raises(KeyError):
        model.predict(feats.drop(columns=[required[0]]))


def test_registry_index_and_model_card(champion: ChampionResult, tmp_path: Path) -> None:
    export_champion(champion, tmp_path)
    index = write_registry_index(tmp_path)
    entry = index["models"]["bangkok"]["6"]
    assert entry["champion"] == champion.champion
    assert entry["path"] == "bangkok/h6"
    card = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "No pickle files" in card and "| bangkok | +6h |" in card
    assert json.loads((tmp_path / "registry.json").read_text(encoding="utf-8"))["schema_version"] == 1


def test_hourly_scoring_uses_registry_and_falls_back_per_row(champion: ChampionResult, feats: pd.DataFrame, tmp_path: Path) -> None:
    export_champion(champion, tmp_path)
    (tmp_path / REVISION_FILE).write_text("abcdef1234567\n", encoding="utf-8")
    serving = feats.drop(columns=[TARGET_COL]).copy()

    preds, name, intervals = _predict_with_artifact_or_fallback(serving, city_id="bangkok", horizon_h=6, model_dir=tmp_path)
    assert name.startswith(f"{champion.champion}@") and name.endswith("+abcdef1")
    assert preds.notna().all() and (preds >= 0).all()
    assert (intervals["pred_lower_80"] <= preds).all() and (preds <= intervals["pred_upper_80"]).all()

    # A city/horizon without a registry model keeps the fallback.
    _, name_other, iv_other = _predict_with_artifact_or_fallback(serving, city_id="chiang_mai", horizon_h=6, model_dir=tmp_path)
    assert name_other == "cams_persistence_fallback" and iv_other is None

    # Missing a required column -> fallback, never a crash.
    fallback_inputs = {"pm2_5_current", "cams_pm2_5_forecast", "pm2_5_roll_mean_24h"}
    required = next(
        c for c in RegistryModel.load(tmp_path / "bangkok" / "h6").metadata["required_columns"]
        if c not in fallback_inputs
    )
    _, name_missing, _ = _predict_with_artifact_or_fallback(
        serving.drop(columns=[required]), city_id="bangkok", horizon_h=6, model_dir=tmp_path
    )
    assert name_missing == "cams_persistence_fallback"


def test_unscorable_rows_get_fallback_values(champion: ChampionResult, feats: pd.DataFrame, tmp_path: Path) -> None:
    cols = get_feature_columns(feats, include_cams=True)
    lgbm = LightGBMForecaster(mode="cams_residual", feature_cols=cols).fit(feats, feats[TARGET_COL])
    export_champion(ChampionResult("bangkok", 6, "lgbm_cams_residual", lgbm, cols, dict(champion.metadata, champion="lgbm_cams_residual")), tmp_path)
    serving = feats.drop(columns=[TARGET_COL]).copy()
    serving.loc[serving.index[:5], "cams_pm2_5_forecast"] = np.nan  # residual model cannot score these
    preds, name, _ = _predict_with_artifact_or_fallback(serving, city_id="bangkok", horizon_h=6, model_dir=tmp_path)
    assert name.startswith("lgbm_cams_residual@")
    assert preds.notna().all()


def test_push_and_pull_use_only_registry_files(champion: ChampionResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    export_champion(champion, src)
    (src / REVISION_FILE).write_text("local\n", encoding="utf-8")
    calls: dict[str, dict] = {}

    class FakeApi:
        def __init__(self, token=None):
            calls["token"] = {"token": token}

        def create_repo(self, **kw):
            calls["create_repo"] = kw

        def upload_folder(self, **kw):
            calls["upload_folder"] = kw
            return type("Info", (), {"commit_url": "https://huggingface.co/u/r/commit/123"})()

        def model_info(self, repo_id, revision=None):
            return type("Info", (), {"sha": "f00dbabe" * 5})()

    def fake_snapshot_download(**kw):
        calls["snapshot_download"] = kw
        dest = Path(kw["local_dir"]) / "bangkok" / "h6"
        dest.mkdir(parents=True, exist_ok=True)
        for f in (src / "bangkok" / "h6").iterdir():
            (dest / f.name).write_bytes(f.read_bytes())
        return kw["local_dir"]

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = FakeApi  # type: ignore[attr-defined]
    fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    url = push_registry(src, "u/r")
    assert url.endswith("/commit/123")
    assert calls["create_repo"] == {"repo_id": "u/r", "repo_type": "model", "private": False, "exist_ok": True}
    up = calls["upload_folder"]
    assert REVISION_FILE in up["ignore_patterns"] and not any(p.endswith(".pkl") for p in up["allow_patterns"])
    assert (src / "registry.json").exists()  # index written before upload

    dest = tmp_path / "dest"
    sha = pull_registry("u/r", dest)
    assert sha == "f00dbabe" * 5
    assert calls["snapshot_download"]["revision"] == sha  # pinned to the sha that was reported
    model = load_registry_model(dest, "bangkok", 6)
    assert model is not None and model.revision == sha


def test_cli_train_writes_registry(raw: pd.DataFrame, tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    raw.to_parquet(data_dir / "bangkok.parquet", index=False)
    rc = hub_registry.main(["train", "--cities", "bangkok", "--horizons", "6", "--data-dir", str(data_dir), "--model-dir", str(tmp_path / "models")])
    assert rc == 0
    assert (tmp_path / "models" / "bangkok" / "h6" / "model.json").exists()
    assert (tmp_path / "models" / "registry.json").exists()


def test_cli_train_skips_city_with_too_little_ground_truth(raw: pd.DataFrame, tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    raw.head(24 * 5).to_parquet(data_dir / "bangkok.parquet", index=False)
    rc = hub_registry.main(["train", "--cities", "bangkok", "--horizons", "6", "--data-dir", str(data_dir), "--model-dir", str(tmp_path / "models")])
    assert rc == 0
    assert not (tmp_path / "models" / "bangkok").exists()  # the published model stays in place
    with pytest.raises(FileNotFoundError):
        hub_registry.push_registry(tmp_path / "models", "u/models")  # never publish an empty index


def test_cli_train_defaults_to_active_cities_and_skips_missing(raw: pd.DataFrame, tmp_path: Path, capsys) -> None:
    """The weekly retraining trains every active city; a new one without history is skipped."""
    from pm25_ops.config import active_city_ids

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    raw.to_parquet(data_dir / "bangkok.parquet", index=False)
    args = ["train", "--horizons", "6", "--data-dir", str(data_dir), "--model-dir", str(tmp_path / "models")]
    with pytest.raises(FileNotFoundError):
        hub_registry.main(args)  # without the flag a missing dataset is a mistake
    assert hub_registry.main([*args, "--skip-missing"]) == 0
    assert (tmp_path / "models" / "bangkok" / "h6" / "model.json").exists()
    out = capsys.readouterr().out
    for city in active_city_ids():
        if city != "bangkok":
            assert f"{city}: no dataset" in out


def test_cli_train_works_without_huggingface_hub(
    raw: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline `train` CLI must not fail when optional `huggingface_hub` is absent."""
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", None)

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    raw.to_parquet(data_dir / "bangkok.parquet", index=False)
    model_dir = tmp_path / "models"
    rc = hub_registry.main(
        [
            "train",
            "--cities",
            "bangkok",
            "--horizons",
            "6",
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(model_dir),
        ]
    )
    assert rc == 0
    assert (model_dir / "bangkok" / "h6" / "model.json").exists()
