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
from pm25_ops.features.regional import REGIONAL_FEATURE_COLUMNS, add_causal_regional_features
from pm25_ops.modeling import hub_registry
from pm25_ops.modeling.explain import explain_registry_model
from pm25_ops.modeling.hub_registry import (
    DISPLAY_NAMES,
    OPTIONAL_FEATURE_COLUMNS,
    REVISION_FILE,
    ChampionResult,
    RegistryModel,
    export_champion,
    load_registry_index,
    load_registry_model,
    pull_registry,
    push_registry,
    train_champion,
    write_registry_index,
)
from pm25_ops.modeling.hybrid import RidgeLGBMHybridForecaster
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


def test_optional_features_and_display_names_include_regional_and_pooled() -> None:
    assert set(REGIONAL_FEATURE_COLUMNS) <= set(OPTIONAL_FEATURE_COLUMNS)
    assert DISPLAY_NAMES["pooled_ridge_plus_regional"] == "Pooled Ridge (+ regional)"
    assert DISPLAY_NAMES["pooled_ridge_lgbm_hybrid"] == "Pooled Ridge + LightGBM hybrid"


def test_conformal_aci_metadata_and_online_halfwidth_adaptation(
    champion: ChampionResult, tmp_path: Path
) -> None:
    conf = champion.metadata["conformal"]
    assert conf["method"] in {"aci", "split"}
    assert 0 < conf["split_q80"] <= conf["split_q90"]
    assert 0 < conf["q80"] <= conf["q90"]
    aci = conf["aci"]
    assert aci["enabled"] is True
    assert aci["gamma"] == pytest.approx(0.05)
    assert 0.0 < aci["alpha_t_80"] < 1.0
    assert 0.0 < aci["alpha_t_90"] < 1.0
    assert 0.0 < aci["q80"] <= aci["q90"]
    assert 0.0 <= aci["oof_split_coverage_90"] <= 1.0
    assert 0.0 <= aci["oof_aci_coverage_90"] <= 1.0
    assert 1 <= len(aci["cal_residuals"]) <= 168

    model = RegistryModel.load(export_champion(champion, tmp_path))
    static_q80, static_q90 = model.effective_interval_halfwidths()
    assert static_q80 == pytest.approx(conf["q80"])
    assert static_q90 == pytest.approx(conf["q90"])
    # Non-finite reconciled pairs fall back cleanly to static half-widths.
    assert model.effective_interval_halfwidths([np.nan, np.nan], [10.0, 20.0]) == (
        static_q80,
        static_q90,
    )

    # Inject a sudden haze-shock regime with large residuals -> ACI widens intervals online.
    n_shock = 40
    recent_pred = np.full(n_shock, 25.0)
    recent_true = np.full(n_shock, 25.0 + max(40.0, static_q90 * 4.0))
    adapted_q80, adapted_q90 = model.effective_interval_halfwidths(
        recent_true=recent_true, recent_pred=recent_pred
    )
    assert adapted_q80 > static_q80
    assert adapted_q90 > static_q90
    assert adapted_q80 <= adapted_q90

    bands_online = model.intervals(
        np.array([25.0]), recent_true=recent_true, recent_pred=recent_pred
    )
    assert bands_online["pred_upper_90"].iloc[0] == pytest.approx(25.0 + adapted_q90)
    assert bands_online["pred_upper_80"].iloc[0] == pytest.approx(25.0 + adapted_q80)

    # Legacy model.json without an "aci" block falls back cleanly to static half-widths.
    legacy_meta = dict(model.metadata, conformal={"q80": 4.0, "q90": 6.5, "n_calib": 50})
    legacy_model = RegistryModel(legacy_meta, booster=model.booster)
    assert legacy_model.effective_interval_halfwidths(recent_true, recent_pred) == (4.0, 6.5)


def _make_multicity_tournament_data(n_hours: int = 24 * 25) -> pd.DataFrame:
    """Build 3-city synthetic panel where chiang_mai benefits from regional pooling while hat_yai does not."""
    rng = np.random.default_rng(123)
    cm = generate_synthetic_bangkok_data(n_hours=n_hours, seed=101, city_id="chiang_mai")
    cr = generate_synthetic_bangkok_data(n_hours=n_hours, seed=202, city_id="chiang_rai")
    hy = generate_synthetic_bangkok_data(n_hours=n_hours, seed=303, city_id="hat_yai")

    # Shared northern plume: chiang_rai leads chiang_mai by 6 hours with a strong clean signal,
    # while local chiang_mai CAMS misses the plume -> pooled + regional wins for chiang_mai.
    plume = np.clip(
        45.0
        + 35.0 * np.sin(2.0 * np.pi * np.arange(n_hours) / 53.0)
        + 25.0 * np.cos(2.0 * np.pi * np.arange(n_hours) / 19.0),
        10.0,
        130.0,
    )
    cr["pm2_5"] = plume + rng.normal(0.0, 0.8, n_hours)
    cm_pm = np.empty(n_hours, dtype=float)
    cm_pm[:6] = 25.0
    cm_pm[6:] = np.clip(0.95 * cr["pm2_5"].to_numpy()[:-6] + rng.normal(0.0, 0.8, n_hours - 6), 5.0, 150.0)
    cm["pm2_5"] = cm_pm
    cm["cams_pm2_5_forecast"] = np.clip(35.0 + rng.normal(0.0, 14.0, n_hours), 5.0, 120.0)

    # Hat Yai: independent southern coastal city where local CAMS tracks truth tightly (MAE ~0.5)
    # and shares zero correlation with the northern plume -> single-city champion wins easily.
    hy_pm = np.clip(16.0 + 4.0 * np.sin(2.0 * np.pi * np.arange(n_hours) / 24.0) + rng.normal(0.0, 1.5, n_hours), 4.0, 40.0)
    hy["pm2_5"] = hy_pm
    hy_future = pd.Series(hy_pm).shift(-6).ffill().to_numpy()
    hy["cams_pm2_5_forecast"] = np.clip(hy_future + rng.normal(0.0, 0.35, n_hours), 4.0, 40.0)

    return pd.concat([cm, cr, hy], ignore_index=True)


def test_pooled_tournament_wins_when_regional_helps_and_preserves_single_city_winner() -> None:
    import warnings

    panel = _make_multicity_tournament_data(n_hours=24 * 25)
    cm_raw = panel[panel["city_id"] == "chiang_mai"].reset_index(drop=True)
    hy_raw = panel[panel["city_id"] == "hat_yai"].reset_index(drop=True)
    fast_lgbm = {"n_estimators": 30, "num_leaves": 15, "min_child_samples": 10}

    cm_res = train_champion(
        cm_raw,
        city_id="chiang_mai",
        horizon_h=6,
        n_splits=3,
        lgbm_params=fast_lgbm,
        pooled_raw_df=panel,
    )
    assert {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"} <= set(cm_res.metadata["cv"])
    assert cm_res.champion in {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"}
    assert cm_res.metadata["training_regime"] == "multicity_pooled"
    assert cm_res.metadata["pooled_cities"] == ["chiang_mai", "chiang_rai", "hat_yai"]
    assert cm_res.metadata["cv"][cm_res.champion]["mae"] < cm_res.metadata["cv"]["ridge"]["mae"]

    hy_res = train_champion(
        hy_raw,
        city_id="hat_yai",
        horizon_h=6,
        n_splits=3,
        lgbm_params=fast_lgbm,
        pooled_raw_df=panel,
    )
    assert {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"} <= set(hy_res.metadata["cv"])
    assert hy_res.champion not in {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"}
    assert hy_res.metadata["training_regime"] == "single_city"
    assert "pooled_cities" not in hy_res.metadata

    # Pooling 2 non-northern cities (north_basin_* all-NaN) must emit zero sklearn imputer warnings.
    bkk = generate_synthetic_bangkok_data(n_hours=24 * 20, seed=55, city_id="bangkok")
    hy_short = generate_synthetic_bangkok_data(n_hours=24 * 20, seed=66, city_id="hat_yai")
    two_south = pd.concat([bkk, hy_short], ignore_index=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        res_south = train_champion(
            bkk,
            city_id="bangkok",
            horizon_h=6,
            n_splits=2,
            lgbm_params=fast_lgbm,
            pooled_raw_df=two_south,
        )
    imputer_warnings = [
        w for w in caught if "Skipping features without any observed values" in str(w.message)
    ]
    assert not imputer_warnings, f"Unexpected imputer warnings: {imputer_warnings}"
    assert "pooled_ridge_plus_regional" in res_south.metadata["cv"]


def test_pooled_ridge_and_hybrid_export_load_city_injection_and_explain_parity(
    champion: ChampionResult, tmp_path: Path
) -> None:
    from pm25_ops.modeling.baselines import RidgeBaseline

    panel = _make_multicity_tournament_data(n_hours=24 * 20)
    reg_panel = add_causal_regional_features(panel)
    parts = [
        select_trainable_rows(build_features(grp, horizon_h=6, include_target=True))
        for _, grp in reg_panel.groupby("city_id", sort=True)
    ]
    pooled_feats = pd.concat(parts, ignore_index=True)
    cities = sorted(pooled_feats["city_id"].unique().tolist())
    for cid in cities:
        pooled_feats[f"city_is_{cid}"] = (pooled_feats["city_id"] == cid).astype(float)

    base_cols = get_feature_columns(pooled_feats, include_cams=True)
    pooled_cols = [*base_cols, *REGIONAL_FEATURE_COLUMNS, *(f"city_is_{c}" for c in cities)]

    # 1. Pooled Ridge (+ regional) round-trip + city_is_* auto-injection + optional regional drop
    ridge = RidgeBaseline(alpha=10.0, feature_cols=pooled_cols).fit(
        pooled_feats, pooled_feats[TARGET_COL]
    )
    ridge_res = ChampionResult(
        "chiang_mai",
        6,
        "pooled_ridge_plus_regional",
        ridge,
        pooled_cols,
        dict(champion.metadata, city_id="chiang_mai", champion="pooled_ridge_plus_regional"),
    )
    ridge_dir = export_champion(ridge_res, tmp_path / "ridge_reg")
    assert not list((tmp_path / "ridge_reg").rglob("*.pkl"))
    ridge_loaded = RegistryModel.load(ridge_dir)
    assert ridge_loaded.metadata["model_kind"] == "ridge"
    assert not any(c.startswith("city_is_") for c in ridge_loaded.metadata["required_columns"])
    assert not (set(REGIONAL_FEATURE_COLUMNS) & set(ridge_loaded.metadata["required_columns"]))

    cm_probe = pooled_feats[pooled_feats["city_id"] == "chiang_mai"].tail(20).copy()
    cm_no_city_is = cm_probe.drop(columns=[f"city_is_{c}" for c in cities] + ["city_id"])
    np.testing.assert_allclose(
        ridge_loaded.predict(cm_probe), ridge.predict(cm_probe), rtol=1e-9, atol=1e-9
    )
    # Serving without city_is_* or city_id auto-fills from metadata["city_id"] identically!
    np.testing.assert_allclose(
        ridge_loaded.predict(cm_no_city_is), ridge.predict(cm_probe), rtol=1e-9, atol=1e-9
    )
    # Serving without optional regional columns succeeds cleanly (NaN imputed by Ridge).
    cm_no_reg = cm_no_city_is.drop(columns=list(REGIONAL_FEATURE_COLUMNS))
    assert np.isfinite(ridge_loaded.predict(cm_no_reg)).all()

    expl_r = explain_registry_model(ridge_loaded, ridge_loaded._prepare_frame(cm_no_city_is))
    per_r = expl_r.groupby("row").agg(base=("base_value", "first"), contrib=("contribution", "sum"))
    np.testing.assert_allclose(
        per_r["base"] + per_r["contrib"], ridge_loaded.predict(cm_no_city_is), rtol=1e-7, atol=1e-7
    )

    # 2. Pooled Ridge + LightGBM Hybrid (with residual booster) round-trip + explain exact additivity
    rng = np.random.default_rng(9)
    y_nl = np.clip(
        pooled_feats[TARGET_COL].to_numpy(dtype=float)
        + np.where(
            pooled_feats["pm2_5_current"].to_numpy(dtype=float)
            > pooled_feats["pm2_5_current"].median(),
            14.0,
            -7.0,
        )
        + rng.normal(0.0, 0.25, len(pooled_feats)),
        1.0,
        None,
    )
    hybrid = RidgeLGBMHybridForecaster(
        ridge_alpha=10.0,
        lgbm_params={"n_estimators": 45, "min_child_samples": 10},
        val_fraction=0.2,
        feature_cols=pooled_cols,
    ).fit(pooled_feats, y_nl)
    assert hybrid.shrinkage_weight_ > 0.0 and hybrid.residual_model_ is not None

    hyb_res = ChampionResult(
        "chiang_mai",
        6,
        "pooled_ridge_lgbm_hybrid",
        hybrid,
        list(hybrid.kept_feature_cols_),
        dict(champion.metadata, city_id="chiang_mai", champion="pooled_ridge_lgbm_hybrid"),
    )
    hyb_dir = export_champion(hyb_res, tmp_path / "hyb_reg")
    assert (hyb_dir / "model.lgb.txt").exists()
    assert not list((tmp_path / "hyb_reg").rglob("*.pkl"))

    hyb_loaded = RegistryModel.load(hyb_dir)
    assert hyb_loaded.metadata["model_kind"] == "ridge_lgbm_hybrid"
    assert hyb_loaded.metadata["hybrid"]["has_residual_booster"] is True
    assert not any(c.startswith("city_is_") for c in hyb_loaded.metadata["required_columns"])
    assert not (set(REGIONAL_FEATURE_COLUMNS) & set(hyb_loaded.metadata["required_columns"]))

    np.testing.assert_allclose(
        hyb_loaded.predict(cm_probe), hybrid.predict(cm_probe), rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        hyb_loaded.predict(cm_no_city_is), hybrid.predict(cm_probe), rtol=1e-9, atol=1e-9
    )
    assert np.isfinite(hyb_loaded.predict(cm_no_reg)).all()

    expl_h = explain_registry_model(hyb_loaded, hyb_loaded._prepare_frame(cm_no_city_is))
    per_h = expl_h.groupby("row").agg(
        base=("base_value", "first"), contrib=("contribution", "sum"), y=("y_pred", "first")
    )
    np.testing.assert_allclose(
        per_h["base"] + per_h["contrib"], hyb_loaded.predict(cm_no_city_is), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(per_h["y"], hyb_loaded.predict(cm_no_city_is), rtol=1e-6, atol=1e-6)

    # 3. Hybrid when shrinkage_weight == 0 (no residual booster file written)
    hybrid.shrinkage_weight_ = 0.0
    hybrid.residual_model_ = None
    zero_dir = export_champion(hyb_res, tmp_path / "hyb_zero")
    assert not (zero_dir / "model.lgb.txt").exists()
    zero_loaded = RegistryModel.load(zero_dir)
    assert zero_loaded.booster is None
    assert zero_loaded.metadata["hybrid"]["has_residual_booster"] is False
    np.testing.assert_allclose(
        zero_loaded.predict(cm_no_city_is), hybrid.predict(cm_probe), rtol=1e-9, atol=1e-9
    )


def test_cli_train_loads_pooled_data_and_respects_no_pooled(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    bkk = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=11, city_id="bangkok")
    cm = generate_synthetic_bangkok_data(n_hours=24 * 25, seed=22, city_id="chiang_mai")
    bkk.to_parquet(data_dir / "bangkok.parquet", index=False)
    cm.to_parquet(data_dir / "chiang_mai.parquet", index=False)

    pooled_dir = tmp_path / "models_pooled"
    rc = hub_registry.main(
        [
            "train",
            "--cities",
            "bangkok",
            "--horizons",
            "6",
            "--n-splits",
            "2",
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(pooled_dir),
        ]
    )
    assert rc == 0
    meta_pooled = json.loads((pooled_dir / "bangkok" / "h6" / "model.json").read_text(encoding="utf-8"))
    assert {"pooled_ridge_plus_regional", "pooled_ridge_lgbm_hybrid"} <= set(meta_pooled["cv"])
    idx = load_registry_index(pooled_dir)
    assert idx is not None and "bangkok" in idx["models"]

    single_dir = tmp_path / "models_single"
    rc2 = hub_registry.main(
        [
            "train",
            "--cities",
            "bangkok",
            "--horizons",
            "6",
            "--n-splits",
            "2",
            "--no-pooled",
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(single_dir),
        ]
    )
    assert rc2 == 0
    meta_single = json.loads((single_dir / "bangkok" / "h6" / "model.json").read_text(encoding="utf-8"))
    assert "pooled_ridge_plus_regional" not in meta_single["cv"]
    assert "pooled_ridge_lgbm_hybrid" not in meta_single["cv"]
