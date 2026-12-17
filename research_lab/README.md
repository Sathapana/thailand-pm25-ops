# PM2.5 Research Lab (`research_lab/`)

พื้นที่ทดลองวิจัยโมเดลและฟีเจอร์สำหรับระบบพยากรณ์ค่าฝุ่น PM2.5 รายชั่วโมง (Bangkok & Chiang Mai) ที่แยกออกจากโค้ด Production (`src/pm25_ops/`) อย่างชัดเจน รองรับทั้ง **Google Colab + Google Drive** และการทำงานแบบ **Local Offline**

A self-contained experimentation sandbox isolated from production (`src/pm25_ops/`). Every candidate model or feature transform is evaluated on the **exact same expanding-window CV folds**, **exceedance thresholds (`37.5` & `75.1 µg/m³`)**, and **90% Split Conformal coverage** used in production.

---

## 1. Quickstart (เริ่มต้นใช้งาน)

### Option A — Google Colab (แนะนำ / Recommended)
1. เปิด Notebook ใน `research_lab/notebooks/`:
   - `00_colab_starter_benchmark.ipynb`: Auto-mount Google Drive, ซิงก์ dataset snapshot แบบ read-only จาก Hugging Face Hub, และรัน benchmark เทียบกับ Production Baselines ทั้งหมด
   - `01_optuna_tuning_resume.ipynb`: รัน Optuna hyperparameter tuning แบบ **disconnect-safe** (เก็บ SQLite study ไว้บน Google Drive กลับมาทำต่อได้ทันทีแม้ Colab ตัดการเชื่อมต่อ)
   - `02_gpu_multicity_and_dl.ipynb`: รันโมเดล Round-2 **GPU-accelerated** — Hybrid Stacking (`RidgeResidualHybridForecaster`), `persistence_delta` / `cams_residual` XGBoost CUDA, CatBoost GPU, PyTorch Residual MLP พร้อม chronological in-fold early stopping และ **Multi-City Pooled Training** พร้อมฟีเจอร์ระดับภูมิภาคข้ามเมือง (`add_causal_regional_features`) แบบ Zero Temporal Leakage
   - `03_7city_ablation_and_aci.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sathapana/thailand-pm25-ops/blob/main/research_lab/notebooks/03_7city_ablation_and_aci.ipynb): รัน **7-City Ablation Study & Adaptive Conformal Inference (ACI) Validation** ครบทุกจังหวัดในประเทศไทย แยกผลลัพธ์ของ Multi-City Pooling, Causal Regional Features, Ridge+LGBM Hybrid และ Persistence-Delta Boosters พร้อมเปรียบเทียบ 90% coverage ระหว่าง Split Conformal vs ACI และสร้างคำตัดสิน Go/No-Go อัตโนมัติ (`ablation_7city_verdict.json`)
   - `04_colab_train_and_publish.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sathapana/thailand-pm25-ops/blob/main/research_lab/notebooks/04_colab_train_and_publish.ipynb): โน้ตบุ๊ก **Train + Fine-Tune + Regression-Guard + Safe HF Model Hub Publish** ครบทั้ง 7 จังหวัด รองรับ `pooled_ridge_plus_regional`, `pooled_ridge_lgbm_hybrid`, การคาลิเบรต ACI, และการโหลดพารามิเตอร์ Optuna (`OPTUNA_PARAMS_JSON`) โดยมีเกราะความปลอดภัย 3 ชั้น: **`DRY_RUN = True` เป็นค่าเริ่มต้น**, แยก **`HF_WRITE_TOKEN`** ออกจาก Read-only `HF_TOKEN`, และ **Per-`(City, Horizon)` Regression Guard** (`ALLOW_REGRESSION = False`) ป้องกันไม่ให้โมเดลที่ CV MAE แย่กว่าเขียนทับแชมเปียนปัจจุบันบน `PM25_MODEL_REPO` พร้อมตรวจ Zero-Pickle และบันทึก Audit Log (`publish_report.json` / `publish_comparison.csv`) ลง Google Drive
   - `05_model_improvement_round4.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sathapana/thailand-pm25-ops/blob/main/research_lab/notebooks/05_model_improvement_round4.ipynb): **Round-4 Model Improvement** (CPU, ~5–10 นาที) แก้ผล `NO_GO` ของ `03` ที่โมเดล pooled ชนะแค่ 4/7 จังหวัด (แพ้ใน Hat Yai / Nan / Rayong) ทดสอบ `log1p` target สำหรับเมืองฝุ่นต่ำ, recency + target-city sample weights สำหรับ seasonal drift, และ **per-city stacked ensemble** ที่ fit น้ำหนักจาก fold ก่อนหน้าเท่านั้น (zero leakage) เทียบกับ **production champion จริง (best-of-8 จาก `train_champion`)** บน evaluation folds เดียวกัน พร้อม gate ใหม่ (win rate ≥ 70%, F1@37.5 ไม่ลดเกิน 0.02, ACI coverage ≥ 0.85), คำแนะนำรายเมือง และคำตัดสิน `improve_round4_verdict.json`
2. **Colab Pro GPU Runtime (สำหรับ `02_gpu_multicity_and_dl.ipynb` และ arm5/arm6 ใน `03_7city_ablation_and_aci.ipynb`):**
   - ไปที่ `Runtime → Change runtime type → Hardware accelerator: GPU (T4 / L4 / A100)` ก่อนรัน
   - **หมายเหตุเรื่อง PyTorch (`torch`):** Google Colab GPU runtime ติดตั้ง `torch` รุ่นที่รองรับ CUDA มาให้ล่วงหน้าแล้ว จึงไม่จำเป็นต้องติดตั้งซ้ำใน `requirements-colab.txt` (ส่วน `xgboost` และ `catboost` จะถูกติดตั้งอัตโนมัติจาก `requirements-colab.txt`)
   - เมื่อรันเสร็จและซิงก์ผลลง Google Drive แล้ว แนะนำให้ `Runtime → Disconnect and delete runtime` เพื่อประหยัด Colab Pro Compute Units
3. ตั้งค่า **Colab Secrets** (ไอคอนรูปกุญแจทางซ้ายใน Colab) ก่อนรัน:

| Secret Name | Required? | Description / คำอธิบาย |
|---|---|---|
| `HF_DATASET_REPO` | Optional (ใช้ synthetic fallback ได้ถ้าไม่ใส่) | ชื่อ Hugging Face Dataset repo เช่น `Sathapana/thailand-pm25-data` |
| `HF_TOKEN` | Optional (จำเป็นเฉพาะ private repo) | **Read-only** Hugging Face Access Token สำหรับดึง Dataset (`pull_history`) และดึง Baseline Champions — โน้ตบุ๊ก `00`–`03` ไม่เคย push กลับขึ้น Hub |
| `PM25_MODEL_REPO` *(fallback: `HF_MODEL_REPO`)* | Optional (จำเป็นเฉพาะ `04_colab_train_and_publish.ipynb`) | ชื่อ Hugging Face Model Hub repo เช่น `Sathapana/thailand-pm25-models` สำหรับดึง Baseline เพื่อทำ Regression Guard และเผยแพร่โมเดลใหม่ |
| `HF_WRITE_TOKEN` | Optional (จำเป็นเฉพาะ `04` เมื่อตั้ง `DRY_RUN = False`) | **Write** Hugging Face Access Token แยกต่างหากสำหรับ Publish โมเดลขึ้น `PM25_MODEL_REPO` เท่านั้น (fallback ไปยัง `HF_TOKEN` หากไม่ได้ตั้งแยก) |

### Option B — Local Developer Machine
```powershell
pip install -e ".[dev]"
pip install -r research_lab/requirements-colab.txt
pytest tests/test_research_lab.py -v
```

เมื่อรันแบบ Local (ไม่ใช่ Colab) `setup_workspace()` จะไม่พยายาม mount `/content/drive` แต่จะ fallback ไปใช้ `<local_root>/.drive_mock/pm25_research` (หรือโฟลเดอร์ที่ระบุใน env var `PM25_DRIVE_ROOT`) อัตโนมัติ

---

## 2. Google Drive Folder Layout (โครงสร้างโฟลเดอร์บน Google Drive)

เมื่อเรียก `paths = setup_workspace(drive_subdir="pm25_research")` ระบบจะสร้างโครงสร้างต่อไปนี้บน Google Drive (`/content/drive/MyDrive/pm25_research/`):

```text
MyDrive/pm25_research/
├── datasets/
│   ├── pm25_ops.duckdb        # Read-only snapshot ของ DuckDB history จาก HF Hub
│   └── snapshot_meta.json     # เก็บ repo_id, revision SHA, synced_at_utc สำหรับ cache hit
├── processed/
│   ├── bangkok.parquet        # ตารางรายชั่วโมงพร้อมฟีเจอร์ตั้งต้น (ครบทั้ง 7 จังหวัดเมื่อซิงก์ทั้งหมด)
│   └── chiang_mai.parquet
├── results/
│   ├── leaderboard.csv        # ตารางผล CV ของทุกการทดลอง (append อัตโนมัติ)
│   ├── ablation_7city_*.csv   # ตารางผล 7-City Ablation detail & summary พร้อม ACI coverage
│   ├── publish_comparison.csv # ตารางเทียบ CV MAE เก่า vs ใหม่ และผล Regression Guard จาก Notebook 04
│   └── *.png / *.json         # กราฟ diagnostic, best Optuna params, ablation_7city_verdict.json และ publish_report.json
├── optuna/
│   └── studies.db             # SQLite storage สำหรับ resume Optuna ข้าม session
└── mlruns/
    └── mlflow.db              # SQLite MLflow tracking store บน Drive
```

---

## 3. Reusable Python API (`research_lab/src_exp/`)

- `src_exp.drive_sync`:
  - `setup_workspace(drive_subdir="pm25_research", local_root=".", mount_drive=True) -> WorkspacePaths`
  - `sync_hf_dataset_snapshot(paths, hf_dataset_repo, hf_token=None, revision=None, force_refresh=False, cities=None) -> dict`
  - `sync_results_to_drive(paths) -> list[str]`
- `src_exp.eval_harness`:
  - `ExperimentSpec(name, model_factory=None, feature_fn=None, notes="")`
  - `load_city_dataset(processed_dir, city_id) -> pd.DataFrame`
  - `run_benchmark(df, city_id, horizon_h, experiments=(), include_production_baselines=True, include_conformal=True, paths=None, experiment_group="default") -> pd.DataFrame`
- `src_exp.features_exp`:
  - `add_experimental_features(df, horizon_h) -> pd.DataFrame` (strictly causal — zero future leakage)
- `src_exp.models_exp`:
  - `build_experimental_specs() -> list[ExperimentSpec]`
- `src_exp.gpu_models`:
  - `detect_gpu() -> dict` (`has_cuda`, `device_name`, `vram_gb`, `cuda_version`, `cpu_count`)
  - `XGBoostForecaster`, `CatBoostForecaster`, `PyTorchTimeSeriesForecaster` (GPU/CPU auto-detection; `direct`, `persistence_delta`, & `cams_residual` modes with chronological in-fold early stopping)
  - `RidgeResidualHybridForecaster` (Round-2 Hybrid Stacking: linear Ridge extrapolation + nonlinear residual GBDT correction)
  - `add_causal_regional_features(pooled_df) -> pd.DataFrame` (strictly causal leave-one-city-out regional mean/max, `regional_pm25_change_6h`, and Northern Basin 6h lags)
  - `build_gpu_experimental_specs(use_gpu=None, include_pytorch=True, include_hybrid=True, has_cams=True) -> list[ExperimentSpec]`
  - `build_multicity_pooled_dataset(processed_dir, cities=None, add_city_onehot=True, add_regional_features=True) -> pd.DataFrame`
  - `evaluate_multicity_pooled(pooled_df, target_city, horizon_h, experiments, include_conformal=True, paths=None, experiment_group="multicity_pooled_gpu") -> pd.DataFrame`
- `src_exp.ablation`:
  - `LightGBMDeltaForecaster(params=None, val_fraction=0.15, feature_cols=None)`: CPU-friendly persistence-delta LightGBM regressor with Huber loss and chronological 85/15 in-fold early stopping (zero optional GPU dependencies)
  - `compute_oof_aci_coverage_90(fold_true, fold_pred, alpha=0.10, gamma=0.05) -> dict[str, float]`: leak-free comparison of static `SplitConformalInterval` vs online `AdaptiveConformalInterval` (ACI) across expanding folds (`split_coverage_90`, `split_mean_width_90`, `aci_coverage_90`, `aci_mean_width_90`)
  - `run_7city_ablation(processed_dir, cities=None, horizons=(6, 24), use_gpu=None, include_gpu_delta=True, aci_gamma=0.05, paths=None, experiment_group="7city_ablation", n_splits=3) -> tuple[pd.DataFrame, pd.DataFrame]`: runs controlled ablation arms (`arm1` pooled Ridge no-regional -> `arm2` +regional -> `arm3` Ridge+LGBM hybrid -> `arm4` LGBM delta -> optional `arm5`/`arm6` XGB/CatBoost GPU delta) across all active Thai cities, returning `(detail_df, summary_df)` with `promotion_ready` gates and syncing `ablation_7city_detail.csv` / `ablation_7city_summary.csv` to Drive
- `src_exp.improve` (Round 4, `05_model_improvement_round4.ipynb`):
  - `WeightedPooledRidge(feature_cols, alpha=10.0, log_target=False, half_life_days=None, target_city=None, target_city_weight=1.0)`: pooled Ridge with optional `log1p` target + PM level features and recency × target-city sample weights; drops all-NaN columns (e.g. FIRMS without a key)
  - `LogRidgeLGBMHybrid(ridge_kwargs, lgbm_params=None)`: the weighted Ridge plus a LightGBM residual stage whose rounds and shrinkage come from a chronological inner tail
  - `fit_convex_weights(pred_matrix, y_true, shrinkage=0.2)` / `combine_history(...)`: NNLS convex ensemble fitted only on earlier folds' rows whose `target_time_utc` precedes the current fold (zero leakage)
  - `run_improvement_study(processed_dir, cities=None, horizons=(6, 24), n_splits=4, warmup_folds=1, ...) -> ImprovementResult` (`detail`, `summary`, `weights`, `recommendations`, `oof`, `skipped`): scores every arm against the exact production champion (best of the 8 `train_champion` candidates) on identical evaluation folds and writes `improve_*.csv` + `improve_oof.parquet` to Drive
  - `recommend_per_city(detail, oof, min_gain_mae=0.05, alpha=0.05, ...)`: adopts a per-city arm only when its gain is >= `min_gain_mae`, it beats production in every evaluation fold, a paired moving-block bootstrap (24 h or 2x horizon blocks) rejects "no improvement" at `alpha / n_arms` (Bonferroni), and F1@37.5 / ACI coverage stay within the guards; `best_arm` (naive pick) and `best_arm_blocked_by` show why a best-of-arms gain was rejected
  - `decide_verdict(summary, recommendations, horizons=..., synthetic=False)`: maps the study to `GO_PROMOTE` / `CONDITIONAL_GO` / `PER_CITY_ONLY` / `NO_GO` / `HOLD_SYNTHETIC_DATA`; naive best-of-arms gains alone never earn `PER_CITY_ONLY`; a bare win-rate pass that fails the fleet gate is listed in `fleet_rejected`
  - `summarize_improvement(detail, oof, min_gain_mae=0.05, alpha=0.05, ...)`: fleet-wide `promotion_ready` needs a >= 70% city win rate, a mean MAE gain >= `min_gain_mae`, a positive city-averaged gain in every fold, a paired block bootstrap of the city-averaged hourly loss difference with p < `alpha / (arms x horizons)`, and the F1@37.5 / ACI guards; `blocked_by` names every failed gate
  - `RidgeXGBBagHybrid` (`pooled_hybrid_xgb_bag` arm): recency-weighted pooled Ridge + XGBoost residual stage on CUDA (CPU fallback) that early-stops a 6-config grid on an inner tail and averages `xgb_bags` seeded boosters
  - `run_improvement_study(..., n_jobs=-1, use_gpu=None, include_xgb_bag=True)`: runs (city, horizon) pairs in parallel across CPU cores and trains the XGBoost arm on the GPU when one is found; `resolve_compute()` reports what will be used

---

## 4. Promotion Workflow Back to Production (`src/pm25_ops/`)

ห้ามนำโค้ดทดลองใน `research_lab/` ไปรันใน Production โดยตรง ให้ย้ายเฉพาะสิ่งที่ผ่านเกณฑ์ผ่าน Pull Request ตามลำดับนี้:

1. **Beats Production Champion**: ตรวจสอบใน `results/leaderboard.csv` ว่า `beats_prod_champion == True` (`delta_vs_prod_champion_mae < 0`) และ Exceedance F1 (`37.5` / `75.1 µg/m³`) ไม่ถดถอย
2. **Calibration Check**: ตรวจสอบ `conformal_coverage_90` ใกล้เคียงเป้าหมาย `~0.90` (`>= 0.85`)
3. **Strict Causality Audit**: ยืนยันว่าฟีเจอร์ใหม่ไม่ใช้ข้อมูลอนาคต (`> t`) โดยเพิ่ม unit test แบบ mutating future rows
4. **Golden Events Replay**: ทดสอบย้อนหลังผ่าน `pm25_ops.modeling.golden_events.evaluate_golden_events()` ทั้งเหตุการณ์ฝุ่นวิกฤตและ hard-negative washout/holiday
5. **Port via PR**: ย้ายฟีเจอร์ไปที่ `src/pm25_ops/features/pipeline.py` หรือพารามิเตอร์โมเดลไปที่ `src/pm25_ops/modeling/train.py` พร้อมรัน `pytest` และ `ruff check` ให้ผ่านทั้งหมด
