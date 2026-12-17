"""Experimental PM2.5 research package (sandboxed from ``src/pm25_ops``)."""

from .ablation import (
    LightGBMDeltaForecaster,
    compute_oof_aci_coverage_90,
    run_7city_ablation,
)
from .drive_sync import (
    WorkspacePaths,
    is_colab,
    setup_workspace,
    sync_hf_dataset_snapshot,
    sync_results_to_drive,
)
from .eval_harness import ExperimentSpec, load_city_dataset, run_benchmark
from .features_exp import add_experimental_features
from .gpu_models import (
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
from .improve import ImprovementResult, run_improvement_study
from .models_exp import build_experimental_specs

__all__ = [
    "CatBoostForecaster",
    "ExperimentSpec",
    "ImprovementResult",
    "LightGBMDeltaForecaster",
    "PyTorchTimeSeriesForecaster",
    "RidgeResidualHybridForecaster",
    "WorkspacePaths",
    "XGBoostForecaster",
    "add_causal_regional_features",
    "add_experimental_features",
    "build_experimental_specs",
    "build_gpu_experimental_specs",
    "build_multicity_pooled_dataset",
    "compute_oof_aci_coverage_90",
    "detect_gpu",
    "evaluate_multicity_pooled",
    "is_colab",
    "load_city_dataset",
    "run_7city_ablation",
    "run_benchmark",
    "run_improvement_study",
    "setup_workspace",
    "sync_hf_dataset_snapshot",
    "sync_results_to_drive",
]
