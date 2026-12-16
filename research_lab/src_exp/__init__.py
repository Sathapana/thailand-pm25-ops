"""Experimental PM2.5 research package (sandboxed from ``src/pm25_ops``)."""

from .drive_sync import (
    WorkspacePaths,
    is_colab,
    setup_workspace,
    sync_hf_dataset_snapshot,
    sync_results_to_drive,
)
from .eval_harness import ExperimentSpec, load_city_dataset, run_benchmark
from .features_exp import add_experimental_features
from .models_exp import build_experimental_specs

__all__ = [
    "ExperimentSpec",
    "WorkspacePaths",
    "add_experimental_features",
    "build_experimental_specs",
    "is_colab",
    "load_city_dataset",
    "run_benchmark",
    "setup_workspace",
    "sync_hf_dataset_snapshot",
    "sync_results_to_drive",
]
