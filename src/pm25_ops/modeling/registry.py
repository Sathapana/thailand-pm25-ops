"""MLflow Model Registry lifecycle manager with Champion/Challenger aliases and rollback.

Uses an MLflow SQLite backend (``sqlite:///<dir>/mlflow.db``) whenever
``tracking_uri`` is given as a local filesystem path.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from mlflow.exceptions import MlflowException  # type: ignore[import-untyped]
from mlflow.tracking import MlflowClient  # type: ignore[import-untyped]

ALIAS_CHAMPION = "Champion"
ALIAS_CHALLENGER = "Challenger"
ALIAS_PREVIOUS_CHAMPION = "PreviousChampion"


def resolve_tracking_uri(tracking_uri: str) -> str:
    """Resolve a local path to an MLflow SQLite URI, or return an explicit URI unchanged."""
    if "://" in tracking_uri:
        return tracking_uri
    store_dir = Path(tracking_uri).resolve()
    store_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(store_dir / 'mlflow.db').as_posix()}"


class ModelRegistryManager:
    """Manage Challenger registration, gated Champion promotion, and alias rollback."""

    def __init__(self, tracking_uri: str = "./mlruns") -> None:
        self.raw_tracking_uri = tracking_uri
        self.tracking_uri = resolve_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def _ensure_registered_model(self, model_name: str) -> None:
        try:
            self.client.get_registered_model(model_name)
        except MlflowException:
            self.client.create_registered_model(model_name)

    def get_alias_version(self, model_name: str, alias: str) -> str | None:
        """Return the version string assigned to ``alias``, or ``None`` if unset."""
        try:
            mv = self.client.get_model_version_by_alias(model_name, alias)
            return str(mv.version)
        except MlflowException:
            return None

    def get_alias_metrics(self, model_name: str, alias: str) -> dict[str, float] | None:
        """Return the MLflow run metrics for the model version under ``alias``."""
        try:
            mv = self.client.get_model_version_by_alias(model_name, alias)
        except MlflowException:
            return None
        if not mv.run_id:
            return None
        try:
            run = self.client.get_run(mv.run_id)
            return {k: float(v) for k, v in run.data.metrics.items()}
        except MlflowException:
            return None

    def register_challenger(
        self,
        run_id: str,
        model_name: str,
        artifact_path: str = "model",
    ) -> str:
        """Register a run's model artifact as a new version and set the ``Challenger`` alias."""
        self._ensure_registered_model(model_name)
        source_uri = f"runs:/{run_id}/{artifact_path.lstrip('/')}"
        mv = self.client.create_model_version(
            name=model_name,
            source=source_uri,
            run_id=run_id,
        )
        version = str(mv.version)
        self.client.set_registered_model_alias(model_name, ALIAS_CHALLENGER, version)
        return version

    def evaluate_and_promote(
        self,
        model_name: str,
        challenger_version: str,
        challenger_metrics: dict[str, Any],
        champion_metrics: dict[str, Any] | None = None,
        golden_events_passed: bool = True,
    ) -> dict[str, Any]:
        """Promote ``challenger_version`` to ``Champion`` only if all promotion gates pass.

        Gates:
          1. ``golden_events_passed`` is ``True``.
          2. ``challenger_metrics["ss_cams"]`` is finite and strictly ``> 0``.
          3. ``champion_metrics is None`` OR
             ``challenger_metrics["mae"] <= champion_metrics["mae"] * 1.01``.

        When promoted, any existing ``Champion`` version is preserved under the
        ``PreviousChampion`` alias so ``rollback_to_previous_champion`` can restore it.
        """
        challenger_ver = str(challenger_version)
        current_champion = self.get_alias_version(model_name, ALIAS_CHAMPION)
        current_previous = self.get_alias_version(model_name, ALIAS_PREVIOUS_CHAMPION)

        def _reject(reason: str) -> dict[str, Any]:
            return {
                "promoted": False,
                "model_name": model_name,
                "challenger_version": challenger_ver,
                "champion_version": current_champion,
                "previous_champion_version": current_previous,
                "reason": reason,
            }

        if not golden_events_passed:
            return _reject("golden_events_gate_failed")

        ss_cams = challenger_metrics.get("ss_cams")
        if ss_cams is None or not math.isfinite(float(ss_cams)) or float(ss_cams) <= 0.0:
            return _reject(f"ss_cams_gate_failed (ss_cams={ss_cams!r})")

        challenger_mae = challenger_metrics.get("mae")
        if challenger_mae is None or not math.isfinite(float(challenger_mae)):
            return _reject(f"invalid_challenger_mae (mae={challenger_mae!r})")

        if champion_metrics is not None:
            champ_mae = champion_metrics.get("mae")
            if champ_mae is not None and math.isfinite(float(champ_mae)):
                max_allowed_mae = float(champ_mae) * 1.01
                if float(challenger_mae) > max_allowed_mae:
                    return _reject(
                        f"mae_degradation_gate_failed "
                        f"(challenger_mae={float(challenger_mae):.4f} > "
                        f"champion_mae*1.01={max_allowed_mae:.4f})"
                    )

        previous_version = current_previous
        if current_champion is not None and current_champion != challenger_ver:
            self.client.set_registered_model_alias(
                model_name, ALIAS_PREVIOUS_CHAMPION, current_champion
            )
            previous_version = current_champion

        self.client.set_registered_model_alias(model_name, ALIAS_CHAMPION, challenger_ver)
        return {
            "promoted": True,
            "model_name": model_name,
            "challenger_version": challenger_ver,
            "champion_version": challenger_ver,
            "previous_champion_version": previous_version,
            "reason": "promoted_all_gates_passed",
        }

    def rollback_to_previous_champion(self, model_name: str) -> str:
        """Restore the ``PreviousChampion`` version as the active ``Champion`` alias."""
        prev_version = self.get_alias_version(model_name, ALIAS_PREVIOUS_CHAMPION)
        if prev_version is None:
            raise ValueError(
                f"Cannot rollback '{model_name}': no '{ALIAS_PREVIOUS_CHAMPION}' alias found."
            )
        self.client.set_registered_model_alias(model_name, ALIAS_CHAMPION, prev_version)
        return prev_version
