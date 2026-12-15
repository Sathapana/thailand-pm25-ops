"""DuckDB-backed Human-in-the-Loop (HITL) incident qualification store.

Records operator root-cause tags for drift and anomaly episodes (ADR-3):
- ``true_model_degradation``
- ``benign_regime_shift``
- ``policy_shock``
- ``upstream_cams_artifact``
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import pandas as pd

QualificationTag = Literal[
    "true_model_degradation",
    "benign_regime_shift",
    "policy_shock",
    "upstream_cams_artifact",
]

VALID_QUALIFICATION_TAGS: tuple[str, ...] = (
    "true_model_degradation",
    "benign_regime_shift",
    "policy_shock",
    "upstream_cams_artifact",
)


def _to_utc_datetime(value: datetime | str | pd.Timestamp | None) -> datetime | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


class HITLQualificationStore:
    """Idempotent DuckDB store for operator incident qualification tags."""

    def __init__(self, db_path: str | Path = "data/pm25_ops.duckdb") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_schema()

    def __enter__(self) -> HITLQualificationStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hitl_incident_qualifications (
                incident_id VARCHAR PRIMARY KEY,
                city_id VARCHAR NOT NULL,
                qualification_tag VARCHAR NOT NULL,
                operator VARCHAR NOT NULL,
                notes VARCHAR,
                window_start_utc TIMESTAMPTZ,
                window_end_utc TIMESTAMPTZ,
                created_at_utc TIMESTAMPTZ NOT NULL,
                updated_at_utc TIMESTAMPTZ NOT NULL
            );
            """
        )

    def record_qualification(
        self,
        *,
        incident_id: str,
        city_id: str,
        qualification_tag: str,
        operator: str = "operator",
        notes: str = "",
        window_start_utc: datetime | str | pd.Timestamp | None = None,
        window_end_utc: datetime | str | pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Idempotently upsert an operator qualification tag keyed by ``incident_id``."""
        clean_id = str(incident_id).strip()
        clean_city = str(city_id).strip()
        clean_tag = str(qualification_tag).strip()
        clean_operator = str(operator).strip() or "operator"

        if not clean_id:
            raise ValueError("incident_id must be non-empty.")
        if not clean_city:
            raise ValueError("city_id must be non-empty.")
        if clean_tag not in VALID_QUALIFICATION_TAGS:
            raise ValueError(
                f"Invalid qualification_tag '{clean_tag}'. "
                f"Expected one of {VALID_QUALIFICATION_TAGS}."
            )

        now_utc = datetime.now(UTC)
        start_dt = _to_utc_datetime(window_start_utc)
        end_dt = _to_utc_datetime(window_end_utc)

        self.conn.execute(
            """
            INSERT INTO hitl_incident_qualifications (
                incident_id,
                city_id,
                qualification_tag,
                operator,
                notes,
                window_start_utc,
                window_end_utc,
                created_at_utc,
                updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (incident_id) DO UPDATE SET
                city_id = EXCLUDED.city_id,
                qualification_tag = EXCLUDED.qualification_tag,
                operator = EXCLUDED.operator,
                notes = EXCLUDED.notes,
                window_start_utc = EXCLUDED.window_start_utc,
                window_end_utc = EXCLUDED.window_end_utc,
                updated_at_utc = EXCLUDED.updated_at_utc;
            """,
            [
                clean_id,
                clean_city,
                clean_tag,
                clean_operator,
                str(notes),
                start_dt,
                end_dt,
                now_utc,
                now_utc,
            ],
        )

        record = self.get_qualification(clean_id)
        assert record is not None
        return record

    def get_qualification(self, incident_id: str) -> dict[str, Any] | None:
        """Fetch a single incident qualification record by ``incident_id``."""
        df = self.conn.execute(
            "SELECT * FROM hitl_incident_qualifications WHERE incident_id = ?;",
            [str(incident_id).strip()],
        ).fetchdf()
        if df.empty:
            return None
        for col in ("window_start_utc", "window_end_utc", "created_at_utc", "updated_at_utc"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
        row = df.iloc[0].to_dict()
        for col in ("window_start_utc", "window_end_utc", "created_at_utc", "updated_at_utc"):
            val = row.get(col)
            row[col] = None if pd.isna(val) else pd.Timestamp(val).isoformat()
        return row

    def list_qualifications(
        self,
        *,
        city_id: str | None = None,
        qualification_tag: str | None = None,
    ) -> pd.DataFrame:
        """Query recorded operator incident qualifications ordered by most recently updated."""
        clauses: list[str] = []
        params: list[object] = []
        if city_id is not None:
            clauses.append("city_id = ?")
            params.append(str(city_id).strip())
        if qualification_tag is not None:
            clauses.append("qualification_tag = ?")
            params.append(str(qualification_tag).strip())

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        df = self.conn.execute(
            f"""
            SELECT * FROM hitl_incident_qualifications
            {where}
            ORDER BY updated_at_utc DESC, incident_id ASC;
            """,
            params,
        ).fetchdf()

        for col in ("window_start_utc", "window_end_utc", "created_at_utc", "updated_at_utc"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def summary_counts(self) -> dict[str, int]:
        """Return counts of incidents grouped by ``qualification_tag``."""
        counts = {tag: 0 for tag in VALID_QUALIFICATION_TAGS}
        rows = self.conn.execute(
            """
            SELECT qualification_tag, COUNT(*) AS n
            FROM hitl_incident_qualifications
            GROUP BY qualification_tag;
            """
        ).fetchall()
        for tag, n in rows:
            counts[str(tag)] = int(n)
        return counts


__all__ = [
    "QualificationTag",
    "VALID_QUALIFICATION_TAGS",
    "HITLQualificationStore",
]
