"""Storage layer for pm25_ops (DuckDB + partitioned Parquet)."""

from pm25_ops.storage.duckdb_store import DuckDBStore

__all__ = ["DuckDBStore"]
