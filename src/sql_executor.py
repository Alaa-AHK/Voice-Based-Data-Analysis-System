"""
SQLExecutor
===========
Loads CSV / Excel datasets into an **in-memory SQLite3** database and
executes validated SELECT queries against them.

Usage::

    executor = SQLExecutor()

    # from a file path
    executor.load_csv("data/sample.csv")

    # from raw bytes (e.g. FastAPI upload)
    executor.load_dataset(file_bytes, file_extension="csv")

    # from a pandas DataFrame
    executor.load_dataframe(df, table_name="employees")

    schema  = executor.get_schema()
    cols, rows, n = executor.execute("SELECT * FROM employees LIMIT 5")
    df      = executor.to_dataframe("SELECT department, AVG(salary) FROM employees GROUP BY department")
"""
from __future__ import annotations

import io
import logging
import re
import sqlite3
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Keywords that must never appear in a user-supplied query
_BLOCKED = {"DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE", "EXEC"}


class SQLExecutor:
    """
    In-memory SQLite3 engine for dataset analysis.

    One instance manages one active dataset (table). Loading a new dataset
    replaces the previous one.
    """

    def __init__(self) -> None:
        self._conn: sqlite3.Connection = sqlite3.connect(
            ":memory:", check_same_thread=False
        )
        self._table_name: Optional[str] = None
        self._columns: list[dict] = []
        self._row_count: int = 0
        logger.info("SQLExecutor: in-memory SQLite3 database ready.")

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #

    def load_csv(self, path: str, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """Load a CSV file by path."""
        df = pd.read_csv(path)
        return self.load_dataframe(df, table_name=table_name)

    def load_excel(self, path: str, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """Load an Excel file by path."""
        df = pd.read_excel(path)
        return self.load_dataframe(df, table_name=table_name)

    def load_dataset(
        self,
        data: bytes,
        file_extension: str = "csv",
        file_name: str = "dataset",
    ) -> tuple[str, list[str], int]:
        """
        Load a dataset from raw bytes (e.g. from an API upload).

        Args:
            data: Raw bytes of the file.
            file_extension: ``'csv'``, ``'xlsx'``, or ``'xls'``.
            file_name: Used to derive the SQLite table name.

        Returns:
            ``(table_name, column_names, row_count)``
        """
        buf = io.BytesIO(data)
        df = pd.read_csv(buf) if file_extension == "csv" else pd.read_excel(buf)
        table_name = self._safe_name(file_name.rsplit(".", 1)[0]) or "dataset"
        return self.load_dataframe(df, table_name=table_name)

    def load_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str = "dataset",
    ) -> tuple[str, list[str], int]:
        """
        Load a pandas DataFrame into SQLite.

        Args:
            df: Source DataFrame.
            table_name: Desired SQLite table name.

        Returns:
            ``(table_name, column_names, row_count)``
        """
        table_name = self._safe_name(table_name) or "dataset"
        df = df.copy()
        df.columns = [self._safe_name(c) for c in df.columns]

        df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        self._conn.commit()

        self._table_name = table_name
        self._row_count = len(df)
        self._columns = [
            {"name": col, "type": self._dtype_to_sqlite(df[col].dtype)}
            for col in df.columns
        ]

        logger.info(
            "Dataset loaded | table='%s' | rows=%d | cols=%d",
            table_name, self._row_count, len(self._columns),
        )
        return table_name, [c["name"] for c in self._columns], self._row_count

    # ------------------------------------------------------------------ #
    # Schema
    # ------------------------------------------------------------------ #

    def get_schema(self) -> dict:
        """
        Return schema metadata for the currently loaded dataset.

        Returns:
            Dict with keys: ``table_name``, ``columns``, ``row_count``, ``sample_data``.

        Raises:
            RuntimeError: If no dataset has been loaded yet.
        """
        if self._table_name is None:
            raise RuntimeError("No dataset loaded. Call load_dataframe() or load_csv() first.")

        cur = self._conn.execute(f'SELECT * FROM "{self._table_name}" LIMIT 5')
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description]
        sample = [dict(zip(col_names, row)) for row in rows]

        return {
            "table_name": self._table_name,
            "columns": self._columns,
            "row_count": self._row_count,
            "sample_data": sample,
        }

    # ------------------------------------------------------------------ #
    # Query execution
    # ------------------------------------------------------------------ #

    def validate_query(self, sql: str) -> tuple[bool, Optional[str]]:
        """
        Check a SQL query for safety and syntax correctness.

        Returns:
            ``(is_valid, error_message_or_None)``
        """
        upper = sql.upper().strip()

        for kw in _BLOCKED:
            if re.search(r"\b" + kw + r"\b", upper):
                return False, f"Disallowed keyword: {kw}"

        if not upper.lstrip().startswith("SELECT"):
            return False, "Only SELECT queries are allowed."

        try:
            self._conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        except sqlite3.Error as exc:
            return False, f"SQL syntax error: {exc}"

        return True, None

    def execute(self, sql: str) -> tuple[list[str], list[list], int]:
        """
        Execute a SELECT query and return structured results.

        Args:
            sql: A SQL SELECT statement.

        Returns:
            ``(column_names, rows, row_count)``

        Raises:
            ValueError: Query is unsafe or syntactically invalid.
            sqlite3.Error: Execution failure.
        """
        ok, err = self.validate_query(sql)
        if not ok:
            raise ValueError(f"Invalid query: {err}")

        cur = self._conn.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        logger.info("Query OK | rows=%d | sql='%s'", len(rows), sql[:80])
        return cols, [list(r) for r in rows], len(rows)

    def to_dataframe(self, sql: str) -> pd.DataFrame:
        """Execute a SELECT query and return results as a pandas DataFrame."""
        ok, err = self.validate_query(sql)
        if not ok:
            raise ValueError(f"Invalid query: {err}")
        return pd.read_sql_query(sql, self._conn)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def table_name(self) -> Optional[str]:
        """Name of the currently active SQLite table."""
        return self._table_name

    @property
    def columns(self) -> list[dict]:
        """Column metadata list: ``[{"name": ..., "type": ...}, …]``."""
        return self._columns

    @property
    def row_count(self) -> int:
        """Number of rows in the loaded dataset."""
        return self._row_count

    # ------------------------------------------------------------------ #
    # Static helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _safe_name(name: str) -> str:
        """Convert a string to a safe SQLite identifier."""
        return re.sub(r"[^a-zA-Z0-9_]", "_", str(name).strip()).strip("_")

    @staticmethod
    def _dtype_to_sqlite(dtype) -> str:
        """Map a pandas dtype to a SQLite type name."""
        s = str(dtype)
        if "int" in s:
            return "INTEGER"
        if "float" in s:
            return "REAL"
        if "bool" in s:
            return "INTEGER"
        if "datetime" in s:
            return "TEXT"
        return "TEXT"
