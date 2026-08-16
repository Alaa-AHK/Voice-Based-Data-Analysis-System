"""
app/sql_executor.py
-------------------
SQLExecutor — loads a CSV / Excel dataset into an in-memory SQLite3
database and runs validated SELECT queries against it.
"""
from __future__ import annotations

import io
import logging
import re
import sqlite3
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Keywords that must never appear in a user query
_BLOCKED = {"DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE", "EXEC"}


class SQLExecutor:
    """
    In-memory SQLite3 engine for dataset analysis.

    Example
    -------
    >>> ex = SQLExecutor()
    >>> ex.load_csv("data/sample.csv")
    >>> schema = ex.get_schema()
    >>> cols, rows, n = ex.execute("SELECT department, AVG(salary) FROM employees GROUP BY department")
    >>> df = ex.to_dataframe("SELECT * FROM employees LIMIT 5")
    """

    def __init__(self) -> None:
        self._conn       : sqlite3.Connection = sqlite3.connect(":memory:", check_same_thread=False)
        self._table_name : Optional[str]       = None
        self._columns    : list[dict]           = []
        self._row_count  : int                  = 0

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_csv(self, path: str, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """Load a CSV file from disk."""
        return self.load_dataframe(pd.read_csv(path), table_name=table_name)

    def load_excel(self, path: str, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """Load an Excel file from disk."""
        return self.load_dataframe(pd.read_excel(path), table_name=table_name)

    def load_bytes(
        self,
        data: bytes,
        file_extension: str = "csv",
        table_name: str = "dataset",
    ) -> tuple[str, list[str], int]:
        """Load a dataset from raw bytes (e.g. FastAPI UploadFile)."""
        buf = io.BytesIO(data)
        df  = pd.read_csv(buf) if file_extension == "csv" else pd.read_excel(buf)
        return self.load_dataframe(df, table_name=table_name)

    def load_dataframe(self, df: pd.DataFrame, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """
        Load a pandas DataFrame into SQLite.

        Returns
        -------
        (table_name, column_names, row_count)
        """
        table_name = self._safe(table_name) or "dataset"
        df = df.copy()
        df.columns = [self._safe(c) for c in df.columns]

        df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        self._conn.commit()

        self._table_name = table_name
        self._row_count  = len(df)
        self._columns    = [
            {"name": col, "type": self._dtype(df[col].dtype)}
            for col in df.columns
        ]
        logger.info("Loaded '%s': %d rows × %d cols", table_name, len(df), len(df.columns))
        return table_name, [c["name"] for c in self._columns], self._row_count

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def get_schema(self) -> dict:
        """
        Return metadata for the active dataset.

        Raises RuntimeError if no dataset has been loaded.
        """
        if not self._table_name:
            raise RuntimeError("No dataset loaded. Call load_csv() / load_dataframe() first.")
        cur   = self._conn.execute(f'SELECT * FROM "{self._table_name}" LIMIT 5')
        rows  = cur.fetchall()
        names = [d[0] for d in cur.description]
        return {
            "table_name" : self._table_name,
            "columns"    : self._columns,
            "row_count"  : self._row_count,
            "sample_data": [dict(zip(names, r)) for r in rows],
        }

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def validate(self, sql: str) -> tuple[bool, Optional[str]]:
        """Return (is_valid, error_or_None)."""
        upper = sql.upper().strip()
        for kw in _BLOCKED:
            if re.search(r"\b" + kw + r"\b", upper):
                return False, f"Disallowed keyword: {kw}"
        if not upper.lstrip().startswith("SELECT"):
            return False, "Only SELECT queries are allowed."
        try:
            self._conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        except sqlite3.Error as e:
            return False, f"Syntax error: {e}"
        return True, None

    def execute(self, sql: str) -> tuple[list[str], list[list], int]:
        """
        Run a SELECT query.

        Returns
        -------
        (column_names, rows_as_lists, row_count)
        """
        ok, err = self.validate(sql)
        if not ok:
            raise ValueError(err)
        cur  = self._conn.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, [list(r) for r in rows], len(rows)

    def to_dataframe(self, sql: str) -> pd.DataFrame:
        """Run a SELECT query and return a pandas DataFrame."""
        ok, err = self.validate(sql)
        if not ok:
            raise ValueError(err)
        return pd.read_sql_query(sql, self._conn)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def table_name(self) -> Optional[str]:
        return self._table_name

    @property
    def columns(self) -> list[dict]:
        return self._columns

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe(name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", str(name).strip()).strip("_")

    @staticmethod
    def _dtype(dtype) -> str:
        s = str(dtype)
        if "int"      in s: return "INTEGER"
        if "float"    in s: return "REAL"
        if "bool"     in s: return "INTEGER"
        if "datetime" in s: return "TEXT"
        return "TEXT"
