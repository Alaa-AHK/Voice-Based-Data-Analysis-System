"""
SQL Executor Module
Loads CSV/Excel datasets into an in-memory SQLite3 database and executes SQL queries.
"""
from __future__ import annotations

import io
import logging
import re
import sqlite3
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# SQL keywords that could be dangerous (for validation)
_DANGEROUS_KEYWORDS = {"DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE", "EXEC"}


class SQLExecutor:
    """
    Manages a SQLite3 in-memory database for dataset analysis.

    Workflow:
    1. Load a CSV/Excel dataset → stores in SQLite as a table
    2. Validate and execute SQL queries against the table
    3. Return structured results
    """

    def __init__(self):
        self._conn: sqlite3.Connection = sqlite3.connect(":memory:", check_same_thread=False)
        self._table_name: Optional[str] = None
        self._columns: list[dict] = []
        self._row_count: int = 0
        logger.info("SQLExecutor initialized with in-memory SQLite database.")

    # ─── Dataset Loading ──────────────────────────────────────────────────────── #

    def load_dataset(
        self,
        data: bytes | str,
        file_extension: str = "csv",
        file_name: str = "dataset",
    ) -> tuple[str, list[str], int]:
        """
        Load a CSV or Excel dataset into the SQLite database.

        Args:
            data: Raw bytes of the file, or a file path string.
            file_extension: 'csv', 'xlsx', or 'xls'.
            file_name: Used to derive the SQLite table name.

        Returns:
            Tuple of (table_name, column_names, row_count)
        """
        # Read file into DataFrame
        if isinstance(data, bytes):
            buf = io.BytesIO(data)
            if file_extension == "csv":
                df = pd.read_csv(buf)
            else:
                df = pd.read_excel(buf)
        else:
            if file_extension == "csv":
                df = pd.read_csv(data)
            else:
                df = pd.read_excel(data)

        # Sanitize column names (SQLite doesn't like spaces)
        df.columns = [self._sanitize_name(c) for c in df.columns]

        # Derive table name from file name
        table_name = self._sanitize_name(file_name.rsplit(".", 1)[0])
        if not table_name:
            table_name = "dataset"

        # Write DataFrame to SQLite
        df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        self._conn.commit()

        self._table_name = table_name
        self._row_count = len(df)
        self._columns = [
            {"name": col, "type": self._pandas_to_sqlite_type(df[col].dtype)}
            for col in df.columns
        ]

        logger.info(
            f"Dataset loaded | table='{table_name}' | "
            f"rows={self._row_count} | cols={len(self._columns)}"
        )
        return table_name, [c["name"] for c in self._columns], self._row_count

    def load_dataframe(self, df: pd.DataFrame, table_name: str = "dataset") -> tuple[str, list[str], int]:
        """Load a pandas DataFrame directly."""
        df.columns = [self._sanitize_name(c) for c in df.columns]
        table_name = self._sanitize_name(table_name)
        df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        self._conn.commit()

        self._table_name = table_name
        self._row_count = len(df)
        self._columns = [
            {"name": col, "type": self._pandas_to_sqlite_type(df[col].dtype)}
            for col in df.columns
        ]
        return table_name, [c["name"] for c in self._columns], self._row_count

    # ─── Schema ──────────────────────────────────────────────────────────────── #

    def get_schema(self) -> dict:
        """
        Return schema info for the currently loaded dataset.

        Raises:
            RuntimeError: If no dataset is loaded.
        """
        if self._table_name is None:
            raise RuntimeError("No dataset loaded. Please call load_dataset() first.")

        # Get sample rows
        cursor = self._conn.execute(f'SELECT * FROM "{self._table_name}" LIMIT 5')
        rows = cursor.fetchall()
        col_names = [d[0] for d in cursor.description]
        sample_data = [dict(zip(col_names, row)) for row in rows]

        return {
            "table_name": self._table_name,
            "columns": self._columns,
            "row_count": self._row_count,
            "sample_data": sample_data,
        }

    # ─── Query Execution ─────────────────────────────────────────────────────── #

    def validate_query(self, sql: str) -> tuple[bool, Optional[str]]:
        """
        Validate a SQL query for safety and syntax.

        Returns:
            (is_valid, error_message)
        """
        sql_upper = sql.upper().strip()

        # Block dangerous operations
        for keyword in _DANGEROUS_KEYWORDS:
            pattern = r"\b" + keyword + r"\b"
            if re.search(pattern, sql_upper):
                return False, f"Query contains disallowed keyword: {keyword}"

        # Must be a SELECT query
        if not sql_upper.lstrip().startswith("SELECT"):
            return False, "Only SELECT queries are allowed."

        # Check syntax with EXPLAIN QUERY PLAN
        try:
            self._conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        except sqlite3.Error as e:
            return False, f"SQL syntax error: {e}"

        return True, None

    def execute(self, sql: str) -> tuple[list[str], list[list], int]:
        """
        Execute a validated SQL query.

        Args:
            sql: SQL SELECT query string.

        Returns:
            Tuple of (column_names, rows, row_count)

        Raises:
            ValueError: If query is invalid or unsafe.
            sqlite3.Error: If execution fails.
        """
        is_valid, error = self.validate_query(sql)
        if not is_valid:
            raise ValueError(f"Invalid SQL query: {error}")

        cursor = self._conn.execute(sql)
        rows = cursor.fetchall()
        col_names = [d[0] for d in cursor.description] if cursor.description else []
        row_count = len(rows)

        logger.info(f"Query executed | rows={row_count} | sql='{sql[:80]}'")
        return col_names, [list(r) for r in rows], row_count

    def to_dataframe(self, sql: str) -> pd.DataFrame:
        """Execute a SQL query and return results as a pandas DataFrame."""
        is_valid, error = self.validate_query(sql)
        if not is_valid:
            raise ValueError(f"Invalid SQL query: {error}")
        return pd.read_sql_query(sql, self._conn)

    # ─── Static Helpers ──────────────────────────────────────────────────────── #

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Convert column/table names to safe SQLite identifiers."""
        return re.sub(r"[^a-zA-Z0-9_]", "_", str(name).strip()).strip("_") or "col"

    @staticmethod
    def _pandas_to_sqlite_type(dtype) -> str:
        """Map pandas dtype to SQLite type string."""
        dtype_str = str(dtype)
        if "int" in dtype_str:
            return "INTEGER"
        elif "float" in dtype_str:
            return "REAL"
        elif "bool" in dtype_str:
            return "INTEGER"
        elif "datetime" in dtype_str:
            return "TEXT"
        else:
            return "TEXT"
