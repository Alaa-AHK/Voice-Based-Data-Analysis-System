"""
app/sql_executor.py  —  Load datasets into SQLite3 and run queries
"""
import io
import re
import sqlite3

import pandas as pd

BLOCKED = {"DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE", "EXEC"}


class SQLExecutor:

    def __init__(self):
        self._conn       = sqlite3.connect(":memory:", check_same_thread=False)
        self._table_name = None
        self._columns    = []
        self._row_count  = 0

    # ── Loading ──────────────────────────────────────────────────────────── #

    def load_csv(self, path, table_name="dataset"):
        return self.load_dataframe(pd.read_csv(path), table_name)

    def load_bytes(self, data, file_extension="csv", table_name="dataset"):
        buf = io.BytesIO(data)
        df  = pd.read_csv(buf) if file_extension == "csv" else pd.read_excel(buf)
        return self.load_dataframe(df, table_name)

    def load_dataframe(self, df, table_name="dataset"):
        table_name = re.sub(r"[^a-zA-Z0-9_]", "_", table_name).strip("_") or "dataset"
        df = df.copy()
        df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", c) for c in df.columns]
        df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        self._conn.commit()
        self._table_name = table_name
        self._row_count  = len(df)
        self._columns = [
            {"name": c, "type": "INTEGER" if "int" in str(df[c].dtype)
                                else "REAL" if "float" in str(df[c].dtype)
                                else "TEXT"}
            for c in df.columns
        ]
        return table_name, list(df.columns), len(df)

    # ── Schema ───────────────────────────────────────────────────────────── #

    def get_schema(self):
        cur   = self._conn.execute(f'SELECT * FROM "{self._table_name}" LIMIT 5')
        rows  = cur.fetchall()
        names = [d[0] for d in cur.description]
        return {
            "table_name" : self._table_name,
            "columns"    : self._columns,
            "row_count"  : self._row_count,
            "sample_data": [dict(zip(names, r)) for r in rows],
        }

    # ── Querying ─────────────────────────────────────────────────────────── #

    def validate(self, sql):
        upper = sql.upper()
        for kw in BLOCKED:
            if re.search(r"\b" + kw + r"\b", upper):
                return False, f"Blocked keyword: {kw}"
        if not upper.strip().startswith("SELECT"):
            return False, "Only SELECT allowed."
        try:
            self._conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        except sqlite3.Error as e:
            return False, str(e)
        return True, None

    def execute(self, sql):
        ok, err = self.validate(sql)
        if not ok:
            raise ValueError(err)
        cur  = self._conn.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return cols, [list(r) for r in rows], len(rows)

    def to_dataframe(self, sql):
        ok, err = self.validate(sql)
        if not ok:
            raise ValueError(err)
        return pd.read_sql_query(sql, self._conn)
