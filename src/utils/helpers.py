"""
Utility helpers
"""
from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger for the application."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """Truncate text to max_length characters."""
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def rows_to_markdown_table(columns: list[str], rows: list[list[Any]]) -> str:
    """
    Convert query results to a markdown table string.

    Args:
        columns: Column names.
        rows: List of row values.

    Returns:
        Markdown-formatted table string.
    """
    if not columns:
        return "_No results_"

    # Header
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"

    # Rows
    row_lines = []
    for row in rows:
        row_lines.append("| " + " | ".join(str(v) if v is not None else "NULL" for v in row) + " |")

    return "\n".join([header, separator] + row_lines)


def detect_language(text: str) -> str:
    """
    Detect if text is Arabic or English based on character distribution.

    Returns:
        'ar' if Arabic, 'en' otherwise.
    """
    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic_chars > len(text) * 0.1 else "en"


def format_result_summary(
    columns: list[str],
    data: list[list[Any]],
    row_count: int,
    language: str = "en",
) -> str:
    """
    Create a human-readable summary of SQL query results.

    Args:
        columns: Column names.
        data: Result rows.
        row_count: Total row count.
        language: 'en' or 'ar'.

    Returns:
        Summary string.
    """
    if row_count == 0:
        return "لا توجد نتائج." if language == "ar" else "No results found."

    if language == "ar":
        summary = f"تم العثور على {row_count} نتيجة."
        if row_count > 0 and data:
            sample = ", ".join(f"{c}: {v}" for c, v in zip(columns, data[0]))
            summary += f" مثال: {sample}"
    else:
        summary = f"Found {row_count} result(s)."
        if row_count > 0 and data:
            sample = ", ".join(f"{c}={v}" for c, v in zip(columns, data[0]))
            summary += f" Example: {sample}"

    return summary
