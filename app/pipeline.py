"""
app/pipeline.py
---------------
VoiceAnalysisPipeline — orchestrates the full end-to-end pipeline:

    Audio file
        │
        ▼
    SpeechToText  (Faster-Whisper)
        │  transcribed text + detected language
        ▼
    TextToSQL     (LangChain → HuggingFace LLM)
        │  generated SQL query
        ▼
    SQLExecutor   (SQLite3)
        │  result rows + column names
        ▼
    TextToSQL.generate_explanation()
        │  human-readable explanation
        ▼
    dict result
"""
from __future__ import annotations

import logging
from typing import Optional

from app.speech_to_text import SpeechToText
from app.text_to_sql    import TextToSQL
from app.sql_executor   import SQLExecutor

logger = logging.getLogger(__name__)


def _detect_language(text: str) -> str:
    """Return 'ar' if >10 % of characters are Arabic, else 'en'."""
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic > len(text) * 0.1 else "en"


def _make_summary(columns: list[str], rows: list[list], max_rows: int = 5) -> str:
    """Short plain-text summary for the explanation prompt."""
    if not rows:
        return "No results returned."
    lines = [", ".join(str(v) for v in r) for r in rows[:max_rows]]
    summary = f"{len(rows)} row(s). Columns: {', '.join(columns)}. "
    summary += "First rows: " + "; ".join(lines)
    if len(rows) > max_rows:
        summary += f" … +{len(rows) - max_rows} more."
    return summary


class VoiceAnalysisPipeline:
    """
    Full voice-based data analysis pipeline.

    Composes SpeechToText + TextToSQL + SQLExecutor in the correct order.

    Example
    -------
    >>> pipeline = VoiceAnalysisPipeline()
    >>> executor = SQLExecutor()
    >>> executor.load_csv("data/sample.csv", table_name="employees")
    >>> schema = executor.get_schema()
    >>>
    >>> # Text query
    >>> result = pipeline.query_text("Average salary by department?", schema, executor)
    >>>
    >>> # Voice query
    >>> result = pipeline.query_voice("question.wav", schema, executor)
    """

    def __init__(
        self,
        whisper_model: str = "small",
        llm_model    : str = "google/flan-t5-large",
        device       : str = "auto",
    ) -> None:
        """
        Parameters
        ----------
        whisper_model : Faster-Whisper size. Use 'medium'+ for Arabic.
        llm_model     : HuggingFace model ID for SQL generation.
        device        : 'cpu', 'cuda', or 'auto'.
        """
        self.stt = SpeechToText(model_size=whisper_model, device=device)
        self.llm = TextToSQL(model_name=llm_model, device=device)
        logger.info(
            "Pipeline ready | whisper=%s | llm=%s | device=%s",
            whisper_model, llm_model, device,
        )

    # ------------------------------------------------------------------
    # Text query
    # ------------------------------------------------------------------

    def query_text(
        self,
        question : str,
        schema   : dict,
        executor : SQLExecutor,
        language : str = "auto",
    ) -> dict:
        """
        Run the LLM → SQL → Execute pipeline starting from a text question.

        Parameters
        ----------
        question : Natural-language question (English or Arabic).
        schema   : Output of SQLExecutor.get_schema().
        executor : SQLExecutor with a loaded dataset.
        language : 'en', 'ar', or 'auto'.

        Returns
        -------
        dict with keys: question, language, sql_query, columns, data,
                        row_count, explanation
        """
        if language == "auto":
            language = _detect_language(question)

        # 1 — generate SQL via LangChain
        sql = self.llm.generate_sql(
            question=question,
            table_name=schema["table_name"],
            columns=schema["columns"],
            language=language,
        )

        # 2 — execute (safe fallback on bad SQL)
        try:
            columns, rows, row_count = executor.execute(sql)
        except Exception as e:
            logger.warning("SQL failed (%s) — falling back to SELECT *.", e)
            sql = f'SELECT * FROM "{schema["table_name"]}" LIMIT 10'
            columns, rows, row_count = executor.execute(sql)

        # 3 — explanation via LangChain
        explanation = self.llm.generate_explanation(
            question=question,
            sql=sql,
            summary=_make_summary(columns, rows),
            language=language,
        )

        return {
            "question"   : question,
            "language"   : language,
            "sql_query"  : sql,
            "columns"    : columns,
            "data"       : rows,
            "row_count"  : row_count,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Voice query  (full pipeline)
    # ------------------------------------------------------------------

    def query_voice(
        self,
        audio_path    : str,
        schema        : dict,
        executor      : SQLExecutor,
        language_hint : Optional[str] = None,
    ) -> dict:
        """
        Run the full Audio → STT → LLM → SQL → Execute pipeline.

        Parameters
        ----------
        audio_path    : Path to the audio file.
        schema        : Output of SQLExecutor.get_schema().
        executor      : SQLExecutor with a loaded dataset.
        language_hint : Optional language code, or None for auto-detect.

        Returns
        -------
        dict with keys: transcribed_text, detected_language, confidence,
                        sql_query, columns, data, row_count, explanation
        """
        # 1 — speech → text
        text, lang, conf = self.stt.transcribe_file(audio_path, language=language_hint)
        logger.info("STT | lang=%s | text='%s'", lang, text[:80])

        # 2 — text → SQL → result
        result = self.query_text(text, schema, executor, language=lang)

        return {
            "transcribed_text" : text,
            "detected_language": lang,
            "confidence"       : conf,
            **{k: result[k] for k in ("sql_query", "columns", "data", "row_count", "explanation")},
        }
