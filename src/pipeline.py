"""
VoiceAnalysisPipeline
=====================
Orchestrates the full end-to-end pipeline:

    Voice → SpeechToText → Text → TextToSQL → SQL → SQLExecutor → Result

Usage::

    from src.sql_executor    import SQLExecutor
    from src.pipeline        import VoiceAnalysisPipeline

    executor = SQLExecutor()
    executor.load_csv("data/sample.csv", table_name="employees")
    schema = executor.get_schema()

    pipeline = VoiceAnalysisPipeline()

    # Text query
    result = pipeline.run_text_query("Average salary by department?", schema, executor)

    # Voice query (Faster-Whisper → LLM → SQL)
    result = pipeline.run_voice_query("question.wav", schema, executor)
"""
from __future__ import annotations

import logging
from typing import Optional

from src.speech_to_text import SpeechToText
from src.text_to_sql    import TextToSQL
from src.sql_executor   import SQLExecutor

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────── #
# Module-level helpers
# ──────────────────────────────────────────────────────────────────────────── #

def _detect_language(text: str) -> str:
    """Return 'ar' if >10 % of characters are Arabic, else 'en'."""
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic > len(text) * 0.1 else "en"


def _summarize_result(columns: list[str], data: list[list], max_rows: int = 5) -> str:
    """Build a short plain-text summary of query results for the LLM explanation prompt."""
    if not data:
        return "The query returned no results."
    lines = [
        ", ".join(str(v) for v in row)
        for row in data[:max_rows]
    ]
    summary = f"Returned {len(data)} row(s). Columns: {', '.join(columns)}. "
    summary += f"First rows: {'; '.join(lines)}"
    if len(data) > max_rows:
        summary += f" … and {len(data) - max_rows} more."
    return summary


# ──────────────────────────────────────────────────────────────────────────── #
# Main class
# ──────────────────────────────────────────────────────────────────────────── #

class VoiceAnalysisPipeline:
    """
    Full voice-based data analysis pipeline.

    Combines:
    - :class:`~src.speech_to_text.SpeechToText`  (Faster-Whisper)
    - :class:`~src.text_to_sql.TextToSQL`         (HuggingFace LLM)
    - :class:`~src.sql_executor.SQLExecutor`      (SQLite3)
    """

    def __init__(
        self,
        whisper_model: str = "small",
        llm_model: str = "google/flan-t5-large",
        device: str = "auto",
    ) -> None:
        """
        Args:
            whisper_model: Faster-Whisper model size.
                           Use ``'medium'`` or ``'large-v3'`` for better Arabic accuracy.
            llm_model: HuggingFace model ID for SQL generation.
            device: ``'cpu'``, ``'cuda'``, or ``'auto'``.
        """
        self.stt = SpeechToText(model_size=whisper_model, device=device)
        self.llm = TextToSQL(model_name=llm_model, device=device)

        logger.info(
            "VoiceAnalysisPipeline ready | whisper=%s | llm=%s | device=%s",
            whisper_model, llm_model, device,
        )

    # ------------------------------------------------------------------ #
    # Text query
    # ------------------------------------------------------------------ #

    def run_text_query(
        self,
        question: str,
        schema: dict,
        executor: SQLExecutor,
        language: str = "auto",
    ) -> dict:
        """
        LLM → SQL → Execute pipeline starting from a text question.

        Args:
            question: Natural-language question (English or Arabic).
            schema: Output of :meth:`~src.sql_executor.SQLExecutor.get_schema`.
            executor: A :class:`~src.sql_executor.SQLExecutor` with a loaded dataset.
            language: ``'en'``, ``'ar'``, or ``'auto'``.

        Returns:
            Dict with keys: ``question``, ``sql_query``, ``columns``, ``data``,
            ``row_count``, ``explanation``, ``language``.
        """
        if language == "auto":
            language = _detect_language(question)

        logger.info("Text query | lang=%s | question='%s'", language, question[:80])

        # 1 — generate SQL
        sql_query = self.llm.generate_sql(
            question=question,
            table_name=schema["table_name"],
            columns=schema["columns"],
            language=language,
        )

        # 2 — execute (fall back to SELECT * on error)
        try:
            columns, data, row_count = executor.execute(sql_query)
        except (ValueError, Exception) as exc:
            logger.warning("SQL failed (%s). Falling back to SELECT *.", exc)
            fallback = f'SELECT * FROM "{schema["table_name"]}" LIMIT 10'
            columns, data, row_count = executor.execute(fallback)
            sql_query = fallback

        # 3 — generate explanation
        summary = _summarize_result(columns, data)
        explanation = self.llm.generate_explanation(
            question=question,
            sql_query=sql_query,
            result_summary=summary,
            language=language,
        )

        return {
            "question":    question,
            "sql_query":   sql_query,
            "columns":     columns,
            "data":        data,
            "row_count":   row_count,
            "explanation": explanation,
            "language":    language,
        }

    # ------------------------------------------------------------------ #
    # Voice query
    # ------------------------------------------------------------------ #

    def run_voice_query(
        self,
        audio_path: str,
        schema: dict,
        executor: SQLExecutor,
        language_hint: Optional[str] = None,
    ) -> dict:
        """
        Full Voice → STT → LLM → SQL → Execute pipeline.

        Args:
            audio_path: Path to the audio file.
            schema: Output of :meth:`~src.sql_executor.SQLExecutor.get_schema`.
            executor: A :class:`~src.sql_executor.SQLExecutor` with a loaded dataset.
            language_hint: Optional language code, or ``None`` for auto-detect.

        Returns:
            Dict with keys: ``transcribed_text``, ``detected_language``,
            ``sql_query``, ``columns``, ``data``, ``row_count``, ``explanation``.
        """
        # 1 — Speech to Text
        transcribed, detected_lang, confidence = self.stt.transcribe_file(
            audio_path=audio_path,
            language=language_hint,
        )
        logger.info(
            "Voice transcription | lang=%s | conf=%.2f | text='%s'",
            detected_lang, confidence or 0.0, transcribed[:80],
        )

        # 2 — Delegate to text query
        text_result = self.run_text_query(
            question=transcribed,
            schema=schema,
            executor=executor,
            language=detected_lang,
        )

        return {
            "transcribed_text":  transcribed,
            "detected_language": detected_lang,
            "confidence":        confidence,
            **{k: text_result[k] for k in ("sql_query", "columns", "data", "row_count", "explanation")},
        }
