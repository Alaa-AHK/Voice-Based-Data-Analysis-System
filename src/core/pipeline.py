"""
Full Pipeline Orchestrator
Combines STT + LLM + SQL Executor into a single runnable pipeline.
"""
from __future__ import annotations

import logging
from typing import Optional

from src.core.speech_to_text import SpeechToText
from src.core.text_to_sql import TextToSQL
from src.core.sql_executor import SQLExecutor

logger = logging.getLogger(__name__)


def _summarize_result(columns: list[str], data: list[list], max_rows: int = 5) -> str:
    """Create a brief text summary of query results for the explanation generator."""
    if not data:
        return "The query returned no results."
    rows_shown = data[:max_rows]
    lines = [", ".join(str(v) for v in row) for row in rows_shown]
    summary = f"Returned {len(data)} row(s). Columns: {', '.join(columns)}. "
    summary += f"First rows: {'; '.join(lines)}"
    if len(data) > max_rows:
        summary += f" ... and {len(data) - max_rows} more rows."
    return summary


def _detect_language(text: str) -> str:
    """Simple Arabic character detection heuristic."""
    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic_chars > len(text) * 0.1 else "en"


class VoiceAnalysisPipeline:
    """
    Full pipeline: Voice/Text → Faster-Whisper → LLM → SQLite3 → Result

    Usage:
        pipeline = VoiceAnalysisPipeline()
        executor = SQLExecutor()
        executor.load_dataset(data=open("data.csv", "rb").read(), file_extension="csv")
        schema = executor.get_schema()

        # Text query
        result = pipeline.run_text_query("What is the average salary?", schema, executor)

        # Voice query
        result = pipeline.run_voice_query("question.wav", schema, executor)
    """

    def __init__(
        self,
        whisper_model: str = "small",
        llm_model: str = "google/flan-t5-large",
        device: str = "auto",
    ):
        """
        Initialize the full pipeline.

        Args:
            whisper_model: Faster-Whisper model size ('tiny', 'base', 'small', 'medium', 'large-v3').
                           Use 'medium' or larger for better Arabic accuracy.
            llm_model: HuggingFace model ID for SQL generation.
            device: 'cpu', 'cuda', or 'auto'.
        """
        self.stt = SpeechToText(model_size=whisper_model, device=device)
        self.llm = TextToSQL(model_name=llm_model, device=device)

        logger.info(
            f"VoiceAnalysisPipeline initialized | "
            f"whisper={whisper_model} | llm={llm_model} | device={device}"
        )

    # ─── Text Query ──────────────────────────────────────────────────────────── #

    def run_text_query(
        self,
        question: str,
        schema: dict,
        executor: SQLExecutor,
        language: str = "auto",
    ) -> dict:
        """
        Run the LLM → SQL → Execute pipeline from a text question.

        Args:
            question: Natural language question (English or Arabic).
            schema: Dataset schema dict from SQLExecutor.get_schema().
            executor: SQLExecutor instance with a loaded dataset.
            language: 'en', 'ar', or 'auto'.

        Returns:
            Dict with keys: question, sql_query, columns, data, row_count, explanation, language.
        """
        # Auto-detect language if needed
        if language == "auto":
            language = _detect_language(question)

        logger.info(f"Text query | lang={language} | question='{question[:80]}'")

        # Step 1: Generate SQL
        sql_query = self.llm.generate_sql(
            question=question,
            table_name=schema["table_name"],
            columns=schema["columns"],
            language=language,
        )

        # Step 2: Execute SQL
        try:
            columns, data, row_count = executor.execute(sql_query)
        except (ValueError, Exception) as exc:
            # If LLM generated bad SQL, try a safe fallback
            logger.warning(f"SQL execution failed: {exc}. Using fallback SELECT *.")
            fallback_sql = f'SELECT * FROM "{schema["table_name"]}" LIMIT 10'
            columns, data, row_count = executor.execute(fallback_sql)
            sql_query = fallback_sql

        # Step 3: Generate explanation
        result_summary = _summarize_result(columns, data)
        explanation = self.llm.generate_explanation(
            question=question,
            sql_query=sql_query,
            result_summary=result_summary,
            language=language,
        )

        return {
            "question": question,
            "sql_query": sql_query,
            "columns": columns,
            "data": data,
            "row_count": row_count,
            "explanation": explanation,
            "language": language,
        }

    # ─── Voice Query ─────────────────────────────────────────────────────────── #

    def run_voice_query(
        self,
        audio_path: str,
        schema: dict,
        executor: SQLExecutor,
        language_hint: Optional[str] = None,
    ) -> dict:
        """
        Run the full Voice → STT → LLM → SQL → Execute pipeline.

        Args:
            audio_path: Path to the audio file.
            schema: Dataset schema dict from SQLExecutor.get_schema().
            executor: SQLExecutor instance with a loaded dataset.
            language_hint: Optional language hint ('en', 'ar', None for auto).

        Returns:
            Dict with keys: transcribed_text, detected_language, sql_query,
                            columns, data, row_count, explanation.
        """
        # Step 1: Speech to Text
        transcribed_text, detected_lang, confidence = self.stt.transcribe_file(
            audio_path=audio_path,
            language=language_hint,
        )

        logger.info(
            f"Voice transcription | lang={detected_lang} | "
            f"text='{transcribed_text[:80]}'"
        )

        # Step 2: Run as text query
        text_result = self.run_text_query(
            question=transcribed_text,
            schema=schema,
            executor=executor,
            language=detected_lang,
        )

        # Merge STT info into result
        return {
            "transcribed_text": transcribed_text,
            "detected_language": detected_lang,
            **{k: text_result[k] for k in ("sql_query", "columns", "data", "row_count", "explanation")},
        }
