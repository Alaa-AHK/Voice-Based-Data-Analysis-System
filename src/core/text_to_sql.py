"""
Text-to-SQL Module
Uses a HuggingFace LLM to convert natural language questions into SQL queries.

Primary Model: google/flan-t5-large (instruction-tuned, runs on CPU, no API key needed)
Alternative  : mistralai/Mistral-7B-Instruct-v0.2 (better quality, needs more VRAM)
"""
from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Prompt Templates ──────────────────────────────────────────────────────── #

ENGLISH_PROMPT_TEMPLATE = """You are a SQL expert. Given the following database schema, write a valid SQLite SQL query to answer the user's question.

Database Schema:
Table: {table_name}
Columns: {columns}

Rules:
- Use only the table and columns provided above
- Write ONLY the SQL query, nothing else
- Use standard SQLite syntax
- Do not add any explanation or commentary
- The query must be valid and executable

Question: {question}

SQL Query:"""


ARABIC_PROMPT_TEMPLATE = """أنت خبير في قواعد البيانات SQL. بناءً على المخطط التالي لقاعدة البيانات، اكتب استعلام SQL صالح للـ SQLite للإجابة على سؤال المستخدم.

مخطط قاعدة البيانات:
الجدول: {table_name}
الأعمدة: {columns}

القواعد:
- استخدم فقط الجدول والأعمدة المذكورة أعلاه
- اكتب استعلام SQL فقط، بدون أي شيء آخر
- استخدم قواعد SQLite القياسية
- لا تضف أي شرح أو تعليق

السؤال: {question}

استعلام SQL:"""


def _build_prompt(question: str, table_name: str, columns: list[dict], language: str) -> str:
    """Build a prompt for the LLM based on language."""
    col_str = ", ".join(
        f"{c['name']} ({c['type']})" for c in columns
    )
    template = ARABIC_PROMPT_TEMPLATE if language == "ar" else ENGLISH_PROMPT_TEMPLATE
    return template.format(table_name=table_name, columns=col_str, question=question)


def _extract_sql(raw_output: str) -> str:
    """
    Extract a clean SQL query from LLM output.
    The LLM might include extra text — we extract just the SQL.
    """
    # Try to extract from markdown code block first
    code_block = re.search(r"```(?:sql)?\s*(.*?)```", raw_output, re.DOTALL | re.IGNORECASE)
    if code_block:
        return code_block.group(1).strip()

    # Try to find SELECT statement
    select_match = re.search(
        r"(SELECT\s.+?)(?:;|$)", raw_output, re.DOTALL | re.IGNORECASE
    )
    if select_match:
        return select_match.group(1).strip() + ";"

    # Return raw output stripped as fallback
    return raw_output.strip()


# ─── Main Class ───────────────────────────────────────────────────────────── #

class TextToSQL:
    """
    Converts natural language questions to SQL queries using a HuggingFace LLM.

    Default model: google/flan-t5-large
    - Free, open-source
    - Instruction-tuned
    - Runs on CPU (int8 quantized)
    - No API key needed
    - Auto-downloaded from HuggingFace Hub on first use

    For better accuracy, use: mistralai/Mistral-7B-Instruct-v0.2
    (requires more VRAM or quantization)
    """

    DEFAULT_MODEL = "google/flan-t5-large"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        max_new_tokens: int = 256,
    ):
        """
        Initialize the Text-to-SQL LLM.

        Args:
            model_name: HuggingFace model ID.
            device: 'cpu', 'cuda', or 'auto'.
            max_new_tokens: Maximum tokens to generate for the SQL query.
        """
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self._pipeline = None  # Lazy loading

        logger.info(f"TextToSQL initialized | model={model_name} | device={self.device}")

    # ─── Private helpers ────────────────────────────────────────────────────── #

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _load_pipeline(self):
        """Lazy-load the HuggingFace text generation pipeline."""
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError as exc:
            raise ImportError(
                "transformers is not installed. Run: pip install transformers"
            ) from exc

        logger.info(f"Loading HuggingFace model '{self.model_name}'...")

        # Use seq2seq pipeline for flan-t5 models
        if "t5" in self.model_name.lower():
            self._pipeline = hf_pipeline(
                "text2text-generation",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
                max_new_tokens=self.max_new_tokens,
            )
        else:
            # Use text-generation for decoder-only models (Mistral, LLaMA, etc.)
            self._pipeline = hf_pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto" if self.device == "cuda" else None,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        logger.info(f"Model '{self.model_name}' loaded successfully.")

    # ─── Public API ──────────────────────────────────────────────────────────── #

    def generate_sql(
        self,
        question: str,
        table_name: str,
        columns: list[dict],
        language: str = "en",
    ) -> str:
        """
        Generate a SQL query from a natural language question.

        Args:
            question: The user's question (English or Arabic).
            table_name: Name of the SQLite table to query.
            columns: List of dicts with 'name' and 'type' keys.
            language: Language code ('en', 'ar', or 'auto').

        Returns:
            A valid SQL query string.
        """
        self._load_pipeline()

        prompt = _build_prompt(question, table_name, columns, language)
        logger.info(f"Generating SQL for question: '{question[:80]}...'")

        output = self._pipeline(prompt)

        # Extract generated text depending on pipeline type
        if isinstance(output, list) and len(output) > 0:
            raw = output[0].get("generated_text", "") or output[0].get("text", "")
        else:
            raw = str(output)

        sql = _extract_sql(raw)
        logger.info(f"Generated SQL: {sql}")
        return sql

    def generate_explanation(
        self,
        question: str,
        sql_query: str,
        result_summary: str,
        language: str = "en",
    ) -> str:
        """
        Generate a human-readable explanation of query results.

        Args:
            question: Original question.
            sql_query: The SQL query that was executed.
            result_summary: A text summary of the result.
            language: Language for the explanation.

        Returns:
            Natural language explanation string.
        """
        self._load_pipeline()

        if language == "ar":
            prompt = (
                f"اشرح نتيجة الاستعلام التالي بشكل مختصر وواضح باللغة العربية.\n\n"
                f"السؤال: {question}\n"
                f"استعلام SQL: {sql_query}\n"
                f"ملخص النتيجة: {result_summary}\n\n"
                f"الشرح:"
            )
        else:
            prompt = (
                f"Briefly explain the following data analysis result in simple terms.\n\n"
                f"Question: {question}\n"
                f"SQL Query: {sql_query}\n"
                f"Result Summary: {result_summary}\n\n"
                f"Explanation:"
            )

        output = self._pipeline(prompt)
        if isinstance(output, list) and len(output) > 0:
            raw = output[0].get("generated_text", "") or output[0].get("text", "")
        else:
            raw = str(output)

        # For text-generation models, the output includes the prompt
        if "Explanation:" in raw:
            raw = raw.split("Explanation:", 1)[-1].strip()
        elif "الشرح:" in raw:
            raw = raw.split("الشرح:", 1)[-1].strip()

        return raw.strip()
