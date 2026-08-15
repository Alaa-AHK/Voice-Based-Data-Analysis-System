"""
TextToSQL  — powered by LangChain
==================================
Converts natural-language questions (English or Arabic) into SQL queries
using a LangChain LCEL chain backed by a HuggingFace LLM.

LangChain components used
-------------------------
* ``langchain_huggingface.HuggingFacePipeline``   — wraps the HF transformers pipeline
* ``langchain_core.prompts.PromptTemplate``        — structures the prompt
* ``langchain_core.output_parsers.StrOutputParser``— extracts plain text from the response
* LCEL pipe operator ``|``                         — composes the chain

Default LLM: ``google/flan-t5-large``
  - Free, open-source, instruction-tuned
  - Runs on CPU (int8 quantised)
  - No API key required
  - Downloaded automatically from HuggingFace Hub on first use

Swap to any HF model by passing ``model_name=`` to the constructor.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────── #
# Prompt templates
# ──────────────────────────────────────────────────────────────────────────── #

_EN_SQL_TEMPLATE = """\
You are a SQL expert. Given the database schema below, write ONLY a valid \
SQLite SELECT query that answers the question. No explanation, no markdown, \
no extra text.

Table : {table_name}
Columns: {columns}

Question: {question}
SQL:"""

_AR_SQL_TEMPLATE = """\
أنت خبير SQL. بناءً على مخطط قاعدة البيانات أدناه، اكتب استعلام SQLite SELECT \
صالحًا فقط للإجابة على السؤال. لا تكتب أي شرح أو تعليق.

الجدول : {table_name}
الأعمدة: {columns}

السؤال: {question}
استعلام SQL:"""

_EN_EXPLAIN_TEMPLATE = """\
Briefly explain the following data analysis result in plain, simple terms.

Question : {question}
SQL query: {sql_query}
Result   : {result_summary}

Explanation:"""

_AR_EXPLAIN_TEMPLATE = """\
اشرح نتيجة تحليل البيانات التالية بشكل مختصر وواضح باللغة العربية.

السؤال      : {question}
استعلام SQL : {sql_query}
ملخص النتيجة: {result_summary}

الشرح:"""


# ──────────────────────────────────────────────────────────────────────────── #
# Helper — SQL extraction
# ──────────────────────────────────────────────────────────────────────────── #

def _extract_sql(raw: str) -> str:
    """Pull a clean SQL statement out of raw LLM output."""
    # markdown code block
    block = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if block:
        return block.group(1).strip()
    # bare SELECT … ;
    match = re.search(r"(SELECT\s.+?)(?:;|$)", raw, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip() + ";"
    return raw.strip()


# ──────────────────────────────────────────────────────────────────────────── #
# Main class
# ──────────────────────────────────────────────────────────────────────────── #

class TextToSQL:
    """
    Natural-language → SQL converter backed by a **LangChain LCEL chain**.

    The chain is assembled lazily on first use::

        PromptTemplate  |  HuggingFacePipeline  |  StrOutputParser

    Usage::

        t2s = TextToSQL()                       # default: google/flan-t5-large
        sql = t2s.generate_sql(
            question="Average salary by department?",
            table_name="employees",
            columns=[{"name": "salary",     "type": "REAL"},
                     {"name": "department", "type": "TEXT"}],
            language="en",
        )
        explanation = t2s.generate_explanation(question, sql, result_summary, "en")
    """

    DEFAULT_MODEL = "google/flan-t5-large"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> None:
        """
        Args:
            model_name:     HuggingFace model ID.
            device:         ``'cpu'``, ``'cuda'``, or ``'auto'``.
            max_new_tokens: Max tokens the LLM may generate.
            temperature:    Sampling temperature (0 = deterministic).
        """
        self.model_name    = model_name
        self.device        = self._resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self.temperature   = temperature

        # LangChain chains — built lazily
        self._sql_chain_en     = None
        self._sql_chain_ar     = None
        self._explain_chain_en = None
        self._explain_chain_ar = None
        self._llm              = None

        logger.info(
            "TextToSQL | model=%s | device=%s | backend=LangChain",
            model_name, self.device,
        )

    # ------------------------------------------------------------------ #
    # Private — device resolution
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------ #
    # Private — LangChain setup (lazy)
    # ------------------------------------------------------------------ #

    def _build_llm(self):
        """Create a LangChain ``HuggingFacePipeline`` LLM wrapper."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline as hf_pipeline
            from langchain_huggingface import HuggingFacePipeline
        except ImportError as exc:
            raise ImportError(
                "Required packages missing. Run:\n"
                "  pip install langchain langchain-huggingface transformers"
            ) from exc

        logger.info("Loading HuggingFace model '%s' via LangChain…", self.model_name)

        task = (
            "text2text-generation"
            if "t5" in self.model_name.lower()
            else "text-generation"
        )

        pipe = hf_pipeline(
            task,
            model=self.model_name,
            device=0 if self.device == "cuda" else -1,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature if self.temperature > 0 else None,
        )

        self._llm = HuggingFacePipeline(pipeline=pipe)
        logger.info("LangChain LLM wrapper ready.")

    def _get_llm(self):
        if self._llm is None:
            self._build_llm()
        return self._llm

    def _build_sql_chain(self, language: str):
        """Build and cache the SQL-generation LCEL chain for a given language."""
        from langchain_core.prompts        import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        template = _AR_SQL_TEMPLATE if language == "ar" else _EN_SQL_TEMPLATE
        prompt   = PromptTemplate(
            input_variables=["table_name", "columns", "question"],
            template=template,
        )
        chain = prompt | self._get_llm() | StrOutputParser()

        if language == "ar":
            self._sql_chain_ar = chain
        else:
            self._sql_chain_en = chain

        return chain

    def _build_explain_chain(self, language: str):
        """Build and cache the explanation LCEL chain for a given language."""
        from langchain_core.prompts        import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        template = _AR_EXPLAIN_TEMPLATE if language == "ar" else _EN_EXPLAIN_TEMPLATE
        prompt   = PromptTemplate(
            input_variables=["question", "sql_query", "result_summary"],
            template=template,
        )
        chain = prompt | self._get_llm() | StrOutputParser()

        if language == "ar":
            self._explain_chain_ar = chain
        else:
            self._explain_chain_en = chain

        return chain

    def _get_sql_chain(self, language: str):
        if language == "ar":
            return self._sql_chain_ar or self._build_sql_chain("ar")
        return self._sql_chain_en or self._build_sql_chain("en")

    def _get_explain_chain(self, language: str):
        if language == "ar":
            return self._explain_chain_ar or self._build_explain_chain("ar")
        return self._explain_chain_en or self._build_explain_chain("en")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate_sql(
        self,
        question: str,
        table_name: str,
        columns: list[dict],
        language: str = "en",
    ) -> str:
        """
        Generate a SQL query from a natural-language question.

        Args:
            question:   User question (English or Arabic).
            table_name: SQLite table to query.
            columns:    List of ``{"name": ..., "type": ...}`` dicts.
            language:   ``'en'`` or ``'ar'``.

        Returns:
            A valid SQL SELECT query string.
        """
        col_str = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
        chain   = self._get_sql_chain(language)

        logger.info(
            "Generating SQL | lang=%s | model=%s | question='%s'",
            language, self.model_name, question[:80],
        )

        raw = chain.invoke({
            "table_name": table_name,
            "columns":    col_str,
            "question":   question,
        })

        sql = _extract_sql(raw)
        logger.info("Generated SQL: %s", sql)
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
            question:       Original question.
            sql_query:      The SQL that was executed.
            result_summary: Plain-text summary of the result rows.
            language:       ``'en'`` or ``'ar'``.

        Returns:
            Natural-language explanation string.
        """
        chain = self._get_explain_chain(language)

        raw = chain.invoke({
            "question":       question,
            "sql_query":      sql_query,
            "result_summary": result_summary,
        })

        # For decoder-only models the prompt is echoed — strip it
        for marker in ("Explanation:", "الشرح:"):
            if marker in raw:
                raw = raw.split(marker, 1)[-1].strip()
                break

        return raw.strip()

    # ------------------------------------------------------------------ #
    # Convenience — expose the raw LangChain chain for custom use
    # ------------------------------------------------------------------ #

    def get_sql_chain(self, language: str = "en"):
        """
        Return the compiled LangChain LCEL SQL chain.

        You can use this directly::

            chain = t2s.get_sql_chain("en")
            result = chain.invoke({"table_name": ..., "columns": ..., "question": ...})
        """
        return self._get_sql_chain(language)

    def get_explain_chain(self, language: str = "en"):
        """Return the compiled LangChain LCEL explanation chain."""
        return self._get_explain_chain(language)
