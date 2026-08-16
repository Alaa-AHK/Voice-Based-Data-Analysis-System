"""
app/text_to_sql.py
------------------
TextToSQL — converts natural-language questions (English or Arabic)
into SQL queries using a LangChain LCEL chain backed by a HuggingFace LLM.

LangChain chain
---------------
    PromptTemplate  ──►  HuggingFacePipeline  ──►  StrOutputParser

Default model : google/flan-t5-large
  • Free, open-source, instruction-tuned
  • Runs on CPU (int8)
  • No API key required
  • Downloaded automatically from HuggingFace Hub on first use
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────── #

_SQL_TEMPLATE_EN = """\
You are a SQL expert. Write ONLY a valid SQLite SELECT query that answers \
the question below. No explanation, no markdown — just the SQL.

Table  : {table_name}
Columns: {columns}

Question: {question}
SQL:"""

_SQL_TEMPLATE_AR = """\
أنت خبير SQL. اكتب فقط استعلام SQLite SELECT صالحًا يجيب على السؤال أدناه. \
لا تكتب أي شرح أو تنسيق — فقط الاستعلام.

الجدول  : {table_name}
الأعمدة : {columns}

السؤال: {question}
SQL:"""

_EXPLAIN_TEMPLATE_EN = """\
Explain the following data analysis result briefly in plain English.

Question : {question}
SQL      : {sql}
Result   : {summary}

Explanation:"""

_EXPLAIN_TEMPLATE_AR = """\
اشرح نتيجة تحليل البيانات التالية باختصار وبوضوح باللغة العربية.

السؤال       : {question}
استعلام SQL  : {sql}
ملخص النتيجة : {summary}

الشرح:"""


def _extract_sql(raw: str) -> str:
    """Pull a clean SQL statement from raw LLM output."""
    # markdown code block
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # bare SELECT
    m = re.search(r"(SELECT\s.+?)(?:;|$)", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + ";"
    return raw.strip()


class TextToSQL:
    """
    Natural-language → SQL generator using a LangChain LCEL chain.

    The internal chain is:
        PromptTemplate | HuggingFacePipeline | StrOutputParser

    Example
    -------
    >>> t2s = TextToSQL()                     # uses google/flan-t5-large
    >>> sql = t2s.generate_sql(
    ...     question="Average salary by department?",
    ...     table_name="employees",
    ...     columns=[{"name": "salary", "type": "REAL"},
    ...              {"name": "department", "type": "TEXT"}],
    ...     language="en",
    ... )
    >>> # Access the raw LangChain chain directly
    >>> chain = t2s.sql_chain("en")
    >>> result = chain.invoke({"table_name": ..., "columns": ..., "question": ...})
    """

    DEFAULT_MODEL = "google/flan-t5-large"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        max_new_tokens: int = 256,
    ) -> None:
        """
        Parameters
        ----------
        model_name     : HuggingFace model ID.
        device         : 'cpu', 'cuda', or 'auto'.
        max_new_tokens : Max tokens the LLM may generate.
        """
        self.model_name     = model_name
        self.device         = self._pick_device(device)
        self.max_new_tokens = max_new_tokens

        self._llm           = None   # HuggingFacePipeline — built once
        self._chains        : dict   = {}  # keyed by (purpose, language)

    # ------------------------------------------------------------------
    # Private — device
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------
    # Private — LangChain setup (lazy)
    # ------------------------------------------------------------------

    def _get_llm(self):
        """Build (once) and return a LangChain HuggingFacePipeline LLM."""
        if self._llm is not None:
            return self._llm

        from transformers import pipeline as hf_pipeline
        from langchain_huggingface import HuggingFacePipeline

        task = "text2text-generation" if "t5" in self.model_name.lower() else "text-generation"
        logger.info("Loading '%s' via LangChain …", self.model_name)

        pipe = hf_pipeline(
            task,
            model=self.model_name,
            device=0 if self.device == "cuda" else -1,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        self._llm = HuggingFacePipeline(pipeline=pipe)
        logger.info("LangChain LLM ready.")
        return self._llm

    def _build_chain(self, template: str, variables: list[str]):
        """Assemble a PromptTemplate | LLM | StrOutputParser LCEL chain."""
        from langchain_core.prompts        import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        prompt = PromptTemplate(input_variables=variables, template=template)
        return prompt | self._get_llm() | StrOutputParser()

    def _get_chain(self, purpose: str, language: str):
        """Return (and cache) the right chain for the given purpose and language."""
        key = (purpose, language)
        if key in self._chains:
            return self._chains[key]

        if purpose == "sql":
            tpl  = _SQL_TEMPLATE_AR if language == "ar" else _SQL_TEMPLATE_EN
            vars = ["table_name", "columns", "question"]
        else:  # explain
            tpl  = _EXPLAIN_TEMPLATE_AR if language == "ar" else _EXPLAIN_TEMPLATE_EN
            vars = ["question", "sql", "summary"]

        self._chains[key] = self._build_chain(tpl, vars)
        return self._chains[key]

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def sql_chain(self, language: str = "en"):
        """
        Return the raw LangChain LCEL chain for SQL generation.

        You can call it directly::

            chain.invoke({"table_name": ..., "columns": ..., "question": ...})
        """
        return self._get_chain("sql", language)

    def explain_chain(self, language: str = "en"):
        """Return the raw LangChain LCEL chain for explanation generation."""
        return self._get_chain("explain", language)

    def generate_sql(
        self,
        question: str,
        table_name: str,
        columns: list[dict],
        language: str = "en",
    ) -> str:
        """
        Generate a SQL SELECT query from a natural-language question.

        Parameters
        ----------
        question   : User's question (English or Arabic).
        table_name : SQLite table name.
        columns    : List of {"name": ..., "type": ...} dicts.
        language   : 'en' or 'ar'.

        Returns
        -------
        A valid SQL string.
        """
        col_str = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
        raw     = self.sql_chain(language).invoke({
            "table_name": table_name,
            "columns"   : col_str,
            "question"  : question,
        })
        sql = _extract_sql(raw)
        logger.info("Generated SQL [%s]: %s", language, sql)
        return sql

    def generate_explanation(
        self,
        question: str,
        sql: str,
        summary: str,
        language: str = "en",
    ) -> str:
        """
        Generate a plain-language explanation of query results.

        Parameters
        ----------
        question : Original question.
        sql      : The SQL that was executed.
        summary  : Short text description of the result rows.
        language : 'en' or 'ar'.

        Returns
        -------
        Explanation string.
        """
        raw = self.explain_chain(language).invoke({
            "question": question,
            "sql"      : sql,
            "summary"  : summary,
        })
        # Strip echoed prompt for decoder-only models
        for marker in ("Explanation:", "الشرح:"):
            if marker in raw:
                raw = raw.split(marker, 1)[-1].strip()
                break
        return raw.strip()
