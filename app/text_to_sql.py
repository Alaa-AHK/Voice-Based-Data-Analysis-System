"""
app/text_to_sql.py  —  Natural language → SQL using LangChain
"""
import re
from transformers import pipeline as hf_pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


SQL_PROMPT_EN = PromptTemplate(
    input_variables=["table_name", "columns", "question"],
    template="""\
You are a SQL expert. Write ONLY a valid SQLite SELECT query that answers the question.
No explanation, no markdown — just the SQL.

Table  : {table_name}
Columns: {columns}

Question: {question}
SQL:""",
)

SQL_PROMPT_AR = PromptTemplate(
    input_variables=["table_name", "columns", "question"],
    template="""\
أنت خبير SQL. اكتب فقط استعلام SQLite SELECT صالحًا يجيب على السؤال.
لا تكتب أي شرح — فقط الاستعلام.

الجدول  : {table_name}
الأعمدة : {columns}

السؤال: {question}
SQL:""",
)

EXPLAIN_PROMPT_EN = PromptTemplate(
    input_variables=["question", "sql", "summary"],
    template="""\
Explain the following data analysis result briefly in plain English.

Question : {question}
SQL      : {sql}
Result   : {summary}

Explanation:""",
)

EXPLAIN_PROMPT_AR = PromptTemplate(
    input_variables=["question", "sql", "summary"],
    template="""\
اشرح نتيجة تحليل البيانات التالية باختصار باللغة العربية.

السؤال       : {question}
استعلام SQL  : {sql}
ملخص النتيجة : {summary}

الشرح:""",
)


def _extract_sql(raw):
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"(SELECT\s.+?)(?:;|$)", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + ";"
    return raw.strip()


class TextToSQL:

    def __init__(self, model_name="Qwen/Qwen2.5-0.5B-Instruct", device="cpu", max_new_tokens=256):
        self.model_name     = model_name
        self.device         = device
        self.max_new_tokens = max_new_tokens
        self._llm           = None
        self._chains        = {}

    def _get_llm(self):
        if not self._llm:
            pipe = hf_pipeline(
                "text-generation",
                model=self.model_name,
                device=-1 if self.device == "cpu" else 0,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_full_text=False,
            )
            self._llm = HuggingFacePipeline(pipeline=pipe)
        return self._llm

    def sql_chain(self, language="en"):
        """Returns the raw LangChain LCEL chain: PromptTemplate | LLM | StrOutputParser."""
        if language not in self._chains:
            prompt = SQL_PROMPT_AR if language == "ar" else SQL_PROMPT_EN
            self._chains[language + "_sql"] = prompt | self._get_llm() | StrOutputParser()
        return self._chains[language + "_sql"]

    def explain_chain(self, language="en"):
        """Returns the raw LangChain LCEL explanation chain."""
        key = language + "_explain"
        if key not in self._chains:
            prompt = EXPLAIN_PROMPT_AR if language == "ar" else EXPLAIN_PROMPT_EN
            self._chains[key] = prompt | self._get_llm() | StrOutputParser()
        return self._chains[key]

    def generate_sql(self, question, table_name, columns, language="en"):
        col_str = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
        raw = self.sql_chain(language).invoke({
            "table_name": table_name,
            "columns"   : col_str,
            "question"  : question,
        })
        return _extract_sql(raw)

    def generate_explanation(self, question, sql, summary, language="en"):
        raw = self.explain_chain(language).invoke({
            "question": question,
            "sql"     : sql,
            "summary" : summary,
        })
        for marker in ("Explanation:", "الشرح:"):
            if marker in raw:
                raw = raw.split(marker, 1)[-1].strip()
                break
        return raw.strip()
