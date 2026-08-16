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
    template="""<|im_start|>system
You are a SQL expert.<|im_end|>
<|im_start|>user
Write a SQLite SELECT query that answers the question.
Output ONLY the SQL query, nothing else.

Table: {table_name}
Columns: {columns}
Question: {question}<|im_end|>
<|im_start|>assistant
```sql
SELECT""",
)

SQL_PROMPT_AR = PromptTemplate(
    input_variables=["table_name", "columns", "question"],
    template="""<|im_start|>system
You are a SQL expert.<|im_end|>
<|im_start|>user
Write a SQLite SELECT query that answers this Arabic question.
Output ONLY the SQL query, nothing else.

Table: {table_name}
Columns: {columns}
Question: {question}<|im_end|>
<|im_start|>assistant
```sql
SELECT""",
)

EXPLAIN_PROMPT_EN = PromptTemplate(
    input_variables=["question", "sql", "summary"],
    template="""<|im_start|>system
You are a data analyst.<|im_end|>
<|im_start|>user
Explain this data result in 2 sentences.

Question: {question}
SQL: {sql}
Result: {summary}<|im_end|>
<|im_start|>assistant
""",
)

EXPLAIN_PROMPT_AR = PromptTemplate(
    input_variables=["question", "sql", "summary"],
    template="""<|im_start|>system
You are a data analyst.<|im_end|>
<|im_start|>user
Explain this data result in 2 sentences in Arabic.

Question: {question}
SQL: {sql}
Result: {summary}<|im_end|>
<|im_start|>assistant
""",
)


def _extract_sql(raw):
    raw = raw.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"(SELECT\s.+?)(?:;|$)", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + ";"
    if not raw.upper().startswith("SELECT"):
        raw = "SELECT " + raw
    raw = raw.split(";")[0].strip() + ";"
    return raw


class TextToSQL:

    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct", device="cpu", max_new_tokens=256):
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
        key = language + "_sql"
        if key not in self._chains:
            prompt = SQL_PROMPT_AR if language == "ar" else SQL_PROMPT_EN
            self._chains[key] = prompt | self._get_llm() | StrOutputParser()
        return self._chains[key]

    def explain_chain(self, language="en"):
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
        return raw.strip()
