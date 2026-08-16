"""
app/pipeline.py  —  Full pipeline: Voice → STT → LangChain → SQL → Result
"""
from app.speech_to_text import SpeechToText
from app.text_to_sql    import TextToSQL
from app.sql_executor   import SQLExecutor


def _detect_language(text):
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic > len(text) * 0.1 else "en"


def _make_summary(columns, rows):
    if not rows:
        return "No results."
    lines = [", ".join(str(v) for v in r) for r in rows[:5]]
    return f"{len(rows)} row(s). Columns: {', '.join(columns)}. Sample: {'; '.join(lines)}"


class VoiceAnalysisPipeline:

    def __init__(self, whisper_model="small", llm_model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu"):
        self.stt = SpeechToText(model_size=whisper_model, device=device)
        self.llm = TextToSQL(model_name=llm_model, device=device)

    def query_text(self, question, schema, executor, language="auto"):
        """Text question → LangChain SQL → SQLite3 → result dict."""
        if language == "auto":
            language = _detect_language(question)

        sql = self.llm.generate_sql(
            question=question,
            table_name=schema["table_name"],
            columns=schema["columns"],
            language=language,
        )

        try:
            columns, rows, row_count = executor.execute(sql)
        except Exception as e:
            print(f"SQL failed ({e}), using fallback.")
            sql = f'SELECT * FROM "{schema["table_name"]}" LIMIT 10'
            columns, rows, row_count = executor.execute(sql)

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

    def query_voice(self, audio_path, schema, executor):
        """Audio → Faster-Whisper → LangChain SQL → SQLite3 → result dict."""
        text, lang, conf = self.stt.transcribe_file(audio_path)
        result = self.query_text(text, schema, executor, language=lang)
        return {
            "transcribed_text" : text,
            "detected_language": lang,
            "confidence"       : conf,
            **{k: result[k] for k in ("sql_query", "columns", "data", "row_count", "explanation")},
        }
