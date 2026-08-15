"""
Voice-Based Data Analysis System — src package

Flat layout (one class per file):

    src/
    ├── speech_to_text.py   →  SpeechToText        (Faster-Whisper STT)
    ├── text_to_sql.py      →  TextToSQL            (HuggingFace LLM)
    ├── sql_executor.py     →  SQLExecutor          (SQLite3 engine)
    ├── pipeline.py         →  VoiceAnalysisPipeline (orchestrator)
    ├── models.py           →  Pydantic API schemas
    ├── routes.py           →  FastAPI router
    └── main.py             →  FastAPI app entry point
"""

from src.speech_to_text import SpeechToText
from src.text_to_sql    import TextToSQL
from src.sql_executor   import SQLExecutor
from src.pipeline       import VoiceAnalysisPipeline

__all__ = [
    "SpeechToText",
    "TextToSQL",
    "SQLExecutor",
    "VoiceAnalysisPipeline",
]
