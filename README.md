# Voice-Based Data Analysis System 🎙️

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-purple)](https://langchain.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Analyze datasets with **voice commands** in **English or Arabic** — no SQL knowledge needed.

## Pipeline

```
🎤 Voice  →  Faster-Whisper  →  LangChain (Qwen2.5-0.5B)  →  SQLite3  →  📊 Result
```

## Project structure

```
week5/
├── notebook.ipynb          ← Full pipeline in notebook cells (run this)
├── app/
│   ├── speech_to_text.py   ← SpeechToText   (Faster-Whisper)
│   ├── text_to_sql.py      ← TextToSQL       (LangChain LCEL)
│   ├── sql_executor.py     ← SQLExecutor     (SQLite3)
│   ├── pipeline.py         ← VoiceAnalysisPipeline
│   └── main.py             ← FastAPI app
├── data/
│   └── sample.csv
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1 — install
pip install -r requirements.txt

# 2a — run the notebook
jupyter notebook notebook.ipynb

# 2b — OR run the API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# then open http://localhost:8000/docs
```

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload CSV / Excel dataset |
| `GET` | `/schema` | Dataset schema + sample rows |
| `POST` | `/transcribe` | Audio → text (Faster-Whisper) |
| `POST` | `/query/text` | Text question → SQL → result |
| `POST` | `/query/voice` | Audio → full pipeline → result |

## LangChain chain

```python
PromptTemplate | HuggingFacePipeline | StrOutputParser
```

Separate chains for English and Arabic. Expose raw chain via `t2s.sql_chain('en')`.

## Technologies

| Component | Technology |
|-----------|-----------|
| Speech-to-Text | `faster-whisper` (HuggingFace Whisper) |
| LLM | `Qwen/Qwen2.5-0.5B-Instruct` via LangChain |
| Database | Python `sqlite3` |
| API | FastAPI |
| Languages | English + Arabic |
