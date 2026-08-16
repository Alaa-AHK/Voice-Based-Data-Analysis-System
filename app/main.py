"""
app/main.py
-----------
FastAPI application — all routes, Pydantic models, and app config in one file.

Run
---
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Endpoints
---------
    POST /upload          Upload CSV / Excel dataset
    GET  /schema          Dataset schema + sample rows
    POST /transcribe      Audio → text  (Faster-Whisper)
    POST /query/text      Text question → SQL → result
    POST /query/voice     Audio → STT → SQL → result
    GET  /health          Health check
"""
from __future__ import annotations

import os
import tempfile
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.pipeline     import VoiceAnalysisPipeline
from app.sql_executor import SQLExecutor

# ── App ───────────────────────────────────────────────────────────────────── #

app = FastAPI(
    title="Voice-Based Data Analysis System",
    description=(
        "Converts voice commands (English & Arabic) into SQL queries and returns "
        "structured data analysis results.\n\n"
        "**Pipeline:** Voice → Faster-Whisper → LangChain LLM (Qwen/Qwen2.5-0.5B-Instruct) → SQL → SQLite3 → Result"
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ───────────────────────────────────────────────────────── #

class TextQueryRequest(BaseModel):
    question: str = Field(..., examples=["Average salary by department?", "ما هو متوسط الراتب لكل قسم؟"])
    language: str = Field(default="auto", description="'en', 'ar', or 'auto'")

class UploadResponse(BaseModel):
    message: str; table_name: str; columns: list[str]; row_count: int; file_name: str

class SchemaResponse(BaseModel):
    table_name: str; columns: list[dict]; row_count: int; sample_data: list[dict]

class TranscriptionResponse(BaseModel):
    transcribed_text: str; detected_language: str; confidence: Optional[float] = None

class QueryResult(BaseModel):
    question: str; language: str; sql_query: str
    columns: list[str]; data: list[list[Any]]; row_count: int; explanation: str

class VoiceQueryResponse(BaseModel):
    transcribed_text: str; detected_language: str
    sql_query: str; columns: list[str]; data: list[list[Any]]
    row_count: int; explanation: str

# ── Singleton instances ───────────────────────────────────────────────────── #

_pipeline : Optional[VoiceAnalysisPipeline] = None
_executor : Optional[SQLExecutor]           = None

def get_pipeline() -> VoiceAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VoiceAnalysisPipeline()
    return _pipeline

def get_executor() -> SQLExecutor:
    global _executor
    if _executor is None:
        _executor = SQLExecutor()
    return _executor

# ── Routes ────────────────────────────────────────────────────────────────── #

@app.get("/", tags=["Root"])
def root():
    return {
        "service" : "Voice-Based Data Analysis System",
        "version" : "2.0.0",
        "pipeline": "Voice → Faster-Whisper → LangChain LLM → SQL → SQLite3 → Result",
        "docs"    : "/docs",
    }

@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/upload", response_model=UploadResponse, tags=["Dataset"])
async def upload(file: UploadFile = File(...)):
    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in {"csv", "xlsx", "xls"}:
        raise HTTPException(400, f"Unsupported file type '.{ext}'. Use CSV or Excel.")
    data     = await file.read()
    executor = get_executor()
    try:
        tname, cols, n = executor.load_bytes(data, file_extension=ext, table_name=file.filename.rsplit(".", 1)[0])
    except Exception as e:
        raise HTTPException(422, str(e))
    return UploadResponse(message="Dataset loaded.", table_name=tname, columns=cols, row_count=n, file_name=file.filename)


@app.get("/schema", response_model=SchemaResponse, tags=["Dataset"])
def schema():
    try:
        return get_executor().get_schema()
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.post("/transcribe", response_model=TranscriptionResponse, tags=["Speech-to-Text"])
async def transcribe(audio: UploadFile = File(...)):
    data   = await audio.read()
    ext    = (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(data); path = tmp.name
    try:
        text, lang, conf = get_pipeline().stt.transcribe_file(path)
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        os.unlink(path)
    return TranscriptionResponse(transcribed_text=text, detected_language=lang, confidence=conf)


@app.post("/query/text", response_model=QueryResult, tags=["Query"])
def query_text(req: TextQueryRequest):
    executor = get_executor()
    try:
        schema_data = executor.get_schema()
    except RuntimeError:
        raise HTTPException(400, "No dataset loaded — POST a file to /upload first.")
    try:
        result = get_pipeline().query_text(req.question, schema_data, executor, req.language)
    except Exception as e:
        raise HTTPException(500, str(e))
    return QueryResult(**result)


@app.post("/query/voice", response_model=VoiceQueryResponse, tags=["Query"])
async def query_voice(audio: UploadFile = File(...)):
    executor = get_executor()
    try:
        schema_data = executor.get_schema()
    except RuntimeError:
        raise HTTPException(400, "No dataset loaded — POST a file to /upload first.")
    data = await audio.read()
    ext  = (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(data); path = tmp.name
    try:
        result = get_pipeline().query_voice(path, schema_data, executor)
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        os.unlink(path)
    return VoiceQueryResponse(**{k: result[k] for k in VoiceQueryResponse.model_fields})


# ── Exception handler ─────────────────────────────────────────────────────── #

@app.exception_handler(Exception)
async def global_error(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
