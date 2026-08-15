"""
FastAPI Routes
==============
All REST API endpoints for the Voice-Based Data Analysis System.
"""
from __future__ import annotations

import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.models   import (
    DatasetSchemaResponse,
    QueryResult,
    TextQueryRequest,
    TranscriptionResponse,
    UploadResponse,
    VoiceQueryResponse,
)
from src.pipeline     import VoiceAnalysisPipeline
from src.sql_executor import SQLExecutor

router = APIRouter()

# ──────────────────────────────────────────────────────────────────────────── #
# Singleton instances (lazy-initialised on first request)
# ──────────────────────────────────────────────────────────────────────────── #

_pipeline: VoiceAnalysisPipeline | None = None
_executor: SQLExecutor | None = None


def _get_pipeline() -> VoiceAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VoiceAnalysisPipeline()
    return _pipeline


def _get_executor() -> SQLExecutor:
    global _executor
    if _executor is None:
        _executor = SQLExecutor()
    return _executor


# ──────────────────────────────────────────────────────────────────────────── #
# Dataset
# ──────────────────────────────────────────────────────────────────────────── #

@router.post("/upload", response_model=UploadResponse, tags=["Dataset"])
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or Excel dataset — loaded into an in-memory SQLite3 database."""
    if not file.filename:
        raise HTTPException(400, "No file provided.")

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in {"csv", "xlsx", "xls"}:
        raise HTTPException(400, f"Unsupported file type '.{ext}'. Use CSV or Excel.")

    contents = await file.read()
    executor = _get_executor()

    try:
        table_name, columns, row_count = executor.load_dataset(
            data=contents, file_extension=ext, file_name=file.filename
        )
    except Exception as exc:
        raise HTTPException(422, f"Failed to parse dataset: {exc}") from exc

    return UploadResponse(
        message="Dataset loaded into SQLite successfully.",
        table_name=table_name,
        columns=columns,
        row_count=row_count,
        file_name=file.filename,
    )


@router.get("/schema", response_model=DatasetSchemaResponse, tags=["Dataset"])
async def get_schema():
    """Return schema (columns, types, sample rows) of the loaded dataset."""
    executor = _get_executor()
    try:
        return executor.get_schema()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


# ──────────────────────────────────────────────────────────────────────────── #
# Speech-to-Text
# ──────────────────────────────────────────────────────────────────────────── #

@router.post("/transcribe", response_model=TranscriptionResponse, tags=["Speech-to-Text"])
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file (WAV, MP3, M4A, OGG, FLAC)"),
):
    """Convert an audio file to text using Faster-Whisper (supports English & Arabic)."""
    pipeline = _get_pipeline()
    audio_bytes = await audio.read()

    suffix = "." + (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        text, lang, conf = pipeline.stt.transcribe_file(tmp_path)
    except Exception as exc:
        raise HTTPException(500, f"Transcription failed: {exc}") from exc
    finally:
        os.unlink(tmp_path)

    return TranscriptionResponse(
        transcribed_text=text,
        detected_language=lang,
        confidence=conf,
    )


# ──────────────────────────────────────────────────────────────────────────── #
# Queries
# ──────────────────────────────────────────────────────────────────────────── #

@router.post("/query/text", response_model=QueryResult, tags=["Query"])
async def query_by_text(request: TextQueryRequest):
    """
    Ask a question in natural language (English or Arabic).
    LLM generates SQL → SQLite3 executes it → returns result + explanation.
    """
    pipeline = _get_pipeline()
    executor = _get_executor()

    try:
        schema = executor.get_schema()
    except RuntimeError:
        raise HTTPException(
            400,
            "No dataset loaded. POST a CSV/Excel file to /upload first.",
        )

    try:
        result = pipeline.run_text_query(
            question=request.question,
            schema=schema,
            executor=executor,
            language=request.language,
        )
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc

    return QueryResult(**result)


@router.post("/query/voice", response_model=VoiceQueryResponse, tags=["Query"])
async def query_by_voice(
    audio: UploadFile = File(..., description="Audio file with your spoken question"),
):
    """
    Full pipeline: audio → Faster-Whisper → LLM → SQLite3 → result.
    Supports English and Arabic voice input.
    """
    pipeline = _get_pipeline()
    executor = _get_executor()

    try:
        schema = executor.get_schema()
    except RuntimeError:
        raise HTTPException(
            400,
            "No dataset loaded. POST a CSV/Excel file to /upload first.",
        )

    audio_bytes = await audio.read()
    suffix = "." + (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        result = pipeline.run_voice_query(
            audio_path=tmp_path,
            schema=schema,
            executor=executor,
        )
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        os.unlink(tmp_path)

    return VoiceQueryResponse(**result)
