"""
FastAPI Routes — All API Endpoints
"""
import io
import tempfile
import os

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.models import (
    DatasetSchemaResponse,
    QueryResult,
    TextQueryRequest,
    TranscriptionResponse,
    UploadResponse,
    VoiceQueryResponse,
)
from src.core.pipeline import VoiceAnalysisPipeline
from src.core.sql_executor import SQLExecutor

# ─── Router Setup ────────────────────────────────────────────────────────────── #

router = APIRouter()

# Global state (for Kaggle / notebook use; in production use a proper DB session)
_pipeline: VoiceAnalysisPipeline | None = None
_executor: SQLExecutor | None = None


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


# ─── Dataset Upload ──────────────────────────────────────────────────────────── #

@router.post("/upload", response_model=UploadResponse, tags=["Dataset"])
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a CSV or Excel dataset.
    The dataset is loaded into an in-memory SQLite3 database for querying.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in {"csv", "xlsx", "xls"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Use CSV or Excel.",
        )

    contents = await file.read()
    executor = get_executor()

    try:
        table_name, columns, row_count = executor.load_dataset(
            data=contents, file_extension=ext, file_name=file.filename
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to load dataset: {exc}") from exc

    return UploadResponse(
        message="Dataset uploaded and loaded into SQLite successfully.",
        table_name=table_name,
        columns=columns,
        row_count=row_count,
        file_name=file.filename,
    )


# ─── Schema ─────────────────────────────────────────────────────────────────── #

@router.get("/schema", response_model=DatasetSchemaResponse, tags=["Dataset"])
async def get_schema():
    """
    Get the schema of the currently loaded dataset, including column names,
    data types, row count, and a sample of the first 5 rows.
    """
    executor = get_executor()
    try:
        schema = executor.get_schema()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return schema


# ─── Audio Transcription ─────────────────────────────────────────────────────── #

@router.post("/transcribe", response_model=TranscriptionResponse, tags=["Speech-to-Text"])
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file (WAV, MP3, M4A, OGG, FLAC)"),
):
    """
    Transcribe an audio file to text using Faster-Whisper.
    Supports English and Arabic (auto-detected).
    """
    pipeline = get_pipeline()
    audio_bytes = await audio.read()

    # Write to a temp file (faster-whisper needs a file path)
    suffix = "." + (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        text, lang, confidence = pipeline.stt.transcribe_file(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        os.unlink(tmp_path)

    return TranscriptionResponse(
        transcribed_text=text,
        detected_language=lang,
        confidence=confidence,
    )


# ─── Text Query ──────────────────────────────────────────────────────────────── #

@router.post("/query/text", response_model=QueryResult, tags=["Query"])
async def query_by_text(request: TextQueryRequest):
    """
    Ask a question in natural language (text). The LLM generates a SQL query,
    which is executed against the loaded dataset, and results are returned with
    an explanation.

    Supports English and Arabic questions.
    """
    pipeline = get_pipeline()
    executor = get_executor()

    try:
        schema = executor.get_schema()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded. Please upload a dataset first via POST /upload",
        ) from exc

    try:
        result = pipeline.run_text_query(
            question=request.question,
            schema=schema,
            executor=executor,
            language=request.language,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result


# ─── Voice Query (Full Pipeline) ─────────────────────────────────────────────── #

@router.post("/query/voice", response_model=VoiceQueryResponse, tags=["Query"])
async def query_by_voice(
    audio: UploadFile = File(..., description="Audio file with your question (WAV, MP3, M4A, OGG, FLAC)"),
):
    """
    Full pipeline endpoint:
    1. Transcribes audio with Faster-Whisper
    2. Generates SQL from transcription using LLM
    3. Executes SQL on the loaded dataset
    4. Returns results with explanation

    Supports English and Arabic voice.
    """
    pipeline = get_pipeline()
    executor = get_executor()

    try:
        schema = executor.get_schema()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded. Please upload a dataset first via POST /upload",
        ) from exc

    audio_bytes = await audio.read()
    suffix = "." + (audio.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        response = pipeline.run_voice_query(
            audio_path=tmp_path,
            schema=schema,
            executor=executor,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)

    return response
