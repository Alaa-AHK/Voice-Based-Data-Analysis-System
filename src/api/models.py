"""
Pydantic Request/Response Models
"""
from typing import Any, Optional
from pydantic import BaseModel, Field


# ─── Request Models ──────────────────────────────────────────────────────────── #

class TextQueryRequest(BaseModel):
    """Request model for text-based queries."""

    question: str = Field(
        ...,
        description="Natural language question about the dataset (English or Arabic)",
        examples=["What is the average salary by department?",
                  "ما هو متوسط الراتب لكل قسم؟"],
    )
    language: str = Field(
        default="auto",
        description="Language hint: 'en', 'ar', or 'auto' for automatic detection",
        examples=["en", "ar", "auto"],
    )


# ─── Response Models ─────────────────────────────────────────────────────────── #

class TranscriptionResponse(BaseModel):
    """Response for speech-to-text conversion."""

    transcribed_text: str = Field(..., description="Text transcribed from audio")
    detected_language: str = Field(..., description="Detected language code (e.g. 'en', 'ar')")
    confidence: Optional[float] = Field(None, description="Transcription confidence score")


class SQLGenerationResponse(BaseModel):
    """Response for SQL query generation."""

    sql_query: str = Field(..., description="Generated SQL query")
    original_question: str = Field(..., description="Original question")


class QueryResult(BaseModel):
    """Final query result with data and explanation."""

    question: str = Field(..., description="Original question asked")
    sql_query: str = Field(..., description="SQL query that was executed")
    columns: list[str] = Field(..., description="Column names in result")
    data: list[list[Any]] = Field(..., description="Result rows")
    row_count: int = Field(..., description="Number of rows returned")
    explanation: str = Field(..., description="Human-readable explanation of the results")
    language: str = Field(..., description="Language used")


class VoiceQueryResponse(BaseModel):
    """Full pipeline response for voice-based queries."""

    transcribed_text: str = Field(..., description="Transcribed voice input")
    detected_language: str = Field(..., description="Detected language")
    sql_query: str = Field(..., description="Generated SQL query")
    columns: list[str] = Field(..., description="Column names in result")
    data: list[list[Any]] = Field(..., description="Result rows")
    row_count: int = Field(..., description="Number of rows returned")
    explanation: str = Field(..., description="Human-readable explanation of the results")


class DatasetSchemaResponse(BaseModel):
    """Schema information for the uploaded dataset."""

    table_name: str = Field(..., description="SQLite table name")
    columns: list[dict] = Field(..., description="Column names and types")
    row_count: int = Field(..., description="Total number of rows")
    sample_data: list[dict] = Field(..., description="First 5 rows as sample")


class UploadResponse(BaseModel):
    """Response after a successful dataset upload."""

    message: str
    table_name: str
    columns: list[str]
    row_count: int
    file_name: str


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
