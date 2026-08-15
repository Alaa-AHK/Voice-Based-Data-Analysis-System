"""
Pydantic API Models
===================
Request and response schemas for all FastAPI endpoints.
"""
from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────── #
# Requests
# ──────────────────────────────────────────────────────────────────────────── #

class TextQueryRequest(BaseModel):
    """Body for POST /query/text"""
    question: str = Field(
        ...,
        description="Natural-language question (English or Arabic)",
        examples=["What is the average salary by department?", "ما هو متوسط الراتب لكل قسم؟"],
    )
    language: str = Field(
        default="auto",
        description="'en', 'ar', or 'auto' for automatic detection",
    )


# ──────────────────────────────────────────────────────────────────────────── #
# Responses
# ──────────────────────────────────────────────────────────────────────────── #

class UploadResponse(BaseModel):
    """Response for POST /upload"""
    message:    str
    table_name: str
    columns:    list[str]
    row_count:  int
    file_name:  str


class DatasetSchemaResponse(BaseModel):
    """Response for GET /schema"""
    table_name:  str
    columns:     list[dict]
    row_count:   int
    sample_data: list[dict]


class TranscriptionResponse(BaseModel):
    """Response for POST /transcribe"""
    transcribed_text:  str
    detected_language: str
    confidence:        Optional[float] = None


class QueryResult(BaseModel):
    """Response for POST /query/text"""
    question:    str
    sql_query:   str
    columns:     list[str]
    data:        list[list[Any]]
    row_count:   int
    explanation: str
    language:    str


class VoiceQueryResponse(BaseModel):
    """Response for POST /query/voice"""
    transcribed_text:  str
    detected_language: str
    sql_query:         str
    columns:           list[str]
    data:              list[list[Any]]
    row_count:         int
    explanation:       str


class ErrorResponse(BaseModel):
    """Standard error body"""
    error:  str
    detail: Optional[str] = None
