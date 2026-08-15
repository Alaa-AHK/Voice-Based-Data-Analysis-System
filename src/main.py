"""
FastAPI Application — Voice-Based Data Analysis System
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.routes import router

app = FastAPI(
    title="Voice-Based Data Analysis System",
    description=(
        "Converts voice commands (English & Arabic) into SQL queries "
        "and returns structured data analysis results.\n\n"
        "**Pipeline:** Voice → Faster-Whisper → Text → LangChain LLM → SQL → SQLite3 → Result"
    ),
    version="2.0.0",
    contact={"name": "NLP Week 5 Project"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "🎙️ Voice-Based Data Analysis System",
        "version": "2.0.0",
        "llm_backend": "LangChain + HuggingFace (google/flan-t5-large)",
        "stt_backend": "Faster-Whisper",
        "db_backend":  "SQLite3",
        "languages":   ["English", "Arabic"],
        "docs":        "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy"}


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
