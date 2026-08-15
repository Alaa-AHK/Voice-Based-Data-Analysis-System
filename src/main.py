"""
Voice-Based Data Analysis System
FastAPI Application Entry Point
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router

# ─── App Configuration ─────────────────────────────────────────────────────── #

app = FastAPI(
    title="Voice-Based Data Analysis System",
    description=(
        "A fully functional voice-based data analysis system that converts "
        "voice commands (English & Arabic) into SQL queries and returns "
        "structured data analysis results."
    ),
    version="1.0.0",
    contact={
        "name": "NLP Week 5 Project",
    },
    license_info={
        "name": "MIT",
    },
)

# ─── CORS Middleware ────────────────────────────────────────────────────────── #

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Register Routers ───────────────────────────────────────────────────────── #

app.include_router(router)


# ─── Root Endpoint ──────────────────────────────────────────────────────────── #

@app.get("/", tags=["Root"])
async def root():
    """Welcome endpoint — confirms the API is running."""
    return {
        "message": "🎙️ Voice-Based Data Analysis System is running!",
        "version": "1.0.0",
        "docs": "/docs",
        "pipeline": "Voice → Faster-Whisper → Text → LLM → SQL → SQLite3 → Result",
        "languages_supported": ["English", "Arabic"],
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "voice-data-analysis"}


# ─── Exception Handlers ─────────────────────────────────────────────────────── #

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


# ─── Main ───────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
