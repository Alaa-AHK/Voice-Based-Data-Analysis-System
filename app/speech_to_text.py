"""
app/speech_to_text.py
---------------------
SpeechToText — wraps Faster-Whisper for multilingual speech recognition.
Supports English, Arabic, and 97 other languages (auto-detected).
Model is downloaded from HuggingFace Hub on first use.
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


class SpeechToText:
    """
    Converts audio files to text using Faster-Whisper.

    Example
    -------
    >>> stt = SpeechToText(model_size="small")
    >>> text, lang, confidence = stt.transcribe_file("question.wav")
    >>> text, lang, confidence = stt.transcribe_bytes(audio_bytes, ext="mp3")
    """

    VALID_SIZES = ("tiny", "base", "small", "medium", "large-v2", "large-v3")

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        """
        Parameters
        ----------
        model_size   : Whisper checkpoint size. Use 'medium'+ for best Arabic accuracy.
        device       : 'cpu', 'cuda', or 'auto'.
        compute_type : 'int8', 'float16', or 'auto'.
        """
        if model_size not in self.VALID_SIZES:
            raise ValueError(f"model_size must be one of {self.VALID_SIZES}")

        self.model_size   = model_size
        self.device       = self._pick_device(device)
        self.compute_type = self._pick_compute(compute_type, self.device)
        self._model       = None  # lazy-loaded on first call

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _pick_compute(compute_type: str, device: str) -> str:
        if compute_type != "auto":
            return compute_type
        return "float16" if device == "cuda" else "int8"

    def _load(self) -> None:
        """Download & load the Faster-Whisper model (once)."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ImportError("Run: pip install faster-whisper") from e

        logger.info("Loading Faster-Whisper '%s' on %s …", self.model_size, self.device)
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        beam_size: int = 5,
    ) -> tuple[str, str, Optional[float]]:
        """
        Transcribe an audio file.

        Parameters
        ----------
        audio_path : Path to WAV / MP3 / M4A / OGG / FLAC file.
        language   : Force language code ('en', 'ar', …) or None to auto-detect.
        beam_size  : Decoding beam size.

        Returns
        -------
        (transcribed_text, detected_language, language_probability)
        """
        self._load()
        kwargs: dict = {"beam_size": beam_size}
        if language and language != "auto":
            kwargs["language"] = language

        segments, info = self._model.transcribe(audio_path, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language, getattr(info, "language_probability", None)

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        ext: str = "wav",
        language: Optional[str] = None,
    ) -> tuple[str, str, Optional[float]]:
        """Transcribe audio supplied as raw bytes (e.g., from an API upload)."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(audio_bytes)
            path = tmp.name
        try:
            return self.transcribe_file(path, language=language)
        finally:
            os.unlink(path)
