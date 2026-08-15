"""
SpeechToText
============
Wraps Faster-Whisper (HuggingFace) for multilingual speech recognition.
Supports English, Arabic, and 97 other languages automatically.

HuggingFace model:
  openai/whisper-small  (default — fast, decent Arabic support)
  openai/whisper-medium (better Arabic accuracy)
  openai/whisper-large-v3 (best quality, slowest)

Models are downloaded automatically from HuggingFace Hub on first use.
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


class SpeechToText:
    """
    Speech-to-Text engine powered by Faster-Whisper (HuggingFace).

    Faster-Whisper is a reimplementation of OpenAI Whisper using CTranslate2,
    making it 4x faster and more memory-efficient.

    Usage::

        stt = SpeechToText(model_size="small")
        text, lang, conf = stt.transcribe_file("audio.wav")
        text, lang, conf = stt.transcribe_bytes(audio_bytes, file_extension="mp3")
    """

    VALID_MODELS = ("tiny", "base", "small", "medium", "large-v2", "large-v3")

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        """
        Args:
            model_size: Whisper model size. Use 'medium'+ for best Arabic accuracy.
            device: 'cpu', 'cuda', or 'auto' (picks GPU if available).
            compute_type: 'float32', 'float16', 'int8', or 'auto'.
        """
        if model_size not in self.VALID_MODELS:
            raise ValueError(f"model_size must be one of {self.VALID_MODELS}")

        self.model_size = model_size
        self.device = self._resolve_device(device)
        self.compute_type = self._resolve_compute_type(compute_type, self.device)
        self._model = None  # lazy-loaded on first use

        logger.info(
            "SpeechToText | model=%s | device=%s | compute_type=%s",
            model_size, self.device, self.compute_type,
        )

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _resolve_compute_type(compute_type: str, device: str) -> str:
        if compute_type != "auto":
            return compute_type
        return "float16" if device == "cuda" else "int8"

    def _load(self) -> None:
        """Lazy-load the Faster-Whisper model from HuggingFace Hub."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        logger.info("Downloading/loading Faster-Whisper '%s'…", self.model_size)
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info("Faster-Whisper model ready.")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        beam_size: int = 5,
    ) -> tuple[str, str, Optional[float]]:
        """
        Transcribe an audio file to text.

        Args:
            audio_path: Path to audio file (WAV, MP3, M4A, OGG, FLAC).
            language: Optional language code ('en', 'ar', …). ``None`` = auto-detect.
            beam_size: Beam size (higher → more accurate, slower).

        Returns:
            ``(transcribed_text, detected_language, language_probability)``
        """
        self._load()

        kwargs: dict = {"beam_size": beam_size}
        if language and language != "auto":
            kwargs["language"] = language

        segments, info = self._model.transcribe(audio_path, **kwargs)
        full_text = " ".join(seg.text.strip() for seg in segments).strip()
        detected_lang = info.language
        confidence = getattr(info, "language_probability", None)

        logger.info(
            "Transcription done | lang=%s | conf=%.2f | text='%s'",
            detected_lang,
            confidence or 0.0,
            full_text[:80],
        )
        return full_text, detected_lang, confidence

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        file_extension: str = "wav",
        language: Optional[str] = None,
    ) -> tuple[str, str, Optional[float]]:
        """
        Transcribe audio provided as raw bytes.

        Args:
            audio_bytes: Raw audio bytes.
            file_extension: Container format ('wav', 'mp3', …).
            language: Optional language hint.

        Returns:
            ``(transcribed_text, detected_language, language_probability)``
        """
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=f".{file_extension}"
        ) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe_file(tmp_path, language=language)
        finally:
            os.unlink(tmp_path)
