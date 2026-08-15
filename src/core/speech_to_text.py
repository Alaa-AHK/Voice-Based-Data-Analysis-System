"""
Speech-to-Text Module
Uses Faster-Whisper (HuggingFace) for multilingual speech recognition.
Supports English and Arabic (and many other languages).
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SpeechToText:
    """
    Wraps Faster-Whisper for speech recognition.

    Faster-Whisper is a reimplementation of OpenAI's Whisper using CTranslate2,
    making it 4x faster and more memory-efficient than the original.

    HuggingFace Model: faster-whisper uses models converted from:
    - openai/whisper-small  (good balance)
    - openai/whisper-medium (better Arabic support)
    - openai/whisper-large-v3 (best quality)

    The model is downloaded from HuggingFace automatically on first use.
    """

    # Supported model sizes — these map to HuggingFace converted checkpoints
    VALID_MODELS = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
    ):
        """
        Initialize Faster-Whisper model.

        Args:
            model_size: Whisper model size. For Arabic support, 'medium' or larger recommended.
            device: 'cpu', 'cuda', or 'auto' (auto-selects GPU if available).
            compute_type: 'float32', 'float16', 'int8', or 'auto'.
        """
        self.model_size = model_size
        self.device = self._resolve_device(device)
        self.compute_type = self._resolve_compute_type(compute_type, self.device)
        self._model = None  # Lazy loading

        logger.info(
            f"SpeechToText initialized | model={model_size} | "
            f"device={self.device} | compute_type={self.compute_type}"
        )

    # ─── Private helpers ──────────────────────────────────────────────────────── #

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

    def _load_model(self):
        """Lazy-load the Faster-Whisper model on first use."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        logger.info(f"Loading Faster-Whisper model '{self.model_size}' from HuggingFace...")
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info("Faster-Whisper model loaded successfully.")

    # ─── Public API ──────────────────────────────────────────────────────────── #

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        beam_size: int = 5,
    ) -> tuple[str, str, Optional[float]]:
        """
        Transcribe an audio file to text.

        Args:
            audio_path: Path to the audio file (WAV, MP3, M4A, OGG, FLAC).
            language: Optional language code ('en', 'ar', etc.). None = auto-detect.
            beam_size: Beam size for decoding (higher = more accurate, slower).

        Returns:
            Tuple of (transcribed_text, detected_language, avg_log_prob)
        """
        self._load_model()

        kwargs = {"beam_size": beam_size}
        if language and language != "auto":
            kwargs["language"] = language

        segments, info = self._model.transcribe(audio_path, **kwargs)

        # Collect all segments into a single string
        full_text = " ".join(seg.text.strip() for seg in segments).strip()
        detected_lang = info.language
        confidence = getattr(info, "language_probability", None)

        logger.info(
            f"Transcription complete | lang={detected_lang} | "
            f"confidence={confidence:.2f if confidence else 'N/A'} | "
            f"text='{full_text[:80]}...'"
        )

        return full_text, detected_lang, confidence

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        file_extension: str = "wav",
        language: Optional[str] = None,
    ) -> tuple[str, str, Optional[float]]:
        """
        Transcribe audio from bytes (e.g., from an API upload).

        Args:
            audio_bytes: Raw audio bytes.
            file_extension: Audio format extension ('wav', 'mp3', etc.).
            language: Optional language hint.

        Returns:
            Tuple of (transcribed_text, detected_language, confidence)
        """
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=f".{file_extension}"
        ) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe_file(tmp_path, language=language)
        finally:
            os.unlink(tmp_path)
