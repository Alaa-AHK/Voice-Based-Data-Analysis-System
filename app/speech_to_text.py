"""
app/speech_to_text.py  —  Speech to Text using Faster-Whisper
"""
import os
import tempfile
from faster_whisper import WhisperModel


class SpeechToText:

    def __init__(self, model_size="small", device="cpu", compute_type="int8"):
        self.model_size   = model_size
        self.device       = device
        self.compute_type = compute_type
        self._model       = None

    def _load(self):
        if not self._model:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )

    def transcribe_file(self, audio_path, language=None):
        """Returns (text, detected_language, confidence)."""
        self._load()
        segments, info = self._model.transcribe(audio_path, language=language)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language, info.language_probability

    def transcribe_bytes(self, audio_bytes, ext="wav", language=None):
        """Transcribe audio from raw bytes."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(audio_bytes)
            path = tmp.name
        try:
            return self.transcribe_file(path, language=language)
        finally:
            os.unlink(path)
