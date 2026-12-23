import logging
import os
import tempfile
import threading
from typing import Optional

import numpy as np
import whisper

logger = logging.getLogger("ai-service")

_model_lock = threading.Lock()
_model_cache: dict[str, whisper.Whisper] = {}


def get_whisper_model(model_name: str = "tiny") -> whisper.Whisper:
    """Whisper modelini tekil (singleton) olarak yükler ve önbelleğe alır."""
    with _model_lock:
        if model_name not in _model_cache:
            logger.info(f"Whisper modeli yükleniyor: {model_name}")
            _model_cache[model_name] = whisper.load_model(model_name)
        return _model_cache[model_name]


def _normalize_language(language: Optional[str]) -> Optional[str]:
    if not language or not language.strip():
        return None
    # Whisper ISO 639-1 dil kodunu bekler (ör. "tr-TR" -> "tr")
    return language.strip().split("-")[0].lower()


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "chunk.webm",
    language: Optional[str] = "tr-TR",
    model_name: str = "tiny",
) -> str:
    """HTTP üzerinden gelen ses dosyasını (webm, wav vb.) Whisper ile metne dönüştürür."""
    if not audio_bytes:
        return ""

    _, ext = os.path.splitext(filename or "chunk.webm")
    suffix = ext if ext else ".webm"
    normalized_lang = _normalize_language(language)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        model = get_whisper_model(model_name)
        options: dict = {"fp16": False}
        if normalized_lang:
            options["language"] = normalized_lang

        result = model.transcribe(tmp_path, **options)
        return result.get("text", "").strip()
    except Exception as e:
        logger.error(f"Ses dosyası transkripsiyon hatası: {e}", exc_info=True)
        return ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class StreamingSTTService:
    def __init__(self, model_name: str = "tiny", language: Optional[str] = None):
        self.model = get_whisper_model(model_name)
        self.language = _normalize_language(language)
        self.audio_buffer = bytearray()
        self.SAMPLE_RATE = 16000
        self.BUFFER_SECONDS = 5
        self.BUFFER_SIZE = self.SAMPLE_RATE * 2 * self.BUFFER_SECONDS

    def _process_buffer(self) -> str:
        if not self.audio_buffer:
            return ""

        try:
            audio_np = np.frombuffer(self.audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
            options: dict = {"fp16": False}
            if self.language:
                options["language"] = self.language
            result = self.model.transcribe(audio_np, **options)
            transcribed_text = result.get("text", "").strip()

            self.audio_buffer.clear()
            return transcribed_text
        except Exception as e:
            logger.error(f"Whisper transkripsiyon hatası: {e}", exc_info=True)
            self.audio_buffer.clear()
            return ""

    def process_audio_chunk(self, audio_chunk: bytes) -> Optional[str]:
        self.audio_buffer.extend(audio_chunk)

        if len(self.audio_buffer) >= self.BUFFER_SIZE:
            return self._process_buffer()

        return None

    def finalize_stream(self) -> str:
        return self._process_buffer()
