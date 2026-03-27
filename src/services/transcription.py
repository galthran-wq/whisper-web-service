import asyncio

import numpy as np
import structlog
from faster_whisper import WhisperModel

logger = structlog.get_logger()


class TranscriptionService:
    """Singleton Whisper model with asyncio Lock for thread-safe concurrent access."""

    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._lock = asyncio.Lock()

    def load_model(
        self,
        model_size: str,
        compute_type: str,
        device: str,
        cpu_threads: int,
        cache_dir: str,
    ) -> None:
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=cache_dir,
        )
        logger.info(
            "whisper_model_loaded",
            model_size=model_size,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def transcribe(self, pcm_audio: bytes, language: str | None = None) -> str:
        async with self._lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._transcribe_sync, pcm_audio, language)

    async def try_transcribe(self, pcm_audio: bytes, language: str | None = None) -> str | None:
        """Opportunistic transcription — returns None if lock is busy (for partials)."""
        if self._lock.locked():
            return None
        async with self._lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._transcribe_sync, pcm_audio, language)

    def _transcribe_sync(self, pcm_audio: bytes, language: str | None) -> str:
        assert self._model is not None
        audio = np.frombuffer(pcm_audio, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
