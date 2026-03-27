import time
from collections.abc import Awaitable, Callable

import structlog

from src.config import Settings
from src.schemas.transcription import TranscriptionEnd, TranscriptionError, TranscriptionFinal, TranscriptionPartial
from src.services.audio_decoder import AudioDecoder, AudioDecoderError
from src.services.transcription import TranscriptionService
from src.services.vad import VADEvent, VADSegmenter

logger = structlog.get_logger()


class TranscriptionSession:
    """Orchestrates AudioDecoder + VADSegmenter + TranscriptionService for one WebSocket session."""

    def __init__(
        self,
        transcription_service: TranscriptionService,
        settings: Settings,
        send_callback: Callable[[str], Awaitable[None]],
        session_id: str,
        language: str | None = None,
    ) -> None:
        self._transcription = transcription_service
        self._settings = settings
        self._send = send_callback
        self._session_id = session_id
        self._language = language if language is not None else self._settings.language
        self._decoder = AudioDecoder()
        self._vad: VADSegmenter | None = None
        self._last_partial_time: float = 0.0

    async def start(self) -> None:
        await self._decoder.start()
        self._vad = await VADSegmenter.create(
            threshold=self._settings.vad_threshold,
            min_silence_ms=self._settings.vad_min_silence_ms,
            max_segment_sec=self._settings.max_segment_sec,
        )

    async def process_chunk(self, webm_data: bytes) -> None:
        if self._vad is None:
            return

        try:
            await self._decoder.write(webm_data)
            pcm = await self._decoder.read_available()
        except AudioDecoderError as exc:
            logger.error("decoder_error", session_id=self._session_id, error=str(exc))
            await self._send(TranscriptionError(message="Audio decoding failed").model_dump_json())
            return

        if not pcm:
            return

        events = self._vad.process_chunk(pcm)

        for event_type, audio_data in events:
            if event_type in (VADEvent.PHRASE_END, VADEvent.FORCE_TRANSCRIBE):
                await self._transcribe_and_send_final(audio_data)
            elif event_type == VADEvent.SPEECH_CONTINUES:
                await self._maybe_send_partial(audio_data)

    async def finish(self) -> None:
        if self._vad is None:
            await self._send(TranscriptionEnd().model_dump_json())
            return

        try:
            try:
                remaining_pcm = await self._decoder.flush()
                if remaining_pcm:
                    events = self._vad.process_chunk(remaining_pcm)
                    for event_type, audio_data in events:
                        if event_type in (VADEvent.PHRASE_END, VADEvent.FORCE_TRANSCRIBE):
                            await self._transcribe_and_send_final(audio_data)
            except AudioDecoderError:
                pass

            remaining_speech = self._vad.get_remaining_speech()
            if remaining_speech:
                await self._transcribe_and_send_final(remaining_speech)
        finally:
            await self._send(TranscriptionEnd().model_dump_json())

    async def close(self) -> None:
        await self._decoder.close()

    async def _transcribe_and_send_final(self, audio_data: bytes) -> None:
        try:
            text = await self._transcription.transcribe(audio_data, self._language)
            if text:
                await self._send(TranscriptionFinal(text=text).model_dump_json())
        except Exception:
            logger.exception("transcription_error", session_id=self._session_id)
            await self._send(TranscriptionError(message="Transcription failed").model_dump_json())

    async def _maybe_send_partial(self, audio_data: bytes) -> None:
        now = time.monotonic()
        if now - self._last_partial_time < self._settings.partial_interval_sec:
            return

        try:
            text = await self._transcription.try_transcribe(audio_data, self._language)
            if text is None:
                return
            if text:
                self._last_partial_time = time.monotonic()
                await self._send(TranscriptionPartial(text=text).model_dump_json())
        except Exception:
            logger.exception("partial_transcription_error", session_id=self._session_id)
