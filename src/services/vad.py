import asyncio
import enum
from functools import partial
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray
from silero_vad import load_silero_vad

logger = structlog.get_logger()

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
WINDOW_BYTES = WINDOW_SAMPLES * 2  # 16-bit PCM = 2 bytes per sample


class VADEvent(enum.Enum):
    SILENCE = "silence"
    SPEECH_CONTINUES = "speech_continues"
    PHRASE_END = "phrase_end"
    FORCE_TRANSCRIBE = "force_transcribe"


class VADSegmenter:
    @classmethod
    async def create(
        cls,
        threshold: float = 0.5,
        min_silence_ms: int = 500,
        max_segment_sec: float = 30.0,
    ) -> "VADSegmenter":
        loop = asyncio.get_running_loop()
        model = await loop.run_in_executor(None, partial(load_silero_vad, onnx=True))
        return cls(
            threshold=threshold,
            min_silence_ms=min_silence_ms,
            max_segment_sec=max_segment_sec,
            model=model,
        )

    def __init__(
        self,
        threshold: float = 0.5,
        min_silence_ms: int = 500,
        max_segment_sec: float = 30.0,
        model: Any | None = None,
    ) -> None:
        self._threshold = threshold
        self._min_silence_samples = int(min_silence_ms * SAMPLE_RATE / 1000)
        self._max_segment_samples = int(max_segment_sec * SAMPLE_RATE)

        self._model = model if model is not None else load_silero_vad(onnx=True)

        self._in_speech = False
        self._speech_buffer = bytearray()
        self._speech_only_samples = 0
        self._silence_samples = 0
        self._pcm_remainder = b""

    def process_chunk(self, pcm_bytes: bytes) -> list[tuple[VADEvent, bytes]]:
        data = self._pcm_remainder + pcm_bytes
        events: list[tuple[VADEvent, bytes]] = []
        offset = 0

        while offset + WINDOW_BYTES <= len(data):
            window = data[offset : offset + WINDOW_BYTES]
            offset += WINDOW_BYTES

            audio = np.frombuffer(window, dtype=np.int16).astype(np.float32) / 32768.0
            prob = self._run_vad(audio)

            if prob >= self._threshold:
                self._silence_samples = 0
                self._speech_buffer.extend(window)
                self._speech_only_samples += WINDOW_SAMPLES

                if not self._in_speech:
                    self._in_speech = True

                if len(self._speech_buffer) // 2 >= self._max_segment_samples:
                    events.append((VADEvent.FORCE_TRANSCRIBE, bytes(self._speech_buffer)))
                    self._reset_segment()
            else:
                if self._in_speech:
                    self._silence_samples += WINDOW_SAMPLES
                    self._speech_buffer.extend(window)

                    if len(self._speech_buffer) // 2 >= self._max_segment_samples:
                        events.append((VADEvent.FORCE_TRANSCRIBE, bytes(self._speech_buffer)))
                        self._reset_segment()
                    elif self._silence_samples >= self._min_silence_samples:
                        events.append((VADEvent.PHRASE_END, bytes(self._speech_buffer)))
                        self._reset_segment()

        self._pcm_remainder = data[offset:]

        if not events and self._in_speech and len(self._speech_buffer) > 0:
            events.append((VADEvent.SPEECH_CONTINUES, bytes(self._speech_buffer)))

        if not events and not self._in_speech:
            events.append((VADEvent.SILENCE, b""))

        return events

    def get_remaining_speech(self) -> bytes | None:
        if self._in_speech and len(self._speech_buffer) > 0:
            speech = bytes(self._speech_buffer)
            self._reset_segment()
            return speech
        return None

    def _run_vad(self, audio: NDArray[np.float32]) -> float:
        import torch

        tensor = torch.from_numpy(audio)
        result: float = self._model(tensor, SAMPLE_RATE).item()
        return result

    def _reset_segment(self) -> None:
        self._in_speech = False
        self._speech_buffer = bytearray()
        self._speech_only_samples = 0
        self._silence_samples = 0
        self._model.reset_states()
