import asyncio
from unittest.mock import MagicMock

import pytest
from src.services.transcription import TranscriptionService


@pytest.fixture
def service() -> TranscriptionService:
    svc = TranscriptionService()
    svc._model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = "hello world"
    svc._model.transcribe.side_effect = lambda *a, **kw: (iter([mock_segment]), None)
    return svc


async def test_is_loaded_false() -> None:
    svc = TranscriptionService()
    assert not svc.is_loaded


async def test_is_loaded_true(service: TranscriptionService) -> None:
    assert service.is_loaded


async def test_transcribe_returns_text(service: TranscriptionService) -> None:
    pcm = b"\x00\x00" * 16000
    result = await service.transcribe(pcm)
    assert result == "hello world"
    service._model.transcribe.assert_called_once()


async def test_transcribe_with_language(service: TranscriptionService) -> None:
    pcm = b"\x00\x00" * 16000
    await service.transcribe(pcm, language="ru")
    call_kwargs = service._model.transcribe.call_args
    assert call_kwargs[1]["language"] == "ru"


async def test_try_transcribe_returns_none_when_locked(service: TranscriptionService) -> None:
    async with service._lock:
        result = await service.try_transcribe(b"\x00\x00" * 100)
        assert result is None


async def test_try_transcribe_returns_text_when_free(service: TranscriptionService) -> None:
    pcm = b"\x00\x00" * 16000
    result = await service.try_transcribe(pcm)
    assert result == "hello world"


async def test_concurrent_transcriptions_serialized(service: TranscriptionService) -> None:
    """Verify that concurrent transcribe calls are serialized via the lock."""
    call_order: list[int] = []
    original_transcribe = service._transcribe_sync

    def slow_transcribe(pcm_audio: bytes, language: str | None) -> str:
        call_order.append(len(call_order))
        return original_transcribe(pcm_audio, language)

    service._transcribe_sync = slow_transcribe  # type: ignore[assignment]

    pcm = b"\x00\x00" * 16000
    results = await asyncio.gather(
        service.transcribe(pcm),
        service.transcribe(pcm),
    )
    assert len(results) == 2
    assert call_order == [0, 1]
