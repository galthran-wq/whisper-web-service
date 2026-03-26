import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from src.config import Settings
from src.services.session import TranscriptionSession
from src.services.transcription import TranscriptionService


@pytest.fixture
def mock_service() -> TranscriptionService:
    svc = TranscriptionService()
    svc._model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = "test text"
    svc._model.transcribe.side_effect = lambda *a, **kw: (iter([mock_segment]), None)
    return svc


@pytest.fixture
def settings() -> Settings:
    return Settings(
        vad_threshold=0.5,
        vad_min_silence_ms=500,
        max_segment_sec=30.0,
        partial_interval_sec=1.5,
    )


@pytest.fixture
def send_mock() -> AsyncMock:
    return AsyncMock()


async def test_session_lifecycle(
    mock_service: TranscriptionService,
    settings: Settings,
    send_mock: AsyncMock,
) -> None:
    """Test that finish sends transcription_end."""
    session = TranscriptionSession(
        transcription_service=mock_service,
        settings=settings,
        send_callback=send_mock,
        session_id="test-session",
    )

    with (
        patch("src.services.session.AudioDecoder") as mock_decoder_cls,
        patch("src.services.session.VADSegmenter") as mock_vad_cls,
    ):
        mock_decoder = mock_decoder_cls.return_value
        mock_decoder.start = AsyncMock()
        mock_decoder.flush = AsyncMock(return_value=b"")
        mock_decoder.close = AsyncMock()

        mock_vad = mock_vad_cls.return_value
        mock_vad.get_remaining_speech.return_value = None

        session._decoder = mock_decoder
        await session.start()
        session._vad = mock_vad

        await session.finish()
        await session.close()

    assert send_mock.call_count >= 1
    last_call = send_mock.call_args_list[-1]
    msg = json.loads(last_call[0][0])
    assert msg["type"] == "transcription_end"


async def test_session_close_after_finish_error(
    mock_service: TranscriptionService,
    settings: Settings,
    send_mock: AsyncMock,
) -> None:
    """close() must run even if finish() raises."""
    session = TranscriptionSession(
        transcription_service=mock_service,
        settings=settings,
        send_callback=send_mock,
        session_id="test-session",
    )

    with (
        patch("src.services.session.AudioDecoder") as mock_decoder_cls,
        patch("src.services.session.VADSegmenter") as mock_vad_cls,
    ):
        mock_decoder = mock_decoder_cls.return_value
        mock_decoder.start = AsyncMock()
        mock_decoder.flush = AsyncMock(side_effect=RuntimeError("boom"))
        mock_decoder.close = AsyncMock()

        mock_vad = mock_vad_cls.return_value
        mock_vad.get_remaining_speech.return_value = None

        session._decoder = mock_decoder
        await session.start()
        session._vad = mock_vad

        try:
            await session.finish()
        except RuntimeError:
            pass
        finally:
            await session.close()

        mock_decoder.close.assert_awaited_once()
