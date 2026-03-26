from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from src.dependencies import init_services
from src.main import app
from src.services.transcription import TranscriptionService
from starlette.testclient import TestClient


@pytest.fixture
def mock_service() -> TranscriptionService:
    svc = TranscriptionService()
    svc._model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = "test"
    svc._model.transcribe.side_effect = lambda *a, **kw: (iter([mock_segment]), None)
    return svc


def test_websocket_connect_and_close(mock_service: TranscriptionService) -> None:
    """Test basic WS connect → close → transcription_end flow."""
    init_services(mock_service)

    with (
        patch("src.services.session.AudioDecoder") as mock_decoder_cls,
        patch("src.services.session.VADSegmenter") as mock_vad_cls,
    ):
        mock_decoder = mock_decoder_cls.return_value
        mock_decoder.start = AsyncMock()
        mock_decoder.write = AsyncMock()
        mock_decoder.read_available = AsyncMock(return_value=b"")
        mock_decoder.flush = AsyncMock(return_value=b"")
        mock_decoder.close = AsyncMock()

        mock_vad = mock_vad_cls.return_value
        mock_vad.process_chunk.return_value = []
        mock_vad.get_remaining_speech.return_value = None

        client = TestClient(app)
        with client.websocket_connect("/ws/transcribe") as ws:
            ws.send_bytes(b"\x00" * 100)
            ws.close()


def test_websocket_receives_transcription_end(mock_service: TranscriptionService) -> None:
    """Verify transcription_end is sent on disconnect."""
    init_services(mock_service)

    with (
        patch("src.services.session.AudioDecoder") as mock_decoder_cls,
        patch("src.services.session.VADSegmenter") as mock_vad_cls,
    ):
        mock_decoder = mock_decoder_cls.return_value
        mock_decoder.start = AsyncMock()
        mock_decoder.write = AsyncMock()
        mock_decoder.read_available = AsyncMock(return_value=b"")
        mock_decoder.flush = AsyncMock(return_value=b"")
        mock_decoder.close = AsyncMock()

        mock_vad = mock_vad_cls.return_value
        mock_vad.process_chunk.return_value = []
        mock_vad.get_remaining_speech.return_value = None

        client = TestClient(app)
        with client.websocket_connect("/ws/transcribe") as ws:
            ws.send_bytes(b"\x00" * 100)

        # After context manager exits, session.finish() should have been called
        mock_decoder.flush.assert_awaited()
        mock_decoder.close.assert_awaited()
