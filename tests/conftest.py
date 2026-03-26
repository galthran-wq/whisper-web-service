from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from src.services.transcription import TranscriptionService


@pytest.fixture
def mock_transcription_service() -> TranscriptionService:
    service = TranscriptionService()
    service._model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = "test transcription"
    service._model.transcribe.side_effect = lambda *a, **kw: (iter([mock_segment]), None)
    return service


@pytest.fixture
def patched_app(mock_transcription_service: TranscriptionService) -> AsyncIterator[None]:
    """Patch lifespan to skip model loading and inject mock service."""
    from src.dependencies import init_services

    init_services(mock_transcription_service)
    yield


@pytest.fixture
async def client(patched_app: None) -> AsyncIterator[AsyncClient]:
    from src.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
