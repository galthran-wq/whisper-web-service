import shutil

import pytest
from src.services.audio_decoder import AudioDecoder


@pytest.fixture
def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


async def test_start_and_close() -> None:
    decoder = AudioDecoder()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    await decoder.start()
    assert decoder._process is not None
    assert decoder._process.returncode is None
    await decoder.close()
    assert decoder._process.returncode is not None


async def test_close_without_start() -> None:
    decoder = AudioDecoder()
    await decoder.close()


async def test_read_available_empty() -> None:
    decoder = AudioDecoder()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    await decoder.start()
    result = await decoder.read_available()
    assert result == b""
    await decoder.close()


async def test_flush_returns_bytes() -> None:
    decoder = AudioDecoder()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    await decoder.start()
    result = await decoder.flush()
    assert isinstance(result, bytes)
    await decoder.close()
