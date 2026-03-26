from src.services.transcription import TranscriptionService

_transcription_service: TranscriptionService | None = None


def init_services(transcription_service: TranscriptionService) -> None:
    global _transcription_service  # noqa: PLW0603
    _transcription_service = transcription_service


def get_transcription_service() -> TranscriptionService:
    if _transcription_service is None:
        raise RuntimeError("TranscriptionService not initialized")
    return _transcription_service
