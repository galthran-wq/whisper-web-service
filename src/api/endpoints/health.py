from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from src.dependencies import get_transcription_service
from src.schemas.health import HealthResponse
from src.services.transcription import TranscriptionService

router = APIRouter()


@router.get("/health")
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready")
async def readiness_check(
    transcription_service: TranscriptionService = Depends(get_transcription_service),  # noqa: B008
) -> JSONResponse:
    model_loaded = transcription_service.is_loaded
    status_code = 200 if model_loaded else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ok" if model_loaded else "loading", "model_loaded": model_loaded},
    )
