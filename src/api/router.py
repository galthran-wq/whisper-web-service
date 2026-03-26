from fastapi import APIRouter

from src.api.endpoints import health, transcribe

router = APIRouter()
router.include_router(health.router, tags=["health"])
router.include_router(transcribe.router, tags=["transcription"])
