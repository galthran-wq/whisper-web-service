import contextlib
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from src.config import settings
from src.dependencies import get_transcription_service
from src.schemas.transcription import TranscriptionError
from src.services.session import TranscriptionSession
from src.services.transcription import TranscriptionService

logger = structlog.get_logger()

router = APIRouter()


@router.websocket("/ws/transcribe")
async def transcribe_websocket(
    websocket: WebSocket,
    language: str | None = Query(default=None),
    transcription_service: TranscriptionService = Depends(get_transcription_service),  # noqa: B008
) -> None:
    await websocket.accept()
    session_id = str(uuid4())
    log = logger.bind(session_id=session_id)
    log.info("ws_session_start")

    async def safe_send(text: str) -> None:
        with contextlib.suppress(Exception):
            await websocket.send_text(text)

    session = TranscriptionSession(
        transcription_service=transcription_service,
        settings=settings,
        send_callback=safe_send,
        session_id=session_id,
        language=language,
    )

    try:
        await session.start()
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                log.info("ws_session_disconnect")
                return
            if message.get("bytes"):
                await session.process_chunk(message["bytes"])
            elif message.get("text") == "stop":
                break
    except WebSocketDisconnect:
        log.info("ws_session_disconnect")
        return
    except Exception:
        log.exception("ws_session_error")
        await safe_send(TranscriptionError(message="Internal processing error").model_dump_json())
    finally:
        try:
            await session.finish()
        except Exception:
            log.exception("ws_session_finish_error")
        finally:
            await session.close()
            log.info("ws_session_end")
