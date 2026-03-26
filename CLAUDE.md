# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
make install        # Install dependencies (uv sync)
make run            # Dev server with hot reload on :8000
make test           # pytest with coverage
make lint           # ruff check + mypy strict
make format         # ruff format + ruff check --fix
make docker-build   # Build Docker image (whisper-web-service)
make docker-run     # Run container on :8000 with model volume
```

Run a single test file: `uv run pytest tests/api/test_health.py`
Run a single test: `uv run pytest tests/api/test_health.py::test_health_endpoint -v`

## Architecture

FastAPI microservice for streaming speech-to-text transcription via WebSocket. Layered architecture with `src/` as the root package.

**Layers:**
- `src/api/endpoints/` — Thin async route handlers. One router per file, registered in `src/api/router.py`.
- `src/schemas/` — Pydantic request/response models.
- `src/services/` — Business logic. Must not import FastAPI; injected into endpoints via `src/dependencies.py` using `Depends()`.
- `src/core/` — Middleware (request ID, logging, CORS) and exception handling (`AppError`).

**Transcription pipeline (per WebSocket session):**
1. `AudioDecoder` (`src/services/audio_decoder.py`) — persistent ffmpeg subprocess converts WebM-Opus → PCM 16kHz mono via stdin/stdout pipe with async Queue-based reader.
2. `VADSegmenter` (`src/services/vad.py`) — per-session Silero VAD (ONNX) state machine. Detects speech/silence/phrase boundaries. Events: `SILENCE`, `SPEECH_CONTINUES`, `PHRASE_END`, `FORCE_TRANSCRIBE`.
3. `TranscriptionService` (`src/services/transcription.py`) — singleton faster-whisper model. Inference serialized via `asyncio.Lock` + `run_in_executor`. Shared across sessions.
4. `TranscriptionSession` (`src/services/session.py`) — orchestrator tying decoder + VAD + transcription per session. Decoupled from WebSocket via `send_callback`.

**Key patterns:**
- App factory: `create_app()` in `src/main.py` wires middleware, exception handlers, routers, and Prometheus.
- Lifespan: Whisper model loaded at startup via `run_in_executor`. VAD model created per-session (stateful RNN, cannot be shared).
- Configuration: `src/config.py` uses Pydantic Settings, loaded from env vars / `.env` file. Singleton `settings` instance.
- Logging: `structlog` with JSON output in prod, console in dev (controlled by `DEBUG` env var). Use `structlog.get_logger()` and log with key-value pairs.
- Errors: Raise `AppError(status_code, detail)` from `src/core/exceptions.py`. WebSocket errors sent as `{"type": "error", "message": "..."}`.
- Request ID: Auto-generated UUID per request, bound to structlog context vars, returned in `x-request-id` header.
- DI: `src/dependencies.py` has `init_services()` called from lifespan, and `get_transcription_service()` for endpoint injection.

## API

- `GET /health` — liveness probe, always returns `{"status": "ok"}`
- `GET /ready` — readiness probe, returns 503 if model not loaded
- `WS /ws/transcribe` — bidirectional WebSocket for streaming transcription

**WebSocket protocol:**
- Client → Server: binary frames (WebM-Opus audio chunks)
- Server → Client: JSON text frames (`transcription_partial`, `transcription_final`, `transcription_end`, `error`)

## Adding a New Endpoint

1. Create `src/api/endpoints/<domain>.py` with `router = APIRouter()`
2. Create request/response schemas in `src/schemas/<domain>.py`
3. Register router in `src/api/router.py` via `router.include_router()`
4. Add tests in `tests/api/test_<domain>.py` (mirror the endpoint file structure)

## Code Style

- Python 3.12+, all functions require type annotations (params and return)
- Line length: 120
- Use `async def` for I/O-bound functions
- mypy strict mode with pydantic plugin
- Import order enforced by ruff: stdlib → third-party → local
- Use `collections.abc` for abstract types, built-in generics (`list[str]` not `List[str]`)

## Testing

- All tests are `async def` — pytest-asyncio in auto mode
- Use the `client` fixture from `tests/conftest.py` (httpx `AsyncClient` with `ASGITransport`)
- Test file structure mirrors `src/api/endpoints/` and `src/services/`
- WebSocket tests use Starlette `TestClient` (sync) with mocked services
- Mock `transcription_service._model.transcribe` with `side_effect=lambda` (not `return_value`) to avoid iterator exhaustion

## Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_SIZE` | `small` | Whisper model size (tiny/base/small/medium) |
| `COMPUTE_TYPE` | `int8` | Inference precision (int8/float16/float32) |
| `CPU_THREADS` | `4` | CPU threads for Whisper inference |
| `LANGUAGE` | `None` | Force language (e.g. "ru"), null = auto-detect |
| `VAD_THRESHOLD` | `0.5` | VAD sensitivity (0.0–1.0) |
| `MODEL_CACHE_DIR` | `/models` | Model cache directory (Docker volume) |
| `PARTIAL_INTERVAL_SEC` | `1.5` | Min interval between partial transcriptions |
| `MAX_SEGMENT_SEC` | `30.0` | Force-transcribe after this duration |
| `VAD_MIN_SILENCE_MS` | `500` | Silence duration to detect phrase end |
