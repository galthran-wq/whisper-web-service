# Whisper Web Service

[![CI](https://github.com/galthran-wq/whisper-web-service/actions/workflows/ci.yml/badge.svg)](https://github.com/galthran-wq/whisper-web-service/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/type_checker-mypy-blue)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Streaming speech-to-text microservice. Accepts audio chunks via WebSocket, returns transcription in real-time.

## Stack

- **faster-whisper** (CTranslate2) — speech recognition
- **Silero VAD** (ONNX) — voice activity detection for phrase segmentation
- **ffmpeg** — WebM-Opus to PCM decoding
- **FastAPI** — async web framework with WebSocket support
- **structlog** — structured JSON logging
- **Prometheus** — metrics

## Quick Start

```bash
make install
make run
# Server starts on http://localhost:8000
# WebSocket endpoint: ws://localhost:8000/ws/transcribe
```

## Docker

```bash
make docker-build
make docker-run
# Runs on :8000, model cache at /models volume
# Model (~1.5GB for "small") downloads automatically on first start
```

## API

### `GET /health`
Liveness probe. Always returns `{"status": "ok"}`.

### `GET /ready`
Readiness probe. Returns 200 with `{"status": "ok", "model_loaded": true}` when model is loaded, 503 otherwise.

### `WS /ws/transcribe`
Bidirectional WebSocket for streaming transcription.

**Client sends:** binary frames with WebM-Opus audio chunks (~4KB, ~250ms each)

**Server responds:** JSON text frames:

| Type | Fields | Description |
|---|---|---|
| `transcription_partial` | `text` | Interim result while speech continues (replaces previous partial) |
| `transcription_final` | `text` | Confirmed segment after phrase end (append to result) |
| `transcription_end` | — | Sent after WS close, all buffers processed |
| `error` | `message` | Transcription error |

### How it works

1. Client streams WebM-Opus audio chunks over WebSocket
2. Server decodes to PCM via persistent ffmpeg subprocess (one per session)
3. Silero VAD detects speech boundaries — filters silence to prevent Whisper hallucinations
4. On phrase end (pause in speech) — transcribes segment, sends `transcription_final`
5. During ongoing speech — periodically sends `transcription_partial` (opportunistic, skipped if busy)
6. On disconnect — flushes remaining audio, sends final results + `transcription_end`

Multiple phrases within one session are supported. User can speak, pause, speak again.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_SIZE` | `small` | Whisper model: tiny, base, small, medium |
| `COMPUTE_TYPE` | `int8` | Precision: int8, float16, float32 |
| `CPU_THREADS` | `4` | CPU threads for inference |
| `LANGUAGE` | _(auto)_ | Force language (e.g. `ru`), empty = auto-detect |
| `VAD_THRESHOLD` | `0.5` | VAD sensitivity (0.0–1.0) |
| `MODEL_CACHE_DIR` | `/models` | Model cache directory |
| `PARTIAL_INTERVAL_SEC` | `1.5` | Min seconds between partial results |
| `MAX_SEGMENT_SEC` | `30.0` | Force-transcribe after this duration without pause |
| `VAD_MIN_SILENCE_MS` | `500` | Silence ms to detect phrase end |
| `DEBUG` | `false` | Console logging instead of JSON |

## Commands

| Command | Description |
|---|---|
| `make install` | Install dependencies |
| `make run` | Run dev server with hot reload |
| `make test` | Run tests with coverage |
| `make lint` | Run ruff + mypy |
| `make format` | Auto-format code |
| `make docker-build` | Build Docker image |
| `make docker-run` | Run container with model volume |

## Project Structure

```
src/
├── main.py                — app factory, lifespan (model loading), logging
├── config.py              — pydantic-settings configuration
├── dependencies.py        — DI providers (TranscriptionService)
├── api/
│   ├── router.py          — aggregated API router
│   └── endpoints/
│       ├── health.py      — GET /health, GET /ready
│       └── transcribe.py  — WS /ws/transcribe
├── schemas/
│   ├── health.py          — HealthResponse
│   └── transcription.py   — WS message models
├── services/
│   ├── audio_decoder.py   — ffmpeg subprocess (WebM→PCM)
│   ├── vad.py             — Silero VAD state machine
│   ├── transcription.py   — faster-whisper inference
│   └── session.py         — per-session orchestrator
└── core/
    ├── exceptions.py      — AppError + handlers
    └── middleware.py       — CORS, logging, request ID
```
