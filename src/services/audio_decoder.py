import asyncio
import contextlib

import structlog

logger = structlog.get_logger()

FFMPEG_CMD = [
    "ffmpeg",
    "-loglevel",
    "error",
    "-fflags",
    "+nobuffer+discardcorrupt",
    "-probesize",
    "4096",
    "-analyzeduration",
    "0",
    "-i",
    "pipe:0",
    "-f",
    "s16le",
    "-ar",
    "16000",
    "-ac",
    "1",
    "-flush_packets",
    "1",
    "pipe:1",
]


class AudioDecoderError(Exception):
    pass


class AudioDecoder:
    """Decodes WebM-Opus audio chunks to PCM 16-bit 16kHz mono via a persistent ffmpeg subprocess."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._pcm_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_output: str | None = None
        self._closed: bool = False

    async def start(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            *FFMPEG_CMD,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._reader_task = asyncio.create_task(self._read_stdout_loop())
        self._stderr_task = asyncio.create_task(self._read_stderr_loop())

    async def _read_stdout_loop(self) -> None:
        assert self._process is not None
        assert self._process.stdout is not None
        try:
            while True:
                data = await self._process.stdout.read(4096)
                if not data:
                    break
                await self._pcm_queue.put(data)
        except Exception as exc:
            if not self._closed:
                logger.error("ffmpeg_stdout_read_error", error=str(exc))

    async def _read_stderr_loop(self) -> None:
        assert self._process is not None
        assert self._process.stderr is not None
        try:
            data = await self._process.stderr.read()
            if data:
                stderr_text = data.decode(errors="replace").strip()
                if stderr_text:
                    self._stderr_output = stderr_text
                    logger.warning("ffmpeg_stderr", message=stderr_text)
        except Exception:
            logger.debug("ffmpeg_stderr_read_error", exc_info=True)

    def _check_error(self) -> None:
        if self._process is not None and self._process.returncode is not None and self._process.returncode != 0:
            detail = self._stderr_output or f"exit code {self._process.returncode}"
            raise AudioDecoderError(f"ffmpeg error: {detail}")

    async def write(self, chunk: bytes) -> None:
        self._check_error()
        assert self._process is not None
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(chunk)
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            self._check_error()
            raise AudioDecoderError(f"ffmpeg stdin write failed: {exc}") from exc

    async def read_available(self) -> bytes:
        self._check_error()
        chunks: list[bytes] = []
        if self._pcm_queue.empty():
            try:
                chunk = await asyncio.wait_for(self._pcm_queue.get(), timeout=0.05)
                chunks.append(chunk)
            except (TimeoutError, asyncio.QueueEmpty):
                pass
        while not self._pcm_queue.empty():
            try:
                chunks.append(self._pcm_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return b"".join(chunks)

    async def flush(self) -> bytes:
        assert self._process is not None
        assert self._process.stdin is not None

        try:
            self._process.stdin.close()
            await self._process.stdin.wait_closed()
        except (BrokenPipeError, ConnectionResetError):
            pass

        if self._reader_task is not None:
            try:
                await asyncio.wait_for(self._reader_task, timeout=5.0)
            except TimeoutError:
                self._reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._reader_task

        chunks: list[bytes] = []
        while not self._pcm_queue.empty():
            try:
                chunks.append(self._pcm_queue.get_nowait())
            except asyncio.QueueEmpty:
                break

        return b"".join(chunks)

    async def close(self) -> None:
        self._closed = True

        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task

        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task

        if self._process is not None and self._process.returncode is None:
            try:
                self._process.kill()
                await self._process.wait()
            except ProcessLookupError:
                pass
