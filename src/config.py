from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "whisper-web-service"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    cors_origins: list[str] = ["*"]
    metrics_enabled: bool = True

    model_size: str = "small"
    compute_type: str = "int8"
    device: str = "cpu"
    cpu_threads: int = 4
    language: str | None = None
    vad_threshold: float = 0.5
    model_cache_dir: str = "/models"
    partial_interval_sec: float = 1.5
    max_segment_sec: float = 30.0
    vad_min_silence_ms: int = 500


settings = Settings()
