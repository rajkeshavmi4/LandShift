"""Core settings, structured JSON logging, rate limiting, and error handling."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(REPO_ROOT / ".env"), extra="ignore")

    landshift_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    database_url: str = Field(
        default=f"sqlite:///{(REPO_ROOT / 'data' / 'landshift_local.db').as_posix()}"
    )
    config_dir: Path = Field(default=REPO_ROOT / "config")
    data_dir: Path = Field(default=REPO_ROOT / "data" / "precomputed")
    maps_dir: Path = Field(default=REPO_ROOT / "data" / "maps")
    cache_dir: Path = Field(default=REPO_ROOT / "data" / "cache")
    artifacts_dir: Path = Field(default=REPO_ROOT / "artifacts")

    min_area_ha: float = Field(default=1.0)
    max_area_ha: float = Field(default=25000.0)
    max_vertices: int = Field(default=2000)
    min_change_patch_ha: float = Field(default=0.5)
    default_conf_threshold: float = Field(default=0.40)
    min_clear_obs: int = Field(default=2)

    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080")
    rate_limit_jobs_per_min: int = Field(default=15)
    rate_limit_reads_per_min: int = Field(default=240)
    max_concurrent_jobs: int = Field(default=2)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("request_id", "job_id", "method", "path", "status", "duration_ms", "client_ip"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.handlers = [handler]


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding-window rate limiter per (client_ip, bucket)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def allow(self, client_ip: str, bucket: str, limit: int, window_s: float = 60.0) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_s
        key = (client_ip, bucket)
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_s - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]
