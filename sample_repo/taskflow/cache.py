"""Intermediate result spooler and TTL eviction."""

from __future__ import annotations

import time


class ResultSpooler:
    def __init__(self, retention_seconds: int = 300) -> None:
        self.retention_seconds = retention_seconds
        self._store: dict[str, tuple[float, str]] = {}

    def commit(self, key: str, data: str) -> dict:
        expires_at = time.time() + self.retention_seconds
        self._store[key] = (expires_at, data)
        return {"key": key, "expires_in": self.retention_seconds, "bytes": len(data)}
