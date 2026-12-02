"""Configuration objects for TaskFlow."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RunnerConfig:
    max_concurrency: int = 4
    max_batch_timeout: int = 600
    retry_backoff_seconds: float = 1.5
