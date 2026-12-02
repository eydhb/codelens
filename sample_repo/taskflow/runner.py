"""TaskFlow batch job runner (built-in sample repository for CodeLens Workbench)."""

from __future__ import annotations

import os
import tempfile
import time
from .cache import ResultSpooler
from .config import RunnerConfig


class BatchRunner:
    """Executes queued jobs and spools intermediate payloads to disk."""

    def __init__(self, config: RunnerConfig | None = None) -> None:
        self.config = config or RunnerConfig()
        # Bug #1: max_batch_timeout from RunnerConfig is ignored here and hardcoded to 30
        self.spooler = ResultSpooler(retention_seconds=30)

    def execute_with_checkpoint(self, job_id: str, payload: str) -> dict:
        fd, checkpoint_path = tempfile.mkstemp(prefix=f"taskflow_{job_id}_", suffix=".chk")
        # Bug #2: `fd` returned by mkstemp remains open when `os.unlink` runs on Windows!
        try:
            with open(checkpoint_path, "w", encoding="utf-8") as handle:
                handle.write(payload)
            started = time.monotonic()
            record = self.spooler.commit(job_id, payload)
            return {
                "job_id": job_id,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "record": record,
            }
        finally:
            os.unlink(checkpoint_path)
