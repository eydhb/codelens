"""Isolated subprocess worker for leak-free benchmark execution.

Receives ONLY `{issue, source_path, mode, max_requests, max_cost_cny, env_file}`.
Ground truth labels and evaluator modules are never imported or accessible here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from .agent import analyze
from .model import BudgetGuard, ModelClient
from .repository import Repository


def _redact(value: Any, secret: str) -> Any:
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {k: _redact(v, secret) for k, v in value.items()}
    return value


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: python -m codelens.worker <input.json> <output_dir>\n")
        return 2

    input_path = Path(sys.argv[1]).resolve()
    output_dir = Path(sys.argv[2]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    allowed_keys = {"issue", "source_path", "mode", "max_requests", "max_cost_cny", "env_file"}
    if not set(payload).issubset(allowed_keys):
        raise ValueError("Unexpected keys in worker input")

    # Scrub environment variables and disable external telemetry SDKs
    keep_env = {
        "SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME", "USERPROFILE",
        "PYTHONUTF8", "PYTHONDONTWRITEBYTECODE", "PYTHONPATH",
        "LOCATOR_API_KEY", "LOCATOR_BASE_URL", "LOCATOR_MODEL",
        "LOCATOR_THINKING_MODE", "LOCATOR_REASONING_EFFORT",
        "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
    }
    for key in list(os.environ):
        if key.upper() not in keep_env:
            os.environ.pop(key, None)
    os.environ.update(
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        OTEL_SDK_DISABLED="true",
    )

    budget = BudgetGuard(
        max_requests=int(payload.get("max_requests", 32)),
        max_cost_cny=float(payload.get("max_cost_cny", 5.0)),
    )
    client = ModelClient(env_file=payload.get("env_file"), budget=budget)
    secret = client.api_key

    failures: list[dict[str, Any]] = []

    def failure_sink(data: dict[str, Any]) -> None:
        failures[:] = data.get("failures", [])
        (output_dir / "diagnosis_failures.json").write_text(
            json.dumps(_redact(data, secret), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    started = time.monotonic()
    status: dict[str, Any] = {
        "mode": payload["mode"],
        "status": "failed",
        "failure": None,
        "diagnosis_failures": failures,
    }
    try:
        repo = Repository(payload["source_path"])
        result = analyze(
            repo,
            payload["issue"],
            mode=payload["mode"],
            model_client=client,
            failure_sink=failure_sink,
        )
        (output_dir / "result.json").write_text(
            json.dumps(_redact(result, secret), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        status["status"] = "completed"
    except Exception as exc:
        status["failure"] = getattr(exc, "category", "runner_error")
        status["error_type"] = type(exc).__name__

    status["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    (output_dir / "worker_status.json").write_text(
        json.dumps(_redact(status, secret), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
