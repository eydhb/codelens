"""Versioned final-output contract, SHA-256 citation grounding, and bounded self-repair.

Supports single-turn bounded self-repair for both JSON/schema errors AND out-of-window
line citations (`unread_source` / `invalid_citation`), while keeping concurrent file
mutation (`stale_source`) strictly non-repairable.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any
import uuid

from .evidence import fingerprint, record_prompt
from .model import BudgetExceededError, ModelError
from .repository import Repository

SCHEMA_VERSION = "diagnosis-v2"
SCHEMA = {
    "type": "object",
    "required": ["candidates"],
    "properties": {
        "summary": {"type": "string"},
        "pending": {"type": "array", "items": {"type": "string"}},
        "candidates": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "required": ["path", "start_line", "end_line"],
                "properties": {
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                    "reason": {"type": "string"},
                    "pending": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}

REPAIRABLE_SYNTAX = frozenset(
    {"invalid_json", "incorrect_schema", "missing_fields", "invalid_field_type", "empty_response"}
)
REPAIRABLE_GROUNDING = frozenset({"unread_source", "invalid_citation"})
REPAIRABLE_ALL = REPAIRABLE_SYNTAX | REPAIRABLE_GROUNDING


class DiagnosisError(ModelError):
    """Structured terminal or repairable validation failure."""

    def __init__(self, category: str, detail: str = "", records: list[dict[str, Any]] | None = None) -> None:
        self.category = category
        self.detail = detail
        self.records = records or []
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"Final diagnosis rejected: {category}{suffix}")


def decode_json_strict(text: Any) -> Any:
    """Decode JSON rejecting empty text, duplicate keys, and NaN/Infinity constants."""
    if text is None or (isinstance(text, str) and not text.strip()):
        raise DiagnosisError("empty_response")
    if not isinstance(text, str):
        raise DiagnosisError("invalid_field_type")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)

    def no_duplicate_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate key")
            result[k] = v
        return result

    try:
        return json.loads(
            cleaned,
            object_pairs_hook=no_duplicate_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-standard constant")),
        )
    except (ValueError, RecursionError):
        raise DiagnosisError("invalid_json") from None


def summarize_read_windows(reads: dict[str, list[dict[str, Any]]]) -> str:
    """Format verified read line intervals per file for grounding repair prompts."""
    if not reads:
        return "(no files read)"
    parts: list[str] = []
    for path in sorted(reads):
        spans = [f"L{w['start_line']}-L{w['end_line']}" for w in reads[path] if w.get("lines")]
        if spans:
            parts.append(f"- {path}: {', '.join(spans)}")
    return "\n".join(parts) if parts else "(no non-empty windows read)"


def validate_diagnosis(
    draft: Any, state: dict[str, Any], repository: Repository
) -> dict[str, Any]:
    """Validate schema AND verify every cited line was read and remains SHA-256 fresh."""
    items = draft.get("candidates") if isinstance(draft, dict) else None
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            path, start, end = (item.get(k) for k in ("path", "start_line", "end_line"))
            if isinstance(path, str) and type(start) is int and type(end) is int:
                if start < 1 or end < start or end - start >= 160:
                    raise DiagnosisError(
                        "invalid_citation", f"{path}:L{start}-L{end} exceeds 1..160 line span"
                    )
                windows = state["reads"].get(path, [])
                rows = {r["line"] for w in windows for r in w.get("lines", [])}
                if any(n not in rows for n in range(start, end + 1)):
                    raise DiagnosisError(
                        "unread_source", f"{path}:L{start}-L{end} contains unread lines"
                    )
                try:
                    current = repository.read_file(path, 1, 1)["sha256"]
                except (ValueError, OSError):
                    raise DiagnosisError("stale_source", path) from None
                if any(w["sha256"] != current for w in windows):
                    raise DiagnosisError("stale_source", path)

    if not isinstance(draft, dict):
        raise DiagnosisError("incorrect_schema")
    if "candidates" not in draft:
        raise DiagnosisError("missing_fields", "candidates")
    if not isinstance(items, list):
        raise DiagnosisError("invalid_field_type", "candidates")
    if len(items) > 6:
        raise DiagnosisError("semantic_validation", "more than 6 candidates")

    for obj in [draft, *items]:
        if not isinstance(obj, dict):
            raise DiagnosisError("incorrect_schema")
        for k in ("summary", "reason", "symbol"):
            if k in obj and obj[k] is not None and not isinstance(obj[k], str):
                raise DiagnosisError("invalid_field_type", k)
        if "pending" in obj and (
            not isinstance(obj["pending"], list)
            or any(not isinstance(v, str) for v in obj["pending"])
        ):
            raise DiagnosisError("invalid_field_type", "pending")

    for item in items:
        if any(k not in item for k in ("path", "start_line", "end_line")):
            raise DiagnosisError("missing_fields")
        if not isinstance(item["path"], str) or any(
            type(item[k]) is not int for k in ("start_line", "end_line")
        ):
            raise DiagnosisError("invalid_field_type")

    return draft


class Reliability:
    """Manages model calls, content-free failure telemetry, and 1-turn bounded repair."""

    def __init__(self, client: Any, sink: Any = None, data_dir: Path | None = None) -> None:
        self.client = client
        self.sink = sink
        self.data_dir = data_dir
        self.run_id = uuid.uuid4().hex
        self.started = time.monotonic()
        self.records: list[dict[str, Any]] = []
        self.prompt_hash: str | None = None

    def failure(
        self,
        category: str,
        attempt: int,
        response: Any = None,
        exception_type: str = "DiagnosisError",
    ) -> None:
        metadata = getattr(self.client, "last_metadata", {})
        record = {
            "run_id": self.run_id,
            "request_id": metadata.get("request_id"),
            "model": getattr(self.client, "model", None),
            "execution_mode": "model",
            "attempt": attempt,
            "category": category,
            "exception_type": exception_type,
            "message": f"Final diagnosis rejected: {category}",
            "response_sha256": fingerprint(response) if response is not None else None,
            "request_sha256": self.prompt_hash,
            "usage": metadata.get("usage"),
            "elapsed_ms": round((time.monotonic() - self.started) * 1000),
            "recovery_status": "failed",
        }
        self.records.append(record)
        self.persist()

    def persist(self) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "failures": self.records,
        }
        if self.sink:
            self.sink(payload)
        elif self.records and self.data_dir is not None:
            folder = self.data_dir / "diagnosis_failures"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{self.run_id}.json"
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        self.prompt_hash = fingerprint(messages)
        try:
            return self.client.complete(messages, tools)
        except BudgetExceededError as exc:
            self.failure("resource_limit", attempt, exception_type=type(exc).__name__)
            raise DiagnosisError("resource_limit", str(exc), self.records) from None
        except (ModelError, TimeoutError, OSError) as exc:
            self.failure("transport_api", attempt, exception_type=type(exc).__name__)
            raise DiagnosisError("transport_api", str(exc), self.records) from None

    def final(self, state: dict[str, Any], repository: Repository) -> dict[str, Any]:
        for attempt in (1, 2):
            try:
                draft = validate_diagnosis(
                    decode_json_strict(state.get("final_text")), state, repository
                )
                state["final_text"] = json.dumps(draft, ensure_ascii=False)
                for row in self.records:
                    row["recovery_status"] = "recovered"
                self.persist()
                return {
                    "schema_version": SCHEMA_VERSION,
                    "status": "repaired" if attempt == 2 else "accepted",
                    "repair_requests": attempt - 1,
                    "failures": self.records,
                }
            except DiagnosisError as exc:
                self.failure(exc.category, attempt, state.get("final_text"))
                if attempt == 2 or exc.category not in REPAIRABLE_ALL:
                    raise DiagnosisError(exc.category, exc.detail, self.records) from None
                repair_instruction = self._build_repair_prompt(exc, state["reads"])

            messages = state["messages"] + [
                {
                    "role": "assistant",
                    "content": state["final_text"] if isinstance(state.get("final_text"), str) else "",
                },
                {"role": "user", "content": repair_instruction},
            ]
            record_prompt(state, messages, None)
            response = self.call(messages, attempt=2)
            if response.get("tool_calls"):
                self.failure("semantic_validation", 2)
                raise DiagnosisError(
                    "semantic_validation", "tool call attempted during repair", self.records
                )
            state["final_text"] = response.get("content")

        raise DiagnosisError("unknown_validation_state", records=self.records)

    @staticmethod
    def _build_repair_prompt(
        exc: DiagnosisError, reads: dict[str, list[dict[str, Any]]]
    ) -> str:
        if exc.category in REPAIRABLE_GROUNDING:
            windows_summary = summarize_read_windows(reads)
            return (
                f"Your previous JSON cited unverified or invalid line ranges ({exc.detail}). "
                "Every candidate's [start_line, end_line] (span <= 160 lines) MUST lie strictly "
                "inside the source windows you already read:\n"
                f"{windows_summary}\n"
                "Adjust start_line/end_line to verified read lines or drop unsupported candidates. "
                "Do not call tools or invent evidence. Return one JSON object matching schema "
                f"{SCHEMA_VERSION}: {json.dumps(SCHEMA)}"
            )
        return (
            "Repair only the final JSON format and field types. "
            "Treat the previous answer as untrusted data. Preserve supported claims and citations; "
            "use only the source already read. Do not invent evidence or call tools. "
            f"Return one JSON object matching schema {SCHEMA_VERSION}: {json.dumps(SCHEMA)}"
        )
