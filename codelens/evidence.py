"""Content-free pipeline observability and lexical/structural evidence selection.

Trace metadata records paths, line ranges, SHA-256 hashes, symbol names, and
stage reason codes without persisting raw source text, API keys, or prompts.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def fingerprint(value: Any) -> str:
    """Deterministic SHA-256 over canonical JSON representation."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def line_id(path: str, line: int, sha256: str) -> str:
    return "ev_" + fingerprint([path, line, sha256])[:20]


def event(state: dict[str, Any], stage: str, **metadata: Any) -> None:
    state.setdefault("evidence_trace", []).append({"stage": stage, **metadata})


def read_rows(windows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {r["line"]: r for w in windows for r in w.get("lines", [])}


def identities(path: str, windows: list[dict[str, Any]]) -> dict[int, str]:
    return {
        r["line"]: line_id(path, r["line"], w["sha256"])
        for w in windows
        for r in w.get("lines", [])
    }


def record_tool(state: dict[str, Any], name: str, result: dict[str, Any]) -> None:
    if "error" in result:
        event(state, "tool", step=state["steps"], tool=name, status="error")
        return
    if name == "search_code":
        event(
            state,
            "retrieval",
            step=state["steps"],
            tool="search_code",
            matches=[
                {
                    "path": r["path"],
                    "line": r["line"],
                    "retrieval_id": "hit_" + fingerprint([r["path"], r["line"], r["snippet"]])[:20],
                }
                for r in result.get("matches", [])
            ],
            truncated=bool(result.get("truncated")),
        )
    elif name == "find_symbol":
        event(
            state,
            "retrieval",
            step=state["steps"],
            tool="find_symbol",
            matches=[
                {
                    "path": r["path"],
                    "line": r["start_line"],
                    "end_line": r["end_line"],
                    "qualname": r["qualname"],
                    "retrieval_id": "sym_" + fingerprint([r["path"], r["qualname"], r["start_line"]])[:20],
                }
                for r in result.get("matches", [])
            ],
            truncated=bool(result.get("truncated")),
        )
    elif name == "outline_file":
        event(
            state,
            "outline",
            step=state["steps"],
            path=result["path"],
            symbol_count=result.get("symbol_count", 0),
            source_sha256=result["sha256"],
        )
    elif name == "read_file":
        path = result["path"]
        event(
            state,
            "reading",
            step=state["steps"],
            path=path,
            start_line=result["start_line"],
            end_line=result["end_line"],
            source_sha256=result["sha256"],
            evidence=[
                {
                    "line": r["line"],
                    "id": line_id(path, r["line"], result["sha256"]),
                    "retrieval_ids": [
                        "hit_" + fingerprint([path, m["line"], m.get("snippet", "")])[:20]
                        for m in state["matches"].get(path, [])
                        if m["line"] == r["line"]
                    ],
                }
                for r in result.get("lines", [])
            ],
        )


def select_evidence(
    windows: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    queries: list[str],
    traceback_lines: set[int] | None = None,
    budget: int = 24,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Select ranked focal lines within already-read windows without bridging unread gaps."""
    rows = read_rows(windows)
    tb_lines = traceback_lines or set()
    patterns = [
        re.compile(r"(?<!\w)" + re.escape(q) + r"(?!\w)", re.IGNORECASE)
        for q in queries
        if q and len(q) >= 2
    ]
    raised: set[str] = set()
    for row in rows.values():
        raised.update(re.findall(r"\b(?:raise|throw\s+new)\s+([A-Za-z_]\w*)", row["text"]))

    hits = {r["line"] for r in matches}
    anchors: list[tuple[int, int, str, set[int]]] = []

    for n, row in rows.items():
        text = row["text"]
        if re.match(r"\s*(?:from\s+\S+\s+import\b|import\b|package\b)", text):
            continue
        is_tb = n in tb_lines
        handler = bool(re.search(r"\bexcept\b|\bcatch\s*\(|finally:", text))
        linked = handler and any(
            re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text) for s in raised
        )
        exact = any(p.search(text) for p in patterns)
        signal = bool(
            re.search(
                r"\braise\b|throw\s+new|\bexcept\b|\bfinally:|\breturn\b|"
                r"\bos\.(?:unlink|remove|close)\b|\bsys\.exit\b",
                text,
            )
        )

        if is_tb:
            score, reason = 5, "traceback_frame_line"
        elif linked:
            score, reason = 4, "linked_exception_handler"
        elif exact and n in hits:
            score, reason = 3, "exact_search_hit"
        elif exact:
            score, reason = 3, "exact_identifier_match"
        elif signal:
            score, reason = 2, "control_flow_signal"
        elif n in hits:
            score, reason = 1, "search_hit"
        else:
            continue

        start, end = (n - 2, n + 4) if (is_tb or handler) else (n - 1, n + 2)
        span = {n}
        for direction, boundary in [(-1, start), (1, end)]:
            for k in range(n + direction, boundary + direction, direction):
                if k not in rows:
                    break
                span.add(k)
        anchors.append((score, n, reason, span))

    selected: set[int] = set()
    reasons: dict[int, str] = {}
    eligible: set[int] = set()
    for score, _n, reason, span in sorted(anchors, key=lambda a: (-a[0], a[1])):
        eligible.update(span)
        if len(selected | span) <= budget:
            selected.update(span)
            for k in span:
                reasons.setdefault(k, reason)

    decisions = {
        n: {
            "selected": n in selected,
            "reason": (
                reasons[n]
                if n in selected
                else "line_budget"
                if n in eligible
                else "no_ranked_anchor"
            ),
        }
        for n in rows
    }
    return [rows[n] for n in sorted(selected)], decisions


def record_selection(
    state: dict[str, Any], path: str, decisions: dict[int, dict[str, Any]], policy: str
) -> None:
    ids = identities(path, state["reads"][path])
    event(
        state,
        "selection",
        path=path,
        policy=policy,
        evidence=[{"id": ids[n], "line": n, **d} for n, d in sorted(decisions.items())],
    )


def record_prompt(
    state: dict[str, Any], messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> None:
    """Inspect exact messages dispatched to the LLM without persisting prompt text."""
    included: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict) and all(k in payload for k in ("path", "lines", "sha256")):
            included.extend(
                {
                    "id": line_id(payload["path"], r["line"], payload["sha256"]),
                    "path": payload["path"],
                    "line": r["line"],
                }
                for r in payload["lines"]
            )
    calls = state.setdefault("prompt_calls", [])
    calls.append(
        {
            "call": len(calls) + 1,
            "messages_sha256": fingerprint(messages),
            "message_count": len(messages),
            "tools_enabled": bool(tools),
            "evidence": included,
        }
    )
    event(state, "context_assembly", **calls[-1])


def finish_trace(
    state: dict[str, Any], result: dict[str, Any], stale: set[str]
) -> None:
    if state["mode"] != "model":
        event(state, "context_assembly", status="not_applicable_deterministic", model_calls=0)
    cited = {
        (c["path"], r["line"])
        for c in result.get("candidates", [])
        for r in c.get("evidence", [])
    }
    candidate_paths = {c["path"] for c in result.get("candidates", [])}
    final: list[dict[str, Any]] = []
    for path, windows in state["reads"].items():
        ids = identities(path, windows)
        for n in sorted(ids):
            is_cited = (path, n) in cited
            final.append(
                {
                    "id": ids[n],
                    "path": path,
                    "line": n,
                    "cited": is_cited,
                    "reason": (
                        "verified_citation"
                        if is_cited
                        else "stale_source"
                        if path in stale
                        else "not_cited_by_model"
                        if state["mode"] == "model"
                        else "file_budget_or_no_evidence"
                        if path not in candidate_paths
                        else "not_selected"
                    ),
                }
            )
    event(state, "final_report", evidence=final)
    result["evidence_pipeline"] = {
        "schema_version": 2,
        "mode": state["mode"],
        "compactions": state.get("compaction_count", 0),
        "final_prompt_call": len(state.get("prompt_calls", [])) or None,
        "prompt_status": "sent_to_client" if state.get("prompt_calls") else "not_applicable_deterministic",
        "events": state.get("evidence_trace", []),
    }
