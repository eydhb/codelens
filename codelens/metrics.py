"""Evaluator-only localization metrics, evidence funnel auditing, and failure taxonomy.

Never imported inside an isolated Agent worker process.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath
import statistics
from typing import Any


def _safe_source_file(root: str | Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe relative path")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unsafe relative path")
    base = Path(root).resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Path escapes source root")
    return target


def ratio(numerator: int | float, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": round(numerator / denominator, 6) if denominator else None,
    }


def numeric_summary(values: list[Any]) -> dict[str, Any]:
    nums = [x for x in values if type(x) in (int, float)]
    return {
        "observed": len(nums),
        "missing": len(values) - len(nums),
        "mean": round(statistics.mean(nums), 3) if nums else None,
        "median": round(statistics.median(nums), 3) if nums else None,
        "stdev": round(statistics.pstdev(nums), 3) if nums else None,
        "sum": round(sum(nums), 6) if nums else None,
    }


def score_localization(
    result: dict[str, Any],
    ground_truth: dict[str, Any],
    source_root: str | Path,
) -> dict[str, Any]:
    """Compute File Top-1/Top-3/MRR, Method Hit@1/Hit@3, and exact line citation validity."""
    candidates = result.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("incorrect_schema: missing candidates list")

    expected_files = ground_truth.get("fault_files") or ground_truth.get("expected_files") or []
    ranked_files = list(
        dict.fromkeys(c["path"] for c in candidates if isinstance(c, dict) and isinstance(c.get("path"), str))
    )
    hit_ranks = [idx + 1 for idx, p in enumerate(ranked_files) if p in expected_files]
    best_rank = min(hit_ranks) if hit_ranks else None

    valid_citations = 0
    for c in candidates:
        if not isinstance(c, dict) or not isinstance(c.get("path"), str):
            continue
        try:
            lines = _safe_source_file(source_root, c["path"]).read_text(encoding="utf-8", errors="replace").splitlines()
            start, end = c.get("start_line"), c.get("end_line")
            ev = c.get("evidence")
            ok = type(start) is int and type(end) is int and 1 <= start <= end <= len(lines)
            ok = ok and isinstance(ev, list) and bool(ev)
            ok = ok and all(
                isinstance(e, dict)
                and type(e.get("line")) is int
                and start <= e["line"] <= end
                and e.get("text") == lines[e["line"] - 1]
                for e in ev
            )
            ok = ok and len({e["line"] for e in ev}) == len(ev)
            valid_citations += int(bool(ok))
        except (OSError, ValueError):
            continue

    methods = ground_truth.get("methods") or []
    method_ranks: list[int] = []
    for idx, c in enumerate(candidates, 1):
        if not isinstance(c, dict):
            continue
        for m in methods:
            if c.get("path") != m["path"]:
                continue
            overlaps = any(
                isinstance(e, dict)
                and type(e.get("line")) is int
                and m["start_line"] <= e["line"] <= m["end_line"]
                for e in c.get("evidence", [])
            )
            if overlaps:
                method_ranks.append(idx)
                break
    best_method_rank = min(method_ranks) if method_ranks else None

    return {
        "ranked_files": ranked_files,
        "first_relevant_rank": best_rank,
        "top1": int(best_rank == 1),
        "top3": int(best_rank is not None and best_rank <= 3),
        "mrr": round(1.0 / best_rank, 6) if best_rank else 0.0,
        "method_hit1": int(best_method_rank == 1) if methods else None,
        "method_hit3": int(best_method_rank is not None and best_method_rank <= 3) if methods else None,
        "citation_valid": valid_citations,
        "citation_total": len(candidates),
    }


def audit_evidence_funnel(
    result: dict[str, Any],
    ground_truth: dict[str, Any],
    source_root: str | Path,
) -> dict[str, Any]:
    """Audit stage-by-stage observability: Retrieved -> Read -> Selected -> Cited."""
    events = result.get("evidence_pipeline", {}).get("events", [])
    retrieved_files: set[str] = set()
    read_pairs: set[tuple[str, int]] = set()
    selected_pairs: set[tuple[str, int]] = set()
    stale_pairs: set[tuple[str, int]] = set()

    for ev in events:
        stage = ev.get("stage")
        if stage == "retrieval":
            for m in ev.get("matches", []):
                retrieved_files.add(m["path"])
        elif stage == "reading":
            for r in ev.get("evidence", []):
                read_pairs.add((ev["path"], r["line"]))
        elif stage == "selection":
            for r in ev.get("evidence", []):
                if r.get("selected"):
                    selected_pairs.add((ev["path"], r["line"]))
        elif stage == "final_report":
            for r in ev.get("evidence", []):
                if r.get("reason") == "stale_source":
                    stale_pairs.add((r["path"], r["line"]))

    valid_pairs: set[tuple[str, int]] = set()
    cited_pairs: set[tuple[str, int]] = set()
    invalid_text_count = 0

    for c in result.get("candidates", []):
        if not isinstance(c, dict) or not isinstance(c.get("path"), str):
            continue
        try:
            lines = _safe_source_file(source_root, c["path"]).read_text(encoding="utf-8", errors="replace").splitlines()
        except (OSError, ValueError):
            lines = []
        for r in c.get("evidence", []):
            n = r.get("line")
            pair = (c["path"], n)
            cited_pairs.add(pair)
            if type(n) is int and 1 <= n <= len(lines) and r.get("text") == lines[n - 1]:
                valid_pairs.add(pair)
            else:
                invalid_text_count += 1

    fault_files = set(ground_truth.get("fault_files") or [])
    fault_ranges = ground_truth.get("fault_ranges") or []
    target_lines = {
        (rng["path"], ln)
        for rng in fault_ranges
        for ln in range(rng["start_line"], rng["end_line"] + 1)
    }

    return {
        "citation_validity": ratio(len(valid_pairs), len(cited_pairs)),
        "actually_read": ratio(len(valid_pairs & read_pairs), len(cited_pairs)),
        "fault_line_coverage": ratio(len(valid_pairs & target_lines), len(target_lines)),
        "unsupported_count": len(cited_pairs - read_pairs),
        "invalid_text_count": invalid_text_count,
        "stale_citation_count": len(cited_pairs & stale_pairs),
        "target_retrieved": bool(retrieved_files & fault_files),
        "target_read": bool(read_pairs & target_lines) if target_lines else None,
        "target_selected": (
            bool((selected_pairs or valid_pairs) & target_lines) if target_lines else None
        ),
    }


def classify_failure(record: dict[str, Any], funnel: dict[str, Any]) -> dict[str, Any]:
    """Operational stage-funnel failure taxonomy when Top-1 is missed or execution fails."""
    failure = record.get("failure")
    error_mapping = {
        "dataset_invalid": "DATASET_INVALID",
        "timeout": "RESOURCE_LIMIT_FAILURE",
        "resource_limit": "RESOURCE_LIMIT_FAILURE",
        "stale_source": "CITATION_VALIDATION_FAILURE",
        "unread_source": "CITATION_VALIDATION_FAILURE",
        "invalid_citation": "CITATION_VALIDATION_FAILURE",
        "invalid_json": "OUTPUT_SCHEMA_FAILURE",
        "incorrect_schema": "OUTPUT_SCHEMA_FAILURE",
        "missing_fields": "OUTPUT_SCHEMA_FAILURE",
        "invalid_field_type": "OUTPUT_SCHEMA_FAILURE",
        "empty_response": "OUTPUT_SCHEMA_FAILURE",
        "semantic_validation": "OUTPUT_SCHEMA_FAILURE",
        "transport_api": "API_TRANSPORT_FAILURE",
    }
    if failure:
        return {"primary": error_mapping.get(failure, "RUNNER_OR_UNKNOWN_FAILURE"), "secondary": []}
    if (record.get("score") or {}).get("top1") == 1:
        return {"primary": None, "secondary": []}

    if not funnel.get("target_retrieved"):
        primary = "RETRIEVAL_FAILURE"
    elif funnel.get("target_read") is False:
        primary = "SOURCE_READING_FAILURE"
    elif funnel.get("target_selected") is False:
        primary = "EVIDENCE_SELECTION_FAILURE"
    else:
        primary = "RANKING_OR_REASONING_MISS"

    return {
        "primary": primary,
        "secondary": ["TOP1_MISS"],
    }


def aggregate_suite(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    eligible = [r for r in records if r.get("failure") != "dataset_invalid"]
    completed = [r for r in eligible if r.get("status") == "completed"]
    method_eligible = [
        r for r in eligible if (r.get("score") or {}).get("method_hit1") is not None or r.get("has_method_gt")
    ]

    summary: dict[str, Any] = {
        "mode": mode,
        "attempts": len(records),
        "completed": len(completed),
        "completion_rate": ratio(len(completed), len(eligible)),
        "top1": ratio(sum((r.get("score") or {}).get("top1", 0) for r in eligible), len(eligible)),
        "top3": ratio(sum((r.get("score") or {}).get("top3", 0) for r in eligible), len(eligible)),
        "mrr": ratio(sum((r.get("score") or {}).get("mrr", 0.0) for r in eligible), len(eligible)),
        "method_hit1": ratio(
            sum((r.get("score") or {}).get("method_hit1") or 0 for r in method_eligible),
            len(method_eligible),
        ),
        "method_hit3": ratio(
            sum((r.get("score") or {}).get("method_hit3") or 0 for r in method_eligible),
            len(method_eligible),
        ),
    }

    for key in ("citation_validity", "actually_read", "fault_line_coverage"):
        items = [r["funnel"][key] for r in completed if r.get("funnel") and key in r["funnel"]]
        summary[key] = ratio(
            sum(x["numerator"] for x in items),
            sum(x["denominator"] for x in items),
        )

    summary["unsupported_citations"] = sum(
        (r.get("funnel") or {}).get("unsupported_count", 0) for r in completed
    )
    summary["elapsed_ms"] = numeric_summary([r.get("elapsed_ms") for r in eligible])
    summary["tool_steps"] = numeric_summary([r.get("tool_steps") for r in eligible])
    summary["cost_cny"] = numeric_summary([r.get("cost_cny") for r in eligible])
    summary["failure_funnel"] = dict(
        Counter(
            r["classification"]["primary"]
            for r in eligible
            if r.get("classification") and r["classification"].get("primary")
        )
    )
    return summary


def render_benchmark_markdown(title: str, suite_summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    def pct(metric: dict[str, Any]) -> str:
        val = metric.get("value")
        return f"{metric['numerator']}/{metric['denominator']} ({val:.1%})" if val is not None else "N/A"

    lines = [
        f"# {title}",
        "",
        f"- **Mode**: `{suite_summary['mode']}`",
        f"- **Completion**: {pct(suite_summary['completion_rate'])}",
        f"- **File Top-1**: **{pct(suite_summary['top1'])}** | **File Top-3**: **{pct(suite_summary['top3'])}** | **MRR**: `{suite_summary['mrr']['value']}`",
        f"- **Method Hit@1**: **{pct(suite_summary['method_hit1'])}** | **Method Hit@3**: **{pct(suite_summary['method_hit3'])}**",
        f"- **Citation Grounding Validity**: **{pct(suite_summary['citation_validity'])}** (Unsupported hallucinations: `{suite_summary['unsupported_citations']}`)",
        f"- **Focal Fault-Line Coverage**: **{pct(suite_summary['fault_line_coverage'])}**",
        f"- **Failure Funnel Breakdown**: `{suite_summary['failure_funnel'] or 'Zero Top-1 failures'}`",
        "",
        "## Per-Case Results",
        "",
        "| Case ID | Status | Rank | Top-1 | Method Hit@1 | Top Candidate (`path:lines`) | Funnel Stage | Time (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- | ---: |",
    ]
    for r in records:
        sc = r.get("score") or {}
        top_cand = r.get("top_candidate_display", "-")
        stage = (r.get("classification") or {}).get("primary") or "PASS (Top-1)"
        lines.append(
            f"| `{r['case_id']}` | {r['status']} | {sc.get('first_relevant_rank') or '-'} | "
            f"{sc.get('top1', 0)} | {sc.get('method_hit1', '-')} | `{top_cand}` | `{stage}` | {r.get('elapsed_ms', '-')} |"
        )
    lines.append("")
    return "\n".join(lines)
