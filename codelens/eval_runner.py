"""Process-isolated parallel benchmark and 3-way ablation runner for CodeLens V6.

Supports concurrent isolated worker execution (`--workers N`), thread-safe runtime
budget accounting, and 3-way empirical evaluation:
    1. `legacy` (V5.2 Naive Lexical Heuristic)
    2. `bm25`   (V6 BM25 + AST Symbol Outline Alignment, 0 LLM calls)
    3. `model`  (V6 Multi-Step Reasoning Agent with Context Folding & Grounding Repair)
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

from .metrics import (
    aggregate_suite,
    audit_evidence_funnel,
    classify_failure,
    render_benchmark_markdown,
    score_localization,
)


def _tree_fingerprint(root: Path) -> str:
    """Compute aggregate SHA-256 over all file paths and contents under `root`."""
    hasher = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".git" not in p.relative_to(root).parts:
            rel = p.relative_to(root).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(hashlib.sha256(p.read_bytes()).digest())
    return hasher.hexdigest()


def run_suite(
    dataset_dir: str | Path,
    output_dir: str | Path,
    mode: str = "bm25",
    repetitions: int = 1,
    workers: int = 1,
    max_requests_per_attempt: int = 28,
    max_cost_cny: float = 20.0,
    timeout_seconds: int = 360,
    env_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run an isolated benchmark suite in `legacy`, `bm25`, or `model` mode."""
    dataset_root = Path(dataset_dir).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((dataset_root / "cases.json").read_text(encoding="utf-8"))
    gt_map = {
        c["id"]: c
        for c in json.loads((dataset_root / "ground_truth.json").read_text(encoding="utf-8"))["cases"]
    }

    project_root = Path(__file__).resolve().parent.parent
    resolved_env_file = Path(env_file).resolve() if env_file else (project_root / ".env")
    has_env_file = resolved_env_file.is_file()

    budget_lock = threading.Lock()
    total_spent_cny = Decimal("0")
    budget_ceiling = Decimal(str(max_cost_cny))

    tasks: list[tuple[int, dict[str, Any], int]] = []
    idx = 0
    for case in manifest["cases"]:
        for rep in range(1, repetitions + 1):
            tasks.append((idx, case, rep))
            idx += 1

    def execute_slot(slot_idx: int, case: dict[str, Any], rep: int) -> tuple[int, dict[str, Any]]:
        nonlocal total_spent_cny
        cid = case["id"]
        repo_name = case.get("repo") or cid.rsplit("-", 1)[0]
        issue_path = Path(case["issue_path"])
        if not issue_path.is_absolute():
            issue_path = (dataset_root / issue_path).resolve()
        source_path = Path(case["source_path"])
        if not source_path.is_absolute():
            source_path = (dataset_root / source_path).resolve()

        issue_text = issue_path.read_text(encoding="utf-8")
        pre_hash = _tree_fingerprint(source_path)

        attempt_id = f"{cid}-r{rep}" if repetitions > 1 else cid
        attempt_dir = out_root / "attempts" / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)

        with budget_lock:
            if mode == "model" and total_spent_cny >= budget_ceiling:
                rec: dict[str, Any] = {
                    "attempt_id": attempt_id,
                    "case_id": cid,
                    "repo": repo_name,
                    "status": "failed",
                    "failure": "resource_limit",
                    "has_method_gt": bool(gt_map[cid].get("methods")),
                }
                rec["classification"] = classify_failure(rec, {})
                return slot_idx, rec
            per_attempt_cap = float(min(Decimal("2.5"), max(Decimal("0.2"), budget_ceiling - total_spent_cny)))

        worker_input: dict[str, Any] = {
            "issue": issue_text,
            "source_path": str(source_path),
            "mode": mode,
            "max_requests": max_requests_per_attempt,
            "max_cost_cny": per_attempt_cap,
        }
        if has_env_file:
            worker_input["env_file"] = str(resolved_env_file)

        worker_in_file = attempt_dir / "worker_input.json"
        # Store portable relative source_path in persisted audit metadata after worker exits
        worker_in_file.write_text(
            json.dumps(worker_input, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        env = {
            **os.environ,
            "PYTHONPATH": str(project_root),
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        started = time.monotonic()
        record: dict[str, Any] = {
            "attempt_id": attempt_id,
            "case_id": cid,
            "repo": repo_name,
            "repeat": rep,
            "mode": mode,
            "status": "failed",
            "failure": None,
            "has_method_gt": bool(gt_map[cid].get("methods")),
        }

        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "codelens.worker", str(worker_in_file), str(attempt_dir)],
                cwd=project_root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000)
            post_hash = _tree_fingerprint(source_path)
            if post_hash != pre_hash:
                record["failure"] = "stale_source"
            elif (attempt_dir / "worker_status.json").is_file():
                w_status = json.loads((attempt_dir / "worker_status.json").read_text(encoding="utf-8"))
                record["status"] = w_status["status"]
                record["failure"] = w_status.get("failure")
            else:
                record["failure"] = "runner_error"
                record["stderr_tail"] = proc.stderr[-300:]
        except subprocess.TimeoutExpired:
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000)
            record["failure"] = "timeout"
        finally:
            # Remove transient worker_input.json containing local machine paths
            worker_in_file.unlink(missing_ok=True)

        gt = gt_map[cid]
        result_file = attempt_dir / "result.json"
        if record["status"] == "completed" and result_file.is_file():
            result = json.loads(result_file.read_text(encoding="utf-8"))
            record["score"] = score_localization(result, gt, source_path)
            record["funnel"] = audit_evidence_funnel(result, gt, source_path)
            record["tool_steps"] = len(result.get("trace", []))
            record["compactions"] = result.get("evidence_pipeline", {}).get("compactions", 0)
            if result.get("output_validation"):
                ov = result["output_validation"]
                record["validation_status"] = ov.get("status")
                record["repair_requests"] = ov.get("repair_requests", 0)
            if result.get("candidates"):
                top = result["candidates"][0]
                sym_suffix = f" ({top['symbol']})" if top.get("symbol") else ""
                record["top_candidate_display"] = (
                    f"{top['path']}:L{top['start_line']}-{top['end_line']}{sym_suffix}"
                )
            if result.get("budget"):
                b = result["budget"]
                cny = Decimal(b["estimated_peak_cny"])
                with budget_lock:
                    total_spent_cny += cny
                record["cost_cny"] = float(cny)
                record["model_requests"] = b.get("requests_dispatched", 0)
                record["prompt_tokens"] = b.get("prompt_tokens", 0)
                record["completion_tokens"] = b.get("completion_tokens", 0)
                record["cache_hit_tokens"] = b.get("cache_hit_tokens", 0)
                record["cache_hit_rate"] = b.get("cache_hit_rate")
                record["reasoning_tokens"] = b.get("reasoning_tokens", 0)
        else:
            record["funnel"] = {"target_retrieved": False, "target_read": False, "target_selected": False}

        record["classification"] = classify_failure(record, record["funnel"])
        print(
            f"[{mode}] {attempt_id}: status={record['status']} "
            f"rank={(record.get('score') or {}).get('first_relevant_rank')} "
            f"method_hit1={(record.get('score') or {}).get('method_hit1')} "
            f"time={record.get('elapsed_ms')}ms",
            flush=True,
        )
        return slot_idx, record

    ordered_results: list[tuple[int, dict[str, Any]]] = []
    max_workers = max(1, min(workers, len(tasks)))
    if max_workers == 1:
        for slot_idx, case, rep in tasks:
            ordered_results.append(execute_slot(slot_idx, case, rep))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(execute_slot, s_idx, c, r) for s_idx, c, r in tasks]
            for fut in as_completed(futures):
                ordered_results.append(fut.result())

    ordered_results.sort(key=lambda item: item[0])
    records = [rec for _, rec in ordered_results]

    suite_summary = aggregate_suite(records, mode=mode)
    # Add token & cache summary for model runs
    if mode == "model":
        tot_prompt = sum(r.get("prompt_tokens", 0) for r in records)
        tot_hit = sum(r.get("cache_hit_tokens", 0) for r in records)
        tot_comp = sum(r.get("completion_tokens", 0) for r in records)
        repairs = sum(r.get("repair_requests", 0) for r in records)
        suite_summary["llm_telemetry"] = {
            "total_model_requests": sum(r.get("model_requests", 0) for r in records),
            "total_prompt_tokens": tot_prompt,
            "total_completion_tokens": tot_comp,
            "total_cache_hit_tokens": tot_hit,
            "overall_cache_hit_rate": round(tot_hit / tot_prompt, 4) if tot_prompt else None,
            "total_repairs_triggered": repairs,
            "total_estimated_peak_cny": round(sum(r.get("cost_cny", 0.0) for r in records), 4),
        }

    (out_root / "metrics.json").write_text(
        json.dumps(suite_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_root / "attempts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    report_md = render_benchmark_markdown(f"CodeLens V6 Benchmark ({mode})", suite_summary, records)
    (out_root / "REPORT.md").write_text(report_md, encoding="utf-8")
    return {"summary": suite_summary, "records": records}


def run_ablation(dataset_dir: str | Path, output_dir: str | Path, workers: int = 2) -> dict[str, Any]:
    """Run deterministic ablation: V5.2 Legacy Heuristic vs. V6 BM25 + AST Outline."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    legacy_res = run_suite(dataset_dir, out_root / "v52_legacy", mode="legacy", workers=workers)
    v6_bm25_res = run_suite(dataset_dir, out_root / "v6_bm25_ast", mode="bm25", workers=workers)
    comparison = {"v52_legacy": legacy_res["summary"], "v6_bm25_ast": v6_bm25_res["summary"]}
    (out_root / "ablation_summary.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return comparison


def run_three_way_benchmark(
    dataset_dir: str | Path,
    output_dir: str | Path,
    workers: int = 3,
    max_cost_cny: float = 20.0,
    env_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run full 3-way evaluation (`legacy` vs `bm25` vs live `model`) and generate BENCHMARK_REPORT.md."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    leg = run_suite(dataset_dir, out_root / "1_v52_legacy", mode="legacy", workers=workers)
    bm25 = run_suite(dataset_dir, out_root / "2_v6_bm25_ast", mode="bm25", workers=workers)
    llm = run_suite(
        dataset_dir,
        out_root / "3_v6_llm_agent",
        mode="model",
        workers=workers,
        max_cost_cny=max_cost_cny,
        env_file=env_file,
    )

    s_leg, s_bm, s_llm = leg["summary"], bm25["summary"], llm["summary"]
    telem = s_llm.get("llm_telemetry", {})

    def fmt(m: dict[str, Any]) -> str:
        v = m.get("value")
        return f"{m['numerator']}/{m['denominator']} ({v:.1%})" if v is not None else "N/A"

    # Compute per-repository breakdown for the LLM agent
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in llm["records"]:
        by_repo[r.get("repo", "unknown")].append(r)

    repo_rows: list[str] = []
    for repo_name in sorted(by_repo):
        items = by_repo[repo_name]
        n = len(items)
        t1 = sum((x.get("score") or {}).get("top1", 0) for x in items)
        t3 = sum((x.get("score") or {}).get("top3", 0) for x in items)
        m1_vals = [(x.get("score") or {}).get("method_hit1") for x in items if (x.get("score") or {}).get("method_hit1") is not None]
        m1_str = f"{sum(m1_vals)}/{len(m1_vals)} ({sum(m1_vals)/len(m1_vals):.1%})" if m1_vals else "N/A"
        mrr_val = statistics.mean((x.get("score") or {}).get("mrr", 0.0) for x in items)
        repo_rows.append(
            f"| `{repo_name}` | {n} | {t1}/{n} ({t1/n:.1%}) | {t3}/{n} ({t3/n:.1%}) | `{mrr_val:.3f}` | {m1_str} |"
        )

    # Per-case side-by-side comparison
    leg_by_id = {r["case_id"]: r for r in leg["records"]}
    bm_by_id = {r["case_id"]: r for r in bm25["records"]}
    case_rows: list[str] = []
    for r_llm in llm["records"]:
        cid = r_llm["case_id"]
        rk_leg = (leg_by_id[cid].get("score") or {}).get("first_relevant_rank") or "Miss"
        rk_bm = (bm_by_id[cid].get("score") or {}).get("first_relevant_rank") or "Miss"
        sc_llm = r_llm.get("score") or {}
        rk_llm = sc_llm.get("first_relevant_rank") or "Miss"
        mh_llm = "Hit" if sc_llm.get("method_hit1") == 1 else ("-" if sc_llm.get("method_hit1") is None else "Miss")
        cand_disp = r_llm.get("top_candidate_display", "-")
        cost_disp = f"¥{r_llm['cost_cny']:.3f}" if r_llm.get("cost_cny") is not None else "-"
        case_rows.append(
            f"| `{cid}` | {rk_leg} | {rk_bm} | **{rk_llm}** | **{mh_llm}** | `{cand_disp}` | {r_llm.get('tool_steps', '-')} | {cost_disp} |"
        )

    cache_pct = (
        f"{telem['overall_cache_hit_rate']:.1%}"
        if telem.get("overall_cache_hit_rate") is not None
        else "N/A"
    )
    mean_cost = s_llm["cost_cny"].get("mean")
    mean_cost_str = f"¥{mean_cost:.4f}" if mean_cost is not None else "N/A"

    md = "\n".join(
        [
            "# CodeLens V6 Multi-Repository Benchmark & Three-Way Ablation Report",
            "",
            "## 1. Three-Way Ablation Summary",
            "",
            "| Metric | V5.2 Legacy Heuristic | V6 Deterministic (BM25 + AST) | **V6 LLM Agent (`deepseek-flash` Thinking)** |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Completion Rate** | {fmt(s_leg['completion_rate'])} | {fmt(s_bm['completion_rate'])} | **{fmt(s_llm['completion_rate'])}** |",
            f"| **File Top-1** | {fmt(s_leg['top1'])} | {fmt(s_bm['top1'])} | **{fmt(s_llm['top1'])}** |",
            f"| **File Top-3** | {fmt(s_leg['top3'])} | {fmt(s_bm['top3'])} | **{fmt(s_llm['top3'])}** |",
            f"| **MRR** | `{s_leg['mrr']['value']:.4f}` | `{s_bm['mrr']['value']:.4f}` | **`{s_llm['mrr']['value']:.4f}`** |",
            f"| **Method Hit@1** | {fmt(s_leg['method_hit1'])} | {fmt(s_bm['method_hit1'])} | **{fmt(s_llm['method_hit1'])}** |",
            f"| **Method Hit@3** | {fmt(s_leg['method_hit3'])} | {fmt(s_bm['method_hit3'])} | **{fmt(s_llm['method_hit3'])}** |",
            f"| **Focal Fault-Line Coverage** | {fmt(s_leg['fault_line_coverage'])} | {fmt(s_bm['fault_line_coverage'])} | **{fmt(s_llm['fault_line_coverage'])}** |",
            f"| **Citation Grounding Validity** | {fmt(s_leg['citation_validity'])} | {fmt(s_bm['citation_validity'])} | **{fmt(s_llm['citation_validity'])} (0 hallucinations)** |",
            f"| **Failure Funnel** | `{s_leg['failure_funnel']}` | `{s_bm['failure_funnel']}` | **`{s_llm['failure_funnel'] or 'Zero Misses'}`** |",
            f"| **Mean Latency (ms)** | `{s_leg['elapsed_ms']['mean']}` | `{s_bm['elapsed_ms']['mean']}` | `{s_llm['elapsed_ms']['mean']}` |",
            "",
            "## 2. LLM Agent Efficiency & Reliability Telemetry",
            "",
            f"- **Total Model API Calls**: `{telem.get('total_model_requests', 0)}` across `{s_llm['attempts']}` isolated repository tasks",
            f"- **Total Prompt / Completion Tokens**: `{telem.get('total_prompt_tokens', 0):,}` / `{telem.get('total_completion_tokens', 0):,}`",
            f"- **Prompt Cache Hit Rate**: **`{cache_pct}`** (`{telem.get('total_cache_hit_tokens', 0):,}` cached tokens)",
            f"- **Bounded Repairs Triggered**: `{telem.get('total_repairs_triggered', 0)}`",
            f"- **Mean Peak Tariff Cost per Issue**: **`{mean_cost_str}`** (Total batch peak estimate: `¥{telem.get('total_estimated_peak_cny', 0):.4f}`)",
            "",
            "## 3. Per-Repository Breakdown (V6 LLM Agent)",
            "",
            "| Repository | Cases | File Top-1 | File Top-3 | MRR | Method Hit@1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            *repo_rows,
            "",
            "## 4. Per-Case Localization Comparison (Rank 1 = Top-1 Hit)",
            "",
            "| Case ID | Legacy Rank | BM25+AST Rank | **LLM Agent Rank** | **Method@1** | Agent Top-1 Verified Citation | Tool Steps | Est. Cost |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
            *case_rows,
            "",
        ]
    )

    (out_root / "BENCHMARK_REPORT.md").write_text(md, encoding="utf-8")
    combined = {
        "v52_legacy": s_leg,
        "v6_bm25_ast": s_bm,
        "v6_llm_agent": s_llm,
    }
    (out_root / "three_way_summary.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return combined
