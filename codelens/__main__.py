"""Unified CLI entrypoint for CodeLens V6 (`python -m codelens`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .agent import analyze
from .eval_runner import run_ablation, run_suite, run_three_way_benchmark
from .model import BudgetGuard, ModelClient
from .repository import Repository
from .server import create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="codelens",
        description="CodeLens V6 — Evidence-grounded repository issue localization agent",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. `serve`
    p_serve = sub.add_parser("serve", help="Start the local SSE Web Workbench")
    p_serve.add_argument("--port", type=int, default=8766)

    # 2. `analyze`
    p_analyze = sub.add_parser("analyze", help="Analyze a single issue on a local repository")
    p_analyze.add_argument("--repo", type=Path, required=True, help="Path to target repository")
    p_analyze.add_argument("--issue", type=str, required=True, help="Issue text or path to issue .txt file")
    p_analyze.add_argument("--mode", choices=["bm25", "model", "legacy"], default="bm25")
    p_analyze.add_argument("--max-cost-cny", type=float, default=2.0)
    p_analyze.add_argument("--env-file", type=Path, default=None)
    p_analyze.add_argument("--output", type=Path, default=None)

    # 3. `benchmark`
    p_bench = sub.add_parser("benchmark", help="Run isolated benchmark or 3-way ablation")
    p_bench.add_argument(
        "--dataset",
        type=Path,
        default=Path("benchmarks/datasets/swebench-12"),
        help="Dataset directory containing cases.json and ground_truth.json",
    )
    p_bench.add_argument("--output", type=Path, required=True, help="Output directory for results")
    p_bench.add_argument("--mode", choices=["bm25", "model", "legacy"], default="bm25")
    p_bench.add_argument("--ablation", action="store_true", help="Run V5.2 Legacy vs V6 BM25+AST ablation")
    p_bench.add_argument(
        "--three-way",
        action="store_true",
        help="Run full 3-way comparison (Legacy vs BM25+AST vs Live LLM Agent)",
    )
    p_bench.add_argument("--workers", type=int, default=3, help="Parallel isolated worker processes")
    p_bench.add_argument("--repetitions", type=int, default=1)
    p_bench.add_argument("--max-cost-cny", type=float, default=20.0)
    p_bench.add_argument("--env-file", type=Path, default=None)

    args = parser.parse_args(argv)
    if not args.command:
        args.command = "serve"
        args.port = 8766

    if args.command == "serve":
        server = create_server(port=args.port)
        print(f"CodeLens V6 Workbench running at: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    if args.command == "analyze":
        issue_arg = Path(args.issue)
        issue_text = issue_arg.read_text(encoding="utf-8") if issue_arg.is_file() else args.issue
        repo = Repository(args.repo)
        client = ModelClient(
            env_file=args.env_file,
            budget=BudgetGuard(max_requests=28, max_cost_cny=args.max_cost_cny),
        )
        result = analyze(repo, issue_text, mode=args.mode, model_client=client)
        formatted = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(formatted + "\n", encoding="utf-8")
            print(f"Saved localization result to {args.output}")
        else:
            print(formatted)
        return 0

    if args.command == "benchmark":
        if args.three_way:
            summary = run_three_way_benchmark(
                args.dataset,
                args.output,
                workers=args.workers,
                max_cost_cny=args.max_cost_cny,
                env_file=args.env_file,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.ablation:
            summary = run_ablation(args.dataset, args.output, workers=args.workers)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            res = run_suite(
                args.dataset,
                args.output,
                mode=args.mode,
                repetitions=args.repetitions,
                workers=args.workers,
                max_cost_cny=args.max_cost_cny,
                env_file=args.env_file,
            )
            print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
