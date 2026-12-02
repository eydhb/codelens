"""Build a 25-30 case multi-repository benchmark from SWE-bench Lite JSONL/Parquet exports.

Automatically extracts File-level and AST Method-level Ground Truth from official unified
patches (`patch` field) and checks out exact `base_commit` trees into isolated directories.
Run this script on a network-enabled host to scale evaluation from 3 to 30+ cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from codelens.ast_index import enclosing_symbol, extract_symbols  # noqa: E402

DEFAULT_REPOS = (
    "pallets/flask",
    "psf/requests",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sympy/sympy",
)

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)
_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+\d+(?:,\d+)?\s+@@", re.MULTILINE)


def parse_patch_ground_truth(patch_text: str, source_root: Path) -> tuple[list[str], list[dict], list[dict]]:
    """Derive modified source files, focal hunk ranges, and enclosing AST methods from a Git diff."""
    fault_files: list[str] = []
    fault_ranges: list[dict] = []
    methods: list[dict] = []
    seen_methods: set[tuple[str, str]] = set()

    chunks = re.split(r"(?=^diff --git )", patch_text, flags=re.MULTILINE)
    for chunk in chunks:
        file_match = _DIFF_FILE_RE.search(chunk)
        if not file_match:
            continue
        rel_path = file_match.group(1).strip()
        if rel_path == "/dev/null" or rel_path.startswith(("tests/", "test/", "docs/", "doc/")):
            continue
        if rel_path.endswith((".md", ".rst", ".txt")):
            continue

        file_path = source_root / rel_path
        if not file_path.is_file():
            continue
        if rel_path not in fault_files:
            fault_files.append(rel_path)

        source_text = file_path.read_text(encoding="utf-8", errors="replace")
        syms = extract_symbols(rel_path, source_text)

        for hunk in _HUNK_RE.finditer(chunk):
            start_ln = max(1, int(hunk.group(1)))
            count = max(1, int(hunk.group(2) or "1"))
            end_ln = start_ln + count - 1
            fault_ranges.append({"path": rel_path, "start_line": start_ln, "end_line": end_ln})
            enc = enclosing_symbol(syms, (start_ln + end_ln) // 2)
            if enc and (rel_path, enc.qualname) not in seen_methods:
                seen_methods.add((rel_path, enc.qualname))
                methods.append(
                    {
                        "path": rel_path,
                        "name": enc.qualname,
                        "start_line": enc.start_line,
                        "end_line": enc.end_line,
                    }
                )

    return fault_files, methods, fault_ranges


def build_from_jsonl(jsonl_path: Path, output_dir: Path, max_cases: int = 30) -> None:
    out_root = output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repo_cache = out_root / "_repo_cache"
    repo_cache.mkdir(exist_ok=True)

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [r for r in rows if r.get("repo") in DEFAULT_REPOS][:max_cases]

    cases_manifest = []
    gt_cases = []

    for row in selected:
        instance_id = row["instance_id"]
        repo_slug = row["repo"]
        base_commit = row["base_commit"]
        problem = row["problem_statement"]
        patch_text = row["patch"]

        bare_dir = repo_cache / repo_slug.replace("/", "__")
        if not bare_dir.exists():
            subprocess.run(
                ["git", "clone", "--filter=blob:none", f"https://github.com/{repo_slug}.git", str(bare_dir)],
                check=True,
            )

        worktree_dir = out_root / "inputs" / instance_id / "source"
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)
        if not worktree_dir.exists():
            subprocess.run(
                ["git", "-C", str(bare_dir), "worktree", "add", "--detach", str(worktree_dir), base_commit],
                check=True,
            )

        fault_files, methods, fault_ranges = parse_patch_ground_truth(patch_text, worktree_dir)
        if not fault_files:
            continue

        issue_file = out_root / "cases" / instance_id / "issue.txt"
        issue_file.parent.mkdir(parents=True, exist_ok=True)
        issue_file.write_text(problem, encoding="utf-8")

        cases_manifest.append(
            {
                "id": instance_id,
                "issue_url": f"https://github.com/{repo_slug}",
                "base_commit": base_commit,
                "issue_path": issue_file.relative_to(out_root).as_posix(),
                "source_path": worktree_dir.relative_to(out_root).as_posix(),
            }
        )
        gt_cases.append(
            {
                "id": instance_id,
                "fault_files": fault_files,
                "methods": methods,
                "fault_ranges": fault_ranges,
                "fix_commit": row.get("environment_setup_commit", ""),
                "rationale": "Extracted automatically from SWE-bench Lite gold patch.",
            }
        )

    (out_root / "cases.json").write_text(
        json.dumps(
            {"schema_version": "codelens-dataset-v6", "dataset_id": "swebench-lite-30", "cases": cases_manifest},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_root / "ground_truth.json").write_text(
        json.dumps({"mode": "evaluator_only", "cases": gt_cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(cases_manifest)} SWE-bench cases at {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swebench-jsonl", type=Path, required=True, help="Path to SWE-bench Lite JSONL file")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/datasets/swebench-30"))
    parser.add_argument("--max-cases", type=int, default=30)
    args = parser.parse_args()
    build_from_jsonl(args.swebench_jsonl, args.output, args.max_cases)


if __name__ == "__main__":
    main()
