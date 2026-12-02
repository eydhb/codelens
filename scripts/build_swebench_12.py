"""Build a portable 12-case multi-repository real-defect benchmark (`swebench-12`).

Combines:
- 3 verified `pallets/click` historical issues (#3802, #936, #1905)
- 3 `pallets/flask` issues from `princeton-nlp/SWE-bench_Lite`
- 6 `psf/requests` issues from `princeton-nlp/SWE-bench_Lite`

Total: 12 real-world open-source Python defects across 3 distinct repositories (`click`, `flask`, `requests`),
with portable relative paths (`inputs/<id>/source` and `cases/<id>/issue.txt`) and zero machine-local paths!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.fetch_swebench_lite import parse_patch_ground_truth  # noqa: E402


def find_git() -> list[str]:
    git_bin = os.environ.get("GIT_EXECUTABLE") or shutil.which("git")
    if not git_bin:
        for cand in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files (x86)\Git\cmd\git.exe"):
            if Path(cand).is_file():
                git_bin = cand
                break
    if not git_bin:
        raise RuntimeError("Git executable not found; add git to PATH or set GIT_EXECUTABLE")
    cmd = [git_bin]
    if os.name == "nt":
        cmd.extend(["-c", "http.sslBackend=schannel"])
    return cmd


def fetch_swebench_subset() -> list[dict]:
    url = (
        "https://datasets-server.huggingface.co/rows?"
        "dataset=princeton-nlp%2FSWE-bench_Lite&config=default&split=test&offset=100&length=100"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "CodeLens-V6-Builder"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    target_repos = {"pallets/flask", "psf/requests"}
    selected = [r["row"] for r in data["rows"] if r["row"].get("repo") in target_repos]
    return selected


def build_cohort(output_dir: Path, click_v52_dir: Path | None = None) -> None:
    out_root = output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root = out_root / "inputs" / "_bare_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    git_prefix = find_git()
    cases_manifest: list[dict] = []
    gt_cases: list[dict] = []

    # Part A: Include the 3 verified Click issues (copying sources into gitignored `inputs/` for portability)
    if click_v52_dir and (click_v52_dir / "cases.v2.json").is_file():
        v52_cases = json.loads((click_v52_dir / "cases.v2.json").read_text(encoding="utf-8"))["cases"]
        v52_gt = {
            c["id"]: c
            for c in json.loads((click_v52_dir / "ground_truth.json").read_text(encoding="utf-8"))["cases"]
        }
        for c in v52_cases:
            cid = c["id"]
            src_issue = (click_v52_dir / c["input"]).resolve()
            src_tree = (click_v52_dir / c["source"]).resolve()

            dst_issue = out_root / "cases" / cid / "issue.txt"
            dst_issue.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_issue, dst_issue)

            dst_tree = out_root / "inputs" / cid / "source"
            if not dst_tree.exists():
                dst_tree.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_tree, dst_tree)

            gt_item = v52_gt[cid]
            cases_manifest.append(
                {
                    "id": cid,
                    "repo": "pallets/click",
                    "issue_url": c["issue_url"],
                    "base_commit": c["base_commit"],
                    "issue_path": dst_issue.relative_to(out_root).as_posix(),
                    "source_path": dst_tree.relative_to(out_root).as_posix(),
                    "issue_sha256": hashlib.sha256(dst_issue.read_bytes()).hexdigest(),
                }
            )
            gt_cases.append(
                {
                    "id": cid,
                    "repo": "pallets/click",
                    "fault_files": gt_item["fault_files"],
                    "methods": gt_item["methods"],
                    "fault_ranges": gt_item["fault_ranges"],
                    "fix_commit": gt_item["fix_commit"],
                    "rationale": gt_item["rationale"],
                }
            )
            print(f"[click] Prepared {cid}", flush=True)

    # Part B: Fetch 9 real SWE-bench Lite issues across `pallets/flask` (3) and `psf/requests` (6)
    swe_rows = fetch_swebench_subset()
    for row in swe_rows:
        cid = row["instance_id"]
        repo_slug = row["repo"]
        base_commit = row["base_commit"]
        problem = row["problem_statement"]
        patch_text = row["patch"]

        bare_dir = cache_root / repo_slug.replace("/", "__")
        if not bare_dir.exists():
            print(f"[clone] Cloning blobless cache for {repo_slug}...", flush=True)
            subprocess.run(
                [*git_prefix, "clone", "--bare", "--filter=blob:none", f"https://github.com/{repo_slug}.git", str(bare_dir)],
                check=True,
            )

        worktree_dir = out_root / "inputs" / cid / "source"
        if not worktree_dir.exists():
            worktree_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [*git_prefix, "-C", str(bare_dir), "worktree", "add", "--detach", str(worktree_dir), base_commit],
                check=True,
            )

        fault_files, methods, fault_ranges = parse_patch_ground_truth(patch_text, worktree_dir)
        if not fault_files:
            continue

        dst_issue = out_root / "cases" / cid / "issue.txt"
        dst_issue.parent.mkdir(parents=True, exist_ok=True)
        dst_issue.write_text(problem, encoding="utf-8")

        cases_manifest.append(
            {
                "id": cid,
                "repo": repo_slug,
                "issue_url": f"https://github.com/{repo_slug}",
                "base_commit": base_commit,
                "issue_path": dst_issue.relative_to(out_root).as_posix(),
                "source_path": worktree_dir.relative_to(out_root).as_posix(),
                "issue_sha256": hashlib.sha256(dst_issue.read_bytes()).hexdigest(),
            }
        )
        gt_cases.append(
            {
                "id": cid,
                "repo": repo_slug,
                "fault_files": fault_files,
                "methods": methods,
                "fault_ranges": fault_ranges,
                "fix_commit": row.get("version", ""),
                "rationale": f"Automatically derived from official SWE-bench Lite gold patch for {cid}.",
            }
        )
        print(f"[swe-bench] Prepared {cid} ({repo_slug}) -> fault_files={fault_files}, methods={[m['name'] for m in methods]}", flush=True)

    (out_root / "cases.json").write_text(
        json.dumps(
            {
                "schema_version": "codelens-dataset-v6",
                "dataset_id": "multi-repo-swebench-12",
                "repositories": sorted({c["repo"] for c in cases_manifest}),
                "cases": cases_manifest,
            },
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
    print(f"Successfully built {len(cases_manifest)} multi-repository cases at {out_root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/datasets/swebench-12"))
    parser.add_argument(
        "--click-v52-dir",
        type=Path,
        default=None,
        help="Optional path to pre-archived Click dataset directory",
    )
    args = parser.parse_args()
    click_dir = args.click_v52_dir if (args.click_v52_dir and args.click_v52_dir.exists()) else None
    build_cohort(args.output, click_dir)


if __name__ == "__main__":
    main()
