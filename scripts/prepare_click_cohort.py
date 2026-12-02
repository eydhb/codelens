"""Import and lock the verified Click cohort from an upstream V5.2 archive directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def import_click_v4(v52_dataset_dir: Path, target_dir: Path, copy_sources: bool = False) -> dict:
    v52_root = v52_dataset_dir.resolve()
    out_root = target_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cases_v2 = json.loads((v52_root / "cases.v2.json").read_text(encoding="utf-8"))
    gt = json.loads((v52_root / "ground_truth.json").read_text(encoding="utf-8"))

    clean_cases = []
    for c in cases_v2["cases"]:
        cid = c["id"]
        src_issue = (v52_root / c["input"]).resolve()
        src_tree = (v52_root / c["source"]).resolve()

        dst_case_dir = out_root / "cases" / cid
        dst_case_dir.mkdir(parents=True, exist_ok=True)
        dst_issue = dst_case_dir / "issue.txt"
        shutil.copy2(src_issue, dst_issue)

        if copy_sources:
            dst_tree = out_root / "inputs" / cid / "source"
            if dst_tree.exists():
                shutil.rmtree(dst_tree)
            shutil.copytree(src_tree, dst_tree)
            source_ref = dst_tree.relative_to(out_root).as_posix()
        else:
            source_ref = str(src_tree)

        clean_cases.append(
            {
                "id": cid,
                "issue_url": c["issue_url"],
                "base_commit": c["base_commit"],
                "issue_path": dst_issue.relative_to(out_root).as_posix(),
                "source_path": source_ref,
                "issue_sha256": hashlib.sha256(dst_issue.read_bytes()).hexdigest(),
            }
        )

    manifest = {
        "schema_version": "codelens-dataset-v6",
        "dataset_id": "click-v4-verified",
        "cases": clean_cases,
    }
    clean_gt = {
        "mode": "evaluator_only",
        "cases": [
            {
                "id": item["id"],
                "fault_files": item["fault_files"],
                "methods": item["methods"],
                "fault_ranges": item["fault_ranges"],
                "fix_commit": item["fix_commit"],
                "rationale": item["rationale"],
            }
            for item in gt["cases"]
        ],
    }

    (out_root / "cases.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_root / "ground_truth.json").write_text(
        json.dumps(clean_gt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dataset",
        type=Path,
        required=True,
        help="Path to upstream Click dataset archive directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/datasets/click-v4"),
    )
    parser.add_argument(
        "--copy-sources",
        action="store_true",
        help="Copy full pre-fix source trees into benchmarks/datasets for standalone portability",
    )
    args = parser.parse_args()
    manifest = import_click_v4(args.source_dataset, args.output, copy_sources=args.copy_sources)
    print(f"Prepared {len(manifest['cases'])} verified cases at {args.output}")


if __name__ == "__main__":
    main()
