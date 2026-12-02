"""Integration tests for isolated worker evaluation, funnel metrics, and SSE Workbench."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from codelens.eval_runner import run_suite
from codelens.server import create_server


class EvalAndServerTests(unittest.TestCase):
    def test_isolated_benchmark_suite_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo_dir = tmp / "repo" / "app"
            repo_dir.mkdir(parents=True)
            (repo_dir / "handler.py").write_text(
                "import os\n\ndef cleanup_temp_spool(spool_path: str) -> None:\n"
                "    fd = open(spool_path, 'w')\n"
                "    os.unlink(spool_path)\n",
                encoding="utf-8",
            )
            issue_file = tmp / "issue.txt"
            issue_file.write_text(
                'Traceback (most recent call last):\n'
                '  File "app/handler.py", line 5, in cleanup_temp_spool\n'
                '    os.unlink(spool_path)\n'
                'PermissionError: file in use\n',
                encoding="utf-8",
            )
            dataset_dir = tmp / "dataset"
            dataset_dir.mkdir()
            (dataset_dir / "cases.json").write_text(
                json.dumps(
                    {
                        "schema_version": "codelens-dataset-v6",
                        "dataset_id": "unit-test",
                        "cases": [
                            {
                                "id": "case-1",
                                "issue_url": "https://github.com/example/repo/issues/1",
                                "base_commit": "0" * 40,
                                "issue_path": str(issue_file),
                                "source_path": str(tmp / "repo"),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (dataset_dir / "ground_truth.json").write_text(
                json.dumps(
                    {
                        "mode": "evaluator_only",
                        "cases": [
                            {
                                "id": "case-1",
                                "fault_files": ["app/handler.py"],
                                "methods": [
                                    {
                                        "path": "app/handler.py",
                                        "name": "cleanup_temp_spool",
                                        "start_line": 3,
                                        "end_line": 5,
                                    }
                                ],
                                "fault_ranges": [{"path": "app/handler.py", "start_line": 4, "end_line": 5}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = tmp / "out"
            res = run_suite(dataset_dir, out_dir, mode="bm25")
            summary = res["summary"]
            self.assertEqual(summary["top1"]["value"], 1.0)
            self.assertEqual(summary["method_hit1"]["value"], 1.0)
            self.assertEqual(summary["unsupported_citations"], 0)

    def test_workbench_http_security_and_sse_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            server = create_server(host="127.0.0.1", port=0, data_dir=tmp_str)
            port = server.server_port
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Cross-site Origin must be rejected with 403
                bad_req = urllib.request.Request(
                    f"{base}/api/status", headers={"Origin": "http://evil.example"}
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                # 2. Import built-in sample repo
                imp_req = urllib.request.Request(
                    f"{base}/api/import",
                    data=json.dumps({"source": "sample"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(imp_req, timeout=5) as resp:
                    repo_id = json.loads(resp.read())["repository"]["id"]

                # 3. Stream SSE localization events
                sse_req = urllib.request.Request(
                    f"{base}/api/analyze/stream",
                    data=json.dumps(
                        {
                            "repository_id": repo_id,
                            "issue": 'File "taskflow/runner.py", line 32, in execute_with_checkpoint\nPermissionError on os.unlink',
                            "mode": "bm25",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sse_req, timeout=10) as resp:
                    raw_sse = resp.read().decode("utf-8")
                self.assertIn("event: step", raw_sse)
                self.assertIn("event: result", raw_sse)
                self.assertIn("taskflow/runner.py", raw_sse)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
