"""Unit tests for repository security boundaries, AST symbol indexing, and BM25 ranking."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from codelens.ast_index import enclosing_symbol, extract_symbols
from codelens.repository import Repository
from codelens.retrieval import extract_issue_signals, match_traceback_path


class RepositoryAndAstTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        (self.root / "CHANGES.md").write_text(
            "\n".join(f"- Mention of compute_quota on line {i}" for i in range(60)),
            encoding="utf-8",
        )
        (self.root / "docs").mkdir()
        (self.root / "docs" / "guide.md").write_text(
            "Documentation for `compute_quota` and `QuotaManager`.\n",
            encoding="utf-8",
        )
        (self.root / "src" / "billing").mkdir(parents=True)
        (self.root / "src" / "billing" / "quota.py").write_text(
            '''"""Quota enforcement module."""


class QuotaManager:
    """Tracks per-tenant usage limits."""

    def __init__(self, max_units: int = 100) -> None:
        self.max_units = max_units

    def compute_quota(self, used: int, override: int | None = None) -> int:
        limit = override if override is not None else self.max_units
        if used > limit:
            raise ValueError("quota exceeded")
        return limit - used


async def refresh_remote_quota(tenant_id: str) -> dict:
    return {"tenant": tenant_id}
''',
            encoding="utf-8",
        )
        (self.root / ".env").write_text("SECRET_TOKEN=topsecret\n", encoding="utf-8")
        (self.root / "credentials.json").write_text('{"key":"secret"}', encoding="utf-8")
        self.repo = Repository(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_security_blocks_traversal_and_secrets(self) -> None:
        files = self.repo.list_files()["files"]
        self.assertNotIn(".env", files)
        self.assertNotIn("credentials.json", files)
        for bad_path in ("../outside.py", "/etc/passwd", "C:\\Windows\\win.ini", ".env", "credentials.json"):
            with self.assertRaises(ValueError):
                self.repo.read_file(bad_path, 1, 5)

    def test_ast_outline_and_enclosing_symbol(self) -> None:
        outline = self.repo.outline_file("src/billing/quota.py")
        qualnames = [s["qualname"] for s in outline["symbols"]]
        self.assertEqual(
            qualnames,
            ["QuotaManager", "QuotaManager.__init__", "QuotaManager.compute_quota", "refresh_remote_quota"],
        )

        raw = (self.root / "src" / "billing" / "quota.py").read_text(encoding="utf-8")
        syms = extract_symbols("src/billing/quota.py", raw)
        enc = enclosing_symbol(syms, 13)
        self.assertIsNotNone(enc)
        assert enc is not None
        self.assertEqual(enc.qualname, "QuotaManager.compute_quota")

    def test_find_symbol_locates_method_precisely(self) -> None:
        res = self.repo.find_symbol("compute_quota")
        self.assertEqual(res["total_matches"], 1)
        hit = res["matches"][0]
        self.assertEqual(hit["path"], "src/billing/quota.py")
        self.assertEqual(hit["qualname"], "QuotaManager.compute_quota")

    def test_search_code_ranks_source_above_changelog_flood(self) -> None:
        # Even though CHANGES.md has 60 hits alphabetically before `src/`,
        # `src/billing/quota.py` must rank #1!
        res = self.repo.search_code("compute_quota", limit=10)
        self.assertGreater(len(res["matches"]), 0)
        self.assertEqual(res["matches"][0]["path"], "src/billing/quota.py")

    def test_chained_traceback_and_identifier_extraction(self) -> None:
        issue = """Unhandled ValueError when calling `QuotaManager.compute_quota()`

Traceback (most recent call last):
  File "/usr/lib/python3.11/site-packages/billing/cli.py", line 12, in main
ValueError: first

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "F:\\venv\\Lib\\site-packages\\billing\\quota.py", line 13, in compute_quota
    raise ValueError("quota exceeded")
RuntimeError: fatal
"""
        signals = extract_issue_signals(issue)
        self.assertEqual(len(signals.traceback_frames), 2)
        self.assertFalse(signals.traceback_frames[0].is_innermost_block)
        self.assertTrue(signals.traceback_frames[1].is_innermost_block)
        self.assertIn("compute_quota", signals.code_identifiers)

        all_files = self.repo.list_files()["files"]
        mapped = match_traceback_path(signals.traceback_frames[1].raw_path, all_files)
        self.assertEqual(mapped, ["src/billing/quota.py"])


if __name__ == "__main__":
    unittest.main()
