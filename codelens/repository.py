"""Read-only, security-hardened, AST- and BM25-equipped repository inspector.

Repository code is strictly treated as untrusted data and is never executed.
"""

from __future__ import annotations

from collections import Counter
import fnmatch
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .ast_index import SymbolInfo, enclosing_symbol, extract_symbols
from .retrieval import BM25Index, source_path_prior


class Repository:
    """Inspect source text and AST structure beneath one resolved local directory."""

    MAX_FILES = 20_000
    MAX_ENTRIES = 100_000
    MAX_FILE_BYTES = 1_048_576
    MAX_READ_LINES = 400
    MAX_MATCHES = 200
    MAX_QUERY_LENGTH = 256

    IGNORED_DIRS = frozenset(
        {
            ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
            "target", "build", "dist", "out", "bin", "obj", ".idea", ".vscode",
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
            ".next", ".nuxt", ".cache", "cache", "coverage", ".gradle",
            ".aws", ".ssh", ".azure", ".terraform", "vendor",
        }
    )
    EXTENSIONS = frozenset(
        {
            ".java", ".kt", ".kts", ".scala", ".py", ".pyi", ".js", ".jsx",
            ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".c", ".h", ".cpp",
            ".hpp", ".cc", ".cs", ".fs", ".rb", ".php", ".swift", ".m",
            ".mm", ".vue", ".svelte", ".html", ".css", ".scss", ".less",
            ".sql", ".graphql", ".proto", ".xml", ".json", ".yaml", ".yml",
            ".toml", ".ini", ".cfg", ".properties", ".gradle", ".md", ".rst",
            ".txt", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".r", ".dart",
            ".ex", ".exs", ".erl", ".hrl", ".clj", ".cljs",
        }
    )
    FILE_NAMES = frozenset(
        {
            "makefile", "dockerfile", "jenkinsfile", "gemfile", "rakefile",
            "procfile", "cmakelists.txt", ".gitignore", ".dockerignore",
        }
    )
    SECRET_NAMES = frozenset(
        {
            "credentials.json", "credentials", "secrets.json", "secrets.yaml",
            "secrets.yml", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
            ".npmrc", ".pypirc", ".netrc",
        }
    )

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("repo_path must be an existing directory")
        self._files: tuple[str, ...] | None = None
        self._truncated = False
        self._symbol_cache: dict[str, tuple[str, list[SymbolInfo]]] = {}
        self._bm25: BM25Index | None = None

    @staticmethod
    def _is_link(path: Path) -> bool:
        """Reject symlinks and Windows junction/reparse points."""
        info = path.lstat()
        return stat.S_ISLNK(info.st_mode) or bool(
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )

    @classmethod
    def _allowed(cls, relative: PurePosixPath) -> bool:
        parts = [part.casefold() for part in relative.parts]
        if not parts or any(part.startswith(".env") for part in parts):
            return False
        if any(part in cls.IGNORED_DIRS for part in parts[:-1]):
            return False
        name = parts[-1]
        if name in cls.SECRET_NAMES:
            return False
        if name.startswith(("service-account", "service_account")):
            return False
        return name in cls.FILE_NAMES or relative.suffix.casefold() in cls.EXTENSIONS

    def _safe_path(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or "\x00" in relative:
            raise ValueError("path must be a nonempty repository-relative path")
        normalized = relative.replace("\\", "/").strip("/")
        parsed = PurePosixPath(normalized)
        if not normalized or parsed.is_absolute() or ".." in parsed.parts or ":" in normalized:
            raise ValueError("path must stay inside the repository")
        if not self._allowed(parsed):
            raise ValueError("file is excluded from repository inspection")
        current = self.root
        for part in parsed.parts:
            current = current / part
            if self._is_link(current):
                raise ValueError("symlinks and junctions are not inspected")
        resolved = current.resolve(strict=True)
        if not resolved.is_relative_to(self.root) or not resolved.is_file():
            raise ValueError("path must identify a regular file inside the repository")
        return resolved

    def _read_text(self, relative: str) -> tuple[str, str]:
        path = self._safe_path(relative)
        if path.stat().st_size > self.MAX_FILE_BYTES:
            raise ValueError("file exceeds the 1 MiB inspection limit")
        with path.open("rb") as handle:
            raw = handle.read(self.MAX_FILE_BYTES + 1)
        if len(raw) > self.MAX_FILE_BYTES:
            raise ValueError("file exceeds the 1 MiB inspection limit")
        if b"\x00" in raw:
            raise ValueError("binary files are not inspected")
        return raw.decode("utf-8-sig", errors="replace"), hashlib.sha256(raw).hexdigest()

    def _ensure_index(self) -> tuple[tuple[str, ...], bool]:
        if self._files is not None:
            return self._files, self._truncated

        collected: list[str] = []
        entries = 0
        stopped = False

        def walk_error(_error: OSError) -> None:
            self._truncated = True

        for directory, directories, files in os.walk(
            self.root, topdown=True, followlinks=False, onerror=walk_error
        ):
            base = Path(directory)
            safe_directories: list[str] = []
            for name in sorted(directories, key=lambda value: (value.casefold(), value)):
                entries += 1
                if entries > self.MAX_ENTRIES:
                    stopped = True
                    break
                if name.casefold() in self.IGNORED_DIRS or name.casefold().startswith(".env"):
                    continue
                try:
                    path = base / name
                    if not self._is_link(path) and path.resolve().is_relative_to(self.root):
                        safe_directories.append(name)
                except OSError:
                    self._truncated = True
            directories[:] = safe_directories
            if stopped:
                break
            for name in sorted(files, key=lambda value: (value.casefold(), value)):
                entries += 1
                if entries > self.MAX_ENTRIES:
                    stopped = True
                    break
                path = base / name
                relative = path.relative_to(self.root).as_posix()
                if not self._allowed(PurePosixPath(relative)):
                    continue
                try:
                    if self._is_link(path) or not path.is_file():
                        continue
                    if path.stat().st_size > self.MAX_FILE_BYTES:
                        self._truncated = True
                        continue
                except OSError:
                    self._truncated = True
                    continue
                if len(collected) >= self.MAX_FILES:
                    stopped = True
                    break
                collected.append(relative)
            if stopped:
                break

        self._truncated = self._truncated or stopped
        # Order source code files ahead of docs/changelogs when listing or scanning.
        self._files = tuple(sorted(collected, key=lambda value: (value.casefold(), value)))
        return self._files, self._truncated

    def list_files(
        self,
        path_prefix: str = "",
        glob_pattern: str = "",
        limit: int | None = None,
    ) -> dict:
        """List allowed repository files with optional directory prefix, glob, and summary counts."""
        all_files, index_truncated = self._ensure_index()
        prefix = path_prefix.replace("\\", "/").strip("/") if isinstance(path_prefix, str) else ""
        if ".." in prefix.split("/") or ":" in prefix:
            raise ValueError("invalid path_prefix")

        filtered = list(all_files)
        if prefix:
            filtered = [f for f in filtered if f == prefix or f.startswith(prefix + "/")]
        if glob_pattern and glob_pattern != "*":
            filtered = [
                f for f in filtered
                if fnmatch.fnmatch(f, glob_pattern) or fnmatch.fnmatch(f.rsplit("/", 1)[-1], glob_pattern)
            ]

        dir_counts: Counter[str] = Counter()
        for f in filtered:
            top = f.split("/", 1)[0] if "/" in f else "."
            dir_counts[top] += 1

        total_matching = len(filtered)
        truncated = index_truncated
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("limit must be a positive integer")
            if len(filtered) > limit:
                # Prioritize production source files when truncating a broad listing.
                filtered = sorted(
                    filtered,
                    key=lambda p: (-source_path_prior(p), p.casefold(), p),
                )[:limit]
                truncated = True

        return {
            "files": filtered,
            "total_matching": total_matching,
            "directory_counts": dict(sorted(dir_counts.items())),
            "truncated": truncated,
        }

    def bm25_index(self) -> BM25Index:
        """Build or return cached Okapi BM25 index across all readable repository files."""
        if self._bm25 is not None:
            return self._bm25
        all_files, _ = self._ensure_index()
        docs: dict[str, str] = {}
        for rel in all_files:
            try:
                content, _ = self._read_text(rel)
                docs[rel] = content
            except (OSError, ValueError):
                continue
        self._bm25 = BM25Index(docs)
        return self._bm25

    def _symbols_for(self, relative: str) -> list[SymbolInfo]:
        content, digest = self._read_text(relative)
        norm = PurePosixPath(relative.replace("\\", "/")).as_posix()
        cached = self._symbol_cache.get(norm)
        if cached and cached[0] == digest:
            return cached[1]
        symbols = extract_symbols(norm, content)
        self._symbol_cache[norm] = (digest, symbols)
        return symbols

    def outline_file(self, path: str, max_symbols: int = 200) -> dict:
        """Return AST symbol definitions (classes, methods, functions) and line spans for `path`."""
        content, digest = self._read_text(path)
        norm = PurePosixPath(path.replace("\\", "/")).as_posix()
        symbols = self._symbols_for(norm)
        truncated = len(symbols) > max_symbols
        return {
            "path": norm,
            "sha256": digest,
            "total_lines": len(content.splitlines()),
            "symbol_count": len(symbols),
            "truncated": truncated,
            "symbols": [s.to_dict() for s in symbols[:max_symbols]],
        }

    def find_symbol(self, name: str, kind: str = "any", limit: int = 30) -> dict:
        """Locate AST symbol definitions across the repository matching `name`."""
        if not isinstance(name, str) or not name.strip() or len(name) > 160:
            raise ValueError("symbol name must be 1..160 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")

        target = name.strip()
        target_lower = target.casefold()
        leaf_target = target.rsplit(".", 1)[-1].casefold()
        all_files, _ = self._ensure_index()

        scored_hits: list[tuple[float, dict]] = []
        for rel in all_files:
            if not rel.lower().endswith(
                (".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".cpp", ".rb")
            ):
                continue
            try:
                symbols = self._symbols_for(rel)
            except (OSError, ValueError):
                continue
            for sym in symbols:
                if kind != "any" and kind not in sym.kind:
                    continue
                q_lower = sym.qualname.casefold()
                n_lower = sym.name.casefold()
                if q_lower == target_lower:
                    match_score = 4.0
                elif n_lower == leaf_target:
                    match_score = 3.2
                elif leaf_target in n_lower or target_lower in q_lower:
                    match_score = 1.8
                else:
                    continue
                rank_score = match_score * source_path_prior(rel)
                scored_hits.append((rank_score, sym.to_dict()))

        scored_hits.sort(key=lambda item: (-item[0], item[1]["path"], item[1]["start_line"]))
        return {
            "symbol": target,
            "matches": [item[1] for item in scored_hits[:limit]],
            "total_matches": len(scored_hits),
            "truncated": len(scored_hits) > limit,
        }

    def search_code(
        self,
        query: str,
        limit: int = 30,
        path_prefix: str = "",
        regex: bool = False,
    ) -> dict:
        """Search repository lines, ranking exact symbol hits in production code above docs/changelogs."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if len(query) > self.MAX_QUERY_LENGTH or "\n" in query or "\r" in query:
            raise ValueError("query must be one line of at most 256 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.MAX_MATCHES:
            raise ValueError("limit must be an integer between 1 and 200")

        listing = self.list_files(path_prefix=path_prefix)
        truncated = listing["truncated"]

        if regex:
            try:
                compiled = re.compile(query, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"invalid regex: {exc}") from None
            exact_boundary = compiled
        else:
            compiled = re.compile(re.escape(query), re.IGNORECASE)
            exact_boundary = re.compile(r"(?<!\w)" + re.escape(query) + r"(?!\w)", re.IGNORECASE)

        scored_matches: list[tuple[float, int, dict]] = []
        total_hits = 0

        for relative in listing["files"]:
            try:
                content, _digest = self._read_text(relative)
            except (OSError, ValueError):
                truncated = True
                continue
            prior = source_path_prior(relative)
            per_file_hits = 0
            for number, line in enumerate(content.splitlines(), 1):
                m = compiled.search(line)
                if not m:
                    continue
                total_hits += 1
                per_file_hits += 1
                # Cap per-file matches so one giant changelog cannot crowd out other modules.
                if per_file_hits > 12:
                    truncated = True
                    continue
                position = m.start()
                left = max(0, position - 200)
                right = min(len(line), max(left + 480, m.end() + 80))
                snippet = line[left:right]
                if left:
                    snippet = "…" + snippet
                if right < len(line):
                    snippet += "…"

                # Score line relevance: definition > exact identifier > substring, penalized for bare imports.
                line_bonus = 1.0
                stripped = line.lstrip()
                if stripped.startswith(("def ", "async def ", "class ")):
                    line_bonus = 2.2
                elif exact_boundary.search(line):
                    line_bonus = 1.5
                if stripped.startswith(("import ", "from ")):
                    line_bonus *= 0.45

                score = prior * line_bonus
                scored_matches.append(
                    (score, total_hits, {"path": relative, "line": number, "snippet": snippet})
                )

        scored_matches.sort(key=lambda item: (-item[0], item[2]["path"], item[2]["line"]))
        if len(scored_matches) > limit:
            truncated = True
        selected = [item[2] for item in scored_matches[:limit]]
        return {
            "query": query,
            "total_hits": total_hits,
            "matches": selected,
            "truncated": truncated,
        }

    def read_file(self, path: str, start_line: int = 1, end_line: int = 120) -> dict:
        """Read a bounded line range with SHA-256 integrity hash and enclosing AST symbol metadata."""
        if (
            isinstance(start_line, bool)
            or isinstance(end_line, bool)
            or not isinstance(start_line, int)
            or not isinstance(end_line, int)
            or start_line < 1
            or end_line < start_line
            or end_line - start_line + 1 > self.MAX_READ_LINES
        ):
            raise ValueError("line range must be positive, ordered, and at most 400 lines")
        content, digest = self._read_text(path)
        norm = PurePosixPath(path.replace("\\", "/")).as_posix()
        all_lines = content.splitlines()
        if start_line > len(all_lines) and all_lines:
            raise ValueError(f"start_line ({start_line}) is beyond end of file ({len(all_lines)} lines)")
        selected = [
            {"line": index + 1, "text": all_lines[index]}
            for index in range(start_line - 1, min(end_line, len(all_lines)))
        ]
        enclosing = None
        if selected:
            try:
                syms = self._symbols_for(norm)
                mid_line = selected[len(selected) // 2]["line"]
                sym = enclosing_symbol(syms, mid_line) or enclosing_symbol(syms, selected[0]["line"])
                if sym is not None:
                    enclosing = {
                        "qualname": sym.qualname,
                        "kind": sym.kind,
                        "start_line": sym.start_line,
                        "end_line": sym.end_line,
                    }
            except (OSError, ValueError):
                enclosing = None

        payload = {
            "path": norm,
            "start_line": start_line,
            "end_line": selected[-1]["line"] if selected else 0,
            "total_lines": len(all_lines),
            "lines": selected,
            "content": "\n".join(item["text"] for item in selected),
            "sha256": digest,
        }
        if enclosing is not None:
            payload["enclosing_symbol"] = enclosing
        return payload
