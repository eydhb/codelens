"""Principled issue signal extraction and Okapi BM25 lexical code ranking.

All ranking logic uses general software-engineering structure (stacktrace frames,
code spans, identifier tokenization, BM25 IDF, and source-vs-doc path priors)
with zero repository-specific or issue-specific rules.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "when", "what",
        "where", "which", "while", "have", "has", "had", "been", "were", "are",
        "was", "will", "would", "should", "could", "into", "onto", "upon",
        "about", "after", "before", "during", "without", "within", "instead",
        "there", "their", "they", "them", "then", "than", "also", "only",
        "some", "such", "same", "other", "more", "most", "many", "much",
        "very", "just", "like", "make", "made", "using", "used", "uses",
        "does", "not", "occur", "occurs", "expected", "version", "python",
        "error", "issue", "bug", "test", "tests", "file", "line", "most",
        "recent", "call", "last", "traceback", "above", "exception", "occurred",
        "handling", "another", "example", "import", "return", "true", "false",
        "none", "null", "self", "cls", "args", "kwargs", "str", "int", "bool",
    }
)

_PY_FRAME_RE = re.compile(
    r'File\s+"([^"\r\n]+)",\s*line\s+(\d+)(?:,\s*in\s+([A-Za-z_<][\w<>]*))?'
)
_BACKTICK_RE = re.compile(r"`([^`\r\n]{2,120})`")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,64}\b")
_DOTTED_RE = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")


@dataclass(frozen=True)
class TracebackFrame:
    """Parsed stacktrace frame from an issue description."""

    raw_path: str
    line: int
    func: str
    block_index: int
    is_innermost_block: bool


@dataclass(frozen=True)
class IssueSignals:
    """Structured diagnostic signals extracted from a raw bug report."""

    traceback_frames: list[TracebackFrame]
    code_identifiers: list[str]
    exception_names: list[str]
    weighted_queries: list[tuple[str, float]]


def split_identifier(token: str) -> list[str]:
    """Split snake_case and CamelCase identifiers into lowercase sub-tokens."""
    cleaned = token.strip("_")
    if not cleaned:
        return []
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned).replace("_", " ").split()
    out = [token.lower()]
    for part in parts:
        lower = part.lower()
        if len(lower) >= 2 and lower not in out:
            out.append(lower)
    return out


def tokenize_code(text: str) -> list[str]:
    """Tokenize source code or issue text preserving both exact symbols and subwords."""
    tokens: list[str] = []
    for match in _IDENT_RE.finditer(text):
        raw = match.group(0)
        lower = raw.lower()
        if lower not in STOPWORDS:
            tokens.append(lower)
        if "_" in raw or (any(c.isupper() for c in raw[1:]) and any(c.islower() for c in raw)):
            for sub in split_identifier(raw)[1:]:
                if sub not in STOPWORDS and len(sub) >= 3:
                    tokens.append(sub)
    return tokens


def extract_issue_signals(issue: str) -> IssueSignals:
    """Extract general stacktrace frames, code spans, exceptions, and weighted queries."""
    # Split multiple chained tracebacks so the final unhandled traceback gets highest weight.
    tb_blocks = re.split(
        r"During handling of the above exception, another exception occurred:|"
        r"The above exception was the direct cause of the following exception:",
        issue,
    )
    frames: list[TracebackFrame] = []
    total_blocks = len(tb_blocks)
    for block_idx, block in enumerate(tb_blocks):
        is_last = block_idx == total_blocks - 1
        for m in _PY_FRAME_RE.finditer(block):
            raw_path = m.group(1).replace("\\", "/")
            lineno = int(m.group(2))
            func = (m.group(3) or "").strip()
            if raw_path.startswith("<"):
                continue
            frames.append(
                TracebackFrame(
                    raw_path=raw_path,
                    line=lineno,
                    func=func,
                    block_index=block_idx,
                    is_innermost_block=is_last,
                )
            )

    weights: dict[str, float] = {}

    def bump(term: str, weight: float) -> None:
        cleaned = term.strip().strip("()[]{}:.,'\"")
        if not cleaned or len(cleaned) < 3 or len(cleaned) > 80:
            return
        if cleaned.lower() in STOPWORDS or cleaned.isdigit():
            return
        weights[cleaned] = max(weights.get(cleaned, 0.0), weight)

    # 1. Traceback functions (innermost frames near crash point weighted highest)
    for idx, frame in enumerate(frames):
        if frame.func and not frame.func.startswith("<"):
            bonus = 1.2 if frame.is_innermost_block else 0.0
            recency = 0.4 if idx >= max(0, len(frames) - 4) else 0.0
            bump(frame.func, 4.2 + bonus + recency)

    # 2. Exception class names
    exceptions: list[str] = []
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Interrupt|Abort|Warning))\b", issue):
        exc = match.group(1)
        if exc not in exceptions:
            exceptions.append(exc)
        bump(exc, 3.8)

    # 3. Backticked code spans (`func()`, `module.attr`, `param_name`)
    code_identifiers: list[str] = []
    for match in _BACKTICK_RE.finditer(issue):
        span = match.group(1).strip()
        for ident in _DOTTED_RE.findall(span):
            leaf = ident.rsplit(".", 1)[-1]
            if leaf not in code_identifiers:
                code_identifiers.append(leaf)
            bump(leaf, 4.0)
        for ident in _IDENT_RE.findall(span):
            if ident.lower() not in STOPWORDS:
                if ident not in code_identifiers:
                    code_identifiers.append(ident)
                bump(ident, 3.8)

    # 4. Snake_case and CamelCase identifiers in prose/code blocks
    for match in _IDENT_RE.finditer(issue):
        tok = match.group(0)
        if tok.lower() in STOPWORDS:
            continue
        is_code_like = (
            "_" in tok
            or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok))
        )
        if is_code_like:
            if tok not in code_identifiers:
                code_identifiers.append(tok)
            bump(tok, 3.0)
        elif len(tok) >= 4:
            bump(tok, 1.0)

    ordered = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:18]
    return IssueSignals(
        traceback_frames=frames,
        code_identifiers=code_identifiers[:24],
        exception_names=exceptions[:10],
        weighted_queries=ordered,
    )


def match_traceback_path(raw_frame_path: str, repo_files: list[str]) -> list[str]:
    """Map an installed/CI stacktrace path (e.g. '.../site-packages/pkg/mod.py') to repo files."""
    norm = raw_frame_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts:
        return []
    # Try longest suffix match (>= 2 segments preferred, fallback to unique filename).
    for suffix_len in range(min(len(parts), 5), 1, -1):
        suffix = "/".join(parts[-suffix_len:])
        hits = [f for f in repo_files if f == suffix or f.endswith("/" + suffix)]
        if hits:
            return hits
    basename = parts[-1]
    hits = [f for f in repo_files if f.rsplit("/", 1)[-1] == basename]
    return hits if len(hits) <= 3 else []


def source_path_prior(path: str) -> float:
    """General structural multiplier favoring production code over docs, examples, and tests."""
    lower = path.lower()
    parts = lower.split("/")
    filename = parts[-1]

    if lower.endswith((".md", ".rst", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini")):
        return 0.20
    if any(seg in {"docs", "doc", "examples", "example", "benchmarks", ".github"} for seg in parts[:-1]):
        return 0.30
    if any(seg in {"tests", "test", "testing", "fixtures"} for seg in parts[:-1]) or filename.startswith("test_"):
        return 0.42
    if filename in {"setup.py", "conftest.py", "__init__.py"}:
        return 0.70
    if lower.endswith((".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".kt", ".cpp", ".c", ".rb")):
        return 1.25 if parts[0] in {"src", "lib", "pkg", "app", "core"} or len(parts) >= 2 else 1.10
    return 0.85


class BM25Index:
    """In-memory Okapi BM25 index over repository files."""

    def __init__(self, documents: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: dict[str, int] = Counter()
        self.term_freqs: dict[str, Counter[str]] = {}
        self.doc_lengths: dict[str, int] = {}

        for path, content in documents.items():
            tokens = tokenize_code(path + "\n" + content)
            counts = Counter(tokens)
            self.term_freqs[path] = counts
            self.doc_lengths[path] = max(len(tokens), 1)
            for term in counts:
                self.doc_freqs[term] += 1

        self.num_docs = max(len(documents), 1)
        self.avg_dl = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths)
            if self.doc_lengths
            else 1.0
        )

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score_files(self, weighted_queries: list[tuple[str, float]], top_k: int = 20) -> list[tuple[str, float]]:
        """Rank repository files using weighted query terms and structural path priors."""
        expanded_queries: list[tuple[str, float]] = []
        for raw_term, weight in weighted_queries:
            subs = split_identifier(raw_term)
            if subs:
                expanded_queries.append((subs[0], weight))
                for sub in subs[1:]:
                    if sub not in STOPWORDS and len(sub) >= 3:
                        expanded_queries.append((sub, weight * 0.45))

        scores: dict[str, float] = {}
        for path, tf_map in self.term_freqs.items():
            dl = self.doc_lengths[path]
            raw_score = 0.0
            for term, q_weight in expanded_queries:
                tf = tf_map.get(term, 0)
                if not tf:
                    continue
                idf = self.idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                raw_score += q_weight * idf * ((tf * (self.k1 + 1.0)) / denom)
            if raw_score > 0:
                scores[path] = raw_score * source_path_prior(path)

        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
