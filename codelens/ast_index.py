"""AST and structural symbol outline extraction for repository navigation.

Provides exact class/method/function line boundaries for Python via `ast` and a
lightweight brace/regex structural fallback for common curly-brace languages.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class SymbolInfo:
    """Represents a class, method, or function symbol inside a source file."""

    name: str
    qualname: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str
    docstring_summary: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        if not data["docstring_summary"]:
            data.pop("docstring_summary")
        return data


_POLYGLOT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "class",
        re.compile(
            r"^\s*(?:export\s+)?(?:public\s+|private\s+|protected\s+|abstract\s+|final\s+)*"
            r"(?:class|interface|struct|trait|enum)\s+([A-Za-z_]\w*)"
        ),
    ),
    (
        "function",
        re.compile(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:fn|func|function|def)\s+([A-Za-z_]\w*)\s*[(<]"
        ),
    ),
]


def _format_python_args(args: ast.arguments) -> str:
    parts: list[str] = []
    positional = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(positional) - len(args.defaults)
    for idx, arg in enumerate(positional):
        token = arg.arg
        if idx >= defaults_offset:
            token += "=..."
        parts.append(token)
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(f"{arg.arg}=..." if default is not None else arg.arg)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    if len(parts) > 6:
        return ", ".join(parts[:5]) + ", ..."
    return ", ".join(parts)


def _first_doc_line(node: ast.AST) -> str:
    doc = ast.get_docstring(node)  # type: ignore[arg-type]
    if not doc:
        return ""
    first = doc.strip().splitlines()[0].strip()
    return first[:120]


def _extract_python_symbols(path: str, source: str) -> list[SymbolInfo]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _extract_polyglot_symbols(path, source)

    symbols: list[SymbolInfo] = []

    def visit_block(body: list[ast.stmt], parents: list[str], in_class: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                qualname = ".".join([*parents, node.name])
                bases = [ast.unparse(b) for b in node.bases[:3]] if hasattr(ast, "unparse") else []
                base_str = f"({', '.join(bases)})" if bases else ""
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                end = getattr(node, "end_lineno", node.lineno) or node.lineno
                symbols.append(
                    SymbolInfo(
                        name=node.name,
                        qualname=qualname,
                        kind="class",
                        path=path,
                        start_line=start,
                        end_line=end,
                        signature=f"class {qualname}{base_str}",
                        docstring_summary=_first_doc_line(node),
                    )
                )
                visit_block(node.body, [*parents, node.name], True)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join([*parents, node.name])
                is_async = isinstance(node, ast.AsyncFunctionDef)
                if in_class:
                    kind = "async_method" if is_async else "method"
                else:
                    kind = "async_function" if is_async else "function"
                prefix = "async def" if is_async else "def"
                arg_str = _format_python_args(node.args)
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                end = getattr(node, "end_lineno", node.lineno) or node.lineno
                symbols.append(
                    SymbolInfo(
                        name=node.name,
                        qualname=qualname,
                        kind=kind,
                        path=path,
                        start_line=start,
                        end_line=end,
                        signature=f"{prefix} {qualname}({arg_str})",
                        docstring_summary=_first_doc_line(node),
                    )
                )
                visit_block(node.body, [*parents, node.name], False)

    visit_block(tree.body, [], False)
    return symbols


def _extract_polyglot_symbols(path: str, source: str) -> list[SymbolInfo]:
    lines = source.splitlines()
    raw_hits: list[tuple[int, str, str, str]] = []
    for lineno, line in enumerate(lines, 1):
        for kind, pattern in _POLYGLOT_PATTERNS:
            match = pattern.search(line)
            if match:
                raw_hits.append((lineno, kind, match.group(1), line.strip()[:120]))
                break

    symbols: list[SymbolInfo] = []
    total = len(lines)
    for idx, (lineno, kind, name, sig) in enumerate(raw_hits):
        next_line = raw_hits[idx + 1][0] - 1 if idx + 1 < len(raw_hits) else total
        end_line = min(max(lineno, next_line), lineno + 160, total)
        symbols.append(
            SymbolInfo(
                name=name,
                qualname=name,
                kind=kind,
                path=path,
                start_line=lineno,
                end_line=end_line,
                signature=sig,
            )
        )
    return symbols


def extract_symbols(path: str, source: str) -> list[SymbolInfo]:
    """Extract ordered symbol definitions for a source file."""
    if path.lower().endswith((".py", ".pyi")):
        return _extract_python_symbols(path, source)
    return _extract_polyglot_symbols(path, source)


def enclosing_symbol(symbols: list[SymbolInfo], line: int) -> SymbolInfo | None:
    """Return the innermost function/method/class spanning `line`, if any."""
    containing = [s for s in symbols if s.start_line <= line <= s.end_line]
    if not containing:
        return None
    # Prefer the tightest callable span over an outer class span.
    return min(
        containing,
        key=lambda s: (0 if "function" in s.kind or "method" in s.kind else 1, s.end_line - s.start_line),
    )
