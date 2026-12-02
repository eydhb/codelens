"""Dual-backend StateGraph runtime.

Uses `langgraph.graph.StateGraph` automatically when installed, and provides a
deterministic zero-dependency native StateGraph fallback with identical semantics
plus optional node-transition streaming callbacks for the SSE workbench.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

START = "__start__"
END = "__end__"

try:
    from langgraph.graph import END as _LG_END
    from langgraph.graph import START as _LG_START
    from langgraph.graph import StateGraph as _LGStateGraph

    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover - exercised in standard-lib-only environments
    _LG_START = START
    _LG_END = END
    _LGStateGraph = None
    HAS_LANGGRAPH = False


class GraphRecursionError(RuntimeError):
    """Raised when graph execution exceeds the configured recursion limit."""


class _NativeCompiledGraph:
    """Deterministic finite-state graph runner compatible with StateGraph.invoke."""

    def __init__(
        self,
        nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        edges: dict[str, str],
        conditional_edges: dict[str, Callable[[dict[str, Any]], str]],
    ) -> None:
        self._nodes = dict(nodes)
        self._edges = dict(edges)
        self._conditional_edges = dict(conditional_edges)

    def invoke(
        self,
        initial_state: dict[str, Any],
        config: dict[str, Any] | None = None,
        on_step: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        recursion_limit = int((config or {}).get("recursion_limit", 64))
        state = dict(initial_state)
        current = self._next_from(START, state)
        transitions = 0

        while current != END:
            transitions += 1
            if transitions > recursion_limit:
                raise GraphRecursionError(
                    f"Graph exceeded recursion_limit={recursion_limit} at node '{current}'"
                )
            if current not in self._nodes:
                raise KeyError(f"Unknown graph node: {current}")
            updated = self._nodes[current](state)
            if isinstance(updated, dict):
                state = updated
            if on_step is not None:
                on_step(current, state)
            current = self._next_from(current, state)

        return state

    def _next_from(self, node: str, state: dict[str, Any]) -> str:
        if node in self._conditional_edges:
            return self._conditional_edges[node](state)
        if node in self._edges:
            return self._edges[node]
        raise KeyError(f"No outgoing transition defined from node '{node}'")


class StateGraph:
    """Unified StateGraph builder supporting LangGraph and native streaming execution."""

    def __init__(self, state_schema: Any = dict) -> None:
        self.state_schema = state_schema
        self._nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, Callable[[dict[str, Any]], str]] = {}

    @property
    def engine_name(self) -> str:
        return "LangGraph" if HAS_LANGGRAPH else "StateGraph-Native"

    def add_node(
        self, name: str, action: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        if name in {START, END}:
            raise ValueError(f"Reserved node name: {name}")
        self._nodes[name] = action

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source] = target

    def add_conditional_edges(
        self, source: str, path_fn: Callable[[dict[str, Any]], str]
    ) -> None:
        self._conditional_edges[source] = path_fn

    def compile(self, force_native: bool = False) -> Any:
        if HAS_LANGGRAPH and not force_native and _LGStateGraph is not None:
            builder = _LGStateGraph(self.state_schema)
            for name, fn in self._nodes.items():
                builder.add_node(name, fn)
            for src, dst in self._edges.items():
                lg_src = _LG_START if src == START else src
                lg_dst = _LG_END if dst == END else dst
                builder.add_edge(lg_src, lg_dst)
            for src, router in self._conditional_edges.items():
                lg_src = _LG_START if src == START else src

                def _wrap(fn: Callable[[dict[str, Any]], str]) -> Callable[[dict[str, Any]], str]:
                    return lambda s: _LG_END if fn(s) == END else fn(s)

                builder.add_conditional_edges(lg_src, _wrap(router))
            return builder.compile()
        return _NativeCompiledGraph(self._nodes, self._edges, self._conditional_edges)
