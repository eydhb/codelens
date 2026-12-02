"""Unit and integration tests for StateGraph, Context Folding, Thinking, and Bounded Repair."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from codelens.agent import COMPACT_CHAR_THRESHOLD, analyze
from codelens.diagnosis import DiagnosisError
from codelens.graph import END, START, GraphRecursionError, StateGraph
from codelens.model import BudgetExceededError, BudgetGuard, ModelClient
from codelens.repository import Repository


class _StubHTTPResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class AgentAndRepairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "pkg").mkdir()
        lines = [f"def helper_{i}():\n    return {i}\n" for i in range(1, 45)]
        lines.append("def target_handler(token: str):\n    if not token:\n        raise RuntimeError('missing token')\n    return token\n")
        (self.root / "pkg" / "service.py").write_text("".join(lines), encoding="utf-8")
        self.repo = Repository(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_native_state_graph_and_recursion_limit(self) -> None:
        graph = StateGraph(dict)
        graph.add_node("inc", lambda s: {**s, "n": s["n"] + 1})
        graph.add_edge(START, "inc")
        graph.add_conditional_edges("inc", lambda s: END if s["n"] >= 3 else "inc")
        compiled = graph.compile(force_native=True)

        out = compiled.invoke({"n": 0}, config={"recursion_limit": 10})
        self.assertEqual(out["n"], 3)

        with self.assertRaises(GraphRecursionError):
            compiled.invoke({"n": 0}, config={"recursion_limit": 2})

    def test_thinking_round_trip_and_grounding_repair(self) -> None:
        """Verify reasoning_content is forwarded AND out-of-window line citation is repaired in 1 turn."""
        client = ModelClient(budget=BudgetGuard(max_requests=10, max_cost_cny=5.0))
        client.api_key = "test-secret-key"
        client.base_url = "https://api.deepseek.com"
        client.model = "deepseek-flash"
        client.thinking_mode = "enabled"

        # Turn 1: Model calls `read_file` on lines 85..94 with `reasoning_content`
        turn1 = {
            "id": "req_1",
            "model": "deepseek-flash",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Let us inspect target_handler first.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps(
                                        {"path": "pkg/service.py", "start_line": 85, "end_line": 93}
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "total_tokens": 1120,
                "prompt_cache_hit_tokens": 800,
                "prompt_cache_miss_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 70},
            },
        }

        # Turn 2: Model cites unread line 80..93 -> triggers `unread_source` grounding repair!
        turn2_bad_range = {
            "id": "req_2",
            "model": "deepseek-flash",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summary": "Draft with out-of-window start_line",
                                "candidates": [
                                    {
                                        "path": "pkg/service.py",
                                        "start_line": 80,
                                        "end_line": 92,
                                        "reason": "Raises RuntimeError on empty token",
                                    }
                                ],
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 90, "total_tokens": 1290},
        }

        # Turn 3 (Repair): Model tightens range strictly inside read window 89..92 -> accepted!
        turn3_repaired = {
            "id": "req_3",
            "model": "deepseek-flash",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summary": "Verified candidate inside read window",
                                "candidates": [
                                    {
                                        "path": "pkg/service.py",
                                        "start_line": 89,
                                        "end_line": 92,
                                        "reason": "Raises RuntimeError when token is empty",
                                    }
                                ],
                            }
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 1400, "completion_tokens": 80, "total_tokens": 1480},
        }

        responses = [
            _StubHTTPResponse(json.dumps(turn1).encode("utf-8")),
            _StubHTTPResponse(json.dumps(turn2_bad_range).encode("utf-8")),
            _StubHTTPResponse(json.dumps(turn3_repaired).encode("utf-8")),
        ]

        with patch("urllib.request.OpenerDirector.open", side_effect=responses) as mock_open:
            result = analyze(self.repo, "RuntimeError missing token in target_handler", mode="model", model_client=client)

        self.assertEqual(mock_open.call_count, 3)
        # Verify reasoning_content was preserved in Turn 2 request payload
        second_req_body = json.loads(mock_open.call_args_list[1].args[0].data.decode("utf-8"))
        assistant_msgs = [m for m in second_req_body["messages"] if m["role"] == "assistant"]
        self.assertEqual(assistant_msgs[0]["reasoning_content"], "Let us inspect target_handler first.")

        # Verify grounding repair succeeded and attached verified evidence
        self.assertEqual(result["output_validation"]["status"], "repaired")
        self.assertEqual(result["output_validation"]["repair_requests"], 1)
        self.assertEqual(result["candidates"][0]["start_line"], 89)
        self.assertEqual(result["candidates"][0]["symbol"], "target_handler")

    def test_stale_source_is_strictly_rejected(self) -> None:
        """Concurrent file mutation between read_file and final report must fail closed."""
        client = ModelClient(budget=BudgetGuard(max_requests=5, max_cost_cny=2.0))
        client.api_key = "test-key"
        client.base_url = "https://api.deepseek.com"
        client.model = "deepseek-flash"

        def mutating_complete(messages, tools=None):
            if any(m.get("role") == "tool" for m in messages):
                # Mutate source file after tool read!
                (self.root / "pkg" / "service.py").write_text("# mutated!\n", encoding="utf-8")
                return {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "candidates": [
                                {"path": "pkg/service.py", "start_line": 1, "end_line": 2, "reason": "stale"}
                            ]
                        }
                    ),
                }
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"pkg/service.py","start_line":1,"end_line":5}',
                        },
                    }
                ],
            }

        with patch.object(client, "complete", side_effect=mutating_complete):
            with self.assertRaises(DiagnosisError) as ctx:
                analyze(self.repo, "test stale check", mode="model", model_client=client)
        self.assertEqual(ctx.exception.category, "stale_source")

    def test_context_folding_compacts_old_large_reads(self) -> None:
        from codelens.agent import _compact_context

        big_lines = [{"line": i, "text": "x" * 60} for i in range(1, 80)]
        big_payload = json.dumps(
            {"path": "pkg/service.py", "start_line": 1, "end_line": 79, "sha256": "abc", "lines": big_lines}
        )
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "issue"}]
        for idx in range(10):
            messages.append({"role": "tool", "tool_call_id": f"t{idx}", "content": big_payload})

        total_before = sum(len(m["content"]) for m in messages if m["role"] == "tool")
        self.assertGreater(total_before, COMPACT_CHAR_THRESHOLD)

        state = {"mode": "model", "steps": 10, "messages": messages, "compaction_count": 0, "evidence_trace": []}
        _compact_context(state)
        total_after = sum(len(m["content"]) for m in messages if m["role"] == "tool")
        self.assertGreater(state["compaction_count"], 0)
        self.assertLess(total_after, total_before)

    def test_budget_guard_circuit_breaker(self) -> None:
        guard = BudgetGuard(max_requests=2, max_cost_cny=0.01)
        guard.check_before_call()
        # 10,000 output tokens at CNY 8 / 1M = CNY 0.08 > 0.01 cap
        guard.record_usage({"prompt_tokens": 1000, "completion_tokens": 10_000, "total_tokens": 11_000})
        with self.assertRaises(BudgetExceededError):
            guard.check_before_call()


if __name__ == "__main__":
    unittest.main()
