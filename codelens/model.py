"""OpenAI-compatible / DeepSeek Chat Completions client with runtime BudgetGuard.

Supports DeepSeek thinking mode (`reasoning_content`), prompt-cache usage telemetry,
strict HTTPS/localhost validation, no-redirect credential safety, and lightweight
runtime CNY/request budget enforcement.
"""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


class ModelError(ValueError):
    """Raised on model configuration, transport, protocol, or budget errors."""


class BudgetExceededError(ModelError):
    """Raised when runtime request count or estimated cost hits the configured cap."""


def load_dotenv_file(env_path: str | Path | None = None) -> dict[str, str]:
    """Read key-value pairs from a `.env` file without mutating global os.environ."""
    path = Path(env_path) if env_path else Path(".env")
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        k = key.strip()
        v = value.strip().strip("\"'")
        if k:
            parsed[k] = v
    return parsed


class BudgetGuard:
    """Lightweight runtime token & CNY cost circuit breaker (replaces static JSON templates)."""

    # Conservative DeepSeek V4/Flash peak tariffs per 1M tokens (CNY):
    # cache miss = 2.0, cache hit = 0.04, output = 8.0
    MISS_CNY_PER_M = Decimal("2.0")
    HIT_CNY_PER_M = Decimal("0.04")
    OUT_CNY_PER_M = Decimal("8.0")

    def __init__(
        self,
        max_requests: int = 32,
        max_cost_cny: float | Decimal = Decimal("5.0"),
    ) -> None:
        self.max_requests = max_requests
        self.max_cost_cny = Decimal(str(max_cost_cny))
        self.requests_dispatched = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_hit_tokens = 0
        self.cache_miss_tokens = 0
        self.reasoning_tokens = 0
        self.spent_cny = Decimal("0")

    def check_before_call(self) -> None:
        if self.requests_dispatched >= self.max_requests:
            raise BudgetExceededError(
                f"Reached max_requests cap ({self.max_requests})"
            )
        if self.spent_cny >= self.max_cost_cny:
            raise BudgetExceededError(
                f"Reached max_cost_cny cap (spent CNY {self.spent_cny:.4f} >= {self.max_cost_cny})"
            )

    def record_usage(self, usage: dict[str, Any] | None) -> Decimal:
        self.requests_dispatched += 1
        if not isinstance(usage, dict):
            return Decimal("0")
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        hit = int(
            usage.get("prompt_cache_hit_tokens")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        miss = int(usage.get("prompt_cache_miss_tokens") or max(0, p_tok - hit))
        r_tok = int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )

        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.cache_hit_tokens += hit
        self.cache_miss_tokens += miss
        self.reasoning_tokens += r_tok

        call_cost = (
            self.MISS_CNY_PER_M * miss
            + self.HIT_CNY_PER_M * hit
            + self.OUT_CNY_PER_M * c_tok
        ) / Decimal("1000000")
        self.spent_cny += call_cost
        return call_cost

    def summary(self) -> dict[str, Any]:
        cache_rate = (
            round(self.cache_hit_tokens / self.prompt_tokens, 4)
            if self.prompt_tokens > 0
            else None
        )
        return {
            "requests_dispatched": self.requests_dispatched,
            "max_requests": self.max_requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "cache_hit_rate": cache_rate,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_peak_cny": str(self.spent_cny.quantize(Decimal("0.000001"))),
            "max_cost_cny": str(self.max_cost_cny),
        }


class ModelClient:
    """Secure, minimal HTTP client for tool-calling Chat Completions APIs."""

    def __init__(
        self,
        env_file: str | Path | None = None,
        budget: BudgetGuard | None = None,
    ) -> None:
        dotenv = load_dotenv_file(env_file)

        def _cfg(primary: str, fallback: str = "") -> str:
            return (
                os.environ.get(primary)
                or dotenv.get(primary)
                or (os.environ.get(fallback) if fallback else "")
                or (dotenv.get(fallback) if fallback else "")
                or ""
            ).strip()

        self.api_key = _cfg("LOCATOR_API_KEY", "DEEPSEEK_API_KEY")
        self.base_url = _cfg("LOCATOR_BASE_URL", "DEEPSEEK_BASE_URL").rstrip("/")
        self.model = _cfg("LOCATOR_MODEL", "DEEPSEEK_MODEL")
        self.thinking_mode: str | None = _cfg("LOCATOR_THINKING_MODE") or None
        self.reasoning_effort: str | None = _cfg("LOCATOR_REASONING_EFFORT") or None
        self.max_tokens: int | None = 8192
        self.timeout_seconds: int = 45
        self.budget = budget or BudgetGuard()
        self.last_metadata: dict[str, Any] = {}
        self.call_history: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.last_metadata = {}
        if not self.available:
            raise ModelError(
                "模型未配置。请设置 LOCATOR_API_KEY、LOCATOR_BASE_URL 和 LOCATOR_MODEL（或 .env 文件），或切换 BM25 检索模式。"
            )
        self.budget.check_before_call()

        url = urllib.parse.urlsplit(self.base_url)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if url.scheme != "https" and not (url.scheme == "http" and local):
            raise ModelError("模型地址必须使用 HTTPS；本机模型允许 HTTP。")
        if url.username or url.password or url.query or url.fragment:
            raise ModelError("模型地址不能包含账号、查询参数或片段。")

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if self.thinking_mode is not None:
            body["thinking"] = {"type": self.thinking_mode}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens is not None:
            if type(self.max_tokens) is not int or self.max_tokens < 1:
                raise ModelError("Invalid max_tokens configuration")
            body["max_tokens"] = self.max_tokens
        if tools:
            body.update(tools=tools, tool_choice="auto")

        encoded_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else self.base_url + "/chat/completions"
        )
        request = urllib.request.Request(
            endpoint,
            data=encoded_body,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
                return None

        started = time.monotonic()
        req_hash = hashlib.sha256(encoded_body).hexdigest()
        self.last_metadata["request_sha256"] = req_hash

        try:
            opener = urllib.request.build_opener(NoRedirect)
            with opener.open(request, timeout=self.timeout_seconds) as response:
                self.last_metadata["http_status"] = response.status
                raw = response.read(2_000_001)
                self.last_metadata["response_sha256"] = hashlib.sha256(raw).hexdigest()
                if len(raw) > 2_000_000:
                    raise ModelError("模型响应超过 2 MB 安全上限。")
                payload = json.loads(raw)

            message = payload["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError("invalid message payload")

            raw_usage = payload.get("usage")
            clean_usage: dict[str, Any] | None = None
            if isinstance(raw_usage, dict):
                clean_usage = {
                    k: v
                    for k, v in raw_usage.items()
                    if k
                    in {
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "prompt_cache_hit_tokens",
                        "prompt_cache_miss_tokens",
                    }
                    and type(v) is int
                    and v >= 0
                }
                for field, allowed in (
                    ("prompt_tokens_details", {"cached_tokens"}),
                    ("completion_tokens_details", {"reasoning_tokens"}),
                ):
                    detail = raw_usage.get(field)
                    if isinstance(detail, dict):
                        clean_usage[field] = {
                            k: v
                            for k, v in detail.items()
                            if k in allowed and type(v) is int and v >= 0
                        }

            call_cost = self.budget.record_usage(clean_usage)
            elapsed_ms = round((time.monotonic() - started) * 1000)
            self.last_metadata.update(
                {
                    "request_id": (
                        "sha256:" + hashlib.sha256(payload["id"].encode()).hexdigest()
                        if isinstance(payload.get("id"), str)
                        else None
                    ),
                    "returned_model": (
                        payload.get("model") if isinstance(payload.get("model"), str) else None
                    ),
                    "finish_reason": payload["choices"][0].get("finish_reason"),
                    "usage": clean_usage,
                    "call_cost_cny": str(call_cost.quantize(Decimal("0.000001"))),
                    "elapsed_ms": elapsed_ms,
                }
            )
            self.call_history.append(dict(self.last_metadata))
            return message
        except urllib.error.HTTPError as exc:
            self.last_metadata["http_status"] = exc.code
            exc.close()
            raise ModelError(f"模型服务返回 HTTP {exc.code}，请检查模型配置或额度。") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError) or isinstance(
                getattr(exc, "reason", None), TimeoutError
            )
            self.last_metadata["transport_error"] = "timeout" if is_timeout else "connection_error"
            raise ModelError("连接模型服务失败或超时，请检查地址和网络。") from None
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            if isinstance(exc, ModelError):
                raise
            raise ModelError("模型服务的响应不符合 Chat Completions 格式。") from None
