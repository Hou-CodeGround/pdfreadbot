"""LLM 客户端：把「一次带工具的对话轮次」变成统一的 LLMResponse。

这一层只负责：

1. 抹平各家 SDK 的差异（这里用 OpenAI 兼容协议，DeepSeek / OpenAI / 大部分中转都通用）；
2. 把 tool_calls 的 JSON 字符串解析成 dict —— 主循环里不该出现 `json.loads`；
3. 记下 usage 与延迟，trace 直接用。

本层不处理重试策略、并发、流式响应或上下文裁剪。上下文治理由 agent/context 层负责，
因为治理需要完整消息投影和工具调用边界，不能隐藏在传输客户端内。
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | str  # 解析失败时保留原始字符串，交给工具层报错

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str = ""

    def assistant_message(self) -> dict[str, Any]:
        """转成 OpenAI messages 里的 assistant 消息（写进历史时用这个，别自己拼）。"""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": (self.content or None) if self.tool_calls else (self.content or ""),
        }
        if self.reasoning_content is not None:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            tc.arguments
                            if isinstance(tc.arguments, str)
                            else json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                        ),
                    },
                }
                for tc in self.tool_calls
            ]
        return msg


def tool_message(call_id: str, payload: str) -> dict[str, Any]:
    """工具结果的回填消息。`payload` 用 ToolResult.to_json()。"""
    return {"role": "tool", "tool_call_id": call_id, "content": payload}


def normalize_usage(usage: Any) -> dict[str, Any]:
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    source = "prompt_tokens_details.cached_tokens" if cached is not None else None
    if cached is None:
        cached = getattr(usage, "prompt_cache_hit_tokens", None)
        if cached is not None:
            source = "prompt_cache_hit_tokens"
    missed = getattr(usage, "prompt_cache_miss_tokens", None)
    if missed is None and cached is not None:
        missed = usage.prompt_tokens - cached
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "prompt_cache_hit_tokens": cached,
        "prompt_cache_miss_tokens": missed,
        "cache_tokens_source": source,
    }


class LLM:
    """OpenAI 兼容的 Chat Completions 客户端。"""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 90.0,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self._client: Any = None

    @classmethod
    def from_env(cls, model: str | None = None, timeout: float = 90.0) -> "LLM":
        try:  # 有 .env 就加载，没有也不报错
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
        model = model or os.getenv("LLM_MODEL")
        if not api_key:
            raise RuntimeError(
                "没找到 API key。复制 .env.example 为 .env，填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。"
                "（想先不花钱跑通循环，用 `--mock` 走 MockLLM）"
            )
        if not base_url:
            raise RuntimeError(
                "没找到 Base URL。复制 .env.example 为 .env，填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。"
                "（想先不花钱跑通循环，用 `--mock` 走 MockLLM）"
            )
        if not model:
            raise RuntimeError(
                "没找到模型名。请手动提供模型名，或复制 .env.example 为 .env，填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。"
                "（想先不花钱跑通循环，用 `--mock` 走 MockLLM）"
            )
        return cls(model=model, api_key=api_key, base_url=base_url, timeout=timeout)

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # 延迟导入：--mock 模式不需要它

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        return self._client

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 1.0,
        max_tokens: int | None = None,
        **other_kwargs: Any,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if other_kwargs:
            kwargs.update(other_kwargs) # specfic kwargs like stream, reasoning_effort, extra_body, etc.

        t0 = time.perf_counter()
        resp = self._get_client().chat.completions.create(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        choice = resp.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for i, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            raw = tc.function.arguments or "{}"
            try:
                arguments: dict[str, Any] | str = json.loads(raw)
            except json.JSONDecodeError:
                arguments = raw  # 交给工具层报「参数不是合法 JSON」，别在这里吞掉
            calls.append(ToolCall(id=tc.id or f"call_{i}", name=tc.function.name, arguments=arguments))

        usage = normalize_usage(resp.usage) if getattr(resp, "usage", None) else {}
        return LLMResponse(
            content=msg.content or "",
            reasoning_content=getattr(msg, "reasoning_content", None),
            tool_calls=calls,
            usage=usage,
            latency_ms=latency_ms,
            model=resp.model or self.model,
            finish_reason=choice.finish_reason or "",
        )


class MockLLM:
    """按剧本返回响应的假模型：没有 API key 也能把控制流跑通。

    剧本是 dict 列表，每项形如：
        {"content": "我先看看目录", "tool_calls": [{"name": "get_outline", "arguments": {}}]}

    用途有两个：调循环（不烧钱、结果可复现）、做回归测试（剧本=固定行为）。
    """

    def __init__(self, script: list[dict[str, Any]], model: str = "mock"):
        self.script = list(script)
        self.model = model
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_: Any,
    ) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))
        item = self.script.pop(0) if self.script else {"content": "(剧本已用完)"}
        calls = [
            ToolCall(
                id=f"mock_{len(self.calls)}_{i}",
                name=tc["name"],
                arguments=tc.get("arguments", {}),
            )
            for i, tc in enumerate(item.get("tool_calls") or [])
        ]
        return LLMResponse(
            content=item.get("content", ""),
            tool_calls=calls,
            # 占位值：MockLLM 不产生真实 token，trace 里的 usage 恒为 0，别拿它下预算结论
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_ms=1.0,
            model=self.model,
            finish_reason="tool_calls" if calls else "stop",
        )
