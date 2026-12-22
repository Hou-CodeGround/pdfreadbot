from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
from openai.types import CompletionUsage

from pdfreadbot.agent import build_state, run_standalone
from pdfreadbot.context import ContextBudget, ContextMeter
from pdfreadbot.llm import LLM, MockLLM, normalize_usage
from pdfreadbot.tools import ToolRegistry
from pdfreadbot.trace import Tracer, baseline, load


@pytest.mark.parametrize("details,extra,expected,source", [
    ({"cached_tokens": 40}, {}, 40, "prompt_tokens_details.cached_tokens"),
    ({"cached_tokens": 0}, {"prompt_cache_hit_tokens": 20}, 0, "prompt_tokens_details.cached_tokens"),
    (None, {"prompt_cache_hit_tokens": 30}, 30, "prompt_cache_hit_tokens"),
    (None, {}, None, None),
])
def test_cache_usage(details, extra, expected, source):
    raw = CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110,
                          prompt_tokens_details=details, **extra)
    usage = normalize_usage(raw)
    assert usage["prompt_cache_hit_tokens"] == expected
    assert usage["prompt_cache_miss_tokens"] == (100 - expected if expected is not None else None)
    assert usage["cache_tokens_source"] == source
    assert usage["total_tokens"] == 110


def test_llm_usage_integration():
    raw = CompletionUsage(prompt_tokens=100, completion_tokens=2, total_tokens=102,
                          prompt_tokens_details={"cached_tokens": 60})
    response = SimpleNamespace(usage=raw, model="fake", choices=[SimpleNamespace(
        message=SimpleNamespace(content="ok", tool_calls=[]), finish_reason="stop")])
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return response

    llm = LLM(model="fake", api_key="test")
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = llm.complete([{"role": "user", "content": "hello"}], max_tokens=100)
    assert result.usage["prompt_cache_hit_tokens"] == 60
    assert requests[0]["max_tokens"] == 100


def test_budget_profiles(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"a": {"window_tokens": 20000},
                                "b": {"window_tokens": 30000, "output_tokens": 1000}}))
    a = ContextBudget.for_model("a", path)
    b = ContextBudget.for_model("b", path)
    assert a.high_water == 11084
    assert a.low_water == 8313
    assert b.high_water == 21561
    assert b.low_water == 16171
    assert b.output_tokens == 1000
    compact = ContextBudget(window_tokens=10000, headroom_tokens=2000)
    assert compact.high_water == 3123
    assert compact.low_water == 2342
    with pytest.raises(ValueError):
        ContextBudget.for_model("unknown", path)
    assert ContextBudget.for_model("unknown").high_water is None


@pytest.mark.parametrize("values", [
    {"window_tokens": 5000}, {"window_tokens": True}, {"output_tokens": 0},
    {"keep_k": -1}, {"high_ratio": 0.5, "low_ratio": 0.6},
    {"chars_per_token": 0}, {"chars_per_token": float("nan")},
    {"clear_target_tokens": 0},
])
def test_invalid_budget(values):
    with pytest.raises(ValueError):
        ContextBudget(**values)


def test_anchored_estimate_and_calibration():
    meter = ContextMeter(ContextBudget(chars_per_token=3))
    messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "问题"}]
    tools = [{"type": "function", "function": {"name": "read"}}]
    initial = meter.estimate(messages, tools)
    assert initial["component_chars"]["tools"] > 0
    assert initial["over_high_water"] is None
    assert initial["estimation_source"] == "heuristic"
    feedback = meter.observe(messages, tools, 1000, initial["estimated_prompt_tokens"])
    assert feedback["estimate_error_tokens"] == initial["estimated_prompt_tokens"] - 1000
    assert meter.estimate(messages, tools)["estimated_prompt_tokens"] == 1000
    messages.append({"role": "tool", "tool_call_id": "id", "content": "x" * 400})
    added_chars = len(json.dumps(messages[-1], ensure_ascii=False))
    before = meter.estimate(messages, tools)
    assert before["estimation_source"] == "anchored"
    assert before["estimated_prompt_tokens"] > 1000
    meter.observe(messages, tools, 1100, before["estimated_prompt_tokens"])
    assert meter.chars_per_token == added_chars / 100
    messages.append({"role": "user", "content": "继续"})
    next_estimate = meter.estimate(messages, tools)
    assert next_estimate["estimated_prompt_tokens"] == 1100 + math.ceil(
        len(json.dumps(messages[-1], ensure_ascii=False)) / meter.chars_per_token)
    assert sum(next_estimate["estimated_component_tokens"].values()) + next_estimate["anchor_adjustment_tokens"] == next_estimate["estimated_prompt_tokens"]


def test_prefix_or_schema_change_invalidates_anchor():
    meter = ContextMeter(ContextBudget())
    messages = [{"role": "user", "content": "x" * 100}]
    meter.observe(messages, [], 1000, 10)
    messages[0]["content"] = "清理后"
    assert meter.estimate(messages, [])["estimation_source"] == "heuristic"
    messages[0]["content"] = "x" * 100
    assert meter.estimate(messages, [{"name": "new"}])["estimation_source"] == "heuristic"
    assert meter.estimate([], [])["estimation_source"] == "heuristic"


def test_mock_usage_is_not_feedback():
    meter = ContextMeter(ContextBudget())
    messages = [{"role": "user", "content": "hello"}]
    feedback = meter.observe(messages, [], 0, 10)
    assert feedback["actual_prompt_tokens"] is None
    assert feedback["estimate_error_tokens"] is None
    assert meter.estimate(messages, [])["estimation_source"] == "heuristic"
    assert meter.chars_per_token == 3


def test_run_measures_without_changing_history(bert_store, tmp_path):
    class MeasuredMock(MockLLM):
        def complete(self, messages, tools=None, **kwargs):
            assert kwargs["max_tokens"] == 100
            response = super().complete(messages, tools, **kwargs)
            response.usage = {"prompt_tokens": 1000 + len(self.calls) * 100,
                              "completion_tokens": 10, "prompt_cache_hit_tokens": 100}
            return response

    llm = MeasuredMock([
        {"tool_calls": [{"name": "read_page", "arguments": {"page_start": 1}}]},
        {"tool_calls": [{"name": "submit_answer", "arguments": {
            "answer": "答案", "citations": [{"page": 1}]}}]},
    ])
    path = tmp_path / "trace.jsonl"
    state = build_state("问题", "论文", bert_store.n_pages)
    tracer = Tracer(path)
    state = run_standalone(llm, ToolRegistry(bert_store), state, tracer, max_steps=2,
                           budget=ContextBudget(window_tokens=1000, output_tokens=100, headroom_tokens=0))
    assert state.stop_reason == "submitted"
    assert [m["role"] for m in state.messages] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    records = [r for r in load(path) if r["event"] == "llm"]
    assert records[0]["context"]["estimation_source"] == "heuristic"
    assert records[1]["context"]["estimation_source"] == "anchored"
    assert records[1]["context"]["over_high_water"] is True
    assert records[0]["cache_hit_rate"] == 100 / 1100
    assert len(records[0]["messages"]) == 2
    assert len(records[1]["messages"]) == 4


def test_baseline_partial_cache_and_rejections():
    records = [
        {"run_id": "a", "event": "run_start", "question": "q", "doc_id": "d", "model": "m"},
        {"run_id": "a", "event": "llm", "usage": {"prompt_tokens": 100, "completion_tokens": 10,
         "prompt_cache_hit_tokens": 0}, "context": {"estimate_error_tokens": -10, "over_high_water": True}},
        {"run_id": "a", "event": "llm", "usage": {"prompt_tokens": 200, "completion_tokens": 20}},
        {"run_id": "a", "event": "tool", "name": "read_page", "args": {"page_start": 1, "page_end": 2}, "ok": True},
        {"run_id": "a", "event": "tool", "name": "submit_answer", "ok": False, "error": "#0 本次会话没有读过该页"},
        {"run_id": "a", "event": "tool", "name": "read_page", "args": '{"page_end":2,"page_start":1}', "ok": True},
        {"run_id": "a", "event": "tool", "name": "submit_answer", "ok": True,
         "meta": {"n_citations": 3, "unverified_quotes": ["#0 未命中"]}, "n_quotes": 2},
        {"run_id": "a", "event": "run_end", "stop_reason": "submitted"},
        {"run_id": "mock", "event": "llm", "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
    ]
    a, mock = baseline(records)
    assert a["prompt_tokens_sum"] == 300
    assert a["completion_tokens_sum"] == 30
    assert a["cache_hit_rate"] == 0
    assert a["cache_reporting_coverage"] == 0.5
    assert a["estimate_mae_tokens"] == 10
    assert a["repeated_read_rate"] == 0.5
    assert a["access_rejected_submissions"] == 1
    assert a["read_calls_after_access_rejection"] == 1
    assert a["quote_match_rate"] == 0.5
    assert a["citation_precision"] is None
    assert a["access_false_rejection_rate"] is None
    assert a["extra_read_calls"] is None
    assert mock["prompt_tokens_sum"] is None
    assert mock["cache_hit_rate"] is None
    assert mock["stop_reason"] is None
    assert a["over_high_water_calls"] == 1
    assert mock["budget_reporting_calls"] == 0
    assert mock["over_high_water_calls"] is None


@pytest.mark.parametrize("body", [[], {"messages": []}, {"max_tokens": 99999}, {"tool_choice": "auto"}])
@pytest.mark.parametrize("field_name", ["summary_extra_body", "final_extra_body"])
def test_vendor_options_cannot_override_protocol(body, field_name):
    with pytest.raises(ValueError):
        ContextBudget(**{field_name: body})
