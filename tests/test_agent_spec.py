"""`pdfreadbot.agent.run_standalone` 的主循环契约测试。

覆盖工具调用与结果回填、无工具提醒、步数上限、工具错误和轨迹记录。
用例标记为 `spec`，默认测试运行会排除；显式运行：

    pytest -q            # 运行默认测试
    pytest -m spec -q    # 只运行主循环契约测试
"""

from __future__ import annotations

import json

import pytest

from pdfreadbot import agent
from pdfreadbot.llm import MockLLM
from pdfreadbot.tools import ToolRegistry
from pdfreadbot.trace import Tracer, load

pytestmark = pytest.mark.spec

QUESTION = "这篇论文的核心贡献是什么？"


@pytest.fixture
def harness(bert_store, tmp_path):
    """一套干净的运行环境：注册表 + tracer + 初始 state。

    trace 的接线在 `agent.run_standalone` 内部完成，`ToolRegistry` 不持有 tracer。
    `run_start` / `run_end` 归独立运行调用方负责；harness 模拟同样的调用顺序。
    """
    trace = tmp_path / "trace.jsonl"
    tracer = Tracer(trace)
    registry = ToolRegistry(bert_store)
    state = agent.build_state(QUESTION, bert_store.doc["title"], bert_store.n_pages)
    tracer.run_start(
        QUESTION,
        bert_store.doc_id,
        "mock",
        ["get_outline", "search", "read_page", "read_section", "load_whole_doc", "submit_answer"],
    )
    return registry, tracer, state, trace


def _run_agent(llm, registry, state, tracer, max_steps=5):
    """独立单轮入口只写步内事件，run_end 由调用方补。"""
    state = agent.run_standalone(llm, registry, state, tracer, max_steps=max_steps)
    tracer.run_end(state.step, state.stop_reason)
    return state


def _submit(answer: str = "答案", page: int = 4) -> dict:
    """先读该页再提交：submit_answer 会硬拒未通过读工具返回全文的页或块。"""
    return {
        "tool_calls": [
            {"name": "read_page", "arguments": {"page_start": page, "page_end": page}},
            {
                "name": "submit_answer",
                "arguments": {"answer": answer, "citations": [{"page": page}]},
            },
        ]
    }


# ---------------------------------------------------------------------------
# 1. 正常路径
# ---------------------------------------------------------------------------
def test_happy_path(harness):
    registry, tracer, state, _ = harness
    llm = MockLLM(
        [
            {"tool_calls": [{"name": "get_outline", "arguments": {}}]},
            _submit("BERT 用双向 Transformer 做预训练", page=4),
        ]
    )
    state = _run_agent(llm, registry, state, tracer, max_steps=5)

    assert state.stop_reason == "submitted"
    assert state.answer == "BERT 用双向 Transformer 做预训练"
    assert state.citations[0]["page"] == 4

    # messages 的形状：每条 tool 消息都要回填 assistant 的 tool_call id。
    # 第 2 步一次发了 read_page + submit_answer 两个调用，两个都要回填，
    # 然后循环才根据本轮 RunToolState.answer 收工。
    assert [m["role"] for m in state.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "tool",
    ]
    assert state.messages[3]["tool_call_id"] == state.messages[2]["tool_calls"][0]["id"]
    assert state.messages[5]["tool_call_id"] == state.messages[4]["tool_calls"][0]["id"]
    assert state.messages[6]["tool_call_id"] == state.messages[4]["tool_calls"][1]["id"]
    payload = json.loads(state.messages[3]["content"])
    assert payload["ok"] is True
    assert payload["data"]["sections"]


def test_standalone_shares_only_access_ledger(harness):
    registry, tracer, state, _ = harness
    accessed = set()
    state = agent.run_standalone(
        MockLLM([_submit()]), registry, state, tracer, max_steps=1, accessed_blocks=accessed)

    assert state.stop_reason == "submitted"
    assert accessed
    assert state.citations[0]["page"] == 4
    assert not hasattr(registry, "ctx")


# ---------------------------------------------------------------------------
# 2. 模型只说话、不调工具：要提醒，不能当结束
# ---------------------------------------------------------------------------
def test_no_tool_call_gets_nudged(harness):
    registry, tracer, state, _ = harness
    llm = MockLLM([{"content": "这是一篇很重要的论文。"}, _submit()])
    state = _run_agent(llm, registry, state, tracer, max_steps=5)

    assert state.stop_reason == "submitted"
    nudges = [m for m in state.messages[2:] if m["role"] == "user"]
    assert nudges and "submit_answer" in nudges[0]["content"], "应该插入过一条提醒"
    # nudges 是「连续」计数：模型后来正常调用了工具，所以结束时归零。
    # 想知道「一共提醒过几次」要看 trace 里的 nudge 事件，不是这个字段。
    assert state.nudges == 0


def test_stops_when_model_never_calls_tools(harness):
    registry, tracer, state, _ = harness
    llm = MockLLM([{"content": "嗯。"}, {"content": "还是不想调工具。"}, {"content": "第三句。"}])
    state = _run_agent(llm, registry, state, tracer, max_steps=5)

    assert state.stop_reason == "no_tool_calls"
    assert len(llm.calls) == 2, "连续两次不调工具就该停，别无限提醒"
    assert state.step == 2


# ---------------------------------------------------------------------------
# 3. 步数上限：防死循环
# ---------------------------------------------------------------------------
def test_max_steps_guard(harness):
    registry, tracer, state, _ = harness
    llm = MockLLM([{"tool_calls": [{"name": "get_outline", "arguments": {}}]} for _ in range(5)])
    state = _run_agent(llm, registry, state, tracer, max_steps=3)

    assert state.stop_reason == "max_steps"
    assert state.step == 3
    assert state.answer is None
    assert len(llm.script) == 2, "超出 max_steps 后不该再调用模型"


# ---------------------------------------------------------------------------
# 4. 工具报错：回填给模型，循环继续
# ---------------------------------------------------------------------------
def test_tool_error_is_observed_not_fatal(harness):
    registry, tracer, state, _ = harness
    llm = MockLLM(
        [
            {"tool_calls": [{"name": "read_page", "arguments": {"page_start": 999}}]},
            _submit(page=4),
        ]
    )
    state = _run_agent(llm, registry, state, tracer, max_steps=5)

    assert state.stop_reason == "submitted"
    first_tool = json.loads(state.messages[3]["content"])
    assert first_tool["ok"] is False
    assert first_tool["hint"], "失败必须带下一步建议，否则模型只能瞎猜"


# ---------------------------------------------------------------------------
# 5. trace：每步的输入上下文都要留下来
# ---------------------------------------------------------------------------
def test_trace_records_every_step(harness):
    registry, tracer, state, trace_path = harness
    llm = MockLLM(
        [
            {"tool_calls": [{"name": "get_outline", "arguments": {}}]},
            _submit(page=4),
        ]
    )
    _run_agent(llm, registry, state, tracer, max_steps=5)

    records = load(trace_path)
    events = [r["event"] for r in records]
    assert events[0] == "run_start"
    assert events[-1] == "run_end"
    assert events.count("llm") == 2
    assert events.count("tool") == 3  # get_outline + read_page + submit_answer

    llm_records = [r for r in records if r["event"] == "llm"]
    assert all(r["messages"] for r in llm_records), "llm 事件里要有当时完整的上下文"
    assert [r["step"] for r in llm_records] == [1, 2], "step 从 1 开始，且与模型调用次数一致"

    tool_records = [r for r in records if r["event"] == "tool"]
    assert [r["step"] for r in tool_records] == [1, 2, 2], "tool 事件要跟发起它的那次 LLM 调用同一步"
    assert all(isinstance(r.get("elapsed_ms"), (int, float)) for r in tool_records)

    assert records[0]["step"] == 0, "run_start 固定在第 0 步"
    assert records[-1]["step"] == 2, "run_end 带最终步号"
    assert records[-1]["stop_reason"] == "submitted"


# ---------------------------------------------------------------------------
# 6. 一轮多个 tool_calls：每个都要有 tool 结果回填
# ---------------------------------------------------------------------------
def test_every_tool_call_gets_answered(harness):
    """违反「每个 tool_call 都要有回填」时，真实 API 会在下一次请求直接 400。"""
    registry, tracer, state, _ = harness
    llm = MockLLM(
        [
            {
                "tool_calls": [
                    {"name": "get_outline", "arguments": {}},
                    {"name": "read_page", "arguments": {"page_start": 1, "page_end": 1}},
                    {"name": "submit_answer", "arguments": {"answer": "A", "citations": [{"page": 1}]}},
                ]
            }
        ]
    )
    state = _run_agent(llm, registry, state, tracer, max_steps=5)

    assert state.stop_reason == "submitted"
    roles = [m["role"] for m in state.messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "tool"]
    # 三个 tool_call 的 id 都要被回填，且顺序一致
    call_ids = [c["id"] for c in state.messages[2]["tool_calls"]]
    tool_ids = [m["tool_call_id"] for m in state.messages[3:]]
    assert call_ids == tool_ids
