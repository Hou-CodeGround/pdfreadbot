"""Session contract tests using the indexed BERT fixture and scripted LLMs."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from pdfreadbot import cli
from pdfreadbot.agent import AgentState, NUDGE_NO_TOOL, SYSTEM_PROMPT, StepToolBudget, run_session
from pdfreadbot.context import (
    CompactionError,
    ContextBudget,
    ContextManager,
    ContextMeter,
    ContextOverflow,
)
from pdfreadbot.history import EventLog, SessionRunRecorder, input_messages, pending_calls, stable_json
from pdfreadbot.index import DocStore
from pdfreadbot.llm import LLMResponse, MockLLM, ToolCall
from pdfreadbot.session import Session
from pdfreadbot.tools import RunToolState, ToolLimits, ToolRegistry, ToolResult


class RecordingMock(MockLLM):
    """Record options/schema too, and reject any incomplete input tool group."""

    def __init__(self, script, model="mock"):
        super().__init__(script, model=model)
        self.requests = []

    def complete(self, messages, tools=None, **kwargs):
        assert pending_calls(messages) == [], "LLM received an incomplete tool group"
        self.requests.append(copy.deepcopy({"messages": messages, "tools": tools, **kwargs}))
        finish_reason = self.script[0].get("finish_reason") if self.script else None
        response = super().complete(messages, tools, **kwargs)
        if finish_reason is not None:
            response.finish_reason = finish_reason
        return response


@pytest.fixture
def closed_stores(monkeypatch):
    closed = []
    original_close = DocStore.close

    def close_and_record(store):
        closed.append(store)
        original_close(store)

    monkeypatch.setattr(DocStore, "close", close_and_record)
    return closed


@pytest.fixture
def sessions(bert_store):
    opened = []

    def make(script=(), *, budget=None, path=None, llm=None):
        session = Session.open(
            bert_store.db_path,
            llm if llm is not None else RecordingMock(list(script)),
            path=path,
            budget=budget,
        )
        opened.append(session)
        return session

    def restore(path, *, script=(), budget=None, llm=None):
        session = Session.load(
            path,
            llm if llm is not None else RecordingMock(list(script)),
            budget=budget,
        )
        opened.append(session)
        return session

    make.restore = restore
    yield make
    for session in reversed(opened):
        session.close()


def _call(name, **arguments):
    return {"name": name, "arguments": arguments}


def _reply(*calls):
    return {"tool_calls": list(calls)}


def _submit(answer="answer", page=1, **anchor):
    return _call("submit_answer", answer=answer, citations=[{"page": page, **anchor}])


def _tools(session, name=None, turn=None):
    return [event for event in session.log.events
            if event["event"] == "tool"
            and (name is None or event["name"] == name)
            and (turn is None or event["turn"] == turn)]


def _payload(event):
    return json.loads(event["message"]["content"])


def _assert_complete_messages(messages):
    assert all(isinstance(message, dict) and "role" in message for message in messages), (
        "EventLog projection must contain message objects, not error-event diagnostic strings")
    assert pending_calls(messages) == []


def _begin(session, turn, question="old question"):
    recorder = SessionRunRecorder(session.log, turn)
    recorder.run_start(question, session.store.doc_id, session.llm.model,
                       [schema["function"]["name"] for schema in ToolRegistry(session.store).schemas()])
    recorder.message(0, {"role": "user", "content": question}, question=True)
    return recorder


def _seed_group(session, recorder, step, *calls):
    """Seed exact real tool outputs without invoking the agent's deduplication."""
    tool_calls = [ToolCall(f"seed_{recorder.turn}_{step}_{i}", call["name"], call["arguments"])
                  for i, call in enumerate(calls)]
    recorder.message(step, LLMResponse(content="", tool_calls=tool_calls).assistant_message())
    registry = session.registry
    ctx = RunToolState(accessed_blocks=session.accessed_blocks)
    events = []
    for call in tool_calls:
        result, blocks = registry.run(call.name, call.arguments, ctx)
        recorder.tool(
            step, call.name, call.arguments, result, elapsed_ms=0,
            call_id=call.id, returned_blocks=blocks)
        events.append(session.log.events[-1])
        assert events[-1]["message"]["content"] == result.to_json()
    assert pending_calls(session.messages) == []
    return events


def _set_budget(session, budget):
    session.budget = budget
    session.meter = ContextMeter(budget)
    session.context = ContextManager(session.log, session.store, session.llm, budget, session.meter)


def _clear(session, event, *, turn=1):
    item = next(item for item in session.log.project() if item["seq"] == event["seq"])
    SessionRunRecorder(session.log, turn).record(
        0, "clear", replacements={str(event["seq"]): session.context._stub(item)})


def _summary(findings=()):
    return {"goal": "Explain BERT", "open_questions": ["What remains?"],
            "findings": list(findings), "progress": "Read the requested pages",
            "next_steps": ["Synthesize; read_page only for exact quotations"],
            "failed_approaches": ["Do not repeat bulk reads"]}


def _summary_data(session):
    message = next(item["message"] for item in session.log.project() if item["name"] == "summary")
    content = message["content"]
    return json.loads(content[content.index("{"):content.rindex("\n</history_summary>")])


def _compaction_session(sessions, response, *, completed=False):
    """Unfinished bulk is in an old turn, leaving a compactable whole-group prefix."""
    session = sessions([response, _reply(_submit("continued answer"))])
    recorder = _begin(session, 1)
    for page in range(1, 5):
        _seed_group(session, recorder, page, _call("read_page", page_start=page))
    if completed:
        _seed_group(session, recorder, 5, _submit("original accepted answer"))
    recorder.run_end(5 if completed else 4, "submitted" if completed else "max_steps")
    projected = session.messages + [{"role": "user", "content": "continue the task"}]
    estimate = session.meter.estimate(projected, ToolRegistry(session.store).schemas())["estimated_prompt_tokens"]
    budget = ContextBudget(window_tokens=math.ceil(estimate / 0.75), output_tokens=128,
                           headroom_tokens=0, high_ratio=0.7, low_ratio=0.5,
                           keep_k=0, clear_target_tokens=1, summary_tokens=256)
    _set_budget(session, budget)
    assert estimate >= budget.high_water
    return session


def test_open_pins_system_and_complete_outline(sessions, bert_store):
    session = sessions()
    header = session.log.events[0]
    assert header["event"] == "session_start"
    assert header["fingerprint"] == bert_store.fingerprint()
    assert header["tools"] == ToolRegistry(bert_store).schemas()
    assert header["db_path"] == str(bert_store.db_path.resolve())
    assert session.messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    outline = session.messages[1]
    assert outline["role"] == "user"
    assert stable_json(bert_store.outline()) in outline["content"]
    assert [item["pin"] for item in session.log.project()] == [True, True]
    detached = session.messages
    detached[0]["content"] = "mutated"
    assert session.messages[0]["content"] == SYSTEM_PROMPT


def test_two_questions_reset_answer_not_access_and_third_can_cite_history(sessions):
    session = sessions([
        _reply(_call("read_page", page_start=1)),
        _reply(_submit("first answer")),
        _reply(_call("search", query="masked language model", k=3)),
        _reply(_submit("third answer")),
    ])
    first = session.ask("first question", max_steps=2)
    ledger = set(session.accessed_blocks)
    assert first.stop_reason == "submitted" and first.answer == "first answer"
    assert ledger
    second = session.ask("second question", max_steps=1)
    assert second.answer is None and second.citations == []
    assert second.stop_reason == "max_steps"
    assert session.accessed_blocks == ledger
    third = session.ask("third question", max_steps=1)
    assert third.stop_reason == "submitted" and third.answer == "third answer"
    assert session.accessed_blocks == ledger
    assert len(_tools(session, "read_page")) == 1
    assert [(answer["turn"], answer["question"], answer["answer"]) for answer in session.answers()] == [
        (1, "first question", "first answer"), (3, "third question", "third answer")]
    detached = session.answers()
    detached[0]["citations"].clear()
    assert session.answers()[0]["citations"]
    assert first.answer == "first answer" and first.citations
    assert pending_calls(session.messages) == []


@pytest.mark.parametrize("with_block", [False, True], ids=["page-only", "block-and-quote"])
def test_successful_search_alone_cannot_authorize_citation(sessions, bert_store, with_block):
    hits, _ = bert_store.search("masked language model", k=3)
    assert hits
    hit = hits[0]
    anchor = {"block_id": hit["block_id"], "quote": bert_store.block(hit["block_id"])["text"].strip()[:60]} if with_block else {}
    session = sessions([
        _reply(_call("search", query="masked language model", k=3)),
        _reply(_submit(page=hit["page"], **anchor)),
    ])
    state = session.ask("question", max_steps=2)
    search = _tools(session, "search")[0]
    assert search["ok"] is True and _payload(search)["data"]["results"]
    rejected = _tools(session, "submit_answer")[0]
    assert rejected["ok"] is False
    assert "本次会话没有读过" in rejected["error"]
    assert rejected["returned_blocks"] == []
    assert state.stop_reason == "max_steps" and state.answer is None
    assert session.accessed_blocks == set() and session.answers() == []
    assert session.reference({"page": hit["page"], **anchor})["evidence_status"] == "unread"


def test_event_log_projection_is_seq_based_append_only_and_keeps_pins():
    log = EventLog()
    log.append({"event": "session_start", "version": 1})
    log.append({"event": "message", "pin": True, "message": {"role": "system", "content": "rules"}})
    log.append({"event": "message", "pin": True, "message": {"role": "user", "content": "outline"}})
    for step in (1, 2):
        log.append({"event": "message", "message": LLMResponse(content="", tool_calls=[ToolCall(str(step), "read_page", {"page_start": 1})]).assistant_message()})
        log.append({"event": "tool", "ok": True, "name": "read_page", "args": {"page_start": 1},
                    "returned_blocks": ["p1_b1"], "message": {"role": "tool", "tool_call_id": str(step),
                    "content": '{"ok":true,"data":{"exact":"same output"}}'}})
    original = copy.deepcopy(log.events)
    replacement = '{"ok":true,"data":{"cleared":true}}'
    log.append({"event": "clear", "replacements": {"5": replacement}})
    assert log.events[:len(original)] == original
    assert log.messages(7) == [item["message"] for item in original if "message" in item]
    items = log.project()
    assert next(item for item in items if item["seq"] == 5)["message"]["content"] == replacement
    assert next(item for item in items if item["seq"] == 5)["returned_blocks"] == []
    assert next(item for item in items if item["seq"] == 7)["returned_blocks"] == ["p1_b1"]
    summary = {"role": "user", "content": "summary is history data"}
    log.append({"event": "compact", "drop_ids": [4, 5], "summary_message": summary})
    assert log.messages() == [original[1]["message"], original[2]["message"], summary,
                              original[5]["message"], original[6]["message"]]
    assert pending_calls(log.messages()) == []
    assert log.accessed_blocks() == {"p1_b1"}
    assert log.events[:len(original)] == original
    projected = log.project()
    projected[0]["message"]["content"] = "changed"
    assert log.messages()[0]["content"] == "rules"
    supplied = {"event": "message", "message": {"role": "user", "content": "detached"}}
    log.append(supplied)
    supplied["message"]["content"] = "changed after append"
    assert log.events[-1]["message"]["content"] == "detached"


def test_session_recorder_separates_audit_events_from_conversation_messages():
    log = EventLog()
    recorder = SessionRunRecorder(log, turn=2, run_id="run")
    recorder.message(0, {"role": "system", "content": "rules"}, pin=True)
    before = log.messages()
    recorder.error(1, "compaction failed diagnostic")
    recorder.nudge(1, "no tool call")
    assert [event["event"] for event in log.events] == ["message", "error", "nudge"]
    assert all(event["run_id"] == "run" and event["turn"] == 2 for event in log.events)
    assert log.events[-2]["message"] == "compaction failed diagnostic"
    assert log.messages() == before, "SessionRunRecorder audit events must not enter the LLM projection"
    recorder.message(1, {"role": "user", "content": "use a tool"})
    assert log.messages() == [*before, {"role": "user", "content": "use a tool"}]


def test_clear_restore_serialization_and_exact_llm_input_replay(sessions, tmp_path):
    path = tmp_path / "session.jsonl"
    session = sessions([
        _reply(_call("read_page", page_start=1)), _reply(_submit("first answer")),
    ], path=path)
    session.ask("first question", max_steps=2)
    original_read = copy.deepcopy(_tools(session, "read_page")[0])
    ledger = set(session.accessed_blocks)
    original_events = copy.deepcopy(session.log.events)
    _clear(session, original_read)
    assert session.log.events[:len(original_events)] == original_events
    assert _tools(session, "read_page")[0] == original_read
    assert session.accessed_blocks == ledger
    assert session.reference({"page": 1})["evidence_status"] == "history_only"
    projection = session.messages
    session.save(path)
    saved = path.read_bytes()
    assert saved == ("".join(stable_json(event) + "\n" for event in session.log.events)).encode("utf-8")
    loaded_log = EventLog.load(path)
    assert loaded_log.events == session.log.events
    assert loaded_log.messages() == projection
    other_path = tmp_path / "copy.jsonl"
    loaded_log.save(other_path)
    assert other_path.read_bytes() == saved
    session.save(path)
    assert path.read_bytes() == saved
    restored = sessions.restore(path, script=[_reply(_submit("restored answer"))])
    assert restored.log.events == session.log.events
    assert restored.messages == projection
    assert restored.accessed_blocks == ledger
    assert restored.answers() == session.answers()
    state = restored.ask("continue", max_steps=1)
    assert state.stop_reason == "submitted" and state.answer == "restored answer"
    assert restored.accessed_blocks == ledger
    assert len(_tools(restored, "read_page")) == 1
    llm_events = [event for event in restored.log.events if event["event"] == "llm"]
    calls = session.llm.calls + restored.llm.calls
    assert len(llm_events) == len(calls)
    for event, actual in zip(llm_events, calls):
        assert "messages" not in event
        assert input_messages(restored.log.events, event) == actual
        assert event["n_messages"] == len(actual)
    assert path.read_bytes().startswith(saved)
    assert pending_calls(restored.messages) == []


def test_open_closes_store_when_log_initialization_fails(bert_store, tmp_path, closed_stores):
    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("file", encoding="utf-8")
    with pytest.raises(OSError):
        Session.open(bert_store.db_path, RecordingMock([]), blocked_parent / "session.jsonl")
    assert len(closed_stores) == 1


@pytest.mark.parametrize("operation", ["open", "load"])
def test_open_and_load_close_store_when_interrupted(
    sessions, bert_store, tmp_path, closed_stores, monkeypatch, operation
):
    path = tmp_path / "session.jsonl"
    if operation == "load":
        sessions(path=path)

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    if operation == "open":
        monkeypatch.setattr(EventLog, "append", interrupt)
        action = lambda: Session.open(bert_store.db_path, RecordingMock([]))
    else:
        monkeypatch.setattr(DocStore, "fingerprint", interrupt)
        action = lambda: Session.load(path, RecordingMock([]))

    with pytest.raises(KeyboardInterrupt):
        action()
    assert len(closed_stores) == 1


@pytest.mark.parametrize("field", ["pdf_sha256", "index_sha256", "pymupdf_version"])
def test_fingerprint_mismatch_refuses_restore(sessions, tmp_path, field, closed_stores):
    path = tmp_path / "session.jsonl"
    session = sessions()
    session.save(path)
    records = copy.deepcopy(session.log.events)
    records[0]["fingerprint"][field] = "different fingerprint"
    path.write_text("".join(stable_json(event) + "\n" for event in records), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="指纹不一致"):
        Session.load(path, RecordingMock([]))
    assert path.read_bytes() == before
    assert len(closed_stores) == 1


def test_restore_repairs_interrupted_calls_without_guessing_access(sessions, tmp_path):
    session = sessions()
    recorder = _begin(session, 1, "interrupted question")
    calls = [ToolCall("confirmed", "read_page", {"page_start": 1}),
             ToolCall("unconfirmed", "read_page", {"page_start": 2}),
             ToolCall("bad-json", "read_page", '{"page_start":')]
    recorder.message(1, LLMResponse(content="", tool_calls=calls).assistant_message())
    result, returned = ToolRegistry(session.store).run("read_page", {"page_start": 1})
    assert result.ok
    recorder.tool(1, "read_page", calls[0].arguments, result, elapsed_ms=0,
                call_id="confirmed", returned_blocks=returned)
    original = copy.deepcopy(session.log.events)
    assert [call["id"] for call in pending_calls(session.messages)] == ["unconfirmed", "bad-json"]
    path = tmp_path / "interrupted.jsonl"
    session.save(path)
    restored = sessions.restore(path)
    assert restored.log.events[:len(original)] == original
    repaired = _tools(restored)[1:]
    assert [event["message"]["tool_call_id"] for event in repaired] == ["unconfirmed", "bad-json"]
    assert [event["step"] for event in repaired] == [1, 1]
    for event in repaired:
        assert event["ok"] is False and event["returned_blocks"] == []
        assert _payload(event)["ok"] is False
        assert "中断" in _payload(event)["error"]
        assert _payload(event)["hint"]
    assert repaired[1]["args"] == calls[2].arguments
    assert restored.accessed_blocks == set(returned)
    assert restored.reference({"page": 2})["evidence_status"] == "unread"
    assert pending_calls(restored.messages) == []
    assert restored.log.events[-1]["event"] == "run_end"
    assert restored.log.events[-1]["step"] == 1
    assert restored.log.events[-1]["stop_reason"] == "interrupted"
    assert restored.llm.calls == []
    snapshot = copy.deepcopy(restored.log.events)
    again = sessions.restore(path)
    assert again.log.events == snapshot
    assert again.accessed_blocks == set(returned)


def test_restore_interrupted_run_end_uses_last_run_step_without_pending_calls(sessions, tmp_path):
    session = sessions()
    recorder = _begin(session, 1, "interrupted question")
    recorder.message(4, LLMResponse(content="still working").assistant_message())
    path = tmp_path / "interrupted.jsonl"
    session.save(path)
    restored = sessions.restore(path)
    assert restored.log.events[-1]["event"] == "run_end"
    assert restored.log.events[-1]["step"] == 4
    assert restored.log.events[-1]["stop_reason"] == "interrupted"


def test_restore_rejects_historical_protocol_break_without_mutating_log(sessions, tmp_path):
    session = sessions()
    interrupted = _begin(session, 1, "interrupted question")
    call = ToolCall("pending", "read_page", {"page_start": 1})
    interrupted.message(2, LLMResponse(content="", tool_calls=[call]).assistant_message())
    _begin(session, 2, "later question")
    path = tmp_path / "broken.jsonl"
    session.save(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="历史协议断裂"):
        sessions.restore(path)
    assert path.read_bytes() == before


def test_restore_closes_all_missing_run_ends_independently(sessions, tmp_path):
    session = sessions()
    first = _begin(session, 1, "first question")
    first.message(2, LLMResponse(content="first reply").assistant_message())
    second = _begin(session, 2, "second question")
    second.message(3, LLMResponse(content="second reply").assistant_message())
    second.run_end(3, "max_steps")
    third = _begin(session, 3, "third question")
    third.message(4, LLMResponse(content="third reply").assistant_message())
    path = tmp_path / "missing-run-ends.jsonl"
    session.save(path)
    restored = sessions.restore(path)
    ends = {event["run_id"]: event for event in restored.log.events if event["event"] == "run_end"}
    assert set(ends) == {first.run_id, second.run_id, third.run_id}
    assert ends[first.run_id]["step"] == 2
    assert ends[first.run_id]["stop_reason"] == "interrupted"
    assert ends[second.run_id]["step"] == 3
    assert ends[second.run_id]["stop_reason"] == "max_steps"
    assert ends[third.run_id]["step"] == 4
    assert ends[third.run_id]["stop_reason"] == "interrupted"
    snapshot = copy.deepcopy(restored.log.events)
    again = sessions.restore(path)
    assert again.log.events == snapshot


def test_same_args_live_read_is_stub_but_cleared_read_executes_again(sessions):
    session = sessions([
        _reply(_call("read_page", page_start=1, page_end=1)),
        _reply({"name": "read_page", "arguments": '{"page_end":1,"page_start":1}'}),
        _reply(_call("read_page", page_end=1, page_start=1)),
    ])
    session.ask("read", max_steps=1)
    original = _tools(session, "read_page")[0]
    ledger = set(session.accessed_blocks)
    session.ask("same read", max_steps=1)
    reused = _tools(session, "read_page")[1]
    assert reused["ok"] is True and reused["returned_blocks"] == []
    assert _payload(reused)["data"] == {
        "reused": True, "source_call_id": original["message"]["tool_call_id"], "source_event": original["seq"]}
    assert session.accessed_blocks == ledger
    _clear(session, original, turn=2)
    session.ask("read cleared source", max_steps=1)
    reread = _tools(session, "read_page")[2]
    assert reread["ok"] is True
    assert "reused" not in _payload(reread)["data"]
    assert reread["returned_blocks"] == original["returned_blocks"]
    assert session.accessed_blocks == ledger
    assert session.reference({"page": 1})["evidence_status"] == "live"
    assert pending_calls(session.messages) == []


def test_single_step_oversized_first_unit_fails_and_fills_all_ids(sessions, tmp_path):
    session = sessions([_reply(
        _call("read_page", page_start=1, page_end=4),
        _call("read_page", page_start=2),
        _call("load_whole_doc"),
        _call("search", query="masked language model"),
        _submit("cannot cite refused page", page=2),
    )], budget=ContextBudget(step_tool_tokens=1))
    state = session.ask("read several pages", max_steps=1)
    events = _tools(session)
    assert len(events) == 5
    first = events[0]
    assert first["ok"] is False and first["returned_blocks"] == []
    assert "首个页单元" in first["error"] and "读取预算 3" in first["error"]
    for refused in events[1:4]:
        assert refused["ok"] is False and refused["returned_blocks"] == []
        assert "本步工具结果总量预算已用完" in refused["error"]
    assert events[4]["ok"] is False
    assert "本次会话没有读过" in events[4]["error"]
    assert session.accessed_blocks == set()
    assert session.log.accessed_blocks() == set()
    assistant = next(message for message in reversed(state.messages) if message.get("tool_calls"))
    assert [call["id"] for call in assistant["tool_calls"]] == [event["message"]["tool_call_id"] for event in events]
    _assert_complete_messages(state.messages)
    assert state.stop_reason == "max_steps" and state.answer is None
    path = tmp_path / "bounded-step.jsonl"
    session.save(path)
    restored = sessions.restore(path)
    assert restored.accessed_blocks == set()
    assert restored.messages == session.messages
    assert restored.reference({"page": 1})["historically_returned"] is False
    assert restored.reference({"page": 2})["historically_returned"] is False


def test_submit_answer_executes_after_read_budget_is_exhausted(sessions, bert_store):
    first_result, _ = ToolRegistry(bert_store).run("read_page", {"page_start": 1})
    assert first_result.ok
    budget = ContextBudget(step_tool_tokens=math.ceil((len(first_result.to_json()) + 100) / 3))
    session = sessions([_reply(
        _call("read_page", page_start=1),
        _call("read_page", page_start=2),
        _submit("submitted despite exhausted read budget", page=1),
    )], budget=budget)
    state = session.ask("read and submit", max_steps=1)
    first, rejected, submitted = _tools(session)
    assert first["ok"] is True
    assert rejected["ok"] is False and "首个页单元" in rejected["error"]
    assert submitted["ok"] is True and submitted["returned_blocks"] == []
    assert state.stop_reason == "submitted"
    assert state.answer == "submitted despite exhausted read budget"


def test_search_result_over_remaining_budget_is_rejected_after_execution(sessions):
    session = sessions([_reply(_call("search", query="bert", k=10))],
                       budget=ContextBudget(window_tokens=None, step_tool_tokens=1))
    state = session.ask("search", max_steps=1)
    event = _tools(session, "search")[0]
    assert event["ok"] is False and event["returned_blocks"] == []
    assert "检索结果超过本步剩余预算" in event["error"]
    assert state.stop_reason == "max_steps"
    assert session.accessed_blocks == set()


@pytest.mark.parametrize("remaining", [5000, 120000])
def test_execute_passes_remaining_allowance_without_tool_caps(sessions, monkeypatch, remaining):
    session = sessions()
    ctx = RunToolState(accessed_blocks=session.accessed_blocks)
    captured = []
    run = session.registry.run

    def capture(name, args, call_ctx=None, limits=None):
        captured.append((call_ctx, limits))
        return run(name, args, call_ctx, limits)

    monkeypatch.setattr(session.registry, "run", capture)
    execution = StepToolBudget(char_budget=remaining + 700, used_chars=700)
    result, blocks = session.execute(ToolCall("read", "read_page", {"page_start": 1}), ctx, execution)
    assert result.ok and blocks
    assert captured == [(ctx, ToolLimits(read_chars_limit=remaining, whole_doc_chars_limit=remaining))]


def test_step_tool_budget_is_fresh_per_step_and_shared_by_tool_group(sessions, monkeypatch):
    session = sessions([
        _reply(_call("read_page", page_start=1), _call("search", query="bert")),
        _reply(_submit("answer")),
    ])
    contexts = []
    prepare = session.prepare
    execute = session.execute

    def capture_prepare(turn, step, schemas, recorder, execution):
        assert execution == StepToolBudget()
        contexts.append(execution)
        return prepare(turn, step, schemas, recorder, execution)

    def capture_execute(call, ctx, execution):
        assert execution is contexts[-1]
        return execute(call, ctx, execution)

    monkeypatch.setattr(session, "prepare", capture_prepare)
    monkeypatch.setattr(session, "execute", capture_execute)
    state = session.ask("question", max_steps=2)
    events = _tools(session)
    first, second = contexts
    assert state.stop_reason == "submitted"
    assert first is not second
    assert first.used_chars == sum(len(event["message"]["content"]) for event in events[:2])
    assert second.used_chars == len(events[2]["message"]["content"])


def test_second_page_over_budget_does_not_register_unreturned_access(sessions, bert_store):
    first_result, _ = ToolRegistry(bert_store).run("read_page", {"page_start": 1})
    assert first_result.ok
    budget = ContextBudget(step_tool_tokens=math.ceil((len(first_result.to_json()) + 100) / 3))
    session = sessions([_reply(_call("read_page", page_start=1),
                               _call("read_page", page_start=2), _submit(page=2))], budget=budget)
    state = session.ask("two pages", max_steps=1)
    first, second = _tools(session, "read_page")
    assert len(first["message"]["content"]) < budget.step_tool_tokens * budget.chars_per_token
    assert first["ok"] is True
    assert second["ok"] is False and second["returned_blocks"] == []
    assert "首个页单元" in second["error"]
    assert session.accessed_blocks == set(first["returned_blocks"])
    assert session.reference({"page": 2})["historically_returned"] is False
    assert _tools(session, "submit_answer")[0]["ok"] is False
    assert state.answer is None and pending_calls(state.messages) == []


def test_prepare_only_at_complete_groups_and_last_step_forces_submit(sessions):
    session = sessions([
        _reply(_call("read_page", page_start=1), _call("read_page", page_start=2)),
        _reply(_submit("last step answer")),
    ])
    state = session.ask("question", max_steps=2)
    assert state.stop_reason == "submitted"
    first, last = session.llm.requests
    assert "tool_choice" not in first
    assert last["tool_choice"] == {"type": "function", "function": {"name": "submit_answer"}}
    assert first["max_tokens"] == last["max_tokens"] == session.budget.output_tokens
    assert first["tools"] == last["tools"] == ToolRegistry(session.store).schemas()
    assert [message["tool_call_id"] for message in last["messages"] if message["role"] == "tool"] == [
        event["message"]["tool_call_id"] for event in _tools(session, "read_page")]
    assert "最后一步" in last["messages"][-1]["content"]
    llm_events = [event for event in session.log.events if event["event"] == "llm"]
    assert [event["step"] for event in llm_events] == [1, 2]
    assert all(input_messages(session.log.events, event) == call for event, call in zip(llm_events, session.llm.calls))


@pytest.mark.parametrize("n_outline_calls", [1, 3])
def test_protocol_appends_do_not_add_projection_replays(sessions, monkeypatch, n_outline_calls):
    session = sessions([
        _reply(_call("read_page", page_start=1),
               *[_call("get_outline") for _ in range(n_outline_calls)]),
        _reply(_submit()),
    ])
    project_messages = session.log.messages
    projection_count = 0

    def counted_messages():
        nonlocal projection_count
        projection_count += 1
        return project_messages()

    monkeypatch.setattr(session.log, "messages", counted_messages)
    state = session.ask("question", max_steps=2)
    assert state.stop_reason == "submitted"
    assert len(_tools(session, "get_outline")) == n_outline_calls
    # 修复检查、初始状态、两次 prepare 和最终 finally 各取一次，与追加的工具消息数无关。
    assert projection_count == 5
    assert state.messages == project_messages()


def test_no_tool_stop_returns_latest_projection(sessions):
    session = sessions([{"content": "first"}, {"content": "second"}])
    state = session.ask("question", max_steps=5)
    assert state.stop_reason == "no_tool_calls"
    assert state.nudges == 2
    assert [message["role"] for message in state.messages[-3:]] == ["assistant", "user", "assistant"]
    assert state.messages[-2]["content"] == NUDGE_NO_TOOL
    assert state.messages == session.messages


def test_step_exception_still_aligns_projection(sessions, monkeypatch):
    session = sessions([_reply(_call("get_outline"), _call("get_outline"))])
    recorder = _begin(session, 1, "question")
    state = AgentState(question="question", messages=session.messages)
    execute = session.execute
    call_count = 0

    def fail_second(call, ctx, execution):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("interrupted inside tool group")
        return execute(call, ctx, execution)

    monkeypatch.setattr(session, "execute", fail_second)
    with pytest.raises(RuntimeError, match="interrupted inside tool group"):
        run_session(session, state, recorder, max_steps=5)
    assert len(_tools(session, "get_outline")) == 1
    assert len(pending_calls(state.messages)) == 1
    assert state.messages == session.messages


def test_ask_exception_records_end_and_repairs_pending_before_next_question(sessions, monkeypatch):
    session = sessions([
        _reply(_call("get_outline"), _call("get_outline")),
        {"content": "next one"},
        {"content": "next two"},
    ])
    execute = session.execute
    call_count = 0

    def fail_second(call, ctx, execution):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("interrupted inside tool group")
        return execute(call, ctx, execution)

    monkeypatch.setattr(session, "execute", fail_second)
    with pytest.raises(RuntimeError, match="interrupted inside tool group"):
        session.ask("first question", max_steps=5)

    error = next(event for event in session.log.events if event["event"] == "error")
    run_end = session.log.events[-1]
    assert error["step"] == 1
    assert error["message"] == "RuntimeError: interrupted inside tool group"
    assert run_end["event"] == "run_end" and run_end["run_id"] == error["run_id"]
    assert run_end["step"] == 1 and run_end["stop_reason"] == "error"
    assert len(_tools(session, "get_outline", turn=1)) == 1
    assert len(pending_calls(session.messages)) == 1

    monkeypatch.setattr(session, "execute", execute)
    state = session.ask("next question", max_steps=5)
    repairs = _tools(session, "get_outline", turn=1)
    assert state.stop_reason == "no_tool_calls"
    assert len(repairs) == 2 and repairs[-1]["ok"] is False
    assert "上次执行中断" in repairs[-1]["error"]
    assert pending_calls(state.messages) == []


@pytest.mark.parametrize("keep_k", [2, 5], ids=["latest-group", "recent-includes-prior-group"])
def test_clear_policy_keeps_unfinished_reads_recent_k_and_entire_latest_group(sessions, keep_k):
    session = sessions()
    old = _begin(session, 1)
    old_events = _seed_group(session, old, 1,
                             _call("read_page", page_start=1, page_end=2),
                             _call("search", query="bert", k=10))
    accepted = _seed_group(session, old, 2, _submit("accepted answer"))[0]
    old.run_end(2, "submitted")
    current = _begin(session, 2, "unfinished synthesis")
    read, search, error = _seed_group(session, current, 1,
                                     _call("read_page", page_start=3),
                                     _call("search", query="bert", k=10),
                                     _call("read_page", page_start=999))
    latest = _seed_group(session, current, 2,
                          _call("read_page", page_start=4),
                          _call("search", query="bert", k=10),
                          _call("read_page", page_start=5))
    original = copy.deepcopy(session.log.events)
    ledger = set(session.accessed_blocks)
    items = session.log.project()
    candidates = old_events + ([search] if keep_k == 2 else [])
    replacements = {str(event["seq"]): session.context._stub(
        next(item for item in items if item["seq"] == event["seq"])) for event in candidates}
    hypothetical = copy.deepcopy(session.messages)
    for item, message in zip(items, hypothetical):
        if str(item["seq"]) in replacements:
            message["content"] = replacements[str(item["seq"])]
    schemas = ToolRegistry(session.store).schemas()
    before = session.meter.estimate(session.messages, schemas)["estimated_prompt_tokens"]
    after = session.meter.estimate(hypothetical, schemas)["estimated_prompt_tokens"]
    assert after < before
    budget = ContextBudget(window_tokens=math.ceil((before + after) / 2 / 0.8),
                           output_tokens=128, headroom_tokens=0, low_ratio=0.4,
                           keep_k=keep_k, clear_target_tokens=1)
    _set_budget(session, budget)
    assert after < budget.high_water <= before
    messages = session.prepare(2, 3, schemas, current, StepToolBudget())
    clears = [event for event in session.log.events if event["event"] == "clear"]
    assert len(clears) == 1
    assert set(clears[0]["replacements"]) == set(replacements)
    assert not any(event["event"] == "compact" for event in session.log.events)
    projected = {item["seq"]: item for item in session.log.project()}
    for event in candidates:
        assert json.loads(projected[event["seq"]]["message"]["content"])["data"]["cleared"] is True
        assert projected[event["seq"]]["returned_blocks"] == []
    protected_events = [read, error, accepted, *latest] + ([search] if keep_k == 5 else [])
    for protected in protected_events:
        assert projected[protected["seq"]]["message"] == protected["message"]
        assert projected[protected["seq"]]["returned_blocks"] == protected["returned_blocks"]
    assert session.log.events[:len(original)] == original
    assert session.accessed_blocks == ledger == session.log.accessed_blocks()
    assert pending_calls(messages) == []
    assert session.llm.calls == []


def test_summary_validates_anchors_drops_bad_quotes_and_never_clears_unfinished_bulk(sessions):
    session = _compaction_session(sessions, {"content": "placeholder"})
    reads = _tools(session, "read_page")
    block_id = reads[0]["returned_blocks"][0]
    block = session.store.block(block_id)
    quote = block["text"].strip()[:60]
    unread = session.store.read_pages(6, 6)[0]["blocks"][0]["block_id"]
    raw = _summary([
        {"claim": "valid exact anchor", "page": 1, "block_id": block_id, "quote": quote},
        {"claim": "valid pointer, invalid quote", "page": 1, "block_id": block_id, "quote": "invented nonexistent quotation"},
        {"claim": "valid page-only pointer", "page": 2},
        {"claim": "missing block", "page": 1, "block_id": "missing"},
        {"claim": "wrong page", "page": 2, "block_id": block_id},
        {"claim": "unread existing block", "page": 6, "block_id": unread},
        {"claim": "unread page", "page": 6},
        {"claim": "bool page", "page": True},
        "not a finding", {"claim": 42, "page": 1},
    ])
    session.llm.script[0] = {"content": stable_json(raw)}
    original = copy.deepcopy(session.log.events)
    ledger = set(session.accessed_blocks)
    state = session.ask("continue the task", max_steps=2)
    assert state.stop_reason == "submitted" and state.answer == "continued answer"
    assert session.log.events[:len(original)] == original
    assert not any(event["event"] == "clear" for event in session.log.events)
    compacts = [event for event in session.log.events if event["event"] == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["validation"] == {"dropped_findings": 7, "dropped_quotes": 1}
    data = _summary_data(session)
    findings = data["summary"]["findings"]
    assert findings == [
        {"claim": "valid exact anchor", "page": 1, "block_id": block_id, "quote": quote},
        {"claim": "valid pointer, invalid quote", "page": 1, "block_id": block_id},
        {"claim": "valid page-only pointer", "page": 2, "block_id": ""},
    ]
    assert set(data["summary"]) == {"goal", "open_questions", "findings", "progress", "next_steps", "failed_approaches"}
    assert data["facts"]["historical_returned_pages"] == "1-4"
    assert session.accessed_blocks == ledger == session.log.accessed_blocks()
    assert session.reference({"page": 1, "block_id": block_id})["evidence_status"] == "summary"
    history_block = reads[2]["returned_blocks"][0]
    assert session.reference({"page": 3, "block_id": history_block})["evidence_status"] == "history_only"
    assert session.reference({"page": 6, "block_id": unread})["evidence_status"] == "unread"
    assert all(not item["returned_blocks"] for item in session.log.project())
    summary_request, agent_request = session.llm.requests
    schemas = ToolRegistry(session.store).schemas()
    assert summary_request["tools"] == agent_request["tools"] == schemas
    assert summary_request["tool_choice"] == "none"
    assert summary_request["max_tokens"] == session.budget.summary_tokens
    assert summary_request["messages"][0:2] == session.messages[0:2]
    dropped = set(compacts[0]["drop_ids"])
    summarized_reads = [event for event in reads if event["seq"] in dropped]
    retained_reads = [event for event in reads if event["seq"] not in dropped]
    assert summarized_reads
    assert all(event["message"] in summary_request["messages"] for event in summarized_reads)
    assert all(event["message"] not in summary_request["messages"] for event in retained_reads)
    assert summary_request["messages"][-2]["content"] == "continue the task"
    assert "下标" not in summary_request["messages"][-1]["content"]
    assert "history_summary" in agent_request["messages"][2]["content"]
    assert agent_request["messages"][-1]["content"] == "continue the task"
    assert session.meter.estimate(agent_request["messages"], schemas)["estimated_prompt_tokens"] <= session.budget.low_water
    llm_events = [event for event in session.log.events if event["event"] == "llm"]
    assert [event["purpose"] for event in llm_events] == ["compaction", "agent"]
    assert llm_events[0]["message_seqs"]
    assert "message_seqs" not in llm_events[1]
    for event, actual in zip(llm_events, session.llm.calls):
        assert input_messages(session.log.events, event) == actual


def test_summary_preserves_completed_answer_facts_and_restore_does_not_regenerate(sessions, tmp_path):
    session = _compaction_session(sessions, {"content": stable_json(_summary())}, completed=True)
    expected_answers = session.answers()
    assert len(expected_answers) == 1
    recorder = _begin(session, 2, "continue the task")
    session.context.compact(2, 1, ToolRegistry(session.store).schemas(), recorder)
    recorder.run_end(1, "max_steps")
    data = _summary_data(session)
    assert data["facts"]["completed_answers"] == expected_answers
    assert session.answers() == expected_answers
    projection = session.messages
    ledger = set(session.accessed_blocks)
    path = tmp_path / "compacted.jsonl"
    session.save(path)
    before = path.read_bytes()
    restored = sessions.restore(path)
    assert restored.messages == projection
    assert restored.log.events == session.log.events
    assert restored.accessed_blocks == ledger
    assert restored.answers() == expected_answers
    assert restored.llm.calls == []
    assert path.read_bytes() == before
    assert restored.reference(expected_answers[0]["citations"][0])["evidence_status"] == "summary"
    compaction_llm = next(event for event in restored.log.events if event["event"] == "llm")
    assert input_messages(restored.log.events, compaction_llm) == session.llm.calls[0]


_INVALID_SUMMARIES = [
    pytest.param({"content": "{not json"}, id="malformed-json"),
    pytest.param({"content": "[]"}, id="not-object"),
    pytest.param({"content": stable_json({**_summary(), "findings": "wrong"})}, id="findings-type"),
    pytest.param({"content": stable_json({**_summary(), "goal": 3})}, id="goal-type"),
    pytest.param({"content": stable_json({**_summary(), "progress": []})}, id="progress-type"),
    pytest.param({"content": stable_json({**_summary(), "open_questions": [3]})}, id="question-type"),
    pytest.param({"content": stable_json({**_summary(), "next_steps": "wrong"})}, id="next-steps-type"),
    pytest.param({"content": stable_json({**_summary(), "failed_approaches": [None]})}, id="failed-approaches-type"),
    pytest.param({"content": stable_json(_summary()), "finish_reason": "length"}, id="truncated"),
    pytest.param(_reply(_call("read_page", page_start=6)), id="summary-tool-call"),
]


@pytest.mark.parametrize("response", _INVALID_SUMMARIES)
def test_invalid_summary_stops_once_without_replacing_original_log(sessions, response):
    session = _compaction_session(sessions, response)
    original = copy.deepcopy(session.log.events)
    old_messages = session.messages
    ledger = set(session.accessed_blocks)
    state = session.ask("continue the task", max_steps=5)
    assert state.stop_reason == "compaction_failed"
    assert state.answer is None and state.citations == []
    assert state.step == 1
    assert len(session.llm.calls) == 1
    assert session.llm.requests[0]["tool_choice"] == "none"
    assert len(session.llm.script) == 1, "must not call the agent or retry a failed summary"
    assert session.log.events[:len(original)] == original
    assert session.messages[:len(old_messages)] == old_messages
    assert session.accessed_blocks == ledger == session.log.accessed_blocks()
    assert not any(event["event"] in {"clear", "compact"} for event in session.log.events)
    assert len(_tools(session)) == 4, "summary tool calls must not execute"
    assert session.log.events[-1]["event"] == "run_end"
    assert session.log.events[-1]["stop_reason"] == "compaction_failed"
    _assert_complete_messages(state.messages)
    event = next(event for event in session.log.events if event["event"] == "llm")
    assert input_messages(session.log.events, event) == session.llm.calls[0]


def test_oversized_well_formed_summary_stops_without_replacing_history(sessions):
    raw = {**_summary(), "goal": "too large " * 20000}
    session = _compaction_session(sessions, {"content": stable_json(raw)})
    original = copy.deepcopy(session.log.events)
    projection = session.messages
    state = session.ask("continue the task", max_steps=5)
    assert state.stop_reason == "context_limit" and state.answer is None
    assert len(session.llm.calls) == 1
    assert session.log.events[:len(original)] == original
    assert session.messages[:len(projection)] == projection
    assert not any(event["event"] == "compact" for event in session.log.events)
    errors = [event for event in session.log.events if event["event"] == "error"]
    assert len(errors) == 1 and "未降到目标预算" in errors[0]["message"]


def test_protected_question_workset_context_limit_does_not_cycle(sessions):
    budget = ContextBudget(window_tokens=10000, output_tokens=128, headroom_tokens=0)
    session = sessions([_reply(_submit())], budget=budget)
    pins = session.messages
    state = session.ask("protected current question " * 3000, max_steps=5)
    assert state.stop_reason == "context_limit" and state.step == 1
    assert state.answer is None
    assert session.llm.calls == [] and len(session.llm.script) == 1
    assert session.messages[:2] == pins
    assert session.accessed_blocks == set()
    assert not any(event["event"] in {"clear", "compact"} for event in session.log.events)
    assert session.log.events[-1]["stop_reason"] == "context_limit"
    _assert_complete_messages(state.messages)


def test_latest_complete_group_cannot_be_partially_discarded_to_fit(sessions):
    session = sessions()
    old = _begin(session, 1)
    _seed_group(session, old, 1, _call("get_outline"))
    old.run_end(1, "max_steps")
    current = _begin(session, 2, "protected task")
    latest = _seed_group(session, current, 1,
                          *[_call("read_page", page_start=page) for page in range(1, 5)])
    _set_budget(session, ContextBudget(window_tokens=10000, output_tokens=128,
                                      headroom_tokens=0, keep_k=0))
    original = copy.deepcopy(session.log.events)
    with pytest.raises(ContextOverflow, match="保护工作集过大"):
        session.prepare(2, 2, ToolRegistry(session.store).schemas(), current, StepToolBudget())
    assert session.log.events == original
    assert session.llm.calls == []
    projected = {item["seq"]: item for item in session.log.project()}
    for event in latest:
        assert projected[event["seq"]]["message"] == event["message"]
        assert projected[event["seq"]]["returned_blocks"] == event["returned_blocks"]
    assert pending_calls(session.messages) == []


def test_prepare_rejects_incomplete_boundary_without_clear_or_compaction(sessions):
    session = sessions()
    recorder = _begin(session, 1)
    recorder.message(1, LLMResponse(content="", tool_calls=[ToolCall("pending", "read_page", {"page_start": 1})]).assistant_message())
    original = copy.deepcopy(session.log.events)
    with pytest.raises(ValueError, match="未回填"):
        session.prepare(1, 2, ToolRegistry(session.store).schemas(), recorder, StepToolBudget())
    assert session.log.events == original
    assert session.accessed_blocks == set() and session.llm.calls == []


def test_summary_pointer_itself_never_grants_historical_read_access(sessions):
    session = sessions([_reply(_submit(page=6))])
    fake = {"role": "user", "content": "<history_summary>\n" + stable_json({
        "summary": _summary([{"claim": "untrusted pointer", "page": 6}]),
        "facts": {"completed_answers": []}}) + "\n</history_summary>"}
    session.log.append({"event": "compact", "drop_ids": [
        item["seq"] for item in session.log.project() if not item["pin"]], "summary_message": fake})
    reference = session.reference({"page": 6})
    assert reference["evidence_status"] == "summary"
    assert reference["historically_returned"] is False
    state = session.ask("cite the summary pointer", max_steps=1)
    assert state.answer is None and state.stop_reason == "max_steps"
    assert _tools(session, "submit_answer")[0]["ok"] is False
    assert "本次会话没有读过" in _tools(session, "submit_answer")[0]["error"]
    assert session.accessed_blocks == set()
    validated, report = session.context.validate_summary(_summary([{"claim": "pointer", "page": 6}]))
    assert validated["findings"] == [] and report["dropped_findings"] == 1


def test_subscribe_unsubscribe_and_reference_bbox_quote_states(sessions):
    session = sessions([_reply(_call("read_page", page_start=1), _submit())])
    observed = []

    def listener(event):
        observed.append(copy.deepcopy(event))
        event["event"] = "listener mutation"
        if "message" in event:
            event["message"]["content"] = "listener mutation"

    before = len(session.log.events)
    unsubscribe = session.subscribe(listener)
    state = session.ask("question", max_steps=1)
    assert state.stop_reason == "submitted"
    assert observed == session.log.events[before:]
    assert [event["seq"] for event in observed] == list(range(before + 1, len(session.log.events) + 1))
    assert observed[0]["event"] == "run_start" and observed[-1]["event"] == "run_end"
    assert sum(event["event"] == "llm" for event in observed) == 1
    assert sum(event["event"] == "tool" for event in observed) == 2
    unsubscribe()
    session.log.append({"event": "message", "message": {"role": "user", "content": "not observed"}})
    assert observed[-1]["event"] == "run_end" and len(observed) == len(session.log.events) - before - 1
    read = _tools(session, "read_page")[0]
    block_id = next(block_id for block_id in read["returned_blocks"] if session.store.block(block_id)["bbox"])
    block = session.store.block(block_id)
    quote = block["text"].strip()[:60]
    citation = {"page": 1, "block_id": block_id, "quote": quote}
    reference = session.reference(citation, turn=1)
    assert reference == {"turn": 1, "doc_id": session.store.doc_id, "page": 1,
                         "block_id": block_id, "quote": quote, "text": block["text"],
                         "bbox": block["bbox"], "historically_returned": True,
                         "evidence_status": "live", "quote_matches": True}
    assert session.reference({**citation, "quote": "fabricated quotation"})["quote_matches"] is False
    assert session.reference({"page": 1, "block_id": block_id})["quote_matches"] is None
    assert session.reference({"page": 1})["bbox"] is None
    assert session.reference({"page": 1})["text"] == session.store.page_text(1)
    assert "bbox" not in read["message"]["content"]
    _clear(session, read)
    cleared = session.reference(citation)
    assert cleared["evidence_status"] == "history_only"
    assert cleared["bbox"] == block["bbox"] and cleared["quote_matches"] is True
    assert cleared["historically_returned"] is True
    assert session.reference({"page": 2})["evidence_status"] == "unread"
    for invalid in ({"page": 0}, {"page": True}, {"page": session.store.n_pages + 1},
                    {"page": 1, "block_id": "missing"}, {"page": 2, "block_id": block_id}):
        with pytest.raises(ValueError):
            session.reference(invalid)


@pytest.mark.parametrize("question,max_steps", [(" ", 1), ("q", -1), ("q", True), ("q", 1.5)])
def test_invalid_ask_does_not_append_events(sessions, question, max_steps):
    session = sessions()
    original = copy.deepcopy(session.log.events)
    with pytest.raises(ValueError):
        session.ask(question, max_steps=max_steps)
    assert session.log.events == original
    assert session.llm.calls == []


def test_compact_rejects_projection_without_question_marker(sessions):
    session = sessions([{"content": json.dumps(_summary())}], budget=ContextBudget(
        window_tokens=30000, output_tokens=128, headroom_tokens=0, keep_k=0, summary_tokens=256))
    recorder = SessionRunRecorder(session.log, 1)
    recorder.run_start("unmarked question", session.store.doc_id, session.llm.model,
                       [schema["function"]["name"] for schema in ToolRegistry(session.store).schemas()])
    recorder.message(0, {"role": "user", "content": "unmarked question"})
    for page in range(1, 5):
        _seed_group(session, recorder, page, _call("read_page", page_start=page))
    recorder.message(4, {"role": "user", "content": NUDGE_NO_TOOL})
    original = copy.deepcopy(session.log.events)

    with pytest.raises(CompactionError, match="question"):
        session.context.compact(1, 5, ToolRegistry(session.store).schemas(), recorder)
    assert session.log.events == original
    assert session.llm.calls == []


def test_compact_inside_one_unfinished_turn_and_compact_again(sessions):
    response = {"content": json.dumps(_summary([{"claim": "finding", "page": 1}]))}
    session = sessions([response, response], budget=ContextBudget(
        window_tokens=30000, output_tokens=128, headroom_tokens=0, keep_k=0, summary_tokens=256))
    recorder = _begin(session, 1, "complete the same task")
    question_seq = session.log.events[-1]["seq"]
    for page in range(1, 5):
        _seed_group(session, recorder, page, _call("read_page", page_start=page))
    last_group = [item for item in session.log.project() if item["turn"] == 1 and item["step"] == 4]
    ledger = set(session.accessed_blocks)
    schemas = ToolRegistry(session.store).schemas()
    session.context.compact(1, 5, schemas, recorder)
    first = next(event for event in session.log.events if event["event"] == "compact")
    summary_request = session.llm.requests[0]["messages"]
    assert all(item["message"] not in summary_request for item in last_group)
    assert all(event["message"] in summary_request for event in _tools(session, "read_page")
               if event["seq"] in first["drop_ids"])
    assert "下标" not in summary_request[-1]["content"]
    assert question_seq not in first["drop_ids"]
    assert all(item["seq"] not in first["drop_ids"] for item in last_group)
    assert any(message.get("content") == "complete the same task" for message in session.messages)
    assert session.reference({"page": 1})["evidence_status"] == "summary"
    assert session.reference({"page": 4})["evidence_status"] == "live"
    projected = session.log.project()
    assert next(item for item in projected if item["seq"] == first["seq"])["step"] == 5
    protected = session.context._protected(projected, 1)
    assert first["seq"] not in protected
    assert {item["seq"] for item in last_group} <= protected
    session.context.compact(1, 6, schemas, recorder)
    second = [event for event in session.log.events if event["event"] == "compact"][-1]
    assert next(item for item in session.log.project() if item["seq"] == second["seq"])["step"] == 6
    assert first["seq"] in second["drop_ids"]
    assert max(second["drop_ids"]) > last_group[-1]["seq"]
    assert "through_seq" not in second
    assert all(item["seq"] not in second["drop_ids"] for item in last_group)
    assert session.reference({"page": 4})["evidence_status"] == "live"
    assert session.accessed_blocks == ledger
    _assert_complete_messages(session.messages)


def test_recompaction_after_agent_group_drops_old_summary_and_previous_group(sessions):
    response = {"content": json.dumps(_summary([{"claim": "finding", "page": 1}]))}
    session = sessions([response, response], budget=ContextBudget(
        window_tokens=30000, output_tokens=128, headroom_tokens=0, keep_k=0, summary_tokens=256))
    recorder = _begin(session, 1, "complete the same task")
    for page in range(1, 5):
        _seed_group(session, recorder, page, _call("read_page", page_start=page))
    previous_group = [item for item in session.log.project()
                      if item["turn"] == 1 and item["step"] == 4]
    previous_ids = {item["seq"] for item in previous_group}
    schemas = ToolRegistry(session.store).schemas()

    session.context.compact(1, 5, schemas, recorder)
    first = next(event for event in session.log.events if event["event"] == "compact")
    _seed_group(session, recorder, 5, _call("read_page", page_start=5))

    projected = session.log.project()
    latest_group = [item for item in projected if item["turn"] == 1 and item["step"] == 5
                    and item["name"] != "summary"]
    latest_ids = {item["seq"] for item in latest_group}
    assert [item["message"]["role"] for item in latest_group] == ["assistant", "tool"]
    protected = session.context._protected(projected, 1)
    assert latest_ids <= protected
    assert previous_ids.isdisjoint(protected)
    assert first["seq"] not in protected

    session.context.compact(1, 6, schemas, recorder)
    second = [event for event in session.log.events if event["event"] == "compact"][-1]
    dropped = set(second["drop_ids"])
    assert first["seq"] in dropped
    assert previous_ids <= dropped
    assert latest_ids.isdisjoint(dropped)
    projected_ids = {item["seq"] for item in session.log.project()}
    assert first["seq"] not in projected_ids
    assert previous_ids.isdisjoint(projected_ids)
    assert latest_ids <= projected_ids
    _assert_complete_messages(session.messages)


def test_recompaction_does_not_duplicate_retained_completed_answer(sessions):
    response = {"content": json.dumps(_summary([{"claim": "finding", "page": 1}]))}
    session = sessions([response, response], budget=ContextBudget(
        window_tokens=30000, output_tokens=128, headroom_tokens=0, keep_k=0, summary_tokens=256))
    first = _begin(session, 1, "question one")
    _seed_group(session, first, 1, _call("read_page", page_start=1), _submit("answer one"))
    first.run_end(1, "submitted")
    second = _begin(session, 2, "question two")
    events = _seed_group(session, second, 1, _call("read_page", page_start=2), _submit("answer two", page=2))
    session.context.compact(2, 2, ToolRegistry(session.store).schemas(), second)
    second.run_end(2, "submitted")
    third = _begin(session, 3, "question three")
    _set_budget(session, ContextBudget(window_tokens=30000, output_tokens=128, headroom_tokens=0,
                                      keep_k=1, summary_tokens=256))
    session.context.compact(3, 1, ToolRegistry(session.store).schemas(), third)
    facts = _summary_data(session)["facts"]["completed_answers"]
    assert [answer["answer"] for answer in facts] == ["answer one"]
    retained = next(item for item in session.log.project() if item["seq"] == events[-1]["seq"])
    assert retained["message"] == events[-1]["message"]
    assert _payload(events[-1])["data"]["answer"] == "answer two"
    _assert_complete_messages(session.messages)


def test_summary_options_are_isolated_from_agent_calls(sessions):
    body = {"thinking": {"type": "disabled"}}
    session = sessions([
        {"content": json.dumps(_summary([{"claim": "finding", "page": 1}]))},
        _reply(_submit("continued answer")),
    ], budget=ContextBudget(window_tokens=30000, output_tokens=128, headroom_tokens=0,
                            keep_k=0, summary_tokens=256, summary_extra_body=body))
    recorder = _begin(session, 1)
    for page in range(1, 5):
        _seed_group(session, recorder, page, _call("read_page", page_start=page))
    schemas = ToolRegistry(session.store).schemas()
    session.context.compact(1, 5, schemas, recorder)
    assert session.llm.requests[0]["extra_body"] == body
    assert session.llm.requests[0]["tool_choice"] == "none"
    state = session.ask("continue", max_steps=1)
    assert state.stop_reason == "submitted"
    assert "extra_body" not in session.llm.requests[-1]


def test_live_read_dedup_normalizes_json_string_arguments(sessions):
    session = sessions([
        {"tool_calls": [{"name": "read_page", "arguments": '{"page_start":1}'}]},
        _reply(_call("read_page", page_start=1)), _reply(_submit("answer")),
    ])
    state = session.ask("question", max_steps=3)
    assert state.stop_reason == "submitted"
    reads = _tools(session, "read_page")
    assert reads[0]["returned_blocks"]
    assert _payload(reads[1])["data"]["reused"] is True
    assert reads[1]["returned_blocks"] == []


def test_missing_index_is_rejected_without_creating_empty_database(sessions, tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="索引文件不存在"):
        Session.open(missing, RecordingMock([]))
    assert not missing.exists()
    session = sessions()
    events = copy.deepcopy(session.log.events)
    events[0]["db_path"] = str(missing)
    path = tmp_path / "session.jsonl"
    EventLog(events=events).save(path)
    with pytest.raises(ValueError, match="索引文件不存在"):
        Session.load(path, RecordingMock([]))
    assert not missing.exists()


def test_preloaded_outline_does_not_accept_non_object_arguments(sessions):
    session = sessions([{"tool_calls": [{"name": "get_outline", "arguments": "[]"}]}])
    session.ask("question", max_steps=1)
    event = _tools(session, "get_outline")[0]
    assert event["ok"] is False
    assert "参数必须是对象" in event["error"]


def test_final_options_only_apply_to_last_step(sessions):
    body = {"thinking": {"type": "disabled"}}
    session = sessions([
        _reply(_call("read_page", page_start=1)), _reply(_submit("answer")),
    ], budget=ContextBudget(final_extra_body=body))
    state = session.ask("question", max_steps=2)
    assert state.stop_reason == "submitted"
    assert "extra_body" not in session.llm.requests[0]
    assert session.llm.requests[-1]["extra_body"] == body
    assert session.llm.requests[-1]["tool_choice"]["function"]["name"] == "submit_answer"


def test_budget_override_survives_another_restore(sessions, tmp_path):
    path = tmp_path / "session.jsonl"
    original = sessions(path=path)
    before = original.messages
    override = ContextBudget(window_tokens=30000, summary_extra_body={"thinking": {"type": "disabled"}})
    restored = sessions.restore(path, budget=override)
    assert restored.budget == override
    assert restored.messages == before
    assert restored.log.events[-1]["event"] == "configuration"
    restored.save(path)
    again = sessions.restore(path)
    assert again.budget == override
    assert again.messages == before


def test_restore_rejects_model_change_without_explicit_budget(sessions, tmp_path):
    path = tmp_path / "session.jsonl"
    sessions(path=path, llm=RecordingMock([], model="old-model"))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="模型.*不一致.*预算配置"):
        sessions.restore(path, llm=RecordingMock([], model="new-model"))
    assert path.read_bytes() == before


def test_restore_model_change_with_explicit_budget_records_latest_model(sessions, tmp_path):
    path = tmp_path / "session.jsonl"
    original = sessions(path=path, llm=RecordingMock([], model="old-model"))
    restored = sessions.restore(
        path, llm=RecordingMock([], model="new-model"), budget=original.budget)
    assert restored.log.events[-1]["event"] == "configuration"
    assert restored.log.events[-1]["model"] == "new-model"
    again = sessions.restore(path, llm=RecordingMock([], model="new-model"))
    assert again.budget == original.budget


def test_zero_step_ask_has_fresh_state_and_no_model_call(sessions):
    session = sessions()
    state = session.ask("question", max_steps=0)
    assert state.step == 0 and state.stop_reason == "max_steps"
    assert state.answer is None and state.citations == []
    assert session.llm.calls == []
    assert session.log.events[-1]["stop_reason"] == "max_steps"
    assert session.messages[-1] == {"role": "user", "content": "question"}


@pytest.mark.parametrize("command", ["start", "resume"])
@pytest.mark.parametrize("question", [None, "继续完成之前的任务"])
def test_question_option_controls_session_interaction(monkeypatch, tmp_path, command, question):
    class FakeSession:
        def __init__(self):
            self.log = SimpleNamespace(path="session.jsonl")
            self.questions = []
            self.closed = False

        def ask(self, question, max_steps):
            self.questions.append((question, max_steps))
            return AgentState(question=question, stop_reason="max_steps")

        def close(self):
            self.closed = True

    session = FakeSession()
    created = {}

    def open_session(_db, llm, _path, _budget):
        created["llm"] = llm
        return session

    def load_session(_path, llm, _budget):
        created["llm"] = llm
        return session

    def read_input(_prompt):
        if question is not None:
            pytest.fail("提供 --question 后不应进入交互输入")
        return "/exit"

    pdf = tmp_path / "paper.pdf"
    pdf.touch()
    target = str(pdf) if command == "start" else "restored.jsonl"
    argv = [command, target, "--mock"]
    if question is not None:
        argv += ["--question", question]
    monkeypatch.setattr(cli, "ensure_index", lambda _pdf: "index.db")
    monkeypatch.setattr(cli.Session, "open", open_session)
    monkeypatch.setattr(cli.Session, "load", load_session)
    monkeypatch.setattr(cli.console, "input", read_input)
    cli.main(argv)
    expected = [] if question is None else [(question, cli.agent.MAX_STEPS)]
    assert session.questions == expected
    assert created["llm"].calls == []
    assert session.closed


@pytest.mark.parametrize("failure_stage", ["announce", "ask"])
def test_cli_closes_session_when_run_fails(monkeypatch, failure_stage):
    session = SimpleNamespace(log=SimpleNamespace(path="session.jsonl"), closed=False)

    def close():
        session.closed = True

    def fail_ask(_question, _max_steps):
        raise RuntimeError("boom")

    session.close = close
    session.ask = fail_ask
    monkeypatch.setattr(cli, "ensure_index", lambda _pdf: "index.db")
    monkeypatch.setattr(cli.Session, "open", lambda *args: session)
    if failure_stage == "announce":
        def fail_print(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(cli.console, "print", fail_print)

    with pytest.raises(RuntimeError, match="boom"):
        cli.cmd_ask(Path("paper.pdf"), "question", 1, None, True)
    assert session.closed


def test_start_forwards_session_options(monkeypatch, tmp_path):
    captured = {}

    def capture(pdf, question, max_steps, session_path, mock, context_config, resume=None):
        captured.update(locals())

    pdf = tmp_path / "paper.pdf"
    pdf.touch()
    monkeypatch.setattr(cli, "cmd_ask", capture)
    cli.main(["start", str(pdf), "--question", "问题", "--session", "custom.jsonl",
              "--max-steps", "3", "--context-config", "models.json", "--mock"])
    assert captured["pdf"] == pdf
    assert captured["question"] == "问题"
    assert captured["max_steps"] == 3
    assert str(captured["session_path"]) == "custom.jsonl"
    assert captured["mock"] is True
    assert str(captured["context_config"]) == "models.json"
    assert captured["resume"] is None


@pytest.mark.parametrize("argv", [
    ["resume", "restored.jsonl", "paper.pdf"],
    ["resume", "restored.jsonl", "--question", "继续", "paper.pdf"],
    ["resume", "restored.jsonl", "--chat"],
    ["start", "paper.pdf", "--chat"],
])
def test_cli_rejects_ambiguous_or_removed_arguments(monkeypatch, capsys, argv):
    def unexpected(*args):
        pytest.fail("参数非法时不应初始化会话或模型")

    monkeypatch.setattr(cli, "cmd_ask", unexpected)
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args_text", "exit_code"), [("{}", None), ("{", 2)], ids=["success", "invalid-json"]
)
def test_tool_command_closes_store(monkeypatch, bert_store, closed_stores, args_text, exit_code):
    monkeypatch.setattr(cli, "ensure_index", lambda _pdf: bert_store.db_path)
    monkeypatch.setattr(cli.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli.console, "print_json", lambda *args, **kwargs: None)

    if exit_code is None:
        cli.cmd_tool(Path("paper.pdf"), "get_outline", args_text)
    else:
        with pytest.raises(SystemExit) as exc:
            cli.cmd_tool(Path("paper.pdf"), "get_outline", args_text)
        assert exc.value.code == exit_code
    assert len(closed_stores) == 1


def test_index_and_tool_subcommands_dispatch(monkeypatch, tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.touch()
    calls = []
    monkeypatch.setattr(cli, "cmd_index", lambda pdf, rebuild: calls.append(("index", pdf, rebuild)))
    monkeypatch.setattr(cli, "cmd_tool",
                        lambda pdf, name, args: calls.append(("tool", pdf, name, args)))
    cli.main(["index", str(pdf)])
    cli.main(["index", str(pdf), "--rebuild"])
    cli.main(["tool", str(pdf), "search", "--args", '{"query":"BERT"}'])
    assert calls == [
        ("index", pdf, False),
        ("index", pdf, True),
        ("tool", pdf, "search", '{"query":"BERT"}'),
    ]
