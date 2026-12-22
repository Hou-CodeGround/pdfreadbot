from __future__ import annotations

import copy
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .llm import tool_message


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class EventLog:
    """只增事件日志是事实源；消息、访问账本和历史答案都是派生视图。"""

    def __init__(self, path: Path | None = None, events: list[dict[str, Any]] | None = None):
        self.path = path
        self.events = copy.deepcopy(events or [])
        self.listeners: list[Callable[[dict[str, Any]], None]] = []

    def append(self, event: dict[str, Any]) -> dict[str, Any]:
        """有路径时先落盘并 fsync，再更新内存与通知订阅者；无路径时仅保留内存事件。"""
        record = copy.deepcopy({**event, "seq": len(self.events) + 1})
        if self.path:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(stable_json(record) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        self.events.append(record)
        for listener in self.listeners:
            listener(copy.deepcopy(record))
        return record

    def project(self, through: int | None = None) -> list[dict[str, Any]]:
        """重放消息与投影变更，不重新执行清理、压缩或生成摘要。"""
        items: list[dict[str, Any]] = []
        for event in self.events[:through]:
            if event["event"] in {"message", "tool"} and "message" in event:
                items.append({"seq": event["seq"], "message": copy.deepcopy(event["message"]),
                              "pin": event.get("pin", False), "turn": event.get("turn", 0),
                              "step": event.get("step", 0), "question": event.get("question", False),
                              "name": event.get("name"),
                              "args": event.get("args"), "returned_blocks": event.get("returned_blocks", [])})
            if event["event"] == "clear":
                replacements = event["replacements"]
                for item in items:
                    replacement = replacements.get(str(item["seq"]))
                    if replacement is not None:
                        item["message"]["content"] = replacement
                        item["returned_blocks"] = []
            if event["event"] == "compact":
                pinned = [item for item in items if item["pin"]]
                dropped = set(event["drop_ids"])
                tail = [item for item in items if not item["pin"] and item["seq"] not in dropped]
                items = pinned + [{"seq": event["seq"], "message": copy.deepcopy(event["summary_message"]),
                                   "pin": False, "turn": event.get("turn", 0), "step": event.get("step", 0),
                                   "name": "summary", "args": None, "returned_blocks": []}] + tail
        return items

    def messages(self, through: int | None = None) -> list[dict[str, Any]]:
        """从指定版本的投影中提取消息列表，剥离 seq/pin 等内部元数据。"""
        return [item["message"] for item in self.project(through)]

    def accessed_blocks(self) -> set[str]:
        """从原始成功工具事件重建历史访问，不受清理、摘要和当前可见性影响。"""
        return {block for event in self.events if event["event"] == "tool" and event.get("ok")
                for block in event.get("returned_blocks", [])}

    def completed_answers(self, through: int | None = None) -> list[dict[str, Any]]:
        """从成功提交事件派生历史答案；答案退出当前投影不等于档案被删除。"""
        questions = {e["turn"]: e["question"] for e in self.events if e["event"] == "run_start"}
        answers = []
        for event in self.events[:through]:
            if event["event"] == "tool" and event["name"] == "submit_answer" and event.get("ok"):
                data = json.loads(event["message"]["content"])["data"]
                answers.append({"turn": event["turn"], "event_seq": event["seq"],
                                "question": questions.get(event["turn"], ""),
                                "answer": data["answer"], "citations": data["citations"]})
        return answers

    def save(self, path: Path) -> None:
        """通过独占临时文件与 os.replace 完整保存日志，再切换后续追加路径。"""
        if path.exists() and path.stat().st_size:
            first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            if first.get("session_id") != self.events[0].get("session_id"):
                raise ValueError("目标文件属于另一个会话，不能覆盖")
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            for event in self.events:
                stream.write(stable_json(event) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        self.path = path

    @classmethod
    def load(cls, path: Path) -> EventLog:
        """只接受完整 JSONL、连续序号和受支持版本；不自动修复截断行。"""
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError("会话日志为空")
        events = [json.loads(line) for line in lines]
        if any(not isinstance(e, dict) or e.get("seq") != i for i, e in enumerate(events, 1)):
            raise ValueError("会话日志序号不连续")
        if events[0].get("event") != "session_start" or events[0].get("version") != 1:
            raise ValueError("不支持的会话日志格式")
        return cls(path, events)


class SessionRunRecorder:
    """一次 ask 的会话事件写入器；协议消息与观测事件都只进入 EventLog。"""

    def __init__(self, log: EventLog, turn: int, run_id: str | None = None):
        self.log = log
        self.turn = turn
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.t0 = time.perf_counter()

    def record(self, step: int, event: str, **fields: Any) -> dict[str, Any]:
        return self.log.append({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": self.run_id,
            "step": step,
            "event": event,
            "turn": self.turn,
            **fields,
        })

    def message(self, step: int, message: dict[str, Any], *, pin: bool = False,
                question: bool = False) -> dict[str, Any]:
        fields: dict[str, Any] = {"message": message}
        if pin:
            fields["pin"] = True
        if question:
            fields["question"] = True
        return self.record(step, "message", **fields)

    def run_start(self, question: str, doc_id: str, model: str, tools: list[str]) -> None:
        self.record(0, "run_start", question=question, doc_id=doc_id, model=model, tools=tools)

    def llm(self, step: int, messages: list[dict], response: Any, *,
            context: dict[str, Any] | None = None, purpose: str = "agent",
            extra_messages: list[dict[str, Any]] | None = None,
            request_options: dict[str, Any] | None = None,
            message_seqs: list[int] | None = None) -> None:
        """用日志版本和可选的有序消息引用记录请求，避免复制可重放的消息正文。"""
        fields: dict[str, Any] = {}
        if message_seqs is not None:
            fields["message_seqs"] = message_seqs
        self.record(
            step,
            "llm",
            n_messages=len(messages),
            chars=sum(len(json.dumps(m, ensure_ascii=False)) for m in messages),
            context_seq=len(self.log.events),
            extra_messages=extra_messages or [],
            purpose=purpose,
            request_options=request_options or {},
            content=response.content,
            tool_calls=[tc.to_dict() for tc in response.tool_calls],
            usage=response.usage,
            context=context or {},
            cache_hit_rate=(
                response.usage["prompt_cache_hit_tokens"] / response.usage["prompt_tokens"]
                if response.usage.get("prompt_cache_hit_tokens") is not None
                and response.usage.get("prompt_tokens", 0) > 0 else None
            ),
            latency_ms=response.latency_ms,
            model=response.model,
            finish_reason=response.finish_reason,
            **fields,
        )

    def tool(self, step: int, name: str, args: Any, result: Any, elapsed_ms: float,
             call_id: str, returned_blocks: list[str]) -> None:
        self.record(
            step,
            "tool",
            message=tool_message(call_id, result.to_json()),
            returned_blocks=returned_blocks,
            name=name,
            args=args,
            ok=result.ok,
            meta=result.meta,
            error=result.error,
            chars=len(result.to_json()),
            n_quotes=(sum(bool(c.get("quote")) for c in (result.data or {}).get("citations", []))
                      if name == "submit_answer" and result.ok else None),
            elapsed_ms=elapsed_ms,
        )

    def nudge(self, step: int, reason: str) -> None:
        self.record(step, "nudge", reason=reason)

    def error(self, step: int, message: str) -> None:
        self.record(step, "error", message=message)

    def run_end(self, step: int, stop_reason: str) -> None:
        self.record(
            step,
            "run_end",
            stop_reason=stop_reason,
            elapsed_ms=round((time.perf_counter() - self.t0) * 1000, 1),
            trace=str(self.log.path) if self.log.path else None,
        )


def input_messages(records: list[dict[str, Any]], event: dict[str, Any]) -> list[dict[str, Any]]:
    """重放完整投影或有序消息子集，再追加当次请求的临时消息。"""
    if "messages" in event:
        return event["messages"]
    projected = EventLog(events=records).project(event["context_seq"])
    if "message_seqs" in event:
        by_seq = {item["seq"]: item["message"] for item in projected}
        try:
            messages = [by_seq[seq] for seq in event["message_seqs"]]
        except KeyError as exc:
            raise ValueError("模型请求引用了投影中不存在的消息") from exc
    else:
        messages = [item["message"] for item in projected]
    return messages + event.get("extra_messages", [])


def pending_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """校验完整消息序列的工具配对，仅把投影末尾尚未回填的调用作为 pending 返回。"""
    pending: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message["role"] == "assistant":
            if pending:
                raise ValueError("工具调用未回填就出现下一条 assistant 消息")
            calls = message.get("tool_calls", [])
            if len({c["id"] for c in calls}) != len(calls):
                raise ValueError("同组工具调用 id 重复")
            pending = {call["id"]: call for call in calls}
        elif message["role"] == "tool":
            if message["tool_call_id"] not in pending:
                raise ValueError("工具结果没有对应调用")
            del pending[message["tool_call_id"]]
        elif pending:
            raise ValueError("工具调用未回填就出现用户消息")
    return list(pending.values())
