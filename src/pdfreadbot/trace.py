"""独立实验的极简 JSONL 记录、离线汇总与请求查看；Session 记录由 history.SessionRunRecorder 负责。"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TRACE = Path("out/trace.jsonl")


class Tracer:
    """一次独立 run 的极简 JSONL 记录器，不持有会话日志或轮次状态。"""

    def __init__(self, path: str | Path | None = DEFAULT_TRACE, run_id: str | None = None):
        self.path = Path(path) if path else None
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.t0 = time.perf_counter()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()

    def log(self, step: int, event: str, **fields: Any) -> None:
        if not self.path:
            return
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": self.run_id,
            "step": step,
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_start(self, question: str, doc_id: str, model: str, tools: list[str]) -> None:
        self.log(0, "run_start", question=question, doc_id=doc_id, model=model, tools=tools)

    def llm(self, step: int, messages: list[dict], response: Any, *,
            context: dict[str, Any] | None = None,
            request_options: dict[str, Any] | None = None) -> None:
        self.log(
            step,
            "llm",
            n_messages=len(messages),
            chars=sum(len(json.dumps(m, ensure_ascii=False)) for m in messages),
            messages=messages,
            purpose="agent",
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
        )

    def tool(self, step: int, name: str, args: Any, result: Any, elapsed_ms: float) -> None:
        self.log(
            step,
            "tool",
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
        self.log(step, "nudge", reason=reason)

    def submit(self, step: int, answer: str, citations: list[dict]) -> None:
        self.log(step, "submit", answer=answer, citations=citations)

    def error(self, step: int, message: str) -> None:
        self.log(step, "error", message=message)

    def run_end(self, step: int, stop_reason: str) -> None:
        self.log(
            step,
            "run_end",
            stop_reason=stop_reason,
            elapsed_ms=round((time.perf_counter() - self.t0) * 1000, 1),
            trace=str(self.path) if self.path else None,
        )


@dataclass
class RunSummary:
    questions: int
    llm_calls: int
    tool_calls: int
    errors: int
    latency_ms_sum: float


def load(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict[str, Any]]) -> RunSummary:
    llm = [r for r in records if r["event"] == "llm"]
    tools = [r for r in records if r["event"] == "tool"]
    return RunSummary(
        questions=sum(1 for r in records if r["event"] == "run_start"),
        llm_calls=len(llm),
        tool_calls=len(tools),
        errors=sum(1 for r in tools if not r.get("ok")) + sum(1 for r in records if r["event"] == "error"),
        latency_ms_sum=sum(r.get("latency_ms") or 0 for r in llm),
    )


def baseline(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if "run_id" in record:
            grouped.setdefault(record["run_id"], []).append(record)
    rows = []
    for run_id, events in grouped.items():
        calls = [r for r in events if r["event"] == "llm"]
        tools = [r for r in events if r["event"] == "tool"]
        measured = [r for r in calls if (r.get("usage") or {}).get("prompt_tokens", 0) > 0]
        cached = [r for r in measured if r["usage"].get("prompt_cache_hit_tokens") is not None]
        errors = [r["context"]["estimate_error_tokens"] for r in calls
                  if (r.get("context") or {}).get("estimate_error_tokens") is not None]
        water_states = [(r.get("context") or {}).get("over_high_water") for r in calls
                        if (r.get("context") or {}).get("over_high_water") is not None]
        reads = [r for r in tools if r["name"] in {"read_page", "read_section", "load_whole_doc"}]
        seen = set()
        repeats = 0
        for read in reads:
            args = read.get("args")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            key = (read["name"], json.dumps(args, ensure_ascii=False, sort_keys=True))
            repeats += key in seen
            seen.add(key)
        accepted = [r for r in tools if r["name"] == "submit_answer" and r.get("ok")]
        final = accepted[-1] if accepted else {}
        access_rejections = [r for r in tools if r["name"] == "submit_answer"
                             and not r.get("ok") and "本次会话没有读过" in r.get("error", "")]
        after_rejection = 0
        rejected = False
        for event in tools:
            if event["name"] == "submit_answer" and not event.get("ok") and "本次会话没有读过" in event.get("error", ""):
                rejected = True
            elif rejected and event["name"] in {"read_page", "read_section", "load_whole_doc"}:
                after_rejection += 1
        starts = [r for r in events if r["event"] == "run_start"]
        ends = [r for r in events if r["event"] == "run_end"]
        quote_count = final.get("n_quotes")
        unverified = len(final.get("meta", {}).get("unverified_quotes", [])) if final else None
        rows.append({
            "run_id": run_id,
            "question": starts[0].get("question") if starts else None,
            "doc_id": starts[0].get("doc_id") if starts else None,
            "model": starts[0].get("model") if starts else None,
            "stop_reason": ends[-1].get("stop_reason") if ends else None,
            "llm_calls": len(calls), "tool_calls": len(tools), "measured_calls": len(measured),
            "compaction_calls": sum(r.get("purpose") == "compaction" for r in calls),
            "clear_events": sum(r["event"] == "clear" for r in events),
            "compaction_events": sum(r["event"] == "compact" for r in events),
            "prompt_tokens_sum": sum(r["usage"]["prompt_tokens"] for r in measured) if measured else None,
            "completion_tokens_sum": sum(r["usage"].get("completion_tokens", 0) for r in measured) if measured else None,
            "peak_prompt_tokens": max((r["usage"]["prompt_tokens"] for r in measured), default=None),
            "latency_ms_sum": sum(r.get("latency_ms", 0) for r in calls),
            "cache_hit_rate": (sum(r["usage"]["prompt_cache_hit_tokens"] for r in cached)
                               / sum(r["usage"]["prompt_tokens"] for r in cached)) if cached else None,
            "cache_reporting_coverage": len(cached) / len(measured) if measured else None,
            "estimate_mae_tokens": sum(abs(e) for e in errors) / len(errors) if errors else None,
            "budget_reporting_calls": len(water_states),
            "over_high_water_calls": sum(water_states) if water_states else None,
            "read_calls": len(reads), "repeated_read_calls": repeats,
            "repeated_read_rate": repeats / len(reads) if reads else 0.0,
            "access_rejected_submissions": len(access_rejections),
            "read_calls_after_access_rejection": after_rejection,
            "accepted_citations": final.get("meta", {}).get("n_citations"),
            "unverified_quotes": unverified,
            "quote_match_rate": (quote_count - unverified) / quote_count if quote_count else None,
            "citation_precision": None, "access_false_rejection_rate": None,
            "extra_read_calls": None,
        })
    return rows


def _ms(value: Any) -> str:
    """缺失的耗时不显示成 Nonems —— 老 trace 没有 elapsed_ms 字段。"""
    return "" if value is None else f"{value}ms"


def render(path: str | Path) -> None:  # pragma: no cover - 人眼工具
    """把 trace 打成一张表，复盘每一步发生了什么。"""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    records = load(path)
    s = summarize(records)
    console.print(
        f"[bold]{path}[/bold]  runs={s.questions} llm_calls={s.llm_calls} "
        f"tool_calls={s.tool_calls} errors={s.errors} "
        f"llm_latency={s.latency_ms_sum / 1000:.1f}s"
    )

    table = Table(show_lines=True, header_style="bold")
    table.add_column("step", justify="right", width=4)
    table.add_column("event", width=11)
    table.add_column("细节")
    for r in records:
        ev = r["event"]
        if ev == "llm":
            detail = (
                f"msgs={r.get('n_messages')} ctx={r.get('chars')}chars "
                f"finish_reason={r.get('finish_reason')} "
                f"latency={_ms(r.get('latency_ms'))} tokens={r.get('usage')}\n"
                f"→ content={_short(r.get('content'))} "
                f"tools={[tc['name'] for tc in r.get('tool_calls', [])]}"
            )
            context = r.get("context") or {}
            if context:
                rate = r.get("cache_hit_rate")
                cache = f"{rate:.1%}" if rate is not None else "未知"
                detail += (f"\n预估={context['estimated_prompt_tokens']} tokens "
                           f"高水位={context['high_water']} 超水位={context['over_high_water']} "
                           f"估算误差={context.get('estimate_error_tokens')} cache={cache}")
        elif ev == "tool":
            detail = f"{r.get('name')}({_short(json.dumps(r.get('args'), ensure_ascii=False), 80)})"
            detail += f" → ok={r.get('ok')} {r.get('error') or ''} {r.get('chars')}chars elapsed={_ms(r.get('elapsed_ms'))}"
        elif ev == "submit":
            detail = f"{_short(r.get('answer'), 120)}\n citations={len(r.get('citations') or [])}"
        elif ev == "nudge":
            detail = f"无工具调用兜底：{r.get('reason')}"
        elif ev == "run_start":
            detail = f"Q: {r.get('question')} | {r.get('doc_id')} | {r.get('model')}"
        elif ev == "run_end":
            detail = f"stop={r.get('stop_reason')} elapsed={_ms(r.get('elapsed_ms'))} trace={r.get('trace')}"
        elif ev == "error":
            detail = f"error={r.get('message')}"
        else:
            detail = _short(json.dumps({k: v for k, v in r.items() if k not in ("ts", "run_id", "step", "event")}, ensure_ascii=False), 200)
        table.add_row(str(r.get("step")), ev, detail)
    console.print(table)


def _short(value: Any, limit: int = 100) -> str:
    text = "" if value is None else str(value).replace("\n", " ⏎ ")
    return text if len(text) <= limit else text[:limit] + "…"


def main() -> None:  # pragma: no cover - 人眼工具
    import argparse

    ap = argparse.ArgumentParser(description="查看 trace.jsonl")
    ap.add_argument("trace", nargs="?", default=str(DEFAULT_TRACE))
    ap.add_argument("--step", type=int, help="查看指定模型步")
    ap.add_argument("--turn", type=int, help="仅查看指定会话轮次")
    ap.add_argument("--messages", action="store_true", help="重放当时实际发送的消息")
    args = ap.parse_args()
    if args.messages:
        from .history import input_messages

        if args.step is None:
            ap.error("--messages 需要 --step")
        records = load(args.trace)
        for event in records:
            if event["event"] == "llm" and event["step"] == args.step and (args.turn is None or event.get("turn") == args.turn):
                print(json.dumps({"turn": event.get("turn"), "purpose": event.get("purpose", "agent"),
                                  "messages": input_messages(records, event)}, ensure_ascii=False, indent=2))
    else:
        render(args.trace)


if __name__ == "__main__":  # pragma: no cover
    main()
