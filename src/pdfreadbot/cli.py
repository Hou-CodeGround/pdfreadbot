"""CLI 入口：start/resume 管理会话，index 建索引，tool 单独试工具。

    # 确保索引存在；加 --rebuild 强制重建
    python -m pdfreadbot.cli index data/papers/1810.04805.pdf

    # 单独调一个工具，看它到底返回什么
    python -m pdfreadbot.cli tool data/papers/1810.04805.pdf search \
        --args '{"query": "masked language model", "k": 3}'

    # 新建会话：无 --question 进入交互，有 --question 执行一轮
    python -m pdfreadbot.cli start data/papers/1810.04805.pdf
    python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
        --question "这篇论文的核心贡献是什么？"

    # 剧本模型只替代 LLM，不隐式提供问题
    python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
        --question "这篇论文的核心贡献是什么？" --mock

    # 恢复会话，交互规则与 start 相同
    python -m pdfreadbot.cli resume out/sessions/SESSION.jsonl
    python -m pdfreadbot.cli resume out/sessions/SESSION.jsonl --question "继续完成之前的任务"
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import agent
from .context import ContextBudget
from .index import DEFAULT_DB, DocStore, build_index
from .llm import LLM, MockLLM
from .pymupdf_parser import parse_pdf
from .session import Session
from .tools import ToolRegistry

console = Console()

# --mock 用的剧本：4 步走完「看目录 → 检索 → 读页 → 提交」。
DEMO_SCRIPT = [
    {"content": "先看章节结构。", "tool_calls": [{"name": "get_outline", "arguments": {}}]},
    {
        "content": "检索一下核心方法的关键词。",
        "tool_calls": [
            {"name": "search", "arguments": {"query": "masked language model", "k": 3}}
        ],
    },
    {
        "content": "命中的片段还不够，读一下相关页。",
        "tool_calls": [{"name": "read_page", "arguments": {"page_start": 3, "page_end": 4}}],
    },
    {
        "content": "",
        "tool_calls": [
            {
                "name": "submit_answer",
                "arguments": {
                    "answer": "（这是 --mock 的假答案）BERT 提出双向 Transformer 预训练："
                    "用 Masked LM 与 NSP 两个任务预训练，再对下游任务做微调。",
                    "citations": [{"page": 3, "quote": "Masked LM"}, {"page": 4}],
                },
            }
        ],
    },
]


def index_path_for(pdf: Path) -> Path:
    """每篇论文一个库：重新解析会换块切分，混用会拿到脏锚点。"""
    return DEFAULT_DB.parent / "index" / f"{pdf.stem}.db"


def ensure_index(pdf: Path, rebuild: bool = False) -> Path:
    db = index_path_for(pdf)
    if rebuild or not db.exists():
        doc = parse_pdf(pdf)
        build_index(doc, db)
        console.print(
            f"[green]indexed[/green] {pdf.name} → {db} "
            f"({doc.n_pages} 页 / {len(doc.sections)} 节 / "
            f"{sum(len(p.blocks) for p in doc.pages)} 块 / pymupdf)"
        )
    return db


def cmd_index(pdf: Path, rebuild: bool) -> None:
    ensure_index(pdf, rebuild=rebuild)


def cmd_tool(pdf: Path, name: str, args_text: str) -> None:
    db = ensure_index(pdf)
    store = DocStore(db)
    try:
        registry = ToolRegistry(store)
        try:
            args = json.loads(args_text or "{}")
        except json.JSONDecodeError as exc:
            console.print(f"[red]--args 不是合法 JSON：{exc}[/red]")
            sys.exit(2)
        result, _ = registry.run(name, args)
        console.print_json(json.dumps(result.to_payload(), ensure_ascii=False))
    finally:
        store.close()


def cmd_ask(pdf: Path | None, question: str, max_steps: int, session_path: Path | None, mock: bool,
            context_config: Path | None = None, resume: Path | None = None) -> None:
    question = question.strip()
    interactive = not question
    try:
        llm = MockLLM(DEMO_SCRIPT) if mock else LLM.from_env()
        budget = ContextBudget.for_model(llm.model, context_config) if context_config or not resume else None
        if resume:
            session = Session.load(resume, llm, budget)
        else:
            path = session_path or Path("out/sessions") / f"{uuid.uuid4().hex}.jsonl"
            session = Session.open(ensure_index(pdf), llm, path, budget)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        console.print(Panel(str(exc), title="会话初始化失败", style="yellow"))
        sys.exit(2)
    try:
        console.print(f"[dim]会话日志：{session.log.path}；用 resume 子命令恢复[/dim]")
        if interactive:
            console.print("输入 /exit 退出；每一步都会自动保存。")
        while True:
            if interactive:
                try:
                    question = console.input("QUESTION>> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if question.lower() in {"/exit", "/quit"}:
                    break
                if not question:
                    continue
            if isinstance(llm, MockLLM) and not llm.script:
                llm.script.extend(DEMO_SCRIPT)
            state = session.ask(question, max_steps)
            if state.answer:
                console.print(Panel(state.answer, title="回答", border_style="green"))
                table = Table("page", "block", "quote", "memory", "文本匹配", header_style="bold")
                for citation in state.citations:
                    reference = session.reference(citation)
                    table.add_row(str(citation["page"]), citation.get("block_id") or "—",
                                  citation.get("quote") or "", reference["evidence_status"],
                                  {True: "匹配", False: "未匹配", None: "未提供"}[reference["quote_matches"]])
                console.print(Panel(table if state.citations else "⚠️ 没有引用证据!", title="证据引用", border_style="blue"))
            else:
                console.print(f"[yellow]没有拿到答案（stop_reason={state.stop_reason}）[/yellow]")
            console.print(f"[dim]stop_reason={state.stop_reason} steps={state.step} nudges={state.nudges}[/dim]")
            if not interactive:
                break
    finally:
        session.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PDF 阅读 Agent · 多轮会话与上下文治理")
    commands = ap.add_subparsers(dest="command", required=True)

    start = commands.add_parser("start", help="新建文档会话")
    start.add_argument("pdf", type=Path, help="PDF 路径")
    start.add_argument("--question", default="", help="提供后执行单轮；省略则进入多轮交互")
    start.add_argument("--session", dest="session_path", type=Path,
                       help="新会话日志路径，默认自动生成；不覆盖已有会话")
    start.add_argument("--max-steps", type=int, default=agent.MAX_STEPS)
    start.add_argument("--mock", action="store_true", help="用剧本模型跑循环（不需要 API key）")
    start.add_argument("--context-config", type=Path, help="每模型预算 JSON；配置窗口后启用清理与压缩")

    resume = commands.add_parser("resume", help="恢复已有会话，不重新解析 PDF")
    resume.add_argument("session", type=Path, help="已有会话日志路径")
    resume.add_argument("--question", default="", help="提供后执行单轮；省略则进入多轮交互")
    resume.add_argument("--max-steps", type=int, default=agent.MAX_STEPS)
    resume.add_argument("--mock", action="store_true", help="用剧本模型跑循环（不需要 API key）")
    resume.add_argument("--context-config", type=Path, help="每模型预算 JSON；配置窗口后启用清理与压缩")

    index = commands.add_parser("index", help="确保 PDF 索引存在")
    index.add_argument("pdf", type=Path, help="PDF 路径")
    index.add_argument("--rebuild", action="store_true", help="强制重建索引")

    tool = commands.add_parser("tool", help="不启动 Agent，单独调用一个工具")
    tool.add_argument("pdf", type=Path, help="PDF 路径")
    tool.add_argument("name", help="工具名，比如 search / read_page / read_section")
    tool.add_argument("--args", default="{}", help="工具参数（JSON）")

    args = ap.parse_args(argv)
    if args.command in {"start", "index", "tool"} and not args.pdf.exists():
        console.print(f"[red]找不到 PDF：{args.pdf}[/red]")
        sys.exit(2)

    if args.command == "index":
        cmd_index(args.pdf, rebuild=args.rebuild)
    elif args.command == "tool":
        cmd_tool(args.pdf, args.name, args.args)
    elif args.command == "start":
        cmd_ask(args.pdf, args.question, args.max_steps, args.session_path, args.mock, args.context_config)
    else:
        cmd_ask(None, args.question, args.max_steps, None, args.mock, args.context_config, args.session)


if __name__ == "__main__":
    main()
