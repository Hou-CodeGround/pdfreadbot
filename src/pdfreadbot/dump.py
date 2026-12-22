"""用于检查 IR 结构、块内容与页面版式的 CLI。

用法：
    python -m pdfreadbot.dump data/papers/1810.04805.pdf                 # 章节树 + 概览
    python -m pdfreadbot.dump <pdf> --mode blocks --page 4               # 单页 block 明细
    python -m pdfreadbot.dump <pdf> --mode section --id 3.1              # 某节正文
    python -m pdfreadbot.dump <pdf> --mode pages                         # 每页版面诊断
    python -m pdfreadbot.dump <pdf> --mode json --out out/ir.json        # 导出 IR
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .ir import Document, in_page_view
from .pymupdf_parser import parse_pdf

console = Console()

KIND_STYLE = {
    "text": "",
    "heading": "bold cyan",
    "title": "bold magenta",
    "formula": "dim yellow",
    "footnote": "dim cyan",
    "image": "dim green",
    "edge": "dim",
}


def _header(doc: Document) -> None:
    console.print(
        Panel(
            f"[bold]{doc.title or '(未识别标题)'}[/bold]\n"
            f"{doc.path} · {doc.n_pages} 页 · "
            f"后端 {doc.meta.get('backend', 'pymupdf')} {doc.meta.get('pymupdf_version', '')} · "
            f"版面 {doc.meta.get('layouts')}\n"
            f"sections={len(doc.sections)}  blocks={sum(len(p.blocks) for p in doc.pages)}  "
            f"printed_offset={doc.meta.get('printed_offset')}",
            title=doc.doc_id,
            expand=False,
        )
    )


def show_outline(doc: Document) -> None:
    _header(doc)
    table = Table(show_lines=False, header_style="bold")
    table.add_column("id")
    table.add_column("lvl", justify="right")
    table.add_column("章节", style="bold")
    table.add_column("页", justify="right")
    table.add_column("blocks", justify="right")
    for s in doc.sections:
        indent = "  " * (s.level - 1)
        pages = f"{s.page_start}–{s.page_end}" if s.page_end != s.page_start else f"{s.page_start}"
        table.add_row(
            s.id,
            str(s.level),
            f"{indent}{s.title}",
            pages,
            str(len(s.block_ids)),
            style="dim" if s.is_reference else None,
        )
    console.print(table)


def show_blocks(doc: Document, page_no: int) -> None:
    page = doc.page(page_no)
    if page is None:
        console.print(f"[red]没有第 {page_no} 页[/red]")
        return
    console.print(
        f"[bold]page {page_no}[/bold] layout={page.layout} "
        f"printed={page.printed_page} size={page.width:.0f}x{page.height:.0f}"
    )
    table = Table(show_lines=True)
    table.add_column("order", justify="right", width=5)
    table.add_column("id", width=9)
    table.add_column("kind", width=17)
    table.add_column("bbox", width=20)
    table.add_column("class", width=14)
    table.add_column("text")
    for b in sorted(page.blocks, key=lambda b: b.order):
        table.add_row(
            str(b.order),
            b.id,
            b.kind,
            ",".join(f"{v:.0f}" for v in b.bbox),
            b.layout_class,
            b.text[:160] or f"[dim]({b.kind})[/dim]",
            style=KIND_STYLE.get(b.kind, ""),
        )
    console.print(table)


def show_pages(doc: Document) -> None:
    table = Table(header_style="bold")
    table.add_column("page", justify="right")
    table.add_column("layout")
    table.add_column("printed", justify="right")
    table.add_column("visible", justify="right")
    table.add_column("chars", justify="right")
    table.add_column("首块")
    for p in doc.pages:
        # 与 read_page 一致：blocks 表里会出现的块
        texts = [b for b in p.blocks if b.text and in_page_view(b.kind)]
        table.add_row(
            str(p.page_no),
            p.layout,
            str(p.printed_page or "—"),
            str(len(texts)),
            str(sum(b.n_chars for b in texts)),
            texts[0].text[:50] if texts else "",
        )
    console.print(table)


def show_section(doc: Document, sid: str) -> None:
    sec = doc.section(sid)
    if sec is None:
        console.print(f"[red]没有章节 {sid}[/red]，可先看 outline")
        return
    console.print(f"[bold cyan]{sec.path}[/bold cyan]  (id={sec.id}, page {sec.page_start})")
    console.print(Panel(doc.section_text(sid) or "(空)", expand=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="dump PDF IR for eyeballing")
    ap.add_argument("pdf", help="PDF 路径")
    ap.add_argument(
        "--mode",
        default="outline",
        choices=["outline", "blocks", "section", "pages", "json", "text"],
    )
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--id", default="", help="section id（--mode section）")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", default="out/ir.json")
    args = ap.parse_args()

    doc = parse_pdf(Path(args.pdf))

    if args.mode == "outline":
        show_outline(doc)
    elif args.mode == "blocks":
        show_blocks(doc, args.page)
    elif args.mode == "pages":
        show_pages(doc)
    elif args.mode == "section":
        sid = args.id or (doc.sections[0].id if doc.sections else "")
        show_section(doc, sid)
    elif args.mode == "json":
        out = doc.save_json(args.out, with_bbox=True)
        console.print(f"[green]wrote[/green] {out}  ({out.stat().st_size / 1024:.0f} KB)")
    elif args.mode == "text":
        for p in doc.pages:
            console.print(f"[bold]--- page {p.page_no} ---[/bold]")
            console.print(doc.page_text(p.page_no))


if __name__ == "__main__":
    main()
