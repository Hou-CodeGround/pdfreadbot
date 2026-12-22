"""文档中间表示（IR）：page → block → section。

这一层把后端解析结果转换为可序列化、可定位的文档结构：

- 直接对 PDF 原始文本流分块会串行双栏、破坏公式并丢失页码；
- 工具返回值必须带锚点（page / block_id / section_id），才能定位证据来源；
- IR 必须能序列化成 JSON，供结构检查、评测复现和失败复盘使用。

字段仅保留下游需要且无法由其他字段恢复的信息，避免冗余视图产生不一致。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BBox = tuple[float, float, float, float]

# ---------------------------------------------------------------------------
# Block.kind：只回答「这个块接下来怎么处理」，不回答「它语义上是什么」
# ---------------------------------------------------------------------------
KIND_TEXT = "text"            # 正文段落
KIND_HEADING = "heading"      # 章节标题：level>0，能开章节
KIND_TITLE = "title"          # 论文标题：kind 记身份，同样能开章节（库也把它当 heading 渲染）
KIND_FORMULA = "formula"      # 公式行：原文是图片文字/乱码，不进正文，read_page 可见
KIND_FOOTNOTE = "footnote"    # 脚注：实为实现细节/链接（"3× 训练轮数"），算正文
KIND_TABLE = "table"          # 表格（markdown 管道表），算正文
KIND_IMAGE = "image"          # 图片区域：块文本是 `![](路径)`，不进正文
KIND_EDGE = "edge"            # 页眉 / 页脚（页码来源）


@dataclass(frozen=True)
class KindPolicy:
    """一个 kind 在下游的可见性。

    这两个开关以前散在 parser（章节树）、ir（section_text/page_text）、
    index（blocks 表）三处手写 kind 元组，且互不一致 —— page_text 少了 edge，
    会把页脚页码当成一个段落拼进「页面文字」（Transformer 第 2 页的 "2"）。现在只有这一份。
    """

    body: bool       # 进正文流：章节树、检索索引、section_text
    page_view: bool  # 进 blocks 表：read_page / page_text 能看到
    note: str = ""


BLOCK_KIND_POLICY: dict[str, KindPolicy] = {
    KIND_TEXT: KindPolicy(body=True, page_view=True),
    KIND_HEADING: KindPolicy(body=True, page_view=True, note="标题也是正文流（作检索片段首句）"),
    KIND_TITLE: KindPolicy(body=True, page_view=True, note="文档标题也是章节：作第 1 节的标题句"),
    KIND_TABLE: KindPolicy(body=True, page_view=True, note="表格是正文证据；html 表保留行列与合并单元格"),
    KIND_IMAGE: KindPolicy(
        body=False,
        page_view=True,
        note="图片：正文里用不上，但页面视图要留 `![](路径)`——告诉模型图在哪、可交给视觉工具",
    ),
    KIND_FORMULA: KindPolicy(
        body=False,
        page_view=True,
        note="公式已被裁成图片（块文本是 `![](路径)`）：不进检索search/read_section，但 read_page 可见",
    ),
    KIND_FOOTNOTE: KindPolicy(
        body=True,
        page_view=True,
        note="脚注含实现细节/链接（训练轮数、超参、数据集来源），算正文证据",
    ),
    KIND_EDGE: KindPolicy(body=False, page_view=True, note="页眉页脚：不进正文/检索，但 read_page 要能看到（防误标）"),
}


def policy_of(kind: str) -> KindPolicy:
    """取 kind 的策略；未登记直接报错，避免新 kind 静默漏过三处过滤。"""
    try:
        return BLOCK_KIND_POLICY[kind]
    except KeyError:
        raise KeyError(f"未登记的 block kind {kind!r}：去 ir.BLOCK_KIND_POLICY 补一条") from None


def in_body_flow(kind: str) -> bool:
    """是否算正文：决定它进不进章节树、分块、section_text。"""
    return policy_of(kind).body


def in_page_view(kind: str) -> bool:
    """是否出现在页面视图：决定它进不进 blocks 表、read_page、page_text。"""
    return policy_of(kind).page_view


@dataclass
class Block:
    """页面上一个语义块：一段正文、一个标题、一块图。"""

    id: str
    page: int
    bbox: BBox
    text: str
    kind: str = KIND_TEXT
    font_size: float = 0.0
    bold: bool = False
    bold_ratio: float = 0.0  # 粗体字符占比：标题判定要看「是不是整块都粗」
    col: int = 0          # 0 = 单栏/左栏，1 = 右栏（仅用于诊断排序）
    order: int = 0        # 页内阅读顺序（可能被 rect_order 修正）
    heading_level: int = 0  # >0 表示能开章节；值 = markdown 行首 `#` 数（1–6）
    # ---- 溯源：保留库的原始识别结果，重排/映射都不改它们 ----
    src_index: int = 0     # 原始的 page_boxes 列表下标
    layout_class: str = ""  # PyMuPDF 版面模型给的 class 原文

    @property
    def n_chars(self) -> int:
        return len(self.text)

    def to_dict(self, with_bbox: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "page": self.page,
            "kind": self.kind,
            "text": self.text,
        }
        if with_bbox:
            d["bbox"] = [round(v, 1) for v in self.bbox]
            d["font_size"] = round(self.font_size, 1)
            d["bold_ratio"] = round(self.bold_ratio, 2)
            d["col"] = self.col
            d["order"] = self.order
            d["src_index"] = self.src_index
            d["layout_class"] = self.layout_class
        if self.heading_level:
            d["heading_level"] = self.heading_level
        return d


@dataclass
class Page:
    page_no: int                 # PDF 物理页码，1 起
    width: float
    height: float
    layout: str = "single"       # single | two-column
    printed_page: int | None = None  # 印刷页码（页脚那个数字），用于「第 4 页」对齐
    blocks: list[Block] = field(default_factory=list)

    def to_dict(self, with_bbox: bool = False) -> dict[str, Any]:
        return {
            "page_no": self.page_no,
            "printed_page": self.printed_page,
            "layout": self.layout,
            "size": [round(self.width, 1), round(self.height, 1)],
            "blocks": [b.to_dict(with_bbox) for b in self.blocks],
        }


@dataclass
class Section:
    """一个章节。`path` 保留祖先链，便于把「3.1」解释成「3 Method / 3.1 ...」。"""

    id: str
    title: str
    level: int
    page_start: int
    page_end: int = 0
    path: str = ""
    block_ids: list[str] = field(default_factory=list)
    is_reference: bool = False  # 参考文献区：默认可从检索中过滤

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "path": self.path,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "n_blocks": len(self.block_ids),
            "is_reference": self.is_reference,
            "block_ids": self.block_ids,
        }


@dataclass
class Document:
    doc_id: str
    path: str
    title: str = ""
    pages: list[Page] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- 便捷访问 -------------------------------------------------------
    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def page(self, page_no: int) -> Page | None:
        if 1 <= page_no <= len(self.pages):
            return self.pages[page_no - 1]
        return None

    def blocks(self) -> list[Block]:
        return [b for p in self.pages for b in p.blocks]

    def block_by_id(self, block_id: str) -> Block | None:
        for b in self.blocks():
            if b.id == block_id:
                return b
        return None

    def section(self, section_id: str) -> Section | None:
        for s in self.sections:
            if s.id == section_id:
                return s
        return None

    def section_text(self, section_id: str, include_subsections: bool = True) -> str:
        """该节正文（默认含子节），与 `tools.read_section` 同口径（按 in_body_flow 过滤）。

        只看本节自己的块会漏掉正文：论文的 `4` 往往只有一句引言，内容都在 4.1–4.4。
        """
        sec = self.section(section_id)
        if sec is None:
            return ""
        ids = [sec]
        if include_subsections:
            pos = next(i for i, s in enumerate(self.sections) if s is sec)
            for s in self.sections[pos + 1 :]:
                if s.level <= sec.level:
                    break
                ids.append(s)

        out: list[str] = []
        for s in ids:
            for bid in s.block_ids:
                b = self.block_by_id(bid)
                if b and b.text and in_body_flow(b.kind):
                    text = b.text.strip()
                    if text:
                        out.append(text)
        return "\n\n".join(out)

    def page_text(self, page_no: int) -> str:
        """页面视图：与 `read_page` 一致（含标题、公式/图片链接与页眉页脚）。"""
        p = self.page(page_no)
        if p is None:
            return ""
        return "\n\n".join(b.text for b in p.blocks if b.text and in_page_view(b.kind))

    def printed_page_map(self) -> dict[int, int]:
        """pdf_page → printed_page（只含能确定的页）。"""
        return {p.page_no: p.printed_page for p in self.pages if p.printed_page is not None}

    def to_dict(self, with_bbox: bool = False) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "path": self.path,
            "title": self.title,
            "n_pages": self.n_pages,
            "meta": self.meta,
            "pages": [p.to_dict(with_bbox) for p in self.pages],
            "sections": [s.to_dict() for s in self.sections],
        }

    def save_json(self, out_path: str | Path, with_bbox: bool = False) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(with_bbox), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out
