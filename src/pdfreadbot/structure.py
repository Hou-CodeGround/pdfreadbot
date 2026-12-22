"""与解析后端无关的结构工具：章节 id、检索片段切分、页码偏移。

这些函数以前散在 `parser.py`（native 后端）里，但和版面识别没有关系：
换任何前端（PyMuPDF / 未来别的库），章节编号规则和片段切分口径都应该保持一致。
所以单独成模块，`pymupdf_parser.py` 只负责「库输出 → IR」的映射。
"""

from __future__ import annotations

import re
from collections import Counter

from .ir import Page, Section

# 编号式标题："3.1 Method" / "A.2 Details"
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
_APPX_SUB_RE = re.compile(r"^([A-Z](?:\.\d+)+)\.?\s+(\S.*)$")

# 印刷页码：纯数字、`- 12 -`、`第 12 页`
_PAGE_NUM_RE = re.compile(r"^\s*(?:[-–—]\s*)?(\d{1,4})(?:\s*[-–—])?\s*$")

_REF_TITLES = {"references", "reference", "bibliography", "参考文献"}

SPAN_MAX_CHARS = 900  # 约 220 token；块内句对齐片段上限，给 search 的 FTS 索引行用


def _infer_printed_offset(pages: list[Page]) -> int | None:
    """印刷页码与物理页码的差值（PDF 封面页常见的 ±1/±2 偏移）。"""
    offsets = Counter(p.printed_page - p.page_no for p in pages if p.printed_page)
    if not offsets:
        return None
    value, count = offsets.most_common(1)[0]
    return value if count >= 2 else None


def _section_id(text: str) -> str:
    """章节 id 优先用编号（"3.1" / "A.2"），没有编号才退回 slug。"""
    for pat in (_NUM_HEADING_RE, _APPX_SUB_RE):
        m = pat.match(text)
        if m:
            return m.group(1)
    return _slug(text)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:24] or "sec").rstrip("-")


def _unique_id(sid: str, existing: list[Section]) -> str:
    ids = {s.id for s in existing}
    if sid not in ids:
        return sid
    i = 2
    while f"{sid}_{i}" in ids:
        i += 1
    return f"{sid}_{i}"


def _split_spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    """把超长文本切成 <= max_chars 的**偏移区间**；优先在句末切，单句超长就硬切。

    返回的是 `(start, end)` 而不是字符串：调用方从原文切片，保证不改写文本。
    """
    if len(text) <= max_chars:
        return [(0, len(text))]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = None
            for m in re.finditer(r"[.!?。！？]\s+", text[start:end]):
                cut = start + m.end()
            # 句末太靠前就不值得（会切出很多短片段），宁可硬切
            if cut is not None and cut - start >= max_chars * 0.5:
                end = cut
        spans.append((start, end))
        start = end
    return spans