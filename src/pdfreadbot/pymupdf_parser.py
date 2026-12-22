"""PyMuPDF 2.1 后端：版面模型识别 → markdown 序列化 → IR。

结构不是我们猜的：`Document.to_markdown(page_chunks=True)` 内部先跑 ONNX 版面模型，
把每页切成带 class 的区域，再序列化成 markdown。`page_boxes` 把区域类型、原页 bbox、
以及它在 markdown 里的字符区间一起交出来：

    {index, class, bbox, pos}

我们只做三件事：

1. **映射**：`class → Block.kind`；行首 `#` 数 → `heading_level`（原值，1–6，不做层级校正）；
2. **切片**：`text = page_md[pos[0]:pos[1]]`，原样，不做任何清洗；
3. **排序**：用 bbox 推导期望的阅读顺序，与原生顺序不一致时才重排，并记录差异。

`title` 与 `section-header` 一样会开章节（库自己就把两者都按 heading 渲染），
区别只是 `kind` 记成 `title`，`doc.title` 仍然取它。

不改 `class` / `bbox` / `pos` / 文本：原值用于溯源，文本切片同时是检索与引用校验基准。
不做后处理，避免解析结果与库输出产生不可复现的差异。
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

from .ir import (
    KIND_EDGE,
    KIND_FOOTNOTE,
    KIND_FORMULA,
    KIND_HEADING,
    KIND_IMAGE,
    KIND_TABLE,
    KIND_TEXT,
    KIND_TITLE,
    Block,
    Document,
    Page,
    Section,
    in_body_flow,
)
from .structure import (
    _PAGE_NUM_RE,
    _REF_TITLES,
    _infer_printed_offset,
    _section_id,
    _unique_id,
)

# 版面模型的 class → IR kind。纯映射，不改原值（原值保留在 Block.layout_class）。
_CLASS_TO_KIND: dict[str, str] = {
    "title": KIND_TITLE,
    "section-header": KIND_HEADING,
    "text": KIND_TEXT,
    "list-item": KIND_TEXT,   # 列表项就是正文，保留 markdown 的 "-" 前缀
    "caption": KIND_TEXT,     # 图表标题跟着正文走，方便引用
    "table": KIND_TABLE,
    "footnote": KIND_FOOTNOTE,
    "formula": KIND_FORMULA,
    "picture": KIND_IMAGE,
    "page-header": KIND_EDGE,
    "page-footer": KIND_EDGE,
}

_EDGE_CLASSES = {"page-header", "page-footer"}

# 库把这两类都当 heading 渲染（`#` + 文本），所以两者都能开章节
_HEADING_CLASSES = {"title", "section-header"}

# 标题层级只看行首井号；`#` 后必须有空白或行尾（库是 f"{'#'*level} {text}" 拼的）
_HEAD_RE = re.compile(r"^(#{1,6})(?:\s+|$)")
_HEAD_TITLE_RE = re.compile(r"^#{1,6}[ \t]+")

# 二维排序参数：分栏判据是「分布」而不是数量门槛
_GUTTER_MIN = 8.0       # 走廊/行距的最小宽度（pt）
_MIN_SIDE_BLOCKS = 2    # 每侧至少几个块，才可能是真的一栏
_MIN_AREA_SHARE = 0.25  # 两侧面积占比的较小值：差太多说明是一栏 + 角落碎块
_MIN_INTERLEAVE = 0.5   # 两侧 y 区间的重叠 / 较短跨度：真两栏会纵向交织
_MAX_SPAN_RATIO = 0.5   # 跨栏块最多占一半，否则说明「不是两栏，是一列被切了」
_MAX_DEPTH = 6


# ---------------------------------------------------------------------------
# 文本与层级
# ---------------------------------------------------------------------------
def _heading_level(raw: str) -> int:
    """层级 = **行首**井号数（1–6），原值映射，不做校正；正文里的 `#` 不参与计数。

    库的 `header_level` 是字号排名（见 pymupdf4llm 的 `update_header_tags`），
    序列化成 `#` 后原样保留：跳级、同层重复都照实记录，只在 meta 里统计跳级次数。
    """
    m = _HEAD_RE.match(raw)
    return len(m.group(1)) if m else 0


def _heading_title(raw: str) -> str:
    """章节标题视图 = 去掉行首 `#{1,6}` + 一个空格、去掉包裹的 `**`；`Block.text` 不动。

    `**` 是库把标题整体加粗后写进 markdown 的，属于标记而不是标题内容。
    只去掉**整块包裹**的星号，不碰标题内部的强调。
    """
    title = _HEAD_TITLE_RE.sub("", raw, count=1).strip()
    # 只在「整块是一个粗体 span」时去星号；`**A** and **B**` 这种保持原样
    return re.sub(r"^\*\*([^*]+)\*\*$", r"\1", title).strip()


# ---------------------------------------------------------------------------
# 建块：原样切片 + 记录来源
# ---------------------------------------------------------------------------
def _blocks_for_page(page_no: int, page_md: str, boxes: list[dict]) -> list[Block]:
    """按 page_boxes 建块。

    `pos` 是库按「已渲染字符串长度」累加出来的，boxes 空 ⇒ 文本必空，
    所以这里没有“无 box 但有文字”的兜底：真出现就记在 meta 里，不造几何。
    """
    blocks: list[Block] = []
    for i, box in enumerate(boxes):
        start, stop = box["pos"]
        raw = page_md[start:stop]
        cls = box["class"]
        kind = _CLASS_TO_KIND.get(cls, KIND_TEXT)
        # title 与 section-header 都按 heading 渲染（库的 _HEADING_CLASSES），层级取原值
        level = _heading_level(raw) if cls in _HEADING_CLASSES else 0
        blocks.append(
            Block(
                id=f"p{page_no}_b{i:02d}",
                page=page_no,
                bbox=tuple(box["bbox"]),
                text=raw,                 # 原样，不做任何清洗
                kind=kind,
                heading_level=level,
                src_index=i,
                layout_class=cls,
            )
        )
    return blocks


# ---------------------------------------------------------------------------
# 阅读顺序：二维矩形排序（XY-cut，按「无覆盖走廊」切分）
# ---------------------------------------------------------------------------
def _ykey(b: Block) -> tuple[float, float, int]:
    return (b.bbox[1], b.bbox[0], b.src_index)


def _area(b: Block) -> float:
    return max(0.0, (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]))


def _interleave(left: list[Block], right: list[Block]) -> float:
    """两侧 y 区间的重叠 / 较短跨度：真两栏会纵向交织，一栏 + 角落碎块不会。"""
    ly0, ly1 = min(b.bbox[1] for b in left), max(b.bbox[3] for b in left)
    ry0, ry1 = min(b.bbox[1] for b in right), max(b.bbox[3] for b in right)
    span = min(ly1 - ly0, ry1 - ry0)
    if span <= 0:
        return 0.0
    return max(0.0, min(ly1, ry1) - max(ly0, ry0)) / span


def _split_columns(items: list[Block]) -> tuple[list[Block], list[Block], list[Block]] | None:
    """按 x 方向的无覆盖走廊找分栏。

    返回 (left, right, spans)：spans 是跨过走廊的通栏块（表格、图注、标题），
    它们不归属任何一栏，而是作为分带锚点。找不到真分栏时返回 None。

    判据是**分布**而不是数量：走廊两侧都要有一定块数、面积份额相近、纵向交织；
    否则只是“一栏正文 + 右下角一簇碎块”，强行切开会把单栏页打乱。
    """
    if len(items) < 4:
        return None
    ivs = [(b.bbox[0], b.bbox[2]) for b in items]
    xs = sorted({x for x0, x1 in ivs for x in (x0, x1)})
    center = (xs[0] + xs[-1]) / 2

    best: tuple[tuple[int, float, float], float] | None = None
    for a, b in zip(xs, xs[1:]):
        if b - a < _GUTTER_MIN:
            continue
        mid = (a + b) / 2
        left = [blk for blk, (x0, x1) in zip(items, ivs) if x1 <= mid]
        right = [blk for blk, (x0, x1) in zip(items, ivs) if x0 >= mid]
        if len(left) < _MIN_SIDE_BLOCKS or len(right) < _MIN_SIDE_BLOCKS:
            continue
        area_l = sum(_area(b) for b in left)
        area_r = sum(_area(b) for b in right)
        if max(area_l, area_r) > 0 and min(area_l, area_r) / max(area_l, area_r) < _MIN_AREA_SHARE:
            continue
        if _interleave(left, right) < _MIN_INTERLEAVE:
            continue
        spans_n = sum(1 for x0, x1 in ivs if x0 < mid < x1)
        if spans_n > len(items) * _MAX_SPAN_RATIO:
            continue
        # 先要「跨栏块最少」，再要「走廊最宽」，最后要「靠近页面中心」
        score = (spans_n, -(b - a), abs(mid - center))
        if best is None or score < best[0]:
            best = (score, mid)
    if best is None:
        return None
    mid = best[1]
    left = [b for b, (x0, x1) in zip(items, ivs) if x1 <= mid]
    right = [b for b, (x0, x1) in zip(items, ivs) if x0 >= mid]
    spans = [b for b, (x0, x1) in zip(items, ivs) if x0 < mid < x1]
    return left, right, spans


def _order_columns(left: list[Block], right: list[Block], spans: list[Block]) -> list[Block]:
    """先左后右；跨栏块按 y 分带，插在两个带之间。"""
    spans = sorted(spans, key=_ykey)

    def band(b: Block) -> int:
        return sum(1 for s in spans if s.bbox[1] <= b.bbox[1])

    out: list[Block] = []
    for k in range(len(spans) + 1):
        out.extend(sorted((b for b in left if band(b) == k), key=_ykey))
        out.extend(sorted((b for b in right if band(b) == k), key=_ykey))
        if k < len(spans):
            out.append(spans[k])
    return out


def _split_rows(items: list[Block]) -> list[list[Block]] | None:
    """按 y 方向的无覆盖走廊切成上下若干段；切不开返回 None。"""
    groups: list[list[Block]] = []
    cur: list[Block] = []
    hi = None
    for b in sorted(items, key=_ykey):
        if cur and hi is not None and b.bbox[1] - hi >= _GUTTER_MIN:
            groups.append(cur)
            cur, hi = [], None
        cur.append(b)
        hi = b.bbox[3] if hi is None else max(hi, b.bbox[3])
    if cur:
        groups.append(cur)
    return groups if len(groups) > 1 else None


def _order_region(items: list[Block], depth: int = 0) -> list[Block]:
    """递归 XY-cut：先竖切（分栏），切不动再横切（分带），都不行按 (y, x) 排。"""
    if len(items) <= 2 or depth > _MAX_DEPTH:
        return sorted(items, key=_ykey)
    cols = _split_columns(items)
    if cols:
        return _order_columns(*cols)
    rows = _split_rows(items)
    if rows:
        return [b for seg in rows for b in _order_region(seg, depth + 1)]
    return sorted(items, key=_ykey)


def _rect_order(blocks: list[Block]) -> tuple[list[Block], list[dict]]:
    """校验并按需重排页内顺序。

    页眉页脚不参与排序，保留在原生位置；其余块用二维矩形排序推导期望顺序。
    只有期望顺序与原生顺序不同才采纳，并返回差异（src_index, new_order, class）。
    """
    body = [b for b in blocks if b.layout_class not in _EDGE_CLASSES]
    ordered_body = _order_region(body)
    out: list[Block] = []
    it = iter(ordered_body)
    for b in blocks:
        out.append(b if b.layout_class in _EDGE_CLASSES else next(it))

    for i, b in enumerate(out):
        b.order = i

    native = [b.src_index for b in blocks]
    now = [b.src_index for b in out]
    if native == now:
        return out, []
    return out, [{"src_index": b.src_index, "order": i, "class": b.layout_class} for i, b in enumerate(out)]


# ---------------------------------------------------------------------------
# 结构
# ---------------------------------------------------------------------------
def _layout_hint(blocks: list[Block], width: float) -> str:
    """按 bbox 粗分 single / two-column，**只用于 dump 和 meta**，不参与排序。

    真正的分栏发生在 `_split_columns`（几何切分的结果），这里只是给页面一个便于阅读的标签。
    只数正文块：页眉页脚在页面两端，混进来会把单栏页误标成双栏（Transformer 就中过）。
    """
    body = [b for b in blocks if b.layout_class not in _EDGE_CLASSES]
    left = sum(1 for b in body if b.bbox[2] <= width * 0.55)
    right = sum(1 for b in body if b.bbox[0] >= width * 0.45)
    return "two-column" if left >= 2 and right >= 2 else "single"


def _build_sections(doc: Document) -> list[Section]:
    """`heading` / `title` 块开章节；其余按 in_body_flow 归属到当前章节。

    level 原样用库给的 `#` 数（跳级、同层都照实保留），栈只决定 path，不改 level。
    """
    sections: list[Section] = []
    cur = Section(id="front", title="(front matter)", level=1, page_start=1, path="front")
    sections.append(cur)
    stack: list[tuple[int, str]] = []

    for page in doc.pages:
        for b in page.blocks:
            if b.kind in (KIND_HEADING, KIND_TITLE) and b.heading_level:
                while stack and stack[-1][0] >= b.heading_level:
                    stack.pop()
                title = _heading_title(b.text)
                if not title:
                    continue
                path = " / ".join([t for _, t in stack] + [title])
                stack.append((b.heading_level, title))
                sec = Section(
                    id=_unique_id(_section_id(title), sections),
                    title=title,
                    level=b.heading_level,
                    page_start=b.page,
                    page_end=b.page,
                    path=path,
                    is_reference=title.lower() in _REF_TITLES,
                )
                sections.append(sec)
                sec.block_ids.append(b.id)
                cur = sec
            elif in_body_flow(b.kind) and b.text:
                cur.block_ids.append(b.id)
                cur.page_end = max(cur.page_end, b.page)

    for sec in sections:
        sec.page_end = max(sec.page_end, sec.page_start)

    # 父节页范围要覆盖后代：标题只给父节定起点，正文块却记在当前（子）节上。
    # 不做这一步，`4` 会显示 p5–5，而 4.1–4.4 实际到 p7；get_outline 与 read_section 都会误报。
    stack: list[Section] = []
    for sec in sections:
        while stack and stack[-1].level >= sec.level:
            stack.pop()
        for parent in stack:
            parent.page_end = max(parent.page_end, sec.page_start, sec.page_end)
        stack.append(sec)

    return [s for s in sections if s.block_ids]


def _title_of(doc: Document) -> str:
    """文档标题 = 第一个 `title` 块（按页码、y）；没有就留空，不猜首页顶部。

    库可能把标题标成 `title`，也可能标成 `section-header`（Transformer 就是后者）；
    后者会作为普通章节出现，`doc.title` 仍留空——宁可缺，不要编。
    """
    titled = sorted(
        (b for b in doc.blocks() if b.kind == KIND_TITLE),
        key=lambda b: (b.page, b.bbox[1]),
    )
    return _heading_title(titled[0].text) if titled else ""


def _printed_pages(pages: list[Page]) -> None:
    """印刷页码只认 **page-footer** 里的纯数字，取最靠下的一块。

    不看 page-header：页眉里的数字可能是章节号/图号。拿不到就留 None，不猜。
    """
    for page in pages:
        for b in sorted(page.blocks, key=lambda x: x.bbox[3], reverse=True):
            if b.layout_class != "page-footer":
                continue
            m = _PAGE_NUM_RE.match(b.text)
            if m:
                page.printed_page = int(m.group(1))
                break


def _level_jumps(doc: Document) -> list[dict]:
    """只观测不修正：按文档顺序走标题栈，记录「跳级」（子级 > 父级 + 1）。

    层级是库按字号排名给的（原样映射成 `#` 数），跳级是真实的序列化结果，
    这里只负责让它可见，不动 IR。
    """
    jumps: list[dict] = []
    stack: list[int] = []
    for page in doc.pages:
        for b in page.blocks:
            if b.kind not in (KIND_HEADING, KIND_TITLE) or not b.heading_level:
                continue
            level = b.heading_level
            while stack and stack[-1] >= level:
                stack.pop()
            if stack and level > stack[-1] + 1:
                jumps.append(
                    {
                        "page": b.page,
                        "level": level,
                        "parent_level": stack[-1],
                        "title": _heading_title(b.text)[:60],
                    }
                )
            stack.append(level)
    return jumps


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
_LAYOUT_KWARGS = dict(
    page_chunks=True,
    use_ocr=True,      # 默认值：只对有图无字的扫描页做 OCR
    force_ocr=False,
    force_text=False,  # 图/公式区域不提取文字，改存图片
    image_format="png",
    dpi=200,           # 150 的小字对视觉模型偏糊
    table_output="html",  # 保住 colspan/rowspan，pipe 表扛不住合并单元格
)


def parse_pdf(
    path: str | Path,
    doc_id: str | None = None,
    image_dir: str | Path | None = None,
    warmup: bool = True,
) -> Document:
    """PDF → Document，结构来自 PyMuPDF 2.x 的版面模型。

    图片与公式区域不 OCR：裁成 PNG 存进 `image_dir`（默认 `out/images/<stem>/`），
    块文本里留 `![](路径)`，这样页面视图能告诉模型「这里有图、文件在哪」。

    `warmup`：库在进程内**首次**调用 `to_markdown` 与后续调用的版面结果略有差异
    （实测 ResNet p1 是 20 vs 17 个 box，作者行拆分/合并），且影响后续所有文档。
    正式解析前先单独解析第 1 页并丢弃，结果就固定为「后续调用」那一版；代价约 1 秒。
    """
    path = Path(path)
    image_dir = Path(image_dir) if image_dir else Path("out/images") / path.stem
    image_dir.mkdir(parents=True, exist_ok=True)
    # 库按 `<pdf 文件名>-页-序号.png` 命名；box 序号会随版面版本变化，清掉本文件的旧图，
    # 避免目录里留下不再被任何块引用、但看起来有效的老图。
    for stale in image_dir.glob(f"{path.name}-*.png"):
        stale.unlink()
    pdf = pymupdf.open(str(path))
    # 只为控制台干净 + 留档，不影响数据：库的进度/OCR 提示走 PyMuPDF 的消息流，
    # 不经过 Python 的 sys.stdout（只用 redirect_stdout 仍会打到终端），所以两处都要拦。
    messages = io.StringIO()
    pymupdf.set_messages(stream=messages)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if warmup and pdf.page_count:
                # 预热不写图：只为触发库的内部初始化，结果丢弃
                pdf.to_markdown(pages=[0], write_images=False, **_LAYOUT_KWARGS)
            pages_md = pdf.to_markdown(
                write_images=True,
                image_path=str(image_dir),
                **_LAYOUT_KWARGS,
            )
    finally:
        pymupdf.set_messages(stream=sys.stdout)

    pages: list[Page] = []
    order_fixes: dict[int, list[dict]] = {}
    unboxed_chars = 0
    for chunk in pages_md:
        pno = int(chunk["metadata"]["page_number"])
        rect = pdf[pno - 1].rect
        boxes = chunk.get("page_boxes") or []
        if not boxes and chunk["text"].strip():
            # 理论上不可能（pos 由已渲染字符串长度累加），真出现只记数，不造 bbox
            unboxed_chars += len(chunk["text"])
        blocks = _blocks_for_page(pno, chunk["text"], boxes)
        blocks, fixes = _rect_order(blocks)
        if fixes:
            order_fixes[pno] = fixes
        pages.append(
            Page(
                page_no=pno,
                width=rect.width,
                height=rect.height,
                layout=_layout_hint(blocks, rect.width),
                blocks=blocks,
            )
        )
    version = pymupdf.__version__
    pdf.close()

    doc = Document(doc_id=doc_id or path.stem, path=str(path), pages=pages)
    _printed_pages(pages)
    doc.title = _title_of(doc)
    doc.sections = _build_sections(doc)

    kinds = Counter(b.kind for b in doc.blocks())
    unknown = sorted({b.layout_class for b in doc.blocks()} - set(_CLASS_TO_KIND))
    doc.meta.update(
        {
            "backend": "pymupdf",
            "pymupdf_version": version,
            "parse_messages": messages.getvalue().strip(),
            "layouts": Counter(p.layout for p in pages).most_common(),
            "n_footnotes": kinds[KIND_FOOTNOTE],
            "n_tables": kinds[KIND_TABLE],
            "images_dir": str(image_dir),
            "n_images": kinds[KIND_IMAGE] + kinds[KIND_FORMULA],
            "warmup": warmup,
            "n_sections": len(doc.sections),
            "n_reference_blocks": sum(len(s.block_ids) for s in doc.sections if s.is_reference),
            "printed_offset": _infer_printed_offset(pages),
            "order_fixes": order_fixes,
            "level_jumps": _level_jumps(doc),
            "unknown_classes": unknown,
            "unboxed_chars": unboxed_chars,
        }
    )
    return doc