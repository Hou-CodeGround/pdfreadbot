"""工具层：把「文档能力」包装成模型可调用的窄接口。

设计约束：

- **窄而正交**：一个工具只做一件事，不做 `ask_pdf(question)` 这种黑盒；
- **可引用**：返回值带定位锚点（块级 `page` + `block_id`；章节级 `section_id` + 页码范围）；
- **可失败且可读**：错误信息本身是给模型看的提示（`hint` 字段）；
- **结果可控**：read 类单次返回的整条 ToolResult 有 JSON 体积上限（含 `data` / `meta`），
  超出就按页边界截断，并在 `meta` 里标记 `truncated` / `omitted_blocks` / `remaining_pages`；
  `get_outline` 是导航地图，恒完整返回。

统一返回结构：

    成功: {"ok": true,  "data": {...}, "meta": {...}}
    失败: {"ok": false, "error": "...", "hint": "..."}

统一信封让模型区分成功与失败，让程序机械地校验引用页码，并使 trace 能按实际序列化结果统计体积。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .index import DocStore

MAX_READ_CHARS = 15000      # 单条 read 结果的 JSON 上限（含 data/meta，约 5k token）；页原子截断，不再按块裁剪
WHOLE_DOC_MAX_CHARS = 60000  # 整读闸门：完整 ToolResult JSON 超过此字符数（约 18k token，≈15 页）就拒绝，不截断


def _page_ranges(pages: list[int]) -> str:
    """[5,6,7,9] -> "5-7,9"：告诉模型还有哪些页没读，保持紧凑。"""
    ordered = sorted(set(pages))
    if not ordered:
        return ""
    spans: list[str] = []
    start = prev = ordered[0]
    for p in ordered[1:]:
        if p == prev + 1:
            prev = p
            continue
        spans.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = p
    spans.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(spans)


def _resume_hint(start: int, end: int) -> str:
    """续读建议：一页就只给 page_start，多页才带 page_end。"""
    if start == end:
        return f"read_page(page_start={start})"
    return f"read_page(page_start={start}, page_end={end})"


# ---------------------------------------------------------------------------
# 返回结构
# ---------------------------------------------------------------------------
@dataclass
class ToolResult:
    """模型可见的结果信封；实际返回块由工具调用元组单独携带，不序列化进模型消息。"""

    ok: bool
    data: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    hint: str = ""

    def to_payload(self) -> dict[str, Any]:
        """喂给模型的内容：字段名短，但语义完整。锚点都在 data 里，不再单设冗余 anchor。"""
        if not self.ok:
            return {"ok": False, "error": self.error, "hint": self.hint}
        out: dict[str, Any] = {"ok": True, "data": self.data or {}}
        if self.meta:
            out["meta"] = self.meta
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class ToolError(Exception):
    """工具的可预期失败：message 给模型看，hint 告诉它下一步该干什么。"""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass
class RunToolState:
    """单轮工具状态；读工具登记访问，submit_answer 校验访问并写入答案与引用。"""

    accessed_blocks: set[str] = field(default_factory=set)
    answer: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ToolLimits:
    """单次工具调用的动态额度；工具边界仍应用基础上限。"""

    read_chars_limit: int = MAX_READ_CHARS
    whole_doc_chars_limit: int = WHOLE_DOC_MAX_CHARS


def _fit_prefix(build: Callable[[int], tuple[ToolResult, list[str]]], total: int, budget: int) -> int:
    """最长前缀，使整条 ToolResult JSON 不超过 budget；首个单元超限则失败，不用空成功诱导重读。"""
    # 无可读内容时允许返回空结果，但其 data/meta 信封也不能超过硬预算。
    if total == 0:
        empty_chars = len(build(0)[0].to_json())
        if empty_chars > budget:
            raise ToolError(f"读取结果 {empty_chars} 字符超过读取预算 {budget}",
                            "当前预算连空结果元数据也无法容纳；下一步有更多预算时再读取")
        return 0
    n = 0
    for i in range(1, total + 1):
        result_chars = len(build(i)[0].to_json())
        if result_chars > budget:
            if i == 1:
                raise ToolError(
                    f"首个页单元完整结果 {result_chars} 字符超过读取预算 {budget}",
                    "缩小页范围或改读更小子节；若单个页单元仍超限，当前工具无法读取，勿重复同参调用",
                )
            break
        n = i
    return n


def _read_page_result(
    *,
    pages: list[dict[str, Any]],
    text_chars: list[int],
    n: int,
    start: int,
    end: int,
    raw_end: int,
) -> tuple[ToolResult, list[str]]:
    kept = pages[:n]
    rest = pages[n:]
    data = {"pages": kept}
    meta: dict[str, Any] = {
        "n_pages": len(kept),
        "chars": sum(text_chars[:n]),
        "payload_chars": len(json.dumps(data, ensure_ascii=False)),
        "truncated": bool(rest or end < raw_end),
    }
    if rest:
        meta["omitted_blocks"] = sum(len(q["blocks"]) for q in rest)  # pages 只含非空块
        meta["remaining_pages"] = _page_ranges([q["page"] for q in rest])
    if end < raw_end:
        meta["page_end_clamped"] = end

    notes: list[str] = []
    if rest:
        resume = rest[0]["page"]
        notes.append(
            f"超出单次预算；未读 p{meta['remaining_pages']}；"
            f"用 {_resume_hint(resume, rest[-1]['page'])} 续读"
        )
    returned = {q["page"] for q in kept}
    read_until = rest[0]["page"] - 1 if rest else end
    if any(p not in returned for p in range(start, read_until + 1)):
        notes.append("部分页没有可读文本，只返回了有文本的页")
    if notes:
        meta["note"] = "；".join(notes)
    return ToolResult(ok=True, data=data, meta=meta), [
        b["block_id"] for p in kept for b in p["blocks"]
    ]


def _read_section_result(
    payload: dict[str, Any],
    groups: list[list[dict[str, Any]]],
    group_text: list[int],
    n: int,
) -> tuple[ToolResult, list[str]]:
    sec = payload["section"]
    kept = [b for g in groups[:n] for b in g]
    rest = [b for g in groups[n:] for b in g]
    # path 在单节结果里只出现一次（get_outline 是每节重复祖先链，才去掉），保留它标明上下文
    info = {k: sec[k] for k in ("section_id", "title", "level", "path", "pages")}
    # pages 反映本次 include_subsections 的覆盖范围：只读本节时不能拿回卷到子节的页码范围
    if groups:
        own_pages = [b["page"] for g in groups for b in g]
        info["pages"] = [min(own_pages), max(own_pages)]
    if sec["is_reference"]:
        info["is_reference"] = True
    data = {"section": info, "blocks": kept}
    meta: dict[str, Any] = {
        "n_sections": len(payload["sections"]),
        "n_blocks": len(kept),
        "chars": sum(group_text[:n]),
        "payload_chars": len(json.dumps(data, ensure_ascii=False)),
        "truncated": bool(rest),
    }

    notes: list[str] = []
    if rest:
        meta["omitted_blocks"] = len(rest)
        meta["remaining_pages"] = _page_ranges([b["page"] for b in rest])
        notes.append(
            f"超出单次预算；未读 p{meta['remaining_pages']}；"
            f"用 {_resume_hint(rest[0]['page'], rest[-1]['page'])} 续读，或改读子节"
        )
    if notes:
        meta["note"] = "；".join(notes)
    return ToolResult(ok=True, data=data, meta=meta), [b["block_id"] for b in kept]


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------
def _get_outline(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """返回完整章节树供模型先建全局地图；目录是导航数据，恒完整返回、不截断。"""
    outline = store.outline()
    sections = outline["sections"]
    return ToolResult(
        ok=True,
        data={"title": outline["title"], "n_pages": outline["n_pages"], "sections": sections},
        meta={"truncated": False, "n_sections": len(sections)},
    ), []


def _search(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """按关键词检索块内片段，返回块级命中（block_id / page / section_id / snippet / score），按块去重。

    不登记访问账本：snippet 是 240 字符预览窗而非块全文，定位不等于阅读。
    中文查询返回提示而非空命中。
    """
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolError("query 不能为空", "给 1~5 个关键词，比如 'masked language model'")
    k = _as_int(args.get("k", 5), default=5, lo=1, hi=10)
    raw_section = args.get("section_id")
    section_id = str(raw_section).strip() if raw_section else None
    if section_id and not store.section_exists(section_id):
        raise ToolError(f"章节 {section_id} 不存在", "先 get_outline 拿 section_id")

    hits, note = store.search(query, k=k, section_id=section_id)
    meta: dict[str, Any] = {"k": k, "n_hits": len(hits)}
    if note:
        meta["note"] = note
    return ToolResult(
        ok=True,
        data={"query": query, "results": hits},
        meta=meta,
    ), []


def _read_page(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """按页码读整页原始内容块（含表格、脚注、公式/图片链接、页眉页脚）。

    以页为原子单元按有效预算截断，首个页单元也装不下则失败；meta.remaining_pages 列未读页供续读，实际返回块随结果返回并登记访问。
    """
    start = _as_int(args.get("page_start"), default=0, lo=1, hi=10**6)
    if start == 0:
        raise ToolError("缺少 page_start", "页码从 1 开始；不知道页码就先 search 或 get_outline")
    if start > store.n_pages:
        raise ToolError(
            f"page {start} 超出范围（本文件共 {store.n_pages} 页）",
            "get_outline 里的 pages 字段就是可用范围",
        )
    raw_end = _as_int(args.get("page_end", start), default=start, lo=start, hi=10**6)
    end = min(raw_end, store.n_pages)

    pages: list[dict[str, Any]] = []
    text_chars: list[int] = []
    for p in store.read_pages(start, end):
        # 块尾的 "\n\n" 是 markdown 分隔符，不是内容；不再按块裁剪（页原子截断已封顶）
        rendered = [{**b, "text": b["text"].strip()} for b in p["blocks"] if b["text"].strip()]
        if rendered:  # 块文本全为空白的页不进入预算和续读页码（图片块带 ![](路径) 文本，不算空页）
            pages.append({"page": p["page"], "blocks": rendered})
            text_chars.append(sum(len(b["text"]) for b in rendered))

    budget = min(MAX_READ_CHARS, limits.read_chars_limit)

    def build(n: int) -> tuple[ToolResult, list[str]]:
        return _read_page_result(
            pages=pages,
            text_chars=text_chars,
            n=n,
            start=start,
            end=end,
            raw_end=raw_end,
        )

    n = _fit_prefix(build, len(pages), budget)
    result, returned_blocks = build(n)
    ctx.accessed_blocks.update(returned_blocks)
    return result, returned_blocks


def _read_section(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """按章节读正文流，默认含子节。

    节内按页分组、以页为步长按有效预算截断，首个页组也装不下则失败；
    meta.remaining_pages 供续读或改读更小子节；实际返回块随结果返回并登记访问。
    """
    section_id = str(args.get("section_id") or "").strip()
    if not section_id:
        raise ToolError("缺少 section_id", "section_id 来自 get_outline，比如 '3.1'")
    include = _as_bool(args.get("include_subsections"), default=True)

    payload = store.read_section(section_id, include_subsections=include)
    if payload is None:
        raise ToolError(f"章节 {section_id} 不存在", "先 get_outline 拿 section_id")

    blocks = [b for b in payload["blocks"] if b["text"].strip()]
    # 先按页切段（块序里页码单调不减）：预算以页为步长截断，续读不会重复。
    groups: list[list[dict[str, Any]]] = []
    group_text: list[int] = []
    for b in blocks:
        text = b["text"].strip()
        if not groups or groups[-1][0]["page"] != b["page"]:
            groups.append([])
            group_text.append(0)
        groups[-1].append({**b, "text": text})
        group_text[-1] += len(text)

    budget = min(MAX_READ_CHARS, limits.read_chars_limit)

    def build(n: int) -> tuple[ToolResult, list[str]]:
        return _read_section_result(payload, groups, group_text, n)

    n = _fit_prefix(build, len(groups), budget)
    result, returned_blocks = build(n)
    ctx.accessed_blocks.update(returned_blocks)
    return result, returned_blocks


def _load_whole_doc(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """短论文一次读全：按页拼接块文本重建全文 markdown (不包括无可读文本的页)，注入页码标记供引用定位。

    块文本本就是 `page_md` 的逐字切片（pymupdf_parser），无需重新解析。
    完整 ToolResult JSON 超过 `WHOLE_DOC_MAX_CHARS` 直接拒绝（不截断）：长文整读会撑爆上下文，
    且如果全文每步重发，token 放大显著——改用 search + read 选择性阅读。
    实际返回块随结果返回并登记访问，引用访问校验（被引块须读过）随之满足。
    """
    parts: list[str] = []
    returned_blocks: list[str] = []
    n_pages = 0
    for p in store.read_pages(1, store.n_pages):
        body = "\n\n".join(b["text"].strip() for b in p["blocks"] if b["text"].strip())
        if not body:  # 无可读文本的页不进全文，也不记访问
            continue
        parts.append(f"--- page {p['page']} ---\n\n{body}")
        returned_blocks.extend(b["block_id"] for b in p["blocks"] if b["text"].strip())
        n_pages += 1
    full = "\n\n".join(parts)
    result = ToolResult(
        ok=True,
        data={"markdown": full, "n_pages": n_pages},
        meta={"chars": len(full), "truncated": False},
    )
    budget = min(WHOLE_DOC_MAX_CHARS, limits.whole_doc_chars_limit)
    payload_chars = len(result.to_json())
    # 预算按最终注入模型的完整 JSON 计算；meta.chars 仅描述正文长度。
    if payload_chars > budget:
        raise ToolError(
            f"完整结果 {payload_chars} 字符超过整读预算 {budget}",
            "长论文不要整读；用目录选择小范围或 search 定位关键词，再 read_page / read_section 选择性阅读",
        )
    ctx.accessed_blocks.update(returned_blocks)
    return result, returned_blocks


def _norm_text(s: str) -> str:
    """quote 软校验归一化：去掉断行连字符（repre-\\nsentation）、省略号、折叠空白；不改大小写。

    省略号是 `_snippet` 截窗时加的标记，不是原文；模型直接抄预览片段时常带上它。
    """
    s = s.replace("-\n", "").replace("-\r\n", "").replace("…", "")
    return re.sub(r"\s+", " ", s).strip()


def _page_touched(store: DocStore, page: int, accessed: set[str]) -> bool:
    """page-only 引用的判据：该页是否有块被读过（访问口径）。

    按块集合派生，不另存页级状态。判据与 page 锚点的粒度一致：page 只声明「证据在这一页」，
    不声明「整页读完」；read_section 只登记节内块，若要求整页读完，多数合法的节读引用会被误标，
    且含图片/页眉页脚的页永远无法通过。要精确到块，引用里补 block_id 即可。
    """
    return any(
        b["block_id"] in accessed
        for p in store.read_pages(page, page)
        for b in p["blocks"]
    )


def _submit_answer(store: DocStore, args: dict[str, Any], ctx: RunToolState, limits: ToolLimits) -> tuple[ToolResult, list[str]]:
    """提交答案。校验分两档：

    硬校验（拒绝整份）：page 真实存在；block_id 若给出须存在且与 page 一致；
    引用必须落在本次会话读过的锚点上（block_id 查块，page-only 查该页是否有块读过）。
    软校验（只记 meta，不拒绝）：quote 是否原文逐字命中。

    访问校验是硬的：没读过就引用属伪造定位，让模型先读再提交；quote 仍软，因为
    PDF 断行/标记会导致逐字不等，硬拒会误伤正确引用。
    """
    answer = str(args.get("answer") or "").strip()
    if not answer:
        raise ToolError("answer 不能为空", "把结论写进 answer 再提交")

    raw = args.get("citations")
    if not isinstance(raw, list) or not raw:
        raise ToolError(
            "citations 不能为空",
            "每条结论都要给锚点：例如 [{\"page\": 4, \"block_id\": \"p4_b01\", \"quote\": \"原文短句\"}]，"
            "page 来自 read_page / read_section / load_whole_doc 返回的页码或页标记",
        )

    citations: list[dict[str, Any]] = []
    invalid: list[str] = []
    unverified_quotes: list[str] = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            invalid.append(f"#{i} 不是对象")
            continue
        page = _as_int(c.get("page", 0), default=0, lo=0, hi=10**6)
        if not (1 <= page <= store.n_pages):
            invalid.append(f"#{i} page={page} 不存在（范围 1~{store.n_pages}）")
            continue
        # block_id：可选展示句柄，校验存在 + 页一致（不作证据校验）
        block_id = str(c.get("block_id") or "")
        binfo = store.block(block_id) if block_id else None
        if block_id and binfo is None:
            invalid.append(f"#{i} block_id={block_id} 不存在")
            continue
        if binfo and binfo["page"] != page:
            invalid.append(f"#{i} page={page} 与 block {block_id} 所在页 {binfo['page']} 不符")
            continue
        # L2 过程访问（硬校验）：带 block_id 时精确到块；只给 page 时看该页是否有块读过
        if binfo:
            if block_id not in ctx.accessed_blocks:
                invalid.append(f"#{i} block_id={block_id} 本次会话没有读过该块")
                continue
        elif not _page_touched(store, page, ctx.accessed_blocks):
            invalid.append(f"#{i} page={page} 本次会话没有读过该页")
            continue
        # quote：原文软校验，不命中只标记不拒绝（PDF 断行/标记可能导致逐字不等）
        quote = str(c.get("quote") or "")
        if quote:
            source = binfo["text"] if binfo else store.page_text(page)
            if _norm_text(quote) not in _norm_text(source):
                unverified_quotes.append(f"#{i} quote 未在原文逐字命中")
        citations.append({"page": page, "block_id": block_id, "quote": quote})

    if invalid:
        raise ToolError(
            "引用不合法：" + "; ".join(invalid),
            "引用前必须先读：read_page 读整页、read_section 读整节、load_whole_doc 读全文，"
            "用它们返回的 page/block_id；search 只给片段，不算读过。"
            "page 必填且须真实存在，quote 可选原文短句",
        )

    ctx.answer = answer
    ctx.citations = citations
    return ToolResult(
        ok=True,
        data={"accepted": True, "answer": answer, "citations": citations},
        meta={"n_citations": len(citations), "unverified_quotes": unverified_quotes},
    ), []


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
def _as_int(value: Any, *, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, n))


def _as_bool(value: Any, *, default: bool) -> bool:
    """工具的布尔参数：模型常把 false 写成字符串，不能只靠 bool()。"""
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "off"}
    return bool(value)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[DocStore, dict[str, Any], RunToolState, ToolLimits], tuple[ToolResult, list[str]]]

    def schema(self) -> dict[str, Any]:
        """OpenAI function calling 的 schema 格式（各家 SDK 通用这一层）。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


TOOLS: tuple[Tool, ...] = (
    Tool(
        name="get_outline",
        description=(
            "拿到论文的完整章节树（section_id / 标题 / 层级 / 页码范围），始终全量返回、不截断。先看地图再检索，比盲目搜索省事。"
            "is_reference=true 是参考文献区，检索默认跳过，但可以用 read_section 读。"
        ),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=_get_outline,
    ),
    Tool(
        name="search",
        description=(
            "按关键词检索片段，只返回片段与定位（block_id / section_id / 页码），不返回全文。"
            "命中后需要上下文时，用 read_page 读那几页，或 read_section 读整节。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "关键词，空格分隔；不要写整句问题"},
                "k": {"type": "integer", "description": "返回条数，默认 5，最大 10"},
                "section_id": {
                    "type": "string",
                    "description": "可选：只在某一节（含其子节）里搜，比如 '3.1'",
                },
            },
            "required": ["query"],
        },
        handler=_search,
    ),
    Tool(
        name="read_page",
        description=(
            "按页码读取整页的原始内容块（含表格、脚注、公式/图片链接、页眉页脚）。"
            "用于补读 search 命中的页，或核对表格/实验设置这类必须看原文的地方。"
            "单次返回体积有上限，超出会按页截断，并在 meta.remaining_pages 里给出未读页。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "page_start": {"type": "integer", "description": "起始页，从 1 开始"},
                "page_end": {"type": "integer", "description": "结束页（含），默认等于 page_start"},
            },
            "required": ["page_start"],
        },
        handler=_read_page,
    ),
    Tool(
        name="read_section",
        description=(
            "按章节读正文流，默认连同子节一起返回（读 '4' 会拿到 4.1–4.4），比 read_page 语义化。"
            "表格与脚注也属于正文流；公式/图片不在其中，read_page 里它们只是图片链接。"
            "单次返回体积有上限，截断时 meta.remaining_pages 列出未读页。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "section_id": {
                    "type": "string",
                    "description": "章节 section_id，来自 get_outline，比如 '3.1'",
                },
                "include_subsections": {
                    "type": "boolean",
                    "description": "是否包含子节，默认 true；只读本节自己的正文时设 false",
                },
            },
            "required": ["section_id"],
        },
        handler=_read_section,
    ),
    Tool(
        name="load_whole_doc",
        description=(
            "一次性返回全文 markdown (不包括无可读文本的页)，按页用 '--- page N ---' 标记分隔（引用时据此填 page）。"
            "仅当完整返回结果在体积预算内才返回；超出会拒绝，请改用 search 定位 + read_page / read_section 选择性阅读。"
            "适合短论文一次读全，省去多步检索。"
        ),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=_load_whole_doc,
    ),
    Tool(
        name="submit_answer",
        description=(
            "提交最终答案并结束任务。答案里的每个结论都要能在 citations 里找到出处；"
            "引用只能指向本次会话读过的页/块（read_page、read_section、load_whole_doc 返回的），"
            "search 只给片段、不算读过；引用没读过的页或块会被拒绝。证据不足时明确说明缺什么，不要编。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "给用户的最终回答"},
                "citations": {
                    "type": "array",
                    "description": "证据锚点列表，至少一条",
                    "items": {
                        "type": "object",
                        "properties": {
                            "page": {"type": "integer", "description": "必填，证据所在页（1 起）"},
                            "quote": {"type": "string", "description": "可选，原文短句（逐字复制，用于校验与展示）"},
                            "block_id": {"type": "string", "description": "可选，展示句柄，原样用 read_page/read_section/search 返回的 block_id"},
                        },
                        "required": ["page"],
                    },
                },
            },
            "required": ["answer", "citations"],
        },
        handler=_submit_answer,
    ),
)


class ToolRegistry:
    """按名字调用工具 + 统一错误处理。

    主循环只需要碰两个方法：`schemas()` 拿给模型的工具列表，`run()` 执行一次调用。
    """

    def __init__(self, store: DocStore):
        self.store = store
        self._by_name = {t.name: t for t in TOOLS}

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in TOOLS]

    def run(self, name: str, args: dict[str, Any] | str,
            ctx: RunToolState | None = None,
            limits: ToolLimits | None = None) -> tuple[ToolResult, list[str]]:
        """返回模型结果与本次实际返回的全文块；后者供事件审计，非读工具恒为空。"""
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError as exc:
                return ToolResult(
                    ok=False,
                    error=f"参数不是合法 JSON：{exc}",
                    hint='参数必须是对象，例如 {"query": "masked lm"}',
                ), []
        if not isinstance(args, dict):
            return ToolResult(ok=False, error="参数必须是对象", hint="检查工具调用的 arguments 字段"), []

        tool = self._by_name.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                error=f"未知工具 {name}",
                hint="可用工具：" + ", ".join(self._by_name),
            ), []

        try:
            result = tool.handler(self.store, args, ctx or RunToolState(), limits or ToolLimits())
        except ToolError as exc:
            result = ToolResult(ok=False, error=exc.message, hint=exc.hint), []
        except Exception as exc:  # 运行时 bug：也要回给模型，而不是把整个循环崩掉
            result = ToolResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                hint="这是工具内部的 bug，换别的工具继续，或让用户看 trace",
            ), []

        return result
