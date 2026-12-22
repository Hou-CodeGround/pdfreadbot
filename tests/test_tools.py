"""工具层测试：信封格式、参数兜底、错误是否「可读」。

这些测试只覆盖工具边界，不评估模型能否正确选择或组合工具。
这一层只保证：给定任意参数，工具都返回结构合法、人能看懂的结果。
"""

from __future__ import annotations

import json

import pytest

from pdfreadbot.ir import KIND_FOOTNOTE, KIND_IMAGE
from pdfreadbot.tools import (
    MAX_READ_CHARS,
    TOOLS,
    WHOLE_DOC_MAX_CHARS,
    RunToolState,
    ToolLimits,
    ToolRegistry,
    _page_ranges,
)


def _first_page(ranges: str) -> int:
    """remaining_pages 形如 "5-7,9" -> 5。"""
    return int(ranges.split(",")[0].split("-")[0])


@pytest.fixture
def registry(bert_store):
    return ToolRegistry(bert_store)


@pytest.fixture
def section_budget(monkeypatch):
    """截断契约测试的参数化预算：只要求「fixture 章节超预算」，与生产常量解耦。

    生产 MAX_READ_CHARS 是可调的体积参数；测试若直接沿用它，调生产值就会让
    「fixture 必超预算」的前提失效。这里固定一个装得下 fixture 首页组、
    又小于整节体积的预算，使截断契约稳定可测（断言语义不变，只是预算来源受控）。
    """
    budget = 8000
    monkeypatch.setattr("pdfreadbot.tools.MAX_READ_CHARS", budget)
    return budget


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
def test_tool_schemas(registry):
    schemas = registry.schemas()
    assert len(schemas) == len(TOOLS) == 6
    names = {s["function"]["name"] for s in schemas}
    assert names == {
        "get_outline", "search", "read_page", "read_section", "load_whole_doc", "submit_answer",
    }
    for s in schemas:
        assert s["type"] == "function"
        assert s["function"]["description"]
        assert s["function"]["parameters"]["type"] == "object"


# ---------------------------------------------------------------------------
# get_outline
# ---------------------------------------------------------------------------
def test_get_outline(registry):
    r, returned_blocks = registry.run("get_outline", {})
    assert r.ok
    assert returned_blocks == []
    payload = r.to_payload()
    assert payload["ok"] is True
    assert payload["data"]["sections"]
    assert payload["meta"]["n_sections"] >= 10
    # 常见论文的 35 节左右应该完整返回，不能被预算误伤
    assert payload["meta"]["truncated"] is False
    assert len(payload["data"]["sections"]) == payload["meta"]["n_sections"]
    assert all("section_id" in s and "pages" in s for s in payload["data"]["sections"])


def test_get_outline_always_full():
    """目录是导航数据，恒完整返回；正文检索只返回命中章节，不能用它反推完整章节树。"""

    class FakeStore:
        n_pages = 1

        @staticmethod
        def outline():
            return {
                "title": "long",
                "n_pages": 1,
                "sections": [
                    {"section_id": str(i), "title": "x" * 300, "level": 1, "pages": [1, 1]}
                    for i in range(100)
                ],
            }

    r, _ = ToolRegistry(FakeStore()).run("get_outline", {})
    assert r.ok
    assert r.meta["truncated"] is False
    assert len(r.data["sections"]) == r.meta["n_sections"] == 100


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def test_search_envelope(registry):
    r, returned_blocks = registry.run("search", {"query": "masked language model", "k": 3})
    assert r.ok
    assert returned_blocks == []
    d = r.to_payload()["data"]
    assert 0 < len(d["results"]) <= 3
    hit = d["results"][0]
    assert {"block_id", "page", "section_id", "snippet", "score"} <= set(hit)


def test_search_k_clamped(registry):
    r, _ = registry.run("search", {"query": "bert", "k": 999})
    assert r.ok
    assert r.meta["k"] == 10  # 上限 10，防止模型一次要 200 条


def test_search_empty_query(registry):
    r, _ = registry.run("search", {"query": "   "})
    assert not r.ok
    assert "query" in r.error
    assert r.hint, "错误必须带下一步建议"


def test_search_unknown_section(registry):
    r, _ = registry.run("search", {"query": "bert", "section_id": "9.9"})
    assert not r.ok
    assert "get_outline" in r.hint


# ---------------------------------------------------------------------------
# read_page
# ---------------------------------------------------------------------------
def test_read_page_basic(registry):
    r, returned_blocks = registry.run("read_page", {"page_start": 4})
    assert r.ok
    page = r.to_payload()["data"]["pages"][0]
    assert page["page"] == 4 and page["blocks"]
    assert returned_blocks == [b["block_id"] for b in page["blocks"]]
    assert "returned_blocks" not in r.to_payload()

    # 图片区域：工具里只给 `![](路径)`，让模型知道图在哪（内容交给视觉工具）
    r, _ = registry.run("read_page", {"page_start": 3})
    pics = [b for b in r.to_payload()["data"]["pages"][0]["blocks"] if b["kind"] == KIND_IMAGE]
    assert pics and all(b["text"].strip().startswith("![](") for b in pics)


def test_read_page_out_of_range(registry):
    r, _ = registry.run("read_page", {"page_start": 999})
    assert not r.ok
    assert "超出范围" in r.error
    assert "pages" in r.hint


def test_read_page_missing_page(registry):
    r, _ = registry.run("read_page", {})
    assert not r.ok
    assert "page_start" in r.error


def test_page_ranges_compact():
    assert _page_ranges([]) == ""
    assert _page_ranges([5]) == "5"
    assert _page_ranges([5, 6, 7]) == "5-7"
    assert _page_ranges([5, 7, 8, 10]) == "5,7-8,10"


def test_read_page_budget(registry):
    # 一次要整篇：必须被预算截住，并告诉调用方真实读到了哪页
    r, _ = registry.run("read_page", {"page_start": 1, "page_end": 999})
    assert r.ok
    # 预算按返回内容的 JSON 算，不是只算正文
    assert r.meta["payload_chars"] <= MAX_READ_CHARS
    assert r.meta["payload_chars"] > r.meta["chars"]
    assert r.meta["truncated"] is True
    assert r.meta["page_end_clamped"] == registry.store.n_pages
    returned = {p["page"] for p in r.data["pages"]}
    rest = [p["page"] for p in registry.store.read_pages(1, registry.store.n_pages) if p["page"] not in returned]
    assert r.meta["remaining_pages"] == _page_ranges(rest)
    assert "read_page" in r.meta["note"]
    assert len(r.to_json()) <= MAX_READ_CHARS


@pytest.mark.parametrize("name,args", [
    ("read_page", {"page_start": 1, "page_end": 16}),
    ("read_section", {"section_id": "references"}),
])
@pytest.mark.parametrize("remaining", [8000, 120000])
def test_read_tools_apply_static_and_remaining_limits(bert_store, monkeypatch, name, args, remaining):
    import pdfreadbot.tools as tools

    budgets = []
    fit_prefix = tools._fit_prefix

    def capture_budget(build, total, budget):
        budgets.append(budget)
        return fit_prefix(build, total, budget)

    monkeypatch.setattr(tools, "_fit_prefix", capture_budget)
    ctx = RunToolState()
    limits = ToolLimits(read_chars_limit=remaining)
    result, returned_blocks = ToolRegistry(bert_store).run(name, args, ctx, limits)
    effective = min(MAX_READ_CHARS, remaining)
    expected, _ = ToolRegistry(bert_store).run(
        name, args, RunToolState(), ToolLimits(read_chars_limit=effective))
    assert result.ok and expected.ok
    assert budgets == [effective, effective]
    assert result.to_json() == expected.to_json()
    assert returned_blocks
    assert ctx.accessed_blocks == set(returned_blocks)


@pytest.mark.parametrize("name,args", [
    ("read_page", {"page_start": 1}),
    ("read_section", {"section_id": "references"}),
])
@pytest.mark.parametrize("static", [False, True], ids=["dynamic-limit", "static-limit"])
def test_read_tools_reject_oversized_first_unit(bert_store, monkeypatch, name, args, static):
    ctx = RunToolState()
    limits = None
    if static:
        monkeypatch.setattr("pdfreadbot.tools.MAX_READ_CHARS", 1)
    else:
        limits = ToolLimits(read_chars_limit=1)
    result, returned_blocks = ToolRegistry(bert_store).run(name, args, ctx, limits)
    assert not result.ok and result.data is None
    assert "首个页单元" in result.error and "读取预算 1" in result.error
    assert "勿重复同参调用" in result.hint
    assert returned_blocks == []
    assert ctx.accessed_blocks == set()


def test_read_page_budget_does_not_return_unread_blocks(registry):
    """被预算挡掉的块不能进入 returned_blocks 或访问账本，否则会放行没看过的块。"""
    ctx = RunToolState()
    r, returned_blocks = registry.run("read_page", {"page_start": 1, "page_end": 999}, ctx)
    assert r.meta["truncated"]
    returned = {b["block_id"] for p in r.data["pages"] for b in p["blocks"]}
    assert set(returned_blocks) == returned
    assert ctx.accessed_blocks == returned
    total = sum(len(p["blocks"]) for p in registry.store.read_pages(1, registry.store.n_pages))
    assert len(returned_blocks) < total


def test_read_page_budget_returns_prefix(registry):
    """预算按整页结算：返回的是连续整页，续读页不与已返回页重叠。"""
    full = [
        b
        for p in registry.store.read_pages(1, registry.store.n_pages)
        for b in p["blocks"]
        if b["text"].strip()
    ]
    full_ids = [b["block_id"] for b in full]
    r, _ = registry.run("read_page", {"page_start": 1, "page_end": 999})
    kept_ids = [b["block_id"] for p in r.data["pages"] for b in p["blocks"]]
    assert kept_ids == full_ids[: len(kept_ids)]
    assert r.meta["omitted_blocks"] == len(full_ids) - len(kept_ids)
    # 整页进出：remaining_pages 的起点必须大于最后一个已返回页，否则续读会重复
    assert _first_page(r.meta["remaining_pages"]) > max(p["page"] for p in r.data["pages"])
    assert "resume_page" not in r.meta  # 起点已包含在 remaining_pages 里
    assert len(r.to_json()) <= MAX_READ_CHARS
    returned = {p["page"] for p in r.data["pages"]}
    all_pages = [p["page"] for p in registry.store.read_pages(1, registry.store.n_pages)]
    assert r.meta["remaining_pages"] == _page_ranges([p for p in all_pages if p not in returned])


# ---------------------------------------------------------------------------
# read_section
# ---------------------------------------------------------------------------
def test_read_section_includes_subsections(registry):
    r, _ = registry.run("read_section", {"section_id": "2"})
    assert r.ok
    assert r.data["section"]["section_id"] == "2"
    payload = r.to_payload()
    # section_id 不再进模型返回；子节覆盖经 store.block 核对
    sec_of = {registry.store.block(b["block_id"])["section_id"] for b in payload["data"]["blocks"]}
    assert {"2", "2.1", "2.2", "2.3"} <= sec_of
    assert payload["data"]["blocks"][0]["kind"] == "heading"
    assert payload["meta"]["n_sections"] >= 4


def test_read_section_includes_footnotes(registry):
    """脚注算正文流：read_section 直接返回，不需要退回 read_page 才看得到。"""
    r, _ = registry.run("read_section", {"section_id": "4.1"})
    assert r.ok
    notes = [b for b in r.data["blocks"] if b["kind"] == KIND_FOOTNOTE]
    # 该节很小，预算不应截断；截断说明分组/预算出了问题
    assert notes and not r.meta["truncated"]
    assert all(registry.store.block(b["block_id"])["section_id"] == "4.1" for b in notes)


def test_read_section_can_exclude_subsections(registry):
    # 字符串 "false" 也要当成 false：模型的布尔参数经常是字符串
    r, _ = registry.run("read_section", {"section_id": "2", "include_subsections": "false"})
    assert r.ok
    sec_of = {registry.store.block(b["block_id"])["section_id"] for b in r.data["blocks"]}
    assert sec_of == {"2"}
    assert r.meta["n_sections"] == 1


def test_read_section_pages_follow_include_subsections(registry):
    """pages 必须反映本次实际覆盖范围：只读本节时不能回卷到子节。"""
    full, _ = registry.run("read_section", {"section_id": "4"})
    own, _ = registry.run("read_section", {"section_id": "4", "include_subsections": False})
    assert full.data["section"]["pages"] == [5, 7]
    assert own.data["section"]["pages"] == [5, 5]
    assert {b["page"] for b in own.data["blocks"]} == {5}


def test_read_section_unknown(registry):
    r, _ = registry.run("read_section", {"section_id": "9.9"})
    assert not r.ok
    assert "不存在" in r.error
    assert "get_outline" in r.hint


def test_read_section_requires_id(registry):
    r, _ = registry.run("read_section", {})
    assert not r.ok
    assert "section_id" in r.error


def test_read_section_budget(registry, section_budget):
    # 参考文献 1.1 万字：必须截断，并给出续读页码
    r, _ = registry.run("read_section", {"section_id": "references"})
    assert r.ok
    assert r.meta["payload_chars"] <= section_budget
    assert r.meta["payload_chars"] > r.meta["chars"]
    assert r.meta["truncated"] is True
    assert _first_page(r.meta["remaining_pages"]) >= 10
    assert len(r.to_json()) <= section_budget
    full = [b for b in registry.store.read_section("references")["blocks"] if b["text"].strip()]
    kept = {b["block_id"] for b in r.data["blocks"]}
    assert r.meta["remaining_pages"] == _page_ranges([b["page"] for b in full if b["block_id"] not in kept])


def test_read_section_budget_returns_prefix(registry, section_budget):
    """截断后返回的块必须是章节块序列的前缀，且续读页不与已返回块重叠。"""
    full = [b for b in registry.store.read_section("4")["blocks"] if b["text"].strip()]
    full_ids = [b["block_id"] for b in full]
    r, _ = registry.run("read_section", {"section_id": "4"})
    kept_ids = [b["block_id"] for b in r.data["blocks"]]
    assert kept_ids == full_ids[: len(kept_ids)]
    assert r.meta["omitted_blocks"] == len(full_ids) - len(kept_ids)
    if "remaining_pages" in r.meta:  # 按页边界截断，续读不会重复
        assert all(b["page"] < _first_page(r.meta["remaining_pages"]) for b in r.data["blocks"])
        assert len(r.to_json()) <= section_budget
        kept = {b["block_id"] for b in r.data["blocks"]}
        assert r.meta["remaining_pages"] == _page_ranges([b["page"] for b in full if b["block_id"] not in kept])


def test_search_does_not_mark_accessed():
    """search 只返回 240 字符预览窗，定位不等于阅读，不登记访问（否则 L2 假绿）。"""

    class FakeStore:
        n_pages = 10

        @staticmethod
        def section_exists(section_id):
            return True

        @staticmethod
        def search(query, k=5, section_id=None):
            return (
                [
                    {
                        "block_id": "p3_b01",
                        "page": 3,
                        "snippet": "...",
                        "score": 1.0,
                    }
                ],
                "",
            )

    registry = ToolRegistry(FakeStore())
    ctx = RunToolState()
    r, _ = registry.run("search", {"query": "x"}, ctx)
    assert r.ok
    assert ctx.accessed_blocks == set()


def test_read_section_returns_blocks_and_registers_access(registry):
    ctx = RunToolState()
    r, returned_blocks = registry.run("read_section", {"section_id": "3.1"}, ctx)
    assert r.ok
    assert returned_blocks == [b["block_id"] for b in r.data["blocks"]]
    assert ctx.accessed_blocks == set(returned_blocks)
    # page-only 用访问口径：节读覆盖了该页的一部分，引用该页不算没读过
    submitted, _ = registry.run("submit_answer", {"answer": "x", "citations": [{"page": 4}]}, ctx)
    assert submitted.ok


def test_page_only_citation_requires_page_touched(registry):
    """page-only 用访问口径：没读过的页直接拒绝，读过该页任一工具后即通过。"""
    ctx = RunToolState()
    page = 2
    r, _ = registry.run("submit_answer", {"answer": "x", "citations": [{"page": page}]}, ctx)
    assert not r.ok
    assert f"page={page}" in r.error
    registry.run("read_page", {"page_start": page, "page_end": page}, ctx)
    r2, _ = registry.run("submit_answer", {"answer": "x", "citations": [{"page": page}]}, ctx)
    assert r2.ok


def test_search_does_not_ground_page_only_citation(registry):
    """search 命中不算读过：只给 page 的引用会被拒绝（定位不等于阅读）。"""
    hits = registry.run("search", {"query": "masked", "k": 1})[0].data["results"]
    page = hits[0]["page"]
    r, _ = registry.run("submit_answer", {"answer": "x", "citations": [{"page": page}]})
    assert not r.ok
    assert f"page={page}" in r.error


def test_submit_grades_block_level_access(registry):
    """块级审计：同页不同块，读过的引用通过、没读过的引用被拒绝。"""
    ctx = RunToolState()
    r, _ = registry.run("read_section", {"section_id": "3.1"}, ctx)
    assert r.ok
    read_ids = {b["block_id"] for b in r.data["blocks"]}
    page = None
    for p in {b["page"] for b in r.data["blocks"]}:
        same_page = [b for b in registry.store.read_pages(p, p)[0]["blocks"] if b["text"].strip()]
        if any(b["block_id"] not in read_ids for b in same_page):
            page = p
            break
    assert page is not None  # 该页有本节之外的块，块级判据才有区分度
    same_page = [b for b in registry.store.read_pages(page, page)[0]["blocks"] if b["text"].strip()]
    read_on_page = next(b["block_id"] for b in same_page if b["block_id"] in read_ids)
    unread = next(b["block_id"] for b in same_page if b["block_id"] not in read_ids)

    ok, _ = registry.run(
        "submit_answer",
        {"answer": "x", "citations": [{"page": page, "block_id": read_on_page}]},
        ctx,
    )
    assert ok.ok
    bad, _ = registry.run(
        "submit_answer", {"answer": "x", "citations": [{"page": page, "block_id": unread}]}, ctx
    )
    assert not bad.ok
    assert f"block_id={unread}" in bad.error


# ---------------------------------------------------------------------------
# submit_answer
# ---------------------------------------------------------------------------
def test_submit_requires_citations(registry):
    r, _ = registry.run("submit_answer", {"answer": "BERT 是双向预训练模型"})
    assert not r.ok
    assert "citations" in r.error


def test_submit_rejects_unknown_page(registry):
    r, _ = registry.run("submit_answer", {"answer": "x", "citations": [{"page": 999}]})
    assert not r.ok
    assert "不存在" in r.error


def test_submit_rejects_block_page_mismatch(registry):
    """block_id 是展示句柄：仍校验它与 page 一致，标错页属伪造定位。"""
    blocks = [b for b in registry.store.read_pages(4, 4)[0]["blocks"] if b["text"].strip()]
    r, _ = registry.run(
        "submit_answer",
        {"answer": "x", "citations": [{"page": 5, "block_id": blocks[0]["block_id"]}]},
    )
    assert not r.ok
    assert "不符" in r.error


def test_submit_rejects_unknown_block(registry):
    r, _ = registry.run(
        "submit_answer", {"answer": "x", "citations": [{"page": 4, "block_id": "p4_b999"}]}
    )
    assert not r.ok
    assert "不存在" in r.error


def test_submit_block_id_display_handle(registry):
    """读过该页后，block_id 一致即接受，并原样回显供交互层定位。"""
    ctx = RunToolState()
    registry.run("read_page", {"page_start": 4}, ctx)
    blocks = [b for b in registry.store.read_pages(4, 4)[0]["blocks"] if b["text"].strip()]
    bid = blocks[0]["block_id"]
    r, _ = registry.run(
        "submit_answer", {"answer": "x", "citations": [{"page": 4, "block_id": bid}]}, ctx
    )
    assert r.ok
    assert ctx.citations[0]["block_id"] == bid


def test_submit_quote_soft_verify(registry):
    """quote 原文软校验：逐字命中不标记；不命中只记 meta.unverified_quotes，不拒绝。"""
    ctx = RunToolState()
    registry.run("read_page", {"page_start": 4}, ctx)
    blocks = [b for b in registry.store.read_pages(4, 4)[0]["blocks"] if b["text"].strip()]
    bid = blocks[0]["block_id"]
    good = blocks[0]["text"].strip()[:40]
    r, _ = registry.run(
        "submit_answer",
        {"answer": "x", "citations": [{"page": 4, "block_id": bid, "quote": good}]},
        ctx,
    )
    assert r.ok and r.meta["unverified_quotes"] == []
    r2, _ = registry.run(
        "submit_answer",
        {"answer": "x", "citations": [{"page": 4, "block_id": bid, "quote": "原文里没有这句话 xyzzy"}]},
        ctx,
    )
    assert r2.ok and r2.meta["unverified_quotes"]


def test_submit_ignores_unknown_citation_field(registry):
    """引用里的未知字段一律忽略：不报错、不回显（只受理 page/quote/block_id）。"""
    ctx = RunToolState()
    registry.run("read_page", {"page_start": 4}, ctx)
    r, _ = registry.run(
        "submit_answer", {"answer": "x", "citations": [{"page": 4, "chunk_id": "3.1#0"}]}, ctx
    )
    assert r.ok
    assert "chunk_id" not in ctx.citations[0]


def test_submit_ok_marks_context(registry):
    ctx = RunToolState()
    registry.run("read_page", {"page_start": 4}, ctx)
    r, returned_blocks = registry.run(
        "submit_answer",
        {"answer": "结论", "citations": [{"page": 4}]},
        ctx,
    )
    assert r.ok
    assert returned_blocks == []
    assert ctx.answer == "结论"
    assert ctx.citations[0]["page"] == 4


# ---------------------------------------------------------------------------
# 参数与异常兜底
# ---------------------------------------------------------------------------
def test_unknown_tool(registry):
    r, _ = registry.run("ask_pdf", {"question": "?"})
    assert not r.ok
    assert "未知工具" in r.error
    assert "search" in r.hint


def test_bad_json_arguments(registry):
    r, _ = registry.run("search", "{not json")
    assert not r.ok
    assert "JSON" in r.error


def test_tool_exception_does_not_crash(bert_store):
    """工具内部抛非预期异常也要变成 ok=False，而不是把循环炸掉。"""

    class Boom:
        name = "boom"
        description = "boom"
        parameters: dict = {}
        handler = staticmethod(lambda *_: (_ for _ in ()).throw(RuntimeError("炸了")))

    registry = ToolRegistry(bert_store)
    registry._by_name["boom"] = Boom()  # type: ignore[assignment]
    r, _ = registry.run("boom", {})
    assert not r.ok
    assert "RuntimeError" in r.error


def test_registry_does_not_own_tracing_or_run_context(bert_store):
    registry = ToolRegistry(bert_store)
    assert not hasattr(registry, "tracer")
    assert not hasattr(registry, "ctx")
    assert not hasattr(registry, "limits")
    assert registry.run("get_outline", {})[0].ok


def test_registry_shares_access_only_through_explicit_context(registry):
    ctx = RunToolState()
    assert registry.run("read_page", {"page_start": 4}, ctx)[0].ok
    submission = {"answer": "x", "citations": [{"page": 4}]}
    assert not registry.run("submit_answer", submission)[0].ok
    assert registry.run("submit_answer", submission, ctx)[0].ok
    assert ctx.answer == "x"


# ---------------------------------------------------------------------------
# load_whole_doc
# ---------------------------------------------------------------------------
class _WholeDocStore:
    """最小 DocStore 替身：只实现按页读取工具用到的 n_pages / read_pages。"""

    def __init__(self, pages):
        self._pages = pages
        self.n_pages = max((p["page"] for p in pages), default=0)

    def read_pages(self, start, end):
        return [p for p in self._pages if start <= p["page"] <= end]


def _page(no, *texts):
    return {
        "page": no,
        "blocks": [
            {"block_id": f"b{no}_{i}", "kind": "text", "text": t} for i, t in enumerate(texts)
        ],
    }


def test_read_page_does_not_return_over_budget_empty_success():
    store = _WholeDocStore([_page(1, "   ")])
    ctx = RunToolState()
    result, returned_blocks = ToolRegistry(store).run(
        "read_page", {"page_start": 1}, ctx, ToolLimits(read_chars_limit=1)
    )
    assert not result.ok and result.data is None
    assert "空结果元数据" in result.hint
    assert returned_blocks == []
    assert ctx.accessed_blocks == set()


def test_load_whole_doc_returns_full_text_with_page_markers():
    store = _WholeDocStore([_page(1, "Hello world"), _page(2, "Second page")])
    r, _ = ToolRegistry(store).run("load_whole_doc", {})
    assert r.ok
    md = r.data["markdown"]
    assert "--- page 1 ---" in md and "--- page 2 ---" in md
    assert "Hello world" in md and "Second page" in md
    assert r.data["n_pages"] == 2
    assert r.meta["truncated"] is False
    assert r.meta["chars"] == len(md)


def test_load_whole_doc_returns_blocks_and_registers_access():
    store = _WholeDocStore([_page(1, "alpha"), _page(2, "beta")])
    registry = ToolRegistry(store)
    ctx = RunToolState()
    r, returned_blocks = registry.run("load_whole_doc", {}, ctx)
    assert r.ok
    assert returned_blocks == ["b1_0", "b2_0"]
    assert ctx.accessed_blocks == {"b1_0", "b2_0"}


def test_load_whole_doc_skips_empty_pages():
    store = _WholeDocStore([_page(1, "   "), _page(2, "real")])
    registry = ToolRegistry(store)
    ctx = RunToolState()
    r, returned_blocks = registry.run("load_whole_doc", {}, ctx)
    assert r.ok
    assert r.data["n_pages"] == 1
    assert "--- page 1 ---" not in r.data["markdown"]
    assert returned_blocks == ["b2_0"]
    assert ctx.accessed_blocks == {"b2_0"}


@pytest.mark.parametrize("static_limit,remaining,ok", [
    (1000, 3000, False),
    (3000, 1000, False),
    (3000, 3000, True),
])
def test_load_whole_doc_applies_static_and_remaining_limits(monkeypatch, static_limit, remaining, ok):
    monkeypatch.setattr("pdfreadbot.tools.WHOLE_DOC_MAX_CHARS", static_limit)
    store = _WholeDocStore([_page(1, "x" * 2000)])
    registry = ToolRegistry(store)
    ctx = RunToolState()
    limits = ToolLimits(whole_doc_chars_limit=remaining)
    result, returned_blocks = registry.run("load_whole_doc", {}, ctx, limits)
    assert result.ok is ok
    if ok:
        assert result.meta["truncated"] is False
        assert returned_blocks == ["b1_0"]
        assert ctx.accessed_blocks == {"b1_0"}
    else:
        assert f"整读预算 {min(static_limit, remaining)}" in result.error
        assert returned_blocks == []
        assert ctx.accessed_blocks == set()


def test_load_whole_doc_budget_counts_json_envelope():
    """markdown 恰好装入预算时，完整 JSON 仍应因信封与转义开销而被拒绝。"""
    store = _WholeDocStore([_page(1, "x" * 1000)])
    registry = ToolRegistry(store)
    baseline, _ = registry.run("load_whole_doc", {})
    budget = baseline.meta["chars"]
    assert len(baseline.to_json()) > budget

    ctx = RunToolState()
    result, returned_blocks = registry.run(
        "load_whole_doc", {}, ctx, ToolLimits(whole_doc_chars_limit=budget)
    )
    assert not result.ok
    assert result.error == f"完整结果 {len(baseline.to_json())} 字符超过整读预算 {budget}"
    assert returned_blocks == []
    assert ctx.accessed_blocks == set()


def test_load_whole_doc_refuses_over_budget():
    store = _WholeDocStore([_page(1, "x" * (WHOLE_DOC_MAX_CHARS + 1))])
    registry = ToolRegistry(store)
    ctx = RunToolState()
    r, returned_blocks = registry.run("load_whole_doc", {}, ctx)
    assert not r.ok
    assert "整读预算" in r.error
    assert "search" in r.hint
    assert returned_blocks == []
    assert ctx.accessed_blocks == set()  # 拒绝时不记访问
