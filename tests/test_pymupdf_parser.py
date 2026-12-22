"""PyMuPDF 版面模型后端的冒烟测试。

结构完全来自库：`class → kind` 映射、`pos` 切片、bbox 顺序重排。
所以测试重点是「库的原始信息在映射中没有被改写」，而不是启发式调得准不准。
"""

from __future__ import annotations

from pathlib import Path

from pdfreadbot.ir import KIND_EDGE, KIND_HEADING, KIND_IMAGE, KIND_TABLE, Block, in_body_flow
from pdfreadbot.pymupdf_parser import (
    _blocks_for_page,
    _heading_level,
    _heading_title,
    _rect_order,
    _split_columns,
    parse_pdf,
)

BERT = Path(__file__).resolve().parent.parent / "data" / "papers" / "1810.04805.pdf"
RESNET = Path(__file__).resolve().parent.parent / "data" / "papers" / "1512.03385.pdf"


# ---------------------------------------------------------------------------
# 纯函数：切片、层级、排序（不需要语料）
# ---------------------------------------------------------------------------
def test_text_is_verbatim_slice():
    """文本 = page_md[pos]，一个字符都不改。"""
    head = "### **4.4 SWAG**\n\n"
    body = "The Situations With Adversarial Generations...\n\n"
    md = head + body
    boxes = [
        {"class": "section-header", "bbox": [0, 0, 100, 10], "pos": (0, len(head))},
        {"class": "text", "bbox": [0, 10, 100, 20], "pos": (len(head), len(md))},
    ]
    blocks = _blocks_for_page(1, md, boxes)

    assert blocks[0].text == head
    assert blocks[1].text == body
    assert blocks[0].kind == KIND_HEADING and blocks[0].heading_level == 3
    assert blocks[0].layout_class == "section-header"
    assert blocks[0].src_index == 0 and blocks[1].src_index == 1


def test_heading_level_only_leading_hashes():
    assert _heading_level("### **Task #2: Next Sentence Prediction (NSP)**") == 3
    assert _heading_level("# Title") == 1
    assert _heading_level("###### deep") == 6
    assert _heading_level("#2 no space") == 0   # 井号后必须有空白
    # 标题视图去掉行首井号和包裹的 **，块文本本身不动
    assert _heading_title("### **4.4 SWAG**\n\n") == "4.4 SWAG"
    assert _heading_title("## *Italic* title") == "*Italic* title"
    assert _heading_title("## **A** and **B**") == "**A** and **B**"


def _blk(i: int, x0: float, y0: float, x1: float, y1: float, cls: str = "text") -> Block:
    return Block(
        id=f"b{i}", page=1, bbox=(x0, y0, x1, y1), text=f"t{i}", src_index=i, layout_class=cls
    )


def test_rect_order_two_columns():
    """原生顺序左右交错 → 重排成左栏读完再读右栏。"""
    blocks = [
        _blk(0, 0, 10, 40, 20),    # L1
        _blk(1, 60, 10, 100, 20),  # R1
        _blk(2, 0, 30, 40, 40),    # L2
        _blk(3, 60, 30, 100, 40),  # R2
        _blk(4, 0, 50, 40, 60),    # L3
        _blk(5, 60, 50, 100, 60),  # R3
    ]
    ordered, fixes = _rect_order(blocks)
    assert [b.src_index for b in ordered] == [0, 2, 4, 1, 3, 5]
    assert any(f["src_index"] == 1 and f["order"] == 3 for f in fixes)


def test_rect_order_single_column_untouched():
    """单栏页（x 区间互相重叠）不该被切开重排。"""
    blocks = [
        _blk(0, 0, 10, 100, 20),
        _blk(1, 5, 30, 95, 40),
        _blk(2, 10, 50, 90, 60),
        _blk(3, 0, 70, 100, 80),
    ]
    ordered, fixes = _rect_order(blocks)
    assert [b.src_index for b in ordered] == [0, 1, 2, 3]
    assert fixes == []


def test_rect_order_keeps_edge_in_place():
    blocks = [
        _blk(0, 10, 0, 20, 5, cls="page-header"),
        _blk(1, 0, 10, 40, 50),
        _blk(2, 60, 10, 100, 50),
        _blk(3, 0, 60, 40, 90),
        _blk(4, 60, 60, 100, 90),
    ]
    ordered, _ = _rect_order(blocks)
    assert ordered[0].src_index == 0  # 页眉留在原位


# ---------------------------------------------------------------------------
# 语料：结构映射与顺序修正
# ---------------------------------------------------------------------------
def test_sections_follow_headings(bert):
    ids = [s.id for s in bert.sections]
    assert "abstract" in ids and "4.2" in ids
    # 4.3 在 4.4 前；p7 原生序已正确（不靠重排，见 test_order_fixes_recorded）
    assert ids.index("4.3") < ids.index("4.4")


def test_section_titles_have_no_hash(bert):
    assert bert.sections
    assert all(not s.title.startswith("#") for s in bert.sections)
    assert "BERT: Pre-training" in bert.title


def test_order_fixes_recorded(bert):
    # html 表格的 bbox 贴着各自栏，p7 不再需要重排；真正错序的是 p4/p9/p16
    assert set(bert.meta["order_fixes"]) == {4, 9, 16}


def test_edge_blocks_not_reordered(bert):
    for b in bert.blocks():
        if b.layout_class in {"page-header", "page-footer"}:
            assert b.order == b.src_index


def test_blocks_keep_geometry_and_class(bert):
    for page in bert.pages:
        for b in page.blocks:
            assert b.page == page.page_no
            assert len(b.bbox) == 4 and b.bbox[2] > b.bbox[0] and b.bbox[3] > b.bbox[1]
            assert b.layout_class, f"必须保留库给的 class：{b.id}"
            if in_body_flow(b.kind):
                assert b.text.strip(), f"正文块不能是空文本：{b.id}"


def test_reference_section_detected(bert):
    refs = [s for s in bert.sections if s.is_reference]
    assert refs, "BERT 有 References 章节"


def test_parent_section_pages_cover_children(bert):
    """父节的 page_end 必须覆盖后代：`4` 的正文块都在 4.1–4.4 里，不能只报标题页。"""
    by_id = {s.id: s for s in bert.sections}
    assert by_id["4"].page_start == 5 and by_id["4"].page_end == by_id["4.4"].page_end == 7
    assert by_id["3"].page_end >= by_id["3.2"].page_end == 5
    assert by_id["2"].page_end >= by_id["2.3"].page_end


def test_section_text_includes_subsections(bert):
    """`Document.section_text` 与 read_section 同口径：父节默认带子节正文。"""
    full = bert.section_text("4")
    own = bert.section_text("4", include_subsections=False)
    assert len(full) > len(own) * 10
    assert "4.4 SWAG" in full and "4.4 SWAG" not in own


def test_table_structure_kept(bert):
    tables = [b for b in bert.blocks() if b.kind == KIND_TABLE]
    assert tables, "BERT 有 GLUE / SQuAD 结果表"
    glue = next(t for t in tables if "MNLI-(m/mm)" in t.text)
    assert glue.text.startswith("<table>") and "</table>" in glue.text
    assert "<td>BERTLARGE</td>" in glue.text, "表格要保留行列与单元格边界，不能压平成一行"


def test_raw_markup_kept(bert):
    """文本不做清洗：HTML 上标、强调标记原样保留（引用要能逐字回填）。"""
    raw = [b.text for b in bert.blocks() if "<sup>" in b.text]
    assert raw, "BERT 作者行的上标应原样保留"


def test_title_block_opens_section(bert):
    """库把 title 也按 heading 渲染，所以它同样开章节；doc.title 只取第一个 title 块。"""
    first = bert.sections[0]
    assert first.level == 1 and first.title.startswith("BERT: Pre-training")
    assert "**" not in bert.title and "#" not in bert.title


def test_printed_page_from_footer_only(resnet, bert):
    """印刷页码只认 page-footer：BERT 没有 footer，就保持 None。"""
    assert any(p.printed_page for p in resnet.pages)
    assert all(p.printed_page is None for p in bert.pages)


def test_level_jumps_recorded(attn):
    """层级原样保留，跳级只统计不修正。"""
    jumps = attn.meta["level_jumps"]
    assert jumps and all(j["level"] > j["parent_level"] + 1 for j in jumps)


def test_unknown_classes_recorded(bert):
    assert bert.meta["unknown_classes"] == []
    assert bert.meta["unboxed_chars"] == 0


def test_corner_cluster_is_not_a_column():
    """一栏正文 + 右下角一簇碎块：面积份额不足，不能切成两栏。"""
    blocks = [
        _blk(0, 0, 10, 40, 30),
        _blk(1, 0, 35, 40, 55),
        _blk(2, 0, 60, 40, 80),
        _blk(3, 0, 85, 40, 105),
        _blk(4, 60, 85, 70, 88),
        _blk(5, 60, 89, 70, 92),
    ]
    assert _split_columns(blocks) is None


def test_edge_visible_in_page_view(resnet):
    """页眉页脚（页码）：页面视图看得到，但不进章节/分块，所以不会污染检索。"""
    edge = [b for b in resnet.blocks() if b.kind == KIND_EDGE and b.text.strip()]
    assert edge, "ResNet 每页都有 page-footer 页码"
    in_sections = {bid for s in resnet.sections for bid in s.block_ids}
    for b in edge:
        assert b.id not in in_sections
        assert b.text.strip() in resnet.page_text(b.page)


def test_footnote_in_body(bert):
    """脚注是实现细节/数据来源（"3× 训练轮数"、"GLUE 数据集分布"），进正文与检索。"""
    key = "The GLUE data set distribution"
    assert key in bert.page_text(6)
    # 脚注算正文流：落在某个非参考文献节的块里（会进检索索引）
    body = "\n\n".join(
        bert.block_by_id(i).text
        for s in bert.sections if not s.is_reference
        for i in s.block_ids if bert.block_by_id(i)
    )
    assert key in body


def test_image_links_in_page_view(resnet):
    """图片不 OCR：块文本是 `![](路径)`，页面视图能看到，文件真实存在。"""
    pics = [b for b in resnet.blocks() if b.kind == KIND_IMAGE]
    assert pics, "ResNet 有架构图"
    for b in pics:
        text = b.text.strip()
        assert text.startswith("![](") and text.endswith(")")
        assert Path(text[4:-1]).exists(), text
    # 目录里只留本次生成的图：旧版本的序号会变，不能累积
    files = list(Path(resnet.meta["images_dir"]).glob("*.png"))
    assert len(files) == resnet.meta["n_images"]


def test_parse_is_deterministic(resnet):
    """同进程两次解析必须一致：库首次调用与后续调用的版面不同，靠预热抹平。

    冷解析（不预热）时 ResNet 是 233 块 / `{1,9}`，热解析是 230 块 / `{9}`；
    这个用例单独跑（进程内第一次解析就是它）时才能真实验证预热是否生效。
    """
    again = parse_pdf(RESNET, "resnet-again")
    assert resnet.meta["warmup"] is True
    assert len(again.blocks()) == len(resnet.blocks())
    assert again.meta["order_fixes"] == resnet.meta["order_fixes"]
    assert [b.text for b in again.blocks()] == [b.text for b in resnet.blocks()]


def test_no_picture_text_comments(bert):
    """force_text=False：图/公式区域不再被 OCR 成 `<!-- Start of picture text -->` 噪声。"""
    assert not any("Start of picture text" in b.text for b in bert.blocks())