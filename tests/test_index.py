"""索引层测试：FTS5 能不能找回正确片段、过滤与排错行为是否符合预期。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from importlib.metadata import version
from pathlib import Path

import pytest

from pdfreadbot.index import DocStore, build_index, fts_query


def test_outline_from_store(bert_store):
    outline = bert_store.outline()
    assert "BERT" in outline["title"]
    ids = [s["section_id"] for s in outline["sections"]]
    assert "3.1" in ids and "references" in ids
    sec = next(s for s in outline["sections"] if s["section_id"] == "3.1")
    assert sec["pages"][0] >= 1


def test_read_section_from_store(bert_store):
    got = bert_store.read_section("2")
    assert got is not None
    assert got["section"]["section_id"] == "2" and got["section"]["level"] == 2
    assert {"2", "2.1", "2.2", "2.3"} <= set(got["sections"])
    assert bert_store.block(got["blocks"][0]["block_id"])["section_id"] == "2"
    assert bert_store.section("2.1")["level"] == 3
    assert bert_store.section("9.9") is None
    assert bert_store.read_section("9.9") is None


def test_read_section_rows_are_in_document_order(bert_store):
    got = bert_store.read_section("3")
    pages = [b["page"] for b in got["blocks"]]
    assert pages == sorted(pages), "章节块必须按 (page, ord) 输出"


def test_search_finds_relevant_blocks(bert_store):
    hits, note = bert_store.search("masked language model", k=5)
    assert hits, note
    # 命中只带 block_id；节归属经 store.block 查（section_id 不进检索返回）
    assert any(
        bert_store.block(h["block_id"])["section_id"] in {"3.1", "1", "abstract"} for h in hits
    )
    assert all(h["snippet"] for h in hits)
    # 分数是「越大越相关」，降序
    assert hits == sorted(hits, key=lambda h: h["score"], reverse=True)


def test_search_section_filter(bert_store):
    hits, _ = bert_store.search("masked", k=5, section_id="3.1")
    assert hits
    assert all(bert_store.block(h["block_id"])["section_id"] == "3.1" for h in hits)


def test_search_section_includes_subsections(bert_store):
    """限定父节时连子节一起搜：`4` 自己只有一句引言，内容都在 4.1–4.4。"""
    hits, _ = bert_store.search("GLUE", k=5, section_id="4")
    assert hits
    assert any(bert_store.block(h["block_id"])["section_id"].startswith("4.") for h in hits)


def test_search_references_excluded(bert_store):
    """参考文献区不建检索索引，所以任何检索都不该命中它。"""
    hits, _ = bert_store.search("Adam Wilson Nishida Nakamura", k=10)
    assert all(bert_store.block(h["block_id"])["section_id"] != "references" for h in hits)


def test_search_cjk_hint(bert_store):
    hits, note = bert_store.search("掩码语言模型")
    assert hits == []
    assert "中文" in note


def test_read_pages(bert_store):
    pages = bert_store.read_pages(4, 4)
    assert len(pages) == 1
    assert pages[0]["page"] == 4
    assert pages[0]["blocks"]
    # 页面视图 = 本页所有可读块：脚注要出现；section 归属经 block() 查（不再进模型返回）
    assert any(b["kind"] == "footnote" for b in pages[0]["blocks"])
    assert any(bert_store.block(b["block_id"])["section_id"] for b in pages[0]["blocks"])

    # 图片页：图片块以 `![](路径)` 出现（告诉模型图在哪，内容交给视觉工具）
    pics = [b for p in bert_store.read_pages(3, 3) for b in p["blocks"] if b["kind"] == "image"]
    assert pics and all(b["text"].strip().startswith("![](") for b in pics)


def test_block_page_map(bert_store):
    expected = {
        block["block_id"]: page["page"]
        for page in bert_store.read_pages(1, bert_store.n_pages)
        for block in page["blocks"]
    }
    assert bert_store.block_page_map() == expected


def test_fts_query_sanitized():
    # 引号/操作符都不能漏进 FTS5 语法；虚词与单字母噪声要被丢掉
    q = fts_query('What\'s BERT\'s "masked" LM AND pre-training?')
    assert q is not None
    assert '"masked"' in q and '"BERT"' in q
    assert '"AND"' not in q and '"What"' not in q
    assert q.count("OR") >= 1 and "AND" not in q
    assert fts_query("？！...") is None


def test_rebuild_is_idempotent(bert, tmp_path):
    db = tmp_path / "idx.db"
    build_index(bert, db)
    first = DocStore(db).doc["n_pages"]
    build_index(bert, db)  # 覆盖重建不应报错或翻倍
    store = DocStore(db)
    assert store.doc["n_pages"] == first
    rows = store.conn.execute("SELECT COUNT(*) AS n FROM spans_fts").fetchone()["n"]
    assert rows > 0  # 块内句对齐片段索引非空；覆盖重建不翻倍
    store.close()


@pytest.fixture
def copied_bert_store(bert_store, tmp_path):
    """变更测试只操作独立索引，不污染 session 级共享 fixture。"""
    db = tmp_path / "bert-copy.db"
    conn = sqlite3.connect(db)
    try:
        bert_store.conn.backup(conn)
    finally:
        conn.close()
    store = DocStore(db)
    try:
        yield store
    finally:
        store.close()


def test_fingerprint_is_repeatable_and_serializable(bert_store):
    fingerprint = bert_store.fingerprint()
    assert fingerprint == bert_store.fingerprint()
    assert json.loads(json.dumps(fingerprint)) == fingerprint
    assert set(fingerprint) == {
        "doc_id", "pdf_sha256", "index_sha256", "backend", "pymupdf_version"
    }
    assert fingerprint["doc_id"] == bert_store.doc_id
    meta = json.loads(bert_store.doc["meta"])
    assert fingerprint["backend"] == meta["backend"]
    assert fingerprint["pymupdf_version"] == meta["pymupdf_version"]
    source = Path(bert_store.doc["path"])
    assert fingerprint["pdf_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(bytes.fromhex(fingerprint["index_sha256"])) == 32

    reopened = DocStore(bert_store.db_path)
    try:
        assert reopened.fingerprint() == fingerprint
    finally:
        reopened.close()


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("docs", "title", "Changed document title"),
        ("docs", "meta", '{"backend":"pymupdf","pymupdf_version":"changed","warmup":false}'),
        ("sections", "title", "Changed section title"),
        ("blocks", "text", "Changed block text"),
        ("blocks", "bbox", "[0,0,1,1]"),
        ("spans_fts", "text", "Changed searchable span"),
    ],
)
def test_fingerprint_changes_with_logical_index(
    bert_store, copied_bert_store, table, column, value
):
    original = bert_store.fingerprint()
    assert copied_bert_store.fingerprint() == original
    copied_bert_store.conn.execute(
        f"UPDATE {table} SET {column}=?"
        f" WHERE rowid=(SELECT rowid FROM {table} ORDER BY rowid LIMIT 1)",
        (value,),
    )
    copied_bert_store.conn.commit()
    changed = copied_bert_store.fingerprint()
    assert changed != original
    assert changed["index_sha256"] != original["index_sha256"]
    assert changed["pdf_sha256"] == original["pdf_sha256"]
    assert bert_store.fingerprint() == original


def test_fingerprint_ignores_physical_layout_and_insertion_order(bert_store, copied_bert_store):
    original = bert_store.fingerprint()
    before_bytes = copied_bert_store.db_path.read_bytes()
    for table in ("docs", "sections", "blocks", "spans_fts"):
        rows = copied_bert_store.conn.execute(f"SELECT * FROM {table}").fetchall()
        copied_bert_store.conn.execute(f"DELETE FROM {table}")
        marks = ",".join("?" for _ in rows[0])
        copied_bert_store.conn.executemany(
            f"INSERT INTO {table} VALUES ({marks})", [tuple(row) for row in reversed(rows)]
        )
    copied_bert_store.conn.execute("PRAGMA user_version=1")
    copied_bert_store.conn.commit()
    copied_bert_store.conn.execute("VACUUM")
    assert copied_bert_store.db_path.read_bytes() != before_bytes
    assert copied_bert_store.fingerprint() == original


def test_fingerprint_normalizes_json_fields(bert_store, copied_bert_store):
    original = bert_store.fingerprint()
    meta = json.loads(copied_bert_store.doc["meta"])
    copied_bert_store.conn.execute(
        "UPDATE docs SET meta=?", (json.dumps(meta, indent=2, sort_keys=True),)
    )
    for block in copied_bert_store.conn.execute("SELECT id, bbox FROM blocks").fetchall():
        copied_bert_store.conn.execute(
            "UPDATE blocks SET bbox=? WHERE id=?",
            (json.dumps(json.loads(block["bbox"]), indent=2), block["id"]),
        )
    copied_bert_store.conn.commit()
    assert copied_bert_store.fingerprint() == original


def test_fingerprint_source_changes_and_disappears(bert_store, copied_bert_store, tmp_path):
    original = bert_store.fingerprint()
    source = tmp_path / "source.pdf"
    shutil.copyfile(bert_store.doc["path"], source)
    copied_bert_store.conn.execute("UPDATE docs SET path=?", (str(source),))
    copied_bert_store.conn.commit()
    saved = copied_bert_store.fingerprint()
    assert saved["pdf_sha256"] == original["pdf_sha256"]

    with source.open("ab") as stream:
        stream.write(b"\n% fingerprint test\n")
    changed = copied_bert_store.fingerprint()
    assert changed != saved
    assert changed["pdf_sha256"] != saved["pdf_sha256"]
    assert changed["pdf_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert changed["index_sha256"] == saved["index_sha256"]

    source.unlink()
    missing = copied_bert_store.fingerprint()
    assert missing["pdf_sha256"] is None
    assert missing != saved
    assert missing["index_sha256"] == saved["index_sha256"]
    assert bert_store.fingerprint() == original


@pytest.mark.parametrize("path", [None, ""])
def test_fingerprint_without_source_path(copied_bert_store, path):
    copied_bert_store.conn.execute("UPDATE docs SET path=?", (path,))
    copied_bert_store.conn.commit()
    fingerprint = copied_bert_store.fingerprint()
    assert fingerprint["pdf_sha256"] is None
    assert fingerprint == copied_bert_store.fingerprint()


def test_fingerprint_library_version_fallback(copied_bert_store):
    meta = json.loads(copied_bert_store.doc["meta"])
    del meta["pymupdf_version"]
    copied_bert_store.conn.execute("UPDATE docs SET meta=?", (json.dumps(meta),))
    copied_bert_store.conn.commit()
    assert copied_bert_store.fingerprint()["pymupdf_version"] == version("PyMuPDF")
