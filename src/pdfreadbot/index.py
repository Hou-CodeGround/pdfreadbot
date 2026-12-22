"""IR → SQLite：FTS5 全文索引 + 结构化查询（工具层的唯一数据来源）。

设计约束：

1. **单文件 SQLite。** 零运维，`python -m pdfreadbot.cli index <pdf> --rebuild` 一条命令重建；
2. **只用 FTS5（BM25），不做向量。** 查询、片段和块锚点都保存在同一索引中，
   避免引入多路召回与融合排序；
3. **工具只读这个库，不碰 PDF。** 解析（贵、慢）与查询（快、频繁）分开，
   Agent 跑 10 步也不必反复解析同一篇论文。

FTS5 的 unicode61 不做中文分词，中文查询会退化成整句匹配。查询入口因此拒绝含 CJK 字符的检索，
并提示改用英文关键词，不把不可靠的整句匹配当作有效召回。
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .ir import Document, in_page_view
from .structure import SPAN_MAX_CHARS, _split_spans

DEFAULT_DB = Path("out/index.db")
CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# FTS5 的 porter 分词器不做去停用词；把虚词留在 OR 查询里只会稀释 BM25 分数。
# 顺带把 AND/OR/NOT/NEAR 这些 FTS5 操作符当停用词丢掉（它们即使被引号包住也只会变成噪音词）。
_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "with", "by", "as", "at", "from",
    "is", "are", "was", "were", "be", "been", "do", "does", "did", "can", "could",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "and", "or", "not", "near", "it", "its", "this", "that", "these", "those",
}

SCHEMA = """
CREATE TABLE docs (
    doc_id   TEXT PRIMARY KEY,
    title    TEXT,
    path     TEXT,
    n_pages  INTEGER,
    meta     TEXT
);
CREATE TABLE sections (
    doc_id      TEXT,
    id          TEXT,
    title       TEXT,
    level       INTEGER,
    path        TEXT,
    page_start  INTEGER,
    page_end    INTEGER,
    ord         INTEGER,
    is_reference INTEGER,
    PRIMARY KEY (doc_id, id)
);
CREATE TABLE blocks (
    doc_id     TEXT,
    id         TEXT,
    page       INTEGER,
    ord        INTEGER,
    kind       TEXT,
    section_id TEXT,
    text       TEXT,
    bbox       TEXT,
    PRIMARY KEY (doc_id, id)
);
CREATE VIRTUAL TABLE spans_fts USING fts5(
    block_id UNINDEXED,
    doc_id   UNINDEXED,
    text,
    tokenize = 'porter unicode61'
);
CREATE INDEX idx_blocks_page ON blocks (doc_id, page, ord);
"""

# spans_fts = 检索索引：每行是某个正文块内的句对齐片段（≤ SPAN_MAX_CHARS），带父 block_id。
# 公共锚点只有 block_id；片段是 FTS 内部行，不暴露独立 id。一个块可有多行，一行只属一个块。

# blocks 表 = read_page 的页面视图，可见性由 ir.BLOCK_KIND_POLICY.page_view 决定：
# 公式与图片的块文本是 `![](路径)`：让 read_page 能说出「这页有图/公式、文件叫什么」。


def build_index(doc: Document, db_path: str | Path = DEFAULT_DB) -> Path:
    """把内存里的 IR 落成 SQLite 索引（覆盖重建）。"""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO docs VALUES (?,?,?,?,?)",
            (doc.doc_id, doc.title, doc.path, doc.n_pages, json.dumps(doc.meta, ensure_ascii=False)),
        )

        # 块 → 所属 section（供 read_page 结果带上 section 锚点）
        block_section: dict[str, str] = {}
        for s in doc.sections:
            for bid in s.block_ids:
                block_section[bid] = s.id

        conn.executemany(
            "INSERT INTO sections VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    doc.doc_id,
                    s.id,
                    s.title,
                    s.level,
                    s.path,
                    s.page_start,
                    s.page_end,
                    i,
                    int(s.is_reference),
                )
                for i, s in enumerate(doc.sections)
            ],
        )
        conn.executemany(
            "INSERT INTO blocks VALUES (?,?,?,?,?,?,?,?)",
            [
                (
                    doc.doc_id, b.id, b.page, b.order, b.kind,
                    block_section.get(b.id, ""), b.text, json.dumps(b.bbox),
                )
                for b in doc.blocks()
                if in_page_view(b.kind) and b.text
            ],
        )
        # 检索索引：非参考文献节的正文块，按句对齐切成片段，每行带父 block_id。
        # 不跨块聚合、不重叠：块本身就是语义边界，片段只是 FTS 内部行。
        spans: list[tuple[str, str, str]] = []
        for sec in doc.sections:
            if sec.is_reference:
                continue
            for bid in sec.block_ids:
                b = doc.block_by_id(bid)
                if not b or not b.text:
                    continue
                for start, end in _split_spans(b.text, SPAN_MAX_CHARS):
                    spans.append((b.id, doc.doc_id, b.text[start:end]))
        conn.executemany(
            "INSERT INTO spans_fts (block_id, doc_id, text) VALUES (?,?,?)", spans
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def fts_query(text: str, max_terms: int = 12) -> str | None:
    """把自然语言问题转成 FTS5 能吃的查询串。

    直接用用户原文会撞上 FTS5 的语法（`"`、`*`、`AND`、括号都是操作符）。
    这里只保留字母数字词，全部加引号，用 OR 连接 —— OR 让 BM25 去排序，
    同时避免「一个词打错就零结果」。
    """
    tokens = _TOKEN_RE.findall(text)
    # 去掉虚词与单字母噪声（"What's BERT's" 会切出 "What" "s" "BERT" "s"），
    # 但保留单个大写字母 —— 附录编号 "A"/"C"、变量名 "K" 是有效检索词。
    terms: list[str] = []
    for t in tokens:
        if t.lower() in _STOPWORDS:
            continue
        if len(t) == 1 and not t.isupper():
            continue
        if t not in terms:
            terms.append(t)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms[:max_terms])


def _snippet(text: str, query: str, width: int = 240) -> str:
    """关键词附近的窗口；FTS5 的 snippet() 在这里不够用（见 DocStore.search 注释）。"""
    terms = [t.lower() for t in _TOKEN_RE.findall(query)]
    low = text.lower()
    pos = min((low.find(t) for t in terms if low.find(t) >= 0), default=-1)
    if pos < 0:
        return text[:width].strip()
    start = max(0, pos - width // 4)
    out = text[start : start + width].strip()
    return ("…" if start > 0 else "") + out + ("…" if start + width < len(text) else "")


class DocStore:
    """工具层唯一的 IO 出口：所有返回值都带锚点。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"索引不存在：{self.db_path}。先跑 `python -m pdfreadbot.cli index <pdf>`"
            )
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    # ---- 元信息 -------------------------------------------------------
    @property
    def doc(self) -> sqlite3.Row:
        return self.conn.execute("SELECT * FROM docs").fetchone()

    @property
    def doc_id(self) -> str:
        return self.doc["doc_id"]

    @property
    def n_pages(self) -> int:
        return self.doc["n_pages"]

    def close(self) -> None:
        self.conn.close()

    def fingerprint(self) -> dict[str, Any]:
        """恢复标识：源文件哈希、规范化逻辑索引及解析版本，不依赖物理布局。"""
        doc = self.doc
        meta = json.loads(doc["meta"]) if doc["meta"] else {}
        pymupdf_version = meta.get("pymupdf_version")
        if not pymupdf_version:
            try:
                pymupdf_version = version("PyMuPDF")
            except PackageNotFoundError:
                pymupdf_version = None

        pdf_sha256 = None
        if doc["path"]:
            try:
                with Path(doc["path"]).open("rb") as source:
                    pdf_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
            except FileNotFoundError:
                pass

        index_hash = hashlib.sha256()
        for table, order, json_column in (
            ("docs", "doc_id", "meta"),
            ("sections", "doc_id, id", None),
            ("blocks", "doc_id, id", "bbox"),
            ("spans_fts", "doc_id, block_id, text", None),
        ):
            index_hash.update((table + "\n").encode("utf-8"))
            # 表名/排序列是上面的固定常量，不来自调用者或文档内容。
            for row in self.conn.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                record = dict(row)
                if json_column and record[json_column]:
                    record[json_column] = json.loads(record[json_column])
                encoded = json.dumps(
                    record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                index_hash.update((encoded + "\n").encode("utf-8"))

        return {
            "doc_id": doc["doc_id"],
            "pdf_sha256": pdf_sha256,
            "index_sha256": index_hash.hexdigest(),
            "backend": meta.get("backend"),
            "pymupdf_version": pymupdf_version,
        }

    # ---- 工具用的查询 -------------------------------------------------
    def outline(self) -> dict[str, Any]:
        """章节地图。不带 `path`：祖先链会重复整篇标题，几十节能白烧上千字符。"""
        rows = self.conn.execute(
            "SELECT id, title, level, page_start, page_end, is_reference"
            " FROM sections WHERE doc_id=? ORDER BY ord",
            (self.doc_id,),
        ).fetchall()
        return {
            "title": self.doc["title"],
            "n_pages": self.n_pages,
            "sections": [
                {
                    "section_id": r["id"],
                    "title": r["title"],
                    "level": r["level"],
                    "pages": [r["page_start"], r["page_end"]],
                    **({"is_reference": True} if r["is_reference"] else {}),
                }
                for r in rows
            ],
        }

    @staticmethod
    def _section_dict(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "section_id": r["id"],
            "title": r["title"],
            "level": r["level"],
            "path": r["path"],
            "pages": [r["page_start"], r["page_end"]],
            "is_reference": bool(r["is_reference"]),
        }

    def section(self, section_id: str) -> dict[str, Any] | None:
        """章节元信息；不存在返回 None。"""
        r = self.conn.execute(
            "SELECT id, title, level, path, page_start, page_end, is_reference"
            " FROM sections WHERE doc_id=? AND id=?",
            (self.doc_id, section_id),
        ).fetchone()
        return self._section_dict(r) if r else None

    def _section_rows(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, title, level, path, page_start, page_end, is_reference, ord"
            " FROM sections WHERE doc_id=? ORDER BY ord",
            (self.doc_id,),
        ).fetchall()

    def section_ids(
        self, section_id: str, include_subsections: bool = True
    ) -> list[str] | None:
        """章节 id 列表（默认含子节）；不存在返回 None。

        子节判据：在章节表里排在后面、且 level 更深，直到第一个 level <= 本节。
        read_section 与 search 共用这一份，避免“读父节含子节、搜父节不含”的割裂。
        """
        rows = self._section_rows()
        pos = next((i for i, r in enumerate(rows) if r["id"] == section_id), None)
        if pos is None:
            return None
        ids = [section_id]
        if include_subsections:
            level = rows[pos]["level"]
            for r in rows[pos + 1 :]:
                if r["level"] <= level:
                    break
                ids.append(r["id"])
        return ids

    def read_section(
        self, section_id: str, include_subsections: bool = True
    ) -> dict[str, Any] | None:
        """章节（默认连同子节）的正文块，按文档顺序；不存在返回 None。

        返回块而不是拼好的字符串，让工具层自己决定预算/裁剪，并保留 block_id/page 锚点。
        注意块来自 `blocks` 表（page_view）：图片根本不在表里；公式、页眉页脚的
        section_id 为空（非正文流）。这三类都没有 section 归属，不会跟进来。
        脚注算正文流，会按它所属的 section 返回（落在该页最后打开的节上）。
        """
        ids = self.section_ids(section_id, include_subsections)
        if ids is None:
            return None
        base = self.section(section_id)
        assert base is not None  # section_ids 已确认存在

        marks = ",".join("?" * len(ids))
        blocks = self.conn.execute(
            "SELECT page, id, kind, text FROM blocks"
            f" WHERE doc_id=? AND section_id IN ({marks}) ORDER BY page, ord",
            (self.doc_id, *ids),
        ).fetchall()
        return {
            "section": base,
            "sections": ids,
            "blocks": [
                {
                    "block_id": b["id"],
                    "page": b["page"],
                    "kind": b["kind"],
                    "text": b["text"],
                }
                for b in blocks
            ],
        }

    def search(
        self, query: str, k: int = 5, section_id: str | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        """返回 (命中列表, 提示)。命中项只给片段和定位，不给全文。

        片段只用于定位；完整正文须由读取工具获取，检索命中不计入引用访问。
        `section_id` 限定的是“节 + 子节”，与 read_section 同口径。
        """
        if CJK_CHAR.search(query):
            return [], "FTS5 unicode61 不支持中文分词，换个英文关键词试试（待解决）"
        match = fts_query(query)
        if not match:
            return [], "query 里没有可检索的字母/数字"
        sql = (
            "SELECT spans_fts.block_id AS block_id, b.page AS page, b.section_id AS section_id,"
            "       spans_fts.text AS span_text, bm25(spans_fts) AS rank"
            "  FROM spans_fts JOIN blocks b"
            "    ON b.id = spans_fts.block_id AND b.doc_id = spans_fts.doc_id"
            " WHERE spans_fts MATCH ? AND spans_fts.doc_id = ?"
        )
        params: list[Any] = [match, self.doc_id]
        if section_id:
            # 与 read_section 同口径：限定父节时连子节一起搜，否则 "3" 只能搜到一句引言
            ids = self.section_ids(section_id)
            if ids is None:
                return [], f"章节 {section_id} 不存在"
            marks = ",".join("?" * len(ids))
            sql += f" AND b.section_id IN ({marks})"
            params.extend(ids)
        sql += " ORDER BY rank"

        # 一个块可能有多个片段命中：按 block_id 去重，保留排名最高的片段作 snippet。
        rows = self.conn.execute(sql, params).fetchall()
        hits: list[dict[str, Any]] = []
        seen: set[str] = set()
        for r in rows:
            bid = r["block_id"]
            if bid in seen:
                continue
            seen.add(bid)
            hits.append(
                {
                    "block_id": bid,
                    "page": r["page"],
                    "section_id": r["section_id"],  # 命中脱上下文，回带节归属供模型接回 outline / read_section
                    "snippet": _snippet(r["span_text"], query),
                    "score": round(-r["rank"], 3),  # bm25 越小越相关，取负便于「越大越好」
                }
            )
            if len(hits) >= k:
                break
        return hits, ("" if hits else "没有命中；可以换同义词，或先 get_outline 看看章节名")

    def read_pages(self, page_start: int, page_end: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT page, id, kind, text FROM blocks"
            " WHERE doc_id=? AND page BETWEEN ? AND ? ORDER BY page, ord",
            (self.doc_id, page_start, page_end),
        ).fetchall()
        pages: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            pages.setdefault(r["page"], []).append(
                {
                    "block_id": r["id"],
                    "kind": r["kind"],
                    "text": r["text"],
                }
            )
        return [{"page": p, "blocks": blocks} for p, blocks in sorted(pages.items())]

    def section_exists(self, section_id: str) -> bool:
        return (
            self.conn.execute(
                "SELECT 1 FROM sections WHERE doc_id=? AND id=?", (self.doc_id, section_id)
            ).fetchone()
            is not None
        )

    def block_page_map(self) -> dict[str, int]:
        """当前文档的块到物理页码映射，供上下文治理与引用展示派生页码。"""
        rows = self.conn.execute(
            "SELECT id, page FROM blocks WHERE doc_id=?", (self.doc_id,)
        ).fetchall()
        return {r["id"]: r["page"] for r in rows}

    def block(self, block_id: str) -> dict[str, Any] | None:
        """单块元信息（含 bbox），供引用校验与交互层区域展示；不存在返回 None。

        bbox 只在这里取出给展示层，不进模型返回（模型不需要坐标，白烧 token）。
        """
        r = self.conn.execute(
            "SELECT id, page, kind, section_id, text, bbox FROM blocks"
            " WHERE doc_id=? AND id=?",
            (self.doc_id, block_id),
        ).fetchone()
        if r is None:
            return None
        return {
            "block_id": r["id"],
            "page": r["page"],
            "kind": r["kind"],
            "section_id": r["section_id"],
            "text": r["text"],
            "bbox": json.loads(r["bbox"]) if r["bbox"] else None,
        }

    def page_text(self, page_no: int) -> str:
        """页面视图文本（与 read_page 同源），供 quote 原文软校验。"""
        rows = self.conn.execute(
            "SELECT text FROM blocks WHERE doc_id=? AND page=? ORDER BY ord",
            (self.doc_id, page_no),
        ).fetchall()
        return "\n\n".join(r["text"] for r in rows)
