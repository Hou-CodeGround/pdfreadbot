"""测试用的共享 fixture：三篇论文的 IR 与一个临时索引。"""

from __future__ import annotations

from pathlib import Path

import pytest

from pdfreadbot.index import DocStore, build_index
from pdfreadbot.pymupdf_parser import parse_pdf

PAPERS = Path(__file__).resolve().parent.parent / "data" / "papers"
BERT = PAPERS / "1810.04805.pdf"
ATTN = PAPERS / "1706.03762.pdf"
RESNET = PAPERS / "1512.03385.pdf"


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"测试语料缺失：{path}（运行 scripts/fetch_papers.sh）")
    return path


@pytest.fixture(scope="session")
def bert():
    return parse_pdf(_need(BERT))


@pytest.fixture(scope="session")
def attn():
    return parse_pdf(_need(ATTN))


@pytest.fixture(scope="session")
def resnet():
    return parse_pdf(_need(RESNET))


@pytest.fixture(scope="session")
def bert_store(tmp_path_factory, bert):
    db = tmp_path_factory.mktemp("index") / "bert.db"
    build_index(bert, db)
    store = DocStore(db)
    yield store
    store.close()
