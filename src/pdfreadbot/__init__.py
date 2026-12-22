"""PDF 阅读 Agent。

模块分层：
    ir      文档中间表示：Block / Page / Section / Document
    pymupdf_parser  PyMuPDF 版面模型 → IR：映射 category、重排阅读顺序
    structure       与后端无关的结构工具：章节 id、检索片段切分、页码偏移
    index   IR → SQLite（FTS5/BM25）
    tools   工具层：窄接口 + 统一返回信封 + 访问锚点记录
    llm     模型客户端（OpenAI 兼容）+ 离线 MockLLM
    trace   独立运行的 JSONL 追踪
    agent   Agent 主循环与工具调用编排
    cli     命令行入口
"""

from .index import DocStore, build_index
from .ir import Block, Document, Page, Section
from .pymupdf_parser import parse_pdf
from .tools import ToolRegistry, ToolResult

__all__ = [
    "Block",
    "DocStore",
    "Document",
    "Page",
    "Section",
    "ToolRegistry",
    "ToolResult",
    "build_index",
    "parse_pdf",
]
