# pdfreadbot

**简体中文** | [English](README.en.md)

一个基于工具调用的 PDF 阅读 Agent。项目使用 PyMuPDF 提取论文结构，以 SQLite FTS5 建立全文索引，让模型通过目录、检索和阅读工具获取证据，并提交带页码或块定位信息的答案。

## 系统架构

```text
┌──────────────────────────────────────────────────────────────────┐
│ 交互层                                                            │
│   CLI：单问 / 多轮交互 / 会话恢复 / 工具调试                          │
├──────────────────────────────────────────────────────────────────┤
│ Agent Runtime                                                    │
│   · 主循环：模型请求 → 工具调用 → 结果回填 → 提交或终止                 │
│   · 上下文：预算计量 / 清理 / 压缩摘要 / 工作集保护                    │
│   · 会话：事件日志 / 恢复 / 运行记录                                 │
│   · 证据：访问登记 / 页码与块 ID 硬校验 / 引文软匹配                   │
├──────────────────────────────────────────────────────────────────┤
│ 工具层                                                            │
│   get_outline / search / read_page / read_section                │
│   load_whole_doc / submit_answer                                 │
├──────────────────────────────────────────────────────────────────┤
│ 文档层                                                            │
│   PDF 解析 → 统一文档表示（Page / Section / Block）              │
│   → 检索片段 → SQLite FTS5 全文索引（BM25）                         │
├──────────────────────────────────────────────────────────────────┤
│ 存储层                                                            │
│   SQLite：文档 / 章节 / 块 / 检索索引                               │
│   JSONL：会话事件 / 上下文变更 / 运行追踪                            │
└──────────────────────────────────────────────────────────────────┘
横向支撑：OpenAI 兼容模型 / Mock · trace 查看 · pytest 契约测试
```

## 核心机制

- **统一文档表示**：使用 PyMuPDF 原生解析 PDF，将标题、正文、表格和图片整理为统一的中间表示，通过 Page / Section / Block 保留文档结构与定位信息，并建立 FTS5 索引，使用 BM25 提供全文检索。
- **证据驱动的工具循环**：模型通过多步工具调用收集证据后提交答案；工具结果按预算注入上下文，上下文治理优先清理旧结果，必要时生成交接摘要，并保护常驻消息和最近工作集。
- **访问约束与引用校验**：登记实际读取的页面和块，提交时硬校验页码与块 ID，防止引用未访问内容；引文 `quote` 与原文做软匹配，未逐字命中时记录警告。
- **事件日志与会话恢复**：以只追加 JSONL 记录消息、工具结果和上下文变更，模型输入视图由事件重放派生；恢复前校验文档、索引、解析版本与运行配置的一致性。

## 环境与安装

要求 Python 3.12 或更高版本。

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
```

在 `.env` 中配置真实模型：

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=your-model-name
```

项目使用 OpenAI 兼容协议。`--mock` 模式不调用真实模型，也不需要有效 API Key。

## 使用方法

下载测试论文：

```bash
./scripts/fetch_papers.sh
```

执行一次单轮问答：

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --question "这篇论文的核心贡献是什么？"
```

使用 Mock 模型：

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --question "这篇论文的核心贡献是什么？" --mock
```

省略 `--question` 可进入多轮交互，输入 `/exit` 退出：

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf
```

真实模型多轮问答与证据引用示例，回答下方展示证据页码、块 ID、原文引文及文本匹配结果：

![真实模型多轮问答与证据引用](assets/cli-real-multiturn.png)

索引和会话日志默认写入 `out/`。每次新会话自动生成独立日志，也可以显式指定尚不存在的路径：

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --session out/demo-session.jsonl
```

恢复会话时不需要再次传入 PDF：

```bash
.venv/bin/python -m pdfreadbot.cli resume out/demo-session.jsonl
.venv/bin/python -m pdfreadbot.cli resume out/demo-session.jsonl \
    --question "继续分析这篇论文的实验结论。"
```

恢复会检查源 PDF、逻辑索引和解析版本指纹。不要在恢复旧会话前重建其索引。

## 配置上下文预算

未提供上下文配置时，系统只进行计量和基础会话管理，不猜测模型窗口，也不自动清理或摘要。

创建 `models.json`，顶层键必须与 `LLM_MODEL` 一致：

```json
{
  "your-model-name": {
    "window_tokens": 32000,
    "output_tokens": 2048,
    "headroom_tokens": 1024,
    "high_ratio": 0.8,
    "low_ratio": 0.6,
    "keep_k": 1,
    "clear_target_tokens": 1024,
    "step_tool_tokens": 6000,
    "summary_tokens": 2048,
    "summary_extra_body": {},
    "final_extra_body": {}
  }
}
```

启动或恢复时显式传入配置：

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --context-config models.json
```

`window_tokens` 应根据实际模型能力填写，上述数值仅是示例。高水位触发上下文治理，低水位是治理目标；`headroom_tokens` 是额外安全余量。摘要和最终提交可以通过各自的 `extra_body` 使用独立的供应商参数。

恢复时若更换模型，必须同时提供包含新模型配置的 `--context-config`，避免静默沿用旧模型预算。

## 其他命令

查看解析结果：

```bash
.venv/bin/python -m pdfreadbot.dump data/papers/1810.04805.pdf
.venv/bin/python -m pdfreadbot.dump data/papers/1810.04805.pdf --mode blocks --page 4
```

直接调用检索工具：

```bash
.venv/bin/python -m pdfreadbot.cli tool data/papers/1810.04805.pdf search \
    --args '{"query":"masked language model","k":3}'
```

查看会话或独立运行记录：

```bash
.venv/bin/python -m pdfreadbot.trace out/demo-session.jsonl
.venv/bin/python -m pdfreadbot.trace out/demo-session.jsonl --step 2 --turn 1 --messages
```

## 测试

```bash
# 默认测试
.venv/bin/python -m pytest -q

# 包含 Agent 主循环 spec 契约测试
.venv/bin/python -m pytest -q -o addopts=''
```

测试使用 `scripts/fetch_papers.sh` 下载的三篇论文；缺少语料时相关测试会跳过。

## 下一步

- **评测**：构建带标准答案和引用标注的论文问答集，评估答案质量、引用准确性以及上下文与工具调用成本。
- **Web 界面**：支持 PDF 上传、对话式提问、证据定位和会话恢复，让阅读与核验过程更直观。
- **Human-in-the-loop（HITL）**：在关键工具调用和最终答案提交前引入人工确认、修改与回退。

## 当前边界

- 完整扫描 PDF 的 OCR 效果尚未验证；暂不支持公式/图像视觉理解。
- `search` 使用 FTS5 的 `porter unicode61` 分词器，不支持中文分词；包含 CJK 字符的查询会被拒绝，需要使用英文关键词。
- 引用校验不判断证据与答案结论之间的语义一致性。

## 许可证

本项目采用 [GNU Affero General Public License v3.0](LICENSE) 发布。使用、修改或再分发本项目时，请遵守 AGPL-3.0，包括组合作品的源码提供义务及网络交互场景下的对应源码要求。

本项目使用 PyMuPDF/MuPDF；上游由 Artifex 以 AGPL-3.0 或商业许可证提供。
