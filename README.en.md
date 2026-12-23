# pdfreadbot

**English** | [简体中文](README.md)

A tool-calling PDF reading agent. It uses PyMuPDF to extract paper structure and SQLite FTS5 to build a full-text index. The model gathers evidence through outline, search, and reading tools, then submits answers with page- or block-level citations.

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Interaction Layer                                                    │
│   CLI: single-shot / multi-turn / resume / tool debugging            │
├──────────────────────────────────────────────────────────────────────┤
│ Agent Runtime                                                        │
│   · Main loop: model request → tool call → result → submit/stop      │
│   · Context: budgets / cleanup / compaction / working-set guard      │
│   · Session: event log / resume / run history                        │
│   · Evidence: access registry / hard anchor checks / soft quotes     │
├──────────────────────────────────────────────────────────────────────┤
│ Tool Layer                                                           │
│   get_outline / search / read_page / read_section                    │
│   load_whole_doc / submit_answer                                     │
├──────────────────────────────────────────────────────────────────────┤
│ Document Layer                                                       │
│   PDF parsing → unified document model (Page / Section / Block)      │
│   → search spans → SQLite FTS5 full-text index (BM25)                │
├──────────────────────────────────────────────────────────────────────┤
│ Storage                                                              │
│   SQLite: documents / sections / blocks / search index               │
│   JSONL: session events / context changes / run traces               │
└──────────────────────────────────────────────────────────────────────┘
Cross-cutting support: OpenAI-compatible models / Mock · trace viewer · pytest contract tests
```

## Core Mechanisms

- **Unified document representation**: Uses native PyMuPDF parsing to organize PDF titles, body text, tables, and images into a unified intermediate representation. Page / Section / Block objects preserve document structure and location anchors, while FTS5 and BM25 provide full-text retrieval.
- **Evidence-driven tool loop**: The model gathers evidence through multi-step tool calls before submitting an answer. Tool results are injected within configured budgets; context management removes old results first, generates a handoff summary when necessary, and protects persistent messages and the recent working set.
- **Access constraints and citation validation**: The agent registers pages and blocks that were actually read. Page and block IDs are hard-validated at submission to prevent citations to unread content. The citation `quote` is soft-matched against the source text, with a warning recorded when no verbatim match is found.
- **Event log and session recovery**: Messages, tool results, and context changes are recorded in an append-only JSONL log, and the model input view is derived by replaying events. Document, index, parser-version, and runtime-configuration consistency is validated before recovery.

## Environment and Installation

Python 3.12 or later is required.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
```

Configure a real model in `.env`:

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=your-model-name
```

The project uses the OpenAI-compatible API protocol. `--mock` mode neither calls a real model nor requires a valid API key.

## Usage

Download the sample papers:

```bash
./scripts/fetch_papers.sh
```

Run a single-turn question:

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --question "What are the main contributions of this paper?"
```

Use the Mock model:

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --question "What are the main contributions of this paper?" --mock
```

Omit `--question` to enter multi-turn interaction. Enter `/exit` to quit:

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf
```

A real-model, multi-turn CLI session with evidence citations. Each answer is followed by citation pages, block IDs, source quotes, and quote-match results. The captured CLI session is in Chinese:

![Real-model multi-turn CLI session with evidence citations](assets/cli-real-multiturn.png)

Indexes and session logs are written to `out/` by default. Each new session receives its own log. You can also specify a path that does not already exist:

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --session out/demo-session.jsonl
```

Resume a session without passing the PDF again:

```bash
.venv/bin/python -m pdfreadbot.cli resume out/demo-session.jsonl
.venv/bin/python -m pdfreadbot.cli resume out/demo-session.jsonl \
    --question "Continue analyzing the experimental findings."
```

Recovery checks the source PDF, logical index, and parser-version fingerprint. Do not rebuild the index before resuming an old session.

## Configure Context Budgets

Without a context configuration, the system performs metering and basic session management only. It does not infer the model's context window or automatically clear or summarize context.

Create `models.json`. Its top-level key must match `LLM_MODEL`:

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

Pass the configuration explicitly when starting or resuming:

```bash
.venv/bin/python -m pdfreadbot.cli start data/papers/1810.04805.pdf \
    --context-config models.json
```

Set `window_tokens` according to the model's actual capacity; the values above are examples only. The high watermark triggers context management, while the low watermark is the management target. `headroom_tokens` reserves additional safety margin. Summarization and final submission can use independent provider-specific parameters through their respective `extra_body` settings.

When resuming with a different model, provide a `--context-config` that includes the new model to avoid silently retaining the previous model's budgets.

## Other Commands

Inspect parsed output:

```bash
.venv/bin/python -m pdfreadbot.dump data/papers/1810.04805.pdf
.venv/bin/python -m pdfreadbot.dump data/papers/1810.04805.pdf --mode blocks --page 4
```

Invoke a search tool directly:

```bash
.venv/bin/python -m pdfreadbot.cli tool data/papers/1810.04805.pdf search \
    --args '{"query":"masked language model","k":3}'
```

Inspect a session or standalone run:

```bash
.venv/bin/python -m pdfreadbot.trace out/demo-session.jsonl
.venv/bin/python -m pdfreadbot.trace out/demo-session.jsonl --step 2 --turn 1 --messages
```

## Tests

```bash
# Default test suite
.venv/bin/python -m pytest -q

# Include Agent loop spec contract tests
.venv/bin/python -m pytest -q -o addopts=''
```

The tests use the three papers downloaded by `scripts/fetch_papers.sh`; tests that require missing papers are skipped.

## Roadmap

- **Evaluation**: Build a paper QA dataset with reference answers and citation annotations to evaluate answer quality, citation accuracy, and context/tool costs.
- **Web UI**: Support PDF upload, conversational QA, evidence navigation, and session recovery to make reading and verification more intuitive.
- **Human-in-the-loop (HITL)**: Require human confirmation before critical tool calls and final answer submission.

## Current Limitations

- OCR quality for fully scanned PDFs has not been validated; visual understanding of formulas and images is not supported.
- `search` uses the FTS5 `porter unicode61` tokenizer. Chinese tokenization is unsupported; queries containing CJK characters are rejected, so use English keywords.
- Citation validation does not assess semantic consistency between the evidence and the answer's conclusions.

## License

This project is released under the [GNU Affero General Public License v3.0](LICENSE). Use, modification, and redistribution must comply with AGPL-3.0, including source-provision obligations for combined works and corresponding-source requirements for network use.

This project uses PyMuPDF/MuPDF; upstream Artifex provides it under AGPL-3.0 or a commercial license.
