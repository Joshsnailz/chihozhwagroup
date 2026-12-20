# Getting started

This part of the guide takes you from an empty machine to a running support agent and a
first evaluation run. Every command on these pages is taken from the project's own
command-line definitions (the `argparse` options in each module and script) or from the
project's README, and a check in the repository (`scripts/check_doc_excerpts.py`) fails
if a page names a module, a script or an option that does not exist.

| Page | What it covers |
|---|---|
| [Prerequisites](prerequisites.md) | The machine, Python, PostgreSQL and Ollama, and the models each part needs |
| [Install](install.md) | The project's environment, its two database settings, the data folder and the reranker |
| [First run](first-run.md) | Building the data from the facts, searching the knowledge base, the tests, and the chat server |
| [Running the evaluations](running-evaluations.md) | The baseline, the comparisons, the agent's three evaluation sets, and the report |

!!! note "What you are setting up"
    Two things share most of the code. The **answering pipeline** (`baseline.py`) is a
    one-turn question-answering system with no tools: every answer score in the
    [evaluation report](../eval-report.md) is of it. The **support agent** the app serves
    (`conversation.py`, named Izwi in the app) holds a conversation, searches, uses the
    mock customer API and runs an identity check. Its results on the tool-use tasks and
    planted instructions are in the report's section 9. Both run on the same local model.

## The short version

If you already have `uv`, PostgreSQL 16 and Ollama with `qwen3:8b`, and have set
`CHIHOZHWA_DATABASE_URL` (see [Install](install.md)):

```bash
uv sync --all-groups
uv run python scripts/fetch_reranker.py cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c44 --out data/models/ms-marco-MiniLM-L6-v2
uv run python -m chihozhwagroup.seed
uv run pytest -m "not live"
uv run python -m chihozhwagroup.server serve
```

The last command starts the chat server on `127.0.0.1:8770`. The web front end that
talks to it is a separate repository,
[chihozhwagroup-web](https://github.com/Joshsnailz/chihozhwagroup-web).
