# Prerequisites

The project was built and measured on one laptop: an Apple M1 Pro with 16 GB of unified
memory (memory the processor and the graphics cores share). Everything runs locally.
There is no cloud service, no API key and no paid model.

## Software

| What | Why | Version the project uses |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Installs Python and the project's packages from a lockfile (`uv.lock`), so every install gets the same versions | The build backend is `uv_build` (`>=0.13.12,<0.14` in `pyproject.toml`) |
| Python | The project's language | 3.14 (`requires-python = ">=3.14,<3.15"` in `pyproject.toml`). `uv` installs it for you. |
| PostgreSQL | The only database: the mock customers, the knowledge base and the app's own tables | 16 |
| [Ollama](https://ollama.com/) | Runs the language models on the laptop and serves them over a local HTTP API | 0.21.0 was the version every result was measured on |

!!! tip "Why Python 3.14 and not the newest"
    The project started on 3.15 and moved to 3.14 on 2 December 2026 because
    `onnxruntime`, which runs the reranker, had no 3.15 wheel (a pre-built package).
    That is in the [design](../design.md), section 15.

## Models

A *model* here is a file of weights that Ollama loads and runs. You pull one with
Ollama's own command, for example `ollama pull qwen3:8b`. Which ones you need depends on
what you want to run:

| Model | Used by | Needed for |
|---|---|---|
| `qwen3:8b` | The answering pipeline, the support agent, the tool-use tasks, the adversarial set, the external benchmark | Everything that answers a customer |
| `nomic-embed-text` | Dense search only (`--retriever dense` or `hybrid`) | Re-running the two dense-search changes, which were not accepted |
| `granite3.3:8b` | `chihozhwagroup.rewording write` | Rewording the questions in a customer's voice |
| `mistral-nemo:12b` | `chihozhwagroup.rewording check`, and `chihozhwagroup.judge` | Checking a rewording; the judge model that was measured and not used |

The reranker is not an Ollama model. It is a small cross-encoder run on the processor
through ONNX Runtime, fetched once from Hugging Face at a fixed revision
([Install](install.md)).

## Memory

On 16 GB, only one large model fits comfortably at a time. The measured loaded size of
`qwen3:8b` grows with the context length it is loaded with
([decision record 2](../adr/0002-set-the-context-length-and-refuse-truncation.md)): 5.94 GB
at 4,096 tokens, 6.55 GB at 8,192, 7.76 GB at 16,384 and 10.2 GB at 32,768 (one run).
So:

- Run the judge or the rewording models alone, after the main model has unloaded.
- Keep Docker off while a model runs. The project runs Ollama and PostgreSQL natively for
  this reason.

## Disk

Built data, run outputs and downloaded model files go to one data folder, set by
`CHIHOZHWA_DATA_DIR`. It can be on an external drive; if that drive is not mounted, a
command stops with a message rather than writing to the internal disk
([`config.py`](../components/scripts.md#where-the-data-lives)).
