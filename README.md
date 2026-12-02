# Chihozhwa Group: intelligent customer support

An evaluation-led case study. The question it answers: how far can an 8B open model on
a 16 GB laptop go as a telecom customer support agent, and where does it break?

Chihozhwa Group is an invented company. Its products, prices, policies and customers
are invented for this project.

## Status

Environment set up. No agent code yet.

## Setup

Requires `uv` and Ollama. The project runs on Python 3.14.

```
uv sync --all-groups
```

```
uv run pytest tests/test_dependencies.py
```
