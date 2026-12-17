# Concepts

Each page here explains a group of ideas in plain terms first, then shows **how this
project does it**, with the code that does it, copied exactly from the repository and
linked to the file, and with what was measured. If a term is new, the
[glossary](../glossary.md) has a one-line definition.

| Page | Ideas |
|---|---|
| [Local models](local-models.md) | Ollama, chat templates, context length and silent truncation, quantisation, thinking mode, the prefix cache |
| [Retrieval](retrieval.md) | Retrieval-augmented generation, BM25, embeddings and dense search, hybrid search with reciprocal rank fusion, cross-encoder reranking, chunking, coverage@k |
| [Tools and agents](tools-and-agents.md) | Tool calling and the agent loop, schema-constrained decisions, confirmation before changes, identity checks by code |
| [Structured output](structured-output.md) | JSON schemas, constrained decoding, validation, streaming text out of JSON |
| [Evaluation](evaluation.md) | Golden and held-out sets, synthetic data, scoring by rule checked with Cohen's kappa, LLM-as-judge, bootstrap, paired tests, Holm's correction, power |
| [Safety](safety.md) | The OWASP Top 10 for LLM applications, direct and planted prompt injection, authorisation in the tool layer, redaction |
| [Voice](voice.md) | Speech-to-text, text-to-speech, voice activity detection, word error rate, time to first audio |

## How to read the figures on these pages

- Every figure is copied from the [design](../design.md), the
  [evaluation report](../eval-report.md), the [threat model](../threat-model.md), the
  [power note](../power.md) or a [decision record](../adr/index.md), with its qualifiers.
- **Correct by rule** means scored by a rule in code, frozen before any change was
  decided, whose agreement with marking by hand is measured. It is not called accuracy.
- **Development** results are in-sample: the system was developed on those questions.
  **Held-out** results are from one run at the end, with recorded exceptions.
- **One run**: every full-set result is one run of each configuration, at temperature 0
  with one seed.
- **Pending** marks a result whose run or hand reading has not been made, or has been
  made and not yet checked. **To regenerate** marks a real figure that no saved output
  of a committed command gives yet.
- A missed target is reported as **missed**.
