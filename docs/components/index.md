# Components

One page for each part of the system. Each page gives the part's purpose, a diagram of
how it works, short excerpts of its code (copied exactly, each headed by its file and
function and linked to the file on GitHub), how to run it, its settings, the decision
records behind it, its tests, and its limits.

```mermaid
flowchart TB
    subgraph Data["Built from facts/ by code"]
        KB["Knowledge base"]
        WORLD["World and mock API"]
        QS["Question sets"]
    end
    subgraph Answering["Measured: the one-turn answering pipeline"]
        BASE["Baseline and scoring"]
    end
    subgraph Served["Served: the support agent"]
        ASSIST["The assistant"]
        SERVER["Server and tracing"]
    end
    OLLAMA["Ollama client and tools"]
    RET["Retrieval"]
    HARNESS["Harness"]
    SCRIPTS["Scripts"]
    KB --> RET
    RET --> BASE
    RET --> ASSIST
    OLLAMA --> BASE
    OLLAMA --> ASSIST
    WORLD --> ASSIST
    QS --> BASE
    QS --> HARNESS
    ASSIST --> SERVER
    HARNESS --> ASSIST
    BASE --> SCRIPTS
    HARNESS --> SCRIPTS
```

| Component | What it is |
|---|---|
| [Ollama client and tools](ollama-client.md) | The one client every model request goes through: context length, no truncation, tool calls parsed in the client, streaming and timing |
| [World and mock API](world-and-api.md) | 10,000 mock customers in PostgreSQL, and the 16 tools a support agent can call, with the rules enforced in the API |
| [Knowledge base](knowledge-base.md) | The facts, and the 3,228 pages generated from them, out-of-date copies included, with a manifest that is the answer key |
| [Question sets](question-sets.md) | The retrieval and answering questions with their answer keys, the held-out split, the rewording and the hand-labelling sheets |
| [Retrieval](retrieval.md) | Keyword, dense and fused search, search by section, and the cross-encoder reranker |
| [Baseline and scoring](baseline-and-scoring.md) | The one-turn answering pipeline every change is measured against, the scoring rule, the judge, and the comparison and decision scripts |
| [The assistant](assistant.md) | The agent the app serves: one schema-held decision a step, carried out by code |
| [Harness](harness.md) | The tool-use tasks, the adversarial cases and the answering questions put to that agent, with run records and a database for each run |
| [Server and tracing](server-and-tracing.md) | The chat server, the audit of every step, and traces with personal details removed |
| [Scripts](scripts.md) | Measurement, comparison, hand checks, reporting, the regression gate and the documentation check |

For a row for every file, see [What each file is](../reference.md).
