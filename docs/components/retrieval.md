# Retrieval

**Files:** [`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py),
[`scripts/compare_retrievers.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/compare_retrievers.py),
[`scripts/fetch_reranker.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/fetch_reranker.py),
[`scripts/search_kb.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/search_kb.py)

## Purpose

Search over the knowledge base, in every form that was measured: keyword (BM25), dense
(exact cosine over embeddings), the two fused by reciprocal rank fusion, keyword search
by section, and a cross-encoder reranker over any of them. The final configuration, and
the search the served agent uses, is keyword search with the reranker over its best 50.
The ideas are explained on [Concepts: Retrieval](../concepts/retrieval.md); this page is
about the code.

Every index is built from the pages' text alone, from the files or from `kb.documents` in
the database. It never opens the manifest or the tables that say which page states which
fact, because those are the answer key.

## How a search flows

```mermaid
flowchart LR
    Q["Question"] --> K["KeywordIndex<br/>BM25, stemming, stopwords"]
    Q -.-> E["Embedder: nomic-embed-text"] -.-> D["DenseIndex<br/>exact cosine, NumPy"]
    K --> H["HybridIndex<br/>reciprocal rank fusion"]
    D -.-> H
    K -->|"best 50"| R["RerankedIndex<br/>cross-encoder, ONNX Runtime"]
    R -->|"best 5"| OUT["Pages shown to the model"]
```

Dotted: the dense parts, which were measured and not accepted.

## The code

One function builds any of them, by name, with a reranker where one is given:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `make_retriever`

```python
if by_section and name != "keyword":
    raise SystemExit("Search by section is built for keyword search only.")
documents = documents_from_database(database_url) if database_url else None
keywords = KeywordIndex(
    None if documents else kb_dir, by_section=by_section, documents=documents
)
first: Retriever = keywords
if name != "keyword":
    cache = kb_dir / "index" if kb_dir else None
    dense = DenseIndex(keywords, Embedder(base_url=base_url), cache)
    first = dense if name == "dense" else HybridIndex(keywords, dense)
return RerankedIndex(first, Reranker(reranker), rerank_depth) if reranker else first
```

The reranker reads each question and page as one pair, at most 512 tokens. A pair that is
too long is cut at the page's end, never the question's start, and the cut is counted:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `RERANKER_TOKENS`

```python
# The most tokens of a pair, the question and the document together, that a reranker is
# given here. It is this code's limit and the same for every reranker, whatever more
# its model could read.
RERANKER_TOKENS = 512
RERANK_DEPTH = 50
```

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `Reranker.fitted`

```python
def fitted(self, query: str) -> str:
    """The question, cut to half of what a pair may hold where it is longer than that."""
    read = self.plain.encode(query, add_special_tokens=False)
    if len(read.ids) <= self.question_tokens:
        return query
    self.questions_cut += 1
    return query[: read.offsets[self.question_tokens][0]]
```

A reranker folder without its `SOURCE` note (where the weights came from, at which
revision, with each file's hash) is refused, so a run never uses weights of unknown
origin:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `Reranker.__init__`

```python
def __init__(self, folder: Path, batch: int = 16) -> None:
    for name in ("model.onnx", "tokenizer.json"):
        if not (folder / name).exists():
            raise SystemExit(f"{folder / name} is not there, so {folder} is not a reranker.")
    self.name, self.batch = folder.name, batch
    note = folder / "SOURCE"
    if not note.exists():
        raise SystemExit(
            f"{note} is not there, so where this reranker is from is not known. "
            "scripts/fetch_reranker.py writes it."
        )
    self.source = note.read_text(encoding="utf-8").strip()
```

## How to run it

```bash
uv run python scripts/fetch_reranker.py cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c44 --out data/models/ms-marco-MiniLM-L6-v2
uv run python scripts/search_kb.py "what does texting Germany cost"
uv run python scripts/compare_retrievers.py --questions data/questions/retrieval.jsonl --split development --depths 5 10 20 50 --retrievers keyword
```

`compare_retrievers.py` measures coverage of the needed facts at each depth, and how
often an out-of-date page is ranked, with no chat model. `--rerank FOLDER` adds rerankers,
`--sections` adds search by section, and `--wording` reads the questions as an answering
run asked them.

## Settings

| Setting | Value | Where |
|---|---|---|
| BM25 `k1`, `b` | 1.2, 0.75 | `KeywordIndex` |
| Reranker | `ms-marco-MiniLM-L6-v2`, revision `233902d25c44`, 91 MB, on the processor | `scripts/fetch_reranker.py` |
| Reranked depth | 50 | `RERANK_DEPTH`, `--rerank-depth` |
| Pair length for the reranker | 512 tokens; the question at most half | `RERANKER_TOKENS` |
| Fusion | best 50 of each list, constant 60 | `FUSION_DEPTH`, `FUSION_CONSTANT` |
| Embedding model and context | `nomic-embed-text`, 2,048 tokens, pages cut at 6,000 characters (counted) | `EMBEDDING_MODEL`, `EMBEDDING_CTX`, `MAX_EMBEDDED_CHARS` |

## Design decisions

- [6. Measure retrieval by coverage@5, not recall@5](../adr/0006-coverage-at-5-not-recall-at-5.md)
- [7. Keyword search first, and no vector database](../adr/0007-keyword-search-first-no-vector-database.md)
- [17. The reranker, and the final configuration](../adr/0017-the-reranker-and-the-final-configuration.md)

## Tests

`tests/test_retrieval.py` runs the indexes on small built knowledge bases and the
reranker on a stand-in model: for example
`test_a_pair_too_long_for_the_model_is_cut_at_the_documents_end_and_counted` and
`test_a_reranker_folder_without_its_files_stops`.

```bash
uv run pytest tests/test_retrieval.py
```

## Limits

- The reranker was chosen among three candidates on 600 development retrieval questions,
  where it covered every needed fact in the best 5 for 548 (91.3%) against keyword
  search's 525 (87.5%); the three rerankers were not told apart, and it was picked as
  the smallest and quickest (one run).
- It can only reorder what keyword search found in its best 50.
- On development, an out-of-date page was among the five for 1,538 questions with
  reranking against 1,278 without (to regenerate).
- The latency of exact dense search was never measured, and no dense search over
  passages or sections was tried.
