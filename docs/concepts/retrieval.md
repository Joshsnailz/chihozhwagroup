# Retrieval

This page covers how the agent finds the pages it answers from: retrieval-augmented
generation, keyword search (BM25), embeddings and dense search, hybrid search with
reciprocal rank fusion, cross-encoder reranking, chunking, and how retrieval is measured
(coverage@k).

## Retrieval-augmented generation

**In plain terms.** A model on its own knows nothing about an invented telecom's prices.
*Retrieval-augmented generation* (RAG) fixes that by searching a knowledge base for the
question, putting the best few pages into the prompt, and telling the model to answer
only from them. Two things can then go wrong, and they are measured apart: the search
can miss the page that holds the answer, or the model can misread a page it was shown.

**How this project does it.** The answering pipeline searches, keeps the five best
pages, and puts them after the fixed instructions and before the customer's message:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `messages`

```python
def messages(question: str, hits: list[Hit], system: str = SYSTEM) -> list[dict[str, str]]:
    # A section is named with its document, so two sections of one document can be told apart.
    documents = "\n\n".join(
        f"[Document {i}: {hit.path}{f', section {hit.section}' if hit.section else ''}]\n{hit.text}"
        for i, hit in enumerate(hits, 1)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{documents}\n\nCustomer's message: {question}"},
    ]
```

The knowledge base has 3,228 pages generated from the facts, 691 of them out-of-date
copies on purpose, in HTML, Markdown, plain text and PDF
([Knowledge base](../components/knowledge-base.md)).

## BM25 keyword search

**In plain terms.** *Keyword search* ranks pages by the words they share with the
question. *BM25* is the standard formula: a word counts for more when it is rare across
the knowledge base, and repeated use of a word in one page counts for less and less.
*Stemming* cuts words to a common root ("roaming" and "roam"), and *stopwords* (such as
"the") are ignored.

**How this project does it.** The baseline is BM25 over whole pages, with English
stemming and stopwords, through the `bm25s` library. No model and no index server:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `KeywordIndex.search`

```python
def search(self, query: str, k: int = 5) -> list[Hit]:
    # Asked for more than there is, it gives all there is.
    k = min(k, len(self.paths))
    ranked, scores = self.bm25.retrieve(self.tokens([query]), k=k, show_progress=False)
    return [
        Hit(self.paths[i], self.texts[i], float(score), self.numbers[i])
        for i, score in zip(ranked[0], scores[0], strict=True)
    ]
```

The index is built from the pages' text alone. It never opens the manifest that says
which page states which fact, because that is the answer key.

## Embeddings and dense search

**In plain terms.** An *embedding model* turns a text into a list of numbers (a vector)
such that texts with similar meaning get similar vectors. *Dense search* embeds the
question and returns the pages whose vectors are closest, so it can match meaning where
the words differ. A *vector database* is a store built to do that search quickly over
millions of vectors.

**How this project does it.** With about 3,000 pages there was no need for a vector
database: dense search is exact cosine similarity over a NumPy matrix of one
`nomic-embed-text` embedding per page
([decision record 7](../adr/0007-keyword-search-first-no-vector-database.md)). A page
longer than 6,000 characters is cut before it is embedded and the cut is counted, and a
text that still does not fit the embedding model's context is an error, never a silent
cut:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `DenseIndex.search`

```python
def search(self, query: str, k: int = 5) -> list[Hit]:
    scores = self.matrix @ self.embedder.embed([QUERY_PREFIX + query])[0]
    best = np.argsort(-scores, kind="stable")[:k]
    return [Hit(self.paths[i], self.texts[i], float(scores[i])) for i in best]
```

It lost badly. Correct by rule, one run, on the development questions the system was
developed on: whole-document dense search scored 777 of 3,400 (22.9%) against the
baseline's 2,418 (71.1%), -48.3 points (-50.8 to -45.7), and its coverage@5 fell to
21.5%. My reading of why, from one early look and not a measurement, is that one
embedding per page cannot tell this knowledge base's near-identical pages apart (a page
per country, per town and per plan, from the same template). It is a result about
whole-document embeddings on this knowledge base, not about dense retrieval in general.

## Hybrid search with reciprocal rank fusion

**In plain terms.** *Hybrid search* runs keyword and dense search and merges the two
lists. *Reciprocal rank fusion* (RRF) merges by rank alone, so the two kinds of score
need no common scale: each page scores 1 / (60 + its rank) in each list it appears in,
and the sums are ranked.

**How this project does it.**

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `HybridIndex.search`

```python
def search(self, query: str, k: int = 5, constant: int = FUSION_CONSTANT) -> list[Hit]:
    fused: dict[str, float] = {}
    texts: dict[str, str] = {}
    for index in (self.keywords, self.dense):
        for rank, hit in enumerate(index.search(query, self.depth), 1):
            fused[hit.path] = fused.get(hit.path, 0.0) + 1 / (constant + rank)
            texts[hit.path] = hit.text
    best = sorted(fused, key=lambda path: (-fused[path], path))[:k]
    return [Hit(path, texts[path], fused[path]) for path in best]
```

Fusing a good list with a poor one made it worse than the good list alone: 2,145 of
3,400 (63.1%), -8.0 points (-9.7 to -6.4), coverage@5 73.4%, correct by rule, one run,
development. Not accepted.

## Cross-encoder reranking

**In plain terms.** A *cross-encoder* is a small model that reads the question and one
page together and scores the pair. It is slower than comparing embeddings, because it
reads every pair, but it can tell near-identical pages apart. *Reranking* uses it on the
first search's best few dozen pages and shows the top of its new order.

**How this project does it.** Keyword search fetches the best 50, and
`ms-marco-MiniLM-L6-v2` (91 MB, run on the processor through ONNX Runtime) reorders
them. The reranker can only reorder what the first search found:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `RerankedIndex.search`

```python
def search(self, query: str, k: int = 5) -> list[Hit]:
    found = self.first.search(query, max(self.depth, k))
    scores = self.reranker.scores(query, [hit.text for hit in found])
    # Ties go by path and section, so the order does not depend on the first search's.
    best = sorted(
        zip(found, scores, strict=True),
        key=lambda one: (-one[1], one[0].path, one[0].section),
    )
    return [replace(hit, score=score) for hit, score in best[:k]]
```

Each question and page pair is cut at 512 tokens, and the cut is counted, never silent.
This is the change that was kept. Correct by rule, one run each: on development,
in-sample, 2,634 of 3,400 (77.5%), +6.4 points (4.9 to 7.8); on held-out, 1,146 of 1,446
(79.3%) against the baseline's 1,032 (71.4%), +7.9 points (5.6 to 10.3), with no
reranked reply checked by hand and the reranker chosen on development questions. Its
cost: the wait with the search in it is 5.58 seconds at the 95th percentile on
development and 5.98 on held-out, against a 2-second target, **missed**. How it was
chosen is in [decision record 17](../adr/0017-the-reranker-and-the-final-configuration.md).

## Chunking

**In plain terms.** *Chunking* cuts long documents into smaller passages before they are
indexed, so a search can return the one part that answers the question rather than a
whole long page.

**How this project does it.** Search by section cuts a Markdown page at its second-level
headings and keeps the page's opening lines with each section, since a section alone does
not say what it is a section of:

[`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `sections`

```python
def sections(text: str) -> list[str]:
    """A document cut at its second-level headings, or whole where it has fewer than two.

    Each section keeps the document's opening lines above it (its title and what it says
    it covers), since a section alone does not say what it is a section of. Headings are
    read as Markdown writes them, so a page or a price table is never cut: once read,
    neither has such a line.
    """
    starts = [found.start() for found in SECTION_HEADING.finditer(text)]
    if len(starts) < 2:
        return [text]
    opening = text[: starts[0]].strip()
    ends = [*starts[1:], len(text)]
    return [
        f"{opening}\n\n{text[start:end].strip()}".strip()
        for start, end in zip(starts, ends, strict=True)
    ]
```

It was built, checked without a model, and **not run**. Only 13 long terms pages have
sections; the rest of the knowledge base is already passage-sized (median 53 words, a
figure with no committed command yet: to regenerate). On
the 6,482 development retrieval questions in machine-reworded wording, whole pages
covered every needed fact in the best 5 for 82.2%, and sections for between 80.4% and
81.4% (a range, because the answer key says what a page states, not which section). So
this knowledge base cannot answer the chunking question; one with long pages could.

## Measuring retrieval: coverage@k

**In plain terms.** The usual measures count how many of the relevant pages appear in
the top *k* (*recall@k*), or reward a relevant page near the top (*MRR*, *nDCG*). They
assume a question has a handful of relevant pages.

**How this project does it.** Here one fact is stated on many pages (the plan page, the
bundle pages, the comparison pages, the price guide), so recall@5 cannot reach 90% for
most questions however good the search is. The target is instead **coverage@5**: every
fact the answer needs is stated, with its current value, by at least one of the five
pages shown ([decision record 6](../adr/0006-coverage-at-5-not-recall-at-5.md)). An
out-of-date copy that states the old value does not count.

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `retrieval_measures`

```python
def retrieval_measures(
    question: dict,
    retrieved: list[str],
    relevance: DocumentIndex,
    sections: list[int] | None = None,
) -> dict:
    """Whether the documents the model was shown stated what the answer needs.

    The answer key says what a document states, not which of its sections states it. A
    section is credited with all of it, which may be more than the section holds, so
    where sections were shown a second measure counts the whole documents alone.
    """
    if not question["needs"]:
        return {}
    relevant = relevance.relevant(question["needs"])
    covered = set().union(*(relevant.get(path, set()) for path in retrieved))
    measured = {
        "any_relevant_retrieved": any(path in relevant for path in retrieved),
        "all_needs_retrieved": len(covered) == len(question["needs"]),
    }
    if sections is not None:
        whole = [path for path, section in zip(retrieved, sections, strict=True) if not section]
        surely = set().union(*(relevant.get(path, set()) for path in whole))
        measured["all_needs_retrieved_from_whole_documents"] = len(surely) == len(question["needs"])
    return measured
```

| | Baseline (keyword search) | Final configuration (with reranking) |
|---|---|---|
| Coverage@5, development (in-sample) | 2,650 of 3,196 (82.9%): **missed** | 92.7% |
| Coverage@5, held-out | 1,172 of 1,360 (86.2%): **missed** | 1,261 of 1,360 (92.7%): met |

Target 90%; one run of each configuration. Coverage is reported beside answer
correctness and never merged with it: an answer can be wrong with full coverage, or
rightly declined without it.
