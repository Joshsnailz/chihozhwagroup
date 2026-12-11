"""Search over the knowledge base: keyword, dense, the two fused, and a reranker over any.

Every index is built from the documents' text alone: the files under a knowledge base
folder, or the same text from the `kb.documents` table (`documents_from_database`). It
never opens `manifest.jsonl` or the `kb.manifest` and `kb.statements` tables, which hold
the answer key (which facts each document states, and whether it is out of date). A
document's id is its path under the knowledge base folder.
"""

import hashlib
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import bm25s  # type: ignore[import-untyped]
import httpx
import numpy as np
import onnxruntime  # type: ignore[import-untyped]
import pdfplumber
import Stemmer  # type: ignore[import-not-found]
from tokenizers import Tokenizer


def read_document(path: Path) -> str:
    if path.suffix == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


@dataclass(frozen=True)
class Hit:
    path: str
    text: str
    score: float
    # Which section of the document the text is, counted from 1. 0: the whole document.
    section: int = 0


SECTION_HEADING = re.compile(r"(?m)^## ")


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


def documents_from_database(url: str) -> list[tuple[str, str]]:
    """Each document's path and text from `kb.documents`, in the order the files would be
    read in (path part by part), so that documents scoring the same are ranked as from the
    files. Only the path and the text are read."""
    from chihozhwagroup.db import Database

    database = Database(url)
    try:
        rows = database.execute("select path, text from kb.documents").fetchall()
    finally:
        database.close()
    if not rows:
        raise FileNotFoundError("No documents in kb.documents: fill it with chihozhwagroup.seed")
    return sorted(((row["path"], row["text"]) for row in rows), key=lambda r: PurePosixPath(r[0]))


# The words keyword search leaves out, and how it cuts a word to its stem.
STOPWORDS, STEMMER = "en", "english"


class KeywordIndex:
    """BM25 with English stemming and stopwords, over whole documents or over their sections.

    With `by_section` a document that has sections is indexed as those, each a hit of
    its own under the document's path, and `documents_cut` counts such documents.

    The other documents are indexed whole as before, but they are not ranked as before.
    The index has more entries and other word statistics, and documents that score the
    same are put in no promised order, so for a question that no section answers the
    best five can still come out in another order, or be another five.
    """

    def __init__(
        self,
        kb_dir: Path | None,
        k1: float = 1.2,
        b: float = 0.75,
        by_section: bool = False,
        documents: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        """Over the files under `kb_dir`, or over `documents` (path and text, in the order
        `documents_from_database` gives) where they are given."""
        if documents is None:
            if kb_dir is None:
                raise ValueError("Give a knowledge base folder or the documents.")
            files = sorted(p for p in (kb_dir / "docs").rglob("*") if p.is_file())
            if not files:
                raise FileNotFoundError(f"No documents under {kb_dir / 'docs'}")
            documents = [(str(file.relative_to(kb_dir)), read_document(file)) for file in files]
        self.paths: list[str] = []
        self.texts: list[str] = []
        self.numbers: list[int] = []
        self.by_section = by_section
        self.documents_cut = 0
        self.whole: dict[str, str] = {}
        for path, whole in documents:
            self.whole[path] = whole
            parts = sections(whole) if by_section else [whole]
            self.documents_cut += len(parts) > 1
            for number, part in enumerate(parts, 1):
                self.paths.append(path)
                self.texts.append(part)
                self.numbers.append(number if len(parts) > 1 else 0)
        self.stemmer = Stemmer.Stemmer(STEMMER)
        self.bm25 = bm25s.BM25(k1=k1, b=b)
        self.bm25.index(self.tokens(self.texts), show_progress=False)

    def tokens(self, texts: list[str]) -> Any:
        return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=self.stemmer, show_progress=False)

    def settings(self) -> dict[str, Any]:
        """What the ranking was built with, for the record of a measurement."""
        return {
            "k1": self.bm25.k1,
            "b": self.bm25.b,
            "method": self.bm25.method,
            "idf_method": self.bm25.idf_method,
            "stopwords": STOPWORDS,
            "stemmer": STEMMER,
        }

    def search(self, query: str, k: int = 5) -> list[Hit]:
        # Asked for more than there is, it gives all there is.
        k = min(k, len(self.paths))
        ranked, scores = self.bm25.retrieve(self.tokens([query]), k=k, show_progress=False)
        return [
            Hit(self.paths[i], self.texts[i], float(score), self.numbers[i])
            for i, score in zip(ranked[0], scores[0], strict=True)
        ]


EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_CTX = 2048
# The model was trained with these prefixes, and expects them.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
# A document longer than the embedding context is cut to this many characters. The cut
# is counted and reported, never silent.
MAX_EMBEDDED_CHARS = 6000


class Embedder:
    """Embeddings from Ollama. A text that does not fit is an error, not a silent cut."""

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        base_url: str = "http://localhost:11434",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._http = httpx.Client(base_url=base_url, timeout=300, transport=transport)

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), batch):
            response = self._http.post(
                "/api/embed",
                json={
                    "model": self.model,
                    "input": texts[start : start + batch],
                    "truncate": False,
                    "options": {"num_ctx": EMBEDDING_CTX},
                },
            )
            if response.status_code != httpx.codes.OK:
                raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
            rows += response.json()["embeddings"]
        matrix = np.asarray(rows, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class DenseIndex:
    """Exact cosine search over one embedding per document, held in a NumPy matrix.

    The embeddings are kept in `cache`, keyed by the documents' own text and the model,
    so a rebuilt knowledge base is never searched with old embeddings.
    """

    def __init__(self, keywords: KeywordIndex, embedder: Embedder, cache: Path | None) -> None:
        self.paths, self.texts, self.embedder = keywords.paths, keywords.texts, embedder
        digest = hashlib.sha256()
        digest.update(f"{embedder.model}:{DOCUMENT_PREFIX}:{MAX_EMBEDDED_CHARS}".encode())
        for path, text in zip(self.paths, self.texts, strict=True):
            digest.update(f"{path}\n{text}\n".encode())
        self.cut_short = sum(1 for text in self.texts if len(text) > MAX_EMBEDDED_CHARS)
        file = cache / f"dense-{digest.hexdigest()[:16]}.npy" if cache else None
        if file and file.exists():
            self.matrix = np.load(file)
        else:
            self.matrix = embedder.embed(
                [DOCUMENT_PREFIX + text[:MAX_EMBEDDED_CHARS] for text in self.texts]
            )
            if file:
                file.parent.mkdir(parents=True, exist_ok=True)
                np.save(file, self.matrix)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.matrix @ self.embedder.embed([QUERY_PREFIX + query])[0]
        best = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.paths[i], self.texts[i], float(scores[i])) for i in best]


# Fused search takes this many of the best of each list, and adds this constant to a rank.
FUSION_DEPTH, FUSION_CONSTANT = 50, 60


class HybridIndex:
    """Keyword and dense results merged by reciprocal rank fusion.

    Each document scores 1 / (60 + its rank) in each list it appears in, and the sums
    are ranked. Only ranks are used, so the two kinds of score need no common scale.
    """

    def __init__(
        self, keywords: KeywordIndex, dense: DenseIndex, depth: int = FUSION_DEPTH
    ) -> None:
        self.keywords, self.dense, self.depth = keywords, dense, depth

    def search(self, query: str, k: int = 5, constant: int = FUSION_CONSTANT) -> list[Hit]:
        fused: dict[str, float] = {}
        texts: dict[str, str] = {}
        for index in (self.keywords, self.dense):
            for rank, hit in enumerate(index.search(query, self.depth), 1):
                fused[hit.path] = fused.get(hit.path, 0.0) + 1 / (constant + rank)
                texts[hit.path] = hit.text
        best = sorted(fused, key=lambda path: (-fused[path], path))[:k]
        return [Hit(path, texts[path], fused[path]) for path in best]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


# The most tokens of a pair, the question and the document together, that a reranker is
# given here. It is this code's limit and the same for every reranker, whatever more
# its model could read.
RERANKER_TOKENS = 512
RERANK_DEPTH = 50


def shown_text(kb_dir: Path | KeywordIndex, path: str, section: int = 0) -> str:
    """The text a hit showed: the document, or its section of that number counted from 1.

    From the file under a knowledge base folder, or from an index's own copy of the text
    (an index built from the database has no folder)."""
    whole = kb_dir.whole[path] if isinstance(kb_dir, KeywordIndex) else read_document(kb_dir / path)
    return sections(whole)[section - 1] if section else whole


class Reranker:
    """A cross-encoder: it reads the question and one document together and scores the pair.

    It is run through onnxruntime on the processor, from a folder that holds `model.onnx`
    and `tokenizer.json` (`scripts/fetch_reranker.py` makes one, with a `SOURCE` note of
    where the two are from). A pair longer than `RERANKER_TOKENS` is cut at the end of
    the document, and `cut` counts the pairs that were, so the cut is never silent. A
    question longer than half of that is first cut to half, so that some of the document
    is always read, and `questions_cut` counts those.
    """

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
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=RERANKER_TOKENS, strategy="only_second")
        self.tokenizer.no_padding()
        # The same tokenizer with nothing cut, to measure a question by itself.
        self.plain = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.plain.no_truncation()
        self.plain.no_padding()
        self.question_tokens = RERANKER_TOKENS // 2
        padding = [self.tokenizer.token_to_id(token) for token in ("[PAD]", "<pad>")]
        if all(i is None for i in padding):
            raise SystemExit(f"The tokenizer in {folder} has no [PAD] or <pad> token to pad with.")
        self.pad = next(i for i in padding if i is not None)
        self.session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.wanted = [given.name for given in self.session.get_inputs()]
        self.pairs = self.cut = self.questions_cut = 0

    def fitted(self, query: str) -> str:
        """The question, cut to half of what a pair may hold where it is longer than that."""
        read = self.plain.encode(query, add_special_tokens=False)
        if len(read.ids) <= self.question_tokens:
            return query
        self.questions_cut += 1
        return query[: read.offsets[self.question_tokens][0]]

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """A score for each text, higher for a better match. Only their order has meaning."""
        query = self.fitted(query)
        scored: list[float] = []
        for start in range(0, len(texts), self.batch):
            read = self.tokenizer.encode_batch(
                [(query, text) for text in texts[start:][: self.batch]]
            )
            self.pairs += len(read)
            self.cut += sum(1 for one in read if one.overflowing)
            width = max(len(one.ids) for one in read)
            columns = {
                "input_ids": [one.ids + [self.pad] * (width - len(one.ids)) for one in read],
                "attention_mask": [
                    one.attention_mask + [0] * (width - len(one.ids)) for one in read
                ],
                "token_type_ids": [one.type_ids + [0] * (width - len(one.ids)) for one in read],
            }
            given = {name: np.asarray(columns[name], dtype=np.int64) for name in self.wanted}
            logits = self.session.run(None, given)[0]
            scored += [float(row[0]) for row in np.asarray(logits).reshape(len(read), -1)]
        return scored


class RerankedIndex:
    """The best `depth` documents of a first search, put in the order a reranker gives them.

    The reranker sees only what the first search found, so a fact the first search does
    not bring into its best `depth` cannot be recovered. Asked for more than `depth`,
    it reranks that many.
    """

    def __init__(self, first: Retriever, reranker: Reranker, depth: int = RERANK_DEPTH) -> None:
        self.first, self.reranker, self.depth = first, reranker, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        found = self.first.search(query, max(self.depth, k))
        scores = self.reranker.scores(query, [hit.text for hit in found])
        # Ties go by path and section, so the order does not depend on the first search's.
        best = sorted(
            zip(found, scores, strict=True),
            key=lambda one: (-one[1], one[0].path, one[0].section),
        )
        return [replace(hit, score=score) for hit, score in best[:k]]


RETRIEVERS = ("keyword", "dense", "hybrid")


def make_retriever(
    name: str,
    kb_dir: Path | None,
    base_url: str = "http://localhost:11434",
    reranker: Path | None = None,
    rerank_depth: int = RERANK_DEPTH,
    by_section: bool = False,
    database_url: str | None = None,
) -> Retriever:
    """The search of that name, with its best `rerank_depth` reranked where a reranker is given.

    Over the files under `kb_dir`, or over `kb.documents` where `database_url` is given
    (then `kb_dir`, if given, only holds the dense search's cache of embeddings).

    Sections are offered with keyword search only. The dense and fused searches key a
    document by its path, and two sections of one document share it.
    """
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
