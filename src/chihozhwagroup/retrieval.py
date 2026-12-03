"""Search over the knowledge base: keyword, dense, and the two fused.

Every index is built from the document files alone. It never opens `manifest.jsonl`,
which holds the answer key (which facts each document states, and whether it is out of
date). A document's id is its path under the knowledge base folder.
"""

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import bm25s  # type: ignore[import-untyped]
import httpx
import numpy as np
import pdfplumber
import Stemmer  # type: ignore[import-not-found]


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


class KeywordIndex:
    """BM25 over whole documents, with English stemming and stopwords."""

    def __init__(self, kb_dir: Path, k1: float = 1.2, b: float = 0.75) -> None:
        files = sorted(p for p in (kb_dir / "docs").rglob("*") if p.is_file())
        if not files:
            raise FileNotFoundError(f"No documents under {kb_dir / 'docs'}")
        self.paths = [str(p.relative_to(kb_dir)) for p in files]
        self.texts = [read_document(p) for p in files]
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25(k1=k1, b=b)
        self.bm25.index(self.tokens(self.texts), show_progress=False)

    def tokens(self, texts: list[str]) -> Any:
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        ranked, scores = self.bm25.retrieve(self.tokens([query]), k=k, show_progress=False)
        return [
            Hit(self.paths[i], self.texts[i], float(score))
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


class HybridIndex:
    """Keyword and dense results merged by reciprocal rank fusion.

    Each document scores 1 / (60 + its rank) in each list it appears in, and the sums
    are ranked. Only ranks are used, so the two kinds of score need no common scale.
    """

    def __init__(self, keywords: KeywordIndex, dense: DenseIndex, depth: int = 50) -> None:
        self.keywords, self.dense, self.depth = keywords, dense, depth

    def search(self, query: str, k: int = 5, constant: int = 60) -> list[Hit]:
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


RETRIEVERS = ("keyword", "dense", "hybrid")


def make_retriever(name: str, kb_dir: Path, base_url: str = "http://localhost:11434") -> Retriever:
    keywords = KeywordIndex(kb_dir)
    if name == "keyword":
        return keywords
    dense = DenseIndex(keywords, Embedder(base_url=base_url), kb_dir / "index")
    return dense if name == "dense" else HybridIndex(keywords, dense)
