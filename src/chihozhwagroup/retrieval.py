"""Keyword search over the knowledge base.

The index is built from the document files alone. It never opens `manifest.jsonl`,
which holds the answer key (which facts each document states, and whether it is out of
date). A document's id is its path under the knowledge base folder.
"""

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bm25s  # type: ignore[import-untyped]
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
