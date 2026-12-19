"""Inverted Index with tokenization and TF-IDF scoring."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u00C0-\u024F]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer supporting Latin/Turkish characters."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class InvertedIndex:
    """Inverted index supporting exact keyword lookup and TF-IDF ranking."""

    def __init__(self) -> None:
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lengths: dict[str, int] = {}
        self.num_docs: int = 0

    def add_document(self, url: str, text: str) -> None:
        tokens = tokenize(text)
        if url not in self.doc_lengths:
            self.num_docs += 1
        self.doc_lengths[url] = max(len(tokens), 1)
        counts = Counter(tokens)
        for term, tf in counts.items():
            self.postings[term][url] = tf

    def build(self, documents: dict[str, str]) -> "InvertedIndex":
        for url, text in documents.items():
            self.add_document(url, text)
        return self

    def lookup(self, query: str) -> list[str]:
        """Return all URLs containing at least one query token."""
        tokens = tokenize(query)
        matched: set[str] = set()
        for tok in tokens:
            matched.update(self.postings.get(tok, {}).keys())
        return sorted(matched)

    def tfidf_scores(self, query: str) -> dict[str, float]:
        """Compute smooth TF-IDF relevance scores for a multi-term query."""
        tokens = tokenize(query)
        scores: dict[str, float] = defaultdict(float)
        if not tokens or self.num_docs == 0:
            return {}

        for tok in tokens:
            docs_with_term = self.postings.get(tok, {})
            if not docs_with_term:
                continue
            df = len(docs_with_term)
            idf = math.log((1.0 + self.num_docs) / (1.0 + df)) + 1.0
            for url, raw_tf in docs_with_term.items():
                tf = raw_tf / self.doc_lengths[url]
                scores[url] += tf * idf

        return dict(scores)
