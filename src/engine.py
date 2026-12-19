"""Combined Mini Search Engine supporting Boolean, PageRank, TF-IDF, and Hybrid ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .crawler import WebCrawler
from .indexer import InvertedIndex
from .pagerank import compute_pagerank


@dataclass(frozen=True)
class SearchResult:
    url: str
    score: float
    tfidf: float
    pagerank: float


class MiniSearchEngine:
    """End-to-end mini search engine: crawl -> index -> PageRank -> hybrid search."""

    def __init__(self, fetcher: Callable[[str], str], damping_factor: float = 0.85) -> None:
        self.crawler = WebCrawler(fetcher=fetcher, strategy="bfs")
        self.damping_factor = damping_factor
        self.graph: dict[str, list[str]] = {}
        self.documents: dict[str, str] = {}
        self.index = InvertedIndex()
        self.pageranks: dict[str, float] = {}
        self.pagerank_iters: int = 0

    def build(self, seed_url: str) -> "MiniSearchEngine":
        self.graph, self.documents = self.crawler.crawl(seed_url)
        self.index = InvertedIndex().build(self.documents)
        self.pageranks, self.pagerank_iters = compute_pagerank(
            self.graph, damping_factor=self.damping_factor
        )
        return self

    def search(self, query: str, mode: str = "hybrid", alpha: float = 0.6) -> list[SearchResult]:
        """Search indexed pages.

        Parameters
        ----------
        query : str
            Free-text search query.
        mode : {"hybrid", "pagerank", "tfidf"}, default="hybrid"
            Ranking strategy.
        alpha : float, default=0.6
            Weight on normalized TF-IDF in hybrid mode; (1 - alpha) on normalized PageRank.
        """
        if mode not in {"hybrid", "pagerank", "tfidf"}:
            raise ValueError("mode must be 'hybrid', 'pagerank', or 'tfidf'.")

        tfidf_map = self.index.tfidf_scores(query)
        if not tfidf_map:
            return []

        max_tfidf = max(tfidf_map.values()) or 1.0
        max_pr = max(self.pageranks.get(u, 0.0) for u in tfidf_map) or 1.0

        results: list[SearchResult] = []
        for url, tf_val in tfidf_map.items():
            pr_val = self.pageranks.get(url, 0.0)
            if mode == "tfidf":
                score = tf_val
            elif mode == "pagerank":
                score = pr_val
            else:
                score = alpha * (tf_val / max_tfidf) + (1.0 - alpha) * (pr_val / max_pr)
            results.append(SearchResult(url=url, score=score, tfidf=tf_val, pagerank=pr_val))

        results.sort(key=lambda r: (-r.score, r.url))
        return results
