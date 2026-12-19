"""HTML parser and BFS/DFS web crawler over pluggable page fetchers."""

from __future__ import annotations

from collections import deque
from html.parser import HTMLParser
from typing import Callable


class _LinkAndTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.links.append(value.strip())

    def handle_data(self, data: str) -> None:
        stripped = data.strip()
        if stripped:
            self._text_parts.append(stripped)

    @property
    def text(self) -> str:
        return " ".join(self._text_parts)


def parse_html(html: str) -> tuple[str, list[str]]:
    """Extract clean visible text and deduplicated outbound href links from HTML."""
    parser = _LinkAndTextParser()
    parser.feed(html)
    parser.close()
    unique_links = list(dict.fromkeys(parser.links))
    return parser.text, unique_links


class WebCrawler:
    """Graph crawler supporting BFS/DFS traversal and cycle protection."""

    def __init__(self, fetcher: Callable[[str], str], strategy: str = "bfs") -> None:
        if strategy not in {"bfs", "dfs"}:
            raise ValueError("strategy must be 'bfs' or 'dfs'.")
        self.fetcher = fetcher
        self.strategy = strategy

    def crawl(self, seed_url: str, max_pages: int | None = None) -> tuple[dict[str, list[str]], dict[str, str]]:
        """Crawl starting from seed_url.

        Returns
        -------
        graph : dict[str, list[str]]
            Adjacency list mapping each crawled URL to its outbound links.
        documents : dict[str, str]
            Cleaned visible text extracted from each crawled URL.
        """
        frontier: deque[str] = deque([seed_url])
        visited: set[str] = set()
        graph: dict[str, list[str]] = {}
        documents: dict[str, str] = {}

        while frontier:
            if max_pages is not None and len(visited) >= max_pages:
                break
            url = frontier.popleft() if self.strategy == "bfs" else frontier.pop()
            if url in visited:
                continue

            visited.add(url)
            html = self.fetcher(url)
            text, links = parse_html(html)
            documents[url] = text
            graph[url] = links

            for link in links:
                if link not in visited and link not in frontier:
                    frontier.append(link)

        return graph, documents
