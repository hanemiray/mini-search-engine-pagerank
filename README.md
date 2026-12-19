# Mini Search Engine (Crawler, TF-IDF Inverted Index & PageRank)

A modular Python search engine implementing graph-based crawling, HTML parsing, TF-IDF inverted indexing, and damped PageRank with dangling-node mass conservation.

## Architecture

- `src/crawler.py`: BFS/DFS graph crawler with cycle protection and `HTMLParser`-based text/link extraction.
- `src/indexer.py`: Case-folded inverted index with smooth TF-IDF multi-term query scoring.
- `src/pagerank.py`: Iterative PageRank with convergence tolerance (`tol=1e-8`) and dangling-node redistribution ($\sum PR(i) = 1.0$).
- `src/engine.py`: Unified search interface supporting `tfidf`, `pagerank`, and `hybrid` ranking.

## PageRank Distribution

![PageRank Scores](assets/pagerank_scores.png)

## Quickstart & Testing

```bash
python -m unittest discover -s tests -v
```
