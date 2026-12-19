"""Iterative PageRank with dangling-node redistribution and convergence checking."""

from __future__ import annotations


def compute_pagerank(
    graph: dict[str, list[str]],
    damping_factor: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[dict[str, float], int]:
    """Compute PageRank scores ensuring probability mass conservation (sum == 1).

    Properly redistributes probability mass from dangling (sink) nodes with no
    outbound links uniformly across all pages in the graph.
    """
    if not graph:
        return {}, 0

    all_nodes = set(graph.keys())
    for targets in graph.values():
        all_nodes.update(targets)

    adj: dict[str, list[str]] = {n: list(dict.fromkeys(graph.get(n, []))) for n in all_nodes}
    n_nodes = len(adj)
    ranks = {node: 1.0 / n_nodes for node in adj}

    inbound: dict[str, list[str]] = {node: [] for node in adj}
    for src, targets in adj.items():
        for dst in targets:
            inbound[dst].append(src)

    dangling_nodes = [node for node, targets in adj.items() if len(targets) == 0]

    iterations = 0
    for it in range(1, max_iter + 1):
        iterations = it
        dangling_mass = sum(ranks[node] for node in dangling_nodes)
        base_rank = (1.0 - damping_factor) / n_nodes + damping_factor * (dangling_mass / n_nodes)

        new_ranks: dict[str, float] = {}
        for node in adj:
            in_contrib = sum(ranks[src] / len(adj[src]) for src in inbound[node])
            new_ranks[node] = base_rank + damping_factor * in_contrib

        diff = sum(abs(new_ranks[node] - ranks[node]) for node in adj)
        ranks = new_ranks
        if diff < tol:
            break

    return ranks, iterations
