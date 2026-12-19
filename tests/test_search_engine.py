"""Unit tests for Mini Search Engine (Crawler, Inverted Index, PageRank, Hybrid Ranking)."""

import unittest
from src import MiniSearchEngine, compute_pagerank

SAMPLE_PAGES = {
    "https://travel.example/": (
        "<html><h1>Turkey Travel Portal</h1>"
        "<a href='https://travel.example/travel_guide.html'>Turkey Travel Guide</a>"
        "<a href='https://travel.example/istanbul.html'>Istanbul Highlights</a></html>"
    ),
    "https://travel.example/travel_guide.html": (
        "<html><p>Explore Istanbul and Konya.</p>"
        "<a href='https://travel.example/galata_tower.html'>Galata Tower Istanbul</a>"
        "<a href='https://travel.example/maidens_tower.html'>Maidens Tower Istanbul</a>"
        "<a href='https://travel.example/konya.html'>Konya Mevlana</a></html>"
    ),
    "https://travel.example/istanbul.html": (
        "<html><p>Istanbul landmarks include Galata Tower and Maidens Tower.</p>"
        "<a href='https://travel.example/galata_tower.html'>Galata Tower</a>"
        "<a href='https://travel.example/maidens_tower.html'>Maidens Tower</a></html>"
    ),
    "https://travel.example/galata_tower.html": (
        "<html><p>Historic stone tower in Beyoglu Istanbul.</p>"
        "<a href='https://travel.example/konya.html'>Konya</a>"
        "<a href='https://travel.example/'>Home</a></html>"
    ),
    "https://travel.example/maidens_tower.html": (
        "<html><p>Iconic Bosphorus landmark in Istanbul.</p>"
        "<a href='https://travel.example/mevlana.html'>Mevlana Museum</a></html>"
    ),
    "https://travel.example/konya.html": (
        "<html><p>Konya is famous for Mevlana and Anatolian heritage.</p>"
        "<a href='https://travel.example/mevlana.html'>Mevlana</a></html>"
    ),
    "https://travel.example/mevlana.html": (
        "<html><p>Mevlana Museum in Konya attracts visitors worldwide.</p></html>"
    ),
}


class TestMiniSearchEngine(unittest.TestCase):
    def setUp(self):
        self.engine = MiniSearchEngine(fetcher=lambda u: SAMPLE_PAGES.get(u, "")).build("https://travel.example/")

    def test_crawls_all_reachable_pages(self):
        self.assertEqual(len(self.engine.graph), len(SAMPLE_PAGES))
        self.assertIn("https://travel.example/mevlana.html", self.engine.graph)

    def test_pagerank_sums_to_one_with_dangling_node(self):
        total = sum(self.engine.pageranks.values())
        self.assertAlmostEqual(total, 1.0, places=6)
        self.assertGreater(
            self.engine.pageranks["https://travel.example/mevlana.html"],
            self.engine.pageranks["https://travel.example/travel_guide.html"],
        )

    def test_search_modes_return_ranked_results(self):
        res_hybrid = self.engine.search("Mevlana", mode="hybrid")
        res_pr = self.engine.search("Mevlana", mode="pagerank")
        res_tfidf = self.engine.search("Mevlana", mode="tfidf")
        self.assertGreaterEqual(len(res_hybrid), 3)
        self.assertEqual(res_pr[0].url, "https://travel.example/mevlana.html")
        self.assertTrue(all(a.score >= b.score for a, b in zip(res_tfidf, res_tfidf[1:])))

    def test_empty_or_missing_query(self):
        self.assertEqual(self.engine.search("nonexistentterm"), [])


if __name__ == "__main__":
    unittest.main()
