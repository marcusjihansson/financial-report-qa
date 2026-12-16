import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if not find_spec("numpy"):
    raise unittest.SkipTest("Requires numpy")

from learned_retrieval_policy.search.fusion import fuse
from learned_retrieval_policy.search.sparse import bm25


class SearchTests(unittest.TestCase):
    def test_rrf_unique_votes_ties_and_truncation(self):
        a, b, c = [SimpleNamespace(id=i) for i in range(3)]
        hits, trace = fuse({"dense": [b, b, a, c], "bm25": [a, b]}, limit=2)
        self.assertEqual(hits, [a, b])
        self.assertEqual(trace["ranks"][0], {"id": 0, "dense": 2, "bm25": 1})
        self.assertEqual(trace["duplicates"], 3)
        self.assertEqual(trace["truncated"], 1)

    def test_bm25_length_normalisation_ties_and_absent_terms(self):
        docs = [
            SimpleNamespace(id=i, title="", content=t)
            for i, t in [(2, "lake"), (1, "Lake"), (3, "lake near a forest"), (4, "river")]
        ]
        self.assertEqual([d.id for d in bm25("lake", docs, 10)], [1, 2, 3])
        self.assertEqual(bm25("snow", docs, 10), [])
        self.assertEqual(bm25("snow", [], 10), [])
