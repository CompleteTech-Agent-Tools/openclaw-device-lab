"""Ranking contract checks for the binary overlap retrieval engines."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import retrieval


class RetrievalRankingTests(unittest.TestCase):
    def assert_all_engines(self, docs, queries, expected):
        oracle, _ = retrieval.oracle(docs, queries)
        self.assertEqual(oracle, expected)
        for engine_type in (retrieval.Scan, retrieval.Cached, retrieval.Index):
            with self.subTest(engine=engine_type.__name__):
                engine = engine_type(docs)
                self.assertEqual([engine.predict(text) for _, text in queries], expected)

    def test_tied_cutoff_uses_document_id_and_postings_order_does_not_matter(self):
        # Map the first query token iterated by Index to the later tied ID.
        # Hand scores for both tokens: id 0 scores 2; ids 1, 2, 3 score 1.
        # This makes the index encounter id 3 before id 2 on every hash seed.
        first = next(iter({'x', 'y'}))
        second = 'y' if first == 'x' else 'x'
        # The first two votes are amber and cobalt. Selecting id 2 makes
        # amber the majority; replacing it with tied id 3 makes cobalt win.
        docs = [
            ('amber', 'x y'),
            ('cobalt', 'x'),
            ('amber', second),
            ('cobalt', first),
        ]
        queries = [('tie', f'{second} {first}'), ('tie', f'{first} {second}'),
                   ('tie', f'{second} {second} {first} {first}')]
        expected = [{'ids': [0, 1, 2], 'label': 'amber'}] * len(queries)
        self.assert_all_engines(docs, queries, expected)

    def test_majority_beats_lexically_earlier_singleton(self):
        docs = [('amber', 'shared'), ('cobalt', 'shared'), ('cobalt', 'shared')]
        queries = [('majority', 'shared'), ('majority', 'shared shared')]
        expected = [{'ids': [0, 1, 2], 'label': 'cobalt'}] * len(queries)
        self.assert_all_engines(docs, queries, expected)

    def test_shortage_of_positive_neighbors_returns_only_scored_documents(self):
        docs = [('rose', 'hit'), ('amber', 'other'), ('jade', 'hit extra'), ('cobalt', 'none')]
        queries = [('positive', 'hit'), ('miss', 'absent'), ('positive', 'hit hit')]
        expected = [
            {'ids': [0, 2], 'label': 'jade'},
            {'ids': [], 'label': None},
            {'ids': [0, 2], 'label': 'jade'},
        ]
        self.assert_all_engines(docs, queries, expected)

    def test_reordered_documents_recalculate_id_tiebreak(self):
        docs = [('cobalt', 'x'), ('amber', 'x y'), ('cobalt', 'x'), ('amber', 'y')]
        queries = [('tie', 'y x'), ('tie', 'x y')]
        # Scores: id 1=2; ids 0,2,3=1. IDs 0 and 2 fill the cutoff.
        expected = [{'ids': [1, 0, 2], 'label': 'cobalt'}] * len(queries)
        self.assert_all_engines(docs, queries, expected)

    def test_reused_engines_clear_votes_after_misses_and_repeats(self):
        docs = [('amber', 'a'), ('cobalt', 'b'), ('cobalt', 'b b')]
        queries = [('b', 'b'), ('a', 'a'), ('miss', 'missing'), ('b', 'b b'),
                   ('a', 'a'), ('miss', 'missing'), ('b', 'b')]
        expected = [
            {'ids': [1, 2], 'label': 'cobalt'},
            {'ids': [0], 'label': 'amber'},
            {'ids': [], 'label': None},
            {'ids': [1, 2], 'label': 'cobalt'},
            {'ids': [0], 'label': 'amber'},
            {'ids': [], 'label': None},
            {'ids': [1, 2], 'label': 'cobalt'},
        ]
        self.assertEqual(retrieval.oracle(docs, queries)[0], expected)
        for engine_type in (retrieval.Scan, retrieval.Cached, retrieval.Index):
            with self.subTest(engine=engine_type.__name__):
                engine = engine_type(docs)
                self.assertEqual([engine.predict(text) for _, text in queries], expected)


if __name__ == '__main__':
    unittest.main()
