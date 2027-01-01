"""Ranking contract checks for the binary overlap retrieval engines."""
from itertools import product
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

    def test_exhaustive_four_document_two_term_matrix(self):
        vocab = ('x', 'y')
        subsets = tuple(
            (mask, ' '.join(term for bit, term in enumerate(vocab) if mask & (1 << bit)))
            for mask in range(1 << len(vocab))
        )
        # Fixed label arrangements separating majority votes, lexical ties,
        # duplicates with different labels, and a fourth document displacing a vote at K.
        label_arrangements = (
            ('amber', 'cobalt', 'amber', 'cobalt'),
            ('cobalt', 'amber', 'cobalt', 'amber'),
            ('amber', 'cobalt', 'cobalt', 'amber'),
            ('rose', 'jade', 'cobalt', 'amber'),
        )

        def score_with_buckets(doc_masks, labels, query_mask):
            buckets = {score: [] for score in range(len(vocab), 0, -1)}
            for doc_id, doc_mask in enumerate(doc_masks):
                overlap = (doc_mask & query_mask).bit_count()
                if overlap:
                    buckets[overlap].append(doc_id)
            ordered = [
                doc_id
                for score in range(len(vocab), 0, -1)
                for doc_id in buckets[score]
            ]
            top_ids = ordered[:retrieval.K]
            if not top_ids:
                return {'ids': [], 'label': None}, 0
            counts = {}
            for doc_id in top_ids:
                label = labels[doc_id]
                counts[label] = counts.get(label, 0) + 1
            best_count = max(counts.values())
            winner = min(label for label, count in counts.items() if count == best_count)
            return {'ids': top_ids, 'label': winner}, len(ordered)

        self.assertEqual(retrieval.K, 3)
        saw_duplicate_diff_labels = False
        saw_empty_doc_and_query = False
        saw_truncated_positive_count = False
        saw_cutoff_vote_flip = False

        queries = tuple((f'm{mask}', text) for mask, text in subsets)

        for labels in label_arrangements:
            for doc_masks in product(range(len(subsets)), repeat=4):
                docs = tuple((labels[i], subsets[mask][1]) for i, mask in enumerate(doc_masks))
                expected_answers = []
                expected_counts = []
                for query_mask, _ in subsets:
                    answer, count = score_with_buckets(doc_masks, labels, query_mask)
                    expected_answers.append(answer)
                    expected_counts.append(count)
                    if 0 in doc_masks and query_mask == 0:
                        saw_empty_doc_and_query = True
                    if count == 4 and len(answer['ids']) == retrieval.K:
                        saw_truncated_positive_count = True
                        # Check whether including the 4th matching doc would alter the winner.
                        all_counts = {}
                        for doc_id in range(4):
                            lbl = labels[doc_id]
                            all_counts[lbl] = all_counts.get(lbl, 0) + 1
                        best_all = max(all_counts.values())
                        winner_all = min(lbl for lbl, c in all_counts.items() if c == best_all)
                        if winner_all != answer['label']:
                            saw_cutoff_vote_flip = True
                if any(
                    doc_masks[i] == doc_masks[j] and labels[i] != labels[j]
                    for i in range(4)
                    for j in range(i + 1, 4)
                ):
                    saw_duplicate_diff_labels = True

                expected_nonzero = sum(expected_counts)
                case_desc = f'labels={labels} doc_masks={doc_masks} docs={docs}'

                oracle_answers, oracle_nonzero = retrieval.oracle(docs, queries)
                self.assertEqual(oracle_answers, expected_answers, msg=f'oracle answers {case_desc}')
                self.assertEqual(oracle_nonzero, expected_nonzero, msg=f'oracle nonzero {case_desc}')

                for engine_type in (retrieval.Scan, retrieval.Cached, retrieval.Index):
                    engine = engine_type(docs)
                    for (query_mask, query_text), expected_answer, expected_hits in zip(
                        queries, expected_answers, expected_counts
                    ):
                        hits_before = engine.hits
                        actual = engine.predict(query_text)
                        query_hits = engine.hits - hits_before
                        q_desc = f'engine={engine_type.__name__} {case_desc} query_mask={query_mask} query={query_text!r}'
                        self.assertEqual(actual, expected_answer, msg=q_desc)
                        self.assertEqual(
                            query_hits,
                            expected_hits,
                            msg=f'positive match count mismatch {q_desc}: got={query_hits} expected={expected_hits}',
                        )
                    self.assertEqual(
                        engine.hits,
                        expected_nonzero,
                        msg=f'total nonzero mismatch engine={engine_type.__name__} {case_desc}',
                    )

        self.assertTrue(saw_duplicate_diff_labels)
        self.assertTrue(saw_empty_doc_and_query)
        self.assertTrue(saw_truncated_positive_count)
        self.assertTrue(saw_cutoff_vote_flip)


if __name__ == '__main__':
    unittest.main()
