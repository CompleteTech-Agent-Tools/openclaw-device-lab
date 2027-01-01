"""Offline checks that retrieval engines retain no query state across runs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import retrieval


def snapshot_state(engine):
    """Capture document-derived state and attribute names after construction."""
    snap = {
        'attrs': frozenset(engine.__dict__.keys()),
        'docs': tuple((label, text) for label, text in engine.docs),
    }
    if isinstance(engine, retrieval.Cached):
        snap['terms'] = tuple(frozenset(terms) for terms in engine.terms)
        snap['terms_types'] = tuple(type(terms) for terms in engine.terms)
    elif isinstance(engine, retrieval.Index):
        snap['postings_keys'] = frozenset(engine.postings.keys())
        snap['postings'] = {
            term: tuple(ids) for term, ids in engine.postings.items()
        }
        snap['postings_len'] = len(engine.postings)
    return snap


def expected_step_work(docs, query_text, doc_vocabs):
    """Return (nonzero_docs) for one query using independent set checks."""
    words = set(query_text.split())
    return sum(bool(words & terms) for terms in doc_vocabs)


def build_long_sequence(base_queries, rounds=6):
    """Build a deterministic sequence mixing misses, known/unknown, repeats and ordinary queries."""
    seq = []
    miss_id = 0
    for r in range(rounds):
        # Unique out-of-vocabulary misses (single and multi-term)
        seq.append(('miss_single', f'oov_only_{r}_{miss_id}'))
        miss_id += 1
        seq.append(('miss_multi', f'oov_a_{r}_{miss_id} oov_b_{r}_{miss_id} oov_a_{r}_{miss_id}'))
        miss_id += 1

        # Interleave ordinary queries from base_queries with mixed & repeated variants
        for idx, (kind, text) in enumerate(base_queries):
            seq.append((kind, text))
            tokens = text.split()
            if tokens and idx % 3 == 0:
                first = tokens[0]
                seq.append(('mixed', f'{first} oov_mix_{r}_{idx}_{miss_id} {first}'))
                miss_id += 1
            if tokens and idx % 4 == 1:
                repeated = ' '.join([tokens[0], tokens[0], tokens[0], tokens[-1]])
                seq.append(('repeat', repeated))
            if idx % 6 == 2:
                seq.append(('miss_interleaved', f'absent_seq_{r}_{idx}_{miss_id}'))
                miss_id += 1
    return tuple(seq)


class RetrievalQueryStateTests(unittest.TestCase):
    def assert_state_unchanged(self, engine, initial_snap):
        self.assertEqual(frozenset(engine.__dict__.keys()), initial_snap['attrs'])
        self.assertEqual(tuple((label, text) for label, text in engine.docs), initial_snap['docs'])
        if isinstance(engine, retrieval.Cached):
            self.assertEqual(len(engine.terms), len(initial_snap['terms']))
            self.assertEqual(tuple(type(t) for t in engine.terms), initial_snap['terms_types'])
            self.assertEqual(tuple(frozenset(t) for t in engine.terms), initial_snap['terms'])
        elif isinstance(engine, retrieval.Index):
            current_keys = frozenset(engine.postings.keys())
            self.assertEqual(len(engine.postings), initial_snap['postings_len'])
            self.assertEqual(current_keys, initial_snap['postings_keys'])
            for term, expected_ids in initial_snap['postings'].items():
                self.assertEqual(tuple(engine.postings[term]), expected_ids)
                self.assertTrue(engine.postings[term])

    def run_sequence_checks(self, docs, queries, *, mutate_answers=False):
        expected_answers, expected_total_nonzero = retrieval.oracle(docs, queries)
        doc_vocabs = [set(text.split()) for _, text in docs]
        doc_count = len(docs)

        for name, engine_cls in retrieval.PLANS.items():
            with self.subTest(engine=name, query_count=len(queries), mutate=mutate_answers):
                engine = engine_cls(docs)
                initial_snap = snapshot_state(engine)

                expected_init_splits = 0 if name == 'scan' else doc_count
                self.assertEqual((engine.splits, engine.visits, engine.hits), (expected_init_splits, 0, 0))

                cum_hits = 0
                cum_visits = 0
                previous_answers = []

                for step, ((_, query_text), expected_answer) in enumerate(zip(queries, expected_answers), start=1):
                    answer = engine.predict(query_text)
                    self.assertEqual(answer, expected_answer)

                    step_hits = expected_step_work(docs, query_text, doc_vocabs)
                    cum_hits += step_hits
                    if name == 'index':
                        cum_visits += step_hits
                        expected_splits = doc_count
                    elif name == 'cached':
                        cum_visits += doc_count
                        expected_splits = doc_count
                    else:
                        cum_visits += doc_count
                        expected_splits = step * doc_count

                    self.assertEqual(engine.splits, expected_splits)
                    self.assertEqual(engine.visits, cum_visits)
                    self.assertEqual(engine.hits, cum_hits)

                    if mutate_answers:
                        for prev in previous_answers:
                            self.assertIsNot(answer, prev)
                            self.assertIsNot(answer['ids'], prev['ids'])
                        previous_answers.append(answer)
                        answer['ids'].append(9999)
                        answer['ids'].insert(0, -1)
                        answer['label'] = 'corrupted'
                        answer['extra'] = 'mutated'

                    self.assert_state_unchanged(engine, initial_snap)

                self.assertEqual(cum_hits, expected_total_nonzero)
                self.assertEqual(engine.hits, expected_total_nonzero)

    def test_generated_workload_retains_no_query_state(self):
        docs, queries = retrieval.generate()
        self.assertEqual(len(queries), retrieval.CASES)
        self.run_sequence_checks(docs, queries)

    def test_generated_long_mixed_sequence_retains_no_query_state(self):
        docs, base_queries = retrieval.generate()
        queries = build_long_sequence(base_queries, rounds=6)
        self.assertGreater(len(queries), 400)
        self.run_sequence_checks(docs, queries)

    def test_hand_built_corpus_long_sequence_retains_no_query_state(self):
        docs = (
            ('amber', 'alpha alpha beta'),
            ('cobalt', 'beta gamma'),
            ('jade', 'alpha gamma delta'),
            ('rose', 'tie shared'),
            ('amber', 'tie shared extra'),
            ('cobalt', 'unique_only'),
        )
        base_queries = (
            ('ordinary', 'alpha beta'),
            ('tie', 'tie shared'),
            ('negative', 'never_in_docs'),
            ('single', 'unique_only'),
            ('empty', ''),
            ('whitespace', '   '),
        )
        queries = build_long_sequence(base_queries, rounds=12)
        self.run_sequence_checks(docs, queries)

    def test_mutating_returned_answers_does_not_affect_predictions_or_postings(self):
        hand_docs = (
            ('amber', 'x y'),
            ('cobalt', 'x'),
            ('jade', 'y z'),
            ('rose', 'x y z'),
        )
        hand_queries = (
            ('hit', 'x y'),
            ('miss', 'oov_1'),
            ('hit_repeat', 'x y'),
            ('mixed', 'z oov_2 z'),
            ('single', 'x'),
            ('hit_again', 'x y'),
            ('empty', ''),
            ('hit_final', 'x y z'),
        )
        self.run_sequence_checks(hand_docs, hand_queries, mutate_answers=True)

        gen_docs, gen_queries = retrieval.generate()
        self.run_sequence_checks(gen_docs, gen_queries, mutate_answers=True)

    def test_index_never_creates_empty_postings_for_unknown_tokens(self):
        docs, _ = retrieval.generate()
        index = retrieval.Index(docs)
        initial_snap = snapshot_state(index)

        misses = [f'unknown_token_{i}' for i in range(500)]
        for token in misses:
            answer = index.predict(token)
            self.assertEqual(answer, {'ids': [], 'label': None})
            self.assertNotIn(token, index.postings)

        self.assert_state_unchanged(index, initial_snap)
        self.assertEqual(index.splits, len(docs))
        self.assertEqual(index.visits, 0)
        self.assertEqual(index.hits, 0)


if __name__ == '__main__':
    unittest.main()
