"""Ranking contract checks for the binary overlap retrieval engines."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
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

    def test_installed_retrieval_is_reproducible_across_hash_seeds(self):
        # Each child imports this test's installed skill copy, and the explicit
        # startup hash seed reaches both the interpreter and set iteration.
        scripts = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'
        child = r'''import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import retrieval

def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()

def inspect(docs, queries):
    oracle, _ = retrieval.oracle(docs, queries)
    rows = {}
    for name, cls in (('scan', retrieval.Scan), ('cached', retrieval.Cached), ('index', retrieval.Index)):
        engine = cls(docs)
        answers = [engine.predict(text) for _, text in queries]
        rows[name] = {'answers': answers, 'answer_commitment': digest(answers),
                      'counters': [engine.splits, engine.visits, engine.hits]}
        assert answers == oracle, name
    case_commitment = digest([[list(q), a] for q, a in zip(queries, oracle)])
    workload_commitment = digest([[list(d) for d in docs], [list(q) for q in queries]])
    return {'rows': rows, 'case_commitment': case_commitment,
            'workload_commitment': workload_commitment}

docs, queries = retrieval.generate()
full = inspect(docs, queries)
tie_docs = [('amber', 'x y'), ('cobalt', 'x'), ('amber', 'y'), ('cobalt', 'x')]
tie_queries = [('tie', 'x y'), ('tie', 'y x'), ('tie', 'x x y y')]
tie = inspect(tie_docs, tie_queries)
changed = inspect(docs, (('control', 'absent q-control'),))
print(json.dumps({'full': full, 'tie': tie, 'changed': changed,
                  'hash_probe': hash('set-order-probe')}, sort_keys=True))
'''
        runs = []
        for seed in ('17', '271'):
            env = os.environ.copy()
            env['PYTHONHASHSEED'] = seed
            result = subprocess.run(
                [sys.executable, '-B', '-c', child, str(scripts)],
                check=True, capture_output=True, text=True, env=env, timeout=10)
            runs.append(json.loads(result.stdout))

        self.assertEqual(runs[0]['full'], runs[1]['full'])
        self.assertEqual(runs[0]['tie'], runs[1]['tie'])
        self.assertNotEqual(runs[0]['hash_probe'], runs[1]['hash_probe'])
        for dataset in ('full', 'tie'):
            for engine in ('scan', 'cached', 'index'):
                self.assertEqual(runs[0][dataset]['rows'][engine]['answer_commitment'],
                                 runs[1][dataset]['rows'][engine]['answer_commitment'])
                self.assertEqual(runs[0][dataset]['rows'][engine]['counters'],
                                 runs[1][dataset]['rows'][engine]['counters'])
        self.assertNotEqual(runs[0]['full']['workload_commitment'],
                            runs[0]['changed']['workload_commitment'])
        self.assertNotEqual(runs[0]['full']['case_commitment'],
                            runs[0]['changed']['case_commitment'])


if __name__ == '__main__':
    unittest.main()
