"""Ranking contract checks for the binary overlap retrieval engines."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import core
import protocol
import retrieval


def majority_label(docs, ids):
    if not ids:
        return None
    counts = Counter(docs[i][0] for i in ids)
    return min(counts, key=lambda label: (-counts[label], label))


def score_query(doc_vocabs, docs, text, k=retrieval.K):
    query_terms = frozenset(text.split())
    hits = [
        (doc_id, len(query_terms & terms))
        for doc_id, terms in enumerate(doc_vocabs)
        if query_terms & terms
    ]
    ranked = sorted(hits, key=lambda pair: (-pair[1], pair[0]))
    ids = [doc_id for doc_id, _ in ranked[:k]]
    return hits, ranked, {'ids': ids, 'label': majority_label(docs, ids)}


def audit_workload(docs, queries, k=retrieval.K):
    """Independently classify queries and audit cutoff ties without oracle or engines."""
    for doc_id, (label, text) in enumerate(docs):
        if label not in retrieval.LABELS:
            raise AssertionError(f'doc {doc_id} has unexpected label {label!r}')
        if not text.split():
            raise AssertionError(f'doc {doc_id} has empty text')
    doc_vocabs = [frozenset(text.split()) for _, text in docs]
    corpus_vocab = frozenset().union(*doc_vocabs) if doc_vocabs else frozenset()
    records = []
    populations = Counter()

    for index, (declared_kind, text) in enumerate(queries):
        tokens = text.split()
        unique_tokens = frozenset(tokens)
        matched_tokens = unique_tokens & corpus_vocab
        hits, ranked, answer = score_query(doc_vocabs, docs, text, k=k)

        if not matched_tokens:
            if hits:
                raise AssertionError(
                    f'query {index} matched no corpus tokens but produced {len(hits)} hits'
                )
            established_kind = 'negative'
        elif len(matched_tokens) == 1:
            if len(hits) <= k:
                raise AssertionError(
                    f'query {index} ({declared_kind!r}) matched single corpus token '
                    f'{sorted(matched_tokens)} in only {len(hits)} docs (must be > {k})'
                )
            if ranked[k - 1][1] != ranked[k][1] or ranked[k - 1][1] != 1:
                raise AssertionError(
                    f'query {index} ({declared_kind!r}) lacks a score-1 cutoff tie at rank {k}'
                )
            if any(score != 1 for _, score in ranked):
                raise AssertionError(
                    f'query {index} ({declared_kind!r}) has non-unit overlap scores on tie token'
                )
            established_kind = 'tie'
        else:
            if not hits:
                raise AssertionError(
                    f'query {index} ({declared_kind!r}) matched corpus tokens '
                    f'{sorted(matched_tokens)} but produced 0 hits'
                )
            if ranked[0][1] != len(matched_tokens):
                raise AssertionError(
                    f'query {index} ({declared_kind!r}) top overlap {ranked[0][1]} '
                    f'!= matched token count {len(matched_tokens)}'
                )
            established_kind = 'regular'

        if established_kind != declared_kind:
            raise AssertionError(
                f'query {index}: declared kind {declared_kind!r} disagrees with '
                f'independently established kind {established_kind!r} '
                f'(matched_tokens={sorted(matched_tokens)}, hits={len(hits)})'
            )

        populations[established_kind] += 1
        records.append({
            'index': index,
            'declared_kind': declared_kind,
            'kind': established_kind,
            'text': text,
            'tokens': tokens,
            'matched_tokens': matched_tokens,
            'hits': hits,
            'ranked': ranked,
            'answer': answer,
        })

    corpus_tie_tokens = {tok for tok in corpus_vocab if tok.startswith('tie')}
    tie_query_tokens = {
        next(iter(rec['matched_tokens'])) for rec in records if rec['kind'] == 'tie'
    }
    if not tie_query_tokens or corpus_tie_tokens != tie_query_tokens:
        raise AssertionError(
            f'tie coverage mismatch: corpus={sorted(corpus_tie_tokens)}, '
            f'queried={sorted(tie_query_tokens)}'
        )
    tie_groups = {}
    for token in sorted(corpus_tie_tokens | tie_query_tokens):
        matching_ids = [i for i, terms in enumerate(doc_vocabs) if token in terms]
        if len(matching_ids) <= k:
            raise AssertionError(
                f'tie token {token!r} matches only {len(matching_ids)} docs (must be > {k})'
            )
        tie_groups[token] = matching_ids

    return {
        'records': records,
        'populations': populations,
        'nonzero': sum(len(rec['hits']) for rec in records),
        'corpus_vocab': corpus_vocab,
        'corpus_tie_tokens': corpus_tie_tokens,
        'tie_query_tokens': tie_query_tokens,
        'tie_groups': tie_groups,
    }


def run_all_engines(docs, queries):
    results = {}
    for engine_type in (retrieval.Scan, retrieval.Cached, retrieval.Index):
        engine = engine_type(docs)
        answers = [engine.predict(text) for _, text in queries]
        results[engine_type.__name__] = (answers, engine.hits)
    return results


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


class GeneratedWorkloadContractTests(unittest.TestCase):
    def test_prepare_workload_dimensions_digest_and_nonzero_overlaps(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)

        self.assertEqual(len(task.docs), retrieval.DOCUMENTS)
        self.assertEqual(len(task.queries), retrieval.CASES)
        self.assertEqual(task.context['documents'], len(task.docs))
        self.assertEqual(task.context['case_count'], len(task.queries))
        self.assertEqual(len(task.context['cases']), len(task.queries))
        self.assertEqual(
            task.context['workload_sha256'],
            core.digest([[list(d) for d in task.docs], [list(q) for q in task.queries]]),
        )
        self.assertEqual(task.nonzero, audit['nonzero'])

    def test_independent_audit_establishes_populations_and_tie_groups(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)

        self.assertEqual(dict(audit['populations']), {'regular': 32, 'tie': 8, 'negative': 8})
        self.assertEqual(sum(audit['populations'].values()), retrieval.CASES)

        for rec, (declared_kind, _), case in zip(
            audit['records'], task.queries, task.context['cases'], strict=True
        ):
            self.assertEqual(rec['kind'], declared_kind)
            self.assertEqual(rec['kind'], case['kind'])

        self.assertEqual(audit['tie_query_tokens'], audit['corpus_tie_tokens'])
        self.assertEqual(len(audit['tie_groups']), 4)
        for token, matching_ids in audit['tie_groups'].items():
            with self.subTest(tie_token=token):
                self.assertEqual(len(matching_ids), 8)
                self.assertGreater(len(matching_ids), retrieval.K)

        for rec in audit['records']:
            if rec['kind'] == 'tie':
                self.assertEqual(len(rec['ranked']), 8)
                self.assertGreater(len(rec['ranked']), retrieval.K)
                self.assertEqual({score for _, score in rec['ranked']}, {1})
                self.assertEqual(
                    rec['ranked'][retrieval.K - 1][1], rec['ranked'][retrieval.K][1]
                )

    def test_repeated_words_in_queries_and_docs_preserve_binary_overlap(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)

        for rec in audit['records']:
            self.assertGreater(len(rec['tokens']), len(set(rec['tokens'])))
            if rec['kind'] == 'tie':
                tie_token = next(iter(rec['matched_tokens']))
                self.assertGreaterEqual(rec['tokens'].count(tie_token), 2)
                self.assertEqual({score for _, score in rec['ranked']}, {1})

        doc_vocabs = [frozenset(text.split()) for _, text in task.docs]
        base_scored = [score_query(doc_vocabs, task.docs, text) for _, text in task.queries]
        base_ranked = [ranked for _, ranked, _ in base_scored]
        base_answers = [answer for _, _, answer in base_scored]
        base_nonzero = sum(len(hits) for hits, _, _ in base_scored)
        base_oracle, base_oracle_nonzero = retrieval.oracle(task.docs, task.queries)
        base_engines = run_all_engines(task.docs, task.queries)

        self.assertEqual(base_oracle, base_answers)
        self.assertEqual(base_oracle_nonzero, base_nonzero)
        for name, (answers, hits) in base_engines.items():
            with self.subTest(baseline_engine=name):
                self.assertEqual(answers, base_answers)
                self.assertEqual(hits, base_nonzero)

        dedup_queries = tuple(
            (kind, ' '.join(dict.fromkeys(text.split()))) for kind, text in task.queries
        )
        extra_queries = tuple(
            (kind, f'{text} {text.split()[0]}') for kind, text in task.queries
        )
        for variant_name, variant_queries in (
            ('deduplicated', dedup_queries),
            ('extra_repeated', extra_queries),
        ):
            with self.subTest(query_variant=variant_name):
                var_scored = [
                    score_query(doc_vocabs, task.docs, text) for _, text in variant_queries
                ]
                self.assertEqual([ranked for _, ranked, _ in var_scored], base_ranked)
                self.assertEqual([answer for _, _, answer in var_scored], base_answers)
                self.assertEqual(sum(len(hits) for hits, _, _ in var_scored), base_nonzero)
                self.assertEqual(
                    retrieval.oracle(task.docs, variant_queries),
                    (base_oracle, base_oracle_nonzero),
                )
                self.assertEqual(run_all_engines(task.docs, variant_queries), base_engines)

        dup_docs = tuple(
            (label, f'{text} {text.split()[0]} {text.split()[-1]}')
            for label, text in task.docs
        )
        dup_vocabs = [frozenset(text.split()) for _, text in dup_docs]
        dup_scored = [score_query(dup_vocabs, dup_docs, text) for _, text in task.queries]
        self.assertEqual([ranked for _, ranked, _ in dup_scored], base_ranked)
        self.assertEqual([answer for _, _, answer in dup_scored], base_answers)
        self.assertEqual(sum(len(hits) for hits, _, _ in dup_scored), base_nonzero)
        self.assertEqual(
            retrieval.oracle(dup_docs, task.queries), (base_oracle, base_oracle_nonzero)
        )
        self.assertEqual(run_all_engines(dup_docs, task.queries), base_engines)

    def test_unique_out_of_corpus_query_ids_and_zero_hit_negatives(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)

        query_ids = [rec['tokens'][-1] for rec in audit['records']]
        self.assertEqual(len(set(query_ids)), len(task.queries))
        self.assertTrue(audit['corpus_vocab'].isdisjoint(query_ids))
        self.assertEqual(len({text for _, text in task.queries}), len(task.queries))

        token_sets = [set(rec['tokens']) for rec in audit['records']]
        for rec, qid in zip(audit['records'], query_ids, strict=True):
            self.assertEqual(rec['tokens'].count(qid), 1)
            self.assertEqual(sum(qid in tset for tset in token_sets), 1)

        oracle_answers, _ = retrieval.oracle(task.docs, task.queries)
        engines = {
            cls.__name__: cls(task.docs)
            for cls in (retrieval.Scan, retrieval.Cached, retrieval.Index)
        }
        negative_count = 0
        for rec, oracle_answer in zip(audit['records'], oracle_answers, strict=True):
            step_results = {}
            for name, engine in engines.items():
                before = engine.hits
                pred = engine.predict(rec['text'])
                step_results[name] = (pred, engine.hits - before)
            if rec['kind'] == 'negative':
                negative_count += 1
                self.assertEqual(rec['matched_tokens'], frozenset())
                self.assertEqual(rec['hits'], [])
                self.assertEqual(rec['answer'], {'ids': [], 'label': None})
                self.assertEqual(oracle_answer, {'ids': [], 'label': None})
                for name, (pred, delta_hits) in step_results.items():
                    with self.subTest(query=rec['index'], engine=name):
                        self.assertEqual(pred, {'ids': [], 'label': None})
                        self.assertEqual(delta_hits, 0)
        self.assertEqual(negative_count, 8)

    def test_independent_expected_answers_commitments_engines_and_probes(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)
        expected_answers = []

        for rec, case in zip(audit['records'], task.context['cases'], strict=True):
            expected = rec['answer']
            if rec['kind'] == 'tie':
                tie_token = next(iter(rec['matched_tokens']))
                matching_ids = [
                    doc_id
                    for doc_id, (_, doc_text) in enumerate(task.docs)
                    if tie_token in doc_text.split()
                ]
                self.assertGreater(len(matching_ids), retrieval.K)
                direct_ids = matching_ids[:retrieval.K]
                direct_answer = {
                    'ids': direct_ids,
                    'label': majority_label(task.docs, direct_ids),
                }
                self.assertEqual(expected, direct_answer)
            elif rec['kind'] == 'negative':
                self.assertEqual(expected, {'ids': [], 'label': None})
                self.assertIs(case['positive'], False)

            self.assertEqual(case['kind'], rec['kind'])
            self.assertIs(case['positive'], bool(expected['ids']))
            self.assertEqual(case['input_sha256'], core.digest(rec['text']))
            self.assertEqual(case['expected_sha256'], core.digest(expected))
            expected_answers.append(expected)

        self.assertEqual(
            len({case['input_sha256'] for case in task.context['cases']}),
            len(task.queries),
        )

        oracle_answers, oracle_nonzero = retrieval.oracle(task.docs, task.queries)
        self.assertEqual(oracle_answers, expected_answers)
        self.assertEqual(oracle_nonzero, task.nonzero)
        for name, (engine_answers, engine_hits) in run_all_engines(
            task.docs, task.queries
        ).items():
            with self.subTest(engine=name):
                self.assertEqual(engine_answers, expected_answers)
                self.assertEqual(engine_hits, task.nonzero)

        self.assertEqual(
            [audit['records'][i]['kind'] for i in protocol.PROBES],
            ['regular', 'tie', 'negative'],
        )
        expected_control = core.digest({
            'implementation_sha256': task.context['implementations']['scan'],
            'answers': [core.digest(expected_answers[i]) for i in protocol.PROBES],
        })
        self.assertEqual(protocol.expected_control(task.context), expected_control)

    def test_weakened_synthetic_corpora_escape_engine_agreement_but_fail_audit(self):
        task = protocol.prepare()
        audit = audit_workload(task.docs, task.queries)
        target_token = sorted(audit['tie_groups'])[0]
        target_doc_ids = audit['tie_groups'][target_token]
        keep_ids = set(target_doc_ids[:retrieval.K])

        # (a) Truncated tie group: keep target_token in only K docs so no cutoff tie remains.
        truncated_docs = tuple(
            (
                label,
                ' '.join(tok for tok in text.split() if tok != target_token)
                if doc_id not in keep_ids
                else text,
            )
            for doc_id, (label, text) in enumerate(task.docs)
        )

        # (b) Tie broken at the cutoff: give top K matching docs score 2, remaining docs score 1.
        breaker = 'boost'
        self.assertNotIn(breaker, audit['corpus_vocab'])
        separated_docs = tuple(
            (label, f'{text} {breaker}' if doc_id in keep_ids else text)
            for doc_id, (label, text) in enumerate(task.docs)
        )
        separated_queries = tuple(
            (
                kind,
                ' '.join([*text.split()[:-1], breaker, text.split()[-1]])
                if target_token in text.split()
                else text,
            )
            for kind, text in task.queries
        )
        sep_vocabs = [frozenset(text.split()) for _, text in separated_docs]
        sep_tie_query = next(
            text for _, text in separated_queries if target_token in text.split()
        )
        sep_hits, sep_ranked, _ = score_query(sep_vocabs, separated_docs, sep_tie_query)
        self.assertGreater(len(sep_hits), retrieval.K)
        self.assertEqual(sep_ranked[retrieval.K - 1][1], 2)
        self.assertEqual(sep_ranked[retrieval.K][1], 1)

        # (c) Stripped tie token: remove target_token from all docs so tie queries become misses.
        stripped_docs = tuple(
            (label, ' '.join(tok for tok in text.split() if tok != target_token))
            for label, text in task.docs
        )

        # (d) Quietly removed tie queries: drop all tie tokens and rewrite tie queries as regular.
        regular_sample = next(text for kind, text in task.queries if kind == 'regular')
        regular_prefix = regular_sample.split()[:-1]
        no_tie_docs = tuple(
            (label, ' '.join(tok for tok in text.split() if not tok.startswith('tie')))
            for label, text in task.docs
        )
        no_tie_queries = tuple(
            ('regular', ' '.join([*regular_prefix, text.split()[-1]]))
            if kind == 'tie'
            else (kind, text)
            for kind, text in task.queries
        )

        weakened_cases = (
            ('truncated_tie_group', truncated_docs, task.queries, True),
            ('cutoff_tie_broken', separated_docs, separated_queries, True),
            ('stripped_tie_token', stripped_docs, task.queries, False),
            ('removed_tie_population', no_tie_docs, no_tie_queries, True),
        )
        for name, weak_docs, weak_queries, positivity_still_matches in weakened_cases:
            with self.subTest(scenario=name):
                oracle_answers, oracle_nonzero = retrieval.oracle(weak_docs, weak_queries)
                if positivity_still_matches:
                    self.assertTrue(
                        all(
                            bool(answer['ids']) == (kind != 'negative')
                            for answer, (kind, _) in zip(
                                oracle_answers, weak_queries, strict=True
                            )
                        )
                    )
                for engine_name, (engine_answers, engine_hits) in run_all_engines(
                    weak_docs, weak_queries
                ).items():
                    with self.subTest(engine=engine_name):
                        self.assertEqual(engine_answers, oracle_answers)
                        self.assertEqual(engine_hits, oracle_nonzero)
                with self.assertRaises(AssertionError):
                    audit_workload(weak_docs, weak_queries)


if __name__ == '__main__':
    unittest.main()
