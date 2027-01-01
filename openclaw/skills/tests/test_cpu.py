"""Portable tests. Run with -I -B in a disposable working directory on Linux."""
import copy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import bench
import core
import protocol as wire
import retrieval as nn


def invoke(script, cwd, *args, data=b''):
    return subprocess.run([sys.executable, '-I', '-B', str(script), *args], input=data,
                          capture_output=True, cwd=cwd, timeout=18, check=False)


def snapshot(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class ModelTests(unittest.TestCase):
    def test_two_pass_workload_and_oracle(self):
        a, b = wire.prepare(), wire.prepare()
        self.assertEqual(a, b)
        rows = a.context['cases']
        self.assertEqual([sum(r['kind'] == k for r in rows) for k in ('regular', 'tie', 'negative')], [32, 8, 8])
        self.assertEqual(len({r['input_sha256'] for r in rows}), 48)
        self.assertEqual(len(set(a.context['implementations'].values())), 3)

    def test_all_plans_match_independent_oracle(self):
        docs, queries = nn.generate()
        correct, hits = nn.oracle(docs, queries)
        for plan in nn.PLANS.values():
            engine = plan(docs)
            self.assertEqual([engine.predict(q) for _, q in queries], correct)
            self.assertEqual(engine.hits, hits)

    def test_boundary_tie_vote_multiplicity_and_no_match(self):
        docs = (('z', 'w w'), ('b', 'w'), ('a', 'w'), ('a', 'w other'))
        queries = (('tie', 'w w'), ('negative', 'absent'))
        expected = [{'ids': [0, 1, 2], 'label': 'a'}, {'ids': [], 'label': None}]
        self.assertEqual(nn.oracle(docs, queries)[0], expected)
        for plan in nn.PLANS.values():
            self.assertEqual([plan(docs).predict(s) for _, s in queries], expected)

    def test_full_retrieval_work_signal_after_each_query(self):
        # Repeated words count once, each positive document counts once, and
        # Index visits the union of postings before K truncates the answers.
        docs = (('a', 'x x y'), ('b', 'x z'), ('c', 'y z'),
                ('d', 'x y z'), ('e', 'w'))
        queries = (('overlap', 'x x y'), ('overlap', 'x z'),
                   ('repeat', 'x x y'), ('negative', 'missing'))
        expected = {
            'scan': [(5, 5, 4), (10, 10, 8), (15, 15, 12), (20, 20, 12)],
            'cached': [(5, 5, 4), (5, 10, 8), (5, 15, 12), (5, 20, 12)],
            'index': [(5, 4, 4), (5, 8, 8), (5, 12, 12), (5, 12, 12)],
        }
        for name, plan in nn.PLANS.items():
            engine = plan(docs)
            counts = []
            for _, query in queries:
                answer = engine.predict(query)
                counts.append((engine.splits, engine.visits, engine.hits))
                self.assertLessEqual(len(answer['ids']), nn.K)
            with self.subTest(plan=name):
                self.assertEqual(counts, expected[name])

    def test_generated_signal_is_independent_of_probe_work(self):
        task = wire.prepare()
        vocab = [set(text.split()) for _, text in task.docs]
        overlap_counts = [sum(bool(set(query.split()) & terms) for terms in vocab)
                          for _, query in task.queries]
        positive = sum(overlap_counts)
        pairs = len(task.docs) * len(task.queries)
        self.assertEqual(positive, task.nonzero)
        baseline = bench.experiment('scan', BytesIO(), bench.initial_state())
        records = [('scan', baseline)]
        raw = wire.seal(baseline)
        for name in ('cached', 'index'):
            records.append((name, bench.experiment(name, BytesIO(raw), bench.initial_state())))
        for name, record in records:
            signal = record['after']['result']['signal']
            index_visits = sum(len({i for term in set(query.split()) for i, terms in enumerate(vocab)
                                    if term in terms}) for _, query in task.queries)
            expected_visits = index_visits if name == 'index' else pairs
            with self.subTest(plan=name):
                self.assertEqual(signal, {
                    'document_splits': len(task.docs) * len(task.queries) if name == 'scan' else len(task.docs),
                    'documents_examined': expected_visits,
                    'nonzero_matches': positive,
                    'possible_pairs': pairs,
                })

    def test_resealed_baseline_signal_tampering_is_refused_before_candidate(self):
        baseline = bench.experiment('scan', BytesIO(), bench.initial_state())
        for field in ('document_splits', 'documents_examined', 'nonzero_matches', 'possible_pairs', 'extra'):
            with self.subTest(field=field):
                changed = copy.deepcopy(baseline)
                signal = changed['after']['result']['signal']
                if field == 'extra':
                    signal[field] = 1
                else:
                    signal[field] += 1
                state = bench.initial_state()
                with patch.object(nn.Cached, '__init__', side_effect=AssertionError('candidate constructed')):
                    with self.assertRaises(core.Invalid):
                        bench.experiment('cached', BytesIO(wire.seal(changed)), state)
                self.assertEqual(state['action'], 'none')
                self.assertEqual(state['restoration']['status'], 'not_activated')


class CounterfactualTests(unittest.TestCase):
    """Illustrative numbers only. These objects are not records from the CLI."""
    @classmethod
    def setUpClass(cls):
        cls.c = wire.prepare().context

    def metrics(self, ns, *, error=100, replace=None, peak=1024, latency=1, contract=None):
        c = contract or self.c
        samples = [{'input_sha256': r['input_sha256'], 'answer_sha256': r['expected_sha256'],
                    'latency_ns': latency} for r in c['cases']]
        for i, answer in (replace or {}).items():
            samples[i]['answer_sha256'] = core.digest(answer)
        return wire.grade(c, {'samples': samples, 'occupied_ns': ns, 'time_error_ns': error, 'peak_bytes': peak})

    def test_positives_only_all_cases_in_denominator(self):
        g = self.metrics(10_000)
        self.assertEqual(Fraction(*g['vu_per_min_ratio']), Fraction(40 * 60_000_000_000, 10_000))
        self.assertEqual((g['samples'], g['correct'], g['negative'], g['tie_correct']), (48, 48, 8, 8))

    def test_faster_wrong_order_and_wrong_label_each_lose(self):
        task = wire.prepare(); a = nn.oracle(task.docs, task.queries)[0][4]
        for bad in ({**a, 'ids': a['ids'][::-1]}, {**a, 'label': 'incorrect'}):
            g = self.metrics(1_000, replace={4: bad}); old = self.metrics(10_000)
            self.assertGreater(Fraction(*g['vu_per_min_ratio']), Fraction(*old['vu_per_min_ratio']))
            self.assertEqual(g['tie_correct'], 7)
            self.assertEqual(core.decision(old, g), {'choice': 'reject_candidate', 'reason': 'quality_failed'})

    def test_wrong_no_match_loses_without_earning_work(self):
        g = self.metrics(1_000, replace={5: {'ids': [1], 'label': 'cobalt'}})
        self.assertEqual((g['verified_positive'], g['negative_failures']), (40, 1))
        self.assertEqual(core.decision(self.metrics(10_000), g)['choice'], 'reject_candidate')

    def test_no_gain_or_exact_tie(self):
        old = self.metrics(10_000)
        for ns in (10_000, 20_000):
            self.assertEqual(core.decision(old, self.metrics(ns)), {'choice': 'keep_scan', 'reason': 'no_useful_rate_gain'})

    def test_touching_or_overlapping_intervals_abstain(self):
        old = self.metrics(10_000, error=1000)
        for ns in (8000, 8100):
            self.assertEqual(core.decision(old, self.metrics(ns, error=1000))['reason'], 'gain_within_uncertainty')

    def test_strict_bounded_improvement_only(self):
        self.assertEqual(core.decision(self.metrics(10_000), self.metrics(7000))['choice'], 'exploratory_keep')

    def test_resource_issues_and_bad_incumbent_block(self):
        for key, value, why in [('max_peak_bytes', 512, 'resource_limit'),
                                ('max_latency_ns', 99, 'latency_limit'), ('max_occupied_ns', 1050, 'resource_limit')]:
            c = {**self.c, 'limits': {**self.c['limits'], key: value}}
            bad = self.metrics(1000, contract=c); good = self.metrics(10_000)
            self.assertEqual(core.decision(good, bad), {'choice': 'reject_candidate', 'reason': why})
            self.assertEqual(core.decision(bad, good)['choice'], 'hold')

    def test_no_grade_for_unreconciled_span(self):
        for ns, error, latency in [(1000, 1000, 1), (1000, 1, 30)]:
            with self.assertRaises(core.Invalid): self.metrics(ns, error=error, latency=latency)


class ClockResolutionTests(unittest.TestCase):
    def synthetic_baseline(self, resolution, occupied):
        """Build reconciled scan evidence with fixed costs and synthetic clock data."""
        clock = SimpleNamespace(resolution=resolution, implementation='synthetic-clock')
        with patch.object(wire.time, 'get_clock_info', return_value=clock):
            task = wire.prepare()
        c = task.context
        start = 1_000
        phases = {'preparation': 5, 'validation': 5, 'control_entry': 5,
                  'build': 5, 'inference': len(c['cases']), 'grading': 5,
                  'restoration': 5, 'bookkeeping': occupied - 30 - len(c['cases'])}
        samples = [{'input_sha256': case['input_sha256'],
                    'answer_sha256': case['expected_sha256'], 'latency_ns': 1}
                   for case in c['cases']]
        result = {'samples': samples, 'phases_ns': phases, 'occupied_ns': occupied,
                  'time_error_ns': wire.error_ns(c, occupied), 'peak_bytes': 1024,
                  'signal': {'document_splits': nn.DOCUMENTS * len(c['cases']),
                             'documents_examined': nn.DOCUMENTS * len(c['cases']),
                             'nonzero_matches': task.nonzero,
                             'possible_pairs': nn.DOCUMENTS * len(c['cases'])}}
        grade = wire.grade(c, result)
        control = wire.expected_control(c)
        binding = wire.binding(c, 'scan', None)
        record = {'kind': 'baseline', 'context': c,
                  'before': {'utc': '2024-01-01T00:00:00.000000Z',
                             'monotonic_ns': start, 'bound_at_ns': start + 5,
                             'binding': binding, 'binding_sha256': core.digest(binding)},
                  'after': {'utc': '2024-01-01T00:00:01.000000Z',
                            'monotonic_ns': start + occupied, 'origin': 'measured_here',
                            'outcome': 'completed', 'result': result},
                  'grading': grade, 'decision': wire.BASE_DECISION, 'action': 'local_scan',
                  'authority': 'none', 'restoration': {'status': 'match',
                      'entry_sha256': control, 'readback_sha256': control},
                  'confirmation': 'not_verified', 'next_decision': 'stop_or_choose_one',
                  'evidence': wire.EVIDENCE, 'cleanup': 'released_no_persistence',
                  'persistence': 'none', 'confirmed_frontier': [], 'baseline_grade': None}
        return task, record

    def test_declared_clock_resolution_uncertainty_boundaries_and_admission(self):
        # 2.2 ns rounds upward to a 3 ns tick, so the two-tick floor is 6 ns.
        task, baseline = self.synthetic_baseline(2.2e-9, 101)
        c = task.context
        self.assertEqual(c['environment']['tick_ns'], 3)
        self.assertEqual(wire.error_ns(c, 100), 6)  # floor dominates ceil(100 / 20)
        self.assertEqual(wire.error_ns(c, 119), 6)  # immediately below the multiple
        self.assertEqual(wire.error_ns(c, 120), 6)  # exact multiple of twenty
        self.assertEqual(wire.error_ns(c, 121), 7)  # immediately above the multiple
        self.assertEqual(wire.error_ns(c, 140), 7)  # five percent dominates the floor
        self.assertEqual(wire.error_ns(c, 141), 8)
        # Independent exact rate endpoints: correct positive cases divided by span +/- error.
        positives = sum(case['positive'] for case in c['cases'])
        self.assertEqual(Fraction(*core.vu_rate(positives, 101 - 6)),
                         Fraction(positives * 60_000_000_000, 95))
        self.assertEqual(Fraction(*core.vu_rate(positives, 101 + 6)),
                         Fraction(positives * 60_000_000_000, 107))
        self.assertEqual(wire.validate_baseline(baseline, task), baseline['grading'])

        # A sealed, internally regraded baseline with rounded-down error is refused
        # before any candidate is constructed.
        rounded_down = copy.deepcopy(baseline)
        rounded_down['after']['result']['time_error_ns'] = 5
        rounded_down['grading'] = wire.grade(c, rounded_down['after']['result'])
        state = bench.initial_state()
        clock = SimpleNamespace(resolution=2.2e-9, implementation='synthetic-clock')
        with patch.object(wire.time, 'get_clock_info', return_value=clock), \
             patch.object(nn.Cached, '__init__', side_effect=AssertionError('candidate constructed')):
            with self.assertRaises(core.Invalid):
                bench.experiment('cached', BytesIO(wire.seal(rounded_down)), state)
        self.assertEqual(state['action'], 'none')
        self.assertEqual(state['restoration']['status'], 'not_activated')

    def test_resolution_mismatch_and_uncertainty_consuming_span_are_refused(self):
        task, baseline = self.synthetic_baseline(1e-9, 101)
        other, _ = self.synthetic_baseline(2e-9, 101)
        self.assertNotEqual(task.context['environment']['tick_ns'],
                            other.context['environment']['tick_ns'])
        with self.assertRaises(core.Invalid):
            wire.validate_baseline(baseline, other)

        clock = SimpleNamespace(resolution=50e-9, implementation='synthetic-clock')
        with patch.object(wire.time, 'get_clock_info', return_value=clock):
            tiny_task = wire.prepare()
        self.assertEqual(wire.error_ns(tiny_task.context, 100), 100)
        tiny_result = {'occupied_ns': 100, 'time_error_ns': 100, 'peak_bytes': 1024,
                       'samples': [], 'phases_ns': {}, 'signal': {}}
        with self.assertRaises(core.Invalid):
            wire.grade(tiny_task.context, tiny_result)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = bench.experiment('scan', BytesIO(), bench.initial_state())
        cls.raw = wire.seal(cls.record)

    def denied_before_control(self, raw):
        state = bench.initial_state()
        with patch.object(bench, 'Control', side_effect=AssertionError('unexpected activation')):
            with self.assertRaises(core.Invalid): bench.experiment('index', BytesIO(raw), state)
        self.assertEqual(state['action'], 'none')
        self.assertEqual(state['restoration']['status'], 'not_activated')
        self.assertFalse(tracemalloc.is_tracing())

    def reseal_binding_time(self, offset):
        """Make a self-consistent baseline with a synthetic binding timestamp."""
        b = copy.deepcopy(self.record)
        b['before']['bound_at_ns'] = b['before']['monotonic_ns'] + offset
        return wire.seal(b)

    def binding_time_bounds(self):
        r = self.record['after']['result']
        p = r['phases_ns']
        tick = self.record['context']['environment']['tick_ns']
        earliest = p['preparation']
        latest = r['occupied_ns'] - sum(p[k] for k in
                                        ('control_entry', 'build', 'inference', 'grading', 'restoration'))
        return earliest, latest, tick

    def test_binding_time_admissible_boundaries_and_impossible_spans(self):
        earliest, latest, tick = self.binding_time_bounds()
        task = wire.prepare()
        self.assertEqual(wire.validate_baseline(self.record, task), self.record['grading'])
        for offset in (earliest, latest):
            with self.subTest(offset=offset):
                record = wire.open_wire(self.reseal_binding_time(offset))
                wire.validate_baseline(record, task)
        for offset in (earliest - tick, latest + tick, 0,
                       self.record['after']['result']['occupied_ns']):
            with self.subTest(offset=offset):
                record = wire.open_wire(self.reseal_binding_time(offset))
                with self.assertRaises(core.Invalid):
                    wire.validate_baseline(record, task)

    def test_impossible_binding_time_stops_before_candidate_build(self):
        earliest, _, tick = self.binding_time_bounds()
        raw = self.reseal_binding_time(earliest - tick)
        state = bench.initial_state()
        with patch.object(nn.Index, '__init__', side_effect=AssertionError('candidate built')):
            with self.assertRaises(core.Invalid):
                bench.experiment('index', BytesIO(raw), state)
        self.assertEqual(state['action'], 'none')
        self.assertEqual(state['restoration']['status'], 'not_activated')

    def test_utc_marks_and_monotonic_counter_types(self):
        task = wire.prepare()
        valid = copy.deepcopy(self.record)
        # Calendar validity is checked, but UTC ordering does not replace the
        # separately measured monotonic duration.
        valid['before']['utc'] = '2024-03-01T00:00:00.000000Z'
        valid['after']['utc'] = '2024-02-29T23:59:59.000000Z'
        self.assertEqual(wire.validate_baseline(valid, task), valid['grading'])
        self.assertLess(valid['after']['utc'], valid['before']['utc'])
        self.assertEqual(valid['after']['monotonic_ns'] - valid['before']['monotonic_ns'],
                         valid['after']['result']['occupied_ns'])

        invalid = (
            (('before', 'utc'), '2024-02-30T12:00:00.000000Z'),
            (('after', 'utc'), '2023-02-29T12:00:00.000000Z'),
            (('before', 'utc'), '2024-02-29T12:00:00.000000'),
            (('after', 'utc'), '2024-02-29T12:00:00.00000Z'),
            (('before', 'utc'), None),
            (('after', 'utc'), 20240229),
            (('before', 'monotonic_ns'), True),
            (('after', 'monotonic_ns'), -1),
            (('after', 'monotonic_ns'), 2**64),
            (('before', 'bound_at_ns'), True),
            (('before', 'bound_at_ns'), 2**64),
        )
        for (mark, field), value in invalid:
            with self.subTest(mark=mark, field=field, value=value):
                changed = copy.deepcopy(self.record)
                changed[mark][field] = value
                raw = wire.seal(changed)
                state = bench.initial_state()
                with patch.object(nn.Index, '__init__', side_effect=AssertionError('candidate built')) as build, \
                     patch.object(nn.Index, 'predict', side_effect=AssertionError('candidate predicted')) as predict:
                    with self.assertRaises(core.Invalid):
                        bench.experiment('index', BytesIO(raw), state)
                build.assert_not_called()
                predict.assert_not_called()
                self.assertEqual(state['action'], 'none')
                self.assertEqual(state['restoration']['status'], 'not_activated')
                self.assertEqual(changed['authority'], 'none')
                self.assertEqual(changed['confirmation'], 'not_verified')

    def test_only_exact_canonical_line_is_accepted(self):
        self.assertEqual(wire.seal(wire.open_wire(self.raw)), self.raw)
        for raw in (self.raw[:-1], self.raw + b' ', self.raw * 2, self.raw.replace(b'local_scan', b'local_mock'),
                    b'{"schema":1,"schema":1}\n', b'{"value":NaN}', b'', b'x' * (wire.LIMITS['max_wire_bytes']+1)):
            with self.subTest(size=len(raw)): self.denied_before_control(raw)

    def test_resealed_changed_input_or_commitment_refused(self):
        paths = [('context', k) for k in ('scope', 'release_sha256', 'model_sha256', 'workload_sha256',
                 'rubric_sha256', 'environment_sha256', 'case_count', 'seed', 'documents', 'controller')]
        paths += [('context', 'environment', 'version'), ('context', 'implementations', 'scan'),
                  ('context', 'implementations', 'index'), ('context', 'limits', 'max_peak_bytes'),
                  ('context', 'cases', 4, 'expected_sha256'), ('before', 'binding', 'treatment'),
                  ('before', 'binding', 'implementation_sha256'), ('before', 'binding_sha256')]
        for path in paths:
            with self.subTest(path=path):
                b = copy.deepcopy(self.record); obj = b
                for k in path[:-1]: obj = obj[k]
                obj[path[-1]] = 'changed'
                self.denied_before_control(wire.seal(b))

    def test_resealed_claims_cannot_supply_authority_or_confirmation(self):
        for key, bad in [('authority', 'granted'), ('confirmation', 'confirmed'), ('confirmed_frontier', [1]),
                         ('restoration', None), ('persistence', 'active'), ('extra', 42)]:
            b = copy.deepcopy(self.record); b[key] = bad
            self.denied_before_control(wire.seal(b))
        for origin in ('dry_run', 'estimated', 'source_verified', 'measured_elsewhere', 'unknown'):
            b = copy.deepcopy(self.record); b['after']['origin'] = origin
            self.denied_before_control(wire.seal(b))

    def test_resealed_missing_wrong_or_reordered_answers_refused(self):
        for change in ('order', 'answer', 'missing', 'advertised_grade'):
            b = copy.deepcopy(self.record); rows = b['after']['result']['samples']
            if change == 'order': rows[0], rows[1] = rows[1], rows[0]
            if change == 'answer': rows[0]['answer_sha256'] = rows[5]['answer_sha256']
            if change == 'missing': rows.pop()
            if change == 'advertised_grade': b['grading']['correct'] = True
            self.denied_before_control(wire.seal(b))

    def test_resealed_inconsistent_costs_and_control_refused(self):
        for key, value in [('peak_bytes', True), ('peak_bytes', wire.LIMITS['max_peak_bytes']+1),
                           ('occupied_ns', -1), ('time_error_ns', 0)]:
            b = copy.deepcopy(self.record); b['after']['result'][key] = value
            self.denied_before_control(wire.seal(b))
        b = copy.deepcopy(self.record); b['after']['result']['phases_ns']['build'] += 1
        self.denied_before_control(wire.seal(b))
        b = copy.deepcopy(self.record); b['restoration']['readback_sha256'] = b['before']['binding_sha256']
        self.denied_before_control(wire.seal(b))

    def test_single_candidate_no_baseline_rebenchmark(self):
        calls = []; original = nn.Scan.predict
        def counted(obj, query):
            calls.append(query)
            return original(obj, query)
        with patch.object(nn.Scan, 'predict', counted), patch.object(nn.Index, '__init__', side_effect=AssertionError('second candidate')):
            b = bench.experiment('cached', BytesIO(self.raw), bench.initial_state())
        self.assertEqual(len(calls), 2 * len(wire.PROBES))
        self.assertEqual(b['before']['binding']['baseline_sha256'], sha256(self.raw).hexdigest())
        self.assertEqual(b['after']['result']['signal']['documents_examined'], nn.DOCUMENTS * nn.CASES)

    def test_failure_stop_and_budget_cleanup(self):
        for exc in (RuntimeError('injected'), KeyboardInterrupt(), TimeoutError('injected')):
            state = bench.initial_state()
            with patch.object(nn.Index, 'predict', side_effect=exc), self.assertRaises(type(exc)):
                bench.experiment('index', BytesIO(self.raw), state)
            self.assertEqual(state['action'], 'local_index')
            self.assertEqual(state['restoration']['status'], 'match')
            self.assertEqual(state['restoration']['entry_sha256'], state['restoration']['readback_sha256'])
            self.assertEqual(state['cleanup'], 'released_no_persistence')
            self.assertFalse(tracemalloc.is_tracing())

    def run_with_prediction_clock(self, adjustment):
        """Run an experiment with a deterministic clock and one altered prediction interval."""
        tick = wire.prepare().context['environment']['tick_ns']

        class TickClock:
            def __init__(self):
                self.value = -tick
                self.next_delta = tick

            def __call__(self):
                self.value += self.next_delta
                self.next_delta = tick
                return self.value

            def alter_next(self):
                self.next_delta = adjustment * tick

        clock = TickClock()
        original = nn.Index.predict
        predictions = []

        def predict(obj, query):
            predictions.append(query)
            if len(predictions) == 1:
                clock.alter_next()
            return original(obj, query)

        state = bench.initial_state()
        with patch.object(bench, 'clock', clock), patch.object(nn.Index, 'predict', predict):
            if adjustment == 1:
                record = bench.experiment('index', BytesIO(self.raw), state)
                return record, state, predictions, tick
            with patch.object(bench, 'decision', side_effect=AssertionError('selection reached')) as decision, \
                 self.assertRaises(core.Invalid):
                bench.experiment('index', BytesIO(self.raw), state)
            decision.assert_not_called()
        return None, state, predictions, tick

    def test_equal_prediction_ticks_reject_after_restoration_and_release_tracing(self):
        record, state, predictions, _ = self.run_with_prediction_clock(0)
        self.assertIsNone(record)
        self.assertEqual(len(predictions), len(wire.prepare().queries))
        self.assertEqual(state['action'], 'local_index')
        self.assertEqual(state['restoration']['status'], 'match')
        self.assertEqual(state['restoration']['entry_sha256'], state['restoration']['readback_sha256'])
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())

    def test_regressing_prediction_interval_cannot_be_masked_by_other_durations(self):
        record, state, predictions, _ = self.run_with_prediction_clock(-1)
        self.assertIsNone(record)
        self.assertEqual(len(predictions), len(wire.prepare().queries))
        self.assertEqual(state['action'], 'local_index')
        self.assertEqual(state['restoration']['status'], 'match')
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())

    def test_one_tick_prediction_is_a_valid_timing_boundary(self):
        record, state, predictions, tick = self.run_with_prediction_clock(1)
        self.assertEqual(len(predictions), len(wire.prepare().queries))
        self.assertEqual(record['after']['result']['samples'][0]['latency_ns'], tick)
        self.assertEqual(record['after']['result']['phases_ns']['inference'],
                         sum(row['latency_ns'] for row in record['after']['result']['samples']))
        self.assertEqual(sum(record['after']['result']['phases_ns'].values()),
                         record['after']['result']['occupied_ns'])
        self.assertEqual(state['restoration']['status'], 'match')
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())

    def test_quality_rejection_remains_a_completed_report(self):
        wrong = {'ids': [], 'label': None}
        with patch.object(nn.Index, 'predict', return_value=wrong):
            record = bench.experiment('index', BytesIO(self.raw), bench.initial_state())
        self.assertEqual(record['after']['outcome'], 'completed')
        self.assertIn('quality_failed', record['grading']['issues'])
        self.assertEqual(record['decision'], {'choice': 'reject_candidate', 'reason': 'quality_failed'})
        self.assertEqual(record['restoration']['status'], 'match')
        self.assertFalse(tracemalloc.is_tracing())

    def test_mismatching_restoration_fails_closed(self):
        entry = wire.expected_control(self.record['context']); state = bench.initial_state()
        with patch.object(bench.Control, 'readback', side_effect=[entry, core.digest('not the control')]), self.assertRaises(core.Invalid):
            bench.experiment('cached', BytesIO(self.raw), state)
        self.assertEqual(state['restoration']['status'], 'mismatch')
        self.assertEqual(state['cleanup'], 'released_readback_unverified')
        self.assertFalse(tracemalloc.is_tracing())

    def test_raised_entry_readback_stops_before_candidate_construction(self):
        state = bench.initial_state(); probes = []; builds = []
        failure = RuntimeError('entry probe interrupted')
        def readback(control, task):
            probes.append(control.active)
            raise failure
        def build(*args, **kwargs):
            builds.append(args)
            raise AssertionError('candidate constructed after failed entry probe')
        with patch.object(bench.Control, 'readback', readback), \
             patch.object(nn.Index, '__init__', side_effect=build), \
             self.assertRaisesRegex(RuntimeError, 'entry probe interrupted'):
            bench.experiment('index', BytesIO(self.raw), state)
        self.assertEqual(len(probes), 1)
        self.assertEqual(builds, [])
        self.assertEqual(state['action'], 'none')
        self.assertEqual(state['restoration'], {'status': 'not_activated', 'entry_sha256': None,
                                                'readback_sha256': None})
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())
        clean = bench.experiment('scan', BytesIO(), bench.initial_state())
        self.assertEqual(clean['kind'], 'baseline')
        self.assertEqual(clean['restoration']['status'], 'match')
        self.assertFalse(tracemalloc.is_tracing())

    def test_control_entry_budget_recheck_blocks_action_and_engine(self):
        """Successful entry probes are followed by a final resource check."""
        time_cap = bench.LIMITS['max_occupied_ns']
        memory_cap = bench.LIMITS['max_peak_bytes']
        baseline = self.raw

        for plan, engine_type in (('scan', nn.Scan), ('cached', nn.Cached)):
            for resource, amount in (('time', time_cap), ('time', time_cap + 1),
                                     ('memory', memory_cap + 1)):
                with self.subTest(plan=plan, resource=resource, amount=amount):
                    state = bench.initial_state()
                    source = BytesIO() if plan == 'scan' else BytesIO(baseline)
                    now, peak, probes = {'value': 0}, {'value': 0}, []
                    incumbent = []
                    clock_state = {'entry_reads': 0}
                    original_readback = bench.Control.readback

                    def readback(control, task):
                        if not probes:
                            incumbent.append(control.active)
                        result = original_readback(control, task)
                        probes.append(control.active)
                        if len(probes) == 1:
                            if resource == 'time':
                                now['value'] = amount
                            else:
                                peak['value'] = amount
                        return result

                    constructions, predictions, grades = [], [], []
                    original_init, original_predict = engine_type.__init__, engine_type.predict

                    def construct(engine, docs):
                        constructions.append(engine)
                        return original_init(engine, docs)

                    def predict(engine, query):
                        if engine is not incumbent[0]:
                            predictions.append(query)
                        return original_predict(engine, query)

                    def grade(*args, **kwargs):
                        grades.append(args)
                        return wire.grade(*args, **kwargs)

                    def scripted_clock():
                        if resource == 'time' and len(probes) == 1:
                            if clock_state['entry_reads'] < 2:
                                clock_state['entry_reads'] += 1
                                return amount
                            return time_cap
                        return now['value']

                    with patch.object(bench, 'clock', side_effect=scripted_clock), \
                         patch.object(bench.Control, 'readback', readback), \
                         patch.object(engine_type, '__init__', construct), \
                         patch.object(engine_type, 'predict', predict), \
                         patch.object(bench, 'grade', grade), \
                         patch.object(bench.tracemalloc, 'get_traced_memory',
                                      side_effect=lambda: (0, peak['value'])):
                        with self.assertRaises((TimeoutError, MemoryError)):
                            bench.experiment(plan, source, state)

                    self.assertEqual(state['action'], 'none')
                    self.assertEqual(state['restoration']['status'], 'match')
                    self.assertEqual(state['cleanup'], 'released_no_persistence')
                    self.assertEqual(len(probes), 2)
                    self.assertEqual(len(constructions), 1 if plan == 'scan' else 0)
                    self.assertEqual(predictions, [])
                    self.assertEqual(grades, [])
                    self.assertFalse(tracemalloc.is_tracing())

        # One tick below the time cutoff passes the entry guard and authorizes
        # construction; later work can still exhaust the total occupied budget.
        for plan, engine_type in (('scan', nn.Scan), ('cached', nn.Cached)):
            state, now, probes, constructions = bench.initial_state(), {'value': 0}, [], []
            entry_clock_reads = {'count': 0}
            original_readback, original_init = bench.Control.readback, engine_type.__init__

            def readback(control, task):
                result = original_readback(control, task)
                probes.append(control.active)
                if len(probes) == 1:
                    now['value'] = time_cap - 1
                return result

            def scripted_clock():
                if len(probes) == 1:
                    entry_clock_reads['count'] += 1
                    return time_cap - 1 if entry_clock_reads['count'] <= 2 else time_cap
                return now['value']

            def construct(engine, docs):
                constructions.append(engine)
                return original_init(engine, docs)

            with patch.object(bench, 'clock', side_effect=scripted_clock), \
                 patch.object(bench.Control, 'readback', readback), \
                 patch.object(engine_type, '__init__', construct):
                with self.assertRaises(TimeoutError):
                    bench.experiment(plan, BytesIO() if plan == 'scan' else BytesIO(baseline), state)
            self.assertEqual(state['action'], 'local_' + plan)
            self.assertEqual(len(constructions), 2 if plan == 'scan' else 1)
            self.assertEqual(len(probes), 2)
            self.assertEqual(state['restoration']['status'], 'match')
            self.assertEqual(state['cleanup'], 'released_no_persistence')
            self.assertFalse(tracemalloc.is_tracing())

        # A low elapsed clock and peak exactly on the inclusive cap complete
        # a normal comparison with valid synthetic baseline evidence.
        for peak in (memory_cap - 1, memory_cap):
            with self.subTest(successful_peak=peak):
                state, clock_ticks = bench.initial_state(), iter(range(1000))
                with patch.object(bench, 'clock', side_effect=lambda: next(clock_ticks)), \
                     patch.object(bench.tracemalloc, 'get_traced_memory',
                                  side_effect=lambda: (0, peak)):
                    result = bench.experiment('cached', BytesIO(baseline), state)
                self.assertEqual(state['restoration']['status'], 'match')
                self.assertEqual(state['cleanup'], 'released_no_persistence')
                self.assertEqual(result['kind'], 'comparison')

    def test_raised_restoration_readback_keeps_entry_but_claims_no_match(self):
        entry = wire.expected_control(self.record['context'])
        state = bench.initial_state(); probes = []; builds = []
        failure = RuntimeError('restoration probe interrupted')
        def readback(control, task):
            probes.append(control.active)
            if len(probes) == 1:
                return entry
            self.assertIs(control.active, probes[0])
            raise failure
        original = nn.Index.__init__
        def build(obj, docs):
            builds.append(obj)
            original(obj, docs)
        with patch.object(bench.Control, 'readback', readback), \
             patch.object(nn.Index, '__init__', build), \
             self.assertRaisesRegex(RuntimeError, 'restoration probe interrupted'):
            bench.experiment('index', BytesIO(self.raw), state)
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(builds), 1)
        self.assertEqual(state['action'], 'local_index')
        self.assertEqual(state['restoration'], {'status': 'unknown', 'entry_sha256': entry,
                                                'readback_sha256': None})
        self.assertEqual(state['cleanup'], 'released_readback_unverified')
        self.assertFalse(tracemalloc.is_tracing())
        clean = bench.experiment('scan', BytesIO(), bench.initial_state())
        self.assertEqual(clean['restoration']['status'], 'match')
        self.assertFalse(tracemalloc.is_tracing())

    def test_prediction_interruption_and_raised_final_probe_stay_unverified(self):
        entry = wire.expected_control(self.record['context'])
        state = bench.initial_state(); probes = []; builds = []; predictions = []
        failure = RuntimeError('final probe interrupted')
        def readback(control, task):
            probes.append(control.active)
            if len(probes) == 1:
                return entry
            self.assertIs(control.active, probes[0])
            raise failure
        original = nn.Index.__init__
        def build(obj, docs):
            builds.append(obj)
            original(obj, docs)
        def predict(obj, query):
            predictions.append(query)
            raise KeyboardInterrupt('prediction interrupted')
        with patch.object(bench.Control, 'readback', readback), \
             patch.object(nn.Index, '__init__', build), \
             patch.object(nn.Index, 'predict', predict), \
             self.assertRaisesRegex(RuntimeError, 'final probe interrupted'):
            bench.experiment('index', BytesIO(self.raw), state)
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(builds), 1)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(state['restoration'], {'status': 'unknown', 'entry_sha256': entry,
                                                'readback_sha256': None})
        self.assertEqual(state['cleanup'], 'released_readback_unverified')
        self.assertFalse(tracemalloc.is_tracing())
        clean = bench.experiment('scan', BytesIO(), bench.initial_state())
        self.assertEqual(clean['restoration']['status'], 'match')
        self.assertFalse(tracemalloc.is_tracing())


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=Path.cwd(), prefix='disposable-')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name); cls.install = cls.root / 'minimal install λ' / 'device-lab'
        shutil.copytree(SKILL, cls.install)
        cls.cwd = cls.root / 'unrelated 例'; cls.cwd.mkdir()
        cls.script = cls.install / 'scripts' / 'bench.py'; cls.files = snapshot(cls.install)
        out = invoke(cls.script, cls.cwd, 'baseline'); assert out.returncode == 0 and not out.stderr
        cls.raw = out.stdout; cls.record = wire.open_wire(cls.raw)

    def tearDown(self):
        self.assertEqual(self.files, snapshot(self.install))
        self.assertEqual(list(self.cwd.iterdir()), [])

    def test_help_does_no_benchmark(self):
        out = invoke(self.script, self.cwd, '--help')
        self.assertEqual(out.returncode, 0); self.assertFalse(out.stderr)
        for word in (b'baseline', b'cached', b'index', b'Stop'): self.assertIn(word, out.stdout)

    def test_stop_after_baseline(self):
        r = self.record
        self.assertEqual(self.raw.count(b'\n'), 1)
        self.assertEqual((r['kind'], r['action'], r['decision'], r['baseline_grade']), ('baseline', 'local_scan', wire.BASE_DECISION, None))
        self.assertIsNone(r['before']['binding']['baseline_sha256'])
        self.assertEqual(r['restoration']['status'], 'match'); self.assertEqual(r['confirmed_frontier'], [])

    def test_each_named_candidate_separately_quality_and_accounting(self):
        for plan in ('cached', 'index'):
            out = invoke(self.script, self.cwd, 'compare', '--candidate', plan, data=self.raw)
            self.assertEqual((out.returncode, out.stderr, out.stdout.count(b'\n')), (0, b'', 1))
            r = wire.open_wire(out.stdout); g = r['grading']; res = r['after']['result']
            self.assertEqual(r['before']['binding'], wire.binding(self.record['context'], plan, sha256(self.raw).hexdigest()))
            self.assertEqual((g['verified_positive'], g['negative_failures'], g['tie_correct'], g['correct']), (40, 0, 8, 48))
            self.assertEqual(r['decision'], core.decision(self.record['grading'], g))  # no winner or speed floor asserted
            self.assertEqual(r['context'], self.record['context']); self.assertEqual(r['restoration']['status'], 'match')
            self.assertEqual(r['confirmation'], 'not_verified'); self.assertEqual(r['confirmed_frontier'], [])
            self.assertEqual(sum(res['phases_ns'].values()), res['occupied_ns'])
            self.assertEqual(g['latency'], core._latency(s['latency_ns'] for s in res['samples']))
            self.assertEqual(Fraction(*g['vu_per_min_ratio']), Fraction(60_000_000_000 * 40, res['occupied_ns']))
            self.assertEqual(res['signal']['document_splits'], nn.DOCUMENTS)
            self.assertEqual(r['cleanup'], 'released_no_persistence')

    def test_clean_process_deterministic_semantics_not_timing(self):
        out = invoke(self.script, self.cwd, 'baseline'); self.assertEqual(out.returncode, 0)
        r = wire.open_wire(out.stdout)
        self.assertEqual(r['context'], self.record['context']); self.assertEqual(r['before']['binding'], self.record['before']['binding'])
        answers = lambda b: [s['answer_sha256'] for s in b['after']['result']['samples']]
        self.assertEqual(answers(r), answers(self.record)); self.assertEqual(r['restoration'], self.record['restoration'])

    def test_unauthorized_options_and_inputs_are_no_runs(self):
        for args, data in [(('compare',), b''), (('compare','--candidate','scan'), self.raw), (('compare','--candidate','unknown'), self.raw),
                           (('compare','--candidate','cached','--candidate','index'), self.raw), (('baseline','--seed','2'), b''),
                           (('baseline',), b'arbitrary'), (('compare','--candidate','index'), b'{}')]:
            out = invoke(self.script, self.cwd, *args, data=data)
            self.assertNotEqual(out.returncode, 0); self.assertEqual(out.stdout, b'')
            x = json.loads(out.stderr); self.assertEqual(x['outcome'], 'denied')
            self.assertEqual((x['result'], x['grading'], x['action'], x['authority']), (None, None, 'none', 'none'))


class InstalledSourceCommitmentTests(unittest.TestCase):
    """The installed four-file source commitment is checked before candidate work."""
    SOURCE_NAMES = ('bench.py', 'protocol.py', 'retrieval.py', 'core.py')

    @staticmethod
    def independently_reproduce_build(scripts):
        parts = {name: sha256((scripts / name).read_bytes()).hexdigest()
                 for name in InstalledSourceCommitmentTests.SOURCE_NAMES}
        return core.digest(parts)

    def setUp(self):
        self.tmp = TemporaryDirectory(dir=Path.cwd(), prefix='source-commitment-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.install = self.root / 'first place' / 'device-lab'
        shutil.copytree(SKILL, self.install)
        self.cwd = self.root / 'run cwd'; self.cwd.mkdir()
        self.script = self.install / 'scripts' / 'bench.py'
        baseline = invoke(self.script, self.cwd, 'baseline')
        self.assertEqual((baseline.returncode, baseline.stderr, baseline.stdout.count(b'\n')), (0, b'', 1))
        self.raw = baseline.stdout
        self.record = wire.open_wire(self.raw)
        self.original = {name: (self.install / 'scripts' / name).read_bytes() for name in self.SOURCE_NAMES}
        self.assertEqual(self.record['context']['build_sha256'],
                         self.independently_reproduce_build(self.install / 'scripts'))

    def test_each_installed_source_file_is_committed_and_restoration_recovers(self):
        for name in self.SOURCE_NAMES:
            with self.subTest(source=name):
                path = self.install / 'scripts' / name
                original = self.original[name]
                # Add only a harmless comment line; executable behavior is unchanged.
                path.write_bytes(original + b'\n# harmless commitment probe\n')
                self.assertNotEqual(self.independently_reproduce_build(self.install / 'scripts'),
                                    self.record['context']['build_sha256'])
                denied = invoke(self.script, self.cwd, 'compare', '--candidate', 'cached', data=self.raw)
                self.assertNotEqual(denied.returncode, 0)
                self.assertEqual(denied.stdout, b'')
                error = json.loads(denied.stderr)
                self.assertEqual((error['schema'], error['outcome'], error['reason']),
                                 ('device-lab/error/1', 'denied', 'baseline_context_mismatch'))
                self.assertEqual((error['result'], error['grading'], error['decision'],
                                  error['action'], error['authority']),
                                 (None, None, 'stop', 'none', 'none'))
                self.assertEqual(error['restoration']['status'], 'not_activated')
                self.assertEqual(error['cleanup'], 'released_no_persistence')
                self.assertEqual(error['persistence'], 'none')
                self.assertEqual(error['confirmation'], 'not_verified')
                self.assertEqual(error['confirmed_frontier'], [])
                path.write_bytes(original)
                self.assertEqual(self.independently_reproduce_build(self.install / 'scripts'),
                                 self.record['context']['build_sha256'])
                for plan in ('cached', 'index'):
                    accepted = invoke(self.script, self.cwd, 'compare', '--candidate', plan, data=self.raw)
                    self.assertEqual((accepted.returncode, accepted.stderr, accepted.stdout.count(b'\n')),
                                     (0, b'', 1))
                    result = wire.open_wire(accepted.stdout)
                    self.assertEqual(result['before']['binding']['treatment'], plan)
                    self.assertEqual(result['context']['build_sha256'], self.record['context']['build_sha256'])

    def test_source_commitment_ignores_location_and_unrelated_documentation(self):
        moved = self.root / 'elsewhere 例' / 'device-lab'
        moved.parent.mkdir()
        shutil.copytree(self.install, moved)
        (moved / 'README.md').write_bytes(b'unrelated documentation edit\n')
        scripts = moved / 'scripts'
        self.assertEqual(self.independently_reproduce_build(scripts), self.record['context']['build_sha256'])
        out = invoke(scripts / 'bench.py', self.cwd, 'compare', '--candidate', 'cached', data=self.raw)
        self.assertEqual((out.returncode, out.stderr), (0, b''))
        self.assertEqual(wire.open_wire(out.stdout)['context']['build_sha256'],
                         self.record['context']['build_sha256'])


class MainWatchdogTests(unittest.TestCase):
    """Exercise main's watchdog and error envelope without process alarms."""
    def run_main(self, args, stdin, stdout, *, prediction=False, prediction_exception=None):
        stderr = BytesIO()
        old_handler = object()
        calls = []
        def signal_call(which, handler):
            calls.append(('signal', which, handler))
            return old_handler
        def timer_call(which, seconds):
            calls.append(('timer', which, seconds))
            return (0, 0)
        flags = type('Flags', (), {'isolated': 1, 'dont_write_bytecode': 1, 'optimize': 0})()
        with patch.object(bench.sys, 'platform', 'linux'), patch.object(bench.sys, 'flags', flags), \
             patch.object(bench.signal, 'signal', side_effect=signal_call), \
             patch.object(bench.signal, 'setitimer', side_effect=timer_call), \
             patch.object(bench.sys, 'stdin', type('Input', (), {'buffer': stdin})()), \
             patch.object(bench.sys, 'stdout', type('Output', (), {'buffer': stdout})()), \
             patch.object(bench.sys, 'stderr', type('Error', (), {'buffer': stderr})()):
            if prediction:
                failure = prediction_exception or bench.deadline
                with patch.object(nn.Index, 'predict', side_effect=failure):
                    code = bench.main(args)
            else:
                code = bench.main(args)
        return code, stdout.getvalue(), stderr.getvalue(), calls, old_handler

    def assert_watchdog_restored(self, calls, old_handler):
        self.assertEqual(calls, [('signal', bench.signal.SIGALRM, bench.deadline),
                                 ('timer', bench.signal.ITIMER_REAL, bench.LIMITS['wall_seconds']),
                                 ('timer', bench.signal.ITIMER_REAL, 0),
                                 ('signal', bench.signal.SIGALRM, old_handler)])

    def run_with_peak(self, peak_at=None, peak=0):
        """Return a CLI result with deterministic traced peak readings."""
        reads = []
        work = {'builds': 0, 'predictions': 0}
        cap = bench.LIMITS['max_peak_bytes']
        def measured():
            reads.append(len(reads) + 1)
            value = peak if reads[-1] == peak_at else cap
            return (0, value)
        original_init, original_predict = nn.Index.__init__, nn.Index.predict
        def build(engine, docs):
            work['builds'] += 1
            return original_init(engine, docs)
        def predict(engine, query):
            work['predictions'] += 1
            return original_predict(engine, query)
        out = BytesIO()
        with patch.object(bench.tracemalloc, 'get_traced_memory', side_effect=measured), \
             patch.object(nn.Index, '__init__', build), patch.object(nn.Index, 'predict', predict):
            result = self.run_main(['compare', '--candidate', 'index'], BytesIO(CLITests.raw), out)
        return result, out, reads, work

    def test_traced_peak_exact_cap_is_accepted_and_one_over_is_redacted(self):
        (code, raw, err, _, _), out, reads, work = self.run_with_peak()
        self.assertEqual((code, raw, err, out.getvalue().count(b'\n')), (0, out.getvalue(), b'', 1))
        self.assertEqual(reads[-1], 53)
        self.assertEqual(work, {'builds': 1, 'predictions': len(wire.prepare().context['cases'])})
        result = wire.open_wire(raw)
        self.assertEqual(result['after']['result']['peak_bytes'], bench.LIMITS['max_peak_bytes'])

        (code, raw, err, _, _), out, reads, work = self.run_with_peak(peak_at=52,
                                                                      peak=bench.LIMITS['max_peak_bytes'] + 1)
        error = json.loads(err)
        self.assertEqual((code, raw, out.getvalue()), (1, b'', b''))
        self.assertEqual((error['outcome'], error['reason'], error['action']),
                         ('failed', 'allocation_limit', 'local_index'))
        self.assertIsNone(error['result']); self.assertIsNone(error['grading'])
        self.assertEqual(error['restoration']['status'], 'match')
        self.assertEqual(reads[-1], 52)
        self.assertEqual(work, {'builds': 1, 'predictions': len(wire.prepare().context['cases'])})
        self.assertFalse(tracemalloc.is_tracing())

    def test_traced_peak_guard_covers_control_entry_query_and_restoration(self):
        cap = bench.LIMITS['max_peak_bytes']
        cases = ((1, 'none', 'not_activated', 0, 2),
                 (4, 'local_index', 'match', 1, 1),
                 (52, 'local_index', 'match', len(wire.prepare().context['cases']), 1))
        for call, action, restoration, predictions, code_expected in cases:
            with self.subTest(call=call):
                (code, raw, err, _, _), out, reads, work = self.run_with_peak(
                    peak_at=call, peak=cap + 1)
                error = json.loads(err)
                self.assertEqual((code, raw, out.getvalue()), (code_expected, b'', b''))
                self.assertEqual((error['outcome'], error['reason'], error['action']),
                                 ('failed' if action != 'none' else 'denied',
                                  'allocation_limit', action))
                self.assertIsNone(error['result']); self.assertIsNone(error['grading'])
                self.assertEqual(error['restoration']['status'], restoration)
                self.assertEqual(reads[-1], call)
                self.assertEqual(work, {'builds': 0 if action == 'none' else 1,
                                        'predictions': predictions})
                self.assertFalse(tracemalloc.is_tracing())

    def test_entry_rechecks_deadline_and_inclusive_peak_before_trial(self):
        cap = bench.LIMITS['max_peak_bytes']
        cases = (('deadline', bench.LIMITS['max_occupied_ns'], cap, 1,
                  'interrupted', 'budget_or_stop', 'match'),
                 ('peak_cap', 0, cap, 0, None, None, 'match'),
                 ('peak_over', 0, cap + 1, 2, 'denied', 'allocation_limit', 'match'))
        for name, entry_clock, peak, expected_code, outcome, reason, restoration in cases:
            with self.subTest(case=name):
                now = [0]
                reads = []
                peak_reads = []
                builds = []
                predictions = []
                grades = []
                original_readback = bench.Control.readback
                original_init = nn.Index.__init__
                original_predict = nn.Index.predict
                original_grade = bench.grade

                def clock():
                    if name == 'peak_cap':
                        now[0] += 1
                    return now[0]

                def entry_readback(control, task):
                    result = original_readback(control, task)
                    reads.append(result)
                    if len(reads) == 1 and entry_clock:
                        now[0] = entry_clock
                    return result

                def build(engine, docs):
                    builds.append(1)
                    return original_init(engine, docs)

                def predict(engine, query):
                    predictions.append(query)
                    return original_predict(engine, query)

                def grade(*args, **kwargs):
                    grades.append(1)
                    return original_grade(*args, **kwargs)

                out = BytesIO()
                def peak_reading():
                    peak_reads.append(1)
                    value = cap if name == 'peak_over' else peak
                    if name == 'peak_over' and len(peak_reads) == 2:
                        value = cap + 1
                    return 0, value

                with patch.object(bench, 'clock', side_effect=clock), \
                     patch.object(bench.tracemalloc, 'get_traced_memory', side_effect=peak_reading), \
                     patch.object(bench.Control, 'readback', entry_readback), \
                     patch.object(nn.Index, '__init__', build), \
                     patch.object(nn.Index, 'predict', predict), \
                     patch.object(bench, 'grade', grade):
                    code, raw, err, _, _ = self.run_main(
                        ['compare', '--candidate', 'index'], BytesIO(CLITests.raw), out)

                if name == 'peak_cap':
                    self.assertEqual((code, err), (0, b''))
                    self.assertEqual(len(builds), 1)
                    self.assertEqual(len(predictions), len(wire.prepare().context['cases']))
                    self.assertGreater(len(grades), 0)
                else:
                    error = json.loads(err)
                    self.assertEqual((code, raw, out.getvalue()), (expected_code, b'', b''))
                    self.assertEqual((error['outcome'], error['reason'], error['action']),
                                     (outcome, reason, 'none'))
                    self.assertIsNone(error['grading'])
                    self.assertIsNone(error['result'])
                    self.assertEqual(error['restoration']['status'], restoration)
                    self.assertEqual(builds, [])
                    self.assertEqual(predictions, [])
                    self.assertEqual(grades, [])
                    if name == 'deadline':
                        self.assertEqual(len(reads), 2)
                    if name == 'peak_over':
                        self.assertEqual(len(peak_reads), 2)
                self.assertFalse(tracemalloc.is_tracing())

    def test_active_allocation_tracer_is_preserved_for_its_owner(self):
        tracemalloc.start(1)
        try:
            out = BytesIO()
            code, raw, err, _, _ = self.run_main(['compare', '--candidate', 'index'],
                                                  BytesIO(CLITests.raw), out)
            error = json.loads(err)
            self.assertEqual((code, raw, out.getvalue()), (2, b'', b''))
            self.assertEqual((error['outcome'], error['reason'], error['action']),
                             ('denied', 'allocation_tracer_already_active', 'none'))
            self.assertEqual(error['restoration']['status'], 'not_activated')
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()

    def test_deadline_during_input_is_redacted_and_restored(self):
        class Input:
            def read(self, *_):
                bench.deadline()
        out = BytesIO()
        code, raw, err, calls, old = self.run_main(['compare', '--candidate', 'index'], Input(), out)
        self.assertEqual((code, raw), (1, b''))
        e = json.loads(err)
        self.assertEqual((e['outcome'], e['reason'], e['action'], e['result'], e['grading']),
                         ('interrupted', 'budget_or_stop', 'none', None, None))
        self.assertEqual((e['authority'], e['decision'], e['cleanup'], e['restoration']['status']),
                         ('none', 'stop', 'released_no_persistence', 'not_activated'))
        self.assert_watchdog_restored(calls, old)


class ScriptedEvidenceStreamTests(MainWatchdogTests):
    """Exercise byte-stream fragmentation and failure at the CLI boundary."""
    class Input:
        def __init__(self, chunks):
            self.chunks = list(chunks)
            self.reads = 0
        def read(self, size=-1):
            self.reads += 1
            if not self.chunks:
                return b''
            item = self.chunks.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    class Output:
        def __init__(self, mode='short'):
            self.data = bytearray()
            self.mode = mode
            self.calls = 0
        def write(self, data):
            self.calls += 1
            if self.mode == 'stall': return 0
            if self.mode == 'impossible': return len(data) + 1
            if self.mode == 'raise': raise OSError('write failed')
            n = max(1, len(data) // 3) if self.mode == 'short' else len(data)
            self.data.extend(data[:n])
            return n
        def flush(self):
            if self.mode == 'flush': raise OSError('flush failed')
        def getvalue(self):
            return bytes(self.data)

    def test_fragmented_valid_input_runs_once_and_writes_exact_sealed_line(self):
        raw = CLITests.raw
        source = self.Input([raw[:1], raw[1:7], raw[7:31], raw[31:]])
        output = self.Output()
        code, sent, err, calls, old = self.run_main(
            ['compare', '--candidate', 'cached'], source, output)
        self.assertEqual((code, err), (0, b''))
        self.assertEqual(sent, output.getvalue())
        record = wire.open_wire(sent)
        self.assertEqual(sent, wire.seal(record))
        self.assertEqual(record['before']['binding']['treatment'], 'cached')
        self.assertGreater(source.reads, 1)
        self.assertGreater(output.calls, 1)
        self.assert_watchdog_restored(calls, old)

    def test_late_extra_input_and_read_failure_never_start_candidate(self):
        raw = CLITests.raw
        for chunks in ([raw, b'x'], [raw[:9], OSError('read failed')]):
            with self.subTest(chunks=len(chunks)):
                source = self.Input(chunks); output = self.Output()
                with patch.object(bench, 'prepare') as prepare:
                    code, sent, err, calls, old = self.run_main(
                        ['compare', '--candidate', 'index'], source, output)
                self.assertNotEqual(code, 0)
                self.assertEqual(sent, b'')
                self.assertEqual(output.getvalue(), b'')
                self.assertEqual(prepare.call_count, 0)
                self.assert_watchdog_restored(calls, old)

    def test_output_stall_impossible_write_and_flush_failure_fail_once(self):
        record = bench.experiment('scan', BytesIO(), bench.initial_state())
        for mode in ('stall', 'impossible', 'raise', 'flush'):
            with self.subTest(mode=mode):
                output = self.Output(mode)
                with patch.object(bench, 'experiment', return_value=record) as experiment:
                    code, _, err, calls, old = self.run_main(['baseline'], BytesIO(), output)
                self.assertNotEqual(code, 0)
                self.assertEqual(experiment.call_count, 1)
                self.assert_watchdog_restored(calls, old)

    def test_diagnostic_stream_failure_is_bounded_and_alarm_is_restored(self):
        class BrokenError:
            def write(self, data): raise OSError('stderr failed')
            def flush(self): raise OSError('stderr failed')
        flags = type('Flags', (), {'isolated': 1, 'dont_write_bytecode': 1, 'optimize': 0})()
        calls = []; old_handler = object()
        def signal_call(which, handler):
            calls.append(('signal', which, handler)); return old_handler
        def timer_call(which, seconds):
            calls.append(('timer', which, seconds)); return (0, 0)
        with patch.object(bench.sys, 'platform', 'linux'), patch.object(bench.sys, 'flags', flags), \
             patch.object(bench.signal, 'signal', side_effect=signal_call), \
             patch.object(bench.signal, 'setitimer', side_effect=timer_call), \
             patch.object(bench.sys, 'stdin', type('Input', (), {'buffer': self.Input([b'bad'])})()), \
             patch.object(bench.sys, 'stdout', type('Output', (), {'buffer': self.Output()})()), \
             patch.object(bench.sys, 'stderr', type('Error', (), {'buffer': BrokenError()})()):
            code = bench.main(['compare', '--candidate', 'index'])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [('signal', bench.signal.SIGALRM, bench.deadline),
                                 ('timer', bench.signal.ITIMER_REAL, bench.LIMITS['wall_seconds']),
                                 ('timer', bench.signal.ITIMER_REAL, 0),
                                 ('signal', bench.signal.SIGALRM, old_handler)])

    def test_deadline_during_candidate_cleans_up_without_grade(self):
        source = BytesIO(CLITests.raw)
        out = BytesIO()
        code, raw, err, calls, old = self.run_main(['compare', '--candidate', 'index'], source, out,
                                                   prediction=True)
        self.assertEqual((code, raw), (1, b''))
        self.assertNotIn(b'invocation_deadline', err)
        e = json.loads(err)
        self.assertEqual((e['outcome'], e['reason'], e['action']),
                         ('interrupted', 'budget_or_stop', 'local_index'))
        self.assertIsNone(e['grading']); self.assertIsNone(e['result'])
        self.assertEqual((e['authority'], e['cleanup'], e['restoration']['status']),
                         ('none', 'released_no_persistence', 'match'))
        self.assert_watchdog_restored(calls, old)

    def test_deadline_during_output_and_keyboard_interrupt_restore_handler(self):
        class Output:
            def write(self, _):
                bench.deadline()
            def flush(self):
                pass
            def getvalue(self):
                return b''
        out = Output()
        # Reuse a valid synthetic record and seal it, so the callback is reached only in output.
        record = bench.experiment('scan', BytesIO(), bench.initial_state())
        def completed_baseline(plan, stream, state):
            state.update(action='local_scan',
                         restoration={'status': 'match', 'entry_sha256': 'entry', 'readback_sha256': 'entry'},
                         cleanup='released_no_persistence')
            return record
        with patch.object(bench, 'experiment', side_effect=completed_baseline):
            code, _, err, calls, old = self.run_main(['baseline'], BytesIO(), out)
        self.assertEqual(code, 1)
        self.assertNotIn(b'invocation_deadline', err)
        e = json.loads(err)
        self.assertEqual((e['outcome'], e['reason'], e['action']),
                         ('interrupted', 'budget_or_stop', 'local_scan'))
        self.assertIsNone(e['grading']); self.assertIsNone(e['result'])
        self.assertEqual((e['authority'], e['cleanup'], e['restoration']['status']),
                         ('none', 'released_no_persistence', 'match'))
        self.assert_watchdog_restored(calls, old)

        code, raw, err, calls, old = self.run_main(
            ['compare', '--candidate', 'index'], BytesIO(CLITests.raw), BytesIO(), prediction=True,
            prediction_exception=KeyboardInterrupt('private sentinel'))
        self.assertEqual((code, raw), (130, b''))
        self.assertNotIn(b'private sentinel', err)
        e = json.loads(err)
        self.assertEqual((e['outcome'], e['reason'], e['action'], e['grading'], e['result']),
                         ('interrupted', 'budget_or_stop', 'local_index', None, None))
        self.assertEqual((e['authority'], e['cleanup'], e['restoration']['status']),
                         ('none', 'released_no_persistence', 'match'))
        self.assert_watchdog_restored(calls, old)

    def test_success_arms_disarms_restores_and_writes_record(self):
        record = bench.experiment('scan', BytesIO(), bench.initial_state())
        output = BytesIO()
        with patch.object(bench, 'experiment', return_value=record):
            code, raw, err, calls, old = self.run_main(['baseline'], BytesIO(), output)
        self.assertEqual((code, err), (0, b''))
        self.assertEqual(wire.open_wire(raw), record)
        self.assert_watchdog_restored(calls, old)

    def test_fragmented_output_is_one_complete_sealed_record(self):
        class Fragmented(BytesIO):
            def write(self, data):
                return super().write(data[:7])

        for args, source in ((['baseline'], BytesIO()),
                             (['compare', '--candidate', 'cached'], BytesIO(CLITests.raw))):
            with self.subTest(args=args):
                output = Fragmented()
                code, raw, err, calls, old = self.run_main(args, source, output)
                record = wire.open_wire(raw)
                self.assertEqual((code, err, raw.count(b'\n')), (0, b'', 1))
                self.assertEqual(wire.seal(record), raw)
                self.assert_watchdog_restored(calls, old)

    def test_output_failures_stop_without_retry_and_restore_watchdog(self):
        class Stalled(BytesIO):
            def __init__(self, mode):
                super().__init__(); self.mode = mode; self.writes = 0
            def write(self, data):
                self.writes += 1
                if self.writes == 1:
                    return super().write(data[:-1])
                if self.mode == 'interrupt':
                    raise KeyboardInterrupt('private write detail')
                if self.mode == 'exception':
                    raise OSError('private write detail')
                if self.mode == 'flush':
                    return super().write(data)
                return 0
            def flush(self):
                if self.mode == 'flush':
                    raise OSError('private flush detail')

        for args in (['baseline'], ['compare', '--candidate', 'index']):
            for mode in ('stall', 'interrupt', 'exception', 'flush'):
                with self.subTest(args=args, mode=mode):
                    output = Stalled(mode)
                    source = BytesIO() if args == ['baseline'] else BytesIO(CLITests.raw)
                    code, raw, err, calls, old = self.run_main(args, source, output)
                    self.assertNotEqual(code, 0)
                    self.assertEqual(raw.endswith(b'\n'), mode == 'flush')
                    self.assertEqual(output.writes, 2)
                    self.assertNotIn(b'private', err)
                    error = json.loads(err)
                    action = 'local_scan' if args == ['baseline'] else 'local_index'
                    self.assertEqual((error['decision'], error['cleanup'], error['action'],
                                      error['restoration']['status'], error['result'], error['grading']),
                                     ('stop', 'released_no_persistence', action, 'match', None, None))
                    self.assert_watchdog_restored(calls, old)


class ComparisonBoundaryTests(unittest.TestCase):
    """Full sealed-scan through bench.experiment comparisons with synthetic ticks.

    All clock spans are injected with a deterministic monotonic clock and fixed
    resolution; they verify boundary decision logic and are not measurements.
    """

    class DeterministicClock:
        def __init__(self, start, tick):
            self.now = start
            self.tick = tick

        def __call__(self):
            value = self.now
            self.now += self.tick
            return value

    def run_with_occupied(self, plan, target_occupied_ns, raw_baseline=b'', *,
                          start_ns=10_000, tick_ns=1):
        clock = self.DeterministicClock(start_ns, tick_ns)
        clock_info = SimpleNamespace(resolution=tick_ns * 1e-9,
                                     implementation='synthetic-monotonic')
        original_readback = bench.Control.readback
        probes = []
        injected = []

        def readback(control, task):
            result = original_readback(control, task)
            probes.append(control.active)
            if len(probes) == 2:
                # Charge the deciding cost to restoration after the real probe
                # finishes; three clock reads remain (restoration end, limit
                # check, and final end), consuming two ticks between now and end.
                extra = (start_ns + target_occupied_ns) - (clock.now + 2 * tick_ns)
                self.assertGreaterEqual(extra, 0)
                clock.now += extra
                injected.append(extra)
            return result

        state = bench.initial_state()
        with patch.object(wire.time, 'get_clock_info', return_value=clock_info), \
             patch.object(bench, 'clock', clock), \
             patch.object(bench.Control, 'readback', readback):
            record = bench.experiment(plan, BytesIO(raw_baseline), state)
        raw = wire.seal(record)
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(injected), 1)
        return record, raw, state, injected[0]

    @staticmethod
    def independent_grade(task, result, tick_ns):
        cases = task.context['cases']
        samples = result['samples']
        occupied = result['occupied_ns']
        err = max(2 * tick_ns, (occupied + 19) // 20)
        latencies = [row['latency_ns'] for row in samples]
        ordered = sorted(latencies)
        n = len(ordered)
        p50 = ordered[(50 * n + 99) // 100 - 1]
        p95 = ordered[(95 * n + 99) // 100 - 1]
        passed = [row['answer_sha256'] == case['expected_sha256']
                  for row, case in zip(samples, cases)]
        positive = sum(case['positive'] for case in cases)
        verified_positive = sum(ok and case['positive'] for ok, case in zip(passed, cases))
        negative_failures = sum(not ok and not case['positive'] for ok, case in zip(passed, cases))
        ties = [i for i, case in enumerate(cases) if case['kind'] == 'tie']

        def ratio(num, den):
            f = Fraction(num, den)
            return [f.numerator, f.denominator]

        return {
            'samples': len(cases),
            'verified_positive': verified_positive,
            'negative_failures': negative_failures,
            'max_latency_ns': max(latencies),
            'peak_bytes': result['peak_bytes'],
            'occupied_ns': occupied,
            'time_error_ns': err,
            'vu_per_min_ratio': ratio(60_000_000_000 * verified_positive, occupied),
            'rate_lower': ratio(60_000_000_000 * verified_positive, occupied + err),
            'rate_upper': ratio(60_000_000_000 * verified_positive, occupied - err),
            'issues': [],
            'correct': sum(passed),
            'positive': positive,
            'negative': len(cases) - positive,
            'tie_cases': len(ties),
            'tie_correct': sum(passed[i] for i in ties),
            'latency': {'samples': n, 'p50_ns': p50, 'p95_ns': p95},
        }

    def assert_decoded_comparison(self, decoded, task, raw_baseline, baseline_decoded,
                                  plan, candidate_ns, tick_ns, expected_choice, expected_reason):
        self.assertEqual(decoded['kind'], 'comparison')
        self.assertEqual(decoded['before']['binding']['treatment'], plan)
        self.assertEqual(decoded['before']['binding']['baseline_sha256'],
                         sha256(raw_baseline).hexdigest())
        self.assertEqual(decoded['context']['workload_sha256'], task.context['workload_sha256'])
        self.assertEqual(decoded['context']['environment']['tick_ns'], tick_ns)

        base_res = baseline_decoded['after']['result']
        cand_res = decoded['after']['result']
        expected_base_grade = self.independent_grade(task, base_res, tick_ns)
        expected_cand_grade = self.independent_grade(task, cand_res, tick_ns)
        self.assertEqual(decoded['baseline_grade'], expected_base_grade)
        self.assertEqual(decoded['grading'], expected_cand_grade)
        self.assertEqual(cand_res['occupied_ns'], candidate_ns)
        self.assertEqual(cand_res['time_error_ns'], expected_cand_grade['time_error_ns'])

        self.assertEqual(decoded['decision'], {'choice': expected_choice, 'reason': expected_reason})
        expected_entry = wire.expected_control(decoded['context'])
        self.assertEqual(decoded['restoration'], {
            'status': 'match',
            'entry_sha256': expected_entry,
            'readback_sha256': expected_entry,
        })
        self.assertEqual(decoded['confirmed_frontier'], [])
        self.assertEqual(decoded['confirmation'], 'not_verified')
        self.assertEqual(decoded['authority'], 'none')
        self.assertEqual(decoded['persistence'], 'none')
        self.assertEqual(decoded['cleanup'], 'released_no_persistence')
        self.assertEqual(cand_res['phases_ns']['inference'],
                         sum(row['latency_ns'] for row in cand_res['samples']))
        self.assertEqual(sum(cand_res['phases_ns'].values()), candidate_ns)
        self.assertFalse(tracemalloc.is_tracing())

    def test_touching_and_one_tick_boundaries_for_cached_and_index(self):
        tick_ns = 1
        clock_info = SimpleNamespace(resolution=tick_ns * 1e-9,
                                     implementation='synthetic-monotonic')
        with patch.object(wire.time, 'get_clock_info', return_value=clock_info):
            task = wire.prepare()

        # At baseline occupied_ns = 2211: ceil(2211 / 20) = 111, so scan's
        # upper-rate denominator is 2211 - 111 = 2100.
        # Around candidate occupied_ns = 2000:
        #   1999 -> err 100, lower-rate denominator 2099 (< 2100): keep candidate
        #   2000 -> err 100, lower-rate denominator 2100 (== 2100): exact touch
        #   2001 -> err 101, lower-rate denominator 2102 (> 2100): rounding step
        baseline_ns = 2211
        _, raw_baseline, base_state, _ = self.run_with_occupied('scan', baseline_ns, tick_ns=tick_ns)
        baseline_decoded = wire.open_wire(raw_baseline)
        self.assertEqual(base_state['restoration']['status'], 'match')
        self.assertEqual(baseline_decoded['after']['result']['occupied_ns'], baseline_ns)
        self.assertEqual(baseline_decoded['grading']['time_error_ns'], 111)
        self.assertEqual(baseline_decoded['confirmed_frontier'], [])

        cases = (
            (1999, 100, 'exploratory_keep', 'bounded_correct_work_gain'),
            (2000, 100, 'keep_scan', 'gain_within_uncertainty'),
            (2001, 101, 'keep_scan', 'gain_within_uncertainty'),
        )
        for plan in ('cached', 'index'):
            latencies_seen = []
            restorations_seen = []
            for candidate_ns, expected_err, expected_choice, expected_reason in cases:
                with self.subTest(plan=plan, candidate_ns=candidate_ns):
                    _, raw, state, extra = self.run_with_occupied(
                        plan, candidate_ns, raw_baseline=raw_baseline, tick_ns=tick_ns)
                    decoded = wire.open_wire(raw)
                    self.assert_decoded_comparison(
                        decoded, task, raw_baseline, baseline_decoded,
                        plan, candidate_ns, tick_ns, expected_choice, expected_reason)
                    self.assertEqual(decoded['grading']['time_error_ns'], expected_err)
                    self.assertEqual(state['restoration'], decoded['restoration'])
                    old_upper = Fraction(*decoded['baseline_grade']['rate_upper'])
                    new_lower = Fraction(*decoded['grading']['rate_lower'])
                    if candidate_ns == 1999:
                        self.assertGreater(new_lower, old_upper)
                    elif candidate_ns == 2000:
                        self.assertEqual(new_lower, old_upper)
                    else:
                        self.assertLess(new_lower, old_upper)
                    latencies_seen.append([r['latency_ns']
                                           for r in decoded['after']['result']['samples']])
                    restorations_seen.append(decoded['after']['result']['phases_ns']['restoration'])
                    self.assertGreater(extra, 0)
            # Identical prediction latencies across all three runs; only restoration moved.
            self.assertEqual(latencies_seen[0], [tick_ns] * len(task.context['cases']))
            self.assertEqual(latencies_seen[0], latencies_seen[1])
            self.assertEqual(latencies_seen[1], latencies_seen[2])
            self.assertEqual([r - restorations_seen[0] for r in restorations_seen], [0, 1, 2])

    def test_five_percent_rounding_step_flips_choice_across_one_tick(self):
        tick_ns = 1
        clock_info = SimpleNamespace(resolution=tick_ns * 1e-9,
                                     implementation='synthetic-monotonic')
        with patch.object(wire.time, 'get_clock_info', return_value=clock_info):
            task = wire.prepare()

        # At baseline occupied_ns = 2212: err = 111, upper-rate denominator = 2101.
        # Stepping candidate from 2000 to 2001 crosses the 5% rounding boundary
        # (err 100 -> 101), moving lower-rate denominator from 2100 to 2102 and
        # flipping the choice directly past equality.
        baseline_ns = 2212
        _, raw_baseline, _, _ = self.run_with_occupied('scan', baseline_ns, tick_ns=tick_ns)
        baseline_decoded = wire.open_wire(raw_baseline)
        self.assertEqual(baseline_decoded['grading']['time_error_ns'], 111)

        for plan in ('cached', 'index'):
            latencies_seen = []
            for candidate_ns, expected_err, expected_choice, expected_reason in (
                (2000, 100, 'exploratory_keep', 'bounded_correct_work_gain'),
                (2001, 101, 'keep_scan', 'gain_within_uncertainty'),
            ):
                with self.subTest(plan=plan, candidate_ns=candidate_ns):
                    _, raw, _, _ = self.run_with_occupied(
                        plan, candidate_ns, raw_baseline=raw_baseline, tick_ns=tick_ns)
                    decoded = wire.open_wire(raw)
                    self.assert_decoded_comparison(
                        decoded, task, raw_baseline, baseline_decoded,
                        plan, candidate_ns, tick_ns, expected_choice, expected_reason)
                    self.assertEqual(decoded['grading']['time_error_ns'], expected_err)
                    latencies_seen.append([r['latency_ns']
                                           for r in decoded['after']['result']['samples']])
            self.assertEqual(latencies_seen[0], [tick_ns] * len(task.context['cases']))
            self.assertEqual(latencies_seen[0], latencies_seen[1])

    def test_exact_tie_on_occupied_interval_reports_no_useful_rate_gain(self):
        tick_ns = 1
        clock_info = SimpleNamespace(resolution=tick_ns * 1e-9,
                                     implementation='synthetic-monotonic')
        with patch.object(wire.time, 'get_clock_info', return_value=clock_info):
            task = wire.prepare()

        occupied_ns = 2211
        _, raw_baseline, _, _ = self.run_with_occupied('scan', occupied_ns, tick_ns=tick_ns)
        baseline_decoded = wire.open_wire(raw_baseline)
        for plan in ('cached', 'index'):
            with self.subTest(plan=plan):
                _, raw, _, _ = self.run_with_occupied(
                    plan, occupied_ns, raw_baseline=raw_baseline, tick_ns=tick_ns)
                decoded = wire.open_wire(raw)
                self.assert_decoded_comparison(
                    decoded, task, raw_baseline, baseline_decoded,
                    plan, occupied_ns, tick_ns, 'keep_scan', 'no_useful_rate_gain')
                self.assertEqual(decoded['baseline_grade']['vu_per_min_ratio'],
                                 decoded['grading']['vu_per_min_ratio'])
                self.assertEqual([r['latency_ns'] for r in decoded['after']['result']['samples']],
                                 [tick_ns] * len(task.context['cases']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
