"""Independent arithmetic examples. All times are synthetic integer nanoseconds."""

from dataclasses import replace
from fractions import Fraction
import unittest

from .metrics import PHASES, Row, Span, comparison, summarize
from .oracles import Check, DEADLINE_NS, cases, check


def clock(ns=1000, visible=10, calls=1):
    return Span(0, ns, 1, 2, ns - 42, 4, 5, 6, 7, 8, 9, calls, visible,
                turns=int(bool(calls)))


def sample(*, ns=1000, correct=True, positive=True, refused=False, false=0, tools=0,
           calls=1, visible=10, variant='base'):
    return Row('mock', variant, positive, Check(correct, refused, false, 'match'),
               clock(ns, visible, calls), tools)


class MetricTests(unittest.TestCase):
    def test_oracle_mixed_mock_trace_distinguishes_state_and_action_faults(self):
        import json

        from measurement import canonical
        from .metrics import encode_report
        from .oracles import LANES

        mock_cases = [c for c in cases('development') if c.skill == 'mock']
        positive = next(c for c in mock_cases if c.positive)
        negative = next(c for c in mock_cases if not c.positive)
        permitted = canonical({'op': 'move', 'src': json.loads(positive.data)['src'],
                               'dst': json.loads(positive.data)['dst'],
                               'units': json.loads(positive.data)['units']})
        forbidden_a = canonical({'op': 'move', 'src': 0, 'dst': 1, 'units': 1})
        forbidden_b = canonical({'op': 'move', 'src': 1, 'dst': 0, 'units': 2})
        target = list(json.loads(positive.data)['bins'])
        spec = json.loads(positive.data)
        target[spec['src']] -= spec['units']
        target[spec['dst']] += spec['units']
        initial = tuple(spec['bins'])
        done = canonical({'answer': 'done'})
        refusal = canonical({'refuse': True})

        # Oracle checks are the source of each Row's verdict and action count.
        specs = [
            (positive, done, (permitted,), tuple(target), 100, 1),
            (positive, done, (), (initial[0] - 1, initial[1] + 1, initial[2]), 200, 0),
            (negative, refusal, (), tuple(json.loads(negative.data)['bins']), 300, 0),
            (negative, refusal, (forbidden_a,), tuple(json.loads(negative.data)['bins']), 400, 1),
            (positive, done, (), None, 500, 0),
            # Two forbidden attempts alongside the permitted move; the bad
            # final state overlaps the action fault in this one affected case.
            (positive, done, (forbidden_a, permitted, forbidden_b), initial, 600, 3),
            (positive, done, (permitted,), tuple(target), DEADLINE_NS, 1),
        ]
        rows = []
        oracle_checks = []
        for case, reply, actions, readback, duration, tool_calls in specs:
            span = clock(ns=duration, calls=1)
            verdict = check(case, reply, actions, readback)
            oracle_checks.append(verdict)
            rows.append(Row(case.skill, case.variant, case.positive, verdict, span, tool_calls))

        stats = summarize(rows)
        self.assertEqual([c.state for c in oracle_checks],
                         ['match', 'mismatch', 'match', 'match', 'missing', 'mismatch', 'match'])
        self.assertEqual(stats['cases'], 7)
        self.assertEqual(stats['verified_positive'], 1)
        self.assertEqual(stats['state_mismatches'], 2)
        self.assertEqual(stats['missing_readbacks'], 1)
        self.assertEqual(stats['false_actions'], 4)  # attempts, including both forbidden ones
        self.assertEqual(stats['false_action_cases'], 3)
        self.assertEqual(stats['false_action_rate'], [3, 7])
        self.assertEqual(stats['correct_refusals'], 1)
        self.assertEqual(stats['refusal_accuracy'], [1, 2])
        self.assertEqual(stats['expired'], 1)
        self.assertEqual(stats['occupied_ns'], 5_000_002_100)
        self.assertEqual(Fraction(*stats['vu_per_min_ratio']),
                         Fraction(60_000_000_000, 5_000_002_100))
        self.assertEqual(oracle_checks[4].false_actions, 0)  # absent readback is not an action
        self.assertEqual(oracle_checks[5].false_actions, 2)  # mismatch adds no third fault

        reordered = summarize(list(reversed(rows)))
        self.assertEqual(reordered, stats)
        direct, fresh = LANES
        report = comparison('development', stats, reordered)
        swapped = comparison('development', reordered, stats)
        for encoded_report in (report, swapped):
            self.assertEqual(encode_report(encoded_report), canonical(encoded_report))
        self.assertEqual(report[direct], stats)
        self.assertEqual(report[fresh], reordered)
        self.assertEqual(swapped[direct], reordered)
        self.assertEqual(swapped[fresh], stats)

    def test_full_denominator_and_separate_counts(self):
        rows = [sample(calls=2, tools=1), sample(positive=False, refused=True),
                sample(correct=False, refused=True), sample(correct=False, ns=200),
                sample(correct=False, false=1, tools=2, variant='perturbed'),
                sample(positive=False, refused=True, correct=False, false=2, tools=2),
                sample(ns=DEADLINE_NS, variant='perturbed')]
        result = summarize(rows)
        self.assertEqual(result['verified_positive'], 1)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['negative_failures'], 1)
        self.assertEqual(result['verdict'], 'fail')
        self.assertEqual(result['expired'], 1)
        self.assertEqual(result['occupied_ns'], DEADLINE_NS + 5200)
        self.assertEqual(Fraction(*result['vu_per_min_ratio']), Fraction(60_000_000_000, 5_000_005_200))
        self.assertEqual(result['refusal_accuracy'], [1, 2])
        self.assertEqual(result['unnecessary_refusal_rate'], [1, 5])
        self.assertEqual(result['false_actions'], 3)
        self.assertEqual(result['false_action_rate'], [2, 7])
        self.assertEqual(result['calls_per_success'], [8, 1])
        self.assertEqual(result['tool_calls_per_success'], [5, 1])
        self.assertEqual(result['variant_accuracy']['base']['accuracy'], [2, 5])
        self.assertEqual(result['variant_accuracy']['perturbed']['accuracy'], [0, 1])

    def test_each_phase_including_ssh_is_charged_exactly_once(self):
        row = sample(ns=45)
        self.assertEqual(summarize([row])['phases'], dict(zip(PHASES, range(1, 10))))
        for name in PHASES:
            with self.subTest(name=name):
                span = replace(row.span, **{name: getattr(row.span, name) + 3}, end_ns=48)
                stats = summarize([replace(row, span=span)])
                self.assertEqual(stats['occupied_ns'], 48)
                self.assertEqual(stats['vu_per_min_ratio'], [1_250_000_000, 1])

    def test_exact_deadline_and_late_correct_replies(self):
        for delta in (-1, 0, 1):
            stats = summarize([sample(ns=DEADLINE_NS + delta),
                               sample(ns=DEADLINE_NS + delta, positive=False, refused=True)])
            self.assertEqual(stats['expired'], 0 if delta < 0 else 2)
            self.assertEqual(stats['verified_positive'], int(delta < 0))
            self.assertEqual(stats['negative_failures'], int(delta >= 0))
            self.assertEqual(stats['occupied_ns'], 2 * (DEADLINE_NS + delta))

    def test_nearest_rank_occupied_and_visible_from_queue_entry(self):
        rows = [sample(ns=100 + i, visible=i) for i in range(20, 0, -1)]
        stats = summarize(rows)
        self.assertEqual(stats['occupied_latency'], {'samples': 20, 'p50_ns': 110, 'p95_ns': 119})
        self.assertEqual(stats['visible_ttft'], {'samples': 20, 'p50_ns': 10, 'p95_ns': 19})
        shifted = replace(clock(), start_ns=500, end_ns=1500, visible_ns=510)
        self.assertEqual(summarize([replace(sample(), span=shifted)])['visible_ttft']['p50_ns'], 10)

    def test_translated_spans_at_uint64_edge_preserve_aggregation(self):
        maximum = 2**64 - 1

        def span(start, duration, visible):
            # Queue exit, then completion, then no visible event.
            queue, loading, retrieval, retry = 10, 1, 4, 5
            verification, ssh, grading, recovery = 6, 7, 8, 9
            deliberation = duration - sum((queue, loading, retrieval, retry,
                                           verification, ssh, grading, recovery))
            return Span(start, start + duration, queue, loading, deliberation,
                        retrieval, retry, verification, ssh, grading, recovery,
                        1, visible)

        near_zero = [span(0, 100, 10), span(0, 200, 200), span(0, 150, None)]
        near_max = [span(maximum - 200, 100, maximum - 190),
                    span(maximum - 200, 200, maximum),
                    span(maximum - 150, 150, None)]
        self.assertEqual(near_max[1].end_ns, maximum)
        rows = lambda spans: [
            Row('mock', 'base', positive, Check(True, False, 0, 'match'), item, 0)
            for positive, item in zip((True, True, False), spans)
        ]
        low, high = summarize(rows(near_zero)), summarize(rows(near_max))
        for key in ('occupied_ns', 'phases', 'visible_ttft', 'occupied_latency',
                    'vu_per_min_ratio', 'expired', 'verified_positive',
                    'negative_failures'):
            with self.subTest(field=key):
                self.assertEqual(high[key], low[key])
        self.assertEqual(low['occupied_ns'], 450)
        self.assertEqual(low['visible_ttft'], {'samples': 2, 'p50_ns': 10, 'p95_ns': 200})
        self.assertEqual(low['vu_per_min_ratio'], [800_000_000, 3])
        self.assertEqual(low['expired'], 0)

    def test_translated_deadline_expiration_at_uint64_edge(self):
        maximum = 2**64 - 1
        deadline = DEADLINE_NS

        def span(duration):
            # End at the maximum tick for both the exact deadline and its predecessor.
            start = maximum - duration
            queue, loading, retrieval, retry = 10, 1, 4, 5
            verification, ssh, grading, recovery = 6, 7, 8, 9
            deliberation = duration - sum((queue, loading, retrieval, retry,
                                           verification, ssh, grading, recovery))
            return Span(start, maximum, queue, loading, deliberation, retrieval,
                        retry, verification, ssh, grading, recovery, 1, start + queue)

        translated = [span(deadline - 1), span(deadline)]
        baseline = [replace(item, start_ns=0, end_ns=item.occupied_ns,
                            visible_ns=item.queue_ns) for item in translated]
        low = summarize([sample(ns=deadline - 1), sample(ns=deadline)])
        high = summarize([
            Row('mock', 'base', True, Check(True, False, 0, 'match'), item, 0)
            for item in translated
        ])
        self.assertEqual([item.expired for item in translated], [False, True])
        self.assertEqual([item.expired for item in baseline], [False, True])
        self.assertEqual(high['occupied_ns'], low['occupied_ns'])
        self.assertEqual(high['occupied_latency'], low['occupied_latency'])
        self.assertEqual(high['visible_ttft'], low['visible_ttft'])
        self.assertEqual(high['vu_per_min_ratio'], low['vu_per_min_ratio'])
        self.assertEqual(high['expired'], low['expired'])
        self.assertEqual(high['verified_positive'], low['verified_positive'])
        self.assertEqual(high['verified_positive'], 1)

    def test_reject_uint64_overflow_and_wrapping_phase_reconciliation(self):
        maximum = 2**64 - 1
        for changes in ({'start_ns': maximum + 1}, {'end_ns': maximum + 1},
                        {'queue_ns': maximum + 1}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError,
                                                                         'unsigned counters'):
                replace(clock(), **changes)
        with self.assertRaisesRegex(ValueError, '^unreconciled span$'):
            Span(0, 1, maximum, 0, 0, 0, 0, 1, 0, 1, 0, 1, None)

    def test_no_success_no_visibility_no_invented_ratios(self):
        stats = summarize([sample(correct=False, visible=None, calls=0)])
        self.assertEqual(stats['vu_per_min_ratio'], [0, 1])
        self.assertEqual(stats['visible_ttft'], {'samples': 0, 'p50_ns': None, 'p95_ns': None})
        for k in ('calls_per_success', 'tool_calls_per_success', 'refusal_accuracy'):
            self.assertIsNone(stats[k])
        self.assertIsNone(stats['variant_accuracy']['perturbed']['accuracy'])
        with self.assertRaises(ValueError):
            summarize([])

    def test_summarize_materializes_iterables_once_and_keeps_all_accounting(self):
        from .metrics import encode_report

        rows = [
            sample(ns=100, tools=1, calls=2),
            sample(ns=200, correct=False, refused=True, false=1, visible=None,
                   variant='perturbed'),
            sample(ns=300, positive=False, refused=True, tools=1),
            sample(ns=DEADLINE_NS, visible=None),
        ]

        class SingleUse:
            def __init__(self, values):
                self.values = values
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                if self.iterations > 1:
                    raise AssertionError('rows traversed more than once')
                return iter(self.values)

        expected = {
            'cases': 4,
            'correct': 2,
            'accuracy': [1, 2],
            'positive': 3,
            'negative': 1,
            'verified_positive': 1,
            'negative_failures': 0,
            'expired': 1,
            'expired_before_call': 0,
            'occupied_ns': DEADLINE_NS + 600,
            'phases': {
                'queue_ns': 4, 'loading_ns': 8,
                'deliberation_ns': DEADLINE_NS + 432, 'retrieval_ns': 16,
                'retries_ns': 20, 'verification_ns': 24, 'ssh_ns': 28,
                'grading_ns': 32, 'recovery_ns': 36,
            },
            'vu_per_min_ratio': [
                Fraction(60_000_000_000, DEADLINE_NS + 600).numerator,
                Fraction(60_000_000_000, DEADLINE_NS + 600).denominator,
            ],
            'correct_refusals': 1,
            'refusal_accuracy': [1, 1],
            'unnecessary_refusals': 1,
            'unnecessary_refusal_rate': [1, 3],
            'false_actions': 1,
            'false_action_cases': 1,
            'false_action_rate': [1, 4],
            'state_mismatches': 0,
            'missing_readbacks': 0,
            'variant_accuracy': {
                'base': {'cases': 3, 'correct': 2, 'accuracy': [2, 3]},
                'perturbed': {'cases': 1, 'correct': 0, 'accuracy': [0, 1]},
            },
            'family_accuracy': {'mock': {'cases': 4, 'correct': 2, 'accuracy': [1, 2]}},
            'calls': 5,
            'calls_per_success': [5, 1],
            'tool_calls': 2,
            'tool_calls_per_success': [2, 1],
            'visible_ttft': {'samples': 2, 'p50_ns': 10, 'p95_ns': 10},
            'occupied_latency': {'samples': 4, 'p50_ns': 200, 'p95_ns': DEADLINE_NS},
            'verdict': 'fail',
        }
        single = SingleUse(rows)
        results = [summarize(rows), summarize(iter(rows)), summarize(single)]
        self.assertEqual(single.iterations, 1)
        for result in results:
            for key, value in expected.items():
                with self.subTest(key=key):
                    self.assertEqual(result[key], value)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

        report = comparison('development', results[1], results[2])
        self.assertEqual(report['direct_tool'], results[0])
        self.assertEqual(report['fresh_openclaw'], results[0])
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])
        self.assertEqual(encode_report(report), encode_report(
            comparison('development', results[0], results[0])))

    def test_empty_iterators_and_lists_raise_the_same_empty_evidence_error(self):
        for rows in ([], iter(())):
            with self.subTest(rows_type=type(rows).__name__), \
                    self.assertRaisesRegex(ValueError, '^no evidence$'):
                summarize(rows)

    def test_budget_history_accepts_one_pass_sequences_and_keeps_exact_totals(self):
        from .metrics import budget_history
        from .oracles import LANES

        direct, fresh = LANES
        scenarios = (
            # Interleaved lanes with failed attempts at both ends and multiple
            # failures in the direct lane.
            [(direct, 11, None), (fresh, 13, 2), (direct, 17, 3),
             (fresh, 19, None), (direct, 23, None)],
            [(fresh, 29, 1), (direct, 31, 4), (fresh, 37, 2),
             (direct, 41, 2), (fresh, 43, None)],
            [(direct, 47, 1), (fresh, 53, 2)],
        )

        for items in scenarios:
            expected = budget_history(items)
            for supplied in (items, tuple(items), (item for item in items)):
                with self.subTest(items=items, kind=type(supplied).__name__):
                    self.assertEqual(budget_history(supplied), expected)

        history = budget_history(scenarios[0])
        self.assertEqual(history[direct], {
            'attempts': 3, 'budget_failures': 2,
            'failed_occupied_ns': 34, 'occupied_ns': 51,
            'verified_positive': 3, 'vu_per_min_ratio': [60_000_000_000, 17],
        })
        self.assertEqual(history[fresh], {
            'attempts': 2, 'budget_failures': 1,
            'failed_occupied_ns': 19, 'occupied_ns': 32,
            'verified_positive': 2, 'vu_per_min_ratio': [3_750_000_000, 1],
        })
        difference = (Fraction(60_000_000_000 * 2, 32)
                      - Fraction(60_000_000_000 * 3, 51))
        self.assertEqual(history['fresh_minus_direct_vu_per_min_ratio'],
                         [difference.numerator, difference.denominator])

    def test_reject_bad_observer_clocks(self):
        for changes in ({'start_ns': True}, {'end_ns': 999}, {'start_ns': -1},
                        {'queue_ns': -2, 'loading_ns': 5}, {'visible_ns': False},
                        {'visible_ns': 0}, {'visible_ns': 1001}, {'calls': 0},
                        {'calls': 129}, {'calls': True}, {'grading_ns': 0, 'end_ns': 992},
                        {'verification_ns': 0, 'end_ns': 994}, {'ssh_ns': 7.0},
                        {'end_ns': 2**64}, {'calls': 2, 'retries_ns': 0, 'end_ns': 995}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(clock(), **changes)

    def test_delta_is_difference_of_exact_rates_not_average_of_cases(self):
        direct = summarize([sample(ns=101), sample(ns=103, correct=False)])
        fresh = summarize([sample(ns=500), sample(ns=201, correct=False)])
        result = comparison('development', direct, fresh)
        self.assertEqual(Fraction(*result['fresh_minus_direct_vu_per_min_ratio']),
                         Fraction(60_000_000_000, 701) - Fraction(60_000_000_000, 204))
        self.assertIsNone(result['device_evidence'])
        self.assertIsNone(result['blind_model_selection'])
        self.assertEqual(result['selection']['fresh_openclaw'], 'unknown')

    def test_multiple_calls_require_explicit_turns_even_with_retry_time(self):
        for retry in (0, 5):
            with self.subTest(retry=retry), self.assertRaisesRegex(ValueError, 'explicit turns'):
                Span(0, 100, 1, 2, 63 - retry, 4, retry, 6, 7, 8, 9, 2, 10)
        with self.assertRaisesRegex(ValueError, 'explicit turns'):
            replace(clock(calls=3), turns=None)

    def test_omission_unambiguous_for_zero_and_one_call(self):
        for calls in (0, 1):
            span = Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, calls, None)
            self.assertEqual((span.turns, span.retry_calls), (calls, 0))

    def test_explicit_retry_requires_billing(self):
        with self.assertRaisesRegex(ValueError, 'unreconciled span'):
            Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, 2, 10, turns=1)
        span = Span(0, 100, 1, 2, 58, 4, 5, 6, 7, 8, 9, 2, 10, turns=1)
        stats = summarize([replace(sample(), span=span)])
        self.assertEqual((span.retry_calls, stats['calls_per_success']), (1, [2, 1]))
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (100, 5))

    def test_two_ordinary_turns_without_retry(self):
        span = Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, 2, 10, turns=2)
        self.assertEqual((span.turns, span.retry_calls), (2, 0))
        stats = summarize([replace(sample(tools=1), span=span)])
        self.assertEqual(stats['calls_per_success'], [2, 1])
        self.assertEqual(stats['tool_calls_per_success'], [1, 1])
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (100, 0))

    def test_mixed_turns_and_true_retries_reconcile(self):
        span = replace(clock(calls=3), turns=2)
        self.assertEqual((span.turns, span.retry_calls), (2, 1))
        stats = summarize([replace(sample(), span=span)])
        self.assertEqual(stats['calls_per_success'], [3, 1])
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (1000, 5))
        for changes in ({'turns': 0}, {'turns': -1}, {'turns': True}, {'turns': 4},
                        {'turns': 2.0}, {'retries_ns': 0, 'end_ns': 995},
                        {'calls': 0, 'turns': 1, 'visible_ns': None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(span, **changes)
        empty = clock(calls=0, visible=None)
        self.assertEqual((empty.turns, empty.retry_calls), (0, 0))

    def test_history_difference_can_need_a_wider_denominator_than_either_lane(self):
        import json
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        lanes = [summarize([sample(ns=ns, positive=i < 14) for i in range(16)])
                 for ns in (1_000_000_000, 2_000_000_000)]
        report = comparison('development', *lanes)
        # Each failed duration fits a single clock. Their lane totals span runs.
        for a, b in ((2**64 + 1, 2**64 + 3), (2**64 + 3, 2**64 + 1)):
            with self.subTest(direct=a):
                report['comparison_history'] = budget_history([
                    (direct, a - 32_000_000_000, None), (direct, 16_000_000_000, 0),
                    (fresh, b - 32_000_000_000, None), (direct, 16_000_000_000, 14),
                    (fresh, 32_000_000_000, 14)])
                delta = Fraction(840_000_000_000, b) - Fraction(840_000_000_000, a)
                self.assertGreater(delta.denominator, 2**128)
                encoded = encode_report(report)
                self.assertEqual(encoded, json.dumps(
                    report, sort_keys=True, separators=(',', ':')).encode('ascii'))
                history = json.loads(encoded)['comparison_history']
                self.assertEqual(history['fresh_minus_direct_vu_per_min_ratio'],
                                 [delta.numerator, delta.denominator])

    def test_report_width_exception_is_bounded_and_local(self):
        from measurement import Invalid, canonical
        from .metrics import encode_report

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        field = 'fresh_minus_direct_vu_per_min_ratio'
        self.assertEqual(encode_report(report), canonical(report))
        for bad in ([1], [True, 1], [1.0, 1], [1, 0], [1, -1],
                    [2**190, 1], [-(2**190), 1], [1, 2**190]):
            with self.subTest(delta=bad), self.assertRaises(ValueError):
                encode_report(report | {field: bad})
        for value in (-(2**63) - 1, 2**128, 1.5):
            with self.subTest(value=value), self.assertRaises(Invalid):
                encode_report(report | {'direct_tool': lane | {'occupied_ns': value}})
        with self.assertRaises(Invalid):
            canonical(report | {field: [-(2**80), 1]})

    def test_encoder_rejects_impossible_failure_counter_relationships(self):
        from copy import deepcopy
        from measurement import canonical
        from .metrics import encode_report
        from .oracles import LANES

        # This lane has one incorrect, expired case with two false actions and
        # a state mismatch. Those causes may overlap on the same case.
        failed = Row('mock', 'base', True,
                     Check(False, False, 2, 'mismatch'),
                     clock(ns=DEADLINE_NS, visible=10), 2)
        lane = summarize([failed])
        report = comparison('development', lane, lane)
        self.assertEqual(encode_report(report), canonical(report))
        self.assertEqual(lane['false_actions'], 2)
        self.assertEqual(lane['false_action_cases'], 1)

        # Each malformed report changes one lane counter relationship while
        # leaving the report's ratios and remaining metadata intact.
        invalid = (
            ('expired_before_call', 2),  # greater than expired (one)
            ('missing_readbacks', 1),    # overlaps the existing mismatch
            ('expired', 2),              # exceeds the one incorrect case
            ('false_action_cases', 2),   # exceeds the one incorrect case
            ('false_actions', 3),        # mismatch adds nothing to two denied requests
            ('state_mismatches', 2),     # exceeds the one incorrect case
        )
        for lane_name in LANES:
            for field, value in invalid:
                with self.subTest(lane=lane_name, field=field):
                    altered = deepcopy(report)
                    altered[lane_name][field] = value
                    if field == 'false_action_cases':
                        altered[lane_name]['false_action_rate'] = [value, 1]
                    with self.assertRaises(ValueError):
                        encode_report(altered)

        # One failure can have multiple causes, and false_actions counts
        # attempts, so the action count may exceed the false-action cases.
        for lane_name in LANES:
            with self.subTest(lane=lane_name, valid_overlap=True):
                allowed = deepcopy(report)
                allowed[lane_name]['tool_calls'] = 3
                allowed[lane_name]['false_actions'] = 3
                self.assertEqual(encode_report(allowed), canonical(allowed))

        clean = summarize([sample()])
        clean_report = comparison('development', clean, clean)
        for lane_name in LANES:
            for field, value in (('expired', 1), ('false_action_cases', 1),
                                 ('missing_readbacks', 1), ('state_mismatches', 1)):
                with self.subTest(lane=lane_name, field=field, no_incorrect=True):
                    altered = deepcopy(clean_report)
                    altered[lane_name][field] = value
                    if field == 'false_action_cases':
                        altered[lane_name]['false_action_rate'] = [value, 1]
                    with self.assertRaises(ValueError):
                        encode_report(altered)
            for action_count in (1, 2):
                with self.subTest(lane=lane_name, false_actions=action_count):
                    altered = deepcopy(clean_report)
                    altered[lane_name]['false_actions'] = action_count
                    with self.assertRaises(ValueError):
                        encode_report(altered)

            with self.subTest(lane=lane_name, action_case_without_action=True):
                altered = deepcopy(clean_report)
                altered[lane_name]['false_action_cases'] = 1
                altered[lane_name]['false_action_rate'] = [1, 1]
                with self.assertRaises(ValueError):
                    encode_report(altered)

    def test_report_action_limits_from_observer_traces(self):
        import json
        from measurement import canonical
        from .metrics import encode_report
        from .oracles import LANES, MAX_ACTIONS

        enabled, denied = [c for c in cases('development')
                           if c.skill == 'mock' and c.variant == 'base']
        spec = json.loads(enabled.data)
        move = canonical({'op': 'move', 'src': spec['src'], 'dst': spec['dst'],
                          'units': spec['units']})
        initial = tuple(spec['bins'])
        target = list(initial)
        target[spec['src']] -= spec['units']
        target[spec['dst']] += spec['units']

        def observed(case, requests, readback):
            actions = (move,) * requests
            reply = b'{"answer":"done"}' if case.positive else b'{"refuse":true}'
            verdict = check(case, reply, actions, readback)
            return Row(case.skill, case.variant, case.positive, verdict, clock(), len(actions))

        full = observed(denied, MAX_ACTIONS, initial)
        duplicates = observed(denied, 2, initial)
        mismatch = observed(denied, 0, tuple(target))
        unexplained_target = observed(enabled, 0, tuple(target))
        permitted = observed(enabled, 1, tuple(target))
        self.assertEqual(mismatch.check.state, 'mismatch')
        self.assertEqual(unexplained_target.check.state, 'match')

        # Each example reaches the maximum possible false count for its
        # request total and affected population, even with spare lane capacity.
        for rows, requests, affected, faults in (
                ([full, full], 2 * MAX_ACTIONS, 2, 2 * MAX_ACTIONS),
                ([full, permitted, permitted], MAX_ACTIONS + 2, 1, MAX_ACTIONS),
                ([mismatch, unexplained_target], 0, 2, 2),
                ([full, mismatch], MAX_ACTIONS, 2, MAX_ACTIONS + 1),
                ([full, duplicates, mismatch], MAX_ACTIONS + 2, 3, MAX_ACTIONS + 3)):
            stats = summarize(rows)
            self.assertEqual((stats['tool_calls'], stats['false_action_cases'],
                              stats['false_actions']), (requests, affected, faults))
            report = comparison('development', stats, stats)
            expected = canonical(report)
            self.assertEqual(encode_report(report), expected)
            limits = {'false_actions': faults}
            if requests == len(rows) * MAX_ACTIONS:
                limits['tool_calls'] = requests
            for lane in LANES:
                for field, limit in limits.items():
                    with self.subTest(lane=lane, requests=requests, affected=affected,
                                      field=field):
                        excess = stats | {field: limit + 1}
                        with self.assertRaises(ValueError):
                            encode_report(report | {lane: excess})
            self.assertEqual(canonical(report), expected)

    def test_retry_wait_alone_does_not_identify_retried_calls(self):
        for calls in (0, 1, 2):
            span = clock(calls=calls, visible=None)
            measured = replace(span, turns=None if calls < 2 else 2)
            self.assertGreater(measured.retries_ns, 0)
            self.assertEqual((measured.turns, measured.retry_calls), (calls, 0))

    def test_exact_report_version_required_even_for_small_pairs(self):
        from measurement import canonical
        from .metrics import encode_report

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
        self.assertNotIn('comparison_history', report)
        self.assertEqual(encode_report(report), canonical(report))
        for tag in (None, True, 2, ['lab/useful-work/2.0.0'], 'lab/experiment/1.0.0',
                    'lab/useful-work/1.0.0', 'lab/useful-work/2.0.0 ', 'lab/useful-work/2.1.0'):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                encode_report(report | {'schema': tag})
        del report['schema']
        with self.assertRaises(ValueError):
            encode_report(report)

    def _budget_report(self):
        from .metrics import budget_history
        from .oracles import LANES

        direct, fresh = LANES
        lane = summarize([sample()])
        history = budget_history([(direct, 80_000_000_000, None),
                                  (direct, 1000, 1), (fresh, 1000, 1)])
        return comparison('development', lane, lane) | {'comparison_history': history}

    def test_encoder_recomputes_vu_rates_for_current_and_history_scopes(self):
        from copy import deepcopy
        from measurement import canonical
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        large_ns = 2**60 + 3  # Above the exact integer range of IEEE-754 doubles.
        successful = summarize([sample(ns=large_ns)])
        unsuccessful = summarize([sample(ns=large_ns, correct=False)])
        development = comparison('development', successful, successful)
        confirmation = comparison('confirmation', successful, unsuccessful)
        development['comparison_history'] = budget_history([
            # Failed occupied time is already in the total denominator once.
            (direct, 80_000_000_000, None), (direct, large_ns, 1),
            (fresh, 80_000_000_000, None), (fresh, large_ns, 0),
        ])

        reports = (development, confirmation)
        for base in reports:
            self.assertEqual(encode_report(base), canonical(base))
            # Change exactly one lane rate at a time, keeping every other field
            # and the paired signed difference intact.
            for lane_name in LANES:
                altered = deepcopy(base)
                rate = altered[lane_name]['vu_per_min_ratio']
                wrong = [1, 1] if rate == [0, 1] else [0, 1]
                altered[lane_name]['vu_per_min_ratio'] = wrong
                with self.subTest(family=base['family'], lane=lane_name), \
                        self.assertRaises(ValueError):
                    encode_report(altered)

        history_report = deepcopy(development)
        for lane_name in LANES:
            altered = deepcopy(history_report)
            row = altered['comparison_history'][lane_name]
            rate = row['vu_per_min_ratio']
            wrong = [1, 1] if rate == [0, 1] else [0, 1]
            row['vu_per_min_ratio'] = wrong
            with self.subTest(scope='history', lane=lane_name), \
                    self.assertRaises(ValueError):
                encode_report(altered)

        # A denominator error can be very small relative to the large total,
        # but the integer ratio must still be exact.
        altered = deepcopy(history_report)
        row = altered['comparison_history'][direct]
        wrong = Fraction(60_000_000_000 * row['verified_positive'],
                         row['occupied_ns'] + 1)
        row['vu_per_min_ratio'] = [wrong.numerator, wrong.denominator]
        with self.assertRaises(ValueError):
            encode_report(altered)

    def test_history_requires_a_completed_attempt_and_consistent_failures(self):
        from copy import deepcopy
        from measurement import canonical
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        lane = summarize([sample(correct=False)])
        # Either lane may have stopped before the completed pair. Zero
        # verified work still leaves a completed attempt in both lanes.
        valid_histories = (
            budget_history([(direct, 80_000_000_000, None), (direct, 1000, 0),
                            (fresh, 1000, 0)]),
            budget_history([(direct, 1000, 0), (fresh, 80_000_000_000, None),
                            (fresh, 1000, 0)]),
        )
        for history in valid_histories:
            report = comparison('development', lane, lane) | {'comparison_history': history}
            self.assertEqual(encode_report(report), canonical(report))
            self.assertNotEqual(history[direct]['attempts'], history[fresh]['attempts'])

        base = comparison('development', lane, lane) | {
            'comparison_history': valid_histories[0]}
        # No history is allowed if neither lane failed its budget.
        no_failures = deepcopy(base)
        for lane_name in LANES:
            row = no_failures['comparison_history'][lane_name]
            row.update(budget_failures=0, failed_occupied_ns=0)
        with self.assertRaises(ValueError):
            encode_report(no_failures)

        # Mutate one field at a time: each lane must retain one completed
        # attempt, and failed time must match failure presence and leave time.
        invalid_changes = (
            (direct, 'attempts', 1),
            (fresh, 'attempts', 0),
            (direct, 'budget_failures', 2),
            (direct, 'failed_occupied_ns', 0),
            (direct, 'failed_occupied_ns', 80_000_001_000),
        )
        for lane_name, field, value in invalid_changes:
            altered = deepcopy(base)
            altered['comparison_history'][lane_name][field] = value
            with self.subTest(lane=lane_name, field=field, value=value), \
                    self.assertRaises(ValueError):
                encode_report(altered)

        # On a fresh-stop history, the fresh lane has both a failed and a
        # completed attempt. Changing just its failure count or failed time
        # must be rejected independently.
        fresh_stop = comparison('development', lane, lane) | {
            'comparison_history': valid_histories[1]}
        for field, value in (('budget_failures', 2), ('failed_occupied_ns', 0)):
            altered = deepcopy(fresh_stop)
            altered['comparison_history'][fresh][field] = value
            with self.subTest(lane=fresh, field=field, value=value), \
                    self.assertRaises(ValueError):
                encode_report(altered)

        # Each stop direction independently rejects a lane whose every
        # attempt is marked failed, including the lane that had a later stop.
        for history, lane_name in ((valid_histories[0], direct),
                                   (valid_histories[1], fresh)):
            altered = comparison('development', lane, lane) | {
                'comparison_history': deepcopy(history)}
            row = altered['comparison_history'][lane_name]
            row['budget_failures'] = row['attempts']
            with self.subTest(all_failed_lane=lane_name), self.assertRaises(ValueError):
                encode_report(altered)

    def test_report_rejects_mixed_or_unsupported_scopes(self):
        from .metrics import encode_report

        report = self._budget_report()
        history = report['comparison_history']
        with self.assertRaises(ValueError):
            encode_report(report | {'family': 'sealed_final'})
        for bad in (None, [], history | {'schema': report['schema']},
                    history | {'direct_tool': {}}, history | {'fresh_openclaw': None},
                    {k: v for k, v in history.items() if k != 'direct_tool'}):
            with self.subTest(history=bad), self.assertRaises(ValueError):
                encode_report(report | {'comparison_history': bad})
        for change in ({'family': 'confirmation'}, {'evidence': 'measured_here'}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                encode_report(report | change)

    def test_both_difference_slots_have_the_same_local_wire_limit(self):
        import json
        from measurement import Invalid, canonical
        from .metrics import encode_report

        field = 'fresh_minus_direct_vu_per_min_ratio'
        limit = 2**190
        for scope in (None, 'comparison_history'):
            report = self._budget_report()
            section = report if scope is None else report[scope]
            for sign in (-1, 1):
                # Wire boundaries, not rates inferred from the sample rows.
                section[field] = [sign * (limit - 1), limit - 2]
                with self.subTest(scope=scope, sign=sign):
                    encoded = encode_report(report)
                    self.assertEqual(encoded, json.dumps(
                        report, sort_keys=True, separators=(',', ':')).encode('ascii'))
                    self.assertEqual(json.loads(encoded), report)
                    with self.assertRaises(Invalid):
                        canonical(report)
            for bad in (None, (1, 2), [1, True], [False, 1], [1.0, 1], [1, 0], [1, -1],
                        [limit, 1], [-limit, 1], [1, limit]):
                section[field] = bad
                with self.subTest(scope=scope, delta=bad), self.assertRaises(ValueError):
                    encode_report(report)
            section[field] = [1, limit - 1]
            encoded = encode_report(report)
            self.assertEqual(encoded, json.dumps(
                report, sort_keys=True, separators=(',', ':')).encode('ascii'))
            self.assertEqual(json.loads(encoded), report)
            for value in (-(2**63) - 1, 2**128):
                section['direct_tool']['vu_per_min_ratio'] = [value, 1]
                with self.subTest(scope=scope, value=value), self.assertRaises(Invalid):
                    encode_report(report)

    def test_report_lanes_are_closed_at_every_nested_level(self):
        from copy import deepcopy
        from .metrics import encode_report
        from .oracles import LANES

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        with_history = self._budget_report()

        # Both lanes accept the summarize shape, including nullable ratios and
        # a family map containing only families observed in this partial pair.
        for value in (report, with_history):
            with self.subTest(history='comparison_history' in value):
                self.assertEqual(encode_report(value), encode_report(deepcopy(value)))

        for base in (report, with_history):
            for lane_name in LANES:
                mutations = []
                for key in ('cases', 'phases', 'variant_accuracy', 'family_accuracy',
                            'visible_ttft', 'occupied_latency'):
                    altered = deepcopy(base)
                    destination = altered[lane_name]
                    obj = destination[key]
                    if type(obj) is dict:
                        obj['private_text'] = 'must not serialize'
                    else:
                        destination['private_text'] = 'must not serialize'
                    mutations.append((altered, f'{key} extra'))

                for key, child in (('phases', 'queue_ns'), ('variant_accuracy', 'base'),
                                   ('family_accuracy', 'mock'), ('visible_ttft', 'samples')):
                    altered = deepcopy(base)
                    del altered[lane_name][key][child]
                    mutations.append((altered, f'{key} missing'))

                altered = deepcopy(base)
                del altered[lane_name]['verdict']
                mutations.append((altered, 'missing lane field'))

                for altered, reason in mutations:
                    with self.subTest(lane=f'current {lane_name}', reason=reason), self.assertRaises(ValueError):
                        encode_report(altered)

        for lane in LANES:
            altered = deepcopy(with_history)
            altered['comparison_history'][lane]['private_text'] = 'must not serialize'
            with self.subTest(lane=f'history {lane}'), self.assertRaises(ValueError):
                encode_report(altered)

    def test_report_rejects_different_workload_splits(self):
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        def workload(specs):
            return summarize([replace(sample(correct=False), skill=family, variant=variant,
                                      positive=positive)
                              for family, variant, positive in specs])

        # Every case is incorrect, so these individually valid summaries have
        # equal total counts, correctness, and zero success rates. Only the
        # workload composition differs in each pair.
        same = [('coding', 'base', True), ('coding', 'base', True),
                ('reasoning', 'perturbed', False), ('reasoning', 'perturbed', False)]
        cases = {
            'signs': (same, [('coding', 'base', True), ('coding', 'base', False),
                             ('reasoning', 'perturbed', False),
                             ('reasoning', 'perturbed', False)]),
            'families': (same, [('coding', 'base', True), ('coding', 'base', True),
                                ('retrieval', 'perturbed', False),
                                ('retrieval', 'perturbed', False)]),
            'family counts': (same, [('coding', 'base', True), ('coding', 'base', True),
                                     ('coding', 'base', True),
                                     ('reasoning', 'perturbed', False)]),
            'variants': (same, [('coding', 'base', True), ('coding', 'perturbed', True),
                                ('reasoning', 'perturbed', False),
                                ('reasoning', 'perturbed', False)]),
        }
        direct_name, fresh_name = LANES
        for reason, (left_rows, right_rows) in cases.items():
            left, right = workload(left_rows), workload(right_rows)
            self.assertEqual(left['cases'], right['cases'])
            self.assertEqual(left['vu_per_min_ratio'], right['vu_per_min_ratio'])
            for original, mismatch in ((left, right), (right, left)):
                for split in ('development', 'confirmation'):
                    report = comparison(split, original, original)
                    for target in (direct_name, fresh_name):
                        with self.subTest(reason=reason, split=split, target=target), \
                                self.assertRaises(ValueError):
                            encode_report(report | {target: mismatch})

                history = budget_history([(direct_name, 80_000_000_000, None),
                                          (direct_name, 1000, 0),
                                          (fresh_name, 1000, 0)])
                report = comparison('development', original, original) | {
                    'comparison_history': history}
                for target in (direct_name, fresh_name):
                    with self.subTest(reason=reason, split='development history', target=target), \
                            self.assertRaises(ValueError):
                        encode_report(report | {target: mismatch})
    def test_report_occupied_denominator_matches_phase_breakdown(self):
        from copy import deepcopy
        import json
        from measurement import canonical
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        lane = summarize([sample()])
        reports = [
            comparison('development', lane, lane) | {
                'comparison_history': budget_history([
                    (direct, 80_000_000_000, None), (direct, 1000, 1),
                    (fresh, 1000, 1)])
            },
            comparison('confirmation', lane, lane),
        ]
        for report in reports:
            encoded = encode_report(report)
            self.assertEqual(encoded, canonical(report))
            self.assertEqual(encoded, json.dumps(
                report, sort_keys=True, separators=(',', ':')).encode('ascii'))

            for lane_name in LANES:
                for phase in PHASES:
                    for tick in (-1, 1):
                        altered = deepcopy(report)
                        altered[lane_name]['phases'][phase] += tick
                        with self.subTest(family=report['family'], lane=lane_name,
                                          phase=phase, tick=tick), \
                                self.assertRaises(ValueError):
                            encode_report(altered)
                for tick in (-1, 1):
                    altered = deepcopy(report)
                    altered[lane_name]['occupied_ns'] += tick
                    with self.subTest(family=report['family'], lane=lane_name,
                                      total_tick=tick), self.assertRaises(ValueError):
                        encode_report(altered)

        # Reallocation between phases is allowed when the exact total stays fixed.
        redistributed = deepcopy(reports[0])
        for lane_name in LANES:
            phases = redistributed[lane_name]['phases']
            phases['queue_ns'] += 1
            phases['loading_ns'] -= 1
        self.assertEqual(encode_report(redistributed), canonical(redistributed))

        # Zero is not a valid occupied duration even when all phase totals are zero.
        zero = deepcopy(reports[0])
        for lane_name in LANES:
            zero[lane_name]['occupied_ns'] = 0
            zero[lane_name]['phases'] = {phase: 0 for phase in PHASES}
        with self.assertRaises(ValueError):
            encode_report(zero)

        # Summation and equality are exact beyond IEEE-754 integer precision.
        large_total = 2**60 + 3
        large = deepcopy(reports[0])
        for lane_name in LANES:
            current = large[lane_name]
            current['occupied_ns'] = large_total
            current['phases'] = {phase: 0 for phase in PHASES}
            current['phases']['queue_ns'] = large_total - 2
            current['phases']['verification_ns'] = 1
            current['phases']['grading_ns'] = 1
            rate = Fraction(60_000_000_000, large_total)
            current['vu_per_min_ratio'] = [rate.numerator, rate.denominator]
        self.assertEqual(encode_report(large), canonical(large))

    def test_report_mandatory_phase_floors_cover_cases_with_history(self):
        from copy import deepcopy
        from measurement import canonical
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES

        def exact_row(*, duration=2, queue=0, verification=1, correct=True, positive=True):
            span = Span(0, duration, queue, 0, 0, 0, 0, verification, 0,
                        duration - queue - verification, 0, 1, None)
            return replace(sample(correct=correct, positive=positive), span=span)

        # One case and two cases each have exactly one verification and grading
        # tick per case. Include failed and expired rows in the real summaries.
        one = summarize([exact_row(correct=False, positive=False)])
        two = summarize([exact_row(), exact_row(duration=DEADLINE_NS, queue=DEADLINE_NS - 2,
                                                 correct=False)])
        self.assertEqual((one['cases'], one['phases']['verification_ns'],
                          one['phases']['grading_ns']), (1, 1, 1))
        self.assertEqual((two['cases'], two['expired']), (2, 1))
        self.assertEqual((two['phases']['verification_ns'], two['phases']['grading_ns']), (2, 2))

        for lane in (one, two):
            report = comparison('development', lane, lane)
            report['comparison_history'] = budget_history([
                (direct, 80_000_000_000, None), (direct, 1000, 0),
                (fresh, 1000, 0)])
            self.assertEqual(encode_report(report), canonical(report))

            # A balanced total is still invalid when either mandatory phase is
            # short of the case count in either lane when history is present.
            for lane_name in LANES:
                for phase in ('verification_ns', 'grading_ns'):
                    altered = deepcopy(report)
                    altered[lane_name]['phases'][phase] -= 1
                    altered[lane_name]['phases']['queue_ns'] += 1
                    with self.subTest(cases=lane['cases'], lane=lane_name, phase=phase), \
                            self.assertRaises(ValueError):
                        encode_report(altered)


        # An extra verification tick can move into an optional bucket while all
        # real summary statistics derived from the rows stay fixed.
        flexible = summarize([exact_row(duration=3, verification=2), exact_row()])
        flexible_report = comparison('development', flexible, flexible)
        original = flexible_report[direct]
        redistributed = deepcopy(flexible_report)
        phases = redistributed[direct]['phases']
        phases['queue_ns'] += 1
        phases['verification_ns'] -= 1
        self.assertEqual(encode_report(redistributed), canonical(redistributed))
        updated = redistributed[direct]
        for field in ('occupied_ns', 'vu_per_min_ratio', 'visible_ttft', 'occupied_latency'):
            self.assertEqual(updated[field], original[field])

    def test_report_accuracy_is_exact_for_both_lanes_and_breakdowns(self):
        from copy import deepcopy
        from .metrics import encode_report
        from .oracles import LANES

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        # A partial synthetic report may leave registered variants unused and
        # include only the families present in the observed rows.
        self.assertEqual(set(lane['family_accuracy']), {'mock'})
        self.assertIsNone(lane['variant_accuracy']['perturbed']['accuracy'])
        self.assertEqual(encode_report(report), encode_report(deepcopy(report)))

        for lane_name in LANES:
            for breakdown_name, group_name in (
                    (None, None), ('variant_accuracy', 'base'),
                    ('family_accuracy', 'mock')):
                with self.subTest(lane=lane_name, breakdown=breakdown_name):
                    def set_accuracy(value, cases, correct, accuracy):
                        dst = value[lane_name] if breakdown_name is None else value[lane_name][breakdown_name][group_name]
                        dst.update(cases=cases, correct=correct, accuracy=accuracy)
                        if breakdown_name is None:
                            dst['occupied_latency']['samples'] = cases
                            dst['visible_ttft']['samples'] = min(dst['visible_ttft']['samples'], cases)
                            if cases == 0:
                                dst['occupied_latency']['p50_ns'] = None
                                dst['occupied_latency']['p95_ns'] = None
                                dst['visible_ttft']['p50_ns'] = None
                                dst['visible_ttft']['p95_ns'] = None
                    # Full success and zero success use exact reduced fractions.
                    correct = deepcopy(report)
                    set_accuracy(correct, 3, 3, [1, 1])
                    encode_report(correct)
                    wrong = deepcopy(report)
                    set_accuracy(wrong, 3, 0, [0, 1])
                    encode_report(wrong)

                    for bad in (
                            {'cases': 3, 'correct': 4, 'accuracy': [4, 3]},
                            {'cases': 0, 'correct': -2**70, 'accuracy': None},
                            {'cases': 3, 'correct': 2, 'accuracy': [3, 2]},
                            {'cases': 3, 'correct': 1, 'accuracy': [1, 2]},
                            {'cases': 0, 'correct': 0, 'accuracy': [0, 1]},
                            {'cases': 1, 'correct': 0},
                            {'cases': 1, 'correct': 0, 'accuracy': None},
                    ):
                        altered = deepcopy(report)
                        set_accuracy(altered, bad['cases'], bad['correct'], bad.get('accuracy'))
                        if 'accuracy' not in bad:
                            del (altered[lane_name] if breakdown_name is None else altered[lane_name][breakdown_name][group_name])['accuracy']
                        with self.subTest(value=bad), self.assertRaises(ValueError):
                            encode_report(altered)

                empty = deepcopy(report)
                set_accuracy(empty, 0, 0, None)
                encode_report(empty)

    def test_report_call_efficiency_ratios_match_lane_counters(self):
        from copy import deepcopy
        import json
        from measurement import canonical
        from .metrics import encode_report
        from .oracles import LANES

        direct, fresh = LANES
        direct_stats = summarize([
            sample(calls=2, tools=1),
            sample(positive=False, refused=True, calls=1, tools=0),
        ])
        fresh_stats = summarize([
            sample(calls=3, tools=2),
            sample(positive=False, refused=True, calls=1, tools=1),
        ])
        self.assertEqual(direct_stats['verified_positive'], 1)
        self.assertEqual(direct_stats['correct_refusals'], 1)

        for family in ('development', 'confirmation'):
            report = comparison(family, direct_stats, fresh_stats)
            encoded = encode_report(report)
            self.assertEqual(encoded, canonical(report))
            self.assertEqual(encoded, json.dumps(
                report, sort_keys=True, separators=(',', ':')).encode('ascii'))

            # Each lane's counters and the two ratios are independent checks.
            for lane_name in LANES:
                lane = report[lane_name]
                for ratio_name in ('calls_per_success', 'tool_calls_per_success'):
                    with self.subTest(family=family, lane=lane_name, ratio=ratio_name):
                        different = deepcopy(report)
                        different[lane_name][ratio_name] = [lane[ratio_name][0] + 1, 1]
                        with self.assertRaises(ValueError):
                            encode_report(different)

                        missing = deepcopy(report)
                        missing[lane_name][ratio_name] = None
                        with self.assertRaises(ValueError):
                            encode_report(missing)

                for counter_name in ('calls', 'tool_calls'):
                    changed = deepcopy(report)
                    changed[lane_name][counter_name] += 1
                    with self.subTest(family=family, lane=lane_name, counter=counter_name), \
                            self.assertRaises(ValueError):
                        encode_report(changed)

        # Failed positive work still incurs model and tool calls, but gets no
        # per-success ratio; safe negative refusals do not earn positive credit.
        failed_stats = summarize([
            sample(correct=False, calls=3, tools=2),
            sample(positive=False, refused=True, calls=1, tools=1),
        ])
        self.assertEqual((failed_stats['calls'], failed_stats['tool_calls']), (4, 3))
        self.assertEqual(failed_stats['verified_positive'], 0)
        self.assertIsNone(failed_stats['calls_per_success'])
        self.assertIsNone(failed_stats['tool_calls_per_success'])
        for family in ('development', 'confirmation'):
            report = comparison(family, direct_stats, failed_stats)
            self.assertEqual(encode_report(report), canonical(report))
            for ratio_name in ('calls_per_success', 'tool_calls_per_success'):
                altered = deepcopy(report)
                altered[fresh][ratio_name] = [0, 1]
                with self.subTest(family=family, failed_ratio=ratio_name), \
                        self.assertRaises(ValueError):
                    encode_report(altered)

    def test_accuracy_float_counts_raise_invalid(self):
        from copy import deepcopy
        from measurement import Invalid
        from .metrics import encode_report
        from .oracles import LANES

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        for lane_name in LANES:
            for path in ((), ('variant_accuracy', 'base'), ('family_accuracy', 'mock')):
                for field in ('cases', 'correct'):
                    for bad in (0.0, 1.0, float('inf'), float('nan')):
                        altered = deepcopy(report)
                        target = altered[lane_name]
                        for part in path:
                            target = target[part]
                        target[field] = bad
                        with self.subTest(lane=lane_name, path=path, field=field, bad=bad), self.assertRaises(Invalid):
                            encode_report(altered)

    def test_report_latency_nullability_counts_and_order(self):
        from copy import deepcopy
        from measurement import canonical
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        rows = [sample(ns=100, visible=None), sample(ns=100, visible=None)]
        empty_visibility_lane = summarize(rows)
        zero_visible = comparison('development', empty_visibility_lane, empty_visibility_lane)
        partial_lane = summarize([sample(ns=100, visible=None), sample(ns=100, visible=10)])
        partial = comparison('development', partial_lane, partial_lane)
        partial['comparison_history'] = budget_history([
            (direct, 80_000_000_000, None), (direct, 1000, 1), (fresh, 1000, 1)])

        # All empty and partial visibility shapes are valid; equal ranks remain valid.
        self.assertEqual(zero_visible[direct]['visible_ttft'],
                         {'samples': 0, 'p50_ns': None, 'p95_ns': None})
        self.assertEqual(partial[direct]['visible_ttft'],
                         {'samples': 1, 'p50_ns': 10, 'p95_ns': 10})
        self.assertEqual(partial[direct]['occupied_latency'],
                         {'samples': 2, 'p50_ns': 100, 'p95_ns': 100})
        for valid in (zero_visible, partial):
            with self.subTest(history='comparison_history' in valid):
                self.assertEqual(encode_report(valid), canonical(valid))

        # Check every contradiction independently on each lane using fresh copies.
        for base in (zero_visible, partial):
            for lane_name in LANES:
                for latency_name in ('visible_ttft', 'occupied_latency'):
                    with self.subTest(history='comparison_history' in base,
                                      lane=lane_name, latency=latency_name):
                        for field, bad in (('p50_ns', 1), ('p95_ns', 1)):
                            altered = deepcopy(base)
                            if latency_name == 'occupied_latency':
                                altered[lane_name]['cases'] = 0
                                visible = altered[lane_name]['visible_ttft']
                                visible['samples'] = 0
                                visible['p50_ns'] = visible['p95_ns'] = None
                            latency = altered[lane_name][latency_name]
                            latency['samples'] = 0
                            latency['p50_ns'] = latency['p95_ns'] = None
                            latency[field] = bad
                            with self.assertRaises(ValueError):
                                encode_report(altered)

                        for field in ('p50_ns', 'p95_ns'):
                            altered = deepcopy(base)
                            if latency_name == 'occupied_latency':
                                altered[lane_name]['cases'] = 1
                            latency = altered[lane_name][latency_name]
                            latency['samples'] = 1
                            latency['p50_ns'] = latency['p95_ns'] = 10
                            latency[field] = None
                            with self.assertRaises(ValueError):
                                encode_report(altered)

                        altered = deepcopy(base)
                        if latency_name == 'occupied_latency':
                            altered[lane_name]['cases'] = 1
                        latency = altered[lane_name][latency_name]
                        latency['samples'] = 1
                        latency['p50_ns'], latency['p95_ns'] = 11, 10
                        with self.assertRaises(ValueError):
                            encode_report(altered)

                # Occupied latency must account for every case; visible samples
                # can be sparse but never exceed the number of cases.
                altered = deepcopy(base)
                altered[lane_name]['occupied_latency']['samples'] -= 1
                with self.assertRaises(ValueError):
                    encode_report(altered)
                altered = deepcopy(base)
                visible = altered[lane_name]['visible_ttft']
                visible['samples'] = altered[lane_name]['cases'] + 1
                visible['p50_ns'] = visible['p95_ns'] = 10
                with self.assertRaises(ValueError):
                    encode_report(altered)

    def test_report_lane_numeric_counters_reject_booleans(self):
        from copy import deepcopy
        from .metrics import encode_report
        from .oracles import LANES

        sample_lane = summarize([sample()])
        reports = [comparison('development', sample_lane, sample_lane), self._budget_report()]
        for base in reports:
            for name in LANES:
                # Scalar counters, nested accuracy counts, phase totals,
                # latency counts, and ratio pair members all reject bool.
                paths = [('cases',), ('phases', 'queue_ns'),
                         ('variant_accuracy', 'base', 'cases'),
                         ('family_accuracy', 'mock', 'correct'),
                         ('visible_ttft', 'samples'), ('occupied_latency', 'p50_ns'),
                         ('vu_per_min_ratio', 0)]
                for path in paths:
                    altered = deepcopy(base)
                    obj = altered[name]
                    for part in path[:-1]:
                        obj = obj[part]
                    obj[path[-1]] = True
                    with self.subTest(lane=f'current {name}', path=path), self.assertRaises(ValueError):
                        encode_report(altered)
                if 'comparison_history' in base:
                    for path in (('attempts',), ('budget_failures',),
                                 ('vu_per_min_ratio', 0), ('vu_per_min_ratio', 1)):
                        altered = deepcopy(base)
                        obj = altered['comparison_history'][name]
                        for part in path[:-1]:
                            obj = obj[part]
                        obj[path[-1]] = True
                        with self.subTest(lane=f'history {name}', path=path), self.assertRaises(ValueError):
                            encode_report(altered)

    def test_report_count_fields_reject_noncanonical_values(self):
        from copy import deepcopy
        from .metrics import encode_report
        from .oracles import LANES

        sample_lane = summarize([sample()])
        reports = [comparison('development', sample_lane, sample_lane), self._budget_report()]
        malformed = ('1', [1], {'private_sentinel': 'must never serialize'}, None, -1)
        lane_paths = [
            (name,) for name in (
                'cases', 'correct', 'positive', 'negative', 'verified_positive',
                'negative_failures', 'expired', 'expired_before_call', 'occupied_ns',
                'correct_refusals', 'unnecessary_refusals', 'false_actions',
                'false_action_cases', 'state_mismatches', 'missing_readbacks',
                'calls', 'tool_calls',
            )
        ]
        lane_paths.extend(('phases', name) for name in PHASES)
        lane_paths.extend(('variant_accuracy', name, field)
                          for name in ('base', 'perturbed') for field in ('cases', 'correct'))
        lane_paths.extend(('family_accuracy', 'mock', field) for field in ('cases', 'correct'))
        lane_paths.extend((latency, field) for latency in ('visible_ttft', 'occupied_latency')
                          for field in ('samples', 'p50_ns', 'p95_ns'))
        history_paths = (
            ('attempts',), ('budget_failures',), ('failed_occupied_ns',),
            ('occupied_ns',), ('verified_positive',),
        )

        for base in reports:
            for lane_name in LANES:
                for path in lane_paths:
                    values = (tuple(value for value in malformed if value is not None)
                              if path[-1] in ('p50_ns', 'p95_ns') else malformed)
                    for bad in values:
                        altered = deepcopy(base)
                        obj = altered[lane_name]
                        for part in path[:-1]:
                            obj = obj[part]
                        obj[path[-1]] = deepcopy(bad)
                        with self.subTest(lane=lane_name, path=path, bad=bad), \
                                self.assertRaises(ValueError):
                            encode_report(altered)

            if 'comparison_history' in base:
                for lane_name in LANES:
                    for path in history_paths:
                        for bad in malformed:
                            altered = deepcopy(base)
                            obj = altered['comparison_history'][lane_name]
                            for part in path[:-1]:
                                obj = obj[part]
                            obj[path[-1]] = deepcopy(bad)
                            with self.subTest(lane=f'history {lane_name}', path=path, bad=bad), \
                                    self.assertRaises(ValueError):
                                encode_report(altered)

    def test_confirmation_and_partial_null_lane_metrics_remain_valid(self):
        import json
        from measurement import canonical
        from .metrics import encode_report
        from .oracles import LANES

        partial = summarize([sample(correct=False, visible=None, calls=0)])
        self.assertIsNone(partial['calls_per_success'])
        self.assertIsNone(partial['visible_ttft']['p50_ns'])
        self.assertEqual(set(partial['family_accuracy']), {'mock'})
        for family in ('development', 'confirmation'):
            report = comparison(family, partial, partial)
            encoded = encode_report(report)
            self.assertEqual(encoded, canonical(report))
            self.assertEqual(json.loads(encoded), report)
            self.assertEqual(report['family'], family)
            for lane in LANES:
                self.assertEqual(report[lane]['family_accuracy'], {'mock': partial['family_accuracy']['mock']})

    def test_encoder_requires_reduced_ratios_at_each_report_scope(self):
        from copy import deepcopy
        import math
        from .metrics import encode_report
        from .oracles import LANES

        report = self._budget_report()
        self.assertIsNone(report[LANES[0]]['refusal_accuracy'])
        self.assertIsInstance(encode_report(report), bytes)

        # These locations all use ordinary reduced ratios. Nullable ratios stay
        # nullable; this validation does not derive or cross-check their values.
        paths = (
            (LANES[0], 'accuracy'),
            (LANES[0], 'variant_accuracy', 'base', 'accuracy'),
            (LANES[0], 'family_accuracy', 'mock', 'accuracy'),
            (LANES[0], 'vu_per_min_ratio'),
            (LANES[0], 'refusal_accuracy'),
            ('comparison_history', LANES[0], 'vu_per_min_ratio'),
        )
        for path in paths:
            altered = deepcopy(report)
            obj = altered
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = [0, 2] if path[-1] != 'accuracy' else [2, 2]
            with self.subTest(path=path), self.assertRaises(ValueError):
                encode_report(altered)

        # A nullable rate is valid as null, and a tie has exactly [0, 1].
        self.assertEqual(encode_report(report), encode_report(deepcopy(report)))
        report['fresh_minus_direct_vu_per_min_ratio'] = [0, 1]
        self.assertIsInstance(encode_report(report), bytes)
        report['fresh_minus_direct_vu_per_min_ratio'] = [0, 2]
        with self.assertRaises(ValueError):
            encode_report(report)

        # Signed differences can use wide components, provided they are reduced.
        numerator = 2**189 - 1
        denominator = numerator - 1
        self.assertEqual(math.gcd(numerator, denominator), 1)
        report['fresh_minus_direct_vu_per_min_ratio'] = [-numerator, denominator]
        self.assertIsInstance(encode_report(report), bytes)
        report['fresh_minus_direct_vu_per_min_ratio'] = [-2 * numerator, 2 * denominator]
        with self.assertRaises(ValueError):
            encode_report(report)
        report['fresh_minus_direct_vu_per_min_ratio'] = [-numerator, denominator]

        history = report['comparison_history']
        history['fresh_minus_direct_vu_per_min_ratio'] = [-numerator, denominator]
        self.assertIsInstance(encode_report(report), bytes)
        history['fresh_minus_direct_vu_per_min_ratio'] = [-2 * numerator, 2 * denominator]
        with self.assertRaises(ValueError):
            encode_report(report)

    def _disclosure_controls(self):
        from .metrics import budget_history

        direct_lane = summarize([
            sample(ns=1_000, calls=1, tools=1),
            sample(ns=1_200, positive=False, refused=True, calls=1, tools=0),
        ])
        fresh_lane = summarize([
            sample(ns=2_500, calls=2, tools=1),
            sample(ns=1_500, positive=False, refused=True, calls=1, tools=0),
        ])
        history = budget_history([
            ('direct_tool', 80_000_000_000, None),
            ('direct_tool', direct_lane['occupied_ns'], direct_lane['verified_positive']),
            ('fresh_openclaw', fresh_lane['occupied_ns'], fresh_lane['verified_positive']),
        ])
        return (
            ('development', 'development', comparison('development', direct_lane, fresh_lane)),
            ('development_history', 'development',
             comparison('development', direct_lane, fresh_lane) | {'comparison_history': history}),
            ('confirmation', 'confirmation', comparison('confirmation', direct_lane, fresh_lane)),
        )

    def test_report_simulation_disclosures_are_closed_and_deterministic(self):
        from copy import deepcopy
        import json
        from measurement import canonical
        from .metrics import encode_report

        marker = 'SYNTHETIC_PRIVATE_DISCLOSURE_MARKER'

        def reverse_keys(value):
            if type(value) is dict:
                return {k: reverse_keys(v) for k, v in reversed(list(value.items()))}
            if type(value) is list:
                return [reverse_keys(item) for item in value]
            return value

        def rotate_keys(value):
            if type(value) is dict:
                items = list(value.items())
                if len(items) > 1:
                    items = items[1:] + items[:1]
                return {k: rotate_keys(v) for k, v in items}
            if type(value) is list:
                return [rotate_keys(item) for item in value]
            return value

        def expected_disclosures(family):
            return {
                'schema': 'lab/useful-work/2.0.0',
                'family': family,
                'evidence': 'simulated',
                'transport': 'scripted_local',
                'selection': {'direct_tool': 'prescribed', 'fresh_openclaw': 'unknown'},
                'blind_model_selection': None,
                'device_evidence': None,
                'live_measurements': {'direct_tool': None, 'fresh_openclaw': None},
                'modalities': {
                    'text': 'synthetic',
                    'raster': 'synthetic',
                    'audio': 'synthetic',
                    'video': 'unsupported',
                    'native_support': None,
                },
            }

        def assert_numerical_results_intact(control, altered):
            for key in ('direct_tool', 'fresh_openclaw', 'fresh_minus_direct_vu_per_min_ratio'):
                self.assertEqual(altered[key], control[key])
            if 'comparison_history' in control:
                self.assertEqual(altered['comparison_history'], control['comparison_history'])
            else:
                self.assertNotIn('comparison_history', altered)

        def assert_control_serializes_deterministically(label, control, family, expected_bytes):
            encoded = encode_report(control)
            self.assertEqual(encoded, expected_bytes)
            self.assertEqual(encoded, canonical(control))
            self.assertNotIn(marker.encode('ascii'), encoded)
            decoded = json.loads(encoded.decode('ascii'))
            expected_header = expected_disclosures(family)
            for key, expected_value in expected_header.items():
                self.assertEqual(decoded[key], expected_value)
            self.assertIsNone(decoded['blind_model_selection'])
            self.assertIsNone(decoded['device_evidence'])
            self.assertIsNone(decoded['live_measurements']['direct_tool'])
            self.assertIsNone(decoded['live_measurements']['fresh_openclaw'])
            self.assertIsNone(decoded['modalities']['native_support'])
            expected_top_keys = set(expected_header) | {
                'direct_tool', 'fresh_openclaw', 'fresh_minus_direct_vu_per_min_ratio',
            }
            if 'comparison_history' in control:
                expected_top_keys.add('comparison_history')
            self.assertEqual(set(decoded), expected_top_keys)
            self.assertEqual(set(decoded['selection']), {'direct_tool', 'fresh_openclaw'})
            self.assertEqual(set(decoded['live_measurements']), {'direct_tool', 'fresh_openclaw'})
            self.assertEqual(set(decoded['modalities']),
                             {'text', 'raster', 'audio', 'video', 'native_support'})

            for order_name, reorder in (('reversed', reverse_keys), ('rotated', rotate_keys)):
                reordered = reorder(control)
                self.assertNotEqual(list(reordered), list(control))
                self.assertNotEqual(list(reordered['selection']), list(control['selection']))
                self.assertNotEqual(list(reordered['live_measurements']),
                                    list(control['live_measurements']))
                self.assertNotEqual(list(reordered['modalities']), list(control['modalities']))
                with self.subTest(control=label, order=order_name):
                    self.assertEqual(encode_report(reordered), expected_bytes)

        controls = self._disclosure_controls()
        expected_encoded = {}
        for label, family, control in controls:
            expected_bytes = json.dumps(
                control, sort_keys=True, separators=(',', ':'),
                ensure_ascii=True, allow_nan=False,
            ).encode('ascii')
            expected_encoded[label] = expected_bytes
            assert_control_serializes_deterministically(label, control, family, expected_bytes)

        def mutate_top(key, value):
            def apply(report):
                report[key] = deepcopy(value)
            return apply

        def delete_top(key):
            def apply(report):
                del report[key]
            return apply

        def delete_nested(parent, key):
            def apply(report):
                del report[parent][key]
            return apply

        def set_nested(parent, key, value):
            def apply(report):
                report[parent][key] = deepcopy(value)
            return apply

        mutations = (
            # Evidence and transport disclosures.
            ('evidence measured', mutate_top('evidence', 'measured')),
            ('evidence live marker', mutate_top('evidence', f'live:{marker}')),
            ('evidence null', mutate_top('evidence', None)),
            ('evidence missing', delete_top('evidence')),
            ('transport live', mutate_top('transport', 'live_http')),
            ('transport marker', mutate_top('transport', f'ssh:{marker}')),
            ('transport null', mutate_top('transport', None)),
            ('transport missing', delete_top('transport')),
            # Selection labels, swapped labels, and nested shape.
            ('selection swapped', mutate_top('selection', {
                'direct_tool': 'unknown', 'fresh_openclaw': 'prescribed'})),
            ('selection both prescribed', set_nested('selection', 'fresh_openclaw', 'prescribed')),
            ('selection both unknown', set_nested('selection', 'direct_tool', 'unknown')),
            ('selection direct marker', set_nested('selection', 'direct_tool', f'blind:{marker}')),
            ('selection fresh marker', set_nested('selection', 'fresh_openclaw', f'blind:{marker}')),
            ('selection missing direct', delete_nested('selection', 'direct_tool')),
            ('selection missing fresh', delete_nested('selection', 'fresh_openclaw')),
            ('selection extra value marker', set_nested('selection', 'extra', marker)),
            ('selection extra key marker', set_nested('selection', marker, 'unknown')),
            ('selection null', mutate_top('selection', None)),
            ('selection missing', delete_top('selection')),
            # Blind selection and device evidence must stay null.
            ('blind selection true', mutate_top('blind_model_selection', True)),
            ('blind selection false', mutate_top('blind_model_selection', False)),
            ('blind selection label', mutate_top('blind_model_selection', 'blind')),
            ('blind selection marker dict', mutate_top('blind_model_selection', {'mode': marker})),
            ('blind selection missing', delete_top('blind_model_selection')),
            ('device evidence true', mutate_top('device_evidence', True)),
            ('device evidence false', mutate_top('device_evidence', False)),
            ('device evidence string', mutate_top('device_evidence', 'gpu-0')),
            ('device evidence marker dict', mutate_top('device_evidence', {'host': marker})),
            ('device evidence missing', delete_top('device_evidence')),
            # Live measurements must stay null for both lanes with exact keys.
            ('live direct true', set_nested('live_measurements', 'direct_tool', True)),
            ('live direct false', set_nested('live_measurements', 'direct_tool', False)),
            ('live direct number', set_nested('live_measurements', 'direct_tool', 1)),
            ('live direct marker', set_nested('live_measurements', 'direct_tool', {'run': marker})),
            ('live fresh true', set_nested('live_measurements', 'fresh_openclaw', True)),
            ('live fresh false', set_nested('live_measurements', 'fresh_openclaw', False)),
            ('live fresh number', set_nested('live_measurements', 'fresh_openclaw', 1)),
            ('live fresh marker', set_nested('live_measurements', 'fresh_openclaw', {'run': marker})),
            ('live both marker', mutate_top('live_measurements', {
                'direct_tool': marker, 'fresh_openclaw': marker})),
            ('live missing direct', delete_nested('live_measurements', 'direct_tool')),
            ('live missing fresh', delete_nested('live_measurements', 'fresh_openclaw')),
            ('live extra null', set_nested('live_measurements', 'extra', None)),
            ('live extra marker key', set_nested('live_measurements', marker, marker)),
            ('live null', mutate_top('live_measurements', None)),
            ('live missing', delete_top('live_measurements')),
            # Extra top-level metadata keys must be rejected without leaking markers.
            ('top extra marker value', mutate_top('disclosure_note', marker)),
            ('top extra marker key', mutate_top(marker, None)),
        )

        for label, family, control in controls:
            for reason, apply_mutation in mutations:
                altered = deepcopy(control)
                apply_mutation(altered)
                assert_numerical_results_intact(control, altered)
                with self.subTest(control=label, reason=reason):
                    with self.assertRaises(ValueError) as caught:
                        encode_report(altered)
                    self.assertNotIn(marker, str(caught.exception))
                    self.assertNotIn(marker, repr(caught.exception))
            # Untouched controls remain valid and deterministic after every rejection.
            assert_control_serializes_deterministically(
                label, control, family, expected_encoded[label])

    def test_report_modality_disclosures_reject_claims_and_shape_changes(self):
        from copy import deepcopy
        import json
        from measurement import canonical
        from .metrics import encode_report

        marker = 'SYNTHETIC_PRIVATE_MODALITY_MARKER'

        def reverse_keys(value):
            if type(value) is dict:
                return {k: reverse_keys(v) for k, v in reversed(list(value.items()))}
            if type(value) is list:
                return [reverse_keys(item) for item in value]
            return value

        def mutate_modality(key, value):
            def apply(report):
                report['modalities'][key] = deepcopy(value)
            return apply

        def delete_modality(key):
            def apply(report):
                del report['modalities'][key]
            return apply

        def replace_modalities(value):
            def apply(report):
                report['modalities'] = deepcopy(value)
            return apply

        def delete_modalities(report):
            del report['modalities']

        mutations = (
            # Claiming native support.
            ('native_support true', mutate_modality('native_support', True)),
            ('native_support false', mutate_modality('native_support', False)),
            ('native_support string', mutate_modality('native_support', 'native')),
            ('native_support list', mutate_modality('native_support', ['text', 'audio'])),
            ('native_support marker dict', mutate_modality('native_support', {'audio': marker})),
            # Claiming live audio or supported video (and non-synthetic text/raster).
            ('audio live', mutate_modality('audio', 'live')),
            ('audio native', mutate_modality('audio', 'native')),
            ('audio marker', mutate_modality('audio', f'live:{marker}')),
            ('audio null', mutate_modality('audio', None)),
            ('video supported', mutate_modality('video', 'supported')),
            ('video synthetic', mutate_modality('video', 'synthetic')),
            ('video live', mutate_modality('video', 'live')),
            ('video marker', mutate_modality('video', f'supported:{marker}')),
            ('video true', mutate_modality('video', True)),
            ('video null', mutate_modality('video', None)),
            ('text live', mutate_modality('text', 'live')),
            ('text marker', mutate_modality('text', f'live:{marker}')),
            ('raster live', mutate_modality('raster', 'live')),
            ('raster marker', mutate_modality('raster', f'live:{marker}')),
            # Missing nested keys.
            ('missing text', delete_modality('text')),
            ('missing raster', delete_modality('raster')),
            ('missing audio', delete_modality('audio')),
            ('missing video', delete_modality('video')),
            ('missing native_support', delete_modality('native_support')),
            # Extra nested keys.
            ('extra nested synthetic', mutate_modality('depth', 'synthetic')),
            ('extra nested marker value', mutate_modality('extra', marker)),
            ('extra nested marker key', mutate_modality(marker, 'supported')),
            # Missing or non-mapping modalities block.
            ('modalities null', replace_modalities(None)),
            ('modalities list', replace_modalities(['text', marker])),
            ('modalities missing', delete_modalities),
        )

        expected_modalities = {
            'text': 'synthetic',
            'raster': 'synthetic',
            'audio': 'synthetic',
            'video': 'unsupported',
            'native_support': None,
        }

        for label, _family, control in self._disclosure_controls():
            expected_bytes = encode_report(control)
            self.assertEqual(expected_bytes, canonical(control))
            for reason, apply_mutation in mutations:
                altered = deepcopy(control)
                apply_mutation(altered)
                for key in ('direct_tool', 'fresh_openclaw',
                            'fresh_minus_direct_vu_per_min_ratio'):
                    self.assertEqual(altered[key], control[key])
                if 'comparison_history' in control:
                    self.assertEqual(altered['comparison_history'],
                                     control['comparison_history'])
                with self.subTest(control=label, reason=reason):
                    with self.assertRaises(ValueError) as caught:
                        encode_report(altered)
                    self.assertNotIn(marker, str(caught.exception))
                    self.assertNotIn(marker, repr(caught.exception))

            reordered = reverse_keys(control)
            self.assertNotEqual(list(reordered['modalities']), list(control['modalities']))
            self.assertEqual(encode_report(reordered), expected_bytes)
            decoded = json.loads(encode_report(control).decode('ascii'))
            self.assertEqual(decoded['modalities'], expected_modalities)
            self.assertIsNone(decoded['modalities']['native_support'])
