"""The repository grader and installable skill grader stay behaviorally aligned."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
import unittest

from grading.metrics import Row, Span, _latency as grading_latency, summarize
from grading.oracles import Check
from measurement import digest, schema
from measurement.inference import _grade as repository_grade, verify
from measurement.tests.support import h
from measurement.tests.test_inference import fixture as inference_fixture


def portable_core():
    path = (Path(__file__).resolve().parents[2] / 'openclaw' / 'skills' / 'device-lab'
            / 'scripts' / 'core.py')
    spec = importlib.util.spec_from_file_location('device_lab_portable_core_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


portable_core_impl = portable_core()
portable_grade_impl = portable_core_impl._grade
portable_latency_impl = portable_core_impl._latency


def portable_protocol():
    scripts = Path(__file__).resolve().parents[2] / 'openclaw' / 'skills' / 'device-lab' / 'scripts'
    names = ('core', 'retrieval')
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(name, scripts / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        spec = importlib.util.spec_from_file_location(
            'device_lab_portable_protocol_for_test', scripts / 'protocol.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


portable_protocol_impl = portable_protocol()


def independent_latency(values):
    """Nearest-rank order statistics using integer arithmetic only."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return {'samples': 0, 'p50_ns': None, 'p95_ns': None}

    def nearest_rank(percentile):
        rank = (percentile * count) // 100
        if rank * 100 < percentile * count:
            rank += 1
        return ordered[rank - 1]

    return {'samples': count, 'p50_ns': nearest_rank(50), 'p95_ns': nearest_rank(95)}


def grading_span(start_ns, duration_ns, *, visible_offset_ns=None, calls=1):
    """Build a reconciled synthetic Span with exact occupied duration."""
    if calls == 0:
        visible_ns = None
    elif visible_offset_ns is None:
        visible_ns = None
    else:
        visible_ns = start_ns + visible_offset_ns
    return Span(
        start_ns=start_ns,
        end_ns=start_ns + duration_ns,
        queue_ns=0,
        loading_ns=0,
        deliberation_ns=duration_ns - 2,
        retrieval_ns=0,
        retries_ns=0,
        verification_ns=1,
        ssh_ns=0,
        grading_ns=1,
        recovery_ns=0,
        calls=calls,
        visible_ns=visible_ns,
        turns=calls,
    )


def grading_input(*, max_latency=100, max_occupied=1_000, max_peak=1_000,
                  answers=None, latencies=None, occupied=150, error=5, peak=100):
    labels = ('positive one', 'negative one', 'positive two', 'negative two')
    cases = [{'input_sha256': h(label + ' input'), 'expected_sha256': h(label + ' answer'),
              'positive': label.startswith('positive')} for label in labels]
    if answers is None:
        answers = [cases[0]['expected_sha256'], h('wrong negative answer'),
                   h('wrong positive answer'), cases[3]['expected_sha256']]
    if latencies is None:
        latencies = [10, 20, 30, 40]
    result = {'samples': [dict(input_sha256=case['input_sha256'], answer_sha256=answer,
                               latency_ns=latency)
                          for case, answer, latency in zip(cases, answers, latencies)],
              'occupied_ns': occupied, 'time_error_ns': error, 'peak_bytes': peak}
    contract = {'cases': cases, 'max_latency_ns': max_latency,
                'max_occupied_ns': max_occupied, 'max_peak_bytes': max_peak}
    return contract, result


def qualified_pair(*, baseline_occupied=2_000_000_000, candidate_occupied=1_000_000_000,
                   baseline_error=0, candidate_error=0, baseline_latency=500_000_000,
                   candidate_latency=250_000_000, baseline_answers=None, candidate_answers=None,
                   max_latency=1_000_000_000, max_occupied=4_000_000_000):
    """A fully rebound dry-run inference packet with independently editable arms."""
    packet = inference_fixture(occupied_limit=max_occupied)
    contract = packet['contract']
    contract['max_latency_ns'] = max_latency
    contract['max_occupied_ns'] = max_occupied
    expected = [case['expected_sha256'] for case in contract['cases']]

    def update(run, answers, occupied, error, latency):
        answers = expected if answers is None else answers
        run['result'].update(occupied_ns=occupied, time_error_ns=error)
        run['result']['samples'] = [
            dict(input_sha256=case['input_sha256'], answer_sha256=answer,
                 latency_ns=latency)
            for case, answer in zip(contract['cases'], answers)]

    update(packet['baseline'], baseline_answers, baseline_occupied, baseline_error, baseline_latency)
    update(packet['candidate']['run'], candidate_answers, candidate_occupied,
           candidate_error, candidate_latency)
    capability = packet['capability']
    capability['contract_sha256'] = digest(contract)
    capability_sha = digest(capability)
    for run in (packet['baseline'], packet['candidate']['run']):
        run['contract_sha256'] = digest(contract)
        run['capability_sha256'] = capability_sha
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def independent_pair_choice(packet):
    """Calculate a pair choice from synthetic fields using integer cross-products."""
    contract = packet['contract']
    graded = []
    for run in (packet['baseline'], packet['candidate']['run']):
        result = run['result']
        cases, samples = contract['cases'], result['samples']
        issues = []
        if any(sample['answer_sha256'] != case['expected_sha256']
               for case, sample in zip(cases, samples)):
            issues.append('quality_failed')
        if max(sample['latency_ns'] for sample in samples) + result['time_error_ns'] > contract['max_latency_ns']:
            issues.append('latency_limit')
        if result['occupied_ns'] + result['time_error_ns'] > contract['max_occupied_ns']:
            issues.append('resource_limit')
        positive = sum(case['positive'] and sample['answer_sha256'] == case['expected_sha256']
                       for case, sample in zip(cases, samples))
        graded.append((issues, positive, result['occupied_ns'], result['time_error_ns']))
    old, new = graded
    if old[0]:
        return 'hold', old[0][0]
    if new[0]:
        return 'reject_candidate', new[0][0]
    if new[1] * old[2] <= old[1] * new[2]:
        return 'keep_incumbent', 'no_useful_rate_gain'
    # Compare candidate's lower and incumbent's upper rates without floats.
    if new[1] * (old[2] - old[3]) <= old[1] * (new[2] + new[3]):
        return 'keep_incumbent', 'gain_within_uncertainty'
    return 'prefer_candidate', 'bounded_correct_work_gain'


class PortableGradingTests(unittest.TestCase):
    def compare(self, contract, result, expected):
        before = deepcopy((contract, result))
        repository = repository_grade(contract, result)
        portable = portable_grade_impl(contract, result)
        self.assertEqual(repository, portable)
        self.assertEqual(repository, expected)
        self.assertEqual((contract, result), before)

    def compare_pair(self, packet, expected_choice):
        before = deepcopy(packet)
        contract = packet['contract']
        grades = []
        for run in (packet['baseline'], packet['candidate']['run']):
            metrics, issues = portable_grade_impl(contract, run['result'])
            self.assertIsNotNone(metrics)
            grades.append({**metrics, 'issues': issues})
        portable = portable_core_impl.decision(*grades)
        verdict = verify(packet)
        choice_map = {'keep_scan': 'keep_incumbent', 'exploratory_keep': 'prefer_candidate'}
        portable_choice = choice_map.get(portable['choice'], portable['choice'])
        self.assertEqual(portable_choice, verdict['decision'])
        self.assertEqual((portable_choice, portable['reason']), expected_choice)
        self.assertEqual(independent_pair_choice(packet), expected_choice)
        self.assertEqual(packet, before)
        self.assertEqual(verdict['device_authority'], 'none')
        self.assertEqual(verdict['action'], 'none')
        self.assertEqual(verdict['restoration'], 'not_verified')
        self.assertEqual(verdict['confirmation'], 'not_verified')
        if verdict['metrics'] is not None:
            self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
        return verdict

    def test_canonical_wire_bytes_and_digest_are_shared(self):
        value = {
            'result': {'wide': 2**128 - 1,
                       'samples': [{'latency_ns': -(2**63), 'answer_sha256': '雪'}]},
            'cases': [{'positive': False, 'meta': {'n': None, 'enabled': True},
                       'input_sha256': 'café\n"'}],
        }
        expected = (b'{"cases":[{"input_sha256":"caf\\u00e9\\n\\\"",'
                    b'"meta":{"enabled":true,"n":null},"positive":false}],'
                    b'"result":{"samples":[{"answer_sha256":"\\u96ea",'
                    b'"latency_ns":-9223372036854775808}],'
                    b'"wide":340282366920938463463374607431768211455}}')
        expected_digest = '5e04cf7f87a25c413c67a5ab6972462880a626343cbb231248026d74995e3705'
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertEqual(implementation.canonical(value), expected)
                self.assertEqual(implementation.digest(value), expected_digest)
                self.assertEqual(implementation.digest(value), sha256(expected).hexdigest())
                self.assertNotEqual(implementation.digest(value), sha256(expected + b'\n').hexdigest())

    def test_canonical_ordering_and_wire_types(self):
        left = {'z': [None, True, 1], 'a': {'é': '雪'}}
        right = {'a': {'é': '雪'}, 'z': [None, True, 1]}
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertEqual(implementation.canonical(left), implementation.canonical(right))
                self.assertNotEqual(implementation.canonical([True]), implementation.canonical([1]))

    def test_canonical_depth_limit_is_inclusive(self):
        accepted = 0
        rejected = 0
        for _ in range(24):
            accepted = [accepted]
            rejected = [rejected]
        rejected = [rejected]
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertIsInstance(implementation.canonical(accepted), bytes)
                with self.assertRaises(ValueError):
                    implementation.canonical(rejected)

    def test_canonical_refuses_invalid_values_without_mutating_inputs(self):
        invalid_values = (
            [1.25], [float('nan')], [2**128], [-(2**63) - 1], [(1, 2)],
            {1: 'non-string key'}, {'nested': {False: 1}},
        )
        for value in invalid_values:
            before = deepcopy(value)
            for implementation in (schema, portable_core_impl):
                with self.subTest(implementation=implementation.__name__, value=value):
                    with self.assertRaises(ValueError):
                        implementation.canonical(value)
                    self.assertEqual(value, before)

    def test_mixed_cases_and_all_simultaneous_limits(self):
        contract, result = grading_input(max_latency=44, max_occupied=154, max_peak=99)
        metrics = {'samples': 4, 'verified_positive': 1, 'negative_failures': 1,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': 150,
                   'time_error_ns': 5, 'vu_per_min_ratio': [400_000_000, 1],
                   'rate_lower': [12_000_000_000, 31], 'rate_upper': [12_000_000_000, 29]}
        self.compare(contract, result, (metrics, ['quality_failed', 'latency_limit', 'resource_limit']))

    def test_null_answer_is_a_quality_failure(self):
        contract, result = grading_input(answers=[None, None, None, None])
        metrics = {'samples': 4, 'verified_positive': 0, 'negative_failures': 2,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': 150,
                   'time_error_ns': 5, 'vu_per_min_ratio': [0, 1],
                   'rate_lower': [0, 1], 'rate_upper': [0, 1]}
        self.compare(contract, result, (metrics, ['quality_failed']))

    def test_reordered_samples_are_rejected_before_metrics(self):
        contract, result = grading_input()
        result['samples'][1], result['samples'][2] = result['samples'][2], result['samples'][1]
        self.compare(contract, result, (None, ['input_manifest_mismatch']))

    def test_impossible_time_accounting_is_rejected(self):
        for occupied, error, latencies in ((99, 5, [10, 20, 30, 40]),
                                           (150, 150, [10, 20, 30, 40])):
            with self.subTest(occupied=occupied, error=error):
                contract, result = grading_input(occupied=occupied, error=error, latencies=latencies)
                self.compare(contract, result, (None, ['unreconciled_time']))

    def test_large_occupied_span_keeps_exact_rate_bounds(self):
        occupied = 2**53 + 123
        error = 17
        contract, result = grading_input(max_latency=100, max_occupied=occupied + 17,
                                         occupied=occupied, error=error, peak=100,
                                         answers=[h('positive one answer'), h('negative one answer'),
                                                  h('positive two answer'), h('negative two answer')])
        metrics = {'samples': 4, 'verified_positive': 2, 'negative_failures': 0,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': occupied,
                   'time_error_ns': error,
                   'vu_per_min_ratio': [24_000_000_000, 1_801_439_850_948_223],
                   'rate_lower': [30_000_000_000, 2_251_799_813_685_283],
                   'rate_upper': [20_000_000_000, 1_501_199_875_790_183]}
        self.compare(contract, result, (metrics, []))

    def test_pair_both_arms_failing_holds_on_incumbent_issue(self):
        bad = [h('bad positive'), h('negative one answer')]
        packet = qualified_pair(baseline_answers=bad, candidate_answers=bad)
        verdict = self.compare_pair(packet, ('hold', 'quality_failed'))
        self.assertEqual(verdict['reasons'], ['baseline_quality_failed'])

    def test_pair_fast_incorrect_negative_control_rejects_candidate(self):
        bad_negative = [h('positive answer'), h('wrong negative answer')]
        packet = qualified_pair(candidate_answers=bad_negative, candidate_occupied=500_000_000)
        verdict = self.compare_pair(packet, ('reject_candidate', 'quality_failed'))
        self.assertEqual(verdict['reasons'], ['candidate_quality_failed'])

    def test_pair_nominal_tie_keeps_incumbent(self):
        packet = qualified_pair(candidate_occupied=2_000_000_000,
                                candidate_latency=500_000_000)
        verdict = self.compare_pair(packet, ('keep_incumbent', 'no_useful_rate_gain'))
        self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')

    def test_pair_gain_erased_by_uncertainty_keeps_incumbent(self):
        packet = qualified_pair(baseline_error=100_000_000,
                                candidate_occupied=1_500_000_000,
                                candidate_error=400_000_000)
        verdict = self.compare_pair(packet, ('keep_incumbent', 'gain_within_uncertainty'))
        self.assertEqual(verdict['metrics']['candidate']['rate_lower'],
                         verdict['metrics']['baseline']['rate_upper'])

    def test_pair_touching_latency_and_resource_bounds_is_eligible(self):
        packet = qualified_pair(baseline_occupied=2_000_000_000,
                                candidate_occupied=1_000_000_000,
                                baseline_latency=500_000_000,
                                candidate_latency=500_000_000,
                                max_latency=500_000_000, max_occupied=2_000_000_000)
        verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))
        self.assertEqual(verdict['metrics']['baseline']['max_latency_ns'],
                         packet['contract']['max_latency_ns'])
        self.assertEqual(verdict['metrics']['baseline']['occupied_ns'],
                         packet['contract']['max_occupied_ns'])

    def test_pair_one_tick_win_at_large_durations_is_preserved(self):
        baseline = 2**53 + 123
        packet = qualified_pair(baseline_occupied=baseline, candidate_occupied=baseline - 1,
                                baseline_latency=1, candidate_latency=1,
                                max_latency=1, max_occupied=baseline)
        verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))
        self.assertEqual(verdict['metrics']['baseline']['occupied_ns'] -
                         verdict['metrics']['candidate']['occupied_ns'], 1)

    def test_latency_empty_single_and_one_shot_iterators(self):
        for values, expected in (
            ([], {'samples': 0, 'p50_ns': None, 'p95_ns': None}),
            ([42], {'samples': 1, 'p50_ns': 42, 'p95_ns': 42}),
            ([90, 10, 50, 30, 70], {'samples': 5, 'p50_ns': 50, 'p95_ns': 90}),
        ):
            with self.subTest(values=values):
                before = deepcopy(values)
                self.assertEqual(independent_latency(values), expected)
                for impl_name, fn in (('core', portable_latency_impl),
                                      ('grading', grading_latency)):
                    with self.subTest(implementation=impl_name):
                        self.assertEqual(fn(values), expected)
                        self.assertEqual(values, before)
                        stream = (item for item in values)
                        self.assertEqual(fn(stream), expected)
                        self.assertEqual(list(stream), [])

    def test_latency_ties_odd_even_and_around_multiples_of_twenty(self):
        for size in (1, 2, 3, 4, 5, 19, 20, 21, 39, 40, 41):
            with self.subTest(size=size, kind='distinct'):
                values = list(range(size * 10, 0, -10))
                before = deepcopy(values)
                expected = independent_latency(values)
                self.assertEqual(portable_latency_impl(values), expected)
                self.assertEqual(grading_latency(values), expected)
                self.assertEqual(values, before)
            with self.subTest(size=size, kind='all_tied'):
                tied = [77] * size
                before = deepcopy(tied)
                expected = {'samples': size, 'p50_ns': 77, 'p95_ns': 77}
                self.assertEqual(portable_latency_impl(tied), expected)
                self.assertEqual(grading_latency(tied), expected)
                self.assertEqual(tied, before)
        # Tied cluster straddling the p50 and p95 boundaries for n=20.
        values = [10] * 9 + [20] * 9 + [30, 40]
        values.reverse()
        before = deepcopy(values)
        expected = {'samples': 20, 'p50_ns': 20, 'p95_ns': 30}
        self.assertEqual(independent_latency(values), expected)
        self.assertEqual(portable_latency_impl(values), expected)
        self.assertEqual(grading_latency(values), expected)
        self.assertEqual(values, before)
        # For n=20, p95 is rank 19 (not max); for n=21, p95 is rank 20 (not max).
        self.assertEqual(portable_latency_impl(range(1, 20))['p95_ns'], 19)
        self.assertEqual(portable_latency_impl(range(1, 21))['p95_ns'], 19)
        self.assertEqual(portable_latency_impl(range(1, 22))['p95_ns'], 20)
        self.assertEqual(portable_latency_impl(range(1, 40))['p95_ns'], 38)
        self.assertEqual(portable_latency_impl(range(1, 41))['p95_ns'], 38)
        self.assertEqual(portable_latency_impl(range(1, 42))['p95_ns'], 39)

    def test_latency_large_adjacent_integer_ticks_avoid_float_rounding(self):
        base = 2**54
        for size in (19, 20, 21, 39, 40, 41):
            with self.subTest(size=size):
                values = [base + offset for offset in reversed(range(size))]
                before = deepcopy(values)
                expected = independent_latency(values)
                # Adjacent ticks above 2**54 collide when rounded to IEEE 754 float.
                self.assertLess(len({float(x) for x in values}), len(values))
                self.assertTrue(any(int(float(expected[k])) != expected[k]
                                    for k in ('p50_ns', 'p95_ns')))
                self.assertEqual(portable_latency_impl(values), expected)
                self.assertEqual(grading_latency(values), expected)
                self.assertEqual(portable_latency_impl(x for x in values), expected)
                self.assertEqual(grading_latency(x for x in values), expected)
                self.assertEqual(values, before)

    def test_protocol_grade_and_grading_latency_agree_with_wrong_and_negative_slowest(self):
        base = 2**53
        durations = [base + offset for offset in range(21)]
        # Make the slowest two cases a wrong positive (at p95 rank 20) and a
        # negative control (at max rank 21).
        cases = []
        samples = []
        rows = []
        cursor = 0
        for idx, duration in enumerate(durations):
            is_negative = idx == 20
            is_wrong_positive = idx == 19
            kind = 'negative' if is_negative else ('tie' if idx % 5 == 0 else 'regular')
            expected_ans = h(f'expected {idx}')
            actual_ans = h(f'wrong {idx}') if (is_wrong_positive or is_negative) else expected_ans
            cases.append({
                'kind': kind,
                'positive': not is_negative,
                'input_sha256': h(f'input {idx}'),
                'expected_sha256': expected_ans,
            })
            samples.append({
                'input_sha256': h(f'input {idx}'),
                'answer_sha256': actual_ans,
                'latency_ns': duration,
            })
            visible_offset = None if is_negative else (10 + idx)
            span = grading_span(cursor, duration, visible_offset_ns=visible_offset, calls=1)
            cursor += duration
            rows.append(Row(
                skill='retrieval',
                variant='base' if idx % 2 == 0 else 'perturbed',
                positive=not is_negative,
                check=Check(correct=not (is_wrong_positive or is_negative),
                            refused=False, false_actions=0, state='ok'),
                span=span,
                tool_calls=1,
            ))

        context = {
            'cases': cases,
            'limits': {
                'max_occupied_ns': sum(durations) + 1000,
                'max_latency_ns': max(durations) + 1000,
                'max_peak_bytes': 1_000_000,
            },
        }
        result = {
            'samples': samples,
            'occupied_ns': sum(durations) + 50,
            'time_error_ns': 5,
            'peak_bytes': 1024,
        }
        before_context, before_result = deepcopy((context, result))
        graded = portable_protocol_impl.grade(context, result)
        self.assertEqual((context, result), (before_context, before_result))

        expected_latency = independent_latency(durations)
        self.assertEqual(graded['latency'], expected_latency)
        self.assertEqual(graded['latency']['p95_ns'], durations[19])
        self.assertEqual(graded['max_latency_ns'], durations[20])
        self.assertIn('quality_failed', graded['issues'])

        expected_visible = independent_latency([10 + idx for idx in range(20)])
        summary = summarize(row for row in rows)
        self.assertEqual(summary['occupied_latency'], graded['latency'])
        self.assertEqual(summary['occupied_latency'], expected_latency)
        self.assertEqual(summary['visible_ttft'], expected_visible)
        self.assertNotEqual(summary['visible_ttft'], summary['occupied_latency'])
        self.assertEqual(summary['visible_ttft']['samples'], 20)
        self.assertEqual(summary['occupied_latency']['samples'], 21)

    def test_inference_verdict_has_no_percentile_fields(self):
        packet = qualified_pair()
        verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))
        for lane in ('baseline', 'candidate'):
            metrics = verdict['metrics'][lane]
            self.assertNotIn('p50_ns', metrics)
            self.assertNotIn('p95_ns', metrics)
            self.assertNotIn('latency', metrics)


if __name__ == '__main__':
    unittest.main()
