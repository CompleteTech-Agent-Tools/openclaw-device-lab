"""The repository grader and installable skill grader stay behaviorally aligned."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import importlib.util
from pathlib import Path
import unittest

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


def expected_rate_pair(positive, denominator):
    """Independently compute the exact reduced rate [numerator, denominator]."""
    rate = Fraction(60_000_000_000 * positive, denominator)
    return [rate.numerator, rate.denominator]


def unequal_latencies_totaling(total, count):
    """Return count distinct positive integers summing exactly to total."""
    base = total // count
    prefix = [base + offset for offset in range(-(count // 2), count - (count // 2) - 1)]
    tail = total - sum(prefix)
    return [*prefix, tail]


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
        latencies = ([latency] * len(contract['cases']) if isinstance(latency, int) else latency)
        run['result'].update(occupied_ns=occupied, time_error_ns=error)
        run['result']['samples'] = [
            dict(input_sha256=case['input_sha256'], answer_sha256=answer,
                 latency_ns=sample_latency)
            for case, answer, sample_latency in zip(contract['cases'], answers, latencies)]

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

    def compare_unreconciled_pair(self, packet, bad_arm):
        before = deepcopy(packet)
        contract = packet['contract']
        for lane, run in (('baseline', packet['baseline']),
                          ('candidate', packet['candidate']['run'])):
            repository = repository_grade(contract, run['result'])
            portable = portable_grade_impl(contract, run['result'])
            self.assertEqual(repository, portable)
            if lane == bad_arm:
                self.assertEqual(repository, (None, ['unreconciled_time']))
            else:
                self.assertIsNotNone(repository[0])
        verdict = verify(packet)
        self.assertEqual(verdict['decision'], 'hold')
        self.assertEqual(verdict['reasons'], [f'{bad_arm}_unreconciled_time'])
        self.assertIsNone(verdict['metrics'])
        self.assertEqual(verdict['benchmark_admissibility'], 'inadmissible')
        self.assertEqual(verdict['device_authority'], 'none')
        self.assertEqual(verdict['action'], 'none')
        self.assertEqual(verdict['restoration'], 'not_verified')
        self.assertEqual(verdict['confirmation'], 'not_verified')
        self.assertEqual(packet, before)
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

    def test_consumed_interval_boundary_with_unequal_durations_and_one_tick_denominator(self):
        occupied = 2**53 + 123
        exact_latencies = unequal_latencies_totaling(occupied, 4)
        self.assertEqual(sum(exact_latencies), occupied)
        self.assertEqual(len(set(exact_latencies)), 4)
        over_latencies = [*exact_latencies[:-1], exact_latencies[-1] + 1]
        self.assertEqual(sum(over_latencies), occupied + 1)
        passing_answers = [h('positive one answer'), h('negative one answer'),
                           h('positive two answer'), h('negative two answer')]

        # Valid boundary: sum(latencies) == occupied and error == occupied - 1 (1-tick upper denominator).
        contract, result = grading_input(
            max_latency=max(exact_latencies) + occupied - 1,
            max_occupied=occupied + occupied - 1,
            occupied=occupied, error=occupied - 1, latencies=exact_latencies,
            answers=passing_answers)
        expected_metrics = {
            'samples': 4, 'verified_positive': 2, 'negative_failures': 0,
            'max_latency_ns': max(exact_latencies), 'peak_bytes': 100,
            'occupied_ns': occupied, 'time_error_ns': occupied - 1,
            'vu_per_min_ratio': expected_rate_pair(2, occupied),
            'rate_lower': expected_rate_pair(2, occupied + (occupied - 1)),
            'rate_upper': expected_rate_pair(2, 1),
        }
        self.compare(contract, result, (expected_metrics, []))

        # Cross sum in {occupied, occupied + 1} with error in {occupied - 1, occupied}
        # alongside simultaneous quality and latency failures.
        for label, latencies, error, expect_valid in (
            ('exact_sum_one_tick_error', exact_latencies, occupied - 1, True),
            ('over_sum_one_tick_error', over_latencies, occupied - 1, False),
            ('exact_sum_full_error', exact_latencies, occupied, False),
            ('over_sum_full_error', over_latencies, occupied, False),
        ):
            with self.subTest(case=label):
                contract, result = grading_input(
                    max_latency=max(latencies) + error - 1,
                    max_occupied=occupied + error,
                    occupied=occupied, error=error, latencies=latencies)
                if expect_valid:
                    metrics = {
                        'samples': 4, 'verified_positive': 1, 'negative_failures': 1,
                        'max_latency_ns': max(latencies), 'peak_bytes': 100,
                        'occupied_ns': occupied, 'time_error_ns': error,
                        'vu_per_min_ratio': expected_rate_pair(1, occupied),
                        'rate_lower': expected_rate_pair(1, occupied + error),
                        'rate_upper': expected_rate_pair(1, occupied - error),
                    }
                    self.compare(contract, result, (metrics, ['quality_failed', 'latency_limit']))
                else:
                    self.compare(contract, result, (None, ['unreconciled_time']))

    def test_pair_consumed_interval_one_tick_denominator_in_both_arms(self):
        occupied = 2**53 + 123
        error = occupied - 1
        exact_latencies = unequal_latencies_totaling(occupied, 2)
        self.assertEqual(sum(exact_latencies), occupied)
        self.assertEqual(len(set(exact_latencies)), 2)

        # Baseline consumes the full occupied interval with a legal 1-tick upper denominator;
        # candidate is nominally faster but cannot clear baseline's 1-tick upper bound.
        baseline_packet = qualified_pair(
            baseline_occupied=occupied, baseline_error=error,
            baseline_latency=exact_latencies,
            candidate_occupied=occupied // 2, candidate_error=0,
            candidate_latency=unequal_latencies_totaling(occupied // 2, 2),
            max_latency=max(exact_latencies) + error,
            max_occupied=occupied + error)
        verdict = self.compare_pair(baseline_packet, ('keep_incumbent', 'gain_within_uncertainty'))
        self.assertEqual(verdict['metrics']['baseline']['vu_per_min_ratio'],
                         expected_rate_pair(1, occupied))
        self.assertEqual(verdict['metrics']['baseline']['rate_lower'],
                         expected_rate_pair(1, occupied + error))
        self.assertEqual(verdict['metrics']['baseline']['rate_upper'],
                         expected_rate_pair(1, 1))

        # Candidate consumes the full occupied interval with a legal 1-tick upper denominator;
        # candidate is nominally faster than baseline, but lower bound falls under baseline.
        candidate_packet = qualified_pair(
            baseline_occupied=occupied + 10, baseline_error=0,
            baseline_latency=unequal_latencies_totaling(occupied + 10, 2),
            candidate_occupied=occupied, candidate_error=error,
            candidate_latency=exact_latencies,
            max_latency=max(exact_latencies) + error,
            max_occupied=occupied + error)
        verdict = self.compare_pair(candidate_packet, ('keep_incumbent', 'gain_within_uncertainty'))
        self.assertEqual(verdict['metrics']['candidate']['vu_per_min_ratio'],
                         expected_rate_pair(1, occupied))
        self.assertEqual(verdict['metrics']['candidate']['rate_lower'],
                         expected_rate_pair(1, occupied + error))
        self.assertEqual(verdict['metrics']['candidate']['rate_upper'],
                         expected_rate_pair(1, 1))

    def test_pair_unreconciled_accounting_cannot_produce_winner_in_either_arm(self):
        occupied = 2**53 + 123
        exact_latencies = unequal_latencies_totaling(occupied, 2)
        over_latencies = [exact_latencies[0], exact_latencies[1] + 1]
        self.assertEqual(sum(over_latencies), occupied + 1)

        cases = (
            ('over_sum_one_tick_error', over_latencies, occupied - 1),
            ('exact_sum_full_error', exact_latencies, occupied),
            ('over_sum_full_error', over_latencies, occupied),
        )
        for bad_arm in ('baseline', 'candidate'):
            for label, bad_latencies, bad_error in cases:
                with self.subTest(bad_arm=bad_arm, case=label):
                    if bad_arm == 'baseline':
                        packet = qualified_pair(
                            baseline_occupied=occupied, baseline_error=bad_error,
                            baseline_latency=bad_latencies,
                            candidate_occupied=occupied // 2, candidate_error=0,
                            candidate_latency=unequal_latencies_totaling(occupied // 2, 2),
                            max_latency=max(bad_latencies) + bad_error - 1,
                            max_occupied=occupied + bad_error)
                    else:
                        packet = qualified_pair(
                            baseline_occupied=occupied + 10, baseline_error=0,
                            baseline_latency=unequal_latencies_totaling(occupied + 10, 2),
                            candidate_occupied=occupied, candidate_error=bad_error,
                            candidate_latency=bad_latencies,
                            max_latency=max(bad_latencies) + bad_error - 1,
                            max_occupied=occupied + bad_error)
                    self.compare_unreconciled_pair(packet, bad_arm)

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


if __name__ == '__main__':
    unittest.main()
