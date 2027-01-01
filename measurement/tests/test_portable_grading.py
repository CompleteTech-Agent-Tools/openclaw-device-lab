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


def shared_answer_manifest(size, *, wrong_indices=(), null_indices=(), error=5, peak=100):
    """Build mixed positive/negative cases with repeated expected answers and distinct latencies."""
    shared_positive = h('shared positive answer')
    shared_negative = h('shared negative answer')
    wrong_answer = h('wrong shared answer')
    cases = []
    samples = []
    for i in range(size):
        positive = i % 2 == 0
        expected = shared_positive if positive else shared_negative
        input_hash = h(f'shared manifest {size} input {i}')
        cases.append({'input_sha256': input_hash, 'expected_sha256': expected,
                      'positive': positive})
        if i in null_indices:
            answer = None
        elif i in wrong_indices:
            answer = wrong_answer
        else:
            answer = expected
        samples.append({'input_sha256': input_hash, 'answer_sha256': answer,
                        'latency_ns': 10 + i * 3})
    latencies = [s['latency_ns'] for s in samples]
    occupied = sum(latencies) + 50
    result = {'samples': samples, 'occupied_ns': occupied, 'time_error_ns': error,
              'peak_bytes': peak}
    contract = {'cases': cases, 'max_latency_ns': max(latencies) + error,
                'max_occupied_ns': occupied + error, 'max_peak_bytes': peak}
    return contract, result


def independent_grade(contract, result):
    """Independently compute counts, max latency, exact rate bounds, and issues."""
    cases, samples = contract['cases'], result['samples']
    passed = [s['answer_sha256'] == c['expected_sha256'] for s, c in zip(samples, cases)]
    positive = sum(ok and c['positive'] for ok, c in zip(passed, cases))
    negative_failures = sum(not ok and not c['positive'] for ok, c in zip(passed, cases))
    max_latency = max(s['latency_ns'] for s in samples)
    occupied = result['occupied_ns']
    error = result['time_error_ns']

    def exact_rate(denom):
        value = Fraction(60_000_000_000 * positive, denom)
        return [value.numerator, value.denominator]

    issues = []
    if not all(passed):
        issues.append('quality_failed')
    if max_latency + error > contract['max_latency_ns']:
        issues.append('latency_limit')
    if occupied + error > contract['max_occupied_ns'] or result['peak_bytes'] > contract['max_peak_bytes']:
        issues.append('resource_limit')
    metrics = {
        'samples': len(cases),
        'verified_positive': positive,
        'negative_failures': negative_failures,
        'max_latency_ns': max_latency,
        'peak_bytes': result['peak_bytes'],
        'occupied_ns': occupied,
        'time_error_ns': error,
        'vu_per_min_ratio': exact_rate(occupied),
        'rate_lower': exact_rate(occupied + error),
        'rate_upper': exact_rate(occupied - error),
    }
    return metrics, issues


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

    def test_shared_answer_manifest_mismatches_rejected_before_metrics(self):
        for size in (6, 256):
            contract, base_result = shared_answer_manifest(size)
            mid = size // 2
            # Keep duplicated neighbor and block-rotated rows matching expected answers.
            neighbor_source = mid - 2
            block_end = 5
            mutations = {
                'missing_interior': lambda rows: rows[:mid] + rows[mid + 1:],
                'duplicated_neighbor': lambda rows: (
                    rows[:mid] + [deepcopy(rows[neighbor_source])] + rows[mid + 1:]
                ),
                'extra_tail': lambda rows: rows + [deepcopy(rows[-1])],
                'out_of_order_block': lambda rows: (
                    rows[:1] + rows[3:block_end] + rows[1:3] + rows[block_end:]
                ),
            }
            for kind, mutate in mutations.items():
                for exceed_time in (False, True):
                    with self.subTest(size=size, kind=kind, exceed_time=exceed_time):
                        result = deepcopy(base_result)
                        result['samples'] = mutate(result['samples'])
                        if kind in ('duplicated_neighbor', 'out_of_order_block'):
                            self.assertEqual(
                                [s['answer_sha256'] for s in result['samples']],
                                [c['expected_sha256'] for c in contract['cases']],
                            )
                        if exceed_time:
                            # Ensure the malformed sequence also fails time reconciliation and quality.
                            result['samples'][0]['answer_sha256'] = h('wrong quality answer')
                            result['occupied_ns'] = sum(s['latency_ns'] for s in result['samples']) - 1
                            result['time_error_ns'] = result['occupied_ns']
                            self.assertGreater(
                                sum(s['latency_ns'] for s in result['samples']),
                                result['occupied_ns'],
                            )
                        self.compare(contract, result, (None, ['input_manifest_mismatch']))

    def test_reordered_cases_and_samples_together_preserve_metrics(self):
        for size in (6, 256):
            with self.subTest(size=size):
                contract, result = shared_answer_manifest(
                    size,
                    wrong_indices=(1, 2),
                    null_indices=(3,),
                )
                expected = independent_grade(contract, result)
                self.compare(contract, result, expected)

                # Reorder cases and samples together while keeping index 0 positive.
                order = [0] + list(reversed(range(1, size)))
                reordered_contract = deepcopy(contract)
                reordered_result = deepcopy(result)
                reordered_contract['cases'] = [contract['cases'][i] for i in order]
                reordered_result['samples'] = [result['samples'][i] for i in order]
                self.assertTrue(reordered_contract['cases'][0]['positive'])
                self.assertEqual(independent_grade(reordered_contract, reordered_result), expected)
                self.compare(reordered_contract, reordered_result, expected)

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


if __name__ == '__main__':
    unittest.main()
