"""The repository grader and installable skill grader stay behaviorally aligned."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
import unittest

from measurement.inference import _grade as repository_grade
from measurement import schema
from measurement.tests.support import h


def portable_grade():
    path = (Path(__file__).resolve().parents[2] / 'openclaw' / 'skills' / 'device-lab'
            / 'scripts' / 'core.py')
    spec = importlib.util.spec_from_file_location('device_lab_portable_core_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._grade


portable_grade_impl = portable_grade()


def portable_core():
    path = (Path(__file__).resolve().parents[2] / 'openclaw' / 'skills' / 'device-lab'
            / 'scripts' / 'core.py')
    spec = importlib.util.spec_from_file_location('device_lab_portable_wire_core_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


portable_core_impl = portable_core()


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


class PortableGradingTests(unittest.TestCase):
    def compare(self, contract, result, expected):
        before = deepcopy((contract, result))
        repository = repository_grade(contract, result)
        portable = portable_grade_impl(contract, result)
        self.assertEqual(repository, portable)
        self.assertEqual(repository, expected)
        self.assertEqual((contract, result), before)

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


if __name__ == '__main__':
    unittest.main()
