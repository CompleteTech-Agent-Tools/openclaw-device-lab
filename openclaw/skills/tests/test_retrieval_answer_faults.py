"""Single-answer fault checks for the installed retrieval comparison path."""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import tracemalloc
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import bench
import core
import protocol as wire
import retrieval as nn


class StepClock:
    """Deterministic monotonic clock advancing by a fixed positive step."""

    def __init__(self, step_ns):
        self.step_ns = step_ns
        self.value = 0

    def __call__(self):
        self.value += self.step_ns
        return self.value


class RetrievalAnswerFaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = wire.prepare()
        cls.answers, cls.nonzero = nn.oracle(cls.task.docs, cls.task.queries)
        tick_ns = cls.task.context['environment']['tick_ns']
        cls.candidate_step = max(10_000, tick_ns)
        cls.baseline_step = 10 * cls.candidate_step
        with patch.object(bench, 'clock', StepClock(cls.baseline_step)):
            cls.baseline = bench.experiment('scan', BytesIO(), bench.initial_state())
        cls.baseline_wire = wire.seal(cls.baseline)
        cls.baseline_sha = sha256(cls.baseline_wire).hexdigest()
        cls.control_sha = wire.expected_control(cls.task.context)
        cases = cls.task.context['cases']
        cls.positive_count = sum(case['positive'] for case in cases)
        cls.negative_count = len(cases) - cls.positive_count
        cls.tie_count = sum(case['kind'] == 'tie' for case in cases)

    def run_candidate(self, plan, target_index=None, fault_fn=None):
        """Run one sealed comparison with optional single-answer perturbation."""
        engine_cls = nn.PLANS[plan]
        original_predict = engine_cls.predict
        calls = []
        changed = []

        def wrapped_predict(obj, query):
            index = len(calls)
            calls.append(query)
            answer = original_predict(obj, query)
            if target_index is not None and index == target_index:
                faulty = fault_fn(answer)
                changed.append((index, answer, faulty))
                return faulty
            return answer

        state = bench.initial_state()
        with patch.object(bench, 'clock', StepClock(self.candidate_step)), \
             patch.object(engine_cls, 'predict', wrapped_predict):
            record = bench.experiment(plan, BytesIO(self.baseline_wire), state)
        sealed = wire.seal(record)
        opened = wire.open_wire(sealed)
        self.assertEqual(opened, record)
        self.assertEqual(calls, [text for _, text in self.task.queries])
        self.assertEqual(len(changed), 0 if target_index is None else 1)
        self.assertEqual(state['action'], 'local_' + plan)
        self.assertEqual(state['restoration'], {
            'status': 'match',
            'entry_sha256': self.control_sha,
            'readback_sha256': self.control_sha,
        })
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())
        return opened, changed

    def assert_rate_and_denominator(self, record):
        result = record['after']['result']
        grading = record['grading']
        occupied = result['occupied_ns']
        error = result['time_error_ns']
        phases = result['phases_ns']
        samples = result['samples']
        self.assertEqual(grading['occupied_ns'], occupied)
        self.assertEqual(grading['time_error_ns'], error)
        self.assertEqual(sum(phases.values()), occupied)
        self.assertEqual(sum(row['latency_ns'] for row in samples), phases['inference'])
        self.assertEqual(grading['samples'], len(self.task.context['cases']))
        self.assertEqual(grading['positive'], self.positive_count)
        self.assertEqual(grading['negative'], self.negative_count)
        self.assertEqual(grading['tie_cases'], self.tie_count)
        verified = grading['verified_positive']
        self.assertEqual(
            Fraction(*grading['vu_per_min_ratio']),
            Fraction(60_000_000_000 * verified, occupied),
        )
        self.assertEqual(
            Fraction(*grading['rate_lower']),
            Fraction(60_000_000_000 * verified, occupied + error),
        )
        self.assertEqual(
            Fraction(*grading['rate_upper']),
            Fraction(60_000_000_000 * verified, occupied - error),
        )

    def assert_common_comparison(self, record, plan, expected_signal=None):
        self.assertEqual(record['kind'], 'comparison')
        self.assertEqual(record['after']['outcome'], 'completed')
        self.assertEqual(record['before']['binding']['treatment'], plan)
        self.assertEqual(record['before']['binding']['baseline_sha256'], self.baseline_sha)
        self.assertEqual(record['baseline_grade'], self.baseline['grading'])
        self.assertEqual(record['restoration'], {
            'status': 'match',
            'entry_sha256': self.control_sha,
            'readback_sha256': self.control_sha,
        })
        self.assertEqual(record['cleanup'], 'released_no_persistence')
        if expected_signal is not None:
            self.assertEqual(record['after']['result']['signal'], expected_signal)
        self.assertGreater(
            Fraction(*record['grading']['rate_lower']),
            Fraction(*self.baseline['grading']['rate_upper']),
        )
        self.assert_rate_and_denominator(record)

    def find_case(self, kind, predicate=None):
        for index, (case, answer) in enumerate(zip(self.task.context['cases'], self.answers)):
            if case['kind'] == kind and (predicate is None or predicate(answer)):
                return index
        self.fail(f'No generated {kind} case matched predicate')

    def test_unmodified_controls_pass_and_preserve_work_counters(self):
        cases = self.task.context['cases']
        for plan in ('cached', 'index'):
            with self.subTest(plan=plan):
                record, changed = self.run_candidate(plan)
                self.assertEqual(changed, [])
                self.assert_common_comparison(record, plan)
                grading = record['grading']
                self.assertEqual(grading['issues'], [])
                self.assertEqual(grading['correct'], len(cases))
                self.assertEqual(grading['tie_correct'], self.tie_count)
                self.assertEqual(grading['verified_positive'], self.positive_count)
                self.assertEqual(grading['negative_failures'], 0)
                self.assertEqual(
                    record['decision'],
                    {'choice': 'exploratory_keep', 'reason': 'bounded_correct_work_gain'},
                )
                samples = record['after']['result']['samples']
                self.assertEqual(
                    [row['input_sha256'] for row in samples],
                    [case['input_sha256'] for case in cases],
                )
                self.assertEqual(
                    [row['answer_sha256'] for row in samples],
                    [case['expected_sha256'] for case in cases],
                )
                signal = record['after']['result']['signal']
                self.assertEqual(signal['document_splits'], nn.DOCUMENTS)
                self.assertEqual(signal['nonzero_matches'], self.nonzero)
                self.assertEqual(signal['possible_pairs'], nn.DOCUMENTS * nn.CASES)
                if plan == 'cached':
                    self.assertEqual(signal['documents_examined'], nn.DOCUMENTS * nn.CASES)
                else:
                    self.assertLess(signal['documents_examined'], nn.DOCUMENTS * nn.CASES)

    def test_single_answer_faults_fail_quality_and_keep_counters(self):
        cases = self.task.context['cases']
        tie_index = self.find_case('tie', lambda answer: len(answer['ids']) >= 2)
        regular_index = self.find_case('regular', lambda answer: bool(answer['ids']))
        negative_index = self.find_case('negative', lambda answer: not answer['ids'])

        wrong_label = lambda answer: next(label for label in nn.LABELS if label != answer['label'])
        faults = [
            (
                'tie_swapped_ids_right_class',
                tie_index,
                lambda answer: {
                    'ids': [answer['ids'][1], answer['ids'][0], *answer['ids'][2:]],
                    'label': answer['label'],
                },
                self.tie_count - 1,
                self.positive_count - 1,
                0,
            ),
            (
                'regular_correct_ids_wrong_class',
                regular_index,
                lambda answer: {
                    'ids': list(answer['ids']),
                    'label': wrong_label(answer),
                },
                self.tie_count,
                self.positive_count - 1,
                0,
            ),
            (
                'regular_missing_match',
                regular_index,
                lambda _answer: {'ids': [], 'label': None},
                self.tie_count,
                self.positive_count - 1,
                0,
            ),
            (
                'negative_spurious_match',
                negative_index,
                lambda _answer: {'ids': [0], 'label': self.task.docs[0][0]},
                self.tie_count,
                self.positive_count,
                1,
            ),
        ]

        for plan in ('cached', 'index'):
            control, _ = self.run_candidate(plan)
            control_signal = control['after']['result']['signal']
            for name, target_index, fault_fn, expected_tie_ok, expected_verified, expected_neg_fail in faults:
                with self.subTest(plan=plan, fault=name):
                    record, changed = self.run_candidate(plan, target_index=target_index, fault_fn=fault_fn)
                    idx, original_answer, faulty_answer = changed[0]
                    self.assertEqual(idx, target_index)
                    self.assertEqual(original_answer, self.answers[target_index])
                    self.assertNotEqual(faulty_answer, original_answer)
                    if name == 'tie_swapped_ids_right_class':
                        self.assertEqual(sorted(faulty_answer['ids']), sorted(original_answer['ids']))
                        self.assertEqual(faulty_answer['label'], original_answer['label'])
                    elif name == 'regular_correct_ids_wrong_class':
                        self.assertEqual(faulty_answer['ids'], original_answer['ids'])
                        self.assertNotEqual(faulty_answer['label'], original_answer['label'])

                    self.assert_common_comparison(record, plan, expected_signal=control_signal)
                    grading = record['grading']
                    self.assertEqual(grading['issues'], ['quality_failed'])
                    self.assertEqual(grading['correct'], len(cases) - 1)
                    self.assertEqual(grading['tie_correct'], expected_tie_ok)
                    self.assertEqual(grading['verified_positive'], expected_verified)
                    self.assertEqual(grading['negative_failures'], expected_neg_fail)
                    self.assertEqual(
                        record['decision'],
                        {'choice': 'reject_candidate', 'reason': 'quality_failed'},
                    )

                    samples = record['after']['result']['samples']
                    for i, (sample, case) in enumerate(zip(samples, cases)):
                        self.assertEqual(sample['input_sha256'], case['input_sha256'])
                        if i == target_index:
                            self.assertEqual(sample['answer_sha256'], core.digest(faulty_answer))
                            self.assertNotEqual(sample['answer_sha256'], case['expected_sha256'])
                        else:
                            self.assertEqual(sample['answer_sha256'], case['expected_sha256'])


if __name__ == '__main__':
    unittest.main()
