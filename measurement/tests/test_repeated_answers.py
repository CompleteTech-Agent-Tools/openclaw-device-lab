"""Distinct synthetic inputs may share exact expected answer commitments."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import unittest

from measurement import canonical, digest
from measurement.inference import verify
from measurement.tests.support import h
from measurement.tests.test_inference import SECOND, fixture


def rebind(packet):
    """Recompute every commitment downstream of the edited contract."""
    contract, capability = packet['contract'], packet['capability']
    capability['contract_sha256'] = digest(contract)
    for run in (packet['baseline'], packet['candidate']['run']):
        run['contract_sha256'] = digest(contract)
        run['capability_sha256'] = digest(capability)
    for run, setting in ((packet['baseline'], ('cpu', 1)),
                         (packet['candidate']['run'], ('cuda', 2))):
        profile = next(row for row in capability['profiles']
                       if (row['backend'], row['batch']) == setting)
        run['result']['profile_sha256'] = digest(profile)
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def repeated_answer_packet():
    packet = fixture(occupied_limit=20 * SECOND)
    answers = [h('shared first probe answer'), h('negative answer'),
               h('shared first probe answer'), h('other positive answer'),
               h('negative answer')]
    positives = [True, False, True, True, False]
    cases = [dict(input_sha256=h(f'repeated input {i}'), expected_sha256=answer,
                  positive=positive)
             for i, (answer, positive) in enumerate(zip(answers, positives))]
    packet['contract']['cases'] = cases
    packet['contract']['max_latency_ns'] = SECOND
    for profile in packet['capability']['profiles']:
        profile['probe_answer_sha256'] = answers[0]
    for run in (packet['baseline'], packet['candidate']['run']):
        run['result']['samples'] = [
            dict(input_sha256=case['input_sha256'], answer_sha256=case['expected_sha256'],
                 latency_ns=SECOND // 10) for case in cases]
    packet['baseline']['result'].update(occupied_ns=10 * SECOND, time_error_ns=0)
    packet['candidate']['run']['result'].update(occupied_ns=5 * SECOND, time_error_ns=0)
    # Qualified profiles are independent of the two benchmark captures.
    return rebind(packet)


class RepeatedAnswerTests(unittest.TestCase):
    def test_shared_answers_across_interleaved_positive_and_negative_cases(self):
        packet = repeated_answer_packet()
        cases = packet['contract']['cases']
        self.assertEqual([row['positive'] for row in cases], [True, False, True, True, False])
        self.assertEqual(cases[0]['expected_sha256'], cases[2]['expected_sha256'])
        self.assertEqual(cases[1]['expected_sha256'], cases[4]['expected_sha256'])
        self.assertEqual(len({row['input_sha256'] for row in cases}), len(cases))
        for lane in (packet['baseline'], packet['candidate']['run']):
            samples = lane['result']['samples']
            self.assertEqual([row['input_sha256'] for row in samples],
                             [row['input_sha256'] for row in cases])
            self.assertEqual([row['answer_sha256'] for row in samples],
                             [row['expected_sha256'] for row in cases])

        result = verify(packet)
        self.assertEqual((result['decision'], result['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertEqual((result['metrics']['baseline']['verified_positive'],
                          result['metrics']['baseline']['negative_failures']), (3, 0))
        self.assertEqual((result['metrics']['candidate']['verified_positive'],
                          result['metrics']['candidate']['negative_failures']), (3, 0))
        self.assertEqual(result['metrics']['baseline']['vu_per_min_ratio'], [18, 1])
        self.assertEqual(result['metrics']['candidate']['vu_per_min_ratio'], [36, 1])
        self.assertEqual(result['metrics']['candidate']['occupied_ns'], 5 * SECOND)

    def test_each_bad_answer_is_counted_in_its_own_lane_and_negative_controls_earn_no_credit(self):
        # The repeated positive answer has two independent input rows. Dropping
        # or changing either row therefore reduces useful work by exactly one.
        for lane_name, row_index, answer, decision, reason, expected_failures, expected_work in (
            ('candidate', 0, None, 'reject_candidate', 'candidate_quality_failed', 0, 2),
            ('candidate', 2, h('changed shared answer'), 'reject_candidate', 'candidate_quality_failed', 0, 2),
            ('candidate', 1, None, 'reject_candidate', 'candidate_quality_failed', 1, 3),
            ('candidate', 4, h('wrong repeated negative answer'), 'reject_candidate', 'candidate_quality_failed', 1, 3),
            ('baseline', 0, None, 'hold', 'baseline_quality_failed', 0, 2),
            ('baseline', 2, h('changed shared answer'), 'hold', 'baseline_quality_failed', 0, 2),
            ('baseline', 1, None, 'hold', 'baseline_quality_failed', 1, 3),
            ('baseline', 4, h('wrong repeated negative answer'), 'hold', 'baseline_quality_failed', 1, 3),
        ):
            with self.subTest(lane=lane_name, row=row_index, answer=answer):
                packet = repeated_answer_packet()
                lane = packet['baseline'] if lane_name == 'baseline' else packet['candidate']['run']
                lane['result']['samples'][row_index]['answer_sha256'] = answer
                rebind(packet)
                result = verify(packet)
                self.assertEqual((result['decision'], result['reasons']), (decision, [reason]))
                metrics = result['metrics'][lane_name]
                self.assertEqual((metrics['verified_positive'], metrics['negative_failures']),
                                 (expected_work, expected_failures))
                numerator = expected_work * 60 * SECOND
                occupied = 10 * SECOND if lane_name == 'baseline' else 5 * SECOND
                self.assertEqual(Fraction(*metrics['vu_per_min_ratio']), Fraction(numerator, occupied))

    def test_equal_answer_input_commitments_remain_ordered_and_cli_matches_public_verifier(self):
        packet = repeated_answer_packet()
        original = verify(packet)
        samples = packet['candidate']['run']['result']['samples']
        # Rows 0 and 2 have equal answers. Swapping only their input bindings
        # leaves the answer vector unchanged but violates manifest order.
        samples[0]['input_sha256'], samples[2]['input_sha256'] = (
            samples[2]['input_sha256'], samples[0]['input_sha256'])
        swapped = verify(packet)
        self.assertEqual([row['answer_sha256'] for row in samples],
                         [row['expected_sha256'] for row in packet['contract']['cases']])
        self.assertEqual((swapped['decision'], swapped['reasons']),
                         ('hold', ['candidate_input_manifest_mismatch']))
        self.assertNotEqual(swapped, original)

        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-BEs', '-m', 'measurement.inference']
        for representative in (repeated_answer_packet(), packet):
            expected = verify(representative)
            child = subprocess.run(argv, input=canonical(representative), cwd=root,
                                   capture_output=True, timeout=15)
            self.assertEqual((child.returncode, child.stderr), (0, b''))
            self.assertEqual(json.loads(child.stdout), expected)


if __name__ == '__main__':
    unittest.main()
