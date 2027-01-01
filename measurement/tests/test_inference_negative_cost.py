"""Regression tests for when accumulating negative-control cost changes the winner.

All captures, clocks, machines and digests in this file are synthetic dry-run fixtures.
"""
from copy import deepcopy
from fractions import Fraction
import unittest

from measurement import digest
from measurement.inference import VERDICT, verify
from measurement.tests.test_inference import SECOND, fixture
from measurement.tests.support import h


MINUTE = 60 * SECOND
POS_COUNT = 2
BASE_POS_NS = 600_000_000
CAND_POS_NS = 300_000_000
BASE_NEG_NS = 100_000_000
CAND_NEG_NS = 300_000_000
TIME_ERROR_NS = 100_000_000


def exact_rate(verified, occupied_ns):
    """Independently compute the exact reduced [numerator, denominator] vu/min ratio."""
    value = Fraction(MINUTE * verified, occupied_ns)
    return [value.numerator, value.denominator]


def build_packet(negative_count, *, time_error_ns=TIME_ERROR_NS,
                 base_overhead_ns=0, cand_overhead_ns=0,
                 base_wrong_negative=None, cand_wrong_negative=None,
                 occupied_limit=4 * SECOND):
    """Start from test_inference.fixture and rebuild a dry-run packet with controls.

    Both arms execute the same ordered positives and independently identified
    negative controls. Recomputes all downstream commitments while keeping
    every probe qualified.
    """
    packet = fixture(origin='dry_run', realm='fixture', occupied_limit=occupied_limit)
    contract = packet['contract']
    cap = packet['capability']

    cases = [
        {'input_sha256': h(f'positive {i} input'),
         'expected_sha256': h(f'positive {i} answer'),
         'positive': True}
        for i in range(POS_COUNT)
    ]
    cases.extend(
        {'input_sha256': h(f'negative control {i} input'),
         'expected_sha256': h(f'negative control {i} answer'),
         'positive': False}
        for i in range(negative_count)
    )
    contract['cases'] = cases

    # Keep every profile probe qualified against the first positive answer.
    first_answer = cases[0]['expected_sha256']
    for profile in cap['profiles']:
        profile['probe_answer_sha256'] = first_answer

    cap['contract_sha256'] = digest(contract)
    cap_sha = digest(cap)
    contract_sha = digest(contract)

    def make_samples(pos_ns, neg_ns, wrong_neg_index):
        rows = []
        neg_idx = 0
        for case in cases:
            if case['positive']:
                latency = pos_ns
                answer = case['expected_sha256']
            else:
                latency = neg_ns
                answer = (h(f'wrong negative {neg_idx} answer')
                          if wrong_neg_index == neg_idx
                          else case['expected_sha256'])
                neg_idx += 1
            rows.append({'input_sha256': case['input_sha256'],
                         'answer_sha256': answer,
                         'latency_ns': latency})
        return rows

    base_samples = make_samples(BASE_POS_NS, BASE_NEG_NS, base_wrong_negative)
    cand_samples = make_samples(CAND_POS_NS, CAND_NEG_NS, cand_wrong_negative)

    base_occupied = sum(r['latency_ns'] for r in base_samples) + base_overhead_ns
    cand_occupied = sum(r['latency_ns'] for r in cand_samples) + cand_overhead_ns

    base_profile = next(p for p in cap['profiles'] if (p['backend'], p['batch']) == ('cpu', 1))
    cand_profile = next(p for p in cap['profiles'] if (p['backend'], p['batch']) == ('cuda', 2))

    base = packet['baseline']
    base['contract_sha256'] = contract_sha
    base['capability_sha256'] = cap_sha
    base['result'].update(
        profile_sha256=digest(base_profile),
        occupied_ns=base_occupied,
        time_error_ns=time_error_ns,
        samples=base_samples,
    )

    cand = packet['candidate']
    cand['baseline_sha256'] = digest(base)
    cand_run = cand['run']
    cand_run['contract_sha256'] = contract_sha
    cand_run['capability_sha256'] = cap_sha
    cand_run['result'].update(
        profile_sha256=digest(cand_profile),
        occupied_ns=cand_occupied,
        time_error_ns=time_error_ns,
        samples=cand_samples,
    )
    return packet


class NegativeControlCostTests(unittest.TestCase):
    def assert_public_fixture_verdict(self, verdict):
        self.assertEqual(verdict['schema'], VERDICT)
        self.assertEqual(verdict['origins'], {
            'capability': 'dry_run',
            'baseline': 'dry_run',
            'candidate': 'dry_run',
        })
        self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(verdict['support'], {
            'status': 'supported',
            'backend': 'cuda',
            'reasons': ['requested_probe_match'],
        })
        self.assertEqual(
            (verdict['action'], verdict['device_authority'],
             verdict['restoration'], verdict['confirmation']),
            ('none', 'none', 'not_verified', 'not_verified'),
        )

    def assert_arm_metrics(self, arm_metrics, *, sample_count, verified,
                           negative_failures, occupied_ns, time_error_ns,
                           max_latency_ns, peak_bytes=4096):
        self.assertEqual(arm_metrics, {
            'samples': sample_count,
            'verified_positive': verified,
            'negative_failures': negative_failures,
            'max_latency_ns': max_latency_ns,
            'peak_bytes': peak_bytes,
            'occupied_ns': occupied_ns,
            'time_error_ns': time_error_ns,
            'vu_per_min_ratio': exact_rate(verified, occupied_ns),
            'rate_lower': exact_rate(verified, occupied_ns + time_error_ns),
            'rate_upper': exact_rate(verified, occupied_ns - time_error_ns),
        })

    def test_accumulating_controls_progress_from_gain_to_uncertainty_tie_and_loss(self):
        scenarios = [
            # (negative_count, decision, reason)
            (1, 'prefer_candidate', 'bounded_correct_work_gain'),
            (2, 'keep_incumbent', 'gain_within_uncertainty'),
            (3, 'keep_incumbent', 'no_useful_rate_gain'),
            (4, 'keep_incumbent', 'no_useful_rate_gain'),
        ]
        prev_base_rate = None
        prev_cand_rate = None
        for neg_count, expected_decision, expected_reason in scenarios:
            with self.subTest(negative_count=neg_count):
                packet = build_packet(neg_count)
                saved = deepcopy(packet)
                verdict = verify(packet)
                self.assertEqual(packet, saved)
                self.assert_public_fixture_verdict(verdict)
                self.assertEqual(verdict['decision'], expected_decision)
                self.assertEqual(verdict['reasons'], [expected_reason])

                base_occ = POS_COUNT * BASE_POS_NS + neg_count * BASE_NEG_NS
                cand_occ = POS_COUNT * CAND_POS_NS + neg_count * CAND_NEG_NS
                self.assert_arm_metrics(
                    verdict['metrics']['baseline'],
                    sample_count=POS_COUNT + neg_count,
                    verified=POS_COUNT,
                    negative_failures=0,
                    occupied_ns=base_occ,
                    time_error_ns=TIME_ERROR_NS,
                    max_latency_ns=BASE_POS_NS,
                )
                self.assert_arm_metrics(
                    verdict['metrics']['candidate'],
                    sample_count=POS_COUNT + neg_count,
                    verified=POS_COUNT,
                    negative_failures=0,
                    occupied_ns=cand_occ,
                    time_error_ns=TIME_ERROR_NS,
                    max_latency_ns=CAND_POS_NS,
                )

                base_rate = Fraction(*verdict['metrics']['baseline']['vu_per_min_ratio'])
                cand_rate = Fraction(*verdict['metrics']['candidate']['vu_per_min_ratio'])
                cand_lower = Fraction(*verdict['metrics']['candidate']['rate_lower'])
                base_upper = Fraction(*verdict['metrics']['baseline']['rate_upper'])

                if neg_count == 1:
                    self.assertGreater(cand_lower, base_upper)
                elif neg_count == 2:
                    self.assertGreater(cand_rate, base_rate)
                    self.assertEqual(cand_lower, base_upper)
                elif neg_count == 3:
                    self.assertEqual(cand_occ, base_occ)
                    self.assertEqual(cand_rate, base_rate)
                else:
                    self.assertGreater(cand_occ, base_occ)
                    self.assertLess(cand_rate, base_rate)

                if prev_base_rate is not None:
                    self.assertLess(base_rate, prev_base_rate)
                    self.assertLess(cand_rate, prev_cand_rate)
                prev_base_rate, prev_cand_rate = base_rate, cand_rate

    def test_both_arms_pay_every_control_without_earning_verified_units(self):
        base_case = verify(build_packet(0))
        self.assert_public_fixture_verdict(base_case)
        self.assertEqual(base_case['decision'], 'prefer_candidate')
        base_occ_0 = base_case['metrics']['baseline']['occupied_ns']
        cand_occ_0 = base_case['metrics']['candidate']['occupied_ns']
        self.assertEqual(base_occ_0, POS_COUNT * BASE_POS_NS)
        self.assertEqual(cand_occ_0, POS_COUNT * CAND_POS_NS)

        for neg_count in (1, 2, 3, 4):
            with self.subTest(negative_count=neg_count):
                verdict = verify(build_packet(neg_count))
                self.assertEqual(verdict['metrics']['baseline']['verified_positive'], POS_COUNT)
                self.assertEqual(verdict['metrics']['candidate']['verified_positive'], POS_COUNT)
                self.assertEqual(
                    verdict['metrics']['baseline']['occupied_ns'],
                    base_occ_0 + neg_count * BASE_NEG_NS,
                )
                self.assertEqual(
                    verdict['metrics']['candidate']['occupied_ns'],
                    cand_occ_0 + neg_count * CAND_NEG_NS,
                )

    def test_incorrect_control_changes_disposition_despite_candidate_speed(self):
        cases = [
            ('candidate_only', None, 0, 'reject_candidate', ['candidate_quality_failed'], 0, 1),
            ('baseline_only', 0, None, 'hold', ['baseline_quality_failed'], 1, 0),
            ('both_arms', 0, 0, 'hold', ['baseline_quality_failed'], 1, 1),
        ]
        for label, base_wrong, cand_wrong, decision, reasons, base_neg_fail, cand_neg_fail in cases:
            with self.subTest(case=label):
                packet = build_packet(
                    1,
                    base_wrong_negative=base_wrong,
                    cand_wrong_negative=cand_wrong,
                )
                verdict = verify(packet)
                self.assert_public_fixture_verdict(verdict)
                self.assertEqual((verdict['decision'], verdict['reasons']), (decision, reasons))

                base_occ = POS_COUNT * BASE_POS_NS + BASE_NEG_NS
                cand_occ = POS_COUNT * CAND_POS_NS + CAND_NEG_NS
                self.assert_arm_metrics(
                    verdict['metrics']['baseline'],
                    sample_count=POS_COUNT + 1,
                    verified=POS_COUNT,
                    negative_failures=base_neg_fail,
                    occupied_ns=base_occ,
                    time_error_ns=TIME_ERROR_NS,
                    max_latency_ns=BASE_POS_NS,
                )
                self.assert_arm_metrics(
                    verdict['metrics']['candidate'],
                    sample_count=POS_COUNT + 1,
                    verified=POS_COUNT,
                    negative_failures=cand_neg_fail,
                    occupied_ns=cand_occ,
                    time_error_ns=TIME_ERROR_NS,
                    max_latency_ns=CAND_POS_NS,
                )
                # Raw speed still favors the candidate even when quality fails.
                self.assertGreater(
                    Fraction(*verdict['metrics']['candidate']['rate_lower']),
                    Fraction(*verdict['metrics']['baseline']['rate_upper']),
                )

    def test_occupancy_beyond_summed_sample_time_flips_winner(self):
        base_overhead = 100_000_000
        cand_overhead = 600_000_000
        packet = build_packet(
            1,
            base_overhead_ns=base_overhead,
            cand_overhead_ns=cand_overhead,
        )
        base_sample_sum = sum(r['latency_ns'] for r in packet['baseline']['result']['samples'])
        cand_sample_sum = sum(r['latency_ns'] for r in packet['candidate']['run']['result']['samples'])
        self.assertLess(cand_sample_sum, base_sample_sum)
        self.assertGreater(base_sample_sum + base_overhead, base_sample_sum)
        self.assertGreater(cand_sample_sum + cand_overhead, cand_sample_sum)

        verdict = verify(packet)
        self.assert_public_fixture_verdict(verdict)
        self.assertEqual(verdict['decision'], 'keep_incumbent')
        self.assertEqual(verdict['reasons'], ['no_useful_rate_gain'])

        self.assert_arm_metrics(
            verdict['metrics']['baseline'],
            sample_count=POS_COUNT + 1,
            verified=POS_COUNT,
            negative_failures=0,
            occupied_ns=base_sample_sum + base_overhead,
            time_error_ns=TIME_ERROR_NS,
            max_latency_ns=BASE_POS_NS,
        )
        self.assert_arm_metrics(
            verdict['metrics']['candidate'],
            sample_count=POS_COUNT + 1,
            verified=POS_COUNT,
            negative_failures=0,
            occupied_ns=cand_sample_sum + cand_overhead,
            time_error_ns=TIME_ERROR_NS,
            max_latency_ns=CAND_POS_NS,
        )
        self.assertGreater(
            verdict['metrics']['baseline']['occupied_ns'],
            base_sample_sum,
        )
        self.assertGreater(
            verdict['metrics']['candidate']['occupied_ns'],
            cand_sample_sum,
        )

    def test_inputs_independently_identified_and_downstream_links_rebound(self):
        packet = build_packet(4)
        cases = packet['contract']['cases']
        inputs = [row['input_sha256'] for row in cases]
        answers = [row['expected_sha256'] for row in cases]
        self.assertTrue(cases[0]['positive'])
        self.assertEqual(len(set(inputs)), len(cases))
        self.assertEqual(len(set(answers)), len(cases))
        self.assertEqual(
            [row['input_sha256'] for row in packet['baseline']['result']['samples']],
            inputs,
        )
        self.assertEqual(
            [row['input_sha256'] for row in packet['candidate']['run']['result']['samples']],
            inputs,
        )

        # Verify distinct probe captures and benchmark captures.
        probe_captures = [
            p['probe_capture_sha256'] for p in packet['capability']['profiles']
        ]
        bench_captures = [
            packet['baseline']['result']['capture_sha256'],
            packet['candidate']['run']['result']['capture_sha256'],
        ]
        self.assertEqual(len(set(probe_captures + bench_captures)),
                         len(probe_captures) + len(bench_captures))

        # Stale downstream commitments are still held by the verifier.
        stale_seal = deepcopy(packet)
        stale_seal['candidate']['baseline_sha256'] = h('stale baseline seal')
        held = verify(stale_seal)
        self.assertEqual((held['decision'], held['reasons']),
                         ('hold', ['baseline_seal_mismatch']))
        self.assertEqual((held['benchmark_admissibility'], held['metrics']),
                         ('inadmissible', None))

        stale_cap = deepcopy(packet)
        stale_cap['capability']['contract_sha256'] = h('stale contract digest')
        held = verify(stale_cap)
        self.assertEqual((held['decision'], held['reasons']),
                         ('hold', ['capability_contract_mismatch']))
        self.assertEqual((held['benchmark_admissibility'], held['metrics']),
                         ('inadmissible', None))


if __name__ == '__main__':
    unittest.main()
