"""Offline tests for fixed total timing error redistributed across arms.

All packets are synthetic fixture-realm inputs verified without live pins or
external execution.
"""

from copy import deepcopy
from fractions import Fraction
import unittest

from measurement import digest
from measurement.inference import PAIR, verify
from measurement.tests.support import h


NS_PER_MIN = 60_000_000_000
U64_MAX = 2**64 - 1


def _ratio(value):
    return [value.numerator, value.denominator]


def _expected_rates(positive, occupied_ns, time_error_ns):
    """Independently derive exact point, lower, and upper VU/min ratios."""
    numerator = NS_PER_MIN * positive
    return {
        'vu_per_min_ratio': _ratio(Fraction(numerator, occupied_ns)),
        'rate_lower': _ratio(Fraction(numerator, occupied_ns + time_error_ns)),
        'rate_upper': _ratio(Fraction(numerator, occupied_ns - time_error_ns)),
    }


def _packet(*, base_occupied_ns, cand_occupied_ns, base_error_ns, cand_error_ns,
            base_latency_ns, cand_latency_ns, max_latency_ns, max_occupied_ns,
            positive_cases=2, negative_cases=1):
    """Build a sealed fixture packet with identical correct work on both arms."""
    cases = [
        {
            'input_sha256': h(f'alloc positive input {i}'),
            'expected_sha256': h(f'alloc positive answer {i}'),
            'positive': True,
        }
        for i in range(positive_cases)
    ] + [
        {
            'input_sha256': h(f'alloc negative input {i}'),
            'expected_sha256': h(f'alloc negative answer {i}'),
            'positive': False,
        }
        for i in range(negative_cases)
    ]
    contract = {
        'context_sha256': h('alloc experiment context'),
        'workload_sha256': h('alloc workload'),
        'model_sha256': h('alloc model'),
        'rubric_sha256': h('alloc rubric'),
        'seed': 29,
        'units': {'time': 'ns', 'memory': 'byte', 'work': 'verified_positive'},
        'cases': cases,
        'max_latency_ns': max_latency_ns,
        'max_occupied_ns': max_occupied_ns,
        'max_peak_bytes': 8192,
        'max_batch': 4,
    }
    first_answer = cases[0]['expected_sha256']
    profiles = [
        {
            'backend': 'cpu',
            'batch': 1,
            'target_sha256': h('alloc cpu target'),
            'runtime_sha256': h('alloc cpu runtime'),
            'probe_capture_sha256': h('alloc cpu 1 probe capture'),
            'probe_answer_sha256': first_answer,
        },
        {
            'backend': 'cpu',
            'batch': 2,
            'target_sha256': h('alloc cpu target'),
            'runtime_sha256': h('alloc cpu runtime'),
            'probe_capture_sha256': h('alloc cpu 2 probe capture'),
            'probe_answer_sha256': first_answer,
        },
    ]
    capability = {
        'machine_sha256': h('alloc machine'),
        'environment_sha256': h('alloc environment'),
        'contract_sha256': digest(contract),
        'origin': 'dry_run',
        'profiles': profiles,
    }

    def run(lane, profile_index, occupied_ns, error_ns, latency_ns):
        return {
            'contract_sha256': digest(contract),
            'capability_sha256': digest(capability),
            'origin': 'dry_run',
            'outcome': 'completed',
            'result': {
                'profile_sha256': digest(profiles[profile_index]),
                'capture_sha256': h(f'alloc {lane} capture'),
                'occupied_ns': occupied_ns,
                'time_error_ns': error_ns,
                'peak_bytes': 4096,
                'samples': [
                    {
                        'input_sha256': case['input_sha256'],
                        'answer_sha256': case['expected_sha256'],
                        'latency_ns': latency_ns,
                    }
                    for case in cases
                ],
            },
        }

    baseline = run('baseline', 0, base_occupied_ns, base_error_ns, base_latency_ns)
    candidate_run = run('candidate', 1, cand_occupied_ns, cand_error_ns, cand_latency_ns)
    return {
        'schema': PAIR,
        'realm': 'fixture',
        'contract': contract,
        'capability': capability,
        'baseline': baseline,
        'candidate': {
            'backend': 'cpu',
            'batch': 2,
            'baseline_sha256': digest(baseline),
            'run': candidate_run,
        },
    }


class InferenceErrorAllocationTests(unittest.TestCase):
    def assert_fixture_verdict(self, packet, *, decision, reasons,
                               base_occupied_ns, cand_occupied_ns,
                               base_error_ns, cand_error_ns, positive=2):
        saved = deepcopy(packet)
        verdict = verify(packet)
        self.assertEqual(packet, saved)
        self.assertEqual(verdict['decision'], decision)
        self.assertEqual(verdict['reasons'], reasons)
        self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(verdict['action'], 'none')
        self.assertEqual(verdict['device_authority'], 'none')
        self.assertEqual(verdict['restoration'], 'not_verified')
        self.assertEqual(verdict['confirmation'], 'not_verified')

        for lane, occupied_ns, error_ns in (
            ('baseline', base_occupied_ns, base_error_ns),
            ('candidate', cand_occupied_ns, cand_error_ns),
        ):
            expected = _expected_rates(positive, occupied_ns, error_ns)
            metrics = verdict['metrics'][lane]
            self.assertEqual(metrics['verified_positive'], positive)
            self.assertEqual(metrics['negative_failures'], 0)
            self.assertEqual(metrics['occupied_ns'], occupied_ns)
            self.assertEqual(metrics['time_error_ns'], error_ns)
            for key, value in expected.items():
                self.assertEqual(metrics[key], value)
        return verdict

    def test_one_tick_gap_strict_separation_invariant_across_error_allocation(self):
        total_error = 6
        base_occupied = 10_000
        cand_occupied = base_occupied - total_error - 1  # 9_993: one-tick gap
        generous_latency = 4_000
        generous_occupied = 20_000

        seen_intervals = set()
        for base_error in range(total_error + 1):
            cand_error = total_error - base_error
            with self.subTest(base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=generous_latency,
                    max_occupied_ns=generous_occupied,
                )
                verdict = self.assert_fixture_verdict(
                    packet,
                    decision='prefer_candidate',
                    reasons=['bounded_correct_work_gain'],
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )
                base_m = verdict['metrics']['baseline']
                cand_m = verdict['metrics']['candidate']
                self.assertGreater(
                    Fraction(*cand_m['rate_lower']),
                    Fraction(*base_m['rate_upper']),
                )
                self.assertEqual(cand_occupied + cand_error, base_occupied - base_error - 1)
                seen_intervals.add((
                    tuple(base_m['rate_lower']),
                    tuple(base_m['rate_upper']),
                    tuple(cand_m['rate_lower']),
                    tuple(cand_m['rate_upper']),
                ))

        # Every allocation shifts the reported intervals, even with zero error on either arm.
        self.assertEqual(len(seen_intervals), total_error + 1)

    def test_touching_interval_stays_within_uncertainty_across_error_allocation(self):
        total_error = 6
        base_occupied = 10_000
        cand_occupied = base_occupied - total_error  # 9_994: exact touching endpoints
        generous_latency = 4_000
        generous_occupied = 20_000

        seen_intervals = set()
        for base_error in range(total_error + 1):
            cand_error = total_error - base_error
            with self.subTest(base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=generous_latency,
                    max_occupied_ns=generous_occupied,
                )
                verdict = self.assert_fixture_verdict(
                    packet,
                    decision='keep_incumbent',
                    reasons=['gain_within_uncertainty'],
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )
                base_m = verdict['metrics']['baseline']
                cand_m = verdict['metrics']['candidate']
                self.assertEqual(
                    Fraction(*cand_m['rate_lower']),
                    Fraction(*base_m['rate_upper']),
                )
                self.assertEqual(cand_occupied + cand_error, base_occupied - base_error)
                seen_intervals.add((
                    tuple(base_m['rate_lower']),
                    tuple(base_m['rate_upper']),
                    tuple(cand_m['rate_lower']),
                    tuple(cand_m['rate_upper']),
                ))

        self.assertEqual(len(seen_intervals), total_error + 1)

    def test_zero_error_on_either_arm_collapses_only_that_arms_interval(self):
        total_error = 10
        base_occupied = 10_000
        cand_occupied = base_occupied - total_error - 1

        for base_error, cand_error, point_arm, wide_arm in (
            (0, total_error, 'baseline', 'candidate'),
            (total_error, 0, 'candidate', 'baseline'),
        ):
            with self.subTest(base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=4_000,
                    max_occupied_ns=20_000,
                )
                verdict = self.assert_fixture_verdict(
                    packet,
                    decision='prefer_candidate',
                    reasons=['bounded_correct_work_gain'],
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )
                collapsed = verdict['metrics'][point_arm]
                self.assertEqual(collapsed['rate_lower'], collapsed['vu_per_min_ratio'])
                self.assertEqual(collapsed['rate_upper'], collapsed['vu_per_min_ratio'])
                wide = verdict['metrics'][wide_arm]
                self.assertLess(Fraction(*wide['rate_lower']), Fraction(*wide['vu_per_min_ratio']))
                self.assertGreater(Fraction(*wide['rate_upper']), Fraction(*wide['vu_per_min_ratio']))

    def test_tight_baseline_occupied_cap_turns_redistribution_into_hold(self):
        total_error = 6
        base_occupied = 10_000
        cand_occupied = base_occupied - total_error - 1  # 9_993: one-tick gap
        max_occupied = base_occupied + 3  # passes at base_error=3, fails at base_error=4

        cases = (
            (3, 3, 'prefer_candidate', ['bounded_correct_work_gain']),
            (4, 2, 'hold', ['baseline_resource_limit']),
        )
        for base_error, cand_error, decision, reasons in cases:
            with self.subTest(base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=4_000,
                    max_occupied_ns=max_occupied,
                )
                self.assert_fixture_verdict(
                    packet,
                    decision=decision,
                    reasons=reasons,
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )

    def test_tight_candidate_occupied_cap_turns_redistribution_into_rejection(self):
        total_error = 20
        base_occupied = 10_000
        cand_occupied = 9_990  # within uncertainty band, so error shift crosses shared cap
        max_occupied = 10_005

        cases = (
            (6, 14, 'hold', ['baseline_resource_limit']),
            (5, 15, 'keep_incumbent', ['gain_within_uncertainty']),
            (4, 16, 'reject_candidate', ['candidate_resource_limit']),
        )
        for base_error, cand_error, decision, reasons in cases:
            with self.subTest(base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=4_000,
                    max_occupied_ns=max_occupied,
                )
                self.assert_fixture_verdict(
                    packet,
                    decision=decision,
                    reasons=reasons,
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )

    def test_tight_latency_cap_causes_baseline_hold_or_candidate_rejection(self):
        total_error = 6
        base_occupied = 10_000
        cand_occupied = base_occupied - total_error - 1  # one-tick gap

        # Baseline latency hits the cap when one tick moves from candidate to baseline.
        for base_error, cand_error, decision, reasons in (
            (3, 3, 'prefer_candidate', ['bounded_correct_work_gain']),
            (4, 2, 'hold', ['baseline_latency_limit']),
        ):
            with self.subTest(arm='baseline', base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=2_000,
                    cand_latency_ns=1_000,
                    max_latency_ns=2_003,
                    max_occupied_ns=20_000,
                )
                self.assert_fixture_verdict(
                    packet,
                    decision=decision,
                    reasons=reasons,
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )

        # Candidate latency hits the cap when one tick moves from baseline to candidate.
        for base_error, cand_error, decision, reasons in (
            (3, 3, 'prefer_candidate', ['bounded_correct_work_gain']),
            (2, 4, 'reject_candidate', ['candidate_latency_limit']),
        ):
            with self.subTest(arm='candidate', base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=1_000,
                    cand_latency_ns=2_000,
                    max_latency_ns=2_003,
                    max_occupied_ns=20_000,
                )
                self.assert_fixture_verdict(
                    packet,
                    decision=decision,
                    reasons=reasons,
                    base_occupied_ns=base_occupied,
                    cand_occupied_ns=cand_occupied,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )

    def test_exact_fractions_above_float_integer_precision(self):
        # Above 2**53, adjacent integers collapse under IEEE-754 float64.
        high_base = 2**53 + 21
        total_error = 10
        sample_latency = 2**50
        generous_latency = 2**51
        generous_occupied = high_base + total_error + 100
        self.assertLess(generous_occupied, U64_MAX)

        # One-tick gap stays strictly separated even when float64 endpoints match.
        gap_cand = high_base - total_error - 1
        for base_error in (0, 5, total_error):
            cand_error = total_error - base_error
            with self.subTest(case='one_tick_gap', base_error=base_error, cand_error=cand_error):
                if base_error == 0:
                    self.assertEqual(
                        float(gap_cand + cand_error),
                        float(high_base - base_error),
                    )
                packet = _packet(
                    base_occupied_ns=high_base,
                    cand_occupied_ns=gap_cand,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=sample_latency,
                    cand_latency_ns=sample_latency,
                    max_latency_ns=generous_latency,
                    max_occupied_ns=generous_occupied,
                )
                verdict = self.assert_fixture_verdict(
                    packet,
                    decision='prefer_candidate',
                    reasons=['bounded_correct_work_gain'],
                    base_occupied_ns=high_base,
                    cand_occupied_ns=gap_cand,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )
                self.assertGreater(
                    Fraction(*verdict['metrics']['candidate']['rate_lower']),
                    Fraction(*verdict['metrics']['baseline']['rate_upper']),
                )

        # Touching interval at the same scale stays within uncertainty.
        touch_cand = high_base - total_error
        for base_error in (0, 5, total_error):
            cand_error = total_error - base_error
            with self.subTest(case='touching', base_error=base_error, cand_error=cand_error):
                packet = _packet(
                    base_occupied_ns=high_base,
                    cand_occupied_ns=touch_cand,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                    base_latency_ns=sample_latency,
                    cand_latency_ns=sample_latency,
                    max_latency_ns=generous_latency,
                    max_occupied_ns=generous_occupied,
                )
                verdict = self.assert_fixture_verdict(
                    packet,
                    decision='keep_incumbent',
                    reasons=['gain_within_uncertainty'],
                    base_occupied_ns=high_base,
                    cand_occupied_ns=touch_cand,
                    base_error_ns=base_error,
                    cand_error_ns=cand_error,
                )
                self.assertEqual(
                    Fraction(*verdict['metrics']['candidate']['rate_lower']),
                    Fraction(*verdict['metrics']['baseline']['rate_upper']),
                )


if __name__ == '__main__':
    unittest.main()
