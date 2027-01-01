"""Synthetic fixture tests separating occupied time from per-request deadlines."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import unittest

from measurement import canonical, digest
from measurement.inference import VERDICT, verify
from measurement.tests.support import h
from measurement.tests.test_inference import fixture


SECOND = 1_000_000_000
MAX_LATENCY_NS = SECOND
MAX_OCCUPIED_NS = 4 * SECOND
TIME_ERROR_NS = 50_000_000
LATENCY_CAP_NS = MAX_LATENCY_NS - TIME_ERROR_NS  # 950_000_000
TOTAL_SAMPLE_LATENCY_NS = 2 * SECOND
BASELINE_OCCUPIED_NS = 3 * SECOND
CANDIDATE_OCCUPIED_NS = 2_200_000_000
REPO_ROOT = Path(__file__).resolve().parents[2]

BALANCED = [500_000_000, 500_000_000, 500_000_000, 500_000_000]
AT_CAP = {
    'slowest_first': [LATENCY_CAP_NS, 350_000_000, 350_000_000, 350_000_000],
    'slowest_last': [350_000_000, 350_000_000, 350_000_000, LATENCY_CAP_NS],
    'slowest_negative': [350_000_000, LATENCY_CAP_NS, 350_000_000, 350_000_000],
    'tied_maxima': [LATENCY_CAP_NS, 50_000_000, 50_000_000, LATENCY_CAP_NS],
}
OVER_CAP = {
    'slowest_first': [LATENCY_CAP_NS + 1, 349_999_999, 350_000_000, 350_000_000],
    'slowest_last': [350_000_000, 350_000_000, 349_999_999, LATENCY_CAP_NS + 1],
    'slowest_negative': [349_999_999, LATENCY_CAP_NS + 1, 350_000_000, 350_000_000],
    'tied_maxima': [LATENCY_CAP_NS + 1, 49_999_999, 49_999_999, LATENCY_CAP_NS + 1],
}


def exact_rate(positive, denominator_ns):
    value = Fraction(60_000_000_000 * positive, denominator_ns)
    return [value.numerator, value.denominator]


def expected_metrics(latencies, *, samples, positive, occupied_ns, time_error_ns, peak_bytes=4096):
    return {
        'samples': samples,
        'verified_positive': positive,
        'negative_failures': 0,
        'max_latency_ns': max(latencies),
        'peak_bytes': peak_bytes,
        'occupied_ns': occupied_ns,
        'time_error_ns': time_error_ns,
        'vu_per_min_ratio': exact_rate(positive, occupied_ns),
        'rate_lower': exact_rate(positive, occupied_ns + time_error_ns),
        'rate_upper': exact_rate(positive, occupied_ns - time_error_ns),
    }


def rebind(packet):
    """Refresh all downstream commitments so edited fixtures reach grading."""
    contract = packet['contract']
    capability = packet['capability']
    contract_sha = digest(contract)
    capability['contract_sha256'] = contract_sha
    capability_sha = digest(capability)
    for run, setting in ((packet['baseline'], ('cpu', 1)),
                         (packet['candidate']['run'], ('cuda', 2))):
        run['contract_sha256'] = contract_sha
        run['capability_sha256'] = capability_sha
        profile = next(row for row in capability['profiles']
                       if (row['backend'], row['batch']) == setting)
        run['result']['profile_sha256'] = digest(profile)
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def make_packet(*, baseline_latencies=BALANCED, candidate_latencies=BALANCED,
                baseline_occupied=BASELINE_OCCUPIED_NS, candidate_occupied=CANDIDATE_OCCUPIED_NS,
                baseline_error=TIME_ERROR_NS, candidate_error=TIME_ERROR_NS):
    """Build a fixture-only packet with two positive cases and two negative controls."""
    packet = fixture(origin='dry_run', realm='fixture', occupied_limit=MAX_OCCUPIED_NS)
    contract = packet['contract']
    first_positive = contract['cases'][0]
    cases = [
        first_positive,
        {'input_sha256': h('negative control one input'),
         'expected_sha256': h('negative control one answer'), 'positive': False},
        {'input_sha256': h('positive two input'),
         'expected_sha256': h('positive two answer'), 'positive': True},
        {'input_sha256': h('negative control two input'),
         'expected_sha256': h('negative control two answer'), 'positive': False},
    ]
    contract['cases'] = cases
    contract['max_latency_ns'] = MAX_LATENCY_NS
    contract['max_occupied_ns'] = MAX_OCCUPIED_NS

    for run, latencies, occupied, error in (
        (packet['baseline'], baseline_latencies, baseline_occupied, baseline_error),
        (packet['candidate']['run'], candidate_latencies, candidate_occupied, candidate_error),
    ):
        run['result']['occupied_ns'] = occupied
        run['result']['time_error_ns'] = error
        run['result']['samples'] = [
            {'input_sha256': case['input_sha256'],
             'answer_sha256': case['expected_sha256'],
             'latency_ns': latency}
            for case, latency in zip(cases, latencies)
        ]

    return rebind(packet)


def run_cli(packet):
    proc = subprocess.run(
        [sys.executable, '-B', '-m', 'measurement.inference'],
        input=canonical(packet),
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return proc


class InferenceLatencyDistributionTests(unittest.TestCase):
    def assert_verdict(self, verdict, *, decision, reasons, baseline_latencies, candidate_latencies,
                       baseline_occupied=BASELINE_OCCUPIED_NS,
                       candidate_occupied=CANDIDATE_OCCUPIED_NS):
        self.assertEqual(verdict['schema'], VERDICT)
        self.assertEqual(verdict['decision'], decision)
        self.assertEqual(verdict['reasons'], reasons)
        self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(verdict['action'], 'none')
        self.assertEqual(verdict['device_authority'], 'none')
        self.assertEqual(verdict['metrics'], {
            'baseline': expected_metrics(
                baseline_latencies, samples=4, positive=2,
                occupied_ns=baseline_occupied, time_error_ns=TIME_ERROR_NS),
            'candidate': expected_metrics(
                candidate_latencies, samples=4, positive=2,
                occupied_ns=candidate_occupied, time_error_ns=TIME_ERROR_NS),
        })

    def test_latency_distributions_hold_totals_and_answers_fixed(self):
        for group in (AT_CAP, OVER_CAP):
            for label, latencies in group.items():
                with self.subTest(label=label, maximum=max(latencies)):
                    self.assertEqual(len(latencies), 4)
                    self.assertEqual(sum(latencies), TOTAL_SAMPLE_LATENCY_NS)
                    self.assertTrue(all(value > 0 for value in latencies))
        self.assertEqual(AT_CAP['tied_maxima'][0], AT_CAP['tied_maxima'][3])
        self.assertEqual(OVER_CAP['tied_maxima'][0], OVER_CAP['tied_maxima'][3])
        self.assertEqual(sum(BALANCED), TOTAL_SAMPLE_LATENCY_NS)

    def test_candidate_at_uncertainty_adjusted_cap_prefers_candidate(self):
        for label, candidate_latencies in AT_CAP.items():
            with self.subTest(placement=label):
                packet = make_packet(candidate_latencies=candidate_latencies)
                saved = deepcopy(packet)
                verdict = verify(packet)
                self.assert_verdict(
                    verdict,
                    decision='prefer_candidate',
                    reasons=['bounded_correct_work_gain'],
                    baseline_latencies=BALANCED,
                    candidate_latencies=candidate_latencies,
                )
                self.assertEqual(verdict['metrics']['candidate']['max_latency_ns'], LATENCY_CAP_NS)
                self.assertEqual(
                    verdict['metrics']['candidate']['max_latency_ns'] + TIME_ERROR_NS,
                    MAX_LATENCY_NS,
                )
                self.assertEqual(packet, saved)

    def test_candidate_one_ns_over_cap_rejects_with_identical_rates(self):
        preferred = verify(make_packet(candidate_latencies=AT_CAP['slowest_first']))
        self.assertEqual(preferred['decision'], 'prefer_candidate')
        for label, candidate_latencies in OVER_CAP.items():
            with self.subTest(placement=label):
                packet = make_packet(candidate_latencies=candidate_latencies)
                verdict = verify(packet)
                self.assert_verdict(
                    verdict,
                    decision='reject_candidate',
                    reasons=['candidate_latency_limit'],
                    baseline_latencies=BALANCED,
                    candidate_latencies=candidate_latencies,
                )
                for field in ('vu_per_min_ratio', 'rate_lower', 'rate_upper'):
                    self.assertEqual(
                        verdict['metrics']['candidate'][field],
                        preferred['metrics']['candidate'][field],
                    )
                self.assertEqual(
                    verdict['metrics']['candidate']['max_latency_ns'] + TIME_ERROR_NS,
                    MAX_LATENCY_NS + 1,
                )

    def test_baseline_one_ns_over_cap_holds_with_identical_rates(self):
        preferred = verify(make_packet(baseline_latencies=AT_CAP['slowest_first']))
        self.assertEqual(preferred['decision'], 'prefer_candidate')
        for label, baseline_latencies in OVER_CAP.items():
            with self.subTest(placement=label):
                packet = make_packet(baseline_latencies=baseline_latencies)
                verdict = verify(packet)
                self.assert_verdict(
                    verdict,
                    decision='hold',
                    reasons=['baseline_latency_limit'],
                    baseline_latencies=baseline_latencies,
                    candidate_latencies=BALANCED,
                )
                for field in ('vu_per_min_ratio', 'rate_lower', 'rate_upper'):
                    self.assertEqual(
                        verdict['metrics']['baseline'][field],
                        preferred['metrics']['baseline'][field],
                    )
                self.assertEqual(
                    verdict['metrics']['baseline']['max_latency_ns'] + TIME_ERROR_NS,
                    MAX_LATENCY_NS + 1,
                )

    def test_same_rates_can_reject_candidate_or_hold_baseline(self):
        rejected = verify(make_packet(candidate_latencies=OVER_CAP['slowest_negative']))
        held = verify(make_packet(baseline_latencies=OVER_CAP['slowest_negative']))
        self.assert_verdict(
            rejected,
            decision='reject_candidate',
            reasons=['candidate_latency_limit'],
            baseline_latencies=BALANCED,
            candidate_latencies=OVER_CAP['slowest_negative'],
        )
        self.assert_verdict(
            held,
            decision='hold',
            reasons=['baseline_latency_limit'],
            baseline_latencies=OVER_CAP['slowest_negative'],
            candidate_latencies=BALANCED,
        )
        for lane in ('baseline', 'candidate'):
            for field in ('vu_per_min_ratio', 'rate_lower', 'rate_upper'):
                self.assertEqual(rejected['metrics'][lane][field], held['metrics'][lane][field])

    def test_unassigned_occupied_time_reverses_rate_decision_with_fixed_samples(self):
        fast = make_packet(candidate_occupied=CANDIDATE_OCCUPIED_NS)
        within_uncertainty = make_packet(candidate_occupied=2_900_000_000)
        no_gain = make_packet(candidate_occupied=BASELINE_OCCUPIED_NS)

        # Samples are byte-for-byte identical across all three packets.
        for other in (within_uncertainty, no_gain):
            self.assertEqual(other['baseline']['result']['samples'],
                             fast['baseline']['result']['samples'])
            self.assertEqual(other['candidate']['run']['result']['samples'],
                             fast['candidate']['run']['result']['samples'])

        fast_verdict = verify(fast)
        uncertain_verdict = verify(within_uncertainty)
        no_gain_verdict = verify(no_gain)

        self.assert_verdict(
            fast_verdict,
            decision='prefer_candidate',
            reasons=['bounded_correct_work_gain'],
            baseline_latencies=BALANCED,
            candidate_latencies=BALANCED,
            candidate_occupied=CANDIDATE_OCCUPIED_NS,
        )
        self.assert_verdict(
            uncertain_verdict,
            decision='keep_incumbent',
            reasons=['gain_within_uncertainty'],
            baseline_latencies=BALANCED,
            candidate_latencies=BALANCED,
            candidate_occupied=2_900_000_000,
        )
        self.assert_verdict(
            no_gain_verdict,
            decision='keep_incumbent',
            reasons=['no_useful_rate_gain'],
            baseline_latencies=BALANCED,
            candidate_latencies=BALANCED,
            candidate_occupied=BASELINE_OCCUPIED_NS,
        )
        # Candidate's lower bound equals baseline's upper bound at 2.9s occupied.
        self.assertEqual(
            Fraction(*uncertain_verdict['metrics']['candidate']['rate_lower']),
            Fraction(*uncertain_verdict['metrics']['baseline']['rate_upper']),
        )

    def test_representative_cli_cases_match_api(self):
        cases = [
            ('at_cap_tied', make_packet(candidate_latencies=AT_CAP['tied_maxima'])),
            ('candidate_over_cap_negative',
             make_packet(candidate_latencies=OVER_CAP['slowest_negative'])),
            ('baseline_over_cap_first',
             make_packet(baseline_latencies=OVER_CAP['slowest_first'])),
            ('unassigned_occupied_reverses_rate',
             make_packet(candidate_occupied=2_900_000_000)),
        ]
        for label, packet in cases:
            with self.subTest(case=label):
                api_verdict = verify(packet)
                proc = run_cli(packet)
                self.assertEqual(proc.returncode, 0)
                self.assertEqual(proc.stderr, b'')
                cli_verdict = json.loads(proc.stdout.decode('utf-8'))
                self.assertEqual(cli_verdict, api_verdict)
                self.assertEqual(cli_verdict['benchmark_admissibility'], 'fixture_only')


if __name__ == '__main__':
    unittest.main()
