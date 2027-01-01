"""Cross-arm and unrelated probe capture reuse checks for measurement.inference.

All packets, captures, clocks and profiles in this file are synthetic dry-run fixtures.
"""
from copy import deepcopy
import json
import unittest

from measurement import digest
from measurement.inference import verify
from measurement.tests.support import h
from measurement.tests.test_inference import fixture


class CrossArmCaptureReuseTests(unittest.TestCase):
    def rebind(self, packet, *, baseline_setting, candidate_setting):
        """Recompute downstream commitments, including the baseline seal."""
        contract, cap = packet['contract'], packet['capability']
        contract_sha = digest(contract)
        cap['contract_sha256'] = contract_sha
        cap_sha = digest(cap)
        for run, setting in ((packet['baseline'], baseline_setting),
                             (packet['candidate']['run'], candidate_setting)):
            run['contract_sha256'] = contract_sha
            run['capability_sha256'] = cap_sha
            profile = next(row for row in cap['profiles']
                           if (row['backend'], row['batch']) == setting)
            run['result']['profile_sha256'] = digest(profile)
        packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
        return packet

    def profile(self, packet, setting):
        return next(row for row in packet['capability']['profiles']
                    if (row['backend'], row['batch']) == setting)

    def all_captures(self, packet):
        captures = [row['probe_capture_sha256'] for row in packet['capability']['profiles']
                    if row['probe_capture_sha256'] is not None]
        captures.append(packet['baseline']['result']['capture_sha256'])
        captures.append(packet['candidate']['run']['result']['capture_sha256'])
        return captures

    def assert_held_capture_reuse(self, packet, reason, *, expected_support, forbidden_captures):
        verdict = verify(packet)
        self.assertEqual((verdict['decision'], verdict['reasons']), ('hold', [reason]))
        self.assertEqual(verdict['origins'], {'capability': 'dry_run', 'baseline': 'dry_run', 'candidate': 'dry_run'})
        self.assertEqual(verdict['benchmark_admissibility'], 'inadmissible')
        self.assertEqual(verdict['support'], expected_support)
        self.assertIsNone(verdict['metrics'])
        self.assertEqual((verdict['action'], verdict['device_authority'],
                          verdict['restoration'], verdict['confirmation']),
                         ('none', 'none', 'not_verified', 'not_verified'))
        rendered = json.dumps(verdict)
        for value in forbidden_captures:
            self.assertNotIn(value, rendered)
        return verdict

    def assert_restored(self, packet, baseline_verdict):
        restored = verify(packet)
        self.assertEqual(restored, baseline_verdict)
        self.assertEqual((restored['decision'], restored['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertEqual(restored['benchmark_admissibility'], 'fixture_only')
        self.assertEqual((restored['action'], restored['device_authority']), ('none', 'none'))
        self.assertEqual(restored['metrics'], baseline_verdict['metrics'])

    def check_cross_arm_matrix(self, packet, *, baseline_setting, candidate_setting, expected_support):
        baseline_profile = self.profile(packet, baseline_setting)
        candidate_profile = self.profile(packet, candidate_setting)
        self.assertNotEqual(baseline_setting, candidate_setting)
        self.assertNotEqual(baseline_profile['probe_capture_sha256'],
                            candidate_profile['probe_capture_sha256'])

        orig_base_capture = packet['baseline']['result']['capture_sha256']
        orig_cand_capture = packet['candidate']['run']['result']['capture_sha256']
        self.assertNotEqual(orig_base_capture, orig_cand_capture)

        # Clean baseline packet qualifies normally before any substitution.
        clean = verify(deepcopy(packet))
        self.assertEqual((clean['decision'], clean['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertEqual(clean['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(clean['support'], expected_support)
        self.assertIsNotNone(clean['metrics'])

        base_probe = baseline_profile['probe_capture_sha256']
        cand_probe = candidate_profile['probe_capture_sha256']
        forbidden = self.all_captures(packet)

        cases = (
            ('baseline_uses_candidate_probe', cand_probe, orig_cand_capture,
             'baseline_benchmark_probe_capture_reuse'),
            ('candidate_uses_baseline_probe', orig_base_capture, base_probe,
             'candidate_benchmark_probe_capture_reuse'),
            ('both_swapped_distinct', cand_probe, base_probe,
             'baseline_benchmark_probe_capture_reuse'),
        )
        for label, base_capture, cand_capture, expected_reason in cases:
            with self.subTest(case=label):
                self.assertNotEqual(base_capture, cand_capture)
                mutated = deepcopy(packet)
                mutated['baseline']['result']['capture_sha256'] = base_capture
                mutated['candidate']['run']['result']['capture_sha256'] = cand_capture
                self.rebind(mutated, baseline_setting=baseline_setting,
                            candidate_setting=candidate_setting)
                self.assert_held_capture_reuse(
                    mutated, expected_reason,
                    expected_support=expected_support,
                    forbidden_captures=forbidden,
                )

                # Restore independent benchmark captures and recompute commitments.
                mutated['baseline']['result']['capture_sha256'] = orig_base_capture
                mutated['candidate']['run']['result']['capture_sha256'] = orig_cand_capture
                self.rebind(mutated, baseline_setting=baseline_setting,
                            candidate_setting=candidate_setting)
                self.assert_restored(mutated, clean)

    def check_unrelated_answerless_probe(self, packet, *, baseline_setting, candidate_setting,
                                       expected_support):
        unrelated_a = dict(
            backend='rocm', batch=3,
            target_sha256=h('unrelated rocm target'),
            runtime_sha256=h('unrelated rocm runtime'),
            probe_capture_sha256=h('unrelated rocm capture without answer'),
            probe_answer_sha256=None,
        )
        unrelated_b = dict(
            backend='vulkan', batch=4,
            target_sha256=h('unrelated vulkan target'),
            runtime_sha256=h('unrelated vulkan runtime'),
            probe_capture_sha256=h('unrelated vulkan capture without answer'),
            probe_answer_sha256=None,
        )
        packet = deepcopy(packet)
        packet['capability']['profiles'].extend([unrelated_a, unrelated_b])
        self.rebind(packet, baseline_setting=baseline_setting,
                    candidate_setting=candidate_setting)

        orig_base_capture = packet['baseline']['result']['capture_sha256']
        orig_cand_capture = packet['candidate']['run']['result']['capture_sha256']
        clean = verify(deepcopy(packet))
        self.assertEqual((clean['decision'], clean['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertEqual(clean['support'], expected_support)

        forbidden = self.all_captures(packet)
        capture_a = unrelated_a['probe_capture_sha256']
        capture_b = unrelated_b['probe_capture_sha256']

        cases = (
            ('baseline_uses_unrelated_capture', capture_a, orig_cand_capture,
             'baseline_benchmark_probe_capture_reuse'),
            ('candidate_uses_unrelated_capture', orig_base_capture, capture_a,
             'candidate_benchmark_probe_capture_reuse'),
            ('both_use_distinct_unrelated_captures', capture_a, capture_b,
             'baseline_benchmark_probe_capture_reuse'),
        )
        for label, base_capture, cand_capture, expected_reason in cases:
            with self.subTest(case=label):
                self.assertNotEqual(base_capture, cand_capture)
                mutated = deepcopy(packet)
                mutated['baseline']['result']['capture_sha256'] = base_capture
                mutated['candidate']['run']['result']['capture_sha256'] = cand_capture
                self.rebind(mutated, baseline_setting=baseline_setting,
                            candidate_setting=candidate_setting)
                self.assert_held_capture_reuse(
                    mutated, expected_reason,
                    expected_support=expected_support,
                    forbidden_captures=forbidden,
                )

                mutated['baseline']['result']['capture_sha256'] = orig_base_capture
                mutated['candidate']['run']['result']['capture_sha256'] = orig_cand_capture
                self.rebind(mutated, baseline_setting=baseline_setting,
                            candidate_setting=candidate_setting)
                self.assert_restored(mutated, clean)

    def test_cross_arm_probe_capture_reuse_direct_candidate(self):
        packet = fixture(origin='dry_run', realm='fixture',
                         requested='cuda', accelerator='cuda', observed='cuda')
        self.check_cross_arm_matrix(
            packet,
            baseline_setting=('cpu', 1),
            candidate_setting=('cuda', 2),
            expected_support={'status': 'supported', 'backend': 'cuda',
                              'reasons': ['requested_probe_match']},
        )

    def test_cross_arm_probe_capture_reuse_cpu_fallback(self):
        packet = fixture(origin='dry_run', realm='fixture',
                         requested='cuda', accelerator=None, observed='cpu')
        self.check_cross_arm_matrix(
            packet,
            baseline_setting=('cpu', 1),
            candidate_setting=('cpu', 2),
            expected_support={'status': 'cpu_fallback', 'backend': 'cpu',
                              'reasons': ['requested_profile_missing', 'cpu_probe_match']},
        )

    def test_unrelated_answerless_probe_capture_reuse_direct_candidate(self):
        packet = fixture(origin='dry_run', realm='fixture',
                         requested='cuda', accelerator='cuda', observed='cuda')
        self.check_unrelated_answerless_probe(
            packet,
            baseline_setting=('cpu', 1),
            candidate_setting=('cuda', 2),
            expected_support={'status': 'supported', 'backend': 'cuda',
                              'reasons': ['requested_probe_match']},
        )

    def test_unrelated_answerless_probe_capture_reuse_cpu_fallback(self):
        packet = fixture(origin='dry_run', realm='fixture',
                         requested='cuda', accelerator=None, observed='cpu')
        self.check_unrelated_answerless_probe(
            packet,
            baseline_setting=('cpu', 1),
            candidate_setting=('cpu', 2),
            expected_support={'status': 'cpu_fallback', 'backend': 'cpu',
                              'reasons': ['requested_profile_missing', 'cpu_probe_match']},
        )
