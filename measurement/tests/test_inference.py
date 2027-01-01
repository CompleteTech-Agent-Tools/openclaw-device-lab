"""All captures, clocks, machines and out-of-band pins in this file are synthetic."""
from copy import deepcopy
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from measurement import Invalid, canonical, digest
from measurement.inference import LIMIT, PAIR, VERDICT, MeasurementPins, main, verify
from measurement.tests.support import Synthetic, h


SECOND = 1_000_000_000
U64_MAX = 2**64 - 1


def fixture(*, requested='cuda', accelerator='cuda', observed='cuda', accel_probe='match',
            cpu_probe='match', origin='dry_run', realm='fixture', occupied_limit=4*SECOND):
    """Small ordered known-answer workload. Digests commit only to synthetic data."""
    cases = [{'input_sha256': h(k + ' input'), 'expected_sha256': h(k + ' answer'),
              'positive': k == 'positive'} for k in ('positive', 'negative control')]
    c = dict(context_sha256=h('common experiment context'), workload_sha256=h('work'),
             model_sha256=h('revision'), rubric_sha256=h('exact output oracle'), seed=17,
             units=dict(time='ns', memory='byte', work='verified_positive'), cases=cases,
             max_latency_ns=SECOND, max_occupied_ns=occupied_limit, max_peak_bytes=8192, max_batch=4)
    profiles = []
    for name, batch, probe in [('cpu', 1, 'match'), ('cpu', 2, cpu_probe), (accelerator, 2, accel_probe)]:
        if name is None or probe == 'absent':
            continue
        profiles.append(dict(backend=name, batch=batch, target_sha256=h(name + ' target'),
                             runtime_sha256=h(name + ' runtime'),
                             probe_capture_sha256=None if probe == 'missing' else h(f'{name} {batch} capture'),
                             probe_answer_sha256=h('wrong') if probe == 'wrong' else cases[0]['expected_sha256']))
    cap = dict(machine_sha256=h('machine'), environment_sha256=h('environment'),
               contract_sha256=digest(c), origin=origin, profiles=profiles)

    def run(lane, backend, batch, occupied, latency):
        actual = next((digest(p) for p in profiles if (p['backend'], p['batch']) == (backend, batch)),
                      h('unidentified observed profile'))
        return dict(contract_sha256=digest(c), capability_sha256=digest(cap), origin=origin,
                    outcome='reported' if origin == 'measured_elsewhere' else 'completed',
                    result=dict(profile_sha256=actual, capture_sha256=h(lane + ' immutable capture'),
                                peak_bytes=4096, occupied_ns=occupied, time_error_ns=0,
                                samples=[dict(input_sha256=r['input_sha256'], answer_sha256=r['expected_sha256'],
                                              latency_ns=latency) for r in cases]))

    base = run('baseline', 'cpu', 1, 2*SECOND, SECOND//2)
    return dict(schema=PAIR, realm=realm, contract=c, capability=cap, baseline=base,
                candidate=dict(backend=requested, batch=2, baseline_sha256=digest(base),
                               run=run('candidate', observed, 2, SECOND, SECOND//4)))


class PairTests(unittest.TestCase):
    def held(self, p, reason, *, pins=None):
        v = verify(p, pins=pins)
        self.assertEqual((v['decision'], v['reasons']), ('hold', [reason]))
        self.assertEqual((v['benchmark_admissibility'], v['metrics']), ('inadmissible', None))
        return v

    def rebind(self, p, *, baseline_setting=('cpu', 1), candidate_setting=None):
        """Rebuild all downstream references after a deliberate fixture edit."""
        c, cap = p['contract'], p['capability']
        cap['contract_sha256'] = digest(c)
        cap_sha = digest(cap)
        for run in (p['baseline'], p['candidate']['run']):
            run['contract_sha256'] = digest(c)
            run['capability_sha256'] = cap_sha
        settings = (baseline_setting, candidate_setting)
        for run, setting in zip((p['baseline'], p['candidate']['run']), settings):
            if setting is None:
                continue
            profile = next(row for row in cap['profiles']
                           if (row['backend'], row['batch']) == setting)
            run['result']['profile_sha256'] = digest(profile)
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        return p

    def verify_then_mutate(self, packet, mutate, *, pins=None):
        """Mutate caller-owned nested data just after verify serializes it."""
        original_canonical = canonical
        calls = []

        def snapshot(value):
            wire = original_canonical(value)
            calls.append(None)
            if len(calls) == 1:
                mutate()
            return wire

        with patch('measurement.inference.canonical', side_effect=snapshot):
            verdict = verify(packet, pins=pins)
        self.assertEqual(len(calls), 1)
        return verdict

    def test_verify_uses_private_packet_snapshot_after_canonicalization(self):
        cases = []

        p = fixture()
        control = verify(deepcopy(p))
        cases.append((p, lambda packet=p: packet['contract']['cases'][0].update(expected_sha256=h('late answer')),
                      control, 'capability_contract_mismatch'))

        p = fixture()
        control = verify(deepcopy(p))
        cases.append((p, lambda packet=p: packet['capability']['profiles'][-1].update(
            probe_answer_sha256=h('late profile readback')), control, 'baseline_context_mismatch'))

        p = fixture()
        control = verify(deepcopy(p))
        cases.append((p, lambda packet=p: packet['candidate'].update(batch=3), control,
                      'no_qualified_candidate_profile'))

        p = fixture()
        control = verify(deepcopy(p))
        cases.append((p, lambda packet=p: packet['baseline']['result'].update(occupied_ns=3 * SECOND), control,
                      'baseline_seal_mismatch'))

        p = fixture()
        control = verify(deepcopy(p))
        cases.append((p, lambda packet=p: packet['candidate']['run']['result'].update(occupied_ns=3 * SECOND), control,
                      'no_useful_rate_gain'))

        for packet, mutate, control, altered_reason in cases:
            with self.subTest(altered_reason=altered_reason):
                saved = deepcopy(packet)
                self.assertEqual(self.verify_then_mutate(packet, mutate), control)
                self.assertNotEqual(packet, saved)
                altered = verify(packet)
                self.assertEqual((altered['decision'], altered['reasons']),
                                 (('hold', [altered_reason]) if altered_reason != 'no_useful_rate_gain'
                                  else ('keep_incumbent', [altered_reason])))

    def test_snapshot_protects_pinned_pair_and_late_fixture_repair(self):
        p = fixture(realm='live', origin='measured_here')
        pins = MeasurementPins('measured_here', digest(p['baseline']), digest(p))
        control = verify(deepcopy(p), pins=pins)
        self.assertEqual(self.verify_then_mutate(
            p, lambda: p['candidate']['run']['result'].update(peak_bytes=8192), pins=pins), control)
        self.assertEqual(verify(p, pins=pins)['reasons'], ['independent_pins_mismatch'])

        held = fixture(accel_probe='missing')
        held_control = verify(deepcopy(held))
        self.assertEqual(held_control['decision'], 'hold')

        def late_repair():
            profile = next(row for row in held['capability']['profiles']
                           if (row['backend'], row['batch']) == ('cuda', 2))
            profile['probe_capture_sha256'] = h('late matching capture')
            held['capability']['profiles'] = [
                row for row in held['capability']['profiles']
                if (row['backend'], row['batch']) != ('cuda', 2)]
            held['capability']['profiles'].append(profile)
            self.rebind(held, candidate_setting=('cuda', 2))

        self.assertEqual(self.verify_then_mutate(held, late_repair), held_control)
        self.assertEqual(verify(held)['decision'], 'prefer_candidate')

    def test_mutating_verdict_does_not_change_packet_or_later_verdict(self):
        packet = fixture()
        saved_packet = deepcopy(packet)
        expected = verify(packet)
        returned = verify(packet)
        returned['metrics']['candidate']['vu_per_min_ratio'][0] += 1
        returned['support']['reasons'].append('caller mutation')
        self.assertEqual(packet, saved_packet)
        self.assertEqual(verify(packet), expected)

    def test_known_answer_accelerator_and_exact_useful_work(self):
        p = fixture(); saved = deepcopy(p)
        r = verify(p)
        self.assertEqual(r['decision'], 'prefer_candidate')
        self.assertEqual(r['support'], {'status': 'supported', 'backend': 'cuda',
                                       'reasons': ['requested_probe_match']})
        self.assertEqual(r['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(r['metrics']['baseline']['vu_per_min_ratio'], [30, 1])
        self.assertEqual(r['metrics']['candidate']['vu_per_min_ratio'], [60, 1])
        self.assertEqual(r['metrics']['candidate']['negative_failures'], 0)
        self.assertEqual((r['action'], r['device_authority'], r['restoration'], r['confirmation']),
                         ('none', 'none', 'not_verified', 'not_verified'))
        self.assertEqual(p, saved)
        self.assertEqual(r, verify(p))
        self.assertNotIn(p['capability']['machine_sha256'], str(r))

    def test_cpu_only_and_supported_cpu_fallback(self):
        for requested, status in [('cpu', 'supported'), ('cuda', 'cpu_fallback')]:
            with self.subTest(requested=requested):
                r = verify(fixture(requested=requested, accelerator=None, observed='cpu'))
                self.assertEqual((r['decision'], r['support']['status'], r['support']['backend']),
                                 ('prefer_candidate', status, 'cpu'))

    def test_qualified_profile_order_is_irrelevant_and_fallback_is_bound(self):
        p = fixture()
        answer = p['contract']['cases'][0]['expected_sha256']
        # Several valid backends share the requested batch. A separate CUDA
        # batch ensures qualification follows the exact requested setting.
        for backend, batch in [('rocm', 2), ('cuda', 3)]:
            p['capability']['profiles'].append(dict(
                backend=backend, batch=batch, target_sha256=h(backend + ' target'),
                runtime_sha256=h(backend + ' runtime'),
                probe_capture_sha256=h(f'{backend} {batch} capture'),
                probe_answer_sha256=answer))
        p = self.rebind(p, baseline_setting=('cpu', 1), candidate_setting=('cuda', 2))
        expected = verify(p)
        self.assertEqual(expected['support'], {'status': 'supported', 'backend': 'cuda',
                                               'reasons': ['requested_probe_match']})

        # Reorder every profile, then update capability, run, and baseline
        # commitments with the fixture's rebind helper. Verdict stays stable.
        p['capability']['profiles'].reverse()
        reordered = verify(self.rebind(p, baseline_setting=('cpu', 1),
                                       candidate_setting=('cuda', 2)))
        self.assertEqual(reordered, expected)

        # Stale run commitments distinguish an actual permutation from a
        # correctly rebound snapshot.
        stale = fixture()
        stale['capability']['profiles'].reverse()
        self.held(stale, 'baseline_context_mismatch')

        # With only the requested probe invalidated, a valid CPU profile is
        # the sole matching fallback. Put an unrelated qualified accelerator
        # first to prove it is never selected in place of that fallback.
        fallback = fixture(accel_probe='missing', observed='cpu')
        fallback['capability']['profiles'].append(dict(
            backend='rocm', batch=2, target_sha256=h('rocm target'),
            runtime_sha256=h('rocm runtime'), probe_capture_sha256=h('rocm capture'),
            probe_answer_sha256=fallback['contract']['cases'][0]['expected_sha256']))
        fallback['capability']['profiles'].reverse()
        supported = verify(self.rebind(fallback, baseline_setting=('cpu', 1),
                                       candidate_setting=('cpu', 2)))
        self.assertEqual(supported['support'], {'status': 'cpu_fallback', 'backend': 'cpu',
                                                'reasons': ['requested_probe_missing', 'cpu_probe_match']})
        self.assertEqual(supported['decision'], 'prefer_candidate')
        fallback['candidate']['run']['result']['profile_sha256'] = next(
            digest(row) for row in fallback['capability']['profiles']
            if (row['backend'], row['batch']) == ('rocm', 2))
        self.held(fallback, 'candidate_observed_profile_mismatch')

    def test_unknown_adapter_never_qualified_even_with_matching_bytes(self):
        p = fixture(requested='novel', accelerator='novel', observed='cpu')
        r = verify(p)
        self.assertEqual(r['support'], {'status': 'cpu_fallback', 'backend': 'cpu',
                                       'reasons': ['requested_unknown_backend', 'cpu_probe_match']})
        self.assertEqual(r['decision'], 'prefer_candidate')
        self.held(fixture(requested='novel', accelerator='novel', observed='novel'),
                  'candidate_observed_profile_mismatch')

    def test_incompatible_and_missing_profiles_differ(self):
        for accel, cpu, status, reasons in [
                ('wrong', 'wrong', 'unsupported', ['requested_incompatible_probe', 'cpu_incompatible_probe']),
                ('missing', 'absent', 'insufficient_evidence', ['requested_probe_missing', 'cpu_profile_missing'])]:
            with self.subTest(status=status):
                r = self.held(fixture(accel_probe=accel, cpu_probe=cpu), 'no_qualified_candidate_profile')
                self.assertEqual(r['support'], dict(status=status, backend=None, reasons=reasons))
        self.held(fixture(accel_probe='wrong'), 'candidate_observed_profile_mismatch')

    def test_mixed_support_failures_are_insufficient_in_requested_then_cpu_order(self):
        # Both requested and fallback profiles can fail for different reasons.
        # Missing either probe commitment is incomplete evidence; it must win
        # over an incompatible answer from the other profile.
        cases = [
            ('accelerator incompatible, CPU profile absent', 'wrong', 'absent',
             'insufficient_evidence', ['requested_incompatible_probe', 'cpu_profile_missing']),
            ('accelerator absent, CPU incompatible', 'absent', 'wrong',
             'insufficient_evidence', ['requested_profile_missing', 'cpu_incompatible_probe']),
            ('accelerator incompatible, CPU capture absent', 'wrong', 'missing',
             'insufficient_evidence', ['requested_incompatible_probe', 'cpu_probe_missing']),
            ('accelerator capture absent, CPU incompatible', 'missing', 'wrong',
             'insufficient_evidence', ['requested_probe_missing', 'cpu_incompatible_probe']),
        ]
        for label, accelerator_probe, cpu_probe, status, reasons in cases:
            with self.subTest(case=label):
                p = fixture(accel_probe=accelerator_probe, cpu_probe=cpu_probe)
                p = self.rebind(p, candidate_setting=None)
                result = self.held(p, 'no_qualified_candidate_profile')
                self.assertEqual(result['support'], {
                    'status': status, 'backend': None, 'reasons': reasons})

        # An absent answer is distinct from an absent capture: each remaining
        # field stays populated and therefore identifies the same incomplete
        # probe state without making the profile itself disappear.
        for missing_field in ('probe_capture_sha256', 'probe_answer_sha256'):
            with self.subTest(cpu_missing_field=missing_field):
                p = fixture(accel_probe='wrong')
                cpu = next(row for row in p['capability']['profiles']
                           if (row['backend'], row['batch']) == ('cpu', 2))
                cpu[missing_field] = None
                self.assertIsNotNone(cpu['probe_answer_sha256' if missing_field == 'probe_capture_sha256'
                                       else 'probe_capture_sha256'])
                p = self.rebind(p, candidate_setting=('cpu', 2))
                result = self.held(p, 'no_qualified_candidate_profile')
                self.assertEqual(result['support'], {
                    'status': 'insufficient_evidence', 'backend': None,
                    'reasons': ['requested_incompatible_probe', 'cpu_probe_missing']})

        # Unknown backends are unsupported even when a matching profile is
        # supplied; a missing CPU probe still makes the combined result
        # insufficient evidence and preserves the reason order.
        p = fixture(requested='novel', accelerator='novel', accel_probe='match', cpu_probe='missing')
        p = self.rebind(p, candidate_setting=('cpu', 2))
        result = self.held(p, 'no_qualified_candidate_profile')
        self.assertEqual(result['support'], {
            'status': 'insufficient_evidence', 'backend': None,
            'reasons': ['requested_unknown_backend', 'cpu_probe_missing']})

    def test_cpu_failure_has_no_fallback_reason_and_same_batch_fallback_succeeds(self):
        p = fixture(requested='cpu', accelerator=None, cpu_probe='missing')
        p = self.rebind(p, candidate_setting=('cpu', 2))
        result = self.held(p, 'no_qualified_candidate_profile')
        self.assertEqual(result['support'], {
            'status': 'insufficient_evidence', 'backend': None,
            'reasons': ['requested_probe_missing']})

        p = fixture(requested='cuda', accelerator=None, observed='cpu')
        p = self.rebind(p, candidate_setting=('cpu', 2))
        result = verify(p)
        self.assertEqual(result['support'], {
            'status': 'cpu_fallback', 'backend': 'cpu',
            'reasons': ['requested_profile_missing', 'cpu_probe_match']})
        self.assertEqual(result['decision'], 'prefer_candidate')

    def test_probe_answer_and_capture_are_independently_required(self):
        for missing in ('probe_answer_sha256', 'probe_capture_sha256'):
            with self.subTest(missing=missing):
                p = fixture()
                profile = next(row for row in p['capability']['profiles']
                               if (row['backend'], row['batch']) == ('cuda', 2))
                profile[missing] = None
                p = self.rebind(p, candidate_setting=('cuda', 2))
                result = self.held(p, 'candidate_observed_profile_mismatch')
                self.assertEqual(result['support'], {
                    'status': 'cpu_fallback', 'backend': 'cpu',
                    'reasons': ['requested_probe_missing', 'cpu_probe_match']})

    def test_cpu_fallback_requires_the_requested_batch_and_observed_setting(self):
        # A qualified CPU profile at batch one cannot stand in for batch two.
        p = fixture(requested='cuda', accelerator=None)
        p['capability']['profiles'] = [row for row in p['capability']['profiles']
                                       if (row['backend'], row['batch']) != ('cpu', 2)]
        p = self.rebind(p)
        result = self.held(p, 'no_qualified_candidate_profile')
        self.assertEqual(result['support'], {
            'status': 'insufficient_evidence', 'backend': None,
            'reasons': ['requested_profile_missing', 'cpu_profile_missing']})

        # At batch two, a matching CPU profile is a valid fallback.
        p = fixture(requested='cuda', accelerator=None, observed='cpu')
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['support']['status'],
                          result['support']['backend'], result['benchmark_admissibility']),
                         ('prefer_candidate', 'cpu_fallback', 'cpu', 'fixture_only'))

        # Selection qualifies cuda/batch two, but the run claims cpu/batch two.
        p = fixture(requested='cuda', accelerator='cuda', observed='cpu')
        self.rebind(p, candidate_setting=('cpu', 2))
        self.held(p, 'candidate_observed_profile_mismatch')

    def test_probe_captures_are_setting_specific_and_not_benchmark_captures(self):
        # A direct candidate profile cannot reuse evidence also claimed by a
        # different setting, even when both readbacks match the known answer.
        p = fixture()
        cpu = next(row for row in p['capability']['profiles']
                   if (row['backend'], row['batch']) == ('cpu', 2))
        cuda = next(row for row in p['capability']['profiles']
                    if (row['backend'], row['batch']) == ('cuda', 2))
        cpu['probe_capture_sha256'] = cuda['probe_capture_sha256']
        result = self.held(self.rebind(p, candidate_setting=('cuda', 2)),
                           'candidate_profile_shared_probe_capture')
        self.assertEqual(result['support'], {
            'status': 'insufficient_evidence', 'backend': None,
            'reasons': ['requested_shared_probe_capture', 'cpu_shared_probe_capture']})
        self.assertNotIn(cuda['probe_capture_sha256'], json.dumps(result))

        # The same independence check applies when the aliased setting is the
        # incumbent's baseline qualification profile.
        p = fixture(requested='cpu', observed='cpu')
        incumbent = next(row for row in p['capability']['profiles']
                         if (row['backend'], row['batch']) == ('cpu', 1))
        other = next(row for row in p['capability']['profiles']
                     if (row['backend'], row['batch']) == ('cuda', 2))
        incumbent['probe_capture_sha256'] = other['probe_capture_sha256']
        result = self.held(self.rebind(p, baseline_setting=('cpu', 1),
                                       candidate_setting=('cpu', 2)),
                           'baseline_profile_shared_probe_capture')
        self.assertNotIn(other['probe_capture_sha256'], json.dumps(result))

        # A run cannot claim the capture that qualified its observed profile.
        for lane, setting in (('baseline', ('cpu', 1)), ('candidate', ('cuda', 2))):
            with self.subTest(lane=lane):
                p = fixture()
                profile = next(row for row in p['capability']['profiles']
                               if (row['backend'], row['batch']) == setting)
                run = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                run['result']['capture_sha256'] = profile['probe_capture_sha256']
                self.rebind(p, baseline_setting=('cpu', 1), candidate_setting=('cuda', 2))
                result = self.held(p, lane + '_benchmark_probe_capture_reuse')
                self.assertNotIn(profile['probe_capture_sha256'], json.dumps(result))

        # Sharing a qualified setting across both arms is allowed when their
        # benchmark captures remain distinct.
        p = fixture(requested='cpu', observed='cpu')
        cpu_two = next(row for row in p['capability']['profiles']
                       if (row['backend'], row['batch']) == ('cpu', 2))
        p['baseline']['result']['capture_sha256'] = h('distinct baseline capture')
        p['baseline']['result']['profile_sha256'] = digest(cpu_two)
        p = self.rebind(p, baseline_setting=('cpu', 2), candidate_setting=('cpu', 2))
        result = verify(p)
        self.assertEqual((result['decision'], result['support']),
                         ('prefer_candidate', {'status': 'supported', 'backend': 'cpu',
                                               'reasons': ['requested_probe_match']}))

    def test_incumbent_probe_and_contract_batch_are_qualified(self):
        for mutation in ('absent_answer', 'absent_capture', 'incompatible', 'above_batch_limit'):
            with self.subTest(mutation=mutation):
                p = fixture()
                incumbent = next(row for row in p['capability']['profiles']
                                 if (row['backend'], row['batch']) == ('cpu', 1))
                baseline_setting = ('cpu', 1)
                if mutation == 'absent_answer':
                    incumbent['probe_answer_sha256'] = None
                elif mutation == 'absent_capture':
                    incumbent['probe_capture_sha256'] = None
                elif mutation == 'incompatible':
                    incumbent['probe_answer_sha256'] = h('incompatible incumbent probe')
                else:
                    incumbent['batch'] = p['contract']['max_batch'] + 1
                    baseline_setting = ('cpu', p['contract']['max_batch'] + 1)
                self.rebind(p, baseline_setting=baseline_setting)
                self.held(p, 'baseline_profile_unqualified')

    def test_accelerator_incumbents_use_their_own_observed_profiles(self):
        # The incumbent profile is deliberately different from both the
        # requested treatment and the candidate's observed CPU fallback.
        for backend in ('metal', 'vulkan', 'rocm'):
            with self.subTest(backend=backend):
                p = fixture(requested='cuda', accelerator=None, observed='cpu')
                profile = next(row for row in p['capability']['profiles']
                               if (row['backend'], row['batch']) == ('cpu', 1))
                profile.update(backend=backend, batch=3,
                               target_sha256=h(backend + ' target'),
                               runtime_sha256=h(backend + ' runtime'),
                               probe_capture_sha256=h(backend + ' incumbent capture'))
                result = verify(self.rebind(p, baseline_setting=(backend, 3),
                                            candidate_setting=('cpu', 2)))
                self.assertEqual((result['decision'], result['reasons']),
                                 ('prefer_candidate', ['bounded_correct_work_gain']))
                self.assertEqual(result['support'], {
                    'status': 'cpu_fallback', 'backend': 'cpu',
                    'reasons': ['requested_profile_missing', 'cpu_probe_match']})
                self.assertEqual(result['benchmark_admissibility'], 'fixture_only')
                self.assertEqual((result['action'], result['device_authority']), ('none', 'none'))
                self.assertEqual(result['metrics']['baseline']['vu_per_min_ratio'], [30, 1])

    def test_accelerator_incumbent_qualification_is_independent_of_candidate(self):
        for mutation in ('missing_capture', 'changed_answer', 'other_batch_digest', 'above_batch_limit'):
            with self.subTest(mutation=mutation):
                p = fixture(requested='cuda', accelerator=None, observed='cpu')
                profiles = p['capability']['profiles']
                incumbent = next(row for row in profiles if (row['backend'], row['batch']) == ('cpu', 1))
                incumbent.update(backend='metal', batch=3,
                                 target_sha256=h('metal target'), runtime_sha256=h('metal runtime'),
                                 probe_capture_sha256=h('metal incumbent capture'))
                baseline_setting = ('metal', 3)
                if mutation == 'missing_capture':
                    incumbent['probe_capture_sha256'] = None
                elif mutation == 'changed_answer':
                    incumbent['probe_answer_sha256'] = h('wrong incumbent answer')
                elif mutation == 'other_batch_digest':
                    # A valid profile for this backend exists at another batch,
                    # but the baseline's claim has no corresponding profile.
                    profiles.append(dict(backend='metal', batch=2,
                                         target_sha256=h('metal batch two target'),
                                         runtime_sha256=h('metal batch two runtime'),
                                         probe_capture_sha256=h('metal batch two capture'),
                                         probe_answer_sha256=p['contract']['cases'][0]['expected_sha256']))
                    self.rebind(p, baseline_setting=('metal', 2), candidate_setting=('cpu', 2))
                    p['baseline']['result']['profile_sha256'] = h('different batch profile digest')
                    p['candidate']['baseline_sha256'] = digest(p['baseline'])
                    self.held(p, 'baseline_profile_unqualified')
                    continue
                else:
                    incumbent['batch'] = p['contract']['max_batch'] + 1
                    baseline_setting = ('metal', p['contract']['max_batch'] + 1)
                self.rebind(p, baseline_setting=baseline_setting, candidate_setting=('cpu', 2))
                self.held(p, 'baseline_profile_unqualified')

    def test_cpu_candidate_can_lose_to_accelerator_incumbent_on_speed_or_quality(self):
        for failure in ('speed', 'quality'):
            with self.subTest(failure=failure):
                p = fixture(requested='cuda', accelerator=None, observed='cpu')
                incumbent = next(row for row in p['capability']['profiles']
                                 if (row['backend'], row['batch']) == ('cpu', 1))
                incumbent.update(backend='rocm', batch=3,
                                 target_sha256=h('rocm target'), runtime_sha256=h('rocm runtime'),
                                 probe_capture_sha256=h('rocm incumbent capture'))
                self.rebind(p, baseline_setting=('rocm', 3), candidate_setting=('cpu', 2))
                if failure == 'speed':
                    p['candidate']['run']['result']['occupied_ns'] = 3 * SECOND
                    self.rebind(p, baseline_setting=('rocm', 3), candidate_setting=('cpu', 2))
                    expected = ('keep_incumbent', ['no_useful_rate_gain'])
                else:
                    # Candidate is faster but fails the positive known answer.
                    p['candidate']['run']['result']['occupied_ns'] = SECOND // 2
                    p['candidate']['run']['result']['samples'][0]['answer_sha256'] = h('wrong candidate answer')
                    self.rebind(p, baseline_setting=('rocm', 3), candidate_setting=('cpu', 2))
                    expected = ('reject_candidate', ['candidate_quality_failed'])
                result = verify(p)
                self.assertEqual((result['decision'], result['reasons']), expected)
                self.assertEqual(result['benchmark_admissibility'], 'fixture_only')
                self.assertEqual((result['action'], result['device_authority']), ('none', 'none'))

    def test_baseline_seal_covers_measurements_and_readbacks(self):
        p = fixture(); p['baseline']['result']['samples'][0]['latency_ns'] += 1
        self.held(p, 'baseline_seal_mismatch')
        p = fixture(); p['baseline']['result']['profile_sha256'] = h('unqualified')
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        self.held(p, 'baseline_profile_unqualified')

    def test_equal_labels_cannot_mix_devices_environments_or_capability_receipts(self):
        for changed in ('machine_sha256', 'environment_sha256', 'probe_capture_sha256', 'runtime_sha256'):
            with self.subTest(changed=changed):
                p = fixture(); cap = p['capability']
                subject = cap if changed in cap else cap['profiles'][-1]
                subject[changed] = h('different ' + changed)
                p['candidate']['run']['capability_sha256'] = digest(cap)
                self.held(p, 'baseline_context_mismatch')

    def test_common_contract_binds_model_inputs_workload_rubric_seed_and_limits(self):
        for field in ('model_sha256', 'workload_sha256', 'rubric_sha256', 'context_sha256', 'seed',
                      'max_latency_ns', 'cases'):
            with self.subTest(field=field):
                p = fixture(); c = p['contract']
                if field == 'cases':
                    c[field][-1]['input_sha256'] = h('other input')
                elif field in ('seed', 'max_latency_ns'):
                    c[field] += 1
                else:
                    c[field] = h('other revision')
                self.held(p, 'capability_contract_mismatch')
                cap = p['capability']; cap['contract_sha256'] = digest(c)
                p['candidate']['run'].update(contract_sha256=digest(c), capability_sha256=digest(cap))
                self.held(p, 'baseline_context_mismatch')

    def test_mixed_candidate_context_and_reused_capture_are_rejected(self):
        for field in ('capability_sha256', 'contract_sha256'):
            p = fixture(); p['candidate']['run'][field] = h('alien capture context')
            self.held(p, 'candidate_context_mismatch')
        p = fixture(); p['candidate']['run']['result']['capture_sha256'] = p['baseline']['result']['capture_sha256']
        self.held(p, 'reused_benchmark_capture')

    def test_omitted_swapped_or_duplicate_input_is_not_comparable(self):
        for mode in ('omitted', 'swapped', 'duplicate'):
            with self.subTest(mode=mode):
                p = fixture(); rows = p['candidate']['run']['result']['samples']
                if mode == 'omitted': rows.pop()
                if mode == 'swapped': rows.reverse()
                if mode == 'duplicate': rows[1] = deepcopy(rows[0])
                self.held(p, 'candidate_input_manifest_mismatch')

    def test_faster_wrong_or_missing_answer_including_negative_controls(self):
        for i, wrong in [(0, h('wrong')), (1, h('wrong')), (0, None)]:
            with self.subTest(case=i, missing=wrong is None):
                p = fixture(); p['candidate']['run']['result']['samples'][i]['answer_sha256'] = wrong
                v = verify(p); m = v['metrics']['candidate']
                self.assertEqual((v['decision'], v['reasons']), ('reject_candidate', ['candidate_quality_failed']))
                self.assertEqual((m['verified_positive'], m['negative_failures']), (int(i == 1), int(i == 1)))
                self.assertEqual(m['vu_per_min_ratio'], [60, 1] if i == 1 else [0, 1])

    def test_mixed_workload_accounting_uses_correct_units_and_full_occupied_time(self):
        p = fixture(occupied_limit=20 * SECOND)
        expected = [h('shared expected answer'), h('negative expected answer'),
                    h('shared expected answer'), h('second negative expected answer'),
                    h('third positive expected answer')]
        positives = [True, False, True, False, True]
        cases = [dict(input_sha256=h(f'mixed input {i}'), expected_sha256=answer,
                      positive=positive)
                 for i, (answer, positive) in enumerate(zip(expected, positives))]
        self.assertNotEqual(cases[0]['input_sha256'], cases[2]['input_sha256'])
        self.assertEqual(cases[0]['expected_sha256'], cases[2]['expected_sha256'])
        p['contract']['cases'] = cases
        p['contract']['max_latency_ns'] = 2 * SECOND
        for profile in p['capability']['profiles']:
            profile['probe_answer_sha256'] = expected[0]
        for run in (p['baseline'], p['candidate']['run']):
            run['result']['samples'] = [dict(input_sha256=case['input_sha256'],
                                             answer_sha256=case['expected_sha256'],
                                             latency_ns=SECOND // 10)
                                        for case in cases]
        p['baseline']['result'].update(occupied_ns=10 * SECOND, time_error_ns=SECOND)
        p['candidate']['run']['result'].update(occupied_ns=5 * SECOND,
                                               time_error_ns=SECOND // 2)
        baseline_samples = p['baseline']['result']['samples']
        baseline_samples[2]['answer_sha256'] = None
        baseline_samples[3]['answer_sha256'] = h('wrong baseline negative answer')
        samples = p['candidate']['run']['result']['samples']
        # First positive remains valid; both negatives and later positives have
        # a hand-picked mix of failures. Only the first positive earns a unit.
        samples[1]['answer_sha256'] = h('wrong negative answer')
        samples[2]['answer_sha256'] = None
        samples[4]['answer_sha256'] = h('wrong positive answer')
        self.rebind(p, candidate_setting=('cuda', 2))

        result = verify(p)
        candidate = result['metrics']['candidate']
        self.assertEqual((result['decision'], result['reasons']),
                         ('hold', ['baseline_quality_failed']))
        baseline = result['metrics']['baseline']
        self.assertEqual((baseline['verified_positive'], baseline['negative_failures']), (2, 1))
        self.assertEqual(baseline['vu_per_min_ratio'], [12, 1])
        self.assertEqual((candidate['samples'], candidate['verified_positive'],
                          candidate['negative_failures']), (5, 1, 1))
        self.assertEqual(candidate['vu_per_min_ratio'], [12, 1])
        self.assertEqual(candidate['rate_lower'], [120, 11])
        self.assertEqual(candidate['rate_upper'], [40, 3])
        # The denominator includes time in failed controls and the unsampled
        # gaps; no per-sample latency sum substitutes for occupied time.
        self.assertEqual(candidate['occupied_ns'], 5 * SECOND)
        self.assertEqual(Fraction(*candidate['vu_per_min_ratio']),
                         Fraction(60 * SECOND, 5 * SECOND))

        # Correct negatives contribute no useful units. With every answer
        # correct, the same manifest's three positives earn exactly three.
        all_correct = deepcopy(p)
        for run in (all_correct['baseline'], all_correct['candidate']['run']):
            run['result']['samples'] = [
                dict(input_sha256=case['input_sha256'], answer_sha256=case['expected_sha256'],
                     latency_ns=SECOND // 10) for case in cases]
        self.rebind(all_correct, candidate_setting=('cuda', 2))
        complete = verify(all_correct)
        complete_candidate = complete['metrics']['candidate']
        self.assertEqual((complete['decision'], complete['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertEqual((complete_candidate['verified_positive'],
                          complete_candidate['negative_failures']), (3, 0))
        self.assertEqual(complete_candidate['vu_per_min_ratio'], [36, 1])

        # An arm with no correct positives earns zero despite its occupied time.
        zero = deepcopy(p)
        for sample, case in zip(zero['candidate']['run']['result']['samples'], cases):
            sample['answer_sha256'] = h('wrong zero-positive answer')
        self.rebind(zero, candidate_setting=('cuda', 2))
        zero_result = verify(zero)
        zero_metrics = zero_result['metrics']['candidate']
        self.assertEqual((zero_metrics['verified_positive'], zero_metrics['negative_failures']), (0, 2))
        self.assertEqual(zero_metrics['vu_per_min_ratio'], [0, 1])

        # A failed baseline control makes the comparison inadmissible even if
        # its measured work rate would otherwise be available.
        impaired = deepcopy(all_correct)
        impaired['baseline']['result']['samples'][1]['answer_sha256'] = h('wrong baseline control')
        self.rebind(impaired, candidate_setting=('cuda', 2))
        held = verify(impaired)
        self.assertEqual((held['decision'], held['reasons']), ('hold', ['baseline_quality_failed']))

    def test_inadmissible_incumbent_is_not_a_winnable_reference(self):
        p = fixture(); p['baseline']['result']['samples'][0]['answer_sha256'] = h('wrong')
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        v = verify(p)
        self.assertEqual((v['decision'], v['reasons']), ('hold', ['baseline_quality_failed']))

    def test_latency_peak_occupied_and_batch_bounds(self):
        for reason in ('latency_limit', 'resource_limit', 'batch_limit'):
            with self.subTest(reason=reason):
                p = fixture(); a = p['candidate']['run']['result']
                if reason == 'latency_limit':
                    a['occupied_ns'] = SECOND + SECOND//2; a['samples'][0]['latency_ns'] = SECOND+1
                elif reason == 'resource_limit':
                    a['peak_bytes'] = p['contract']['max_peak_bytes']+1
                else:
                    p['candidate']['batch'] = p['contract']['max_batch']+1
                v = verify(p)
                self.assertEqual((v['decision'], v['reasons']), ('reject_candidate', ['candidate_'+reason]))
        p = fixture(); a = p['candidate']['run']['result']; a['occupied_ns'] = p['contract']['max_occupied_ns']; a['time_error_ns'] = 1
        self.assertEqual(verify(p)['reasons'], ['candidate_resource_limit'])

    def test_no_gain_and_gain_inside_uncertainty_keep_incumbent(self):
        for occupied, error, reason in [(2*SECOND, 0, 'no_useful_rate_gain'),
                                        (2*SECOND+1, 0, 'no_useful_rate_gain'),
                                        (2*SECOND-1, 1, 'gain_within_uncertainty')]:
            with self.subTest(occupied=occupied):
                p = fixture(); p['candidate']['run']['result'].update(occupied_ns=occupied, time_error_ns=error)
                v = verify(p); self.assertEqual((v['decision'], v['reasons']), ('keep_incumbent', [reason]))

    def test_exact_uncertainty_boundary_with_independent_nonzero_errors(self):
        p = fixture()
        base = p['baseline']['result']
        cand = p['candidate']['run']['result']
        base['time_error_ns'] = 7
        cand['time_error_ns'] = 11
        base['occupied_ns'] = 2*SECOND
        cand['occupied_ns'] = 2*SECOND - 18
        p['candidate']['baseline_sha256'] = digest(p['baseline'])

        result = verify(p)
        lower = Fraction(*result['metrics']['candidate']['rate_lower'])
        upper = Fraction(*result['metrics']['baseline']['rate_upper'])
        self.assertEqual(lower, upper)
        self.assertEqual((result['decision'], result['reasons']),
                         ('keep_incumbent', ['gain_within_uncertainty']))

        cand['occupied_ns'] -= 1
        improved = verify(p)
        self.assertGreater(Fraction(*improved['metrics']['candidate']['rate_lower']),
                           Fraction(*improved['metrics']['baseline']['rate_upper']))
        self.assertEqual((improved['decision'], improved['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))

        cand['occupied_ns'] = 2*SECOND - 17
        regressed = verify(p)
        self.assertLess(Fraction(*regressed['metrics']['candidate']['rate_lower']),
                        Fraction(*regressed['metrics']['baseline']['rate_upper']))
        self.assertEqual((regressed['decision'], regressed['reasons']),
                         ('keep_incumbent', ['gain_within_uncertainty']))

    def test_uncertainty_caps_per_arm_and_negative_control_occupies_time(self):
        # The negative control is the slowest sample in both lanes. It earns no
        # useful work, while its latency still has to fit the contract.
        for lane in ('baseline', 'candidate'):
            for boundary, passes, reason in ((0, True, ''), (1, False, 'latency_limit')):
                with self.subTest(lane=lane, boundary=boundary):
                    p = fixture()
                    row = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                    result = row['result']
                    result['occupied_ns'] = 3*SECOND
                    result['time_error_ns'] = 2 if lane == 'baseline' else 3
                    result['samples'][0]['latency_ns'] = SECOND - result['time_error_ns'] - 1
                    result['samples'][1]['latency_ns'] = SECOND - result['time_error_ns']
                    result['samples'][1]['latency_ns'] += boundary
                    p['contract']['max_latency_ns'] = SECOND
                    p['capability']['contract_sha256'] = digest(p['contract'])
                    for run in (p['baseline'], p['candidate']['run']):
                        run['contract_sha256'] = digest(p['contract'])
                        run['capability_sha256'] = digest(p['capability'])
                    p['candidate']['baseline_sha256'] = digest(p['baseline'])
                    v = verify(p)
                    if passes:
                        self.assertNotEqual(v['decision'], 'hold')
                        self.assertEqual(v['metrics'][lane]['verified_positive'], 1)
                        self.assertEqual(v['metrics'][lane]['negative_failures'], 0)
                        self.assertEqual(v['metrics'][lane]['samples'], 2)
                        self.assertEqual(Fraction(*v['metrics'][lane]['vu_per_min_ratio']),
                                         Fraction(60*SECOND, result['occupied_ns']))
                    else:
                        decision = 'hold' if lane == 'baseline' else 'reject_candidate'
                        self.assertEqual((v['decision'], v['reasons']),
                                         (decision, [lane + '_' + reason]))

    def test_occupied_time_error_cap_per_arm(self):
        for lane in ('baseline', 'candidate'):
            for boundary, fails in ((0, False), (1, True)):
                with self.subTest(lane=lane, boundary=boundary):
                    p = fixture(occupied_limit=4*SECOND)
                    row = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                    result = row['result']
                    error = 2 if lane == 'baseline' else 3
                    result['time_error_ns'] = error
                    result['occupied_ns'] = 4*SECOND - error + boundary
                    p['capability']['contract_sha256'] = digest(p['contract'])
                    for run in (p['baseline'], p['candidate']['run']):
                        run['contract_sha256'] = digest(p['contract'])
                        run['capability_sha256'] = digest(p['capability'])
                    p['candidate']['baseline_sha256'] = digest(p['baseline'])
                    v = verify(p)
                    if fails:
                        decision = 'hold' if lane == 'baseline' else 'reject_candidate'
                        self.assertEqual((v['decision'], v['reasons']),
                                         (decision, [lane + '_resource_limit']))
                    else:
                        self.assertNotEqual(v['decision'], 'hold')
                        self.assertEqual(v['metrics'][lane]['occupied_ns'], result['occupied_ns'])
                        self.assertEqual(v['metrics'][lane]['verified_positive'], 1)
                        self.assertEqual(v['metrics'][lane]['negative_failures'], 0)
                        self.assertEqual(v['metrics'][lane]['samples'], 2)
                        self.assertEqual(Fraction(*v['metrics'][lane]['vu_per_min_ratio']),
                                         Fraction(60*SECOND, result['occupied_ns']))

    def test_one_tick_gain_above_float_resolution_remains_exact(self):
        p = fixture(occupied_limit=2**63+1)
        p['baseline']['result']['occupied_ns'] = 2**63+1
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        p['candidate']['run']['result']['occupied_ns'] = 2**63
        result = verify(p)
        self.assertEqual(result['decision'], 'prefer_candidate')
        self.assertEqual(result['benchmark_admissibility'], 'fixture_only')
        self.assertEqual((result['action'], result['device_authority']), ('none', 'none'))

    def test_unsigned_counter_maximum_is_checked_without_wrapping(self):
        # All seals are rebuilt for each fixture mutation. These Fraction values
        # are computed from the source counters, independently of verifier output.
        p = fixture(occupied_limit=U64_MAX)
        base = p['baseline']['result']
        cand = p['candidate']['run']['result']
        base.update(occupied_ns=U64_MAX - 1, time_error_ns=1)
        cand.update(occupied_ns=U64_MAX - 2, time_error_ns=1)
        self.rebind(p)

        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']),
                         ('keep_incumbent', ['gain_within_uncertainty']))
        self.assertEqual(result['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(Fraction(*result['metrics']['baseline']['rate_lower']),
                         Fraction(60 * SECOND, U64_MAX))
        self.assertEqual(Fraction(*result['metrics']['baseline']['rate_upper']),
                         Fraction(60 * SECOND, U64_MAX - 2))
        self.assertEqual(Fraction(*result['metrics']['candidate']['rate_lower']),
                         Fraction(60 * SECOND, U64_MAX - 1))
        self.assertEqual(Fraction(*result['metrics']['candidate']['rate_upper']),
                         Fraction(60 * SECOND, U64_MAX - 3))
        self.assertEqual((result['action'], result['device_authority'], result['restoration'],
                          result['confirmation']), ('none', 'none', 'not_verified', 'not_verified'))

        # A baseline's worst case one tick above the cap holds the comparison.
        p = fixture(occupied_limit=U64_MAX)
        p['baseline']['result'].update(occupied_ns=U64_MAX, time_error_ns=1)
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']), ('hold', ['baseline_resource_limit']))
        self.assertIsNotNone(result['metrics'])

        # The corresponding candidate violation rejects it, with no usable metrics.
        p = fixture(occupied_limit=U64_MAX)
        p['candidate']['run']['result'].update(occupied_ns=U64_MAX, time_error_ns=1)
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']),
                         ('reject_candidate', ['candidate_resource_limit']))
        self.assertIsNotNone(result['metrics'])

    def test_counter_accounting_edges_and_inadmissible_spans(self):
        # Latency error is included in the cap comparison, and latency totals
        # must fit in occupied time even when the counter itself is in range.
        p = fixture()
        p['candidate']['run']['result'].update(occupied_ns=2 * SECOND, time_error_ns=1)
        p['candidate']['run']['result']['samples'][0]['latency_ns'] = SECOND
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']),
                         ('reject_candidate', ['candidate_latency_limit']))
        self.assertIsNotNone(result['metrics'])

        p = fixture()
        p['candidate']['run']['result'].update(occupied_ns=SECOND - 1, time_error_ns=0)
        p['candidate']['run']['result']['samples'] = [
            dict(row, latency_ns=SECOND // 2) for row in p['candidate']['run']['result']['samples']]
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']),
                         ('hold', ['candidate_unreconciled_time']))
        self.assertIsNone(result['metrics'])

        # Uncertainty equal to occupancy is unreconciled, not a zero-rate metric.
        p = fixture()
        p['candidate']['run']['result'].update(occupied_ns=SECOND, time_error_ns=SECOND)
        self.rebind(p)
        result = verify(p)
        self.assertEqual((result['decision'], result['reasons']),
                         ('hold', ['candidate_unreconciled_time']))
        self.assertIsNone(result['metrics'])

    def test_impossible_accounting_does_not_produce_a_rate(self):
        for change in ({'occupied_ns': 1}, {'time_error_ns': SECOND}):
            p = fixture(); p['candidate']['run']['result'].update(change)
            self.held(p, 'candidate_unreconciled_time')

    def test_origins_and_fixture_masquerade(self):
        self.held(fixture(realm='live'), 'realm_origin_mismatch')
        self.held(fixture(origin='measured_here'), 'realm_origin_mismatch')
        for origin in ('estimated', 'source_verified'):
            self.held(fixture(realm='live', origin=origin), 'origin_not_benchmark')
        p = fixture(); p['candidate']['run']['origin'] = 'measured_elsewhere'
        self.held(p, 'mixed_origins')
        p = fixture(realm='live', origin='measured_elsewhere'); p['candidate']['run']['outcome'] = 'completed'
        self.held(p, 'origin_outcome_mismatch')
        for field in ('pins', 'confirmed', 'restored'):
            p = fixture(); p[field] = True
            with self.assertRaisesRegex(Invalid, 'invalid_fields'): verify(p)

    def test_only_separately_pinned_exact_live_format_is_comparable(self):
        # Mock trusted host snapshots, not real hardware evidence or a signature.
        for origin in ('measured_here', 'measured_elsewhere'):
            with self.subTest(origin=origin):
                original = fixture(realm='live', origin=origin)
                prior_seal = digest(original['baseline'])
                host = MeasurementPins(origin, prior_seal, digest(original))
                received = json.loads(canonical(original))
                self.held(received, 'independent_pins_missing')
                v = verify(received, pins=host)
                self.assertEqual((v['benchmark_admissibility'], v['decision'], v['confirmation']),
                                 ('independently_pinned_measurement', 'prefer_candidate', 'not_verified'))
                self.assertEqual((v['action'], v['device_authority'], v['restoration']),
                                 ('none', 'none', 'not_verified'))

                def reverse_keys(value):
                    if type(value) is dict:
                        return {key: reverse_keys(item) for key, item in reversed(list(value.items()))}
                    if type(value) is list:
                        return [reverse_keys(item) for item in value]
                    return value

                reordered = reverse_keys(received)
                self.assertEqual(verify(reordered, pins=host), v)

                changed = deepcopy(received)
                changed['candidate']['run']['result']['peak_bytes'] += 1
                self.held(changed, 'independent_pins_mismatch', pins=host)

                received['candidate']['run']['result']['peak_bytes'] += 1
                self.held(received, 'independent_pins_mismatch', pins=host)
                received['baseline']['result']['occupied_ns'] += 1
                received['candidate']['baseline_sha256'] = digest(received['baseline'])
                self.held(received, 'independent_pins_mismatch',
                          pins=MeasurementPins(origin, prior_seal, digest(received)))
                other = 'measured_here' if origin == 'measured_elsewhere' else 'measured_elsewhere'
                self.held(original, 'independent_pins_mismatch', pins=MeasurementPins(other, prior_seal, digest(original)))

    def test_measurement_pins_constructor_rejects_malformed_trust_values(self):
        good = h('independently saved synthetic pair')
        for origin in ('dry_run', 'estimated', 'source_verified', 'unknown', 'unrecognized'):
            with self.subTest(origin=origin), self.assertRaisesRegex(Invalid, 'invalid_pin_origin'):
                MeasurementPins(origin, good, good)

        for field in ('baseline', 'pair'):
            for value in ('a' * 63, 'a' * 65, 'A' * 64, 'a' * 63 + ' ',
                          7, None, 'g' * 64):
                with self.subTest(field=field, value=repr(value)):
                    commitments = {'baseline': good, 'pair': good}
                    commitments[field] = value
                    with self.assertRaises(Invalid):
                        MeasurementPins('measured_here', commitments['baseline'], commitments['pair'])

    def test_verify_rejects_pin_lookalikes_and_subclasses(self):
        packet = fixture(realm='live', origin='measured_here')
        baseline = digest(packet['baseline'])
        pair = digest(packet)
        valid = MeasurementPins('measured_here', baseline, pair)

        class Lookalike:
            def __init__(self, pins):
                self.origin = pins.origin
                self.baseline_sha256 = pins.baseline_sha256
                self.pair_sha256 = pins.pair_sha256

        class PinSubclass(MeasurementPins):
            pass

        impostors = ({'origin': valid.origin, 'baseline_sha256': baseline, 'pair_sha256': pair},
                     Lookalike(valid), PinSubclass(valid.origin, baseline, pair))
        for pins in impostors:
            with self.subTest(type=type(pins).__name__), self.assertRaisesRegex(Invalid, 'invalid_trust_input'):
                verify(packet, pins=pins)

    def test_live_pins_do_not_upgrade_fixture_evidence(self):
        for origin in ('measured_here', 'measured_elsewhere'):
            with self.subTest(origin=origin):
                pins = MeasurementPins(origin, h('synthetic baseline pin'), h('synthetic pair pin'))
                result = verify(fixture(), pins=pins)
                self.assertEqual((result['benchmark_admissibility'], result['action'],
                                  result['device_authority'], result['restoration'], result['confirmation']),
                                 ('fixture_only', 'none', 'none', 'not_verified', 'not_verified'))

    def test_incomplete_runs_hold_each_lane_before_comparison(self):
        # Denial and no-run are explicit unknown-origin observations in either lane.
        for lane in ('baseline', 'candidate'):
            for outcome in ('denied', 'no_run'):
                with self.subTest(lane=lane, outcome=outcome):
                    p = fixture()
                    run = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                    run.update(origin='unknown', outcome=outcome, result=None)
                    p['candidate']['baseline_sha256'] = digest(p['baseline'])
                    v = self.held(p, f'{lane}_{outcome}')
                    self.assertEqual(v['origins'][lane], 'unknown')
                    self.assertEqual(v['action'], 'none')
                    self.assertEqual(v['confirmation'], 'not_verified')

        # Failed and interrupted claims, and completed/reported claims without a
        # result, have their own lane-specific holds. Use fresh packets and seals.
        for lane in ('baseline', 'candidate'):
            for outcome, origin in (('failed', 'dry_run'), ('interrupted', 'dry_run'),
                                    ('completed', 'dry_run'), ('reported', 'measured_elsewhere')):
                with self.subTest(lane=lane, outcome=outcome):
                    p = fixture(origin=origin, realm='fixture' if origin == 'dry_run' else 'live')
                    run = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                    run.update(origin=origin, outcome=outcome, result=None)
                    p['candidate']['baseline_sha256'] = digest(p['baseline'])
                    v = self.held(p, f'{lane}_missing_result' if outcome in ('completed', 'reported')
                                  else f'{lane}_{outcome}')
                    self.assertIsNone(v['metrics'])
                    self.assertEqual(v['benchmark_admissibility'], 'inadmissible')
                    self.assertEqual((v['action'], v['device_authority'], v['restoration'], v['confirmation']),
                                     ('none', 'none', 'not_verified', 'not_verified'))

        # Baseline incompleteness wins if both lanes are incomplete.
        p = fixture()
        p['baseline'].update(origin='unknown', outcome='denied', result=None)
        p['candidate']['run'].update(origin='unknown', outcome='no_run', result=None)
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        self.held(p, 'baseline_denied')

    def test_malformed_fabricated_result_is_invalid_before_any_hold(self):
        # Even an incomplete baseline cannot mask an invalid denial carrying data.
        p = fixture()
        p['baseline'].update(origin='unknown', outcome='no_run', result=None)
        p['candidate']['run'].update(origin='unknown', outcome='denied',
                                     result=deepcopy(fixture()['candidate']['run']['result']))
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        with self.assertRaisesRegex(Invalid, 'fabricated_measurement'):
            verify(p)

    def test_every_inference_object_requires_its_closed_member_set(self):
        # Walk each object schema, including both run arms and the CUDA profile
        # selected by the request plus CPU batch 2, which selection would skip.
        paths = {
            'packet': [()],
            'contract': [('contract',)],
            'case': [('contract', 'cases', 0)],
            'capability': [('capability',)],
            'profile': [('capability', 'profiles', 0), ('capability', 'profiles', 1),
                        ('capability', 'profiles', 2)],
            'request': [('candidate',)],
            'run': [('baseline',), ('candidate', 'run')],
            'result': [('baseline', 'result'), ('candidate', 'run', 'result')],
            'sample': [('baseline', 'result', 'samples', 0),
                       ('candidate', 'run', 'result', 'samples', 0)],
        }
        members = {
            'packet': 'schema realm contract capability baseline candidate',
            'contract': ('context_sha256 workload_sha256 model_sha256 rubric_sha256 seed units cases '
                         'max_latency_ns max_occupied_ns max_peak_bytes max_batch'),
            'case': 'input_sha256 expected_sha256 positive',
            'capability': 'machine_sha256 environment_sha256 contract_sha256 origin profiles',
            'profile': ('backend batch target_sha256 runtime_sha256 probe_capture_sha256 '
                        'probe_answer_sha256'),
            'request': 'backend batch baseline_sha256 run',
            'run': 'origin outcome contract_sha256 capability_sha256 result',
            'result': 'profile_sha256 capture_sha256 occupied_ns time_error_ns peak_bytes samples',
            'sample': 'input_sha256 answer_sha256 latency_ns',
        }

        def at(packet, path):
            value = packet
            for key in path:
                value = value[key]
            return value

        for kind, objects in paths.items():
            for path in objects:
                for member in members[kind].split():
                    with self.subTest(kind=kind, path=path, missing=member):
                        packet = fixture()
                        del at(packet, path)[member]
                        with self.assertRaisesRegex(Invalid, 'invalid_fields'):
                            verify(packet)

        # A private marker is rejected independently of missing-member checks.
        marker_paths = {kind: paths[kind] for kind in paths}
        for kind, objects in marker_paths.items():
            for path in objects:
                with self.subTest(kind=kind, path=path, unexpected='private_marker'):
                    packet = fixture()
                    at(packet, path)['private_marker'] = 'must never be accepted'
                    with self.assertRaisesRegex(Invalid, 'invalid_fields'):
                        verify(packet)

    def test_denied_run_requires_explicit_null_result_and_shape_validation_precedes_holds(self):
        packet = fixture()
        packet['baseline'].update(origin='unknown', outcome='denied', result=None)
        packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
        self.assertEqual(verify(packet)['reasons'], ['baseline_denied'])

        omitted = deepcopy(packet)
        del omitted['baseline']['result']
        with self.assertRaisesRegex(Invalid, 'invalid_fields'):
            verify(omitted)

        # The baseline denial would return a hold, but malformed candidate
        # content is still rejected during the complete shape pass first.
        malformed_other_arm = deepcopy(packet)
        del malformed_other_arm['candidate']['run']['result']['samples'][0]['latency_ns']
        with self.assertRaisesRegex(Invalid, 'invalid_fields'):
            verify(malformed_other_arm)

        malformed_denied_arm = deepcopy(packet)
        del malformed_denied_arm['baseline']['outcome']
        with self.assertRaisesRegex(Invalid, 'invalid_fields'):
            verify(malformed_denied_arm)

    def test_complete_fixture_control_keeps_simulation_semantics(self):
        p = fixture()
        result = verify(p)
        self.assertEqual((result['decision'], result['benchmark_admissibility']),
                         ('prefer_candidate', 'fixture_only'))
        self.assertIsNotNone(result['metrics'])
        self.assertEqual((result['action'], result['device_authority'], result['confirmation']),
                         ('none', 'none', 'not_verified'))

    def test_wire_types_units_and_ambiguous_profiles_fail_closed(self):
        for bad in (False, -1, 0, 2**64, 0.5):
            p = fixture(); p['candidate']['run']['result']['occupied_ns'] = bad
            with self.subTest(bad=bad), self.assertRaises(Invalid): verify(p)
        p = fixture(); p['contract']['units']['time'] = 'ms'
        with self.assertRaisesRegex(Invalid, 'unsupported_units'): verify(p)
        p = fixture(); p['capability']['profiles'] += [deepcopy(p['capability']['profiles'][0])]
        with self.assertRaisesRegex(Invalid, 'ambiguous_profile'): verify(p)

    def test_structured_list_boundaries_with_maximum_comparable_pair(self):
        p = fixture()
        cases = [{'input_sha256': h(f'boundary case {i} input'),
                  'expected_sha256': h(f'boundary case {i} answer'),
                  'positive': i % 2 == 0} for i in range(256)]
        p['contract']['cases'] = cases
        p['contract']['max_batch'] = 64
        p['capability']['profiles'] = [
            dict(backend=backend, batch=batch, target_sha256=h(f'{backend} target'),
                 runtime_sha256=h(f'{backend} runtime'),
                 probe_capture_sha256=h(f'{backend} {batch} capture'),
                 probe_answer_sha256=cases[0]['expected_sha256'])
            for backend, batch in [('cpu', 1), ('cpu', 2), ('cuda', 2)] +
            [(f'profile{i:02d}', (i % 64) + 1) for i in range(61)]]
        for lane, run, occupied in (('baseline', p['baseline'], 2 * SECOND),
                                    ('candidate', p['candidate']['run'], SECOND)):
            run['result']['occupied_ns'] = occupied
            run['result']['samples'] = [dict(input_sha256=case['input_sha256'],
                                             answer_sha256=case['expected_sha256'], latency_ns=1)
                                        for case in cases]
        self.rebind(p, baseline_setting=('cpu', 1), candidate_setting=('cuda', 2))

        self.assertEqual(len(p['capability']['profiles']), 64)
        self.assertEqual(len({(row['backend'], row['batch']) for row in p['capability']['profiles']}), 64)
        self.assertLess(len(canonical(p)), LIMIT)
        result = verify(p)
        self.assertEqual(result['decision'], 'prefer_candidate')
        self.assertEqual((result['metrics']['baseline']['samples'],
                          result['metrics']['baseline']['verified_positive'],
                          result['metrics']['baseline']['negative_failures'],
                          result['metrics']['baseline']['vu_per_min_ratio']), (256, 128, 0, [3840, 1]))
        self.assertEqual((result['metrics']['candidate']['samples'],
                          result['metrics']['candidate']['verified_positive'],
                          result['metrics']['candidate']['negative_failures'],
                          result['metrics']['candidate']['vu_per_min_ratio']), (256, 128, 0, [7680, 1]))

        p['candidate']['run']['result']['samples'][-1]['answer_sha256'] = h('changed final answer')
        result = verify(self.rebind(p, baseline_setting=('cpu', 1), candidate_setting=('cuda', 2)))
        self.assertEqual((result['decision'], result['reasons']),
                         ('reject_candidate', ['candidate_quality_failed']))
        self.assertEqual((result['metrics']['candidate']['samples'],
                          result['metrics']['candidate']['verified_positive'],
                          result['metrics']['candidate']['negative_failures'],
                          result['metrics']['candidate']['vu_per_min_ratio']), (256, 128, 1, [7680, 1]))

    def test_structured_list_overflow_and_invalid_manifest_boundaries(self):
        p = fixture()
        p['contract']['cases'] = [dict(p['contract']['cases'][0]) for _ in range(257)]
        with self.assertRaisesRegex(Invalid, 'invalid_list_size'):
            verify(p)

        for lane in ('baseline', 'candidate'):
            with self.subTest(lane=lane):
                p = fixture()
                run = p['baseline'] if lane == 'baseline' else p['candidate']['run']
                run['result']['samples'] = run['result']['samples'] * 128 + \
                    [deepcopy(run['result']['samples'][0])]
                self.assertEqual(len(run['result']['samples']), 257)
                with self.assertRaisesRegex(Invalid, 'invalid_list_size'):
                    verify(p)

        p = fixture()
        p['capability']['profiles'] = [
            dict(backend=f'profile{i:02d}', batch=1, target_sha256=h(f'target {i}'),
                 runtime_sha256=h(f'runtime {i}'), probe_capture_sha256=h(f'capture {i}'),
                 probe_answer_sha256=p['contract']['cases'][0]['expected_sha256'])
            for i in range(65)]
        with self.assertRaisesRegex(Invalid, 'invalid_list_size'):
            verify(p)

        p = fixture()
        p['contract']['cases'][1]['input_sha256'] = p['contract']['cases'][0]['input_sha256']
        with self.assertRaisesRegex(Invalid, 'invalid_case_manifest'):
            verify(p)
        p = fixture()
        p['contract']['cases'][0]['positive'] = False
        with self.assertRaisesRegex(Invalid, 'invalid_case_manifest'):
            verify(p)

        p = fixture()
        p['capability']['profiles'] = []
        result = verify(self.rebind(p, baseline_setting=None, candidate_setting=None))
        self.assertEqual((result['decision'], result['reasons'], result['metrics']),
                         ('hold', ['no_qualified_candidate_profile'], None))

    def test_complete_runs_report_multiple_grading_failures_in_order(self):
        def impair(packet, lane):
            run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
            result = run['result']
            # Keep the serial sum below occupied time while breaking the positive
            # and negative answers, worst-case latency, and both resource bounds.
            result['samples'][0]['answer_sha256'] = h(lane + ' wrong positive')
            result['samples'][1]['answer_sha256'] = h(lane + ' failed negative')
            result['samples'][0]['latency_ns'] = SECOND + 1
            result['samples'][1]['latency_ns'] = SECOND // 4
            result.update(occupied_ns=5 * SECOND, peak_bytes=8193)

        def assert_fixture_verdict(result, decision, reasons):
            self.assertEqual((result['decision'], result['reasons']), (decision, reasons))
            self.assertEqual(result['benchmark_admissibility'], 'fixture_only')
            self.assertEqual((result['action'], result['device_authority'], result['restoration'],
                              result['confirmation']), ('none', 'none', 'not_verified', 'not_verified'))

        expected_issues = ['quality_failed', 'latency_limit', 'resource_limit']

        # Candidate failures retain metrics for both completed arms. Failed
        # negative controls add a failure count but never useful positive units.
        p = fixture(); impair(p, 'candidate'); self.rebind(p)
        result = verify(p)
        assert_fixture_verdict(result, 'reject_candidate',
                               ['candidate_' + issue for issue in expected_issues])
        self.assertEqual(set(result['metrics']), {'baseline', 'candidate'})
        self.assertEqual((result['metrics']['candidate']['verified_positive'],
                          result['metrics']['candidate']['negative_failures'],
                          result['metrics']['candidate']['vu_per_min_ratio']), (0, 1, [0, 1]))
        self.assertEqual((result['metrics']['baseline']['verified_positive'],
                          result['metrics']['baseline']['negative_failures']), (1, 0))

        # The same combined faults on the incumbent block the faster candidate.
        p = fixture(); impair(p, 'baseline')
        cand = p['candidate']['run']['result']
        cand.update(occupied_ns=SECOND // 2, time_error_ns=0)
        for sample in cand['samples']:
            sample['latency_ns'] = SECOND // 4
        self.rebind(p)
        result = verify(p)
        assert_fixture_verdict(result, 'hold', ['baseline_' + issue for issue in expected_issues])
        self.assertEqual(set(result['metrics']), {'baseline', 'candidate'})
        self.assertGreater(result['metrics']['candidate']['vu_per_min_ratio'][0],
                           result['metrics']['baseline']['vu_per_min_ratio'][0])
        self.assertEqual((result['metrics']['baseline']['verified_positive'],
                          result['metrics']['baseline']['negative_failures'],
                          result['metrics']['baseline']['vu_per_min_ratio']), (0, 1, [0, 1]))

        # With both arms impaired, deterministic reporting is incumbent first;
        # the candidate's complete metrics remain available for diagnosis.
        p = fixture(); impair(p, 'baseline'); impair(p, 'candidate'); self.rebind(p)
        result = verify(p)
        assert_fixture_verdict(result, 'hold', ['baseline_' + issue for issue in expected_issues])
        self.assertEqual(set(result['metrics']), {'baseline', 'candidate'})
        for lane in ('baseline', 'candidate'):
            self.assertEqual((result['metrics'][lane]['verified_positive'],
                              result['metrics'][lane]['negative_failures'],
                              result['metrics'][lane]['vu_per_min_ratio']), (0, 1, [0, 1]))

        # Removing all faults restores a complete comparable pair.
        result = verify(self.rebind(fixture()))
        assert_fixture_verdict(result, 'prefer_candidate', ['bounded_correct_work_gain'])
        self.assertEqual(set(result['metrics']), {'baseline', 'candidate'})

    def rename_commitments(self, packet, *, salt='renamed', reverse_order=False):
        """Return (renamed_packet, opaque_mapping) with derived seals rebuilt.

        Preserves intentional equalities, mismatches and null markers across all
        opaque identifiers, then rebuilds contract, profile, capability and
        baseline references in dependency order.
        """
        def opaque_slots(doc):
            c, cap = doc['contract'], doc['capability']
            for key in ('context_sha256', 'workload_sha256', 'model_sha256', 'rubric_sha256'):
                yield c, key
            for row in c['cases']:
                yield row, 'input_sha256'
                yield row, 'expected_sha256'
            for key in ('machine_sha256', 'environment_sha256'):
                yield cap, key
            for profile in cap['profiles']:
                for key in ('target_sha256', 'runtime_sha256',
                            'probe_capture_sha256', 'probe_answer_sha256'):
                    if profile[key] is not None:
                        yield profile, key
            for run in (doc['baseline'], doc['candidate']['run']):
                if run['result'] is None:
                    continue
                result = run['result']
                yield result, 'capture_sha256'
                for sample in result['samples']:
                    yield sample, 'input_sha256'
                    if sample['answer_sha256'] is not None:
                        yield sample, 'answer_sha256'

        original_profile_digests = {digest(row) for row in packet['capability']['profiles']}
        old_values = []
        seen = set()
        for owner, key in opaque_slots(packet):
            val = owner[key]
            if val not in seen:
                seen.add(val)
                old_values.append(val)
        for run in (packet['baseline'], packet['candidate']['run']):
            result = run['result']
            if result is not None and result['profile_sha256'] not in original_profile_digests:
                val = result['profile_sha256']
                if val not in seen:
                    seen.add(val)
                    old_values.append(val)

        if reverse_order:
            ordered_old = sorted(old_values)
            replacements = sorted(h(f'{salt}:rev:{i}') for i in range(len(ordered_old)))
            mapping = dict(zip(ordered_old, reversed(replacements)))
        else:
            mapping = {val: h(f'{salt}:{i}') for i, val in enumerate(old_values)}

        out = deepcopy(packet)
        profile_map = {}
        for old_prof, new_prof in zip(packet['capability']['profiles'], out['capability']['profiles']):
            old_prof_digest = digest(old_prof)
            for key in ('target_sha256', 'runtime_sha256',
                        'probe_capture_sha256', 'probe_answer_sha256'):
                if new_prof[key] is not None:
                    new_prof[key] = mapping[new_prof[key]]
            profile_map[old_prof_digest] = digest(new_prof)

        for owner, key in opaque_slots(out):
            if owner in out['capability']['profiles']:
                continue
            owner[key] = mapping[owner[key]]

        contract_sha = digest(out['contract'])
        out['capability']['contract_sha256'] = contract_sha
        cap_sha = digest(out['capability'])
        for run in (out['baseline'], out['candidate']['run']):
            run['contract_sha256'] = contract_sha
            run['capability_sha256'] = cap_sha
            if run['result'] is not None:
                old_ref = run['result']['profile_sha256']
                run['result']['profile_sha256'] = profile_map.get(old_ref, mapping.get(old_ref, old_ref))
        out['candidate']['baseline_sha256'] = digest(out['baseline'])
        return out, mapping

    def test_commitment_renaming_preserves_complete_verdicts_and_hides_identifiers(self):
        scenarios = []

        scenarios.append(('qualified_candidate', fixture(),
                          ('prefer_candidate', ['bounded_correct_work_gain'])))

        fallback = fixture(requested='cuda', accelerator=None, observed='cpu')
        self.rebind(fallback, candidate_setting=('cpu', 2))
        scenarios.append(('cpu_fallback', fallback,
                          ('prefer_candidate', ['bounded_correct_work_gain'])))

        wrong_neg = fixture()
        wrong_neg['candidate']['run']['result']['samples'][1]['answer_sha256'] = h('wrong negative')
        self.rebind(wrong_neg, candidate_setting=('cuda', 2))
        scenarios.append(('wrong_negative_answer', wrong_neg,
                          ('reject_candidate', ['candidate_quality_failed'])))

        missing_ans = fixture()
        missing_ans['candidate']['run']['result']['samples'][0]['answer_sha256'] = None
        self.rebind(missing_ans, candidate_setting=('cuda', 2))
        scenarios.append(('missing_answer', missing_ans,
                          ('reject_candidate', ['candidate_quality_failed'])))

        shared = fixture()
        cpu_two = next(row for row in shared['capability']['profiles']
                       if (row['backend'], row['batch']) == ('cpu', 2))
        cuda_two = next(row for row in shared['capability']['profiles']
                        if (row['backend'], row['batch']) == ('cuda', 2))
        cpu_two['probe_capture_sha256'] = cuda_two['probe_capture_sha256']
        self.rebind(shared, candidate_setting=('cuda', 2))
        scenarios.append(('shared_capture_hold', shared,
                          ('hold', ['candidate_profile_shared_probe_capture'])))

        for label, packet, expected_outcome in scenarios:
            with self.subTest(scenario=label):
                saved = deepcopy(packet)
                before = verify(packet)
                self.assertEqual((before['decision'], before['reasons']), expected_outcome)

                renamed, mapping = self.rename_commitments(packet, salt='alpha')
                renamed_again, mapping_again = self.rename_commitments(packet, salt='alpha')
                self.assertEqual(canonical(renamed), canonical(renamed_again))
                self.assertEqual(mapping, mapping_again)
                self.assertEqual(packet, saved)
                self.assertNotEqual(renamed, saved)

                after = verify(renamed)
                self.assertEqual(after, before)

                encoded = json.dumps(after)
                for old_id, new_id in mapping.items():
                    self.assertNotEqual(old_id, new_id)
                    self.assertNotIn(old_id, encoded)
                    self.assertNotIn(new_id, encoded)
                for derived in (digest(packet['contract']), digest(renamed['contract']),
                                digest(packet['capability']), digest(renamed['capability']),
                                digest(packet['baseline']), digest(renamed['baseline'])):
                    self.assertNotIn(derived, encoded)

    def test_commitment_renaming_with_reversed_lexical_order_preserves_verdict(self):
        packet = fixture()
        saved = deepcopy(packet)
        before = verify(packet)

        reversed_packet, mapping = self.rename_commitments(packet, salt='lexical', reverse_order=True)
        self.assertEqual(packet, saved)
        self.assertEqual(len(mapping), len(set(mapping.values())))

        ordered_old = sorted(mapping)
        for left, right in zip(ordered_old, ordered_old[1:]):
            self.assertLess(left, right)
            self.assertGreater(mapping[left], mapping[right])

        after = verify(reversed_packet)
        self.assertEqual(after, before)
        encoded = json.dumps(after)
        for old_id, new_id in mapping.items():
            self.assertNotIn(old_id, encoded)
            self.assertNotIn(new_id, encoded)

    def test_stale_input_and_profile_controls_reach_specific_mismatches(self):
        # Leave one sample input stale while updating unrelated seals.
        original = fixture()
        saved = deepcopy(original)
        stale_input, mapping = self.rename_commitments(original, salt='ctrl-input')
        old_input = original['candidate']['run']['result']['samples'][0]['input_sha256']
        stale_input['candidate']['run']['result']['samples'][0]['input_sha256'] = old_input
        stale_input['capability']['contract_sha256'] = digest(stale_input['contract'])
        cap_sha = digest(stale_input['capability'])
        contract_sha = digest(stale_input['contract'])
        for run in (stale_input['baseline'], stale_input['candidate']['run']):
            run['contract_sha256'] = contract_sha
            run['capability_sha256'] = cap_sha
        stale_input['candidate']['baseline_sha256'] = digest(stale_input['baseline'])
        input_verdict = self.held(stale_input, 'candidate_input_manifest_mismatch')
        self.assertEqual(original, saved)
        for old_id, new_id in mapping.items():
            self.assertNotIn(old_id, json.dumps(input_verdict))
            self.assertNotIn(new_id, json.dumps(input_verdict))

        # Leave one observed profile reference stale while updating unrelated seals.
        stale_profile, mapping = self.rename_commitments(original, salt='ctrl-profile')
        old_profile_ref = original['candidate']['run']['result']['profile_sha256']
        stale_profile['candidate']['run']['result']['profile_sha256'] = old_profile_ref
        stale_profile['capability']['contract_sha256'] = digest(stale_profile['contract'])
        cap_sha = digest(stale_profile['capability'])
        contract_sha = digest(stale_profile['contract'])
        for run in (stale_profile['baseline'], stale_profile['candidate']['run']):
            run['contract_sha256'] = contract_sha
            run['capability_sha256'] = cap_sha
        stale_profile['candidate']['baseline_sha256'] = digest(stale_profile['baseline'])
        profile_verdict = self.held(stale_profile, 'candidate_observed_profile_mismatch')
        self.assertEqual(original, saved)
        for old_id, new_id in mapping.items():
            self.assertNotIn(old_id, json.dumps(profile_verdict))
            self.assertNotIn(new_id, json.dumps(profile_verdict))


class CliTests(Synthetic):
    def test_output_delivery_handles_short_writes_and_flushes_each_document(self):
        class ShortSink:
            def __init__(self, width):
                self.width = width
                self.data = bytearray()
                self.flushes = 0

            def write(self, data):
                count = min(self.width, len(data))
                self.data.extend(data[:count])
                return count

            def flush(self):
                self.flushes += 1

        packets = [fixture(), fixture(accel_probe='missing')]
        documents = [verify(packets[0]), verify(packets[1]),
                     {'schema': VERDICT, 'error': 'invalid_json_or_input'}]
        raw_inputs = [canonical(packets[0]), canonical(packets[1]), b'bad input']
        for width in (1, 7, 4096):
            with self.subTest(width=width):
                for raw, document, status in zip(raw_inputs, documents, (0, 0, 2)):
                    sink = ShortSink(width)
                    fake_stdin = type('Input', (), {'buffer': type('Buffer', (), {
                        'read': lambda self, size, data=raw: data})()})()
                    fake_stdout = type('Output', (), {'buffer': sink})()
                    with patch('measurement.inference.sys.stdin', fake_stdin), \
                         patch('measurement.inference.sys.stdout', fake_stdout), \
                         patch('measurement.inference.sys.argv', ['inference']):
                        self.assertEqual(main(), status)
                    self.assertEqual(bytes(sink.data), canonical(document) + b'\n')
                    self.assertEqual(sink.flushes, 1)

    def test_output_failures_stop_without_a_second_document_or_exception_text(self):
        class BadSink:
            def __init__(self, behavior):
                self.behavior = behavior
                self.data = bytearray()
                self.flushes = 0
                self.calls = 0

            def write(self, data):
                self.calls += 1
                if self.behavior == 'stalled':
                    return 0
                if self.behavior == 'impossible':
                    return len(data) + 1
                if self.behavior == 'broken':
                    raise BrokenPipeError('PRIVATE sink diagnostic')
                if self.behavior == 'partial-stall' and self.calls > 1:
                    return 0
                self.data.extend(data[:1])
                return 1

            def flush(self):
                self.flushes += 1
                if self.behavior == 'flush':
                    raise OSError('PRIVATE flush diagnostic')

        cases = [('stalled', fixture()), ('impossible', fixture(accel_probe='missing')),
                 ('partial-stall', b'bad input'), ('broken', b'bad input'), ('flush', fixture())]
        for behavior, packet in cases:
            with self.subTest(behavior=behavior):
                raw = canonical(packet) if type(packet) is dict else packet
                sink = BadSink(behavior)
                fake_stdin = type('Input', (), {'buffer': type('Buffer', (), {
                    'read': lambda self, size, data=raw: data})()})()
                fake_stdout = type('Output', (), {'buffer': sink})()
                with patch('measurement.inference.sys.stdin', fake_stdin), \
                     patch('measurement.inference.sys.stdout', fake_stdout), \
                     patch('measurement.inference.sys.argv', ['inference']), \
                     patch('measurement.inference.sys.stderr') as stderr:
                    self.assertEqual(main(), 1)
                self.assertNotIn(b'PRIVATE', sink.data)
                self.assertNotIn('PRIVATE', str(stderr.write.call_args_list))
                self.assertLessEqual(sink.flushes, 1)
                self.assertLessEqual(sink.calls, LIMIT + 1)

    def test_closed_stdout_pipe_exits_without_traceback(self):
        root = Path(__file__).resolve().parents[2]
        script = ('import os,runpy,sys; sys.path.insert(0,sys.argv[1]); '
                  'del sys.argv[1]; '
                  'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)')
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        try:
            child = subprocess.run([sys.executable, '-IB', '-c', script, str(root)],
                                   input=canonical(fixture()), stdout=write_fd,
                                   stderr=subprocess.PIPE, pass_fds=(write_fd,), timeout=15)
        finally:
            os.close(write_fd)
        self.assertEqual(child.returncode, 1)
        self.assertEqual(child.stderr, b'inference: output delivery failed\n')

    def test_valid_decisions_through_module_entry_point(self):
        cases = []
        rebind = PairTests().rebind

        tie = fixture()
        tie['candidate']['run']['result']['occupied_ns'] = tie['baseline']['result']['occupied_ns']
        rebind(tie)
        cases.append(('tie', tie, 'keep_incumbent', ['no_useful_rate_gain'],
                      {'status': 'supported', 'backend': 'cuda',
                       'reasons': ['requested_probe_match']}, 'fixture_only', True))

        overlap = fixture()
        overlap['baseline']['result'].update(occupied_ns=2 * SECOND, time_error_ns=7)
        overlap['candidate']['run']['result'].update(occupied_ns=2 * SECOND - 10, time_error_ns=3)
        rebind(overlap)
        cases.append(('uncertainty overlap', overlap, 'keep_incumbent', ['gain_within_uncertainty'],
                      {'status': 'supported', 'backend': 'cuda',
                       'reasons': ['requested_probe_match']}, 'fixture_only', True))

        negative = fixture()
        negative['candidate']['run']['result']['occupied_ns'] = SECOND // 2
        negative['candidate']['run']['result']['samples'][1]['answer_sha256'] = h('wrong negative control')
        rebind(negative)
        cases.append(('faster candidate fails negative control', negative, 'reject_candidate',
                      ['candidate_quality_failed'], {'status': 'supported', 'backend': 'cuda',
                                                       'reasons': ['requested_probe_match']},
                      'fixture_only', True))

        incumbent = fixture()
        profile = next(row for row in incumbent['capability']['profiles']
                       if (row['backend'], row['batch']) == ('cpu', 1))
        profile['probe_capture_sha256'] = None
        rebind(incumbent)
        cases.append(('unqualified incumbent', incumbent, 'hold', ['baseline_profile_unqualified'],
                      {'status': 'supported', 'backend': 'cuda',
                       'reasons': ['requested_probe_match']},
                      'inadmissible', False))

        denied = fixture()
        denied['candidate']['run'].update(origin='unknown', outcome='denied', result=None)
        rebind(denied, candidate_setting=None)
        cases.append(('denied run', denied, 'hold', ['candidate_denied'],
                      {'status': 'not_evaluated', 'backend': None, 'reasons': []},
                      'inadmissible', False))

        fallback = fixture(requested='cuda', accelerator=None, observed='cpu')
        rebind(fallback, candidate_setting=('cpu', 2))
        cases.append(('qualified same-batch CPU fallback', fallback, 'prefer_candidate',
                      ['bounded_correct_work_gain'], {'status': 'cpu_fallback', 'backend': 'cpu',
                                                       'reasons': ['requested_profile_missing', 'cpu_probe_match']},
                      'fixture_only', True))

        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-IB', '-c',
                'import sys,runpy; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; '
                'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)', str(root)]
        for label, packet, decision, reasons, support, admissibility, has_metrics in cases:
            with self.subTest(case=label):
                expected = verify(packet)
                self.assertEqual((expected['decision'], expected['reasons']), (decision, reasons))
                self.assertEqual(expected['support'], support)
                self.assertEqual(expected['benchmark_admissibility'], admissibility)
                self.assertEqual(expected['metrics'] is not None, has_metrics)
                self.assertEqual((expected['action'], expected['device_authority'],
                                  expected['restoration'], expected['confirmation']),
                                 ('none', 'none', 'not_verified', 'not_verified'))
                if has_metrics:
                    self.assertEqual(expected['metrics']['baseline']['vu_per_min_ratio'], [30, 1])
                    if label == 'faster candidate fails negative control':
                        self.assertEqual(expected['metrics']['candidate']['negative_failures'], 1)
                    else:
                        self.assertEqual(expected['metrics']['candidate']['negative_failures'], 0)
                    self.assertEqual(expected['benchmark_admissibility'], 'fixture_only')
                self.assertEqual(packet['capability']['origin'], 'dry_run')
                child = subprocess.run(argv, input=canonical(packet), cwd=self.area,
                                       capture_output=True, timeout=15)
                self.assertEqual((child.returncode, child.stdout, child.stderr),
                                 (0, canonical(expected) + b'\n', b''))
                self.assertEqual(list(self.area.iterdir()), [])

    def test_two_cold_rebuilds_from_empty_cwd_and_read_only_failure(self):
        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-IB', '-c', 'import sys,runpy; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; '
                'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)', str(root)]
        p = fixture(); raw = canonical(p); expected = canonical(verify(p))+b'\n'
        for data, code, output in [(raw, 0, expected), (raw, 0, expected),
                                   (b'{"a":1,"a":2}', 2, canonical({'schema': VERDICT, 'error': 'duplicate_key'})+b'\n'),
                                   (b'x'*(LIMIT+1), 2, canonical({'schema': VERDICT, 'error': 'packet_too_large'})+b'\n')]:
            child = subprocess.run(argv, input=data, cwd=self.area, capture_output=True, timeout=15)
            self.assertEqual((child.returncode, child.stdout, child.stderr), (code, output, b''))
            self.assertEqual(list(self.area.iterdir()), [])

    def test_stdin_contract_boundaries_and_rejected_packets_are_sanitized(self):
        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-IB', '-c', 'import sys,runpy; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; '
                'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)', str(root)]
        raw = canonical(fixture())
        self.assertLessEqual(len(raw), LIMIT)
        at_limit = raw + b' ' * (LIMIT - len(raw))
        self.assertEqual(len(at_limit), LIMIT)
        marker = b'PRIVATE-MARKER-7e24'
        sample_needle = b'"latency_ns":250000000'
        self.assertEqual(raw.count(sample_needle), 2)
        nested_duplicate = raw.replace(
            sample_needle,
            b'"latency_ns":250000000,"private":"' + marker +
            b'","nested":{"same":1,"same":2}', 1)
        self.assertIn(marker, nested_duplicate)
        self.assertIn(b'"nested":{"same":1,"same":2}', nested_duplicate)
        rejected = [
            (nested_duplicate, 'duplicate_key'),
            (b'{"private":"' + marker + b'","value":"\xff"}', 'invalid_json_or_input'),
            (b'{} {}', 'invalid_json_or_input'),
            (b'{"private":"' + marker + b'","value":1.5}', 'non-wire value'),
            (b'{"private":"' + marker + b'","value":NaN}', 'non-wire value'),
            (b'[' * 1200 + b'0' + b']' * 1200, 'too deeply nested'),
        ]
        cases = [(at_limit, 0, canonical(verify(fixture())) + b'\n')]
        cases.append((at_limit + b' ', 2,
                      canonical({'schema': VERDICT, 'error': 'packet_too_large'}) + b'\n'))
        cases.extend((data, 2, canonical({'schema': VERDICT, 'error': error}) + b'\n')
                     for data, error in rejected)
        for data, code, output in cases:
            with self.subTest(size=len(data), code=code):
                child = subprocess.run(argv, input=data, cwd=self.area, capture_output=True, timeout=15)
                self.assertEqual((child.returncode, child.stdout, child.stderr), (code, output, b''))
                self.assertEqual(list(self.area.iterdir()), [])
                self.assertNotIn(marker, child.stdout)

        child = subprocess.run(argv + ['unexpected'], input=raw, cwd=self.area,
                               capture_output=True, timeout=15)
        expected = canonical({'schema': VERDICT, 'error': 'usage_read_json_from_stdin'}) + b'\n'
        self.assertEqual((child.returncode, child.stdout, child.stderr), (2, expected, b''))
        self.assertEqual(list(self.area.iterdir()), [])

    def test_stdin_nested_closed_shape_failures_have_exact_sanitized_envelope(self):
        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-IB', '-c', 'import sys,runpy; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; '
                'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)', str(root)]
        malformed = []
        sample = fixture()
        del sample['candidate']['run']['result']['samples'][0]['latency_ns']
        malformed.append(sample)
        skipped_profile = fixture()
        skipped_profile['capability']['profiles'][1]['private_marker'] = 'synthetic only'
        malformed.append(skipped_profile)
        expected = canonical({'schema': VERDICT, 'error': 'invalid_fields'}) + b'\n'
        for packet in malformed:
            with self.subTest(shape='nested'):
                child = subprocess.run(argv, input=canonical(packet), cwd=self.area,
                                       capture_output=True, timeout=15)
                self.assertEqual((child.returncode, child.stdout, child.stderr), (2, expected, b''))
                self.assertNotIn(b'private_marker', child.stdout)
                self.assertNotIn(b'synthetic only', child.stdout)
                self.assertEqual(list(self.area.iterdir()), [])

    def test_stock_module_stdin_holds_live_claims_and_reports_bad_json(self):
        argv = [sys.executable, '-BEs', '-m', 'measurement.inference']
        root = Path(__file__).resolve().parents[2]
        for raw, code, key, val in [(canonical(fixture(origin='measured_elsewhere', realm='live')), 0,
                                    'reasons', ['independent_pins_missing']),
                                   (b'not a packet', 2, 'error', 'invalid_json_or_input')]:
            child = subprocess.run(argv, input=raw, cwd=root, capture_output=True, timeout=15)
            self.assertEqual((child.returncode, child.stderr), (code, b''))
            self.assertEqual(json.loads(child.stdout)[key], val)


if __name__ == '__main__':
    unittest.main()
