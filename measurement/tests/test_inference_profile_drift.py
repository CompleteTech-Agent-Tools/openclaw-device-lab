"""Offline dry-run checks for observed profile drift under refreshed capabilities.

All packets use fixture/dry_run synthetic data only. Fixture rates are not
measured performance.
"""
from copy import deepcopy
import json
import unittest

from measurement import canonical, digest
from measurement.inference import verify
from measurement.tests.support import h
from measurement.tests.test_inference import fixture


DRIFT_FIELDS = ('target_sha256', 'runtime_sha256')


def find_profile(packet, setting):
    """Return the unique profile matching (backend, batch)."""
    matches = [row for row in packet['capability']['profiles']
               if (row['backend'], row['batch']) == setting]
    if len(matches) != 1:
        raise AssertionError(f'expected one profile for {setting}, got {len(matches)}')
    return matches[0]


def rebind_links(packet):
    """Refresh both runs' capability links and reseal the baseline only."""
    cap_sha = digest(packet['capability'])
    packet['baseline']['capability_sha256'] = cap_sha
    packet['candidate']['run']['capability_sha256'] = cap_sha
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def rotate_profiles(profiles, offset):
    if not profiles:
        return []
    shift = offset % len(profiles)
    return profiles[shift:] + profiles[:shift]


def profile_orderings(profiles):
    """Yield distinct deterministic orderings of the capability profile list."""
    seen = set()
    candidates = [
        list(profiles),
        list(reversed(profiles)),
        rotate_profiles(list(profiles), 1),
        sorted(profiles, key=lambda row: (row['backend'], row['batch'])),
    ]
    for ordered in candidates:
        key = tuple((row['backend'], row['batch']) for row in ordered)
        if key not in seen:
            seen.add(key)
            yield [deepcopy(row) for row in ordered]


def capture_ids(packet):
    """Collect every benchmark and probe capture commitment in the packet."""
    ids = {
        packet['baseline']['result']['capture_sha256'],
        packet['candidate']['run']['result']['capture_sha256'],
    }
    for profile in packet['capability']['profiles']:
        if profile['probe_capture_sha256'] is not None:
            ids.add(profile['probe_capture_sha256'])
    return ids


def shared_setting_fixture():
    """Dry-run packet where both arms share ('cpu', 2) with distinct captures."""
    packet = fixture(requested='cpu', accelerator=None, observed='cpu')
    shared = digest(find_profile(packet, ('cpu', 2)))
    packet['baseline']['result']['profile_sha256'] = shared
    packet['candidate']['run']['result']['profile_sha256'] = shared
    return rebind_links(packet)


def fallback_with_unused_profile_fixture():
    """Dry-run fallback packet with an unused profile at an unrequested batch."""
    packet = fixture(requested='cuda', accelerator=None, observed='cpu')
    answer = packet['contract']['cases'][0]['expected_sha256']
    packet['capability']['profiles'].append(dict(
        backend='rocm',
        batch=3,
        target_sha256=h('rocm unused target'),
        runtime_sha256=h('rocm unused runtime'),
        probe_capture_sha256=h('rocm 3 unused capture'),
        probe_answer_sha256=answer,
    ))
    return rebind_links(packet)


def mutate_profile_field(packet, setting, field, tag):
    """Mutate only target_sha256 or runtime_sha256 at a fixed (backend, batch)."""
    profile = find_profile(packet, setting)
    old_digest = digest(profile)
    profile[field] = h(tag)
    new_digest = digest(profile)
    assert new_digest != old_digest
    rebind_links(packet)
    return old_digest, new_digest


class ProfileDriftTests(unittest.TestCase):
    def assert_dry_run_packet(self, packet):
        self.assertEqual(packet['realm'], 'fixture')
        self.assertEqual(packet['capability']['origin'], 'dry_run')
        self.assertEqual(packet['baseline']['origin'], 'dry_run')
        self.assertEqual(packet['candidate']['run']['origin'], 'dry_run')
        self.assertNotEqual(
            packet['baseline']['result']['capture_sha256'],
            packet['candidate']['run']['result']['capture_sha256'],
        )

    def assert_no_capture_disclosure(self, packet, verdict):
        rendered_json = json.dumps(verdict)
        rendered_wire = canonical(verdict).decode('ascii')
        for cid in capture_ids(packet):
            self.assertNotIn(cid, rendered_json)
            self.assertNotIn(cid, rendered_wire)

    def assert_profile_hold(self, packet, reason, expected_support):
        self.assert_dry_run_packet(packet)
        saved = deepcopy(packet)
        verdict = verify(packet)
        self.assertEqual(packet, saved)
        self.assertEqual(verdict['decision'], 'hold')
        self.assertEqual(verdict['reasons'], [reason])
        self.assertEqual(verdict['support'], expected_support)
        self.assertEqual(verdict['benchmark_admissibility'], 'inadmissible')
        self.assertIsNone(verdict['metrics'])
        self.assertEqual(
            (verdict['action'], verdict['device_authority'],
             verdict['restoration'], verdict['confirmation']),
            ('none', 'none', 'not_verified', 'not_verified'),
        )
        self.assert_no_capture_disclosure(packet, verdict)
        return verdict

    def assert_control_invariant_across_orderings(self, packet, expected):
        self.assert_dry_run_packet(packet)
        count = 0
        for ordered_profiles in profile_orderings(packet['capability']['profiles']):
            count += 1
            reordered = deepcopy(packet)
            reordered['capability']['profiles'] = ordered_profiles
            rebind_links(reordered)
            saved = deepcopy(reordered)
            verdict = verify(reordered)
            self.assertEqual(reordered, saved)
            self.assertEqual(verdict, expected)
            self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
            self.assert_no_capture_disclosure(reordered, verdict)
        self.assertGreaterEqual(count, 2)

    def test_direct_accelerator_stale_observed_profile_holds_per_arm(self):
        expected_support = {
            'status': 'supported',
            'backend': 'cuda',
            'reasons': ['requested_probe_match'],
        }
        for field in DRIFT_FIELDS:
            with self.subTest(arm='candidate', field=field):
                packet = fixture()
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cuda', 2), field, f'cuda drifted {field}')
                # Retain the old candidate profile digest while both capability
                # links and the baseline seal reflect the refreshed snapshot.
                self.assertEqual(packet['candidate']['run']['result']['profile_sha256'], old_sha)
                self.assertNotEqual(old_sha, new_sha)
                self.assert_profile_hold(
                    packet, 'candidate_observed_profile_mismatch', expected_support)

            with self.subTest(arm='baseline', field=field):
                packet = fixture()
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cpu', 1), field, f'cpu1 drifted {field}')
                # Candidate remains bound to the current ('cuda', 2) profile so
                # verification reaches the baseline qualification check.
                self.assertEqual(packet['baseline']['result']['profile_sha256'], old_sha)
                self.assertNotEqual(old_sha, new_sha)
                self.assert_profile_hold(
                    packet, 'baseline_profile_unqualified', expected_support)

    def test_same_batch_cpu_fallback_stale_observed_profile_holds_per_arm(self):
        expected_support = {
            'status': 'cpu_fallback',
            'backend': 'cpu',
            'reasons': ['requested_profile_missing', 'cpu_probe_match'],
        }
        for field in DRIFT_FIELDS:
            with self.subTest(arm='candidate', field=field):
                packet = fixture(requested='cuda', accelerator=None, observed='cpu')
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cpu', 2), field, f'fallback cpu2 drifted {field}')
                self.assertEqual(packet['candidate']['run']['result']['profile_sha256'], old_sha)
                self.assertNotEqual(old_sha, new_sha)
                self.assert_profile_hold(
                    packet, 'candidate_observed_profile_mismatch', expected_support)

            with self.subTest(arm='baseline', field=field):
                packet = fixture(requested='cuda', accelerator=None, observed='cpu')
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cpu', 1), field, f'fallback cpu1 drifted {field}')
                self.assertEqual(packet['baseline']['result']['profile_sha256'], old_sha)
                self.assertNotEqual(old_sha, new_sha)
                self.assert_profile_hold(
                    packet, 'baseline_profile_unqualified', expected_support)

    def test_shared_qualified_setting_stale_observed_profile_holds_per_arm(self):
        expected_support = {
            'status': 'supported',
            'backend': 'cpu',
            'reasons': ['requested_probe_match'],
        }
        for field in DRIFT_FIELDS:
            with self.subTest(arm='candidate', field=field):
                packet = shared_setting_fixture()
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cpu', 2), field, f'shared drifted {field} candidate')
                # Refresh only baseline; candidate keeps the previous digest.
                packet['baseline']['result']['profile_sha256'] = new_sha
                rebind_links(packet)
                self.assertEqual(packet['candidate']['run']['result']['profile_sha256'], old_sha)
                self.assert_profile_hold(
                    packet, 'candidate_observed_profile_mismatch', expected_support)

            with self.subTest(arm='baseline', field=field):
                packet = shared_setting_fixture()
                old_sha, new_sha = mutate_profile_field(
                    packet, ('cpu', 2), field, f'shared drifted {field} baseline')
                # Refresh only candidate; baseline keeps the previous digest.
                packet['candidate']['run']['result']['profile_sha256'] = new_sha
                rebind_links(packet)
                self.assertEqual(packet['baseline']['result']['profile_sha256'], old_sha)
                self.assert_profile_hold(
                    packet, 'baseline_profile_unqualified', expected_support)

    def test_refreshed_and_unused_profile_controls_keep_verdict_across_orderings(self):
        scenarios = [
            ('direct_accelerator', fixture, ('cpu', 1), ('cuda', 2), ('cpu', 2),
             'supported', 'cuda', 'prefer_candidate'),
            ('cpu_fallback', fallback_with_unused_profile_fixture, ('cpu', 1), ('cpu', 2), ('rocm', 3),
             'cpu_fallback', 'cpu', 'prefer_candidate'),
            ('shared_setting', shared_setting_fixture, ('cpu', 2), ('cpu', 2), ('cpu', 1),
             'supported', 'cpu', 'prefer_candidate'),
        ]
        for label, build, base_setting, cand_setting, unused_setting, status, backend, decision in scenarios:
            baseline_packet = build()
            self.assert_dry_run_packet(baseline_packet)
            control = verify(baseline_packet)
            self.assertEqual(control['decision'], decision)
            self.assertEqual(control['support']['status'], status)
            self.assertEqual(control['support']['backend'], backend)
            self.assertEqual(control['benchmark_admissibility'], 'fixture_only')
            self.assert_no_capture_disclosure(baseline_packet, control)

            for field in DRIFT_FIELDS:
                with self.subTest(scenario=label, control='refreshed', field=field):
                    refreshed = build()
                    _, base_new = mutate_profile_field(
                        refreshed, base_setting, field, f'{label} refreshed base {field}')
                    refreshed['baseline']['result']['profile_sha256'] = base_new
                    if cand_setting == base_setting:
                        cand_new = base_new
                    else:
                        _, cand_new = mutate_profile_field(
                            refreshed, cand_setting, field, f'{label} refreshed cand {field}')
                    refreshed['candidate']['run']['result']['profile_sha256'] = cand_new
                    rebind_links(refreshed)
                    self.assert_control_invariant_across_orderings(refreshed, control)

                with self.subTest(scenario=label, control='unused_profile', field=field):
                    unused = build()
                    base_before = unused['baseline']['result']['profile_sha256']
                    cand_before = unused['candidate']['run']['result']['profile_sha256']
                    mutate_profile_field(
                        unused, unused_setting, field, f'{label} unused {field}')
                    # Neither arm's observed profile digest changes.
                    self.assertEqual(unused['baseline']['result']['profile_sha256'], base_before)
                    self.assertEqual(unused['candidate']['run']['result']['profile_sha256'], cand_before)
                    self.assert_control_invariant_across_orderings(unused, control)


if __name__ == '__main__':
    unittest.main()
