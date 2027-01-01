"""Selection-dimension binding tests across unchanged route closures."""
import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from common import Hold, decode, encode, save, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE
from test_routes import UNTIL, WHEN, fixture, h

AT = utc('2002-01-01T00:00:00Z')
DEVICE_A = h('device-a')
DEVICE_B = h('device-b')
DEVICE_C = h('device-c')
PRIVATE_MARKER = 'PRIVATE_BINDING_MARKER_4c82'


def make_selection(kind, name, **overrides):
    return dict(
        kind=kind,
        name=name,
        candidate=h('candidate-a'),
        release=h('release-a'),
        artifact=h('artifact-a'),
        attempt=h('attempt-a'),
        previous=None,
        variant='base',
        classes=['restart', 'speed'],
        devices=[DEVICE_A, DEVICE_B],
        source='sample',
    ) | overrides


def make_receipt(key, binding, *, issued=WHEN, expires=UNTIL, verdict=None,
                 issuer='synthetic', reviewer='separate', evidence=None, review=None):
    return dict(
        key=key,
        binding=binding,
        issuer=issuer,
        reviewer=reviewer,
        evidence=h(key) if evidence is None else evidence,
        review=h('review:' + key) if review is None else review,
        verdict=('ACCEPT' if key.startswith('task/') else 'PASS') if verdict is None else verdict,
        issued=issued,
        expires=expires,
    )


def make_catalog(raw, bindings, selection, receipts):
    return dict(
        routes=sha(encode(raw)),
        bindings=sha(encode(bindings)),
        selection=sha(encode(selection)),
        receipts={k: sha(encode(v)) for k, v in receipts.items()},
    )


def rebind_receipts(old_receipts, new_selection, *, stale=None):
    new_binding = sha(encode(new_selection))
    rebound = {}
    for key, proof in old_receipts.items():
        if key == stale:
            rebound[key] = copy.deepcopy(proof)
        else:
            rebound[key] = copy.deepcopy(proof) | dict(binding=new_binding)
    return rebound


def add_group(receipts, binding, keys, *, issued, **overrides):
    for key in keys:
        receipts[key] = make_receipt(key, binding, issued=issued, **overrides)


def add_device_checks(receipts, binding, task, devices, tags, *, issued, **overrides):
    keys = ['check/' + task + '/' + device + '/' + tag
            for device in devices for tag in tags.split()]
    add_group(receipts, binding, keys, issued=issued, **overrides)


def survey_receipts(roles, selection, **overrides):
    binding = sha(encode(selection))
    receipts = {}
    schedule = (
        ('task/ballot', '2001-01-01T00:00:00Z'),
        ('evidence/eligible', '2001-01-01T00:00:00Z'),
        ('task/' + roles['certificate'], '2001-01-02T00:00:00Z'),
        ('decision/certificate', '2001-01-03T00:00:00Z'),
        ('task/' + roles['readiness'], '2001-01-04T00:00:00Z'),
        ('decision/readiness', '2001-01-05T00:00:00Z'),
        ('action/explicit-grant', '2001-01-07T00:00:00Z'),
        ('action/attempt', '2001-01-08T00:00:00Z'),
        ('post/survey/filed', '2001-01-09T00:00:00Z'),
        ('task/' + roles['execution'], '2001-01-10T00:00:00Z'),
        ('decision/execution', '2001-01-11T00:00:00Z'),
    )
    for key, issued in schedule:
        receipts[key] = make_receipt(key, binding, issued=issued, **overrides)
    return receipts


def claims_receipts(roles, selection, **overrides):
    binding = sha(encode(selection))
    devices = selection['devices']
    receipts = {}
    class_tags = ('class-controls actual-treatment independent-readback recovery-reserve '
                  'operation-recheck fresh-grant fenced-lease')
    add_device_checks(receipts, binding, roles['operation'], devices, SIMPLE['operation'],
                      issued='2001-01-01T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['operation']],
              issued='2001-01-02T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, 'cold', devices, class_tags + ' boot-inverse',
                      issued='2001-01-03T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, 'hot', devices, class_tags,
                      issued='2001-01-03T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/cold', 'task/hot'],
              issued='2001-01-04T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, roles['combine'], devices,
                      'actual-compatible-treatments sustained-proof fresh-grant fenced-lease',
                      issued='2001-01-05T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['combine']],
              issued='2001-01-06T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, roles['promotion'], devices,
                      'actual-matching-source fresh-confirmation scientific-decision verified-promotion',
                      issued='2001-01-07T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['promotion']],
              issued='2001-01-08T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, roles['retention'], devices,
                      'signed-winner verified-winner matching-readback',
                      issued='2001-01-09T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['retention']],
              issued='2001-01-10T00:00:00Z', **overrides)
    add_group(receipts, binding, ['evidence/observed'],
              issued='2001-01-11T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, roles['platform'], devices,
                      'enrolled independent-platform-proof',
                      issued='2001-01-12T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['platform']],
              issued='2001-01-13T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['certificate']],
              issued='2001-01-14T00:00:00Z', **overrides)
    add_group(receipts, binding, ['decision/certificate'],
              issued='2001-01-15T00:00:00Z', **overrides)
    return receipts


def root_task_receipts(selection, **overrides):
    binding = sha(encode(selection))
    return {'task/root': make_receipt('task/root', binding, issued='2001-01-01T00:00:00Z', **overrides)}


def cold_task_receipts(roles, selection, **overrides):
    binding = sha(encode(selection))
    devices = selection['devices']
    receipts = {}
    class_tags = ('class-controls actual-treatment independent-readback recovery-reserve '
                  'operation-recheck fresh-grant fenced-lease boot-inverse')
    add_device_checks(receipts, binding, roles['operation'], devices, SIMPLE['operation'],
                      issued='2001-01-01T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['operation']],
              issued='2001-01-02T00:00:00Z', **overrides)
    add_device_checks(receipts, binding, 'cold', devices, class_tags,
                      issued='2001-01-03T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/cold'],
              issued='2001-01-04T00:00:00Z', **overrides)
    return receipts


def milestone_sample_receipts(roles, selection, **overrides):
    binding = sha(encode(selection))
    receipts = {}
    add_group(receipts, binding, ['task/root'], issued='2001-01-01T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/middle'], issued='2001-01-02T00:00:00Z', **overrides)
    for role in ('branch', 'package'):
        add_group(receipts, binding,
                  ['check/' + roles[role] + '/' + tag for tag in SIMPLE[role].split()],
                  issued='2001-01-03T00:00:00Z', **overrides)
        add_group(receipts, binding, ['task/' + roles[role]],
                  issued='2001-01-04T00:00:00Z', **overrides)
    add_group(receipts, binding,
              ['check/' + roles['installation'] + '/' + tag for tag in SIMPLE['installation'].split()],
              issued='2001-01-05T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['installation']],
              issued='2001-01-06T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/portable'], issued='2001-01-07T00:00:00Z', **overrides)
    add_group(receipts, binding, ['evidence/clean'], issued='2001-01-08T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/other'], issued='2001-01-09T00:00:00Z', **overrides)
    add_group(receipts, binding, ['task/' + roles['certificate']],
              issued='2001-01-10T00:00:00Z', **overrides)
    add_group(receipts, binding, ['decision/certificate'],
              issued='2001-01-11T00:00:00Z', **overrides)
    return receipts


def snapshot_dir(directory):
    entries = sorted(directory.iterdir(), key=lambda p: p.name)
    return {entry.name: entry.read_bytes() for entry in entries}


class SelectionBindingTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = fixture()
        self.roles = self.bindings['roles']
        self.routes = Routes(self.raw, self.bindings)

    def evaluate(self, selection, catalog, receipts, stage):
        proofs = Proofs(selection, catalog, receipts, AT)
        used = Gate(self.routes, selection, proofs).check(stage)
        return used, proofs

    def assert_superseded_catalog_holds(self, old_catalog, new_selection, receipts):
        with self.assertRaises(Hold) as caught:
            Proofs(new_selection, old_catalog, receipts, AT)
        self.assertEqual(str(caught.exception), 'wrong subject or superseded selection')

    def assert_stale_receipt_holds(self, old_selection, old_receipts, new_selection,
                                   stale_key, boundary_stage, prior_stages, expected_closures):
        stale_receipts = rebind_receipts(old_receipts, new_selection, stale=stale_key)
        stale_catalog = make_catalog(self.raw, self.bindings, new_selection, stale_receipts)
        self.assertEqual(stale_catalog['selection'], sha(encode(new_selection)))
        self.assertEqual(stale_catalog['receipts'][stale_key], sha(encode(old_receipts[stale_key])))
        self.assertNotEqual(stale_receipts[stale_key]['binding'], stale_catalog['selection'])
        self.assertEqual(stale_receipts[stale_key]['binding'], sha(encode(old_selection)))

        last_prior_used = {}
        for prior in prior_stages:
            used, _ = self.evaluate(new_selection, stale_catalog, stale_receipts, prior)
            self.assertEqual(set(used), expected_closures[prior])
            last_prior_used = used

        proofs = Proofs(new_selection, stale_catalog, stale_receipts, AT)
        gate = Gate(self.routes, new_selection, proofs)
        with self.assertRaises(Hold) as caught:
            gate.check(boundary_stage)
        self.assertEqual(str(caught.exception), 'wrong branch or non-passing decision')
        self.assertNotIn(stale_key, proofs.used)
        for key, issued in last_prior_used.items():
            self.assertIn(key, proofs.used)
            self.assertEqual(proofs.used[key], issued)
        return proofs

    def test_survey_action_binds_all_seven_dimensions_across_all_stages(self):
        stages = ('pre', 'certify', 'ready', 'execute', 'post')
        stage_boundaries = (
            ('task/ballot', 'pre', ()),
            ('evidence/eligible', 'pre', ()),
            ('task/' + self.roles['certificate'], 'certify', ('pre',)),
            ('decision/certificate', 'certify', ('pre',)),
            ('task/' + self.roles['readiness'], 'ready', ('pre', 'certify')),
            ('decision/readiness', 'ready', ('pre', 'certify')),
            ('action/explicit-grant', 'execute', ('pre', 'certify', 'ready')),
            ('action/attempt', 'post', ('pre', 'certify', 'ready', 'execute')),
            ('post/survey/filed', 'post', ('pre', 'certify', 'ready', 'execute')),
            ('task/' + self.roles['execution'], 'post', ('pre', 'certify', 'ready', 'execute')),
            ('decision/execution', 'post', ('pre', 'certify', 'ready', 'execute')),
        )

        primary = make_selection('action', 'survey')
        none_base = make_selection('action', 'survey', release=None, source=None)
        cases = (
            ('candidate-digest', primary, dict(candidate=h('candidate-b'))),
            ('artifact-digest', primary, dict(artifact=h('artifact-b'))),
            ('release-digest', primary, dict(release=h('release-b'))),
            ('release-to-none', primary, dict(release=None)),
            ('release-from-none', none_base, dict(release=h('release-a'))),
            ('devices-different', primary, dict(devices=[DEVICE_C])),
            ('devices-emptied', primary, dict(devices=[])),
            ('devices-reordered', primary, dict(devices=[DEVICE_B, DEVICE_A])),
            ('classes-subset', primary, dict(classes=['restart'])),
            ('classes-emptied', primary, dict(classes=[])),
            ('classes-reordered', primary, dict(classes=['speed', 'restart'])),
            ('variant-plugin', primary, dict(variant='plugin')),
            ('variant-reboot', primary, dict(variant='reboot')),
            ('source-hot', primary, dict(source='hot')),
            ('source-cold', primary, dict(source='cold')),
            ('source-to-none', primary, dict(source=None)),
            ('source-from-none', none_base, dict(source='sample')),
        )

        for label, base_selection, change in cases:
            with self.subTest(case=label):
                base_receipts = survey_receipts(self.roles, base_selection)
                base_catalog = make_catalog(self.raw, self.bindings, base_selection, base_receipts)
                base_closures = {}
                for stage in stages:
                    used, _ = self.evaluate(base_selection, base_catalog, base_receipts, stage)
                    base_closures[stage] = set(used)

                new_selection = base_selection | change
                self.assertNotEqual(sha(encode(new_selection)), sha(encode(base_selection)))

                rebound_receipts = rebind_receipts(base_receipts, new_selection)
                rebound_catalog = make_catalog(self.raw, self.bindings, new_selection, rebound_receipts)

                # Leaving catalog['selection'] on the old selection holds before checking receipts.
                self.assert_superseded_catalog_holds(base_catalog, new_selection, base_receipts)
                self.assert_superseded_catalog_holds(base_catalog, new_selection, rebound_receipts)

                # Fully rebound control passes all five stages with the exact unchanged closure.
                for stage in stages:
                    used, _ = self.evaluate(new_selection, rebound_catalog, rebound_receipts, stage)
                    self.assertEqual(set(used), base_closures[stage])

                # Carrying over any single old receipt holds at its exact stage boundary.
                for stale_key, boundary, priors in stage_boundaries:
                    with self.subTest(stale=stale_key):
                        proofs = self.assert_stale_receipt_holds(
                            base_selection, base_receipts, new_selection,
                            stale_key, boundary, priors, base_closures,
                        )
                        if stale_key == 'evidence/eligible':
                            self.assertIn('task/ballot', proofs.used)

    def test_claims_production_scope_binds_active_dimensions_with_unchanged_closure(self):
        base_selection = make_selection(
            'scope', 'claims',
            classes=['restart', 'speed'],
            devices=[DEVICE_A, DEVICE_B],
            release=h('release-a'),
            variant='base',
            source='hot',
        )
        base_receipts = claims_receipts(self.roles, base_selection)
        base_catalog = make_catalog(self.raw, self.bindings, base_selection, base_receipts)
        base_closures = {}
        for stage in ('pre', 'certify'):
            used, _ = self.evaluate(base_selection, base_catalog, base_receipts, stage)
            base_closures[stage] = set(used)

        stale_cases = (
            ('evidence/observed', 'pre', ()),
            ('check/cold/' + DEVICE_A + '/boot-inverse', 'pre', ()),
            ('check/cold/' + DEVICE_B + '/boot-inverse', 'pre', ()),
            ('check/' + self.roles['promotion'] + '/' + DEVICE_A + '/verified-promotion', 'pre', ()),
            ('check/' + self.roles['promotion'] + '/' + DEVICE_B + '/verified-promotion', 'pre', ()),
            ('task/' + self.roles['platform'], 'pre', ()),
            ('task/' + self.roles['certificate'], 'certify', ('pre',)),
            ('decision/certificate', 'certify', ('pre',)),
        )
        variations = (
            ('candidate-digest', dict(candidate=h('candidate-b'))),
            ('artifact-digest', dict(artifact=h('artifact-b'))),
            ('release-digest', dict(release=h('release-b'))),
            ('devices-reordered', dict(devices=[DEVICE_B, DEVICE_A])),
            ('classes-reordered', dict(classes=['speed', 'restart'])),
            ('variant-reboot', dict(variant='reboot')),
            ('variant-plugin', dict(variant='plugin')),
            ('source-cold', dict(source='cold')),
        )

        for label, change in variations:
            with self.subTest(case=label):
                new_selection = base_selection | change
                self.assertNotEqual(sha(encode(new_selection)), sha(encode(base_selection)))

                rebound_receipts = rebind_receipts(base_receipts, new_selection)
                rebound_catalog = make_catalog(self.raw, self.bindings, new_selection, rebound_receipts)
                self.assert_superseded_catalog_holds(base_catalog, new_selection, rebound_receipts)

                for stage in ('pre', 'certify'):
                    used, _ = self.evaluate(new_selection, rebound_catalog, rebound_receipts, stage)
                    self.assertEqual(set(used), base_closures[stage])

                for stale_key, boundary, priors in stale_cases:
                    with self.subTest(stale=stale_key):
                        proofs = self.assert_stale_receipt_holds(
                            base_selection, base_receipts, new_selection,
                            stale_key, boundary, priors, base_closures,
                        )
                        if stale_key == 'decision/certificate':
                            self.assertIn('task/' + self.roles['certificate'], proofs.used)

    def test_unconditional_root_task_binds_unused_dimensions(self):
        primary = make_selection('task', 'root')
        none_base = make_selection('task', 'root', release=None, source=None)
        cases = (
            ('candidate-digest', primary, dict(candidate=h('candidate-b'))),
            ('artifact-digest', primary, dict(artifact=h('artifact-b'))),
            ('release-digest', primary, dict(release=h('release-b'))),
            ('release-to-none', primary, dict(release=None)),
            ('release-from-none', none_base, dict(release=h('release-a'))),
            ('devices-different', primary, dict(devices=[DEVICE_C])),
            ('devices-emptied', primary, dict(devices=[])),
            ('devices-reordered', primary, dict(devices=[DEVICE_B, DEVICE_A])),
            ('classes-subset', primary, dict(classes=['restart'])),
            ('classes-emptied', primary, dict(classes=[])),
            ('classes-reordered', primary, dict(classes=['speed', 'restart'])),
            ('variant-plugin', primary, dict(variant='plugin')),
            ('variant-reboot', primary, dict(variant='reboot')),
            ('source-hot', primary, dict(source='hot')),
            ('source-cold', primary, dict(source='cold')),
            ('source-to-none', primary, dict(source=None)),
            ('source-from-none', none_base, dict(source='sample')),
        )

        for label, base_selection, change in cases:
            with self.subTest(case=label):
                base_receipts = root_task_receipts(base_selection)
                base_catalog = make_catalog(self.raw, self.bindings, base_selection, base_receipts)
                base_used, _ = self.evaluate(base_selection, base_catalog, base_receipts, 'pre')
                self.assertEqual(set(base_used), {'task/root'})

                new_selection = base_selection | change
                self.assertNotEqual(sha(encode(new_selection)), sha(encode(base_selection)))
                rebound_receipts = rebind_receipts(base_receipts, new_selection)
                rebound_catalog = make_catalog(self.raw, self.bindings, new_selection, rebound_receipts)

                self.assert_superseded_catalog_holds(base_catalog, new_selection, rebound_receipts)
                rebound_used, _ = self.evaluate(new_selection, rebound_catalog, rebound_receipts, 'pre')
                self.assertEqual(set(rebound_used), {'task/root'})

                proofs = self.assert_stale_receipt_holds(
                    base_selection, base_receipts, new_selection,
                    'task/root', 'pre', (), {'pre': {'task/root'}},
                )
                self.assertEqual(proofs.used, {})

    def test_conditional_cold_task_binds_unused_and_reordered_dimensions(self):
        primary = make_selection(
            'task', 'cold',
            classes=['restart', 'speed'],
            devices=[DEVICE_A, DEVICE_B],
            release=h('release-a'),
            variant='base',
            source=None,
        )
        sourced = primary | dict(source='sample')
        cases = (
            ('source-none-to-sample', primary, dict(source='sample')),
            ('source-sample-to-hot', sourced, dict(source='hot')),
            ('source-sample-to-cold', sourced, dict(source='cold')),
            ('source-sample-to-none', sourced, dict(source=None)),
            ('variant-plugin', primary, dict(variant='plugin')),
            ('variant-reboot', primary, dict(variant='reboot')),
            ('classes-drop-unused-speed', primary, dict(classes=['restart'])),
            ('classes-reordered', primary, dict(classes=['speed', 'restart'])),
            ('devices-reordered', primary, dict(devices=[DEVICE_B, DEVICE_A])),
            ('release-digest', primary, dict(release=h('release-b'))),
            ('candidate-digest', primary, dict(candidate=h('candidate-b'))),
            ('artifact-digest', primary, dict(artifact=h('artifact-b'))),
        )

        for label, base_selection, change in cases:
            with self.subTest(case=label):
                base_receipts = cold_task_receipts(self.roles, base_selection)
                base_catalog = make_catalog(self.raw, self.bindings, base_selection, base_receipts)
                base_used, _ = self.evaluate(base_selection, base_catalog, base_receipts, 'pre')
                base_closure = set(base_used)

                new_selection = base_selection | change
                self.assertNotEqual(sha(encode(new_selection)), sha(encode(base_selection)))
                rebound_receipts = rebind_receipts(base_receipts, new_selection)
                rebound_catalog = make_catalog(self.raw, self.bindings, new_selection, rebound_receipts)

                self.assert_superseded_catalog_holds(base_catalog, new_selection, rebound_receipts)
                rebound_used, _ = self.evaluate(new_selection, rebound_catalog, rebound_receipts, 'pre')
                self.assertEqual(set(rebound_used), base_closure)

                proofs = self.assert_stale_receipt_holds(
                    base_selection, base_receipts, new_selection,
                    'task/cold', 'pre', (), {'pre': base_closure},
                )
                self.assertIn('task/' + self.roles['operation'], proofs.used)
                self.assertEqual(set(proofs.used), base_closure - {'task/cold'})

    def test_milestone_sample_binds_dimensions_across_pre_and_certify(self):
        primary = make_selection('milestone', 'sample')
        none_base = make_selection('milestone', 'sample', release=None, source=None)
        cases = (
            ('release-digest', primary, dict(release=h('release-b'))),
            ('release-to-none', primary, dict(release=None)),
            ('release-from-none', none_base, dict(release=h('release-a'))),
            ('devices-reordered', primary, dict(devices=[DEVICE_B, DEVICE_A])),
            ('devices-emptied', primary, dict(devices=[])),
            ('classes-reordered', primary, dict(classes=['speed', 'restart'])),
            ('classes-emptied', primary, dict(classes=[])),
            ('variant-reboot', primary, dict(variant='reboot')),
            ('source-hot', primary, dict(source='hot')),
            ('source-to-none', primary, dict(source=None)),
            ('source-from-none', none_base, dict(source='sample')),
            ('candidate-digest', primary, dict(candidate=h('candidate-b'))),
            ('artifact-digest', primary, dict(artifact=h('artifact-b'))),
        )

        for label, base_selection, change in cases:
            with self.subTest(case=label):
                base_receipts = milestone_sample_receipts(self.roles, base_selection)
                base_catalog = make_catalog(self.raw, self.bindings, base_selection, base_receipts)
                base_closures = {}
                for stage in ('pre', 'certify'):
                    used, _ = self.evaluate(base_selection, base_catalog, base_receipts, stage)
                    base_closures[stage] = set(used)

                new_selection = base_selection | change
                self.assertNotEqual(sha(encode(new_selection)), sha(encode(base_selection)))
                rebound_receipts = rebind_receipts(base_receipts, new_selection)
                rebound_catalog = make_catalog(self.raw, self.bindings, new_selection, rebound_receipts)

                self.assert_superseded_catalog_holds(base_catalog, new_selection, rebound_receipts)
                for stage in ('pre', 'certify'):
                    used, _ = self.evaluate(new_selection, rebound_catalog, rebound_receipts, stage)
                    self.assertEqual(set(used), base_closures[stage])

                pre_proofs = self.assert_stale_receipt_holds(
                    base_selection, base_receipts, new_selection,
                    'task/other', 'pre', (), base_closures,
                )
                self.assertIn('task/portable', pre_proofs.used)
                self.assertIn('evidence/clean', pre_proofs.used)

                cert_proofs = self.assert_stale_receipt_holds(
                    base_selection, base_receipts, new_selection,
                    'decision/certificate', 'certify', ('pre',), base_closures,
                )
                self.assertIn('task/' + self.roles['certificate'], cert_proofs.used)

    def test_cli_selection_binding_holds_are_sanitized_and_preserve_inputs(self):
        private_parties = dict(issuer='issuer-' + PRIVATE_MARKER, reviewer='reviewer-' + PRIVATE_MARKER)
        survey_base = make_selection('action', 'survey')
        survey_base_receipts = survey_receipts(self.roles, survey_base, **private_parties)
        claims_base = make_selection(
            'scope', 'claims',
            classes=['restart', 'speed'],
            devices=[DEVICE_A, DEVICE_B],
            release=h('release-a'),
            variant='base',
            source='hot',
        )
        claims_base_receipts = claims_receipts(self.roles, claims_base, **private_parties)
        root_base = make_selection('task', 'root')
        root_base_receipts = root_task_receipts(root_base, **private_parties)

        survey_ready_matched = len(self.evaluate(
            survey_base,
            make_catalog(self.raw, self.bindings, survey_base, survey_base_receipts),
            survey_base_receipts, 'ready')[0])
        survey_execute_matched = len(self.evaluate(
            survey_base,
            make_catalog(self.raw, self.bindings, survey_base, survey_base_receipts),
            survey_base_receipts, 'execute')[0])
        survey_post_matched = len(self.evaluate(
            survey_base,
            make_catalog(self.raw, self.bindings, survey_base, survey_base_receipts),
            survey_base_receipts, 'post')[0])
        claims_pre_matched = len(self.evaluate(
            claims_base,
            make_catalog(self.raw, self.bindings, claims_base, claims_base_receipts),
            claims_base_receipts, 'pre')[0])
        claims_certify_matched = len(self.evaluate(
            claims_base,
            make_catalog(self.raw, self.bindings, claims_base, claims_base_receipts),
            claims_base_receipts, 'certify')[0])

        cli_cases = (
            (
                'survey-candidate-explicit-grant',
                survey_base,
                survey_base_receipts,
                survey_base | dict(candidate=h('candidate-b')),
                'action/explicit-grant',
                ('post', survey_post_matched),
                ('ready', survey_ready_matched),
                'execute',
            ),
            (
                'survey-reordered-classes-post-filed',
                survey_base,
                survey_base_receipts,
                survey_base | dict(classes=['speed', 'restart']),
                'post/survey/filed',
                ('post', survey_post_matched),
                ('execute', survey_execute_matched),
                'post',
            ),
            (
                'claims-reordered-devices-certificate',
                claims_base,
                claims_base_receipts,
                claims_base | dict(devices=[DEVICE_B, DEVICE_A]),
                'decision/certificate',
                ('certify', claims_certify_matched),
                ('pre', claims_pre_matched),
                'certify',
            ),
            (
                'claims-release-digest-certificate',
                claims_base,
                claims_base_receipts,
                claims_base | dict(release=h('release-b')),
                'decision/certificate',
                ('certify', claims_certify_matched),
                ('pre', claims_pre_matched),
                'certify',
            ),
            (
                'root-unused-source',
                root_base,
                root_base_receipts,
                root_base | dict(source='hot'),
                'task/root',
                ('pre', 1),
                None,
                'pre',
            ),
            (
                'root-unused-variant',
                root_base,
                root_base_receipts,
                root_base | dict(variant='reboot'),
                'task/root',
                ('pre', 1),
                None,
                'pre',
            ),
        )

        script = Path(__file__).with_name('routes.py')
        for label, old_sel, old_receipts, new_sel, stale_key, control_check, prior_check, hold_stage in cli_cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
                    directory = Path(tmp)
                    graph = directory / ('graph-' + PRIVATE_MARKER)
                    adapter = directory / ('adapter-' + PRIVATE_MARKER)
                    rebound_catalog_path = directory / ('catalog-rebound-' + PRIVATE_MARKER)
                    rebound_bundle_path = directory / ('bundle-rebound-' + PRIVATE_MARKER)
                    stale_catalog_path = directory / ('catalog-stale-' + PRIVATE_MARKER)
                    stale_bundle_path = directory / ('bundle-stale-' + PRIVATE_MARKER)

                    routes_pin = save(graph, self.raw)
                    bindings_pin = save(adapter, self.bindings)

                    rebound_receipts = rebind_receipts(old_receipts, new_sel)
                    rebound_catalog = make_catalog(self.raw, self.bindings, new_sel, rebound_receipts) | dict(
                        routes=routes_pin, bindings=bindings_pin)
                    rebound_pin = save(rebound_catalog_path, rebound_catalog)
                    save(rebound_bundle_path, dict(selection=new_sel, receipts=rebound_receipts))

                    stale_receipts = rebind_receipts(old_receipts, new_sel, stale=stale_key)
                    stale_catalog = make_catalog(self.raw, self.bindings, new_sel, stale_receipts) | dict(
                        routes=routes_pin, bindings=bindings_pin)
                    self.assertEqual(stale_catalog['selection'], sha(encode(new_sel)))
                    self.assertEqual(stale_catalog['receipts'][stale_key], sha(encode(old_receipts[stale_key])))
                    self.assertEqual(stale_receipts[stale_key]['binding'], sha(encode(old_sel)))
                    self.assertNotEqual(stale_receipts[stale_key]['binding'], stale_catalog['selection'])
                    stale_pin = save(stale_catalog_path, stale_catalog)
                    save(stale_bundle_path, dict(selection=new_sel, receipts=stale_receipts))

                    old_digest = sha(encode(old_sel)).encode()
                    new_digest = sha(encode(new_sel)).encode()
                    marker_bytes = PRIVATE_MARKER.encode()
                    tmp_bytes = tmp.encode()

                    def invoke(catalog_path, pin, bundle_path, stage):
                        before = snapshot_dir(directory)
                        command = [
                            sys.executable, '-BEs', script,
                            '--routes', graph,
                            '--bindings', adapter,
                            '--catalog', catalog_path,
                            '--bundle', bundle_path,
                            '--stage', stage,
                            '--pin', pin,
                        ]
                        result = subprocess.run(command, capture_output=True)
                        self.assertEqual(snapshot_dir(directory), before)
                        return result

                    def assert_passed(result, stage, expected_matched):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stderr, b'')
                        self.assertEqual(decode(result.stdout),
                                         dict(stage=stage, matched=expected_matched, authority='NONE'))
                        self.assertNotIn(marker_bytes, result.stdout)
                        self.assertNotIn(marker_bytes, result.stderr)
                        self.assertNotIn(tmp_bytes, result.stdout)
                        self.assertNotIn(tmp_bytes, result.stderr)

                    def assert_held(result):
                        self.assertNotEqual(result.returncode, 0)
                        self.assertEqual(result.stdout, b'')
                        self.assertEqual(result.stderr.strip(),
                                         b'HOLD: wrong branch or non-passing decision')
                        for forbidden in (marker_bytes, tmp_bytes, old_digest, new_digest, stale_key.encode()):
                            self.assertNotIn(forbidden, result.stdout)
                            self.assertNotIn(forbidden, result.stderr)

                    control_stage, control_matched = control_check
                    assert_passed(
                        invoke(rebound_catalog_path, rebound_pin, rebound_bundle_path, control_stage),
                        control_stage, control_matched,
                    )

                    if prior_check is not None:
                        prior_stage, prior_matched = prior_check
                        assert_passed(
                            invoke(stale_catalog_path, stale_pin, stale_bundle_path, prior_stage),
                            prior_stage, prior_matched,
                        )

                    assert_held(
                        invoke(stale_catalog_path, stale_pin, stale_bundle_path, hold_stage)
                    )


if __name__ == '__main__':
    unittest.main()
