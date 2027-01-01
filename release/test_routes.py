"""Fictional graph, receipts and operator pins. No deployment or authority."""
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from pathlib import Path

import routes
from common import Hold, decode, encode, save, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE, SPECIAL

WHEN = '2001-01-01T00:00:00Z'
UNTIL = '2099-01-01T00:00:00Z'


def h(tag):
    return sha(tag.encode())


def scope(tasks, evidence, parents=()):
    return dict(name='sample', limit='sample', parents=list(parents), tasks=tasks, evidence=evidence)


def action(tasks, pre, post):
    return dict(scopes=[], tasks=tasks, preEvidence=pre, postEvidence=post)


def fixture():
    roles = {k: 'mock-' + k for k in sorted(SIMPLE.keys() | SPECIAL)}
    bindings = dict(roles=roles, pluginTasks=['extra'], pluginAction='extension',
                    production='claims', bootClass='restart')
    graph = {v: [] for v in roles.values()}
    graph.update(root=[], middle=['root'], portable=['middle', roles['branch'], roles['installation']],
                 extra=[], worker=[], movie=[], ballot=[], sample=[], other=[],
                 cold=[roles['operation']], hot=[roles['operation']], alias=['middle'])
    graph['regular'] = ['middle']
    graph[roles['installation']] = [roles['package']]
    graph[roles['retention']] = [roles['promotion']]
    graph[roles['readiness']] = [roles['certificate']]
    graph[roles['execution']] = [roles['readiness']]
    conditions = {k: 'sample' for k in [*roles.values(), 'cold', 'hot']}
    conditions[roles['combine']] = dict(minimumDistinct=2, verifiedClasses=['hot', 'cold'], scope='sample')
    conditions[roles['promotion']] = dict(sourceAny=['sample', 'hot', 'cold'], scope='sample')
    raw = dict(version=2, dispatch=[dict(id=k, requires=v) for k, v in graph.items()],
               conditions=conditions, classAssignments={'restart': 'cold', 'speed': 'hot'},
               equivalentRequests={'alias': 'regular'},
               scopedGates={'portable-only': scope(['portable'], ['clean']),
                            'contest': scope(['movie'], ['visible']),
                            'bonus': scope([], ['filed'], ['contest']),
                            'claims': scope([roles['combine'], roles['retention']], ['observed'])},
               actionGates={'extension': action([roles['installation']], [], ['listed']),
                            'upload': action(['movie'], ['rights'], ['visible']),
                            'survey': action(['ballot'], ['eligible'], ['filed'])},
               milestones={'sample': dict(gate='portable-only',
                                          requiredForCertificate=['other', roles['certificate']])})
    return raw, bindings


class RouteConstruction(unittest.TestCase):
    def assert_held(self, raw, bindings):
        before = copy.deepcopy((raw, bindings))
        with self.assertRaises(Hold) as caught:
            Routes(raw, bindings)
        self.assertNotIn('private-marker', str(caught.exception))
        self.assertEqual((raw, bindings), before)

    def test_dispatch_requires_a_list_of_rows(self):
        rows = fixture()[0]['dispatch']
        for bad in (None, 7, 'private-marker', {'private-marker': rows}, tuple(rows)):
            with self.subTest(container=type(bad).__name__):
                raw, bindings = fixture()
                raw['dispatch'] = bad
                self.assert_held(raw, bindings)

    def test_unused_dispatch_row_is_validated(self):
        for field, bad in (('id', ['private-marker']), ('id', 'private-marker/task'),
                           ('requires', None), ('requires', {'private-marker': []}),
                           ('requires', [7]), ('requires', ['private-marker'])):
            with self.subTest(field=field, bad=bad):
                raw, bindings = fixture()
                worker = next(row for row in raw['dispatch'] if row['id'] == 'worker')
                worker[field] = bad
                self.assert_held(raw, bindings)

    def test_scalar_references_are_validated_at_construction(self):
        for field in ('role', 'production', 'pluginAction', 'bootClass', 'gate'):
            for bad in (['private-marker'], {'private-marker': 1}, None, 7, False,
                        '', ' ', 'private-marker/ref', 'private-marker'):
                with self.subTest(field=field, bad=bad):
                    raw, bindings = fixture()
                    if field == 'role':
                        bindings['roles']['identity'] = bad
                    elif field == 'gate':
                        raw['milestones']['unused'] = dict(gate=bad, requiredForCertificate=[])
                    else:
                        bindings[field] = bad
                    self.assert_held(raw, bindings)

    def test_duplicate_role_targets_hold(self):
        raw, bindings = fixture()
        bindings['roles']['identity'] = bindings['roles']['runtime']
        self.assert_held(raw, bindings)

    def test_bound_references_and_shared_milestone_gate(self):
        raw, bindings = fixture()
        raw['milestones']['second'] = dict(gate='portable-only', requiredForCertificate=['other'])
        routes = Routes(raw, bindings)
        self.assertEqual(routes.role[bindings['roles']['identity']], 'identity')
        self.assertIn(routes.production, routes.scopes)
        self.assertIn(routes.plugin_action, routes.actions)
        self.assertEqual(routes.classes[routes.boot], 'cold')
        for name in ('sample', 'second'):
            self.assertEqual(routes.milestones[name]['gate'], 'portable-only')


class Checker(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = fixture()
        self.roles = self.bindings['roles']
        self.select('scope', 'portable-only')

    def select(self, kind, name, **kwargs):
        self.s = dict(kind=kind, name=name, candidate=h('candidate'), release=None,
                      artifact=h('artifact'), attempt=h('attempt'), previous=None, variant='base',
                      classes=[], devices=[], source=None) | kwargs
        self.data = {}
        self.catalog = dict(routes=sha(encode(self.raw)), bindings=sha(encode(self.bindings)),
                            selection=sha(encode(self.s)), receipts={})

    def add(self, *keys, **overrides):
        for k in keys:
            p = dict(key=k, binding=self.catalog['selection'], issuer='synthetic', reviewer='separate',
                     evidence=h(k), review=h('review:' + k), verdict='ACCEPT' if k.startswith('task/')
                     else 'PASS', issued=WHEN, expires=UNTIL) | overrides
            self.data[k] = p
            self.catalog['receipts'][k] = sha(encode(p))

    def tasks(self, *tasks):
        self.add(*('task/' + t for t in tasks))

    def checks(self, task, tags):
        self.add(*('check/' + task + '/' + tag for tag in tags.split()))

    def simple(self, role):
        self.tasks(self.roles[role])
        self.checks(self.roles[role], SIMPLE[role])

    def check(self, stage='pre'):
        p = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        return Gate(Routes(self.raw, self.bindings), self.s, p).check(stage)

    def held(self, stage='pre', reason=None):
        with self.assertRaisesRegex(Hold, reason or '.'):
            self.check(stage)

    def complete_survey(self, previous=None, attempt='attempt', omit_reconciled=False):
        """Build a complete, timestamp-ordered synthetic action receipt set."""
        self.select('action', 'survey', previous=previous,
                    attempt=h(attempt))
        self.tasks('ballot')
        self.add('evidence/eligible', issued='2001-01-01T00:00:00Z')
        self.check()
        self.add('task/' + self.roles['certificate'], issued='2001-01-02T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-03T00:00:00Z')
        self.check('certify')
        self.add('task/' + self.roles['readiness'], issued='2001-01-04T00:00:00Z')
        self.add('decision/readiness', issued='2001-01-05T00:00:00Z')
        self.check('ready')
        if previous is not None and not omit_reconciled:
            self.add('previous/reconciled', issued='2001-01-06T00:00:00Z')
        self.add('action/explicit-grant', issued='2001-01-07T00:00:00Z')
        self.add('action/attempt', issued='2001-01-08T00:00:00Z')
        self.add('task/' + self.roles['execution'], issued='2001-01-10T00:00:00Z')
        self.add('decision/execution', issued='2001-01-11T00:00:00Z')
        self.add('post/survey/filed', issued='2001-01-09T00:00:00Z')

    def rebind_survey(self, old_data, stale=None, omit_reconciled=False):
        """Re-pin all receipts to this selection, optionally retaining one old proof."""
        self.data = {}
        self.catalog['receipts'] = {}
        for key, proof in old_data.items():
            if key == 'previous/reconciled' and omit_reconciled:
                continue
            if key == stale:
                self.data[key] = proof
                self.catalog['receipts'][key] = sha(encode(proof))
            else:
                self.add(key, issued=proof['issued'], expires=proof['expires'],
                         verdict=proof['verdict'], evidence=proof['evidence'],
                         review=proof['review'])

    def portable(self):
        self.tasks('root', 'middle', 'portable')
        for k in ('branch', 'package', 'installation'):
            self.simple(k)
        self.add('evidence/clean')

    def test_skill_does_not_require_video_or_worker(self):
        self.portable()
        self.add('task/worker', verdict='EXCLUDED')
        used = self.check()
        self.assertNotIn('task/worker', used)
        self.assertNotIn('task/movie', used)
        self.held('ready')

    def test_transitive_parent_omission_or_rejection(self):
        self.portable()
        del self.data['task/root']
        self.held()
        for verdict in ('COMPLETE', 'REJECT', 'EXCLUDED', True):
            self.add('task/root', verdict=verdict)
            self.held()
        self.add('task/root', issued='2001-02-01T00:00:00Z')
        self.held(reason='stale')

    def test_exact_artifact_review_and_independence(self):
        self.portable()
        tag = 'check/' + self.roles['branch'] + '/exact-artifact-review'
        for bad in (dict(binding=h('elsewhere')), dict(reviewer='synthetic'), dict(expires=WHEN)):
            self.add(tag, **bad)
            self.held()
        self.add(tag)
        for field in ('artifact', 'candidate', 'release', 'attempt'):
            saved = self.s[field]
            self.s[field] = h('substitution')
            self.held()
            self.s[field] = saved

    def test_competition_needs_upload_receipt_not_report(self):
        self.select('scope', 'contest')
        self.tasks('movie')
        self.add('evidence/visible')
        self.held()
        self.add('post/upload/visible')
        self.check()

    def test_scoped_parent_not_inherited_from_child(self):
        self.select('scope', 'bonus')
        self.add('post/survey/filed')
        self.held()
        self.tasks('movie')
        self.add('post/upload/visible')
        self.check()

    def test_scope_and_milestone_names_do_not_shadow_action_producer(self):
        # The route tables have independent namespaces: both selections named
        # "upload" need the post receipt produced by action "upload".
        self.raw['scopedGates']['upload'] = scope(['movie'], ['visible'])
        self.raw['milestones']['upload'] = dict(gate='upload', requiredForCertificate=[])
        for kind in ('scope', 'milestone'):
            with self.subTest(kind=kind):
                self.select(kind, 'upload')
                self.tasks('movie')
                self.held(reason='missing or unverified')
                self.add('post/upload/visible')
                self.check()

                # A catalog-pinned receipt for a different selection is still
                # inadmissible for this selection.
                receipt = self.data['post/upload/visible'] | {'binding': h('other selection')}
                self.data['post/upload/visible'] = receipt
                self.catalog['receipts']['post/upload/visible'] = sha(encode(receipt))
                self.held(reason='wrong branch')

    def test_action_cannot_require_own_future_post_through_parent_scope(self):
        self.raw['scopedGates']['future-parent'] = scope([], ['visible'])
        self.raw['scopedGates']['future-child'] = scope([], [], ['future-parent'])
        self.raw['actionGates']['upload']['scopes'] = ['future-child']
        self.select('action', 'upload')
        self.held(reason='circular')

    def test_ambiguous_post_receipt_producers_hold(self):
        self.raw['scopedGates']['ambiguous'] = scope([], ['visible'])
        self.raw['actionGates']['other-upload'] = action([], [], ['visible'])
        self.select('scope', 'ambiguous')
        self.held(reason='circular')

    def phase(self, name):
        self.tasks(self.roles[name])
        self.add('decision/' + name)

    def test_survey_cannot_require_its_own_future_receipt(self):
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.check()
        self.raw['actionGates']['survey']['preEvidence'].append('filed')
        self.add('post/survey/filed')
        self.held(reason='circular')

    def test_attempted_survey_pre_execute_and_post_are_separate(self):
        self.select('action', 'survey', previous=h('previous'))
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.check()
        self.held('certify')
        # A certification receipt cannot predate the prerequisites it certifies.
        self.add('evidence/eligible', issued='2001-02-01T00:00:00Z')
        self.add('task/' + self.roles['certificate'], issued='2001-01-02T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-03T00:00:00Z')
        self.held('certify', reason='premature')
        self.add('task/' + self.roles['certificate'], issued='2001-02-02T00:00:00Z')
        self.add('decision/certificate', issued='2001-02-03T00:00:00Z')
        self.check('certify')
        self.tasks(self.roles['readiness'])
        self.held('ready')
        # Keep the task and decision times separated to reach each gate check.
        self.add('task/' + self.roles['readiness'], issued='2001-02-02T00:00:00Z')
        self.add('decision/readiness', verdict='COMPLETE', issued='2001-02-05T00:00:00Z')
        self.held('ready')
        self.add('task/' + self.roles['readiness'], issued='2001-02-04T00:00:00Z')
        self.held('ready')
        self.add('decision/readiness', issued='2001-02-03T00:00:00Z')
        self.held('ready', reason='premature')
        self.add('task/' + self.roles['readiness'], issued='2001-02-06T00:00:00Z')
        self.add('decision/readiness', issued='2001-02-07T00:00:00Z')
        self.check('ready')
        self.held('execute')
        # The grant follows retry reconciliation, and the attempt follows grant.
        self.add('action/explicit-grant', issued='2001-03-04T00:00:00Z')
        self.held('execute')
        self.add('previous/reconciled', issued='2001-03-05T00:00:00Z')
        self.held('execute', reason='premature')
        self.add('previous/reconciled', issued='2001-03-06T00:00:00Z')
        self.add('action/explicit-grant', issued='2001-03-06T00:00:00Z')
        self.check('execute')
        self.add('action/attempt', issued='2001-03-05T00:00:00Z')
        self.held('post', reason='premature')
        self.add('action/attempt', issued='2001-03-07T00:00:00Z')
        # Post evidence and execution acceptance both need to follow the attempt.
        self.add('post/survey/filed', issued='2001-03-06T00:00:00Z')
        self.held('post')
        self.add('task/' + self.roles['execution'], issued='2001-03-08T00:00:00Z')
        self.add('decision/execution', issued='2001-03-09T00:00:00Z')
        self.add('post/survey/filed', issued='2001-03-10T00:00:00Z')
        self.held('post', reason='premature')
        self.add('task/' + self.roles['execution'], issued='2001-03-11T00:00:00Z')
        self.add('decision/execution', issued='2001-03-12T00:00:00Z')
        self.check('post')

    def test_retry_selection_rebinds_every_receipt(self):
        # A first attempt has no previous identifier and can finish normally.
        self.complete_survey()
        self.check('post')
        first = copy.deepcopy(self.data)

        # Changing only the previous identifier creates a retry selection.
        self.complete_survey(previous=h('previous'), attempt='attempt')
        self.rebind_survey(first)
        self.add('previous/reconciled', issued='2001-01-06T00:00:00Z')
        self.check('post')
        retry = copy.deepcopy(self.data)

        # Changing only the current identifier keeps the previous attempt.
        self.select('action', 'survey', previous=h('previous'), attempt=h('attempt-next'))
        self.rebind_survey(retry)
        self.check('post')

        # A retry without reconciliation remains usable through readiness.
        self.select('action', 'survey', previous=h('previous'), attempt=h('attempt-next'))
        self.rebind_survey(retry, omit_reconciled=True)
        self.check('ready')
        self.held('execute', reason='missing or unverified')

        # Gate rejects a retry whose current and previous identifiers coincide.
        self.select('action', 'survey', previous=h('same-attempt'), attempt=h('same-attempt'))
        with self.assertRaises(Hold):
            self.check('ready')

    def test_stale_retry_receipts_are_rejected_at_their_own_stage(self):
        self.complete_survey(previous=h('previous-old'), attempt='attempt-old')
        old = copy.deepcopy(self.data)

        for key, boundary, prior in (
                ('previous/reconciled', 'execute', 'ready'),
                ('action/explicit-grant', 'execute', 'ready'),
                ('action/attempt', 'post', 'execute'),
                ('post/survey/filed', 'post', 'execute')):
            with self.subTest(key=key):
                # Keep the previous identifier and change only the current one.
                self.select('action', 'survey', previous=h('previous-old'),
                            attempt=h('attempt-new'))
                stale = old[key]
                self.rebind_survey(old, stale=key)
                self.assertEqual(self.catalog['receipts'][key], sha(encode(stale)))
                self.assertNotEqual(stale['binding'], self.catalog['selection'])
                self.check(prior)
                self.held(boundary, reason='wrong branch')

    def test_receipt_time_boundaries(self):
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible', issued='2002-01-01T00:00:00Z')
        self.check()
        self.add('evidence/eligible', expires='2002-01-01T00:00:00Z')
        self.held(reason='stale')

    def test_independent_review_receipt_content_for_each_role(self):
        # Exercise the same independent review predicate on accepted task
        # receipts, conditional check receipts, and explicit action grants.
        for key, verdict, authority in (
                ('task/root', 'ACCEPT', False),
                ('check/mock-branch/exact-artifact-review', 'PASS', False),
                ('action/explicit-grant', 'PASS', True)):
            with self.subTest(key=key):
                self.select('scope', 'portable-only')
                self.add(key, verdict=verdict)
                control = Proofs(self.s, self.catalog, self.data,
                                 utc('2002-01-01T00:00:00Z'))
                control.need(key, verdict, authority=authority)
                self.assertIn(key, control.used)

                good = copy.deepcopy(self.data[key])
                mutations = (
                    dict(evidence=good['review']),
                    dict(review=good['evidence']),
                    dict(review='not-a-digest'),
                    dict(review=None),
                    dict(issuer=''),
                    dict(issuer='reviewer\n'),
                    dict(reviewer=' '),
                    dict(reviewer='reviewer\x7f'),
                    dict(reviewer=good['issuer']),
                )
                for change in mutations:
                    with self.subTest(change=change):
                        bad = good | change
                        self.data[key] = bad
                        # Recompute the pin so need() reaches the content
                        # predicate instead of rejecting stale catalog bytes.
                        self.catalog['receipts'][key] = sha(encode(bad))
                        proofs = Proofs(self.s, self.catalog, self.data,
                                        utc('2002-01-01T00:00:00Z'))
                        with self.assertRaisesRegex(Hold, 'independent evidence required'):
                            proofs.need(key, verdict, authority=authority)
                        self.assertNotIn(key, proofs.used)

                missing_review = good.copy()
                del missing_review['review']
                self.data[key] = missing_review
                self.catalog['receipts'][key] = sha(encode(missing_review))
                proofs = Proofs(self.s, self.catalog, self.data,
                                utc('2002-01-01T00:00:00Z'))
                with self.assertRaisesRegex(Hold, 'missing or unexpected field'):
                    proofs.need(key, verdict, authority=authority)
                self.assertNotIn(key, proofs.used)

                # A bad authority receipt cannot claim its shared digest;
                # after refusal a distinct, valid authority receipt can.
                if authority:
                    bad = good | dict(review=good['evidence'])
                    other = 'action/other-grant'
                    other_receipt = good | dict(key=other, evidence=good['evidence'])
                    self.data[key], self.data[other] = bad, other_receipt
                    self.catalog['receipts'][key] = sha(encode(bad))
                    self.catalog['receipts'][other] = sha(encode(other_receipt))
                    proofs = Proofs(self.s, self.catalog, self.data,
                                    utc('2002-01-01T00:00:00Z'))
                    with self.assertRaisesRegex(Hold, 'independent evidence required'):
                        proofs.need(key, verdict, authority=True)
                    self.assertNotIn(key, proofs.used)
                    proofs.need(other, authority=True)
                    self.assertIn(other, proofs.used)

                # A current pin with a receipt for another role must fail on
                # verdict validation, before independent-review validation.
                wrong = good | dict(verdict='PASS' if verdict == 'ACCEPT' else 'ACCEPT')
                self.data[key] = wrong
                self.catalog['receipts'][key] = sha(encode(wrong))
                proofs = Proofs(self.s, self.catalog, self.data,
                                utc('2002-01-01T00:00:00Z'))
                with self.assertRaisesRegex(Hold, 'wrong branch or non-passing decision'):
                    proofs.need(key, verdict, authority=authority)
                stale = good | dict(review=h('changed-review'))
                self.catalog['receipts'][key] = sha(encode(good))
                self.data[key] = stale
                # Deliberately retain the original pin to distinguish stale
                # bytes from a current pin whose content fails review checks.
                proofs = Proofs(self.s, self.catalog, self.data,
                                utc('2002-01-01T00:00:00Z'))
                with self.assertRaisesRegex(Hold, 'missing or unverified receipt'):
                    proofs.need(key, verdict, authority=authority)

    def test_milestone_and_optional_extension_isolation(self):
        self.select('milestone', 'sample')
        self.portable()
        self.held()
        self.tasks('other')
        self.check()
        self.phase('certificate')
        self.check('certify')
        # Build a distinct synthetic graph: two plugin tasks, with the second
        # depending transitively on root -> middle. Every case below starts
        # from fresh selection and catalog pins.
        def plugin_case():
            raw, bindings = fixture()
            bindings['pluginTasks'] = ['extra', 'extra-two']
            graph = {row['id']: row['requires'] for row in raw['dispatch']}
            graph['extra'] = ['middle']
            graph['extra-two'] = ['extra']
            raw['dispatch'] = [dict(id=k, requires=v) for k, v in graph.items()]
            self.raw, self.bindings = raw, bindings
            self.select('action', 'extension', variant='plugin')
            return graph

        def receipts(graph, omitted=(), plugin_checks=True, times=None):
            # Rebuild the complete selection and catalog for each independent
            # omission or boundary case, so no previous receipt can satisfy it.
            graph = plugin_case()
            times = times or {}
            for task in ('root', 'middle', 'extra', 'extra-two',
                         self.roles['package'], self.roles['installation']):
                if 'task/' + task not in omitted:
                    self.tasks(task)
            # All required ordinary role checks are present unless individually
            # omitted. The task timestamps let tests isolate each ordering edge.
            for role in ('package', 'installation'):
                tag = 'check/' + self.roles[role] + '/package-scope' if role == 'package' else \
                      'check/' + self.roles[role] + '/isolated-install'
                if tag not in omitted:
                    self.checks(self.roles[role], SIMPLE[role])
            if plugin_checks:
                for role in ('package', 'installation'):
                    key = 'check/' + self.roles[role] + '/plugin-specific'
                    if key not in omitted:
                        self.add(key, issued=times.get(key, '2001-03-01T00:00:00Z'))
            for key, issued in times.items():
                if key in self.data:
                    self.add(key, issued=issued)
            return graph

        # A valid extension proves both plugin tasks, both ordinary package
        # checks, and plugin-specific checks after the latest plugin prerequisite.
        package, installation = self.roles['package'], self.roles['installation']
        package_plugin = 'check/' + package + '/plugin-specific'
        install_plugin = 'check/' + installation + '/plugin-specific'
        package_check = 'check/' + package + '/package-scope'
        install_check = 'check/' + installation + '/isolated-install'

        def ordered_times(**overrides):
            times = {
                'task/root': '2001-01-01T00:00:00Z',
                'task/middle': '2001-01-02T00:00:00Z',
                'task/extra': '2001-01-03T00:00:00Z',
                'task/extra-two': '2001-01-04T00:00:00Z',
                package_plugin: '2001-01-04T00:00:00Z',
                package_check: '2001-01-05T00:00:00Z',
                'task/' + package: '2001-01-06T00:00:00Z',
                install_plugin: '2001-01-06T00:00:00Z',
                install_check: '2001-01-07T00:00:00Z',
                'task/' + installation: '2001-01-08T00:00:00Z',
            }
            times.update(overrides)
            return times

        receipts({}, times=ordered_times())
        self.check()
        # Each receipt is independently necessary.
        required = ['task/root', 'task/middle', 'task/extra', 'task/extra-two',
                    'task/' + package, 'task/' + installation,
                    package_check, install_check, package_plugin, install_plugin]
        for missing in required:
            with self.subTest(missing=missing):
                receipts({}, omitted={missing})
                self.held()

        # Both plugin proofs must be no earlier than the latest prerequisite:
        # immediately before fails, while equality is admissible.
        for key, before, equal in (
                (package_plugin, '2001-01-03T23:59:59Z', '2001-01-04T00:00:00Z'),
                (install_plugin, '2001-01-05T23:59:59Z', '2001-01-06T00:00:00Z')):
            receipts({}, times=ordered_times(**{key: before}))
            self.held(reason='premature')
            receipts({}, times=ordered_times(**{key: equal}))
            self.check()

        # Ordinary role checks and final acceptance must follow plugin proof.
        for key, before, equal in (
                (package_check, '2001-01-03T23:59:59Z', '2001-01-04T00:00:00Z'),
                (install_check, '2001-01-05T23:59:59Z', '2001-01-06T00:00:00Z')):
            receipts({}, times=ordered_times(**{key: before}))
            self.held(reason='premature')
            receipts({}, times=ordered_times(**{key: equal}))
            self.check()

        # Ordinary package/install acceptance also follows plugin-specific proof.
        for task, before, equal in (
                ('task/' + package, '2001-01-03T23:59:59Z', '2001-01-05T00:00:00Z'),
                ('task/' + installation, '2001-01-05T23:59:59Z', '2001-01-07T00:00:00Z')):
            receipts({}, times=ordered_times(**{task: before}))
            self.held(reason='premature')
            receipts({}, times=ordered_times(**{task: equal}))
            self.check()

        # The portable base path remains valid without any extension evidence.
        self.raw, self.bindings = fixture()
        self.select('scope', 'portable-only', variant='base')
        self.portable()
        self.check()

        def portable_plugin_case(omitted=(), times=None):
            raw, bindings = fixture()
            bindings['pluginTasks'] = ['extra', 'extra-two']
            graph = {row['id']: row['requires'] for row in raw['dispatch']}
            graph['extra'] = ['middle']
            graph['extra-two'] = ['extra']
            raw['dispatch'] = [dict(id=k, requires=v) for k, v in graph.items()]
            self.raw, self.bindings = raw, bindings
            self.select('scope', 'portable-only', variant='plugin')
            times = times or {}

            def add(key, verdict=None):
                if key not in omitted:
                    fields = {'issued': times.get(key, WHEN)}
                    if verdict is not None:
                        fields['verdict'] = verdict
                    self.add(key, **fields)

            for task in ('root', 'middle', 'extra', 'extra-two', bindings['roles']['branch'],
                         'portable', bindings['roles']['package'],
                         bindings['roles']['installation']):
                add('task/' + task, 'ACCEPT')
            add('evidence/clean')
            add('check/' + bindings['roles']['branch'] + '/selected-inputs')
            add('check/' + bindings['roles']['branch'] + '/exact-artifact-review')
            for role in ('package', 'installation'):
                for tag in SIMPLE[role].split():
                    add('check/' + bindings['roles'][role] + '/' + tag)
                add('check/' + bindings['roles'][role] + '/plugin-specific')

        portable_times = {
            'task/root': '2001-01-01T00:00:00Z',
            'task/middle': '2001-01-02T00:00:00Z',
            'task/extra': '2001-01-03T00:00:00Z',
            'task/extra-two': '2001-01-04T00:00:00Z',
            'check/' + package + '/plugin-specific': '2001-01-04T00:00:00Z',
            'check/' + package + '/package-scope': '2001-01-05T00:00:00Z',
            'task/' + package: '2001-01-06T00:00:00Z',
            'check/' + installation + '/plugin-specific': '2001-01-06T00:00:00Z',
            'check/' + installation + '/isolated-install': '2001-01-07T00:00:00Z',
            'task/' + installation: '2001-01-08T00:00:00Z',
            'task/portable': '2001-01-09T00:00:00Z',
        }
        portable_plugin_case(times=portable_times)
        self.check()
        for missing in ('task/extra-two', 'check/' + package + '/plugin-specific',
                        'check/' + installation + '/plugin-specific',
                        'check/' + package + '/package-scope',
                        'check/' + installation + '/isolated-install',
                        'task/' + package, 'task/' + installation):
            with self.subTest(portable_missing=missing):
                portable_plugin_case(omitted={missing}, times=portable_times)
                self.held()
        portable_plugin_case(times=portable_times | {
            'check/' + package + '/plugin-specific': '2001-01-03T23:59:59Z'})
        self.held(reason='premature')
        portable_plugin_case(times=portable_times | {
            'check/' + installation + '/plugin-specific': '2001-01-05T23:59:59Z'})
        self.held(reason='premature')
        for key, before in ((package_check, '2001-01-03T23:59:59Z'),
                            (install_check, '2001-01-05T23:59:59Z'),
                            ('task/' + package, '2001-01-03T23:59:59Z'),
                            ('task/' + installation, '2001-01-05T23:59:59Z')):
            portable_plugin_case(times=portable_times | {key: before})
            self.held(reason='premature')
        self.select('action', 'extension', variant='base')
        self.held()


    def test_named_stage_closures_are_independent_and_reuse_shared_parent(self):
        # Each named stage adds its own branch. Readiness also reaches a
        # conditional task, whose evidence is needed only once readiness runs.
        shared, cert_parent, ready_parent, ready_sibling, exec_parent = (
            'stage-shared', 'certificate-parent', 'readiness-parent',
            'readiness-sibling', 'execution-parent')
        self.raw['dispatch'].extend((
            dict(id=shared, requires=[]),
            dict(id=cert_parent, requires=[shared]),
            dict(id=ready_sibling, requires=[shared]),
            dict(id=ready_parent, requires=[shared, self.roles['branch'], ready_sibling]),
            dict(id=exec_parent, requires=[shared]),
        ))
        self.raw['dispatch'] = [
            row | {'requires': [cert_parent]}
            if row['id'] == self.roles['certificate'] else
            row | {'requires': [self.roles['certificate'], ready_parent]}
            if row['id'] == self.roles['readiness'] else
            row | {'requires': [self.roles['readiness'], exec_parent]}
            if row['id'] == self.roles['execution'] else row
            for row in self.raw['dispatch']]

        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.assertEqual({'task/ballot', 'evidence/eligible'}, set(self.check()))
        self.assertNotIn('task/' + shared, self.data)

        self.add('task/' + shared, issued='2001-01-02T00:00:00Z')
        self.add('task/' + cert_parent, issued='2001-01-03T00:00:00Z')
        self.add('task/' + self.roles['certificate'], issued='2001-01-04T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-05T00:00:00Z')
        cert_used = self.check('certify')
        self.assertIn('task/' + cert_parent, cert_used)
        self.assertNotIn('task/' + ready_parent, cert_used)
        self.assertNotIn('task/' + exec_parent, cert_used)
        self.assertNotIn('task/' + self.roles['branch'], cert_used)

        # A successful certification cannot replace the independent parents
        # needed when readiness is reached.
        self.held('ready')
        # The stage acceptance must follow its entire parent closure. Equality
        # at the boundary is accepted; a later parent receipt is premature.
        self.add('task/' + self.roles['branch'], issued='2001-01-06T00:00:00Z')
        self.checks(self.roles['branch'], SIMPLE['branch'])
        self.add('task/' + ready_sibling, issued='2001-01-06T00:00:00Z')
        self.add('task/' + ready_parent, issued='2001-01-09T00:00:00Z')
        self.add('task/' + self.roles['readiness'], issued='2001-01-08T00:00:00Z')
        self.add('decision/readiness', issued='2001-01-08T00:00:00Z')
        self.held('ready', reason='premature')
        self.add('task/' + self.roles['readiness'], issued='2001-01-09T00:00:00Z')
        self.add('decision/readiness', issued='2001-01-09T00:00:00Z')
        ready_used = self.check('ready')
        self.assertIn('task/' + shared, ready_used)
        self.assertIn('task/' + self.roles['branch'], ready_used)
        self.assertNotIn('task/' + exec_parent, ready_used)
        readiness_row = next(row for row in self.raw['dispatch'] if row['id'] == ready_parent)
        readiness_row['requires'].reverse()
        reverse_used = self.check('ready')
        self.assertIn('task/' + ready_sibling, reverse_used)
        self.assertIn('task/' + self.roles['branch'], reverse_used)

        self.add('action/explicit-grant', issued='2001-01-09T00:00:00Z')
        self.add('action/attempt', issued='2001-01-10T00:00:00Z')
        self.add('task/' + exec_parent, issued='2001-01-11T00:00:00Z')
        self.add('task/' + self.roles['execution'], issued='2001-01-15T00:00:00Z')
        self.add('decision/execution', issued='2001-01-16T00:00:00Z')
        self.add('post/survey/filed', issued='2001-01-14T00:00:00Z')
        post_used = self.check('post')
        self.assertIn('task/' + exec_parent, post_used)
        self.assertEqual(1, list(post_used).count('task/' + shared))

    def test_certification_only_milestone_stops_after_certificate(self):
        self.raw['dispatch'].extend((
            dict(id='cert-only-parent', requires=[]),
            dict(id='cert-only-readiness-parent', requires=[]),
        ))
        self.raw['dispatch'] = [
            row | {'requires': ['cert-only-parent']}
            if row['id'] == self.roles['certificate'] else
            row | {'requires': [self.roles['certificate'], 'cert-only-readiness-parent']}
            if row['id'] == self.roles['readiness'] else row
            for row in self.raw['dispatch']]
        self.raw['milestones']['certificate-only'] = dict(
            gate='portable-only', requiredForCertificate=[self.roles['certificate']])
        self.select('milestone', 'certificate-only')
        self.portable()
        self.add('task/cert-only-parent', issued='2001-01-02T00:00:00Z')
        self.add('task/' + self.roles['certificate'], issued='2001-01-03T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-04T00:00:00Z')
        used = self.check('certify')
        self.assertIn('task/cert-only-parent', used)
        self.assertNotIn('task/cert-only-readiness-parent', used)
        self.assertNotIn('task/' + self.roles['readiness'], used)
    def live(self, task, classes=None, **kw):
        self.select('task', task, classes=classes or ['restart'], devices=[h('unit')],
                    release=h('active'), **kw)

    def device(self, task, tags):
        self.tasks(task)
        self.checks(task + '/' + h('unit'), tags)

    def treatment(self, task):
        self.device(self.roles['operation'], SIMPLE['operation'])
        self.device(task, 'class-controls actual-treatment independent-readback recovery-reserve '
                          'operation-recheck fresh-grant fenced-lease')

    def test_missing_boot_inverse(self):
        self.live('cold')
        self.treatment('cold')
        self.held()
        self.device('cold', 'boot-inverse')
        self.check()

    def test_forged_expired_or_reused_lease(self):
        self.live('hot', ['speed'])
        self.treatment('hot')
        key = 'check/hot/' + h('unit') + '/fenced-lease'
        self.check()
        self.data[key] = True
        self.held()
        self.add(key)
        self.data[key]['evidence'] = h('not in catalog')
        self.held(reason='unverified')
        self.add(key, expires=WHEN)
        self.held(reason='expired')
        self.add(key, evidence=h('check/' + self.roles['operation'] + '/' + h('unit') + '/fenced-lease'))
        self.held(reason='transfer')

    def test_authority_reuse_tracks_receipt_role_not_key_text(self):
        shared = h('shared-but-not-authority-by-itself')

        def proofs_with(keys):
            self.select('scope', 'portable-only')
            for key in keys:
                self.add(key, evidence=shared)
            return Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))

        # These labels contain authority words but their receipt roles do not.
        # Renaming them must not affect the same pinned evidence decision.
        for labels in (('task/release', 'evidence/grant-audit'),
                       ('task/ordinary', 'evidence/receipt-audit')):
            with self.subTest(labels=labels):
                p = proofs_with((*labels, 'action/explicit-grant'))
                p.need(labels[0], 'ACCEPT')
                p.need(labels[1])
                p.need('action/explicit-grant', authority=True)

        # Genuine authority reuse is blocked across device receipts and across
        # grant/lease checks, regardless of which role is visited first.
        device_keys = ('check/cold/' + h('unit') + '/fresh-grant',
                       'check/hot/' + h('other-unit') + '/fenced-lease')
        grant_lease_keys = ('check/cold/' + h('unit') + '/fresh-grant',
                            'check/cold/' + h('unit') + '/fenced-lease')
        for keys in (device_keys, grant_lease_keys):
            for order in (keys, tuple(reversed(keys))):
                with self.subTest(order=order):
                    p = proofs_with(order)
                    p.need(order[0], authority=True)
                    with self.assertRaisesRegex(Hold, 'authority cannot transfer'):
                        p.need(order[1], authority=True)

        # Rechecking one pinned authority receipt under the same key is allowed.
        key = 'check/cold/' + h('unit') + '/fenced-lease'
        p = proofs_with((key,))
        p.need(key, authority=True)
        p.need(key, authority=True)

    def test_gate_ignores_authority_words_in_task_and_scope_evidence_labels(self):
        shared = h('shared-scope-and-task-evidence')
        outcomes = []
        for task, tag in (('release', 'lease-audit'), ('ordinary', 'receipt-audit')):
            with self.subTest(task=task, tag=tag):
                self.raw, self.bindings = fixture()
                self.raw['dispatch'].append(dict(id=task, requires=[]))
                self.raw['scopedGates']['portable-only']['tasks'] = [task]
                self.raw['scopedGates']['portable-only']['evidence'] = [tag]
                self.select('scope', 'portable-only')
                self.add('task/' + task, 'evidence/' + tag, evidence=shared)
                outcomes.append(self.check())
        self.assertEqual([len(used) for used in outcomes], [2, 2])

    def test_gate_marks_per_device_simple_authority_checks(self):
        task = self.roles['operation']
        devices = [h('unit'), h('other-unit')]
        for ordered_devices in (devices, list(reversed(devices))):
            with self.subTest(devices=ordered_devices):
                self.select('task', task, classes=['restart'], devices=ordered_devices,
                            release=h('active'))
                self.tasks(task)
                shared = h('reused-device-authority')
                for device in ordered_devices:
                    self.checks(task + '/' + device, SIMPLE['operation'])
                    key = 'check/' + task + '/' + device + '/fresh-grant'
                    self.add(key, evidence=shared)
                self.held(reason='authority cannot transfer')

    def test_gate_checks_marks_grant_and_lease_authority_in_both_orders(self):
        task, device = self.roles['operation'], h('unit')
        for tags in (('fresh-grant fenced-lease').split(),
                     ('fenced-lease fresh-grant').split()):
            with self.subTest(tags=tags):
                self.live(task)
                shared = h('shared-grant-lease-authority')
                keys = ['check/' + task + '/' + device + '/' + tag for tag in tags]
                for key in keys:
                    self.add(key, evidence=shared)
                proofs = Proofs(self.s, self.catalog, self.data,
                                utc('2002-01-01T00:00:00Z'))
                gate = Gate(Routes(self.raw, self.bindings), self.s, proofs)
                with self.assertRaisesRegex(Hold, 'authority cannot transfer'):
                    gate.checks('check/' + task + '/' + device, ' '.join(tags),
                                authority={'fresh-grant', 'fenced-lease'})

    def test_retained_claim_without_verified_winner_and_reboot(self):
        self.live(self.roles['retention'], source='sample', variant='reboot')
        self.tasks('sample')
        self.device(self.roles['promotion'], 'actual-matching-source fresh-confirmation scientific-decision verified-promotion')
        self.device(self.roles['retention'], 'signed-winner matching-readback')
        self.held()
        self.treatment('cold')
        self.device('cold', 'boot-inverse')
        self.held()
        self.device(self.roles['retention'], 'verified-winner')
        self.check()
        del self.data['task/sample']
        self.held()

    def test_reboot_retention_waits_for_prerequisites_and_boot_class(self):
        retention = self.roles['retention']
        promotion = self.roles['promotion']
        devices = [h('unit'), h('second-unit')]
        winner_tags = 'signed-winner verified-winner matching-readback'

        def stamp(key, when):
            self.add(key, issued=when)

        def complete(boot_last=False, variant='reboot'):
            self.select('task', retention, classes=['restart'], devices=devices,
                        release=h('active'), source='sample', variant=variant)
            # The retention task's ordinary source prerequisite is a complete
            # promotion task, including its per-device evidence.
            stamp('task/sample', '2001-01-01T00:00:00Z')
            stamp('task/' + promotion, '2001-01-02T00:00:00Z' if boot_last else '2001-02-01T00:00:00Z')
            for device in devices:
                stamp('check/' + promotion + '/' + device + '/actual-matching-source', '2001-01-01T00:00:00Z')
                stamp('check/' + promotion + '/' + device + '/fresh-confirmation', '2001-01-01T00:00:00Z')
                stamp('check/' + promotion + '/' + device + '/scientific-decision', '2001-01-01T00:00:00Z')
                stamp('check/' + promotion + '/' + device + '/verified-promotion', '2001-01-01T00:00:00Z')
            # Both device treatment and boot-inverse receipts are present; the
            # selected boot class can independently be the last prerequisite.
            stamp('task/' + self.roles['operation'], '2001-01-03T00:00:00Z')
            stamp('task/cold', '2001-02-01T00:00:00Z' if boot_last else '2001-01-04T00:00:00Z')
            for device in devices:
                for tag in SIMPLE['operation'].split():
                    stamp('check/' + self.roles['operation'] + '/' + device + '/' + tag, '2001-01-02T00:00:00Z')
                for tag in ('class-controls', 'actual-treatment', 'independent-readback',
                            'recovery-reserve', 'operation-recheck', 'fresh-grant', 'fenced-lease', 'boot-inverse'):
                    stamp('check/cold/' + device + '/' + tag, '2001-01-03T00:00:00Z')
            cutoff = '2001-02-01T00:00:00Z'
            for device in devices:
                for tag in winner_tags.split():
                    stamp('check/' + retention + '/' + device + '/' + tag, cutoff)
            stamp('task/' + retention, '2001-02-02T00:00:00Z')
            return cutoff

        # Each winner receipt is independently checked at all three positions
        # around the later prerequisite, with its catalog pin refreshed each time.
        for boot_last in (False, True):
            for tag in winner_tags.split():
                for delta, should_hold in ((-1, True), (0, False), (1, False)):
                    with self.subTest(boot_last=boot_last, tag=tag, delta=delta):
                        cutoff = complete(boot_last=boot_last)
                        # Keep these deliberately fixed UTC values so all other
                        # selected prerequisites are earlier than this cutoff.
                        adjacent = ('2001-01-31T23:59:59Z', '2001-02-01T00:00:00Z',
                                    '2001-02-01T00:00:01Z')
                        when = adjacent[delta + 1]
                        for device in devices:
                            stamp('check/' + retention + '/' + device + '/' + tag, when)
                        if should_hold:
                            self.held(reason='premature')
                        else:
                            self.check()

        # Per-device checks are siblings: receipt arrival order has no effect.
        for order in (devices, list(reversed(devices))):
            with self.subTest(order=order):
                complete(boot_last=True)
                # Rebuild the per-device siblings in the requested arrival
                # order while retaining the already complete prerequisites.
                for device in devices:
                    for tag in winner_tags.split():
                        key = 'check/' + retention + '/' + device + '/' + tag
                        del self.data[key]
                        del self.catalog['receipts'][key]
                for device in order:
                    for tag in winner_tags.split():
                        stamp('check/' + retention + '/' + device + '/' + tag,
                              '2001-02-01T00:00:00Z')
                self.check()
                # Move second device readback beyond the accepted task. Its
                # receipt is re-pinned, so the hold is solely its timestamp.
                key = 'check/' + retention + '/' + order[1] + '/matching-readback'
                stamp(key, '2001-02-03T00:00:00Z')
                self.held(reason='premature')
                stamp('task/' + retention, '2001-02-04T00:00:00Z')
                self.check()

        # Base retention uses the ordinary source prerequisite and does not
        # wait for a reboot class receipt.
        complete(boot_last=False, variant='base')
        self.add('task/cold', issued='2001-03-01T00:00:00Z')
        self.check()

    def test_combination_needs_distinct_actual_classes(self):
        self.live(self.roles['combine'], ['speed'])
        self.held(reason='distinct')
        self.live(self.roles['combine'], ['speed', 'speed'])
        self.held()
        self.live(self.roles['combine'], ['speed', 'restart'])
        self.treatment('hot')
        self.treatment('cold')
        self.device('cold', 'boot-inverse')
        self.device(self.roles['combine'], 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease')
        self.check()
        del self.data['task/hot']
        self.held()

    def test_production_per_device_per_class_no_order_between_siblings(self):
        self.select('scope', 'claims', classes=['speed', 'restart'], devices=[h('unit'), h('second')],
                    release=h('live'), source='sample')
        self.add('evidence/observed')
        self.tasks('sample')
        for device in self.s['devices']:
            for task, checks in (
                (self.roles['operation'], SIMPLE['operation']),
                (self.roles['combine'], 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease'),
                (self.roles['promotion'], 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'),
                (self.roles['retention'], 'signed-winner verified-winner matching-readback'),
                (self.roles['platform'], 'enrolled independent-platform-proof')):
                self.tasks(task)
                self.checks(task + '/' + device, checks)
            for task in ('hot', 'cold'):
                self.tasks(task)
                self.checks(task + '/' + device, 'class-controls actual-treatment independent-readback '
                            'recovery-reserve operation-recheck fresh-grant fenced-lease')
            self.checks('cold/' + device, 'boot-inverse')
        # Later evidence on one sibling cannot invalidate an earlier, independent one.
        self.add('task/' + self.roles['combine'], issued='2001-05-01T00:00:00Z')
        self.check()
        del self.data['check/cold/' + h('second') + '/boot-inverse']
        self.held()

    def test_platform_requires_additional_independent_enrollment(self):
        task = self.roles['platform']
        self.live(task)
        self.held()
        self.select('task', task, devices=[h('unit'), h('other')], release=h('live'))
        self.device(task, 'enrolled independent-platform-proof')
        self.held()
        self.checks(task + '/' + h('other'), 'enrolled independent-platform-proof')
        self.check()

    def platform_receipts(self, devices, *, first='2001-01-01T00:01:00Z',
                          second='2001-01-01T00:02:00Z', acceptance='2001-01-01T00:02:00Z',
                          sibling='2001-01-01T00:03:00Z'):
        """Pin a synthetic parent, platform receipts and unrelated sibling."""
        task = self.roles['platform']
        routes = {row['id']: row for row in self.raw['dispatch']}
        routes[task]['requires'] = ['parent-old', 'parent']
        for name in ('parent-old', 'parent'):
            if name not in routes:
                self.raw['dispatch'].append(dict(id=name, requires=[]))
        if 'sibling' not in routes:
            self.raw['dispatch'].append(dict(id='sibling', requires=['parent-old']))
        self.select('task', task, devices=devices, release=h('live'))
        self.tasks('parent-old', 'parent', 'sibling', task)
        self.add('task/parent-old', issued=WHEN)
        self.add('task/parent', issued='2001-01-01T00:01:00Z')
        self.add('task/sibling', issued=sibling)
        times = (first, second)
        for device, issued in zip(devices, times):
            for tag in ('enrolled', 'independent-platform-proof'):
                self.add('check/' + task + '/' + device + '/' + tag, issued=issued)
        self.add('task/' + task, issued=acceptance)

    def test_platform_device_receipts_and_acceptance_follow_dependency(self):
        task, devices = self.roles['platform'], [h('unit'), h('other-unit')]
        needed = {'task/parent-old', 'task/parent', 'task/' + task}
        for device in devices:
            needed.update('check/' + task + '/' + device + '/' + tag
                          for tag in ('enrolled', 'independent-platform-proof'))

        # Equality is valid for the latest device receipt and final acceptance.
        self.platform_receipts(devices)
        self.assertEqual(set(self.check()), needed)
        self.assertNotIn('task/sibling', self.check())

        # Each selected device is checked against its parent, regardless of order.
        for ordered_devices in (devices, list(reversed(devices))):
            with self.subTest(device_order=ordered_devices):
                self.platform_receipts(ordered_devices)
                self.assertEqual(set(self.check()), needed)

        # A receipt one microsecond before the latest parent acceptance is held.
        self.platform_receipts(devices, first='2001-01-01T00:00:59.999999Z')
        self.held(reason='premature')

        # Platform acceptance one microsecond before the last device receipt is held.
        self.platform_receipts(devices, acceptance='2001-01-01T00:01:59.999999Z')
        self.held(reason='premature')

        # A later sibling is independent and must not delay the platform task.
        self.platform_receipts(devices, sibling='2001-01-01T00:30:00Z')
        self.assertEqual(set(self.check()), needed)

    def test_production_scope_checks_platform_only_for_multiple_devices(self):
        task = self.roles['platform']
        devices = [h('unit'), h('other-unit')]

        def production(device_list):
            operation = self.roles['operation']
            routes = {row['id']: row for row in self.raw['dispatch']}
            routes[task]['requires'] = ['cold']
            if 'sibling' not in routes:
                self.raw['dispatch'].append(dict(id='sibling', requires=['cold']))
            self.raw['scopedGates']['claims']['tasks'] = []
            self.select('scope', 'claims', classes=['restart'], devices=device_list,
                        release=h('live'))
            self.add('evidence/observed')
            self.tasks(operation, 'cold', 'sibling', task)
            for device in device_list:
                self.checks(operation + '/' + device, SIMPLE['operation'])
                self.checks('cold/' + device, 'class-controls actual-treatment independent-readback '
                            'recovery-reserve operation-recheck fresh-grant fenced-lease boot-inverse')
            self.add('task/' + operation, issued='2001-01-01T00:00:00Z')
            self.add('task/cold', issued='2001-01-01T00:01:00Z')
            self.add('task/sibling', issued='2001-01-01T00:30:00Z')
            for device, issued in zip(device_list, ('2001-01-01T00:01:01Z',
                                                    '2001-01-01T00:01:02Z')):
                for tag in ('enrolled', 'independent-platform-proof'):
                    self.add('check/' + task + '/' + device + '/' + tag, issued=issued)
            self.add('task/' + task, issued='2001-01-01T00:01:02Z')

        production(devices)
        used = self.check()
        self.assertIn('task/' + task, used)
        self.assertIn('check/' + task + '/' + devices[0] + '/enrolled', used)
        self.assertIn('check/' + task + '/' + devices[1] + '/independent-platform-proof', used)
        self.assertNotIn('task/sibling', used)

        production(devices[:1])
        used = self.check()
        self.assertNotIn('task/' + task, used)
        self.assertFalse(any(key.startswith('check/' + task + '/') for key in used))

    def test_every_simple_rule_blocks_incomplete_evidence(self):
        for role, needed in SIMPLE.items():
            with self.subTest(role=role):
                task = self.roles[role]
                self.live(task)
                if role == 'installation':
                    self.simple('package')
                self.tasks(task)
                self.held()
                if role == 'operation':
                    self.device(task, needed)
                else:
                    self.simple(role)
                self.check()

    def timed_simple(self, role, parent_order=('root', 'middle'), devices=None,
                     check_time='2001-01-02T00:00:00Z', task_time='2001-01-04T00:00:00Z'):
        """Pin a role's checks independently against two dated graph parents."""
        task = self.roles[role]
        rows = {row['id']: row for row in self.raw['dispatch']}
        rows[task]['requires'] = list(parent_order)
        self.select('task', task, classes=['restart'], devices=devices or [h('unit')],
                    release=h('active'))
        parent_times = {'root': '2001-01-01T00:00:00Z',
                        'middle': '2001-01-03T00:00:00Z'}
        for parent in parent_order:
            self.add('task/' + parent, issued=parent_times[parent])
        if role == 'operation':
            for device in self.s['devices']:
                for tag in SIMPLE[role].split():
                    self.add('check/' + task + '/' + device + '/' + tag, issued=check_time)
        else:
            for tag in SIMPLE[role].split():
                self.add('check/' + task + '/' + tag, issued=check_time)
        self.add('task/' + task, issued=task_time)

    def test_simple_role_checks_follow_later_parent_acceptance(self):
        # Every role has otherwise complete, currently pinned receipts. A check
        # one day before the later parent cannot satisfy its conditional task.
        for role in ('runtime', 'enrollment', 'provision', 'baselineCheck', 'baseline', 'operation'):
            with self.subTest(role=role):
                self.timed_simple(role)
                self.held(reason='premature')

                # A task acceptance immediately before the latest check also
                # fails; equality at the parent/check boundary is admissible.
                self.timed_simple(role, check_time='2001-01-03T00:00:00Z',
                                  task_time='2001-01-02T23:59:59Z')
                self.held(reason='premature')
                self.timed_simple(role, check_time='2001-01-03T00:00:00Z',
                                  task_time='2001-01-03T00:00:00Z')
                used = self.check()
                expected = {'task/root', 'task/middle', 'task/' + self.roles[role]}
                if role == 'operation':
                    expected |= {'check/' + self.roles[role] + '/' + h('unit') + '/' + tag
                                 for tag in SIMPLE[role].split()}
                else:
                    expected |= {'check/' + self.roles[role] + '/' + tag
                                 for tag in SIMPLE[role].split()}
                self.assertEqual(set(used), expected)

    def test_simple_role_parent_order_and_operation_device_latest_check(self):
        # Parent traversal order must not change the latest prerequisite time.
        for order in (('root', 'middle'), ('middle', 'root')):
            with self.subTest(order=order):
                self.timed_simple('runtime', parent_order=order,
                                  check_time='2001-01-03T00:00:00Z',
                                  task_time='2001-01-03T00:00:00Z')
                used = self.check()
                self.assertEqual(set(used), {'task/root', 'task/middle',
                                             'task/' + self.roles['runtime']} |
                                 {'check/' + self.roles['runtime'] + '/' + tag
                                  for tag in SIMPLE['runtime'].split()})

        # Operation is satisfied by the later of the per-device check sets.
        # Exercise each device as the one carrying that latest timestamp.
        task = self.roles['operation']
        devices = [h('unit'), h('other-unit')]
        for latest in devices:
            with self.subTest(latest=latest):
                self.select('task', task, classes=['restart'], devices=devices, release=h('active'))
                rows = {row['id']: row for row in self.raw['dispatch']}
                rows[task]['requires'] = ['root', 'middle']
                self.add('task/root', issued='2001-01-01T00:00:00Z')
                self.add('task/middle', issued='2001-01-03T00:00:00Z')
                for device in devices:
                    timestamp = '2001-01-04T00:00:00Z' if device == latest else '2001-01-03T00:00:00Z'
                    for tag in SIMPLE['operation'].split():
                        self.add('check/' + task + '/' + device + '/' + tag, issued=timestamp)
                self.add('task/' + task, issued='2001-01-03T23:59:59Z')
                self.held(reason='premature')
                self.add('task/' + task, issued='2001-01-04T00:00:00Z')
                used = self.check()
                self.assertEqual(set(used), {'task/root', 'task/middle', 'task/' + task} |
                                 {'check/' + task + '/' + d + '/' + tag
                                  for d in devices for tag in SIMPLE['operation'].split()})

    def test_alias_unknown_rule_direct_stage_and_cycle(self):
        self.select('task', 'alias')
        self.tasks('alias', 'middle')
        self.held()
        self.tasks('root')
        used = self.check()
        self.assertIn('task/alias', used)
        self.assertNotIn('task/regular', used)
        self.select('task', self.roles['certificate'])
        self.phase('certificate')
        self.held(reason='named stage')
        for mutation in ('unknown', 'cycle', 'duplicate'):
            raw = copy.deepcopy(self.raw)
            if mutation == 'unknown':
                raw['conditions']['other'] = 'new condition'
            elif mutation == 'cycle':
                raw['dispatch'][0]['requires'] = [raw['dispatch'][0]['id']]
            else:
                raw['dispatch'].append(raw['dispatch'][0])
            with self.assertRaises(Hold):
                Routes(raw, self.bindings)

    def test_aliases_cannot_erase_conditional_or_stage_requirements(self):
        # Both routes have the same graph parents, but branch's conditional
        # evidence must not disappear by mapping it to an unconditional task.
        for source in (self.roles['branch'], 'cold', self.roles['certificate']):
            with self.subTest(source=source):
                raw = copy.deepcopy(self.raw)
                if source == 'cold':
                    # Give the unconditional sibling the same parent as cold.
                    next(row for row in raw['dispatch'] if row['id'] == 'other')[
                        'requires'] = [self.roles['operation']]
                raw['equivalentRequests'] = {source: 'other'}
                with self.assertRaises(Hold):
                    Routes(raw, self.bindings)

    def test_plain_alias_inherits_conditional_target_requirements(self):
        self.raw['equivalentRequests'] = {'other': self.roles['branch']}
        self.select('task', 'other')
        self.tasks('other')
        self.checks(self.roles['branch'], SIMPLE['branch'])
        used = self.check()
        self.assertIn('task/other', used)
        self.assertNotIn('task/' + self.roles['branch'], used)

    def test_class_alias_uses_target_checks_and_its_own_acceptance(self):
        target, alias = 'cold', 'cold-alias'
        devices = [h('unit'), h('other-unit')]
        rows = {row['id']: row for row in self.raw['dispatch']}
        self.raw['dispatch'].append(dict(id=alias, requires=list(rows[target]['requires'])))
        self.raw['equivalentRequests'] = {alias: target}
        tags = ('class-controls actual-treatment independent-readback recovery-reserve '
                'operation-recheck fresh-grant fenced-lease boot-inverse').split()

        def build(classes=('restart',), omit=None, alias_evidence=False, shared_grant=False,
                  release=h('active')):
            # Rebuild selection and every receipt pin for each independent case.
            self.select('task', alias, classes=list(classes), devices=devices, release=release)
            self.tasks(self.roles['operation'], alias)
            for device in devices:
                self.checks(self.roles['operation'] + '/' + device, SIMPLE['operation'])
                for tag in tags:
                    prefix = alias if alias_evidence else target
                    key = 'check/' + prefix + '/' + device + '/' + tag
                    if key == omit:
                        continue
                    evidence = h('shared-grant') if shared_grant and tag == 'fresh-grant' else h(key)
                    self.add(key, evidence=evidence)
            if shared_grant:
                key = 'check/' + target + '/' + devices[1] + '/fresh-grant'
                self.add(key, evidence=h('shared-grant'))
            self.tasks(target)

        build()
        used = self.check()
        self.assertIn('task/' + alias, used)
        self.assertNotIn('task/' + target, used)
        self.assertIn('check/' + target + '/' + devices[0] + '/boot-inverse', used)
        self.assertIn('check/' + target + '/' + devices[1] + '/independent-readback', used)
        self.assertNotIn('check/' + alias + '/' + devices[0] + '/class-controls', used)

        for missing in ('boot-inverse', 'independent-readback'):
            with self.subTest(missing=missing):
                key = 'check/' + target + '/' + devices[1] + '/' + missing
                build(omit=key)
                self.held()

        build(alias_evidence=True)
        self.held()

        # A valid target receipt set cannot satisfy the class claim when the
        # selected classes omit the target's assigned class.
        build(classes=('speed',))
        self.held(reason='class outside selected claims')

        build(release=None)
        self.held(reason='missing active device binding')

        # Identical evidence cannot transfer the fresh grant between devices.
        build(shared_grant=True)
        self.held(reason='authority cannot transfer')

    def test_ordinary_class_alias_and_scope_require_distinct_acceptances(self):
        target, alias = 'hot', 'hot-alias'
        rows = {row['id']: row for row in self.raw['dispatch']}
        self.raw['dispatch'].append(dict(id=alias, requires=list(rows[target]['requires'])))
        self.raw['equivalentRequests'] = {alias: target}
        device = h('unit')
        tags = ('class-controls actual-treatment independent-readback recovery-reserve '
                'operation-recheck fresh-grant fenced-lease').split()

        self.select('scope', 'both-class-requests', classes=['speed'], devices=[device],
                    release=h('active'))
        self.raw['scopedGates']['both-class-requests'] = scope([alias, target], [])
        self.tasks(self.roles['operation'], alias, target)
        self.checks(self.roles['operation'] + '/' + device, SIMPLE['operation'])
        for tag in tags:
            self.add('check/' + target + '/' + device + '/' + tag)
        self.tasks(target, alias)
        used = self.check()
        self.assertIn('task/' + alias, used)
        self.assertIn('task/' + target, used)
        self.assertNotIn('check/' + alias + '/' + device + '/class-controls', used)
        self.assertNotIn('check/' + target + '/' + device + '/boot-inverse', used)

    def test_alias_ids_and_chains_are_validated_before_lookup(self):
        mutations = (
            {'missing': 'other'},       # missing alias source
            {'alias': 'missing'},       # missing target
            {'alias': None},            # malformed target
            {'alias': 'regular', 'regular': 'root'},  # chained alias
        )
        for aliases in mutations:
            with self.subTest(aliases=aliases):
                raw = copy.deepcopy(self.raw)
                raw['equivalentRequests'] = aliases
                with self.assertRaises(Hold):
                    Routes(raw, self.bindings)

    def test_shared_scope_diamond_visits_each_receipt_once(self):
        # Two action scopes share a layered diamond. The number of paths grows
        # with each layer, while each scope has only one evidence receipt.
        scopes = {}
        previous = []
        for level in range(5):
            current = []
            for branch in ('a', 'b'):
                key = f'layer-{level}-{branch}'
                scopes[key] = scope([], [key], previous if level else ())
                current.append(key)
            previous = current
        for branch in ('a', 'b'):
            key = f'action-{branch}'
            scopes[key] = scope([], [key], previous)
        self.raw['scopedGates'] = self.raw['scopedGates'] | scopes
        self.raw['actionGates']['survey']['scopes'] = ['action-a', 'action-b']
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.add(*('evidence/' + key for key in scopes))

        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        calls = {}
        need = Proofs.need

        def counted(instance, key, *args, **kwargs):
            calls[key] = calls.get(key, 0) + 1
            return need(instance, key, *args, **kwargs)

        with patch.object(Proofs, 'need', counted):
            used = Gate(Routes(self.raw, self.bindings), self.s, proofs).check('pre')
        expected = {'evidence/' + key for key in scopes} | {'evidence/eligible'}
        self.assertEqual(expected, set(k for k in calls if k.startswith('evidence/')))
        self.assertTrue(all(calls[key] == 1 for key in expected))
        self.assertTrue(expected <= set(used))

    def test_failed_scope_visit_is_not_cached_and_selections_are_isolated(self):
        self.raw['scopedGates'] = self.raw['scopedGates'] | {
            'shared': scope([], ['shared']),
            'left': scope([], ['left'], ['shared']),
            'right': scope([], ['right'], ['shared']),
        }
        self.raw['actionGates']['survey']['scopes'] = ['left', 'right']
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible', 'evidence/left', 'evidence/right')
        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        gate = Gate(Routes(self.raw, self.bindings), self.s, proofs)
        with self.assertRaisesRegex(Hold, 'missing or unverified'):
            gate.scope('left')
        self.assertFalse(gate.scopes_done)
        self.assertFalse(gate.scopes_active)
        self.add('evidence/shared')
        retry_proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        retry_gate = Gate(Routes(self.raw, self.bindings), self.s, retry_proofs)
        retry_gate.scope('right')
        self.assertIn('evidence/shared', retry_proofs.used)
        self.assertIn('evidence/right', retry_proofs.used)

        # A new selection and Gate must revalidate the same shared scope.
        self.s['attempt'] = h('second-attempt')
        self.catalog['selection'] = sha(encode(self.s))
        self.data = {}
        self.catalog['receipts'] = {}
        self.add('evidence/shared', 'evidence/left')
        fresh = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        fresh_gate = Gate(Routes(self.raw, self.bindings), self.s, fresh)
        count = 0
        need = fresh.need

        def counted(key, *args, **kwargs):
            nonlocal count
            if key == 'evidence/shared':
                count += 1
            return need(key, *args, **kwargs)

        fresh.need = counted
        fresh_gate.scope('left')
        self.assertEqual(count, 1)
        self.assertIn('evidence/shared', fresh.used)

    def test_shared_scope_task_failure_can_retry_through_sibling(self):
        # The shared scope reaches a task whose dependency receipt is absent.
        # Retrying the diamond's sibling on the same Gate must unwind both the
        # failed task and scope, then match a clean successful traversal.
        self.raw['dispatch'].extend((dict(id='scope-parent', requires=[]),
                                     dict(id='scope-child', requires=['scope-parent'])))
        self.raw['scopedGates'] = self.raw['scopedGates'] | {
            'shared-task': scope(['scope-child'], ['shared']),
            'left-task': scope([], ['left'], ['shared-task']),
            'right-task': scope([], ['right'], ['shared-task']),
        }
        self.raw['actionGates']['survey']['scopes'] = ['left-task', 'right-task']
        self.select('action', 'survey')
        self.tasks('ballot', 'scope-child')
        self.add('evidence/eligible', 'evidence/shared', 'evidence/left', 'evidence/right')

        routes = Routes(self.raw, self.bindings)
        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        gate = Gate(routes, self.s, proofs)
        with self.assertRaisesRegex(Hold, 'missing or unverified'):
            gate.scope('left-task')
        self.assertFalse(gate.scopes_done)
        self.assertFalse(gate.scopes_active)
        self.assertNotIn('scope-child', gate.done)
        self.tasks('scope-parent')
        retry_proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        retry_gate = Gate(routes, self.s, retry_proofs)
        retry_gate.scope('right-task')

        fresh = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        Gate(routes, self.s, fresh).scope('right-task')
        self.assertEqual(retry_proofs.used, fresh.used)
        self.assertEqual({'task/scope-parent', 'task/scope-child', 'evidence/shared',
                          'evidence/right'}, set(retry_proofs.used))

    def test_failed_task_condition_unwinds_and_cycle_is_rejected(self):
        task = self.roles['branch']
        self.select('task', task)
        self.tasks(task, *self.raw['dispatch'][0].get('requires', []))
        gate = Gate(Routes(self.raw, self.bindings), self.s,
                    Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z')))
        with self.assertRaisesRegex(Hold, 'missing or unverified'):
            gate.task(task)
        self.assertFalse(gate.active)
        self.assertNotIn(task, gate.done)
        self.checks(task, SIMPLE['branch'])
        retry = Gate(Routes(self.raw, self.bindings), self.s,
                     Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z')))
        retry.task(task)
        self.assertIn('task/' + task, retry.p.used)

        raw = copy.deepcopy(self.raw)
        raw['dispatch'].append(dict(id='cycle-a', requires=['cycle-b']))
        raw['dispatch'].append(dict(id='cycle-b', requires=['cycle-a']))
        with self.assertRaisesRegex(Hold, 'cycle'):
            Routes(raw, self.bindings)

    def test_evaluation_snapshots_route_and_proof_inputs(self):
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible')

        # Keep an untouched evaluation as a control. Each constructor receives
        # its own input objects, just as separate callers would.
        raw = copy.deepcopy(self.raw)
        bindings = copy.deepcopy(self.bindings)
        selection = copy.deepcopy(self.s)
        catalog = copy.deepcopy(self.catalog)
        presented = copy.deepcopy(self.data)
        control_raw = copy.deepcopy(raw)
        control_bindings = copy.deepcopy(bindings)
        control_selection = copy.deepcopy(selection)
        control_catalog = copy.deepcopy(catalog)
        control_presented = copy.deepcopy(presented)
        routes = Routes(raw, bindings)
        proofs = Proofs(selection, catalog, presented, utc('2002-01-01T00:00:00Z'))
        gate = Gate(routes, selection, proofs)
        control = Gate(Routes(control_raw, control_bindings), control_selection,
                       Proofs(control_selection, control_catalog, control_presented,
                              utc('2002-01-01T00:00:00Z')))

        # Remove nested prerequisites and remove the matching presented proof
        # from the caller's objects. Also add a newly pinned proof after
        # Proofs was built. None of those edits may alter the existing check.
        raw['actionGates']['survey']['tasks'].clear()
        raw['actionGates']['survey']['preEvidence'].clear()
        del presented['task/ballot']
        inserted = dict(key='evidence/late', binding=catalog['selection'],
                        issuer='synthetic', reviewer='separate', evidence=h('late'),
                        review=h('late-review'), verdict='PASS', issued=WHEN, expires=UNTIL)
        presented['evidence/late'] = inserted
        catalog['receipts']['evidence/late'] = sha(encode(inserted))
        raw['actionGates']['survey']['preEvidence'] = ['late']

        control_used = control.check('pre')
        used = gate.check('pre')
        self.assertEqual(control_used, used)
        self.assertEqual({'task/ballot', 'evidence/eligible'}, set(used))
        self.assertNotIn('evidence/late', used)

        # A separately constructed evaluation sees separately updated inputs.
        # Its reduced route needs neither prerequisite and has its own binding.
        fresh_selection = copy.deepcopy(selection)
        fresh_raw = copy.deepcopy(raw)
        fresh_bindings = copy.deepcopy(bindings)
        fresh_catalog = copy.deepcopy(catalog)
        fresh_catalog['routes'] = sha(encode(fresh_raw))
        fresh_presented = copy.deepcopy(presented)
        fresh = Proofs(fresh_selection, fresh_catalog, fresh_presented,
                       utc('2002-01-01T00:00:00Z'))
        fresh_used = Gate(Routes(fresh_raw, fresh_bindings), fresh_selection, fresh).check('pre')
        self.assertEqual({'evidence/late'}, set(fresh_used))

    def test_gate_selection_snapshot_keeps_plugin_variant_and_retry(self):
        # The plugin variant is captured at Gate construction, even if the
        # caller changes its selection dictionary before check.
        self.select('action', 'extension', variant='plugin')
        self.tasks('extra', self.roles['installation'], self.roles['package'])
        for role in ('installation', 'package'):
            self.checks(self.roles[role], SIMPLE[role])
            self.checks(self.roles[role], 'plugin-specific')
        selection = copy.deepcopy(self.s)
        catalog = copy.deepcopy(self.catalog)
        presented = copy.deepcopy(self.data)
        control_selection = copy.deepcopy(selection)
        gate = Gate(Routes(copy.deepcopy(self.raw), copy.deepcopy(self.bindings)), selection,
                    Proofs(selection, catalog, presented, utc('2002-01-01T00:00:00Z')))
        control = Gate(Routes(copy.deepcopy(self.raw), copy.deepcopy(self.bindings)), control_selection,
                       Proofs(control_selection, copy.deepcopy(catalog), copy.deepcopy(presented),
                              utc('2002-01-01T00:00:00Z')))
        selection['variant'] = 'base'
        used = gate.check('pre')
        control_used = control.check('pre')
        self.assertEqual(control_used, used)

        # A retry's previous-attempt field is also fixed when Gate is built.
        self.select('action', 'survey', previous=h('previous'))
        self.tasks('ballot')
        self.add('evidence/eligible', 'task/' + self.roles['certificate'],
                 'decision/certificate', 'task/' + self.roles['readiness'],
                 'decision/readiness', 'action/explicit-grant',
                 'previous/reconciled')
        self.add('task/' + self.roles['certificate'], issued='2001-02-01T00:00:00Z')
        self.add('decision/certificate', issued='2001-02-02T00:00:00Z')
        self.add('task/' + self.roles['readiness'], issued='2001-02-03T00:00:00Z')
        self.add('decision/readiness', issued='2001-02-04T00:00:00Z')
        self.add('previous/reconciled', issued='2001-02-06T00:00:00Z')
        self.add('action/explicit-grant', issued='2001-02-07T00:00:00Z')
        retry_selection = copy.deepcopy(self.s)
        retry_catalog = copy.deepcopy(self.catalog)
        retry_presented = copy.deepcopy(self.data)
        retry_gate = Gate(Routes(copy.deepcopy(self.raw), copy.deepcopy(self.bindings)),
                          retry_selection,
                          Proofs(retry_selection, retry_catalog, retry_presented,
                                 utc('2002-01-01T00:00:00Z')))
        retry_control_selection = copy.deepcopy(retry_selection)
        retry_control = Gate(Routes(copy.deepcopy(self.raw), copy.deepcopy(self.bindings)),
                             retry_control_selection,
                             Proofs(retry_control_selection, copy.deepcopy(retry_catalog),
                                    copy.deepcopy(retry_presented), utc('2002-01-01T00:00:00Z')))
        retry_selection['previous'] = None
        retry_used = retry_gate.check('execute')
        retry_control_used = retry_control.check('execute')
        self.assertEqual(retry_control_used, retry_used)
        self.assertIn('previous/reconciled', retry_used)

    def run_timed_cli(self, stage, finish, hold=None):
        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH']) as tmp:
            directory = Path(tmp)
            self.catalog['routes'] = save(directory / 'graph', self.raw)
            self.catalog['bindings'] = save(directory / 'adapter', self.bindings)
            pin = save(directory / 'catalog', self.catalog)
            save(directory / 'bundle', dict(selection=self.s, receipts=self.data))
            argv = ['routes.py', '--routes', str(directory / 'graph'),
                    '--bindings', str(directory / 'adapter'), '--catalog', str(directory / 'catalog'),
                    '--pin', pin, '--bundle', str(directory / 'bundle'), '--stage', stage]
            out, err = io.StringIO(), io.StringIO()
            readings = [utc('2002-01-01T00:00:00Z'), utc(finish)]
            with (patch.object(sys, 'argv', argv), patch.object(os, 'umask'),
                  patch.object(routes, 'now', side_effect=readings),
                  contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
                if hold:
                    with self.assertRaises(SystemExit) as caught:
                        routes.cli(routes.main)
                    self.assertEqual(caught.exception.code, 'HOLD: ' + hold)
                    self.assertEqual(out.getvalue(), '')
                else:
                    routes.cli(routes.main)
            self.assertEqual(err.getvalue(), '')
            if not hold:
                self.assertEqual(json.loads(out.getvalue()),
                                 dict(stage=stage, matched=len(self.check(stage)), authority='NONE'))

    def test_cli_expiry_during_traversal(self):
        boundary = '2002-01-01T00:00:01Z'
        for stage, key in (('pre', 'task/root'), ('ready', 'decision/certificate'),
                           ('post', 'action/explicit-grant')):
            with self.subTest(stage=stage, key=key):
                if stage == 'pre':
                    self.portable()
                else:
                    self.complete_survey()
                self.add(key, issued=self.data[key]['issued'], expires=boundary, issuer='private-marker')
                with patch.object(routes, 'now', side_effect=AssertionError('unexpected clock read')):
                    self.assertIn(key, self.check(stage))
                self.run_timed_cli(stage, '2002-01-01T00:00:00.999999Z')
                self.run_timed_cli(stage, boundary, 'stale, premature or expired evidence')

    def test_cli_only_rechecks_used_receipts(self):
        self.complete_survey()
        self.add('action/explicit-grant', issued='2001-01-07T00:00:00Z',
                 expires='2002-01-01T00:00:01Z', issuer='private-marker')
        self.run_timed_cli('ready', '2002-01-01T00:00:02Z')
        self.run_timed_cli('execute', '2002-01-01T00:00:02Z', 'stale, premature or expired evidence')

    def test_cli_clock_regression(self):
        self.complete_survey()
        self.run_timed_cli('execute', '2002-01-01T00:00:00Z')
        self.run_timed_cli('execute', '2001-12-31T23:59:59Z', 'clock moved backwards')

    def test_cli_rejects_receipt_issued_during_traversal(self):
        self.portable()
        self.add('evidence/clean', issued='2002-01-01T00:00:01Z')
        self.run_timed_cli('pre', '2002-01-01T00:00:02Z', 'stale, premature or expired evidence')

    def test_cli_cross_checks_inputs_against_separate_catalog(self):
        self.portable()
        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            # The catalog is saved independently and remains the trust root for
            # every invocation below. It pins the exact route and binding bytes.
            self.catalog['routes'] = save(graph, self.raw)
            self.catalog['bindings'] = save(adapter, self.bindings)
            pin = save(directory / 'catalog', self.catalog)
            command = [sys.executable, '-BEs', Path(__file__).with_name('routes.py'),
                       '--routes', graph, '--bindings', adapter,
                       '--catalog', catalog_path, '--bundle', bundle_path,
                       '--stage', 'pre', '--pin', pin]

            def run(selection=None, receipts=None):
                bundle_path.write_bytes(encode(dict(selection=selection or self.s,
                                                    receipts=self.data if receipts is None else receipts)) + b'\n')
                return subprocess.run(command, capture_output=True)

            marker = 'PRIVATE_ROUTE_MARKER_9b31'

            def refused(result):
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b'')
                self.assertNotIn(marker.encode(), result.stderr)

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(decode(result.stdout),
                             dict(stage='pre', matched=len(self.check()), authority='NONE'))

            graph_bytes = graph.read_bytes()
            adapter_bytes = adapter.read_bytes()

            # Equivalent JSON with different bytes does not match the catalog's
            # raw-file pin. Change one input at a time and require a quiet hold.
            graph.write_text(json.dumps(self.raw, indent=2) + '\n', encoding='utf-8')
            refused(subprocess.run(command, capture_output=True))
            graph.write_bytes(graph_bytes)
            adapter.write_text(json.dumps(self.bindings, indent=1) + '\n', encoding='utf-8')
            refused(subprocess.run(command, capture_output=True))
            adapter.write_bytes(adapter_bytes)

            # Bundle proof checks are canonical, so equivalent formatting keeps
            # the receipt pins valid and the result explicitly has no authority.
            bundle_path.write_text(json.dumps(dict(selection=self.s, receipts=self.data), indent=3) + '\n',
                                   encoding='utf-8')
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(decode(result.stdout)['authority'], 'NONE')

            changed = copy.deepcopy(self.s)
            changed['attempt'] = h('changed-selection')
            selected_catalog = copy.deepcopy(self.catalog)
            selected_catalog['selection'] = sha(encode(changed))
            selected_pin = save(directory / 'catalog-new-selection', selected_catalog)
            command[command.index('--catalog') + 1] = directory / 'catalog-new-selection'
            command[-1] = selected_pin
            result = run(selection=changed)
            refused(result)
            self.assertIn(b'wrong branch or non-passing decision', result.stderr)
            command[command.index('--catalog') + 1] = catalog_path
            command[-1] = pin

            # Present the proof but omit its required active catalog pin.
            root = 'task/root'
            reduced = copy.deepcopy(self.catalog)
            del reduced['receipts'][root]
            reduced_pin = save(directory / 'catalog-without-root-pin', reduced)
            command[command.index('--catalog') + 1] = directory / 'catalog-without-root-pin'
            command[-1] = reduced_pin
            result = run()
            refused(result)
            self.assertIn(b'missing or unverified receipt', result.stderr)

            # Restore the original independently saved catalog, then change
            # proof bytes while preserving its receipt pin.
            command[command.index('--catalog') + 1] = catalog_path
            command[-1] = pin
            tampered = copy.deepcopy(self.data)
            tampered[root]['evidence'] = marker
            refused(run(receipts=tampered))

    def test_cli_holds_sanitized_for_re_pinned_independence_failure(self):
        self.select('task', 'root')
        self.tasks('root')
        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph, adapter = directory / 'graph', directory / 'adapter'
            good_catalog, good_bundle = directory / 'catalog-good', directory / 'bundle-good'
            bad_catalog, bad_bundle = directory / 'catalog-bad', directory / 'bundle-bad'
            self.catalog['routes'] = save(graph, self.raw)
            self.catalog['bindings'] = save(adapter, self.bindings)
            root = 'task/root'
            good_pin = save(good_catalog, self.catalog)
            good_bundle.write_bytes(encode(dict(selection=self.s, receipts=self.data)) + b'\n')
            command = [
                sys.executable, '-BEs', Path(__file__).with_name('routes.py'),
                '--routes', graph, '--bindings', adapter, '--catalog', good_catalog,
                '--bundle', good_bundle, '--stage', 'pre', '--pin', good_pin,
            ]
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(decode(result.stdout), dict(stage='pre', matched=1, authority='NONE'))

            bad = self.data[root] | dict(review=self.data[root]['evidence'])
            bad_receipts = self.data | {root: bad}
            self.catalog['receipts'][root] = sha(encode(bad))
            bad_pin = save(bad_catalog, self.catalog)
            bad_bundle.write_bytes(encode(dict(selection=self.s, receipts=bad_receipts)) + b'\n')
            command[command.index('--catalog') + 1] = bad_catalog
            command[command.index('--bundle') + 1] = bad_bundle
            command[command.index('--pin') + 1] = bad_pin
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b'')
            self.assertEqual(result.stderr.strip(), b'HOLD: independent evidence required')

    def test_plugin_task_cycle_is_conditional_and_unwinds(self):
        # Static dispatch stays acyclic: only the plugin condition adds the
        # edge from package to extra, whose ordinary parent returns to package.
        package = self.roles['package']
        next(row for row in self.raw['dispatch'] if row['id'] == 'extra')[
            'requires'] = ['root', package]
        self.select('task', package, variant='plugin')
        self.tasks('root', 'extra', package)
        self.checks(package, 'package-scope plugin-specific')

        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        gate = Gate(Routes(self.raw, self.bindings), self.s, proofs)
        with self.assertRaisesRegex(Hold, 'missing or cyclic task'):
            gate.check('pre')
        self.assertEqual(gate.active, set())
        self.assertEqual(gate.done, {'root': utc(WHEN)})
        self.assertEqual(set(proofs.used), {'task/root'})

        # A fresh base selection does not traverse the plugin-only edge.
        self.select('task', package, variant='base')
        self.tasks('root', package)
        self.checks(package, 'package-scope')
        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        gate = Gate(Routes(self.raw, self.bindings), self.s, proofs)
        gate.check('pre')
        self.assertEqual(set(proofs.used), {'check/' + package + '/package-scope',
                                            'task/' + package})

    def test_promotion_source_cycle_through_equivalent_request_unwinds(self):
        promotion = self.roles['promotion']
        # The selected source aliases to package. Its plugin condition adds
        # extra, whose ordinary parent returns to promotion.
        self.raw['equivalentRequests'] = {'source-alias': self.roles['package']}
        self.raw['conditions'][promotion]['sourceAny'].extend(['source-alias', 'other'])
        self.raw['dispatch'].append(dict(id='source-alias', requires=[]))
        next(row for row in self.raw['dispatch'] if row['id'] == 'extra')[
            'requires'] = [promotion]
        next(row for row in self.raw['dispatch'] if row['id'] == promotion)[
            'requires'] = ['root']
        self.select('task', promotion, classes=['restart'], devices=[h('unit')],
                    release=h('active'), source='source-alias', variant='plugin')
        self.tasks('root', 'source-alias', 'extra', promotion)
        tags = 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'
        self.device(promotion, tags)

        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        gate = Gate(Routes(self.raw, self.bindings), self.s, proofs)
        with self.assertRaisesRegex(Hold, 'missing or cyclic task'):
            gate.check('pre')
        self.assertEqual(gate.active, set())
        self.assertEqual(gate.done, {'root': utc(WHEN)})
        self.assertEqual(set(proofs.used), {'task/root'})

        # A fresh selection choosing an independent source leaves that edge
        # inactive and consumes exactly its task, promotion checks and task.
        self.select('task', promotion, classes=['restart'], devices=[h('unit')],
                    release=h('active'), source='other', variant='base')
        self.tasks('root', 'other', promotion)
        self.device(promotion, tags)
        used = self.check()
        expected = {'task/root', 'task/other', 'task/' + promotion} | {
            'check/' + promotion + '/' + h('unit') + '/' + tag for tag in tags.split()
        }
        self.assertEqual(set(used), expected)

    def test_cli_requires_exact_single_options_before_loading_inputs(self):
        import contextlib
        import io
        import routes as routes_cli
        from unittest.mock import patch

        marker = 'PRIVATE_ROUTE_MARKER_9b31'
        base = ['routes.py', '--routes', 'r', '--bindings', 'b', '--catalog', 'c',
                '--pin', 'p', '--bundle', 'u', '--stage', 'pre']
        invalid = [
            ['--r', marker],
            ['--routes', marker, '--routes', marker],
            ['--routes=' + marker, '--routes', marker],
            ['--bindings=' + marker, '--bindings', marker],
            ['--catalog', marker, '--catalog=' + marker],
            ['--stage', 'pre', '--stage=pre'],
            ['--pin=' + marker, '--pin', marker],
            ['--bundle', marker, '--bundle=' + marker],
        ]
        for extra in invalid:
            with self.subTest(extra=extra):
                argv = base + extra
                # Replace a base scalar if the case is testing that option.
                if extra[0] in ('--r', '--routes', '--routes=' + marker):
                    argv = [arg for arg in argv if arg not in ('--routes', 'r')]
                elif extra[0].startswith('--bindings'):
                    argv = [arg for arg in argv if arg not in ('--bindings', 'b')]
                elif extra[0].startswith('--catalog'):
                    argv = [arg for arg in argv if arg not in ('--catalog', 'c')]
                elif extra[0].startswith('--stage'):
                    # Keep the base stage and both repeated forms so the
                    # parser sees a valid but ambiguous scalar option.
                    pass
                elif extra[0].startswith('--pin'):
                    argv = [arg for arg in argv if arg not in ('--pin', 'p')]
                elif extra[0].startswith('--bundle'):
                    argv = [arg for arg in argv if arg not in ('--bundle', 'u')]
                err = io.StringIO()
                with patch.object(sys, 'argv', argv), patch.object(routes_cli, 'load') as load, \
                        contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit):
                        routes_cli.main()
                load.assert_not_called()
                self.assertNotIn(marker, err.getvalue())

        err = io.StringIO()
        with patch.object(sys, 'argv', ['routes.py', '--help']), \
                patch.object(routes_cli, 'load') as load, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as raised:
                routes_cli.main()
        self.assertEqual(raised.exception.code, 0)
        load.assert_not_called()

    def test_action_authority_transfer_from_prerequisite_device_receipt(self):
        operation, treatment = self.roles['operation'], 'hot'
        cases = (
            ('fresh-grant', [h('unit')], None),
            ('fenced-lease', [h('unit'), h('second-unit')], h('retry-previous')),
        )

        for reused_tag, devices, previous in cases:
            with self.subTest(reused_tag=reused_tag, devices=devices, retry=previous):
                self.raw['scopedGates']['authority-prerequisite'] = scope(
                    [operation, treatment], ['ordinary'])
                self.raw['actionGates']['survey']['scopes'] = ['authority-prerequisite']
                self.select('action', 'survey', classes=['speed'], devices=devices,
                            release=h('active'), previous=previous)
                self.tasks('ballot', operation, treatment)
                self.add('evidence/eligible')
                shared = h('ordinary-shares-authority-evidence')
                target = None
                authority_keys = set()
                for device in devices:
                    op_prefix = 'check/' + operation + '/' + device
                    hot_prefix = 'check/' + treatment + '/' + device
                    for tag in SIMPLE['operation'].split():
                        key = op_prefix + '/' + tag
                        evidence = h('op:' + device + ':' + tag)
                        if device == devices[-1] and tag == reused_tag:
                            evidence = shared
                            target = key
                        self.add(key, evidence=evidence)
                        if tag in ('fresh-grant', 'fenced-lease'):
                            authority_keys.add(key)
                    for tag in ('class-controls actual-treatment independent-readback recovery-reserve '
                                'operation-recheck fresh-grant fenced-lease').split():
                        key = hot_prefix + '/' + tag
                        self.add(key, evidence=h('hot:' + device + ':' + tag))
                        if tag in ('fresh-grant', 'fenced-lease'):
                            authority_keys.add(key)
                self.assertIsNotNone(target)
                # Ordinary scope evidence can share bytes with an authority
                # receipt without registering as a use of authority.
                self.add('evidence/ordinary', evidence=shared)

                pre = self.check('pre')
                prereq = ({'task/ballot', 'task/' + operation, 'task/' + treatment,
                           'evidence/eligible', 'evidence/ordinary'} |
                          authority_keys | {
                              'check/' + operation + '/' + device + '/' + tag
                              for device in devices for tag in SIMPLE['operation'].split()
                          } | {
                              'check/' + treatment + '/' + device + '/' + tag
                              for device in devices for tag in
                              'class-controls actual-treatment independent-readback recovery-reserve '
                              'operation-recheck fresh-grant fenced-lease'.split()
                          })
                self.assertEqual(set(pre), prereq)

                self.add('task/' + self.roles['certificate'], issued='2001-01-02T00:00:00Z')
                self.add('decision/certificate', issued='2001-01-03T00:00:00Z')
                certified = self.check('certify')
                certificate_receipts = {'task/' + self.roles['certificate'],
                                        'decision/certificate'}
                self.assertEqual(set(certified), prereq | certificate_receipts)

                self.add('task/' + self.roles['readiness'], issued='2001-01-04T00:00:00Z')
                self.add('decision/readiness', issued='2001-01-05T00:00:00Z')
                ready = self.check('ready')
                readiness_receipts = {'task/' + self.roles['readiness'], 'decision/readiness'}
                through_ready = prereq | certificate_receipts | readiness_receipts
                self.assertEqual(set(ready), through_ready)

                if previous is not None:
                    self.add('previous/reconciled', issued='2001-01-06T00:00:00Z')
                self.add('action/explicit-grant', issued='2001-01-07T00:00:00Z')
                explicit_proof = self.data['action/explicit-grant']
                explicit_proof['evidence'] = self.data[target]['evidence']
                # Re-pin the intentional evidence reuse so transfer, rather
                # than a stale catalog fingerprint, is the failing check.
                self.catalog['receipts']['action/explicit-grant'] = sha(encode(explicit_proof))
                self.add('action/attempt', issued='2001-01-08T00:00:00Z')
                self.add('post/survey/filed', issued='2001-01-09T00:00:00Z')
                self.add('task/' + self.roles['execution'], issued='2001-01-10T00:00:00Z')
                self.add('decision/execution', issued='2001-01-11T00:00:00Z')
                execute_expected = set(through_ready)
                if previous is not None:
                    execute_expected.add('previous/reconciled')

                for stage in ('execute', 'post'):
                    with self.subTest(stage=stage):
                        proofs = Proofs(self.s, self.catalog, self.data,
                                        utc('2002-01-01T00:00:00Z'))
                        with self.assertRaisesRegex(Hold, 'authority cannot transfer'):
                            Gate(Routes(self.raw, self.bindings), self.s, proofs).check(stage)
                        self.assertEqual(set(proofs.used), execute_expected)

    def test_action_authority_distinct_grants_and_ordinary_shared_evidence(self):
        operation, treatment, device = self.roles['operation'], 'hot', h('unit')
        self.raw['scopedGates']['authority-prerequisite'] = scope(
            [operation, treatment], ['ordinary'])
        self.raw['actionGates']['survey']['scopes'] = ['authority-prerequisite']
        self.select('action', 'survey', classes=['speed'], devices=[device], release=h('active'))
        self.tasks('ballot', operation, treatment)
        self.add('evidence/eligible')
        shared = h('ordinary-shares-authority-evidence')
        reused = None
        for tag in SIMPLE['operation'].split():
            key = 'check/' + operation + '/' + device + '/' + tag
            evidence = h('operation:' + tag)
            if tag == 'fresh-grant':
                evidence = shared
                reused = evidence
            self.add(key, evidence=evidence)
        for tag in 'class-controls actual-treatment independent-readback recovery-reserve operation-recheck fresh-grant fenced-lease'.split():
            self.add('check/' + treatment + '/' + device + '/' + tag,
                     evidence=h('treatment:' + tag))
        self.add('evidence/ordinary', evidence=shared)
        prereq = self.check('pre')
        self.assertEqual(prereq['evidence/ordinary'], utc(WHEN))
        self.assertEqual(prereq['check/' + operation + '/' + device + '/fresh-grant'], utc(WHEN))

        self.add('task/' + self.roles['certificate'], issued='2001-01-02T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-03T00:00:00Z')
        certified = self.check('certify')
        self.assertEqual(set(certified) - set(prereq),
                         {'task/' + self.roles['certificate'], 'decision/certificate'})
        self.add('task/' + self.roles['readiness'], issued='2001-01-04T00:00:00Z')
        self.add('decision/readiness', issued='2001-01-05T00:00:00Z')
        ready = self.check('ready')
        self.assertEqual(set(ready) - set(certified),
                         {'task/' + self.roles['readiness'], 'decision/readiness'})
        self.add('action/explicit-grant', issued='2001-01-07T00:00:00Z')
        self.add('action/attempt', issued='2001-01-08T00:00:00Z')
        self.add('post/survey/filed', issued='2001-01-09T00:00:00Z')
        self.add('task/' + self.roles['execution'], issued='2001-01-10T00:00:00Z')
        self.add('decision/execution', issued='2001-01-11T00:00:00Z')
        executed = self.check('execute')
        self.assertEqual(set(executed) - set(ready), {'action/explicit-grant'})
        posted = self.check('post')
        self.assertEqual(set(posted) - set(executed),
                         {'action/attempt', 'post/survey/filed',
                          'task/' + self.roles['execution'], 'decision/execution'})
        self.assertEqual(self.data['evidence/ordinary']['evidence'], reused)

    def test_promotion_source_receipt_is_the_per_device_cutoff(self):
        promotion = self.roles['promotion']
        tags = 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'
        cutoff = '2001-02-10T00:00:00Z'
        final = '2001-02-11T00:00:00Z'
        devices = [h('unit'), h('second-unit')]

        # Every catalog alternative is exercised with a claim class that is
        # already declared for the synthetic route. Each selection gets fresh
        # bindings and receipt pins through select/add.
        for source, classes in (('sample', ['restart']), ('hot', ['speed']),
                                ('cold', ['restart'])):
            with self.subTest(source=source):
                self.select('task', promotion, classes=classes, devices=devices,
                            release=h('active'), source=source)
                self.tasks('sample', 'hot', 'cold', promotion)
                self.tasks(self.roles['operation'])
                for device in devices:
                    self.checks(self.roles['operation'] + '/' + device,
                                SIMPLE['operation'])
                if source in ('hot', 'cold'):
                    self.treatment(source)
                    if source == 'cold':
                        self.device('cold', 'boot-inverse')
                    source_tags = ('class-controls actual-treatment independent-readback '
                                   'recovery-reserve operation-recheck fresh-grant fenced-lease' +
                                   (' boot-inverse' if source == 'cold' else '')).split()
                    for device in devices:
                        for tag in source_tags:
                            self.add('check/' + source + '/' + device + '/' + tag,
                                     issued=cutoff)
                self.add('task/' + self.roles['operation'], issued='2001-02-01T00:00:00Z')
                self.add('task/' + source, issued=cutoff)
                self.add('task/' + promotion, issued=final)
                # A much later unselected source is present and pinned. It must
                # neither stand in for the chosen source nor move its cutoff.
                other = next(x for x in ('sample', 'hot', 'cold') if x != source)
                self.add('task/' + other, issued='2001-02-12T00:00:00Z')
                for device in devices:
                    for tag in tags.split():
                        self.add('check/' + promotion + '/' + device + '/' + tag,
                                 issued=cutoff)
                used = self.check()
                expected = {'task/' + source, 'task/' + promotion} | {
                    'check/' + promotion + '/' + d + '/' + tag
                    for d in devices for tag in tags.split()
                }
                if source in ('hot', 'cold'):
                    expected.add('task/' + self.roles['operation'])
                    expected |= {'check/' + self.roles['operation'] + '/' + d + '/' + tag
                                 for d in devices for tag in SIMPLE['operation'].split()}
                    expected |= {'check/' + source + '/' + d + '/' + tag
                                 for d in devices for tag in
                                 ('class-controls actual-treatment independent-readback '
                                  'recovery-reserve operation-recheck fresh-grant fenced-lease' +
                                  (' boot-inverse' if source == 'cold' else '')).split()}
                self.assertEqual(set(used), expected)
                # Every promotion check on every device must meet the selected
                # source acceptance cutoff. Equality passes; one tick early holds.
                for device in devices:
                    for tag in tags.split():
                        key = 'check/' + promotion + '/' + device + '/' + tag
                        self.add(key, issued='2001-02-09T23:59:59Z')
                        self.held(reason='premature')
                        self.add(key, issued=cutoff)
                        self.check()

        # A selected source's task receipt is required even when another
        # declared source has complete, later evidence. Re-pin under this
        # selection, but leave the chosen source absent.
        self.select('task', promotion, classes=['speed', 'restart'], devices=devices,
                    release=h('active'), source='sample')
        self.tasks('hot', 'cold', promotion)
        self.tasks(self.roles['operation'])
        self.treatment('hot')
        self.treatment('cold')
        self.device('cold', 'boot-inverse')
        self.add('task/hot', issued='2001-02-12T00:00:00Z')
        self.add('task/cold', issued='2001-02-12T00:00:00Z')
        self.add('task/' + promotion, issued=final)
        for device in devices:
            for tag in tags.split():
                self.add('check/' + promotion + '/' + device + '/' + tag, issued=final)
        self.held(reason='missing or unverified receipt')

        # With the selected source present, one tick before its acceptance is
        # too early on either device, even though the promotion task is later.
        self.add('task/sample', issued=cutoff)
        first_check = 'check/' + promotion + '/' + devices[0] + '/actual-matching-source'
        self.add(first_check, issued='2001-02-09T23:59:59Z')
        self.held(reason='premature')

    def complete_shared_action(self, *, include_post=True):
        """Build a synthetic action with shared scope and task prerequisites."""
        self.raw['scopedGates']['shared-prereq'] = scope(['middle'], ['shared-note'])
        self.raw['actionGates']['shared-action'] = action(
            ['ballot'], ['eligible'], ['shared-filed'])
        self.raw['actionGates']['shared-action']['scopes'] = ['shared-prereq']
        self.select('action', 'shared-action')
        self.add('task/root', issued='2001-01-01T00:00:00Z')
        self.add('task/middle', issued='2001-01-01T00:00:00Z')
        self.add('evidence/shared-note', issued='2001-01-01T00:00:00Z')
        self.add('task/ballot', issued='2001-01-01T00:00:00Z')
        self.add('evidence/eligible', issued='2001-01-01T00:00:00Z')
        self.add('task/' + self.roles['certificate'], issued='2001-01-02T00:00:00Z')
        self.add('decision/certificate', issued='2001-01-03T00:00:00Z')
        self.add('task/' + self.roles['readiness'], issued='2001-01-04T00:00:00Z')
        self.add('decision/readiness', issued='2001-01-05T00:00:00Z')
        self.add('action/explicit-grant', issued='2001-01-06T00:00:00Z')
        self.add('action/attempt', issued='2001-01-07T00:00:00Z')
        if include_post:
            self.add('post/shared-action/shared-filed', issued='2001-01-08T00:00:00Z')
        self.add('task/' + self.roles['execution'], issued='2001-01-09T00:00:00Z')
        self.add('decision/execution', issued='2001-01-10T00:00:00Z')

    def shared_gate(self):
        checked_at = utc('2002-01-01T00:00:00Z')
        parsed_routes = Routes(self.raw, self.bindings)
        proofs = Proofs(self.s, self.catalog, self.data, checked_at)
        return Gate(parsed_routes, self.s, proofs), parsed_routes, checked_at

    def run_overlapping_checks(self, gate, stage_by_thread, hook=None,
                               on_thread_done=None, events=()):
        """Run named Gate.check calls concurrently with bounded cleanup."""
        timeout = 5.0
        original_need = Proofs.need
        lock = threading.Lock()
        calls = {name: [] for name in stage_by_thread}
        results = {}
        errors = {}

        def traced_need(proofs_self, key, verdict='PASS', after=routes.EARLIEST, *,
                        authority=False):
            name = threading.current_thread().name
            if name in calls:
                with lock:
                    calls[name].append((key, authority))
                if hook is not None:
                    hook(name, key, authority)
            return original_need(proofs_self, key, verdict=verdict, after=after,
                                 authority=authority)

        def worker(name, stage):
            try:
                results[name] = gate.check(stage)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors[name] = exc
            finally:
                if on_thread_done is not None:
                    on_thread_done(name)

        threads = [
            threading.Thread(target=worker, args=(name, stage), name=name, daemon=True)
            for name, stage in stage_by_thread.items()
        ]
        try:
            with patch.object(Proofs, 'need', traced_need):
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout)
        finally:
            for event in events:
                event.set()
            for thread in threads:
                thread.join(timeout)
        for thread in threads:
            self.assertFalse(thread.is_alive(), f'thread {thread.name} did not stop')
        return results, errors, calls

    def test_concurrent_gate_check_reuse_both_finish_orders(self):
        self.complete_shared_action()
        expected_short = self.check('certify')
        expected_long = self.check('ready')
        shared_prereqs = {
            'task/root', 'task/middle', 'evidence/shared-note',
            'task/ballot', 'evidence/eligible',
        }
        timeout = 5.0

        # Case 1: pause the longer stage while the shorter stage finishes.
        gate, _, _ = self.shared_gate()
        long_paused = threading.Event()
        short_finished = threading.Event()

        def pause_long_for_short(name, key, authority):
            if name == 'long' and key == 'task/' + self.roles['readiness']:
                long_paused.set()
                if not short_finished.wait(timeout):
                    raise AssertionError('short stage did not finish in time')
            elif name == 'short' and key == 'task/' + self.roles['certificate']:
                if not long_paused.wait(timeout):
                    raise AssertionError('long stage did not pause in time')

        def finish_short(name):
            if name == 'short':
                short_finished.set()

        results, errors, calls = self.run_overlapping_checks(
            gate,
            {'long': 'ready', 'short': 'certify'},
            hook=pause_long_for_short,
            on_thread_done=finish_short,
            events=(long_paused, short_finished),
        )
        self.assertEqual(errors, {})
        self.assertEqual(results['short'], expected_short)
        self.assertEqual(results['long'], expected_long)
        self.assertIsNot(results['short'], results['long'])
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['short']})
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['long']})

        # Mutating a returned receipt map must not affect sibling or later checks.
        results['short']['injected/receipt'] = utc(WHEN)
        results['short'].pop('task/root')
        self.assertEqual(results['long'], expected_long)
        self.assertEqual(gate.check('certify'), expected_short)
        self.assertEqual(gate.check('ready'), expected_long)

        # Case 2: reverse finish order so the longer stage finishes first.
        gate, _, _ = self.shared_gate()
        short_paused = threading.Event()
        long_finished = threading.Event()

        def pause_short_for_long(name, key, authority):
            if name == 'short' and key == 'decision/certificate':
                short_paused.set()
                if not long_finished.wait(timeout):
                    raise AssertionError('long stage did not finish in time')
            elif name == 'long' and key == 'decision/readiness':
                if not short_paused.wait(timeout):
                    raise AssertionError('short stage did not pause in time')

        def finish_long(name):
            if name == 'long':
                long_finished.set()

        results, errors, calls = self.run_overlapping_checks(
            gate,
            {'long': 'ready', 'short': 'certify'},
            hook=pause_short_for_long,
            on_thread_done=finish_long,
            events=(short_paused, long_finished),
        )
        self.assertEqual(errors, {})
        self.assertEqual(results['short'], expected_short)
        self.assertEqual(results['long'], expected_long)
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['short']})
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['long']})
        results['long']['injected/receipt'] = utc(WHEN)
        self.assertEqual(results['short'], expected_short)
        self.assertEqual(gate.check('ready'), expected_long)
        self.assertEqual(gate.check('certify'), expected_short)

    def test_concurrent_gate_check_missing_post_holds_without_breaking_execute(self):
        self.complete_shared_action(include_post=False)
        expected_execute = self.check('execute')
        with self.assertRaisesRegex(Hold, 'missing or unverified receipt'):
            self.check('post')

        shared_prereqs = {
            'task/root', 'task/middle', 'evidence/shared-note',
            'task/ballot', 'evidence/eligible',
        }
        timeout = 5.0
        gate, _, _ = self.shared_gate()
        post_at_missing = threading.Event()
        execute_finished = threading.Event()

        def hook(name, key, authority):
            if name == 'post' and key == 'post/shared-action/shared-filed':
                post_at_missing.set()
                if not execute_finished.wait(timeout):
                    raise AssertionError('execute stage did not finish in time')
            elif name == 'execute' and key == 'action/explicit-grant':
                if not post_at_missing.wait(timeout):
                    raise AssertionError('post stage did not reach missing receipt in time')

        def on_done(name):
            if name == 'execute':
                execute_finished.set()

        results, errors, calls = self.run_overlapping_checks(
            gate,
            {'post': 'post', 'execute': 'execute'},
            hook=hook,
            on_thread_done=on_done,
            events=(post_at_missing, execute_finished),
        )
        self.assertIsInstance(errors.get('post'), Hold)
        self.assertRegex(str(errors['post']), 'missing or unverified receipt')
        self.assertNotIn('execute', errors)
        self.assertEqual(results['execute'], expected_execute)
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['execute']})
        self.assertIn(('action/explicit-grant', True), calls['execute'])
        self.assertIn(('action/explicit-grant', True), calls['post'])

        results['execute'].clear()
        self.assertEqual(gate.check('execute'), expected_execute)
        with self.assertRaisesRegex(Hold, 'missing or unverified receipt'):
            gate.check('post')

    def test_concurrent_gate_check_shared_authority_receipt(self):
        self.complete_shared_action(include_post=True)
        expected_execute = self.check('execute')
        expected_post = self.check('post')
        timeout = 5.0

        gate, _, _ = self.shared_gate()
        both_at_grant = threading.Barrier(2, timeout=timeout)
        post_at_post_evidence = threading.Event()
        execute_finished = threading.Event()

        def hook(name, key, authority):
            if key == 'action/explicit-grant':
                both_at_grant.wait()
            if name == 'post' and key == 'post/shared-action/shared-filed':
                post_at_post_evidence.set()
                if not execute_finished.wait(timeout):
                    raise AssertionError('execute stage did not finish in time')
            elif name == 'execute' and key == 'action/explicit-grant':
                if not post_at_post_evidence.wait(timeout):
                    raise AssertionError('post stage did not pause after grant')

        def on_done(name):
            if name == 'execute':
                execute_finished.set()

        results, errors, calls = self.run_overlapping_checks(
            gate,
            {'execute': 'execute', 'post': 'post'},
            hook=hook,
            on_thread_done=on_done,
            events=(post_at_post_evidence, execute_finished),
        )
        self.assertEqual(errors, {})
        self.assertEqual(results['execute'], expected_execute)
        self.assertEqual(results['post'], expected_post)
        self.assertIsNot(results['execute'], results['post'])
        self.assertIn(('action/explicit-grant', True), calls['execute'])
        self.assertIn(('action/explicit-grant', True), calls['post'])

        results['execute']['action/explicit-grant'] = utc('2099-01-01T00:00:00Z')
        self.assertEqual(results['post'], expected_post)
        self.assertEqual(gate.check('execute'), expected_execute)
        self.assertEqual(gate.check('post'), expected_post)

    def test_concurrent_gate_check_failure_cannot_lend_state(self):
        self.complete_shared_action(include_post=True)
        expected_execute = self.check('execute')
        shared_prereqs = {
            'task/root', 'task/middle', 'evidence/shared-note',
            'task/ballot', 'evidence/eligible',
        }
        timeout = 5.0
        gate, _, _ = self.shared_gate()
        fail_active = threading.Event()
        fail_finished = threading.Event()

        def hook(name, key, authority):
            if name == 'fail' and key == 'task/ballot':
                # At this point 'root', 'middle' and 'evidence/shared-note' are
                # completed, 'shared-prereq' was traversed, and 'ballot' is active.
                fail_active.set()
                raise Hold('synthetic failure during active task')
            if name == 'ok' and key == 'task/root':
                if not fail_active.wait(timeout):
                    raise AssertionError('failing call did not reach active task')
                if not fail_finished.wait(timeout):
                    raise AssertionError('failing call did not unwind in time')

        def on_done(name):
            if name == 'fail':
                fail_finished.set()

        results, errors, calls = self.run_overlapping_checks(
            gate,
            {'fail': 'post', 'ok': 'execute'},
            hook=hook,
            on_thread_done=on_done,
            events=(fail_active, fail_finished),
        )
        self.assertIsInstance(errors.get('fail'), Hold)
        self.assertIn('synthetic failure during active task', str(errors['fail']))
        self.assertNotIn('ok', errors)
        self.assertEqual(results['ok'], expected_execute)
        # The successful check independently evaluated every shared prerequisite
        # and authority receipt rather than borrowing completed or active state.
        self.assertTrue(shared_prereqs <= {key for key, _ in calls['ok']})
        self.assertIn(('action/explicit-grant', True), calls['ok'])
        self.assertTrue({'task/root', 'task/middle', 'evidence/shared-note', 'task/ballot'}
                        <= {key for key, _ in calls['fail']})

        results['ok']['task/root'] = utc('2099-01-01T00:00:00Z')
        self.assertEqual(gate.check('execute'), expected_execute)
        self.assertEqual(gate.check('post'), self.check('post'))
