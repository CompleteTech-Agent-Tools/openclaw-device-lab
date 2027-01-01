"""Index operations run only against disposable new repositories."""
import copy
import contextlib
import io
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import control
import evidence
from common import MAX_FILE_BYTES, Hold, decode, encode, load, now, save, sha
from control import BRANCH, HOOKS, Repo, checked_paths, message, scan


class ExactControlArguments(unittest.TestCase):
    def parse_rejected(self, argv, value):
        stderr = io.StringIO()
        with (patch.object(sys, 'argv', ['control.py', *argv]),
              patch.object(control, 'load', side_effect=AssertionError('loaded private input')),
              patch.object(control, 'Repo', side_effect=AssertionError('inspected Git')),
              patch.object(control, 'save', side_effect=AssertionError('created manifest')),
              patch.object(control, 'raw_file', side_effect=AssertionError('opened message')),
              patch.object(sys, 'stderr', stderr), self.assertRaises(SystemExit)):
            control.main('synthetic-root')
        self.assertNotIn(value, stderr.getvalue())

    def test_options_are_exact_and_scalar_values_are_single_use(self):
        sentinel = '/synthetic/private/path-value'
        pairs = (
            ('manifest', '--intent'),
            ('manifest', '--intent-pin'),
            ('manifest', '--manifest'),
            ('manifest', '--parent-proof'),
            ('manifest', '--parent-proof-pin'),
            ('index', '--message-file'),
        )
        for operation, option in pairs:
            with self.subTest(operation=operation, option=option):
                self.parse_rejected([operation, option, sentinel, option + '=' + sentinel], sentinel)
        self.parse_rejected(['manifest', '--inten=' + sentinel], sentinel)
        self.parse_rejected(['message', sentinel, sentinel], sentinel)
        self.parse_rejected(['stage', 'stage'], 'stage')

    def test_help_is_available_without_loading_private_inputs(self):
        for argv in (['--help'], ['message', '--help'], ['manifest', '--help'], ['index', '--help']):
            with self.subTest(argv=argv):
                output = io.StringIO()
                with (patch.object(sys, 'argv', ['control.py', *argv]),
                      patch.object(control, 'load', side_effect=AssertionError('loaded private input')),
                      patch.object(control, 'Repo', side_effect=AssertionError('inspected Git')),
                      contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as caught):
                    control.main('synthetic-root')
                self.assertEqual(caught.exception.code, 0)

    def test_environment_defaults_and_one_explicit_override(self):
        env = {
            'LAB_INTENT': '/synthetic/env/intent',
            'LAB_INTENT_PIN': 'a' * 64,
            'LAB_MANIFEST': '/synthetic/env/manifest',
            'LAB_PARENT_PROOF': '',
            'LAB_PARENT_PROOF_PIN': '',
        }
        calls = []

        class FakeRepo:
            def __init__(self, root, proof):
                self.root, self.proof = root, proof

            def snapshot(self, intent, pin, clean=False):
                calls.append(('snapshot', intent, pin, clean))
                return {'files': []}

        def fake_load(path, pin):
            calls.append(('load', path, pin))
            return {'parent': None}

        with (patch.dict(os.environ, env, clear=False),
              patch.object(sys, 'argv', ['control.py', 'manifest', '--intent', '/synthetic/explicit/intent']),
              patch.object(control, 'load', side_effect=fake_load),
              patch.object(control, 'Repo', FakeRepo),
              patch.object(control, 'save', return_value='b' * 64)):
            result = control.main('synthetic-root')
        self.assertEqual(result, {'paths': 0, 'sha256': 'b' * 64})
        self.assertEqual(calls, [
            ('load', '/synthetic/explicit/intent', 'a' * 64),
            ('snapshot', {'parent': None}, 'a' * 64, True),
        ])

    def test_evidence_options_are_exact_single_use_and_fail_before_io(self):
        sentinel = '/synthetic/private/evidence-value'
        values = {
            '--db': sentinel,
            '--head': 'c' * 64,
            '--handoff': sentinel,
            '--intent': sentinel,
            '--pin': 'd' * 64,
            '--bindings': sentinel,
            '--bindings-pin': 'e' * 64,
        }
        for option, value in values.items():
            with self.subTest(option=option):
                stderr = io.StringIO()
                argv = []
                for key, item in values.items():
                    if key == option:
                        argv.extend((key, item, key + '=' + item))
                    else:
                        argv.extend((key, item))
                with (patch.object(sys, 'argv', ['evidence.py', *argv]),
                      patch.object(evidence, 'load', side_effect=AssertionError('loaded private input')),
                      patch.object(evidence, 'journal', side_effect=AssertionError('opened SQLite')),
                      patch.object(evidence, 'Routes', side_effect=AssertionError('built routes')),
                      patch.object(sys, 'stderr', stderr), self.assertRaises(ValueError) as caught):
                    evidence.main()
                self.assertNotIn(value, str(caught.exception))
                self.assertNotIn(value, stderr.getvalue())

        argv = ['evidence.py']
        for key, value in values.items():
            argv.extend((key, value))
        with (patch.object(sys, 'argv', ['evidence.py', '--han=' + sentinel]),
              patch.object(evidence, 'load', side_effect=AssertionError('loaded private input')),
              self.assertRaises(ValueError) as caught):
            evidence.main()
        self.assertNotIn(sentinel, str(caught.exception))

    def test_evidence_help_and_complete_options_parse_without_side_effects(self):
        with (patch.object(sys, 'argv', ['evidence.py', '--help']),
              patch.object(evidence, 'load', side_effect=AssertionError('loaded private input')),
              contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught):
            evidence.main()
        self.assertEqual(caught.exception.code, 0)

        stop = RuntimeError('parser accepted all options')
        with (patch.object(sys, 'argv', [
                'evidence.py', '--db', '/synthetic/db', '--head', 'c' * 64,
                '--handoff', '/synthetic/handoff', '--intent', '/synthetic/intent', '--pin', 'd' * 64,
                '--bindings', '/synthetic/bindings', '--bindings-pin', 'e' * 64]),
              patch.object(evidence, 'load', side_effect=stop), self.assertRaises(RuntimeError) as caught):
            evidence.main()
        self.assertIs(caught.exception, stop)


def oc(number):
    return 'OC-' + f'{number:03d}'


RUN_ID = 'run' + 'Id'


class HistoricalIdentity(unittest.TestCase):
    def fixture(self):
        current = dict(
            id=101, full_name='synthetic-example/empty', verifiedByNameAndId=True,
            private=True, visibility='private', permissions={'admin': True},
            default_branch='main', archived=False, disabled=False, fork=False,
            size=0, branches=0, tags=0, remoteRefCount=0, keys=0, hooks=0,
            rulesets=0, forks=0, **{'actions/workflows': 0,
                                    'actions/runs?status=queued': 0,
                                    'actions/runs?status=in_progress': 0},
            matchingRefs='Git Repository is empty.',
            clone_url='https://github.com/synthetic-example/empty.git',
            intendedFetch='https://github.com/synthetic-example/empty.git',
            intendedPush='https://github.com/synthetic-example/empty.git')
        ready = dict(oc=7, scope='bootstrap', emptyLocal=True,
                     destination=copy.deepcopy(current), original=202,
                     observed='2000-01-01T00:00:00Z', remoteRefs=[])
        intent = dict(recheck=copy.deepcopy(ready), oc=7, scope='bootstrap',
                      owner=303, recorded='2000-01-01T00:02:00Z')
        dest = dict(
            current=copy.deepcopy(current), start='2000-01-01T00:00:00Z',
            end='2000-01-01T00:00:00Z',
            preserved=dict(id=202, full_name='synthetic-example/empty-2', private=True,
                           verifiedByNameAndId=True),
            local=dict(ownerMatches=True, existingEntries=0,
                       gitdir='/synthetic/absent/gitdir', remoteResolution='No local origin'))
        dest['orgID'] = 303
        turn = {'id': 7, 'scope': 'bootstrap'}
        dest['organization'] = 'synthetic-example'
        return dest, ready, intent, turn

    def audit(self, fixture):
        with patch.object(evidence, 'now', return_value=datetime(2000, 1, 1, 0, 3, tzinfo=UTC)):
            evidence.identity(*fixture, accepted=datetime(2000, 1, 1, 0, 0, tzinfo=UTC))

    def set_destination_name(self, fixture, full_name, organization=None):
        dest, ready, intent, _turn = fixture
        current = dest['current']
        current['full_name'] = full_name
        url = 'https://github.com/' + full_name + '.git' if type(full_name) is str else full_name
        current['clone_url'] = current['intendedFetch'] = current['intendedPush'] = url
        dest['preserved']['full_name'] = full_name + '-2' if type(full_name) is str else full_name
        if organization is not None:
            dest['organization'] = organization
        ready['destination'] = copy.deepcopy(current)
        intent['recheck']['destination'] = copy.deepcopy(current)

    def test_accepts_exact_120_seconds(self):
        self.audit(self.fixture())

    def test_destination_identity_names_must_have_safe_two_component_shape(self):
        malformed = (
            None, 7, [], {}, '', '   ',
            'empty', 'synthetic-example/', '/empty', 'synthetic-example//empty',
            'synthetic-example/empty/extra', '../empty', './empty',
            'synthetic-example/..', 'synthetic-example/.',
            'synthetic\\example/empty', 'synthetic-example\\empty',
            'synthetic-example/empty?query', 'synthetic-example/empty#fragment',
            ' synthetic-example/empty', 'synthetic-example/empty ',
            'synthetic-example /empty', 'synthetic-example/ empty',
        )
        for full_name in malformed:
            fixture = self.fixture()
            self.set_destination_name(fixture, full_name)
            with self.subTest(full_name=type(full_name).__name__), \
                    self.assertRaises(Hold) as caught:
                self.audit(fixture)
            self.assertEqual(str(caught.exception), 'invalid evidence')

    def test_organization_must_be_printable_nonblank_text_and_match_owner(self):
        for organization in (None, 7, [], {}, '', '   ', 'synthetic\nexample',
                             'synthetic-example/other', 'other-org'):
            fixture = self.fixture()
            fixture[0]['organization'] = organization
            with self.subTest(organization=type(organization).__name__), \
                    self.assertRaises(Hold) as caught:
                self.audit(fixture)
            self.assertEqual(str(caught.exception), 'invalid evidence')

    def test_destination_identity_accepts_valid_punctuation(self):
        fixture = self.fixture()
        self.set_destination_name(fixture, 'synthetic_org.example/repo-name.git',
                                  'synthetic_org.example')
        self.audit(fixture)

    def test_malformed_destination_identity_hold_is_sanitized(self):
        bad_name = 'hidden-name?query#fragment'
        fixture = self.fixture()
        self.set_destination_name(fixture, 'synthetic-example/' + bad_name)
        with self.assertRaises(Hold) as caught:
            self.audit(fixture)
        self.assertEqual(str(caught.exception), 'invalid evidence')
        self.assertNotIn(bad_name, str(caught.exception))

    def test_blank_destination_claims_are_checked_independently(self):
        # Keep the ready and intent recheck byte-identical to the current
        # inspection for every mutation.  Each Hold therefore comes from the
        # destination claim itself, rather than the separate recheck equality.
        counter_cases = (
            ('branches', 1), ('tags', 1), ('remoteRefCount', 1),
            ('actions/workflows', 1), ('actions/runs?status=queued', 1),
            ('actions/runs?status=in_progress', 1), ('size', 1), ('keys', 1),
            ('hooks', 1), ('rulesets', 1), ('forks', 1),
        )
        cases = [(name, lambda f, key=name, value=value:
                  f[0]['current'].__setitem__(key, value))
                 for name, value in counter_cases]
        cases.extend((
            ('lost admin permission', lambda f: f[0]['current']['permissions'].__setitem__('admin', False)),
            ('changed visibility', lambda f: f[0]['current'].__setitem__('visibility', 'public')),
            ('changed default branch', lambda f: f[0]['current'].__setitem__('default_branch', 'trunk')),
            ('archived', lambda f: f[0]['current'].__setitem__('archived', True)),
            ('disabled', lambda f: f[0]['current'].__setitem__('disabled', True)),
            ('forked', lambda f: f[0]['current'].__setitem__('fork', True)),
            ('clone destination disagreement', lambda f: f[0]['current'].__setitem__(
                'clone_url', 'https://github.com/synthetic-example/elsewhere.git')),
            ('fetch destination disagreement', lambda f: f[0]['current'].__setitem__(
                'intendedFetch', 'https://github.com/synthetic-example/elsewhere.git')),
            ('push destination disagreement', lambda f: f[0]['current'].__setitem__(
                'intendedPush', 'https://github.com/synthetic-example/elsewhere.git')),
            ('preserved repository name', lambda f: f[0]['preserved'].__setitem__(
                'full_name', 'synthetic-example/other-2')),
            ('preserved privacy', lambda f: f[0]['preserved'].__setitem__('private', False)),
            ('preserved identity', lambda f: f[0]['preserved'].__setitem__('id', 101)),
            ('preserved identity verification', lambda f: f[0]['preserved'].__setitem__(
                'verifiedByNameAndId', False)),
        ))

        self.audit(self.fixture())
        for label, change in cases:
            fixture = self.fixture()
            change(fixture)
            if label in {name for name, _ in counter_cases} or label in {
                    'lost admin permission', 'changed visibility', 'changed default branch',
                    'archived', 'disabled', 'forked', 'clone destination disagreement',
                    'fetch destination disagreement', 'push destination disagreement'}:
                destination = copy.deepcopy(fixture[0]['current'])
                fixture[1]['destination'] = copy.deepcopy(destination)
                fixture[2]['recheck']['destination'] = copy.deepcopy(destination)
            with self.subTest(claim=label), self.assertRaises(Hold) as caught:
                self.audit(fixture)
            self.assertEqual(str(caught.exception), 'invalid evidence')

    def test_local_origin_evidence_must_be_printable_text(self):
        bad_values = (
            ['absent'], {'absent': True},
            ['No local origin'], {'No local origin': True},
            None, False, True, '\x00private-gitdir-sentinel',
            '\x1fprivate-resolution-sentinel',
            'private-gitdir-sentinel', 'private-resolution-sentinel',
        )
        for field in ('gitdir', 'remoteResolution'):
            for value in bad_values:
                fixture = self.fixture()
                fixture[0]['local'][field] = copy.deepcopy(value)
                with self.subTest(field=field, value=repr(value)), \
                        self.assertRaises(Hold) as caught:
                    self.audit(fixture)
                self.assertNotIn('private-gitdir-sentinel', str(caught.exception))
                self.assertNotIn('private-resolution-sentinel', str(caught.exception))

            fixture = self.fixture()
            del fixture[0]['local'][field]
            with self.subTest(field=field, value='missing'), \
                    self.assertRaises(Hold) as caught:
                self.audit(fixture)
            self.assertNotIn(field, str(caught.exception))

    def test_local_origin_text_must_contain_its_existing_marker(self):
        for field, value in (('gitdir', '/synthetic/private-gitdir-sentinel'),
                             ('remoteResolution', 'private-resolution-sentinel')):
            fixture = self.fixture()
            fixture[0]['local'][field] = value
            with self.subTest(field=field), self.assertRaises(Hold) as caught:
                self.audit(fixture)
            self.assertNotIn('private-gitdir-sentinel', str(caught.exception))
            self.assertNotIn('private-resolution-sentinel', str(caught.exception))

    def test_rejects_equal_nonempty_or_nonlist_remote_refs_without_echoing(self):
        cases = (
            ('refs/heads/main', ['refs/heads/main']),
            ('refs/tags/v1', ['refs/tags/v1']),
            ('sentinel-null', None),
            ('sentinel-object', {}),
            ('sentinel-string', ''),
        )
        for label, refs in cases:
            fixture = self.fixture()
            fixture[1]['remoteRefs'] = copy.deepcopy(refs)
            fixture[2]['recheck']['remoteRefs'] = copy.deepcopy(refs)
            with self.subTest(case=label):
                with self.assertRaises(Hold) as caught:
                    self.audit(fixture)
                self.assertEqual(str(caught.exception), 'invalid evidence')
                self.assertNotIn(label, str(caught.exception))
                if isinstance(refs, list):
                    self.assertNotIn(refs[0], str(caught.exception))

    def test_rejects_missing_remote_refs_in_both_equal_rechecks(self):
        fixture = self.fixture()
        del fixture[1]['remoteRefs']
        del fixture[2]['recheck']['remoteRefs']
        with self.assertRaises(Hold) as caught:
            self.audit(fixture)
        self.assertNotIn('remoteRefs', str(caught.exception))

    def test_rejects_mismatched_recheck_types_and_values(self):
        edits = (
            lambda f: f[1]['remoteRefs'].append('refs/heads/main'),
            lambda f: f[1]['destination'].__setitem__('private', 1),
            lambda f: f[1]['destination'].__setitem__('size', 0.0),
            lambda f: f[1]['destination'].__setitem__('id', 101.0),
            lambda f: f[1].__setitem__('oc', True),
            lambda f: f[1].__setitem__('scope', 'different'),
        )
        for edit in edits:
            with self.subTest(edit=edit):
                fixture = self.fixture()
                edit(fixture)
                with self.assertRaises(Hold):
                    self.audit(fixture)

    def test_scope_must_match_reserved_turn_on_both_sides(self):
        # Keep each ready/intent pair internally consistent to exercise the
        # ledger binding rather than only the recheck equality condition.
        fixture = self.fixture()
        fixture[1]['scope'] = fixture[2]['scope'] = 'different'
        fixture[2]['recheck']['scope'] = 'different'
        with self.assertRaises(Hold):
            self.audit(fixture)

        for side in ('ready', 'intent'):
            fixture = self.fixture()
            if side == 'ready':
                fixture[1]['scope'] = 'different'
                fixture[2]['recheck']['scope'] = 'different'
            else:
                fixture[2]['scope'] = 'different'
                fixture[2]['recheck']['scope'] = 'different'
            with self.subTest(side=side), self.assertRaises(Hold):
                self.audit(fixture)

    def test_scope_evidence_must_be_nonempty_text(self):
        for side in ('ready', 'intent'):
            for value in (None, '', 7, [], {}):
                fixture = self.fixture()
                fixture[1]['scope'] = value
                fixture[2]['scope'] = value
                fixture[2]['recheck']['scope'] = value
                with self.subTest(side=side, value=type(value).__name__), self.assertRaises(Hold):
                    self.audit(fixture)

    def test_rejects_equal_valued_non_integer_ids_and_count(self):
        edits = (
            lambda f: f[0].__setitem__('orgID', 303.0),
            lambda f: f[1].__setitem__('oc', 7.0),
            lambda f: f[2].__setitem__('owner', True),
            lambda f: f[0]['current'].__setitem__('id', 101.0),
            lambda f: f[0]['preserved'].__setitem__('id', 202.0),
            lambda f: f[1].__setitem__('original', 202.0),
            lambda f: f[0]['local'].__setitem__('existingEntries', False),
            lambda f: f[0]['local'].__setitem__('existingEntries', 0.0),
        )
        for edit in edits:
            with self.subTest(edit=edit):
                fixture = self.fixture()
                edit(fixture)
                with self.assertRaises(Hold):
                    self.audit(fixture)

    def test_repository_and_owner_ids_must_be_positive(self):
        # Keep all copies of each identifier equal so the rejection reaches
        # the identifier range check rather than the surrounding bindings.
        def set_id(fixture, name, value):
            dest, ready, intent, _turn = fixture
            recheck = intent['recheck']
            if name == 'preserved':
                dest['preserved']['id'] = value
                ready['original'] = recheck['original'] = value
            elif name == 'current':
                dest['current']['id'] = value
                ready['destination']['id'] = recheck['destination']['id'] = value
            elif name == 'owner':
                dest['orgID'] = intent['owner'] = value
            else:
                raise AssertionError(name)

        for name in ('preserved', 'current', 'owner'):
            for value in (0, -1):
                fixture = self.fixture()
                set_id(fixture, name, value)
                with self.subTest(identifier=name, value=value), self.assertRaises(Hold):
                    self.audit(fixture)

    def test_repository_and_owner_id_copies_must_remain_bound(self):
        edits = (
            ('preserved repository', lambda f: f[0]['preserved'].__setitem__('id', 203)),
            ('original repository', lambda f: f[1].__setitem__('original', 203)),
            ('current repository', lambda f: f[0]['current'].__setitem__('id', 102)),
            ('rechecked current repository',
             lambda f: f[2]['recheck']['destination'].__setitem__('id', 102)),
            ('destination owner', lambda f: f[0].__setitem__('orgID', 304)),
            ('intent owner', lambda f: f[2].__setitem__('owner', 304)),
        )
        for label, edit in edits:
            fixture = self.fixture()
            edit(fixture)
            with self.subTest(copy=label), self.assertRaises(Hold):
                self.audit(fixture)

    def test_rejects_stale_or_reversed_observation_times(self):
        for ready_time, intent_time in (
                ('2000-01-01T00:00:00Z', '2000-01-01T00:02:01Z'),
                ('2000-01-01T00:02:00Z', '2000-01-01T00:01:00Z')):
            fixture = self.fixture()
            fixture[1]['observed'] = ready_time
            fixture[2]['recorded'] = intent_time
            with self.subTest(ready=ready_time, intent=intent_time):
                with self.assertRaises(Hold):
                    self.audit(fixture)


class HistoricalOpenReservation(unittest.TestCase):
    def test_bootstrap_uses_journal_reservation_kind_for_legacy_ancestry(self):
        from ledger import number

        def row(i, plan, parent, actor, model, minute, *, kind=None, verdict=None):
            value = dict(id=number(i), plan=plan, parentOC=parent, actor=actor,
                         model=model, effort='fixture', utc=f'2001-01-01T00:{minute:02d}:00Z',
                         base_revision=None, scope='bootstrap', paths=[], remainingUSD=1,
                         concurrency=1,
                         native={'terminalStop': 'stop', 'end': f'2001-01-01T00:{minute:02d}:00Z'})
            if kind:
                value['kind'] = kind
            if verdict:
                value['verdict'] = verdict
            return value

        rejected = dict(verdict='CHANGES REQUIRED', appliesTo='Z90', time='2001-01-01T00:03:00Z')
        accepted = dict(verdict='ACCEPT', appliesTo='identity', target=number(3),
                        time='2001-01-01T00:07:00Z')
        records = [
            row(1, 'Z90', None, 'writer', 'synthetic', 1),
            row(2, 'Z91', number(1), 'reviewer', 'other', 3, verdict=rejected),
            row(3, 'identity', number(2), 'writer', 'synthetic', 5),
            row(4, 'Z93', number(3), 'reviewer', 'other', 7, verdict=accepted),
            row(5, 'Z92', None, 'writer', 'synthetic', 9, kind='turn'),
        ]
        records[-1]['status'] = 'reserved'
        data = dict(records=records, current=number(5), prerequisites={'identity': accepted})
        intent = dict(oc=number(5), plan='Z92', parent=None, model='synthetic', recorded='2001-01-01T00:10:00Z')
        routes = type('RoutesFixture', (), {
            'graph': {'Z90': [], 'Z91': [], 'identity': [], 'Z92': ['identity'], 'Z93': []},
            'conditions': {'identity': {}}, 'roles': {'identity': 'identity'}})()

        kinds = {number(1): 'turn', number(2): 'review', number(3): 'turn',
                 number(4): 'review', number(5): 'turn'}
        original = encode(data)
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, kinds | {number(3): 'correction'})
        self.assertEqual(encode(data), original)
        self.assertEqual(evidence.bootstrap(routes, data, intent, kinds), 1)
        self.assertEqual(encode(data), original)

    def test_first_write_requires_current_ledger_slot_to_remain_open(self):
        from ledger import journal, number

        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='evidence-')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        db = root / 'ledger.sqlite3'
        def row(i, plan, actor, model, at, parent=None):
            return dict(id=number(i), plan=plan, parentOC=parent, actor=actor, utc=at,
                        model=model, effort='fixture', prompt_sha256=sha((str(i) + ':prompt').encode()),
                        source_sha256=sha((str(i) + ':source').encode()), scope='bootstrap', lease='none',
                        base_revision=None, paths=[], seconds=10, concurrency=1, remainingUSD=1,
                        privateReference='private-fixture-' + str(i))

        native = dict(sessionId='synthetic', session_key='synthetic', runId='identity-run',
                      model='synthetic', effort='fixture', start='1999-01-01T00:00:00Z',
                      end='1999-01-01T00:01:00Z', requestCount=1, history_sha256=sha(b'history'),
                      response_sha256=sha(b'response'), terminalStop='stop', client_sha256=sha(b'client'),
                      finalLFomitted=True, costType='unknown')
        identity = row(1, 'Z90', 'writer', 'synthetic', '1999-01-01T00:00:00Z') | {
            'native': native, 'reportedUSD': None, 'tools': 0}
        review_native = native | {RUN_ID: 'review-run', 'start': '1999-01-01T00:01:00Z',
                                  'end': '1999-01-01T00:02:00Z',
                                  'model': 'reviewer-model',
                                  'response_sha256': sha(b'review-response')}
        review = row(2, 'Z90', 'reviewer', 'reviewer-model', '1999-01-01T00:01:00Z',
                     identity['id']) | {'native': review_native, 'reportedUSD': None, 'tools': 0}
        review['verdict'] = dict(review=review['id'], target=identity['id'],
                                 digest=native['response_sha256'],
                                 reviewDigest=review_native['response_sha256'], verdict='ACCEPT',
                                 appliesTo='Z90', operatorChecks='synthetic',
                                 time='1999-01-01T00:03:00Z')
        turn = row(3, 'Z91', 'writer', 'synthetic', '2000-01-01T00:01:30Z') | {
            'status': 'reserved'}
        data = dict(source='synthetic-register', prerequisites={'Z90': review['verdict']},
                    current=number(3), records=[identity, review, turn])
        pin = save(root / 'register.json', data)
        with journal(db, create=True) as log:
            log.migrate(data, pin)
            open_head = log.head

        hashes = {'register.json': pin, 'routes.json': sha(b'routes'),
                  'destination.json': sha(b'destination')}
        dest, ready, identity_intent, _turn = HistoricalIdentity().fixture()
        ready['oc'] = number(3)
        identity_intent['oc'] = number(3)
        identity_intent['recheck']['oc'] = number(3)
        intent = identity_intent | {'metadata': sha(b'metadata'), 'ready': sha(b'ready'),
                                    'inputs': hashes, 'plan': 'Z91', 'parent': None,
                                    'model': 'synthetic'}
        files = {str(root / 'intent.json'): intent,
                 str(root / 'metadata-hashes.json'): hashes,
                 str(root / 'register.json'): data,
                 str(root / 'routes.json'): {},
                 str(root / 'destination.json'): dest,
                 str(root / 'ready.json'): ready,
                 'checks.json': {}}

        def loaded(path, _pin):
            return files[str(path)]

        argv = ['evidence.py', '--db', str(db), '--head', open_head,
                '--handoff', str(root), '--intent', str(root / 'intent.json'), '--pin', sha(b'intent'),
                '--bindings', 'checks.json', '--bindings-pin', sha(b'checks')]

        real_bootstrap = evidence.bootstrap

        def run(head, database=db):
            argv[argv.index('--head') + 1] = head
            def bootstrap_fixture(_routes, register, _intent, kinds):
                self.assertEqual(kinds, {number(1): 'turn', number(2): 'review', number(3): 'turn'})
                return real_bootstrap(_routes, register, _intent, kinds)
            argv[argv.index('--db') + 1] = str(database)
            with patch.object(sys, 'argv', argv), \
                    patch.object(evidence, 'load', side_effect=loaded), \
                    patch.object(evidence, 'bootstrap', side_effect=bootstrap_fixture), \
                    patch.object(evidence, 'Routes', return_value=type('RoutesFixture', (), {
                        'roles': {'identity': 'Z90'}, 'graph': {'Z90': [], 'Z91': ['Z90']},
                        'conditions': {'Z90': 'identity'}})()), \
                    patch.object(evidence, 'now', return_value=datetime(2001, 1, 1, 0, 3, tzinfo=UTC)):
                return evidence.main()

        self.assertEqual(run(open_head)['current'], 'reserved')
        ready['scope'] = intent['scope'] = intent['recheck']['scope'] = 'other-scope'
        with self.assertRaises(Hold):
            run(open_head)
        with journal(db, head=open_head) as log:
            self.assertEqual(log.head, open_head)
            log.compare(data, pin)
        ready['scope'] = intent['scope'] = intent['recheck']['scope'] = 'bootstrap'
        with journal(db, head=open_head, write=True) as log:
            log.append('interrupt', dict(id=number(3), value=dict(
                utc='2001-01-01T00:01:00Z', evidence_sha256=sha(b'private-interruption'))))
            interrupted_head = log.head
        with self.assertRaises(Hold) as caught:
            run(interrupted_head)
        self.assertEqual(str(caught.exception), 'bootstrap is historical only')
        self.assertNotIn('private-fixture', str(caught.exception))
        self.assertNotIn('private-interruption', str(caught.exception))
        with journal(db, head=interrupted_head) as log:
            self.assertEqual(log.head, interrupted_head)
            log.compare(data, pin)

        native = dict(sessionId='synthetic', session_key='synthetic', runId='synthetic-run',
                      model='synthetic', effort='fixture', start='2001-01-01T00:01:00Z',
                      end='2001-01-01T00:02:00Z', requestCount=1,
                      history_sha256=sha(b'history'), response_sha256=sha(b'response'),
                      terminalStop='stop', client_sha256=sha(b'client'), finalLFomitted=True,
                      costType='unknown')
        with journal(db, head=interrupted_head, write=True) as log:
            log.append('outcome', dict(id=number(3), value=dict(native=native, reportedUSD=None, tools=0)))
            reconciled_head = log.head
        with self.assertRaises(Hold) as caught:
            run(reconciled_head)
        self.assertEqual(str(caught.exception), 'bootstrap is historical only')
        self.assertNotIn('synthetic-run', str(caught.exception))
        with journal(db, head=reconciled_head) as log:
            self.assertEqual(log.head, reconciled_head)
            log.compare(data, pin)

        # Build a second, internally consistent register and independent
        # checkpoint for each legal earlier parent. The pinned handoff bytes,
        # journal projection, and checkpoint all agree; only the intent's
        # parentless claim disagrees with the current reservation.
        original_hashes = copy.deepcopy(hashes)
        original_intent_inputs = copy.deepcopy(intent['inputs'])
        for index in (0, 1):
            parented = copy.deepcopy(data)
            parented['records'][-1]['parentOC'] = parented['records'][index]['id']
            (root / 'register.json').unlink()
            parented_pin = save(root / 'register.json', parented)
            parented_db = root / f'ledger-parent-{index}.sqlite3'
            with journal(parented_db, create=True) as log:
                log.migrate(parented, parented_pin)
                parented_head = log.head

            parented_hashes = original_hashes | {'register.json': parented_pin}
            files[str(root / 'register.json')] = parented
            files[str(root / 'metadata-hashes.json')] = parented_hashes
            intent['inputs'] = parented_hashes
            with self.subTest(parent=parented['records'][index]['id']), self.assertRaises(Hold):
                run(parented_head, parented_db)
            with journal(parented_db, head=parented_head) as log:
                self.assertEqual(log.head, parented_head)
                log.compare(parented, parented_pin)

        files[str(root / 'register.json')] = data
        files[str(root / 'metadata-hashes.json')] = original_hashes
        intent['inputs'] = original_intent_inputs

    def test_pinned_handoff_uses_real_files_and_fails_closed(self):
        """The evidence CLI must preserve the complete pinned file chain."""
        from ledger import journal, number

        def fixture():
            temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='handoff-')
            root = Path(temp.name)
            db = root / 'ledger.sqlite3'
            def row(i, plan, actor, model, at, parent=None):
                return dict(id=number(i), plan=plan, parentOC=parent, actor=actor, utc=at,
                            model=model, effort='fixture', prompt_sha256=sha((str(i) + ':p').encode()),
                            source_sha256=sha((str(i) + ':s').encode()), scope='bootstrap', lease='none',
                            base_revision=None, paths=[], seconds=10, concurrency=1, remainingUSD=1,
                            privateReference='private-fixture-' + str(i))
            native = dict(sessionId='synthetic', session_key='synthetic', runId='identity-run',
                          model='synthetic', effort='fixture', start='1999-01-01T00:00:00Z',
                          end='1999-01-01T00:01:00Z', requestCount=1, history_sha256=sha(b'history'),
                          response_sha256=sha(b'response'), terminalStop='stop', client_sha256=sha(b'client'),
                          finalLFomitted=True, costType='unknown')
            identity = row(1, 'Z90', 'writer', 'synthetic', '1999-01-01T00:00:00Z') | {
                'native': native, 'reportedUSD': None, 'tools': 0}
            review_native = native | {RUN_ID: 'review-run', 'start': '1999-01-01T00:01:00Z',
                                      'end': '1999-01-01T00:02:00Z', 'model': 'reviewer-model',
                                      'response_sha256': sha(b'review-response')}
            review = row(2, 'Z90', 'reviewer', 'reviewer-model', '1999-01-01T00:01:00Z',
                         identity['id']) | {'native': review_native, 'reportedUSD': None, 'tools': 0}
            review['verdict'] = dict(review=review['id'], target=identity['id'],
                                     digest=native['response_sha256'],
                                     reviewDigest=review_native['response_sha256'], verdict='ACCEPT',
                                     appliesTo='Z90', operatorChecks='synthetic',
                                     time='1999-01-01T00:03:00Z')
            turn = row(3, 'Z91', 'writer', 'synthetic', '2000-01-01T00:01:30Z') | {'status': 'reserved'}
            data = dict(source='synthetic-register', prerequisites={'Z90': review['verdict']},
                        current=number(3), records=[identity, review, turn])
            register_pin = save(root / 'register.json', data)
            with journal(db, create=True) as log:
                log.migrate(data, register_pin)
                head = log.head
            dest, ready, intent, _turn = HistoricalIdentity().fixture()
            ready['oc'] = intent['oc'] = intent['recheck']['oc'] = number(3)
            hashes = {'register.json': register_pin}
            for name, value in (('routes.json', {}), ('destination.json', dest)):
                hashes[name] = save(root / name, value)
            ready_pin = save(root / 'ready.json', ready)
            bindings_pin = save(root / 'checks.json', {})
            metadata = save(root / 'metadata-hashes.json', hashes)
            intent.update(metadata=metadata, ready=ready_pin, inputs=hashes,
                plan='Z91', parent=None, model='synthetic')
            intent_pin = save(root / 'intent.json', intent)
            argv = ['evidence.py', '--db', str(db), '--head', head, '--handoff', str(root),
                    '--intent', str(root / 'intent.json'), '--pin', intent_pin,
                    '--bindings', str(root / 'checks.json'), '--bindings-pin', bindings_pin]
            return temp, root, db, data, register_pin, head, hashes, intent, argv

        def invoke(case):
            _temp, _root, _db, _data, _regpin, head, _hashes, _intent, argv = case
            output = io.StringIO()
            with patch.object(sys, 'argv', argv), \
                    patch.object(evidence, 'Routes', return_value=type('RoutesFixture', (), {
                        'roles': {'identity': 'Z90'}, 'graph': {'Z90': [], 'Z91': ['Z90']},
                        'conditions': {'Z90': 'identity'}})()), \
                    patch.object(evidence, 'now', return_value=datetime(2001, 1, 1, 0, 3, tzinfo=UTC)), \
                    contextlib.redirect_stdout(output):
                evidence.cli(evidence.main)
            return decode(output.getvalue().encode()), head

        base = fixture()
        self.addCleanup(base[0].cleanup)
        result, head = invoke(base)
        self.assertEqual(result['authority'], 'NONE')
        self.assertEqual(result['current'], 'reserved')
        self.assertEqual(result['candidate'], 'unborn')
        from ledger import journal
        with journal(base[2], head=head) as log:
            self.assertEqual(log.head, head)
        original = {p.name: p.read_bytes() for p in base[1].iterdir()
                    if p.is_file() and p.name != 'ledger.sqlite3'}
        for name in ('intent.json', 'metadata-hashes.json', 'register.json', 'routes.json',
                     'destination.json', 'ready.json', 'checks.json'):
            with self.subTest(changed=name):
                path = base[1] / name
                path.write_bytes(original[name] + b' ')
                output = io.StringIO()
                with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(output):
                    invoke(base)
                self.assertIn('HOLD:', str(caught.exception))
                self.assertEqual(output.getvalue(), '')
                path.write_bytes(original[name])
                with journal(base[2], head=head) as log:
                    self.assertEqual(log.head, head)

        # Re-pin swapped file contents with each other's pins; chain mismatch fails.
        for name in ('routes.json', 'destination.json'):
            (base[1] / name).write_bytes(original['destination.json' if name == 'routes.json'
                                                     else 'routes.json'])
        output = io.StringIO()
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(output):
            invoke(base)
        self.assertIn('HOLD:', str(caught.exception))
        self.assertEqual(output.getvalue(), '')
        with journal(base[2], head=head) as log:
            self.assertEqual(log.head, head)
        for name in ('routes.json', 'destination.json'):
            (base[1] / name).write_bytes(original[name])

        # Missing a required file is independently refused before success output.
        (base[1] / 'ready.json').unlink()
        output = io.StringIO()
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(output):
            invoke(base)
        self.assertIn('HOLD:', str(caught.exception))
        self.assertEqual(output.getvalue(), '')
        with journal(base[2], head=head) as log:
            self.assertEqual(log.head, head)
        (base[1] / 'ready.json').write_bytes(original['ready.json'])

        # A fresh metadata pin cannot authorize inputs that differ from intent.inputs.
        hashes = dict(base[6])
        hashes['routes.json'], hashes['destination.json'] = hashes['destination.json'], hashes['routes.json']
        (base[1] / 'metadata-hashes.json').write_bytes(encode(hashes) + b'\n')
        changed_metadata_pin = sha((base[1] / 'metadata-hashes.json').read_bytes())
        intent = dict(base[7], metadata=changed_metadata_pin)
        (base[1] / 'intent.json').write_bytes(encode(intent) + b'\n')
        argv = base[8]
        argv[argv.index('--pin') + 1] = sha((base[1] / 'intent.json').read_bytes())
        output = io.StringIO()
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(output):
            invoke(base)
        self.assertIn('HOLD:', str(caught.exception))
        self.assertEqual(output.getvalue(), '')
        with journal(base[2], head=head) as log:
            self.assertEqual(log.head, head)


class HistoricalBootstrap(unittest.TestCase):
    """Exercise the real bootstrap closure audit with a small ledger-shaped graph."""

    def test_bootstrap_fixtures_are_allowed_source(self):
        control.scan('release/test_control.py', Path(__file__).read_bytes())

    def fixture(self):
        def native(start, end, run):
            return dict(sessionId='synthetic', session_key='synthetic', runId=run,
                        model='writer-model', effort='fixture', start=start, end=end,
                        requestCount=1, history_sha256=sha(run.encode()),
                        response_sha256=sha((run + '-response').encode()), terminalStop='stop',
                        client_sha256=sha((run + '-client').encode()), finalLFomitted=True,
                        costType='unknown')

        def row(i, plan, actor, model, at, parent=None):
            return dict(id=f'OC-{i:03d}', plan=plan, parentOC=parent, actor=actor, utc=at,
                        model=model, effort='fixture', paths=[], scope='bootstrap',
                        base_revision=None)

        records = [row(1, 'work', 'writer', 'writer-model', '2001-01-01T00:00:00Z')]
        records[0]['native'] = native('2001-01-01T00:00:00Z', '2001-01-01T00:01:00Z', 'work')
        review_work = row(2, 'work', 'reviewer', 'review-model', '2001-01-01T00:01:00Z', records[0]['id'])
        review_work['native'] = native('2001-01-01T00:01:00Z', '2001-01-01T00:02:00Z', 'review-work')
        review_work['verdict'] = dict(review=review_work['id'], target=records[0]['id'],
            digest=records[0]['native']['response_sha256'], reviewDigest=review_work['native']['response_sha256'],
            verdict='ACCEPT', appliesTo='work', operatorChecks='synthetic', time='2001-01-01T00:03:00Z')
        records.append(review_work)
        identity = row(3, 'identity', 'writer', 'writer-model', '2001-01-01T00:03:00Z')
        identity['native'] = native('2001-01-01T00:03:00Z', '2001-01-01T00:04:00Z', 'identity')
        records.append(identity)
        review_identity = row(4, 'identity', 'reviewer', 'review-model', '2001-01-01T00:04:00Z', identity['id'])
        review_identity['native'] = native('2001-01-01T00:04:00Z', '2001-01-01T00:05:00Z', 'review-identity')
        review_identity['verdict'] = dict(review=review_identity['id'], target=identity['id'],
            digest=identity['native']['response_sha256'], reviewDigest=review_identity['native']['response_sha256'],
            verdict='ACCEPT', appliesTo='identity', operatorChecks='synthetic', time='2001-01-01T00:06:00Z')
        records.append(review_identity)
        turn = row(5, 'Z90', 'writer', 'writer-model', '2001-01-01T00:07:00Z')
        turn.update(status='reserved', remainingUSD=1, concurrency=1)
        records.append(turn)
        graph = {'work': [], 'identity': ['work'], 'Z90': ['identity']}
        routes = type('RoutesFixture', (), {
            'roles': {'identity': 'identity'}, 'graph': graph, 'conditions': {'identity': 'identity'}})()
        data = {'records': records, 'current': turn['id'], 'prerequisites': {
            'work': review_work['verdict'], 'identity': review_identity['verdict']}}
        intent = {'oc': turn['id'], 'plan': 'Z90', 'parent': None, 'model': 'writer-model',
                  'recorded': '2001-01-01T00:08:00Z'}
        return routes, data, intent

    def reservation_kinds(self, data):
        from ledger import kind

        kinds, records = {}, {}
        for row in data['records']:
            kinds[row['id']] = kind(row, records)
            records[row['id']] = row
        return kinds

    def test_actual_bootstrap_counts_exact_closure_and_accepts_ordering_equality(self):
        routes, data, intent = self.fixture()
        self.assertEqual(evidence.bootstrap(routes, data, intent, self.reservation_kinds(data)), 2)

    def test_parentless_intent_must_match_current_reservation_parent(self):
        # Both parents are completed ledger records. The historical intent
        # still declares a first write with no parent, so neither link may be
        # silently accepted for the current writer.
        for parent_index in (2, 3):
            routes, data, intent = self.fixture()
            turn = data['records'][-1]
            turn['parentOC'] = data['records'][parent_index]['id']
            with self.subTest(parent=turn['parentOC']), self.assertRaises(Hold):
                evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_non_null_intent_and_matching_reservation_parent(self):
        routes, data, intent = self.fixture()
        parent = data['records'][2]['id']
        data['records'][-1]['parentOC'] = parent
        intent['parent'] = parent
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_absent_current_reservation_parent(self):
        routes, data, intent = self.fixture()
        kinds = self.reservation_kinds(data)
        del data['records'][-1]['parentOC']
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, kinds)

    def test_rejects_missing_or_additional_prerequisite(self):
        for edit in ('missing', 'additional'):
            routes, data, intent = self.fixture()
            if edit == 'missing':
                del data['prerequisites']['work']
            else:
                data['prerequisites']['extra'] = data['prerequisites']['work']
            with self.subTest(edit=edit), self.assertRaises(Hold):
                evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_parent_acceptance_after_dependent_work(self):
        routes, data, intent = self.fixture()
        data['prerequisites']['work']['time'] = '2001-01-01T00:04:00Z'
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_accepts_corrected_prerequisite_after_changes_required(self):
        routes, data, intent = self.fixture()
        records = data['records']
        original, first_review, old_identity, old_identity_review, old_turn = records
        first_review['verdict']['verdict'] = 'CHANGES REQUIRED'
        correction = original | {'id': oc(5), 'parentOC': first_review['id'],
                                 'utc': '2001-01-01T00:07:00Z'}
        correction['native'] = correction['native'] | {
            'start': '2001-01-01T00:07:00Z', 'end': '2001-01-01T00:08:00Z', RUN_ID: 'corrected-work'}
        correction_review = first_review | {'id': oc(6), 'parentOC': correction['id'],
                                            'utc': '2001-01-01T00:08:00Z'}
        correction_review['native'] = first_review['native'] | {
            'start': '2001-01-01T00:08:00Z', 'end': '2001-01-01T00:09:00Z', RUN_ID: 'review-correction'}
        correction_review['verdict'] = first_review['verdict'] | {
            'review': correction_review['id'], 'target': correction['id'],
            'digest': correction['native']['response_sha256'],
            'reviewDigest': correction_review['native']['response_sha256'], 'verdict': 'ACCEPT',
            'time': '2001-01-01T00:09:00Z'}
        identity = old_identity | {'id': oc(7), 'utc': '2001-01-01T00:09:00Z'}
        identity['native'] = identity['native'] | {
            'start': '2001-01-01T00:09:00Z', 'end': '2001-01-01T00:10:00Z', RUN_ID: 'identity-corrected'}
        identity_review = old_identity_review | {'id': oc(8), 'parentOC': identity['id'],
                                                 'utc': '2001-01-01T00:10:00Z'}
        identity_review['native'] = identity_review['native'] | {
            'start': '2001-01-01T00:10:00Z', 'end': '2001-01-01T00:11:00Z', RUN_ID: 'review-identity-corrected'}
        identity_review['verdict'] = old_identity_review['verdict'] | {
            'review': identity_review['id'], 'target': identity['id'],
            'digest': identity['native']['response_sha256'],
            'reviewDigest': identity_review['native']['response_sha256'],
            'time': '2001-01-01T00:11:00Z'}
        turn = old_turn | {'id': oc(9), 'utc': '2001-01-01T00:12:00Z'}
        data['records'] = [original, first_review, correction, correction_review,
                           identity, identity_review, turn]
        data['current'] = turn['id']
        data['prerequisites']['work'] = correction_review['verdict']
        data['prerequisites']['identity'] = identity_review['verdict']
        intent['oc'] = turn['id']
        intent['recorded'] = '2001-01-01T00:13:00Z'
        self.assertEqual(evidence.bootstrap(routes, data, intent, self.reservation_kinds(data)), 2)

    def test_rejects_superseded_acceptance(self):
        routes, data, intent = self.fixture()
        old_turn = data['records'][-1]
        review = dict(id=oc(5), plan='work', parentOC=oc(1), actor='reviewer',
                      utc='2001-01-01T00:07:00Z', model='review-model', effort='fixture',
                      paths=[], scope='bootstrap', base_revision=None)
        review['native'] = dict(sessionId='synthetic', session_key='synthetic', **{RUN_ID: 'later-review'},
            model='review-model', effort='fixture', start='2001-01-01T00:07:00Z',
            end='2001-01-01T00:08:00Z', requestCount=1, history_sha256=sha(b'later'),
            response_sha256=sha(b'later-response'), terminalStop='stop', client_sha256=sha(b'later-client'),
            finalLFomitted=True, costType='unknown')
        review['verdict'] = dict(review=review['id'], target=oc(1), digest=data['records'][0]['native']['response_sha256'],
            reviewDigest=review['native']['response_sha256'], verdict='CHANGES REQUIRED', appliesTo='work',
            operatorChecks='synthetic', time='2001-01-01T00:08:00Z')
        turn = old_turn | {'id': oc(6), 'utc': '2001-01-01T00:09:00Z'}
        data['records'][-1:] = [review, turn]
        data['current'] = turn['id']
        intent['oc'] = turn['id']
        intent['recorded'] = '2001-01-01T00:10:00Z'
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_delayed_earlier_review_decision_after_later_acceptance(self):
        for verdict in ('HOLD', 'REJECT', 'CHANGES REQUIRED'):
            routes, data, intent = self.fixture()
            records = data['records']
            original, first_review, identity, identity_review, old_turn = records
            first_review['verdict']['verdict'] = verdict
            # The first review slot's decision arrives last. The later slot
            # has an earlier decision, despite its later reservation position.
            first_review['verdict']['time'] = '2001-01-01T00:06:00+00:00'
            later = dict(id=oc(5), plan='work', parentOC=original['id'], actor='reviewer',
                         utc='2001-01-01T00:02:00Z', model='review-model', effort='fixture',
                         paths=[], scope='bootstrap', base_revision=None)
            later['native'] = dict(sessionId='synthetic', session_key='synthetic', **{RUN_ID: 'later-work-review'},
                model='review-model', effort='fixture', start='2001-01-01T00:02:00Z',
                end='2001-01-01T00:03:00Z', requestCount=1, history_sha256=sha(b'later-work-review'),
                response_sha256=sha(b'later-work-review-response'), terminalStop='stop',
                client_sha256=sha(b'later-work-review-client'), finalLFomitted=True, costType='unknown')
            later['verdict'] = first_review['verdict'] | {
                'review': later['id'], 'target': original['id'],
                'digest': original['native']['response_sha256'],
                'reviewDigest': later['native']['response_sha256'], 'verdict': 'ACCEPT',
                'time': '2001-01-01T00:05:00Z'}
            identity['utc'] = '2001-01-01T00:06:30Z'
            identity['native'] = identity['native'] | {
                'start': '2001-01-01T00:06:30Z', 'end': '2001-01-01T00:07:30Z'}
            identity_review['utc'] = '2001-01-01T00:07:30Z'
            identity_review['native'] = identity_review['native'] | {
                'start': '2001-01-01T00:07:30Z', 'end': '2001-01-01T00:08:30Z'}
            identity_review['verdict']['time'] = '2001-01-01T00:08:45Z'
            turn = old_turn | {'id': oc(6), 'utc': '2001-01-01T00:09:00Z'}
            data['records'] = [original, first_review, later, identity, identity_review, turn]
            data['current'] = turn['id']
            data['prerequisites']['work'] = later['verdict']
            intent['oc'] = turn['id']
            intent['recorded'] = '2001-01-01T00:10:00Z'
            with self.subTest(verdict=verdict), self.assertRaises(Hold):
                evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_shared_reviewer_model(self):
        routes, data, intent = self.fixture()
        data['records'][1]['model'] = 'writer-model'
        data['records'][3]['model'] = 'writer-model'
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))

    def test_rejects_overlapping_native_work(self):
        routes, data, intent = self.fixture()
        data['records'][1]['native']['end'] = '2001-01-01T00:04:00Z'
        data['records'][2]['utc'] = '2001-01-01T00:03:30Z'
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, data, intent, self.reservation_kinds(data))



class Staging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = Repo(self.root)
        url = 'https://github.com/synthetic-example/fixture.git'
        self.repo.git('init', '-b', 'main', '--template=')
        self.repo.git('remote', 'add', 'origin', url)
        self.doc = self.root / 'README.md'
        self.doc.write_bytes(b'synthetic fixture\n')
        self.doc.chmod(0o644)
        self.intent = dict(recorded='2000-01-01T00:00:00Z', parent=None,
                           paths=[self.doc.name], recheck=dict(destination=dict(clone_url=url)))
        self.pin = sha(encode(self.intent))
        self.manifest = self.repo.snapshot(self.intent, self.pin)

    def test_clean_index_exact_bytes_no_secrets(self):
        self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files', '-z'), b'README.md\0')
        staged = self.repo.git('show', ':README.md')
        self.assertEqual(staged, b'synthetic fixture\n')
        self.assertEqual(self.manifest['files'][0]['sha256'], sha(staged))
        scan(self.doc.name, staged)
        # Both the initial staging and a later verification pass succeed when
        # destination configuration remains unchanged.
        self.repo.check(self.intent, self.pin, self.manifest, stage=False)
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)

    def test_source_limit_is_measured_in_utf8_bytes_and_manifest_binds_bytes(self):
        limit = 512 << 10
        exact = b'x' * limit
        self.doc.write_bytes(exact)
        manifest = self.repo.snapshot(self.intent, self.pin)
        row = manifest['files'][0]
        self.assertEqual(row['bytes'], limit)
        self.assertEqual(row['sha256'], sha(exact))

        over = exact + b'x'
        self.doc.write_bytes(over)
        with self.assertRaises(Hold):
            self.repo.snapshot(self.intent, self.pin)

        # The character count fits the limit, but the encoded source does not.
        unicode_source = 'é' * (limit // 2 + 1)
        self.assertLessEqual(len(unicode_source), limit)
        self.assertGreater(len(unicode_source.encode('utf-8')), limit)
        self.doc.write_text(unicode_source, encoding='utf-8')
        with self.assertRaises(Hold):
            self.repo.snapshot(self.intent, self.pin)

    def test_oversized_worktree_refusal_does_not_stage(self):
        self.doc.write_bytes(b'x' * ((512 << 10) + 1))
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files', '-z'), b'')

    def test_oversized_index_blob_is_rejected_after_size_check(self):
        # Keep the checked-out file small and install the large object only in
        # the disposable index, so clean snapshot comparison reaches Repo.blobs.
        large = self.root / 'oversized-source'
        large.write_bytes(b'x' * ((512 << 10) + 1))
        oid = self.repo.git('hash-object', '-w', str(large)).decode().strip()
        large.unlink()
        self.repo.git('update-index', '--add', '--cacheinfo', '100644', oid, 'README.md')
        calls = []
        original = self.repo.git

        def recording_git(*args):
            calls.append(args)
            return original(*args)

        self.repo.git = recording_git
        try:
            with self.assertRaises(Hold):
                self.repo.blobs()
        finally:
            self.repo.git = original
        self.assertIn(('cat-file', '-s', oid), calls)
        self.assertNotIn(('cat-file', 'blob', oid), calls)

    def test_oversized_parent_blob_is_rejected_independently_of_index(self):
        large = self.root / 'oversized-source'
        large.write_bytes(b'x' * ((512 << 10) + 1))
        oid = self.repo.git('hash-object', '-w', str(large)).decode().strip()
        large.unlink()
        self.repo.git('update-index', '--add', '--cacheinfo', '100644', oid, 'README.md')
        tree = self.repo.git('write-tree').decode().strip()
        self.repo.git('read-tree', '--empty')
        self.assertEqual(self.repo.git('ls-files', '-z'), b'')
        calls = []
        original = self.repo.git

        def recording_git(*args):
            calls.append(args)
            return original(*args)

        self.repo.git = recording_git
        try:
            with self.assertRaises(Hold):
                self.repo.blobs(tree)
        finally:
            self.repo.git = original
        self.assertIn(('cat-file', '-s', oid), calls)
        self.assertNotIn(('cat-file', 'blob', oid), calls)

    def test_tainted_blob_hidden_behind_clean_worktree(self):
        clean = self.doc.read_bytes()
        self.doc.write_bytes(b'gh' + b'p_' + b'X' * 36)
        with self.assertRaisesRegex(Hold, 'sensitive'):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files'), b'')
        self.repo.git('add', '--', self.doc.name)
        self.doc.write_bytes(clean)
        with self.assertRaisesRegex(Hold, 'sensitive'):
            self.repo.check(self.intent, self.pin, self.manifest)

    def test_extra_staged_and_unexpected_worktree_path(self):
        extra = self.root / 'extra'
        extra.write_text('sample')
        self.repo.git('add', '--', 'extra')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        with self.assertRaises(Hold):
            self.repo.index(self.manifest)

    def test_destination_drift_stops_staging(self):
        self.repo.git('config', '--add', 'remote.origin.pushurl', 'https://example.invalid/other.git')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertFalse(self.repo.git('ls-files'))

    def test_unborn_destination_drift_after_index_comparison_holds(self):
        calls = []
        original = self.repo.git
        injected = False

        def git(*args):
            nonlocal injected
            calls.append(args)
            result = original(*args)
            if not injected and args[:2] == ('diff', '--cached'):
                injected = True
                self.repo.git = original
                original('config', 'remote.origin.url', 'https://example.invalid/drift.git')
                self.repo.git = git
            return result

        self.repo.git = git
        try:
            with self.assertRaises(Hold):
                self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        finally:
            self.repo.git = original
        self.assertTrue(injected)
        self.assertEqual(self.repo.git('config', '--get', 'remote.origin.url').decode().strip(),
                         'https://example.invalid/drift.git')
        self.assertEqual(self.repo.git('show', ':README.md'), b'synthetic fixture\n')
        self.assertFalse(any(args and args[0] in ('fetch', 'push', 'ls-remote') for args in calls))

    def test_byte_drift_and_signing_setting(self):
        self.doc.write_bytes(b'changed\n')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.repo.git('config', 'commit.gpgsign', 'false')
        with self.assertRaises(Hold):
            self.repo.signing()
        self.repo.git('config', 'commit.gpgsign', 'true')
        self.repo.signing()  # configuration only, no identity, signing or hooks


class Content(unittest.TestCase):
    def test_license_is_protected_successor_metadata(self):
        self.assertEqual(checked_paths(['LICENSE'], successor=True), ['LICENSE'])
        self.assertNotIn('LICENSE', control.CONTROLS)
        with self.assertRaises(Hold):
            checked_paths(['LICENSE'])
        for name in ('license', 'LICENSE.txt', 'LICENSE/other', 'LICENSES', 'LICENSE.key'):
            with self.assertRaises(Hold):
                checked_paths([name], successor=True)

    def test_denied_paths_and_binary(self):
        for name in ('../README.md', ':(glob)*', '.env', 'release/private.py', 'release/prompts.py',
                     'release/data.py', 'release/auth.py', 'release/weights.py', 'release/policies.py',
                     'release/transcripts.py', 'release/engines.py', 'release/cache.py', 'release/keys.py'):
            with self.assertRaises(Hold):
                checked_paths([name])
        with self.assertRaises(Hold):
            scan('README.md', b'\0')
        with self.assertRaises(Hold):
            scan('README.md', b'api_' + b'key=' + b'X' * 32)

    def test_message(self):
        message(b'build(release): add offline checks\n\nSynthetic description.\n')
        for bad in (b'', b'update', b'fix: ', b'feat: title\nbody', b'feat: ' + b'x' * 80):
            with self.assertRaises(Hold):
                message(bad)


class MessageCommands(unittest.TestCase):
    """Run the same synthetic messages through both public message gates."""

    def setUp(self):
        scratch = Path(os.environ['LAB_SCRATCH'])
        self.root = Path(tempfile.mkdtemp(dir=scratch, prefix='message-repo-'))
        self.private = Path(tempfile.mkdtemp(dir=scratch, prefix='message-private-'))
        self.addCleanup(shutil.rmtree, self.root)
        self.addCleanup(shutil.rmtree, self.private)
        self.repo = Repo(self.root)
        url = 'https://github.com/synthetic-example/message-fixture.git'
        self.repo.git('init', '-b', 'main', '--template=')
        self.repo.git('remote', 'add', 'origin', url)
        self.repo.git('config', 'commit.gpgsign', 'true')
        self.doc = self.root / 'README.md'
        self.doc.write_bytes(b'synthetic message fixture\n')
        self.doc.chmod(0o644)
        self.intent = dict(recorded='2000-01-01T00:00:00Z', parent=None,
                           paths=['README.md'], recheck=dict(destination=dict(clone_url=url)))
        self.intent_pin = save(self.private / 'intent.json', self.intent)
        self.manifest = self.repo.snapshot(self.intent, self.intent_pin)
        self.manifest_pin = save(self.private / 'manifest.json', self.manifest)
        self.repo.git('add', '--', 'README.md')

    def run_command(self, operation, path):
        args = ['control.py', operation]
        if operation == 'message':
            args.append(str(path))
        else:
            args.extend(['--intent', str(self.private / 'intent.json'),
                         '--intent-pin', self.intent_pin,
                         '--manifest', str(self.private / 'manifest.json'),
                         '--manifest-pin', self.manifest_pin,
                         '--message-file', str(path)])
        stdout, stderr = io.StringIO(), io.StringIO()
        status = 0
        with patch.object(sys, 'argv', args), patch.object(control, 'Repo', return_value=self.repo), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                control.cli(lambda: control.main(root=self.root))
            except SystemExit as error:
                status = error.code if type(error.code) is int else 1
                if error.code:
                    print(error.code, file=stderr)
        return status, stdout.getvalue(), stderr.getvalue()

    def index_state(self):
        return (self.repo.git('ls-files', '--stage', '-z'),
                self.repo.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'))

    def test_message_and_index_commands_share_validation_and_preserve_repo_state(self):
        # Assemble the forbidden marker at runtime so it is not itself a source
        # literal that resembles the marker the scanner must reject.
        forbidden_body = b'private body ' + b'api' + b'_key=' + b'X' * 32
        exact_limit = b'feat: limit\n\n' + b'x' * ((512 << 10) - len(b'feat: limit\n\n'))
        cases = (
            ('subject at 72 characters', b'feat: ' + b'x' * 66, True, None),
            ('subject over 72 characters', b'feat: ' + b'x' * 67, False, None),
            ('scope and bang syntax', b'feat(core/api)!: break interface\n\nBody.\n', True, None),
            ('scope capitalization', b'feat(Core): invalid scope', False, None),
            ('missing blank separator', b'fix: title\nbody text', False, None),
            ('multiline body', b'docs(readme): update guide\n\nFirst line.\nSecond line.\n', True, None),
            ('malformed UTF-8', b'fix: invalid bytes\n\n' + bytes((0xff,)), False, None),
            ('NUL byte', b'fix: nul\n\nprivate\0body', False, None),
            ('runtime disallowed body marker', b'fix: reject marker\n\n' + forbidden_body, False,
             forbidden_body.decode('ascii')),
            ('source byte limit exact fit', exact_limit, True, None),
            ('source byte limit plus one', exact_limit + b'x', False, None),
        )
        baseline = self.index_state()
        for label, raw, accepted, private_text in cases:
            with self.subTest(case=label):
                message_file = self.private / 'message.txt'
                message_file.write_bytes(raw)
                for operation in ('message', 'index'):
                    status, stdout, stderr = self.run_command(operation, message_file)
                    if accepted:
                        expected = ({'message': 'valid'} if operation == 'message' else
                                    {'paths': 1, 'operation': 'index'})
                        self.assertEqual(status, 0)
                        self.assertEqual(decode(stdout.encode()), expected)
                        self.assertEqual(stderr, '')
                    else:
                        self.assertNotEqual(status, 0)
                        self.assertTrue(stderr.startswith('HOLD:'), stderr)
                        if private_text is not None:
                            self.assertNotIn(private_text, stdout + stderr)
                        if label == 'malformed UTF-8':
                            self.assertEqual(stderr, 'HOLD: invalid input, storage or tool failure\n')
                    self.assertEqual(self.index_state(), baseline)


class PrivateFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='private-files-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.root.chmod(0o700)

    def test_save_and_load_exact_private_bytes(self):
        value = {'z': 'café', 'a': [1, True]}
        path = self.root / 'record.json'
        expected = b'{"a":[1,true],"z":"caf\xc3\xa9"}\n'

        fingerprint = save(path, value)

        self.assertEqual(path.read_bytes(), expected)
        info = path.lstat()
        self.assertTrue(stat.S_ISREG(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)
        self.assertEqual(info.st_nlink, 1)
        self.assertEqual(fingerprint, sha(expected))
        self.assertEqual(decode(path.read_bytes()), value)
        self.assertEqual(load(path, fingerprint), value)

    def test_private_file_limit_is_separate_from_source_blob_limit(self):
        source_limit = 512 << 10
        self.assertGreater(MAX_FILE_BYTES, source_limit)
        raw = b'{"value":"' + b'x' * source_limit + b'"}\n'
        path = self.root / 'large-private.json'
        path.write_bytes(raw)
        self.assertEqual(load(path, sha(raw)), {'value': 'x' * source_limit})

    def test_second_export_keeps_original_bytes(self):
        path = self.root / 'record.json'
        first = {'value': 'original'}
        original = encode(first) + b'\n'
        fingerprint = save(path, first)

        with self.assertRaises(FileExistsError):
            save(path, {'value': 'replacement'})

        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(load(path, fingerprint), first)

    def test_existing_symlink_is_refused_without_touching_target(self):
        target = self.root / 'target.json'
        target.write_bytes(b'keep this\n')
        path = self.root / 'record.json'
        path.symlink_to(target.name)

        with self.assertRaises((Hold, OSError)):
            save(path, {'value': 'no'})

        self.assertEqual(target.read_bytes(), b'keep this\n')
        self.assertTrue(path.is_symlink())

    def test_load_refuses_hard_linked_input(self):
        path = self.root / 'record.json'
        fingerprint = save(path, {'value': 'private'})
        alias = self.root / 'alias.json'
        os.link(path, alias)

        with self.assertRaises(Hold):
            load(alias, fingerprint)

    def test_save_refuses_destination_inside_git_worktree(self):
        worktree = self.root / 'checkout'
        worktree.mkdir()
        subprocess.run(['git', 'init', '--quiet', str(worktree)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        path = worktree / 'record.json'

        with self.assertRaises(Hold):
            save(path, {'value': 'no'})

        self.assertFalse(path.exists())

    def test_save_refuses_group_accessible_parent(self):
        parent = self.root / 'shared'
        parent.mkdir(mode=0o700)
        parent.chmod(0o750)
        path = parent / 'record.json'

        with self.assertRaises(Hold):
            save(path, {'value': 'no'})

        self.assertFalse(path.exists())

    def test_failed_file_sync_returns_no_fingerprint(self):
        import common

        path = self.root / 'uncertain.json'
        with patch.object(common.os, 'fsync', side_effect=OSError('simulated sync failure')):
            with self.assertRaises(OSError):
                save(path, {'value': 'uncertain'})

        # The possibly written file stays inside this disposable fixture for cleanup.
        self.assertTrue(path.exists())


# Unsigned disposable commits. Only verifier success is simulated, for the
# exact synthetic repository and selected object IDs in a fixture-local PATH.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
BASELINE = ['.gitattributes', '.gitignore', 'README.md', *HOOKS] + [
    'release/' + f for f in ('common.py', 'control.py', 'evidence.py', 'ledger.py', 'routes.py',
                             'OPERATIONS.md', 'test_control.py', 'test_ledger.py', 'test_routes.py')]
OLDER = {
    'release/control.py': (b'import subprocess, sys\n'
                           b'if subprocess.check_output(["git", "for-each-ref"]):\n'
                           b'    sys.exit("HOLD: requires unborn main")\n'),
    'release/hooks/pre-commit': b'#!/bin/sh\nset -eu\nexec python3.13 -BEs release/control.py index\n',
    'release/hooks/commit-msg': b'#!/bin/sh\nset -eu\nexec python3.13 -BEs release/control.py message "$1"\n',
}
WIDER = ['grading/rubric.py', 'measurement/tests/test_clock.py', 'openclaw/adapter.py']


def _assert_parents(entries):
    dirs = {entry.rstrip('/') for entry in entries if entry.endswith('/')}
    for entry in entries:
        path = entry.rstrip('/')
        parts = path.split('/')[:-1]
        for i in range(1, len(parts) + 1):
            assert '/'.join(parts[:i]) in dirs, f'missing parent for {entry}'


def _gitignore_entries(lines):
    entries = []
    for line in lines:
        if not line.startswith('!/'):
            continue
        entry = line[2:]
        assert entry and not any(char in entry for char in '*?[]\\'), f'nonliteral entry: {line}'
        entries.append(entry)
    assert len(entries) == len(set(entries)), 'duplicate gitignore exception'
    result = set(entries)
    _assert_parents(result)
    return result


def _export_entries(lines):
    entries = []
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[1] == '-export-ignore':
            entry = fields[0]
            assert entry.startswith('/') and not any(char in entry for char in '*?[]\\'), f'nonliteral entry: {line}'
            entries.append(entry[1:])
    assert len(entries) == len(set(entries)), 'duplicate export exception'
    raw = set(entries)
    result = {entry + '/' if any(other.startswith(entry + '/') for other in raw) else entry
              for entry in raw}
    _assert_parents(result)
    return result


class OfflineGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(tmp.cleanup)
        self.lab = Path(tmp.name)
        self.root = self.lab / 'repo'
        self.root.mkdir()
        self.repo = Repo(self.root)
        self.git = self.repo.git
        self.tools = self.lab / 'bin'
        self.tools.mkdir()
        self.real_git = shutil.which('git')
        env = dict(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL='',
                   GIT_AUTHOR_NAME='Synthetic', GIT_COMMITTER_NAME='Synthetic',
                   GIT_AUTHOR_EMAIL='fixture@example.invalid', GIT_COMMITTER_EMAIL='fixture@example.invalid',
                   # Git prepends its exec directory when invoking hooks. Keep that fixture-local too.
                   GIT_EXEC_PATH=str(self.tools), PATH=str(self.tools) + os.pathsep + os.environ['PATH'],
                   LAB_PARENT_PROOF='', LAB_PARENT_PROOF_PIN='', LAB_MANIFEST_PIN='')
        self.enterContext(patch.dict(os.environ, env))
        self.git('init', '-b', 'main', '--template=')
        url = 'https://github.com/synthetic-example/fixture.git'
        self.git('remote', 'add', 'origin', url)
        self.git('config', 'commit.gpgsign', 'true')
        self.doc = self.root / 'README.md'
        self.msg = self.root / '.git/COMMIT_EDITMSG'
        self.msg.write_text('test: check fixture\n')
        self.ref = self.root / '.git' / BRANCH
        self.source = {p: (SOURCE_ROOT / p).read_bytes() for p in BASELINE}
        self.intent = dict(recorded='2001-01-01T00:00:00Z', parent=None, paths=sorted(BASELINE),
                           recheck=dict(destination=dict(clone_url=url)))

    def write(self, files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if name in HOOKS else 0o644)

    def install(self, pair):
        # The location never changes. Replace complete executable files under exclusive access.
        for name in HOOKS:
            target = self.external / Path(name).name
            tmp = target.with_suffix('.next')
            tmp.write_bytes(pair[name])
            tmp.chmod(0o755)
            os.replace(tmp, target)

    def run_tool(self, args, hold=None):
        p = subprocess.run(args, cwd=self.root, capture_output=True, timeout=20)
        if hold is None:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn(b'HOLD: ' + hold, p.stderr)
        return p.stdout

    def gate(self, op, hold=None):
        return self.run_tool([sys.executable, '-BEs', 'release/control.py', op], hold)

    def hook(self, name, hold=None):
        args = ['git', 'hook', 'run', name]
        if name == 'commit-msg':
            args += ['--', self.msg]
        self.run_tool(args, hold)

    def pins(self):
        self.records = Path(tempfile.mkdtemp(dir=self.lab))
        os.environ.update(LAB_MANIFEST=str(self.records / 'manifest'), LAB_MANIFEST_PIN='',
                          LAB_INTENT=str(self.records / 'intent'))
        self.pin = save(self.records / 'intent', self.intent)
        os.environ['LAB_INTENT_PIN'] = self.pin
        if self.intent['parent']:
            stamp = now()
            tree = self.git('rev-parse', '--verify', self.parent + '^{tree}').decode().strip()
            self.proof = dict(intent=self.pin, parent=self.parent, tree=tree,
                              signer=self.intent['signer'], signature='VERIFIED', verdict='ACCEPT',
                              issued=stamp.isoformat(), expires=(stamp + timedelta(seconds=100)).isoformat())
            self.repo.proof = self.proof
            path = self.records / 'proof'
            os.environ.update(LAB_PARENT_PROOF=str(path), LAB_PARENT_PROOF_PIN=save(path, self.proof))

    def commit(self, *parents):
        tree = self.git('write-tree').decode().strip()
        args = [arg for p in parents for arg in ('-p', p)]
        return self.git('commit-tree', tree, '--no-gpg-sign', *args, '-m',
                        'test: synthetic history').decode().strip()

    def verifier(self, *accepted):
        match = ' || '.join(f'test "$7" = {shlex.quote(p)}' for p in accepted)
        shim = self.tools / 'git'
        shim.write_text('#!/bin/sh\nset -eu\n'
                        'if [ "$#" = 7 ] && [ "$6" = verify-commit ]; then\n'
                        f'  test "$5" = {shlex.quote(str(self.root))}\n'
                        f'  {match} || exit 1\n  exit 0\nfi\n'
                        f'exec {shlex.quote(self.real_git)} "$@"\n')
        shim.chmod(0o755)

    def prepare_parent(self, previous, *, external):
        self.location = 'release/hooks'
        if external:
            self.external = self.lab / 'installed'
            self.external.mkdir()
            self.location = str(self.external)
            self.install(previous)
        self.git('config', 'core.hooksPath', self.location)
        self.write(previous)
        self.git('add', '--', *previous)
        self.parent = self.commit()
        self.ref.write_text(self.parent + '\n')

    def prepare(self, *, external=False, wider=False):
        self.prepare_parent(self.source | OLDER, external=external)
        if external:
            self.hook('pre-commit', b'requires unborn main')
        self.verifier(self.parent)
        changes = {p: self.source[p] for p in OLDER}
        if wider:
            # A reviewed ignore-file delta; no force-add or directory-wide admission.
            rules = (b'!/grading/\n/grading/*\n!/grading/rubric.py\n'
                     b'!/measurement/\n/measurement/*\n!/measurement/tests/\n'
                     b'/measurement/tests/*\n!/measurement/tests/test_clock.py\n'
                     b'!/openclaw/\n/openclaw/*\n!/openclaw/adapter.py\n')
            changes['.gitignore'] = self.source['.gitignore'] + rules
            changes.update({p: b'# example\n' for p in WIDER})
        self.write(changes)
        self.describe(changes)

    def describe(self, changes, paths=None):
        dest = self.intent['recheck']['destination']
        dest.update(id=7, owner=8, full_name='synthetic-example/fixture', private=True,
                    verifiedByNameAndId=True, default_branch='main', intendedFetch=dest['clone_url'],
                    intendedPush=dest['clone_url'])
        self.intent['recheck']['remoteRefs'] = []
        self.intent.update(parent=self.parent, branch=BRANCH, refs={BRANCH: self.parent},
                           hooks=self.location, identity=sha(b'Synthetic <fixture@example.invalid>'),
                           signer=sha(b'fictional signer'),
                           paths=sorted(self.source.keys() | set(changes) if paths is None else paths),
                           changes=sorted(changes))
        self.pins()

    def approved(self):
        manifest = decode(self.gate('manifest'))
        os.environ['LAB_MANIFEST_PIN'] = manifest['sha256']
        self.gate('verify')
        self.gate('stage')
        return decode((self.records / 'manifest').read_bytes())

    def snapshot(self, **changes):
        intent = self.intent | changes
        pin = sha(encode(intent) + b'\n')
        return Repo(self.root, self.proof | {'intent': pin}).snapshot(intent, pin, clean=True)

    def test_unborn_all_files_and_both_hooks(self):
        self.git('config', 'core.hooksPath', 'release/hooks')
        self.write(self.source)
        self.pins()
        manifest = self.approved()
        self.assertIsNone(manifest['parent'])
        self.assertEqual(len(manifest['files']), 14)
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.gate('verify', b'will not mix')
        self.ref.write_bytes(self.git('write-tree'))
        self.hook('pre-commit', b'expected sole')

    def test_successor_destination_drift_after_index_comparison_holds(self):
        """A final local-isolation check catches config changed during index review."""
        self.prepare()
        manifest = self.snapshot()
        expected = encode(manifest['files'])
        drift = (
            ('changed fetch URL', ('config', 'remote.origin.url',
                                   'https://example.invalid/fetch.git')),
            ('separate push URL', ('config', '--add', 'remote.origin.pushurl',
                                   'https://example.invalid/push.git')),
            ('another origin URL', ('config', '--add', 'remote.origin.url',
                                    'https://example.invalid/extra.git')),
            ('extra remote', ('remote', 'add', 'backup',
                              'https://example.invalid/backup.git')),
        )
        for label, mutation in drift:
            with self.subTest(drift=label):
                self.git('reset', '--hard', self.parent)
                self.write({p: self.source[p] for p in self.intent['changes']})
                config_names = self.git('config', '--name-only', '--list').decode().lower().splitlines()
                if 'remote.origin.pushurl' in config_names:
                    self.git('config', '--unset-all', 'remote.origin.pushurl')
                self.git('config', '--replace-all', 'remote.origin.url',
                         self.intent['recheck']['destination']['clone_url'])
                self.git('remote', 'remove', 'backup') if self.git('remote').splitlines() == [b'origin', b'backup'] else None
                seen = []
                original = self.repo.git
                injected = False

                def git(*args):
                    nonlocal injected
                    seen.append(args)
                    result = original(*args)
                    if not injected and args[:2] == ('diff', '--cached'):
                        injected = True
                        self.repo.git = original
                        original(*mutation)
                        self.repo.git = git
                    return result

                self.repo.git = git
                try:
                    with self.assertRaises(Hold):
                        self.repo.check(self.intent, self.pin, manifest, stage=True)
                finally:
                    self.repo.git = original
                self.assertTrue(injected)
                self.assertEqual(encode(self.repo.blobs()), expected)
                if label == 'changed fetch URL':
                    self.assertEqual(self.repo.git('config', '--get', 'remote.origin.url').decode().strip(),
                                     'https://example.invalid/fetch.git')
                if label == 'separate push URL':
                    self.assertEqual(self.repo.git('config', '--get', 'remote.origin.pushurl').decode().strip(),
                                     'https://example.invalid/push.git')
                if label == 'another origin URL':
                    self.assertEqual(self.repo.git('config', '--get-all', 'remote.origin.url').decode().splitlines(),
                                     [self.intent['recheck']['destination']['clone_url'],
                                      'https://example.invalid/extra.git'])
                if label == 'extra remote':
                    self.assertIn(b'backup', self.repo.git('remote'))
                self.assertFalse(any(args and args[0] in ('fetch', 'push', 'ls-remote') for args in seen))

    def prepare_external_hooks(self):
        # Each hook changes by one byte. Only read these fixtures, never run them.
        self.old_pair = {'release/hooks/commit-msg': b'# msg A\n', 'release/hooks/pre-commit': b'# pre A\n'}
        self.new_pair = {'release/hooks/commit-msg': b'# msg B\n', 'release/hooks/pre-commit': b'# pre B\n'}
        self.prepare_parent(self.old_pair, external=True)
        self.verifier(self.parent)
        self.write(self.new_pair)
        self.describe(self.new_pair, paths=HOOKS)
        return self.repo.snapshot(self.intent, self.pin, clean=True)

    def exercise_external_hooks(self, manifest, *, staged):
        expected, other = (self.new_pair, self.old_pair) if staged else (self.old_pair, self.new_pair)
        tree = self.git('write-tree')

        def check():
            if staged:
                self.repo.check(self.intent, self.pin, manifest)
            else:
                self.assertEqual(self.repo.snapshot(self.intent, self.pin, clean=True), manifest)

        def unchanged():
            self.assertEqual(self.git('write-tree'), tree)
            self.assertEqual(self.git('rev-parse', 'HEAD'), (self.parent + '\n').encode())
            self.assertEqual(self.git('config', '--path', '--get', 'core.hooksPath'),
                             (self.location + '\n').encode())

        def accept(mode):
            check()
            unchanged()
            for name, data in expected.items():
                path = self.external / Path(name).name
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual(stat.S_IMODE(path.lstat().st_mode), mode)

        def refuse_then_restore(reason, attempt=check):
            try:
                with self.assertRaisesRegex(Hold, reason):
                    attempt()
                unchanged()
            finally:
                self.install(expected)
            accept(0o755)

        mismatch = 'unreviewed or mixed hooks'
        unsafe = 'inactive or unsafe hook'
        if staged:
            # The complete old installation survived staging, but cannot pass index.
            refuse_then_restore(mismatch)
        # Even an exact copy in the worktree must match the configured location.
        refuse_then_restore('hook location changed',
                            lambda: self.repo.hooks('release/hooks', manifest['files']))
        for name in expected:
            path = self.external / Path(name).name
            with self.subTest(hook=name, case='mixed pair'):
                self.install(expected | {name: other[name]})
                refuse_then_restore(mismatch)
            with self.subTest(hook=name, case='missing'):
                path.unlink()
                refuse_then_restore(unsafe)
            with self.subTest(hook=name, case='inactive'):
                path.chmod(0o644)
                refuse_then_restore(unsafe)
            with self.subTest(hook=name, case='unapproved executable mode'):
                path.chmod(0o775)
                refuse_then_restore(unsafe)
            with self.subTest(hook=name, case='symlink'):
                target = self.lab / path.name
                path.rename(target)
                path.symlink_to(target)
                refuse_then_restore(unsafe)
            with self.subTest(hook=name, case='hard link'):
                (self.lab / (path.name + '.link')).hardlink_to(path)
                refuse_then_restore('unsafe file')
            with self.subTest(hook=name, case='same-length edit'):
                changed = expected[name][:-2] + b'X\n'
                self.install(expected | {name: changed})
                refuse_then_restore(mismatch)
        for name in expected:
            (self.external / Path(name).name).chmod(0o700)
        accept(0o700)

    def test_external_hook_pair_review(self):
        manifest = self.prepare_external_hooks()
        self.assertEqual(self.git('write-tree').decode().strip(), self.proof['tree'])
        self.exercise_external_hooks(manifest, staged=False)
        self.install(self.new_pair)
        self.assertEqual(self.repo.snapshot(self.intent, self.pin, clean=True), manifest)

    def test_external_hook_pair_index(self):
        manifest = self.prepare_external_hooks()
        self.repo.check(self.intent, self.pin, manifest, stage=True)
        self.assertNotEqual(self.git('write-tree').decode().strip(), self.proof['tree'])
        self.exercise_external_hooks(manifest, staged=True)

    def test_external_transition_at_same_path(self):
        self.prepare(external=True)
        self.approved()
        self.gate('index', b'unreviewed or mixed hooks')
        self.install(self.source)
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.assertEqual(self.git('config', '--get', 'core.hooksPath').decode().strip(), self.location)
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), self.parent)

    def test_failed_transition_restores_exact_pair_and_tree(self):
        self.prepare(external=True)
        self.approved()
        try:
            self.install(self.source)
            self.hook('pre-commit')
            self.msg.write_text('invalid\n')
            self.hook('commit-msg', b'Conventional Commit')
        finally:
            self.assertEqual(self.ref.read_text(), self.parent + '\n')
            self.assertEqual(self.git('config', '--get', 'core.hooksPath').decode().strip(), self.location)
            self.install(OLDER)
            self.write(OLDER)
            self.git('add', '--', *OLDER)
        self.assertEqual(self.git('write-tree').decode().strip(), self.proof['tree'])
        for name in HOOKS:
            restored = self.external / Path(name).name
            self.assertEqual(restored.read_bytes(), OLDER[name])
            self.assertTrue(os.access(restored, os.X_OK))
        self.hook('pre-commit', b'requires unborn main')

    def test_each_wider_path_requires_review_and_exact_staging(self):
        self.prepare(wider=True)
        with self.assertRaisesRegex(Hold, 'reviewed'):
            self.snapshot(changes=self.intent['changes'][:-1])
        manifest = self.approved()
        self.assertEqual([r['path'] for r in manifest['files']], self.intent['paths'])
        self.assertEqual(manifest['parent'], self.parent)
        self.hook('pre-commit')
        self.hook('commit-msg')
        extra = self.root / 'grading/other.py'
        extra.write_text('not reviewed')
        self.gate('index', b'tree differs')
        extra.unlink()
        self.git('update-index', '--force-remove', '--', WIDER[0])
        self.hook('commit-msg', b'index differs')

    def test_detached_wrong_missing_extra_divergent_and_pending_refs(self):
        self.prepare()
        head = self.root / '.git/HEAD'
        for raw in (self.parent + '\n', 'ref: refs/heads/other\n'):
            head.write_text(raw)
            with self.assertRaisesRegex(Hold, 'sole'):
                self.snapshot()
        head.write_text('ref: ' + BRANCH + '\n')
        self.ref.unlink()
        with self.assertRaisesRegex(Hold, 'sole'):
            self.snapshot()
        self.ref.write_bytes(self.git('rev-parse', ':README.md'))
        with self.assertRaisesRegex(Hold, 'sole'):
            self.snapshot()
        self.ref.write_text(self.parent + '\n')
        for name in ('refs/heads/topic', 'refs/tags/extra', 'refs/remotes/origin/main',
                     'refs/replace/' + self.parent, 'MERGE_HEAD'):
            p = self.root / '.git' / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_text(self.parent + '\n')
            with self.assertRaisesRegex(Hold, 'sole|pending'):
                self.snapshot()
            p.unlink()

    def test_stale_wrong_unverified_and_untrusted_proofs(self):
        self.prepare()
        for bad in (dict(signer=sha(b'other')), dict(parent='1' * 40), dict(tree='2' * 40),
                    dict(intent=sha(b'elsewhere')), dict(signature='UNKNOWN'), dict(verdict='HOLD'),
                    dict(issued='2002-01-01T00:00:00Z', expires='2002-01-01T00:00:45Z'),
                    dict(expires='2099-01-01T00:00:00Z')):
            with self.assertRaises(Hold):
                Repo(self.root, self.proof | bad).snapshot(self.intent, self.pin)
        with patch.dict(os.environ, LAB_PARENT_PROOF_PIN=sha(b'not trusted')):
            self.gate('manifest', b'external fingerprint')
        with patch.dict(os.environ, LAB_PARENT_PROOF=''):
            self.gate('manifest', b'missing external')
        # Without the simulation, native Git must reject the unsigned commit.
        (self.tools / 'git').unlink()
        self.gate('manifest', b'signed parent verification failed')

    def test_proof_freshness_boundaries(self):
        self.prepare()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        exact = self.proof | {'issued': issued.isoformat(),
                              'expires': (issued + timedelta(seconds=120)).isoformat()}
        with patch.object(control, 'now', return_value=issued):
            control.current(exact)
        with patch.object(control, 'now', return_value=issued + timedelta(seconds=120)):
            with self.assertRaisesRegex(Hold, 'stale parent'):
                control.current(exact)
        overlong = exact | {'expires': (issued + timedelta(seconds=120, microseconds=1)).isoformat()}
        with patch.object(control, 'now', return_value=issued):
            with self.assertRaisesRegex(Hold, 'stale parent'):
                control.current(overlong)

    def test_proof_expiring_during_tree_inspection_holds_before_staging(self):
        self.prepare()
        manifest = self.snapshot()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = issued + timedelta(seconds=120)
        self.proof.update(issued=issued.isoformat(), expires=expires.isoformat())
        self.repo.proof = self.proof
        before = self.repo.git('ls-files', '--stage', '-z')
        # current() runs for successor verification and after the tree walk;
        # the intent timestamp check sits between them.
        with patch.object(control, 'now', side_effect=(issued, issued, expires)):
            with self.assertRaisesRegex(Hold, 'stale parent'):
                self.repo.check(self.intent, self.pin, manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files', '--stage', '-z'), before)

    def test_proof_expiring_during_index_comparison_holds_without_rollback(self):
        self.prepare()
        manifest = self.snapshot()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = issued + timedelta(seconds=120)
        self.proof.update(issued=issued.isoformat(), expires=expires.isoformat())
        self.repo.proof = self.proof
        with patch.object(control, 'now', side_effect=(issued, issued, issued, expires)):
            with self.assertRaisesRegex(Hold, 'stale parent'):
                self.repo.check(self.intent, self.pin, manifest, stage=True)
        self.assertEqual(encode(self.repo.blobs()), encode(manifest['files']))
        # A fresh proof for the same intent and tree allows the identical check.
        fresh = issued + timedelta(seconds=1)
        proof = self.proof | {'issued': fresh.isoformat(),
                              'expires': (fresh + timedelta(seconds=120)).isoformat()}
        self.repo.proof = proof
        with patch.object(control, 'now', return_value=fresh):
            self.repo.check(self.intent, self.pin, manifest)

    def test_identity_destination_branch_hooks_and_verifier_drift(self):
        self.prepare()
        for change in (dict(branch='refs/heads/topic'), dict(refs={}), dict(parent='main'),
                       dict(hooks='elsewhere'), dict(identity=sha(b'other')),
                       dict(recheck=self.intent['recheck'] | {'remoteRefs': [BRANCH]})):
            with self.assertRaises(Hold):
                self.snapshot(**change)
        for key in ('GIT_AUTHOR_EMAIL', 'GIT_COMMITTER_EMAIL'):
            with patch.dict(os.environ, {key: 'other@example.invalid'}), self.assertRaisesRegex(Hold, 'identity'):
                self.snapshot()
        self.git('config', 'remote.origin.pushurl', 'https://example.invalid/other.git')
        with self.assertRaisesRegex(Hold, 'destination'):
            self.snapshot()
        self.git('config', '--unset', 'remote.origin.pushurl')
        self.git('config', 'gpg.program', 'never-run')
        with self.assertRaisesRegex(Hold, 'override'):
            self.snapshot()

    def test_protected_undeclared_and_deleted_parent_files(self):
        self.prepare()
        path = 'release/ledger.py'
        self.write({path: self.source[path] + b'\n'})
        with self.assertRaisesRegex(Hold, 'protected'):
            self.snapshot(changes=sorted(self.intent['changes'] + [path]))
        with self.assertRaisesRegex(Hold, 'reviewed'):
            self.snapshot()
        self.write({path: self.source[path]})
        self.doc.unlink()
        with self.assertRaisesRegex(Hold, 'deleted'):
            self.snapshot(paths=[p for p in self.intent['paths'] if p != self.doc.name])

    def test_worktree_links_modes_and_mixed_index(self):
        self.prepare(wider=True)
        p = self.root / WIDER[0]
        p.chmod(0o755)
        with self.assertRaisesRegex(Hold, 'mode'):
            self.snapshot()
        p.unlink()
        for link in (p.symlink_to, p.hardlink_to):
            link(self.doc)
            with self.assertRaises(Hold):
                self.snapshot()
            p.unlink()
        self.write({WIDER[0]: b'# example\n'})
        self.git('add', '--', WIDER[0])
        with self.assertRaisesRegex(Hold, 'mix'):
            self.snapshot()

    def test_staged_secrets_modes_links_and_same_size_drift(self):
        self.prepare(wider=True)
        self.approved()
        name = WIDER[0]
        path = self.root / name
        clean = path.read_bytes()
        for key in (b'DB_PASSWORD', b'AWS_SECRET_ACCESS_KEY', b'app_api_key', b'prefix_ACCESS_TOKEN'):
            path.write_bytes(key + b'=' + b'X' * 15)
            self.git('add', '--', name)
            path.write_bytes(clean)
            self.hook('pre-commit', b'sensitive')
        path.write_bytes(b'x' * len(clean))
        self.git('add', '--', name)
        path.write_bytes(clean)
        self.hook('commit-msg', b'index differs')
        self.git('add', '--', name)
        self.git('update-index', '--chmod=+x', '--', name)
        self.hook('pre-commit', b'unexpected mode')
        oid = self.git('rev-parse', ':' + name).decode().strip()
        self.git('update-index', '--cacheinfo', '120000', oid, name)
        self.hook('pre-commit', b'symlink')

    def test_gate_does_not_execute_unstaged_or_unapproved_code(self):
        self.prepare()
        self.approved()
        name = 'release/control.py'
        self.write({name: b'raise SystemExit(0)\n'})
        self.hook('pre-commit', b'manifest mismatch')
        self.hook('commit-msg', b'manifest mismatch')
        self.git('add', '--', name)
        self.write({name: self.source[name]})
        self.hook('pre-commit', b'unapproved staged gate')
        self.hook('commit-msg', b'unapproved staged gate')

    def test_manifest_path_length_mode_hash_and_pin(self):
        self.prepare()
        manifest = self.approved()
        for change in (dict(bytes=True), dict(path='different'), dict(mode='100755'), dict(sha256=sha(b'other'))):
            rows = manifest['files'].copy()
            rows[0] = rows[0] | change
            with self.assertRaisesRegex(Hold, 'manifest mismatch'):
                self.repo.check(self.intent, self.pin, manifest | {'files': rows})
        with patch.dict(os.environ, LAB_MANIFEST_PIN=sha(b'other')):
            self.hook('pre-commit', b'unapproved gate')

    def test_literal_names_only_and_no_first_tree_expansion(self):
        for name in WIDER:
            with self.assertRaises(Hold):
                checked_paths([name])
        for name in ('other/tool.py', 'grading/../plot.py', 'openclaw//x', '/measurement/a',
                     'grading/.git/x', 'grading/*.py', 'grading/keys.py', 'grading/a\\b',
                     'openclaw/./x', 'measurement/logs/out.txt', ':(glob)grading/*'):
            with self.assertRaises(Hold):
                checked_paths([name], successor=True)
        for paths in (WIDER[::-1], WIDER * 2, ['grading/A/a.py', 'grading/a/b.py']):
            with self.assertRaises(Hold):
                checked_paths(paths, successor=True)

    def test_successor_cannot_introduce_license(self):
        self.prepare()
        self.write({'LICENSE': b'example terms\n'})
        self.describe([*self.intent['changes'], 'LICENSE'])
        self.gate('manifest', b'protected path')

    def test_archives_include_only_reviewed_source_files(self):
        # Exercise the two independent source allowlists from a source tree
        # that has no Git metadata. Keep directory entries in the comparison:
        # Git needs every parent reopened before a literal child can be listed.
        ignore = (SOURCE_ROOT / '.gitignore').read_text().splitlines()
        attributes = (SOURCE_ROOT / '.gitattributes').read_text().splitlines()
        git_entries = _gitignore_entries(ignore)
        export_entries = _export_entries(attributes)
        self.assertEqual(git_entries, export_entries)
        expected = {entry for entry in git_entries if not entry.endswith('/')}
        self.assertIn('LICENSE', expected)
        self.assertIn('openclaw/skills/device-lab/SKILL.md', expected)
        self.assertIn('openclaw/skills/device-lab/scripts/tune.py', expected)

        # Reject stale, incomplete, duplicated and broad rules without having
        # to alter either production allowlist.
        with self.assertRaises(AssertionError):
            self.assertEqual(git_entries, _export_entries(attributes + ['/stale.txt -export-ignore']))
        with self.assertRaises(AssertionError):
            _assert_parents({e for e in git_entries if e != 'openclaw/skills/device-lab/'})
        with self.assertRaises(AssertionError):
            _gitignore_entries(ignore + ['!/README.md'])
        with self.assertRaises(AssertionError):
            _gitignore_entries(ignore + ['!/openclaw/skills/device-lab/*'])

        files = {name: (SOURCE_ROOT / name).read_bytes() for name in expected}
        # Copy the ignore file into a disposable, metadata-free source tree and
        # ask Git itself whether each synthetic source path is ignored.
        self.write({'.gitignore': ('\n'.join(ignore) + '\n').encode()})
        for name in expected:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            check = subprocess.run(['git', 'check-ignore', '--no-index', name], cwd=self.root,
                                   capture_output=True)
            self.assertNotEqual(check.returncode, 0, name)
        sibling = 'openclaw/skills/device-lab/unlisted-sibling.txt'
        (self.root / sibling).touch()
        check = subprocess.run(['git', 'check-ignore', '--no-index', sibling], cwd=self.root,
                               capture_output=True)
        self.assertEqual(check.returncode, 0, sibling)
        broad = ignore + ['!/openclaw/skills/device-lab/*.txt']
        self.write({'.gitignore': ('\n'.join(broad) + '\n').encode()})
        check = subprocess.run(['git', 'check-ignore', '--no-index', sibling], cwd=self.root,
                               capture_output=True)
        self.assertNotEqual(check.returncode, 0, sibling)
        self.write({'.gitignore': ('\n'.join(ignore) + '\n').encode()})
        self.write(files)
        self.write({'.gitattributes': ('\n'.join(attributes) + '\n').encode()})
        self.git('add', '--', *sorted(expected))
        # Even an accidental tracked addition must stay out of a source ZIP.
        blob = self.git('rev-parse', ':README.md').decode().strip()
        for name in ('private.txt', 'grading/notes.json', 'openclaw/skills/device-lab/.env'):
            self.git('update-index', '--add', '--cacheinfo', '100644', blob, name)
        tree = self.git('write-tree').decode().strip()
        with tarfile.open(fileobj=io.BytesIO(self.git('archive', '--format=tar', tree))) as archive:
            members = [row for row in archive if not row.isdir()]
            self.assertCountEqual([row.name for row in members], expected)
            for row in members:
                self.assertTrue(row.isfile())
                self.assertEqual(archive.extractfile(row).read(), files[row.name], row.name)
        with zipfile.ZipFile(io.BytesIO(self.git('archive', '--format=zip', tree))) as archive:
            members = [row for row in archive.infolist() if not row.is_dir()]
            self.assertCountEqual([row.filename for row in members], expected)
            for row in members:
                self.assertEqual(archive.read(row), files[row.filename], row.filename)

    def test_hidden_extra_and_intent_only_index_entries(self):
        self.prepare(wider=True)
        name = WIDER[0]
        self.write({name: b''})
        self.approved()
        self.git('update-index', '--assume-unchanged', '--', name)
        self.hook('pre-commit', b'hidden')
        self.git('update-index', '--no-assume-unchanged', '--', name)
        oid = self.git('rev-parse', ':' + name).decode().strip()
        extra = 'grading/other.py'
        self.git('update-index', '--add', '--cacheinfo', '100644', oid, extra)
        self.hook('pre-commit', b'index differs')
        self.git('update-index', '--force-remove', '--', extra, name)
        self.git('add', '--intent-to-add', '--', name)
        self.hook('pre-commit', b'staged changes mismatch')

    def test_ref_moves_after_index_comparison(self):
        self.prepare()
        manifest = self.approved()
        ref = self.ref

        class MovingHead(Repo):
            def index(self, expected):
                super().index(expected)
                ref.write_bytes(self.git('rev-parse', ':README.md'))

        with self.assertRaisesRegex(Hold, 'sole'):
            MovingHead(self.root, self.proof).check(self.intent, self.pin, manifest)

    def transition(self, *, wrong_preimage=False):
        self.location = 'release/hooks'
        self.git('config', 'core.hooksPath', self.location)
        self.before = b'p' * (control.OLD_README['bytes'] - 1) + b'\n'
        self.after = b'b' * (control.NEW_README['bytes'] - 1) + b'\n'
        original = {p: b'# initial fixture\n' for p in control.A_PATHS}
        original['README.md'] = b'x' + self.before[1:] if wrong_preimage else self.before
        self.write(self.source | original)
        self.git('add', '--', *BASELINE)
        self.p = self.commit()
        # Substitute only constant pins in a disposable gate. Hooks still load
        # authenticated staged bytes, with no fixture switch in production.
        self.controls = {p: self.source[p] for p in control.A_PATHS}
        gate = 'release/control.py'
        data = self.controls[gate]
        for pin, value in ((control.BASE_COMMIT, self.p),
                           (control.BASE_TREE, self.git('write-tree').decode().strip()),
                           (control.OLD_README['sha256'], sha(self.before)),
                           (control.NEW_README['sha256'], sha(self.after)),
                           (control.A_DELTA, '0' * 64)):
            self.assertEqual(data.count(pin.encode()), 1)
            data = data.replace(pin.encode(), value.encode())
        self.controls[gate] = data
        rows = [dict(path=p, mode='100644', bytes=len(b), sha256=sha(b))
                for p, b in sorted(self.controls.items())]
        self.controls[gate] = data.replace(b'0' * 64, sha(encode(rows)).encode())
        self.write(self.controls)

    def offer(self, parent, changes=('README.md',), paths=None):
        self.parent = parent
        self.git('update-ref', BRANCH, parent)
        self.verifier(parent, self.p)
        self.describe(changes, paths)

    def child(self):
        self.git('add', '--', *control.A_PATHS)
        return self.commit(self.p)

    def test_control_child_then_exact_document_both_hooks(self):
        self.transition()
        self.offer(self.p, control.A_PATHS)
        self.approved()
        self.gate('index')
        self.hook('pre-commit')
        self.hook('commit-msg')
        a = self.commit(self.p)
        self.doc.write_bytes(self.after)
        self.offer(a)
        # Native Git rejects unsigned A; simulating A alone still leaves P unsigned.
        (self.tools / 'git').unlink()
        self.gate('manifest', b'signed parent verification failed')
        self.verifier(a)
        self.gate('manifest', b'signed parent verification failed')
        self.verifier(a, self.p)
        manifest = self.approved()
        self.assertEqual(manifest['parent'], a)
        self.assertEqual(self.git('show', ':README.md'), self.after)
        self.gate('index')
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.msg.write_text('invalid\n')
        self.hook('commit-msg', b'Conventional Commit')
        self.msg.write_text('docs: correct scope\n')
        for name in ('release/common.py', 'release/control.py'):
            clean = (self.root / name).read_bytes()
            self.write({name: b'raise SystemExit(0)\n'})
            self.git('add', '--', name)
            self.write({name: clean})
            self.hook('pre-commit', b'unapproved staged gate')
            self.hook('commit-msg', b'unapproved staged gate')
            self.git('add', '--', name)
        for bad, reason in ((b'x' + self.after[1:], b'index differs'),
                            (b'api_' + b'key=' + b'X' * 24, b'sensitive')):
            self.doc.write_bytes(bad)
            self.git('add', '--', 'README.md')
            self.doc.write_bytes(self.after)
            self.hook('pre-commit', reason)
        self.git('add', '--', 'README.md')
        self.git('update-index', '--chmod=+x', '--', 'README.md')
        self.hook('commit-msg', b'unexpected mode')
        oid = self.git('rev-parse', ':README.md').decode().strip()
        self.git('update-index', '--cacheinfo', '120000', oid, 'README.md')
        self.hook('pre-commit', b'symlink')

    def test_document_bytes_modes_links_deletion_and_rename(self):
        self.transition()
        a = self.child()
        self.offer(a)
        for bad in (b'arbitrary\n', b'x' + self.after[1:], self.after[:-1], self.after + b'\n',
                    self.after[:-1] + b'\r\n', self.before):
            self.doc.write_bytes(bad)
            self.gate('manifest', b'wrong README transition')
        self.doc.write_bytes(self.after)
        self.doc.chmod(0o755)
        self.gate('manifest', b'unexpected mode')
        other = self.lab / 'other'
        self.doc.rename(other)
        other.chmod(0o644)
        for link in (self.doc.symlink_to, self.doc.hardlink_to):
            link(other)
            self.gate('manifest', b'')
            self.doc.unlink()
        paths = self.source.keys() - {'README.md'}
        self.offer(a, paths=paths)
        self.gate('manifest', b'parent file deleted')
        renamed = 'release/README.md'
        self.write({renamed: self.after})
        self.offer(a, [renamed], paths | {renamed})
        self.gate('manifest', b'parent file deleted')

    def test_wrong_document_preimage(self):
        self.transition(wrong_preimage=True)
        self.offer(self.child())
        self.doc.write_bytes(self.after)
        self.gate('manifest', b'wrong README transition')

    def test_mixed_undeclared_and_other_protected_paths(self):
        self.transition()
        self.doc.write_bytes(self.after)
        self.offer(self.p, [*control.A_PATHS, 'README.md'])
        self.gate('manifest', b'protected path')
        a = self.child()
        for name in ('.gitignore', 'release/OPERATIONS.md', 'release/ledger.py', '.gitattributes'):
            clean = (self.root / name).read_bytes()
            self.write({name: clean + b'\n'})
            self.offer(a, [name, 'README.md'])
            self.gate('manifest', b'protected path')
            self.offer(a)
            self.gate('manifest', b'changes differ')
            if name in ('release/ledger.py', '.gitattributes'):
                self.doc.write_bytes(self.before)
                self.offer(a, [name])
                self.gate('manifest', b'protected path')
                self.doc.write_bytes(self.after)
            self.write({name: clean})

    def test_wrong_control_delta_even_with_fresh_parent_proof(self):
        self.transition()
        self.child()
        self.doc.write_bytes(self.after)
        for name in (*control.A_PATHS, '.gitignore', 'release/ledger.py'):
            clean = (self.root / name).read_bytes()
            self.write({name: clean + b'\n'})
            self.git('add', '--', name)
            self.offer(self.commit(self.p))
            self.gate('manifest', b'wrong control content' if name in control.A_PATHS
                      else b'wrong control paths')
            self.write({name: clean})
            self.git('add', '--', name)
        self.write({'release/OPERATIONS.md': b'# initial fixture\n'})
        self.git('add', '--', 'release/OPERATIONS.md')
        self.offer(self.commit(self.p))
        self.gate('manifest', b'wrong control paths')

    def test_wrong_root_merge_intervening_reversal_and_replay(self):
        self.transition()
        intervening = self.commit(self.p)  # unchanged P tree, different commit
        a = self.child()
        self.doc.write_bytes(self.after)
        for wrong in (self.commit(), self.commit(intervening), self.commit(self.p, intervening),
                      self.commit(a)):
            self.offer(wrong)
            self.gate('manifest', b'not the immediate')
        self.offer(a)
        self.approved()
        b = self.commit(a)
        self.git('update-ref', BRANCH, b)
        self.hook('pre-commit', b'expected sole')  # reused A proof
        self.doc.write_bytes(self.before)
        self.offer(b)
        self.gate('manifest', b'wrong README transition')
        self.git('add', '--', 'README.md')
        restored = self.commit(b)
        self.assertEqual(self.git('rev-parse', a + '^{tree}'), self.git('rev-parse', restored + '^{tree}'))
        self.doc.write_bytes(self.after)
        self.offer(restored)
        self.gate('manifest', b'not the immediate')

    def test_ordinary_successor_still_passes_and_ends_eligibility(self):
        self.transition()
        a = self.child()
        name = 'release/OPERATIONS.md'
        self.write({name: self.controls[name] + b'\n'})
        self.offer(a, [name])
        self.approved()
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.offer(self.commit(a))
        self.doc.write_bytes(self.after)
        self.gate('manifest', b'not the immediate')

    def test_isolated_rejects_alternate_layout_without_touching_fixture(self):
        isolation_env = {key: '' for key in (
            'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_OBJECT_DIRECTORY', 'GIT_COMMON_DIR',
            'GIT_NAMESPACE', 'GIT_GRAFT_FILE', 'GIT_SHALLOW_FILE', 'GIT_REPLACE_REF_BASE',
            'GIT_INDEX_FILE')}
        self.enterContext(patch.dict(os.environ))
        for key in isolation_env:
            os.environ.pop(key, None)
        self.prepare()
        index = self.root / '.git/index'
        before_index = index.read_bytes()
        before_worktree = {p: (self.root / p).read_bytes() for p in BASELINE}

        cases = (
            ('environment', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', str(self.lab)),
            ('environment', 'GIT_OBJECT_DIRECTORY', str(self.lab / 'objects')),
            ('environment', 'GIT_COMMON_DIR', str(self.root / '.git')),
            ('environment', 'GIT_NAMESPACE', 'fixture'),
            ('environment', 'GIT_GRAFT_FILE', str(self.lab / 'grafts')),
            ('environment', 'GIT_SHALLOW_FILE', str(self.lab / 'shallow')),
            ('environment', 'GIT_REPLACE_REF_BASE', 'refs/fixture/replace'),
            ('redirected index', 'GIT_INDEX_FILE', str(self.lab / 'index')),
            ('metadata', 'objects/info/alternates', str(self.lab / 'objects')),
            ('metadata', 'commondir', '..'),
            ('metadata', 'shallow', '0' * 40 + '\n'),
            ('config', 'core.sparseCheckout', 'true'),
            ('config', 'url.https://example.invalid/.insteadOf', 'https://github.com/'),
        )

        def assert_unchanged():
            self.assertEqual(index.read_bytes(), before_index)
            self.assertEqual({p: (self.root / p).read_bytes() for p in BASELINE}, before_worktree)

        for kind, name, value in cases:
            with self.subTest(kind=kind, setting=name):
                if kind == 'environment':
                    with patch.dict(os.environ, {name: value}):
                        self.gate('manifest', b'')
                        assert_unchanged()
                elif kind == 'metadata':
                    path = self.root / '.git' / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(value)
                    try:
                        self.gate('manifest', b'')
                        assert_unchanged()
                    finally:
                        path.unlink()
                else:
                    key = name if kind == 'config' else None
                    if kind == 'config':
                        self.git('config', key, value)
                    else:
                        with patch.dict(os.environ, {name: value}):
                            self.gate('manifest', b'')
                            assert_unchanged()
                        continue
                    try:
                        self.gate('manifest', b'')
                        assert_unchanged()
                    finally:
                        self.git('config', '--unset', key)

        # An explicit absolute path is accepted when it names the repository's
        # normal index, and every rejected condition has been removed.
        with patch.dict(os.environ, {'GIT_INDEX_FILE': str(index)}):
            self.gate('manifest')
        assert_unchanged()

    def init_object_format(self, object_format):
        shim = self.tools / 'git'
        if shim.exists() or shim.is_symlink():
            shim.unlink()
        shutil.rmtree(self.root)
        self.root.mkdir()
        os.environ.update(LAB_INTENT='', LAB_INTENT_PIN='', LAB_MANIFEST='',
                          LAB_MANIFEST_PIN='', LAB_PARENT_PROOF='', LAB_PARENT_PROOF_PIN='')
        proc = subprocess.run(
            [self.real_git, '--no-optional-locks', '--no-replace-objects', '--literal-pathspecs',
             '-C', str(self.root), 'init', '-b', 'main', '--template=',
             f'--object-format={object_format}'],
            capture_output=True, text=True,
            env=dict(os.environ, GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1'))
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            lowered = detail.lower()
            if any(marker in lowered for marker in (
                    'unknown option', 'object-format', 'hash algorithm',
                    'unsupported', 'not compiled')):
                self.skipTest(f'Git does not support --object-format={object_format}: {detail}')
            self.fail(f'unexpected git init failure for {object_format}: {detail}')
        self.assertEqual(self.git('rev-parse', '--show-object-format').decode().strip(),
                         object_format)
        url = 'https://github.com/synthetic-example/fixture.git'
        self.git('remote', 'add', 'origin', url)
        self.git('config', 'commit.gpgsign', 'true')
        self.msg.write_text('test: check fixture\n')
        self.intent = dict(recorded='2001-01-01T00:00:00Z', parent=None, paths=sorted(BASELINE),
                           recheck=dict(destination=dict(clone_url=url)))
        self.repo.proof = None
        return 40 if object_format == 'sha1' else 64

    def read_repository_oids(self, commit, expected_len):
        pattern = rf'[0-9a-f]{{{expected_len}}}'
        head = self.git('rev-parse', '--verify', 'HEAD').decode().strip()
        self.assertEqual(head, commit)
        self.assertIsNotNone(re.fullmatch(pattern, commit))
        self.assertEqual(self.git('cat-file', '-t', commit), b'commit\n')

        parent_tree = self.git('rev-parse', '--verify', commit + '^{tree}').decode().strip()
        self.assertIsNotNone(re.fullmatch(pattern, parent_tree))
        self.assertEqual(self.git('cat-file', '-t', parent_tree), b'tree\n')

        staged_tree = self.git('write-tree').decode().strip()
        self.assertIsNotNone(re.fullmatch(pattern, staged_tree))
        self.assertEqual(self.git('cat-file', '-t', staged_tree), b'tree\n')

        parent_blobs = {}
        for raw in self.git('ls-tree', '-rz', '--full-tree', commit).split(b'\0'):
            if not raw:
                continue
            info, path = raw.split(b'\t', 1)
            mode, kind, oid = info.decode().split()
            self.assertEqual(kind, 'blob')
            self.assertIsNotNone(re.fullmatch(pattern, oid))
            self.assertEqual(self.git('cat-file', '-t', oid), b'blob\n')
            parent_blobs[path.decode()] = (mode, oid)

        staged_blobs = {}
        for raw in self.git('ls-files', '--stage', '-v', '-z').split(b'\0'):
            if not raw:
                continue
            info, path = raw.split(b'\t', 1)
            tag, mode, oid, stage = info.decode().split()
            self.assertEqual(tag, 'H')
            self.assertEqual(stage, '0')
            self.assertIsNotNone(re.fullmatch(pattern, oid))
            self.assertEqual(self.git('cat-file', '-t', oid), b'blob\n')
            staged_blobs[path.decode()] = (mode, oid)

        return dict(commit=commit, parent_tree=parent_tree, staged_tree=staged_tree,
                    parent_blobs=parent_blobs, staged_blobs=staged_blobs)

    def assert_ref_and_staged_intact(self, expected_parent, expected_index, expected_staged_bytes):
        self.assertEqual(self.ref.read_text(), expected_parent + '\n')
        self.assertEqual(self.git('rev-parse', '--verify', 'HEAD').decode().strip(),
                         expected_parent)
        self.assertEqual(self.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'),
                         f'{BRANCH} {expected_parent} \n'.encode())
        self.assertEqual(self.git('ls-files', '--stage', '-v', '-z'), expected_index)
        for path, data in expected_staged_bytes.items():
            self.assertEqual(self.git('show', ':' + path), data)

    def exercise_object_format_successor(self, object_format):
        expected_len = self.init_object_format(object_format)
        self.prepare(wider=True)
        self.assertIsNotNone(re.fullmatch(rf'[0-9a-f]{{{expected_len}}}', self.parent))

        candidate_manifest = self.snapshot()
        pre_index = self.git('ls-files', '--stage', '-v', '-z')
        pre_bytes = {p: self.git('show', ':' + p)
                     for p in ('README.md', 'release/control.py', *HOOKS)}

        parent_tree = self.git('rev-parse', '--verify', self.parent + '^{tree}').decode().strip()
        unrelated = self.git('commit-tree', parent_tree, '--no-gpg-sign',
                             '-m', 'test: unrelated synthetic commit').decode().strip()
        self.assertNotEqual(unrelated, self.parent)
        self.assertNotEqual(unrelated, parent_tree)
        self.assertEqual(len(unrelated), expected_len)
        self.assertEqual(self.git('cat-file', '-t', unrelated), b'commit\n')

        def bound_case(parent_id, *, proof_parent=None, proof_tree=None, refs=None):
            bad_intent = self.intent | {
                'parent': parent_id,
                'refs': {BRANCH: parent_id} if refs is None else refs,
            }
            bad_pin = sha(encode(bad_intent) + b'\n')
            bad_proof = self.proof | {
                'intent': bad_pin,
                'parent': parent_id if proof_parent is None else proof_parent,
                'tree': parent_tree if proof_tree is None else proof_tree,
            }
            return bad_intent, bad_pin, bad_proof

        def check_rejected_parent_cases(manifest_for_check, stage, expected_index, expected_bytes):
            def assert_rejected(label, bad_intent, bad_pin, bad_proof, pattern):
                bad_repo = Repo(self.root, bad_proof)
                bad_manifest = manifest_for_check | {
                    'parent': bad_intent['parent'],
                    'intent': bad_pin,
                }
                with self.subTest(format=object_format, stage=stage, case=label):
                    with self.assertRaisesRegex(Hold, pattern):
                        bad_repo.successor(bad_intent, bad_pin)
                    self.assert_ref_and_staged_intact(self.parent, expected_index, expected_bytes)
                    with self.assertRaisesRegex(Hold, pattern):
                        bad_repo.check(bad_intent, bad_pin, bad_manifest, stage=stage)
                    self.assert_ref_and_staged_intact(self.parent, expected_index, expected_bytes)

            opposite = 'a' * (64 if expected_len == 40 else 40)
            cases = [
                ('opposite accepted length', bound_case(opposite), 'expected sole'),
                ('mismatched proof parent',
                 bound_case(self.parent, proof_parent=unrelated), 'parent not approved'),
                ('mismatched proof tree',
                 bound_case(self.parent, proof_tree=unrelated), 'unapproved parent tree'),
                ('mismatched intent refs',
                 bound_case(self.parent, refs={BRANCH: unrelated}), 'unexpected base'),
                ('same-length unrelated commit',
                 bound_case(unrelated), 'expected sole'),
            ]
            for label, case, pattern in cases:
                assert_rejected(label, *case, pattern)

            self.verifier(self.parent, unrelated)
            try:
                assert_rejected('same-length unrelated commit with dual verifier',
                                *bound_case(unrelated), 'expected sole')
            finally:
                self.verifier(self.parent)

            if expected_len == 64:
                prefix40 = self.parent[:40]
                self.assertEqual(
                    self.git('rev-parse', '--verify', prefix40).decode().strip(),
                    self.parent)
                truncated_cases = (
                    ('truncated 63-char long identifier',
                     bound_case(self.parent[:63]), 'unexpected base'),
                    ('truncated 40-char sha256 prefix',
                     bound_case(prefix40), 'expected sole'),
                    ('truncated 39-char identifier',
                     bound_case(self.parent[:39]), 'unexpected base'),
                )
            else:
                truncated_cases = (
                    ('truncated 63-char long identifier',
                     bound_case('a' * 63), 'unexpected base'),
                    ('truncated 39-char identifier',
                     bound_case(self.parent[:39]), 'unexpected base'),
                )
            for label, case, pattern in truncated_cases:
                assert_rejected(label, *case, pattern)

        check_rejected_parent_cases(candidate_manifest, stage=True,
                                    expected_index=pre_index, expected_bytes=pre_bytes)

        base_rows = self.repo.successor(self.intent, self.pin)
        self.assertEqual([row['path'] for row in base_rows], sorted(BASELINE))
        for row in base_rows:
            self.assertEqual(row['mode'], '100755' if row['path'] in HOOKS else '100644')

        manifest = self.approved()
        self.gate('index')
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.repo.check(self.intent, self.pin, manifest, stage=False)

        oids = self.read_repository_oids(self.parent, expected_len)
        self.assertEqual(oids['parent_tree'], self.proof['tree'])
        self.assertNotEqual(oids['staged_tree'], oids['parent_tree'])

        for path in ('README.md', 'release/control.py', 'grading/rubric.py'):
            self.assertEqual(oids['staged_blobs'][path][0], '100644')
        for path in ('README.md', 'release/control.py'):
            self.assertEqual(oids['parent_blobs'][path][0], '100644')
        for path in HOOKS:
            self.assertEqual(oids['staged_blobs'][path][0], '100755')
            self.assertEqual(oids['parent_blobs'][path][0], '100755')

        expected_rows = []
        for path in self.intent['paths']:
            raw = (self.root / path).read_bytes()
            expected_rows.append(dict(
                path=path,
                bytes=len(raw),
                sha256=sha(raw),
                mode='100755' if path in HOOKS else '100644',
            ))
        self.assertEqual(manifest['files'], expected_rows)
        self.assertEqual(sorted(oids['staged_blobs']), self.intent['paths'])
        for row in manifest['files']:
            staged_data = self.git('show', ':' + row['path'])
            self.assertEqual(len(staged_data), row['bytes'])
            self.assertEqual(sha(staged_data), row['sha256'])
            blob_mode, blob_oid = oids['staged_blobs'][row['path']]
            self.assertEqual(blob_mode, row['mode'])
            self.assertNotEqual(blob_oid, row['sha256'])

        post_index = self.git('ls-files', '--stage', '-v', '-z')
        post_bytes = {p: self.git('show', ':' + p)
                      for p in ('README.md', 'release/control.py', WIDER[0], *HOOKS)}
        check_rejected_parent_cases(manifest, stage=False,
                                    expected_index=post_index, expected_bytes=post_bytes)

        ordinary = self.root / WIDER[0]
        executable = self.root / HOOKS[0]
        ordinary.chmod(0o755)
        try:
            with self.assertRaisesRegex(Hold, 'unexpected mode'):
                self.repo.check(self.intent, self.pin, manifest, stage=False)
        finally:
            ordinary.chmod(0o644)

        executable.chmod(0o644)
        try:
            with self.assertRaisesRegex(Hold, 'unexpected mode'):
                self.repo.check(self.intent, self.pin, manifest, stage=False)
        finally:
            executable.chmod(0o755)

        self.git('update-index', '--chmod=+x', '--', WIDER[0])
        try:
            with self.assertRaisesRegex(Hold, 'unexpected mode'):
                self.repo.check(self.intent, self.pin, manifest, stage=False)
        finally:
            self.git('update-index', '--chmod=-x', '--', WIDER[0])

        self.git('update-index', '--chmod=-x', '--', HOOKS[0])
        try:
            with self.assertRaisesRegex(Hold, 'unexpected mode'):
                self.repo.check(self.intent, self.pin, manifest, stage=False)
        finally:
            self.git('update-index', '--chmod=+x', '--', HOOKS[0])

        self.assert_ref_and_staged_intact(self.parent, post_index, post_bytes)
        self.repo.check(self.intent, self.pin, manifest, stage=False)
        return manifest, oids

    def test_successor_sha1_object_format_parent_and_index_checks(self):
        self.exercise_object_format_successor('sha1')

    def test_successor_sha256_object_format_parent_and_index_checks(self):
        self.exercise_object_format_successor('sha256')

    def test_successor_object_format_parity_preserves_manifest_commitments_and_modes(self):
        sha1_manifest, sha1_oids = self.exercise_object_format_successor('sha1')
        sha256_manifest, sha256_oids = self.exercise_object_format_successor('sha256')

        for key in ('commit', 'parent_tree', 'staged_tree'):
            self.assertEqual(len(sha1_oids[key]), 40)
            self.assertEqual(len(sha256_oids[key]), 64)
            self.assertNotEqual(sha1_oids[key], sha256_oids[key])

        self.assertNotEqual(sha1_manifest['parent'], sha256_manifest['parent'])
        self.assertNotEqual(sha1_manifest['intent'], sha256_manifest['intent'])
        self.assertEqual(sha1_manifest['files'], sha256_manifest['files'])
        self.assertEqual(encode(sha1_manifest['files']), encode(sha256_manifest['files']))

        sha1_by_path = {row['path']: row for row in sha1_manifest['files']}
        sha256_by_path = {row['path']: row for row in sha256_manifest['files']}
        for path in ('README.md', 'release/control.py', 'grading/rubric.py'):
            self.assertEqual(sha1_by_path[path]['mode'], '100644')
            self.assertEqual(sha256_by_path[path]['mode'], '100644')
            self.assertEqual(sha1_oids['staged_blobs'][path][0], '100644')
            self.assertEqual(sha256_oids['staged_blobs'][path][0], '100644')
        for path in HOOKS:
            self.assertEqual(sha1_by_path[path]['mode'], '100755')
            self.assertEqual(sha256_by_path[path]['mode'], '100755')
            self.assertEqual(sha1_oids['staged_blobs'][path][0], '100755')
            self.assertEqual(sha256_oids['staged_blobs'][path][0], '100755')

        self.assertEqual(set(sha1_oids['staged_blobs']), set(sha256_oids['staged_blobs']))
        for path in sha1_oids['staged_blobs']:
            sha1_mode, sha1_oid = sha1_oids['staged_blobs'][path]
            sha256_mode, sha256_oid = sha256_oids['staged_blobs'][path]
            self.assertEqual(sha1_mode, sha256_mode)
            self.assertEqual(len(sha1_oid), 40)
            self.assertEqual(len(sha256_oid), 64)
            self.assertNotEqual(sha1_oid, sha256_oid)

        self.assertEqual(set(sha1_oids['parent_blobs']), set(sha256_oids['parent_blobs']))
        for path in sha1_oids['parent_blobs']:
            sha1_mode, sha1_oid = sha1_oids['parent_blobs'][path]
            sha256_mode, sha256_oid = sha256_oids['parent_blobs'][path]
            self.assertEqual(sha1_mode, sha256_mode)
            self.assertEqual(len(sha1_oid), 40)
            self.assertEqual(len(sha256_oid), 64)
            self.assertNotEqual(sha1_oid, sha256_oid)
