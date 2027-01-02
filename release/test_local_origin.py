"""Strict checks for local blank-destination absence evidence."""
import contextlib
import copy
import io
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import evidence
import test_control
from common import Hold, decode, encode, save, sha
from ledger import journal, number


class LocalOriginIdentityChecks(unittest.TestCase):
    def setUp(self):
        self.helper = test_control.HistoricalIdentity()

    def audit(self, fixture):
        self.helper.audit(fixture)

    def assert_generic_hold(self, fixture, *sentinels):
        with self.assertRaises(Hold) as caught:
            self.audit(fixture)
        message = str(caught.exception)
        self.assertEqual(message, 'invalid evidence')
        for sentinel in sentinels:
            self.assertNotIn(sentinel, message)

    def test_accepts_existing_synthetic_fixture(self):
        self.audit(self.helper.fixture())

    def test_accepts_distinct_absent_gitdir_markers(self):
        for value in (
            '/synthetic/absent/gitdir',
            '/other/absent/gitdir',
            'absent',
            'absent/gitdir',
        ):
            fixture = self.helper.fixture()
            fixture[0]['local']['gitdir'] = value
            with self.subTest(gitdir=value):
                self.audit(fixture)

    def test_rejects_ambiguous_negated_embedded_or_conflicting_remote_resolution(self):
        sentinel = 'private-origin-sentinel'
        cases = (
            ('trailing origin report',
             f'No local origin; found https://example.invalid/{sentinel}.git'),
            ('comma origin report',
             f'No local origin, origin points to https://example.invalid/{sentinel}.git'),
            ('period suffix', 'No local origin.'),
            ('extra phrase', f'No local origin found ({sentinel})'),
            ('negated prefix', f'Not: No local origin ({sentinel})'),
            ('negated word', 'Not No local origin'),
            ('never negated', f'Never No local origin {sentinel}'),
            ('embedded prefix', f'Previous check: No local origin ({sentinel})'),
            ('query suffix', f'No local origin?{sentinel}'),
            ('fragment suffix', f'No local origin#{sentinel}'),
            ('leading whitespace', ' No local origin'),
            ('trailing whitespace', 'No local origin '),
            ('lowercase', 'no local origin'),
            ('wrong wording', f'No origin ({sentinel})'),
            ('sentinel only', sentinel),
            ('empty', ''),
            ('whitespace only', '   '),
            ('nonprintable', f'No local origin\x00{sentinel}'),
            ('list', ['No local origin']),
            ('dict', {'No local origin': True}),
            ('none', None),
            ('bool', True),
        )
        for label, value in cases:
            fixture = self.helper.fixture()
            fixture[0]['local']['remoteResolution'] = copy.deepcopy(value)
            with self.subTest(case=label):
                self.assert_generic_hold(fixture, sentinel)

    def test_rejects_missing_remote_resolution(self):
        fixture = self.helper.fixture()
        del fixture[0]['local']['remoteResolution']
        self.assert_generic_hold(fixture, 'remoteResolution')

    def test_rejects_embedded_negated_or_conflicting_gitdir_claims(self):
        sentinel = 'private-gitdir-sentinel'
        cases = (
            ('nonabsent word', f'/synthetic/nonabsent/{sentinel}'),
            ('absentminded word', f'/synthetic/absentminded/{sentinel}'),
            ('unabsent word', f'/synthetic/unabsent/{sentinel}'),
            ('absentia word', f'/synthetic/absentia/{sentinel}'),
            ('hyphen embedded', f'/synthetic/absent-{sentinel}/gitdir'),
            ('underscore embedded', f'/synthetic/{sentinel}_absent/gitdir'),
            ('negated segment before', f'/synthetic/not/absent/{sentinel}'),
            ('negated segment no', f'/synthetic/no/absent/{sentinel}'),
            ('negated segment false', f'/synthetic/false/absent/{sentinel}'),
            ('negated segment after', f'/synthetic/absent/not/{sentinel}'),
            ('negated phrase', 'not absent'),
            ('conflicting present', f'/synthetic/absent/present/{sentinel}'),
            ('conflicting exists', f'/synthetic/absent/exists/{sentinel}'),
            ('conflicting found', f'/synthetic/absent/found/{sentinel}'),
            ('conflicting glued', f'/synthetic/absent/{sentinel}_exists'),
            ('semicolon suffix', f'/synthetic/absent/gitdir;{sentinel}'),
            ('comma suffix', f'/synthetic/absent/gitdir,{sentinel}'),
            ('query suffix', f'/synthetic/absent/gitdir?{sentinel}'),
            ('fragment suffix', f'/synthetic/absent/gitdir#{sentinel}'),
            ('embedded space', f'/synthetic/absent/gitdir {sentinel}'),
            ('leading space', ' /synthetic/absent/gitdir'),
            ('trailing space', '/synthetic/absent/gitdir '),
            ('double slash', '/synthetic/absent//gitdir'),
            ('trailing slash', '/synthetic/absent/gitdir/'),
            ('backslash path', r'\synthetic\absent\gitdir'),
            ('missing marker', f'/synthetic/{sentinel}'),
            ('empty', ''),
            ('whitespace only', '   '),
            ('nonprintable', f'/synthetic/absent/{sentinel}\x1f'),
            ('list', ['absent']),
            ('dict', {'absent': True}),
            ('none', None),
            ('bool', False),
        )
        for label, value in cases:
            fixture = self.helper.fixture()
            fixture[0]['local']['gitdir'] = copy.deepcopy(value)
            with self.subTest(case=label):
                self.assert_generic_hold(fixture, sentinel)

    def test_rejects_missing_gitdir(self):
        fixture = self.helper.fixture()
        del fixture[0]['local']['gitdir']
        self.assert_generic_hold(fixture, 'gitdir')


class LocalOriginOfflineAuditCLI(unittest.TestCase):
    def build_handoff(self, dest):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='local-origin-')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        db = root / 'ledger.sqlite3'

        def row(i, plan, actor, model, at, parent=None):
            return dict(id=number(i), plan=plan, parentOC=parent, actor=actor, utc=at,
                        model=model, effort='fixture',
                        prompt_sha256=sha((str(i) + ':p').encode()),
                        source_sha256=sha((str(i) + ':s').encode()),
                        scope='bootstrap', lease='none', base_revision=None, paths=[],
                        seconds=10, concurrency=1, remainingUSD=1,
                        privateReference='private-fixture-' + str(i))

        native = dict(sessionId='synthetic', session_key='synthetic', runId='identity-run',
                      model='synthetic', effort='fixture', start='1999-01-01T00:00:00Z',
                      end='1999-01-01T00:01:00Z', requestCount=1,
                      history_sha256=sha(b'history'), response_sha256=sha(b'response'),
                      terminalStop='stop', client_sha256=sha(b'client'),
                      finalLFomitted=True, costType='unknown')
        identity_row = row(1, 'Z90', 'writer', 'synthetic', '1999-01-01T00:00:00Z') | {
            'native': native, 'reportedUSD': None, 'tools': 0}
        review_native = native | {
            'runId': 'review-run', 'start': '1999-01-01T00:01:00Z',
            'end': '1999-01-01T00:02:00Z', 'model': 'reviewer-model',
            'response_sha256': sha(b'review-response')}
        review = row(2, 'Z90', 'reviewer', 'reviewer-model', '1999-01-01T00:01:00Z',
                     identity_row['id']) | {'native': review_native, 'reportedUSD': None, 'tools': 0}
        review['verdict'] = dict(review=review['id'], target=identity_row['id'],
                                 digest=native['response_sha256'],
                                 reviewDigest=review_native['response_sha256'],
                                 verdict='ACCEPT', appliesTo='Z90',
                                 operatorChecks='synthetic', time='1999-01-01T00:03:00Z')
        turn = row(3, 'Z91', 'writer', 'synthetic', '2000-01-01T00:01:30Z') | {
            'status': 'reserved'}
        data = dict(source='synthetic-register', prerequisites={'Z90': review['verdict']},
                    current=number(3), records=[identity_row, review, turn])
        register_pin = save(root / 'register.json', data)
        with journal(db, create=True) as log:
            log.migrate(data, register_pin)
            head = log.head

        _base_dest, ready, intent, _turn = test_control.HistoricalIdentity().fixture()
        ready['oc'] = intent['oc'] = intent['recheck']['oc'] = number(3)
        hashes = {
            'register.json': register_pin,
            'routes.json': save(root / 'routes.json', {}),
            'destination.json': save(root / 'destination.json', dest),
        }
        ready_pin = save(root / 'ready.json', ready)
        bindings_pin = save(root / 'checks.json', {})
        metadata_pin = save(root / 'metadata-hashes.json', hashes)
        intent.update(metadata=metadata_pin, ready=ready_pin, inputs=hashes,
                      plan='Z91', parent=None, model='synthetic')
        intent_pin = save(root / 'intent.json', intent)
        argv = ['evidence.py', '--db', str(db), '--head', head, '--handoff', str(root),
                '--intent', str(root / 'intent.json'), '--pin', intent_pin,
                '--bindings', str(root / 'checks.json'), '--bindings-pin', bindings_pin]
        return db, head, argv

    def run_cli(self, argv):
        output = io.StringIO()
        routes = type('RoutesFixture', (), {
            'roles': {'identity': 'Z90'},
            'graph': {'Z90': [], 'Z91': ['Z90']},
            'conditions': {'Z90': 'identity'},
        })()
        with (patch.object(sys, 'argv', argv),
              patch.object(evidence, 'Routes', return_value=routes),
              patch.object(evidence, 'now', return_value=datetime(2001, 1, 1, 0, 3, tzinfo=UTC)),
              contextlib.redirect_stdout(output)):
            evidence.cli(evidence.main)
        return decode(output.getvalue().encode())

    def test_offline_audit_accepts_valid_local_origin_evidence(self):
        dest, _ready, _intent, _turn = test_control.HistoricalIdentity().fixture()
        db, head, argv = self.build_handoff(dest)
        result = self.run_cli(argv)
        self.assertEqual(result['authority'], 'NONE')
        self.assertEqual(result['current'], 'reserved')
        self.assertEqual(result['candidate'], 'unborn')
        with journal(db, head=head) as log:
            self.assertEqual(log.head, head)

    def test_offline_audit_holds_without_echoing_local_sentinels(self):
        cases = (
            ('conflicting remote', 'remoteResolution',
             'No local origin; remote is https://example.invalid/private-origin-sentinel.git',
             'private-origin-sentinel'),
            ('negated remote', 'remoteResolution',
             'Not No local origin (private-origin-sentinel)',
             'private-origin-sentinel'),
            ('embedded gitdir', 'gitdir',
             '/synthetic/nonabsent/private-gitdir-sentinel',
             'private-gitdir-sentinel'),
            ('negated gitdir', 'gitdir',
             '/synthetic/not/absent/private-gitdir-sentinel',
             'private-gitdir-sentinel'),
            ('conflicting gitdir', 'gitdir',
             '/synthetic/absent/present/private-gitdir-sentinel',
             'private-gitdir-sentinel'),
        )
        for label, field, value, sentinel in cases:
            with self.subTest(case=label):
                dest, _ready, _intent, _turn = test_control.HistoricalIdentity().fixture()
                dest['local'][field] = value
                db, head, argv = self.build_handoff(dest)
                output = io.StringIO()
                with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(output):
                    self.run_cli(argv)
                self.assertEqual(str(caught.exception), 'HOLD: invalid evidence')
                self.assertNotIn(sentinel, str(caught.exception))
                self.assertEqual(output.getvalue(), '')
                with journal(db, head=head) as log:
                    self.assertEqual(log.head, head)


if __name__ == '__main__':
    unittest.main()
