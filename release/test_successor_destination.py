"""Offline unit tests for signed-parent destination name checks in Repo.successor."""
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

import control
from common import Hold, sha
from control import BRANCH, Repo

PARENT = 'a' * 40
TREE = 'b' * 40
PIN = 'c' * 64
SIGNER = 'd' * 64
IDENTITY_BYTES = b'Synthetic Author <author@example.invalid>'
IDENTITY_SHA = sha(IDENTITY_BYTES)
RECORDED = '2000-01-01T00:00:00Z'
ISSUED = '2000-01-01T00:00:10Z'
EXPIRES = '2000-01-01T00:02:00Z'
NOW = datetime(2000, 1, 1, 0, 1, tzinfo=UTC)


def make_intent(full_name='synthetic-example/fixture'):
    url = 'https://github.com/' + full_name + '.git' if type(full_name) is str else full_name
    destination = dict(
        id=101,
        owner=202,
        full_name=full_name,
        private=True,
        verifiedByNameAndId=True,
        default_branch='main',
        clone_url=url,
        intendedFetch=url,
        intendedPush=url,
    )
    intent = dict(
        recorded=RECORDED,
        parent=PARENT,
        paths=['README.md'],
        changes=['release/control.py'],
        branch=BRANCH,
        refs={BRANCH: PARENT},
        identity=IDENTITY_SHA,
        signer=SIGNER,
        hooks='release/hooks',
        recheck=dict(destination=destination, remoteRefs=[]),
    )
    proof = dict(
        intent=PIN,
        parent=PARENT,
        tree=TREE,
        signer=SIGNER,
        signature='VERIFIED',
        verdict='ACCEPT',
        issued=ISSUED,
        expires=EXPIRES,
    )
    return intent, proof


class SuccessorDestinationValidation(unittest.TestCase):
    def make_repo(self, proof):
        return Repo('/synthetic/nonexistent-repo', proof)

    def test_valid_destination_reaches_existing_verification_steps(self):
        intent, proof = make_intent('synthetic-example/fixture')
        repo = self.make_repo(proof)
        calls = []
        expected_url = 'https://github.com/synthetic-example/fixture.git'
        expected_blobs = [{'path': 'README.md', 'bytes': 1, 'sha256': '0' * 64, 'mode': '100644'}]

        def fake_git(*args):
            calls.append(('git', args))
            if args == ('var', 'GIT_AUTHOR_IDENT') or args == ('var', 'GIT_COMMITTER_IDENT'):
                return IDENTITY_BYTES + b' 946684800 +0000\n'
            if args == ('config', '--local', '--includes', '--name-only', '--list'):
                return b'core.repositoryformatversion\n'
            if args == ('verify-commit', PARENT):
                return b''
            if args == ('rev-parse', '--verify', PARENT + '^{tree}'):
                return (TREE + '\n').encode()
            raise AssertionError(f'unexpected git call: {args!r}')

        with (patch.object(control, 'now', return_value=NOW),
              patch.object(repo, 'isolated', side_effect=lambda u, p: calls.append(('isolated', (u, p)))),
              patch.object(repo, 'signing', side_effect=lambda: calls.append(('signing', ()))),
              patch.object(repo, 'git', side_effect=fake_git),
              patch.object(repo, 'blobs', side_effect=lambda p: (calls.append(('blobs', (p,))), expected_blobs)[1])):
            result = repo.successor(intent, PIN)

        self.assertEqual(result, expected_blobs)
        self.assertEqual(calls, [
            ('isolated', (expected_url, PARENT)),
            ('signing', ()),
            ('git', ('var', 'GIT_AUTHOR_IDENT')),
            ('git', ('var', 'GIT_COMMITTER_IDENT')),
            ('git', ('config', '--local', '--includes', '--name-only', '--list')),
            ('git', ('verify-commit', PARENT)),
            ('git', ('rev-parse', '--verify', PARENT + '^{tree}')),
            ('blobs', (PARENT,)),
        ])

    def test_malformed_full_name_holds_without_git_or_echo(self):
        malformed = (
            None, 7, True, b'synthetic-example/fixture', [], {},
            '', '   ', '/',
            'fixture', 'synthetic-example/', '/fixture', 'synthetic-example//fixture',
            'synthetic-example/fixture/extra',
            './fixture', '../fixture', 'synthetic-example/.', 'synthetic-example/..',
            './.', '../..',
            'synthetic\\example/fixture', 'synthetic-example\\fixture',
            'synthetic-example/fixture?query', 'synthetic-example/fixture#fragment',
            'synthetic-example?a=1/fixture', 'synthetic-example#frag/fixture',
            ' synthetic-example/fixture', 'synthetic-example/fixture ',
            'synthetic-example /fixture', 'synthetic-example/ fixture',
            'synthetic-example/fix\nture', 'synthetic-example/fix\tture',
            'synthetic-example/fix\x00ture', 'synthetic\rexample/fixture',
        )
        for full_name in malformed:
            intent, proof = make_intent(full_name)
            repo = self.make_repo(proof)
            with self.subTest(full_name_type=type(full_name).__name__, full_name=repr(full_name)):
                with (patch.object(control, 'now', return_value=NOW),
                      patch.object(repo, 'isolated', side_effect=AssertionError('isolated called')),
                      patch.object(repo, 'signing', side_effect=AssertionError('signing called')),
                      patch.object(repo, 'git', side_effect=AssertionError('git called')),
                      patch.object(repo, 'blobs', side_effect=AssertionError('blobs called')),
                      self.assertRaises(Hold) as caught):
                    repo.successor(intent, PIN)
                self.assertEqual(str(caught.exception), 'unverified destination')

    def test_malformed_full_name_hold_does_not_echo_input(self):
        sentinel = 'synthetic-secret-token?query#fragment'
        intent, proof = make_intent('synthetic-example/' + sentinel)
        repo = self.make_repo(proof)
        with (patch.object(control, 'now', return_value=NOW),
              patch.object(repo, 'git', side_effect=AssertionError('git called')),
              self.assertRaises(Hold) as caught):
            repo.successor(intent, PIN)
        self.assertEqual(str(caught.exception), 'unverified destination')
        self.assertNotIn(sentinel, str(caught.exception))

    def test_owner_and_repo_id_checks_preserved(self):
        for field in ('id', 'owner'):
            for bad in (0, -1, True, '101', None):
                intent, proof = make_intent('synthetic-example/fixture')
                intent['recheck']['destination'][field] = bad
                repo = self.make_repo(proof)
                with (self.subTest(field=field, value=repr(bad)),
                      patch.object(control, 'now', return_value=NOW),
                      patch.object(repo, 'git', side_effect=AssertionError('git called')),
                      self.assertRaises(Hold) as caught):
                    repo.successor(intent, PIN)
                self.assertEqual(str(caught.exception), 'unverified destination')

    def test_url_equality_checks_preserved(self):
        for field in ('clone_url', 'intendedFetch', 'intendedPush'):
            intent, proof = make_intent('synthetic-example/fixture')
            intent['recheck']['destination'][field] = 'https://github.com/synthetic-example/other.git'
            repo = self.make_repo(proof)
            with (self.subTest(field=field),
                  patch.object(control, 'now', return_value=NOW),
                  patch.object(repo, 'git', side_effect=AssertionError('git called')),
                  self.assertRaises(Hold) as caught):
                repo.successor(intent, PIN)
            self.assertEqual(str(caught.exception), 'unverified destination')


if __name__ == '__main__':
    unittest.main()
