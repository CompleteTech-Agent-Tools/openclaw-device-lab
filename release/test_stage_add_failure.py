"""Failure and reconciliation tests for git add inside Repo.check(stage=True).

All Git operations stay inside disposable OfflineGate repositories under
LAB_SCRATCH with synthetic identities and simulated parent verification.
"""
import os
import shlex
import stat
import subprocess
import sys
import unittest
from pathlib import Path

import test_control
from common import Hold, decode
from control import Repo

SENTINEL = b'SENTINEL_PRIVATE_ADD_DETAIL'
FORBIDDEN_OPS = frozenset({
    'reset', 'restore', 'rm', 'checkout', 'update-index',
    'clean', 'commit', 'push', 'fetch', 'ls-remote',
})
PENDING_MARKERS = (
    'MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'REBASE_HEAD', 'AUTO_MERGE',
    'BISECT_START', 'rebase-apply', 'rebase-merge', 'sequencer', 'index.lock', 'HEAD.lock',
)


class StageAddFailure(unittest.TestCase):
    def setUp(self):
        self.fixture = test_control.OfflineGate('test_unborn_all_files_and_both_hooks')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.prepare(wider=True)

        manifest_summary = decode(self.fixture.gate('manifest'))
        os.environ['LAB_MANIFEST_PIN'] = manifest_summary['sha256']
        self.manifest = decode((self.fixture.records / 'manifest').read_bytes())
        self.changes = list(self.fixture.intent['changes'])
        self.assertGreaterEqual(len(self.changes), 3)

        self.log_path = self.fixture.lab / 'git-calls.log'

        self.initial_worktree = self.worktree_state()
        self.initial_refs = self.refs_state()
        self.initial_index = self.index_bytes()
        self.base_blobs = self.fixture.repo.blobs()

    def install_git_shim(self, mode, *, subset=()):
        q_log = shlex.quote(str(self.log_path))
        q_root = shlex.quote(str(self.fixture.root))
        q_parent = shlex.quote(self.fixture.parent)
        q_real = shlex.quote(self.fixture.real_git)
        q_sentinel = shlex.quote(SENTINEL.decode('utf-8'))
        q_subset = ' '.join(shlex.quote(p) for p in subset)

        if mode == 'before':
            add_body = (
                f'  printf "%s\\n" {q_sentinel} >&2\n'
                '  exit 1\n'
            )
        elif mode == 'partial':
            add_body = (
                f'  {q_real} "$1" "$2" "$3" "$4" "$5" add -- {q_subset}\n'
                f'  printf "%s\\n" {q_sentinel} >&2\n'
                '  exit 1\n'
            )
        elif mode == 'full':
            add_body = (
                f'  {q_real} "$@"\n'
                f'  printf "%s\\n" {q_sentinel} >&2\n'
                '  exit 1\n'
            )
        elif mode == 'pass':
            add_body = f'  exec {q_real} "$@"\n'
        else:
            raise ValueError(f'unknown mode: {mode}')

        shim = self.fixture.tools / 'git'
        shim.write_text(
            '#!/bin/sh\nset -eu\n'
            f'if [ "$#" -ge 6 ] && [ "$4" = -C ]; then\n'
            f'  printf "%s\\n" "$6" >> {q_log}\n'
            'fi\n'
            'if [ "$#" = 7 ] && [ "$6" = verify-commit ]; then\n'
            f'  test "$5" = {q_root} && test "$7" = {q_parent} || exit 1\n'
            '  exit 0\n'
            'fi\n'
            'if [ "$#" -ge 7 ] && [ "$1" = --no-optional-locks ] && '
            '[ "$2" = --no-replace-objects ] && [ "$3" = --literal-pathspecs ] && '
            f'[ "$4" = -C ] && [ "$5" = {q_root} ] && [ "$6" = add ] && [ "$7" = -- ]; then\n'
            + add_body +
            'fi\n'
            f'exec {q_real} "$@"\n',
            encoding='utf-8',
        )
        shim.chmod(0o755)
        self.clear_calls()

    def clear_calls(self):
        self.log_path.unlink(missing_ok=True)

    def read_calls(self):
        if not self.log_path.exists():
            return []
        return [line for line in self.log_path.read_text(encoding='utf-8').splitlines() if line]

    def logged_subcommands(self, calls):
        return calls

    def worktree_state(self):
        state = {}
        for folder, subdirs, files in os.walk(self.fixture.root):
            if Path(folder) == self.fixture.root and '.git' in subdirs:
                subdirs.remove('.git')
            for name in files:
                path = Path(folder, name)
                rel = str(path.relative_to(self.fixture.root))
                state[rel] = (path.read_bytes(), stat.S_IMODE(path.lstat().st_mode))
        return state

    def refs_state(self):
        return (
            (self.fixture.root / '.git/HEAD').read_bytes(),
            self.fixture.git('symbolic-ref', '--no-recurse', 'HEAD'),
            self.fixture.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'),
            self.fixture.git('rev-parse', '--verify', 'HEAD'),
        )

    def index_bytes(self):
        return (self.fixture.root / '.git/index').read_bytes()

    def staged_paths(self):
        raw = self.fixture.git(
            'diff', '--cached', '--ita-invisible-in-index', '--no-renames',
            '--no-ext-diff', '--no-textconv', '--name-only', '-z',
            self.fixture.parent, '--',
        )
        return [item.decode('utf-8') for item in raw.split(b'\0') if item]

    def assert_no_pending_locks(self):
        for marker in PENDING_MARKERS:
            self.assertFalse(os.path.lexists(self.fixture.root / '.git' / marker), marker)

    def assert_worktree_and_refs_unchanged(self):
        self.assertEqual(self.worktree_state(), self.initial_worktree)
        self.assertEqual(self.refs_state(), self.initial_refs)
        self.assert_no_pending_locks()

    def assert_no_retry_or_reset(self, calls, expected_adds):
        subcommands = self.logged_subcommands(calls)
        self.assertEqual(subcommands.count('add'), expected_adds, subcommands)
        self.assertEqual(FORBIDDEN_OPS.intersection(subcommands), set(), subcommands)

    def run_gate(self, op):
        return subprocess.run(
            [sys.executable, '-BEs', 'release/control.py', op],
            cwd=self.fixture.root,
            capture_output=True,
            timeout=20,
        )

    def assert_hold_without_ack(self, proc, reason):
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, b'')
        self.assertEqual(proc.stderr, b'HOLD: ' + reason + b'\n')
        self.assertNotIn(SENTINEL, proc.stdout)
        self.assertNotIn(SENTINEL, proc.stderr)

    def assert_ok_ack(self, proc, operation):
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, b'')
        self.assertEqual(decode(proc.stdout), {
            'operation': operation,
            'paths': len(self.manifest['files']),
        })

    def test_add_failure_before_writing_holds_clean_and_recovers(self):
        self.install_git_shim('before')
        proc = self.run_gate('stage')
        self.assert_hold_without_ack(proc, b'Git check failed')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=1)
        self.assert_worktree_and_refs_unchanged()
        self.assertEqual(self.index_bytes(), self.initial_index)
        self.assertEqual(self.fixture.repo.blobs(), self.base_blobs)
        self.assertEqual(self.staged_paths(), [])

        self.clear_calls()
        verify_proc = self.run_gate('verify')
        self.assert_ok_ack(verify_proc, 'verify')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)

        self.clear_calls()
        index_proc = self.run_gate('index')
        self.assert_hold_without_ack(index_proc, b'index differs from approved manifest')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)

        self.install_git_shim('pass')
        retry_proc = self.run_gate('stage')
        self.assert_ok_ack(retry_proc, 'stage')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=1)
        self.assert_worktree_and_refs_unchanged()
        self.assertEqual(self.staged_paths(), self.changes)

    def test_add_failure_after_partial_subset_refuses_restage_and_index(self):
        subset = self.changes[:2]
        self.assertTrue(1 < len(subset) < len(self.changes))
        self.install_git_shim('partial', subset=subset)

        proc = self.run_gate('stage')
        self.assert_hold_without_ack(proc, b'Git check failed')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=1)
        self.assert_worktree_and_refs_unchanged()
        partial_index = self.index_bytes()
        self.assertNotEqual(partial_index, self.initial_index)
        self.assertEqual(self.staged_paths(), subset)

        self.clear_calls()
        restage_proc = self.run_gate('stage')
        self.assert_hold_without_ack(restage_proc, b'will not mix index changes')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), partial_index)
        self.assert_worktree_and_refs_unchanged()

        self.clear_calls()
        index_proc = self.run_gate('index')
        self.assert_hold_without_ack(index_proc, b'index differs from approved manifest')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), partial_index)
        self.assert_worktree_and_refs_unchanged()

        with self.assertRaisesRegex(Hold, 'index differs from approved manifest'):
            Repo(self.fixture.root, self.fixture.proof).check(
                self.fixture.intent, self.fixture.pin, self.manifest, stage=False
            )
        self.assertEqual(self.index_bytes(), partial_index)

    def test_add_failure_after_full_set_refuses_restage_and_reconciles(self):
        self.install_git_shim('full')

        proc = self.run_gate('stage')
        self.assert_hold_without_ack(proc, b'Git check failed')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=1)
        self.assert_worktree_and_refs_unchanged()
        full_index = self.index_bytes()
        self.assertNotEqual(full_index, self.initial_index)
        self.assertEqual(self.staged_paths(), self.changes)

        self.clear_calls()
        restage_proc = self.run_gate('stage')
        self.assert_hold_without_ack(restage_proc, b'will not mix index changes')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), full_index)
        self.assert_worktree_and_refs_unchanged()

        self.clear_calls()
        index_proc = self.run_gate('index')
        self.assert_ok_ack(index_proc, 'index')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), full_index)
        self.assert_worktree_and_refs_unchanged()

        self.clear_calls()
        Repo(self.fixture.root, self.fixture.proof).check(
            self.fixture.intent, self.fixture.pin, self.manifest, stage=False
        )
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), full_index)
        self.assert_worktree_and_refs_unchanged()

    def test_clean_stage_and_index_success_control(self):
        self.install_git_shim('pass')

        stage_proc = self.run_gate('stage')
        self.assert_ok_ack(stage_proc, 'stage')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=1)
        self.assert_worktree_and_refs_unchanged()
        staged_index = self.index_bytes()
        self.assertNotEqual(staged_index, self.initial_index)
        self.assertEqual(self.staged_paths(), self.changes)

        self.clear_calls()
        index_proc = self.run_gate('index')
        self.assert_ok_ack(index_proc, 'index')
        self.assert_no_retry_or_reset(self.read_calls(), expected_adds=0)
        self.assertEqual(self.index_bytes(), staged_index)
        self.assert_worktree_and_refs_unchanged()


if __name__ == '__main__':
    unittest.main()
