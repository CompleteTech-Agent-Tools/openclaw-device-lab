"""Offline successor gate checks against packed Git parent objects."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_control
from common import decode, encode, sha
from control import BRANCH

FIXED_DATE = '2001-01-01T00:00:00+00:00'


class PackedObjects(unittest.TestCase):
    def make_gate(self):
        class _GateFixture(test_control.OfflineGate):
            def runTest(self):
                raise AssertionError('helper fixture only')

        env = dict(GIT_AUTHOR_DATE=FIXED_DATE, GIT_COMMITTER_DATE=FIXED_DATE)
        self.enterContext(patch.dict(os.environ, env))
        gate = _GateFixture('runTest')
        gate.setUp()
        self.addCleanup(gate.doCleanups)
        return gate

    def parent_objects(self, gate):
        out = gate.git('rev-list', '--objects', gate.parent).decode()
        oids = set()
        for line in out.splitlines():
            oid = line.split(' ', 1)[0]
            self.assertRegex(oid, r'^[0-9a-f]{40}$')
            oids.add(oid)
        self.assertGreaterEqual(len(oids), 3)
        return oids

    def loose_path(self, gate, oid):
        return gate.root / '.git' / 'objects' / oid[:2] / oid[2:]

    def pack_files(self, gate):
        pack_dir = gate.root / '.git' / 'objects' / 'pack'
        if not pack_dir.exists():
            return [], []
        packs = sorted(pack_dir.glob('*.pack'))
        idxs = sorted(pack_dir.glob('*.idx'))
        return packs, idxs

    def assert_all_loose(self, gate, oids):
        packs, idxs = self.pack_files(gate)
        self.assertEqual(packs, [])
        self.assertEqual(idxs, [])
        for oid in oids:
            self.assertTrue(self.loose_path(gate, oid).is_file(), f'missing loose object {oid}')

    def repack_and_assert_packed(self, gate, oids):
        gate.git('repack', '-a', '-d')
        packs, idxs = self.pack_files(gate)
        self.assertEqual(len(packs), 1, f'expected one pack, got {packs}')
        self.assertEqual(len(idxs), 1, f'expected one index, got {idxs}')
        for oid in oids:
            self.assertFalse(self.loose_path(gate, oid).exists(), f'unexpected loose object {oid}')
        verified = gate.git('verify-pack', '-v', str(idxs[0])).decode()
        packed_oids = {
            line.split()[0]
            for line in verified.splitlines()
            if line and line[0] in '0123456789abcdef'
        }
        self.assertTrue(oids <= packed_oids, f'parent objects missing from pack: {oids - packed_oids}')
        return packs[0], idxs[0]

    def repo_state(self, gate):
        manifest_path = gate.records / 'manifest'
        worktree = {}
        for folder, subdirs, files in os.walk(gate.root):
            if Path(folder) == gate.root and '.git' in subdirs:
                subdirs.remove('.git')
            for name in files:
                p = Path(folder, name)
                worktree[str(p.relative_to(gate.root))] = p.read_bytes()
        return dict(
            manifest=manifest_path.read_bytes() if manifest_path.exists() else None,
            head=(gate.root / '.git' / 'HEAD').read_bytes(),
            ref=gate.ref.read_bytes(),
            refs=gate.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'),
            index=(gate.root / '.git' / 'index').read_bytes(),
            index_lock=(gate.root / '.git' / 'index.lock').exists(),
            worktree=worktree,
        )

    def assert_staged_delta(self, gate, expected_changes):
        delta = gate.git('diff', '--cached', '--no-renames', '--name-only', '-z', gate.parent, '--')
        actual = [p.decode() for p in delta.split(b'\0') if p]
        self.assertEqual(actual, sorted(expected_changes))

    def prepare_with_similar_edit(self, gate):
        gate.prepare()
        name = 'release/OPERATIONS.md'
        original = gate.source[name]
        edited = original.replace(
            b'Run from the project root.',
            b'Run from the project root (offline verification).',
            1,
        )
        self.assertNotEqual(edited, original)
        changes = {p: gate.source[p] for p in test_control.OLDER}
        changes[name] = edited
        gate.write(changes)
        gate.describe(changes)
        return changes

    def run_and_compare_loose_and_packed(self, setup):
        loose = self.make_gate()
        loose_changes = setup(loose)
        loose_oids = self.parent_objects(loose)
        self.assert_all_loose(loose, loose_oids)
        loose_ref_before = loose.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)')
        loose_manifest = loose.approved()
        loose.hook('pre-commit')
        loose.hook('commit-msg')
        self.assert_staged_delta(loose, loose_changes)
        self.assertEqual(
            loose.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'),
            loose_ref_before,
        )

        packed = self.make_gate()
        packed_changes = setup(packed)
        self.assertEqual(packed.parent, loose.parent)
        self.assertEqual(packed.pin, loose.pin)
        packed_oids = self.parent_objects(packed)
        self.assertEqual(packed_oids, loose_oids)
        self.repack_and_assert_packed(packed, packed_oids)
        packed_ref_before = packed.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)')
        packed_manifest = packed.approved()
        packed.hook('pre-commit')
        packed.hook('commit-msg')
        self.assert_staged_delta(packed, packed_changes)
        self.assertEqual(
            packed.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)'),
            packed_ref_before,
        )

        self.assertEqual(packed_ref_before, loose_ref_before)
        self.assertEqual(encode(packed_manifest), encode(loose_manifest))
        self.assertEqual(
            sha((packed.records / 'manifest').read_bytes()),
            sha((loose.records / 'manifest').read_bytes()),
        )
        return packed, packed_manifest, packed_changes

    def test_packed_parent_matches_loose_control_for_shared_blobs(self):
        def setup(gate):
            gate.prepare()
            return {p: gate.source[p] for p in test_control.OLDER}

        packed, manifest, changes = self.run_and_compare_loose_and_packed(setup)
        shared_paths = [row['path'] for row in manifest['files'] if row['path'] not in changes]
        self.assertIn('README.md', shared_paths)
        self.assertIn('release/OPERATIONS.md', shared_paths)
        for row in manifest['files']:
            if row['path'] in shared_paths:
                parent_blob = packed.git('cat-file', 'blob', f"{packed.parent}:{row['path']}")
                self.assertEqual(sha(parent_blob), row['sha256'])
                self.assertEqual(len(parent_blob), row['bytes'])

    def test_packed_parent_matches_loose_control_for_similar_text_edit(self):
        packed, manifest, changes = self.run_and_compare_loose_and_packed(
            self.prepare_with_similar_edit
        )
        self.assertIn('release/OPERATIONS.md', changes)
        row = next(r for r in manifest['files'] if r['path'] == 'release/OPERATIONS.md')
        parent_blob = packed.git('cat-file', 'blob', f'{packed.parent}:release/OPERATIONS.md')
        staged_blob = packed.git('show', ':release/OPERATIONS.md')
        self.assertNotEqual(sha(parent_blob), sha(staged_blob))
        self.assertEqual(sha(staged_blob), row['sha256'])
        self.assertEqual(row['bytes'], len(staged_blob))

    def assert_withhold_and_recover(self, kind):
        gate = self.make_gate()
        changes = self.prepare_with_similar_edit(gate)
        oids = self.parent_objects(gate)
        pack_path, idx_path = self.repack_and_assert_packed(gate, oids)

        created = decode(gate.gate('manifest'))
        os.environ['LAB_MANIFEST_PIN'] = created['sha256']
        before = self.repo_state(gate)
        self.assertIsNotNone(before['manifest'])
        self.assertFalse(before['index_lock'])
        self.assertEqual(before['refs'], f'{BRANCH} {gate.parent} \n'.encode())

        # Keep the valid worktree files untouched while withholding pack evidence.
        target = pack_path if kind == 'pack' else idx_path
        holder = Path(tempfile.mkdtemp(dir=gate.lab, prefix='withheld-'))
        parked = holder / target.name
        shutil.move(str(target), str(parked))
        self.assertFalse(target.exists())
        self.assertTrue(parked.is_file())
        for name in test_control.HOOKS:
            self.assertTrue((gate.root / name).is_file())

        for op in ('verify', 'stage', 'index'):
            with self.subTest(withheld=kind, op=op):
                gate.gate(op, b'')
                after_hold = self.repo_state(gate)
                self.assertEqual(after_hold, before)

        # Restore the exact original file and demonstrate full recovery.
        os.replace(parked, target)
        self.assertTrue(target.is_file())
        self.assertEqual(self.repo_state(gate), before)

        gate.gate('verify')
        self.assertEqual(self.repo_state(gate), before)

        gate.gate('stage')
        self.assert_staged_delta(gate, changes)
        gate.hook('pre-commit')
        gate.hook('commit-msg')
        recovered = self.repo_state(gate)
        self.assertEqual(recovered['manifest'], before['manifest'])
        self.assertEqual(recovered['head'], before['head'])
        self.assertEqual(recovered['ref'], before['ref'])
        self.assertEqual(recovered['refs'], before['refs'])
        self.assertFalse(recovered['index_lock'])

    def test_withholding_only_pack_holds_until_restored(self):
        self.assert_withhold_and_recover('pack')

    def test_withholding_only_pack_index_holds_until_restored(self):
        self.assert_withhold_and_recover('idx')


if __name__ == '__main__':
    unittest.main()
