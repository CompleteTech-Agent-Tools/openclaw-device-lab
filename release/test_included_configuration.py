"""Effective Git configuration discovery through include files in disposable repos."""
from pathlib import Path
import unittest

import control
from common import Hold, encode
import test_control


class IncludedConfiguration(unittest.TestCase):
    """Exercise Repo.isolated and Repo.check's final check with Git includes."""

    def setUp(self):
        self.fixture = test_control.OfflineGate('test_unborn_all_files_and_both_hooks')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.prepare()
        self.includes = self.fixture.lab / 'includes'
        self.includes.mkdir()
        self.url = self.fixture.intent['recheck']['destination']['clone_url']
        self.git_dir = (self.fixture.root / '.git').resolve()
        self.baseline_config = self.main_config()
        self.baseline_files = self.snapshot_files()

    def main_config(self):
        return (self.fixture.root / '.git' / 'config').read_text(encoding='utf-8')

    def snapshot_files(self):
        return {name: (self.fixture.root / name).read_bytes() for name in test_control.BASELINE}

    def write_include(self, name, content):
        path = self.includes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def add_include(self, key, path):
        self.fixture.git('config', '--add', key, path.as_posix())

    def effective_keys(self):
        raw = self.fixture.git('config', '--name-only', '--list')
        return raw.decode('utf-8').lower().splitlines()

    def reset_worktree(self):
        self.fixture.git('reset', '--hard', self.fixture.parent)
        self.fixture.write({p: self.fixture.source[p] for p in self.fixture.intent['changes']})

    def test_included_configuration_file_is_allowed_source(self):
        control.scan('release/test_included_configuration.py', Path(__file__).read_bytes())

    def test_allowed_nested_and_inactive_conditional_includes_pass(self):
        nested = self.write_include('nested.inc', '[lab]\n\tallowedNested = true\n')
        direct = self.write_include(
            'direct.inc',
            f'[lab]\n\tallowedDirect = true\n[include]\n\tpath = {nested.as_posix()}\n',
        )
        matching = self.write_include('matching.inc', '[lab]\n\tallowedConditional = true\n')
        inactive = self.write_include(
            'inactive.inc',
            '[core]\n'
            '\tattributesFile = /nonexistent/inert.gitattributes\n'
            '\tfsmonitor = false\n'
            '[filter "inert"]\n'
            '\tclean = /nonexistent/inert-filter\n',
        )

        self.add_include('include.path', direct)
        self.add_include(f'includeIf.gitdir:{self.git_dir.as_posix()}.path', matching)
        self.add_include(
            f'includeIf.gitdir:{(self.fixture.lab / "other.git").as_posix()}.path',
            inactive,
        )

        keys = self.effective_keys()
        self.assertIn('lab.alloweddirect', keys)
        self.assertIn('lab.allowednested', keys)
        self.assertIn('lab.allowedconditional', keys)
        self.assertNotIn('core.attributesfile', keys)
        self.assertNotIn('core.fsmonitor', keys)
        self.assertNotIn('filter.inert.clean', keys)

        self.fixture.repo.isolated(self.url, self.fixture.parent)
        manifest = self.fixture.snapshot()
        self.fixture.repo.check(self.fixture.intent, self.fixture.pin, manifest, stage=True)
        self.assertEqual(self.snapshot_files(), self.baseline_files)

    def test_active_included_prohibited_settings_hold(self):
        nested = self.write_include('nested.inc', '[lab]\n\tinertNested = true\n')
        direct = self.write_include(
            'direct.inc',
            f'[lab]\n\tinertDirect = true\n[include]\n\tpath = {nested.as_posix()}\n',
        )
        matching = self.write_include('matching.inc', '[lab]\n\tinertConditional = true\n')

        self.add_include('include.path', direct)
        self.add_include(f'includeIf.gitdir:{self.git_dir.as_posix()}.path', matching)

        manifest = self.fixture.snapshot()
        inert_contents = {
            'direct': direct.read_text(encoding='utf-8'),
            'nested': nested.read_text(encoding='utf-8'),
            'conditional': matching.read_text(encoding='utf-8'),
        }
        targets = {
            'direct': direct,
            'nested': nested,
            'conditional': matching,
        }
        prohibited = (
            (
                'core.attributesfile',
                '[core]\n\tattributesFile = /nonexistent/inert.gitattributes\n',
            ),
            (
                'filter.inert.clean',
                '[filter "inert"]\n\tclean = /nonexistent/inert-filter\n',
            ),
            (
                'core.fsmonitor',
                '[core]\n\tfsmonitor = false\n',
            ),
        )

        for source_name, target in targets.items():
            for key_name, snippet in prohibited:
                with self.subTest(source=source_name, setting=key_name):
                    self.reset_worktree()
                    original = inert_contents[source_name]
                    target.write_text(original + snippet, encoding='utf-8')
                    try:
                        config_text = self.main_config().lower()
                        self.assertNotIn(key_name, config_text)
                        self.assertIn(key_name, self.effective_keys())

                        with self.assertRaises(Hold):
                            self.fixture.repo.isolated(self.url, self.fixture.parent)
                        with self.assertRaises(Hold):
                            self.fixture.repo.check(
                                self.fixture.intent, self.fixture.pin, manifest, stage=True
                            )
                        self.assertEqual(self.snapshot_files(), self.baseline_files)
                    finally:
                        target.write_text(original, encoding='utf-8')

                    self.assertNotIn(key_name, self.effective_keys())
                    self.fixture.repo.isolated(self.url, self.fixture.parent)
                    self.assertEqual(self.fixture.snapshot(), manifest)

    def test_included_file_drift_between_first_inspection_and_final_check_holds(self):
        nested = self.write_include('drift-nested.inc', '[lab]\n\tinertNested = true\n')
        direct = self.write_include(
            'drift-direct.inc',
            f'[lab]\n\tinertDirect = true\n[include]\n\tpath = {nested.as_posix()}\n',
        )
        matching = self.write_include('drift-matching.inc', '[lab]\n\tinertConditional = true\n')

        self.add_include('include.path', direct)
        self.add_include(f'includeIf.gitdir:{self.git_dir.as_posix()}.path', matching)

        manifest = self.fixture.snapshot()
        expected_blobs = encode(manifest['files'])
        baseline_config = self.main_config()
        targets = (
            ('direct', direct),
            ('nested', nested),
            ('conditional', matching),
        )
        drift_cases = (
            (
                'core.attributesfile',
                '[core]\n\tattributesFile = /nonexistent/inert.gitattributes\n',
            ),
            (
                'filter.inert.clean',
                '[filter "inert"]\n\tclean = /nonexistent/inert-filter\n',
            ),
            (
                'core.fsmonitor',
                '[core]\n\tfsmonitor = false\n',
            ),
        )

        for source_name, target in targets:
            original_content = target.read_text(encoding='utf-8')
            for key_name, snippet in drift_cases:
                with self.subTest(source=source_name, setting=key_name):
                    self.reset_worktree()
                    target.write_text(original_content, encoding='utf-8')
                    seen = []
                    original_git = self.fixture.repo.git
                    injected = False

                    def git(*args):
                        nonlocal injected
                        seen.append(args)
                        result = original_git(*args)
                        if not injected and args[:2] == ('diff', '--cached'):
                            injected = True
                            target.write_text(original_content + snippet, encoding='utf-8')
                        return result

                    self.fixture.repo.git = git
                    try:
                        with self.assertRaises(Hold):
                            self.fixture.repo.check(
                                self.fixture.intent, self.fixture.pin, manifest, stage=True
                            )
                    finally:
                        self.fixture.repo.git = original_git

                    self.assertTrue(injected)
                    self.assertEqual(self.main_config(), baseline_config)
                    self.assertNotIn(key_name, self.main_config().lower())
                    self.assertIn(key_name, self.effective_keys())
                    self.assertEqual(
                        self.fixture.repo.git('remote', 'get-url', '--all', 'origin')
                        .decode('utf-8')
                        .splitlines(),
                        [self.url],
                    )
                    self.assertEqual(
                        self.fixture.repo.git('remote', 'get-url', '--push', '--all', 'origin')
                        .decode('utf-8')
                        .splitlines(),
                        [self.url],
                    )
                    self.assertEqual(encode(self.fixture.repo.blobs()), expected_blobs)
                    self.assertEqual(self.snapshot_files(), self.baseline_files)
                    self.assertFalse(
                        any(args and args[0] in ('fetch', 'push', 'ls-remote') for args in seen)
                    )

                    target.write_text(original_content, encoding='utf-8')
                    self.assertNotIn(key_name, self.effective_keys())
                    self.fixture.repo.check(
                        self.fixture.intent, self.fixture.pin, manifest, stage=False
                    )
                    self.assertEqual(self.snapshot_files(), self.baseline_files)
