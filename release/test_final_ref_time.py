"""Regression tests for successor proof freshness after the final refs check."""
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import control
import test_control
from common import Hold, encode
from control import Repo


class FinalRefProofFreshness(unittest.TestCase):
    """Advance a controlled clock only during the final refs inspection."""

    def setUp(self):
        self.fx = test_control.OfflineGate('test_unborn_all_files_and_both_hooks')
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def set_window(self, issued, seconds=120):
        expires = issued + timedelta(seconds=seconds)
        self.fx.proof.update(issued=issued.isoformat(), expires=expires.isoformat())
        self.fx.repo.proof = self.fx.proof
        return expires

    def clocked_repo(self, issued, advance_on, advance_to):
        clock = [issued]
        state = {'refs': 0, 'adds': 0, 'events': []}
        outer_proof = self.fx.proof

        class ClockedRepo(Repo):
            def git(self, *args):
                if args and args[0] == 'add':
                    state['adds'] += 1
                    state['events'].append('add')
                return super().git(*args)

            def refs(self, parent):
                state['refs'] += 1
                state['events'].append(('refs', state['refs']))
                result = super().refs(parent)
                if state['refs'] == advance_on:
                    clock[0] = advance_to
                return result

        def fake_now():
            return clock[0]

        real_current = control.current

        def tracked_current(proof):
            state['events'].append(('current', clock[0]))
            return real_current(proof)

        return ClockedRepo(self.fx.root, outer_proof), state, fake_now, tracked_current

    def test_snapshot_checks_freshness_after_final_refs(self):
        self.fx.prepare()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = self.set_window(issued)
        cases = (
            ('ordinary valid transition', issued + timedelta(seconds=1), False),
            ('just before expiry', expires - timedelta(microseconds=1), False),
            ('exact expiry', expires, True),
            ('backward step before issue time', issued - timedelta(microseconds=1), True),
        )
        for label, after_refs, should_hold in cases:
            with self.subTest(case=label):
                repo, state, fake_now, tracked_current = self.clocked_repo(
                    issued, advance_on=2, advance_to=after_refs)
                with (patch.object(control, 'now', side_effect=fake_now),
                      patch.object(control, 'current', side_effect=tracked_current)):
                    if should_hold:
                        with self.assertRaises(Hold) as caught:
                            repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
                        self.assertEqual(str(caught.exception), 'stale parent verification')
                    else:
                        manifest = repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
                        self.assertEqual(manifest['parent'], self.fx.parent)
                        self.assertEqual(manifest['intent'], self.fx.pin)
                self.assertEqual(state['refs'], 2)
                self.assertEqual(state['adds'], 0)
                self.assertEqual(state['events'][-2], ('refs', 2))
                self.assertEqual(state['events'][-1], ('current', after_refs))

    def test_check_readonly_checks_freshness_after_final_refs(self):
        self.fx.prepare()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = self.set_window(issued)
        with patch.object(control, 'now', return_value=issued):
            manifest = self.fx.repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
            self.fx.repo.git('add', '--', *self.fx.intent['changes'])
        cases = (
            ('ordinary valid transition', issued + timedelta(seconds=1), False),
            ('just before expiry', expires - timedelta(microseconds=1), False),
            ('exact expiry', expires, True),
            ('backward step before issue time', issued - timedelta(microseconds=1), True),
        )
        for label, after_refs, should_hold in cases:
            with self.subTest(case=label):
                repo, state, fake_now, tracked_current = self.clocked_repo(
                    issued, advance_on=4, advance_to=after_refs)
                with (patch.object(control, 'now', side_effect=fake_now),
                      patch.object(control, 'current', side_effect=tracked_current)):
                    if should_hold:
                        with self.assertRaises(Hold) as caught:
                            repo.check(self.fx.intent, self.fx.pin, manifest, stage=False)
                        self.assertEqual(str(caught.exception), 'stale parent verification')
                    else:
                        repo.check(self.fx.intent, self.fx.pin, manifest, stage=False)
                self.assertEqual(state['refs'], 4)
                self.assertEqual(state['adds'], 0)
                self.assertEqual(state['events'][-2], ('refs', 4))
                self.assertEqual(state['events'][-1], ('current', after_refs))
                self.assertEqual(encode(self.fx.repo.blobs()), encode(manifest['files']))

    def test_check_staged_late_hold_does_not_retry_add_or_rollback(self):
        self.fx.prepare()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = self.set_window(issued)
        with patch.object(control, 'now', return_value=issued):
            manifest = self.fx.repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
        cases = (
            ('ordinary valid transition', issued + timedelta(seconds=1), False),
            ('just before expiry', expires - timedelta(microseconds=1), False),
            ('exact expiry', expires, True),
            ('backward step before issue time', issued - timedelta(microseconds=1), True),
        )
        for label, after_refs, should_hold in cases:
            with self.subTest(case=label):
                self.fx.repo.git('read-tree', self.fx.parent)
                repo, state, fake_now, tracked_current = self.clocked_repo(
                    issued, advance_on=4, advance_to=after_refs)
                with (patch.object(control, 'now', side_effect=fake_now),
                      patch.object(control, 'current', side_effect=tracked_current)):
                    if should_hold:
                        with self.assertRaises(Hold) as caught:
                            repo.check(self.fx.intent, self.fx.pin, manifest, stage=True)
                        self.assertEqual(str(caught.exception), 'stale parent verification')
                    else:
                        repo.check(self.fx.intent, self.fx.pin, manifest, stage=True)
                self.assertEqual(state['refs'], 4)
                self.assertEqual(state['adds'], 1)
                self.assertEqual(state['events'][-2], ('refs', 4))
                self.assertEqual(state['events'][-1], ('current', after_refs))
                self.assertEqual(encode(self.fx.repo.blobs()), encode(manifest['files']))

    def test_early_hold_in_snapshot_still_stops_before_staging(self):
        self.fx.prepare()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        expires = self.set_window(issued)
        with patch.object(control, 'now', return_value=issued):
            manifest = self.fx.repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
        before = self.fx.repo.git('ls-files', '--stage', '-z')
        repo, state, fake_now, tracked_current = self.clocked_repo(
            issued, advance_on=2, advance_to=expires)
        with (patch.object(control, 'now', side_effect=fake_now),
              patch.object(control, 'current', side_effect=tracked_current)):
            with self.assertRaises(Hold) as caught:
                repo.check(self.fx.intent, self.fx.pin, manifest, stage=True)
        self.assertEqual(str(caught.exception), 'stale parent verification')
        self.assertEqual(state['refs'], 2)
        self.assertEqual(state['adds'], 0)
        self.assertEqual(self.fx.repo.git('ls-files', '--stage', '-z'), before)

    def test_unborn_snapshot_and_check_never_call_current(self):
        self.fx.git('config', 'core.hooksPath', 'release/hooks')
        self.fx.write(self.fx.source)
        self.fx.pins()
        issued = datetime(2001, 1, 1, tzinfo=UTC)
        self.fx.repo.proof = None
        self.fx.proof = None
        repo, state, fake_now, _ = self.clocked_repo(
            issued, advance_on=99, advance_to=issued)
        with (patch.object(control, 'now', side_effect=fake_now),
              patch.object(control, 'current', side_effect=AssertionError('unexpected proof check'))):
            manifest = repo.snapshot(self.fx.intent, self.fx.pin, clean=True)
            repo.check(self.fx.intent, self.fx.pin, manifest, stage=True)
            repo.check(self.fx.intent, self.fx.pin, manifest, stage=False)
        self.assertEqual(manifest['parent'], None)
        self.assertEqual(state['adds'], 1)


if __name__ == '__main__':
    unittest.main()
