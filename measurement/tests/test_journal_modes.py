"""Post-creation privacy mode changes on journal directories and files."""

import json
import stat

from measurement import IntegrityError, Interrupted, Journal, canonical
from .support import Flow, Synthetic, context, decision, h


_CRASH = '''
import json, os
from measurement import Journal, journal
stage = sys.argv[3]
realm = sys.argv[4]
write = journal._append_bytes
def interrupt(root, blob):
    if stage == 'partial':
        write(root, blob[:len(blob) // 2])
    elif stage == 'synced':
        write(root, blob)
    elif stage != 'prepared':
        raise ValueError(stage)
    os._exit(73)
journal._append_bytes = interrupt
Journal(sys.argv[2], realm).append(json.load(sys.stdin))
'''

_EXTRA_BITS = (
    ('group-read', stat.S_IRGRP),
    ('group-write', stat.S_IWGRP),
    ('group-exec', stat.S_IXGRP),
    ('other-read', stat.S_IROTH),
    ('other-write', stat.S_IWOTH),
    ('other-exec', stat.S_IXOTH),
)

_TARGETS = ('realm', 'raw', 'tip', 'log')


def _target_path(flow, target):
    return {
        'realm': flow.path,
        'raw': flow.path / 'raw',
        'tip': flow.path / 'tip.json',
        'log': flow.path / 'events.jsonl',
    }[target]


def _snapshot(flow):
    raw_dir = flow.path / 'raw'
    proofs = {
        p.name: p.read_bytes()
        for p in sorted(raw_dir.iterdir())
        if p.is_file()
    }
    return (
        (flow.path / 'events.jsonl').read_bytes(),
        (flow.path / 'tip.json').read_bytes(),
        proofs,
    )


def _neighbor_realm(realm):
    return 'live' if realm == 'fixture' else 'fixture'


class JournalModeTests(Synthetic):
    def _pair(self, realm):
        base = self.area / f'pair-{self.i}'
        self.i += 1
        base.mkdir(mode=0o700)
        flow = Flow(base, realm)
        neighbor = Flow(base, _neighbor_realm(realm))
        return flow, neighbor

    def _assert_neighbor_usable(self, neighbor, tip):
        reopened = Journal(neighbor.base, neighbor.realm)
        self.assertEqual(reopened.verify(expected_tip=tip), tip)
        self.assertEqual(reopened.records()[-1]['digest'], tip)
        self.assertIsInstance(json.loads(reopened.project()), dict)
        next_tip = neighbor.begin()
        self.assertEqual(reopened.verify(expected_tip=next_tip), next_tip)
        return next_tip

    def test_post_creation_mode_widening_blocks_read_project_append_and_preserves_bytes(self):
        for realm in ('fixture', 'live'):
            for target_name in _TARGETS:
                for label, extra_bit in _EXTRA_BITS:
                    with self.subTest(realm=realm, target=target_name, bit=label):
                        flow, neighbor = self._pair(realm)
                        flow.complete()
                        pinned = flow.j.verify()
                        original_projection = flow.j.project()
                        retry_event = flow.j.records()[-1]['event']
                        flow.arm += 1
                        flow.last = None
                        new_event = flow.event('before', context())
                        proof_key = h('basis')
                        neighbor.complete()
                        neighbor_tip = neighbor.j.verify()

                        target = _target_path(flow, target_name)
                        original_mode = stat.S_IMODE(target.stat().st_mode)
                        self.assertEqual(original_mode & 0o077, 0)
                        before = _snapshot(flow)

                        target.chmod(original_mode | extra_bit)
                        try:
                            cold = Journal(flow.base, flow.realm)
                            ops = (
                                ('verify', lambda: cold.verify()),
                                ('verify-pin', lambda: cold.verify(expected_tip=pinned)),
                                ('records', lambda: cold.records()),
                                ('project', lambda: cold.project()),
                                ('append-new', lambda: cold.append(new_event)),
                                ('append-retry', lambda: cold.append(retry_event)),
                                ('put-raw', lambda: cold.put_raw(b'synthetic:mode-check')),
                                ('read-raw', lambda: cold._read_raw(proof_key)),
                                ('recover', lambda: cold.recover()),
                            )
                            for op_name, op in ops:
                                with self.assertRaises(IntegrityError, msg=op_name):
                                    op()
                                self.assertEqual(_snapshot(flow), before, op_name)

                            neighbor_tip = self._assert_neighbor_usable(neighbor, neighbor_tip)
                        finally:
                            target.chmod(original_mode)

                        self.assertEqual(stat.S_IMODE(target.stat().st_mode), original_mode)
                        restored = Journal(flow.base, flow.realm)
                        self.assertEqual(restored.verify(expected_tip=pinned), pinned)
                        self.assertEqual(restored.project(), original_projection)
                        self.assertEqual(_snapshot(flow), before)
                        self.assertEqual(restored.records()[-1]['event'], retry_event)

                        advanced = restored.append(new_event)
                        self.assertEqual(restored.verify(expected_tip=advanced), advanced)
                        self.assertEqual(
                            Journal(neighbor.base, neighbor.realm).verify(
                                expected_tip=neighbor_tip
                            ),
                            neighbor_tip,
                        )

    def test_post_creation_mode_widening_blocks_recover_on_prepared_append(self):
        for realm in ('fixture', 'live'):
            for target_name in _TARGETS:
                for label, extra_bit in (
                    ('group-read', stat.S_IRGRP),
                    ('other-read', stat.S_IROTH),
                    ('group-write', stat.S_IWGRP),
                    ('other-exec', stat.S_IXOTH),
                ):
                    with self.subTest(realm=realm, target=target_name, bit=label):
                        flow, neighbor = self._pair(realm)
                        flow.begin()
                        committed_lines = (flow.path / 'events.jsonl').read_bytes().splitlines()
                        pending_event = flow.event(
                            'decision',
                            decision('abstain', flow.last),
                        )
                        self.child(
                            _CRASH,
                            flow.base,
                            'prepared',
                            flow.realm,
                            stdin=canonical(pending_event),
                            expected=73,
                        )
                        neighbor.complete()
                        neighbor_tip = neighbor.j.verify()

                        target = _target_path(flow, target_name)
                        original_mode = stat.S_IMODE(target.stat().st_mode)
                        self.assertEqual(original_mode & 0o077, 0)
                        before = _snapshot(flow)
                        self.assertIsNotNone(json.loads(before[1])['body']['pending'])

                        target.chmod(original_mode | extra_bit)
                        try:
                            cold = Journal(flow.base, flow.realm)
                            for op_name, op in (
                                ('recover', lambda: cold.recover()),
                                ('verify', lambda: cold.verify()),
                                ('records', lambda: cold.records()),
                                ('project', lambda: cold.project()),
                                ('append', lambda: cold.append(pending_event)),
                            ):
                                with self.assertRaises(IntegrityError, msg=op_name):
                                    op()
                                self.assertEqual(_snapshot(flow), before, op_name)

                            neighbor_tip = self._assert_neighbor_usable(neighbor, neighbor_tip)
                        finally:
                            target.chmod(original_mode)

                        restored = Journal(flow.base, flow.realm)
                        with self.assertRaises(Interrupted):
                            restored.verify()
                        self.assertEqual(_snapshot(flow), before)

                        recovered_tip = restored.recover()
                        after = _snapshot(flow)
                        recovered_lines = after[0].splitlines()
                        self.assertEqual(len(recovered_lines), len(committed_lines) + 1)
                        self.assertEqual(recovered_lines[:-1], committed_lines)
                        last_record = json.loads(recovered_lines[-1])
                        self.assertEqual(last_record['event'], pending_event)
                        self.assertEqual(last_record['digest'], recovered_tip)
                        self.assertIsNone(json.loads(after[1])['body']['pending'])
                        self.assertEqual(after[2], before[2])

                        # Repeating recover or retrying the event does not duplicate the line.
                        self.assertEqual(restored.recover(), recovered_tip)
                        self.assertEqual(restored.append(pending_event), recovered_tip)
                        self.assertEqual(restored.verify(expected_tip=recovered_tip), recovered_tip)
                        self.assertEqual(_snapshot(flow), after)
                        self.assertEqual(
                            Journal(neighbor.base, neighbor.realm).verify(
                                expected_tip=neighbor_tip
                            ),
                            neighbor_tip,
                        )
