"""Synthetic filesystem faults, actual process exits, and cold replay."""

from dataclasses import asdict
import errno
from hashlib import sha256
import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from measurement import (IntegrityError, Interrupted, Invalid, Journal, SCHEMA_DIGEST,
                         canonical, digest)
from measurement import journal as storage
from measurement import schema
from measurement.schema import MAX_EVENT
from .support import Flow, Synthetic, context, decision, empty, grade, h, treatment


_REBUILD = '''
from measurement import Journal
j = Journal(sys.argv[2], 'fixture')
j.verify(expected_tip=sys.argv[3])
sys.stdout.buffer.write(j.project())
'''

# Exit without Python cleanup after a durable prepare, a real partial line, or a
# complete fsynced line before the final checkpoint. No background processes.
_CRASH = '''
import json, os
from measurement import Journal, journal
stage = sys.argv[3]
realm = sys.argv[4] if len(sys.argv) > 4 else 'fixture'
write = journal._append_bytes
def interrupt(root, blob):
    if stage == 'partial':
        write(root, blob[:len(blob)//2])
    elif stage == 'synced':
        write(root, blob)
    elif stage != 'prepared':
        raise ValueError(stage)
    os._exit(73)
journal._append_bytes = interrupt

Journal(sys.argv[2], realm).append(json.load(sys.stdin))

'''

# Stop only the fixture writer, after replacement and before syncing the raw name.
_EXIT_AFTER_RAW_RENAME = '''
import os
from measurement import Journal, journal
j = Journal(sys.argv[2], 'fixture')
def interrupt(directory):
    assert directory == j._root / 'raw' and (directory / sys.argv[3]).is_file()
    os._exit(74)
journal._sync_dir = interrupt
j.put_raw(sys.stdin.buffer.read())
'''

_RETRY_RAW = '''
import os
from measurement import Journal
j = Journal(sys.argv[2], 'fixture')
fsync = os.fsync
synced = []
def track(fd):
    fsync(fd)
    synced.append(os.path.samestat(os.fstat(fd), (j._root / 'raw').stat()))
os.fsync = track
key = j.put_raw(sys.stdin.buffer.read())
assert synced == [True]
sys.stdout.write(key)
'''

_HOLD_LOCK = '''
import sys
from measurement import Journal
j = Journal(sys.argv[2], 'fixture')
with j._locked():
    print('READY', flush=True)
    if sys.stdin.buffer.read(1) != b'x':
        raise SystemExit('release signal missing')
'''

_PAUSED_APPEND = '''
import json, os, select, sys
from measurement import Journal, journal
j = Journal(sys.argv[2], 'fixture')
event = json.loads(sys.argv[3])
write = journal._append_bytes
def pause(root, blob):
    sys.stdout.buffer.write(b'PAUSED\\n')
    sys.stdout.buffer.flush()
    ready, _, _ = select.select([0], [], [], 10)
    if not ready or os.read(0, 1) != b'x':
        raise SystemExit('release signal missing')
    write(root, blob)
journal._append_bytes = pause
digest = j.append(event)
sys.stdout.buffer.write((json.dumps({'status': 'ok', 'digest': digest}) + '\\n').encode())
sys.stdout.buffer.flush()
'''

_CONTENDING_WRITER = '''
import json, os, select, sys
from measurement import Invalid, Journal
j = Journal(sys.argv[2], 'fixture')
event = json.loads(sys.argv[3])
if j.verify(expected_tip=sys.argv[4]) != sys.argv[4]:
    raise SystemExit('unexpected initial tip')
sys.stdout.buffer.write(b'READY\\n')
sys.stdout.buffer.flush()
while True:
    ready, _, _ = select.select([0], [], [], 10)
    if not ready:
        raise SystemExit('writer command timed out')
    cmd = os.read(0, 1)
    if cmd in (b'', b'q'):
        break
    if cmd != b't':
        raise SystemExit(f'unexpected writer command: {cmd!r}')
    try:
        digest = j.append(event)
    except BlockingIOError:
        reply = {'status': 'blocked'}
    except Invalid as exc:
        reply = {'status': 'invalid', 'error': str(exc)}
    else:
        reply = {'status': 'ok', 'digest': digest}
    sys.stdout.buffer.write((json.dumps(reply) + '\\n').encode())
    sys.stdout.buffer.flush()
'''

_REBUILD_REVIEWED = '''
import json
from measurement import Journal, Review
payload = json.load(sys.stdin)
for name in ('confirmations', 'revoked'):
    payload[name] = frozenset(payload[name])
review = Review(**payload)
j = Journal(sys.argv[2], 'live')
j.verify(expected_tip=review.tip)
sys.stdout.buffer.write(j.project(review))
'''


def files(path):
    return {str(p.relative_to(path)): sha256(p.read_bytes()).hexdigest()
            for p in path.rglob('*') if p.is_file()}


class DurabilityTests(Synthetic):
    def test_record_snapshots_and_append_inputs_are_isolated(self):
        f = self.new()
        f.arm = 1  # This hand-built opening event is the first attempt.
        inputs = []
        receipts = []

        def append(kind, data):
            event = f.event(kind, data)
            receipt = f.j.append(event)
            f.last = receipt
            f.n += 1
            f.hashes[kind] = receipt
            return event, receipt

        before_data = context()
        before_data['requested'] = {'profile': 'synthetic-private',
                                    'parameters': {'threads': 2}}
        before, before_receipt = append('before', before_data)
        inputs.append(before)
        receipts.append(before_receipt)
        decision_event, decision_receipt = append(
            'decision', decision('measure_once', before_receipt))
        inputs.append(decision_event)
        receipts.append(decision_receipt)
        f.send('authority', {'status': 'granted', 'proof': h('grant')})
        f.lease()
        f.arm_snapshot()
        f.action()

        result_data = f.result()
        result, result_receipt = append('after', result_data)
        inputs.append(result)
        receipts.append(result_receipt)
        f.restore()

        grade_data = grade()
        grade_event, grade_receipt = append('grade', grade_data)
        inputs.append(grade_event)
        receipts.append(grade_receipt)
        f.confirm()
        f.close('retain')

        committed_tip = f.last
        first_snapshot = f.j.records()
        committed_projection = f.j.project()
        pristine_inputs = json.loads(canonical(inputs))

        # The append arguments are independent of both the persisted bytes and
        # every decoded read, including nested maps and lists.
        before['data']['requested']['parameters']['threads'] = 99
        decision_event['data']['inputs'].append(h('edited-input'))
        result['data']['result']['observed']['parameters']['threads'] = 99
        result['data']['result']['resources']['peak_bytes'] = 999
        grade_event['data']['uncertainty']['samples'] = 99
        for original, receipt in zip(pristine_inputs, receipts):
            self.assertEqual(f.j.append(original), receipt)

        # Mutating one decoded read cannot change another read or the journal.
        first_before = next(record for record in first_snapshot
                            if record['event']['kind'] == 'before')
        first_result = next(record for record in first_snapshot
                            if record['event']['kind'] == 'after')
        first_grade = next(record for record in first_snapshot
                           if record['event']['kind'] == 'grade')
        first_before['event']['data']['requested']['parameters']['threads'] = 77
        first_decision = next(record for record in first_snapshot
                              if record['event']['kind'] == 'decision')
        first_decision['event']['data']['inputs'].append(h('mutated-snapshot'))
        first_result['event']['data']['result']['observed']['parameters']['threads'] = 77
        first_result['event']['data']['result']['resources']['peak_bytes'] = 777
        first_grade['event']['data']['uncertainty']['samples'] = 77
        edited_snapshot_bytes = canonical(list(first_snapshot))
        fresh = f.j.records()
        self.assertEqual(f.j.verify(expected_tip=committed_tip), committed_tip)
        self.assertEqual(f.j.project(), committed_projection)
        self.assertEqual(next(r for r in fresh if r['event']['kind'] == 'before')['event'],
                         pristine_inputs[0])
        self.assertEqual(next(r for r in fresh if r['event']['kind'] == 'decision')['event'],
                         pristine_inputs[1])
        self.assertEqual(next(r for r in fresh if r['event']['kind'] == 'after')['event'],
                         pristine_inputs[2])
        self.assertEqual(next(r for r in fresh if r['event']['kind'] == 'grade')['event'],
                         pristine_inputs[3])

        # An edited copy under an acknowledged event ID is a conflict and has
        # no filesystem side effects.
        edited = json.loads(canonical(pristine_inputs[0]))
        edited['data']['requested']['parameters']['threads'] = 100
        before_files = files(f.path)
        with self.assertRaises(Invalid):
            f.j.append(edited)
        self.assertEqual(files(f.path), before_files)

        # Later transitions and a grade correction leave prior decoded values
        # stable. Both old snapshots and the new reads remain independently
        # mutable; none is a live view into the journal.
        saved_old = f.j.records()
        saved_old_bytes = canonical(list(saved_old))
        corrected = grade(verified_positive=8, proof=h('corrected'))
        f.send('correction', {'supersedes': f.hashes['grade'], 'reason': 'synthetic-correction',
                              'grade': corrected})
        self.assertEqual(canonical(list(saved_old)), saved_old_bytes)
        self.assertEqual(canonical(list(first_snapshot)), edited_snapshot_bytes)
        f.begin()
        f.request('denied')
        f.send('after', empty('denied'))
        f.close('stop')
        self.assertEqual(canonical(list(saved_old)), saved_old_bytes)
        self.assertEqual(canonical(list(first_snapshot)), edited_snapshot_bytes)
        reopened = Journal(f.base, f.realm)
        later_tip = f.last
        later_records = reopened.records()
        later_projection = reopened.project()
        saved_later = canonical(list(later_records))
        reopened_before = next(record for record in later_records
                               if record['event']['kind'] == 'before')
        reopened_decision = next(record for record in later_records
                                 if record['event']['kind'] == 'decision')
        reopened_after = next(record for record in later_records
                              if record['event']['kind'] == 'after')
        reopened_grade = next(record for record in later_records
                              if record['event']['kind'] == 'grade')
        reopened_before['event']['data']['requested']['parameters']['threads'] = 123
        reopened_decision['event']['data']['inputs'].append(h('reopened-mutation'))
        reopened_after['event']['data']['result']['resources']['peak_bytes'] = 123
        reopened_grade['event']['data']['uncertainty']['samples'] = 123
        self.assertEqual(reopened.verify(expected_tip=later_tip), later_tip)
        self.assertEqual(reopened.project(), later_projection)
        self.assertEqual(canonical(list(reopened.records())), saved_later)
        self.assertEqual(reopened.append(pristine_inputs[0]), before_receipt)
        self.assertEqual(reopened.project(), f.j.project())
        self.assertEqual(canonical(list(first_snapshot)), edited_snapshot_bytes)
        self.assertEqual(canonical(list(saved_old)), saved_old_bytes)
        self.assertEqual(reopened.records()[-1]['event']['kind'], 'next_decision')
        self.assertEqual(len(later_records), len(saved_old) + 6)


    def test_transient_tip_and_log_read_errors_are_integrity_failures(self):
        real_fdopen = os.fdopen

        class FaultStream:
            def __init__(self, stream, fault, target):
                self.stream, self.fault, self.target = stream, fault, target
                self.log_lines = 0

            def __enter__(self):
                self.stream.__enter__()
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def read(self, size=-1):
                if self.target == 'tip' and self.fault == 'tip':
                    raise OSError(errno.EIO, 'synthetic tip read failure')
                if self.target == 'log' and self.fault == 'tail':
                    raise OSError(errno.EIO, 'synthetic tail read failure')
                return self.stream.read(size)

            def readline(self, size=-1):
                if self.target == 'log' and self.fault == 'record':
                    raise OSError(errno.EIO, 'synthetic record read failure')
                result = self.stream.readline(size)
                if self.target == 'log':
                    self.log_lines += 1
                return result

        for fault in ('tip', 'record', 'tail'):
            for operation in ('verify', 'project', 'append', 'recover'):
                with self.subTest(fault=fault, operation=operation):
                    f = self.new()
                    if fault != 'tail':
                        f.send('before', context())
                    before = files(f.path)
                    log = f.path / 'events.jsonl'
                    tip = f.path / 'tip.json'

                    def faulty_fdopen(fd, mode='r', *args, **kwargs):
                        stream = real_fdopen(fd, mode, *args, **kwargs)
                        try:
                            st = os.fstat(fd)
                            which = ('tip' if os.path.samestat(st, tip.stat()) else
                                     'log' if os.path.samestat(st, log.stat()) else None)
                        except FileNotFoundError:
                            which = None
                        return FaultStream(stream, fault, which) if which else stream

                    j = Journal(f.base, f.realm)
                    with patch.object(storage.os, 'fdopen', faulty_fdopen), \
                            self.assertRaises(IntegrityError):
                        if operation == 'append':
                            j.append(f.event('before', context()))
                        else:
                            getattr(j, operation)()
                    self.assertEqual(files(f.path), before)
                    # A fresh opener proves the failed read released the lock.
                    clean = Journal(f.base, f.realm)
                    self.assertEqual(clean.verify(), clean.recover())
                    if fault == 'tail':
                        self.assertEqual(clean.records(), ())

    def test_prepared_partial_tail_read_error_preserves_bytes_and_recovers_once(self):
        f = self.new()
        event = f.event('before', context())
        self.child(_CRASH, f.base, 'partial', stdin=canonical(event), expected=73)
        before = files(f.path)
        tip_path, log_path = f.path / 'tip.json', f.path / 'events.jsonl'
        real_fdopen = os.fdopen

        def faulty_fdopen(fd, mode='r', *args, **kwargs):
            stream = real_fdopen(fd, mode, *args, **kwargs)
            if os.path.samestat(os.fstat(fd), log_path.stat()):
                class BrokenTail:
                    def __enter__(self):
                        stream.__enter__()
                        return self

                    def __exit__(self, *args):
                        return stream.__exit__(*args)

                    def readline(self, size=-1):
                        return stream.readline(size)

                    def read(self, size=-1):
                        raise OSError(errno.EIO, 'synthetic prepared tail read failure')
                return BrokenTail()
            return stream

        cold = Journal(f.base, f.realm)
        with patch.object(storage.os, 'fdopen', faulty_fdopen), \
                self.assertRaises(IntegrityError):
            cold.recover()
        self.assertEqual(files(f.path), before)
        cold = Journal(f.base, f.realm)
        with self.assertRaises(Interrupted):
            cold.verify()
        expected = cold.recover()
        self.assertEqual(cold.recover(), expected)
        self.assertEqual(cold.verify(expected_tip=expected), expected)
        self.assertEqual(cold.records()[0]['event'], event)
        self.assertEqual(len(cold.records()), 1)

    def test_sibling_checkpoint_pins_and_file_substitution(self):
        source = self.new()
        source.begin()
        checkpoint = source.j.verify()

        branches = {}
        for name, reason in (('left', 'left-branch'), ('right', 'rght-branch')):
            base = self.area / f'sibling-{name}'
            base.mkdir(mode=0o700)
            shutil.copytree(source.path, base / 'fixture')
            journal = Journal(base, 'fixture')
            event = source.event('decision', decision('measure_once'))
            event['data']['reason'] = reason
            head = journal.append(event)
            branches[name] = (base, journal, head)

        left_base, left, left_head = branches['left']
        right_base, right, right_head = branches['right']
        left = Journal(left_base, 'fixture')
        right = Journal(right_base, 'fixture')
        self.assertEqual(left_head, left.verify())
        self.assertEqual(right_head, right.verify())
        self.assertNotEqual(left_head, right_head)
        self.assertEqual((left_base / 'fixture' / 'events.jsonl').stat().st_size,
                         (right_base / 'fixture' / 'events.jsonl').stat().st_size)
        self.assertEqual(left.records()[-1]['seq'], right.records()[-1]['seq'])
        self.assertEqual(left.verify(expected_tip=left_head), left_head)
        self.assertEqual(right.verify(expected_tip=right_head), right_head)
        with self.assertRaises(IntegrityError):
            left.verify(expected_tip=right_head)
        with self.assertRaises(IntegrityError):
            right.verify(expected_tip=left_head)

        # A complete sibling snapshot is internally valid, but it cannot satisfy
        # an independently retained checkpoint from the other branch.
        sibling = self.area / 'sibling-complete-snapshot'
        sibling.mkdir(mode=0o700)
        shutil.copytree(right_base / 'fixture', sibling / 'fixture')
        complete = Journal(sibling, 'fixture')
        self.assertEqual(complete.verify(), right_head)
        with self.assertRaises(IntegrityError):
            complete.verify(expected_tip=left_head)

        # Replacing just one file from the sibling makes each operation fail
        # closed and leave the substituted pair exactly as it was.
        for exchanged in ('tip.json', 'events.jsonl'):
            with self.subTest(exchanged=exchanged):
                base = self.area / f'sibling-only-{exchanged.replace(".", "-")}'
                base.mkdir(mode=0o700)
                shutil.copytree(left_base / 'fixture', base / 'fixture')
                root = base / 'fixture'
                shutil.copyfile(right_base / 'fixture' / exchanged, root / exchanged)
                cold = Journal(base, 'fixture')
                before = files(root)
                for operation in (cold.verify, cold.project, cold.recover):
                    with self.assertRaises(IntegrityError):
                        operation()
                    self.assertEqual(files(root), before)

    def test_prepared_branch_rejects_conflicting_sibling_suffix_and_matching_control(self):
        common = self.new()
        common.begin()
        checkpoint = common.j.verify()
        branches = {}
        for name, reason in (('prepared', 'left-branch'), ('control', 'rght-branch')):
            base = self.area / f'prepared-sibling-{name}'
            base.mkdir(mode=0o700)
            shutil.copytree(common.path, base / 'fixture')
            journal = Journal(base, 'fixture')
            event = common.event('decision', decision('measure_once'))
            event['data']['reason'] = reason
            branches[name] = (base, journal, event)

        prepared_base, prepared, pending = branches['prepared']
        sibling_base, sibling, sibling_event = branches['control']
        self.assertEqual(len(canonical(pending)), len(canonical(sibling_event)))
        sibling.append(sibling_event)
        self.child(_CRASH, prepared_base, 'prepared', stdin=canonical(pending), expected=73)
        prepared_root = prepared_base / 'fixture'
        (prepared_root / 'events.jsonl').write_bytes(
            (sibling_base / 'fixture' / 'events.jsonl').read_bytes())
        before = files(prepared_root)
        recovering = Journal(prepared_base, 'fixture')
        for operation in (recovering.verify, recovering.project, recovering.recover):
            with self.assertRaises(IntegrityError):
                operation()
            self.assertEqual(files(prepared_root), before)

        # The same prepare paired with its own matching suffix is recoverable.
        control_base = self.area / 'prepared-sibling-matching-control'
        control_base.mkdir(mode=0o700)
        shutil.copytree(common.path, control_base / 'fixture')
        matching = Journal(control_base, 'fixture')
        self.child(_CRASH, control_base, 'prepared', stdin=canonical(pending), expected=73)
        result = matching.recover()
        self.assertEqual(matching.verify(expected_tip=result), result)
        self.assertNotEqual(result, checkpoint)

    def test_next_files_are_never_authoritative_and_writes_replace_only_their_own(self):
        f = self.new(seed_proofs=False)
        head = f.begin()
        other = self.new(seed_proofs=False)
        other.begin()
        alternative = (other.path / 'tip.json').read_bytes()
        root_next, raw_next = f.path / '.next', f.path / 'raw' / '.next'
        raw_scratch = b'synthetic:unrelated-raw-scratch'
        root_next.write_bytes(alternative)
        raw_next.write_bytes(raw_scratch)
        cold = Journal(f.base, f.realm)
        self.assertEqual(cold.verify(), head)
        self.assertEqual(cold.records()[-1]['digest'], head)
        self.assertEqual(root_next.read_bytes(), alternative)
        self.assertEqual(raw_next.read_bytes(), raw_scratch)

        event = f.event('decision', decision('abstain', head))
        appended = cold.append(event)
        self.assertFalse(root_next.exists())
        self.assertEqual(raw_next.read_bytes(), raw_scratch)
        self.assertEqual(Journal(f.base, f.realm).verify(), appended)

        pending = self.new(seed_proofs=False)
        pending.begin()
        pending_event = pending.event('decision', decision('abstain', pending.last))
        self.child(_CRASH, pending.base, 'partial', stdin=canonical(pending_event), expected=73)
        pending_root, pending_raw = pending.path / '.next', pending.path / 'raw' / '.next'
        pending_root.write_bytes(alternative)
        pending_raw.write_bytes(raw_scratch)
        reopening = Journal(pending.base, pending.realm)
        with self.assertRaises(Interrupted):
            reopening.verify()
        with self.assertRaises(Interrupted):
            reopening.records()
        recovered = reopening.recover()
        self.assertEqual(reopening.verify(), recovered)
        self.assertEqual(reopening.records()[-1]['event'], pending_event)
        self.assertFalse(pending_root.exists())
        self.assertEqual(pending_raw.read_bytes(), raw_scratch)

        evidence = b'synthetic:missing-evidence-bytes'
        evidence_key = sha256(evidence).hexdigest()
        evidence_flow = self.new(seed_proofs=False)
        evidence_flow.begin()
        evidence_flow.send('decision', decision('measure_once', evidence_flow.last))
        evidence_flow.j.put_raw(evidence)
        evidence_flow.send('authority', {'status': 'granted', 'proof': evidence_key})
        (evidence_flow.path / 'raw' / evidence_key).unlink()
        evidence_raw, evidence_root = evidence_flow.path / 'raw' / '.next', evidence_flow.path / '.next'
        evidence_raw.write_bytes(evidence)
        evidence_root.write_bytes(alternative)
        missing = Journal(evidence_flow.base, evidence_flow.realm)
        with self.assertRaises(IntegrityError):
            missing.verify()
        with self.assertRaises(IntegrityError):
            missing._read_raw(evidence_key)
        self.assertEqual(missing.put_raw(evidence), evidence_key)
        self.assertEqual((evidence_flow.path / 'raw' / evidence_key).read_bytes(), evidence)
        self.assertFalse(evidence_raw.exists())
        self.assertEqual(evidence_root.read_bytes(), alternative)
        self.assertEqual(missing.verify(), evidence_flow.j.verify())

        for damage in ('absent', 'corrupt'):
            with self.subTest(damage=damage):
                broken = self.new(seed_proofs=False)
                broken.begin()
                original = (broken.path / 'tip.json').read_bytes()
                named = broken.path / 'tip.json'
                if damage == 'absent':
                    named.unlink()
                else:
                    named.write_bytes(b'{broken')
                (broken.path / '.next').write_bytes(original)
                with self.assertRaises(IntegrityError):
                    Journal(broken.base, broken.realm).verify()

    def test_create_failure_boundaries_leave_uninitialized_realms(self):
        # Each initialization gets its own base. Faults are matched by inode so
        # unrelated file and directory syncs cannot accidentally trigger them.
        fsync = os.fsync
        for boundary in ('parent', 'log', 'tip_file'):
            with self.subTest(boundary=boundary):
                base = self.area / f'create-{boundary}'
                base.mkdir(mode=0o700)
                root = base / 'fixture'
                log = root / 'events.jsonl'
                next_tip = root / '.next'
                calls = 0

                def fail_target(fd):
                    nonlocal calls
                    target = {'parent': base, 'log': log, 'tip_file': next_tip}[boundary]
                    try:
                        matched = os.path.samestat(os.fstat(fd), target.stat())
                    except FileNotFoundError:
                        matched = False
                    if matched:
                        calls += 1
                        raise OSError(errno.EIO, f'synthetic {boundary} sync failure')
                    fsync(fd)

                with patch.object(os, 'fsync', fail_target), self.assertRaisesRegex(
                        OSError, f'{boundary} sync failure'):
                    Journal.create(base, 'fixture')
                self.assertEqual(calls, 1)
                self.assertTrue(root.exists())
                if boundary == 'parent':
                    self.assertFalse(log.exists())
                    self.assertFalse((root / 'tip.json').exists())
                    self.assertFalse((root / 'raw').exists())
                elif boundary == 'log':
                    self.assertEqual(log.read_bytes(), b'')
                    self.assertFalse((root / 'tip.json').exists())
                else:
                    self.assertEqual(log.read_bytes(), b'')
                    self.assertFalse((root / 'tip.json').exists())
                    self.assertTrue(next_tip.exists())

                # A partial realm is never treated as a new empty history and
                # exclusive initialization cannot overwrite it.
                with self.assertRaises(FileExistsError):
                    Journal.create(base, 'fixture')
                cold = Journal(base, 'fixture')
                with self.assertRaises((IntegrityError, FileNotFoundError)):
                    cold.verify()

                # The parent failure happened before locking; later failures
                # happened under the realm lock, which must be released.
                if boundary != 'parent':
                    with cold._locked():
                        pass

    def test_create_visible_genesis_rename_sync_failure_is_recoverable(self):
        base = self.area / 'create-visible-genesis'
        base.mkdir(mode=0o700)
        root = base / 'fixture'
        fsync = os.fsync
        root_syncs = 0

        def fail_after_genesis_rename(fd):
            nonlocal root_syncs
            if root.exists() and os.path.samestat(os.fstat(fd), root.stat()):
                root_syncs += 1
                # First root sync is the genesis tip rename's directory sync.
                raise OSError(errno.EIO, 'synthetic genesis directory sync failure')
            fsync(fd)

        with patch.object(os, 'fsync', fail_after_genesis_rename), self.assertRaisesRegex(
                OSError, 'genesis directory sync failure'):
            Journal.create(base, 'fixture')
        self.assertEqual(root_syncs, 1)
        self.assertTrue((root / 'events.jsonl').is_file())
        self.assertTrue((root / 'tip.json').is_file())
        self.assertFalse(any((root / 'raw').iterdir()))

        cold = Journal(base, 'fixture')
        original = cold.verify()
        self.assertEqual(cold.records(), ())
        self.assertEqual(cold.recover(), original)
        self.assertEqual(cold.verify(expected_tip=original), original)
        self.assertEqual(cold.records(), ())
        with self.assertRaises(FileExistsError):
            Journal.create(base, 'fixture')
        # Reopening and recovery both release their directory locks.
        with cold._locked():
            pass

    def test_maximum_canonical_event_and_wrapped_recovery(self):
        f = self.new()

        def bounded_before():
            # Full maps with distinct, legal identifiers, all within the 128
            # character wire bound.
            width = 100
            seeds = {f'seed-{i:03d}-' + 's' * (width - 9): i for i in range(128)}
            inputs = {f'input-{i:03d}-' + 'i' * (width - 10): h('input')
                      for i in range(128)}
            params = {f'treat-{i:03d}-' + 't' * (width - 10): 'v' * width
                      for i in range(128)}
            data = {
                'request_id': 'r' * 128, 'session_id': 's' * 128,
                'transaction_id': 't' * 128, 'plan_id': 'P99',
                'plan_digest': h('plan'), 'registry_id': h('registry'),
                'build_id': h('candidate'), 'release_id': h('release'),
                'lane': 'l' * 128, 'controller_id': 'synthetic-controller',
                'controller_sha256': h('controller'), 'device_group': 'g' * 128,
                'seeds': seeds, 'inputs': inputs,
                'environment_sha256': h('environment'),
                'model': {'route': 'm' * 128, 'revision': h('revision')},
                'requested': {'profile': 'p' * 128, 'parameters': params},
                'budget': {'occupied_ns': 5_000_000_000, 'peak_bytes': 1024},
            }
            event = f.event('before', data)
            remaining = MAX_EVENT - len(canonical(event))
            self.assertGreater(remaining, 0)
            # Grow treatment map key/value identifiers; canonical JSON adds
            # exactly one byte for each ASCII identifier byte.
            for i in range(128):
                if not remaining:
                    break
                key = next(k for k in params if k.startswith(f'treat-{i:03d}-'))
                # Leave one character of headroom for the legal +1-byte
                # sibling below.
                add = min(remaining, 127 - len(key))
                if add:
                    del params[key]
                    params[key + 'k' * add] = 'v' * width
                    remaining -= add
                if not remaining:
                    break
                key = next(k for k in params if k.startswith(f'treat-{i:03d}-'))
                value = params[key]
                add = min(remaining, 128 - len(value))
                if add:
                    params[key] = value + 'v' * add
                    remaining -= add
            self.assertEqual(remaining, 0)
            return f.event('before', data)

        event = bounded_before()
        self.assertEqual(len(canonical(event)), MAX_EVENT)
        larger = json.loads(canonical(event))
        first_key = next(iter(larger['data']['requested']['parameters']))
        value = larger['data']['requested']['parameters'].pop(first_key)
        if len(value) < 128:
            larger['data']['requested']['parameters'][first_key] = value + 'v'
        else:
            larger['data']['requested']['parameters'][first_key + 'k'] = value
        self.assertEqual(len(canonical(larger)), MAX_EVENT + 1)
        with patch.object(schema, 'MAX_EVENT', MAX_EVENT + 1):
            schema.validate(larger)

        before = files(f.path)
        with self.assertRaisesRegex(Invalid, 'oversize event'):
            f.j.append(larger)
        self.assertEqual(files(f.path), before)

        head = f.j.append(event)
        self.assertEqual(len(f.j.records()), 1)
        snapshot = files(f.path)
        cold = Journal(f.base, f.realm)
        self.assertEqual(cold.verify(), head)
        self.assertEqual(cold.append(event), head)
        self.assertEqual(files(f.path), snapshot)

        # The record wraps the event in chain metadata, making the prepared tip
        # larger than MAX_EVENT. Recovery must consume it exactly once.
        interrupted = self.new()
        pending_event = interrupted.event('before', event['data'])
        self.child(_CRASH, interrupted.base, 'prepared', stdin=canonical(pending_event),
                   expected=73)
        wrapped_tip = (interrupted.path / 'tip.json').read_bytes()
        self.assertGreater(len(wrapped_tip), MAX_EVENT)
        j = Journal(interrupted.base, interrupted.realm)
        with self.assertRaises(Interrupted):
            j.verify()
        recovered = j.recover()
        self.assertEqual(j.append(pending_event), recovered)
        self.assertEqual(len(j.records()), 1)
        self.assertEqual(j.verify(), recovered)
        self.assertEqual(self.child(_REBUILD, interrupted.base, recovered), j.project())

    def test_deterministic_two_pass_and_clean_interpreters(self):
        rebuilt = []
        for _ in range(2):
            f = self.new()
            f.complete()
            f.send('correction', {'supersedes': f.hashes['grade'], 'reason': 'synthetic',
                                  'grade': grade(verified_positive=3, proof=h('corrected'))})
            f.close('hold')
            f.begin()
            f.request('denied')
            f.send('after', empty('denied'))
            f.close()
            snapshot = files(f.path)
            a = f.j.project()
            b = Journal(f.base, 'fixture').project()
            cold = self.child(_REBUILD, f.base, f.last)
            self.assertEqual(a, b)
            self.assertEqual(a, cold)
            self.assertEqual(files(f.path), snapshot)
            self.assertEqual(json.loads(cold)['history'][0]['verified_positive'], 3)
            self.assertEqual(json.loads(cold)['history'][1]['outcome'], 'denied')
            rebuilt.append(cold)
        self.assertEqual(*rebuilt)
        print('Synthetic cold projection:', len(rebuilt[0]), 'bytes, sha256',
              sha256(rebuilt[0]).hexdigest())

    def test_record_hashes_tip_and_private_permissions(self):
        f = self.new()
        f.complete()
        prev = None
        for i, rec in enumerate(f.j.records(), 1):
            self.assertEqual(rec['seq'], i)
            self.assertEqual(rec['schema_sha256'], SCHEMA_DIGEST)
            self.assertEqual(rec['payload_sha256'], digest(rec['event']['data']))
            if prev is not None:
                self.assertEqual(rec['previous'], prev)
            prev = rec.pop('digest')
            self.assertEqual(digest(rec), prev)
        self.assertEqual(f.j.verify(), prev)
        log, anchor = f.path / 'events.jsonl', f.path / 'tip.json'
        self.assertNotEqual(log.stat().st_ino, anchor.stat().st_ino)
        tip = json.loads(anchor.read_bytes())['body']
        self.assertEqual((tip['digest'], tip['size'], tip['pending']),
                         (prev, log.stat().st_size, None))
        self.assertNotIn(b'synthetic:basis', log.read_bytes())
        for p in [f.path, *f.path.rglob('*')]:
            self.assertEqual(p.stat().st_mode & 0o077, 0)

    def test_referenced_raw_object_must_remain_private_and_single_linked(self):
        blob = b'synthetic:referenced-durable-evidence'
        key = sha256(blob).hexdigest()

        def object_state(path):
            st = path.lstat()
            if path.is_symlink():
                detail = os.readlink(path)
            elif path.is_file():
                detail = path.read_bytes()
            else:
                detail = tuple(sorted(p.name for p in path.iterdir()))
            return st.st_ino, st.st_mode, st.st_nlink, detail

        for fault in ('second hard link', 'matching symlink', 'group readable', 'directory'):
            with self.subTest(fault=fault):
                f = self.new()
                f.j.put_raw(blob)
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                pinned = f.send('authority', {'status': 'granted', 'proof': key})
                original_projection = f.j.project()
                obj = f.path / 'raw' / key
                log = f.path / 'events.jsonl'
                tip = f.path / 'tip.json'
                journal_bytes = (log.read_bytes(), tip.read_bytes())
                spare = self.area / f'{fault.replace(" ", "-")}-{self.i}'

                if fault == 'second hard link':
                    os.link(obj, spare)
                elif fault == 'matching symlink':
                    obj.unlink()
                    obj.symlink_to(spare)
                    spare.write_bytes(blob)
                    spare.chmod(0o600)
                elif fault == 'group readable':
                    obj.chmod(0o640)
                else:
                    obj.unlink()
                    obj.mkdir(mode=0o700)

                cold = Journal(f.base, f.realm)
                unsafe_state = object_state(obj)
                for action in (cold.verify, cold.project, lambda: cold.put_raw(blob)):
                    with self.assertRaises(IntegrityError):
                        action()
                    self.assertEqual((log.read_bytes(), tip.read_bytes()), journal_bytes)
                    self.assertEqual(object_state(obj), unsafe_state)
                self.assertEqual(cold.records()[-1]['digest'], pinned)

                if fault == 'second hard link':
                    spare.unlink()
                elif fault == 'matching symlink':
                    obj.unlink()
                    spare.unlink()
                    obj.write_bytes(blob)
                    obj.chmod(0o600)
                elif fault == 'group readable':
                    obj.chmod(0o600)
                else:
                    obj.rmdir()
                    obj.write_bytes(blob)
                    obj.chmod(0o600)
                self.assertEqual(cold.verify(expected_tip=pinned), pinned)
                self.assertEqual(cold.project(), original_projection)

        # A genuinely absent reference is projected as missing; it is not an
        # integrity failure. records() still verifies the private chain alone.
        f = self.new()
        f.j.put_raw(blob)
        f.begin()
        f.send('decision', decision('measure_once', f.last))
        pinned = f.send('authority', {'status': 'granted', 'proof': key})
        obj = f.path / 'raw' / key
        obj.unlink()
        cold = Journal(f.base, f.realm)
        self.assertEqual(cold.records()[-1]['digest'], pinned)
        self.assertEqual(cold.project(), f.j.project())
        self.assertTrue(json.loads(cold.project())['history'][-1]['missing_raw'])
        with self.assertRaises(IntegrityError):
            cold.verify(expected_tip=pinned)

    def test_fractured_or_reordered_log_never_self_heals(self):
        f = self.new()
        f.begin()
        f.request()
        p = f.path / 'events.jsonl'
        lines = p.read_bytes().splitlines(keepends=True)
        whole = b''.join(lines)
        for broken in (whole[:-1], b''.join(lines[:-1]), b''.join(reversed(lines)),
                       whole + lines[-1], whole + b'?', whole.replace(b'synthetic', b'Synthetic', 1),
                       whole.replace(b'{', b'{"seq":1,', 1)):
            p.write_bytes(broken)
            with self.assertRaises(IntegrityError):
                f.j.verify()
            with self.assertRaises(IntegrityError):
                f.j.recover()
            with self.assertRaises(IntegrityError):
                f.j.project()
            self.assertEqual(p.read_bytes(), broken)
        p.write_bytes(whole)
        self.assertEqual(f.j.verify(), f.last)

    def test_rehashed_log_does_not_override_independent_tip(self):
        f = self.new()
        f.begin()
        p = f.path / 'events.jsonl'
        r = json.loads(p.read_bytes())
        r['event']['data']['lane'] = 'synthetic-xxxx'
        r['payload_sha256'] = digest(r['event']['data'])
        del r['digest']
        r['digest'] = digest(r)
        self.assertEqual(len(canonical(r)) + 1, p.stat().st_size)
        p.write_bytes(canonical(r) + b'\n')
        with self.assertRaises(IntegrityError):
            f.j.verify()

    def test_external_pin_detects_whole_snapshot_rollback(self):
        f = self.new()
        first = f.begin()
        snapshot = {p: p.read_bytes() for p in (f.path / 'tip.json', f.path / 'events.jsonl')}
        f.request()
        for p, blob in snapshot.items():
            p.write_bytes(blob)
        self.assertEqual(f.j.verify(), first)
        with self.assertRaises(IntegrityError):
            f.j.verify(expected_tip=f.last)

    def test_external_pin_requires_plain_lowercase_sha256_without_side_effects(self):
        f = self.new()
        earlier = f.begin()
        f.request()
        current = f.last

        class PermissiveString(str):
            def __eq__(self, other):
                return True

        class PermissiveComparator:
            def __eq__(self, other):
                return True

        rejected = (
            PermissiveString('not a checkpoint'),
            PermissiveComparator(),
            '', 'a' * 63, 'a' * 65, 'g' * 64, current.upper(),
            earlier,  # A well-formed pin for an earlier tip is still a mismatch.
        )
        byte_paths = (f.path / 'events.jsonl', f.path / 'tip.json')
        for journal in (f.j, Journal(f.base, f.realm)):
            snapshot = tuple(path.read_bytes() for path in byte_paths)
            for pin in rejected:
                with self.subTest(pin_type=type(pin).__name__, pin=repr(pin)[:70]):
                    with self.assertRaises(IntegrityError):
                        journal.verify(expected_tip=pin)
                    self.assertEqual(tuple(path.read_bytes() for path in byte_paths), snapshot)
            self.assertEqual(journal.verify(expected_tip=current), current)
            self.assertEqual(tuple(path.read_bytes() for path in byte_paths), snapshot)

    def test_missing_or_corrupt_tip_cannot_reset(self):
        f = self.new()
        f.begin()
        tip = f.path / 'tip.json'
        tip.write_bytes(tip.read_bytes()[:-2])
        with self.assertRaises(IntegrityError):
            f.j.verify()
        tip.unlink()
        with self.assertRaises(IntegrityError):
            f.j.append(f.event('decision', decision('abstain')))
        with self.assertRaises(IntegrityError):
            f.j.recover()
        with self.assertRaises(FileExistsError):
            Journal.create(f.base, 'fixture')
        self.assertFalse(tip.exists())

    def test_intact_checkpoint_with_inconsistent_committed_metadata_is_rejected(self):
        f = self.new()
        first_head = f.begin()
        first_checkpoint = (f.path / 'tip.json').read_bytes()
        f.send('decision', decision('measure_once', first_head))
        head = f.last
        journal = Journal(f.base, f.realm)
        log_path, tip_path = f.path / 'events.jsonl', f.path / 'tip.json'
        original_log, original_tip = log_path.read_bytes(), tip_path.read_bytes()
        projection = journal.project()
        first_boundary = len(original_log.splitlines(keepends=True)[0])

        def checkpoint(mutator):
            wrapper = json.loads(original_tip)
            mutator(wrapper['body'])
            wrapper['checksum'] = digest(wrapper['body'])
            return canonical(wrapper) + b'\n'

        mutations = {
            'size inside a line': checkpoint(lambda body: body.__setitem__('size', body['size'] - 1)),
            'size at earlier record boundary with later tail': checkpoint(
                lambda body: body.__setitem__('size', first_boundary)),
            'size past EOF': checkpoint(
                lambda body: body.__setitem__('size', len(original_log) + 1)),
            'incorrect sequence': checkpoint(
                lambda body: body.__setitem__('seq', body['seq'] + 1)),
            'mismatched header': checkpoint(
                lambda body: body['header'].__setitem__('realm', 'live')),
            'unexpected body member': checkpoint(
                lambda body: body.__setitem__('unexpected', 'synthetic')),
            # This is a valid old tip body and checksum, but the journal has
            # since acquired another committed record.
            'stale earlier checkpoint over longer log': first_checkpoint,
        }
        for name, damaged_tip in mutations.items():
            with self.subTest(checkpoint=name):
                tip_path.write_bytes(damaged_tip)
                before = (log_path.read_bytes(), tip_path.read_bytes())
                cold = Journal(f.base, f.realm)
                valid_event = f.event('decision', decision('abstain', head))
                operations = (
                    cold.verify,
                    cold.records,
                    cold.project,
                    cold.recover,
                    lambda: cold.append(valid_event),
                )
                for operation in operations:
                    with self.assertRaises(IntegrityError):
                        operation()
                    self.assertEqual((log_path.read_bytes(), tip_path.read_bytes()), before)

                log_path.write_bytes(original_log)
                tip_path.write_bytes(original_tip)
                self.assertEqual(cold.verify(expected_tip=head), head)
                self.assertEqual(cold.project(), projection)

    def test_raw_corruption_not_overwritten_or_exported(self):
        f = self.new('live')
        f.complete()
        review = f.review()
        raw = f.path / 'raw' / h('readback')
        raw.write_bytes(b'synthetic:tamper')
        with self.assertRaises(IntegrityError):
            f.j.verify()
        with self.assertRaises(IntegrityError):
            f.j.project(review)
        with self.assertRaises(IntegrityError):
            f.j.put_raw(b'synthetic:readback')
        self.assertEqual(raw.read_bytes(), b'synthetic:tamper')

    def test_identical_raw_digest_is_isolated_between_realms(self):
        base = self.area / 'shared-private-base'
        base.mkdir(mode=0o700)
        fixture = Flow(base, 'fixture', seed_proofs=False)
        live = Flow(base, 'live', seed_proofs=False)
        blob = b'synthetic:shared-grant-proof'
        key = sha256(blob).hexdigest()
        for flow in (fixture, live):
            for tag in ('lease', 'entry', 'armed', 'binding', 'basis', 'readback',
                        'restore', 'grade', 'long_run', 'confirm'):
                flow.j.put_raw(('synthetic:' + tag).encode())

        # Start each attempt and prove that an object in the neighboring realm
        # does not satisfy append. A refused append leaves the log and tip alone.
        for flow in (fixture, live):
            flow.begin()
            flow.send('decision', decision('measure_once', flow.last))
        fixture.j.put_raw(blob)
        self.assertEqual(fixture.j._read_raw(key), blob)
        fixture_state = files(fixture.path)
        live_state = files(live.path)
        with self.assertRaises(Invalid):
            live.send('authority', {'status': 'granted', 'proof': key})
        self.assertEqual(files(fixture.path), fixture_state)
        self.assertEqual(files(live.path), live_state)

        # Give both journals independent copies of the exact same bytes, then
        # complete valid attempts and capture their distinct durable heads.
        fixture.j.put_raw(blob)
        live.j.put_raw(blob)
        self.assertEqual(fixture.j._read_raw(key), blob)
        self.assertEqual(live.j._read_raw(key), blob)
        for flow in (fixture, live):
            flow.send('authority', {'status': 'granted', 'proof': key})
            flow.lease()
            flow.arm_snapshot()
            flow.action()
            flow.send('after', flow.result())
            flow.restore()
            flow.send('grade', grade())
            flow.confirm()
            flow.close('retain')

        heads = {flow.realm: flow.j.verify() for flow in (fixture, live)}
        self.assertNotEqual(heads['fixture'], heads['live'])
        projections = {flow.realm: flow.j.project() for flow in (fixture, live)}
        histories = {flow.realm: flow.j.records() for flow in (fixture, live)}
        fixture_object = fixture.path / 'raw' / key
        live_object = live.path / 'raw' / key
        self.assertNotEqual(fixture_object.stat().st_ino, live_object.stat().st_ino)
        live_bytes = live_object.read_bytes()

        # Removal is realm local: raw lookup and projection report the missing
        # proof only for that realm, while the neighbor remains verifiable.
        fixture_object.unlink()
        with self.assertRaises(IntegrityError):
            Journal(base, 'fixture').verify(expected_tip=heads['fixture'])
        self.assertTrue(json.loads(Journal(base, 'fixture').project())['history'][-1]['missing_raw'])
        with self.assertRaises(IntegrityError):
            Journal(base, 'fixture')._read_raw(key)
        self.assertEqual(Journal(base, 'fixture').records(), histories['fixture'])
        healthy = Journal(base, 'live')
        self.assertEqual(healthy.verify(expected_tip=heads['live']), heads['live'])
        self.assertEqual(healthy.project(), projections['live'])
        self.assertEqual(healthy._read_raw(key), blob)
        self.assertEqual(healthy.records(), histories['live'])

        # Wrong bytes are corruption rather than absence. Restore the exact
        # fixture object and reopen both journals at their original heads.
        fixture.j.put_raw(blob)
        fixture_object.write_bytes(b'synthetic:corrupt-shared-proof')
        with self.assertRaises(IntegrityError):
            Journal(base, 'fixture').verify(expected_tip=heads['fixture'])
        with self.assertRaises(IntegrityError):
            Journal(base, 'fixture').project()
        with self.assertRaises(IntegrityError):
            Journal(base, 'fixture')._read_raw(key)
        self.assertEqual(healthy.verify(expected_tip=heads['live']), heads['live'])
        self.assertEqual(healthy._read_raw(key), blob)
        self.assertEqual(live_object.read_bytes(), live_bytes)
        with self.assertRaises(IntegrityError):
            fixture.j.put_raw(blob)  # never repairs a corrupt named object
        self.assertEqual(fixture_object.read_bytes(), b'synthetic:corrupt-shared-proof')
        fixture_object.unlink()
        self.assertEqual(fixture.j.put_raw(blob), key)
        reopened_fixture = Journal(base, 'fixture')
        reopened_live = Journal(base, 'live')
        self.assertEqual(reopened_fixture.verify(expected_tip=heads['fixture']), heads['fixture'])
        self.assertEqual(reopened_live.verify(expected_tip=heads['live']), heads['live'])
        self.assertEqual(reopened_fixture.project(), projections['fixture'])
        self.assertEqual(reopened_live.project(), projections['live'])
        self.assertEqual(reopened_fixture.records(), histories['fixture'])
        self.assertEqual(reopened_live.records(), histories['live'])
        self.assertEqual(reopened_fixture._read_raw(key), blob)
        self.assertEqual(reopened_live._read_raw(key), blob)
    def test_multiblock_private_proof_reads_fail_closed_and_retry_exactly(self):
        # Exercise both sides of the block edge through the ordinary fixture
        # flow, then reopen and read the exact proof bytes back.
        for size in (65535, 65536, 65537):
            with self.subTest(boundary_size=size):
                boundary_proof = bytes((i * 13 + 5) % 256 for i in range(size))
                boundary = self.new()
                boundary_key = boundary.j.put_raw(boundary_proof)
                boundary.begin()
                boundary.send('decision', decision('measure_once', boundary.last))
                boundary.send('authority', {'status': 'granted', 'proof': boundary_key})
                reopened = Journal(boundary.base, boundary.realm)
                self.assertEqual(reopened._read_raw(boundary_key), boundary_proof)

        # Distinct blocks make a later-block mutation observable, and the short
        # tail exercises EOF handling after more than one successful read.
        first = bytes((i * 17 + 3) % 256 for i in range(65536))
        second = bytes((i * 29 + 11) % 256 for i in range(65536))
        proof = first + second + b'synthetic-private-tail'
        key = sha256(proof).hexdigest()

        f = self.new()
        self.assertEqual(f.j.put_raw(proof), key)
        f.begin()
        f.send('decision', decision('measure_once', f.last))
        pinned = f.send('authority', {'status': 'granted', 'proof': key})
        cold = Journal(f.base, f.realm)
        obj = f.path / 'raw' / key
        original_stat = obj.stat()

        # Limit only reads of this proof descriptor. Both presence checking and
        # byte retrieval must loop until EOF, even when every read is short.
        read = os.read

        def short_proof_reads(fd, count):
            if os.path.samestat(os.fstat(fd), original_stat):
                count = min(count, 997)
            return read(fd, count)

        with patch.object(os, 'read', short_proof_reads):
            self.assertEqual(cold._read_raw(key), proof)
            self.assertEqual(cold.verify(expected_tip=pinned), pinned)
            self.assertEqual(cold.put_raw(proof), key)
        self.assertEqual(obj.read_bytes(), proof)

        # Each damaged form is tested from the same committed, pinned history.
        mutations = {
            'later block': first + b'X' + second[1:] + proof[131072:],
            'truncated tail': proof[:-1],
        }
        for damage, broken in mutations.items():
            with self.subTest(damage=damage):
                obj.write_bytes(broken)
                bad_stat = obj.stat()
                for action in (lambda: cold._read_raw(key),
                               lambda: cold.verify(expected_tip=pinned), cold.project):
                    with self.assertRaises(IntegrityError):
                        action()
                # Retrying the original hash must refuse the corrupt existing
                # name and leave its bytes untouched.
                with self.assertRaises(IntegrityError):
                    cold.put_raw(proof)
                self.assertEqual(obj.read_bytes(), broken)
                self.assertTrue(os.path.samestat(bad_stat, obj.stat()))
                obj.write_bytes(proof)
                self.assertEqual(cold.verify(expected_tip=pinned), pinned)
                self.assertEqual(cold._read_raw(key), proof)

        # A read error after one complete block cannot be mistaken for a valid
        # prefix by either reader. Scope the injected error to the proof inode.
        successful = 0
        raw_read = os.read

        def fail_after_first_block(fd, count):
            nonlocal successful
            if os.path.samestat(os.fstat(fd), obj.stat()):
                if successful:
                    raise OSError(errno.EIO, 'synthetic later proof read failure')
                successful += 1
                return raw_read(fd, count)
            return raw_read(fd, count)

        with patch.object(os, 'read', fail_after_first_block):
            for action in (lambda: cold._read_raw(key),
                           lambda: cold.verify(expected_tip=pinned), cold.project):
                successful = 0
                with self.assertRaises(IntegrityError):
                    action()
        self.assertEqual(cold.verify(expected_tip=pinned), pinned)
        self.assertEqual(cold._read_raw(key), proof)
        self.assertEqual(obj.read_bytes(), proof)
        projection = cold.project()
        self.assertNotIn(b'synthetic-private-tail', projection)
        self.assertNotIn(proof, projection)

    def test_raw_retry_requires_directory_sync(self):
        f = self.new()
        raw = f.path / 'raw'
        blob, obj = b'synthetic:retry', raw / h('retry')
        fsync = os.fsync
        attempts = 0

        def fail_twice(fd):
            nonlocal attempts
            if os.path.samestat(os.fstat(fd), raw.stat()):
                self.assertEqual(obj.read_bytes(), blob)  # Rename already visible.
                attempts += 1
                if attempts <= 2:
                    raise OSError('synthetic raw directory sync failure')
            fsync(fd)

        with patch.object(os, 'fsync', fail_twice):
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                f.j.put_raw(blob)
            original = obj.stat()
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                Journal(f.base, f.realm).put_raw(blob)
            self.assertEqual(Journal(f.base, f.realm).put_raw(blob), obj.name)
        self.assertEqual(attempts, 3)
        self.assertTrue(os.path.samestat(original, obj.stat()))

    def test_atomic_replace_failures_leave_authoritative_state_recoverable(self):
        # A failed raw publication is not evidence, even when the .next bytes
        # remain visible. Reopen before checking the reference boundary.
        f = self.new()
        f.begin()
        head = f.send('decision', decision('measure_once', f.last))
        blob = b'synthetic:replace-fault-raw'
        key = sha256(blob).hexdigest()
        raw = f.path / 'raw'
        raw_next = raw / '.next'
        raw_object = raw / key
        replace = os.replace

        def fail_raw(src, dst):
            if os.fspath(dst) == os.fspath(raw_object):
                raise OSError(errno.EIO, 'synthetic raw replace failure')
            replace(src, dst)

        with patch.object(os, 'replace', fail_raw), self.assertRaisesRegex(
                OSError, 'raw replace failure'):
            f.j.put_raw(blob)
        self.assertEqual(raw_next.read_bytes(), blob)
        self.assertFalse(raw_object.exists())
        j = Journal(f.base, f.realm)
        event = f.event('authority', {'status': 'granted', 'proof': key})
        log_before = (f.path / 'events.jsonl').read_bytes()
        tip_before = (f.path / 'tip.json').read_bytes()
        with self.assertRaises(Invalid):
            j.append(event)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), log_before)
        self.assertEqual((f.path / 'tip.json').read_bytes(), tip_before)
        self.assertFalse(raw_object.exists())
        self.assertEqual(j.verify(), head)
        self.assertEqual(j.put_raw(blob), key)
        tip = j.append(event)
        private = raw_object.read_bytes()
        self.assertEqual(private, blob)
        self.assertEqual(j.append(event), tip)
        cold = Journal(f.base, f.realm)
        self.assertEqual(cold.verify(expected_tip=tip), tip)
        self.assertEqual([r['event'] for r in cold.records()].count(event), 1)
        self.assertEqual(raw_object.read_bytes(), blob)

        # Failing the prepare rename must leave both authoritative files at
        # the old head; the scratch tip is not a commit.
        f = self.new()
        head = f.begin()
        event = f.event('decision', decision('abstain', head))
        log = f.path / 'events.jsonl'
        tip_path = f.path / 'tip.json'
        old_log, old_tip = log.read_bytes(), tip_path.read_bytes()

        def fail_prepare(src, dst):
            if os.fspath(dst) == os.fspath(tip_path):
                raise OSError(errno.EIO, 'synthetic prepare replace failure')
            replace(src, dst)

        with patch.object(os, 'replace', fail_prepare), self.assertRaisesRegex(
                OSError, 'prepare replace failure'):
            f.j.append(event)
        next_tip = f.path / '.next'
        self.assertTrue(next_tip.is_file())
        self.assertNotEqual(next_tip.read_bytes(), old_tip)
        self.assertEqual(log.read_bytes(), old_log)
        self.assertEqual(tip_path.read_bytes(), old_tip)
        j = Journal(f.base, f.realm)
        self.assertEqual(j.verify(), head)
        self.assertEqual(j.records()[-1]['digest'], head)
        digest = j.append(event)
        self.assertEqual(j.append(event), digest)
        self.assertEqual(len(j.records()), 2)
        self.assertEqual(Journal(f.base, f.realm).verify(expected_tip=digest), digest)

        # The final rename fails only after the prepared tip and durable log
        # line exist. Reopen must demand explicit recovery before retry.
        f = self.new()
        head = f.begin()
        event = f.event('decision', decision('abstain', head))
        log = f.path / 'events.jsonl'
        tip_path = f.path / 'tip.json'
        old_log = log.read_bytes()
        replacements = 0

        def fail_final(src, dst):
            nonlocal replacements
            if os.fspath(dst) == os.fspath(tip_path):
                replacements += 1
                if replacements == 2:
                    raise OSError(errno.EIO, 'synthetic final replace failure')
            replace(src, dst)

        with patch.object(os, 'replace', fail_final), self.assertRaisesRegex(
                OSError, 'final replace failure'):
            f.j.append(event)
        self.assertEqual(replacements, 2)
        self.assertNotEqual(log.read_bytes(), old_log)
        self.assertTrue((f.path / '.next').is_file())
        prepared_tip = json.loads(tip_path.read_bytes())['body']
        self.assertIsNotNone(prepared_tip['pending'])
        j = Journal(f.base, f.realm)
        with self.assertRaises(Interrupted):
            j.verify()
        with self.assertRaises(Interrupted):
            j.append(event)
        recovered = j.recover()
        self.assertEqual(j.append(event), recovered)
        records = j.records()
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1]['event'], event)
        self.assertEqual(records[-1]['digest'], recovered)
        durable_log = log.read_bytes()
        cold = Journal(f.base, f.realm)
        self.assertEqual(cold.verify(expected_tip=recovered), recovered)
        self.assertEqual(cold.records(), tuple(records))
        self.assertEqual(log.read_bytes(), durable_log)

    def test_realm_binding_aliases_and_isolation(self):
        f = self.new()
        f.complete()
        other = Journal.create(f.base, 'live')
        self.assertEqual(other.records(), ())
        self.assertNotEqual(other.verify(), f.j.verify())
        for name in ('events.jsonl', 'tip.json'):
            (f.base / 'live' / name).write_bytes((f.path / name).read_bytes())
        with self.assertRaises(IntegrityError):
            other.verify()
        with self.assertRaises(Invalid):
            Journal(f.base, '../live')
        alias = self.area / 'alias'
        alias.symlink_to(f.base, target_is_directory=True)
        with self.assertRaises(Invalid):
            Journal(alias, 'fixture')
        link = f.base / 'link'
        link.hardlink_to(f.path / 'events.jsonl')
        with self.assertRaises(IntegrityError):
            f.j.verify()
        link.unlink()
        self.assertEqual(f.last, f.j.verify())

    def test_lock_excludes_a_second_writer(self):
        f = self.new()
        with f.j._locked():
            with self.assertRaises(BlockingIOError):
                Journal(f.base, 'fixture').append(f.event('before', context()))
        self.assertEqual(f.j.records(), ())
        f.begin()
        self.assertEqual(f.j.verify(), f.last)

    def test_busy_lock_rejects_all_storage_operations_without_side_effects(self):
        f, action = self.crash('prepared')
        j = Journal(f.base, 'fixture')
        before = files(f.path)
        holder = subprocess.Popen(
            [sys.executable, '-I', '-B', '-c',
             'import sys; sys.path.insert(0, sys.argv[1])\n' + _HOLD_LOCK,
             str(Path(__file__).resolve().parents[2]), str(f.base)],
            cwd=Path(__file__).resolve().parents[2],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            ready, _, _ = select.select([holder.stdout], [], [], 5)
            self.assertTrue(ready, 'lock holder did not signal readiness')
            self.assertEqual(holder.stdout.readline(), b'READY\n')

            for operation in (
                    lambda: j.put_raw(b'busy-lock-must-not-create-this-object'),
                    j.verify, j.project, j.records, j.recover):
                with self.assertRaises(BlockingIOError):
                    operation()
            self.assertEqual(files(f.path), before)

            # A distinct synthetic realm has an independent directory lock.
            other = Journal.create(f.base, 'live')
            self.assertEqual(other.records(), ())
            self.assertEqual(other.verify(), other.recover())
        finally:
            if holder.poll() is None:
                holder.stdin.write(b'x')
                holder.stdin.flush()
            try:
                holder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                holder.kill()
                holder.wait(timeout=5)
            holder.stdin.close()
            holder.stdout.close()
            holder.stderr.close()

        self.assertEqual(holder.returncode, 0)
        recovered = j.recover()
        self.assertEqual(j.verify(expected_tip=recovered), recovered)
        records = j.records()
        self.assertEqual(len(records), 6)
        self.assertEqual(records[-1]['event'], action)
        self.assertEqual(j.recover(), recovered)
        self.assertEqual(j.records(), records)

    def _spawn_child(self, code, *args):
        repo = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, '-I', '-B', '-c',
               'import sys; sys.path.insert(0, sys.argv[1])\n' + code,
               str(repo), *map(str, args)]
        return subprocess.Popen(
            cmd, cwd=repo, bufsize=0,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _read_child_line(self, proc, *, timeout=5.0):
        deadline = time.monotonic() + timeout
        fd = proc.stdout.fileno()
        buf = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.fail(f'timed out waiting for child output (partial={bytes(buf)!r})')
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                self.fail(f'timed out waiting for child output (partial={bytes(buf)!r})')
            chunk = os.read(fd, 1)
            if not chunk:
                err = b''
                err_fd = proc.stderr.fileno()
                if select.select([err_fd], [], [], 0.5)[0]:
                    err = os.read(err_fd, 4096)
                self.fail(f'child closed stdout early (partial={bytes(buf)!r}, '
                          f'stderr={err.decode(errors="replace")!r})')
            buf.extend(chunk)
            if chunk == b'\n':
                return bytes(buf)

    def _close_child(self, proc):
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

    def test_competing_journal_writers_on_same_intent(self):
        cases = ('identical', 'conflicting_id', 'stale_cause')
        for case in cases:
            with self.subTest(case=case):
                f = self.new()
                intent = f.begin()
                decision1 = f.event('decision', decision('measure_once', intent),
                                    event_id='e1', measurement_id='m1', cause=intent)
                if case == 'identical':
                    decision2 = json.loads(canonical(decision1))
                elif case == 'conflicting_id':
                    decision2 = f.event('decision', decision('abstain', intent),
                                        event_id='e1', measurement_id='m1', cause=intent)
                else:
                    decision2 = f.event('decision', decision('abstain', intent),
                                        event_id='e1-writer2', measurement_id='m1', cause=intent)

                writer1 = None
                writer2 = None
                try:
                    writer2 = self._spawn_child(
                        _CONTENDING_WRITER, f.base,
                        canonical(decision2).decode('ascii'), intent)
                    self.assertEqual(self._read_child_line(writer2), b'READY\n')

                    writer1 = self._spawn_child(
                        _PAUSED_APPEND, f.base,
                        canonical(decision1).decode('ascii'))
                    self.assertEqual(self._read_child_line(writer1), b'PAUSED\n')

                    paused_files = files(f.path)
                    writer2.stdin.write(b't')
                    self.assertEqual(json.loads(self._read_child_line(writer2)),
                                     {'status': 'blocked'})
                    self.assertEqual(files(f.path), paused_files)

                    writer1.stdin.write(b'x')
                    first_reply = json.loads(self._read_child_line(writer1))
                    self.assertEqual(first_reply.get('status'), 'ok')
                    first_digest = first_reply['digest']
                    self.assertEqual(writer1.wait(timeout=5), 0)
                    self.assertEqual(writer1.stderr.read(), b'')

                    checkpoint_bytes = (f.path / 'tip.json').read_bytes()
                    log_bytes = (f.path / 'events.jsonl').read_bytes()
                    committed_files = files(f.path)

                    writer2.stdin.write(b't')
                    second_reply = json.loads(self._read_child_line(writer2))
                    if case == 'identical':
                        expected = {'status': 'ok', 'digest': first_digest}
                    elif case == 'conflicting_id':
                        expected = {'status': 'invalid', 'error': 'conflicting retry'}
                    else:
                        expected = {'status': 'invalid', 'error': 'stale or unrelated cause'}
                    self.assertEqual(second_reply, expected)
                    self.assertEqual((f.path / 'tip.json').read_bytes(), checkpoint_bytes)
                    self.assertEqual((f.path / 'events.jsonl').read_bytes(), log_bytes)
                    self.assertEqual(files(f.path), committed_files)

                    writer2.stdin.write(b'q')
                    self.assertEqual(writer2.wait(timeout=5), 0)
                    self.assertEqual(writer2.stderr.read(), b'')
                finally:
                    self._close_child(writer1)
                    self._close_child(writer2)

                records = [json.loads(line)
                           for line in (f.path / 'events.jsonl').read_bytes().splitlines()]
                self.assertEqual(len(records), 2)
                self.assertEqual([r['seq'] for r in records], [1, 2])
                self.assertEqual([r['event']['event_id'] for r in records], ['e0', 'e1'])
                self.assertEqual([r['event']['measurement_id'] for r in records], ['m1', 'm1'])
                self.assertEqual([r['event']['kind'] for r in records], ['before', 'decision'])
                self.assertEqual(records[1]['event']['data']['choice'], 'measure_once')
                self.assertEqual(records[1]['previous'], intent)
                self.assertEqual(records[1]['digest'], first_digest)

                reopened = Journal(f.base, 'fixture')
                self.assertEqual(tuple(records), reopened.records())

                tip_body = json.loads((f.path / 'tip.json').read_bytes())['body']
                self.assertEqual(tip_body['seq'], 2)
                self.assertEqual(tip_body['digest'], first_digest)
                self.assertIsNone(tip_body['pending'])
                self.assertEqual(tip_body['size'], len(log_bytes))

                cold = self.child(_REBUILD, f.base, first_digest)
                self.assertEqual(cold, reopened.project())
                self.assertEqual(
                    [(row['ordinal'], row['stage'], row['decision'])
                     for row in json.loads(cold)['history']],
                    [(1, 'decided', 'measure_once')])

    def test_competing_journal_writers_control_other_open_intent(self):
        for first_mid, second_mid in (('m1', 'm2'), ('m2', 'm1')):
            with self.subTest(first_mid=first_mid, second_mid=second_mid):
                f = self.new()
                intent1 = f.begin()
                intent2 = f.begin()
                intents = {'m1': intent1, 'm2': intent2}
                decisions = {
                    'm1': f.event('decision', decision('measure_once', intent1),
                                  event_id='e2-m1', measurement_id='m1', cause=intent1),
                    'm2': f.event('decision', decision('abstain', intent2),
                                  event_id='e3-m2', measurement_id='m2', cause=intent2),
                }

                writer1 = None
                writer2 = None
                try:
                    writer2 = self._spawn_child(
                        _CONTENDING_WRITER, f.base,
                        canonical(decisions[second_mid]).decode('ascii'), intent2)
                    self.assertEqual(self._read_child_line(writer2), b'READY\n')

                    writer1 = self._spawn_child(
                        _PAUSED_APPEND, f.base,
                        canonical(decisions[first_mid]).decode('ascii'))
                    self.assertEqual(self._read_child_line(writer1), b'PAUSED\n')

                    paused_files = files(f.path)
                    writer2.stdin.write(b't')
                    self.assertEqual(json.loads(self._read_child_line(writer2)),
                                     {'status': 'blocked'})
                    self.assertEqual(files(f.path), paused_files)

                    writer1.stdin.write(b'x')
                    first_reply = json.loads(self._read_child_line(writer1))
                    self.assertEqual(first_reply.get('status'), 'ok')
                    first_digest = first_reply['digest']
                    self.assertEqual(writer1.wait(timeout=5), 0)
                    self.assertEqual(writer1.stderr.read(), b'')
                    self.assertNotEqual(first_digest, intent2)

                    writer2.stdin.write(b't')
                    second_reply = json.loads(self._read_child_line(writer2))
                    self.assertEqual(second_reply.get('status'), 'ok')
                    second_digest = second_reply['digest']
                    self.assertNotEqual(second_digest, first_digest)

                    writer2.stdin.write(b'q')
                    self.assertEqual(writer2.wait(timeout=5), 0)
                    self.assertEqual(writer2.stderr.read(), b'')
                finally:
                    self._close_child(writer1)
                    self._close_child(writer2)

                log_bytes = (f.path / 'events.jsonl').read_bytes()
                records = [json.loads(line) for line in log_bytes.splitlines()]
                self.assertEqual(len(records), 4)
                self.assertEqual([r['seq'] for r in records], [1, 2, 3, 4])
                self.assertEqual(
                    [(r['event']['event_id'], r['event']['measurement_id'], r['event']['kind'])
                     for r in records],
                    [('e0', 'm1', 'before'),
                     ('e1', 'm2', 'before'),
                     (decisions[first_mid]['event_id'], first_mid, 'decision'),
                     (decisions[second_mid]['event_id'], second_mid, 'decision')])
                self.assertEqual(records[1]['previous'], intent1)
                self.assertEqual(records[2]['previous'], intent2)
                self.assertEqual(records[3]['previous'], first_digest)
                self.assertEqual(records[2]['digest'], first_digest)
                self.assertEqual(records[3]['digest'], second_digest)
                self.assertEqual(records[2]['event']['cause'], intents[first_mid])
                self.assertEqual(records[3]['event']['cause'], intents[second_mid])

                reopened = Journal(f.base, 'fixture')
                self.assertEqual(tuple(records), reopened.records())

                tip_body = json.loads((f.path / 'tip.json').read_bytes())['body']
                self.assertEqual(tip_body['seq'], 4)
                self.assertEqual(tip_body['digest'], second_digest)
                self.assertIsNone(tip_body['pending'])
                self.assertEqual(tip_body['size'], len(log_bytes))

                cold = self.child(_REBUILD, f.base, second_digest)
                self.assertEqual(cold, reopened.project())
                self.assertEqual(
                    [(row['ordinal'], row['stage'], row['decision'])
                     for row in json.loads(cold)['history']],
                    [(1, 'decided', 'measure_once'), (2, 'decided', 'abstain')])

    def crash(self, stage):
        f = self.new()
        f.begin()
        f.request()
        f.lease()
        f.arm_snapshot()
        action = f.event('action', {'job_id': 'synthetic-job', 'binding': h('binding'),
                                    'resolved': treatment()})
        self.child(_CRASH, f.base, stage, stdin=canonical(action), expected=73)
        return f, action

    def test_crash_while_recording_armed_snapshot_recovers_exact_receipts(self):
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f = self.new()
                f.begin()
                f.request()
                f.lease()
                lease_tip = f.last

                # The snapshot names two separate, already durable private
                # receipts. Recovery must commit the journal line only.
                entry_blob = b'synthetic:private-entry-receipt'
                armed_blob = b'synthetic:private-armed-receipt'
                entry = f.j.put_raw(entry_blob)
                armed = f.j.put_raw(armed_blob)
                self.assertNotEqual(entry, armed)
                snapshot_event = f.event('snapshot', {'entry': entry, 'armed': armed})
                prefix = (f.path / 'events.jsonl').read_bytes()
                raw_before = {entry: (f.path / 'raw' / entry).read_bytes(),
                              armed: (f.path / 'raw' / armed).read_bytes()}
                self.child(_CRASH, f.base, stage, stdin=canonical(snapshot_event),
                           expected=73)

                cold = Journal(f.base, f.realm)
                files_before = files(f.path)
                for operation in (cold.verify, cold.records, cold.project,
                                  lambda: cold.append(snapshot_event),
                                  lambda: cold.put_raw(b'synthetic:must-not-be-written')):
                    with self.assertRaises(Interrupted):
                        operation()
                    self.assertEqual(files(f.path), files_before)

                recovered = cold.recover()
                records = cold.records()
                snapshot_records = [r for r in records if r['event'] == snapshot_event]
                self.assertEqual(len(snapshot_records), 1)
                record = snapshot_records[0]
                self.assertEqual(record['event']['cause'], lease_tip)
                self.assertEqual(record['seq'], records[-2]['seq'] + 1)
                self.assertEqual(record['digest'], recovered)
                self.assertEqual(cold.verify(expected_tip=recovered), recovered)
                self.assertEqual(cold.recover(), recovered)
                self.assertEqual(cold.append(snapshot_event), recovered)
                self.assertEqual(sum(r['event'] == snapshot_event for r in cold.records()), 1)
                # The child committed the snapshot at the fixture's current
                # event counter; advance before constructing later events.
                f.n += 1
                self.assertEqual((f.path / 'events.jsonl').read_bytes(),
                                 prefix + canonical(record) + b'\n')
                for key, blob in raw_before.items():
                    self.assertEqual((f.path / 'raw' / key).read_bytes(), blob)
                    self.assertEqual(cold._read_raw(key), blob)
                projection = json.loads(cold.project())
                self.assertEqual(projection['history'][0]['stage'], 'armed')

                # Reusing the event ID with changed content, or linking an
                # action directly to the earlier lease, cannot move the tip.
                conflicting = {**snapshot_event,
                               'data': {'entry': entry, 'armed': h('different-armed')}}
                before_conflicts = files(f.path)
                with self.assertRaises(Invalid):
                    cold.append(conflicting)
                stale_action = f.event('action', {'job_id': 'stale-job',
                                                   'binding': h('binding'),
                                                   'resolved': treatment()}, cause=lease_tip)
                with self.assertRaises(Invalid):
                    cold.append(stale_action)
                self.assertEqual(cold.verify(), recovered)
                self.assertEqual(files(f.path), before_conflicts)

                # A distinct synthetic interruption can follow the recovered
                # cause and be independently restored from the entry receipt.
                action = f.event('action', {'job_id': 'recovered-job',
                                             'binding': h('binding'),
                                             'resolved': treatment()}, cause=recovered)
                action_tip = cold.append(action)
                f.last = action_tip
                f.n += 1
                interruption = f.event('after', {'outcome': 'interrupted',
                                                   'origin': 'unknown',
                                                   'reason': 'synthetic-interruption',
                                                   'basis': None, 'result': None})
                interrupted_tip = cold.append(interruption)
                f.last = interrupted_tip
                f.n += 1
                restored = f.event('restoration', {'status': 'match',
                                                    'readback': entry,
                                                    'proof': h('restore')})
                restored_tip = cold.append(restored)
                f.last = restored_tip
                self.assertEqual(cold.verify(), restored_tip)
                self.assertEqual(json.loads(cold.project())['history'][0]['stage'], 'assess')

    def test_process_exit_at_three_write_boundaries(self):
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f, action = self.crash(stage)
                j = Journal(f.base, 'fixture')
                written = (f.path / 'events.jsonl').read_bytes()
                with self.assertRaises(Interrupted):
                    j.verify()
                with self.assertRaises(Interrupted):
                    j.append(action)
                with self.assertRaises(Interrupted):
                    j.project()
                tip = j.recover()
                self.assertTrue((f.path / 'events.jsonl').read_bytes().startswith(written))
                self.assertEqual(j.verify(), tip)
                self.assertEqual(j.recover(), tip)
                self.assertEqual(j.append(action), tip)
                self.assertEqual(len(j.records()), 6)
                self.assertEqual(f.row()['stage'], 'dispatched')
                self.assertIsNone(f.row()['outcome'])
                self.assertIsNone(f.row()['occupied_ns'])


    def test_interrupted_grade_correction_recovers_once_and_replaces_review(self):
        for stage in ('prepared', 'partial', 'synced', 'published'):
            with self.subTest(stage=stage):
                f = self.new('live')
                f.complete()
                old_grade = f.hashes['grade']
                old_confirmation = f.hashes['confirmation']
                old_disposition = f.hashes['next_decision']
                event = f.event('correction', {
                    'reason': 'synthetic-regrade', 'supersedes': old_grade,
                    'grade': grade(verified_positive=4, proof=h('corrected')),
                })

                if stage == 'published':
                    # The final tip rename is visible, but its directory sync
                    # fails before append can acknowledge it.
                    fsync = os.fsync
                    root_syncs = 0

                    def fail_final_tip_sync(fd):
                        nonlocal root_syncs
                        if os.path.samestat(os.fstat(fd), f.path.stat()):
                            root_syncs += 1
                            if root_syncs == 2:
                                raise OSError(errno.EIO, 'synthetic correction tip sync failure')
                        fsync(fd)

                    with patch.object(os, 'fsync', fail_final_tip_sync), self.assertRaisesRegex(
                            OSError, 'correction tip sync failure'):
                        f.j.append(event)
                    self.assertEqual(root_syncs, 2)
                else:
                    self.child(_CRASH, f.base, stage, 'live', stdin=canonical(event), expected=73)

                cold = Journal(f.base, 'live')
                if stage != 'published':
                    for operation in (cold.verify, cold.project, lambda: cold.append(event)):
                        with self.assertRaises(Interrupted):
                            operation()
                    recovered = cold.recover()
                else:
                    recovered = cold.verify()
                self.assertEqual(cold.append(event), recovered)
                corrected = cold.records()
                self.assertEqual(sum(r['event'] == event for r in corrected), 1)
                self.assertEqual(corrected[-1]['digest'], recovered)

                f.j = cold
                f.last = recovered
                f.n += 1
                f.hashes['correction'] = recovered
                row = f.row(f.review())
                self.assertEqual(row['grade'], 'pass')
                self.assertEqual(row['verified_positive'], 4)
                self.assertIsNone(row['next_decision'])
                self.assertIsNone(row['reported_confirmation'])
                self.assertFalse(row['eligible'])
                self.assertNotEqual(old_confirmation, recovered)
                self.assertNotEqual(old_disposition, recovered)

                # The old confirmation remains in the synthetic allowlist,
                # but the corrected projection has removed its approval.
                review_with_old_approval = f.review()
                self.assertIn(old_confirmation, review_with_old_approval.confirmations)
                self.assertFalse(f.row(review_with_old_approval)['eligible'])

                f.begin()
                f.request()
                lease_tip = f.j.verify()
                lease_log = (f.path / 'events.jsonl').read_bytes()
                with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                    f.lease()
                self.assertEqual(f.j.verify(), lease_tip)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), lease_log)
                f.send('after', empty('no_run'))
                f.close()

                # A stale correction and stale confirmation are rejected
                # without changing either authoritative journal file.
                tip = f.j.verify()
                snapshot = files(f.path)
                f.arm, f.last = 1, recovered
                stale_correction = f.event('correction', {
                    'reason': 'synthetic-stale-regrade', 'supersedes': old_grade,
                    'grade': grade(proof=h('corrected')),
                })
                with self.assertRaises(Invalid):
                    f.j.append(stale_correction)
                stale_confirmation = f.event('confirmation', {
                    'grade': old_grade, 'status': 'confirmed',
                    'long_run': h('long_run'), 'proof': h('confirm'),
                })
                with self.assertRaises(Invalid):
                    f.j.append(stale_confirmation)
                self.assertEqual(f.j.verify(), tip)
                self.assertEqual(files(f.path), snapshot)

                # Complete the corrected attempt with a fresh confirmation
                # and disposition, then compare warm and cold replay.
                f.confirm()
                f.close('retain')
                final_tip = f.j.verify()
                reopened = Journal(f.base, 'live')
                self.assertEqual(reopened.verify(), final_tip)
                self.assertEqual(reopened.records(), f.j.records())
                self.assertEqual(reopened.project(f.review()), f.j.project(f.review()))
                self.assertEqual(reopened.project(), f.j.project())

    def test_pending_restoration_and_recovery_events_replay_only_after_recover(self):
        # The payload may change the state that permits later events. Cold replay
        # must remain unavailable until the exact pending bytes are completed.
        for pending_kind, stage in (('restoration', 'partial'),
                                    ('restoration', 'synced'),
                                    ('recovery', 'partial'),
                                    ('recovery', 'synced')):
            with self.subTest(pending=pending_kind, stage=stage):
                f = self.new('live')
                f.dispatch()
                f.send('after', f.result())
                if pending_kind == 'recovery':
                    f.restore('mismatch')
                    payload = {'clearance': h('clearance'), 'proof': h('restore'),
                               'readback': h('entry')}
                else:
                    payload = {'status': 'mismatch', 'readback': h('readback'),
                               'proof': h('restore')}
                event = f.event(pending_kind, payload)
                original_head = f.j.verify()
                self.child(_CRASH, f.base, stage, f.realm, stdin=canonical(event), expected=73)
                cold = Journal(f.base, f.realm)
                snapshot = files(f.path)
                for operation in (cold.verify, cold.records, cold.project):
                    with self.subTest(operation=operation.__name__):
                        with self.assertRaises(Interrupted):
                            operation()
                    self.assertEqual(files(f.path), snapshot)

                recovered = cold.recover()
                records = cold.records()
                self.assertEqual(records[-1]['event'], event)
                self.assertEqual(records[-1]['event']['producer'], event['producer'])
                self.assertEqual(cold.recover(), recovered)
                self.assertEqual(cold.append(event), recovered)
                self.assertEqual(cold.records(), records)
                row = json.loads(cold.project())['history'][0]
                self.assertEqual(row['occupied_ns'], 2_000_000_000)
                self.assertEqual(row['peak_bytes'], 500)
                self.assertEqual(row['stage'], 'quarantined' if pending_kind == 'restoration'
                                 else 'recovered_abort')
                self.assertNotEqual(original_head, recovered)
                f.last = recovered
                f.n += 1  # The child appended the pending event at the prior counter.
                with self.assertRaises(Invalid):
                    f.send('grade', grade())
                with self.assertRaises(Invalid):
                    f.close('retain')
                f.begin()
                f.request()
                with self.assertRaises(Invalid):
                    f.lease()

        # Matching restoration is the control: replay stays byte-identical
        # across a cold interpreter and is eligible for ordinary assessment.
        f = self.new()
        f.dispatch()
        f.send('after', f.result())
        f.restore('match')
        warm = f.j.project()
        self.assertEqual(self.child(_REBUILD, f.base, f.j.verify()), warm)

    def test_pending_after_outcome_recovery_preserves_costs_and_retry_identity(self):
        cases = (
            ('failed', 'partial', True, 6_000_000_000),
            ('interrupted', 'synced', True, 6_000_000_000),
            ('interrupted', 'partial', False, None),
        )
        for outcome, stage, known, elapsed in cases:
            with self.subTest(outcome=outcome, stage=stage, known=known):
                f = self.new()
                f.dispatch()
                if known:
                    result = f.result()['result']
                    result['resources']['occupied_ns'] = 1_500_000_000
                    result['resources']['engine_ns'] = 80
                    after = {'outcome': outcome, 'origin': 'dry_run',
                             'reason': 'synthetic-interruption', 'basis': h('basis'),
                             'result': result}
                else:
                    after = {'outcome': 'interrupted', 'origin': 'unknown',
                             'reason': 'synthetic-interruption', 'basis': None,
                             'result': None}
                overrides = ({'clock_id': 'synthetic-next-epoch', 'monotonic_ns': 1}
                             if not known else {})
                event = f.event('after', after, **overrides)
                before = f.j.verify()
                self.child(_CRASH, f.base, stage, stdin=canonical(event), expected=73)

                cold = Journal(f.base, f.realm)
                snapshot = files(f.path)
                for operation in (cold.verify, cold.records, cold.project):
                    with self.assertRaises(Interrupted):
                        operation()
                    self.assertEqual(files(f.path), snapshot)

                after_digest = cold.recover()
                self.assertNotEqual(after_digest, before)
                self.assertEqual(cold.append(event), after_digest)
                records = cold.records()
                self.assertEqual(records[-1]['event'], event)
                self.assertEqual(sum(r['event']['kind'] == 'action' for r in records), 1)
                self.assertEqual(sum(r['event']['kind'] == 'after' for r in records), 1)
                row = json.loads(cold.project())['history'][0]
                self.assertEqual(row['outcome'], outcome)
                self.assertEqual(row['attempt_ns'], elapsed)
                self.assertEqual(row['occupied_ns'], 1_500_000_000 if known else None)
                self.assertEqual(row['stage'], 'restore_due')

                f.last = after_digest
                f.n += 1
                changed = {**event, 'data': {**after, 'reason': 'different-outcome'}}
                history = files(f.path)
                with self.assertRaises(Invalid):
                    cold.append(changed)
                self.assertEqual(files(f.path), history)

                f.restore()
                f.close('stop')
                reopened = Journal(f.base, f.realm)
                reopened.verify(expected_tip=f.last)
                final = json.loads(reopened.project())
                self.assertEqual(final['history'][0]['occupied_ns'],
                                 1_500_000_000 if known else None)
                self.assertEqual(final['confirmed_frontier'], [])
    def test_lease_append_crash_boundaries_recover_reservations(self):
        # A lease is a reservation as soon as its exact prepared line is
        # recovered. Every boundary must hold the same target and group.
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f = self.new()
                f.begin()
                f.request()
                event = f.event('lease', {'lease_id': 'crash-lease',
                                          'target_id': 'synthetic-target',
                                          'boot_id': 'synthetic-boot', 'fence': 1,
                                          'proof': h('lease')})
                self.child(_CRASH, f.base, stage, stdin=canonical(event), expected=73)

                cold = Journal(f.base, f.realm)
                before = files(f.path)
                competitor = f.event('before', {**context(), 'device_group': 'disjoint-group'})
                with self.assertRaises(Interrupted):
                    cold.append(competitor)
                self.assertEqual(files(f.path), before)

                recovered = cold.recover()
                records = cold.records()
                record_count = len(records)
                record_digests = tuple(r['digest'] for r in records)
                durable_log = (f.path / 'events.jsonl').read_bytes()
                self.assertEqual(records[-1]['event'], event)
                self.assertEqual(cold.recover(), recovered)
                self.assertEqual(cold.append(event), recovered)
                final_records = cold.records()
                self.assertEqual(len(final_records), record_count)
                self.assertEqual(tuple(r['digest'] for r in final_records), record_digests)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), durable_log)

                f.last = recovered
                f.n += 1
                for group, target in (('synthetic-group', 'other-target'),
                                      ('other-group', 'synthetic-target')):
                    f.begin(device_group=group)
                    f.request()
                    snapshot = files(f.path)
                    with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                        f.lease(target_id=target)
                    self.assertEqual(files(f.path), snapshot)

                # A different target and group remain usable while the
                # recovered reservation is outstanding.
                f.begin(device_group='disjoint-group')
                f.request()
                f.lease(target_id='disjoint-target')
                reopened = Journal(f.base, f.realm)
                tip = reopened.verify()
                self.assertEqual(reopened.project(), f.j.project())
                self.assertEqual(reopened.records()[-1]['event']['data']['target_id'],
                                 'disjoint-target')
                self.assertEqual(reopened.verify(expected_tip=tip), tip)

    def test_next_decision_crash_after_restoration_releases_recovered_lease(self):
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f = self.new()
                f.dispatch()
                f.send('after', f.result())
                f.restore('match')
                restored_measurement = f.arm
                restored_tip = f.last

                # Restoration by itself does not release a lease reservation.
                for group, target in (('synthetic-group', 'other-target'),
                                      ('other-group', 'synthetic-target')):
                    f.begin(device_group=group)
                    f.request()
                    snapshot = files(f.path)
                    with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                        f.lease(target_id=target)
                    self.assertEqual(files(f.path), snapshot)
                probe_end_arm = f.arm

                # The disposition append is separately interrupted after the
                # restoration; only recovery of these exact bytes releases it.
                f.arm = restored_measurement
                f.last = restored_tip
                event = f.event('next_decision', decision('next_candidate', f.last))
                self.child(_CRASH, f.base, stage, stdin=canonical(event), expected=73)
                cold = Journal(f.base, f.realm)
                before = files(f.path)
                with self.assertRaises(Interrupted):
                    cold.append(f.event('before', context()))
                self.assertEqual(files(f.path), before)

                recovered = cold.recover()
                records = cold.records()
                record_count = len(records)
                digests = tuple(r['digest'] for r in records)
                durable_log = (f.path / 'events.jsonl').read_bytes()
                self.assertEqual(records[-1]['event'], event)
                self.assertEqual(cold.recover(), recovered)
                self.assertEqual(cold.append(event), recovered)
                final_records = cold.records()
                self.assertEqual(len(final_records), record_count)
                self.assertEqual(tuple(r['digest'] for r in final_records), digests)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), durable_log)

                f.last = recovered
                f.n += 1
                f.arm = probe_end_arm
                f.begin()
                f.request()
                f.lease(fence=2)
                reopened = Journal(f.base, f.realm)
                tip = reopened.verify()
                self.assertEqual(reopened.project(), f.j.project())
                history = json.loads(reopened.project())['history']
                self.assertEqual(history[0]['stage'], 'closed')
                self.assertEqual(history[0]['next_decision'], 'next_candidate')
                self.assertEqual(reopened.records()[-1]['event']['data']['fence'], 2)
                self.assertEqual(reopened.verify(expected_tip=tip), tip)

    def test_damaged_prepared_record_with_empty_tail_is_integrity_failure(self):
        # Each mutation is made after a real durable prepare and before any
        # bytes of that record reach the committed log. Re-sealing the tip
        # wrapper lets the check reach the pending-record comparison itself.
        mutations = {
            'previous': lambda record: record.__setitem__('previous', h('other-head')),
            'seq': lambda record: record.__setitem__('seq', record['seq'] + 1),
            'payload_sha256': lambda record: record.__setitem__(
                'payload_sha256', h('other-payload')),
            'digest': lambda record: record.__setitem__('digest', h('other-record')),
            'event': lambda record: record['event'].__setitem__('event_id', 'damaged-event'),
        }
        for field, damage in mutations.items():
            with self.subTest(field=field):
                f = self.new()
                f.begin()
                event = f.event('decision', decision('measure_once', f.last))
                self.child(_CRASH, f.base, 'prepared', stdin=canonical(event), expected=73)

                log = f.path / 'events.jsonl'
                tip_path = f.path / 'tip.json'
                wrapper = json.loads(tip_path.read_bytes())
                tip = wrapper['body']
                pending = tip['pending']
                self.assertIsNotNone(pending)
                committed_size = tip['size']
                self.assertEqual(log.stat().st_size, committed_size)
                damage(pending)
                wrapper['checksum'] = digest(tip)
                tip_path.write_bytes(canonical(wrapper) + b'\n')
                snapshot = files(f.path)

                cold = Journal(f.base, f.realm)
                for operation in (cold.verify, cold.records, cold.project, cold.recover):
                    with self.subTest(operation=operation.__name__):
                        with self.assertRaises(IntegrityError):
                            operation()
                        self.assertEqual(files(f.path), snapshot)

    def test_intact_empty_tail_prepared_record_recovers_once_and_retries(self):
        f = self.new()
        f.begin()
        event = f.event('decision', decision('measure_once', f.last))
        self.child(_CRASH, f.base, 'prepared', stdin=canonical(event), expected=73)
        log = f.path / 'events.jsonl'
        tip = json.loads((f.path / 'tip.json').read_bytes())['body']
        self.assertEqual(log.stat().st_size, tip['size'])
        cold = Journal(f.base, f.realm)

        recovered = cold.recover()
        committed = files(f.path)
        self.assertEqual(cold.verify(), recovered)
        self.assertEqual(len(cold.records()), 2)
        self.assertEqual(cold.append(event), recovered)
        self.assertEqual(files(f.path), committed)
        self.assertEqual(len(cold.records()), 2)

    def test_prepared_record_rejects_every_surplus_tail(self):
        f = self.new()
        f.begin()
        pending_event = f.event('decision', decision('measure_once', f.last))
        self.child(_CRASH, f.base, 'prepared', stdin=canonical(pending_event), expected=73)

        log = f.path / 'events.jsonl'
        tip_path = f.path / 'tip.json'
        prepared_tip_bytes = tip_path.read_bytes()
        prepared_tip = json.loads(prepared_tip_bytes)['body']
        pending = prepared_tip['pending']
        pending_line = canonical(pending) + b'\n'
        committed_prefix = log.read_bytes()
        self.assertEqual(len(committed_prefix), prepared_tip['size'])

        # Obtain a coherent successor from the same journal's ordinary append
        # path, then graft only that successor line onto disposable prepared copies.
        completed_base = self.area / 'completed-copy'
        shutil.copytree(f.base, completed_base)
        completed = Journal(completed_base, f.realm)
        self.assertEqual(completed.recover(), pending['digest'])
        successor_event = f.event('authority', {'status': 'denied', 'proof': h('denial')},
                                  event_id='e2', cause=pending['digest'], monotonic_ns=3_000_000_000)
        successor_digest = completed.append(successor_event)
        completed_log = (completed_base / f.realm / 'events.jsonl').read_bytes()
        successor_line = completed_log[len(committed_prefix) + len(pending_line):]
        self.assertTrue(successor_line)
        self.assertEqual(successor_line, canonical(completed.records()[-1]) + b'\n')
        self.assertEqual(completed.records()[-1]['digest'], successor_digest)

        cases = {
            'extra newline': b'\n',
            'duplicate pending line': pending_line,
            'coherent successor': successor_line,
        }
        for label, surplus in cases.items():
            with self.subTest(tail=label):
                base = self.area / ('surplus-' + label.replace(' ', '-'))
                shutil.copytree(f.base, base)
                path = base / f.realm
                tail_log = path / 'events.jsonl'
                with tail_log.open('ab') as out:
                    out.write(pending_line + surplus)
                journal = Journal(base, f.realm)
                snapshot = {name: (path / name).read_bytes()
                            for name in ('events.jsonl', 'tip.json')}
                self.assertEqual(snapshot['tip.json'], prepared_tip_bytes)
                for operation in (journal.verify, journal.records, journal.project,
                                  journal.recover, lambda: journal.append(pending_event)):
                    with self.assertRaises(IntegrityError):
                        operation()
                    self.assertEqual({name: (path / name).read_bytes()
                                      for name in ('events.jsonl', 'tip.json')}, snapshot)
                    with self.assertRaises(IntegrityError):
                        operation()
                    self.assertEqual({name: (path / name).read_bytes()
                                      for name in ('events.jsonl', 'tip.json')}, snapshot)

        # Exact pending bytes are the sole accepted tail and recover to one copy.
        control_base = self.area / 'exact-pending-control'
        shutil.copytree(f.base, control_base)
        control_path = control_base / f.realm
        with (control_path / 'events.jsonl').open('ab') as out:
            out.write(pending_line)
        control = Journal(control_base, f.realm)
        recovered = control.recover()
        self.assertEqual(recovered, pending['digest'])
        self.assertEqual((control_path / 'events.jsonl').read_bytes(), committed_prefix + pending_line)
        self.assertEqual(control.verify(expected_tip=pending['digest']), pending['digest'])
        self.assertEqual(len(control.records()), 2)

    def test_prepared_raw_evidence_is_not_recreated_by_recovery(self):
        # Exercise all three tails of one prepared authority record. Recovery
        # owns only the journal bytes; the private proof remains a separate fact.
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f = self.new()
                f.complete()  # An unrelated intact attempt remains exportable.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                blob = f'synthetic:pending-proof:{stage}'.encode()
                key = f.j.put_raw(blob)
                event = f.event('authority', {'status': 'granted', 'proof': key})
                log = f.path / 'events.jsonl'
                prefix = log.read_bytes()
                self.child(_CRASH, f.base, stage, stdin=canonical(event), expected=73)
                (f.path / 'raw' / key).unlink()

                cold = Journal(f.base, f.realm)
                recovered = cold.recover()
                self.assertTrue(log.read_bytes().startswith(prefix))
                self.assertEqual(cold.recover(), recovered)
                records = cold.records()
                self.assertEqual(records[-1]['event'], event)
                self.assertEqual(sum(r['event'] == event for r in records), 1)
                reopened = Journal(f.base, f.realm)
                self.assertEqual(reopened.recover(), recovered)
                self.assertEqual(reopened.append(event), records[-1]['digest'])
                self.assertFalse((f.path / 'raw' / key).exists())
                with self.assertRaises(IntegrityError):
                    cold.verify()
                projection = json.loads(cold.project())
                self.assertFalse(projection['history'][0]['missing_raw'])
                self.assertTrue(projection['history'][-1]['missing_raw'])

                # Exact restoration re-establishes private evidence. Wrong bytes
                # under that committed name must continue to block export.
                self.assertEqual(cold.put_raw(blob), key)
                self.assertEqual(Journal(f.base, f.realm).verify(), recovered)
                self.assertFalse(json.loads(cold.project())['history'][-1]['missing_raw'])
                (f.path / 'raw' / key).write_bytes(b'synthetic:wrong-proof')
                with self.assertRaises(IntegrityError):
                    cold.project()

    def test_interrupted_late_grant_revokes_on_cold_replay(self):
        f = self.new()
        f.complete()
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        event = f.event('authority', {'status': 'granted', 'proof': h('grant')})
        self.child(_CRASH, f.base, 'partial', stdin=canonical(event), expected=73)
        j = Journal(f.base, f.realm)
        with self.assertRaises(Interrupted):
            j.project()
        tip = j.recover()
        self.assertEqual(j.append(event), tip)
        cold = self.child(_REBUILD, f.base, tip)
        self.assertEqual(cold, j.project())
        self.assertEqual([r['revoked'] for r in json.loads(cold)['history']], [True, True])

    def test_interrupted_prepared_revoke_after_used_grant_stays_sticky(self):
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f = self.new()
                # First close a use of the shared grant, then complete an
                # independent grant control before leaving the shared grant's
                # second use armed.
                f.complete()
                independent_proof = f.j.put_raw(b'synthetic:independent-grant')
                f.begin()
                f.send('decision', decision('measure_once'))
                f.send('authority', {'status': 'granted', 'proof': independent_proof})
                f.lease()
                f.arm_snapshot()
                f.action()
                f.send('after', f.result())
                f.restore()
                f.send('grade', grade())
                f.confirm()
                f.close('retain')

                # The last row shares the already used grant and remains armed
                # while its withdrawal is interrupted.
                f.begin()
                f.send('decision', decision('measure_once'))
                f.send('authority', {'status': 'granted', 'proof': h('grant')})
                f.lease()
                f.arm_snapshot()

                # The revoke is on this armed shared-grant attempt. Its record
                # must recover exactly once across every log write boundary.
                revoke = f.event('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
                prefix = (f.path / 'events.jsonl').read_bytes()
                self.child(_CRASH, f.base, stage, stdin=canonical(revoke), expected=73)
                cold = Journal(f.base, f.realm)
                pending_files = files(f.path)
                for operation in (cold.verify, cold.records, cold.project,
                                  lambda: cold.append(revoke),
                                  lambda: cold.put_raw(b'synthetic:blocked-by-pending-revoke')):
                    with self.assertRaises(Interrupted):
                        operation()
                    self.assertEqual(files(f.path), pending_files)

                tip = cold.recover()
                records = cold.records()
                self.assertEqual(sum(r['event'] == revoke for r in records), 1)
                self.assertEqual(records[-1]['event'], revoke)
                self.assertEqual(cold.recover(), tip)
                self.assertEqual(cold.verify(expected_tip=tip), tip)
                committed_files = files(f.path)
                self.assertEqual(cold.append(revoke), tip)
                self.assertEqual(files(f.path), committed_files)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(),
                                 prefix + canonical(records[-1]) + b'\n')

                view = json.loads(cold.project())
                self.assertEqual([row['revoked'] for row in view['history']],
                                 [True, False, True])
                # Reopening preserves sticky invalidation and the distinct grant.
                reopened = Journal(f.base, f.realm)
                self.assertEqual(reopened.verify(expected_tip=tip), tip)
                self.assertEqual([row['revoked'] for row in json.loads(reopened.project())['history']],
                                 [True, False, True])

                # A revoked armed attempt cannot dispatch. It can record the
                # truthful no-run and match restoration, then close safely.
                f.j = reopened
                f.last = tip
                f.n += 1
                with self.assertRaises(Invalid):
                    f.action()
                f.send('after', empty('no_run'))
                f.restore()
                f.close('stop')
                final = Journal(f.base, f.realm)
                self.assertEqual(final.verify(), f.last)
                rows = json.loads(final.project())['history']
                self.assertEqual([row['revoked'] for row in rows], [True, False, True])
                self.assertEqual(rows[1]['stage'], 'closed')
                self.assertEqual(rows[2]['stage'], 'closed')
                tail = [record['event'] for record in final.records()[-3:]]
                self.assertEqual([event['kind'] for event in tail],
                                 ['after', 'restoration', 'next_decision'])
                self.assertEqual(tail[0]['data']['outcome'], 'no_run')
                self.assertEqual(tail[1]['data']['status'], 'match')

    def test_another_interruption_during_recovery(self):
        f, action = self.crash('partial')
        original = storage._append_bytes

        def stop_again(root, blob):
            original(root, blob[:7])
            raise OSError('synthetic interruption')

        with patch.object(storage, '_append_bytes', stop_again), self.assertRaises(OSError):
            f.j.recover()
        with self.assertRaises(Interrupted):
            f.j.verify()
        self.assertEqual(f.j.recover(), f.j.append(action))
        self.assertEqual(len(f.j.records()), 6)

    def test_recovery_refuses_an_unrelated_partial_suffix(self):
        f, _ = self.crash('partial')
        path = f.path / 'events.jsonl'
        with path.open('ab') as out:
            out.write(b'!')
        snapshot = files(f.path)
        with self.assertRaises(IntegrityError) as err:
            f.j.recover()
        self.assertNotIsInstance(err.exception, Interrupted)
        self.assertEqual(snapshot, files(f.path))

    def test_failed_checkpoint_sync_boundaries(self):
        # Prepare file, prepare rename, log, final file, final rename.
        fsync = os.fsync
        for boundary in range(1, 6):
            f = self.new()
            event = f.event('before', context())
            calls = 0

            def fail_once(fd):
                nonlocal calls
                calls += 1
                if calls == boundary:
                    raise OSError('synthetic sync error')
                fsync(fd)

            with self.subTest(boundary=boundary):
                with patch.object(os, 'fsync', fail_once), self.assertRaises(OSError):
                    f.j.append(event)
                f.j.recover()
                tip = f.j.append(event)
                self.assertEqual(f.j.verify(), tip)
                self.assertEqual(len(f.j.records()), 1)

    def test_lost_final_tip_sync_requires_retry_durability(self):
        # A successful final rename can expose a committed, pending-free tip even
        # though append reports the directory fsync failure. Both read-style
        # recovery and exact retry must re-establish that directory durability.
        for operation in ('recover', 'retry'):
            with self.subTest(operation=operation):
                f = self.new()
                event = f.event('before', context())
                root = f.path
                fsync = os.fsync
                root_syncs = 0

                def fail_final_tip_sync(fd):
                    nonlocal root_syncs
                    if os.path.samestat(os.fstat(fd), root.stat()):
                        root_syncs += 1
                        if root_syncs == 2:  # prepare tip succeeded; final tip renamed
                            raise OSError(errno.EIO, 'synthetic final tip directory sync failure')
                    fsync(fd)

                with patch.object(os, 'fsync', fail_final_tip_sync), self.assertRaisesRegex(
                        OSError, 'final tip directory sync failure'):
                    f.j.append(event)
                self.assertEqual(root_syncs, 2)
                log = root / 'events.jsonl'
                committed_log = log.read_bytes()
                committed_tip = json.loads((root / 'tip.json').read_bytes())['body']
                head = committed_tip['digest']
                self.assertIsNone(committed_tip['pending'])
                self.assertEqual(committed_tip['size'], len(committed_log))

                reopened = Journal(f.base, f.realm)
                retries = 0

                def fail_retry_sync(fd):
                    nonlocal retries
                    if os.path.samestat(os.fstat(fd), root.stat()):
                        retries += 1
                        if retries == 1:
                            raise OSError(errno.EIO, 'synthetic retry directory sync failure')
                    fsync(fd)

                retry = reopened.recover if operation == 'recover' else lambda: reopened.append(event)
                with patch.object(os, 'fsync', fail_retry_sync):
                    with self.assertRaisesRegex(OSError, 'retry directory sync failure'):
                        retry()
                    self.assertEqual(retries, 1)
                    self.assertEqual(retry(), head)
                    self.assertEqual(retries, 2)
                self.assertEqual(log.read_bytes(), committed_log)
                self.assertEqual(reopened.verify(expected_tip=head), head)
                self.assertEqual(len(reopened.records()), 1)

    def test_recovery_sync_failures_are_bound_to_each_recovery_phase(self):
        # Each pending shape gets an isolated journal. Match the descriptor by
        # inode and fail only after the crash fixture has finished preparing it,
        # so setup syncs cannot accidentally satisfy the injected fault.
        fsync = os.fsync
        for state in ('prepared', 'partial', 'synced'):
            for phase in ('log', 'checkpoint', 'directory'):
                with self.subTest(state=state, phase=phase):
                    f, event = self.crash(state)
                    root = f.path
                    log = root / 'events.jsonl'
                    root_next = root / '.next'
                    failed = 0

                    # The flow fixture already seeded private proof objects;
                    # recovery must leave all of them intact.
                    private_before = files(root / 'raw')
                    cold = Journal(f.base, f.realm)
                    with self.assertRaises(Interrupted):
                        cold.verify()
                    pending = json.loads((root / 'tip.json').read_bytes())['body']['pending']
                    self.assertIsNotNone(pending)
                    expected = pending['digest']
                    expected_line = canonical(pending) + b'\n'
                    if state == 'synced':
                        self.assertTrue(log.read_bytes().endswith(expected_line))

                    def fail_recovery_target(fd):
                        nonlocal failed
                        target = {'log': log, 'checkpoint': root_next,
                                  'directory': root}[phase]
                        try:
                            matched = os.path.samestat(os.fstat(fd), target.stat())
                        except FileNotFoundError:
                            matched = False
                        if matched and failed == 0:
                            failed += 1
                            raise OSError(errno.EIO, f'synthetic recovery {phase} sync failure')
                        fsync(fd)

                    with patch.object(os, 'fsync', fail_recovery_target), self.assertRaisesRegex(
                            OSError, f'recovery {phase} sync failure'):
                        cold.recover()
                    self.assertEqual(failed, 1)

                    # Reopen after the failed call. Failed log/file sync leaves
                    # the prepared tip pending; a failed directory sync follows
                    # publication, so its pending-free tip is already visible.
                    reopened = Journal(f.base, f.realm)
                    visible = json.loads((root / 'tip.json').read_bytes())['body']
                    if phase == 'directory':
                        self.assertIsNone(visible['pending'])
                        self.assertEqual(visible['digest'], expected)
                        self.assertEqual(reopened.verify(expected_tip=expected), expected)
                    else:
                        self.assertIsNotNone(visible['pending'])
                        self.assertEqual(visible['pending']['digest'], expected)
                        with self.assertRaises(Interrupted):
                            reopened.verify()

                    self.assertEqual(reopened.recover(), expected)
                    self.assertEqual(reopened.recover(), expected)
                    self.assertEqual(reopened.append(event), expected)
                    self.assertEqual(reopened.verify(expected_tip=expected), expected)
                    self.assertEqual(len(reopened.records()), 6)
                    self.assertEqual(reopened.records()[-1]['event'], event)
                    lines = log.read_bytes().splitlines(keepends=True)
                    self.assertEqual(lines.count(expected_line), 1)
                    self.assertEqual(files(root / 'raw'), private_before)

                    projection = reopened.project()
                    self.assertEqual(files(root / 'raw'), private_before)
                    further_cold = Journal(f.base, f.realm)
                    self.assertEqual(further_cold.verify(expected_tip=expected), expected)
                    self.assertEqual(further_cold.project(), projection)
                    self.assertEqual(further_cold.records()[-1]['event'], event)

    def test_short_writes_and_lost_acknowledgement(self):
        f = self.new()
        event = f.event('before', context())
        real_write = os.write
        with patch.object(os, 'write', lambda fd, data: real_write(fd, data[:17])):
            first = f.j.append(event)
        snapshot = files(f.path)
        self.assertEqual(Journal(f.base, f.realm).append(event), first)
        self.assertEqual(files(f.path), snapshot)

    def test_zero_progress_after_prefix_at_each_write_boundary(self):
        real_write = os.write

        def exercise(stage):
            f = self.new()
            event = f.event('before', context())
            old_head = f.j.verify()
            expected_records = f.j.records()
            blob = b'synthetic:zero-progress-raw'
            old_tip = (f.path / 'tip.json').read_bytes()
            raw_next = f.path / 'raw' / '.next'
            log = f.path / 'events.jsonl'
            root_next = f.path / '.next'
            calls = 0
            generations = {}

            def stalled(fd, data):
                nonlocal calls
                st = os.fstat(fd)
                if stage == 'raw':
                    target = raw_next.exists() and os.path.samestat(st, raw_next.stat())
                elif stage == 'append':
                    target = os.path.samestat(st, log.stat())
                else:
                    target = root_next.exists() and os.path.samestat(st, root_next.stat())
                if not target:
                    return real_write(fd, data)
                key = (st.st_dev, st.st_ino)
                if key not in generations:
                    generations[key] = len(generations) + 1
                wanted = 2 if stage == 'final-checkpoint' else 1
                if stage in ('prepare-tip', 'final-checkpoint') and generations[key] != wanted:
                    return real_write(fd, data)
                calls += 1
                if calls == 1:
                    return real_write(fd, data[:7])
                if calls == 2:
                    return 0
                raise AssertionError('write retried after no progress')

            with patch.object(os, 'write', stalled), self.assertRaisesRegex(OSError, 'no write progress'):
                if stage == 'raw':
                    f.j.put_raw(blob)
                else:
                    f.j.append(event)
            self.assertEqual(calls, 2)
            cold = Journal(f.base, f.realm)
            if stage == 'raw':
                key = sha256(blob).hexdigest()
                self.assertFalse((f.path / 'raw' / key).exists())
                self.assertEqual((f.path / 'raw' / '.next').read_bytes(), blob[:7])
                self.assertEqual(cold.verify(), old_head)
                self.assertEqual(cold.put_raw(blob), key)
                self.assertEqual((f.path / 'raw' / key).read_bytes(), blob)
                self.assertEqual(cold.verify(), old_head)
                return

            if stage == 'prepare-tip':
                self.assertEqual((f.path / '.next').read_bytes(), b'{"body"')
                self.assertEqual((f.path / 'tip.json').read_bytes(), old_tip)
                self.assertEqual(cold.verify(), old_head)
                self.assertEqual(cold.records(), ())
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), b'')
                self.assertEqual(cold.append(event), cold.append(event))
            else:
                for read in (cold.verify, cold.records, cold.project):
                    with self.assertRaises(Interrupted):
                        read()
                prepared = json.loads((f.path / 'tip.json').read_bytes())['body']['pending']
                line = canonical(prepared) + b'\n'
                tail = log.read_bytes()
                self.assertTrue(line.startswith(tail))
                before_recovery = len(tail)
                recovered = cold.recover()
                recovered_log = log.read_bytes()
                self.assertEqual(recovered_log, tail + line[len(tail):])
                self.assertEqual(len(recovered_log) - before_recovery, len(line) - len(tail))
                if stage == 'final-checkpoint':
                    self.assertEqual(tail, line)
                    self.assertEqual(len(recovered_log) - before_recovery, 0)
                self.assertEqual(len(cold.records()), len(expected_records) + 1)
                self.assertEqual(cold.records()[:-1], expected_records)
                self.assertEqual(cold.append(event), recovered)
                self.assertEqual(len(cold.records()), 1)
                self.assertEqual(cold.records()[0]['event'], event)
                self.assertEqual(cold.verify(expected_tip=recovered), recovered)

        for stage in ('raw', 'prepare-tip', 'append', 'final-checkpoint'):
            with self.subTest(stage=stage):
                exercise(stage)

    def test_append_requires_raw_directory_sync_before_prepare(self):
        f = self.new()
        f.begin()
        f.send('decision', decision('measure_once'))
        raw = f.path / 'raw'
        blob, key = b'synthetic:unsynced', h('unsynced')
        event = f.event('authority', {'status': 'granted', 'proof': key})
        # The new object is visible, but neither the log nor the tip may change yet.
        visible = {**files(f.path), 'raw/' + key: key}
        fsync = os.fsync
        attempts = 0

        def fail_twice(fd):
            nonlocal attempts
            if os.path.samestat(os.fstat(fd), raw.stat()):
                self.assertEqual(files(f.path), visible)
                attempts += 1
                if attempts <= 2:
                    raise OSError(errno.EIO, 'synthetic raw directory sync failure')
            fsync(fd)

        with patch.object(os, 'fsync', fail_twice):
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                f.j.put_raw(blob)
            self.assertEqual(files(f.path), visible)
            # Reopen with the known hash, deliberately skipping the put_raw retry.
            j = Journal(f.base, f.realm)
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                j.append(event)
            self.assertEqual(files(f.path), visible)
            self.assertEqual(j.verify(), f.last)
            tip = j.append(event)  # Only after a real raw directory fsync succeeds.
        self.assertEqual(attempts, 3)
        self.assertEqual(j.verify(), tip)
        self.assertEqual(j.records()[-1]['event'], event)

    def test_exit_after_raw_rename_before_dir_sync_then_cold_retry(self):
        f = self.new()
        blob, key = b'synthetic:exited', h('exited')
        self.child(_EXIT_AFTER_RAW_RENAME, f.base, key, stdin=blob, expected=74)
        snapshot = files(f.path)
        obj = f.path / 'raw' / key
        self.assertEqual(obj.read_bytes(), blob)
        original = obj.stat()
        self.assertEqual(self.child(_RETRY_RAW, f.base, stdin=blob), key.encode())
        self.assertTrue(os.path.samestat(original, obj.stat()))
        self.assertEqual(files(f.path), snapshot)

    def test_same_producer_in_hash_consistent_synthetic_history(self):
        for pending in (True, False):
            f = self.new()
            f.begin()
            f.request()
            f.lease()
            f.arm_snapshot()
            issuer = next(r['event']['producer'] for r in f.j.records()
                          if r['event']['kind'] == 'authority')
            action = {'job_id': 'j1', 'binding': h('binding'), 'resolved': treatment()}
            event = f.event('action', action, producer=issuer)
            # Emulate an older writer in this fixture, with valid hashes and tip.
            with f.j._locked() as root:
                cursor, _, _ = storage._load(root, f.realm)
                record = storage._record(cursor, event)
                storage._store_tip(root, {**cursor, 'pending': record})
                if not pending:
                    line = canonical(record) + b'\n'
                    storage._append_bytes(root, line)
                    storage._store_tip(root, storage._advance(cursor, record, len(line)))
            snapshot = files(f.path)
            for read in (f.j.verify, f.j.recover, f.j.project):
                with self.subTest(pending=pending, operation=read.__name__):
                    with self.assertRaises(IntegrityError) as err:
                        read()
                    cause = err.exception.__cause__
                    self.assertIsInstance(cause, Invalid)
                    self.assertIn('distinct producers', str(cause))
                    self.assertEqual(files(f.path), snapshot)

    def test_reviewed_cold_projection_preserves_only_different_proof(self):
        outputs = []
        grant = ('authority', {'status': 'granted', 'proof': h('grant')})
        revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        for first, second in ((grant, revoke), (revoke, grant)):
            f = self.new('live')  # Synthetic positive control in the test scratch area.
            f.complete()
            f.begin()
            f.send('decision', decision('measure_once'))
            other = f.j.put_raw(b'synthetic:distinct')
            f.send('authority', {'status': 'granted', 'proof': other})
            f.lease()
            f.arm_snapshot()
            f.action()
            f.send('after', f.result())
            f.restore()
            f.send('grade', grade())
            f.confirm()
            f.close('retain')

            f.begin()
            f.send('decision', decision('measure_once'))
            f.send(*first)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [1, 2])
            f.send(*second)
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            f.request('missing')
            f.send('after', empty('no_run'))
            f.close()

            review = f.review()
            payload = asdict(review)
            for name in ('confirmations', 'revoked'):
                payload[name] = sorted(payload[name])
            snapshot = files(f.path)
            warm = f.j.project(review)
            cold = self.child(_REBUILD_REVIEWED, f.base, stdin=canonical(payload))
            self.assertEqual(files(f.path), snapshot)
            self.assertEqual(cold, warm)
            view = json.loads(cold)
            self.assertEqual(view['confirmed_frontier'], [2])
            self.assertEqual([row['revoked'] for row in view['history']],
                             [True, False, True, False])
            outputs.append(cold)
        self.assertEqual(*outputs)
        print('Synthetic reviewed projection, both orders:', len(outputs[0]), 'bytes, sha256',
              sha256(outputs[0]).hexdigest())


class CanonicalEncodingTests(Synthetic):
    """Decoded equality never substitutes for the journal's canonical wire bytes."""

    def alternate(self, blob):
        obj = json.loads(blob)
        text = blob.decode().rstrip('\n')
        reversed_obj = dict(reversed(list(obj.items())))
        reordered = json.dumps(reversed_obj, separators=(',', ':'), ensure_ascii=False).encode()
        self.assertEqual(json.loads(reordered), obj)
        self.assertEqual(len(reordered), len(text))
        variants = [reordered]
        if 'fixture' in text:
            escaped = text.replace('fixture', r'\u0066ixture', 1).encode()
            self.assertEqual(json.loads(escaped), obj)
            variants.append(escaped)
        key = min(obj, key=lambda name: len(json.dumps(name)) +
                  len(json.dumps(obj[name], separators=(',', ':'))))
        # An equal duplicate is accepted by ordinary JSON decoding, but is not canonical.
        duplicate_text = text.replace('{', '{' + json.dumps(key) + ':' +
                                      json.dumps(obj[key], separators=(',', ':')) + ',', 1)
        duplicate = duplicate_text.encode()
        self.assertEqual(json.loads(duplicate), obj)
        self.assertLessEqual(len(duplicate), storage._LIMIT)
        variants.append(duplicate)
        variants.append(text.encode() + b'\r\n')
        self.assertEqual(json.loads(variants[-1]), obj)
        self.assertTrue(all(len(variant) <= storage._LIMIT for variant in variants))
        return variants

    def reject_unchanged(self, journal, root):
        snapshot = {str(path.relative_to(root)): path.read_bytes()
                    for path in root.rglob('*') if path.is_file()}
        for operation in (journal.verify, journal.records, journal.project, journal.recover):
            with self.assertRaises(IntegrityError):
                operation()
            self.assertEqual({str(path.relative_to(root)): path.read_bytes()
                              for path in root.rglob('*') if path.is_file()}, snapshot)

    def test_alternate_record_encodings_are_rejected_without_repair(self):
        f = self.new()
        f.begin()
        path = f.path / 'events.jsonl'
        original = path.read_bytes()
        record = json.loads(original)
        for variant in self.alternate(original):
            with self.subTest(variant=variant[:24]):
                path.write_bytes(variant + (b'\n' if not variant.endswith(b'\n') else b''))
                self.assertEqual(json.loads(path.read_bytes()), record)
                self.reject_unchanged(Journal(f.base, 'fixture'), f.path)
        path.write_bytes(original)
        self.assertEqual(f.j.verify(), f.last)

    def test_alternate_clean_and_prepared_tip_encodings_are_rejected(self):
        f = self.new()
        f.begin()
        tip_path = f.path / 'tip.json'
        original = tip_path.read_bytes()
        for variant in self.alternate(original):
            with self.subTest(kind='clean', variant=variant[:24]):
                tip_path.write_bytes(variant + b'\n')
                self.assertEqual(json.loads(tip_path.read_bytes()), json.loads(original))
                self.reject_unchanged(Journal(f.base, 'fixture'), f.path)
        tip_path.write_bytes(original)
        self.assertEqual(f.j.verify(), f.last)

        pending = self.new()
        pending.begin()
        self.child(_CRASH, pending.base, 'prepared',
                   stdin=canonical(pending.event('decision', decision('abstain'))), expected=73)
        ptip = pending.path / 'tip.json'
        prepared_original = ptip.read_bytes()
        for variant in self.alternate(prepared_original):
            with self.subTest(kind='prepared', variant=variant[:24]):
                ptip.write_bytes(variant + b'\n')
                self.reject_unchanged(Journal(pending.base, 'fixture'), pending.path)
        ptip.write_bytes(prepared_original)
        expected_receipt = json.loads(prepared_original)['body']['pending']['digest']
        cold = Journal(pending.base, 'fixture')
        recovered = cold.recover()
        self.assertEqual(recovered, expected_receipt)
        self.assertEqual(cold.verify(), recovered)
        self.assertEqual(cold.records()[-1]['event']['kind'], 'decision')

    def test_reopened_attempt_remembers_each_clock_and_rejects_regression_atomically(self):
        f = self.new()
        f.send('before', context(), clock_id='clock-a', monotonic_ns=900,
               utc='2026-01-01T00:00:10.000000Z')
        f.send('decision', decision('abstain', f.last), clock_id='clock-b',
               monotonic_ns=40, utc='2025-12-31T23:59:00.000000Z')
        # Opening a new Journal reconstructs per-attempt clock state from the log.
        cold = Journal(f.base, 'fixture')
        self.assertEqual(cold.verify(), f.last)
        returned = f.event('after', empty(), clock_id='clock-a', monotonic_ns=899,
                           utc='2025-01-01T00:00:00.000000Z')
        log_path, tip_path = f.path / 'events.jsonl', f.path / 'tip.json'
        before = (log_path.read_bytes(), tip_path.read_bytes())
        with self.assertRaises(Invalid):
            cold.append(returned)
        self.assertEqual((log_path.read_bytes(), tip_path.read_bytes()), before)

        # The rejected receipt did not consume its cause; equality and advancement
        # on A are valid even though both exceed B's unrelated numeric range.
        returned['monotonic_ns'] = 900
        head = cold.append(returned)
        self.assertEqual(cold.records()[-1]['event'], returned)
        self.assertEqual(cold.verify(), head)

        f2 = self.new()
        f2.send('before', context(), clock_id='clock-a', monotonic_ns=900,
                utc='2026-01-01T00:00:10.000000Z')
        f2.send('decision', decision('abstain', f2.last), clock_id='clock-b',
                monotonic_ns=40, utc='2025-12-31T23:59:00.000000Z')
        advancing = f2.event('after', empty(), clock_id='clock-a', monotonic_ns=901,
                             utc='2025-01-01T00:00:00.000000Z')
        cold2 = Journal(f2.base, 'fixture')
        advancing_head = cold2.append(advancing)
        self.assertEqual(cold2.verify(), advancing_head)

    def test_cold_replay_refuses_structurally_consistent_regressing_clock_without_repair(self):
        f = self.new()
        f.send('before', context(), clock_id='clock-a', monotonic_ns=900)
        f.send('decision', decision('abstain', f.last), clock_id='clock-b',
               monotonic_ns=40, utc='2025-12-31T23:59:00.000000Z')
        event = f.event('after', empty(), clock_id='clock-a', monotonic_ns=899,
                        utc='2025-01-01T00:00:00.000000Z')

        # Forge only the chain envelope, as if this semantically invalid event
        # had been durably written. Its JSON, sequence, hashes, size and tip agree.
        tip = json.loads((f.path / 'tip.json').read_bytes())['body']
        record = storage._record(tip, event)
        line = canonical(record) + b'\n'
        (f.path / 'events.jsonl').write_bytes(
            (f.path / 'events.jsonl').read_bytes() + line)
        storage._store_tip(f.path, storage._advance(tip, record, len(line)))

        cold = Journal(f.base, 'fixture')
        before = files(f.path)
        for operation in (cold.verify, cold.records, cold.project, cold.recover):
            with self.assertRaises(IntegrityError):
                operation()
            self.assertEqual(files(f.path), before)
