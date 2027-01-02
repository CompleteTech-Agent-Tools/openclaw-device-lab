"""Only fabricated metadata, always in a disposable owner-only directory."""
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from unittest.mock import patch

from common import Hold, decode, encode, fields, load, save, sha
from ledger import journal, number

HERE = Path(__file__).resolve().parent
WHEN = '2001-01-01T00:00:00Z'


def h(tag):
    return sha(str(tag).encode())


def request(tag, kind='turn', parent=None):
    reviewer = kind == 'review'
    return dict(kind=kind, parentOC=parent, actor='reviewer' if reviewer else 'writer',
                model='other' if reviewer else 'synthetic', plan='Z91' if reviewer else 'Z90',
                utc=WHEN, effort='fixture', prompt_sha256=h(tag), source_sha256=h('source' + tag),
                scope='sample', lease='none', base_revision=None, paths=[], seconds=10,
                concurrency=1, remainingUSD=1, privateReference='sample-' + tag)


def outcome(tag, *, empty=False, reviewer=False):
    n = dict(sessionId=tag, session_key=tag, runId=tag, model='other' if reviewer else 'synthetic',
             effort='fixture', start=WHEN, end=WHEN, requestCount=1, history_sha256=h(tag + ':history'),
             response_sha256=h(tag + ':response'), terminalStop='stop', client_sha256=h(tag + ':cli'),
             finalLFomitted=True, costType='unknown')
    if empty:
        n.update(model=None, effort=None, requestCount=0, history_sha256=None, response_sha256=None,
                 finalLFomitted=None, terminalStop='fixture refusal')
    return dict(native=n, reportedUSD=None, tools=0)


def register():
    rows = []
    for i, tag in enumerate(('first', 'no-event', 'open'), 1):
        row = request(tag)
        del row['kind']
        row['id'] = number(i)
        if i < 3:
            row.update(outcome(tag, empty=i == 2))
        else:
            row['status'] = 'reserved'
        rows.append(row)
    return dict(source='synthetic', prerequisites={}, current=rows[-1]['id'], records=rows)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / 'events'
        self.data = register()
        self.pin = save(self.root / 'projection', self.data)
        with journal(self.db, create=True) as log:
            log.migrate(self.data, self.pin)
            self.head = log.head

    def append(self, op, body):
        with journal(self.db, head=self.head, write=True) as log:
            result = log.append(op, body)
            self.head = log.head
        return result

    def test_migration_detaches_prerequisites_and_imported_records(self):
        data, _, acceptance = self.legacy_history()
        data['records'][3]['verdict'] = acceptance
        data['prerequisites']['Z92'] = acceptance.copy()
        projection = self.root / 'original'
        pin = save(projection, data)
        original = load(projection, pin)
        db = self.root / 'migration'
        with journal(db, create=True) as log:
            log.migrate(data, pin)
            head, index = log.head, log.index()
            data['prerequisites']['Z92']['verdict'] = 'HOLD'
            data['records'][0]['paths'].append('edited')
            data['records'][2]['native']['response_sha256'] = h('edited')
            acceptance['operatorChecks'] = 'edited'
            self.assertEqual(log.meta['prerequisites'], original['prerequisites'])
            self.assertEqual(log.projection(), original)
            log.compare(original, pin)

        with journal(db, head=head) as log:
            self.assertEqual(log.index(), index)
            log.compare(original, pin)

    def test_migration_preserves_reserved_and_reconciled_interruptions(self):
        data = register()
        first, _, pending = data['records']
        # The native run ended before the operator annotated it.
        first['interruption'] = dict(utc='2001-01-01T00:00:10Z', evidence_sha256=h('first-stop'))
        pending['interruption'] = dict(utc='2001-01-01T00:00:20Z', evidence_sha256=h('open-stop'))
        source = self.root / 'interrupted-projection'
        pin = save(source, data)
        db = self.root / 'interrupted-ledger'
        with journal(db, create=True) as log:
            log.migrate(load(source, pin), pin)
            head = log.head

        entries = [
            dict(position=1, kind='turn', state='completed', prompt='recorded'),
            dict(position=2, kind='turn', state='abandoned', prompt='no-gateway-event'),
            dict(position=3, kind='turn', state='interrupted', prompt='unknown'),
        ]
        expected_index = dict(publication='PENDING INDEPENDENT REVIEW', entries=entries)
        later = outcome('open-reconciled')
        with journal(db, head=head, write=True) as log:
            log.compare(data, pin)
            self.assertEqual(log.projection(), data)
            self.assertEqual(log.index(), expected_index)
            log.append('outcome', dict(id=pending['id'], value=later))
            head = log.head

        with journal(db, head=head) as log:
            log.compare(load(source, pin), pin)
            self.assertEqual(log.records[first['id']]['interruption'], first['interruption'])
            self.assertEqual(log.records[pending['id']]['interruption'], pending['interruption'])
            self.assertEqual(log.records[pending['id']]['native'], later['native'])
            entries[-1].update(state='completed', prompt='recorded')
            self.assertEqual(log.index(), expected_index)

    def test_reservation_and_interruption_detach_supplied_values(self):
        body = request('detached') | {'paths': ['original']}
        interruption = dict(utc=WHEN, evidence_sha256=h('original'))
        with journal(self.db, head=self.head, write=True) as log:
            ref = log.append('reserve', body)
            body['paths'][0] = 'edited'
            log.append('interrupt', dict(id=ref, value=interruption))
            interruption['evidence_sha256'] = h('edited')
            self.assertEqual(log.records[ref]['paths'], ['original'])
            self.assertEqual(log.records[ref]['interruption']['evidence_sha256'], h('original'))
            head, index = log.head, log.index()

        with journal(self.db, head=head) as log:
            self.assertEqual(log.records[ref]['paths'], ['original'])
            self.assertEqual(log.records[ref]['interruption']['evidence_sha256'], h('original'))
            self.assertEqual(log.index(), index)
            log.compare(self.data, self.pin)

    def test_decision_binds_committed_responses_after_caller_edits(self):
        target = number(3)
        answer = outcome('answer')
        assessment = outcome('assessment', reviewer=True)
        with journal(self.db, head=self.head, write=True) as log:
            log.append('outcome', dict(id=target, value=answer))
            review = log.append('reserve', request('assessment', 'review', target))
            log.append('outcome', dict(id=review, value=assessment))
            verdict = dict(target=target, digest=h('answer:response'), review=review,
                           reviewDigest=h('assessment:response'), verdict='ACCEPT',
                           appliesTo='Z90', operatorChecks='synthetic', time=WHEN)
            head, seq = log.head, log.seq
            for key, body in (('digest', answer), ('reviewDigest', assessment)):
                edited = h('edited-' + key)
                body['native']['response_sha256'] = edited
                with self.assertRaisesRegex(Hold, 'review not bound to exact response', msg=key):
                    log.append('decision', dict(id=review, value=verdict | {key: edited}))
                self.assertEqual((log.head, log.seq), (head, seq))
                self.assertNotIn('verdict', log.records[review])
                self.assertEqual(log.db.execute('SELECT COUNT(*) FROM events').fetchone(), (seq,))

            log.append('decision', dict(id=review, value=verdict))
            verdict['verdict'] = 'CHANGES REQUIRED'
            self.assertEqual(log.records[review]['verdict']['verdict'], 'ACCEPT')
            head, index = log.head, log.index()
            log.compare(self.data, self.pin)

        with journal(self.db, head=head) as log:
            self.assertEqual(log.seq, seq + 1)
            self.assertEqual(log.records[review]['verdict']['verdict'], 'ACCEPT')
            self.assertEqual(log.index(), index)
            log.compare(self.data, self.pin)

    def test_failed_insert_poisoning_discards_reservation_and_native_state(self):
        def fail_next_insert(log):
            armed = [False]

            def fail_once():
                if armed[0]:
                    armed[0] = False
                    return 1
                return 0

            log.db.create_function('fail_once', 0, fail_once)
            log.db.execute('''CREATE TEMP TRIGGER fail_event_insert BEFORE INSERT ON events
                              WHEN fail_once() = 1 BEGIN
                                  SELECT RAISE(ABORT, 'injected insert failure');
                              END''')
            return lambda: armed.__setitem__(0, True)

        cases = (
            ('reserve', request('insert-reserve-first'), request('insert-reserve-failed'),
             request('insert-reserve-later')),
            ('outcome', request('insert-native-first'), outcome('insert-native-first'),
             request('insert-native-later')),
        )
        for label, first, failing, later in cases:
            with self.subTest(operation=label):
                db = self.root / ('insert-' + label)
                with journal(db, create=True) as log:
                    log.migrate(self.data, self.pin)
                    checkpoint = log.head
                with self.assertRaises(Hold):
                    with journal(db, head=checkpoint, write=True) as log:
                        arm_failure = fail_next_insert(log)
                        allocated = log.append('reserve', first)
                        self.assertEqual(allocated, number(4))
                        arm_failure()
                        if label == 'reserve':
                            with self.assertRaises(sqlite3.DatabaseError):
                                log.append('reserve', failing)
                        else:
                            with self.assertRaises(sqlite3.DatabaseError):
                                log.append('outcome', dict(id=allocated, value=failing))
                        # The caller catches SQLite's error and continues. Context exit
                        # must refuse to commit the now inconsistent in-memory journal.
                        with self.assertRaises(Hold):
                            log.append('reserve', later)

                with journal(db, head=checkpoint) as log:
                    self.assertEqual(log.head, checkpoint)
                    self.assertEqual(log.seq, 7)
                    self.assertEqual(list(log.records), [number(1), number(2), number(3)])
                    self.assertEqual(log.refs, {'sample-first', 'sample-no-event', 'sample-open'})
                    self.assertNotIn('insert-native-first', log.seen)

                # Retrying from the last committed checkpoint reuses the next
                # allocation safely and accepts the same native run identifier.
                retry = request('insert-retry-' + label)
                with journal(db, head=checkpoint, write=True) as log:
                    allocated = log.append('reserve', retry)
                    current = log.head
                self.assertEqual(allocated, number(4))
                if label == 'outcome':
                    with journal(db, head=current, write=True) as log:
                        log.append('outcome', dict(id=allocated, value=outcome('insert-native-first')))
                        current = log.head
                with journal(db, head=current) as log:
                    self.assertEqual(log.records[allocated]['privateReference'],
                                     'sample-insert-retry-' + label)
                    self.assertEqual(len(log.refs), 4)
                    if label == 'outcome':
                        self.assertIn('insert-native-first', log.seen)
                        self.assertEqual(log.records[allocated]['native']['runId'],
                                         'insert-native-first')
                    else:
                        self.assertNotIn('insert-reserve-failed', log.refs)

    def check_commit_failure(self, op, *, lose_ack):
        allocation = number(4)
        reservation = request('commit')
        if op == 'reserve':
            payload = reservation
            value = reservation | {'id': allocation}
        else:
            self.assertEqual(self.append('reserve', reservation), allocation)
            value = outcome('commit')
            payload = dict(id=allocation, value=value)

        query = 'SELECT seq,op,ref,body,previous,hash FROM events ORDER BY seq'
        previous = self.head
        with journal(self.db, head=previous) as log:
            rows = log.db.execute(query).fetchall()
            index = log.index()
            records = log.records
            log.compare(self.data, self.pin)

        # Keep both checkpoints outside the failed writer. Derive the second
        # from the fixture before submitting anything, never from recovery reads.
        seq = len(rows) + 1
        candidate = sha(encode([seq, op, 4, value, previous]))
        event = (seq, op, 4, encode(value).decode(), previous, candidate)

        class FailingCommit(sqlite3.Connection):
            def commit(self):
                if lose_ack:
                    super().commit()
                raise sqlite3.OperationalError('injected commit failure')

        connect = partial(sqlite3.connect, factory=FailingCommit)
        with patch('ledger.sqlite3.connect', connect):
            with self.assertRaisesRegex(sqlite3.OperationalError, 'injected commit failure'):
                with journal(self.db, head=previous, write=True) as log:
                    self.assertEqual(log.append(op, payload), allocation)
                    self.assertTrue(log.db.in_transaction)
                    self.assertEqual((log.seq, log.head), (seq, candidate))
                    self.assertEqual(log.db.execute(query).fetchall(), rows + [event])

        if lose_ack:
            current, stale = candidate, previous
            rows.append(event)
            if op == 'reserve':
                records[allocation] = value | {'_reserved_kind': 'turn'}
                index['entries'].append(dict(position=4, kind='turn', state='reserved', prompt='unknown'))
            else:
                records[allocation].update(value)
                index['entries'][-1].update(state='completed', prompt='recorded')
        else:
            current, stale = previous, candidate

        # Reconcile without resubmitting the uncertain operation.
        for write in (False, True):
            with self.assertRaisesRegex(Hold, 'stale'):
                with journal(self.db, head=stale, write=write):
                    self.fail('stale checkpoint admitted')
        with journal(self.db, head=current) as log:
            self.assertEqual(log.db.execute(query).fetchall(), rows)
            self.assertEqual((log.seq, log.head), (len(rows), current))
            log.compare(load(self.root / 'projection', self.pin), self.pin)
            self.assertEqual(log.imported, self.data)
            self.assertEqual(log.index(), index)
            self.assertEqual(log.records, records)
            self.assertEqual(log.refs, {r['privateReference'] for r in records.values()})
            self.assertEqual(log.seen, {r['native']['runId'] for r in records.values() if 'native' in r})

        with journal(self.db, head=current, write=True) as log:
            self.assertEqual(log.append('reserve', request('next')), number(len(records) + 1))
            next_head = log.head
        with journal(self.db, head=next_head) as log:
            self.assertEqual(log.seq, len(rows) + 1)
            self.assertEqual(log.db.execute(query).fetchall()[:-1], rows)

    def test_reservation_rolls_back_before_commit(self):
        self.check_commit_failure('reserve', lose_ack=False)

    def test_outcome_rolls_back_before_commit(self):
        self.check_commit_failure('outcome', lose_ack=False)

    def test_reservation_survives_lost_commit_acknowledgement(self):
        self.check_commit_failure('reserve', lose_ack=True)

    def test_outcome_survives_lost_commit_acknowledgement(self):
        self.check_commit_failure('outcome', lose_ack=True)

    def test_two_independent_connections_race_one_stale_then_retry(self):
        start = threading.Barrier(2)

        def writer(tag):
            start.wait(5)
            try:
                with journal(self.db, head=self.head, write=True) as log:
                    ref = log.append('reserve', request(tag))
                    return tag, ref, log.head
            except Hold as e:
                self.assertIn('stale', str(e))
                return tag, None, None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(writer, ('left', 'right')))
        [(loser, _, _)] = [r for r in results if not r[1]]
        [(_, first, self.head)] = [r for r in results if r[1]]
        second = self.append('reserve', request(loser))
        self.assertEqual((first, second), (number(4), number(5)))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(len(log.records), len(set(log.records)))
            self.assertEqual(len(log.records), 5)
            self.assertEqual(len(log.refs), 5)

    def test_competing_decisions_commit_once_and_bind_exact_responses(self):
        def completed_review(log, target, tag):
            review = log.append('reserve', request(tag, 'review', target))
            log.append('outcome', dict(id=review, value=outcome(tag, reviewer=True)))
            return review

        for winning_verdict in ('ACCEPT', 'CHANGES REQUIRED'):
            with self.subTest(winning_verdict=winning_verdict):
                db = self.root / ('race-' + winning_verdict.lower().replace(' ', '-'))
                with journal(db, create=True) as log:
                    log.migrate(self.data, self.pin)
                    target = log.append('reserve', request('race-target'))
                    log.append('outcome', dict(id=target, value=outcome('race-target')))
                    review = completed_review(log, target, 'race-review')
                    other_target = log.append('reserve', request('other-target'))
                    log.append('outcome', dict(id=other_target,
                                               value=outcome('other-target')))
                    other_review = completed_review(log, other_target, 'other-review')
                    checkpoint = log.head

                verdicts = {
                    value: dict(target=target, digest=h('race-target:response'), review=review,
                                reviewDigest=h('race-review:response'), verdict=value,
                                appliesTo='Z90', operatorChecks='synthetic concurrent review',
                                time=WHEN)
                    for value in ('ACCEPT', 'CHANGES REQUIRED')
                }
                start = threading.Barrier(2)
                winner_done = threading.Event()

                def writer(value):
                    start.wait(5)
                    if value != winning_verdict:
                        if not winner_done.wait(5):
                            return value, 'winner timed out'
                    try:
                        with journal(db, head=checkpoint, write=True) as log:
                            log.append('decision', dict(id=review, value=verdicts[value]))
                            new_head = log.head
                        if value == winning_verdict:
                            winner_done.set()
                        return value, new_head
                    except Hold as exc:
                        return value, exc

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(writer, value)
                               for value in ('ACCEPT', 'CHANGES REQUIRED')]
                    results = [future.result(timeout=10) for future in futures]
                winner_result = next(result for result in results if result[0] == winning_verdict)
                loser_result = next(result for result in results if result[0] != winning_verdict)
                self.assertIsInstance(winner_result[1], str)
                self.assertIsInstance(loser_result[1], Hold)
                self.assertIn('stale', str(loser_result[1]))

                # Retrying the losing decision at the new head is still a duplicate.
                committed_head = winner_result[1]
                with self.assertRaises(Hold), journal(db, head=committed_head, write=True) as log:
                    log.append('decision', dict(id=review,
                                                value=verdicts[loser_result[0]]))
                with journal(db, head=committed_head) as log:
                    self.assertEqual(log.head, committed_head)
                    self.assertEqual(log.records[review]['verdict'], verdicts[winning_verdict])
                    self.assertEqual(log.records[review]['verdict']['digest'],
                                     h('race-target:response'))
                    self.assertEqual(log.records[review]['verdict']['reviewDigest'],
                                     h('race-review:response'))
                    self.assertEqual(log.seq, 16)
                    with sqlite3.connect(db) as connection:
                        self.assertEqual(connection.execute('SELECT COUNT(*) FROM events').fetchone()[0], 16)
                    log.compare(self.data, self.pin)
                    self.assertEqual(log.imported, self.data)
                    self.assertEqual(log.index()['entries'][-1],
                                     dict(position=7, kind='review', state='completed',
                                          prompt='recorded'))

                correction = request('race-correction', 'correction', review)
                correction['utc'] = WHEN
                if winning_verdict == 'CHANGES REQUIRED':
                    with journal(db, head=committed_head, write=True) as log:
                        correction_id = log.append('reserve', correction)
                    with journal(db, head=log.head) as log:
                        self.assertEqual(log.records[correction_id]['parentOC'], review)
                else:
                    with self.assertRaises(Hold), journal(db, head=committed_head, write=True) as log:
                        log.append('reserve', correction)
                    with journal(db, head=committed_head) as log:
                        self.assertEqual(log.head, committed_head)

                # The unrelated completed review gets its own exact, valid decision.
                second = dict(target=other_target, digest=h('other-target:response'),
                              review=other_review, reviewDigest=h('other-review:response'),
                              verdict='ACCEPT', appliesTo='Z90',
                              operatorChecks='synthetic independent review', time=WHEN)
                with journal(db, head=log.head if winning_verdict == 'CHANGES REQUIRED'
                             else committed_head, write=True) as writer_log:
                    writer_log.append('decision', dict(id=other_review, value=second))
                    final_head = writer_log.head
                with journal(db, head=final_head) as log:
                    self.assertEqual(log.records[review]['verdict'], verdicts[winning_verdict])
                    self.assertEqual(log.records[other_review]['verdict'], second)
                    self.assertEqual(log.seq, 17 if winning_verdict == 'ACCEPT' else 18)
                    with sqlite3.connect(db) as connection:
                        self.assertEqual(connection.execute('SELECT COUNT(*) FROM events').fetchone()[0],
                                         log.seq)
                    log.compare(self.data, self.pin)
                    self.assertEqual(log.imported, self.data)

    def test_immediate_lock_refuses_competing_writer_without_consuming_allocation(self):
        checkpoint = self.head
        pinned = sqlite3.connect(self.db, timeout=0, isolation_level=None)
        self.addCleanup(pinned.close)
        pinned.execute('PRAGMA busy_timeout=0')

        with journal(self.db, head=checkpoint, write=True) as blocker:
            pinned.execute('BEGIN')
            self.assertEqual(pinned.execute('SELECT COUNT(*) FROM events').fetchone()[0], 7)
            allocated = blocker.append('reserve', request('lock-owner'))
            self.assertEqual(allocated, number(4))

            # A competing ledger writer cannot enter or consume the next slot.
            real_connect = sqlite3.connect

            def short_connect(*args, **kwargs):
                kwargs['timeout'] = 0
                return real_connect(*args, **kwargs)

            with patch('ledger.sqlite3.connect', side_effect=short_connect):
                with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                    with journal(self.db, head=checkpoint, write=True) as contender:
                        contender.append('reserve', request('lock-contender'))
            self.assertEqual(blocker.db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 8)

            # The pinned reader still sees the old committed checkpoint.
            self.assertEqual(pinned.execute('SELECT COUNT(*) FROM events').fetchone()[0], 7)
            pinned.rollback()

        committed_head = blocker.head
        with self.assertRaises(Hold), journal(self.db, head=checkpoint, write=True):
            pass
        with journal(self.db, head=committed_head) as log:
            self.assertEqual(log.records[allocated]['privateReference'], 'sample-lock-owner')
            self.assertEqual(log.seq, 8)
            self.assertEqual(log.index()['entries'][-1]['position'], 4)

    def test_rollback_journal_busy_commit_rolls_back_and_retry_allocates_once(self):
        db = self.root / 'busy-commit'
        with journal(db, create=True) as log:
            log.migrate(self.data, self.pin)
            checkpoint = log.head
            original_index = log.index()

        reader = sqlite3.connect(db, timeout=0, isolation_level=None)
        self.addCleanup(reader.close)
        reader.execute('PRAGMA busy_timeout=0')
        reader.execute('PRAGMA journal_mode=DELETE')
        self.assertEqual(reader.execute('PRAGMA journal_mode').fetchone()[0], 'delete')
        reader.execute('BEGIN')
        self.assertEqual(reader.execute('SELECT COUNT(*) FROM events').fetchone()[0], 7)

        real_connect = sqlite3.connect
        writer_connections = []

        def remember_writer(*args, **kwargs):
            connection = real_connect(*args, **kwargs)
            writer_connections.append(connection)
            return connection

        with patch('ledger.sqlite3.connect', side_effect=remember_writer):
            with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                with journal(db, head=checkpoint, write=True) as log:
                    log.db.execute('PRAGMA busy_timeout=0')
                    self.assertEqual(log.append('reserve', request('busy-append')), number(4))
                    pending_head = log.head
                    with self.assertRaises(Hold):
                        with journal(db, head=pending_head):
                            pass
        self.assertEqual(len(writer_connections), 2)  # writer plus rejected pending-head reader
        for connection in writer_connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('SELECT 1')
        reader.rollback()
        reader.close()

        with journal(db, head=checkpoint) as log:
            self.assertEqual(log.head, checkpoint)
            self.assertEqual(log.seq, 7)
            self.assertEqual(log.index(), original_index)
            self.assertEqual(list(log.records), [number(1), number(2), number(3)])

        with journal(db, head=checkpoint, write=True) as log:
            allocated = log.append('reserve', request('busy-retry'))
            committed_head = log.head
        self.assertEqual(allocated, number(4))
        with self.assertRaises(Hold), journal(db, head=checkpoint, write=True):
            pass
        with journal(db, head=committed_head) as log:
            self.assertEqual(log.records[allocated]['privateReference'], 'sample-busy-retry')
            self.assertEqual(log.seq, 8)
            self.assertEqual(log.index()['entries'][-1],
                             dict(position=4, kind='turn', state='reserved', prompt='unknown'))

    def test_process_death_after_reservation_does_not_recycle(self):
        script = '''import os, sys
from ledger import journal
from test_ledger import request
with journal(sys.argv[1], head=sys.argv[2], write=True) as log:
    log.append('reserve', request('crash'))
print(log.head, flush=True)
os._exit(73)'''
        p = subprocess.run([sys.executable, '-BEs', '-c', script, self.db, self.head],
                           cwd=HERE, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, 73)
        self.head = p.stdout.decode().strip()
        self.append('interrupt', dict(id=number(4), value=dict(utc=WHEN, evidence_sha256=h('stop'))))
        self.assertEqual(self.append('reserve', request('after')), number(5))
        with journal(self.db, head=self.head) as log:
            row = log.index()['entries'][3]
            self.assertEqual((row['state'], row['prompt']), ('interrupted', 'unknown'))
            self.assertNotIn('native', log.records[number(4)])

    def test_interruption_reconciles_without_reusing_or_rewriting_evidence(self):
        interruption = dict(utc=WHEN, evidence_sha256=h('synthetic-interruption'))
        failed = outcome('reconciled-failed')
        failed['native']['terminalStop'] = 'fixture failure'
        cases = (
            ('completed', outcome('reconciled-complete'), 'completed', 'recorded'),
            ('failed', failed, 'failed', 'recorded'),
            ('no-event', outcome('reconciled-no-event', empty=True), 'abandoned', 'no-gateway-event'),
        )

        for offset, (label, native_outcome, state, prompt) in enumerate(cases):
            with self.subTest(label=label):
                position = 4 + offset * 2
                allocation = number(position)
                allocated = self.append('reserve', request('interrupted-' + label))
                self.assertEqual(allocated, allocation)
                with journal(self.db, head=self.head) as log:
                    self.assertEqual(log.index()['entries'][-1],
                                     dict(position=position, kind='turn', state='reserved', prompt='unknown'))

                stale_head = self.head
                self.append('interrupt', dict(id=allocated, value=interruption))
                interrupted_head = self.head
                with journal(self.db, head=interrupted_head) as log:
                    self.assertEqual(log.records[allocated]['interruption'], interruption)
                    self.assertEqual(log.index()['entries'][-1],
                                     dict(position=position, kind='turn', state='interrupted', prompt='unknown'))
                with self.assertRaises(Hold), journal(self.db, head=stale_head, write=True):
                    pass
                self.assertEqual(self.head, interrupted_head)

                # Refused duplicate interruptions do not move the durable head.
                with self.assertRaises(Hold):
                    self.append('interrupt', dict(id=allocated, value=interruption))
                self.assertEqual(self.head, interrupted_head)
                with journal(self.db, head=interrupted_head) as log:
                    self.assertEqual(log.head, interrupted_head)
                    self.assertEqual(log.index()['entries'][-1]['prompt'], 'unknown')

                self.append('outcome', dict(id=allocated, value=native_outcome))
                reconciled_head = self.head
                with journal(self.db, head=reconciled_head) as log:
                    record = log.records[allocated]
                    self.assertEqual(record['interruption'], interruption)
                    self.assertEqual(log.index()['entries'][-1],
                                     dict(position=position, kind='turn', state=state, prompt=prompt))
                    log.compare(self.data, self.pin)
                    public = encode(log.index())
                    for secret in (b'reconciled-', b'synthetic-interruption', b'session_key', b'privateReference'):
                        self.assertNotIn(secret, public)

                with self.assertRaises(Hold):
                    self.append('outcome', dict(id=allocated, value=outcome('duplicate-' + label)))
                with self.assertRaises(Hold):
                    self.append('interrupt', dict(id=allocated, value=interruption))
                self.assertEqual(self.head, reconciled_head)
                with journal(self.db, head=reconciled_head) as log:
                    self.assertEqual(log.head, reconciled_head)
                    log.compare(self.data, self.pin)

                # The interrupted reservation remains consumed after reconciliation.
                self.assertEqual(self.append('reserve', request('after-' + label)), number(position + 1))
                with journal(self.db, head=self.head) as log:
                    self.assertEqual([entry['position'] for entry in log.index()['entries']],
                                     list(range(1, position + 2)))

    def test_missing_record_rejected_and_missing_outcome_unknown(self):
        self.data['records'].pop(1)
        with self.assertRaises(Hold), journal(self.root / 'gap', create=True) as log:
            log.migrate(self.data, self.pin)
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.index()['entries'][-1]['prompt'], 'unknown')
            with self.assertRaises(Hold):
                log.compare(self.data, self.pin)
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(8), value=outcome('missing')))

    def test_failed_initial_migrations_leave_no_reusable_database(self):
        cases = {}

        late = register()
        # The first two records replay successfully; the third fails validation.
        late['records'][2].update(outcome('late-invalid'))
        late['records'][2]['native']['requestCount'] = 0
        cases['late-invalid-outcome'] = (late, 'no event')

        unbound = register()
        unbound['prerequisites'] = {'Z90': dict(review=number(1), verdict='ACCEPT', appliesTo='Z90')}
        cases['unbound-prerequisite'] = (unbound, 'unbound prerequisite')

        mismatch = register()
        mismatch['records'][-1]['status'] = 'completed'
        cases['projection-mismatch'] = (mismatch, 'projection mismatch')

        annotation = dict(utc=WHEN, evidence_sha256=h('stop'))
        for label, value, reason in (
            ('null', None, 'missing or unexpected field'),
            ('missing-digest', dict(utc=WHEN), 'missing or unexpected field'),
            ('extra-field', annotation | dict(extra=True), 'missing or unexpected field'),
            ('bad-digest', annotation | dict(evidence_sha256='bad'), 'invalid evidence'),
            ('early', annotation | dict(utc='2000-12-31T23:59:59Z'), 'invalid evidence'),
            ('future', annotation | dict(utc='9999-01-01T00:00:00Z'), 'invalid evidence'),
        ):
            data = register()
            data['records'][-1]['interruption'] = value
            cases[label] = (data, reason)

        label_only = register()
        label_only['records'][-1]['status'] = 'interrupted'
        cases['label-only'] = (label_only, 'projection mismatch')

        contradictory = register()
        contradictory['records'][0].update(interruption=annotation, status='reserved')
        cases['reserved-with-outcome'] = (contradictory, 'projection mismatch')

        for label, (data, reason) in cases.items():
            with self.subTest(label=label):
                db = self.root / ('failed-' + label)
                original = encode(data)
                projection = self.root / ('pin-' + label)
                pin = save(projection, data)
                original_projection = projection.read_bytes()
                with self.assertRaisesRegex(Hold, reason), journal(db, create=True) as log:
                    log.migrate(data, pin)
                self.assertEqual(encode(data), original)
                self.assertEqual(projection.read_bytes(), original_projection)

                # A new SQLite connection sees no committed schema or journal rows.
                independent = sqlite3.connect(db)
                try:
                    self.assertEqual(independent.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [])
                finally:
                    independent.close()

                # The failed file has neither a usable checkpoint nor a pending index.
                with self.assertRaises((Hold, sqlite3.DatabaseError)), journal(db, head=pin):
                    pass
                with self.assertRaises(FileExistsError):
                    with journal(db, create=True):
                        pass

        # A separate, untouched source imports and verifies at a fresh filename.
        valid = register()
        valid_bytes = encode(valid)
        valid_pin = save(self.root / 'valid-pinned-projection', valid)
        fresh = self.root / 'valid-fresh-ledger'
        with journal(fresh, create=True) as log:
            log.migrate(valid, valid_pin)
            valid_head = log.head
        self.assertEqual(encode(valid), valid_bytes)
        with journal(fresh, head=valid_head) as log:
            log.compare(valid, valid_pin)
            self.assertEqual(log.index()['entries'], [
                dict(position=1, kind='turn', state='completed', prompt='recorded'),
                dict(position=2, kind='turn', state='abandoned', prompt='no-gateway-event'),
                dict(position=3, kind='turn', state='reserved', prompt='unknown'),
            ])

    def test_no_event_never_becomes_prompt_and_lf_metadata_survives(self):
        with journal(self.db, head=self.head) as log:
            log.compare(self.data, self.pin)
            n = log.imported['records'][0]['native']
            self.assertTrue(n['finalLFomitted'])
            self.assertNotEqual(n['history_sha256'], log.imported['records'][0]['prompt_sha256'])
            self.assertEqual(log.index()['entries'][1]['prompt'], 'no-gateway-event')
            public = encode(log.index())
            self.assertIn(b'PENDING', public)
            for field in (b'first', b'OC-', b'model', b'session', b'utc', b'sha256', b'private'):
                self.assertNotIn(field, public)
        bad = outcome('bad', empty=True)
        bad['native']['history_sha256'] = h('forbidden')
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(3), value=bad))

    def test_review_reservation_requires_completed_independent_target(self):
        def at(tag, timestamp=WHEN):
            return request(tag) | {'utc': timestamp}

        def result_at(tag, timestamp=WHEN, *, reviewer=False, empty=False, failed=False):
            body = outcome(tag, reviewer=reviewer, empty=empty)
            body['native']['start'] = timestamp
            body['native']['end'] = timestamp
            if failed:
                body['native']['terminalStop'] = 'fixture failure'
            return body

        # The imported third reservation remains open; the other cases exercise
        # every recorded state that must not accept an independent review.
        reserved = number(3)
        interrupted = self.append('reserve', at('review-interrupted'))
        self.append('interrupt', dict(id=interrupted,
                                      value=dict(utc=WHEN, evidence_sha256=h('review-stop'))))
        abandoned = self.append('reserve', at('review-abandoned'))
        self.append('outcome', dict(id=abandoned,
                                    value=result_at('review-abandoned', empty=True)))
        failed = self.append('reserve', at('review-failed'))
        self.append('outcome', dict(id=failed,
                                    value=result_at('review-failed', failed=True)))
        same_model = self.append('reserve', at('review-same-model') | {'model': 'other'})
        self.append('outcome', dict(id=same_model,
                                    value=result_at('review-same-model', reviewer=True)))

        completed = self.append('reserve', at('review-chronology'))
        completion = '2001-01-01T00:00:30Z'
        self.append('outcome', dict(id=completed, value=result_at('review-chronology', completion)))

        cases = (
            ('reserved', reserved, WHEN),
            ('interrupted', interrupted, WHEN),
            ('abandoned', abandoned, WHEN),
            ('failed-with-response', failed, WHEN),
            ('reviewer-model', same_model, WHEN),
            ('before-completion', completed, '2001-01-01T00:00:29Z'),
        )
        supplied_reference = 'retry-after-refusals'
        for label, target, timestamp in cases:
            with self.subTest(label=label):
                checkpoint = self.head
                with journal(self.db, head=checkpoint) as log:
                    prior_index = encode(log.index())
                    prior_projection = encode(log.imported)
                    log.compare(self.data, self.pin)
                prior_pin = (self.root / 'projection').read_bytes()
                with self.assertRaises(Hold):
                    self.append('reserve', request('refused-' + label, 'review', target) |
                                {'utc': timestamp, 'privateReference': supplied_reference})
                self.assertEqual(self.head, checkpoint)
                with journal(self.db, head=checkpoint) as log:
                    self.assertEqual(log.head, checkpoint)
                    self.assertEqual(encode(log.index()), prior_index)
                    self.assertEqual(encode(log.imported), prior_projection)
                    log.compare(self.data, self.pin)
                    self.assertEqual(number(len(log.records) + 1), number(9))
                self.assertEqual((self.root / 'projection').read_bytes(), prior_pin)

        # Equality with native completion is eligible, and the private reference
        # supplied to every refused attempt is still available for this reserve.
        exact = self.append('reserve', request('review-at-completion', 'review', completed) |
                            {'utc': completion, 'privateReference': supplied_reference})
        self.assertEqual(exact, number(9))

    def test_reconciled_interruption_accepts_independent_review_and_bound_decision(self):
        def at(tag, timestamp):
            return request(tag) | {'utc': timestamp}

        def result_at(tag, timestamp, *, reviewer=False):
            body = outcome(tag, reviewer=reviewer)
            body['native']['start'] = timestamp
            body['native']['end'] = timestamp
            return body

        target = self.append('reserve', at('reconcile-review-target',
                                           '2001-01-01T00:00:30Z'))
        interruption = dict(utc='2001-01-01T00:00:31Z',
                            evidence_sha256=h('reconcile-review-interruption'))
        self.append('interrupt', dict(id=target, value=interruption))
        self.append('outcome', dict(id=target, value=result_at(
            'reconcile-review-target', '2001-01-01T00:00:32Z')))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.records[target]['interruption'], interruption)
            self.assertEqual(log.index()['entries'][-1],
                             dict(position=4, kind='turn', state='completed', prompt='recorded'))
            log.compare(self.data, self.pin)

        review = self.append('reserve', at('independent-review', '2001-01-01T00:00:32Z') |
                             {'kind': 'review', 'parentOC': target, 'actor': 'reviewer',
                              'model': 'other', 'plan': 'Z91'})
        self.append('outcome', dict(id=review, value=result_at(
            'independent-review', '2001-01-01T00:00:33Z', reviewer=True)))
        verdict = dict(target=target, digest=h('reconcile-review-target:response'),
                       review=review, reviewDigest=h('independent-review:response'),
                       verdict='ACCEPT', appliesTo='Z90',
                       operatorChecks='synthetic bounded review',
                       time='2001-01-01T00:00:34Z')
        self.append('decision', dict(id=review, value=verdict))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.records[review]['verdict'], verdict)
            self.assertEqual(log.records[target]['interruption'], interruption)
            self.assertEqual(log.index()['entries'][-1],
                             dict(position=5, kind='review', state='completed', prompt='recorded'))
            log.compare(self.data, self.pin)

    def test_child_review_rejection_correction_and_decision_are_distinct(self):
        def at(tag, plan):
            return request(tag) | {'plan': plan}

        def complete_target(tag, plan):
            target = self.append('reserve', at(tag, plan))
            self.append('outcome', dict(id=target, value=outcome(tag)))
            return target

        def complete_review(tag, target, plan):
            review = self.append('reserve', request(tag, 'review', target) | {'plan': plan})
            self.append('outcome', dict(id=review, value=outcome(tag, reviewer=True)))
            return review

        first = complete_target('decision-first', 'Z90')
        sibling = complete_target('decision-sibling', 'Z92')
        review = complete_review('decision-review', first, 'Z91')
        sibling_review = complete_review('sibling-review', sibling, 'Z93')
        self.assertNotEqual(outcome('decision-first')['native']['response_sha256'],
                            outcome('decision-sibling')['native']['response_sha256'])
        self.assertNotEqual(outcome('decision-review', reviewer=True)['native']['response_sha256'],
                            outcome('sibling-review', reviewer=True)['native']['response_sha256'])

        valid = dict(target=first, digest=h('decision-first:response'), review=review,
                     reviewDigest=h('decision-review:response'), verdict='CHANGES REQUIRED',
                     appliesTo='Z90', operatorChecks='synthetic', time=WHEN)
        invalid = (
            ('sibling target digest', {'digest': h('decision-sibling:response')}),
            ('sibling target id', {'target': sibling}),
            ('sibling review id', {'review': sibling_review}),
            ('sibling review digest', {'reviewDigest': h('sibling-review:response')}),
            ('immediate review plan', {'appliesTo': 'Z91'}),
            ('empty operator checks', {'operatorChecks': ''}),
            ('decision before completed review', {'time': '1999-01-01T00:00:00Z'}),
        )
        for label, change in invalid:
            with self.subTest(label=label):
                prior = self.head
                with self.assertRaises(Hold):
                    self.append('decision', dict(id=review, value=valid | change))
                self.assertEqual(self.head, prior)
                with journal(self.db, head=prior) as log:
                    self.assertEqual(log.head, prior)
                    self.assertNotIn('verdict', log.records[review])
                    log.compare(self.data, self.pin)

        self.append('decision', dict(id=review, value=valid))
        prior = self.head
        with self.assertRaises(Hold):
            self.append('decision', dict(id=review, value=valid | {'verdict': 'ACCEPT'}))
        self.assertEqual(self.head, prior)
        with journal(self.db, head=prior) as log:
            self.assertEqual(log.records[review]['verdict'], valid)
            log.compare(self.data, self.pin)

        fix = self.append('reserve', request('fix', 'correction', review) | {'plan': 'Z94'})
        self.assertEqual([first, sibling, review, sibling_review, fix],
                         list(map(number, (4, 5, 6, 7, 8))))
        self.append('outcome', dict(id=fix, value=outcome('fix')))
        corrected_review = complete_review('correction-review', fix, 'Z95')
        correction_decision = dict(
            target=fix, digest=h('fix:response'), review=corrected_review,
            reviewDigest=h('correction-review:response'), verdict='ACCEPT', appliesTo='Z90',
            operatorChecks='synthetic correction review', time=WHEN)
        prior = self.head
        with self.assertRaises(Hold):
            self.append('decision', dict(id=corrected_review,
                                         value=correction_decision | {'appliesTo': 'Z94'}))
        self.assertEqual(self.head, prior)
        with journal(self.db, head=prior) as log:
            self.assertNotIn('verdict', log.records[corrected_review])
            log.compare(self.data, self.pin)

        self.append('decision', dict(id=corrected_review, value=correction_decision))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.records[review]['verdict'], valid)
            self.assertEqual(log.records[corrected_review]['verdict'], correction_decision)
            self.assertEqual(log.imported, self.data)
            log.compare(self.data, self.pin)

    def test_correction_cannot_precede_bound_decision_and_cycles_replay(self):
        def at(tag, timestamp):
            body = request(tag)
            body['utc'] = timestamp
            return body

        def result_at(tag, timestamp, *, reviewer=False):
            body = outcome(tag, reviewer=reviewer)
            body['native']['start'] = timestamp
            body['native']['end'] = timestamp
            return body

        child = self.append('reserve', at('chronology-child', '2001-01-01T00:00:01Z') |
                            {'kind': 'child', 'parentOC': number(3)})
        self.append('outcome', dict(id=child, value=result_at('chronology-child',
                                                               '2001-01-01T00:00:02Z')))
        review = self.append('reserve', at('chronology-review', '2001-01-01T00:00:03Z') |
                             {'kind': 'review', 'parentOC': child,
                              'actor': 'reviewer', 'model': 'other', 'plan': 'Z91'})
        self.append('outcome', dict(id=review, value=result_at('chronology-review',
                                                               '2001-01-01T00:00:04Z', reviewer=True)))
        verdict = dict(target=child, digest=h('chronology-child:response'), review=review,
                       reviewDigest=h('chronology-review:response'), verdict='CHANGES REQUIRED',
                       appliesTo='Z90', operatorChecks='synthetic', time='2001-01-01T00:00:05Z')
        self.append('decision', dict(id=review, value=verdict))

        # Rejected reservation must leave both the durable checkpoint and allocation
        # sequence untouched. Equality with the bound decision time is permitted.
        checkpoint = self.head
        early = at('chronology-early', '2001-01-01T00:00:04Z') | {
            'kind': 'correction', 'parentOC': review}
        with self.assertRaises(Hold):
            self.append('reserve', early)
        self.assertEqual(self.head, checkpoint)
        first_fix = self.append('reserve', at('chronology-equal', '2001-01-01T00:00:05Z') |
                                {'kind': 'correction', 'parentOC': review})
        self.assertEqual(first_fix, number(6))
        self.append('outcome', dict(id=first_fix, value=result_at('chronology-equal',
                                                                   '2001-01-01T00:00:06Z')))

        # A second completed review cycle can bind its own later decision time.
        review2 = self.append('reserve', at('chronology-review-2', '2001-01-01T00:00:07Z') |
                              {'kind': 'review', 'parentOC': first_fix,
                               'actor': 'reviewer', 'model': 'other', 'plan': 'Z91'})
        self.append('outcome', dict(id=review2, value=result_at('chronology-review-2',
                                                                 '2001-01-01T00:00:08Z', reviewer=True)))
        verdict2 = dict(target=first_fix, digest=h('chronology-equal:response'), review=review2,
                        reviewDigest=h('chronology-review-2:response'), verdict='CHANGES REQUIRED',
                        appliesTo='Z90', operatorChecks='synthetic', time='2001-01-01T00:00:09Z')
        self.append('decision', dict(id=review2, value=verdict2))
        later_fix = self.append('reserve', at('chronology-later', '2001-01-01T00:00:10Z') |
                                {'kind': 'correction', 'parentOC': review2})
        self.assertEqual(later_fix, number(8))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.records[later_fix]['parentOC'], review2)

    def test_legacy_inferred_correction_import_checks_decision_time(self):
        child = request('legacy-child') | {'id': number(1), 'utc': '2001-01-01T00:00:01Z'}
        child.update(outcome('legacy-child'))
        child['native']['start'] = child['native']['end'] = '2001-01-01T00:00:02Z'
        review = request('legacy-review') | {
            'id': number(2), 'parentOC': number(1), 'actor': 'reviewer', 'model': 'other',
            'plan': 'Z91', 'utc': '2001-01-01T00:00:03Z'}
        review.update(outcome('legacy-review', reviewer=True))
        review['native']['start'] = review['native']['end'] = '2001-01-01T00:00:04Z'
        review['verdict'] = dict(
            target=number(1), digest=h('legacy-child:response'), review=number(2),
            reviewDigest=h('legacy-review:response'), verdict='CHANGES REQUIRED',
            appliesTo='Z90', operatorChecks='synthetic', time='2001-01-01T00:00:06Z')
        correction = request('legacy-fix') | {
            'id': number(3), 'parentOC': number(2), 'utc': '2001-01-01T00:00:05Z'}
        correction.update(outcome('legacy-fix'))
        data = dict(source='synthetic', prerequisites={}, current=number(3),
                    records=[child, review, correction])
        pin = save(self.root / 'legacy-projection', data)
        with self.assertRaises(Hold), journal(self.root / 'legacy-events', create=True) as log:
            log.migrate(data, pin)

    def legacy_history(self):
        def legacy_row(tag, allocation, timestamp, *, parent=None, actor='writer', model='synthetic',
                       plan='Z90', reviewer=False):
            row = request(tag) | {'id': number(allocation), 'parentOC': parent, 'actor': actor,
                                  'model': model, 'plan': plan, 'utc': timestamp}
            del row['kind']
            row.update(outcome(tag, reviewer=reviewer))
            row['native']['start'] = row['native']['end'] = timestamp
            return row

        first = legacy_row('stable-root', 1, '2001-01-01T00:00:01Z')
        review = legacy_row('stable-review', 2, '2001-01-01T00:00:03Z', parent=number(1),
                            actor='reviewer', model='other', plan='Z91', reviewer=True)
        legacy_writer = legacy_row('stable-writer', 3, '2001-01-01T00:00:05Z', parent=number(2),
                                   plan='Z92')
        descendant_review = legacy_row('stable-descendant-review', 4, '2001-01-01T00:00:07Z',
                                       parent=number(3), actor='reviewer', model='other',
                                       plan='Z93', reviewer=True)
        data = dict(source='synthetic', prerequisites={}, current=number(4),
                    records=[first, review, legacy_writer, descendant_review])
        review_decision = dict(target=number(1), digest=h('stable-root:response'), review=number(2),
                               reviewDigest=h('stable-review:response'), verdict='CHANGES REQUIRED',
                               appliesTo='Z90', operatorChecks='synthetic',
                               time='2001-01-01T00:00:08Z')
        writer_decision = dict(target=number(3), digest=h('stable-writer:response'),
                               review=number(4), reviewDigest=h('stable-descendant-review:response'),
                               verdict='ACCEPT', appliesTo='Z92',
                               operatorChecks='synthetic descendant review',
                               time='2001-01-01T00:00:09Z')
        return data, review_decision, writer_decision

    def test_import_seal_requires_exact_accepted_prerequisite(self):
        def reviewed_register(verdict='ACCEPT'):
            data, first, sibling = self.legacy_history()
            _, review, other_writer, other_review = data['records']
            # Keep the second writer independent even if the first review requests changes.
            other_writer['parentOC'] = None
            review['verdict'] = first | {'verdict': verdict}
            other_review['verdict'] = sibling
            data['prerequisites'] = {'Z90': review['verdict'].copy()}
            return data

        def import_and_reopen(label):
            data = reviewed_register()
            source = self.root / (label + '-source')
            pin = save(source, data)
            db = self.root / (label + '-events')
            with journal(db, create=True) as log:
                log.migrate(load(source, pin), pin)
                head = log.head
            with journal(db, head=head) as log:
                log.compare(data, pin)
                self.assertEqual(encode(log.imported) + b'\n', source.read_bytes())
                self.assertEqual(log.imported['prerequisites'],
                                 {'Z90': log.records[number(2)]['verdict']})
            return db, head

        import_and_reopen('accepted')
        valid = reviewed_register()
        first = valid['prerequisites']['Z90']
        sibling = valid['records'][3]['verdict']
        copies = {
            'sibling-review': {'Z90': first | {'review': sibling['review']}},
            'sibling-verdict': {'Z90': sibling.copy()},
            'wrong-plan': {'Z92': first.copy()},
            'stale-target': {'Z90': first | {'digest': h('stale-target')}},
            'stale-review': {'Z90': first | {'reviewDigest': h('stale-review')}},
            'changed-checks': {'Z90': first | {'operatorChecks': 'different synthetic checks'}},
        }
        cases = {label: valid | {'prerequisites': mapping} for label, mapping in copies.items()}
        # These copies match the recorded decision exactly, including its negative verdict.
        for verdict in ('CHANGES REQUIRED', 'REJECT', 'HOLD'):
            cases[verdict] = reviewed_register(verdict)

        for label, data in cases.items():
            with self.subTest(label=label):
                source = self.root / (label + '-source')
                pin = save(source, data)
                db = self.root / (label + '-events')
                with self.assertRaisesRegex(Hold, 'unbound prerequisite'):
                    with journal(db, create=True) as log:
                        log.migrate(load(source, pin), pin)

                # Both decisions replayed before the seal failed. No event survived rollback.
                for review in data['records'][1::2]:
                    self.assertEqual(log.records[review['id']]['verdict'], review['verdict'])
                self.assertIsNone(log.imported)
                with closing(sqlite3.connect(db)) as connection:
                    self.assertEqual(connection.execute(
                        "SELECT name FROM sqlite_master WHERE name='events'").fetchall(), [])
                with self.assertRaises((Hold, sqlite3.DatabaseError)):
                    with journal(db, head=log.head, write=True):
                        self.fail('failed import opened for allocation')

        db, head = import_and_reopen('clean')
        next_request = request('after-import') | {'utc': '2001-01-01T00:00:10Z'}
        with journal(db, head=head, write=True) as log:
            self.assertEqual(log.append('reserve', next_request), number(5))

    def test_replay_holds_unwrapped_decision_that_reclassified_a_turn(self):
        data, rejection, acceptance = self.legacy_history()
        pin = save(self.root / 'old-projection', data)
        db = self.root / 'old-events'
        with journal(db, create=True) as log:
            log.migrate(data, pin)
            log.apply('decision', 2, rejection)
            previous, seq = log.head, log.seq + 1

        # Write the exact event main could append, independent of today's validator.
        body = acceptance | {'appliesTo': 'Z90'}
        head = sha(encode([seq, 'decision', 4, body, previous]))
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute('INSERT INTO events VALUES (?,?,?,?,?,?)',
                               (seq, 'decision', 4, encode(body).decode(), previous, head))
        with self.assertRaisesRegex(Hold, 'review not bound to exact response'):
            with journal(db, head=head):
                self.fail('inconsistent ancestry reached journal consumers')

    def test_unwrapped_decision_matches_index_and_first_write_gate(self):
        from evidence import bootstrap
        from ledger import BASE, RESULT

        data, rejection, acceptance = self.legacy_history()
        current = request('next') | dict(id=number(5), plan='Z94', status='reserved',
                                         utc='2001-01-01T00:00:10Z')
        del current['kind']
        data['records'].append(current)
        data['records'][1]['verdict'] = rejection
        data['records'][3]['verdict'] = acceptance
        data.update(current=current['id'], prerequisites={'Z92': acceptance})
        pin = save(self.root / 'gate-projection', data)
        db = self.root / 'gate-events'

        # Replay the original event order. Migrating the final rows in order
        # would apply the rejection before the third reservation.
        with journal(db, create=True) as log:
            log.apply('source', 0, dict(source=data['source'], current=current['id'],
                                        prerequisites=data['prerequisites'], pin=pin))
            for i, row in enumerate(data['records'][:4], 1):
                log.apply('reserve', i, {k: row[k] for k in ('id ' + BASE).split()})
                log.apply('outcome', i, {k: row[k] for k in RESULT.split()})
            log.apply('decision', 2, rejection)
            log.apply('decision', 4, acceptance)
            log.apply('reserve', 5, {k: current[k] for k in ('id ' + BASE).split()})
            log.apply('seal', 5, {})
            head = log.head

        routes = type('RoutesFixture', (), {
            'graph': {'Z90': [], 'Z91': [], 'Z92': [], 'Z93': [], 'Z94': ['Z92']},
            'conditions': {'Z92': {}}, 'roles': {'identity': 'Z92'}})()
        intent = dict(oc=current['id'], plan='Z94', parent=None, model='synthetic',
                      recorded=current['utc'])
        with journal(db, head=head) as log:
            log.compare(data, pin)
            self.assertEqual(log.index()['entries'][2]['kind'], 'turn')
            kinds = {key: row['_reserved_kind'] for key, row in log.records.items()}
            self.assertEqual(bootstrap(routes, data, intent, kinds), 1)
            log.compare(data, pin)

    def test_bound_decision_requires_a_non_null_plan(self):
        data, rejection, _ = self.legacy_history()
        pin = save(self.root / 'bound-projection', data)
        with journal(self.root / 'bound-events', create=True) as log:
            log.migrate(data, pin)
            with self.assertRaisesRegex(Hold, 'decision binding mismatch'):
                log.apply('decision', 2, dict(format='bound-decision-v1', decision=rejection,
                                              boundPlan=None))

    def test_legacy_reservation_kind_is_stable_after_later_decision(self):
        data, review_decision, writer_decision = self.legacy_history()
        projection = self.root / 'stable-projection'
        pin = save(projection, data)
        projection_bytes = projection.read_bytes()
        db = self.root / 'stable-events'

        with journal(db, create=True) as log:
            log.migrate(data, pin)
            imported_head = log.head
            imported_entries = log.index()['entries']
            self.assertEqual(imported_entries[2]['kind'], 'turn')
        with journal(db, head=imported_head) as log:
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

        with journal(db, head=imported_head, write=True) as log:
            # Main wrote the original decision body directly, without a binding
            # envelope. Keep this on-disk format in the regression fixture.
            log.apply('decision', 2, review_decision)
            decided_head = log.head
        with journal(db, head=decided_head) as log:
            self.assertEqual(log.index()['entries'], imported_entries)
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

        # Bind a new decision to the legacy writer's cached reservation kind,
        # even though an earlier verdict would make the legacy inference differ.
        with journal(db, head=decided_head, write=True) as log:
            log.append('decision', dict(id=number(4), value=writer_decision))
            reviewed_head = log.head

        with closing(sqlite3.connect(db)) as connection:
            seq, body, previous, event_hash = connection.execute(
                "SELECT seq, body, previous, hash FROM events WHERE op='decision' AND ref=4").fetchone()
            stored = decode(body.encode())
        self.assertEqual(stored, {'format': 'bound-decision-v1', 'decision': writer_decision,
                                  'boundPlan': 'Z92'})
        self.assertEqual(event_hash, sha(encode([seq, 'decision', 4, stored, previous])))
        self.assertNotEqual(event_hash, sha(encode([seq, 'decision', 4, writer_decision, previous])))
        self.assertEqual(reviewed_head, event_hash)
        # Older decision readers require exactly the original verdict fields.
        with self.assertRaisesRegex(Hold, 'missing or unexpected field'):
            fields(stored, ' '.join(writer_decision))
        self.assertIn('The hash algorithm is unchanged', (HERE / 'OPERATIONS.md').read_text())

        with journal(db, head=reviewed_head) as log:
            self.assertEqual(log.index()['entries'][2]['kind'], 'turn')
            self.assertEqual(log.records[number(4)]['verdict'], writer_decision)
            log.compare(data, pin)

        # A correction timestamp before the decision is rejected without moving
        # the checkpoint or consuming an allocation.
        early = request('stable-early-correction', 'correction', number(2)) | {
            'utc': '2001-01-01T00:00:07Z', 'plan': 'Z95'}
        with self.assertRaises(Hold), journal(db, head=reviewed_head, write=True) as log:
            log.append('reserve', early)
        with journal(db, head=reviewed_head) as log:
            self.assertEqual(log.head, reviewed_head)
            self.assertEqual(log.index()['entries'][2]['kind'], 'turn')
            log.compare(data, pin)

        # A correction reserved after the decision remains a correction, and a
        # correction's own later review still traces back to the original plan.
        corrected = request('stable-correction', 'correction', number(2)) | {
            'utc': '2001-01-01T00:00:10Z', 'plan': 'Z94'}
        with journal(db, head=reviewed_head, write=True) as log:
            correction_id = log.append('reserve', corrected)
            self.assertEqual(correction_id, number(5))
            correction_head = log.head
        with journal(db, head=correction_head) as log:
            self.assertEqual(log.index()['entries'][-1]['kind'], 'correction')
            log.compare(data, pin)

        corrected_outcome = outcome('stable-correction')
        corrected_outcome['native']['start'] = corrected_outcome['native']['end'] = \
            '2001-01-01T00:00:10Z'
        with journal(db, head=correction_head, write=True) as log:
            log.append('outcome', dict(id=correction_id, value=corrected_outcome))
            outcome_head = log.head
        correction_review = request('stable-correction-review', 'review', correction_id) | {
            'utc': '2001-01-01T00:00:11Z', 'plan': 'Z96', 'actor': 'reviewer', 'model': 'other'}
        with journal(db, head=outcome_head, write=True) as log:
            review_id = log.append('reserve', correction_review)
            correction_review_outcome = outcome('stable-correction-review', reviewer=True)
            correction_review_outcome['native']['start'] = correction_review_outcome['native']['end'] = \
                '2001-01-01T00:00:11Z'
            log.append('outcome', dict(id=review_id, value=correction_review_outcome))
            review_head = log.head
        correction_decision = dict(
            target=correction_id, digest=corrected_outcome['native']['response_sha256'],
            review=review_id, reviewDigest=h('stable-correction-review:response'),
            verdict='ACCEPT', appliesTo='Z90', operatorChecks='synthetic correction review',
            time='2001-01-01T00:00:12Z')
        with journal(db, head=review_head, write=True) as log:
            log.append('decision', dict(id=review_id, value=correction_decision))
            ancestry_head = log.head
        with journal(db, head=ancestry_head) as log:
            self.assertEqual(log.records[review_id]['verdict'], correction_decision)
            self.assertEqual(log.index()['entries'][:len(imported_entries)], imported_entries)
            self.assertEqual(log.index()['entries'][4]['kind'], 'correction')
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

    def test_legacy_correction_with_existing_decision_preserves_kind_and_ancestry(self):
        data, review_decision, writer_decision = self.legacy_history()
        # Decision already exists before the legacy writer reservation (00:00:05Z).
        data['records'][1]['verdict'] = review_decision | {'time': '2001-01-01T00:00:04Z'}
        projection = self.root / 'legacy-existing-decision-projection'
        pin = save(projection, data)
        projection_bytes = projection.read_bytes()
        db = self.root / 'legacy-existing-decision-events'

        with journal(db, create=True) as log:
            log.migrate(data, pin)
            imported_head = log.head
            imported_entries = log.index()['entries']
            self.assertEqual(imported_entries[2]['kind'], 'correction')
            self.assertNotIn('kind', log.records[number(3)])
        with journal(db, head=imported_head) as log:
            self.assertEqual(log.index()['entries'], imported_entries)
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

        # A decision on the correction's review must bind to the root plan (Z90),
        # not the correction's immediate plan (Z92).
        with self.assertRaisesRegex(Hold, 'decision binding mismatch|review not bound'):
            with journal(db, head=imported_head, write=True) as log:
                log.append('decision', dict(id=number(4), value=writer_decision))
        with journal(db, head=imported_head) as log:
            self.assertEqual(log.head, imported_head)
            self.assertNotIn('verdict', log.records[number(4)])
            self.assertEqual(log.index()['entries'], imported_entries)
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

        root_decision = writer_decision | {'appliesTo': 'Z90'}
        with journal(db, head=imported_head, write=True) as log:
            log.append('decision', dict(id=number(4), value=root_decision))
            decided_head = log.head
        with closing(sqlite3.connect(db)) as connection:
            raw = connection.execute(
                "SELECT body FROM events WHERE op='decision' AND ref=4").fetchone()[0]
            self.assertEqual(decode(raw.encode()),
                             {'format': 'bound-decision-v1', 'decision': root_decision,
                              'boundPlan': 'Z90'})
        with journal(db, head=decided_head) as log:
            self.assertEqual(log.index()['entries'], imported_entries)
            self.assertEqual(log.records[number(4)]['verdict'], root_decision)
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

    def test_legacy_reservation_kind_unchanged_after_nonnegative_verdict(self):
        for verdict in ('ACCEPT', 'HOLD', 'REJECT'):
            with self.subTest(verdict=verdict):
                data, review_decision, writer_decision = self.legacy_history()
                slug = verdict.lower()
                projection = self.root / f'control-{slug}-projection'
                pin = save(projection, data)
                projection_bytes = projection.read_bytes()
                db = self.root / f'control-{slug}-events'

                with journal(db, create=True) as log:
                    log.migrate(data, pin)
                    imported_head = log.head
                    imported_entries = log.index()['entries']
                    self.assertEqual(imported_entries[2]['kind'], 'turn')
                with journal(db, head=imported_head) as log:
                    log.compare(data, pin)
                    self.assertEqual(projection.read_bytes(), projection_bytes)

                control_decision = review_decision | {'verdict': verdict}
                with journal(db, head=imported_head, write=True) as log:
                    log.append('decision', dict(id=number(2), value=control_decision))
                    decided_head = log.head
                with journal(db, head=decided_head) as log:
                    self.assertEqual(log.index()['entries'], imported_entries)
                    self.assertEqual(log.records[number(2)]['verdict'], control_decision)
                    log.compare(data, pin)
                    self.assertEqual(projection.read_bytes(), projection_bytes)

                # The existing child row remains a turn, so its own review binds to Z92.
                with journal(db, head=decided_head, write=True) as log:
                    log.append('decision', dict(id=number(4), value=writer_decision))
                    reviewed_head = log.head
                with journal(db, head=reviewed_head) as log:
                    self.assertEqual(log.index()['entries'], imported_entries)
                    self.assertEqual(log.records[number(4)]['verdict'], writer_decision)
                    log.compare(data, pin)
                    self.assertEqual(projection.read_bytes(), projection_bytes)

    def test_duplicate_or_switched_outcome_and_invalid_parent(self):
        for tag in ('first', 'switched'):
            body = outcome(tag)
            if tag == 'switched':
                body['native']['model'] = 'wrong'
            with self.assertRaises(Hold):
                self.append('outcome', dict(id=number(3), value=body))
        for req in (request('x', 'review', number(3)), request('y', 'child', number(8)),
                    request('open'), request('z') | {'body': 'not permitted'}):
            with self.assertRaises(Hold):
                self.append('reserve', req)
        self.append('outcome', dict(id=number(3), value=outcome('done')))
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(3), value=outcome('again')))

    def test_invalid_native_outcomes_leave_reserved_checkpoint_untouched(self):
        checkpoint = self.head
        invalid = []
        for key, value in (('requestCount', -1), ('requestCount', 1.5), ('requestCount', True),
                           ('tools', -1), ('tools', 1.5), ('tools', True),
                           ('finalLFomitted', None), ('finalLFomitted', 1),
                           ('finalLFomitted', 'true')):
            body = outcome('invalid-' + key + '-' + str(value))
            target = body['native'] if key in body['native'] else body
            target[key] = value
            invalid.append((key + '-' + str(value), body))

        changed_effort = outcome('invalid-effort')
        changed_effort['native']['effort'] = 'different'
        invalid.append(('changed-effort', changed_effort))
        missing_response = outcome('invalid-missing-response')
        missing_response['native']['response_sha256'] = None
        invalid.append(('successful-stop-without-response', missing_response))
        reversed_times = outcome('invalid-reversed-time')
        reversed_times['native']['start'] = '2001-01-01T00:00:02Z'
        reversed_times['native']['end'] = '2001-01-01T00:00:01Z'
        invalid.append(('reversed-timestamps', reversed_times))
        zero_with_response = outcome('invalid-zero-response', empty=True)
        zero_with_response['native']['response_sha256'] = h('unexpected-response')
        invalid.append(('zero-request-with-response', zero_with_response))

        reserved = dict(position=3, kind='turn', state='reserved', prompt='unknown')
        for label, body in invalid:
            with self.subTest(label=label):
                with self.assertRaises(Hold):
                    with journal(self.db, head=checkpoint, write=True) as log:
                        log.append('outcome', dict(id=number(3), value=body))
                with journal(self.db, head=checkpoint) as log:
                    self.assertEqual(log.head, checkpoint)
                    self.assertNotIn('native', log.records[number(3)])
                    self.assertEqual(log.index()['entries'][-1], reserved)

    def test_out_of_order_outcomes_preserve_reservations_across_replay(self):
        original = load(self.root / 'projection', self.pin)
        entries = [
            dict(position=1, kind='turn', state='completed', prompt='recorded'),
            dict(position=2, kind='turn', state='abandoned', prompt='no-gateway-event'),
            dict(position=3, kind='turn', state='reserved', prompt='unknown'),
        ]
        native = {row['id']: row.get('native') for row in original['records']}

        def checkpoint(head):
            with journal(self.db, head=head) as log:
                self.assertEqual(log.head, head)
                log.compare(original, self.pin)
                self.assertEqual({ref: row.get('native') for ref, row in log.records.items()}, native)
                index = log.index()
                self.assertEqual(index, dict(publication='PENDING INDEPENDENT REVIEW', entries=entries))
                public = encode(index)
                for private in (b'OC-', b'sample-', b'overlap-', b'privateReference',
                                b'sessionId', b'session_key', b'runId', b'sha256'):
                    self.assertNotIn(private, public)

        def reserve(position, body):
            ref = self.append('reserve', body)
            self.assertEqual(ref, number(position))
            entries.append(dict(position=position, kind=body['kind'], state='reserved', prompt='unknown'))
            native[ref] = None
            checkpoint(self.head)
            return ref

        def finish(position, body, state, prompt):
            ref = number(position)
            self.assertEqual(self.append('outcome', dict(id=ref, value=body)), ref)
            entries[position - 1].update(state=state, prompt=prompt)
            native[ref] = body['native']
            checkpoint(self.head)

        checkpoint(self.head)
        first = reserve(4, request('overlap-first') | {'effort': 'extended'})
        reserve(5, request('overlap-second'))
        reserve(6, request('overlap-child', 'child', first))
        child = outcome('overlap-child')
        finish(6, child, 'completed', 'recorded')

        # Both new turns are still open, but the child's run ID is already taken.
        failed = outcome('overlap-first')
        failed['native'].update(effort='extended', terminalStop='fixture failure', response_sha256=None)
        head = self.head
        for field, wrong in (('effort', 'fixture'), ('runId', child['native']['runId'])):
            with self.subTest(field=field):
                invalid = failed | {'native': failed['native'] | {field: wrong}}
                with self.assertRaises(Hold):
                    self.append('outcome', dict(id=first, value=invalid))
                self.assertEqual(self.head, head)
                checkpoint(head)

        finish(5, outcome('overlap-second', empty=True), 'abandoned', 'no-gateway-event')
        finish(4, failed, 'failed', 'recorded')
        finish(3, outcome('overlap-imported'), 'completed', 'recorded')

    def test_failed_nonempty_request_differs_from_zero_event_after_reopen(self):
        failed = outcome('legitimate-failure')
        failed['native']['terminalStop'] = 'fixture failure'
        failed['native']['response_sha256'] = None
        self.append('outcome', dict(id=number(3), value=failed))
        allocation = self.append('reserve', request('legitimate-no-event'))
        self.assertEqual(allocation, number(4))
        self.append('outcome', dict(id=allocation, value=outcome('legitimate-no-event', empty=True)))
        with journal(self.db, head=self.head) as log:
            entries = log.index()['entries']
            self.assertEqual((entries[2]['state'], entries[2]['prompt']), ('failed', 'recorded'))
            self.assertEqual((entries[3]['state'], entries[3]['prompt']),
                             ('abandoned', 'no-gateway-event'))

    def test_checkpoint_and_append_only_guards(self):
        with journal(self.db, head=self.head, write=True) as log:
            for sql in ('UPDATE events SET body=body', 'DELETE FROM events'):
                with self.assertRaises(sqlite3.IntegrityError):
                    log.db.execute(sql)
        with self.assertRaises(Hold), journal(self.db, head=h('stale')):
            pass
        with self.assertRaises(FileExistsError), journal(self.db, create=True):
            pass
        # Simulate a storage owner bypassing the SQL guard. Replay must still fail.
        db = sqlite3.connect(self.db)
        try:
            db.executescript("DROP TRIGGER immutable; UPDATE events SET hash='bad' WHERE seq=1;")
        finally:
            db.close()
        with self.assertRaises(Hold), journal(self.db, head=self.head):
            pass

    def test_strict_json_pins_and_storage(self):
        for raw in (b'{"a":1,"a":2}', b'NaN', b'1e900'):
            with self.assertRaises(Hold):
                decode(raw)
        with self.assertRaises(Hold):
            load(self.root / 'projection', h('wrong'))
        with self.assertRaises(FileExistsError):
            save(self.root / 'projection', {})
        (self.root / 'link').symlink_to(self.db)
        with self.assertRaises(Hold), journal(self.root / 'link', head=self.head):
            pass
        (self.root / '.git').mkdir()
        with self.assertRaises(Hold):
            save(self.root / 'no', {})

    def test_cli_reserve_append_verify_export(self):
        def run(*args):
            return decode(subprocess.check_output([sys.executable, '-BEs', 'ledger.py', '--db',
                          self.db, *args], cwd=HERE, timeout=10))
        req = self.root / 'request'
        pin = save(req, request('cli'))
        first = run('reserve', '--input', req, '--pin', pin, '--head', self.head)
        pin = save(self.root / 'result', dict(id=first['allocation'], value=outcome('cli')))
        end = run('outcome', '--input', self.root / 'result', '--pin', pin, '--head', first['head'])
        self.assertEqual(run('verify', '--input', self.root / 'projection', '--pin', self.pin,
                             '--head', end['head'])['allocations'], 4)
        out = self.root / 'preview'
        index = run('index', '--out', out, '--head', end['head'])
        self.assertEqual(len(load(out, index['pending_sha256'])['entries']), 4)

    def test_four_digit_transition_preserves_replay_and_pending_order(self):
        target_id, review_id, imported_id, expected_next_id = (
            number(n) for n in (999, 1000, 998, 1001))
        padded_alias = number(999).replace('OC-', 'OC-0', 1)
        # Import 998 synthetic rows in one bounded migration. The final imported
        # slot stays open so it can be reconciled after later allocations exist.
        rows = []
        for position in range(1, 999):
            tag = 'boundary-' + str(position)
            row = request(tag)
            del row['kind']
            row['id'] = number(position)
            if position < 998:
                row.update(outcome(tag))
            else:
                row['status'] = 'reserved'
            rows.append(row)
        imported = dict(source='synthetic', prerequisites={}, current=imported_id, records=rows)
        imported_pin = save(self.root / 'boundary-projection', imported)
        db = self.root / 'boundary-ledger'
        with journal(db, create=True) as log:
            log.migrate(imported, imported_pin)
            head = log.head
            self.assertEqual((len(log.records), log.index()['entries'][-1]['position']), (998, 998))

        def append(op, body):
            nonlocal head
            with journal(db, head=head, write=True) as log:
                result = log.append(op, body)
                head = log.head
            return result

        # The first allocation after import has a three-digit literal ID.
        target = append('reserve', request('across-target'))
        self.assertEqual(target, target_id)
        append('outcome', dict(id=target, value=outcome('across-target')))
        review = append('reserve', request('across-review', 'review', target))
        self.assertEqual(review, review_id)
        append('outcome', dict(id=review, value=outcome('across-review', reviewer=True)))
        verdict = dict(target=target_id, digest=h('across-target:response'), review=review_id,
                       reviewDigest=h('across-review:response'), verdict='CHANGES REQUIRED',
                       appliesTo='Z90', operatorChecks='synthetic boundary review', time=WHEN)
        append('decision', dict(id=review, value=verdict))

        # Reconcile the imported slot after identifiers beyond the boundary exist.
        append('outcome', dict(id=imported_id, value=outcome('boundary-reconciled')))
        prior = head
        with self.assertRaises(Hold):
            with journal(db, head=prior, write=True) as log:
                log.append('outcome', dict(id=padded_alias, value=outcome('padded-alias')))
        self.assertEqual(head, prior)
        with self.assertRaises(Hold):
            with journal(db, head='0' * 64, write=True):
                pass
        self.assertEqual(head, prior)

        # A further reservation proves refused aliases and stale checkpoints did
        # not consume a sequence number or disturb allocation order.
        next_id = append('reserve', request('after-boundary'))
        self.assertEqual(next_id, expected_next_id)
        with journal(db, head=head) as log:
            self.assertEqual(log.head, head)
            self.assertEqual((log.seq, len(log.records)), (2004, 1001))
            self.assertEqual(log.records[review_id]['verdict'], verdict)
            self.assertEqual(log.records[review_id]['parentOC'], target_id)
            self.assertEqual(log.records[imported_id]['native']['response_sha256'],
                             h('boundary-reconciled:response'))
            self.assertEqual(log.imported, imported)
            log.compare(imported, imported_pin)
            index = log.index()
            self.assertEqual([entry['position'] for entry in index['entries'][-4:]],
                             [998, 999, 1000, 1001])
            self.assertEqual([(entry['state'], entry['kind']) for entry in index['entries'][-4:]],
                             [('completed', 'turn'), ('completed', 'turn'),
                              ('completed', 'review'), ('reserved', 'turn')])
            public = encode(index)
            for secret in (b'boundary-reconciled', b'across-target', b'across-review',
                           b'privateReference', b'prompt_sha256'):
                self.assertNotIn(secret, public)
