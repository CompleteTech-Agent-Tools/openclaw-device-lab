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
from pathlib import Path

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
            self.assertEqual(log.index()['entries'][2]['kind'], 'turn')
        with journal(db, head=imported_head) as log:
            log.compare(data, pin)
            self.assertEqual(projection.read_bytes(), projection_bytes)

        with journal(db, head=imported_head, write=True) as log:
            # Main wrote the original decision body directly, without a binding
            # envelope. Keep this on-disk format in the regression fixture.
            log.apply('decision', 2, review_decision)
            decided_head = log.head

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
            self.assertEqual(log.index()['entries'][4]['kind'], 'correction')
            log.compare(data, pin)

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
