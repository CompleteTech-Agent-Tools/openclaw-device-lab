"""Offline tests for a dependent prerequisite through two nested corrections."""
import copy
import os
import tempfile
import unittest
from pathlib import Path

import control
import evidence
from common import Hold, decode, save
from ledger import BOUND_DECISION_FORMAT, journal, number, root_plan
from test_ledger import outcome, request

PARENT = 'P01'
CHILD = 'P02'
REVIEW = 'R01'
TURN = 'Z90'


def at(minute):
    return f'2001-01-01T00:{minute:02d}:00Z'


def routes_fixture():
    graph = {PARENT: [], CHILD: [PARENT], REVIEW: [], TURN: [CHILD]}
    return type('RoutesFixture', (), {
        'roles': {'identity': CHILD},
        'graph': graph,
        'conditions': {CHILD: CHILD},
    })()


def make_request(tag, plan, utc_time, *, kind='turn', parent=None):
    return request(tag, kind=kind, parent=parent) | {'plan': plan, 'utc': utc_time}


def make_outcome(tag, start, end, *, reviewer=False):
    result = outcome(tag, reviewer=reviewer)
    result['native'] = result['native'] | {'start': start, 'end': end}
    return result


def make_verdict(review_rec, target_rec, verdict, applies_to, decided_at):
    return dict(
        review=review_rec['id'],
        target=target_rec['id'],
        digest=target_rec['native']['response_sha256'],
        reviewDigest=review_rec['native']['response_sha256'],
        verdict=verdict,
        appliesTo=applies_to,
        operatorChecks='synthetic',
        time=decided_at,
    )


def nested_history(*, parent_accepted=at(3)):
    """Build a valid two-correction history for CHILD depending on PARENT."""
    rows = []

    def add_row(tag, plan, utc_time, *, kind='turn', parent=None):
        rec = make_request(tag, plan, utc_time, kind=kind, parent=parent)
        del rec['kind']
        rec['id'] = number(len(rows) + 1)
        rows.append(rec)
        return rec

    def finish(rec, tag, start, end, *, reviewer=False):
        rec.update(make_outcome(tag, start, end, reviewer=reviewer))

    def decide(review_rec, target_rec, verdict, applies_to, decided_at):
        v = make_verdict(review_rec, target_rec, verdict, applies_to, decided_at)
        review_rec['verdict'] = v
        return v

    parent_work = add_row('parent-work', PARENT, at(0))
    finish(parent_work, 'parent-work', at(0), at(1))
    parent_review = add_row('parent-review', REVIEW, at(1), kind='review', parent=parent_work['id'])
    finish(parent_review, 'parent-review', at(1), at(2), reviewer=True)
    parent_verdict = decide(parent_review, parent_work, 'ACCEPT', PARENT, parent_accepted)

    original = add_row('child-original', CHILD, at(3))
    finish(original, 'child-original', at(3), at(4))
    review_one = add_row('child-review-1', REVIEW, at(4), kind='review', parent=original['id'])
    finish(review_one, 'child-review-1', at(4), at(5), reviewer=True)
    decide(review_one, original, 'CHANGES REQUIRED', CHILD, at(6))

    correction_one = add_row('child-fix-1', CHILD, at(6), kind='correction', parent=review_one['id'])
    finish(correction_one, 'child-fix-1', at(6), at(7))
    review_two = add_row('child-review-2', REVIEW, at(7), kind='review', parent=correction_one['id'])
    finish(review_two, 'child-review-2', at(7), at(8), reviewer=True)
    decide(review_two, correction_one, 'CHANGES REQUIRED', CHILD, at(9))

    correction_two = add_row('child-fix-2', CHILD, at(9), kind='correction', parent=review_two['id'])
    finish(correction_two, 'child-fix-2', at(9), at(10))
    review_final = add_row('child-review-final', REVIEW, at(10), kind='review', parent=correction_two['id'])
    finish(review_final, 'child-review-final', at(10), at(11), reviewer=True)
    child_verdict = decide(review_final, correction_two, 'ACCEPT', CHILD, at(12))

    turn = add_row('open-turn', TURN, at(12))
    turn['status'] = 'reserved'

    data = dict(
        source='synthetic',
        prerequisites={PARENT: parent_verdict, CHILD: child_verdict},
        current=turn['id'],
        records=rows,
    )
    intent = dict(
        oc=turn['id'],
        plan=TURN,
        parent=None,
        model=turn['model'],
        recorded=at(13),
    )
    return routes_fixture(), data, intent


def reserved_kinds(log):
    return {key: value['_reserved_kind'] for key, value in log.records.items()}


class NestedCorrectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='nested-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_fixture_file_is_allowed_source(self):
        control.scan('release/test_nested_corrections.py', Path(__file__).read_bytes())

    def test_equality_boundary_and_reopen_preserve_nested_corrections(self):
        routes, data, intent = nested_history(parent_accepted=at(3))
        pin = save(self.root / 'nested-eq.json', data)
        db = self.root / 'nested-eq.sqlite'

        with journal(db, create=True) as log:
            log.migrate(data, pin)
            head = log.head
            seq = log.seq
            kinds = reserved_kinds(log)
            index = log.index()
            for target_id in (number(3), number(5), number(7)):
                self.assertEqual(root_plan(log.records[target_id], log.records), CHILD)
            self.assertEqual(evidence.bootstrap(routes, data, intent, kinds), 2)

        with journal(db, head=head) as log:
            self.assertEqual((log.head, log.seq, len(log.records)), (head, seq, 9))
            self.assertEqual(reserved_kinds(log), {
                number(1): 'turn',
                number(2): 'review',
                number(3): 'turn',
                number(4): 'review',
                number(5): 'correction',
                number(6): 'review',
                number(7): 'correction',
                number(8): 'review',
                number(9): 'turn',
            })
            self.assertEqual(log.index(), index)
            log.compare(data, pin)
            for target_id in (number(3), number(5), number(7)):
                self.assertEqual(root_plan(log.records[target_id], log.records), CHILD)
            self.assertEqual(evidence.bootstrap(routes, data, intent, reserved_kinds(log)), 2)

    def test_append_path_binds_root_plan_and_survives_reopen(self):
        routes, data, intent = nested_history(parent_accepted=at(3))
        seed = dict(
            source='synthetic',
            prerequisites={},
            current=number(1),
            records=[dict(id=number(1), status='reserved', **{
                k: v for k, v in data['records'][0].items()
                if k not in ('id', 'native', 'reportedUSD', 'tools', 'status')
            })],
        )
        pin = save(self.root / 'seed.json', seed)
        db = self.root / 'append.sqlite'

        with journal(db, create=True) as log:
            log.migrate(seed, pin)
            log.append('outcome', dict(id=number(1), value=make_outcome('parent-work', at(0), at(1))))
            for row in data['records'][1:]:
                kind_name = 'review' if row['actor'] == 'reviewer' else (
                    'correction' if row['parentOC'] in (number(4), number(6)) else 'turn'
                )
                req = {k: v for k, v in row.items()
                       if k not in ('id', 'native', 'reportedUSD', 'tools', 'verdict', 'status')}
                req['kind'] = kind_name
                ref = log.append('reserve', req)
                self.assertEqual(ref, row['id'])
                if 'native' in row:
                    log.append('outcome', dict(id=ref, value={
                        'native': row['native'],
                        'reportedUSD': row['reportedUSD'],
                        'tools': row['tools'],
                    }))
                if 'verdict' in row:
                    log.append('decision', dict(id=ref, value=row['verdict']))
            head = log.head
            seq = log.seq
            decision_rows = log.db.execute(
                "SELECT ref, body FROM events WHERE op='decision' ORDER BY ref"
            ).fetchall()
            self.assertEqual(len(decision_rows), 4)
            bound = {ref: decode(body.encode()) for ref, body in decision_rows}
            self.assertEqual(bound[2]['format'], BOUND_DECISION_FORMAT)
            self.assertEqual(bound[2]['boundPlan'], PARENT)
            for ref in (4, 6, 8):
                self.assertEqual(bound[ref]['format'], BOUND_DECISION_FORMAT)
                self.assertEqual(bound[ref]['boundPlan'], CHILD)

        with journal(db, head=head) as log:
            self.assertEqual((log.head, log.seq, len(log.records)), (head, seq, 9))
            for target_id in (number(3), number(5), number(7)):
                self.assertEqual(root_plan(log.records[target_id], log.records), CHILD)
            self.assertEqual(evidence.bootstrap(routes, data, intent, reserved_kinds(log)), 2)

    def test_parent_accepted_between_original_and_first_correction_fails_bootstrap(self):
        # Parent is accepted at at(4): after original work at(3), before first correction at(6).
        routes, data, intent = nested_history(parent_accepted=at(4))
        pin = save(self.root / 'nested-late.json', data)
        db = self.root / 'nested-late.sqlite'

        with journal(db, create=True) as log:
            log.migrate(data, pin)
            head = log.head

        with journal(db, head=head) as log:
            log.compare(data, pin)
            with self.assertRaisesRegex(Hold, 'late parent acceptance'):
                evidence.bootstrap(routes, data, intent, reserved_kinds(log))

    def test_conflicting_intermediate_review_target_fails_ledger_without_side_effects(self):
        _, data, _ = nested_history(parent_accepted=at(3))
        seed = copy.deepcopy(data)
        seed['records'] = seed['records'][:6]
        seed['current'] = number(6)
        seed['prerequisites'] = {PARENT: seed['records'][1]['verdict']}
        intermediate_verdict = seed['records'][5].pop('verdict')
        pin = save(self.root / 'conflict-target.json', seed)
        db = self.root / 'conflict-target.sqlite'

        with journal(db, create=True) as log:
            log.migrate(seed, pin)
            head, seq = log.head, log.seq
            bad_target = intermediate_verdict | {'target': number(3)}
            with self.assertRaisesRegex(Hold, 'review not bound to exact response'):
                log.append('decision', dict(id=number(6), value=bad_target))
            self.assertEqual((log.head, log.seq), (head, seq))
            self.assertNotIn('verdict', log.records[number(6)])
            self.assertEqual(log.db.execute('SELECT COUNT(*) FROM events').fetchone(), (seq,))

    def test_conflicting_intermediate_decision_binding_fails_validation(self):
        routes, data, intent = nested_history(parent_accepted=at(3))
        seed = copy.deepcopy(data)
        seed['records'] = seed['records'][:6]
        seed['current'] = number(6)
        seed['prerequisites'] = {PARENT: seed['records'][1]['verdict']}
        intermediate_verdict = seed['records'][5].pop('verdict')
        pin = save(self.root / 'conflict-binding.json', seed)
        db = self.root / 'conflict-binding.sqlite'

        with journal(db, create=True) as log:
            log.migrate(seed, pin)
            head, seq = log.head, log.seq
            mismatched_envelope = {
                'format': BOUND_DECISION_FORMAT,
                'decision': intermediate_verdict,
                'boundPlan': PARENT,
            }
            with self.assertRaisesRegex(Hold, 'decision binding mismatch'):
                log.apply('decision', 6, mismatched_envelope)
            self.assertEqual((log.head, log.seq), (head, seq))
            self.assertNotIn('verdict', log.records[number(6)])
            self.assertEqual(log.db.execute('SELECT COUNT(*) FROM events').fetchone(), (seq,))

            mismatched_plan = intermediate_verdict | {'appliesTo': PARENT}
            with self.assertRaisesRegex(Hold, 'review not bound to exact response'):
                log.append('decision', dict(id=number(6), value=mismatched_plan))
            self.assertEqual((log.head, log.seq), (head, seq))
            self.assertNotIn('verdict', log.records[number(6)])

        # In bootstrap, a conflicting intermediate appliesTo fails the correction walk.
        tampered = copy.deepcopy(data)
        tampered['records'][5]['verdict']['appliesTo'] = PARENT
        db_valid = self.root / 'valid-for-kinds.sqlite'
        pin_valid = save(self.root / 'valid-for-kinds.json', data)
        with journal(db_valid, create=True) as log:
            log.migrate(data, pin_valid)
            kinds = reserved_kinds(log)
        with self.assertRaises(Hold):
            evidence.bootstrap(routes, tampered, intent, kinds)


if __name__ == '__main__':
    unittest.main()
