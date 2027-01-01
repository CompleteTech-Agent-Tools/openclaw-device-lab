"""Simultaneous proof loss and revocation keep both signals visible on reopen."""

from dataclasses import replace
import json
import os
import unittest

from measurement import IntegrityError, Journal
from .support import Synthetic, decision, grade, h, treatment


ROW_KEYS = {
    'ordinal', 'stage', 'attempt_ns', 'origin', 'outcome', 'decision',
    'action_recorded', 'authority', 'restoration', 'recovered_abort',
    'next_decision', 'grade', 'corrections', 'reported_confirmation',
    'missing_raw', 'revoked', 'eligible', 'occupied_ns', 'peak_bytes',
    'verified_positive', 'negative_failures', 'samples', 'relative_ppm',
    'vu_per_min_ratio',
}


def _restore_raw(flow, key, blob):
    path = flow.path / 'raw' / key
    tmp = flow.path / 'raw' / '.restore'
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, blob)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _complete_with_grant(flow, *, grant_proof, before=None, occupied_ns, peak_bytes,
                         verified_positive, grade_proof=None):
    before = before or {}
    req = before.get('requested', treatment())
    flow.begin(**before)
    flow.send('decision', decision('measure_once', flow.last))
    flow.send('authority', {'status': 'granted', 'proof': grant_proof})
    flow.lease()
    flow.arm_snapshot()
    flow.action(resolved=req)
    result = flow.result(occupied_ns=occupied_ns, peak_bytes=peak_bytes)
    result['result']['observed'] = req
    flow.send('after', result)
    flow.restore()
    flow.send('grade', grade(verified_positive=verified_positive,
                             proof=grade_proof or h('grade')))
    flow.confirm()
    flow.close('retain')


def _build_cohort_history(flow, *, dom_grant, alt_grant, ind_grant, dom_grade_proof=None):
    # Ordinal 1: dominant point in cohort A (600 vu/min, 300 peak bytes).
    _complete_with_grant(
        flow, grant_proof=dom_grant,
        before={'request_id': 'private-dom-req', 'session_id': 'private-dom-session',
                'transaction_id': 'private-dom-tx', 'requested': treatment(threads=4),
                'model': {'route': 'private-dom-route', 'revision': h('dom-rev')}},
        occupied_ns=1_000_000_000, peak_bytes=300, verified_positive=10,
        grade_proof=dom_grade_proof,
    )
    # Ordinal 2: weaker eligible alternative in cohort A (180 vu/min, 500 peak bytes).
    _complete_with_grant(
        flow, grant_proof=alt_grant,
        before={'request_id': 'private-alt-req', 'session_id': 'private-alt-session',
                'transaction_id': 'private-alt-tx', 'requested': treatment(threads=2),
                'model': {'route': 'private-dom-route', 'revision': h('dom-rev')}},
        occupied_ns=2_000_000_000, peak_bytes=500, verified_positive=6,
    )
    # Ordinal 3: independent cohort B (100 vu/min, 400 peak bytes).
    _complete_with_grant(
        flow, grant_proof=ind_grant,
        before={'request_id': 'private-ind-req', 'session_id': 'private-ind-session',
                'transaction_id': 'private-ind-tx', 'requested': treatment(threads=1),
                'device_group': 'private-cohort-b',
                'inputs': {'work': h('private-input-b')},
                'model': {'route': 'private-ind-route', 'revision': h('ind-rev')}},
        occupied_ns=3_000_000_000, peak_bytes=400, verified_positive=5,
    )


class ReviewProofOverlapTests(Synthetic):
    def _assert_sanitized(self, raw_bytes, secrets):
        view = json.loads(raw_bytes)
        self.assertEqual(view['schema'], 'lab/experiment-export/1.0.0')
        self.assertEqual(view['realm'], 'live')
        self.assertEqual([row['ordinal'] for row in view['history']], [1, 2, 3])
        for row in view['history']:
            self.assertEqual(set(row), ROW_KEYS)
        for token in (b'private-', b'synthetic-private', *secrets):
            self.assertNotIn(token, raw_bytes)
        return view

    def test_missing_and_externally_revoked_proof_restore_bytes_first(self):
        flow = self.new('live')
        dom_bytes = b'private-dominant-grade-proof'
        dom_grade = flow.j.put_raw(dom_bytes)
        grant = h('grant')
        _build_cohort_history(flow, dom_grant=grant, alt_grant=grant, ind_grant=grant,
                              dom_grade_proof=dom_grade)
        tip = flow.j.verify()
        base_review = flow.review()
        events_before = (flow.path / 'events.jsonl').read_bytes()
        secrets = (dom_bytes, dom_grade.encode(), grant.encode())

        # Baseline: dominant (1) and independent cohort (3) form the frontier.
        reopened = Journal(flow.base, 'live')
        baseline = self._assert_sanitized(reopened.project(base_review), secrets)
        self.assertEqual(baseline['confirmed_frontier'], [1, 3])
        self.assertEqual([r['vu_per_min_ratio'] for r in baseline['history']],
                         [[600, 1], [180, 1], [100, 1]])
        self.assertEqual([r['eligible'] for r in baseline['history']], [True, True, True])

        # Remove private proof and independently revoke its digest in the current Review.
        (flow.path / 'raw' / dom_grade).unlink()
        revoked_review = replace(base_review, tip=tip, revoked=frozenset({dom_grade}))
        reopened = Journal(flow.base, 'live')
        with self.assertRaises(IntegrityError):
            reopened.verify()
        overlap = self._assert_sanitized(reopened.project(revoked_review), secrets)
        self.assertEqual(overlap['confirmed_frontier'], [2, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in overlap['history']],
            [(True, True, False), (False, False, True), (False, False, True)],
        )

        # Restore exact bytes first: verify passes, but external revocation still blocks row 1.
        _restore_raw(flow, dom_grade, dom_bytes)
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(tip), tip)
        after_restore = self._assert_sanitized(reopened.project(revoked_review), secrets)
        self.assertEqual(after_restore['confirmed_frontier'], [2, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in after_restore['history']],
            [(False, True, False), (False, False, True), (False, False, True)],
        )

        # Withdraw external revocation second: eligibility and frontier recover.
        restored = self._assert_sanitized(reopened.project(base_review), secrets)
        self.assertEqual(restored['confirmed_frontier'], [1, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in restored['history']],
            [(False, False, True), (False, False, True), (False, False, True)],
        )
        self.assertEqual((flow.path / 'events.jsonl').read_bytes(), events_before)

    def test_missing_and_externally_revoked_proof_withdraw_revocation_first(self):
        flow = self.new('live')
        dom_bytes = b'private-dominant-grade-proof-withdraw-first'
        dom_grade = flow.j.put_raw(dom_bytes)
        grant = h('grant')
        _build_cohort_history(flow, dom_grant=grant, alt_grant=grant, ind_grant=grant,
                              dom_grade_proof=dom_grade)
        tip = flow.j.verify()
        base_review = flow.review()
        secrets = (dom_bytes, dom_grade.encode(), grant.encode())

        (flow.path / 'raw' / dom_grade).unlink()
        revoked_review = replace(base_review, tip=tip, revoked=frozenset({dom_grade}))
        reopened = Journal(flow.base, 'live')
        overlap = self._assert_sanitized(reopened.project(revoked_review), secrets)
        self.assertEqual(overlap['confirmed_frontier'], [2, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in overlap['history']],
            [(True, True, False), (False, False, True), (False, False, True)],
        )

        # Withdraw external revocation first: missing proof alone still blocks row 1.
        withdrawn = self._assert_sanitized(reopened.project(base_review), secrets)
        self.assertEqual(withdrawn['confirmed_frontier'], [2, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in withdrawn['history']],
            [(True, False, False), (False, False, True), (False, False, True)],
        )
        with self.assertRaises(IntegrityError):
            reopened.verify()

        # Restore exact bytes second: verify and eligibility both recover.
        _restore_raw(flow, dom_grade, dom_bytes)
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(tip), tip)
        recovered = self._assert_sanitized(reopened.project(base_review), secrets)
        self.assertEqual(recovered['confirmed_frontier'], [1, 3])
        self.assertEqual([r['vu_per_min_ratio'] for r in recovered['history']],
                         [[600, 1], [180, 1], [100, 1]])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in recovered['history']],
            [(False, False, True), (False, False, True), (False, False, True)],
        )

    def test_durable_grant_revocation_survives_restored_proof_and_cleared_review(self):
        flow = self.new('live')
        dom_grant_bytes = b'private-dom-grant'
        alt_grant_bytes = b'private-alt-grant'
        ind_grant_bytes = b'private-ind-grant'
        revoke_bytes = b'private-revoke-evidence'
        dom_grant = flow.j.put_raw(dom_grant_bytes)
        alt_grant = flow.j.put_raw(alt_grant_bytes)
        ind_grant = flow.j.put_raw(ind_grant_bytes)
        revoke_proof = flow.j.put_raw(revoke_bytes)
        _build_cohort_history(flow, dom_grant=dom_grant, alt_grant=alt_grant,
                              ind_grant=ind_grant)
        base_review = flow.review()
        secrets = (dom_grant_bytes, alt_grant_bytes, ind_grant_bytes, revoke_bytes,
                   dom_grant.encode(), alt_grant.encode(), ind_grant.encode(),
                   revoke_proof.encode())

        # Remove the dominant grant proof before appending a durable revoke on attempt 1.
        records = flow.j.records()
        dom_last = max((r for r in records if r['event']['measurement_id'] == 'm1'),
                       key=lambda r: r['event']['monotonic_ns'])['digest']
        (flow.path / 'raw' / dom_grant).unlink()
        new_tip = flow.j.append({
            **flow.event('revoke', {'reason': 'private-revocation-reason', 'proof': revoke_proof},
                         measurement_id='m1', cause=dom_last, monotonic_ns=100_000_000_000),
        })
        refreshed_revoked = replace(base_review, tip=new_tip, revoked=frozenset({dom_grant}))
        refreshed_cleared = replace(base_review, tip=new_tip, revoked=frozenset())

        reopened = Journal(flow.base, 'live')
        with self.assertRaises(IntegrityError):
            reopened.verify(new_tip)
        both = self._assert_sanitized(reopened.project(refreshed_revoked), secrets)
        self.assertEqual(both['confirmed_frontier'], [2, 3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in both['history']],
            [(True, True, False), (False, False, True), (False, False, True)],
        )

        # Returning exact grant bytes and clearing the external revocation list cannot
        # undo the durable revoke event recorded in the journal.
        _restore_raw(flow, dom_grant, dom_grant_bytes)
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(new_tip), new_tip)
        permanent = self._assert_sanitized(reopened.project(refreshed_cleared), secrets)
        self.assertEqual(permanent['confirmed_frontier'], [2, 3])
        self.assertEqual([r['vu_per_min_ratio'] for r in permanent['history']],
                         [[600, 1], [180, 1], [100, 1]])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in permanent['history']],
            [(False, True, False), (False, False, True), (False, False, True)],
        )

    def test_shared_proof_loss_revocation_and_corrupted_replacement_on_reopen(self):
        flow = self.new('live')
        shared_bytes = b'private-shared-cohort-a-grant'
        ind_bytes = b'private-independent-cohort-b-grant'
        shared_grant = flow.j.put_raw(shared_bytes)
        ind_grant = flow.j.put_raw(ind_bytes)
        _build_cohort_history(flow, dom_grant=shared_grant, alt_grant=shared_grant,
                              ind_grant=ind_grant)
        tip = flow.j.verify()
        base_review = flow.review()
        revoked_review = replace(base_review, tip=tip, revoked=frozenset({shared_grant}))
        secrets = (shared_bytes, ind_bytes, shared_grant.encode(), ind_grant.encode())

        # Remove shared proof and revoke its digest: both cohort A rows are blocked;
        # cohort B remains eligible and owns the frontier.
        (flow.path / 'raw' / shared_grant).unlink()
        reopened = Journal(flow.base, 'live')
        with self.assertRaises(IntegrityError):
            reopened.verify()
        lost = self._assert_sanitized(reopened.project(revoked_review), secrets)
        self.assertEqual(lost['confirmed_frontier'], [3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in lost['history']],
            [(True, True, False), (True, True, False), (False, False, True)],
        )

        # Corrupted replacement at the same digest path: both verify and project fail
        # closed separately after reopen.
        _restore_raw(flow, shared_grant, b'private-corrupted-replacement-bytes')
        reopened = Journal(flow.base, 'live')
        with self.assertRaises(IntegrityError):
            reopened.verify()
        with self.assertRaises(IntegrityError):
            reopened.project(revoked_review)
        with self.assertRaises(IntegrityError):
            reopened.project(base_review)

        # Restore exact bytes: verify passes, revocation still blocks both cohort A rows.
        _restore_raw(flow, shared_grant, shared_bytes)
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(tip), tip)
        still_revoked = self._assert_sanitized(reopened.project(revoked_review), secrets)
        self.assertEqual(still_revoked['confirmed_frontier'], [3])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in still_revoked['history']],
            [(False, True, False), (False, True, False), (False, False, True)],
        )

        # Clear external revocation: all three rows and original frontier [1, 3] return.
        recovered = self._assert_sanitized(reopened.project(base_review), secrets)
        self.assertEqual(recovered['confirmed_frontier'], [1, 3])
        self.assertEqual([r['vu_per_min_ratio'] for r in recovered['history']],
                         [[600, 1], [180, 1], [100, 1]])
        self.assertEqual(
            [(r['missing_raw'], r['revoked'], r['eligible']) for r in recovered['history']],
            [(False, False, True), (False, False, True), (False, False, True)],
        )


if __name__ == '__main__':
    unittest.main()
