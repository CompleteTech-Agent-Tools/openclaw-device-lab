"""Projection distinguishes known zero credit from unknown credit across regrades."""

from dataclasses import replace
import json
import unittest

from measurement import Journal
from measurement.tests.support import Synthetic, grade


def _snapshot(root):
    """Capture journal directory files and exact bytes without modifying state."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }


def _seed_step_proof(flow, name):
    return flow.j.put_raw(('synthetic:frontier-credit:' + name).encode())


def _project_readonly(journal, root, review):
    before = _snapshot(root)
    raw = journal.project(review)
    after = _snapshot(root)
    return raw, json.loads(raw), before == after


class FrontierCreditTests(Synthetic):
    def _review_with(self, flow, tip, confirmations):
        base = flow.review()
        return replace(base, tip=tip, confirmations=frozenset(confirmations))

    def test_zero_credit_unknown_credit_and_unknown_failures_across_regrades(self):
        flow = self.new('live')

        # Slower eligible peer in the same cohort: 1 vu / 4 s = 15 vu/min.
        flow.complete(
            before={'request_id': 'synthetic-peer-request',
                    'session_id': 'synthetic-peer-session',
                    'transaction_id': 'synthetic-peer-transaction'},
            result=flow.result(occupied_ns=4_000_000_000, peak_bytes=500),
            grading=grade(verified_positive=1, negative_failures=0,
                          proof=_seed_step_proof(flow, 'peer')),
        )
        # Flow.complete appends next_decision after confirmation; look up confirmation hash.
        peer_confirmation = next(iter(flow.confirmations))

        # Faster otherwise-qualified candidate in the same cohort: 2 s occupied, 500 bytes.
        # Starts with known zero verified_positive credit: 0 / 2 s = [0, 1] vu/min.
        flow.complete(
            before={'request_id': 'synthetic-candidate-request',
                    'session_id': 'synthetic-candidate-session',
                    'transaction_id': 'synthetic-candidate-transaction'},
            result=flow.result(occupied_ns=2_000_000_000, peak_bytes=500),
            grading=grade(verified_positive=0, negative_failures=0,
                          proof=_seed_step_proof(flow, 'zero')),
        )
        candidate_grade = flow.hashes['grade']
        initial_confirmation = flow.hashes['confirmation']

        initial_tip = flow.j.verify()
        initial_review = self._review_with(
            flow, initial_tip, {peer_confirmation, initial_confirmation}
        )
        raw, view, unchanged = _project_readonly(flow.j, flow.path, initial_review)
        self.assertTrue(unchanged)
        self.assertEqual(view['realm'], 'live')
        self.assertEqual(view['confirmed_frontier'], [1])
        self.assertEqual(view['history'][0]['vu_per_min_ratio'], [15, 1])
        self.assertTrue(view['history'][0]['eligible'])
        self.assertEqual(view['history'][1]['ordinal'], 2)
        self.assertEqual(view['history'][1]['origin'], 'measured_here')
        self.assertEqual(view['history'][1]['grade'], 'pass')
        self.assertEqual(view['history'][1]['reported_confirmation'], 'confirmed')
        self.assertEqual(view['history'][1]['corrections'], 0)
        self.assertEqual(view['history'][1]['verified_positive'], 0)
        self.assertEqual(view['history'][1]['negative_failures'], 0)
        self.assertEqual(view['history'][1]['vu_per_min_ratio'], [0, 1])
        self.assertFalse(view['history'][1]['eligible'])
        self.assertIn(b'"vu_per_min_ratio":[0,1]', raw)

        steps = [
            (
                'missing-credit',
                grade(verified_positive=None, negative_failures=0,
                      proof=_seed_step_proof(flow, 'missing-credit')),
                {'verified_positive': None, 'negative_failures': 0,
                 'vu_per_min_ratio': None, 'eligible': False,
                 'frontier': [1], 'raw_needle': b'"vu_per_min_ratio":null'},
            ),
            (
                'unknown-failures',
                grade(verified_positive=1, negative_failures=None,
                      proof=_seed_step_proof(flow, 'unknown-failures')),
                {'verified_positive': 1, 'negative_failures': None,
                 'vu_per_min_ratio': [30, 1], 'eligible': False,
                 'frontier': [1], 'raw_needle': b'"vu_per_min_ratio":[30,1]'},
            ),
            (
                'positive-zero-failures',
                grade(verified_positive=1, negative_failures=0,
                      proof=_seed_step_proof(flow, 'positive-zero-failures')),
                {'verified_positive': 1, 'negative_failures': 0,
                 'vu_per_min_ratio': [30, 1], 'eligible': True,
                 'frontier': [2], 'raw_needle': b'"vu_per_min_ratio":[30,1]'},
            ),
        ]

        previous_confirmation = initial_confirmation
        previous_review = initial_review
        current_grade = candidate_grade

        for index, (reason, replacement, expected) in enumerate(steps, 1):
            current_grade = flow.send('correction', {
                'supersedes': current_grade,
                'reason': 'synthetic-' + reason,
                'grade': replacement,
            })
            flow.confirm('confirmed')
            current_confirmation = flow.hashes['confirmation']
            flow.close('retain')

            tip = flow.j.verify()
            old_review = self._review_with(
                flow, tip, {peer_confirmation, previous_confirmation}
            )
            current_review = self._review_with(
                flow, tip, {peer_confirmation, current_confirmation}
            )

            # A stale-tip snapshot from the prior state grants no eligibility.
            stale_raw, stale_view, stale_unchanged = _project_readonly(
                flow.j, flow.path, previous_review
            )
            self.assertTrue(stale_unchanged)
            self.assertEqual(stale_view['confirmed_frontier'], [])
            self.assertEqual([row['eligible'] for row in stale_view['history']], [False, False])
            self.assertIn(expected['raw_needle'], stale_raw)

            # An old-confirmation snapshot at the current tip leaves the candidate ineligible.
            _, old_view, old_unchanged = _project_readonly(flow.j, flow.path, old_review)
            self.assertTrue(old_unchanged)
            self.assertEqual(old_view['confirmed_frontier'], [1])
            self.assertTrue(old_view['history'][0]['eligible'])
            self.assertFalse(old_view['history'][1]['eligible'])
            self.assertEqual(old_view['history'][1]['corrections'], index)
            self.assertEqual(old_view['history'][1]['reported_confirmation'], 'confirmed')
            self.assertEqual(old_view['history'][1]['vu_per_min_ratio'],
                             expected['vu_per_min_ratio'])

            # The current review snapshot at the same tip reflects the replacement grade.
            cur_raw, cur_view, cur_unchanged = _project_readonly(
                flow.j, flow.path, current_review
            )
            self.assertTrue(cur_unchanged)
            self.assertIn(expected['raw_needle'], cur_raw)
            self.assertEqual(cur_view['confirmed_frontier'], expected['frontier'])
            self.assertTrue(cur_view['history'][0]['eligible'])
            row = cur_view['history'][1]
            self.assertEqual(row['ordinal'], 2)
            self.assertEqual(row['stage'], 'closed')
            self.assertEqual(row['next_decision'], 'retain')
            self.assertEqual(row['grade'], 'pass')
            self.assertEqual(row['corrections'], index)
            self.assertEqual(row['reported_confirmation'], 'confirmed')
            self.assertEqual(row['verified_positive'], expected['verified_positive'])
            self.assertEqual(row['negative_failures'], expected['negative_failures'])
            self.assertEqual(row['vu_per_min_ratio'], expected['vu_per_min_ratio'])
            self.assertEqual(row['eligible'], expected['eligible'])

            # Reopening preserves tip, frontier, and history without mutating the journal.
            reopened = Journal(flow.base, 'live')
            self.assertEqual(reopened.verify(), tip)
            _, re_old_view, re_old_unchanged = _project_readonly(
                reopened, flow.path, old_review
            )
            _, re_cur_view, re_cur_unchanged = _project_readonly(
                reopened, flow.path, current_review
            )
            self.assertTrue(re_old_unchanged and re_cur_unchanged)
            self.assertEqual(re_old_view, old_view)
            self.assertEqual(re_cur_view, cur_view)

            previous_confirmation = current_confirmation
            previous_review = current_review

    def test_fixture_realm_control_stays_ineligible_through_same_regrades(self):
        flow = self.new('fixture')

        flow.complete(
            before={'request_id': 'synthetic-fixture-peer',
                    'session_id': 'synthetic-fixture-peer-session',
                    'transaction_id': 'synthetic-fixture-peer-tx'},
            result=flow.result(occupied_ns=4_000_000_000, peak_bytes=500),
            grading=grade(verified_positive=1, negative_failures=0,
                          proof=_seed_step_proof(flow, 'fixture-peer')),
        )
        peer_confirmation = next(iter(flow.confirmations))

        flow.complete(
            before={'request_id': 'synthetic-fixture-candidate',
                    'session_id': 'synthetic-fixture-candidate-session',
                    'transaction_id': 'synthetic-fixture-candidate-tx'},
            result=flow.result(occupied_ns=2_000_000_000, peak_bytes=500),
            grading=grade(verified_positive=0, negative_failures=0,
                          proof=_seed_step_proof(flow, 'fixture-zero')),
        )
        current_grade = flow.hashes['grade']
        expected_rates = [[0, 1]]

        for tag, changes in (
            ('fixture-missing-credit', {'verified_positive': None, 'negative_failures': 0}),
            ('fixture-unknown-failures', {'verified_positive': 1, 'negative_failures': None}),
            ('fixture-positive', {'verified_positive': 1, 'negative_failures': 0}),
        ):
            expected_rates.append(
                None if changes['verified_positive'] is None else [30, 1]
            )
            current_grade = flow.send('correction', {
                'supersedes': current_grade,
                'reason': 'synthetic-' + tag,
                'grade': grade(proof=_seed_step_proof(flow, tag), **changes),
            })
            flow.confirm('confirmed')
            flow.close('retain')

            tip = flow.j.verify()
            review = self._review_with(flow, tip, {peer_confirmation, flow.hashes['confirmation']})
            _, view, unchanged = _project_readonly(flow.j, flow.path, review)
            self.assertTrue(unchanged)
            self.assertEqual(view['realm'], 'fixture')
            self.assertEqual(view['confirmed_frontier'], [])
            self.assertEqual([row['origin'] for row in view['history']], ['dry_run', 'dry_run'])
            self.assertEqual([row['eligible'] for row in view['history']], [False, False])
            self.assertEqual(view['history'][0]['vu_per_min_ratio'], [15, 1])
            self.assertEqual(view['history'][1]['vu_per_min_ratio'], expected_rates[-1])

        tip = flow.j.verify()
        final_review = self._review_with(
            flow, tip, {peer_confirmation, flow.hashes['confirmation']}
        )
        reopened = Journal(flow.base, 'fixture')
        self.assertEqual(reopened.verify(), tip)
        _, reopened_view, unchanged = _project_readonly(reopened, flow.path, final_review)
        self.assertTrue(unchanged)
        self.assertEqual(reopened_view['confirmed_frontier'], [])
        self.assertEqual([row['eligible'] for row in reopened_view['history']], [False, False])
        self.assertEqual(reopened_view['history'][1]['corrections'], 3)
        self.assertEqual(reopened_view['history'][1]['vu_per_min_ratio'], [30, 1])


if __name__ == '__main__':
    unittest.main()
