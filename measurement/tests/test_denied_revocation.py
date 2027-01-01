"""Revocation propagation for denied authority receipts in either event order."""

import json
import unittest

from measurement import Invalid, Journal
from measurement.tests.support import Synthetic, decision, empty, grade, h


class DeniedRevocationTests(Synthetic):
    def _complete_with_proof(self, flow, proof):
        flow.begin()
        flow.send('decision', decision('measure_once', flow.last))
        flow.send('authority', {'status': 'granted', 'proof': proof})
        flow.lease()
        flow.arm_snapshot()
        flow.action()
        flow.send('after', flow.result())
        flow.restore()
        flow.send('grade', grade())
        flow.confirm()
        flow.close('retain')

    def _assert_rejected_keeps_head(self, flow, action):
        tip = flow.j.verify()
        with self.assertRaises(Invalid):
            action()
        self.assertEqual(flow.j.verify(), tip)

    def _close_denied_without_cost(self, flow):
        self._assert_rejected_keeps_head(flow, flow.lease)
        self._assert_rejected_keeps_head(flow, lambda: flow.send('after', empty('no_run')))
        self._assert_rejected_keeps_head(flow, lambda: flow.send('after', flow.result()))
        self._assert_rejected_keeps_head(
            flow, lambda: flow.send('after', {**flow.result(), 'outcome': 'denied'})
        )
        flow.send('after', empty('denied'))
        self._assert_rejected_keeps_head(flow, lambda: flow.close('retain'))
        self._assert_rejected_keeps_head(flow, lambda: flow.close('next_candidate'))
        flow.close('stop')

        row = flow.row()
        self.assertEqual(row['outcome'], 'denied')
        self.assertEqual(row['origin'], 'unknown')
        self.assertEqual(row['authority'], 'denied')
        self.assertFalse(row['action_recorded'])
        self.assertIsNone(row['occupied_ns'])
        self.assertIsNone(row['peak_bytes'])
        self.assertIsNone(row['vu_per_min_ratio'])
        self.assertTrue(row['revoked'])
        self.assertFalse(row['eligible'])

    def test_denied_authority_revocation_propagates_shared_proof_in_either_order(self):
        projections = []
        for revoke_first in (True, False):
            with self.subTest(revoke_first=revoke_first):
                f = self.new('live')
                shared_proof = h('grant')
                unrelated_proof = f.j.put_raw(b'synthetic:unrelated-grant')
                self._complete_with_proof(f, shared_proof)
                self._complete_with_proof(f, unrelated_proof)

                initial = f.view(f.review())
                self.assertEqual(initial['confirmed_frontier'], [1, 2])
                self.assertEqual([r['revoked'] for r in initial['history']], [False, False])
                self.assertEqual([r['eligible'] for r in initial['history']], [True, True])

                f.begin()
                f.send('decision', decision('measure_once', f.last))
                denial = ('authority', {'status': 'denied', 'proof': shared_proof})
                revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
                first, second = (revoke, denial) if revoke_first else (denial, revoke)

                f.send(*first)
                before_shared = f.view(f.review())
                self.assertEqual(before_shared['confirmed_frontier'], [1, 2])
                self.assertEqual(
                    [r['revoked'] for r in before_shared['history']],
                    [False, False, revoke_first],
                )
                self.assertEqual(
                    [r['eligible'] for r in before_shared['history']],
                    [True, True, False],
                )

                f.send(*second)
                after_shared = f.view(f.review())
                self.assertEqual(after_shared['confirmed_frontier'], [2])
                self.assertEqual(
                    [r['revoked'] for r in after_shared['history']],
                    [True, False, True],
                )
                self.assertEqual(
                    [r['eligible'] for r in after_shared['history']],
                    [False, True, False],
                )

                self._close_denied_without_cost(f)

                # A later grant reusing the withdrawn proof cannot lease.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                self.assertFalse(f.row()['revoked'])
                f.send('authority', {'status': 'granted', 'proof': shared_proof})
                self.assertTrue(f.row()['revoked'])
                self._assert_rejected_keeps_head(f, f.lease)
                f.send('after', empty('no_run'))
                f.close('stop')

                # A later independent grant can still lease.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                independent_proof = f.j.put_raw(b'synthetic:independent-grant')
                f.send('authority', {'status': 'granted', 'proof': independent_proof})
                f.lease()

                review = f.review()
                view = f.view(review)
                self.assertEqual(view['confirmed_frontier'], [2])
                self.assertEqual(
                    [r['revoked'] for r in view['history']],
                    [True, False, True, True, False],
                )
                self.assertEqual(view['history'][2]['outcome'], 'denied')
                self.assertEqual(view['history'][3]['outcome'], 'no_run')

                reopened = Journal(f.base, f.realm)
                fresh_review = f.review()
                self.assertEqual(reopened.verify(), f.j.verify())
                reopened_bytes = reopened.project(fresh_review)
                self.assertEqual(reopened_bytes, f.j.project(review))
                self.assertEqual(json.loads(reopened_bytes), view)
                projections.append(reopened_bytes)

        self.assertEqual(*projections)

    def test_distinct_denial_proof_does_not_revoke_retained_grant(self):
        projections = []
        for revoke_first in (True, False):
            with self.subTest(revoke_first=revoke_first):
                f = self.new('live')
                retained_proof = h('grant')
                denial_proof = f.j.put_raw(b'synthetic:distinct-denial')
                self._complete_with_proof(f, retained_proof)

                f.begin()
                f.send('decision', decision('measure_once', f.last))
                denial = ('authority', {'status': 'denied', 'proof': denial_proof})
                revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
                first, second = (revoke, denial) if revoke_first else (denial, revoke)

                f.send(*first)
                self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
                f.send(*second)
                after = f.view(f.review())
                self.assertEqual(after['confirmed_frontier'], [1])
                self.assertEqual([r['revoked'] for r in after['history']], [False, True])

                self._close_denied_without_cost(f)

                # Reusing the revoked denial proof is blocked.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                f.send('authority', {'status': 'granted', 'proof': denial_proof})
                self.assertTrue(f.row()['revoked'])
                self._assert_rejected_keeps_head(f, f.lease)
                f.send('after', empty('no_run'))
                f.close('stop')

                # The retained grant proof remains usable.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                f.send('authority', {'status': 'granted', 'proof': retained_proof})
                f.lease()

                review = f.review()
                view = f.view(review)
                self.assertEqual(view['confirmed_frontier'], [1])
                self.assertEqual(
                    [r['revoked'] for r in view['history']],
                    [False, True, True, False],
                )

                reopened = Journal(f.base, f.realm)
                reopened_bytes = reopened.project(f.review())
                self.assertEqual(reopened_bytes, f.j.project(review))
                self.assertEqual(json.loads(reopened_bytes), view)
                projections.append(reopened_bytes)

        self.assertEqual(*projections)

    def test_revocation_receipt_is_distinct_from_authority_proof(self):
        projections = []
        for revoke_first in (True, False):
            with self.subTest(revoke_first=revoke_first):
                f = self.new('live')
                grant_proof = h('grant')
                denial_proof = f.j.put_raw(b'synthetic:separate-denial')
                self._complete_with_proof(f, grant_proof)

                f.begin()
                f.send('decision', decision('measure_once', f.last))
                # The revocation receipt matches grant_proof, while the authority
                # proof on this attempt is distinct. Only the authority proof propagates.
                revoke = ('revoke', {'reason': 'withdrawn', 'proof': grant_proof})
                denial = ('authority', {'status': 'denied', 'proof': denial_proof})
                first, second = (revoke, denial) if revoke_first else (denial, revoke)

                f.send(*first)
                self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
                f.send(*second)
                after = f.view(f.review())
                self.assertEqual(after['confirmed_frontier'], [1])
                self.assertEqual([r['revoked'] for r in after['history']], [False, True])

                self._close_denied_without_cost(f)

                # The revoked authority proof cannot lease later.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                f.send('authority', {'status': 'granted', 'proof': denial_proof})
                self.assertTrue(f.row()['revoked'])
                self._assert_rejected_keeps_head(f, f.lease)
                f.send('after', empty('no_run'))
                f.close('stop')

                # grant_proof matched only the revocation receipt, so it can still lease.
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                f.send('authority', {'status': 'granted', 'proof': grant_proof})
                f.lease()

                review = f.review()
                view = f.view(review)
                self.assertEqual(view['confirmed_frontier'], [1])
                self.assertEqual(
                    [r['revoked'] for r in view['history']],
                    [False, True, True, False],
                )

                reopened = Journal(f.base, f.realm)
                reopened_bytes = reopened.project(f.review())
                self.assertEqual(reopened_bytes, f.j.project(review))
                self.assertEqual(json.loads(reopened_bytes), view)
                projections.append(reopened_bytes)

        self.assertEqual(*projections)


if __name__ == '__main__':
    unittest.main()
