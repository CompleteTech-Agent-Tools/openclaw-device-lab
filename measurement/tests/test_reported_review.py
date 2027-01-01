"""Reported evidence can be reviewed without becoming local frontier evidence."""
import json
import unittest

from measurement import Journal, Invalid
from measurement.tests.support import Synthetic, decision, grade, h


class ReportedReviewTests(Synthetic):
    def report(self, flow, origin, *, result=True, basis=None):
        flow.begin()
        flow.send('decision', decision('report', flow.last))
        basis = basis or flow.j.put_raw(('synthetic:report-basis:' + origin).encode())
        readback = (flow.j.put_raw(b'synthetic:report-readback')
                    if result and origin != 'estimated' else None)
        payload = {
            'outcome': 'reported', 'origin': origin, 'reason': None,
            'basis': basis,
            'result': ({'observed': None if origin == 'estimated' else {'profile': 'synthetic-private',
                         'parameters': {'threads': 2}},
                        'readback': readback,
                        'resources': {'engine_ns': 123, 'occupied_ns': 1_000_000_000,
                                      'operator_ns': 456, 'peak_bytes': 50,
                                      'energy_uj': 987654, 'energy_domain': 'synthetic',
                                      'temperature_mc': 42000, 'tokens': 999}}
                       if result else None),
        }
        flow.send('after', payload)
        return payload

    def test_reports_never_qualify_and_reopen_projection_stays_sanitized(self):
        flow = self.new('live')
        flow.complete()
        local_grade = flow.hashes['grade']
        local_confirmation = next(iter(flow.confirmations))

        report_grades = []
        report_confirmations = []
        for origin in ('estimated', 'measured_elsewhere'):
            self.report(flow, origin)
            report_grades.append(flow.send('grade', grade(verified_positive=100)))
            flow.confirm('confirmed')
            report_confirmations.append(next(iter(flow.confirmations - set(report_confirmations))))
            flow.close('retain')

        # A source check with no reported result is legal evidence, but has no grade.
        self.report(flow, 'source_verified', result=False)
        with self.assertRaises(Invalid):
            flow.send('grade', grade())
        flow.close('stop')

        review = flow.review()
        review = type(review)(review.tip, review.release_id, review.build_id, review.plan_id,
                              review.plan_digest, review.registry_id,
                              frozenset({local_confirmation, *report_confirmations}), review.revoked)
        view = flow.view(review)
        self.assertEqual(view['confirmed_frontier'], [1])
        rows = view['history']
        self.assertEqual([row['ordinal'] for row in rows], [1, 2, 3, 4])
        self.assertEqual([row['origin'] for row in rows],
                         ['measured_here', 'estimated', 'measured_elsewhere', 'source_verified'])
        self.assertEqual([row['eligible'] for row in rows], [True, False, False, False])
        self.assertEqual([row['vu_per_min_ratio'] for row in rows[:3]],
                         [[210, 1], [6000, 1], [6000, 1]])
        self.assertEqual([row['action_recorded'] for row in rows], [True, False, False, False])
        self.assertEqual([row['restoration'] for row in rows], ['match', None, None, None])

        tip = flow.j.verify()
        event_bytes = flow.path.joinpath('events.jsonl').read_bytes()
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(json.loads(reopened.project(review)), view)
        self.assertEqual(flow.path.joinpath('events.jsonl').read_bytes(), event_bytes)
        serialized = reopened.project(review)
        for private in ('synthetic-private', 'synthetic-report', 'report-readback',
                        'energy_uj', 'energy_domain', 'temperature_mc', 'tokens',
                        'engine_ns', 'operator_ns'):
            self.assertNotIn(private.encode(), serialized)

    def test_report_replacement_grade_requires_new_confirmation_and_missing_basis_is_row_local(self):
        flow = self.new('live')
        flow.complete()
        self.report(flow, 'measured_elsewhere')
        old_grade = flow.send('grade', grade(verified_positive=40))
        flow.confirm('confirmed')
        old_confirmation = next(iter(flow.confirmations))
        flow.close('retain')
        flow.send('correction', {
            'reason': 'synthetic-regrade', 'supersedes': old_grade,
            'grade': grade(verified_positive=80, proof=h('corrected')),
        })
        flow.confirm('confirmed')
        renewed = next(iter(flow.confirmations - {old_confirmation}))
        flow.close('retain')

        # An independent report with unavailable basis bytes is marked missing;
        # its neighboring local point remains eligible.
        missing_basis = flow.j.put_raw(b'synthetic:missing-report-basis')
        missing = self.report(flow, 'estimated', basis=missing_basis)
        flow.send('grade', grade(verified_positive=200))
        flow.confirm('confirmed')
        flow.close('retain')
        tip = flow.j.verify()
        base_review = flow.review()
        (flow.path / 'raw' / missing_basis).unlink()

        review = type(base_review)(tip, base_review.release_id, base_review.build_id,
                                   base_review.plan_id, base_review.plan_digest,
                                   base_review.registry_id,
                                   frozenset({renewed, *flow.confirmations}), base_review.revoked)
        view = flow.view(review)
        self.assertEqual(view['confirmed_frontier'], [1])
        self.assertEqual(view['history'][1]['eligible'], False)
        self.assertEqual(view['history'][1]['reported_confirmation'], 'confirmed')
        self.assertTrue(view['history'][2]['missing_raw'])
        self.assertFalse(view['history'][2]['eligible'])
        self.assertEqual(flow.row(review)['ordinal'], 3)

        reopened = Journal(flow.base, 'live')
        self.assertEqual(json.loads(reopened.project(review)), view)
        self.assertEqual(view['history'][1]['corrections'], 1)

    def test_report_revocation_distinguishes_provenance_from_confirmation(self):
        flow = self.new('live')
        local_result = flow.result()
        flow.complete(result=local_result)
        local_confirmation = next(iter(flow.confirmations))

        shared_basis = flow.j.put_raw(b'synthetic:shared-report-basis')
        independent_basis = flow.j.put_raw(b'synthetic:independent-report-basis')

        specs = (
            ('estimated', shared_basis, 100),
            ('measured_elsewhere', shared_basis, 120),
            ('measured_elsewhere', independent_basis, 140),
        )
        receipts = [(local_result['basis'], local_result['result']['readback'], local_confirmation)]
        seen_confirmations = {local_confirmation}
        for origin, basis, positive in specs:
            payload = self.report(flow, origin, basis=basis)
            flow.send('grade', grade(verified_positive=positive))
            flow.confirm('confirmed')
            confirmation = next(iter(flow.confirmations - seen_confirmations))
            seen_confirmations.add(confirmation)
            flow.close('retain')
            receipts.append((payload['basis'], payload['result']['readback'], confirmation))

        self.assertIsNone(receipts[1][1])
        shared_readback = receipts[2][1]
        self.assertEqual(shared_readback, receipts[3][1])
        self.assertNotEqual(shared_readback, receipts[0][1])

        tip = flow.j.verify()
        base = flow.review()
        all_confirmations = frozenset(seen_confirmations)
        raw_dir = flow.path / 'raw'
        for ref in (shared_basis, independent_basis, shared_readback):
            self.assertTrue((raw_dir / ref).is_file())

        def make_review(revoked=frozenset()):
            return type(base)(tip, base.release_id, base.build_id, base.plan_id,
                              base.plan_digest, base.registry_id, all_confirmations, revoked)

        def expected_flags(target):
            return [target in receipt for receipt in receipts]

        single_confirmation = receipts[2][2]
        snapshots = (
            ('original', make_review(), [False] * len(receipts)),
            ('shared_basis', make_review(frozenset({shared_basis})), expected_flags(shared_basis)),
            ('confirmation', make_review(frozenset({single_confirmation})),
             expected_flags(single_confirmation)),
            ('shared_readback', make_review(frozenset({shared_readback})),
             expected_flags(shared_readback)),
            ('restored_original', make_review(), [False] * len(receipts)),
        )
        self.assertEqual(snapshots[1][2], [False, True, True, False])
        self.assertEqual(snapshots[2][2], [False, False, True, False])
        self.assertEqual(snapshots[3][2], [False, False, True, True])

        event_bytes = (flow.path / 'events.jsonl').read_bytes()
        private_markers = (
            'synthetic-private', 'synthetic-report', 'shared-report-basis',
            'independent-report-basis', 'report-readback',
            'energy_uj', 'energy_domain', 'temperature_mc', 'tokens',
            'engine_ns', 'operator_ns',
            tip, shared_basis, independent_basis, shared_readback,
            base.release_id, base.build_id, base.plan_digest, base.registry_id,
            *seen_confirmations,
        )

        def check_projections(journal):
            self.assertEqual(journal.verify(), tip)
            views = {}
            for name, review, expected_revoked in snapshots:
                serialized = journal.project(review)
                view = json.loads(serialized)
                rows = view['history']
                self.assertEqual([row['ordinal'] for row in rows], [1, 2, 3, 4], name)
                self.assertEqual([row['origin'] for row in rows],
                                 ['measured_here', 'estimated', 'measured_elsewhere',
                                  'measured_elsewhere'], name)
                self.assertEqual(view['confirmed_frontier'], [1], name)
                self.assertEqual([row['eligible'] for row in rows],
                                 [True, False, False, False], name)
                self.assertEqual([row['missing_raw'] for row in rows],
                                 [False, False, False, False], name)
                self.assertEqual([row['revoked'] for row in rows], expected_revoked, name)
                for marker in private_markers:
                    self.assertNotIn(marker.encode(), serialized, (name, marker))
                self.assertEqual((flow.path / 'events.jsonl').read_bytes(), event_bytes, name)
                views[name] = view
            self.assertEqual(views['restored_original'], views['original'])
            return views

        initial_views = check_projections(flow.j)
        reopened = Journal(flow.base, 'live')
        reopened_views = check_projections(reopened)
        self.assertEqual(reopened_views, initial_views)


if __name__ == '__main__':
    unittest.main()
