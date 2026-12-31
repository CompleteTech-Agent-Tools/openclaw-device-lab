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


if __name__ == '__main__':
    unittest.main()
