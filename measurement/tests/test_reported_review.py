"""Reported evidence can be reviewed without becoming local frontier evidence."""
import json
import unittest

from measurement import Journal, Invalid
from measurement.tests.support import Synthetic, decision, grade, h


class ReportedReviewTests(Synthetic):
    def complete_local(self, flow):
        flow.dispatch()
        flow.send('after', flow.result())
        flow.restore()
        local_grade = flow.send('grade', grade())
        flow.confirm('confirmed')
        local_confirmation = flow.last
        flow.close('retain')
        return local_grade, local_confirmation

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

    def review_with(self, base_review, tip, confirmations):
        return type(base_review)(
            tip, base_review.release_id, base_review.build_id,
            base_review.plan_id, base_review.plan_digest,
            base_review.registry_id, frozenset(confirmations), base_review.revoked)

    def assert_confirmations(self, flow, expected):
        digests = [digest for digest, _, _ in expected]
        self.assertEqual(len(set(digests)), len(digests))
        self.assertEqual(flow.confirmations, set(digests))
        actual = {
            record['digest']: (record['event']['measurement_id'], record['event']['data']['grade'])
            for record in flow.j.records()
            if record['event']['kind'] == 'confirmation'
        }
        self.assertEqual(actual, {digest: (mid, grade_hash) for digest, mid, grade_hash in expected})

    def test_reports_never_qualify_and_reopen_projection_stays_sanitized(self):
        flow = self.new('live')
        local_grade, local_confirmation = self.complete_local(flow)

        report_grades = []
        report_confirmations = []
        for origin in ('estimated', 'measured_elsewhere'):
            self.report(flow, origin)
            report_grades.append(flow.send('grade', grade(verified_positive=100)))
            flow.confirm('confirmed')
            report_confirmations.append(flow.last)
            flow.close('retain')

        # A source check with no reported result is legal evidence, but has no grade.
        self.report(flow, 'source_verified', result=False)
        with self.assertRaises(Invalid):
            flow.send('grade', grade())
        flow.close('stop')

        self.assert_confirmations(flow, [
            (local_confirmation, 'm1', local_grade),
            (report_confirmations[0], 'm2', report_grades[0]),
            (report_confirmations[1], 'm3', report_grades[1]),
        ])

        tip = flow.j.verify()
        base_review = flow.review()
        cases = (
            ('external_only', report_confirmations, [], [False, False, False, False]),
            ('local_only', {local_confirmation}, [1], [True, False, False, False]),
            ('all', {local_confirmation, *report_confirmations}, [1], [True, False, False, False]),
        )
        views = {}
        for name, confirmations, expected_frontier, expected_eligible in cases:
            review = self.review_with(base_review, tip, confirmations)
            view = flow.view(review)
            views[name] = view
            self.assertEqual(view['confirmed_frontier'], expected_frontier, name)
            rows = view['history']
            self.assertEqual([row['ordinal'] for row in rows], [1, 2, 3, 4], name)
            self.assertEqual([row['origin'] for row in rows],
                             ['measured_here', 'estimated', 'measured_elsewhere', 'source_verified'], name)
            self.assertEqual([row['eligible'] for row in rows], expected_eligible, name)
            self.assertEqual([row['vu_per_min_ratio'] for row in rows[:3]],
                             [[210, 1], [6000, 1], [6000, 1]], name)
            self.assertEqual([row['action_recorded'] for row in rows], [True, False, False, False], name)
            self.assertEqual([row['restoration'] for row in rows], ['match', None, None, None], name)

        event_bytes = flow.path.joinpath('events.jsonl').read_bytes()
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        for name, confirmations, _, _ in cases:
            review = self.review_with(base_review, tip, confirmations)
            serialized = reopened.project(review)
            self.assertEqual(json.loads(serialized), views[name], name)
            for private in ('synthetic-private', 'synthetic-report', 'report-readback',
                            'energy_uj', 'energy_domain', 'temperature_mc', 'tokens',
                            'engine_ns', 'operator_ns'):
                self.assertNotIn(private.encode(), serialized, name)
        self.assertEqual(flow.path.joinpath('events.jsonl').read_bytes(), event_bytes)

    def test_report_replacement_grade_requires_new_confirmation_and_missing_basis_is_row_local(self):
        flow = self.new('live')
        local_grade, local_confirmation = self.complete_local(flow)

        self.report(flow, 'measured_elsewhere')
        old_grade = flow.send('grade', grade(verified_positive=40))
        flow.confirm('confirmed')
        old_confirmation = flow.last
        flow.close('retain')
        new_grade = flow.send('correction', {
            'reason': 'synthetic-regrade', 'supersedes': old_grade,
            'grade': grade(verified_positive=80, proof=h('corrected')),
        })
        flow.confirm('confirmed')
        renewed = flow.last
        flow.close('retain')

        # An independent report with unavailable basis bytes is marked missing;
        # its neighboring local point remains eligible.
        missing_basis = flow.j.put_raw(b'synthetic:missing-report-basis')
        self.report(flow, 'estimated', basis=missing_basis)
        missing_grade = flow.send('grade', grade(verified_positive=200))
        flow.confirm('confirmed')
        missing_confirmation = flow.last
        flow.close('retain')

        self.assert_confirmations(flow, [
            (local_confirmation, 'm1', local_grade),
            (old_confirmation, 'm2', old_grade),
            (renewed, 'm2', new_grade),
            (missing_confirmation, 'm3', missing_grade),
        ])

        tip = flow.j.verify()
        base_review = flow.review()
        event_bytes = flow.path.joinpath('events.jsonl').read_bytes()
        (flow.path / 'raw' / missing_basis).unlink()

        cases = (
            ('external_only', {old_confirmation, renewed, missing_confirmation}, [], [False, False, False]),
            ('local_only', {local_confirmation}, [1], [True, False, False]),
            ('old_report_only', {old_confirmation}, [], [False, False, False]),
            ('replacement_report_only', {renewed}, [], [False, False, False]),
            ('all', {local_confirmation, old_confirmation, renewed, missing_confirmation}, [1], [True, False, False]),
        )
        views = {}
        for name, confirmations, expected_frontier, expected_eligible in cases:
            review = self.review_with(base_review, tip, confirmations)
            view = flow.view(review)
            views[name] = view
            self.assertEqual(view['confirmed_frontier'], expected_frontier, name)
            rows = view['history']
            self.assertEqual([row['ordinal'] for row in rows], [1, 2, 3], name)
            self.assertEqual([row['origin'] for row in rows],
                             ['measured_here', 'measured_elsewhere', 'estimated'], name)
            self.assertEqual([row['eligible'] for row in rows], expected_eligible, name)
            self.assertEqual([row['vu_per_min_ratio'] for row in rows],
                             [[210, 1], [4800, 1], [12000, 1]], name)
            self.assertEqual([row['next_decision'] for row in rows],
                             ['retain', 'retain', 'retain'], name)
            self.assertEqual([row['corrections'] for row in rows], [0, 1, 0], name)
            self.assertEqual([row['missing_raw'] for row in rows], [False, False, True], name)
            self.assertEqual(rows[1]['reported_confirmation'], 'confirmed', name)
            self.assertEqual(flow.row(review)['ordinal'], 3, name)

        reopened = Journal(flow.base, 'live')
        for name, confirmations, _, _ in cases:
            review = self.review_with(base_review, tip, confirmations)
            self.assertEqual(json.loads(reopened.project(review)), views[name], name)
        self.assertEqual(flow.path.joinpath('events.jsonl').read_bytes(), event_bytes)


if __name__ == '__main__':
    unittest.main()
