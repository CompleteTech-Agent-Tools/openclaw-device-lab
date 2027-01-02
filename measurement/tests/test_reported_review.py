"""Reported evidence can be reviewed without becoming local frontier evidence."""
import json
import unittest
from unittest.mock import patch

from measurement import Interrupted, Journal, Invalid
from measurement import journal as journal_module
from measurement.tests.support import Synthetic, decision, grade, h


class ReportedReviewTests(Synthetic):
    def confirm_new(self, flow):
        before = set(flow.confirmations)
        flow.confirm('confirmed')
        added = flow.confirmations - before
        self.assertEqual(len(added), 1)
        return next(iter(added))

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
        self.assertEqual(local_confirmation, flow.hashes['confirmation'])

        report_grades = []
        report_confirmations = []
        for origin in ('estimated', 'measured_elsewhere'):
            self.report(flow, origin)
            report_grades.append(flow.send('grade', grade(verified_positive=100)))
            report_confirmations.append(self.confirm_new(flow))
            flow.close('retain')

        self.assertEqual(len(set(report_confirmations)), 2)
        self.assertNotIn(local_confirmation, report_confirmations)

        # A source check with no reported result is legal evidence, but has no grade.
        self.report(flow, 'source_verified', result=False)
        with self.assertRaises(Invalid):
            flow.send('grade', grade())
        flow.close('stop')

        review = flow.review()
        self.assertEqual(review.tip, flow.j.verify())
        local_only = type(review)(review.tip, review.release_id, review.build_id, review.plan_id,
                                  review.plan_digest, review.registry_id,
                                  frozenset({local_confirmation}), review.revoked)
        report_only = type(review)(review.tip, review.release_id, review.build_id, review.plan_id,
                                   review.plan_digest, review.registry_id,
                                   frozenset(report_confirmations), review.revoked)
        combined = type(review)(review.tip, review.release_id, review.build_id, review.plan_id,
                                review.plan_digest, review.registry_id,
                                frozenset({local_confirmation, *report_confirmations}), review.revoked)
        views = [flow.view(item) for item in (local_only, report_only, combined)]
        self.assertEqual([item['confirmed_frontier'] for item in views], [[1], [], [1]])
        view = views[2]
        rows = view['history']
        self.assertEqual([row['ordinal'] for row in rows], [1, 2, 3, 4])
        self.assertEqual([row['origin'] for row in rows],
                         ['measured_here', 'estimated', 'measured_elsewhere', 'source_verified'])
        self.assertEqual([row['eligible'] for row in rows], [True, False, False, False])
        self.assertEqual([row['vu_per_min_ratio'] for row in rows[:3]],
                         [[210, 1], [6000, 1], [6000, 1]])
        self.assertEqual([row['action_recorded'] for row in rows], [True, False, False, False])
        self.assertEqual([row['restoration'] for row in rows], ['match', None, None, None])
        self.assertEqual([row['eligible'] for row in views[0]['history']], [True, False, False, False])
        self.assertEqual([row['eligible'] for row in views[1]['history']], [False, False, False, False])

        tip = flow.j.verify()
        event_bytes = flow.path.joinpath('events.jsonl').read_bytes()
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(json.loads(reopened.project(combined)), view)
        self.assertEqual(json.loads(reopened.project(local_only)), views[0])
        self.assertEqual(json.loads(reopened.project(report_only)), views[1])
        self.assertEqual(flow.path.joinpath('events.jsonl').read_bytes(), event_bytes)
        serialized = reopened.project(combined)
        for private in ('synthetic-private', 'synthetic-report', 'report-readback',
                        'energy_uj', 'energy_domain', 'temperature_mc', 'tokens',
                        'engine_ns', 'operator_ns'):
            self.assertNotIn(private.encode(), serialized)

    def test_report_replacement_grade_requires_new_confirmation_and_missing_basis_is_row_local(self):
        flow = self.new('live')
        flow.complete()
        local_confirmation = next(iter(flow.confirmations))
        self.report(flow, 'measured_elsewhere')
        old_grade = flow.send('grade', grade(verified_positive=40))
        old_confirmation = self.confirm_new(flow)
        flow.close('retain')
        replacement_grade = flow.send('correction', {
            'reason': 'synthetic-regrade', 'supersedes': old_grade,
            'grade': grade(verified_positive=80, proof=h('corrected')),
        })
        self.assertNotEqual(old_grade, replacement_grade)
        renewed = self.confirm_new(flow)
        self.assertNotEqual(old_confirmation, renewed)
        flow.close('retain')

        # An independent report with unavailable basis bytes is marked missing;
        # its neighboring local point remains eligible.
        missing_basis = flow.j.put_raw(b'synthetic:missing-report-basis')
        missing = self.report(flow, 'estimated', basis=missing_basis)
        flow.send('grade', grade(verified_positive=200))
        unrelated = self.confirm_new(flow)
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
        self.assertEqual(len({old_confirmation, renewed, unrelated}), 3)

        old_only = type(review)(tip, review.release_id, review.build_id, review.plan_id,
                                review.plan_digest, review.registry_id,
                                frozenset({local_confirmation, old_confirmation}), review.revoked)
        renewed_only = type(review)(tip, review.release_id, review.build_id, review.plan_id,
                                    review.plan_digest, review.registry_id,
                                    frozenset({local_confirmation, renewed}), review.revoked)
        all_report_approvals = type(review)(tip, review.release_id, review.build_id,
                                            review.plan_id, review.plan_digest,
                                            review.registry_id,
                                            frozenset({local_confirmation, old_confirmation,
                                                       renewed, unrelated}),
                                            review.revoked)
        old_view = flow.view(old_only)
        renewed_view = flow.view(renewed_only)
        self.assertEqual(old_view['confirmed_frontier'], [1])
        self.assertEqual(renewed_view['confirmed_frontier'], [1])
        self.assertFalse(old_view['history'][1]['eligible'])
        self.assertFalse(renewed_view['history'][1]['eligible'])
        self.assertEqual(old_view['history'][1]['corrections'], 1)
        self.assertEqual(renewed_view['history'][1]['corrections'], 1)
        self.assertEqual(old_view['history'][1]['reported_confirmation'], 'confirmed')
        self.assertEqual(renewed_view['history'][1]['reported_confirmation'], 'confirmed')
        corrected_view = flow.view(all_report_approvals)
        self.assertEqual(corrected_view['confirmed_frontier'], [1])
        self.assertEqual(corrected_view['history'][1]['reported_confirmation'], 'confirmed')
        self.assertEqual([row['eligible'] for row in corrected_view['history']],
                         [True, False, False])

        reopened = Journal(flow.base, 'live')
        self.assertEqual(json.loads(reopened.project(review)), view)
        self.assertEqual(json.loads(reopened.project(all_report_approvals)), corrected_view)
        self.assertEqual(view['history'][1]['corrections'], 1)

    def test_interrupted_reported_after_recovers_exact_suffix_and_review(self):
        # Each prepared after record is exercised with no log bytes, a proper
        # prefix, and the complete line left behind before the final tip write.
        for origin, has_result in (('source_verified', False),
                                   ('estimated', True),
                                   ('measured_elsewhere', True)):
            for suffix in ('empty', 'partial', 'complete'):
                with self.subTest(origin=origin, suffix=suffix):
                    flow = self.new('live')
                    flow.begin()
                    flow.send('decision', decision('report', flow.last))
                    payload = {
                        'outcome': 'reported', 'origin': origin,
                        'reason': None,
                        'basis': flow.j.put_raw(('synthetic:recovery-basis:' + origin).encode()),
                        'result': ({
                            'observed': None if origin == 'estimated' else
                                        {'profile': 'synthetic-private',
                                         'parameters': {'threads': 2}},
                            'readback': (flow.j.put_raw(b'synthetic:recovery-readback')
                                         if origin == 'measured_elsewhere' else None),
                            'resources': {'engine_ns': None, 'occupied_ns': 1_000_000_000,
                                          'operator_ns': None, 'peak_bytes': None,
                                          'energy_uj': None, 'energy_domain': None,
                                          'temperature_mc': None, 'tokens': None},
                        } if has_result else None),
                    }
                    event = flow.event('after', payload)
                    # Record encoding adds the chain fields, so let the journal
                    # prepare it and preserve only the requested byte count.
                    keep = {'empty': 0, 'partial': 19, 'complete': None}[suffix]

                    def interrupted_append(root, blob):
                        prefix = blob if keep is None else blob[:keep]
                        if prefix:
                            with (root / 'events.jsonl').open('ab') as stream:
                                stream.write(prefix)
                                stream.flush()
                        raise OSError('synthetic interrupted reported append')

                    with patch.object(journal_module, '_append_bytes', interrupted_append):
                        with self.assertRaises(OSError):
                            flow.j.append(event)

                    cold = Journal(flow.base, 'live')
                    for read in (cold.verify, cold.records, cold.project):
                        with self.assertRaises(Interrupted):
                            read()
                    original_receipt = json.loads(
                        (flow.path / 'tip.json').read_bytes())['body']['pending']['digest']
                    tip = cold.recover()
                    self.assertEqual(tip, original_receipt)
                    self.assertEqual(cold.append(event), tip)
                    recovered_head = cold.verify()
                    conflict = {**event, 'data': {**payload, 'reason': 'synthetic-conflict'}}
                    with self.assertRaises(Invalid):
                        cold.append(conflict)
                    self.assertEqual(cold.verify(), recovered_head)

                    flow.last = tip
                    flow.n += 1
                    flow.close('stop')
                    review = flow.review()
                    reopened = Journal(flow.base, 'live')
                    self.assertEqual(reopened.verify(), flow.last)
                    view = json.loads(reopened.project(review))
                    row = view['history'][0]
                    self.assertEqual(row['origin'], origin)
                    self.assertEqual(row['outcome'], 'reported')
                    self.assertEqual(row['decision'], 'report')
                    self.assertFalse(row['action_recorded'])
                    self.assertIsNone(row['restoration'])
                    self.assertIsNone(row['authority'])
                    self.assertFalse(row['eligible'])
                    self.assertEqual(view['confirmed_frontier'], [])
                    self.assertEqual(row['occupied_ns'], 1_000_000_000 if has_result else None)
                    self.assertIsNone(row['peak_bytes'])
                    self.assertIsNone(row['vu_per_min_ratio'])
                    self.assertEqual(row['next_decision'], 'stop')
                    self.assertNotIn(b'synthetic-private', reopened.project(review))
                    self.assertNotIn(b'recovery-readback', reopened.project(review))


if __name__ == '__main__':
    unittest.main()
