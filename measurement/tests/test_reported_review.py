"""Reported evidence can be reviewed without becoming local frontier evidence."""
from fractions import Fraction
import json
import unittest

from measurement import Journal, Invalid
from measurement.tests.support import Synthetic, context, decision, grade, h


class ReportedReviewTests(Synthetic):
    def confirm_new(self, flow):
        before = set(flow.confirmations)
        flow.confirm('confirmed')
        added = flow.confirmations - before
        self.assertEqual(len(added), 1)
        return next(iter(added))

    def report(self, flow, origin, *, result=True, basis=None, occupied_ns=1_000_000_000,
               peak_bytes=50, before_overrides=None, after_overrides=None):
        if before_overrides:
            flow.arm += 1
            flow.last = None
            flow.hashes = {}
            flow.send('before', context(), **before_overrides)
        else:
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
                        'resources': {'engine_ns': 123, 'occupied_ns': occupied_ns,
                                      'operator_ns': 456, 'peak_bytes': peak_bytes,
                                      'energy_uj': 987654, 'energy_domain': 'synthetic',
                                      'temperature_mc': 42000, 'tokens': 999}}
                       if result else None),
        }
        flow.send('after', payload, **(after_overrides or {}))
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

    def test_report_duration_is_distinct_from_source_occupation_and_clock_domain(self):
        flow = self.new('live')
        flow.complete()

        epoch_a = 'synthetic-epoch-a'
        epoch_b = 'synthetic-epoch-b'
        epoch_a_ns = 10_000_000_000
        basis_digests = []
        basis_markers = []
        expected = []

        # (mode, before_clock, after_clock, delta_or_after_ns, before_utc, after_utc, expected_attempt_ns)
        modes = (
            ('same_clock', epoch_a, epoch_a, 250_000_000,
             '2026-01-01T00:00:10.000000Z', '2026-01-01T00:00:10.250000Z', 250_000_000),
            ('different_epoch', epoch_a, epoch_b, 1_000_000,
             '2026-01-01T00:00:10.000000Z', '2026-01-01T00:00:11.000000Z', None),
            ('backward_utc', epoch_a, epoch_a, 400_000_000,
             '2026-01-01T00:01:00.000000Z', '2026-01-01T00:00:30.000000Z', 400_000_000),
        )
        origins = ('estimated', 'source_verified', 'measured_elsewhere')

        for m_idx, (mode, b_clock, a_clock, delta_or_after, b_utc, a_utc, exp_attempt) in enumerate(modes):
            for o_idx, origin in enumerate(origins):
                start_ns = epoch_a_ns
                if a_clock == b_clock:
                    after_ns = start_ns + delta_or_after
                    epoch_a_ns = after_ns + 1_000_000
                else:
                    after_ns = delta_or_after
                    epoch_a_ns = start_ns + 1_000_000

                # Source-declared occupied time exceeds both the local interval and the local budget.
                occupied_ns = 12_000_000_000 + (m_idx * 3 + o_idx) * 1_000_000_000
                peak_bytes = 2048 + (m_idx * 3 + o_idx) * 256
                count = 11 + m_idx * 3 + o_idx
                marker = f'synthetic-basis-secret-{mode}-{origin}'
                basis = flow.j.put_raw(marker.encode())
                basis_digests.append(basis)
                basis_markers.append(marker)

                self.report(
                    flow, origin, basis=basis, occupied_ns=occupied_ns, peak_bytes=peak_bytes,
                    before_overrides={'clock_id': b_clock, 'monotonic_ns': start_ns, 'utc': b_utc},
                    after_overrides={'clock_id': a_clock, 'monotonic_ns': after_ns, 'utc': a_utc},
                )
                flow.send('grade', grade(verified_positive=count))
                self.confirm_new(flow)
                flow.close('retain')

                rate = Fraction(60_000_000_000 * count, occupied_ns)
                expected.append({
                    'origin': origin,
                    'attempt_ns': exp_attempt,
                    'occupied_ns': occupied_ns,
                    'peak_bytes': peak_bytes,
                    'verified_positive': count,
                    'vu_per_min_ratio': [rate.numerator, rate.denominator],
                })

        # Source-only report with no numbers cannot be graded and carries null costs/rates.
        source_only_marker = 'synthetic-basis-secret-source-only'
        source_only_basis = flow.j.put_raw(source_only_marker.encode())
        basis_digests.append(source_only_basis)
        basis_markers.append(source_only_marker)
        so_start_ns = epoch_a_ns
        so_after_ns = so_start_ns + 150_000_000
        self.report(
            flow, 'source_verified', result=False, basis=source_only_basis,
            before_overrides={'clock_id': epoch_a, 'monotonic_ns': so_start_ns,
                              'utc': '2026-01-01T00:02:00.000000Z'},
            after_overrides={'clock_id': epoch_a, 'monotonic_ns': so_after_ns,
                             'utc': '2026-01-01T00:02:00.150000Z'},
        )
        with self.assertRaises(Invalid):
            flow.send('grade', grade())
        flow.close('stop')

        tip = flow.j.verify()
        event_bytes = (flow.path / 'events.jsonl').read_bytes()
        review = flow.review()
        self.assertEqual(review.tip, tip)
        view = flow.view(review)

        self.assertEqual(view['confirmed_frontier'], [1])
        rows = view['history']
        self.assertEqual(len(rows), 1 + len(expected) + 1)
        self.assertTrue(rows[0]['eligible'])
        self.assertEqual(rows[0]['origin'], 'measured_here')

        for row, exp in zip(rows[1:-1], expected):
            self.assertEqual(row['origin'], exp['origin'])
            self.assertEqual(row['outcome'], 'reported')
            self.assertEqual(row['attempt_ns'], exp['attempt_ns'])
            self.assertEqual(row['occupied_ns'], exp['occupied_ns'])
            self.assertEqual(row['peak_bytes'], exp['peak_bytes'])
            self.assertEqual(row['verified_positive'], exp['verified_positive'])
            self.assertEqual(row['vu_per_min_ratio'], exp['vu_per_min_ratio'])
            self.assertEqual(row['reported_confirmation'], 'confirmed')
            self.assertFalse(row['eligible'])
            self.assertFalse(row['action_recorded'])

        source_only_row = rows[-1]
        self.assertEqual(source_only_row['origin'], 'source_verified')
        self.assertEqual(source_only_row['outcome'], 'reported')
        self.assertEqual(source_only_row['attempt_ns'], 150_000_000)
        self.assertIsNone(source_only_row['occupied_ns'])
        self.assertIsNone(source_only_row['peak_bytes'])
        self.assertIsNone(source_only_row['verified_positive'])
        self.assertIsNone(source_only_row['vu_per_min_ratio'])
        self.assertIsNone(source_only_row['grade'])
        self.assertFalse(source_only_row['eligible'])
        self.assertFalse(source_only_row['action_recorded'])

        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(tip), tip)
        serialized = reopened.project(review)
        self.assertEqual(json.loads(serialized), view)
        self.assertEqual((flow.path / 'events.jsonl').read_bytes(), event_bytes)

        for secret in ('synthetic-clock', epoch_a, epoch_b, *basis_markers, *basis_digests):
            self.assertNotIn(secret.encode(), serialized)

    def test_dispatched_local_result_rejects_epoch_crossing_and_overlong_occupation_atomically(self):
        flow = self.new('live')
        flow.dispatch()

        events_before = (flow.path / 'events.jsonl').read_bytes()
        tip_before_bytes = (flow.path / 'tip.json').read_bytes()
        tip_before = flow.j.verify()
        records_before = flow.j.records()
        files_before = sorted(p.name for p in flow.path.iterdir())
        raw_before = sorted(p.name for p in (flow.path / 'raw').iterdir())

        # Crossing monotonic epochs on a dispatched local result must fail atomically.
        with self.assertRaisesRegex(Invalid, 'cannot time across clock domains'):
            flow.send('after', flow.result(occupied_ns=2_000_000_000),
                      clock_id='synthetic-epoch-other', monotonic_ns=500_000_000)

        self.assertEqual((flow.path / 'events.jsonl').read_bytes(), events_before)
        self.assertEqual((flow.path / 'tip.json').read_bytes(), tip_before_bytes)
        self.assertEqual(flow.j.verify(tip_before), tip_before)
        self.assertEqual(flow.j.records(), records_before)
        self.assertEqual(sorted(p.name for p in flow.path.iterdir()), files_before)
        self.assertEqual(sorted(p.name for p in (flow.path / 'raw').iterdir()), raw_before)

        # Occupied time exceeding the measured local interval must also fail atomically.
        start_ns = records_before[0]['event']['monotonic_ns']
        after_ns = (flow.n + 1) * 1_000_000_000
        elapsed_ns = after_ns - start_ns
        with self.assertRaisesRegex(Invalid, 'occupied exceeds attempt interval'):
            flow.send('after', flow.result(occupied_ns=elapsed_ns + 1),
                      clock_id='synthetic-clock', monotonic_ns=after_ns)

        self.assertEqual((flow.path / 'events.jsonl').read_bytes(), events_before)
        self.assertEqual((flow.path / 'tip.json').read_bytes(), tip_before_bytes)
        self.assertEqual(flow.j.verify(tip_before), tip_before)
        self.assertEqual(flow.j.records(), records_before)
        self.assertEqual(sorted(p.name for p in flow.path.iterdir()), files_before)
        self.assertEqual(sorted(p.name for p in (flow.path / 'raw').iterdir()), raw_before)

        # The refused appends leave the dispatched attempt usable for a valid completion.
        flow.send('after', flow.result(occupied_ns=2_000_000_000),
                  clock_id='synthetic-clock', monotonic_ns=after_ns)
        flow.restore()
        flow.send('grade', grade())
        flow.confirm()
        flow.close('retain')

        review = flow.review()
        view = flow.view(review)
        self.assertEqual(view['confirmed_frontier'], [1])
        self.assertEqual(view['history'][0]['attempt_ns'], elapsed_ns)
        self.assertEqual(view['history'][0]['occupied_ns'], 2_000_000_000)
        self.assertTrue(view['history'][0]['eligible'])


if __name__ == '__main__':
    unittest.main()
