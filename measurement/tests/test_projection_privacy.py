"""Sanitized projections do not reveal private journal history details."""

import json
from dataclasses import replace
from measurement import Journal
from .support import Synthetic, context, decision, grade, h, treatment


ROW_KEYS = {
    'ordinal', 'stage', 'attempt_ns', 'origin', 'outcome', 'decision',
    'action_recorded', 'authority', 'restoration', 'recovered_abort',
    'next_decision', 'grade', 'corrections', 'reported_confirmation',
    'missing_raw', 'revoked', 'eligible', 'occupied_ns', 'peak_bytes',
    'verified_positive', 'negative_failures', 'samples', 'relative_ppm',
    'vu_per_min_ratio',
}


def make_history(f, variant, count=7):
    for tag in (f'live-proof-{variant}', f'failed-proof-{variant}',
                f'corrected-proof-{variant}'):
        f.j.put_raw(('synthetic:' + tag).encode())
    private_treatment = treatment(threads=2 + variant)
    f.dispatch(request_id=f'private-request-{variant}',
               session_id=f'private-session-{variant}',
               transaction_id=f'private-transaction-{variant}',
               model={'route': f'private-route-{variant}',
                      'revision': h(f'revision-{variant}')})
    result = f.result()
    f.send('after', result)
    f.restore()
    f.send('grade', grade(verified_positive=count, proof=h(f'live-proof-{variant}'),
                          uncertainty={'samples': 5, 'relative_ppm': 1700,
                                       'method': f'live-method-{variant}'}))
    f.confirm()
    f.close('retain')

    # A failed attempt retains measured cost but can never enter the frontier.
    f.dispatch(request_id=f'failed-private-{variant}', requested=private_treatment)
    failed = f.result(occupied_ns=1_000_000_000, peak_bytes=300)
    failed['result']['observed'] = private_treatment
    f.send('after', {**failed, 'outcome': 'failed', 'reason': f'private-reason-{variant}'})
    f.restore()
    old_grade = f.send('grade', grade(proof=h(f'failed-proof-{variant}'), verdict='fail',
                                      verified_positive=0,
                                      uncertainty={'samples': 5, 'relative_ppm': 1700,
                                                   'method': f'private-method-{variant}'}))
    f.close('stop')
    corrected = grade(proof=h(f'corrected-proof-{variant}'), verdict='fail',
                      verified_positive=0,
                      uncertainty={'samples': 5, 'relative_ppm': 1700,
                                   'method': f'corrected-method-{variant}'})
    f.send('correction', {'reason': f'private-correction-{variant}',
                          'supersedes': old_grade, 'grade': corrected})
    f.close('stop')
    return f



class ProjectionPrivacyTests(Synthetic):
    def test_interleaved_rows_keep_intent_ordinals_metrics_and_confirmation_frontier(self):
        f = self.new('live')
        # This earlier attempt remains open while the two later cohorts finish.
        contexts = {
            'open': {**context(),
                     'request_id': 'private-z-open', 'session_id': 'private-z-session',
                     'transaction_id': 'private-z-transaction', 'device_group': 'private-open-group'},
            'first': {**context(),
                      'request_id': 'private-y-first', 'session_id': 'private-y-session',
                      'transaction_id': 'private-y-transaction', 'device_group': 'private-first-group'},
            'second': {**context(),
                       'request_id': 'private-a-second', 'session_id': 'private-a-session',
                       'transaction_id': 'private-a-transaction', 'device_group': 'private-second-group'},
        }
        prior, ticks, numbers = {}, {}, {}

        def append(which, kind, data, **event_fields):
            numbers[which] = numbers.get(which, 0) + 1
            ticks[which] = ticks.get(which, 0) + 1
            event = f.event(kind, data, event_id=f'private-{which}-{numbers[which]}',
                            measurement_id=f'private-measurement-{which}',
                            cause=prior.get(which), clock_id=f'private-clock-{which}',
                            monotonic_ns=ticks[which] * 1_000_000_000, **event_fields)
            receipt = f.j.append(event)
            prior[which] = receipt
            return receipt

        def begin(which):
            append(which, 'before', contexts[which])
            append(which, 'decision', decision('measure_once'))
            append(which, 'authority', {'status': 'granted', 'proof': h('grant')})
            append(which, 'lease', {'lease_id': f'private-lease-{which}',
                                    'target_id': f'private-target-{which}',
                                    'boot_id': f'private-boot-{which}', 'fence': 1,
                                    'proof': h('lease')})
            append(which, 'snapshot', {'entry': h('entry'), 'armed': h('armed')})
            append(which, 'action', {'job_id': f'private-job-{which}', 'binding': h('binding'),
                                     'resolved': contexts[which]['requested']})

        def finish(which, occupied, peak, count):
            result = f.result(occupied_ns=occupied, peak_bytes=peak)
            result['result']['observed'] = contexts[which]['requested']
            append(which, 'after', result)
            append(which, 'restoration', {'status': 'match', 'readback': h('entry'),
                                          'proof': h('restore')})
            grade_receipt = append(which, 'grade', grade(verified_positive=count))
            confirmation = append(which, 'confirmation', {
                'grade': grade_receipt, 'status': 'confirmed', 'long_run': h('long_run'),
                'proof': h('confirm')})
            append(which, 'next_decision', decision('retain'))
            return confirmation

        begin('open')
        begin('first')
        begin('second')
        # Completion and confirmation order differs from the order of first intent.
        second_confirmation = finish('second', 2_000_000_000, 900, 11)
        first_confirmation = finish('first', 5_000_000_000, 400, 5)

        reopened = Journal(f.base, 'live')
        tip = reopened.verify()
        base_review = f.review()
        self.assertEqual([row['ordinal'] for row in json.loads(reopened.project())['history']],
                         [1, 2, 3])
        expected = [(1, 'open', 'dispatched', None, None, None, None),
                    (2, 'first', 'closed', 5_000_000_000, 400, 5, [60, 1]),
                    (3, 'second', 'closed', 2_000_000_000, 900, 11, [330, 1])]
        for ordinal, which, stage, occupied, peak, count, rate in expected:
            review = replace(base_review, confirmations=frozenset())
            row = json.loads(reopened.project(review))['history'][ordinal - 1]
            self.assertEqual((row['ordinal'], row['stage'], row['occupied_ns'],
                              row['peak_bytes'], row['verified_positive'],
                              row['vu_per_min_ratio']),
                             (ordinal, stage, occupied, peak, count, rate))

        for receipt, ordinal in ((first_confirmation, 2), (second_confirmation, 3)):
            review = replace(base_review, confirmations=frozenset([receipt]))
            projection_bytes = reopened.project(review)
            projection = json.loads(projection_bytes)
            self.assertEqual(projection['confirmed_frontier'], [ordinal])
            self.assertTrue(projection['history'][ordinal - 1]['eligible'])
            self.assertFalse(projection['history'][4 - ordinal]['eligible'])
            self.assertNotIn(b'private-', projection_bytes)
            self.assertNotIn(b'private-', reopened.project(review))
            self.assertEqual(reopened.verify(), tip)

        self.assertNotIn(b'private-', reopened.project(base_review))
        self.assertEqual(reopened.verify(), tip)

    def _boundary_history(self, f, variant, boundary):
        """Build one valid attempt stopped at a public lifecycle boundary."""
        private = lambda field: f.j.put_raw(f'private-{field}-{variant}'.encode())
        f.begin(request_id=f'private-request-{variant}',
                session_id=f'private-session-{variant}',
                transaction_id=f'private-transaction-{variant}',
                model={'route': f'private-route-{variant}', 'revision': h(f'rev-{variant}')},
                requested=treatment(threads=variant + 2))
        f.send('decision', {'choice': 'measure_once', 'reason': f'why-{variant}',
                            'inputs': [h(f'input-{variant}')]})
        f.send('authority', {'status': 'granted', 'proof': private('grant')})
        f.send('lease', {'lease_id': f'lease-{variant}', 'target_id': f'target-{variant}',
                         'boot_id': f'boot-{variant}', 'fence': 1,
                         'proof': private('lease')})
        if boundary == 'leased':
            return
        entry = private('snapshot')
        f.send('snapshot', {'entry': entry, 'armed': private('armed')})
        if boundary == 'armed':
            return
        f.send('action', {'job_id': f'job-{variant}', 'binding': private('binding'),
                          'resolved': treatment(threads=variant + 2)})
        if boundary == 'dispatched':
            return
        result = f.result()
        result['result']['readback'] = private('readback')
        result['basis'] = private('basis')
        f.send('after', result)
        if boundary == 'restoration_due':
            return
        failed_readback = private('failed-readback')
        f.send('restoration', {'status': 'mismatch', 'readback': failed_readback,
                               'proof': private('restore')})
        if boundary == 'quarantined':
            return
        f.send('recovery', {'clearance': private('clearance'), 'proof': private('recovery'),
                            'readback': entry})

    def test_open_attempt_boundaries_hide_private_history_byte_for_byte(self):
        expected = {
            'leased': ('leased', False, False),
            'armed': ('armed', False, False),
            'dispatched': ('dispatched', False, False),
            'restoration_due': ('restore_due', False, True),
            'quarantined': ('quarantined', False, True),
            'recovered_abort': ('recovered_abort', True, True),
        }
        for boundary, (stage, recovered, has_cost) in expected.items():
            left, right = self.new('live'), self.new('live')
            self._boundary_history(left, 21, boundary)
            self._boundary_history(right, 87, boundary)
            left.j.verify()
            right.j.verify()
            a = Journal(left.base, 'live').project(left.review())
            b = Journal(right.base, 'live').project(right.review())
            self.assertEqual(a, b, boundary)
            row = json.loads(a)['history'][0]
            self.assertEqual(set(row), ROW_KEYS)
            self.assertEqual((row['stage'], row['recovered_abort']), (stage, recovered))
            self.assertFalse(row['eligible'])
            self.assertEqual(row['restoration'], 'mismatch' if boundary in
                             ('quarantined', 'recovered_abort') else None)
            self.assertEqual(row['occupied_ns'] is not None, has_cost)
            self.assertEqual(row['peak_bytes'] is not None, has_cost)
            self.assertEqual(json.loads(a)['confirmed_frontier'], [])

    def test_interleaved_open_attempt_cannot_hide_completed_review_eligibility(self):
        left, right = self.new('live'), self.new('live')
        for f, variant in ((left, 14), (right, 92)):
            f.complete()
            self._boundary_history(f, variant, 'dispatched')
        self.assertEqual(left.j.project(left.review()), right.j.project(right.review()))
        projection = json.loads(left.j.project(left.review()))
        self.assertEqual([r['ordinal'] for r in projection['history']], [1, 2])
        self.assertTrue(projection['history'][0]['eligible'])
        self.assertFalse(projection['history'][1]['eligible'])
        self.assertEqual(projection['confirmed_frontier'], [1])

    def test_private_histories_have_identical_reopened_projection_bytes(self):
        left = make_history(self.new('live'), 1)
        right = make_history(self.new('live'), 9)
        left.j.verify()
        right.j.verify()
        left_review, right_review = left.review(), right.review()
        left_bytes = Journal(left.base, 'live').project(left_review)
        right_bytes = Journal(right.base, 'live').project(right_review)
        self.assertEqual(left_bytes, right_bytes)

        projection = json.loads(left_bytes)
        self.assertEqual(projection['confirmed_frontier'], [1])
        self.assertEqual([row['ordinal'] for row in projection['history']], [1, 2])
        for row in projection['history']:
            self.assertEqual(set(row), ROW_KEYS)
            self.assertTrue(all(value is None or type(value) in (str, int, bool, list)
                                for value in row.values()))
        failed = projection['history'][1]
        self.assertEqual(failed['outcome'], 'failed')
        self.assertEqual(failed['occupied_ns'], 1_000_000_000)
        self.assertEqual(failed['vu_per_min_ratio'], [0, 1])
        self.assertEqual(failed['corrections'], 1)

    def test_public_count_change_changes_derived_rate(self):
        first = make_history(self.new('live'), 3, count=7)
        second = make_history(self.new('live'), 3, count=8)
        a = json.loads(Journal(first.base, 'live').project(first.review()))
        b = json.loads(Journal(second.base, 'live').project(second.review()))
        self.assertEqual(a['history'][0]['vu_per_min_ratio'], [210, 1])
        self.assertEqual(b['history'][0]['vu_per_min_ratio'], [240, 1])
        self.assertNotEqual(a, b)

    def test_single_public_resource_observation_changes_projected_cost(self):
        first, second = self.new('live'), self.new('live')
        first.complete(result=first.result(occupied_ns=2_000_000_000))
        second.complete(result=second.result(occupied_ns=3_000_000_000))
        a_bytes = Journal(first.base, 'live').project(first.review())
        b_bytes = Journal(second.base, 'live').project(second.review())
        a, b = json.loads(a_bytes)['history'][0], json.loads(b_bytes)['history'][0]
        self.assertEqual(a['occupied_ns'], 2_000_000_000)
        self.assertEqual(b['occupied_ns'], 3_000_000_000)
        self.assertEqual(a['vu_per_min_ratio'], [210, 1])
        self.assertEqual(b['vu_per_min_ratio'], [140, 1])
        self.assertEqual({key for key in a if a[key] != b[key]},
                         {'occupied_ns', 'vu_per_min_ratio'})
        self.assertNotEqual(a_bytes, b_bytes)

    def test_private_resource_accounting_and_uncertainty_method_keep_projection_bytes(self):
        # Both journals keep equal occupied_ns, peak_bytes, grades and review eligibility,
        # while varying valid engine_ns, operator_ns (within the 5s budget) and uncertainty method.
        variants = (
            (100, 200, 'private-method-alpha'),
            (1_500_000_000, 4_000_000_000, 'private-method-beta'),
        )
        flows = []
        for engine_ns, operator_ns, method in variants:
            f = self.new('live')
            f.complete(
                result=f.result(engine_ns=engine_ns, operator_ns=operator_ns,
                                occupied_ns=2_000_000_000, peak_bytes=400),
                grading=grade(verified_positive=8,
                              uncertainty={'samples': 5, 'relative_ppm': 1700,
                                           'method': method}),
            )
            f.j.verify()
            flows.append(f)

        left, right = flows
        left_review, right_review = left.review(), right.review()

        left_no_review = left.j.project(None)
        right_no_review = right.j.project(None)
        left_reviewed = left.j.project(left_review)
        right_reviewed = right.j.project(right_review)

        reopened_left = Journal(left.base, 'live')
        reopened_right = Journal(right.base, 'live')
        self.assertEqual(reopened_left.verify(), left_review.tip)
        self.assertEqual(reopened_right.verify(), right_review.tip)

        reopened_left_no_review = reopened_left.project(None)
        reopened_right_no_review = reopened_right.project(None)
        reopened_left_reviewed = reopened_left.project(left_review)
        reopened_right_reviewed = reopened_right.project(right_review)

        self.assertEqual(left_no_review, right_no_review)
        self.assertEqual(left_no_review, reopened_left_no_review)
        self.assertEqual(right_no_review, reopened_right_no_review)

        self.assertEqual(left_reviewed, right_reviewed)
        self.assertEqual(left_reviewed, reopened_left_reviewed)
        self.assertEqual(right_reviewed, reopened_right_reviewed)

        self.assertNotIn(b'private-method-', reopened_left_no_review)
        self.assertNotIn(b'private-method-', reopened_left_reviewed)

        without_review = json.loads(reopened_left_no_review)
        with_review = json.loads(reopened_left_reviewed)
        self.assertEqual(without_review['confirmed_frontier'], [])
        self.assertFalse(without_review['history'][0]['eligible'])
        self.assertEqual(with_review['confirmed_frontier'], [1])
        self.assertTrue(with_review['history'][0]['eligible'])
        for doc in (without_review, with_review):
            row = doc['history'][0]
            self.assertEqual(set(row), ROW_KEYS)
            self.assertEqual((row['occupied_ns'], row['peak_bytes'],
                              row['verified_positive'], row['samples'],
                              row['relative_ppm'], row['vu_per_min_ratio']),
                             (2_000_000_000, 400, 8, 5, 1700, [240, 1]))

    def test_missing_required_resource_reading_drops_preferred_point_from_frontier(self):
        def build(first_overrides):
            f = self.new('live')
            # Preferred attempt: faster rate (240 vu/min) and lower peak (400 bytes).
            f.complete(
                result=f.result(**{'occupied_ns': 2_000_000_000, 'peak_bytes': 400,
                                   **first_overrides}),
                grading=grade(verified_positive=8),
            )
            # Second eligible attempt: dominated by the first in the baseline (120 vu/min, 600 bytes).
            f.complete(
                result=f.result(occupied_ns=4_000_000_000, peak_bytes=600),
                grading=grade(verified_positive=8),
            )
            tip = f.j.verify()
            reopened = Journal(f.base, 'live')
            self.assertEqual(reopened.verify(), tip)
            return json.loads(reopened.project(f.review()))

        baseline = build({})
        self.assertEqual(baseline['confirmed_frontier'], [1])
        self.assertEqual([row['eligible'] for row in baseline['history']], [True, True])
        self.assertEqual(baseline['history'][0]['vu_per_min_ratio'], [240, 1])
        self.assertEqual(baseline['history'][1]['vu_per_min_ratio'], [120, 1])

        cases = (
            ('engine_ns', {'eligible'}),
            ('operator_ns', {'eligible'}),
            ('peak_bytes', {'eligible', 'peak_bytes'}),
        )
        for field, changed_keys in cases:
            with self.subTest(field=field):
                projected = build({field: None})
                self.assertEqual(projected['confirmed_frontier'], [2])
                self.assertEqual([row['eligible'] for row in projected['history']], [False, True])
                self.assertEqual(projected['history'][1], baseline['history'][1])
                base_row, cur_row = baseline['history'][0], projected['history'][0]
                self.assertEqual({key for key in base_row if base_row[key] != cur_row[key]},
                                 changed_keys)
                self.assertEqual(cur_row['occupied_ns'], base_row['occupied_ns'])
                self.assertEqual(cur_row['vu_per_min_ratio'], base_row['vu_per_min_ratio'])
                if field == 'peak_bytes':
                    self.assertIsNone(cur_row['peak_bytes'])
                else:
                    self.assertEqual(cur_row['peak_bytes'], base_row['peak_bytes'])
