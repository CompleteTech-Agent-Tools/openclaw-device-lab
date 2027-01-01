"""Synthetic schema, lifecycle, grading and export acceptance cases."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from math import gcd
import re

from measurement import IntegrityError, Invalid, Journal, Review, VERSION, canonical, digest, validate
from measurement.projection import render
from measurement.replay import History
from measurement.schema import ORIGINS, PAYLOADS, raw_refs
from .support import Synthetic, context, decision, empty, grade, h, treatment
from .test_durability import _REBUILD_REVIEWED


class ContractTests(Synthetic):
    def test_p15_nested_collection_and_scalar_boundaries(self):
        f = self.new()

        def sized_map(size, prefix, value):
            return {f'{prefix}{index}': value(index) for index in range(size)}

        # Each collection gets its own minimum and maximum. Keep the event well
        # below MAX_EVENT so failures identify the collection rule.
        for size in (1, 128):
            data = context()
            data['seeds'] = sized_map(size, 's', lambda index: index)
            data['inputs'] = sized_map(size, 'i', lambda index: h(f'input-{index}'))
            data['requested'] = {'profile': 'p', 'parameters':
                                 sized_map(size, 'p', lambda index: index)}
            validate(f.event('before', data))
        for field, value in (
                ('seeds', {}), ('seeds', sized_map(129, 's', lambda index: index)),
                ('inputs', {}), ('inputs', sized_map(129, 'i', lambda index: h(f'i-{index}'))),
                ('requested', {'profile': 'p', 'parameters': {}}),
                ('requested', {'profile': 'p', 'parameters':
                               sized_map(129, 'p', lambda index: index)})):
            data = context()
            data[field] = value
            with self.subTest(field=field, size=len(value) if field != 'requested'
                              else len(value['parameters'])), self.assertRaises(Invalid):
                validate(f.event('before', data))

        # Decision lineage is intentionally different: an empty digest list is
        # valid, as is the 128 item ceiling.
        for count in (0, 128):
            validate(f.event('decision', decision('measure_once', *([h(f'd-{i}')
                                                                     for i in range(count)]))))
        with self.assertRaises(Invalid):
            validate(f.event('decision', decision('measure_once', *([h(f'd-{i}')
                                                                     for i in range(129)]))))

        # IDs accept 128 characters and reject 129. A setting may be either an
        # integer in the signed 64-bit range or an ID string.
        data = context()
        data['request_id'] = 'r' * 128
        data['requested'] = {'profile': 'p' * 128,
                             'parameters': {'low': -(2**63), 'high': 2**63 - 1,
                                            'numeric_text': '123'}}
        validate(f.event('before', data, event_id='e' * 128,
                         measurement_id='m' * 128, producer='p' * 128,
                         clock_id='c' * 128))
        for data_change, event_change in (
                ({'request_id': 'r' * 129}, {}),
                ({'requested': {'profile': 'p' * 129, 'parameters': {'x': 1}}}, {}),
                ({'requested': {'profile': 'p', 'parameters': {'x': -(2**63) - 1}}}, {}),
                ({'requested': {'profile': 'p', 'parameters': {'x': 2**63}}}, {}),
                ({}, {'event_id': 'e' * 129}),):
            invalid_data = {**context(), **data_change}
            with self.assertRaises(Invalid):
                validate(f.event('before', invalid_data, **event_change))

        f.begin()
        original_head, original_records = f.j.verify(), f.j.records()
        invalid = f.event('decision', decision('measure_once', *([h(f'x-{i}')
                                                                   for i in range(129)])),
                          event_id='too-many-inputs')
        with self.assertRaises(Invalid):
            f.j.append(invalid)
        self.assertEqual(f.j.verify(), original_head)
        self.assertEqual(f.j.records(), original_records)

        private_keys = {'private-seed-key', 'private-input-key', 'private-setting-key'}
        private_values = {h('private-input-value'), 'private-setting-value'}
        accepted = f.event('decision', decision('measure_once', *([h(f'ok-{i}')
                                                                   for i in range(128)])),
                           event_id='valid-boundary-decision')
        f.j.append(accepted)
        reopened = Journal(f.base, f.realm)
        self.assertEqual(reopened.verify(), f.j.verify())
        self.assertEqual(len(reopened.records()), len(original_records) + 1)

        # A normal event carrying distinct private map content is excluded from
        # the sanitized view, including the map keys and arbitrary setting text.
        private_before = context()
        private_before['seeds'] = {'private-seed-key': 1}
        private_before['inputs'] = {'private-input-key': h('private-input-value')}
        private_before['requested'] = {'profile': 'private-profile',
                                       'parameters': {'private-setting-key':
                                                      'private-setting-value'}}
        g = self.new()
        g.begin(**private_before)
        projected = g.j.project().decode('ascii')
        for private in private_keys | private_values | {'private-profile'}:
            self.assertNotIn(private, projected)

    def test_closed_schema_and_pre_release_build(self):
        f = self.new()
        before = f.event('before', context())
        validate(before)
        for change in ({'schema': 'lab/experiment/2.0.0'}, {'extra': 'grant'},
                       {'utc': '2026-02-30T00:00:00Z'}, {'utc': '2026-01-01T00:00:00+02:00'},
                       {'clock_id': ''}, {'monotonic_ns': True}, {'monotonic_ns': -1},
                       {'monotonic_ns': 1.0}, {'monotonic_ns': 2**64}):
            with self.subTest(fields=list(change)), self.assertRaises(Invalid):
                f.j.append({**before, **change})
        for change in ({'inputs': {}}, {'registry_id': 'z' * 64}, {'seeds': {'a': False}},
                       {'budget': {'memory_mb': 1}}, {'build_id': h('release')},
                       {'requested': {**treatment(), 'authority': 'granted'}}):
            with self.subTest(fields=list(change)), self.assertRaises(Invalid):
                f.j.append({**before, 'data': {**context(), **change}})
        self.assertEqual(f.j.records(), ())
        f.begin(release_id=None)
        self.assertEqual(f.j.records()[0]['event']['data']['build_id'], h('candidate'))

    def test_each_context_binding_required(self):
        # Validation reads only the event, not the journal's raw proof objects.
        f = self.new(seed_proofs=False)
        for field in context():
            data = context()
            del data[field]
            with self.subTest(field=field), self.assertRaises(Invalid):
                validate(f.event('before', data))

    def test_decision_is_one_type_and_cannot_grant(self):
        f = self.new()
        f.begin()
        for invalid in ({'choice': 'measure_once', 'rationale': 'test'},
                        {'outcome': 'reject', 'reason': 'test'}, decision('retain'),
                        {**decision('measure_once'), 'grant': True}):
            with self.assertRaises(Invalid):
                f.send('decision', invalid)
        f.send('decision', decision('measure_once'))
        with self.assertRaises(Invalid):
            f.lease()
        with self.assertRaises(Invalid):
            f.send('authority', {'status': 'granted', 'proof': h('grant')},
                   producer='synthetic-controller')
        with self.assertRaises(Invalid):
            f.send('authority', {'status': 'granted', 'proof': h('absent')})
        with self.assertRaises(Invalid):
            f.action()
        self.assertFalse(f.row()['action_recorded'])

    def test_authority_producer_cannot_record_action(self):
        f = self.new()
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('authority', {'status': 'granted', 'proof': h('grant')},
               producer='synthetic-issuer')
        f.lease()
        f.arm_snapshot()
        armed = f.j.verify()
        action = {'job_id': 'j1', 'binding': h('binding'), 'resolved': treatment()}
        with self.assertRaises(Invalid):
            f.send('action', action, producer='synthetic-issuer')
        self.assertEqual(f.j.verify(), armed)
        self.assertFalse(f.row()['action_recorded'])
        f.send('action', action)  # Same event and job IDs, independent worker.
        self.assertTrue(f.row()['action_recorded'])

    def test_rejected_transitions_leave_reused_history_unchanged(self):
        f = self.new()
        f.complete()
        first = f.j.records()
        prior = {r['event']['kind']: r['event'] for r in first}
        f.complete()
        history = History(f.realm)
        clean = History(f.realm)

        def compare(tip):
            self.assertEqual(list(history.by_id.items()), list(clean.by_id.items()))
            self.assertEqual(history.jobs, clean.jobs)
            self.assertEqual(history.leases, clean.leases)
            self.assertEqual(history.fences, clean.fences)
            self.assertEqual(history.revoked_proofs, clean.revoked_proofs)
            self.assertEqual(list(history.attempts), list(clean.attempts))
            for mid, attempt in history.attempts.items():
                self.assertEqual(vars(attempt), vars(clean.attempts[mid]))
            self.assertEqual(render(history, tip, set(), None), render(clean, tip, set(), None))

        def reject(event, reason):
            with self.assertRaisesRegex(Invalid, reason):
                history.add({'event': event, 'digest': digest(event)})
            compare(tip)

        for record in first:
            history.add(record)
            clean.add(deepcopy(record))
        tip = first[-1]['digest']
        reject(prior['before'], 'duplicate event')

        # Retry each rejected transition on the same History with the original IDs.
        for record in f.j.records()[len(first):]:
            event = record['event']
            kind, data = event['kind'], event['data']
            if kind == 'before':
                old_mid = prior[kind]['measurement_id']
                reject(dict(event, measurement_id=old_mid), 'duplicate intent')
                reject(dict(event, producer='synthetic-other'), 'wrong controller')
            elif kind == 'lease':
                old = prior[kind]['data']
                for key in ('lease_id', 'fence'):
                    reused = {**data, key: old[key]}
                    reject(dict(event, data=reused), 'lease or fence reuse')
                reject(dict(event, cause=first[-1]['digest']), 'stale or unrelated cause')
            elif kind == 'action':
                old_job = prior[kind]['data']['job_id']
                reject(dict(event, data=dict(data, job_id=old_job)), 'duplicate job')
                issuer = clean.attempts[event['measurement_id']].producers['authority']
                reject(dict(event, producer=issuer), 'distinct producers')
            elif kind == 'after':
                reject(dict(event, data=f.result(occupied_ns=7_000_000_000)),
                       'occupied exceeds attempt interval')
            history.add(record)
            clean.add(deepcopy(record))
            tip = record['digest']
            compare(tip)
        self.assertEqual(render(history, tip, set(), None), f.j.project())

    def test_producer_boundaries_preserve_prefix_and_replay_stage(self):
        # Each rejected append uses the exact event identity and cause again
        # with an independent producer. Public reads remain usable throughout.
        def reject_then_accept(f, kind, data, producers, expected_stage,
                               accepted_producer='synthetic-independent-witness'):
            for producer in producers:
                tip = f.j.verify()
                records = f.j.records()
                projection = f.j.project()
                event = f.event(kind, data, producer=producer)
                with self.assertRaises(Invalid):
                    f.j.append(event)
                self.assertEqual(f.j.verify(), tip)
                self.assertEqual(f.j.records(), records)
                self.assertEqual(f.j.project(), projection)
                self.assertEqual(f.row()['stage'], expected_stage)
            digest = f.send(kind, data, producer=accepted_producer)
            reopened = Journal(f.base, f.realm)
            self.assertEqual(reopened.verify(), digest)
            self.assertEqual(json.loads(reopened.project())['history'][-1]['stage'],
                             {'restoration': 'assess', 'recovery': 'recovered_abort',
                              'grade': 'graded', 'correction': 'graded',
                              'revoke': expected_stage,
                              'decision': 'decided'}[kind])
            f.j = reopened
            f.last = digest

        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        reject_then_accept(f, 'restoration', {'status': 'match', 'readback': h('entry'),
                                               'proof': h('restore')},
                           ('synthetic-controller', 'synthetic-worker'), 'restore_due')
        f.close('reject')

        # A second attempt reaches recovery only after a valid quarantine event.
        f.begin()
        f.request()
        f.lease()
        f.arm_snapshot()
        f.action()
        f.send('after', f.result())
        f.restore('mismatch')
        reject_then_accept(f, 'recovery', {'clearance': h('clearance'),
                                           'readback': h('entry'), 'proof': h('restore')},
                           ('synthetic-controller', 'synthetic-worker'), 'quarantined')
        f.close('reject')
        self.assertEqual(f.row()['stage'], 'closed')
        self.assertTrue(f.row()['recovered_abort'])

        # Initial and replacement graders are independent of both controller
        # and recorded action producer, and replacement grading remains sticky.
        g = self.new('live')
        g.dispatch()
        g.send('after', g.result())
        g.restore()
        reject_then_accept(g, 'grade', grade(),
                           ('synthetic-controller', 'synthetic-worker'), 'assess')
        old_grade = g.last
        replacement = {'reason': 'regrade', 'supersedes': old_grade,
                       'grade': grade(proof=h('corrected'))}
        reject_then_accept(g, 'correction', replacement,
                           ('synthetic-controller', 'synthetic-worker'), 'graded')

        # Revoke is also independent after dispatch; replay retains it after
        # reopening and blocks subsequent physical-action records.
        r = self.new('live')
        r.dispatch()
        reject_then_accept(r, 'revoke', {'reason': 'withdrawn', 'proof': h('revoked')},
                           ('synthetic-controller', 'synthetic-worker'), 'dispatched')
        revoked_tip = r.j.verify()
        with self.assertRaises(Invalid):
            r.action(job_id='another-job')
        self.assertEqual(r.j.verify(), revoked_tip)
        self.assertTrue(r.row()['revoked'])

        # Controller-owned decisions reject a different producer without
        # changing the prefix; the controller's event then records normally.
        c = self.new()
        c.begin()
        reject_then_accept(c, 'decision', decision('measure_once'),
                           ('synthetic-worker', 'synthetic-witness'), 'intent',
                           accepted_producer='synthetic-controller')

    def test_cause_idempotence_and_immutable_ids(self):
        f = self.new()
        first = f.begin()
        event = f.j.records()[0]['event']
        f.request()
        self.assertEqual(f.j.append(event), first)
        self.assertEqual(len(f.j.records()), 3)
        with self.assertRaises(Invalid):
            f.j.append({**event, 'utc': '2026-01-01T00:00:00Z'})
        with self.assertRaises(Invalid):
            f.send('after', empty(), cause=first)
        with self.assertRaises(Invalid):
            f.send('before', context(), cause=None)
        with self.assertRaises(Invalid):
            f.send('after', empty(), measurement_id='other')
        self.assertEqual(f.j.verify(), f.last)

    def test_interleaved_attempts_keep_global_and_causal_predecessors_separate(self):
        f = self.new('live')
        clocks = {'a': 'synthetic-clock-a', 'b': 'synthetic-clock-b'}
        previous, ticks, ids = {'a': None, 'b': None}, {'a': 0, 'b': 0}, {'a': 0, 'b': 0}
        receipts = {}

        def snapshot():
            records = f.j.records()
            histories = {
                which: tuple(record for record in records
                             if record['event']['measurement_id'] == f'm-{which}')
                for which in ('a', 'b')
            }
            return f.j.verify(), records, histories

        def append(which, kind, data):
            ticks[which] += 1
            ids[which] += 1
            event = f.event(kind, data, event_id=f'{which}-{ids[which]}',
                            measurement_id=f'm-{which}', cause=previous[which],
                            clock_id=clocks[which], monotonic_ns=ticks[which] * 1_000_000_000)
            result = f.j.append(event)
            previous[which] = result
            receipts[event['event_id']] = result
            return event, result

        contexts = {
            'a': {**context(), 'request_id': 'request-a', 'device_group': 'group-a'},
            'b': {**context(), 'request_id': 'request-b', 'device_group': 'group-b'},
        }
        first_a, a_before = append('a', 'before', contexts['a'])
        _, b_before = append('b', 'before', contexts['b'])

        before_rejection = snapshot()
        with self.assertRaises(Invalid):
            f.j.append(f.event('decision', decision('measure_once'), event_id='a-wrong-cause',
                               measurement_id='m-a', cause=b_before, clock_id=clocks['a'],
                               monotonic_ns=2_000_000_000))
        self.assertEqual(snapshot(), before_rejection)
        event_a, _ = append('a', 'decision', decision('measure_once', a_before))
        event_b, _ = append('b', 'decision', decision('measure_once', b_before))
        self.assertEqual((event_a['cause'], event_b['cause']), (a_before, b_before))

        stale = f.event('authority', {'status': 'granted', 'proof': h('grant')},
                        event_id='a-stale', measurement_id='m-a', cause=a_before,
                        clock_id=clocks['a'], monotonic_ns=3_000_000_000)
        before_rejection = snapshot()
        with self.assertRaises(Invalid):
            f.j.append(stale)
        self.assertEqual(snapshot(), before_rejection)

        # An exact retry still returns the original receipt after unrelated appends.
        retry_receipt = f.j.append(first_a)
        self.assertEqual(retry_receipt, a_before)
        receipts[first_a['event_id']] = retry_receipt
        self.assertEqual(f.j.verify(), before_rejection[0])

        append('a', 'authority', {'status': 'granted', 'proof': h('grant')})
        append('b', 'authority', {'status': 'granted', 'proof': h('grant')})
        for which, target, fence in (('a', 'target-a', 1), ('b', 'target-b', 2)):
            append(which, 'lease', {'lease_id': f'lease-{which}', 'target_id': target,
                                    'boot_id': f'boot-{which}', 'fence': fence,
                                    'proof': h('lease')})
        for which in ('a', 'b'):
            append(which, 'snapshot', {'entry': h('entry'), 'armed': h('armed')})
            append(which, 'action', {'job_id': f'job-{which}', 'binding': h('binding'),
                                     'resolved': treatment()})
        for which in ('b', 'a'):
            append(which, 'after', f.result())
            append(which, 'restoration', {'status': 'match', 'readback': h('entry'),
                                          'proof': h('restore')})
            append(which, 'next_decision', decision('stop'))

        reopened = Journal(f.base, f.realm)
        records = reopened.records()
        self.assertEqual([r['event']['measurement_id'] for r in records[:2]], ['m-a', 'm-b'])
        self.assertEqual([r['previous'] for r in records[1:]], [r['digest'] for r in records[:-1]])
        self.assertEqual({r['event']['event_id']: r['digest'] for r in records}, receipts)
        for which in ('a', 'b'):
            own = [r for r in records if r['event']['measurement_id'] == f'm-{which}']
            self.assertEqual([r['event']['cause'] for r in own[1:]],
                             [r['digest'] for r in own[:-1]])
        projection = json.loads(reopened.project())['history']
        self.assertEqual([row['ordinal'] for row in projection], [1, 2])
        self.assertEqual([row['attempt_ns'] for row in projection], [6_000_000_000, 6_000_000_000])

    def test_no_run_and_denial_have_no_numbers(self):
        for status, outcome in (('denied', 'denied'), ('missing', 'no_run'), (None, 'no_run')):
            f = self.new()
            f.begin()
            if status:
                f.request(status)
            else:
                f.send('decision', decision('abstain'))
            with self.assertRaises(Invalid):
                f.lease()
            with self.assertRaises(Invalid):
                f.send('after', {**f.result(), 'outcome': outcome, 'reason': 'test'})
            f.send('after', empty(outcome))
            with self.assertRaises(Invalid):
                f.send('grade', grade())
            f.close()
            row = f.row()
            self.assertEqual((row['outcome'], row['stage']), (outcome, 'closed'))
            for key in ('occupied_ns', 'peak_bytes', 'verified_positive', 'vu_per_min_ratio',
                        'grade', 'restoration'):
                self.assertIsNone(row[key])
            self.assertFalse(row['action_recorded'])

    def test_origin_variants_and_root_separation(self):
        f = self.new()
        observed = {'unknown'}
        for origin in ('estimated', 'source_verified', 'measured_elsewhere'):
            f.begin()
            f.send('decision', decision('report'))
            d = {**f.result(), 'outcome': 'reported', 'origin': origin}
            with self.assertRaises(Invalid):
                f.send('after', {**d, 'basis': None})
            if origin == 'estimated':
                with self.assertRaises(Invalid):
                    f.send('after', d)
                d['result'].update(observed=None, readback=None)
            if origin == 'source_verified':
                d['result'] = None
            f.send('after', d)
            f.close()
            observed.add(f.row()['origin'])
        f.dispatch()
        with self.assertRaises(Invalid):
            f.send('after', {**f.result(), 'origin': 'measured_here'})
        f.send('after', f.result())
        observed.add(f.row()['origin'])
        other = self.new('live')
        other.dispatch()
        with self.assertRaises(Invalid):
            other.send('after', {**other.result(), 'origin': 'dry_run'})
        other.send('after', other.result())
        observed.add(other.row()['origin'])
        self.assertEqual(observed, set(ORIGINS))
        self.assertEqual(f.view()['confirmed_frontier'], [])

    def _reject_report_event(self, f, kind, data):
        # A schema-valid rejection must leave the same event ID and cause usable.
        event = f.event(kind, data)
        validate(event)
        tip, records, projection = f.j.verify(), f.j.records(), f.j.project()
        with self.assertRaises(Invalid):
            f.j.append(event)
        self.assertEqual(f.j.verify(expected_tip=tip), tip)
        self.assertEqual(f.j.records(), records)
        self.assertEqual(f.j.project(), projection)

    def test_report_requires_report_decision(self):
        for choice in ('abstain', 'measure_once'):
            with self.subTest(choice=choice):
                f = self.new('live')
                f.begin()
                f.send('decision', decision(choice, f.last))
                report = {**f.result(), 'outcome': 'reported', 'origin': 'measured_elsewhere'}
                self._reject_report_event(f, 'after', report)
                f.send('after', empty('no_run'))
                f.close()
                self.assertEqual(f.row()['outcome'], 'no_run')
                self.assertEqual(f.j.verify(), f.last)

    def test_report_origins_through_grading_and_cold_review(self):
        f = self.new('live')  # Exercise admission with synthetic evidence in the live format.
        # Origin, reported occupied ns, peak bytes, exact rate for seven positives.
        cases = (
            ('source_verified', None, None, None),
            ('source_verified', 1_000_000_000, 300, [420, 1]),
            ('estimated', 1_500_000_000, 400, [280, 1]),
            ('measured_elsewhere', 4_500_000_000, 500, [280, 3]),
        )
        confirmations = set()
        for origin, occupied, peak, _ in cases:
            with self.subTest(origin=origin, occupied=occupied):
                f.begin()
                f.send('decision', decision('report', f.last))
                report = {**f.result(occupied_ns=occupied, peak_bytes=peak),
                          'outcome': 'reported', 'origin': origin}
                if occupied is None:
                    report['result'] = None
                if origin == 'estimated':
                    self._reject_report_event(f, 'after', report)
                    report['result'].update(observed=None, readback=None)
                if origin != 'source_verified':
                    self._reject_report_event(f, 'after', {**report, 'result': None})

                for basis in (None, h('absent-basis')):
                    with self.subTest(basis=basis):
                        self._reject_report_event(f, 'after', {**report, 'basis': basis})
                for local in ('measured_here', 'dry_run'):
                    with self.subTest(substitution=local):
                        self._reject_report_event(f, 'after', {**report, 'origin': local})
                f.send('after', report)
                if occupied is None:
                    self._reject_report_event(f, 'grade', grade())
                    f.close('stop')
                else:
                    f.send('grade', grade(verified_positive=7))
                    f.confirm()
                    confirmations.add(f.last)
                    f.close('retain')

        review = f.review()
        self.assertEqual(review.tip, f.last)
        self.assertEqual(review.confirmations, confirmations)
        warm = f.j.project(review)
        view = json.loads(warm)
        self.assertEqual(view['confirmed_frontier'], [])
        for row, (origin, occupied, peak, rate) in zip(view['history'], cases, strict=True):
            with self.subTest(origin=origin, occupied=occupied):
                self.assertEqual(row['stage'], 'closed')
                self.assertEqual(row['decision'], 'report')
                self.assertEqual(row['outcome'], 'reported')
                self.assertEqual(row['origin'], origin)
                self.assertEqual(row['attempt_ns'], 2_000_000_000)
                self.assertEqual(row['occupied_ns'], occupied)
                self.assertEqual(row['peak_bytes'], peak)
                self.assertEqual(row['vu_per_min_ratio'], rate)
                if origin == 'measured_elsewhere':
                    self.assertGreater(row['occupied_ns'], row['attempt_ns'])
                graded = occupied is not None
                self.assertEqual(row['grade'], 'pass' if graded else None)
                self.assertEqual(row['verified_positive'], 7 if graded else None)
                self.assertEqual(row['negative_failures'], 0 if graded else None)
                self.assertEqual(row['reported_confirmation'], 'confirmed' if graded else None)
                self.assertEqual(row['next_decision'], 'retain' if graded else 'stop')
                self.assertIsNone(row['authority'])
                self.assertIsNone(row['restoration'])
                for flag in ('action_recorded', 'missing_raw', 'revoked', 'eligible'):
                    self.assertIs(row[flag], False, flag)

        # Reopen in a fresh interpreter with the same independently supplied review.
        snapshot = asdict(review)
        for key in ('confirmations', 'revoked'):
            snapshot[key] = sorted(snapshot[key])
        cold = self.child(_REBUILD_REVIEWED, f.base, stdin=canonical(snapshot))
        self.assertEqual(cold, warm)
        self.assertEqual(f.j.verify(expected_tip=review.tip), review.tip)

    def test_duration_never_uses_utc_or_another_clock(self):
        f = self.new()
        f.dispatch()
        with self.assertRaises(Invalid):
            f.send('after', f.result(), monotonic_ns=1)
        with self.assertRaises(Invalid):
            f.send('after', f.result(), clock_id='different')
        f.send('after', f.result(), utc='2025-01-01T00:00:00Z')
        self.assertEqual(f.row()['attempt_ns'], 6_000_000_000)
        g = self.new()
        g.dispatch()
        g.send('after', empty(), clock_id='rebooted', monotonic_ns=0)
        self.assertIsNone(g.row()['attempt_ns'])
        self.assertIsNone(g.row()['occupied_ns'])

    def test_resource_units_and_monotonic_limits(self):
        f = self.new()
        f.dispatch()
        for change in ({'energy_uj': 1}, {'energy_domain': 'unknown'}, {'tokens': -1},
                       {'occupied_ns': 0}, {'occupied_ns': 7_000_000_000},
                       {'engine_ns': 3_000_000_000}, {'mb': 1}):
            with self.subTest(change=change), self.assertRaises(Invalid):
                f.send('after', f.result(**change))
        f.send('after', f.result(energy_uj=0, energy_domain='synthetic', temperature_mc=-50))
        self.assertEqual(f.j.verify(), f.last)


class RecoveryTests(Synthetic):
    def test_granted_no_run_after_lease_requires_snapshot_specific_restoration(self):
        # A granted lease is an administrative interval, even when cancellation wins
        # before physical dispatch. Reopen each case to exercise journal replay.
        for armed in (False, True):
            f = self.new()
            f.begin()
            f.request()
            f.lease()
            if armed:
                f.arm_snapshot()
            f.send('after', empty('no_run'))
            reopened = Journal(f.base, f.realm)
            f.j = reopened
            f.last = reopened.records()[-1]['digest']
            row = f.row()
            self.assertEqual(row['stage'], 'restore_due')
            self.assertIsNone(row['occupied_ns'])
            self.assertIsNone(row['peak_bytes'])
            self.assertIsNone(row['grade'])
            self.assertFalse(row['action_recorded'])
            self.assertIsNone(row['vu_per_min_ratio'])
            self.assertEqual(f.view()['confirmed_frontier'], [])

            tip = f.j.verify()
            with self.assertRaises(Invalid):
                f.close('stop')
            self.assertEqual(f.j.verify(), tip)
            with self.assertRaises(Invalid):
                f.send('grade', grade())
            self.assertEqual(f.j.verify(), tip)
            # A second attempt cannot occupy the same target while this lease is open.
            first_arm = f.arm
            first_cause = f.last
            f.begin()
            f.request()
            tip = f.j.verify()
            with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                f.lease()
            self.assertEqual(f.j.verify(), tip)
            f.arm, f.last = first_arm, first_cause

            # Without an entry, restoration proves unchanged state with null readback;
            # after arming, it must match the recorded entry digest.
            rejected = (({'status': 'match', 'readback': None, 'proof': h('restore')},
                         {'status': 'unchanged', 'readback': h('entry'),
                          'proof': h('restore')}) if not armed else
                        ({'status': 'unchanged', 'readback': None, 'proof': h('restore')},
                         {'status': 'match', 'readback': h('readback'),
                          'proof': h('restore')}))
            for evidence in rejected:
                tip = f.j.verify()
                with self.subTest(armed=armed, evidence=evidence), self.assertRaises(Invalid):
                    f.send('restoration', evidence)
                self.assertEqual(f.j.verify(), tip)
            f.restore('match' if armed else 'unchanged')
            f.close('stop')
            # The rejected competing attempt was not committed as a lease, but its
            # intent ID remains occupied; continue with the next fresh measurement ID.
            f.arm = first_arm + 1
            projection = f.view()
            row = projection['history'][0]
            self.assertEqual((row['outcome'], row['stage'], row['restoration']),
                             ('no_run', 'closed', 'match' if armed else 'unchanged'))
            self.assertTrue(row['attempt_ns'] > 0)
            for key in ('occupied_ns', 'peak_bytes', 'verified_positive',
                        'vu_per_min_ratio', 'grade'):
                self.assertIsNone(row[key])
            self.assertFalse(row['action_recorded'])
            self.assertEqual(projection['confirmed_frontier'], [])

            # Reopen again: reconciled disposition frees the target, with a new fence.
            f.j = Journal(f.base, f.realm)
            f.begin()
            f.request()
            f.lease()
            self.assertEqual(f.row()['stage'], 'leased')

    def test_interruption_before_decision_and_before_snapshot(self):
        f = self.new()
        f.begin()
        f.send('after', empty())
        f.close('hold')
        f.begin()
        f.request()
        f.lease()
        with self.assertRaises(Invalid):
            f.action()
        f.send('after', empty())
        with self.assertRaises(Invalid):
            f.close()
        with self.assertRaises(Invalid):
            f.restore('match')
        f.restore('unchanged')
        f.close('stop')
        self.assertEqual(f.row()['restoration'], 'unchanged')
        self.assertEqual(f.view()['confirmed_frontier'], [])

    def test_interrupted_dispatch_preserves_known_costs_and_rejects_bad_receipts(self):
        for field in ('reason', 'basis', 'occupancy'):
            f = self.new()
            f.dispatch()
            data = {**f.result(), 'outcome': 'interrupted', 'reason': 'synthetic-interrupt'}
            if field == 'reason':
                data['reason'] = None
            elif field == 'basis':
                data['basis'] = None
            else:
                data['result']['resources']['occupied_ns'] = 9_000_000_000
            tip = f.j.verify()
            with self.subTest(field=field), self.assertRaises(Invalid):
                f.send('after', data)
            self.assertEqual(f.j.verify(), tip)
            # A rejected receipt must not consume its event ID or advance the attempt.
            f.send('after', f.result() | {'outcome': 'interrupted', 'reason': 'synthetic-interrupt'})
            f.restore()
            f.close('hold')
            reopened = Journal(f.base, f.realm)
            row = json.loads(reopened.project())['history'][0]
            self.assertEqual((row['occupied_ns'], row['peak_bytes']), (2_000_000_000, 500))
            self.assertEqual(row['stage'], 'closed')
            self.assertEqual(json.loads(reopened.project())['confirmed_frontier'], [])

        f = self.new()
        f.dispatch()
        payload = {**f.result(), 'outcome': 'interrupted', 'reason': 'synthetic-interrupt'}
        tip = f.j.verify()
        with self.assertRaises(Invalid):
            f.send('after', payload, clock_id='synthetic-new-epoch')
        self.assertEqual(f.j.verify(), tip)

    def test_interrupted_dispatch_unknown_costs_and_cross_epoch_time_stay_unknown(self):
        f = self.new()
        f.dispatch()
        f.send('after', empty(), clock_id='synthetic-new-epoch')
        f.restore()
        f.close('hold')
        reopened = Journal(f.base, f.realm)
        row = json.loads(reopened.project())['history'][0]
        self.assertIsNone(row['attempt_ns'])
        self.assertIsNone(row['occupied_ns'])
        self.assertIsNone(row['peak_bytes'])
        self.assertEqual(row['stage'], 'closed')
        self.assertEqual(json.loads(reopened.project())['confirmed_frontier'], [])

    def test_failed_dispatch_rejections_leave_head_unchanged(self):
        cases = ('missing_reason', 'missing_basis', 'pre_dispatch', 'cross_clock')
        for case in cases:
            f = self.new()
            f.begin()
            if case == 'pre_dispatch':
                f.send('decision', decision('measure_once'))
                invalid = {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'}
            else:
                f.request()
                f.lease()
                f.arm_snapshot()
                f.action()
                invalid = {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'}
                if case == 'missing_reason':
                    invalid['reason'] = None
                elif case == 'missing_basis':
                    invalid['basis'] = None
            tip = f.j.verify()
            with self.subTest(case=case), self.assertRaises(Invalid):
                if case == 'cross_clock':
                    f.send('after', invalid, clock_id='synthetic-rebooted-clock',
                           monotonic_ns=0)
                else:
                    f.send('after', invalid)
            self.assertEqual(f.j.verify(), tip)

    def test_failed_results_preserve_costs_require_restoration_and_never_enter_frontier(self):
        f = self.new('live')
        f.dispatch()
        failed = f.result(occupied_ns=1_000_000_000, peak_bytes=300)
        f.send('after', {**failed, 'outcome': 'failed', 'reason': 'synthetic-error'})
        tip = f.j.verify()
        with self.assertRaises(Invalid):
            f.close('stop')
        self.assertEqual(f.j.verify(), tip)
        f.restore()
        f.send('grade', grade())
        f.confirm()
        f.close('retain')

        # Unknown origin records a failure without inventing a result or costs.
        f.begin()
        f.request()
        f.lease()
        f.arm_snapshot()
        f.action()
        f.send('after', {**empty('failed'), 'reason': 'synthetic-unknown-failure'})
        f.restore()
        f.close('stop')

        # A completed point with the same cohort is the only eligible frontier point.
        f.complete()
        tip = f.j.verify()
        review = f.review()
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        projection = json.loads(reopened.project(review))
        failed_row, unknown_row, completed_row = projection['history']
        self.assertEqual((failed_row['outcome'], failed_row['grade'], failed_row['eligible']),
                         ('failed', 'pass', False))
        self.assertEqual((failed_row['occupied_ns'], failed_row['peak_bytes'],
                          failed_row['vu_per_min_ratio']),
                         (1_000_000_000, 300, [420, 1]))
        self.assertEqual((unknown_row['outcome'], unknown_row['occupied_ns'],
                          unknown_row['peak_bytes'], unknown_row['vu_per_min_ratio']),
                         ('failed', None, None, None))
        self.assertEqual((completed_row['outcome'], completed_row['eligible']),
                         ('completed', True))
        self.assertEqual((completed_row['occupied_ns'], completed_row['peak_bytes'],
                          completed_row['vu_per_min_ratio']),
                         (2_000_000_000, 500, [210, 1]))
        self.assertEqual(projection['confirmed_frontier'], [3])

    def test_missing_restoration_quarantines_and_blocks_reuse(self):
        f = self.new()
        f.dispatch()
        f.send('after', empty())
        f.restore('unknown')
        self.assertEqual(f.row()['stage'], 'quarantined')
        with self.assertRaises(Invalid):
            f.close()
        f.begin()
        f.request()
        with self.assertRaises(Invalid):
            f.lease()
        self.assertEqual(f.view()['history'][0]['stage'], 'quarantined')

    def test_failed_normal_restore_only_recovers_to_abort(self):
        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        with self.assertRaises(Invalid):
            f.send('restoration', {'status': 'match', 'readback': h('readback'),
                                   'proof': h('restore')})
        f.restore('mismatch')
        correction = {'clearance': h('clearance'), 'proof': h('restore'), 'readback': h('entry')}
        with self.assertRaises(Invalid):
            f.send('recovery', {**correction, 'clearance': None})
        with self.assertRaises(Invalid):
            f.send('recovery', correction, producer='synthetic-worker')
        f.send('recovery', correction)
        with self.assertRaises(Invalid):
            f.send('grade', grade())
        with self.assertRaises(Invalid):
            f.close('next_candidate')
        f.close('reject')
        self.assertTrue(f.row()['recovered_abort'])
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])

    def test_unknown_pre_snapshot_recovery_requires_independent_abort(self):
        f = self.new()

        def conflicting_lease(suffix):
            mid = 'm-conflict-' + suffix
            previous = None
            for number, (kind, data) in enumerate((
                    ('before', context()),
                    ('decision', decision('measure_once')),
                    ('authority', {'status': 'granted', 'proof': h('grant')})), 1):
                event = f.event(kind, data, event_id=f'e-conflict-{suffix}-{number}',
                                measurement_id=mid, cause=previous,
                                clock_id='synthetic-conflict-clock',
                                monotonic_ns=number * 1_000_000_000)
                previous = f.j.append(event)
            lease = f.event('lease', {'lease_id': 'l-conflict-' + suffix,
                                      'target_id': 'synthetic-target',
                                      'boot_id': 'synthetic-boot', 'fence': 90,
                                      'proof': h('lease')},
                            event_id='e-conflict-' + suffix + '-lease',
                            measurement_id=mid, cause=previous,
                            clock_id='synthetic-conflict-clock',
                            monotonic_ns=4_000_000_000)
            tip = f.j.verify()
            with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                f.j.append(lease)
            self.assertEqual(f.j.verify(), tip)

        f.begin()
        f.request()
        f.lease()
        f.send('after', empty())
        f.restore('unknown')
        self.assertEqual(f.row()['stage'], 'quarantined')

        f.j = Journal(f.base, f.realm)
        conflicting_lease('quarantined')
        tip = f.j.verify()
        recovery = {'clearance': h('clearance'), 'readback': None, 'proof': h('restore')}
        invalid_recoveries = (
            {**recovery, 'readback': h('fabricated-entry')},
            {**recovery, 'clearance': None},
        )
        for data in invalid_recoveries:
            with self.subTest(recovery=data), self.assertRaises(Invalid):
                f.send('recovery', data)
            self.assertEqual(f.j.verify(), tip)
        with self.assertRaises(Invalid):
            f.send('recovery', recovery, producer='synthetic-controller')
        self.assertEqual(f.j.verify(), tip)
        with self.assertRaises(Invalid):
            f.close('stop')
        self.assertEqual(f.j.verify(), tip)

        f.send('recovery', recovery)
        recovered_tip = f.j.verify()
        conflicting_lease('recovered')
        recovered_tip = f.j.verify()
        with self.assertRaises(Invalid):
            f.close('next_candidate')
        self.assertEqual(f.j.verify(), recovered_tip)
        f.close('reject')

        f.begin()
        f.request()
        f.lease()
        row = f.row()
        self.assertEqual(row['stage'], 'leased')
        first = json.loads(Journal(f.base, f.realm).project())['history'][0]
        self.assertTrue(first['recovered_abort'])
        self.assertIsNone(first['occupied_ns'])
        self.assertIsNone(first['peak_bytes'])
        self.assertIsNone(first['grade'])
        self.assertEqual(json.loads(Journal(f.base, f.realm).project())['confirmed_frontier'], [])

    def test_next_candidate_new_arm_fence_and_job(self):
        f = self.new()
        f.dispatch()
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('next_candidate')
        f.begin(requested=treatment(4))
        f.request()
        with self.assertRaises(Invalid):
            f.lease(fence=1)
        with self.assertRaises(Invalid):
            f.lease(lease_id='l1')
        f.lease()
        f.arm_snapshot()
        with self.assertRaises(Invalid):
            f.action(job_id='j1')
        f.action(resolved=treatment(4))
        self.assertEqual([r['stage'] for r in f.view()['history']], ['closed', 'dispatched'])

    def test_history_rebuilds_global_ids_and_per_target_fences_after_reopen(self):
        f = self.new()

        def attempt(target, fence, lease_id, job_id, group):
            f.begin(device_group=group)
            f.request()
            f.lease(target_id=target, fence=fence, lease_id=lease_id)
            f.arm_snapshot()
            f.action(job_id=job_id)
            f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
            f.restore()
            f.close('next_candidate')

        attempt('target-a', 8, 'lease-a8', 'job-a8', 'group-a')
        attempt('target-b', 2, 'lease-b2', 'job-b2', 'group-b')
        attempt('target-max', 2**64 - 1, 'lease-max', 'job-max', 'group-max')
        f.j = Journal(f.base, f.realm)  # Cold replay reconstructs all three indexes.

        def rejected(send):
            tip, projection = f.j.verify(), f.j.project()
            with self.assertRaises(Invalid):
                send()
            self.assertEqual(f.j.verify(), tip)
            self.assertEqual(f.j.project(), projection)

        def prepare(group):
            f.begin(device_group=group)
            f.request()

        # Equal and lower target-a fences remain invalid across changed boot,
        # group and lease IDs; the same attempt can continue with a fresh fence.
        prepare('group-new')
        rejected(lambda: f.lease(target_id='target-a', fence=8, lease_id='lease-new',
                                 boot_id='boot-new'))
        f.lease(target_id='target-a', fence=9, lease_id='lease-a9', boot_id='boot-new')
        f.arm_snapshot()
        f.action(job_id='job-a9')
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('next_candidate')

        prepare('group-other')
        rejected(lambda: f.lease(target_id='target-a', fence=7, lease_id='lease-lower',
                                 boot_id='boot-other'))
        f.lease(target_id='target-a', fence=10, lease_id='lease-a10')
        f.arm_snapshot()
        rejected(lambda: f.action(job_id='job-a8'))
        f.action(job_id='job-a10')
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('next_candidate')

        # Each target has its own fence sequence, but lease and job IDs are
        # journal-wide and cannot be recycled on target-b with a fresh fence.
        prepare('group-b-new')
        rejected(lambda: f.lease(target_id='target-b', fence=3, lease_id='lease-b2'))
        f.lease(target_id='target-b', fence=3, lease_id='lease-b3')
        f.arm_snapshot()
        rejected(lambda: f.action(job_id='job-b2'))
        f.action(job_id='job-b3')
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('next_candidate')

        # U64 max is retained after replay; no larger fence can wrap and start
        # this target again. An independent target still starts at fence one.
        prepare('group-max-new')
        rejected(lambda: f.lease(target_id='target-max', fence=0, lease_id='lease-max-zero'))
        rejected(lambda: f.lease(target_id='target-max', fence=1, lease_id='lease-max-next'))
        f.lease(target_id='target-fresh', fence=1, lease_id='lease-fresh')
        f.arm_snapshot()
        f.action(job_id='job-fresh')
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('stop')


class ProjectionTests(Synthetic):
    def test_review_constructor_rejects_malformed_snapshots_without_changing_tip(self):
        f = self.new('live')
        f.complete()
        review = f.review()
        tip = f.j.verify()
        fields = Review.__dataclass_fields__
        original = {name: getattr(review, name) for name in fields}

        # Each commitment field is checked directly by Review, independent of projection.
        for field in ('tip', 'release_id', 'build_id', 'plan_digest', 'registry_id'):
            for malformed in (None, 17, 'g' * 64, 'short'):
                values = dict(original)
                values[field] = malformed
                with self.subTest(field=field, malformed=malformed), self.assertRaises(Invalid):
                    Review(**values)

        for field in ('confirmations', 'revoked'):
            for malformed in (set(), [], frozenset([h('valid'), 'bad'])):
                values = dict(original)
                values[field] = malformed
                with self.subTest(field=field, malformed=malformed), self.assertRaises(Invalid):
                    Review(**values)

        values = dict(original)
        values['release_id'] = review.build_id
        with self.assertRaises(Invalid):
            Review(**values)
        for plan_id in ('', 'p99', 'P9', 'P00000', 'P99ZZ', None, 99):
            values = dict(original)
            values['plan_id'] = plan_id
            with self.subTest(plan_id=plan_id), self.assertRaises(Invalid):
                Review(**values)

        # The supported lower and upper plan forms remain accepted.
        for plan_id in ('P00', 'P9999', 'P00A', 'P9999Z'):
            values = dict(original)
            values['plan_id'] = plan_id
            self.assertEqual(Review(**values).plan_id, plan_id)

        # Empty confirmations and a well-formed stale tip are valid snapshots, but
        # neither can admit a point. The current matching snapshot preserves it.
        no_confirmations = replace(review, confirmations=frozenset())
        stale_tip = replace(review, tip=h('well-formed-stale-tip'))
        self.assertEqual(f.view(no_confirmations)['confirmed_frontier'], [])
        self.assertEqual(f.view(stale_tip)['confirmed_frontier'], [])
        self.assertEqual(f.view(review)['confirmed_frontier'], [1])
        self.assertEqual(f.j.verify(), tip)

    def test_empty_and_allowlist(self):
        f = self.new()
        self.assertEqual(f.view()['history'], [])
        self.assertEqual(f.view()['confirmed_frontier'], [])
        f.complete()
        export = f.j.project(f.review())
        self.assertNotIn(b'synthetic', export)
        self.assertNotIn(h('basis').encode(), export)
        self.assertNotIn(f.last.encode(), export)
        self.assertNotIn(b'2026-', export)
        self.assertIn(b'synthetic', canonical(list(f.j.records())))
        self.assertEqual(f.row()['vu_per_min_ratio'], [210, 1])
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])

    def test_live_format_requires_fresh_external_scope_and_confirmation(self):
        f = self.new('live')
        f.complete()
        r = f.review()
        self.assertEqual(f.view()['confirmed_frontier'], [])
        self.assertEqual(f.view(r)['confirmed_frontier'], [1])
        with self.assertRaises(Invalid):
            f.view({'confirmed': True})
        for attr in ('release_id', 'build_id', 'registry_id', 'plan_digest', 'tip', 'plan_id',
                     'confirmations'):
            wrong = {'confirmations': frozenset(), 'plan_id': 'P00'}.get(attr, h('wrong'))
            with self.subTest(attr=attr):
                self.assertFalse(f.row(replace(r, **{attr: wrong}))['eligible'])
        for revoked in (h('grant'), h('release'), f.hashes['confirmation'], f.hashes['grade'],
                        f.hashes['authority']):
            with self.subTest(revoked=revoked):
                self.assertFalse(f.row(replace(r, revoked=frozenset([revoked])))['eligible'])

    def test_review_revokes_each_point_commitment_independently(self):
        f = self.new('live')
        f.complete()
        review = f.review()
        c = context()
        commitments = {
            'model revision': c['model']['revision'],
            'controller digest': c['controller_sha256'],
            'environment digest': c['environment_sha256'],
            'input commitment': c['inputs']['work'],
            'rubric': h('rubric'),
            'action binding': h('binding'),
            'snapshot entry evidence': h('entry'),
            'snapshot armed evidence': h('armed'),
            'result readback': h('readback'),
            'restoration': h('restore'),
            'long-run proof': h('long_run'),
        }
        for label, commitment in commitments.items():
            with self.subTest(commitment=label):
                row = f.row(replace(review, revoked=frozenset([commitment])))
                self.assertTrue(row['revoked'])
                self.assertFalse(row['eligible'])

        unrelated = h('unrelated-review-digest')
        row = f.row(replace(review, revoked=frozenset([unrelated])))
        self.assertFalse(row['revoked'])
        self.assertTrue(row['eligible'])

    def test_review_revocation_scope_and_reopened_projection(self):
        f = self.new('live')
        f.complete()
        f.complete(before={'model': {'route': 'synthetic-model', 'revision': h('revision-two')}})
        journal = Journal(f.base, 'live')
        pinned_tip = journal.verify()
        private_before = canonical(list(journal.records()))
        review = f.review()

        shared = replace(review, revoked=frozenset([h('controller')]))
        shared_view = journal.project(shared)
        shared_rows = __import__('json').loads(shared_view)['history']
        self.assertEqual([row['eligible'] for row in shared_rows], [False, False])
        self.assertEqual([row['revoked'] for row in shared_rows], [True, True])
        self.assertEqual(__import__('json').loads(shared_view)['confirmed_frontier'], [])

        distinct = replace(review, revoked=frozenset([h('revision-two')]))
        distinct_view = journal.project(distinct)
        distinct_rows = __import__('json').loads(distinct_view)['history']
        self.assertEqual([row['eligible'] for row in distinct_rows], [True, False])
        self.assertEqual([row['revoked'] for row in distinct_rows], [False, True])
        self.assertEqual(__import__('json').loads(distinct_view)['confirmed_frontier'], [1])

        baseline = __import__('json').loads(journal.project(review))
        self.assertEqual([row['eligible'] for row in baseline['history']], [True, True])
        self.assertEqual(baseline['confirmed_frontier'], [1, 2])
        self.assertEqual(journal.verify(), pinned_tip)
        self.assertEqual(canonical(list(journal.records())), private_before)
        self.assertEqual(Journal(f.base, 'live').verify(), pinned_tip)

    def test_missing_and_inconsistent_points_never_dominate(self):
        f = self.new('live')
        f.complete()
        f.complete(before={'release_id': None})
        f.complete(result=f.result(peak_bytes=None))
        f.complete(result=f.result(peak_bytes=2048))
        f.complete(grading=grade(uncertainty=None))
        f.complete(grading=grade(negative_failures=1))
        f.complete(grading=grade(verified_positive=None))
        result = f.result()
        result['result'].update(observed=None, readback=None)
        f.complete(result=result)
        result = f.result()
        result['result']['observed'] = treatment(1)
        f.complete(result=result)
        view = f.view(f.review())
        self.assertEqual(view['confirmed_frontier'], [1])
        self.assertEqual(sum(row['eligible'] for row in view['history']), 1)

    def test_frontier_requires_three_way_treatment_and_readback_agreement(self):
        f = self.new('live')
        requested = {'profile': 'private-request-profile',
                     'parameters': {'private-width-key': 2, 'private-label-key': 'private-label'}}

        def complete(*, resolved=None, observed=None, readback=h('readback'), positive=7,
                     occupied_ns=2_000_000_000, peak_bytes=500):
            f.begin(requested=requested)
            f.request()
            f.lease()
            f.arm_snapshot()
            f.action(resolved=requested if resolved is None else resolved)
            result = f.result(occupied_ns=occupied_ns, peak_bytes=peak_bytes)
            result['result']['observed'] = observed if observed is not None else requested
            result['result']['readback'] = readback
            f.send('after', result)
            f.restore()
            f.send('grade', grade(verified_positive=positive))
            f.confirm()
            f.close('retain')

        # Each inconsistent row has a much better rate and memory use than the
        # valid control, so admitting one would visibly change the frontier.
        changed_profile = {'profile': 'private-resolved-profile',
                           'parameters': dict(requested['parameters'])}
        missing_parameter = {'profile': requested['profile'],
                             'parameters': {'private-width-key': 2}}
        string_spelling = {'profile': requested['profile'],
                           'parameters': {'private-width-key': '2',
                                          'private-label-key': 'private-label'}}
        complete(resolved=changed_profile, observed=changed_profile,
                 positive=700, occupied_ns=1_000_000_000, peak_bytes=100)
        complete(resolved=requested, observed=missing_parameter,
                 positive=700, occupied_ns=1_000_000_000, peak_bytes=100)
        complete(resolved=string_spelling, observed=requested,
                 positive=700, occupied_ns=1_000_000_000, peak_bytes=100)
        f.begin(requested=requested)
        f.request()
        f.lease()
        f.arm_snapshot()
        f.action(resolved=requested)
        missing_readback = f.result(occupied_ns=1_000_000_000, peak_bytes=100)
        missing_readback['result']['observed'] = requested
        missing_readback['result']['readback'] = None
        tip_before_rejection = f.j.verify()
        records_before_rejection = f.j.records()
        with self.assertRaises(Invalid):
            f.send('after', missing_readback)
        self.assertEqual(f.j.verify(), tip_before_rejection)
        self.assertEqual(f.j.records(), records_before_rejection)
        # The closed schema permits missing observation and readback together;
        # its eligibility is still false and the high-work row cannot dominate.
        missing_readback['result']['observed'] = None
        f.send('after', missing_readback)
        f.restore()
        f.send('grade', grade(verified_positive=700))
        f.confirm()
        f.close('retain')

        # Mapping insertion order is not semantic treatment disagreement.
        reordered_requested = {'profile': requested['profile'], 'parameters': {
            'private-label-key': 'private-label', 'private-width-key': 2}}
        complete(resolved=reordered_requested, observed=dict(reordered_requested),
                 positive=7, occupied_ns=2_000_000_000, peak_bytes=500)

        review = f.review()
        view = f.view(review)
        self.assertEqual([row['ordinal'] for row in view['history']], [1, 2, 3, 4, 5])
        self.assertEqual([row['eligible'] for row in view['history']],
                         [False, False, False, False, True])
        self.assertEqual(view['confirmed_frontier'], [5])
        public = f.j.project(review).decode('ascii')
        for private in ('private-request-profile', 'private-resolved-profile',
                        'private-width-key', 'private-label-key', 'private-label'):
            self.assertNotIn(private, public)

        tip = f.j.verify()
        journal_bytes = (f.path / 'events.jsonl').read_bytes()
        tip_bytes = (f.path / 'tip.json').read_bytes()
        reviewed_bytes = f.j.project(review)
        unreviewed_bytes = f.j.project()
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(reopened.project(review), reviewed_bytes)
        self.assertEqual(json.loads(reopened.project(review))['confirmed_frontier'], [5])
        self.assertEqual(json.loads(reopened.project())['confirmed_frontier'], [])
        self.assertEqual(reopened.project(), unreviewed_bytes)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), journal_bytes)
        self.assertEqual((f.path / 'tip.json').read_bytes(), tip_bytes)
        self.assertEqual(reopened.verify(), tip)

    def test_missing_raw_evidence_is_not_a_zero(self):
        f = self.new('live')
        f.complete()
        r = f.review()
        (f.path / 'raw' / h('basis')).unlink()
        with self.assertRaises(IntegrityError):
            f.j.verify()
        self.assertTrue(f.row(r)['missing_raw'])
        self.assertEqual(f.view(r)['confirmed_frontier'], [])

    def test_shared_missing_raw_across_attempt_roles_reprojects_and_recovers(self):
        f = self.new('live')
        shared_bytes = b'synthetic:shared-proof-used-in-two-roles'
        shared = f.j.put_raw(shared_bytes)

        def complete(*, binding=h('binding'), restoration_proof=h('restore')):
            f.begin()
            f.request()
            f.lease()
            f.arm_snapshot()
            f.action(binding=binding)
            f.send('after', f.result())
            f.send('restoration', {'status': 'match', 'readback': h('entry'),
                                   'proof': restoration_proof})
            f.send('grade', grade())
            f.confirm()
            f.close('retain')

        # The same digest is used as an action binding and a restoration proof.
        complete(binding=shared)
        complete(restoration_proof=shared)
        complete()
        review = f.review()
        baseline = f.j.project(review)
        baseline_view = json.loads(baseline)
        self.assertEqual(baseline_view['confirmed_frontier'], [1, 2, 3])
        self.assertTrue(all(row['eligible'] for row in baseline_view['history']))
        event_bytes = (f.path / 'events.jsonl').read_bytes()
        tip_bytes = (f.path / 'tip.json').read_bytes()
        tip = f.j.verify()

        (f.path / 'raw' / shared).unlink()
        reopened = Journal(f.base, 'live')
        projected = reopened.project(review)
        view = json.loads(projected)
        first, second, independent = view['history']
        for row in (first, second):
            self.assertTrue(row['missing_raw'])
            self.assertFalse(row['eligible'])
            self.assertFalse(row['revoked'])
            self.assertEqual(row['verified_positive'], 7)
            self.assertEqual(row['occupied_ns'], 2_000_000_000)
            self.assertEqual(row['vu_per_min_ratio'], [210, 1])
        self.assertFalse(independent['missing_raw'])
        self.assertTrue(independent['eligible'])
        self.assertFalse(independent['revoked'])
        self.assertEqual(view['confirmed_frontier'], [3])
        self.assertEqual(Journal(f.base, 'live').project(review), projected)

        self.assertEqual(reopened.put_raw(shared_bytes), shared)
        self.assertEqual(reopened.verify(expected_tip=tip), tip)
        self.assertEqual(reopened.project(review), baseline)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), event_bytes)
        self.assertEqual((f.path / 'tip.json').read_bytes(), tip_bytes)

        # A present object with the expected name but wrong bytes is corruption,
        # so it stops projection rather than being treated as missing evidence.
        (f.path / 'raw' / shared).write_bytes(b'synthetic:corrupt-proof')
        with self.assertRaises(IntegrityError):
            reopened.project(review)

    def test_unconfirmed_unfinished_and_revoked_points(self):
        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        f.restore()
        f.send('grade', grade())
        self.assertFalse(f.row(f.review())['eligible'])
        f.confirm('unconfirmed')
        f.close('hold')
        f.complete()
        f.complete()
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [2, 3])
        f.send('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])
        self.assertTrue(all(r['revoked'] for r in f.view()['history']))
        f.begin()
        f.request()
        with self.assertRaises(Invalid):
            f.lease()

    def test_inconclusive_grades_require_new_confirmation_after_correction(self):
        f = self.new('live')
        for tag in ('inconclusive-correction', 'new-long-run', 'new-confirm',
                    'review-unconfirmed', 'passing-correction',
                    'replacement-long-run', 'replacement-confirm'):
            f.j.put_raw(('synthetic:' + tag).encode())

        # Missing verified work remains unknown, while an observed zero is an
        # exact measured rate. Both can retain occupied cost without eligibility.
        for grading in (grade(verdict='inconclusive', verified_positive=None),
                        grade(verdict='inconclusive', verified_positive=0,
                              negative_failures=1)):
            f.dispatch()
            f.send('after', f.result(occupied_ns=3_000_000_000, peak_bytes=256))
            f.restore()
            f.send('grade', grading)
            grade_tip = f.j.verify()
            checkpoint = (f.path / 'tip.json').read_bytes()
            log = (f.path / 'events.jsonl').read_bytes()
            with self.assertRaises(Invalid):
                f.send('confirmation', {'grade': grade_tip, 'status': 'confirmed',
                                        'long_run': h('long_run'), 'proof': h('confirm')})
            self.assertEqual(f.j.verify(), grade_tip)
            self.assertEqual((f.path / 'tip.json').read_bytes(), checkpoint)
            self.assertEqual((f.path / 'events.jsonl').read_bytes(), log)
            self.assertFalse(f.row(f.review())['eligible'])
            self.assertEqual(f.row(f.review())['occupied_ns'], 3_000_000_000)
            if grading['verified_positive'] is None:
                self.assertIsNone(f.row(f.review())['vu_per_min_ratio'])
            else:
                self.assertEqual(f.row(f.review())['vu_per_min_ratio'], [0, 1])
            f.confirm('unconfirmed')
            f.close('hold')

        # Start with a retained, independently confirmed pass and correct it.
        # Keep a neighboring lane eligible throughout the correction sequence.
        f.complete(before={'lane': 'neighbor'}, grading=grade(verified_positive=2),
                   result=f.result(occupied_ns=3_000_000_000, peak_bytes=512))
        f.complete(grading=grade(verified_positive=4),
                   result=f.result(occupied_ns=3_000_000_000, peak_bytes=256))
        prior = f.review()
        prior_view = f.view(prior)
        self.assertEqual(prior_view['confirmed_frontier'], [3, 4])
        self.assertTrue(prior_view['history'][2]['eligible'])
        old_grade = f.hashes['grade']
        f.send('correction', {'reason': 'regrade', 'supersedes': old_grade,
                              'grade': grade(verdict='inconclusive',
                                             verified_positive=4,
                                             proof=h('inconclusive-correction'))},
               producer='synthetic-replacement-grader')
        corrected_review = f.review()
        self.assertFalse(f.row(corrected_review)['eligible'])
        corrected_view = f.view(corrected_review)
        self.assertEqual(corrected_view['confirmed_frontier'], [3])
        self.assertTrue(corrected_view['history'][2]['eligible'])
        # A new confirmation cannot reuse the confirmation for the superseded pass.
        new_grade = f.last
        confirmation_tip = f.j.verify()
        checkpoint = (f.path / 'tip.json').read_bytes()
        with self.assertRaises(Invalid):
            f.send('confirmation', {'grade': new_grade, 'status': 'confirmed',
                                    'long_run': h('new-long-run'), 'proof': h('new-confirm')})
        self.assertEqual(f.j.verify(), confirmation_tip)
        self.assertEqual((f.path / 'tip.json').read_bytes(), checkpoint)
        f.send('confirmation', {'grade': new_grade, 'status': 'unconfirmed',
                                'long_run': None, 'proof': h('review-unconfirmed')})
        f.close('hold')

        # A second correction supplies a passing grade. Confirmation comes
        # from a distinct producer and restores this point's eligibility.
        f.send('correction', {'reason': 'regrade', 'supersedes': new_grade,
                              'grade': grade(verified_positive=4,
                                             proof=h('passing-correction'))},
               producer='synthetic-independent-grader')
        replacement = f.last
        confirm_hash = f.send('confirmation', {
            'grade': replacement, 'status': 'confirmed',
            'long_run': h('replacement-long-run'), 'proof': h('replacement-confirm')},
            producer='synthetic-independent-confirmer')
        f.confirmations.add(confirm_hash)
        f.close('retain')

        review = f.review()
        before = f.j.project(review)
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.project(review), before)
        rows = json.loads(before)['history']
        self.assertEqual([row['occupied_ns'] for row in rows[2:]],
                         [3_000_000_000, 3_000_000_000])
        self.assertEqual([row['vu_per_min_ratio'] for row in rows[2:]],
                         [[40, 1], [80, 1]])
        self.assertTrue(rows[2]['eligible'])
        self.assertTrue(rows[3]['eligible'])
        self.assertEqual(json.loads(reopened.project(review))['confirmed_frontier'], [3, 4])

    def test_grant_revocation_in_either_order(self):
        grant = ('authority', {'status': 'granted', 'proof': h('grant')})
        revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        projections = []
        for first, second in ((revoke, grant), (grant, revoke)):
            f = self.new('live')
            f.complete()  # Earlier retained point using this grant.
            f.begin()
            f.send('decision', decision('measure_once'))
            f.send(*first)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
            f.send(*second)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [])
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            self.assertFalse(f.row()['revoked'])  # No proof is not a shared grant.
            f.request()
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            f.send('decision', decision('measure_once'))
            other = f.j.put_raw(b'synthetic:other-grant')
            f.send('authority', {'status': 'granted', 'proof': other})
            f.lease()
            self.assertEqual([r['revoked'] for r in f.view()['history']],
                             [True, True, True, False])
            projections.append(f.j.project(f.review()))
        self.assertEqual(*projections)

    def test_missing_authority_revocation_does_not_propagate_null(self):
        projections = []
        for revoke_first in (True, False):
            f = self.new('live')
            # Keep an eligible retained point in the same journal. Its grant
            # is distinct from the absent proof on the revoked attempt.
            f.complete()

            f.begin()
            f.send('decision', decision('measure_once'))
            missing = ('authority', {'status': 'missing', 'proof': None})
            revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
            if revoke_first:
                f.send(*revoke)
                revoked_record = f.j.records()[-1]
                self.assertEqual(f.j.append(revoked_record['event']),
                                 revoked_record['digest'])
                f.send(*missing)
                missing_record = f.j.records()[-1]
                self.assertEqual(f.j.append(missing_record['event']),
                                 missing_record['digest'])
            else:
                f.send(*missing)
                missing_record = f.j.records()[-1]
                self.assertEqual(f.j.append(missing_record['event']),
                                 missing_record['digest'])
                f.send(*revoke)
                revoked_record = f.j.records()[-1]
                self.assertEqual(f.j.append(revoked_record['event']),
                                 revoked_record['digest'])
            with self.assertRaises(Invalid):
                f.lease()
            # The only allowed terminal path for a missing authority is no-run.
            f.send('after', empty('no_run'))
            f.close()

            # An attempt with no receipt is independently still unrevoked,
            # and a separate missing receipt is likewise unable to lease.
            f.begin()
            f.send('decision', decision('measure_once'))
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            f.request('missing')
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()

            # A later independent pending attempt can receive a real grant.
            f.begin()
            f.send('decision', decision('measure_once'))
            independent = f.j.put_raw(b'synthetic:independent-grant')
            f.send('authority', {'status': 'granted', 'proof': independent})
            f.lease()

            view = f.view(f.review())
            self.assertEqual([row['revoked'] for row in view['history']],
                             [False, True, False, False, False])
            self.assertEqual(view['confirmed_frontier'], [1])
            self.assertEqual(view['history'][1]['outcome'], 'no_run')
            reopened = Journal(f.base, f.realm)
            review = f.review()
            self.assertEqual(reopened.project(review), f.j.project(review))
            self.assertEqual(reopened.project(review), reopened.project(review))
            projections.append(reopened.project(review))
        self.assertEqual(*projections)

        # A non-null proof remains a propagation key across attempts.
        f = self.new('live')
        shared = f.j.put_raw(b'synthetic:shared-control-grant')
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('authority', {'status': 'granted', 'proof': shared})
        f.send('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        f.send('after', empty('no_run'))
        f.close()
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('authority', {'status': 'granted', 'proof': shared})
        with self.assertRaises(Invalid):
            f.lease()
        self.assertTrue(all(row['revoked'] for row in f.view()['history']))

    def test_shared_grant_revocation_after_each_transition(self):
        def cross_revoke(f):
            # Append an independent second attempt into this journal, with its
            # own cause chain and IDs, while leaving the first Flow untouched.
            mid, previous = 'm-cross-revoker', None
            for number, kind, data in (
                    (1, 'before', context()),
                    (2, 'decision', decision('measure_once')),
                    (3, 'authority', {'status': 'granted', 'proof': h('grant')}),
                    (4, 'revoke', {'reason': 'withdrawn', 'proof': h('revoked')}),
                    (5, 'after', empty('no_run')),
                    (6, 'next_decision', decision('stop'))):
                event = f.event(kind, data, event_id=f'x{number}', measurement_id=mid,
                                cause=previous, monotonic_ns=number * 1_000_000_000)
                previous = f.j.append(event)
            return previous

        def append_target(f, previous, events):
            for number, (kind, data) in enumerate(events, 201):
                event = f.event(kind, data, event_id=f't{number}', measurement_id='m1',
                                cause=previous, monotonic_ns=number * 1_000_000_000)
                previous = f.j.append(event)
            return previous

        # Each case crosses the named boundary before a different attempt
        # revokes its shared grant. The next use of authority must be refused.
        cases = ('lease', 'snapshot', 'action', 'grade', 'confirmation')
        for point in cases:
            with self.subTest(point=point):
                f = self.new('live')
                f.begin()
                f.request()
                if point in ('lease', 'snapshot', 'action', 'grade', 'confirmation'):
                    f.lease()
                if point in ('snapshot', 'action', 'grade', 'confirmation'):
                    f.arm_snapshot()
                if point in ('action', 'grade', 'confirmation'):
                    f.action()
                if point in ('grade', 'confirmation'):
                    f.send('after', f.result())
                    f.restore()
                if point in ('grade', 'confirmation'):
                    f.send('grade', grade())
                if point == 'confirmation':
                    f.confirm()

                cross_revoke(f)
                revoked_tip = f.j.verify()

                prohibited = {
                    'lease': lambda: f.arm_snapshot(),
                    'snapshot': lambda: f.action(),
                    'action': lambda: f.confirm(),
                    'grade': lambda: f.confirm(),
                    'confirmation': lambda: f.close('retain'),
                }[point]
                with self.assertRaises(Invalid):
                    prohibited()
                self.assertEqual(f.j.verify(), revoked_tip)

                # The original can still record the interruption/result and
                # the required restoration before a safe disposition.
                if point == 'lease':
                    f.send('after', empty('interrupted'))
                    f.send('restoration', {'status': 'unchanged', 'readback': None,
                                           'proof': h('restore')})
                    f.close('stop')
                elif point == 'snapshot':
                    f.send('after', empty('interrupted'))
                    f.restore('match')
                    f.close('stop')
                elif point == 'action':
                    f.send('after', f.result())
                    f.restore()
                    f.send('grade', grade())
                    f.close('hold')
                elif point == 'grade':
                    f.close('hold')
                else:
                    f.close('hold')
                self.assertNotEqual(f.j.verify(), revoked_tip)
                persisted = Journal(f.base, 'live')
                self.assertEqual(persisted.verify(), f.j.verify())
                projection = json.loads(persisted.project(f.review()))
                self.assertEqual(projection['confirmed_frontier'], [])
                self.assertTrue(all(row['revoked'] for row in projection['history']))

        # A separate grant cannot bypass an unreconciled shared lease. Once
        # the original reports unchanged restoration and stops, it can be used.
        f = self.new('live')
        f.begin()
        f.request()
        f.lease()
        target_tip = f.last
        cross_revoke(f)
        # A distinct proof is not revoked, but the outstanding lease still
        # blocks another lease until this attempt records reconciliation.
        f.begin()
        f.send('decision', decision('measure_once'))
        other = f.j.put_raw(b'synthetic:separate-grant')
        f.send('authority', {'status': 'granted', 'proof': other})
        with self.assertRaises(Invalid):
            f.lease()
        append_target(f, target_tip, (
            ('after', empty('interrupted')),
            ('restoration', {'status': 'unchanged', 'readback': None, 'proof': h('restore')}),
            ('next_decision', decision('stop')),
        ))
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('authority', {'status': 'granted', 'proof': other})
        f.lease()
        f.arm_snapshot()
        f.action()
        self.assertTrue(f.row()['action_recorded'])

    def test_superseding_grade_invalidates_confirmation_and_decision(self):
        f = self.new('live')
        f.complete()
        prior = f.review()
        old = f.hashes['grade']
        prefix = (f.path / 'events.jsonl').read_bytes()
        data = {'reason': 'regrade', 'supersedes': old,
                'grade': grade(verdict='fail', verified_positive=0, proof=h('corrected'))}
        new = f.send('correction', data)
        self.assertTrue((f.path / 'events.jsonl').read_bytes().startswith(prefix))
        self.assertEqual(f.row()['grade'], 'fail')
        self.assertIsNone(f.row()['next_decision'])
        self.assertIsNone(f.row()['reported_confirmation'])
        self.assertFalse(f.row(prior)['eligible'])
        with self.assertRaises(Invalid):
            f.send('correction', data)
        with self.assertRaises(Invalid):
            f.confirm()
        f.send('correction', {**data, 'supersedes': new, 'grade': grade(verified_positive=4)})
        self.assertFalse(f.row(f.review())['eligible'])
        with self.assertRaises(Invalid):
            f.send('confirmation', {'grade': old, 'proof': h('confirm'),
                                    'status': 'confirmed', 'long_run': h('long_run')})
        f.confirm()
        f.close('retain')
        self.assertFalse(f.row(replace(prior, tip=f.last))['eligible'])
        self.assertEqual(f.row(f.review())['vu_per_min_ratio'], [120, 1])
        self.assertEqual(f.row()['corrections'], 2)
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
        self.assertEqual(Journal(f.base, 'live').verify(), f.last)

    def test_historical_event_retries_do_not_replay_superseded_transitions(self):
        f = self.new('live')
        f.complete()
        original = {record['event']['kind']: record
                    for record in f.j.records() if record['event']['kind'] in
                    ('grade', 'confirmation', 'next_decision')}
        correction = {'reason': 'regrade', 'supersedes': original['grade']['digest'],
                      'grade': grade(verified_positive=4, proof=h('corrected'))}
        f.send('correction', correction)
        replacement_grade = f.last
        # The corrected grade is followed by a fresh confirmation and disposition.
        f.send('confirmation', {'grade': replacement_grade, 'status': 'unconfirmed',
                                'long_run': None, 'proof': h('confirm')})
        f.close('stop')

        # A second attempt advances the global history while the first remains closed.
        f.begin()
        f.send('decision', decision('abstain'))
        f.send('after', empty('no_run'))
        f.close()
        journal = Journal(f.base, 'live')
        records_before = journal.records()
        projection_before = journal.project()
        pinned_tip = journal.verify()

        for kind in ('grade', 'confirmation', 'next_decision'):
            with self.subTest(kind=kind):
                old_event = original[kind]['event']
                self.assertEqual(journal.append(old_event), original[kind]['digest'])
        self.assertEqual(journal.records(), records_before)
        self.assertEqual(journal.project(), projection_before)
        self.assertEqual(journal.verify(expected_tip=pinned_tip), pinned_tip)

        old_grade = original['grade']['event']
        conflicts = (
            {**old_grade, 'cause': h('different-cause')},
            {**old_grade, 'producer': 'synthetic-other-grader'},
            {**old_grade, 'data': {**old_grade['data'], 'proof': h('other-grade-proof')}},
            {**old_grade, 'measurement_id': 'm999'},
        )
        for candidate in conflicts:
            with self.subTest(conflict=next(key for key in
                                           ('cause', 'producer', 'data', 'measurement_id')
                                           if candidate[key] != old_grade[key])):
                validate(candidate)
                with self.assertRaises(Invalid):
                    journal.append(candidate)
                self.assertEqual(journal.records(), records_before)
                self.assertEqual(journal.project(), projection_before)
                self.assertEqual(journal.verify(expected_tip=pinned_tip), pinned_tip)

        history = journal.records()
        for kind in ('grade', 'confirmation', 'next_decision'):
            event_id = original[kind]['event']['event_id']
            self.assertEqual(sum(r['event']['event_id'] == event_id for r in history), 1)
        current = next(row for row in json.loads(projection_before)['history']
                       if row['ordinal'] == 1)
        self.assertEqual(current['reported_confirmation'], 'unconfirmed')
        self.assertEqual(current['next_decision'], 'stop')

        # A new valid attempt can still append after the idempotent and refused retries.
        f.begin()
        f.send('decision', decision('abstain'))
        f.send('after', empty('no_run'))
        f.close()
        self.assertEqual(Journal(f.base, 'live').verify(), f.last)

    def test_grade_corrections_cannot_undo_direct_or_shared_grant_revocation(self):
        def append_attempt(f, measurement_id, previous, event_id, kind, data, tick):
            event = f.event(kind, data, event_id=event_id, measurement_id=measurement_id,
                            cause=previous, monotonic_ns=tick * 1_000_000_000)
            return f.j.append(event)

        def complete_with_grant(f, proof):
            f.j.put_raw(('synthetic:' + ('grant' if proof == h('grant') else
                                        'separate-grant')).encode())
            f.begin()
            f.send('decision', decision('measure_once'))
            f.send('authority', {'status': 'granted', 'proof': proof})
            f.lease()
            f.arm_snapshot()
            f.action()
            f.send('after', f.result())
            f.restore()
            f.send('grade', grade())
            f.confirm()
            confirmation = f.last
            f.close('retain')
            return f.last, f.hashes['grade'], confirmation

        for withdrawal in (False, True):
            with self.subTest(withdrawal_through_other_holder=withdrawal):
                f = self.new('live')
                target_tip, target_grade, target_confirmation = complete_with_grant(f, h('grant'))
                shared_tip, _, shared_confirmation = complete_with_grant(f, h('grant'))
                independent_tip, _, independent_confirmation = complete_with_grant(
                    f, h('separate-grant'))
                confirmations = frozenset({target_confirmation, shared_confirmation,
                                           independent_confirmation})
                f.j.put_raw(b'synthetic:corrected-two')

                if withdrawal:
                    # The second retained attempt withdraws the shared grant.
                    revoked_tip = append_attempt(
                        f, 'm2', shared_tip, 'withdraw-shared-grant', 'revoke',
                        {'reason': 'withdrawn', 'proof': h('grant')}, 100)
                else:
                    revoked_tip = append_attempt(
                        f, 'm1', target_tip, 'revoke-target', 'revoke',
                        {'reason': 'withdrawn', 'proof': h('revoked')}, 100)

                # A valid correction chain remains auditable after revocation.
                first = append_attempt(
                    f, 'm1', target_tip if withdrawal else revoked_tip,
                    'correct-target-one', 'correction',
                    {'reason': 'recount', 'supersedes': target_grade,
                     'grade': grade(verdict='fail', verified_positive=0,
                                    proof=h('corrected'))}, 101)
                reopened = Journal(f.base, 'live')
                self.assertEqual(reopened.verify(), first)
                original_review = Review(
                    first, context()['release_id'], context()['build_id'], context()['plan_id'],
                    context()['plan_digest'], context()['registry_id'],
                    confirmations, frozenset())
                row = json.loads(reopened.project(original_review))['history'][0]
                self.assertEqual(row['corrections'], 1)
                self.assertTrue(row['revoked'])
                self.assertFalse(row['eligible'])

                second = append_attempt(
                    f, 'm1', first, 'correct-target-two', 'correction',
                    {'reason': 'verified-recount', 'supersedes': first,
                     'grade': grade(verified_positive=10_000, proof=h('corrected-two'))}, 102)
                reopened = Journal(f.base, 'live')
                self.assertEqual(reopened.verify(), second)
                review = Review(
                    second, context()['release_id'], context()['build_id'], context()['plan_id'],
                    context()['plan_digest'], context()['registry_id'],
                    confirmations, frozenset())
                projection = json.loads(reopened.project(review))
                affected = projection['history'][0]
                self.assertEqual(affected['corrections'], 2)
                self.assertEqual(affected['verified_positive'], 10_000)
                self.assertTrue(affected['revoked'])
                self.assertFalse(affected['eligible'])
                self.assertNotIn(1, projection['confirmed_frontier'])

                for action in (lambda: append_attempt(
                        f, 'm1', second, 'reconfirm-revoked', 'confirmation',
                        {'grade': second, 'status': 'confirmed', 'long_run': h('long_run'),
                         'proof': h('confirm')}, 103),
                               lambda: append_attempt(
                        f, 'm1', second, 'retain-revoked', 'next_decision',
                        decision('retain'), 103),
                               lambda: append_attempt(
                        f, 'm1', second, 'next-revoked', 'next_decision',
                        decision('next_candidate'), 103)):
                    with self.assertRaises(Invalid):
                        action()
                    self.assertEqual(Journal(f.base, 'live').verify(), second)

                append_attempt(f, 'm1', second, 'hold-corrected', 'next_decision',
                               decision('hold'), 104)
                final_review = Review(
                    f.j.verify(), context()['release_id'], context()['build_id'],
                    context()['plan_id'], context()['plan_digest'], context()['registry_id'],
                    confirmations, frozenset())
                final = json.loads(f.j.project(final_review))
                self.assertTrue(final['history'][2]['eligible'])
                self.assertEqual(final['history'][2]['reported_confirmation'], 'confirmed')
                self.assertFalse(final['history'][0]['eligible'])
                self.assertTrue(final['history'][1]['revoked'])
                self.assertFalse(final['history'][1]['eligible'])
                self.assertEqual(Journal(f.base, 'live').verify(), f.j.verify())
    def test_correction_chain_binds_grade_records_and_survives_reopen(self):
        f = self.new('live')
        f.complete()
        old_grade = f.hashes['grade']
        old_confirmation = f.hashes['confirmation']
        old_review = f.review()
        self.assertTrue(f.row(old_review)['eligible'])

        # Use the same replacement payload twice: record identity still changes.
        replacement = grade(verified_positive=4, proof=h('corrected'))
        first = f.send('correction', {'reason': 'regrade-one',
                                      'supersedes': old_grade, 'grade': replacement})
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), first)
        f.j = reopened
        self.assertEqual(json.loads(reopened.project())['history'][0]['corrections'], 1)
        self.assertEqual(json.loads(reopened.project())['history'][0]['vu_per_min_ratio'], [120, 1])
        self.assertIsNone(json.loads(reopened.project())['history'][0]['reported_confirmation'])
        self.assertIsNone(json.loads(reopened.project())['history'][0]['next_decision'])

        first_confirmation = f.send('confirmation', {
            'grade': first, 'status': 'confirmed', 'long_run': h('long_run'),
            'proof': h('confirm')})
        f.confirmations.add(first_confirmation)
        f.close('retain')
        current_review = f.review()
        self.assertFalse(f.row(old_review)['eligible'])
        self.assertTrue(f.row(current_review)['eligible'])
        self.assertEqual(f.view(replace(current_review, confirmations=frozenset([old_confirmation])))['confirmed_frontier'], [])
        self.assertEqual(f.view(replace(current_review, confirmations=frozenset([first_confirmation])))['confirmed_frontier'], [1])

        second = f.send('correction', {'reason': 'regrade-two',
                                       'supersedes': first, 'grade': replacement})
        self.assertNotEqual(first, second)
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), second)
        f.j = reopened
        row = json.loads(reopened.project())['history'][0]
        self.assertEqual(row['corrections'], 2)
        self.assertEqual(row['vu_per_min_ratio'], [120, 1])
        self.assertIsNone(row['reported_confirmation'])
        self.assertIsNone(row['next_decision'])

        # Correct cause, deliberately wrong grade bindings: both reject atomically.
        for kind, data in (
                ('correction', {'reason': 'fork', 'supersedes': old_grade,
                                'grade': replacement}),
                ('confirmation', {'grade': first, 'status': 'confirmed',
                                  'long_run': h('long_run'), 'proof': h('confirm')})):
            checkpoint = reopened.verify()
            log = (f.path / 'events.jsonl').read_bytes()
            with self.subTest(kind=kind), self.assertRaises(Invalid):
                reopened.append(f.event(kind, data, cause=checkpoint))
            self.assertEqual(reopened.verify(), checkpoint)
            self.assertEqual((f.path / 'events.jsonl').read_bytes(), log)

        second_confirmation = f.send('confirmation', {
            'grade': second, 'status': 'confirmed', 'long_run': h('long_run'),
            'proof': h('confirm')})
        f.confirmations.add(second_confirmation)
        f.close('retain')
        latest = f.review()
        self.assertEqual(f.row()['corrections'], 2)
        self.assertEqual(f.row()['vu_per_min_ratio'], [120, 1])
        self.assertEqual(f.row(latest)['reported_confirmation'], 'confirmed')
        self.assertTrue(f.row(latest)['eligible'])
        self.assertFalse(f.row(old_review)['eligible'])
        self.assertEqual(f.view(replace(latest, confirmations=frozenset([old_confirmation])))['confirmed_frontier'], [])
        self.assertEqual(f.view(replace(latest, confirmations=frozenset([first_confirmation])))['confirmed_frontier'], [])
        self.assertEqual(f.view(replace(latest, confirmations=frozenset([second_confirmation])))['confirmed_frontier'], [1])

    def test_missing_private_evidence_across_grade_corrections_is_recoverable(self):
        f = self.new('live')

        # Give every historical grade and confirmation its own private object so
        # each missing-object case can be isolated without changing the journal.
        proof_bytes = {
            'original_grade': b'synthetic:original-grade-proof',
            'superseded_confirmation': b'synthetic:superseded-confirmation-proof',
            'intermediate_correction': b'synthetic:intermediate-correction-proof',
            'current_grade': b'synthetic:current-grade-proof',
            'current_confirmation': b'synthetic:current-confirmation-proof',
        }
        proofs = {name: f.j.put_raw(blob) for name, blob in proof_bytes.items()}
        f.dispatch()
        f.send('after', f.result())
        f.restore()
        original_grade = f.send('grade', grade(proof=proofs['original_grade']))
        superseded_confirmation = f.send('confirmation', {
            'grade': original_grade, 'status': 'confirmed', 'long_run': h('long_run'),
            'proof': proofs['superseded_confirmation']})
        f.confirmations.add(superseded_confirmation)
        first_grade = f.send('correction', {
            'reason': 'regrade-one', 'supersedes': original_grade,
            'grade': grade(verdict='fail', verified_positive=0,
                           proof=proofs['intermediate_correction'])})
        second_grade = f.send('correction', {
            'reason': 'regrade-two', 'supersedes': first_grade,
            'grade': grade(proof=proofs['current_grade'])})
        current_grade = second_grade
        # The second correction is the current grade. Confirm it with a separate
        # proof, then close the attempt and add an independent eligible control.
        current_confirmation = f.send('confirmation', {
            'grade': current_grade, 'status': 'confirmed', 'long_run': h('long_run'),
            'proof': proofs['current_confirmation']})
        f.confirmations.add(current_confirmation)
        f.close('retain')

        # Keep the second eligible attempt independent of every raw object used
        # by the corrected attempt, so losing one proof affects only its history.
        for tag in ('unrelated-grant', 'unrelated-lease', 'unrelated-entry',
                    'unrelated-armed', 'unrelated-binding', 'unrelated-basis',
                    'unrelated-readback', 'unrelated-restoration', 'unrelated-grade',
                    'unrelated-long-run', 'unrelated-confirmation'):
            f.j.put_raw(('synthetic:' + tag).encode())
        f.begin()
        f.send('decision', decision('measure_once', f.last))
        f.send('authority', {'status': 'granted', 'proof': h('unrelated-grant')})
        f.lease(proof=h('unrelated-lease'))
        f.send('snapshot', {'entry': h('unrelated-entry'), 'armed': h('unrelated-armed')})
        f.action(binding=h('unrelated-binding'))
        result = f.result()
        result['basis'] = h('unrelated-basis')
        result['result']['readback'] = h('unrelated-readback')
        f.send('after', result)
        f.send('restoration', {'status': 'match', 'readback': h('unrelated-entry'),
                               'proof': h('unrelated-restoration')})
        f.send('grade', grade(proof=h('unrelated-grade')))
        unrelated_confirmation = f.send('confirmation', {
            'grade': f.last, 'status': 'confirmed', 'long_run': h('unrelated-long-run'),
            'proof': h('unrelated-confirmation')})
        f.confirmations.add(unrelated_confirmation)
        f.close('retain')

        review = f.review()
        baseline = f.j.project(review)
        baseline_view = json.loads(baseline)
        self.assertEqual(baseline_view['confirmed_frontier'], [1, 2])
        self.assertTrue(all(row['eligible'] for row in baseline_view['history']))
        log = (f.path / 'events.jsonl').read_bytes()
        tip = (f.path / 'tip.json').read_bytes()
        expected_tip = f.j.verify()

        cases = ('original_grade', 'intermediate_correction', 'superseded_confirmation',
                 'current_grade', 'current_confirmation')
        for name in cases:
            with self.subTest(missing=name):
                raw_path = f.path / 'raw' / proofs[name]
                raw_path.unlink()
                reopened = Journal(f.base, 'live')
                with self.assertRaises(IntegrityError):
                    reopened.verify(expected_tip=expected_tip)
                projection = json.loads(reopened.project(review))
                damaged, control = projection['history']
                self.assertTrue(damaged['missing_raw'])
                self.assertFalse(damaged['eligible'])
                self.assertEqual(damaged['occupied_ns'], 2_000_000_000)
                self.assertEqual(damaged['vu_per_min_ratio'], [210, 1])
                self.assertFalse(control['missing_raw'])
                self.assertTrue(control['eligible'])
                self.assertEqual(projection['confirmed_frontier'], [2])

                self.assertEqual(reopened.put_raw(proof_bytes[name]), proofs[name])
                self.assertEqual(reopened.verify(expected_tip=expected_tip), expected_tip)
                self.assertEqual(reopened.project(review), baseline)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), log)
                self.assertEqual((f.path / 'tip.json').read_bytes(), tip)

    def test_grade_and_replacement_producers_cannot_confirm(self):
        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        f.restore()
        f.send('grade', grade(), producer='synthetic-original-grader')

        for producer in ('synthetic-controller', 'synthetic-worker',
                         'synthetic-original-grader'):
            with self.subTest(producer=producer):
                tip = f.j.verify()
                pending = f.row()['stage']
                prior_bytes = (f.path / 'events.jsonl').read_bytes()
                with self.assertRaises(Invalid):
                    f.send('confirmation', {'grade': tip, 'status': 'confirmed',
                                            'long_run': h('long_run'), 'proof': h('confirm')},
                           producer=producer)
                self.assertEqual(f.j.verify(), tip)
                self.assertEqual(f.row()['stage'], pending)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), prior_bytes)

        old_grade = f.last
        f.send('correction', {'reason': 'regrade', 'supersedes': old_grade,
                              'grade': grade(proof=h('corrected'))},
               producer='synthetic-replacement-grader')
        replacement_grade = f.last
        tip = f.j.verify()
        pending = f.row()['stage']
        prior_bytes = (f.path / 'events.jsonl').read_bytes()
        with self.assertRaises(Invalid):
            f.send('confirmation', {'grade': replacement_grade, 'status': 'confirmed',
                                    'long_run': h('long_run'), 'proof': h('confirm')},
                   producer='synthetic-replacement-grader')
        self.assertEqual(f.j.verify(), tip)
        self.assertEqual(f.row()['stage'], pending)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), prior_bytes)

        with self.assertRaises(Invalid):
            f.send('correction', {'reason': 'regrade', 'supersedes': replacement_grade,
                                  'grade': grade(proof=h('corrected'))},
                   producer='synthetic-worker')
        self.assertEqual(f.j.verify(), tip)
        self.assertEqual(f.row()['stage'], pending)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), prior_bytes)

        f.confirm()
        f.close('retain')
        closed_tip = f.j.verify()
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), closed_tip)
        self.assertEqual(reopened.records(), f.j.records())
        self.assertEqual(reopened.project(f.review()), f.j.project(f.review()))

    def test_corrected_disposition_blocks_conflicting_leases_until_closed(self):
        def complete_target(f, group, target):
            f.begin(device_group=group)
            f.request()
            f.lease(target_id=target)
            f.arm_snapshot()
            f.action()
            f.send('after', f.result())
            f.restore()
            f.send('grade', grade())
            f.confirm()
            f.close('retain')

        def close_correction(f, arm, correction):
            latest_arm, latest_last = f.arm, f.last
            f.arm, f.last = arm, correction
            f.close()
            f.arm, f.last = latest_arm, latest_last

        # Run both closure orders in isolated temporary fixture journals.
        for first_to_close in (1, 2):
            with self.subTest(first_to_close=first_to_close):
                f = self.new()
                complete_target(f, 'shared-group', 'target-a')
                complete_target(f, 'shared-group', 'target-b')
                corrections = {}
                for arm in (1, 2):
                    f.arm = arm
                    old_grade = next(r['digest'] for r in f.j.records()
                                     if r['event']['measurement_id'] == f'm{arm}' and
                                     r['event']['kind'] == 'grade')
                    prior = next(r['digest'] for r in f.j.records()
                                 if r['event']['measurement_id'] == f'm{arm}' and
                                 r['event']['kind'] == 'next_decision')
                    f.last = prior
                    corrections[arm] = f.send('correction', {
                        'reason': 'regrade', 'supersedes': old_grade,
                        'grade': grade(verdict='fail', proof=h('corrected'))},
                        measurement_id=f'm{arm}', cause=prior,
                        event_id=f'correction-{arm}')

                close_correction(f, first_to_close, corrections[first_to_close])
                tip = f.j.verify()
                reopened = Journal(f.base, 'fixture')
                self.assertEqual(reopened.verify(), tip)
                self.assertEqual(reopened.records(), f.j.records())
                self.assertEqual(reopened.project(f.review()), f.j.project(f.review()))

                # The still corrected attempt holds both its target and group.
                f.begin(device_group='shared-group')
                f.request()
                before = f.j.verify()
                with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                    f.lease(target_id='target-c')
                self.assertEqual(f.j.verify(), before)
                f.send('after', empty('no_run'))
                f.close()
                f.begin(device_group='other-group')
                f.request()
                before = f.j.verify()
                with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                    f.lease(target_id='target-' + ('a' if first_to_close == 2 else 'b'))
                self.assertEqual(f.j.verify(), before)
                f.send('after', empty('no_run'))
                f.close()

                # A nonconflicting group and target remain usable while one attempt is open.
                f.begin(device_group='unrelated-group')
                f.request()
                f.lease(target_id='unrelated-target')
                f.send('after', empty('interrupted'))
                f.send('restoration', {'status': 'unchanged', 'readback': None,
                                       'proof': h('restore')})
                f.close()

                other = 3 - first_to_close
                close_correction(f, other, corrections[other])
                f.begin(device_group='shared-group')
                f.request()
                f.lease(target_id='target-a', fence=3)
                f.send('after', empty('interrupted'))
                f.send('restoration', {'status': 'unchanged', 'readback': None,
                                       'proof': h('restore')})
                f.close()
                f.begin(device_group='other-group')
                f.request()
                with self.assertRaisesRegex(Invalid, 'lease or fence reuse'):
                    f.lease(target_id='target-a', fence=1)
                f.send('after', empty('no_run'))
                f.close()
                latest = f.j.verify()
                reopened = Journal(f.base, 'fixture')
                self.assertEqual(reopened.verify(), latest)
                self.assertEqual(reopened.records(), f.j.records())
                self.assertEqual(reopened.project(f.review()), f.j.project(f.review()))

        # Converse topology: distinct groups still conflict on the same target.
        f = self.new()
        complete_target(f, 'group-a', 'shared-target')
        complete_target(f, 'group-b', 'shared-target')
        correction = {}
        for arm in (1, 2):
            records = f.j.records()
            prior = next(r['digest'] for r in records
                         if r['event']['measurement_id'] == f'm{arm}' and
                         r['event']['kind'] == 'next_decision')
            old_grade = next(r['digest'] for r in records
                             if r['event']['measurement_id'] == f'm{arm}' and
                             r['event']['kind'] == 'grade')
            f.arm, f.last = arm, prior
            correction[arm] = f.send('correction', {
                'reason': 'regrade', 'supersedes': old_grade,
                'grade': grade(verdict='fail', proof=h('corrected'))},
                measurement_id=f'm{arm}', cause=prior,
                event_id=f'converse-correction-{arm}')
        f.arm = 3
        close_correction(f, 1, correction[1])
        f.begin(device_group='third-group')
        f.request()
        before = f.j.verify()
        with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
            f.lease(target_id='shared-target')
        self.assertEqual(f.j.verify(), before)
        f.send('after', empty('no_run'))
        f.close()
        close_correction(f, 2, correction[2])

    def test_exact_frontier_is_cohort_local(self):
        f = self.new('live')
        f.complete()
        f.complete(result=f.result(occupied_ns=1_999_999_999, peak_bytes=500))
        f.complete(result=f.result(peak_bytes=400))
        f.complete(before={'lane': 'different'}, result=f.result(peak_bytes=700))
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [2, 3, 4])

    def test_budget_edges_are_inclusive_and_projection_is_read_only_after_reopen(self):
        f = self.new('live')

        def complete(positive, occupied_ns, peak_bytes):
            f.dispatch()
            result = f.result(occupied_ns=occupied_ns, peak_bytes=peak_bytes)
            # The normal synthetic attempt interval is six seconds, enough for both edges.
            f.send('after', result)
            f.restore()
            f.send('grade', grade(verified_positive=positive))
            f.confirm()
            f.close('retain')

        points = (
            (1, 5_000_000_000, 1024),       # equality on both budget dimensions
            (20, 5_000_000_001, 1024),      # one nanosecond over occupied time
            (30, 5_000_000_000, 1025),      # one byte over peak memory
            (40, 5_000_000_001, 1025),      # both dimensions over budget
        )
        for positive, occupied_ns, peak_bytes in points:
            complete(positive, occupied_ns, peak_bytes)

        review = f.review()
        view = f.view(review)
        rows = view['history']
        self.assertEqual([row['eligible'] for row in rows], [True, False, False, False])
        self.assertEqual([row['occupied_ns'] for row in rows], [p[1] for p in points])
        self.assertEqual([row['peak_bytes'] for row in rows], [p[2] for p in points])
        expected_rates = []
        for positive, occupied_ns, _ in points:
            numerator = positive * 60_000_000_000
            divisor = gcd(numerator, occupied_ns)
            expected_rates.append([numerator // divisor, occupied_ns // divisor])
        self.assertEqual([row['vu_per_min_ratio'] for row in rows], expected_rates)
        # Point 2 would dominate point 1 if the occupied-time boundary admitted it.
        self.assertEqual(view['confirmed_frontier'], [1])

        tip = f.j.verify()
        before = (f.path / 'events.jsonl').read_bytes()
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(json.loads(reopened.project(review)), view)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), before)
        self.assertEqual(reopened.verify(), tip)

        fixture = self.new('fixture')
        fixture.complete(result=fixture.result(occupied_ns=5_000_000_000, peak_bytes=1024))
        fixture_row = fixture.row(fixture.review())
        self.assertFalse(fixture_row['eligible'])
        self.assertEqual(fixture.view(fixture.review())['confirmed_frontier'], [])

    def test_optional_resources_are_projected_without_private_readings(self):
        f = self.new('live')
        f.complete(result=f.result(occupied_ns=2_000_000_000, peak_bytes=500))
        omitted = (
            ('engine_ns', None),
            ('operator_ns', None),
            ('peak_bytes', None),
        )
        for field, value in omitted:
            resources = f.result(occupied_ns=1_000_000_000, peak_bytes=100)['result']['resources']
            resources[field] = value
            f.complete(result=f.result(**resources))

        # Explicit zeroes are observations, and remain eligible under the same review.
        f.complete(result=f.result(engine_ns=0, operator_ns=0, peak_bytes=0,
                                   occupied_ns=2_000_000_000))
        # Private counters span their integer domains without affecting the public view.
        f.complete(result=f.result(energy_uj=2**64 - 1, energy_domain='synthetic',
                                   temperature_mc=-(2**63), tokens=2**64 - 1))
        f.complete(result=f.result(energy_uj=0, energy_domain='synthetic',
                                   temperature_mc=2**63 - 1, tokens=0))

        review = f.review()
        view = f.view(review)
        rows = view['history']
        self.assertEqual([row['eligible'] for row in rows],
                         [True, False, False, False, True, True, True])
        self.assertEqual([row['peak_bytes'] for row in rows], [500, 100, 100, None, 0, 500, 500])
        # Missing required counters on the apparently faster attempts cannot displace row 1.
        self.assertEqual(view['confirmed_frontier'], [5])
        for row in rows:
            for private_field in ('energy_uj', 'energy_domain', 'temperature_mc', 'tokens',
                                  'engine_ns', 'operator_ns'):
                self.assertNotIn(private_field, row)

        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.project(review), f.j.project(review))

        # Signed and unsigned one-past-the-limit values are rejected without moving the tip.
        invalid = ({'temperature_mc': 2**63}, {'temperature_mc': -(2**63) - 1},
                   {'energy_uj': 2**64}, {'tokens': 2**64}, {'peak_bytes': 2**64})
        for change in invalid:
            f.dispatch()
            tip = f.j.verify()
            resources = {'energy_uj': 0, 'energy_domain': 'synthetic'}
            resources.update(change)
            with self.subTest(change=change), self.assertRaises(Invalid):
                f.send('after', f.result(**resources))
            self.assertEqual(f.j.verify(), tip)
            f.send('after', f.result())
            f.restore()
            f.send('grade', grade())
            f.confirm()
            f.close('retain')

    def test_valid_large_count_rebuilds_without_float_rounding(self):
        f = self.new()
        n = 2**63 - 1
        f.complete(grading=grade(verified_positive=n), result=f.result(occupied_ns=123457))
        scale = gcd(n * 60_000_000_000, 123457)
        self.assertEqual(f.row()['vu_per_min_ratio'], [n * 60_000_000_000 // scale, 123457 // scale])

    def test_wire_integer_domains_and_rejected_append_retry(self):
        f = self.new()
        lo, hi = -(2**63), 2**63 - 1
        umax = 2**64 - 1

        # Canonical JSON has room for derived wide integers; event fields keep
        # their individually declared signed, unsigned, and positive domains.
        self.assertEqual(canonical({'derived': 2**64}), b'{"derived":18446744073709551616}')
        accepted_before = context()
        accepted_before['requested'] = treatment()
        accepted_before['requested']['parameters'] = {'low': lo, 'high': hi}
        accepted_before['seeds'] = {'edge': umax}
        accepted_before['budget'] = {'occupied_ns': umax, 'peak_bytes': umax}
        validate(f.event('before', accepted_before))
        for value in (lo - 1, hi + 1, True, None):
            bad = {**accepted_before, 'requested': {'profile': 'synthetic-private',
                                                     'parameters': {'x': value}}}
            with self.subTest(setting=value), self.assertRaises(Invalid):
                validate(f.event('before', bad))
        for value in (umax + 1, -1, True, None):
            bad = {**accepted_before, 'seeds': {'edge': value}}
            with self.subTest(seed=value), self.assertRaises(Invalid):
                validate(f.event('before', bad))
        for value in (0, umax + 1, True, None):
            bad = {**accepted_before, 'budget': {'occupied_ns': value, 'peak_bytes': 1}}
            with self.subTest(budget=value), self.assertRaises(Invalid):
                validate(f.event('before', bad))

        accepted_result = f.result(occupied_ns=umax, peak_bytes=umax, engine_ns=umax,
                                   operator_ns=umax, energy_uj=umax,
                                   energy_domain='synthetic', temperature_mc=lo, tokens=umax)
        validate(f.event('after', accepted_result))
        accepted_grade = grade(verified_positive=umax, negative_failures=umax,
                               uncertainty={'samples': umax, 'method': 'synthetic-method',
                                            'relative_ppm': umax})
        validate(f.event('grade', accepted_grade))
        for value in (lo - 1, hi + 1, True):
            data = f.result(energy_uj=0, energy_domain='synthetic', temperature_mc=value)
            with self.subTest(temperature=value), self.assertRaises(Invalid):
                validate(f.event('after', data))
        for field in ('energy_uj', 'tokens', 'peak_bytes', 'engine_ns', 'operator_ns'):
            for value in (umax + 1, -1, True):
                resources = {'energy_uj': 0, 'energy_domain': 'synthetic', field: value}
                data = f.result(**resources)
                with self.subTest(field=field, value=value), self.assertRaises(Invalid):
                    validate(f.event('after', data))
        for field in ('verified_positive', 'negative_failures'):
            for value in (umax + 1, -1, True):
                with self.subTest(field=field, value=value), self.assertRaises(Invalid):
                    validate(f.event('grade', grade(**{field: value})))
        for field, value in (('samples', 0), ('samples', umax + 1),
                             ('samples', True), ('relative_ppm', umax + 1),
                             ('relative_ppm', -1), ('relative_ppm', True)):
            uncertainty = {'samples': 1, 'method': 'synthetic-method', 'relative_ppm': 1}
            uncertainty[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(Invalid):
                validate(f.event('grade', grade(uncertainty=uncertainty)))

        # Optional observations accept explicit null, while energy's domain is
        # null only when the energy reading itself is null.
        validate(f.event('after', f.result(energy_uj=None, energy_domain=None,
                                           temperature_mc=None, tokens=None, peak_bytes=None,
                                           engine_ns=None, operator_ns=None)))
        for data in (f.result(energy_uj=0, energy_domain=None),
                     f.result(energy_uj=None, energy_domain='synthetic')):
            with self.assertRaises(Invalid):
                validate(f.event('after', data))

        # A rejected append leaves the tip and event ID available for a corrected
        # retry. Reopen to verify the stored integer edges survive exactly.
        f.dispatch()
        event_id = 'range-after-retry'
        retry_result = f.result(energy_uj=umax, energy_domain='synthetic',
                                temperature_mc=lo, tokens=umax)
        good_after = f.event('after', retry_result, event_id=event_id)
        bad_after = {**good_after, 'data': f.result(energy_uj=0, energy_domain='synthetic',
                                                    temperature_mc=hi + 1)}
        tip = f.j.verify()
        records = f.j.records()
        with self.assertRaises(Invalid):
            f.j.append(bad_after)
        self.assertEqual(f.j.verify(), tip)
        self.assertEqual(f.j.records(), records)
        f.j.append(good_after)
        reopened = Journal(f.base, f.realm)
        self.assertEqual(reopened.verify(), f.j.verify())
        stored = next(record['event'] for record in reopened.records()
                      if record['event']['event_id'] == event_id)
        resources = stored['data']['result']['resources']
        self.assertEqual(resources['temperature_mc'], lo)
        self.assertEqual(resources['energy_uj'], umax)
        self.assertEqual(resources['tokens'], umax)

        # The derived rate exceeds 64 bits even though its source count is a legal
        # unsigned event field; independently reduce using integer arithmetic.
        count, elapsed = umax, 123457
        scale = gcd(count * 60_000_000_000, elapsed)
        f2 = self.new()
        f2.complete(grading=grade(verified_positive=count),
                    result=f2.result(occupied_ns=elapsed))
        row = f2.row()
        self.assertEqual(row['vu_per_min_ratio'],
                         [count * 60_000_000_000 // scale, elapsed // scale])
        self.assertGreater(row['vu_per_min_ratio'][0], umax)

    def test_exact_frontier_ties_and_float_near_rates(self):
        f = self.new('live')
        # Equal rate and memory is a tie; an exactly faster point with more memory
        # and a slower point with less memory are both nondominated.
        f.complete(grading=grade(verified_positive=1), result=f.result(occupied_ns=300, peak_bytes=100))
        f.complete(grading=grade(verified_positive=2), result=f.result(occupied_ns=600, peak_bytes=100))
        f.complete(grading=grade(verified_positive=2), result=f.result(occupied_ns=300, peak_bytes=200))
        f.complete(grading=grade(verified_positive=1), result=f.result(occupied_ns=400, peak_bytes=50))
        rows = f.view(f.review())['history']
        self.assertEqual([r['vu_per_min_ratio'] for r in rows],
                         [[200_000_000, 1], [200_000_000, 1],
                          [400_000_000, 1], [150_000_000, 1]])
        self.assertEqual([r['eligible'] for r in rows], [True] * 4)
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [1, 2, 3, 4])

        # These ratios become the same IEEE float, but exact integer arithmetic
        # keeps the slightly faster second point and rejects the first.
        g = self.new('live')
        n = 2**54
        g.complete(grading=grade(verified_positive=n),
                   result=g.result(occupied_ns=2_000_000_000, peak_bytes=100))
        g.complete(grading=grade(verified_positive=n + 1),
                   result=g.result(occupied_ns=2_000_000_000, peak_bytes=100))
        rows = g.view(g.review())['history']
        self.assertEqual([r['vu_per_min_ratio'] for r in rows],
                         [[30 * n, 1], [30 * (n + 1), 1]])
        self.assertEqual([r['eligible'] for r in rows], [True, True])
        self.assertEqual(float(rows[0]['vu_per_min_ratio'][0] / rows[0]['vu_per_min_ratio'][1]),
                         float(rows[1]['vu_per_min_ratio'][0] / rows[1]['vu_per_min_ratio'][1]))
        self.assertEqual(g.view(g.review())['confirmed_frontier'], [2])

    def test_frontier_cohorts_vary_one_comparable_input(self):
        f = self.new('live')
        f.complete(grading=grade(verified_positive=7), result=f.result(occupied_ns=2_000_000_000, peak_bytes=500))
        variations = (
            {'model': {**context()['model'], 'revision': h('other-revision')}},
            {'environment_sha256': h('other-environment')},
            {'controller_sha256': h('other-controller')},
            {'seeds': {'draw': 18}},
            {'inputs': {'work': h('other-input')}},
            {'device_group': 'other-group'},
            {'budget': {'occupied_ns': 4_000_000_000, 'peak_bytes': 1024}},
        )
        for change in variations:
            with self.subTest(change=change):
                f.complete(before=change,
                           grading=grade(verified_positive=1),
                           result=f.result(occupied_ns=4_000_000_000, peak_bytes=900))
        f.complete(grading=grade(rubric=h('other-rubric'), verified_positive=1),
                   result=f.result(occupied_ns=4_000_000_000, peak_bytes=900))
        # A slower eligible point in each distinct cohort survives its local frontier.
        self.assertEqual(f.view(f.review())['confirmed_frontier'], list(range(1, 10)))

    def test_first_intent_ordinals_survive_reopen_and_review_confirmation_removal(self):
        f = self.new('live')
        f.complete(grading=grade(verified_positive=1),
                   result=f.result(occupied_ns=2_000_000_000, peak_bytes=100))
        f.complete(grading=grade(verified_positive=2),
                   result=f.result(occupied_ns=2_000_000_000, peak_bytes=100))
        f.complete(grading=grade(verified_positive=1),
                   result=f.result(occupied_ns=2_000_000_000, peak_bytes=100))
        tip = f.j.verify()
        before = (f.path / 'events.jsonl').read_bytes()
        review = f.review()
        self.assertEqual(f.view(review)['confirmed_frontier'], [2])
        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(__import__('json').loads(reopened.project(review))['confirmed_frontier'], [2])

        # Removing only the dominant point's confirmation from the trusted snapshot
        # restores the previously dominated point without changing journal bytes.
        records = reopened.records()
        dominant_confirmation = next(r['digest'] for r in records
                                     if r['event']['kind'] == 'confirmation'
                                     and r['event']['measurement_id'] == 'm2')
        reduced = replace(review, confirmations=frozenset(f.confirmations - {dominant_confirmation}))
        self.assertEqual(__import__('json').loads(reopened.project(reduced))['confirmed_frontier'], [1, 3])
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), before)

    def test_withdrawing_dominant_point_reprojects_one_cohort(self):
        f = self.new('live')
        f.j.put_raw(b'synthetic:leader-only-binding')

        def complete(positive, occupied_ns, peak_bytes, *, binding=h('binding'), before=None):
            f.begin(**(before or {}))
            f.request()
            f.lease()
            f.arm_snapshot()
            f.action(binding=binding)
            f.send('after', f.result(occupied_ns=occupied_ns, peak_bytes=peak_bytes))
            f.restore()
            f.send('grade', grade(verified_positive=positive))
            f.confirm()
            f.close('retain')
            return f.hashes['confirmation']

        leader_confirmation = complete(10, 4_000_000_000, 100,
                                       binding=h('leader-only-binding'))  # 150 units/minute
        first_confirmation = complete(8, 4_000_000_000, 200)  # 120; more memory
        second_confirmation = complete(6, 4_000_000_000, 150)  # 90; less memory
        complete(5, 4_000_000_000, 250)  # dominated by either alternative
        complete(1, 4_000_000_000, 500,
                 before={'device_group': 'independent-group'})

        review = f.review()
        self.assertEqual(f.view(review)['confirmed_frontier'], [1, 5])
        tip = f.j.verify()
        original_bytes = (f.path / 'events.jsonl').read_bytes()
        records = f.j.records()

        # Missing approval is distinct from a revoked commitment in history.
        without_leader_approval = replace(
            review, confirmations=frozenset(review.confirmations - {leader_confirmation}))
        approval_view = json.loads(f.j.project(without_leader_approval))
        self.assertEqual(approval_view['confirmed_frontier'], [2, 3, 5])
        self.assertEqual(approval_view['history'][0]['eligible'], False)
        self.assertEqual(approval_view['history'][0]['revoked'], False)

        leader_binding = h('leader-only-binding')
        revoked_leader = replace(review, revoked=frozenset([leader_binding]))
        revoked_view = json.loads(f.j.project(revoked_leader))
        self.assertEqual(revoked_view['confirmed_frontier'], [2, 3, 5])
        self.assertEqual(revoked_view['history'][0]['eligible'], False)
        self.assertEqual(revoked_view['history'][0]['revoked'], True)

        without_first_alternative = replace(
            review, confirmations=frozenset(
                review.confirmations - {leader_confirmation, first_confirmation}))
        self.assertEqual(json.loads(f.j.project(without_first_alternative))['confirmed_frontier'], [3, 5])
        self.assertIn(second_confirmation, review.confirmations)

        reopened = Journal(f.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        self.assertEqual(json.loads(reopened.project(without_leader_approval))['confirmed_frontier'],
                         [2, 3, 5])
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), original_bytes)
        self.assertEqual(reopened.records(), records)
        self.assertEqual(json.loads(reopened.project(review))['confirmed_frontier'], [1, 5])
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), original_bytes)


class RawReferenceClassificationTests(Synthetic):
    _SHA_RE = re.compile(r'[0-9a-f]{64}')

    def _digests(self, value):
        found = []
        if type(value) is dict:
            for key, item in value.items():
                if type(key) is str and self._SHA_RE.fullmatch(key):
                    found.append(key)
                found.extend(self._digests(item))
        elif type(value) is list:
            for item in value:
                found.extend(self._digests(item))
        elif type(value) is str and self._SHA_RE.fullmatch(value):
            found.append(value)
        return found

    def _envelope(self, kind, data, *, cause=None, index=1):
        producer = {
            'before': 'synthetic-controller',
            'decision': 'synthetic-controller',
            'next_decision': 'synthetic-controller',
            'action': 'synthetic-worker',
            'grade': 'synthetic-grader',
            'correction': 'synthetic-grader',
            'confirmation': 'synthetic-reviewer',
        }.get(kind, 'synthetic-witness')
        return {
            'schema': VERSION,
            'event_id': f'raw-class-{kind}-{index}',
            'measurement_id': f'm-raw-class-{index}',
            'kind': kind,
            'producer': producer,
            'cause': cause,
            'utc': '2026-01-01T00:00:01.123456Z',
            'clock_id': 'synthetic-clock',
            'monotonic_ns': index * 1_000_000_000,
            'data': data,
        }

    def _resources(self):
        return {
            'engine_ns': 100,
            'occupied_ns': 2_000_000_000,
            'operator_ns': 200,
            'peak_bytes': 500,
            'energy_uj': None,
            'energy_domain': None,
            'temperature_mc': None,
            'tokens': None,
        }

    def _raw_files(self, flow):
        return {p.name for p in (flow.path / 'raw').iterdir()}

    def _store_raw(self, flow, tag, tracked=None):
        key = flow.j.put_raw(('synthetic:' + tag).encode())
        self.assertEqual(key, h(tag))
        if tracked is not None:
            tracked.add(key)
        return key

    def test_all_payload_kinds_classify_private_raw_refs_and_external_commitments(self):
        before_with_release = {
            **context(),
            'plan_digest': h('cls-before-plan'),
            'registry_id': h('cls-before-registry'),
            'build_id': h('cls-before-build'),
            'release_id': h('cls-before-release'),
            'controller_sha256': h('cls-before-controller'),
            'inputs': {'work': h('cls-before-in-1'), 'calibration': h('cls-before-in-2')},
            'environment_sha256': h('cls-before-env'),
            'model': {'route': 'synthetic-model', 'revision': h('cls-before-rev')},
        }
        before_without_release = {
            **context(),
            'plan_digest': h('cls-before-nr-plan'),
            'registry_id': h('cls-before-nr-registry'),
            'build_id': h('cls-before-nr-build'),
            'release_id': None,
            'controller_sha256': h('cls-before-nr-controller'),
            'inputs': {'work': h('cls-before-nr-in-1'), 'reference': h('cls-before-nr-in-2')},
            'environment_sha256': h('cls-before-nr-env'),
            'model': {'route': 'synthetic-model', 'revision': h('cls-before-nr-rev')},
        }

        cases = [
            (
                'before-with-release',
                self._envelope('before', before_with_release, cause=None, index=1),
                set(),
                {
                    h('cls-before-plan'), h('cls-before-registry'), h('cls-before-build'),
                    h('cls-before-release'), h('cls-before-controller'), h('cls-before-in-1'),
                    h('cls-before-in-2'), h('cls-before-env'), h('cls-before-rev'),
                },
            ),
            (
                'before-without-release',
                self._envelope('before', before_without_release, cause=None, index=2),
                set(),
                {
                    h('cls-before-nr-plan'), h('cls-before-nr-registry'), h('cls-before-nr-build'),
                    h('cls-before-nr-controller'), h('cls-before-nr-in-1'),
                    h('cls-before-nr-in-2'), h('cls-before-nr-env'), h('cls-before-nr-rev'),
                },
            ),
            (
                'decision',
                self._envelope(
                    'decision',
                    decision('measure_once', h('cls-dec-in-1'), h('cls-dec-in-2')),
                    cause=h('cls-dec-cause'),
                    index=3,
                ),
                set(),
                {h('cls-dec-cause'), h('cls-dec-in-1'), h('cls-dec-in-2')},
            ),
            (
                'authority-granted',
                self._envelope(
                    'authority',
                    {'status': 'granted', 'proof': h('cls-auth-grant-proof')},
                    cause=h('cls-auth-grant-cause'),
                    index=4,
                ),
                {h('cls-auth-grant-proof')},
                {h('cls-auth-grant-cause')},
            ),
            (
                'authority-denied',
                self._envelope(
                    'authority',
                    {'status': 'denied', 'proof': h('cls-auth-deny-proof')},
                    cause=h('cls-auth-deny-cause'),
                    index=5,
                ),
                {h('cls-auth-deny-proof')},
                {h('cls-auth-deny-cause')},
            ),
            (
                'authority-missing',
                self._envelope(
                    'authority',
                    {'status': 'missing', 'proof': None},
                    cause=h('cls-auth-miss-cause'),
                    index=6,
                ),
                set(),
                {h('cls-auth-miss-cause')},
            ),
            (
                'lease',
                self._envelope(
                    'lease',
                    {'lease_id': 'l-cls', 'target_id': 'synthetic-target',
                     'boot_id': 'synthetic-boot', 'fence': 1, 'proof': h('cls-lease-proof')},
                    cause=h('cls-lease-cause'),
                    index=7,
                ),
                {h('cls-lease-proof')},
                {h('cls-lease-cause')},
            ),
            (
                'snapshot',
                self._envelope(
                    'snapshot',
                    {'entry': h('cls-snap-entry'), 'armed': h('cls-snap-armed')},
                    cause=h('cls-snap-cause'),
                    index=8,
                ),
                {h('cls-snap-entry'), h('cls-snap-armed')},
                {h('cls-snap-cause')},
            ),
            (
                'action',
                self._envelope(
                    'action',
                    {'job_id': 'j-cls', 'binding': h('cls-act-binding'), 'resolved': treatment()},
                    cause=h('cls-act-cause'),
                    index=9,
                ),
                {h('cls-act-binding')},
                {h('cls-act-cause')},
            ),
            (
                'after-completed',
                self._envelope(
                    'after',
                    {
                        'outcome': 'completed',
                        'origin': 'measured_here',
                        'reason': None,
                        'basis': h('cls-after-comp-basis'),
                        'result': {
                            'observed': treatment(),
                            'readback': h('cls-after-comp-readback'),
                            'resources': self._resources(),
                        },
                    },
                    cause=h('cls-after-comp-cause'),
                    index=10,
                ),
                {h('cls-after-comp-basis'), h('cls-after-comp-readback')},
                {h('cls-after-comp-cause')},
            ),
            (
                'after-reported-estimated',
                self._envelope(
                    'after',
                    {
                        'outcome': 'reported',
                        'origin': 'estimated',
                        'reason': None,
                        'basis': h('cls-after-est-basis'),
                        'result': {
                            'observed': None,
                            'readback': None,
                            'resources': self._resources(),
                        },
                    },
                    cause=h('cls-after-est-cause'),
                    index=11,
                ),
                {h('cls-after-est-basis')},
                {h('cls-after-est-cause')},
            ),
            (
                'after-reported-source-verified',
                self._envelope(
                    'after',
                    {
                        'outcome': 'reported',
                        'origin': 'source_verified',
                        'reason': None,
                        'basis': h('cls-after-src-basis'),
                        'result': None,
                    },
                    cause=h('cls-after-src-cause'),
                    index=12,
                ),
                {h('cls-after-src-basis')},
                {h('cls-after-src-cause')},
            ),
            (
                'after-interrupted-unknown',
                self._envelope(
                    'after',
                    empty('interrupted'),
                    cause=h('cls-after-unk-cause'),
                    index=13,
                ),
                set(),
                {h('cls-after-unk-cause')},
            ),
            (
                'restoration-match',
                self._envelope(
                    'restoration',
                    {'status': 'match', 'readback': h('cls-rest-match-rb'),
                     'proof': h('cls-rest-match-proof')},
                    cause=h('cls-rest-match-cause'),
                    index=14,
                ),
                {h('cls-rest-match-rb'), h('cls-rest-match-proof')},
                {h('cls-rest-match-cause')},
            ),
            (
                'restoration-unchanged',
                self._envelope(
                    'restoration',
                    {'status': 'unchanged', 'readback': None, 'proof': h('cls-rest-unch-proof')},
                    cause=h('cls-rest-unch-cause'),
                    index=15,
                ),
                {h('cls-rest-unch-proof')},
                {h('cls-rest-unch-cause')},
            ),
            (
                'restoration-unknown',
                self._envelope(
                    'restoration',
                    {'status': 'unknown', 'readback': None, 'proof': None},
                    cause=h('cls-rest-unk-cause'),
                    index=16,
                ),
                set(),
                {h('cls-rest-unk-cause')},
            ),
            (
                'recovery-with-readback',
                self._envelope(
                    'recovery',
                    {'clearance': h('cls-rec-clr'), 'readback': h('cls-rec-rb'),
                     'proof': h('cls-rec-proof')},
                    cause=h('cls-rec-cause'),
                    index=17,
                ),
                {h('cls-rec-clr'), h('cls-rec-rb'), h('cls-rec-proof')},
                {h('cls-rec-cause')},
            ),
            (
                'recovery-without-readback',
                self._envelope(
                    'recovery',
                    {'clearance': h('cls-rec-nr-clr'), 'readback': None,
                     'proof': h('cls-rec-nr-proof')},
                    cause=h('cls-rec-nr-cause'),
                    index=18,
                ),
                {h('cls-rec-nr-clr'), h('cls-rec-nr-proof')},
                {h('cls-rec-nr-cause')},
            ),
            (
                'grade',
                self._envelope(
                    'grade',
                    grade(rubric=h('cls-grade-rubric'), proof=h('cls-grade-proof')),
                    cause=h('cls-grade-cause'),
                    index=19,
                ),
                {h('cls-grade-proof')},
                {h('cls-grade-cause'), h('cls-grade-rubric')},
            ),
            (
                'correction',
                self._envelope(
                    'correction',
                    {
                        'supersedes': h('cls-corr-supersedes'),
                        'reason': 'synthetic-regrade',
                        'grade': grade(rubric=h('cls-corr-rubric'), proof=h('cls-corr-proof')),
                    },
                    cause=h('cls-corr-cause'),
                    index=20,
                ),
                {h('cls-corr-proof')},
                {h('cls-corr-cause'), h('cls-corr-supersedes'), h('cls-corr-rubric')},
            ),
            (
                'confirmation-confirmed',
                self._envelope(
                    'confirmation',
                    {
                        'grade': h('cls-conf-c-grade'),
                        'status': 'confirmed',
                        'long_run': h('cls-conf-c-longrun'),
                        'proof': h('cls-conf-c-proof'),
                    },
                    cause=h('cls-conf-c-cause'),
                    index=21,
                ),
                {h('cls-conf-c-longrun'), h('cls-conf-c-proof')},
                {h('cls-conf-c-cause'), h('cls-conf-c-grade')},
            ),
            (
                'confirmation-unconfirmed-proof-only',
                self._envelope(
                    'confirmation',
                    {
                        'grade': h('cls-conf-up-grade'),
                        'status': 'unconfirmed',
                        'long_run': None,
                        'proof': h('cls-conf-up-proof'),
                    },
                    cause=h('cls-conf-up-cause'),
                    index=22,
                ),
                {h('cls-conf-up-proof')},
                {h('cls-conf-up-cause'), h('cls-conf-up-grade')},
            ),
            (
                'confirmation-unconfirmed-long-run-only',
                self._envelope(
                    'confirmation',
                    {
                        'grade': h('cls-conf-ul-grade'),
                        'status': 'unconfirmed',
                        'long_run': h('cls-conf-ul-longrun'),
                        'proof': None,
                    },
                    cause=h('cls-conf-ul-cause'),
                    index=23,
                ),
                {h('cls-conf-ul-longrun')},
                {h('cls-conf-ul-cause'), h('cls-conf-ul-grade')},
            ),
            (
                'confirmation-unconfirmed-none',
                self._envelope(
                    'confirmation',
                    {
                        'grade': h('cls-conf-un-grade'),
                        'status': 'unconfirmed',
                        'long_run': None,
                        'proof': None,
                    },
                    cause=h('cls-conf-un-cause'),
                    index=24,
                ),
                set(),
                {h('cls-conf-un-cause'), h('cls-conf-un-grade')},
            ),
            (
                'next-decision',
                self._envelope(
                    'next_decision',
                    decision('retain', h('cls-nd-in-1'), h('cls-nd-in-2')),
                    cause=h('cls-nd-cause'),
                    index=25,
                ),
                set(),
                {h('cls-nd-cause'), h('cls-nd-in-1'), h('cls-nd-in-2')},
            ),
            (
                'revoke',
                self._envelope(
                    'revoke',
                    {'reason': 'synthetic-revoke', 'proof': h('cls-rev-proof')},
                    cause=h('cls-rev-cause'),
                    index=26,
                ),
                {h('cls-rev-proof')},
                {h('cls-rev-cause')},
            ),
        ]

        covered_kinds = set()
        for label, event, expected_raw, expected_external in cases:
            with self.subTest(case=label):
                covered_kinds.add(event['kind'])
                validate(event)
                found = self._digests(event)
                self.assertEqual(len(found), len(set(found)))
                self.assertTrue(expected_raw.isdisjoint(expected_external))
                self.assertEqual(raw_refs(event), expected_raw)
                self.assertEqual(set(found), expected_raw | expected_external)

        self.assertEqual(covered_kinds, set(PAYLOADS))

    def test_repeated_raw_references_deduplicate_without_absorbing_external_digests(self):
        cases = [
            (
                'snapshot-repeated',
                self._envelope(
                    'snapshot',
                    {'entry': h('rep-snap'), 'armed': h('rep-snap')},
                    cause=h('rep-snap-cause'),
                    index=1,
                ),
                {h('rep-snap')},
                {h('rep-snap-cause')},
            ),
            (
                'after-repeated',
                self._envelope(
                    'after',
                    {
                        'outcome': 'completed',
                        'origin': 'measured_here',
                        'reason': None,
                        'basis': h('rep-after'),
                        'result': {
                            'observed': treatment(),
                            'readback': h('rep-after'),
                            'resources': self._resources(),
                        },
                    },
                    cause=h('rep-after-cause'),
                    index=2,
                ),
                {h('rep-after')},
                {h('rep-after-cause')},
            ),
            (
                'restoration-repeated',
                self._envelope(
                    'restoration',
                    {'status': 'match', 'readback': h('rep-rest'), 'proof': h('rep-rest')},
                    cause=h('rep-rest-cause'),
                    index=3,
                ),
                {h('rep-rest')},
                {h('rep-rest-cause')},
            ),
            (
                'recovery-all-repeated',
                self._envelope(
                    'recovery',
                    {'clearance': h('rep-rec-all'), 'readback': h('rep-rec-all'),
                     'proof': h('rep-rec-all')},
                    cause=h('rep-rec-all-cause'),
                    index=4,
                ),
                {h('rep-rec-all')},
                {h('rep-rec-all-cause')},
            ),
            (
                'recovery-clearance-equals-proof',
                self._envelope(
                    'recovery',
                    {'clearance': h('rep-rec-shared'), 'readback': h('rep-rec-other'),
                     'proof': h('rep-rec-shared')},
                    cause=h('rep-rec-part-cause'),
                    index=5,
                ),
                {h('rep-rec-shared'), h('rep-rec-other')},
                {h('rep-rec-part-cause')},
            ),
            (
                'confirmation-repeated',
                self._envelope(
                    'confirmation',
                    {
                        'grade': h('rep-conf-grade'),
                        'status': 'confirmed',
                        'long_run': h('rep-conf-shared'),
                        'proof': h('rep-conf-shared'),
                    },
                    cause=h('rep-conf-cause'),
                    index=6,
                ),
                {h('rep-conf-shared')},
                {h('rep-conf-cause'), h('rep-conf-grade')},
            ),
        ]

        for label, event, expected_raw, expected_external in cases:
            with self.subTest(case=label):
                validate(event)
                self.assertTrue(expected_raw.isdisjoint(expected_external))
                self.assertEqual(raw_refs(event), expected_raw)
                self.assertEqual(set(self._digests(event)), expected_raw | expected_external)

        f = self.new(seed_proofs=False)
        f.begin()
        f.send('decision', decision('measure_once', f.last))
        grant = self._store_raw(f, 'dedup-grant')
        f.send('authority', {'status': 'granted', 'proof': grant})
        lease_proof = self._store_raw(f, 'dedup-lease')
        f.lease(proof=lease_proof)

        snap_shared = h('dedup-snap-shared')
        snap_data = {'entry': snap_shared, 'armed': snap_shared}
        snap_event = f.event('snapshot', snap_data)
        self.assertEqual(raw_refs(snap_event), {snap_shared})
        tip_before_snap = f.j.verify()
        with self.assertRaisesRegex(Invalid, 'missing raw evidence'):
            f.j.append(snap_event)
        self.assertEqual(f.j.verify(expected_tip=tip_before_snap), tip_before_snap)
        self.assertEqual(f.j.put_raw(b'synthetic:dedup-snap-shared'), snap_shared)
        snap_tip = f.send('snapshot', snap_data)
        self.assertNotEqual(snap_tip, tip_before_snap)
        self.assertEqual(f.j.verify(expected_tip=snap_tip), snap_tip)

        binding = self._store_raw(f, 'dedup-binding')
        f.action(binding=binding)

        after_shared = h('dedup-after-shared')
        after_data = f.result()
        after_data['basis'] = after_shared
        after_data['result']['readback'] = after_shared
        after_event = f.event('after', after_data)
        self.assertEqual(raw_refs(after_event), {after_shared})
        tip_before_after = f.j.verify()
        with self.assertRaisesRegex(Invalid, 'missing raw evidence'):
            f.j.append(after_event)
        self.assertEqual(f.j.verify(expected_tip=tip_before_after), tip_before_after)
        self.assertEqual(f.j.put_raw(b'synthetic:dedup-after-shared'), after_shared)
        after_tip = f.send('after', after_data)
        self.assertNotEqual(after_tip, tip_before_after)

        reopened = Journal(f.base, f.realm)
        self.assertEqual(reopened.verify(expected_tip=after_tip), after_tip)
        self.assertEqual(
            self._raw_files(f),
            {grant, lease_proof, snap_shared, binding, after_shared},
        )

    def test_external_commitments_and_event_links_never_require_private_raw_files(self):
        f = self.new(seed_proofs=False)
        stored_raw = set()
        external_digests = set()

        def before_changes(tag, *, include_release=True):
            changes = {
                'plan_digest': h(f'{tag}-plan'),
                'registry_id': h(f'{tag}-registry'),
                'build_id': h(f'{tag}-build'),
                'release_id': h(f'{tag}-release') if include_release else None,
                'controller_sha256': h(f'{tag}-controller'),
                'inputs': {'work': h(f'{tag}-in-1'), 'reference': h(f'{tag}-in-2')},
                'environment_sha256': h(f'{tag}-env'),
                'model': {'route': 'synthetic-model', 'revision': h(f'{tag}-rev')},
            }
            external_digests.update(self._digests(changes))
            return changes

        # Attempt 1: full lifecycle including correction and confirmation.
        before1 = f.begin(**before_changes('ext-a1', include_release=True))
        external_digests.add(before1)
        self.assertEqual(self._raw_files(f), set())
        self.assertEqual(f.j.verify(), before1)

        a1_dec_extra = h('ext-a1-dec-input')
        external_digests.add(a1_dec_extra)
        dec1 = f.send('decision', decision('measure_once', f.last, a1_dec_extra))
        external_digests.add(dec1)
        self.assertEqual(self._raw_files(f), set())
        self.assertEqual(f.j.verify(), dec1)

        a1_grant = self._store_raw(f, 'ext-a1-grant', stored_raw)
        external_digests.add(f.send('authority', {'status': 'granted', 'proof': a1_grant}))
        a1_lease = self._store_raw(f, 'ext-a1-lease', stored_raw)
        f.lease(proof=a1_lease)
        external_digests.add(f.last)

        a1_entry = self._store_raw(f, 'ext-a1-entry', stored_raw)
        a1_armed = self._store_raw(f, 'ext-a1-armed', stored_raw)
        external_digests.add(f.send('snapshot', {'entry': a1_entry, 'armed': a1_armed}))

        a1_binding = self._store_raw(f, 'ext-a1-binding', stored_raw)
        f.action(binding=a1_binding)
        external_digests.add(f.last)

        a1_basis = self._store_raw(f, 'ext-a1-basis', stored_raw)
        a1_readback = self._store_raw(f, 'ext-a1-readback', stored_raw)
        after1 = f.result()
        after1['basis'] = a1_basis
        after1['result']['readback'] = a1_readback
        external_digests.add(f.send('after', after1))

        a1_restore = self._store_raw(f, 'ext-a1-restore', stored_raw)
        external_digests.add(
            f.send('restoration', {'status': 'match', 'readback': a1_entry, 'proof': a1_restore})
        )

        a1_rubric = h('ext-a1-rubric')
        external_digests.add(a1_rubric)
        a1_grade_proof = self._store_raw(f, 'ext-a1-grade', stored_raw)
        grade1 = f.send('grade', grade(rubric=a1_rubric, proof=a1_grade_proof))
        external_digests.add(grade1)

        a1_corr_rubric = h('ext-a1-corr-rubric')
        external_digests.add(a1_corr_rubric)
        a1_corr_proof = h('ext-a1-corr-proof')
        corr_data = {
            'supersedes': grade1,
            'reason': 'synthetic-regrade',
            'grade': grade(rubric=a1_corr_rubric, proof=a1_corr_proof),
        }
        corr_event = f.event('correction', corr_data)
        tip_before_corr = f.j.verify()
        tip_bytes_before_corr = (f.path / 'tip.json').read_bytes()
        log_bytes_before_corr = (f.path / 'events.jsonl').read_bytes()
        with self.assertRaisesRegex(Invalid, 'missing raw evidence'):
            f.j.append(corr_event)
        self.assertEqual((f.path / 'tip.json').read_bytes(), tip_bytes_before_corr)
        self.assertEqual((f.path / 'events.jsonl').read_bytes(), log_bytes_before_corr)
        self.assertEqual(f.j.verify(expected_tip=tip_before_corr), tip_before_corr)

        self._store_raw(f, 'ext-a1-corr-proof', stored_raw)
        corr1 = f.send('correction', corr_data)
        external_digests.add(corr1)

        a1_long_run = self._store_raw(f, 'ext-a1-long-run', stored_raw)
        a1_confirm = self._store_raw(f, 'ext-a1-confirm', stored_raw)
        external_digests.add(
            f.send('confirmation', {
                'grade': corr1, 'status': 'confirmed',
                'long_run': a1_long_run, 'proof': a1_confirm,
            })
        )
        self.assertNotIn(corr1, self._raw_files(f))

        a1_nd_extra = h('ext-a1-nd-input')
        external_digests.add(a1_nd_extra)
        raw_before_nd1 = self._raw_files(f)
        external_digests.add(f.send('next_decision', decision('retain', f.last, a1_nd_extra)))
        self.assertEqual(self._raw_files(f), raw_before_nd1)

        # Attempt 2: optional-null raw-free path adds zero files to raw/.
        raw_before_a2 = self._raw_files(f)
        external_digests.add(f.begin(**before_changes('ext-a2', include_release=False)))
        a2_dec_extra = h('ext-a2-dec-input')
        external_digests.add(a2_dec_extra)
        external_digests.add(f.send('decision', decision('measure_once', f.last, a2_dec_extra)))
        external_digests.add(f.send('authority', {'status': 'missing', 'proof': None}))
        external_digests.add(f.send('after', empty('no_run')))
        a2_nd_extra = h('ext-a2-nd-input')
        external_digests.add(a2_nd_extra)
        external_digests.add(f.send('next_decision', decision('stop', f.last, a2_nd_extra)))
        self.assertEqual(self._raw_files(f), raw_before_a2)

        # Attempt 3: pre-snapshot unknown restoration, null-readback recovery, revoke.
        external_digests.add(f.begin(**before_changes('ext-a3', include_release=True)))
        a3_dec_extra = h('ext-a3-dec-input')
        external_digests.add(a3_dec_extra)
        external_digests.add(f.send('decision', decision('measure_once', f.last, a3_dec_extra)))
        a3_grant = self._store_raw(f, 'ext-a3-grant', stored_raw)
        external_digests.add(f.send('authority', {'status': 'granted', 'proof': a3_grant}))
        a3_lease = self._store_raw(f, 'ext-a3-lease', stored_raw)
        f.lease(proof=a3_lease)
        external_digests.add(f.last)
        external_digests.add(f.send('after', empty('interrupted')))

        raw_before_unknown_restore = self._raw_files(f)
        external_digests.add(
            f.send('restoration', {'status': 'unknown', 'readback': None, 'proof': None})
        )
        self.assertEqual(self._raw_files(f), raw_before_unknown_restore)

        a3_clearance = self._store_raw(f, 'ext-a3-clearance', stored_raw)
        a3_recovery = self._store_raw(f, 'ext-a3-recovery', stored_raw)
        external_digests.add(
            f.send('recovery', {
                'clearance': a3_clearance, 'readback': None, 'proof': a3_recovery,
            })
        )
        a3_revoke = self._store_raw(f, 'ext-a3-revoke', stored_raw)
        external_digests.add(f.send('revoke', {'reason': 'synthetic-revoke', 'proof': a3_revoke}))
        a3_nd_extra = h('ext-a3-nd-input')
        external_digests.add(a3_nd_extra)
        external_digests.add(f.send('next_decision', decision('stop', f.last, a3_nd_extra)))

        # Attempt 4: reported/estimated result, grade, unconfirmed null confirmation, hold.
        external_digests.add(f.begin(**before_changes('ext-a4', include_release=True)))
        a4_dec_extra = h('ext-a4-dec-input')
        external_digests.add(a4_dec_extra)
        external_digests.add(f.send('decision', decision('report', f.last, a4_dec_extra)))
        a4_basis = self._store_raw(f, 'ext-a4-basis', stored_raw)
        external_digests.add(
            f.send('after', {
                'outcome': 'reported',
                'origin': 'estimated',
                'reason': None,
                'basis': a4_basis,
                'result': {'observed': None, 'readback': None, 'resources': self._resources()},
            })
        )
        a4_rubric = h('ext-a4-rubric')
        external_digests.add(a4_rubric)
        a4_grade_proof = self._store_raw(f, 'ext-a4-grade', stored_raw)
        grade4 = f.send('grade', grade(rubric=a4_rubric, proof=a4_grade_proof))
        external_digests.add(grade4)

        raw_before_unconfirmed = self._raw_files(f)
        external_digests.add(
            f.send('confirmation', {
                'grade': grade4, 'status': 'unconfirmed', 'long_run': None, 'proof': None,
            })
        )
        self.assertEqual(self._raw_files(f), raw_before_unconfirmed)

        a4_nd_extra = h('ext-a4-nd-input')
        external_digests.add(a4_nd_extra)
        external_digests.add(f.send('next_decision', decision('hold', f.last, a4_nd_extra)))

        self.assertEqual(self._raw_files(f), stored_raw)
        self.assertTrue(stored_raw.isdisjoint(external_digests))
        for record in f.j.records():
            event = record['event']
            refs = raw_refs(event)
            self.assertTrue(refs <= stored_raw)
            self.assertTrue(set(self._digests(event)) - refs <= external_digests)

        tip = f.j.verify()
        reopened = Journal(f.base, f.realm)
        self.assertEqual(reopened.verify(expected_tip=tip), tip)
        history = json.loads(reopened.project())['history']
        self.assertEqual(len(history), 4)
        self.assertTrue(all(row['missing_raw'] is False for row in history))

    def test_withholding_one_private_reference_refuses_without_side_effects_then_retries_across_reopen(
        self,
    ):
        cases = (
            ('snapshot', 'entry'),
            ('snapshot', 'armed'),
            ('after', 'basis'),
            ('after', 'result.readback'),
            ('restoration', 'readback'),
            ('restoration', 'proof'),
            ('recovery', 'clearance'),
            ('recovery', 'proof'),
            ('confirmation', 'long_run'),
            ('confirmation', 'proof'),
        )

        for kind, withheld_role in cases:
            with self.subTest(kind=kind, withheld=withheld_role):
                f = self.new(seed_proofs=False)
                f.begin()
                f.send('decision', decision('measure_once', f.last))
                grant = self._store_raw(f, 'w-grant')
                f.send('authority', {'status': 'granted', 'proof': grant})
                lease_proof = self._store_raw(f, 'w-lease')
                f.lease(proof=lease_proof)

                if kind == 'snapshot':
                    candidate_blobs = {
                        'entry': ('w-entry', b'synthetic:w-entry'),
                        'armed': ('w-armed', b'synthetic:w-armed'),
                    }
                    candidate_event = f.event(
                        'snapshot', {'entry': h('w-entry'), 'armed': h('w-armed')}
                    )
                else:
                    entry = self._store_raw(f, 'w-entry')
                    armed = self._store_raw(f, 'w-armed')
                    f.send('snapshot', {'entry': entry, 'armed': armed})
                    binding = self._store_raw(f, 'w-binding')
                    f.action(binding=binding)

                    if kind == 'after':
                        after_data = f.result()
                        after_data['basis'] = h('w-basis')
                        after_data['result']['readback'] = h('w-after-readback')
                        candidate_blobs = {
                            'basis': ('w-basis', b'synthetic:w-basis'),
                            'result.readback': ('w-after-readback', b'synthetic:w-after-readback'),
                        }
                        candidate_event = f.event('after', after_data)
                    else:
                        basis = self._store_raw(f, 'w-basis')
                        after_readback = self._store_raw(f, 'w-after-readback')
                        after_data = f.result()
                        after_data['basis'] = basis
                        after_data['result']['readback'] = after_readback
                        f.send('after', after_data)

                        if kind == 'restoration':
                            candidate_blobs = {
                                'readback': (
                                    'w-mismatch-readback', b'synthetic:w-mismatch-readback'
                                ),
                                'proof': ('w-mismatch-proof', b'synthetic:w-mismatch-proof'),
                            }
                            candidate_event = f.event(
                                'restoration',
                                {
                                    'status': 'mismatch',
                                    'readback': h('w-mismatch-readback'),
                                    'proof': h('w-mismatch-proof'),
                                },
                            )
                        elif kind == 'recovery':
                            mismatch_readback = self._store_raw(f, 'w-mismatch-readback')
                            mismatch_proof = self._store_raw(f, 'w-mismatch-proof')
                            f.send(
                                'restoration',
                                {
                                    'status': 'mismatch',
                                    'readback': mismatch_readback,
                                    'proof': mismatch_proof,
                                },
                            )
                            candidate_blobs = {
                                'clearance': ('w-clearance', b'synthetic:w-clearance'),
                                'proof': ('w-recovery-proof', b'synthetic:w-recovery-proof'),
                            }
                            candidate_event = f.event(
                                'recovery',
                                {
                                    'clearance': h('w-clearance'),
                                    'readback': entry,
                                    'proof': h('w-recovery-proof'),
                                },
                            )
                        else:
                            restore_proof = self._store_raw(f, 'w-restore-proof')
                            f.send(
                                'restoration',
                                {'status': 'match', 'readback': entry, 'proof': restore_proof},
                            )
                            grade_proof = self._store_raw(f, 'w-grade-proof')
                            grade_digest = f.send(
                                'grade', grade(rubric=h('w-rubric'), proof=grade_proof)
                            )
                            candidate_blobs = {
                                'long_run': ('w-long-run', b'synthetic:w-long-run'),
                                'proof': ('w-confirm-proof', b'synthetic:w-confirm-proof'),
                            }
                            candidate_event = f.event(
                                'confirmation',
                                {
                                    'grade': grade_digest,
                                    'status': 'confirmed',
                                    'long_run': h('w-long-run'),
                                    'proof': h('w-confirm-proof'),
                                },
                            )

                for role, (tag, _) in candidate_blobs.items():
                    if role != withheld_role:
                        self._store_raw(f, tag)

                missing_tag, missing_blob = candidate_blobs[withheld_role]
                missing_digest = h(missing_tag)
                candidate_refs = raw_refs(candidate_event)
                self.assertGreaterEqual(len(candidate_refs), 2)
                self.assertIn(missing_digest, candidate_refs)
                self.assertFalse((f.path / 'raw' / missing_digest).exists())
                if kind == 'confirmation':
                    grade_link = candidate_event['data']['grade']
                    self.assertNotIn(grade_link, candidate_refs)
                    self.assertFalse((f.path / 'raw' / grade_link).exists())

                tip_before = f.j.verify()
                tip_bytes = (f.path / 'tip.json').read_bytes()
                log_bytes = (f.path / 'events.jsonl').read_bytes()
                records_before = f.j.records()
                self.assertIsNone(json.loads(tip_bytes)['body']['pending'])

                with self.assertRaisesRegex(Invalid, 'missing raw evidence'):
                    f.j.append(candidate_event)

                self.assertEqual((f.path / 'tip.json').read_bytes(), tip_bytes)
                self.assertIsNone(json.loads((f.path / 'tip.json').read_bytes())['body']['pending'])
                self.assertFalse((f.path / '.next').exists())
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), log_bytes)
                self.assertEqual(f.j.verify(expected_tip=tip_before), tip_before)
                self.assertEqual(f.j.records(), records_before)

                after_refusal = Journal(f.base, f.realm)
                self.assertEqual(after_refusal.verify(expected_tip=tip_before), tip_before)
                self.assertEqual(after_refusal.records(), records_before)

                after_refusal.put_raw(missing_blob + b':wrong')
                with self.assertRaisesRegex(Invalid, 'missing raw evidence'):
                    after_refusal.append(candidate_event)
                self.assertEqual((f.path / 'tip.json').read_bytes(), tip_bytes)
                self.assertEqual((f.path / 'events.jsonl').read_bytes(), log_bytes)
                self.assertFalse((f.path / '.next').exists())

                self.assertEqual(after_refusal.put_raw(missing_blob), missing_digest)

                reopened = Journal(f.base, f.realm)
                record_digest = reopened.append(candidate_event)
                self.assertNotEqual(record_digest, tip_before)
                self.assertEqual(reopened.verify(expected_tip=record_digest), record_digest)
                self.assertIsNone(json.loads((f.path / 'tip.json').read_bytes())['body']['pending'])
                self.assertFalse((f.path / '.next').exists())

                verified = Journal(f.base, f.realm)
                self.assertEqual(verified.verify(expected_tip=record_digest), record_digest)
                self.assertEqual(len(verified.records()), len(records_before) + 1)
                self.assertEqual(verified.records()[-1]['event'], candidate_event)
                self.assertEqual(verified.append(candidate_event), record_digest)
                self.assertEqual(len(verified.records()), len(records_before) + 1)
                history = json.loads(verified.project())['history']
                self.assertTrue(history)
                self.assertTrue(all(row['missing_raw'] is False for row in history))
