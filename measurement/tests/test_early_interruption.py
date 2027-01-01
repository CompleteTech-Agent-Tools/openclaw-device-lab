"""Pre-dispatch interruption, no-run, and denial regression cases."""

import json
import unittest

from measurement import Invalid, Journal, Review, validate
from measurement.tests.support import (
    Flow,
    Synthetic,
    context,
    decision,
    empty,
    grade,
    h,
    treatment,
)


_PRE_DISPATCH_STAGES = (
    'intent',
    'decided',
    'authority_recorded',
    'leased',
    'armed',
)
_NON_UNKNOWN_ORIGINS = (
    'dry_run',
    'measured_here',
    'measured_elsewhere',
    'estimated',
    'source_verified',
)
_VALID_DISPOSITIONS = ('hold', 'stop', 'reject', 'next_candidate')
_ABSENT_METRIC_KEYS = (
    'occupied_ns',
    'peak_bytes',
    'verified_positive',
    'negative_failures',
    'samples',
    'relative_ppm',
    'vu_per_min_ratio',
    'grade',
    'reported_confirmation',
)


class EarlyInterruptionTests(Synthetic):
    def _private_before(self):
        return {
            **context(),
            'request_id': 'synthetic-private-request',
            'session_id': 'synthetic-private-session',
            'transaction_id': 'synthetic-private-transaction',
            'device_group': 'synthetic-private-group',
            'requested': treatment(threads=4),
        }

    def _private_markers(self):
        return (
            'synthetic-private-request',
            'synthetic-private-session',
            'synthetic-private-transaction',
            'synthetic-private-group',
            'synthetic-private-target',
            'synthetic-private-boot',
            'synthetic-private-reason',
            'synthetic-private',
            'synthetic-rationale',
            'synthetic-reason',
            'synthetic-clock',
            'synthetic-rebooted-clock',
            h('grant'),
            h('denial'),
            h('lease'),
            h('entry'),
            h('armed'),
            h('restore'),
            h('basis'),
        )

    def _sample_result(self, *, estimated=False):
        return {
            'observed': None if estimated else treatment(threads=4),
            'readback': None if estimated else h('readback'),
            'resources': {
                'engine_ns': 100,
                'occupied_ns': 1_000_000_000,
                'operator_ns': 200,
                'peak_bytes': 500,
                'energy_uj': None,
                'energy_domain': None,
                'temperature_mc': None,
                'tokens': None,
            },
        }

    def _advance_to(self, stage, *, realm='fixture', choice='measure_once',
                    authority_status='granted', before_changes=None) -> tuple[Flow, int]:
        f = self.new(realm)
        self.assertIsInstance(f, Flow)
        before_data = self._private_before()
        if before_changes:
            before_data.update(before_changes)
        f.begin(**before_data)
        before_ns = f.j.records()[0]['event']['monotonic_ns']
        if stage == 'intent':
            self.assertEqual(f.row()['stage'], 'intent')
            return f, before_ns
        f.send('decision', decision(choice, f.last))
        if stage == 'decided':
            self.assertEqual(f.row()['stage'], 'decided')
            return f, before_ns
        proof = {'granted': h('grant'), 'denied': h('denial'), 'missing': None}[authority_status]
        f.send('authority', {'status': authority_status, 'proof': proof})
        if stage == 'authority_recorded':
            self.assertEqual(f.row()['stage'], 'authority_recorded')
            return f, before_ns
        f.lease(target_id='synthetic-private-target', boot_id='synthetic-private-boot')
        if stage == 'leased':
            self.assertEqual(f.row()['stage'], 'leased')
            return f, before_ns
        f.arm_snapshot()
        self.assertEqual(stage, 'armed')
        self.assertEqual(f.row()['stage'], 'armed')
        return f, before_ns

    def _reject(self, f, kind, data, *, pattern=None, check_schema=True, **overrides):
        event = f.event(kind, data, **overrides)
        if check_schema:
            validate(event)
        tip = f.j.verify()
        records = f.j.records()
        projection = f.j.project()
        if pattern is None:
            with self.assertRaises(Invalid):
                f.j.append(event)
        else:
            with self.assertRaisesRegex(Invalid, pattern):
                f.j.append(event)
        self.assertEqual(f.j.verify(expected_tip=tip), tip)
        self.assertEqual(f.j.records(), records)
        self.assertEqual(f.j.project(), projection)
        return event['event_id'], event['cause']

    def _reject_pre_dispatch_afters(self, f, *, outcome='interrupted', check_clock=True):
        # Missing reason is always rejected for pre-dispatch exits.
        self._reject(f, 'after', {**empty(outcome), 'reason': None},
                     pattern='reason required')

        # Unknown origin cannot carry resource numbers or a provenance basis.
        self._reject(f, 'after',
                     {**empty(outcome), 'result': self._sample_result()},
                     pattern='fabricated measurement')
        self._reject(f, 'after',
                     {**empty(outcome), 'basis': h('basis'),
                      'result': self._sample_result()},
                     pattern='fabricated measurement')
        self._reject(f, 'after',
                     {**empty(outcome), 'basis': h('basis'), 'result': None},
                     pattern='unknown needs a reason, not numbers')

        # No non-unknown origin (measured or reported) may be claimed before dispatch.
        for origin in _NON_UNKNOWN_ORIGINS:
            with self.subTest(rejected_origin=origin, has_result=True):
                self._reject(
                    f, 'after',
                    {'outcome': outcome, 'origin': origin,
                     'reason': 'synthetic-private-reason', 'basis': h('basis'),
                     'result': self._sample_result(estimated=(origin == 'estimated'))},
                    pattern='fabricated measurement',
                )
            with self.subTest(rejected_origin=origin, has_result=False):
                self._reject(
                    f, 'after',
                    {'outcome': outcome, 'origin': origin,
                     'reason': 'synthetic-private-reason', 'basis': h('basis'),
                     'result': None},
                    pattern='fabricated measurement',
                )

        # Neither completed nor failed may be claimed without a recorded action
        # (or after a recorded denial, which must preserve denial first).
        local_origin = 'dry_run' if f.realm == 'fixture' else 'measured_here'
        dispatched_pattern = 'must preserve denial' if outcome == 'denied' else 'missing action'
        self._reject(
            f, 'after',
            {'outcome': 'completed', 'origin': local_origin, 'reason': None,
             'basis': h('basis'), 'result': self._sample_result()},
            pattern=dispatched_pattern,
        )
        self._reject(f, 'after', empty('completed'), pattern=dispatched_pattern)
        self._reject(
            f, 'after',
            {'outcome': 'failed', 'origin': local_origin,
             'reason': 'synthetic-private-reason', 'basis': h('basis'),
             'result': self._sample_result()},
            pattern=dispatched_pattern,
        )
        self._reject(f, 'after', empty('failed'), pattern=dispatched_pattern)

        if check_clock:
            last_ns = f.j.records()[-1]['event']['monotonic_ns']
            for regressed_ns in (0, last_ns - 1):
                with self.subTest(regressed_ns=regressed_ns):
                    self._reject(f, 'after', empty(outcome),
                                 pattern='monotonic clock regressed',
                                 monotonic_ns=regressed_ns)

    def _reject_competing_leases(self, f):
        orig_arm, orig_last = f.arm, f.last
        # Competing attempt targeting the same target_id (different device_group).
        f.begin(**{**self._private_before(), 'device_group': 'synthetic-other-group'})
        f.request()
        self._reject(
            f, 'lease',
            {'lease_id': f'l{f.arm}', 'target_id': 'synthetic-private-target',
             'boot_id': 'synthetic-other-boot', 'fence': f.arm, 'proof': h('lease')},
            pattern='unreconciled lease',
        )
        # Competing attempt targeting the same device_group (different target_id).
        f.begin(**self._private_before())
        f.request()
        self._reject(
            f, 'lease',
            {'lease_id': f'l{f.arm}', 'target_id': 'synthetic-other-target',
             'boot_id': 'synthetic-other-boot', 'fence': f.arm, 'proof': h('lease')},
            pattern='unreconciled lease',
        )
        next_arm = f.arm
        f.arm, f.last = orig_arm, orig_last
        return next_arm

    def _reject_invalid_restorations(self, f, *, armed):
        if not armed:
            bad_cases = (
                ({'status': 'match', 'readback': None, 'proof': h('restore')},
                 'snapshot mismatch', {}),
                ({'status': 'match', 'readback': h('entry'), 'proof': h('restore')},
                 'unproved restoration', {}),
                ({'status': 'unchanged', 'readback': h('entry'), 'proof': h('restore')},
                 'unproved restoration', {}),
                ({'status': 'unchanged', 'readback': None, 'proof': None},
                 'unproved restoration', {}),
                ({'status': 'unchanged', 'readback': None, 'proof': h('absent-restore')},
                 'missing raw evidence', {}),
                ({'status': 'mismatch', 'readback': h('readback'), 'proof': h('restore')},
                 'unproved mismatch', {}),
                ({'status': 'unchanged', 'readback': None, 'proof': h('restore')},
                 'independent evidence required', {'producer': 'synthetic-controller'}),
            )
        else:
            bad_cases = (
                ({'status': 'unchanged', 'readback': None, 'proof': h('restore')},
                 'unproved restoration', {}),
                ({'status': 'unchanged', 'readback': h('entry'), 'proof': h('restore')},
                 'snapshot mismatch', {}),
                ({'status': 'match', 'readback': None, 'proof': h('restore')},
                 'unproved restoration', {}),
                ({'status': 'match', 'readback': h('readback'), 'proof': h('restore')},
                 'unproved restoration', {}),
                ({'status': 'match', 'readback': h('entry'), 'proof': None},
                 'unproved restoration', {}),
                ({'status': 'match', 'readback': h('entry'), 'proof': h('absent-restore')},
                 'missing raw evidence', {}),
                ({'status': 'match', 'readback': h('entry'), 'proof': h('restore')},
                 'independent evidence required', {'producer': 'synthetic-controller'}),
            )
        last_id, last_cause = None, None
        for payload, pattern, overrides in bad_cases:
            with self.subTest(armed=armed, restoration=payload, overrides=overrides):
                last_id, last_cause = self._reject(f, 'restoration', payload,
                                                   pattern=pattern, **overrides)
        return last_id, last_cause

    def _assert_sanitized_row(self, raw_bytes, *, realm, stage, outcome, decision_choice,
                              authority, restoration, next_decision, attempt_ns,
                              index=0, expected_count=None):
        view = json.loads(raw_bytes)
        self.assertEqual(view['schema'], 'lab/experiment-export/1.0.0')
        self.assertEqual(view['realm'], realm)
        self.assertEqual(view['confirmed_frontier'], [])
        if expected_count is not None:
            self.assertEqual(len(view['history']), expected_count)
        row = view['history'][index]
        self.assertEqual(row['stage'], stage)
        self.assertEqual(row['outcome'], outcome)
        self.assertEqual(row['origin'], 'unknown')
        self.assertEqual(row['decision'], decision_choice)
        self.assertEqual(row['authority'], authority)
        self.assertEqual(row['restoration'], restoration)
        self.assertEqual(row['next_decision'], next_decision)
        if attempt_ns is None:
            self.assertIsNone(row['attempt_ns'])
        else:
            self.assertEqual(row['attempt_ns'], attempt_ns)
        self.assertIs(row['action_recorded'], False)
        self.assertIs(row['eligible'], False)
        self.assertIs(row['missing_raw'], False)
        self.assertIs(row['revoked'], False)
        self.assertIs(row['recovered_abort'], False)
        self.assertEqual(row['corrections'], 0)
        for key in _ABSENT_METRIC_KEYS:
            self.assertIsNone(row[key], key)
        for marker in self._private_markers():
            self.assertNotIn(marker.encode('ascii'), raw_bytes)

    def test_pre_dispatch_stages_same_clock_and_changed_clock_interruption(self):
        dispositions = {
            'intent': 'hold',
            'decided': 'stop',
            'authority_recorded': 'reject',
            'leased': 'next_candidate',
            'armed': 'stop',
        }
        expected_decision = {
            'intent': None,
            'decided': 'measure_once',
            'authority_recorded': 'measure_once',
            'leased': 'measure_once',
            'armed': 'measure_once',
        }
        expected_authority = {
            'intent': None,
            'decided': None,
            'authority_recorded': 'granted',
            'leased': 'granted',
            'armed': 'granted',
        }

        for stage in _PRE_DISPATCH_STAGES:
            for same_clock in (True, False):
                with self.subTest(stage=stage, same_clock=same_clock):
                    f, before_ns = self._advance_to(stage)
                    leased = stage in ('leased', 'armed')
                    armed = stage == 'armed'

                    # No pre-dispatch stage can earn a grade before after.
                    self._reject(f, 'grade', grade(), pattern='no result to grade')
                    self._reject_pre_dispatch_afters(f, outcome='interrupted')

                    # Reuse the exact same event_id and cause after rejections.
                    expected_id, expected_cause = f'e{f.n}', f.last
                    after_payload = {**empty('interrupted'), 'reason': 'synthetic-private-reason'}
                    if same_clock:
                        after_ns = f.n * 1_000_000_000 + 345_678_901
                        after_digest = f.send(
                            'after', after_payload,
                            utc='2025-01-01T00:00:00Z',
                            monotonic_ns=after_ns,
                        )
                        expected_attempt_ns = after_ns - before_ns
                        follow_clock = {}
                    else:
                        after_digest = f.send(
                            'after', after_payload,
                            clock_id='synthetic-rebooted-clock',
                            monotonic_ns=0,
                        )
                        expected_attempt_ns = None
                        follow_clock = {'clock_id': 'synthetic-rebooted-clock'}

                    committed_after = f.j.records()[-1]['event']
                    self.assertEqual(committed_after['event_id'], expected_id)
                    self.assertEqual(committed_after['cause'], expected_cause)

                    # Reopen before reconciliation and verify state from disk.
                    records_after = f.j.records()
                    reopened = Journal(f.base, f.realm)
                    self.assertEqual(reopened.verify(expected_tip=after_digest), after_digest)
                    self.assertEqual(reopened.records(), records_after)
                    f.j = reopened
                    self._assert_sanitized_row(
                        reopened.project(), realm='fixture',
                        stage='restore_due' if leased else 'assess',
                        outcome='interrupted',
                        decision_choice=expected_decision[stage],
                        authority=expected_authority[stage],
                        restoration=None, next_decision=None,
                        attempt_ns=expected_attempt_ns,
                        expected_count=1,
                    )

                    if not leased:
                        for status, readback in (('unchanged', None), ('match', h('entry'))):
                            self._reject(
                                f, 'restoration',
                                {'status': status, 'readback': readback, 'proof': h('restore')},
                                pattern='unexpected restoration',
                                **follow_clock,
                            )
                        self._reject(f, 'grade', grade(), pattern='no result to grade',
                                     **follow_clock)
                    else:
                        for choice in _VALID_DISPOSITIONS:
                            self._reject(f, 'next_decision', decision(choice, f.last),
                                         pattern='unresolved attempt', **follow_clock)
                        self._reject(f, 'grade', grade(), pattern='no result to grade',
                                     **follow_clock)

                        bad_id, bad_cause = self._reject_invalid_restorations(f, armed=armed)
                        valid_restoration = (
                            {'status': 'match', 'readback': h('entry'), 'proof': h('restore')}
                            if armed else
                            {'status': 'unchanged', 'readback': None, 'proof': h('restore')}
                        )
                        restore_overrides = (
                            {'clock_id': 'synthetic-rebooted-clock', 'monotonic_ns': 1_000}
                            if not same_clock else {}
                        )
                        f.send('restoration', valid_restoration, **restore_overrides)
                        committed_restore = f.j.records()[-1]['event']
                        self.assertEqual(committed_restore['event_id'], bad_id)
                        self.assertEqual(committed_restore['cause'], bad_cause)
                        self.assertEqual(json.loads(f.j.project())['history'][0]['stage'], 'assess')
                        self._reject(f, 'grade', grade(), pattern='no result to grade',
                                     **follow_clock)

                    # Retain and non-controller dispositions are rejected without advancing tip.
                    self._reject(f, 'next_decision', decision('retain', f.last),
                                 pattern='invalid disposition', **follow_clock)
                    self._reject(f, 'next_decision', decision('stop', f.last),
                                 pattern='wrong controller', producer='synthetic-witness',
                                 **follow_clock)
                    if not same_clock and leased:
                        self._reject(f, 'next_decision', decision('stop', f.last),
                                     pattern='monotonic clock regressed',
                                     clock_id='synthetic-rebooted-clock', monotonic_ns=999)
                    close_id, close_cause = f'e{f.n}', f.last
                    disposition = dispositions[stage]
                    close_overrides = (
                        {'clock_id': 'synthetic-rebooted-clock', 'monotonic_ns': 2_000}
                        if not same_clock else {}
                    )
                    close_digest = f.send('next_decision', decision(disposition, f.last),
                                          **close_overrides)
                    committed_close = f.j.records()[-1]['event']
                    self.assertEqual(committed_close['event_id'], close_id)
                    self.assertEqual(committed_close['cause'], close_cause)

                    # Reopen again after reconciliation and verify durable closed state.
                    records_closed = f.j.records()
                    reopened_closed = Journal(f.base, f.realm)
                    self.assertEqual(reopened_closed.verify(expected_tip=close_digest),
                                     close_digest)
                    self.assertEqual(reopened_closed.records(), records_closed)
                    f.j = reopened_closed
                    self._reject(f, 'grade', grade(), pattern='no result to grade',
                                 **follow_clock)
                    self._reject(f, 'next_decision', decision('stop', f.last),
                                 pattern='unresolved attempt', **follow_clock)
                    expected_restoration = (
                        'match' if armed else ('unchanged' if leased else None)
                    )
                    self._assert_sanitized_row(
                        reopened_closed.project(), realm='fixture',
                        stage='closed', outcome='interrupted',
                        decision_choice=expected_decision[stage],
                        authority=expected_authority[stage],
                        restoration=expected_restoration,
                        next_decision=disposition,
                        attempt_ns=expected_attempt_ns,
                        expected_count=1,
                    )

    def test_unreconciled_leased_interruption_blocks_competing_leases_until_closed(self):
        for stage in ('leased', 'armed'):
            for same_clock in (True, False):
                with self.subTest(stage=stage, same_clock=same_clock):
                    f, _ = self._advance_to(stage)
                    armed = stage == 'armed'
                    if same_clock:
                        after_digest = f.send('after', empty('interrupted'))
                    else:
                        after_digest = f.send(
                            'after', empty('interrupted'),
                            clock_id='synthetic-rebooted-clock', monotonic_ns=0,
                        )
                    reopened = Journal(f.base, f.realm)
                    self.assertEqual(reopened.verify(expected_tip=after_digest), after_digest)
                    f.j = reopened

                    # While restore_due, competing leases on target or device_group fail.
                    next_arm = self._reject_competing_leases(f)
                    f.restore('match' if armed else 'unchanged')
                    # Still unreconciled until next_decision closes the attempt.
                    orig_arm, orig_last = f.arm, f.last
                    f.arm = next_arm
                    f.begin(**self._private_before())
                    f.request()
                    self._reject(
                        f, 'lease',
                        {'lease_id': f'l{f.arm}', 'target_id': 'synthetic-private-target',
                         'boot_id': 'synthetic-other-boot', 'fence': f.arm,
                         'proof': h('lease')},
                        pattern='unreconciled lease',
                    )
                    next_arm = f.arm
                    f.arm, f.last = orig_arm, orig_last

                    close_digest = f.send('next_decision', decision('stop', f.last))
                    reopened_closed = Journal(f.base, f.realm)
                    self.assertEqual(reopened_closed.verify(expected_tip=close_digest),
                                     close_digest)
                    f.j = reopened_closed

                    # After reopening the closed disposition, a higher fence may lease again.
                    f.arm = next_arm
                    f.begin(**self._private_before())
                    f.request()
                    self._reject(
                        f, 'lease',
                        {'lease_id': 'l1', 'target_id': 'synthetic-private-target',
                         'boot_id': 'synthetic-private-boot', 'fence': f.arm,
                         'proof': h('lease')},
                        pattern='lease or fence reuse',
                    )
                    self._reject(
                        f, 'lease',
                        {'lease_id': f'l{f.arm}', 'target_id': 'synthetic-private-target',
                         'boot_id': 'synthetic-private-boot', 'fence': 1,
                         'proof': h('lease')},
                        pattern='lease or fence reuse',
                    )
                    f.lease(target_id='synthetic-private-target',
                            boot_id='synthetic-private-boot')
                    self.assertEqual(f.row()['stage'], 'leased')

    def test_interrupted_vs_no_run_and_denial_preservation(self):
        # Before a decision (intent), no_run and denied are rejected; interrupted succeeds.
        f, before_ns = self._advance_to('intent')
        no_run_id, no_run_cause = self._reject(f, 'after', empty('no_run'),
                                               pattern='not a pre-action exit')
        denied_id, denied_cause = self._reject(f, 'after', empty('denied'),
                                               pattern='missing denial')
        self.assertEqual((no_run_id, no_run_cause), (denied_id, denied_cause))
        after_ns = (f.n + 1) * 1_000_000_000
        after_digest = f.send('after', empty('interrupted'), monotonic_ns=after_ns)
        committed = f.j.records()[-1]['event']
        self.assertEqual((committed['event_id'], committed['cause']), (denied_id, denied_cause))
        reopened = Journal(f.base, f.realm)
        self.assertEqual(reopened.verify(expected_tip=after_digest), after_digest)
        f.j = reopened
        self._assert_sanitized_row(
            reopened.project(), realm='fixture', stage='assess', outcome='interrupted',
            decision_choice=None, authority=None, restoration=None, next_decision=None,
            attempt_ns=after_ns - before_ns,
        )
        f.close('hold')
        reopened = Journal(f.base, f.realm)
        self._assert_sanitized_row(
            reopened.project(), realm='fixture', stage='closed', outcome='interrupted',
            decision_choice=None, authority=None, restoration=None, next_decision='hold',
            attempt_ns=after_ns - before_ns,
        )

        # After any non-denied decision/authority/lease/snapshot, denied is rejected
        # while both no_run and interrupted are accepted in separate histories.
        post_decision_cases = (
            ('decided', 'measure_once', None),
            ('decided', 'abstain', None),
            ('decided', 'report', None),
            ('authority_recorded', 'measure_once', 'granted'),
            ('authority_recorded', 'measure_once', 'missing'),
            ('leased', 'measure_once', 'granted'),
            ('armed', 'measure_once', 'granted'),
        )
        for stage, choice, auth_status in post_decision_cases:
            for outcome in ('no_run', 'interrupted'):
                with self.subTest(stage=stage, choice=choice, authority=auth_status,
                                  outcome=outcome):
                    f, before_ns = self._advance_to(
                        stage, choice=choice,
                        authority_status=auth_status or 'granted',
                    )
                    if choice in ('abstain', 'report') or auth_status == 'missing':
                        self._reject(
                            f, 'lease',
                            {'lease_id': 'l1', 'target_id': 'synthetic-private-target',
                             'boot_id': 'synthetic-private-boot', 'fence': 1,
                             'proof': h('lease')},
                            pattern='no recorded grant',
                        )
                    rejected_id, rejected_cause = self._reject(
                        f, 'after', empty('denied'), pattern='missing denial',
                    )
                    after_ns = (f.n + 1) * 1_000_000_000
                    after_digest = f.send('after', empty(outcome), monotonic_ns=after_ns)
                    committed = f.j.records()[-1]['event']
                    self.assertEqual((committed['event_id'], committed['cause']),
                                     (rejected_id, rejected_cause))

                    reopened = Journal(f.base, f.realm)
                    self.assertEqual(reopened.verify(expected_tip=after_digest), after_digest)
                    f.j = reopened
                    leased = stage in ('leased', 'armed')
                    armed = stage == 'armed'
                    self._assert_sanitized_row(
                        reopened.project(), realm='fixture',
                        stage='restore_due' if leased else 'assess',
                        outcome=outcome, decision_choice=choice, authority=auth_status,
                        restoration=None, next_decision=None,
                        attempt_ns=after_ns - before_ns,
                    )
                    if leased:
                        f.restore('match' if armed else 'unchanged')
                    else:
                        self._reject(
                            f, 'restoration',
                            {'status': 'unchanged', 'readback': None, 'proof': h('restore')},
                            pattern='unexpected restoration',
                        )
                    self._reject(f, 'grade', grade(), pattern='no result to grade')
                    close_digest = f.send('next_decision', decision('stop', f.last))
                    reopened_closed = Journal(f.base, f.realm)
                    self.assertEqual(reopened_closed.verify(expected_tip=close_digest),
                                     close_digest)
                    self._assert_sanitized_row(
                        reopened_closed.project(), realm='fixture',
                        stage='closed', outcome=outcome, decision_choice=choice,
                        authority=auth_status,
                        restoration='match' if armed else ('unchanged' if leased else None),
                        next_decision='stop', attempt_ns=after_ns - before_ns,
                    )

        # After authority denial, lease, interrupted, and no_run are all rejected,
        # and denied without reason or with result/provenance is rejected.
        d, before_ns = self._advance_to('authority_recorded', authority_status='denied')
        self._reject(
            d, 'lease',
            {'lease_id': 'l1', 'target_id': 'synthetic-private-target',
             'boot_id': 'synthetic-private-boot', 'fence': 1, 'proof': h('lease')},
            pattern='no recorded grant',
        )
        self._reject(d, 'after', empty('interrupted'), pattern='must preserve denial')
        self._reject(d, 'after', empty('no_run'), pattern='must preserve denial')
        self._reject_pre_dispatch_afters(d, outcome='denied')

        denied_id, denied_cause = f'e{d.n}', d.last
        after_ns = d.n * 1_000_000_000 + 345_678_901
        denied_digest = d.send(
            'after', {**empty('denied'), 'reason': 'synthetic-private-reason'},
            monotonic_ns=after_ns,
        )
        committed = d.j.records()[-1]['event']
        self.assertEqual((committed['event_id'], committed['cause']), (denied_id, denied_cause))

        reopened = Journal(d.base, d.realm)
        self.assertEqual(reopened.verify(expected_tip=denied_digest), denied_digest)
        d.j = reopened
        self._assert_sanitized_row(
            reopened.project(), realm='fixture', stage='assess', outcome='denied',
            decision_choice='measure_once', authority='denied', restoration=None,
            next_decision=None, attempt_ns=after_ns - before_ns,
        )
        self._reject(
            d, 'restoration',
            {'status': 'unchanged', 'readback': None, 'proof': h('restore')},
            pattern='unexpected restoration',
        )
        self._reject(d, 'grade', grade(), pattern='no result to grade')
        self._reject(d, 'next_decision', decision('retain', d.last),
                     pattern='invalid disposition')
        close_digest = d.send('next_decision', decision('reject', d.last))
        reopened_closed = Journal(d.base, d.realm)
        self.assertEqual(reopened_closed.verify(expected_tip=close_digest), close_digest)
        self._assert_sanitized_row(
            reopened_closed.project(), realm='fixture', stage='closed', outcome='denied',
            decision_choice='measure_once', authority='denied', restoration=None,
            next_decision='reject', attempt_ns=after_ns - before_ns,
        )

    def test_all_valid_dispositions_survive_reopen(self):
        for stage in ('intent', 'armed'):
            for choice in _VALID_DISPOSITIONS:
                with self.subTest(stage=stage, choice=choice):
                    f, before_ns = self._advance_to(stage)
                    after_ns = (f.n + 1) * 1_000_000_000
                    f.send('after', empty('interrupted'), monotonic_ns=after_ns)
                    f.j = Journal(f.base, f.realm)
                    if stage == 'armed':
                        f.restore('match')
                    self._reject(f, 'next_decision', decision('retain', f.last),
                                 pattern='invalid disposition')
                    self._reject(f, 'next_decision', decision(choice, f.last),
                                 pattern='wrong controller', producer='synthetic-worker')
                    close_digest = f.send('next_decision', decision(choice, f.last))
                    reopened = Journal(f.base, f.realm)
                    self.assertEqual(reopened.verify(expected_tip=close_digest), close_digest)
                    f.j = reopened
                    self._reject(f, 'grade', grade(), pattern='no result to grade')
                    self._assert_sanitized_row(
                        reopened.project(), realm='fixture', stage='closed',
                        outcome='interrupted',
                        decision_choice='measure_once' if stage == 'armed' else None,
                        authority='granted' if stage == 'armed' else None,
                        restoration='match' if stage == 'armed' else None,
                        next_decision=choice, attempt_ns=after_ns - before_ns,
                    )

    def test_live_format_pre_dispatch_interruption_with_trusted_review(self):
        f = self.new('live')
        specs = (
            ('intent', True, 'hold'),
            ('decided', False, 'stop'),
            ('authority_recorded', True, 'reject'),
            ('leased', True, 'next_candidate'),
            ('armed', False, 'stop'),
        )
        expected_rows = []
        for stage, same_clock, choice in specs:
            f.begin(**self._private_before())
            before_ns = f.j.records()[-1]['event']['monotonic_ns']
            if stage != 'intent':
                f.send('decision', decision('measure_once', f.last))
            if stage in ('authority_recorded', 'leased', 'armed'):
                f.send('authority', {'status': 'granted', 'proof': h('grant')})
            if stage in ('leased', 'armed'):
                f.lease(target_id='synthetic-private-target', boot_id='synthetic-private-boot')
            if stage == 'armed':
                f.arm_snapshot()

            # Even in live format, measured_here and dry_run provenance are rejected before action.
            self._reject(f, 'grade', grade(), pattern='no result to grade')
            for origin in ('measured_here', 'dry_run'):
                self._reject(
                    f, 'after',
                    {'outcome': 'interrupted', 'origin': origin,
                     'reason': 'synthetic-private-reason', 'basis': h('basis'),
                     'result': self._sample_result()},
                    pattern='fabricated measurement',
                )
                self._reject(
                    f, 'after',
                    {'outcome': 'interrupted', 'origin': origin,
                     'reason': 'synthetic-private-reason', 'basis': h('basis'),
                     'result': None},
                    pattern='fabricated measurement',
                )

            if same_clock:
                after_ns = f.n * 1_000_000_000 + 345_678_901
                after_digest = f.send(
                    'after', {**empty('interrupted'), 'reason': 'synthetic-private-reason'},
                    monotonic_ns=after_ns,
                )
                attempt_ns = after_ns - before_ns
            else:
                after_digest = f.send(
                    'after', {**empty('interrupted'), 'reason': 'synthetic-private-reason'},
                    clock_id='synthetic-rebooted-clock', monotonic_ns=0,
                )
                attempt_ns = None

            reopened = Journal(f.base, 'live')
            self.assertEqual(reopened.verify(expected_tip=after_digest), after_digest)
            f.j = reopened

            leased = stage in ('leased', 'armed')
            armed = stage == 'armed'
            if leased:
                self._reject(f, 'grade', grade(), pattern='no result to grade')
                f.restore('match' if armed else 'unchanged')
            self._reject(f, 'grade', grade(), pattern='no result to grade')
            self._reject(f, 'next_decision', decision('retain', f.last),
                         pattern='invalid disposition')
            close_digest = f.send('next_decision', decision(choice, f.last))
            f.j = Journal(f.base, 'live')
            self.assertEqual(f.j.verify(expected_tip=close_digest), close_digest)
            self._reject(f, 'grade', grade(), pattern='no result to grade')

            expected_rows.append((
                'measure_once' if stage != 'intent' else None,
                'granted' if stage in ('authority_recorded', 'leased', 'armed') else None,
                'match' if armed else ('unchanged' if leased else None),
                choice,
                attempt_ns,
            ))

        reopened = Journal(f.base, 'live')
        tip = reopened.verify()
        c = context()
        for confirmations in (frozenset(), frozenset({h('confirm')})):
            review = Review(
                tip, c['release_id'], c['build_id'], c['plan_id'],
                c['plan_digest'], c['registry_id'], confirmations, frozenset(),
            )
            raw = reopened.project(review)
            view = json.loads(raw)
            self.assertEqual(len(view['history']), len(expected_rows))
            for idx, (dec, auth, rest, nxt, ans) in enumerate(expected_rows):
                with self.subTest(confirmations=len(confirmations), ordinal=idx + 1):
                    self._assert_sanitized_row(
                        raw, realm='live', stage='closed', outcome='interrupted',
                        decision_choice=dec, authority=auth, restoration=rest,
                        next_decision=nxt, attempt_ns=ans, index=idx,
                    )


if __name__ == '__main__':
    unittest.main()
