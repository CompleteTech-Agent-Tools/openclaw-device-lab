"""In-memory deferred execution error cases around ScriptedService.

Separates completion of outstanding work from verified terminal success for the
same synthetic request and service generation. Uses no device calls, real clock,
server protocol changes, or timing claims.
"""

import time
import unittest
from unittest.mock import patch

from measurement.schema import Invalid
from measurement.tests.server_record import compare
from measurement.tests.test_server_recovery import (
    CANDIDATE_IDENTITY,
    CONTROL_IDENTITY,
    CandidateService,
    EqualString,
    ScriptedService,
    observation_matches,
    server_record,
)


EVENT_KEYS = frozenset(('kind', 'request_id', 'generation', 'payload'))
OUTCOME_PAYLOAD_KEYS = frozenset(('outcome', 'error'))
REPLY_PAYLOAD_KEYS = frozenset(('status',))
IDLE_PAYLOAD_KEYS = frozenset(('idle',))
VALID_OUTCOMES = frozenset(('succeeded', 'failed'))


def _is_exact_int(value):
    return type(value) is int and value >= 0


def _is_exact_str(value):
    return type(value) is str and bool(value)


def _validate_event(event):
    if type(event) is not dict or any(type(k) is not str for k in event):
        return False
    if event.keys() != EVENT_KEYS:
        return False
    kind = event['kind']
    if type(kind) is not str:
        return False
    if not _is_exact_str(event['request_id']):
        return False
    if not _is_exact_int(event['generation']):
        return False
    payload = event['payload']
    if type(payload) is not dict or any(type(k) is not str for k in payload):
        return False
    if kind == 'reply':
        return payload.keys() == REPLY_PAYLOAD_KEYS and type(payload['status']) is str
    if kind in ('idle', 'operator_idle'):
        return payload.keys() == IDLE_PAYLOAD_KEYS and type(payload['idle']) is bool
    if kind == 'outcome':
        if payload.keys() != OUTCOME_PAYLOAD_KEYS:
            return False
        outcome = payload['outcome']
        error = payload['error']
        if type(outcome) is not str or outcome not in VALID_OUTCOMES:
            return False
        if outcome == 'succeeded':
            return error is None
        return _is_exact_str(error)
    return False


def _make_event(kind, request_id, generation, payload):
    return {
        'kind': kind,
        'request_id': request_id,
        'generation': generation,
        'payload': payload,
    }


def _evaluate_outcome(events, request_id, generation):
    matching = []
    generation_mismatch = False
    for event in events:
        if not _validate_event(event):
            return 'invalid', 'invalid_event'
        if event['kind'] != 'outcome':
            continue
        if event['request_id'] != request_id:
            # Stale or unrelated request outcome; cannot satisfy this request.
            continue
        if event['generation'] != generation:
            generation_mismatch = True
            continue
        matching.append(event['payload']['outcome'])

    if generation_mismatch:
        return 'generation_mismatch', 'generation_mismatch'
    if not matching:
        return 'missing', 'missing_terminal_outcome'
    unique = set(matching)
    if unique == {'succeeded', 'failed'}:
        return 'contradictory', 'contradictory_terminal_outcome'
    if unique == {'failed'}:
        return 'failed', 'deferred_execution_failure'
    return 'succeeded', None


def _run_operator_idle_check(service, request_id, generation, events):
    """Run a separate operator idle check. Never promotes failure to success."""
    service_idle = bool(service.operator_recheck())
    event_idle = any(
        _validate_event(ev)
        and ev['kind'] == 'operator_idle'
        and ev['request_id'] == request_id
        and ev['generation'] == generation
        and ev['payload']['idle'] is True
        for ev in events
    )
    return service_idle and event_idle


def execute_deferred_request(service, request_id, events_factory, *,
                             required_identity=None, include_operator_check=True):
    """Dispatch once on ScriptedService and require matching terminal outcome.

    `events_factory(reply_status, generation, idle_reported)` returns the
    in-memory sequence of synthetic events observed after dispatch.
    Completion of outstanding work (`work_completed`) is kept separate from
    verified success (`succeeded`).
    """
    if not _is_exact_str(request_id):
        return {
            'status': 'hold',
            'reason': 'invalid_request_id',
            'request_id': None,
            'generation': None,
            'work_completed': False,
            'idle_reported': False,
            'terminal_outcome': 'missing',
            'succeeded': False,
            'operator_idle_confirmed': False,
            'resource_status': None,
            'dispatch_count': service.requests,
            'retries': 0,
        }

    before = service.observe('preflight')
    if before is None or not observation_matches(before, service.EXPECTED):
        return {
            'status': 'hold',
            'reason': 'preflight_state_mismatch',
            'request_id': request_id,
            'generation': None,
            'work_completed': False,
            'idle_reported': False,
            'terminal_outcome': 'missing',
            'succeeded': False,
            'operator_idle_confirmed': False,
            'resource_status': None,
            'dispatch_count': service.requests,
            'retries': 0,
        }
    if required_identity is not None and before['identity'] != required_identity:
        return {
            'status': 'hold',
            'reason': 'preflight_identity_mismatch',
            'request_id': request_id,
            'generation': None,
            'work_completed': False,
            'idle_reported': False,
            'terminal_outcome': 'missing',
            'succeeded': False,
            'operator_idle_confirmed': False,
            'resource_status': None,
            'dispatch_count': service.requests,
            'retries': 0,
        }

    generation = before['start_generation']
    result = service.request()

    if result['status'] != 'complete':
        resource_status = 'hold' if result['status'] == 'held_completion_resources' else None
        return {
            'status': 'hold',
            'reason': result.get('reason') or result['status'],
            'request_id': request_id,
            'generation': generation,
            'work_completed': False,
            'idle_reported': False,
            'terminal_outcome': 'missing',
            'succeeded': False,
            'operator_idle_confirmed': False,
            'resource_status': resource_status,
            'dispatch_count': service.requests,
            'retries': 0,
        }

    after = service.observe('completion')
    idle_reported = (
        observation_matches(after, service.EXPECTED)
        and after['start_generation'] == generation
        and after['idle'] is True
    )
    try:
        resource_check = compare(service.completion_record, service.operator_limits)
    except Invalid:
        resource_status = 'invalid'
    else:
        resource_status = resource_check['status']

    events = tuple(events_factory(result['status'], generation, idle_reported))
    work_completed = (
        result['status'] == 'complete'
        and idle_reported
        and resource_status == 'ready'
    )
    terminal_outcome, outcome_reason = _evaluate_outcome(events, request_id, generation)

    # Separate operator idle confirmation never alters outcome or status.
    operator_idle_confirmed = (
        _run_operator_idle_check(service, request_id, generation, events)
        if include_operator_check
        else False
    )

    if not work_completed:
        status, reason, succeeded = 'hold', 'completion_not_nominal', False
    elif terminal_outcome != 'succeeded':
        status, reason, succeeded = 'hold', outcome_reason, False
    else:
        status, reason, succeeded = 'clean', None, True

    return {
        'status': status,
        'reason': reason,
        'request_id': request_id,
        'generation': generation,
        'work_completed': work_completed,
        'idle_reported': idle_reported,
        'terminal_outcome': terminal_outcome,
        'succeeded': succeeded,
        'operator_idle_confirmed': operator_idle_confirmed,
        'resource_status': resource_status,
        'dispatch_count': service.requests,
        'retries': 0,
    }


def run_paired_deferred(control, control_req_id, control_events_factory,
                        candidate, candidate_req_id, candidate_events_factory):
    """Run control then candidate; never produce a paired winner on uncertainty."""
    control_summary = execute_deferred_request(
        control, control_req_id, control_events_factory,
        required_identity=CONTROL_IDENTITY,
    )
    if control_summary['status'] != 'clean':
        return {
            'decision': 'hold',
            'reason': f"control_held:{control_summary['reason']}",
            'control': control_summary,
            'candidate': None,
            'paired_result': None,
            'paired_winner': None,
        }

    candidate_summary = execute_deferred_request(
        candidate, candidate_req_id, candidate_events_factory,
        required_identity=CANDIDATE_IDENTITY,
    )
    if candidate_summary['status'] != 'clean':
        return {
            'decision': 'hold',
            'reason': f"candidate_held:{candidate_summary['reason']}",
            'control': control_summary,
            'candidate': candidate_summary,
            'paired_result': None,
            'paired_winner': None,
        }

    return {
        'decision': 'paired',
        'reason': None,
        'control': control_summary,
        'candidate': candidate_summary,
        'paired_result': ('clean', 'clean'),
        'paired_winner': 'comparable',
    }


def _nominal_events(request_id, outcome_events=(), *, include_operator_idle=True):
    def build(reply_status, generation, idle_reported):
        events = [
            _make_event('reply', request_id, generation, {'status': reply_status}),
            _make_event('idle', request_id, generation, {'idle': idle_reported}),
        ]
        events.extend(outcome_events)
        if include_operator_idle:
            events.append(_make_event('operator_idle', request_id, generation, {'idle': True}))
        return events

    return build


class ServerDeferredErrorsTests(unittest.TestCase):
    def test_fully_successful_control_completes_and_succeeds(self):
        service = ScriptedService()
        events = _nominal_events(
            'req-1',
            [_make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})],
        )

        summary = execute_deferred_request(
            service, 'req-1', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'clean')
        self.assertIsNone(summary['reason'])
        self.assertTrue(summary['work_completed'])
        self.assertTrue(summary['idle_reported'])
        self.assertEqual(summary['terminal_outcome'], 'succeeded')
        self.assertTrue(summary['succeeded'])
        self.assertTrue(summary['operator_idle_confirmed'])
        self.assertEqual(summary['resource_status'], 'ready')
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)
        self.assertEqual(service.requests, 1)

    def test_late_execution_failure_after_nominal_reply_and_idle_holds(self):
        service = ScriptedService()
        events = _nominal_events(
            'req-1',
            [_make_event('outcome', 'req-1', 1, {'outcome': 'failed', 'error': 'late_exec_error'})],
        )

        summary = execute_deferred_request(
            service, 'req-1', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'deferred_execution_failure')
        self.assertTrue(summary['work_completed'])
        self.assertTrue(summary['idle_reported'])
        self.assertEqual(summary['terminal_outcome'], 'failed')
        self.assertFalse(summary['succeeded'])
        self.assertEqual(summary['resource_status'], 'ready')
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)
        self.assertEqual(service.requests, 1)

    def test_separate_operator_idle_check_cannot_turn_failed_request_into_success(self):
        service = ScriptedService()
        events = _nominal_events(
            'req-1',
            [_make_event('outcome', 'req-1', 1, {'outcome': 'failed', 'error': 'deferred_fault'})],
            include_operator_idle=True,
        )

        summary = execute_deferred_request(
            service, 'req-1', events, required_identity=CONTROL_IDENTITY,
            include_operator_check=True,
        )

        self.assertTrue(summary['operator_idle_confirmed'])
        self.assertTrue(service.operator_recheck())
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'deferred_execution_failure')
        self.assertFalse(summary['succeeded'])
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)

    def test_absent_terminal_outcome_holds_without_retry(self):
        service = ScriptedService()
        events = _nominal_events('req-1', outcome_events=(), include_operator_idle=True)

        summary = execute_deferred_request(
            service, 'req-1', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'missing_terminal_outcome')
        self.assertTrue(summary['work_completed'])
        self.assertTrue(summary['idle_reported'])
        self.assertEqual(summary['terminal_outcome'], 'missing')
        self.assertFalse(summary['succeeded'])
        self.assertTrue(summary['operator_idle_confirmed'])
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)

    def test_contradictory_success_and_failure_holds_regardless_of_order(self):
        ok = _make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})
        fail = _make_event('outcome', 'req-1', 1, {'outcome': 'failed', 'error': 'late_fault'})

        for label, outcomes in (('success_then_failure', [ok, fail]),
                                ('failure_then_success', [fail, ok])):
            with self.subTest(order=label):
                service = ScriptedService()
                events = _nominal_events('req-1', outcomes, include_operator_idle=True)
                summary = execute_deferred_request(
                    service, 'req-1', events, required_identity=CONTROL_IDENTITY
                )
                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['reason'], 'contradictory_terminal_outcome')
                self.assertTrue(summary['work_completed'])
                self.assertTrue(summary['idle_reported'])
                self.assertEqual(summary['terminal_outcome'], 'contradictory')
                self.assertFalse(summary['succeeded'])
                self.assertTrue(summary['operator_idle_confirmed'])
                self.assertEqual(summary['dispatch_count'], 1)
                self.assertEqual(summary['retries'], 0)

    def test_stale_success_from_earlier_request_cannot_satisfy_current_request(self):
        service = ScriptedService()
        stale_success = _make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})
        events = _nominal_events('req-2', [stale_success], include_operator_idle=True)

        summary = execute_deferred_request(
            service, 'req-2', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'missing_terminal_outcome')
        self.assertTrue(summary['work_completed'])
        self.assertFalse(summary['succeeded'])
        self.assertTrue(summary['operator_idle_confirmed'])
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)

    def test_stale_success_plus_current_failure_holds_as_failed(self):
        service = ScriptedService()
        stale_success = _make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})
        current_failure = _make_event(
            'outcome', 'req-2', 1, {'outcome': 'failed', 'error': 'deferred_exec_error'}
        )
        events = _nominal_events('req-2', [stale_success, current_failure])

        summary = execute_deferred_request(
            service, 'req-2', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'deferred_execution_failure')
        self.assertFalse(summary['succeeded'])
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)

    def test_success_from_wrong_service_generation_holds(self):
        for wrong_gen in (0, 2):
            with self.subTest(generation=wrong_gen):
                service = ScriptedService()
                wrong_gen_success = _make_event(
                    'outcome', 'req-1', wrong_gen, {'outcome': 'succeeded', 'error': None}
                )
                events = _nominal_events('req-1', [wrong_gen_success])

                summary = execute_deferred_request(
                    service, 'req-1', events, required_identity=CONTROL_IDENTITY
                )

                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['reason'], 'generation_mismatch')
                self.assertTrue(summary['work_completed'])
                self.assertFalse(summary['succeeded'])
                self.assertEqual(summary['dispatch_count'], 1)
                self.assertEqual(summary['retries'], 0)

    def test_failed_candidate_following_successful_control_has_no_paired_winner(self):
        cases = (
            ('late_failure',
             [_make_event('outcome', 'cand-1', 1, {'outcome': 'failed', 'error': 'late_err'})],
             'deferred_execution_failure'),
            ('absent_outcome',
             [],
             'missing_terminal_outcome'),
            ('contradictory',
             [_make_event('outcome', 'cand-1', 1, {'outcome': 'succeeded', 'error': None}),
              _make_event('outcome', 'cand-1', 1, {'outcome': 'failed', 'error': 'conflict'})],
             'contradictory_terminal_outcome'),
            ('stale_success',
             [_make_event('outcome', 'cand-0', 1, {'outcome': 'succeeded', 'error': None})],
             'missing_terminal_outcome'),
            ('wrong_generation',
             [_make_event('outcome', 'cand-1', 2, {'outcome': 'succeeded', 'error': None})],
             'generation_mismatch'),
        )

        for name, candidate_outcomes, expected_reason in cases:
            with self.subTest(case=name):
                control = ScriptedService()
                candidate = CandidateService()
                control_events = _nominal_events(
                    'ctrl-1',
                    [_make_event('outcome', 'ctrl-1', 1, {'outcome': 'succeeded', 'error': None})],
                )
                candidate_events = _nominal_events(
                    'cand-1', candidate_outcomes, include_operator_idle=True
                )

                pair = run_paired_deferred(
                    control, 'ctrl-1', control_events,
                    candidate, 'cand-1', candidate_events,
                )

                self.assertEqual(pair['decision'], 'hold')
                self.assertEqual(pair['reason'], f'candidate_held:{expected_reason}')
                self.assertIsNone(pair['paired_result'])
                self.assertIsNone(pair['paired_winner'])
                self.assertEqual(pair['control']['status'], 'clean')
                self.assertEqual(pair['candidate']['status'], 'hold')
                self.assertTrue(pair['candidate']['operator_idle_confirmed'])
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 1)
                self.assertEqual(pair['control']['retries'], 0)
                self.assertEqual(pair['candidate']['retries'], 0)

    def test_control_deferred_failure_blocks_candidate_dispatch(self):
        control = ScriptedService()
        candidate = CandidateService()
        control_events = _nominal_events(
            'ctrl-1',
            [_make_event('outcome', 'ctrl-1', 1, {'outcome': 'failed', 'error': 'ctrl_late_err'})],
        )
        candidate_events = _nominal_events(
            'cand-1',
            [_make_event('outcome', 'cand-1', 1, {'outcome': 'succeeded', 'error': None})],
        )

        pair = run_paired_deferred(
            control, 'ctrl-1', control_events,
            candidate, 'cand-1', candidate_events,
        )

        self.assertEqual(pair['decision'], 'hold')
        self.assertEqual(pair['reason'], 'control_held:deferred_execution_failure')
        self.assertIsNone(pair['candidate'])
        self.assertIsNone(pair['paired_result'])
        self.assertIsNone(pair['paired_winner'])
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

    def test_successful_control_and_candidate_pair_is_clean(self):
        control = ScriptedService()
        candidate = CandidateService()
        control_events = _nominal_events(
            'ctrl-1',
            [_make_event('outcome', 'ctrl-1', 1, {'outcome': 'succeeded', 'error': None})],
        )
        candidate_events = _nominal_events(
            'cand-1',
            [_make_event('outcome', 'cand-1', 1, {'outcome': 'succeeded', 'error': None})],
        )

        pair = run_paired_deferred(
            control, 'ctrl-1', control_events,
            candidate, 'cand-1', candidate_events,
        )

        self.assertEqual(pair['decision'], 'paired')
        self.assertIsNone(pair['reason'])
        self.assertEqual(pair['paired_result'], ('clean', 'clean'))
        self.assertEqual(pair['paired_winner'], 'comparable')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assertEqual(pair['control']['retries'], 0)
        self.assertEqual(pair['candidate']['retries'], 0)

    def test_malformed_outcome_events_and_type_coercion_fail_closed(self):
        bad_events = (
            ('bool_generation',
             {'kind': 'outcome', 'request_id': 'req-1', 'generation': True,
              'payload': {'outcome': 'succeeded', 'error': None}}),
            ('str_subclass_request_id',
             {'kind': 'outcome', 'request_id': EqualString('req-1'), 'generation': 1,
              'payload': {'outcome': 'succeeded', 'error': None}}),
            ('unknown_outcome',
             {'kind': 'outcome', 'request_id': 'req-1', 'generation': 1,
              'payload': {'outcome': 'unknown', 'error': None}}),
            ('succeeded_with_error',
             {'kind': 'outcome', 'request_id': 'req-1', 'generation': 1,
              'payload': {'outcome': 'succeeded', 'error': 'unexpected'}}),
            ('failed_without_error',
             {'kind': 'outcome', 'request_id': 'req-1', 'generation': 1,
              'payload': {'outcome': 'failed', 'error': None}}),
            ('extra_private_field',
             {'kind': 'outcome', 'request_id': 'req-1', 'generation': 1,
              'payload': {'outcome': 'succeeded', 'error': None}, 'private': 'x'}),
        )

        for label, bad in bad_events:
            with self.subTest(case=label):
                service = ScriptedService()
                events = _nominal_events('req-1', [bad])
                summary = execute_deferred_request(
                    service, 'req-1', events, required_identity=CONTROL_IDENTITY
                )
                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['reason'], 'invalid_event')
                self.assertFalse(summary['succeeded'])
                self.assertEqual(summary['dispatch_count'], 1)
                self.assertEqual(summary['retries'], 0)

    def test_resource_hold_blocks_success_even_with_matching_terminal_outcome(self):
        low_headroom = server_record(headroom=100, fixture_id='synthetic-control')
        service = ScriptedService(completion_record=low_headroom)
        events = _nominal_events(
            'req-1',
            [_make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})],
        )

        summary = execute_deferred_request(
            service, 'req-1', events, required_identity=CONTROL_IDENTITY
        )

        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['reason'], 'insufficient_cold_start_available_headroom_bytes')
        self.assertFalse(summary['work_completed'])
        self.assertFalse(summary['succeeded'])
        self.assertEqual(summary['resource_status'], 'hold')
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['retries'], 0)

    def test_uses_no_real_clock(self):
        service = ScriptedService()
        events = _nominal_events(
            'req-1',
            [_make_event('outcome', 'req-1', 1, {'outcome': 'succeeded', 'error': None})],
        )
        with patch.object(time, 'time', side_effect=AssertionError('real clock used')), \
             patch.object(time, 'monotonic', side_effect=AssertionError('real clock used')), \
             patch.object(time, 'perf_counter', side_effect=AssertionError('real clock used')):
            summary = execute_deferred_request(
                service, 'req-1', events, required_identity=CONTROL_IDENTITY
            )
        self.assertEqual(summary['status'], 'clean')
        self.assertEqual(summary['dispatch_count'], 1)


if __name__ == '__main__':
    unittest.main()
