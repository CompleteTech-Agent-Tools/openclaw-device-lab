"""In-memory response-stream interruption tests; no sockets or client API."""

import json
import unittest

from measurement.tests.test_server_recovery import ScriptedService


class ResponseStreamFixture:
    """Synthetic response stream bound to one dispatched request ID."""

    def __init__(self, request_id):
        if type(request_id) is not str or not request_id:
            raise ValueError('request_id must be a non-empty string')
        self.request_id = request_id
        self._received = 0
        self._delayed = 0
        self._unread = 0
        self._cancelled = False
        self._close_status = 'open'
        self._seen_text = []

    def receive_fragment(self, text):
        if type(text) is not str:
            raise ValueError('fragment must be a string')
        self._seen_text.append(text)
        self._received += 1

    def cancel(self):
        self._cancelled = True

    def deliver_delayed(self, text):
        if type(text) is not str:
            raise ValueError('fragment must be a string')
        self._seen_text.append(text)
        self._delayed += 1
        self._unread += 1

    def drain_unread(self):
        self._unread = 0

    def observe_close(self, close_request_id):
        if close_request_id is None:
            self._close_status = 'unavailable'
            return
        if type(close_request_id) is not str or close_request_id != self.request_id:
            self._close_status = 'wrong_request'
            return
        self._close_status = 'closed'

    @property
    def received_fragments(self):
        return self._received

    @property
    def delayed_fragments(self):
        return self._delayed

    @property
    def unread_fragments(self):
        return self._unread

    @property
    def cancelled(self):
        return self._cancelled

    @property
    def close_status(self):
        return self._close_status

    @property
    def safe_to_dispose(self):
        return self._close_status == 'closed' and self._unread == 0

    @property
    def seen_text(self):
        return tuple(self._seen_text)


def summarize_attempt(service, attempt, stream):
    """Build a sanitized summary without retaining any fragment text."""
    attempt_status = attempt['status']
    service_idle_observed = service.operator_recheck()
    stream_disposal_safe = stream.safe_to_dispose
    if attempt_status == 'complete' and not stream.cancelled and stream_disposal_safe:
        answer_status = 'complete'
    elif attempt_status == 'hold':
        answer_status = 'none'
    else:
        answer_status = 'incomplete'
    return {
        'attempt_status': attempt_status,
        'answer_status': answer_status,
        'service_idle_observed': service_idle_observed,
        'stream_close_status': stream.close_status,
        'stream_disposal_safe': stream_disposal_safe,
        'can_clear_slot': service_idle_observed and stream_disposal_safe,
        'received_fragments': stream.received_fragments,
        'delayed_fragments': stream.delayed_fragments,
        'unread_fragments': stream.unread_fragments,
        'dispatch_count': service.requests,
        'history': tuple(service.history),
        'retried': service.requests > 1,
        'promoted': False,
    }


class ServerResponseStreamTests(unittest.TestCase):
    EXPECTED_KEYS = {
        'attempt_status',
        'answer_status',
        'service_idle_observed',
        'stream_close_status',
        'stream_disposal_safe',
        'can_clear_slot',
        'received_fragments',
        'delayed_fragments',
        'unread_fragments',
        'dispatch_count',
        'history',
        'retried',
        'promoted',
    }

    def assert_sanitized_summary(self, summary, fragments):
        self.assertEqual(set(summary.keys()), self.EXPECTED_KEYS)
        encoded = json.dumps(summary, sort_keys=True)
        rendered = repr(summary)
        for text in fragments:
            self.assertNotIn(text, encoded)
            self.assertNotIn(text, rendered)

    def test_uninterrupted_control_completes_without_promotion_or_text(self):
        service = ScriptedService()
        stream = ResponseStreamFixture('req-control')
        attempt = service.request()
        stream.receive_fragment('control-fragment-one')
        stream.receive_fragment('control-fragment-two')
        stream.observe_close('req-control')

        summary = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(summary, stream.seen_text)
        self.assertEqual(summary['attempt_status'], 'complete')
        self.assertEqual(summary['answer_status'], 'complete')
        self.assertTrue(summary['service_idle_observed'])
        self.assertEqual(summary['stream_close_status'], 'closed')
        self.assertTrue(summary['stream_disposal_safe'])
        self.assertTrue(summary['can_clear_slot'])
        self.assertEqual(summary['received_fragments'], 2)
        self.assertEqual(summary['delayed_fragments'], 0)
        self.assertEqual(summary['unread_fragments'], 0)
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['history'], ('dispatch',))
        self.assertFalse(summary['retried'])
        self.assertFalse(summary['promoted'])

    def test_cancel_before_any_fragment_holds_disposal_until_close(self):
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        stream = ResponseStreamFixture('req-cancel-early')
        attempt = service.request(interrupt=True)
        stream.cancel()

        before_close = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(before_close, stream.seen_text)
        self.assertEqual(before_close['attempt_status'], 'held_interrupted')
        self.assertEqual(before_close['answer_status'], 'incomplete')
        self.assertTrue(before_close['service_idle_observed'])
        self.assertEqual(before_close['stream_close_status'], 'open')
        self.assertFalse(before_close['stream_disposal_safe'])
        self.assertFalse(before_close['can_clear_slot'])
        self.assertEqual(before_close['received_fragments'], 0)
        self.assertEqual(before_close['delayed_fragments'], 0)
        self.assertEqual(before_close['unread_fragments'], 0)
        self.assertEqual(before_close['dispatch_count'], 1)
        self.assertEqual(before_close['history'], ('dispatch',))
        self.assertFalse(before_close['retried'])
        self.assertFalse(before_close['promoted'])

        stream.observe_close('req-cancel-early')
        after_close = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(after_close, stream.seen_text)
        self.assertTrue(after_close['service_idle_observed'])
        self.assertEqual(after_close['stream_close_status'], 'closed')
        self.assertTrue(after_close['stream_disposal_safe'])
        self.assertTrue(after_close['can_clear_slot'])
        self.assertEqual(after_close['attempt_status'], 'held_interrupted')
        self.assertEqual(after_close['answer_status'], 'incomplete')
        self.assertEqual(after_close['dispatch_count'], 1)
        self.assertFalse(after_close['retried'])
        self.assertFalse(after_close['promoted'])

    def test_partial_response_and_delayed_fragments_block_disposal_while_idle(self):
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        stream = ResponseStreamFixture('req-partial')
        attempt = service.request(interrupt=True)
        stream.receive_fragment('partial-secret-alpha')
        stream.cancel()
        stream.deliver_delayed('delayed-secret-beta')
        stream.deliver_delayed('delayed-secret-gamma')

        open_summary = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(open_summary, stream.seen_text)
        self.assertTrue(open_summary['service_idle_observed'])
        self.assertEqual(open_summary['stream_close_status'], 'open')
        self.assertFalse(open_summary['stream_disposal_safe'])
        self.assertFalse(open_summary['can_clear_slot'])
        self.assertEqual(open_summary['received_fragments'], 1)
        self.assertEqual(open_summary['delayed_fragments'], 2)
        self.assertEqual(open_summary['unread_fragments'], 2)
        self.assertEqual(open_summary['attempt_status'], 'held_interrupted')
        self.assertEqual(open_summary['answer_status'], 'incomplete')
        self.assertEqual(open_summary['dispatch_count'], 1)
        self.assertFalse(open_summary['retried'])
        self.assertFalse(open_summary['promoted'])

        # Even a matching close does not make disposal safe while output is unread.
        stream.observe_close('req-partial')
        unread_after_close = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(unread_after_close, stream.seen_text)
        self.assertTrue(unread_after_close['service_idle_observed'])
        self.assertEqual(unread_after_close['stream_close_status'], 'closed')
        self.assertFalse(unread_after_close['stream_disposal_safe'])
        self.assertFalse(unread_after_close['can_clear_slot'])
        self.assertEqual(unread_after_close['unread_fragments'], 2)

        stream.drain_unread()
        drained = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(drained, stream.seen_text)
        self.assertTrue(drained['stream_disposal_safe'])
        self.assertTrue(drained['can_clear_slot'])
        self.assertEqual(drained['attempt_status'], 'held_interrupted')
        self.assertEqual(drained['answer_status'], 'incomplete')
        self.assertEqual(drained['dispatch_count'], 1)
        self.assertFalse(drained['retried'])
        self.assertFalse(drained['promoted'])

        # Late output arriving after close re-blocks safe disposal.
        stream.deliver_delayed('delayed-after-close-secret')
        late = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(late, stream.seen_text)
        self.assertFalse(late['stream_disposal_safe'])
        self.assertFalse(late['can_clear_slot'])
        self.assertEqual(late['delayed_fragments'], 3)
        self.assertEqual(late['unread_fragments'], 1)
        self.assertEqual(late['dispatch_count'], 1)
        self.assertFalse(late['retried'])
        self.assertFalse(late['promoted'])

    def test_unavailable_close_observation_prevents_safe_disposal(self):
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        stream = ResponseStreamFixture('req-unavail-close')
        attempt = service.request(interrupt=True)
        stream.receive_fragment('secret-fragment-unavailable')
        stream.cancel()
        stream.observe_close(None)

        summary = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(summary, stream.seen_text)
        self.assertTrue(summary['service_idle_observed'])
        self.assertEqual(summary['stream_close_status'], 'unavailable')
        self.assertFalse(summary['stream_disposal_safe'])
        self.assertFalse(summary['can_clear_slot'])
        self.assertEqual(summary['attempt_status'], 'held_interrupted')
        self.assertEqual(summary['answer_status'], 'incomplete')
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['history'], ('dispatch',))
        self.assertFalse(summary['retried'])
        self.assertFalse(summary['promoted'])

    def test_close_for_different_request_does_not_close_dispatched_stream(self):
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        stream = ResponseStreamFixture('req-one')
        attempt = service.request(interrupt=True)
        stream.receive_fragment('secret-fragment-wrong-close')
        stream.cancel()
        stream.observe_close('req-two')

        summary = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(summary, stream.seen_text)
        self.assertTrue(summary['service_idle_observed'])
        self.assertEqual(summary['stream_close_status'], 'wrong_request')
        self.assertFalse(summary['stream_disposal_safe'])
        self.assertFalse(summary['can_clear_slot'])
        self.assertEqual(summary['attempt_status'], 'held_interrupted')
        self.assertEqual(summary['answer_status'], 'incomplete')
        self.assertEqual(summary['dispatch_count'], 1)
        self.assertEqual(summary['history'], ('dispatch',))
        self.assertFalse(summary['retried'])
        self.assertFalse(summary['promoted'])

    def test_restart_before_final_fragment_keeps_slot_and_answer_held(self):
        for interrupt in (True, False):
            with self.subTest(interrupt=interrupt):
                service = ScriptedService(
                    operator_observation=dict(ScriptedService.EXPECTED)
                )
                stream = ResponseStreamFixture('req-restart')
                attempt = service.request(interrupt=interrupt, restart_during=True)
                stream.receive_fragment('secret-before-restart')
                stream.cancel()
                stream.observe_close('req-restart')

                summary = summarize_attempt(service, attempt, stream)
                self.assert_sanitized_summary(summary, stream.seen_text)
                expected_attempt = (
                    'held_interrupted' if interrupt else 'held_completion_state'
                )
                self.assertEqual(summary['attempt_status'], expected_attempt)
                self.assertEqual(summary['answer_status'], 'incomplete')
                self.assertFalse(summary['service_idle_observed'])
                self.assertEqual(summary['stream_close_status'], 'closed')
                self.assertTrue(summary['stream_disposal_safe'])
                self.assertFalse(summary['can_clear_slot'])
                self.assertEqual(summary['dispatch_count'], 1)
                self.assertEqual(summary['history'], ('dispatch',))
                self.assertFalse(summary['retried'])
                self.assertFalse(summary['promoted'])

    def test_matching_close_cannot_clear_busy_unloaded_or_wrong_model_service(self):
        cases = (
            ('busy', dict(ScriptedService.EXPECTED, idle=False)),
            ('unloaded', dict(ScriptedService.EXPECTED, loaded=False)),
            ('wrong_model', dict(ScriptedService.EXPECTED, model='model-b')),
        )
        for label, operator_observation in cases:
            with self.subTest(case=label):
                service = ScriptedService(operator_observation=operator_observation)
                stream = ResponseStreamFixture(f'req-{label}')
                attempt = service.request(interrupt=True)
                stream.receive_fragment(f'secret-fragment-{label}')
                stream.cancel()
                stream.observe_close(f'req-{label}')

                summary = summarize_attempt(service, attempt, stream)
                self.assert_sanitized_summary(summary, stream.seen_text)
                self.assertFalse(summary['service_idle_observed'])
                self.assertEqual(summary['stream_close_status'], 'closed')
                self.assertTrue(summary['stream_disposal_safe'])
                self.assertFalse(summary['can_clear_slot'])
                self.assertEqual(summary['attempt_status'], 'held_interrupted')
                self.assertEqual(summary['answer_status'], 'incomplete')
                self.assertEqual(summary['dispatch_count'], 1)
                self.assertEqual(summary['history'], ('dispatch',))
                self.assertFalse(summary['retried'])
                self.assertFalse(summary['promoted'])

    def test_idle_recheck_cannot_turn_interrupted_answer_into_complete(self):
        service = ScriptedService(
            operator_observation=dict(ScriptedService.EXPECTED, idle=False)
        )
        stream = ResponseStreamFixture('req-recheck')
        attempt = service.request(interrupt=True)
        stream.receive_fragment('secret-interrupted-fragment')
        stream.cancel()
        stream.observe_close('req-recheck')

        first = summarize_attempt(service, attempt, stream)
        self.assertFalse(first['service_idle_observed'])
        self.assertFalse(first['can_clear_slot'])
        self.assertEqual(first['attempt_status'], 'held_interrupted')
        self.assertEqual(first['answer_status'], 'incomplete')

        service.observations['operator'] = dict(ScriptedService.EXPECTED)
        second = summarize_attempt(service, attempt, stream)
        self.assert_sanitized_summary(second, stream.seen_text)
        self.assertTrue(second['service_idle_observed'])
        self.assertTrue(second['stream_disposal_safe'])
        self.assertTrue(second['can_clear_slot'])
        self.assertEqual(attempt, {'status': 'held_interrupted'})
        self.assertEqual(second['attempt_status'], 'held_interrupted')
        self.assertEqual(second['answer_status'], 'incomplete')
        self.assertEqual(second['dispatch_count'], 1)
        self.assertEqual(second['history'], ('dispatch',))
        self.assertFalse(second['retried'])
        self.assertFalse(second['promoted'])


if __name__ == '__main__':
    unittest.main()
