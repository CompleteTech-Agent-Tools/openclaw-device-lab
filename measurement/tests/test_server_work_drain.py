"""In-memory device-work drain checks after server interruption; no hardware or API.

These tests keep submitted and completed device-work observations separate from
queued requests and response delivery. They confirm recovery only when both
``ScriptedService.operator_recheck()`` and the work sequence for the original
generation match, without retrying, mutating history, or promoting any result.
"""

import copy
import unittest

from measurement.tests.test_server_recovery import (
    EqualString,
    MAX_COUNTER,
    ScriptedService,
)


WORK_FIELDS = frozenset((
    'identity', 'version', 'model', 'context', 'start_generation',
    'submitted', 'completed',
))
IDENTITY_FIELDS = ('identity', 'version', 'model', 'context', 'start_generation')


def work_observation(submitted, completed, **overrides):
    """Build one closed synthetic work observation for the original generation."""
    expected = ScriptedService.EXPECTED
    obs = {
        'identity': expected['identity'],
        'version': expected['version'],
        'model': expected['model'],
        'context': expected['context'],
        'start_generation': expected['start_generation'],
        'submitted': submitted,
        'completed': completed,
    }
    obs.update(overrides)
    return obs


def _is_counter(value):
    return type(value) is int and 0 <= value <= MAX_COUNTER


def _has_exact_str_keys(mapping, expected_keys):
    return (
        type(mapping) is dict
        and all(type(key) is str for key in mapping)
        and mapping.keys() == expected_keys
    )


def _check_work_sequence(observations, expected):
    if type(observations) not in (list, tuple) or not observations:
        return 'missing_work_observation'
    previous = None
    last = None
    for entry in observations:
        if entry is None:
            return 'missing_work_observation'
        if not _has_exact_str_keys(entry, WORK_FIELDS):
            return 'invalid_work_observation'
        for key in IDENTITY_FIELDS:
            value = entry[key]
            target = expected[key]
            if type(value) is not type(target) or value != target:
                return 'work_generation_mismatch'
        submitted = entry['submitted']
        completed = entry['completed']
        if not _is_counter(submitted) or not _is_counter(completed):
            return 'invalid_work_count'
        if completed > submitted:
            return 'contradictory_work_count'
        if previous is not None:
            if submitted < previous[0] or completed < previous[1]:
                return 'contradictory_work_regression'
        previous = (submitted, completed)
        last = entry
    if last['completed'] < last['submitted']:
        return 'outstanding_device_work'
    return None


def confirm_recovery(service, work_observations):
    """Require both a matching idle service recheck and accounted device work.

    Returns a closed summary dict with ``promoted`` always ``False``. Never
    retries requests or changes ``service.history`` or the interrupted result.
    """
    if not service.operator_recheck():
        return {'recovered': False, 'reason': 'service_not_ready', 'promoted': False}
    work_error = _check_work_sequence(work_observations, ScriptedService.EXPECTED)
    if work_error is not None:
        return {'recovered': False, 'reason': work_error, 'promoted': False}
    return {'recovered': True, 'reason': 'idle_and_work_accounted', 'promoted': False}


class ServerWorkDrainTests(unittest.TestCase):
    def _interrupt_idle(self, *, operator_observation=ScriptedService.MISSING):
        if operator_observation is ScriptedService.MISSING:
            operator_observation = dict(ScriptedService.EXPECTED)
        service = ScriptedService(operator_observation=operator_observation)
        result = service.request(interrupt=True)
        self.assertEqual(result, {'status': 'held_interrupted'})
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))
        return service, result

    def _assert_held_unpromoted(self, service, result, recovery):
        self.assertEqual(result, {'status': 'held_interrupted'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertIs(recovery['promoted'], False)

    def test_outstanding_device_work_blocks_recovery_when_service_reports_idle(self):
        service, result = self._interrupt_idle()
        self.assertTrue(service.operator_recheck())
        work = [work_observation(2, 0)]
        recovery = confirm_recovery(service, work)
        self.assertEqual(
            recovery,
            {'recovered': False, 'reason': 'outstanding_device_work', 'promoted': False},
        )
        self._assert_held_unpromoted(service, result, recovery)

    def test_partial_completion_blocks_recovery_until_all_work_finishes(self):
        service, result = self._interrupt_idle()
        work = [work_observation(3, 0)]
        for completed in (0, 1, 2):
            if completed > 0:
                work.append(work_observation(3, completed))
            with self.subTest(completed=completed):
                self.assertTrue(service.operator_recheck())
                recovery = confirm_recovery(service, work)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': 'outstanding_device_work',
                     'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

        work.append(work_observation(3, 3))
        recovery = confirm_recovery(service, work)
        self.assertEqual(
            recovery,
            {'recovered': True, 'reason': 'idle_and_work_accounted', 'promoted': False},
        )
        self._assert_held_unpromoted(service, result, recovery)

    def test_missing_work_observation_blocks_recovery(self):
        service, result = self._interrupt_idle()
        cases = (
            ('empty_tuple', ()),
            ('empty_list', []),
            ('only_none', [None]),
            ('trailing_none', [work_observation(2, 0), None]),
            ('gap_before_completion', [work_observation(2, 0), None, work_observation(2, 2)]),
        )
        for name, work in cases:
            with self.subTest(case=name):
                self.assertTrue(service.operator_recheck())
                recovery = confirm_recovery(service, work)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': 'missing_work_observation',
                     'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

    def test_reset_across_restart_cannot_confirm_recovery(self):
        with self.subTest(case='service_restart_with_reset_work'):
            service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
            result = service.request(interrupt=True, restart_during=True)
            self.assertEqual(service.state['start_generation'], 2)
            self.assertFalse(service.operator_recheck())
            for work in (
                [work_observation(0, 0, start_generation=2)],
                [work_observation(0, 0, start_generation=1)],
                [work_observation(2, 1), work_observation(0, 0, start_generation=2)],
            ):
                recovery = confirm_recovery(service, work)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': 'service_not_ready', 'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

        with self.subTest(case='generation_change_in_work_sequence'):
            service, result = self._interrupt_idle()
            self.assertTrue(service.operator_recheck())
            work = [
                work_observation(2, 1, start_generation=1),
                work_observation(0, 0, start_generation=2),
            ]
            recovery = confirm_recovery(service, work)
            self.assertEqual(
                recovery,
                {'recovered': False, 'reason': 'work_generation_mismatch',
                 'promoted': False},
            )
            self._assert_held_unpromoted(service, result, recovery)

        with self.subTest(case='counter_reset_within_same_generation'):
            service, result = self._interrupt_idle()
            for work in (
                [work_observation(2, 1), work_observation(0, 0)],
                [work_observation(2, 1), work_observation(2, 0)],
                [work_observation(3, 2), work_observation(1, 1)],
            ):
                recovery = confirm_recovery(service, work)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': 'contradictory_work_regression',
                     'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

    def test_contradictory_and_malformed_work_counts_fail_closed(self):
        service, result = self._interrupt_idle()
        equal_key = work_observation(1, 1)
        equal_key[EqualString('submitted')] = equal_key.pop('submitted')
        missing_completed = work_observation(1, 1)
        del missing_completed['completed']
        cases = (
            ('completed_exceeds_submitted', [work_observation(1, 2)], 'contradictory_work_count'),
            ('negative_submitted', [work_observation(-1, 0)], 'invalid_work_count'),
            ('negative_completed', [work_observation(0, -1)], 'invalid_work_count'),
            ('bool_submitted', [work_observation(True, 0)], 'invalid_work_count'),
            ('bool_completed', [work_observation(1, True)], 'invalid_work_count'),
            ('overflow_submitted', [work_observation(MAX_COUNTER + 1, 0)], 'invalid_work_count'),
            ('overflow_completed', [work_observation(MAX_COUNTER + 1, MAX_COUNTER + 1)],
             'invalid_work_count'),
            ('submitted_regression', [work_observation(3, 1), work_observation(2, 2)],
             'contradictory_work_regression'),
            ('completed_regression', [work_observation(3, 2), work_observation(3, 1)],
             'contradictory_work_regression'),
            ('bool_generation', [work_observation(1, 1, start_generation=True)],
             'work_generation_mismatch'),
            ('wrong_identity', [work_observation(1, 1, identity='replacement-service')],
             'work_generation_mismatch'),
            ('wrong_model', [work_observation(1, 1, model='model-b')],
             'work_generation_mismatch'),
            ('wrong_version', [work_observation(1, 1, version='v2')],
             'work_generation_mismatch'),
            ('wrong_context', [work_observation(1, 1, context='ctx-b')],
             'work_generation_mismatch'),
            ('extra_queue_field', [work_observation(1, 1, queued=0)], 'invalid_work_observation'),
            ('extra_delivery_field', [work_observation(1, 1, delivered=True)],
             'invalid_work_observation'),
            ('missing_completed', [missing_completed], 'invalid_work_observation'),
            ('equal_string_key', [equal_key], 'invalid_work_observation'),
            ('non_dict_entry', ['submitted=1,completed=1'], 'invalid_work_observation'),
        )
        for name, work, expected_reason in cases:
            with self.subTest(case=name):
                recovery = confirm_recovery(service, work)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': expected_reason, 'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

    def test_accounted_work_alone_cannot_recover_non_idle_or_mismatched_service(self):
        expected = ScriptedService.EXPECTED
        accounted = [work_observation(2, 0), work_observation(2, 2)]
        cases = (
            ('still_busy', dict(expected, idle=False)),
            ('unloaded', dict(expected, loaded=False)),
            ('wrong_model', dict(expected, model='model-b')),
            ('wrong_version', dict(expected, version='v2')),
            ('wrong_context', dict(expected, context='ctx-b')),
            ('changed_generation', dict(expected, start_generation=2)),
            ('replacement_identity', dict(expected, identity='replacement-service')),
            ('missing_observation', None),
        )
        for name, observation in cases:
            with self.subTest(case=name):
                service, result = self._interrupt_idle(operator_observation=observation)
                self.assertFalse(service.operator_recheck())
                recovery = confirm_recovery(service, accounted)
                self.assertEqual(
                    recovery,
                    {'recovered': False, 'reason': 'service_not_ready', 'promoted': False},
                )
                self._assert_held_unpromoted(service, result, recovery)

    def test_cpu_only_control_with_explicit_zero_device_work_confirms_without_promotion(self):
        service, result = self._interrupt_idle()
        self.assertTrue(service.operator_recheck())
        cpu_only_work = [work_observation(0, 0)]
        recovery = confirm_recovery(service, cpu_only_work)
        self.assertEqual(
            recovery,
            {'recovered': True, 'reason': 'idle_and_work_accounted', 'promoted': False},
        )
        self._assert_held_unpromoted(service, result, recovery)

    def test_reordered_work_fields_and_multiple_submissions_match_when_accounted(self):
        service, result = self._interrupt_idle()
        raw = [
            work_observation(1, 0),
            work_observation(2, 1),
            work_observation(2, 2),
        ]
        reordered = [{key: entry[key] for key in reversed(tuple(entry))} for entry in raw]
        recovery = confirm_recovery(service, reordered)
        self.assertEqual(
            recovery,
            {'recovered': True, 'reason': 'idle_and_work_accounted', 'promoted': False},
        )
        self._assert_held_unpromoted(service, result, recovery)

    def test_recovery_check_does_not_mutate_inputs_or_history(self):
        service, result = self._interrupt_idle()
        work = [work_observation(2, 1), work_observation(2, 2)]
        work_before = copy.deepcopy(work)
        result_before = copy.deepcopy(result)
        history_before = list(service.history)

        recovery = confirm_recovery(service, work)
        self.assertEqual(
            recovery,
            {'recovered': True, 'reason': 'idle_and_work_accounted', 'promoted': False},
        )
        self.assertEqual(work, work_before)
        self.assertEqual(result, result_before)
        self.assertEqual(service.history, history_before)
        self.assertEqual(service.requests, 1)


if __name__ == '__main__':
    unittest.main()
