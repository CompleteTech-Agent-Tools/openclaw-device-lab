"""In-memory listener-scope recovery cases; no sockets, host inspection, or upstream APIs."""

import copy
import unittest

from measurement.tests.test_server_recovery import (
    EqualString,
    ScriptedService,
    choose_baseline_only,
    choose_control_first,
    observation_matches,
    server_record,
)


LISTENER_FIELDS = frozenset(('binding', 'scope', 'owner', 'start_generation'))
OBSERVATION_FIELDS = frozenset(('complete', 'listeners'))

# Opaque fixture labels only; no IP addresses, ports, hostnames, or socket paths.
EXPECTED_LISTENER = {
    'binding': 'loopback-dedicated-a',
    'scope': 'loopback',
    'owner': ScriptedService.EXPECTED['identity'],
    'start_generation': ScriptedService.EXPECTED['start_generation'],
}
EXTRA_WILDCARD_LISTENER = {
    'binding': 'wildcard-extra-a',
    'scope': 'wildcard',
    'owner': ScriptedService.EXPECTED['identity'],
    'start_generation': ScriptedService.EXPECTED['start_generation'],
}
DIFFERENT_OWNER_LISTENER = {
    'binding': 'loopback-dedicated-a',
    'scope': 'loopback',
    'owner': 'other-owner',
    'start_generation': ScriptedService.EXPECTED['start_generation'],
}
REPLACEMENT_LISTENER = {
    'binding': 'loopback-replacement-b',
    'scope': 'loopback',
    'owner': ScriptedService.EXPECTED['identity'],
    'start_generation': ScriptedService.EXPECTED['start_generation'],
}
CHANGED_SCOPE_LISTENER = {
    'binding': 'loopback-dedicated-a',
    'scope': 'wildcard',
    'owner': ScriptedService.EXPECTED['identity'],
    'start_generation': ScriptedService.EXPECTED['start_generation'],
}
CHANGED_GENERATION_LISTENER = {
    'binding': 'loopback-dedicated-a',
    'scope': 'loopback',
    'owner': ScriptedService.EXPECTED['identity'],
    'start_generation': ScriptedService.EXPECTED['start_generation'] + 1,
}

FORBIDDEN_SUMMARY_TOKENS = (
    'loopback-dedicated-a',
    'loopback-replacement-b',
    'wildcard-extra-a',
    'loopback',
    'wildcard',
    'other-owner',
    'fixture-service',
    'scope',
    'owner',
)


def complete_listeners(*entries, complete=True):
    """Build a synthetic observation of the complete listener set."""
    return {
        'complete': complete,
        'listeners': [copy.deepcopy(entry) for entry in entries],
    }


def _valid_listener_entry(entry):
    if type(entry) is not dict:
        return False
    if any(type(key) is not str for key in entry):
        return False
    if entry.keys() != LISTENER_FIELDS:
        return False
    if type(entry['binding']) is not str or not entry['binding']:
        return False
    if type(entry['scope']) is not str or not entry['scope']:
        return False
    if type(entry['owner']) is not str or not entry['owner']:
        return False
    if type(entry['start_generation']) is not int or entry['start_generation'] < 0:
        return False
    return True


def classify_listener_observation(observation, expected_state, expected_listener):
    """Return 'missing', 'incomplete', 'mismatch', or 'ok' without echoing endpoint detail."""
    if observation is None:
        return 'missing'
    if type(observation) is not dict:
        return 'incomplete'
    if any(type(key) is not str for key in observation):
        return 'incomplete'
    if observation.keys() != OBSERVATION_FIELDS:
        return 'incomplete'
    if type(observation['complete']) is not bool or observation['complete'] is not True:
        return 'incomplete'
    listeners = observation['listeners']
    if type(listeners) is not list:
        return 'incomplete'
    if any(not _valid_listener_entry(entry) for entry in listeners):
        return 'incomplete'

    # Expected listener must be bound to the expected service identity and generation.
    if (expected_listener['owner'] != expected_state['identity'] or
            expected_listener['start_generation'] != expected_state['start_generation']):
        return 'mismatch'

    if len(listeners) != 1:
        return 'mismatch'
    only = listeners[0]
    if not observation_matches(only, expected_listener):
        return 'mismatch'
    return 'ok'


class ListenerScriptedService(ScriptedService):
    """Test-local ScriptedService extension checking synthetic listener sets."""

    def __init__(self, *, expected_listener=ScriptedService.MISSING,
                 listener_state=ScriptedService.MISSING,
                 preflight_listener=ScriptedService.MISSING,
                 completion_listener=ScriptedService.MISSING,
                 operator_listener=ScriptedService.MISSING,
                 **kwargs):
        super().__init__(**kwargs)
        self.expected_listener = (
            copy.deepcopy(EXPECTED_LISTENER)
            if expected_listener is self.MISSING
            else copy.deepcopy(expected_listener)
        )
        self.listener_state = (
            complete_listeners(self.expected_listener)
            if listener_state is self.MISSING
            else copy.deepcopy(listener_state)
        )
        self.listener_observations = {
            'preflight': copy.deepcopy(preflight_listener)
            if preflight_listener is not self.MISSING else self.MISSING,
            'completion': copy.deepcopy(completion_listener)
            if completion_listener is not self.MISSING else self.MISSING,
            'operator': copy.deepcopy(operator_listener)
            if operator_listener is not self.MISSING else self.MISSING,
        }
        self._pending_listener_change = self.MISSING

    def listener_status(self, point):
        raw = self.listener_observations[point]
        observation = self.listener_state if raw is self.MISSING else raw
        return classify_listener_observation(
            observation, self.EXPECTED, self.expected_listener
        )

    def observe(self, point):
        if point == 'completion' and self._pending_listener_change is not self.MISSING:
            self.listener_state = copy.deepcopy(self._pending_listener_change)
            self._pending_listener_change = self.MISSING
            self.original_lost = True
        obs = super().observe(point)
        if obs is None or obs is self.INVALID:
            return obs
        status = self.listener_status(point)
        if status == 'missing':
            return None
        if status != 'ok':
            return self.INVALID
        return obs

    def preflight(self):
        base = super().observe('preflight')
        if base is None:
            return 'missing_status'
        if not observation_matches(base, self.EXPECTED):
            return 'state_mismatch'
        listener_state = self.listener_status('preflight')
        if listener_state == 'missing':
            return 'missing_listener_status'
        if listener_state == 'incomplete':
            return 'incomplete_listener_status'
        if listener_state != 'ok':
            return 'listener_state_mismatch'
        return super().preflight()

    def request(self, *, interrupt=False, restart_during=False, change_during=None,
                listener_change_during=ScriptedService.MISSING):
        self._pending_listener_change = listener_change_during
        try:
            result = super().request(
                interrupt=interrupt,
                restart_during=restart_during,
                change_during=change_during,
            )
            if result['status'] == 'held_interrupted' and listener_change_during is not self.MISSING:
                self.listener_state = copy.deepcopy(listener_change_during)
                self.original_lost = True
            elif (result['status'] == 'held_completion_state' and
                    self.listener_status('completion') != 'ok'):
                self.original_lost = True
            return result
        finally:
            self._pending_listener_change = self.MISSING

    def current_role_binding(self):
        return (
            super().current_role_binding()
            and classify_listener_observation(
                self.listener_state, self.EXPECTED, self.expected_listener
            ) == 'ok'
        )


def fault_observations():
    """Return synthetic listener-set faults while service identity/model/idle stay valid."""
    return {
        'extra_wildcard': complete_listeners(EXPECTED_LISTENER, EXTRA_WILDCARD_LISTENER),
        'different_owner': complete_listeners(DIFFERENT_OWNER_LISTENER),
        'removed_listener': complete_listeners(),
        'replacement_listener': complete_listeners(REPLACEMENT_LISTENER),
        'changed_scope': complete_listeners(CHANGED_SCOPE_LISTENER),
        'changed_generation': complete_listeners(CHANGED_GENERATION_LISTENER),
        'duplicate_expected': complete_listeners(EXPECTED_LISTENER, EXPECTED_LISTENER),
        'contradictory_same_binding': complete_listeners(
            EXPECTED_LISTENER, DIFFERENT_OWNER_LISTENER
        ),
        'incomplete_flag_false': complete_listeners(EXPECTED_LISTENER, complete=False),
        'incomplete_flag_int': complete_listeners(EXPECTED_LISTENER, complete=1),
        'missing_observation': None,
        'missing_complete_key': {'listeners': [copy.deepcopy(EXPECTED_LISTENER)]},
        'missing_listeners_key': {'complete': True},
        'extra_observation_key': {
            'complete': True,
            'listeners': [copy.deepcopy(EXPECTED_LISTENER)],
            'extra': True,
        },
        'listeners_not_list': {
            'complete': True,
            'listeners': (copy.deepcopy(EXPECTED_LISTENER),),
        },
        'entry_not_dict': {'complete': True, 'listeners': ['not-a-dict']},
        'entry_missing_owner': {
            'complete': True,
            'listeners': [{
                'binding': EXPECTED_LISTENER['binding'],
                'scope': EXPECTED_LISTENER['scope'],
                'start_generation': EXPECTED_LISTENER['start_generation'],
            }],
        },
        'entry_extra_key': {
            'complete': True,
            'listeners': [dict(EXPECTED_LISTENER, extra='value')],
        },
        'entry_bool_generation': {
            'complete': True,
            'listeners': [dict(EXPECTED_LISTENER, start_generation=True)],
        },
        'entry_str_subclass_scope': {
            'complete': True,
            'listeners': [dict(EXPECTED_LISTENER, scope=EqualString('loopback'))],
        },
    }


def expected_preflight_reason(name):
    if name == 'missing_observation':
        return 'missing_listener_status'
    if name in (
        'incomplete_flag_false',
        'incomplete_flag_int',
        'missing_complete_key',
        'missing_listeners_key',
        'extra_observation_key',
        'listeners_not_list',
        'entry_not_dict',
        'entry_missing_owner',
        'entry_extra_key',
        'entry_bool_generation',
        'entry_str_subclass_scope',
    ):
        return 'incomplete_listener_status'
    return 'listener_state_mismatch'


def make_capacity_pair(**control_or_candidate_kwargs):
    control_kwargs = control_or_candidate_kwargs.pop('control', {})
    candidate_kwargs = control_or_candidate_kwargs.pop('candidate', {})
    if control_or_candidate_kwargs:
        raise AssertionError(f'unexpected kwargs: {control_or_candidate_kwargs}')
    control = ListenerScriptedService(
        record=server_record(memory=1_000_000_000, fixture_id='synthetic-control'),
        **control_kwargs,
    )
    candidate = ListenerScriptedService(
        record=server_record(memory=1_000_000_000, fixture_id='synthetic-candidate'),
        **candidate_kwargs,
    )
    return control, candidate


class ServerListenerRecoveryTests(unittest.TestCase):
    def assertNoEndpointDetail(self, payload):
        rendered = repr(payload)
        for token in FORBIDDEN_SUMMARY_TOKENS:
            self.assertNotIn(token, rendered)

    def test_matching_listener_observation_allows_request_and_recheck(self):
        service = ListenerScriptedService(
            preflight_listener=complete_listeners(EXPECTED_LISTENER),
            completion_listener=complete_listeners(EXPECTED_LISTENER),
            operator_listener=complete_listeners(EXPECTED_LISTENER),
        )
        self.assertIsNone(service.preflight())
        result = service.request()
        self.assertEqual(result, {'status': 'complete'})
        self.assertNoEndpointDetail(result)
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertTrue(service.operator_recheck())
        self.assertTrue(service.current_role_binding())
        self.assertEqual(service.requests, 1)

    def test_preflight_holds_on_listener_drift_with_zero_dispatches(self):
        for name, obs in fault_observations().items():
            with self.subTest(case=name):
                service = ListenerScriptedService(preflight_listener=obs)
                # Service status fields stay valid: right model, generation and idle state.
                self.assertEqual(service.state, ScriptedService.EXPECTED)
                result = service.request()
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['reason'], expected_preflight_reason(name))
                self.assertNoEndpointDetail(result)
                self.assertEqual(service.requests, 0)
                self.assertEqual(service.history, [])

    def test_completion_holds_on_listener_drift_with_single_dispatch_and_no_retry(self):
        for name, obs in fault_observations().items():
            with self.subTest(case=name):
                service = ListenerScriptedService(completion_listener=obs)
                result = service.request()
                self.assertEqual(result, {'status': 'held_completion_state'})
                self.assertNoEndpointDetail(result)
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])
                self.assertTrue(service.original_lost)
                # Even if operator later reports the expected or a replacement listener,
                # recovery cannot be claimed once listener loss occurred.
                service.listener_observations['operator'] = complete_listeners(EXPECTED_LISTENER)
                self.assertFalse(service.operator_recheck())
                service.listener_observations['operator'] = complete_listeners(
                    REPLACEMENT_LISTENER
                )
                self.assertFalse(service.operator_recheck())
                self.assertFalse(service.current_role_binding())
                self.assertEqual(service.requests, 1)

    def test_listener_change_during_request_marks_original_lost_and_refuses_recovery(self):
        for name in (
            'extra_wildcard',
            'different_owner',
            'removed_listener',
            'replacement_listener',
            'contradictory_same_binding',
            'incomplete_flag_false',
        ):
            with self.subTest(case=name):
                drift = fault_observations()[name]
                service = ListenerScriptedService()
                result = service.request(listener_change_during=drift)
                self.assertEqual(result, {'status': 'held_completion_state'})
                self.assertNoEndpointDetail(result)
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])
                self.assertTrue(service.original_lost)
                self.assertFalse(service.operator_recheck())
                self.assertFalse(service.current_role_binding())
                self.assertEqual(service.requests, 1)

    def test_preflight_failure_does_not_apply_listener_change_during(self):
        service = ListenerScriptedService(
            preflight_listener=complete_listeners(EXPECTED_LISTENER, EXTRA_WILDCARD_LISTENER)
        )
        before = copy.deepcopy(service.listener_state)
        result = service.request(listener_change_during=complete_listeners())
        self.assertEqual(result, {'status': 'hold', 'reason': 'listener_state_mismatch'})
        self.assertNoEndpointDetail(result)
        self.assertEqual(service.requests, 0)
        self.assertEqual(service.history, [])
        self.assertEqual(service.listener_state, before)
        self.assertFalse(service.original_lost)

    def test_operator_recheck_after_interruption_rejects_listener_drift_and_replacement(self):
        service = ListenerScriptedService()
        attempt = service.request(interrupt=True)
        self.assertEqual(attempt, {'status': 'held_interrupted'})
        self.assertNoEndpointDetail(attempt)
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

        # Service reports idle with matching model/generation, but listener drifted.
        service.state['idle'] = True
        for name, obs in fault_observations().items():
            with self.subTest(case=name):
                service.listener_observations['operator'] = obs
                self.assertFalse(service.operator_recheck())
                self.assertEqual(attempt, {'status': 'held_interrupted'})
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])

        # Matching idle original service and complete listener set confirms idle state
        # without retrying or changing the earlier held outcome.
        service.listener_observations['operator'] = complete_listeners(EXPECTED_LISTENER)
        self.assertTrue(service.operator_recheck())
        self.assertEqual(attempt, {'status': 'held_interrupted'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_expected_listener_must_match_service_identity_and_generation(self):
        bad_owner = ListenerScriptedService(
            expected_listener=dict(EXPECTED_LISTENER, owner='other-owner'),
            listener_state=complete_listeners(dict(EXPECTED_LISTENER, owner='other-owner')),
        )
        result = bad_owner.request()
        self.assertEqual(result, {'status': 'hold', 'reason': 'listener_state_mismatch'})
        self.assertNoEndpointDetail(result)
        self.assertEqual(bad_owner.requests, 0)

        bad_gen = ListenerScriptedService(
            expected_listener=dict(EXPECTED_LISTENER, start_generation=2),
            listener_state=complete_listeners(dict(EXPECTED_LISTENER, start_generation=2)),
        )
        result = bad_gen.request()
        self.assertEqual(result, {'status': 'hold', 'reason': 'listener_state_mismatch'})
        self.assertNoEndpointDetail(result)
        self.assertEqual(bad_gen.requests, 0)

    def test_capacity_selector_paired_when_both_listeners_match(self):
        control, candidate = make_capacity_pair()
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'paired')
        self.assertEqual(outcome['paired_result'], ('complete', 'complete'))
        self.assertIsNone(outcome['reason'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)

    def test_capacity_selector_control_preflight_listener_drift_holds_zero_dispatches(self):
        for name in (
            'extra_wildcard',
            'different_owner',
            'removed_listener',
            'incomplete_flag_false',
            'contradictory_same_binding',
        ):
            with self.subTest(case=name):
                drift = fault_observations()[name]
                control, candidate = make_capacity_pair(
                    control={'preflight_listener': drift}
                )
                outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
                self.assertEqual(outcome['decision'], 'hold')
                self.assertIsNone(outcome['paired_result'])
                self.assertTrue(outcome['reason'].startswith('control_not_ready:'))
                self.assertNoEndpointDetail(outcome)
                self.assertEqual(control.requests, 0)
                self.assertEqual(candidate.requests, 0)

                control2, candidate2 = make_capacity_pair(
                    control={'preflight_listener': drift}
                )
                outcome2 = choose_control_first(control2, candidate2, budget=3_000_000_000)
                self.assertEqual(outcome2['decision'], 'hold')
                self.assertIsNone(outcome2['paired_result'])
                self.assertTrue(outcome2['reason'].startswith('control_not_ready:'))
                self.assertNoEndpointDetail(outcome2)
                self.assertEqual(control2.requests, 0)
                self.assertEqual(candidate2.requests, 0)

    def test_capacity_selector_candidate_preflight_listener_drift_falls_back_to_baseline_only(self):
        for name in (
            'extra_wildcard',
            'different_owner',
            'removed_listener',
            'incomplete_flag_false',
            'contradictory_same_binding',
        ):
            with self.subTest(case=name):
                drift = fault_observations()[name]
                control, candidate = make_capacity_pair(
                    candidate={'preflight_listener': drift}
                )
                outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
                self.assertEqual(outcome['decision'], 'baseline_only')
                self.assertIsNone(outcome['paired_result'])
                self.assertTrue(outcome['reason'].startswith('candidate_not_ready:'))
                self.assertNoEndpointDetail(outcome)
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)

                control2, candidate2 = make_capacity_pair(
                    candidate={'preflight_listener': drift}
                )
                outcome2 = choose_control_first(control2, candidate2, budget=3_000_000_000)
                self.assertEqual(outcome2['decision'], 'baseline_only')
                self.assertIsNone(outcome2['paired_result'])
                self.assertTrue(outcome2['reason'].startswith('candidate_not_ready:'))
                self.assertNoEndpointDetail(outcome2)
                self.assertEqual(control2.requests, 1)
                self.assertEqual(candidate2.requests, 0)

    def test_capacity_selector_holds_on_late_listener_drift_in_either_position(self):
        drift = fault_observations()['extra_wildcard']

        # Control drifts at completion.
        control, candidate = make_capacity_pair(
            control={'completion_listener': drift}
        )
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'control_request_held:held_completion_state')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

        # Candidate drifts at completion.
        control, candidate = make_capacity_pair(
            candidate={'completion_listener': drift}
        )
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'candidate_request_held:held_completion_state')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)

        # Control live listener drifts after control completes, before candidate dispatches.
        control, candidate = make_capacity_pair()
        original_control_request = control.request

        def drift_control_after_request(**kwargs):
            result = original_control_request(**kwargs)
            control.listener_state = complete_listeners(REPLACEMENT_LISTENER)
            return result

        control.request = drift_control_after_request
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'control_role_binding_changed_after_control')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

        # Candidate live listener drifts while control runs, before candidate dispatches.
        control, candidate = make_capacity_pair()
        original_control_request = control.request

        def drift_candidate_during_control(**kwargs):
            result = original_control_request(**kwargs)
            candidate.listener_state = complete_listeners(DIFFERENT_OWNER_LISTENER)
            return result

        control.request = drift_candidate_during_control
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'candidate_role_binding_changed_after_control')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

        # Control operator listener observation drifts after candidate completes.
        control, candidate = make_capacity_pair(
            control={'operator_listener': complete_listeners(REPLACEMENT_LISTENER)}
        )
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'control_state_changed_after_candidate')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)

        # Missing control operator listener observation after candidate completes.
        control, candidate = make_capacity_pair(
            control={'operator_listener': None}
        )
        outcome = choose_baseline_only(control, candidate, budget=3_000_000_000)
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'missing_control_status_after_candidate')
        self.assertIsNone(outcome['paired_result'])
        self.assertNoEndpointDetail(outcome)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)


if __name__ == '__main__':
    unittest.main()
