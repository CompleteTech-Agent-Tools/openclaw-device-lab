"""In-memory synthetic terminal generation outcome tests; no service or protocol."""

import unittest

from measurement.tests.test_server_recovery import (
    CANDIDATE_IDENTITY,
    CONTROL_IDENTITY,
    CandidateService,
    EqualString,
    ScriptedService,
    choose_baseline_only,
    choose_control_first,
    limits,
    observation_matches,
    server_record,
)


APPARENT_ANSWER = 'synthetic-answer'
SHARED_RAM_BUDGET = 20_000_000_000
SHARED_ACCELERATOR_BUDGET = 20_000_000_000

TERMINAL_CATEGORIES = frozenset((
    'normal',
    'cancelled',
    'generation_failed',
    'limit_reached',
))
TERMINAL_FIELDS = frozenset((
    'apparent_answer',
    'stream_closed',
    'terminal_observed',
    'outcome',
    'terminal_markers',
    'reason',
))
SANITIZED_REASONS = frozenset((
    'synthetic_cancelled',
    'synthetic_generation_failed',
    'synthetic_limit_reached',
))
CATEGORY_TO_HOLD_REASON = {
    'cancelled': 'terminal_cancelled',
    'generation_failed': 'terminal_generation_failed',
    'limit_reached': 'terminal_limit_reached',
}
ALLOWED_HOLD_REASONS = frozenset((
    'terminal_cancelled',
    'terminal_generation_failed',
    'terminal_limit_reached',
    'missing_terminal_evidence',
    'contradictory_terminal_evidence',
    'invalid_terminal_evidence',
))


def terminal_evidence(*, apparent_answer=APPARENT_ANSWER, stream_closed=True,
                      terminal_observed=True, outcome='normal',
                      terminal_markers=None, reason=None):
    """Build a synthetic, closed terminal generation outcome record for fixtures."""
    if terminal_markers is None:
        terminal_markers = (outcome,) if type(outcome) is str else ()
    return {
        'apparent_answer': apparent_answer,
        'stream_closed': stream_closed,
        'terminal_observed': terminal_observed,
        'outcome': outcome,
        'terminal_markers': terminal_markers,
        'reason': reason,
    }


def _evaluate_terminal_evidence(evidence):
    """Validate separate terminal evidence and return (is_normal, sanitized_reason)."""
    if evidence is None:
        return False, 'missing_terminal_evidence'
    if type(evidence) is not dict:
        return False, 'invalid_terminal_evidence'
    if any(type(key) is not str for key in evidence):
        return False, 'invalid_terminal_evidence'
    if evidence.keys() != TERMINAL_FIELDS:
        return False, 'invalid_terminal_evidence'

    answer = evidence['apparent_answer']
    stream_closed = evidence['stream_closed']
    observed = evidence['terminal_observed']
    outcome = evidence['outcome']
    markers = evidence['terminal_markers']
    reason = evidence['reason']

    if type(answer) is not str:
        return False, 'invalid_terminal_evidence'
    if type(stream_closed) is not bool or type(observed) is not bool:
        return False, 'invalid_terminal_evidence'
    if outcome is not None and type(outcome) is not str:
        return False, 'invalid_terminal_evidence'
    if type(markers) is not tuple or any(type(item) is not str for item in markers):
        return False, 'invalid_terminal_evidence'
    if reason is not None and type(reason) is not str:
        return False, 'invalid_terminal_evidence'
    if outcome is not None and outcome not in TERMINAL_CATEGORIES:
        return False, 'invalid_terminal_evidence'
    if any(item not in TERMINAL_CATEGORIES for item in markers):
        return False, 'invalid_terminal_evidence'
    if reason is not None and reason not in SANITIZED_REASONS:
        return False, 'invalid_terminal_evidence'

    # Absent evidence: neither an outcome nor a terminal marker was observed.
    if outcome is None and not observed and not markers and reason is None:
        return False, 'missing_terminal_evidence'

    # Contradictory evidence: mismatched flags, duplicates, missing/conflicting markers,
    # or a normal outcome paired with a failure/cancel/limit reason.
    if not observed:
        return False, 'contradictory_terminal_evidence'
    if outcome is None or len(markers) != 1 or markers[0] != outcome:
        return False, 'contradictory_terminal_evidence'
    if outcome == 'normal':
        if not stream_closed or reason is not None:
            return False, 'contradictory_terminal_evidence'
        return True, None
    expected_reason = f'synthetic_{outcome}'
    if reason is not None and reason != expected_reason:
        return False, 'contradictory_terminal_evidence'
    return False, CATEGORY_TO_HOLD_REASON[outcome]


class TerminalOutcomeAdapter:
    """Fixture-local adapter attaching separate terminal evidence to ScriptedService."""

    def __init__(self, service, terminal):
        self.service = service
        self.terminal = terminal

    @property
    def EXPECTED(self):
        return self.service.EXPECTED

    @property
    def record(self):
        return self.service.record

    @property
    def completion_record(self):
        return self.service.completion_record

    @property
    def operator_limits(self):
        return self.service.operator_limits

    @property
    def requests(self):
        return self.service.requests

    @property
    def history(self):
        return self.service.history

    @property
    def clock(self):
        return self.service.clock

    def observe(self, point):
        return self.service.observe(point)

    def preflight(self, *, required_identity=None):
        return self.service.preflight(required_identity=required_identity)

    def current_role_binding(self):
        return self.service.current_role_binding()

    def operator_recheck(self):
        return self.service.operator_recheck()

    def request(self, *, interrupt=False, restart_during=False, change_during=None):
        result = self.service.request(
            interrupt=interrupt,
            restart_during=restart_during,
            change_during=change_during,
        )
        if result['status'] != 'complete':
            return result
        ok, hold_reason = _evaluate_terminal_evidence(self.terminal)
        if not ok:
            return {'status': 'held_terminal_outcome', 'reason': hold_reason}
        return {'status': 'complete'}


def make_pair(*, control_terminal=None, candidate_terminal=None,
              control_kwargs=None, candidate_kwargs=None):
    """Build matched synthetic control and candidate adapters with identical baselines."""
    control_service = ScriptedService(**(control_kwargs or {}))
    candidate_service = CandidateService(**(candidate_kwargs or {}))
    return (
        TerminalOutcomeAdapter(control_service, control_terminal),
        TerminalOutcomeAdapter(candidate_service, candidate_terminal),
    )


class ServerTerminalOutcomeTests(unittest.TestCase):
    def _baseline_snapshot(self, adapter):
        return {
            'preflight': adapter.observe('preflight'),
            'completion': adapter.observe('completion'),
            'record': adapter.record,
            'completion_record': adapter.completion_record,
            'elapsed_tick': adapter.clock.previous,
            'apparent_answer': (adapter.terminal['apparent_answer']
                                if type(adapter.terminal) is dict else None),
        }

    def test_normal_terminal_outcome_completes_pair(self):
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
        )
        outcome = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(outcome['decision'], 'paired')
        self.assertIsNone(outcome['reason'])
        self.assertEqual(outcome['paired_result'], ('complete', 'complete'))
        self.assertEqual(outcome['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'complete'}),
        ])
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, ['dispatch'])

    def test_identical_apparent_reply_and_closed_stream_do_not_win_credit(self):
        normal_control, normal_candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
        )
        normal_outcome = choose_baseline_only(
            normal_control, normal_candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(normal_outcome['decision'], 'paired')
        normal_snapshot = self._baseline_snapshot(normal_control)

        cases = (
            ('cancelled',
             terminal_evidence(outcome='cancelled', reason='synthetic_cancelled'),
             'terminal_cancelled'),
            ('generation_failed',
             terminal_evidence(outcome='generation_failed',
                               reason='synthetic_generation_failed'),
             'terminal_generation_failed'),
            ('limit_reached',
             terminal_evidence(outcome='limit_reached', reason='synthetic_limit_reached'),
             'terminal_limit_reached'),
            ('absent_fields',
             terminal_evidence(outcome=None, terminal_observed=False,
                               terminal_markers=(), reason=None),
             'missing_terminal_evidence'),
            ('contradictory_unobserved',
             terminal_evidence(outcome='normal', terminal_observed=False,
                               terminal_markers=('normal',), reason=None),
             'contradictory_terminal_evidence'),
            ('contradictory_markers',
             terminal_evidence(outcome='normal', terminal_observed=True,
                               terminal_markers=('normal', 'cancelled'), reason=None),
             'contradictory_terminal_evidence'),
            ('contradictory_reason',
             terminal_evidence(outcome='normal', terminal_observed=True,
                               terminal_markers=('normal',),
                               reason='synthetic_generation_failed'),
             'contradictory_terminal_evidence'),
        )
        for label, bad_terminal, expected_reason in cases:
            with self.subTest(case=label):
                control, candidate = make_pair(
                    control_terminal=bad_terminal,
                    candidate_terminal=terminal_evidence(),
                )
                outcome = choose_baseline_only(
                    control, candidate, SHARED_RAM_BUDGET,
                    shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
                )
                self.assertEqual(self._baseline_snapshot(control), normal_snapshot)
                self.assertTrue(bad_terminal['stream_closed'])
                self.assertEqual(bad_terminal['apparent_answer'], APPARENT_ANSWER)
                self.assertTrue(observation_matches(control.observe('completion'),
                                                    control.EXPECTED))
                self.assertEqual(outcome['decision'], 'hold')
                self.assertEqual(outcome['reason'],
                                 'control_request_held:held_terminal_outcome')
                self.assertIsNone(outcome['paired_result'])
                self.assertEqual(outcome['history'], [
                    ('control', {'status': 'held_terminal_outcome',
                                 'reason': expected_reason}),
                ])
                self.assertIn(expected_reason, ALLOWED_HOLD_REASONS)
                self.assertEqual(control.requests, 1)
                self.assertEqual(control.history, ['dispatch'])
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(candidate.history, [])

                # A later clean idle operator check does not retry or promote.
                self.assertTrue(control.operator_recheck())
                self.assertTrue(candidate.operator_recheck())
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(outcome['decision'], 'hold')

    def test_held_candidate_prevents_pair_and_later_idle_check_does_not_promote(self):
        cases = (
            ('cancelled',
             terminal_evidence(outcome='cancelled', reason='synthetic_cancelled'),
             'terminal_cancelled'),
            ('generation_failed',
             terminal_evidence(outcome='generation_failed',
                               reason='synthetic_generation_failed'),
             'terminal_generation_failed'),
            ('limit_reached',
             terminal_evidence(outcome='limit_reached', reason='synthetic_limit_reached'),
             'terminal_limit_reached'),
            ('missing_record', None, 'missing_terminal_evidence'),
            ('contradictory_stream_open',
             terminal_evidence(stream_closed=False, outcome='normal',
                               terminal_observed=True, terminal_markers=('normal',)),
             'contradictory_terminal_evidence'),
            ('contradictory_duplicate_marker',
             terminal_evidence(outcome='normal', terminal_observed=True,
                               terminal_markers=('normal', 'normal')),
             'contradictory_terminal_evidence'),
            ('contradictory_mismatched_marker',
             terminal_evidence(outcome='normal', terminal_observed=True,
                               terminal_markers=('generation_failed',)),
             'contradictory_terminal_evidence'),
            ('contradictory_empty_markers',
             terminal_evidence(outcome='normal', terminal_observed=True,
                               terminal_markers=()),
             'contradictory_terminal_evidence'),
            ('contradictory_cancelled_with_normal_marker',
             terminal_evidence(outcome='cancelled', terminal_observed=True,
                               terminal_markers=('normal',),
                               reason='synthetic_cancelled'),
             'contradictory_terminal_evidence'),
            ('contradictory_cancelled_with_wrong_reason',
             terminal_evidence(outcome='cancelled', terminal_observed=True,
                               terminal_markers=('cancelled',),
                               reason='synthetic_limit_reached'),
             'contradictory_terminal_evidence'),
        )
        for label, bad_terminal, expected_reason in cases:
            with self.subTest(case=label):
                control, candidate = make_pair(
                    control_terminal=terminal_evidence(),
                    candidate_terminal=bad_terminal,
                )
                outcome = choose_baseline_only(
                    control, candidate, SHARED_RAM_BUDGET,
                    shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
                )
                self.assertEqual(outcome['decision'], 'hold')
                self.assertEqual(outcome['reason'],
                                 'candidate_request_held:held_terminal_outcome')
                self.assertIsNone(outcome['paired_result'])
                self.assertEqual(outcome['history'], [
                    ('control', {'status': 'complete'}),
                    ('candidate', {'status': 'held_terminal_outcome',
                                   'reason': expected_reason}),
                ])
                self.assertIn(expected_reason, ALLOWED_HOLD_REASONS)
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 1)
                self.assertEqual(control.history, ['dispatch'])
                self.assertEqual(candidate.history, ['dispatch'])

                self.assertTrue(control.operator_recheck())
                self.assertTrue(candidate.operator_recheck())
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 1)

    def test_malformed_spoofed_and_unsanitized_evidence_hold_with_sanitized_reason(self):
        raw_secret = 'raw-secret-path-and-token'
        bad_records = (
            ('non_dict', 'complete'),
            ('missing_key', {'apparent_answer': APPARENT_ANSWER, 'stream_closed': True}),
            ('extra_key', {**terminal_evidence(), 'extra': raw_secret}),
            ('non_str_key', {**terminal_evidence(), 1: 'bad'}),
            ('equal_string_outcome',
             terminal_evidence(outcome=EqualString('normal'),
                               terminal_markers=('normal',))),
            ('equal_string_marker',
             terminal_evidence(outcome='normal',
                               terminal_markers=(EqualString('normal'),))),
            ('bool_as_int_stream_closed',
             terminal_evidence(stream_closed=1)),
            ('bool_as_int_observed',
             terminal_evidence(terminal_observed=1)),
            ('marker_list_not_tuple',
             terminal_evidence(terminal_markers=['normal'])),
            ('unknown_outcome_not_echoed',
             terminal_evidence(outcome=raw_secret, terminal_markers=())),
            ('unknown_marker_not_echoed',
             terminal_evidence(outcome='normal', terminal_markers=(raw_secret,))),
            ('unsanitized_reason_not_echoed',
             terminal_evidence(outcome='generation_failed', reason=raw_secret)),
        )
        for label, bad_terminal in bad_records:
            with self.subTest(case=label):
                control, candidate = make_pair(
                    control_terminal=bad_terminal,
                    candidate_terminal=terminal_evidence(),
                )
                outcome = choose_baseline_only(
                    control, candidate, SHARED_RAM_BUDGET,
                    shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
                )
                self.assertEqual(outcome['decision'], 'hold')
                self.assertEqual(outcome['reason'],
                                 'control_request_held:held_terminal_outcome')
                self.assertIsNone(outcome['paired_result'])
                result = outcome['history'][0][1]
                self.assertEqual(result, {'status': 'held_terminal_outcome',
                                          'reason': 'invalid_terminal_evidence'})
                self.assertNotIn(raw_secret, repr(outcome))
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)

    def test_existing_interruption_and_resource_failures_preserved(self):
        # Interruption takes precedence over normal terminal evidence.
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
        )
        interrupted = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
            control_interrupt=True,
        )
        self.assertEqual(interrupted['decision'], 'hold')
        self.assertEqual(interrupted['reason'], 'control_request_held:held_interrupted')
        self.assertEqual(interrupted['history'],
                         [('control', {'status': 'held_interrupted'})])
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)
        self.assertFalse(control.operator_recheck())

        # Resource failure at completion takes precedence over normal terminal evidence.
        over_limit = server_record(memory=10_000_000_000, fixture_id='synthetic-control')
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
            control_kwargs={'completion_record': over_limit, 'operator_limits': limits()},
        )
        resource_held = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(resource_held['decision'], 'hold')
        self.assertEqual(resource_held['reason'],
                         'control_request_held:held_completion_resources')
        self.assertEqual(resource_held['history'], [
            ('control', {'status': 'held_completion_resources',
                         'reason': 'insufficient_cold_start_server_ram_bytes'}),
        ])
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

        # Completion state mismatch takes precedence over normal terminal evidence.
        control = TerminalOutcomeAdapter(ScriptedService(), terminal_evidence())
        state_result = control.request(restart_during=True)
        self.assertEqual(state_result, {'status': 'held_completion_state'})
        self.assertFalse(control.operator_recheck())

        # Completion deadline failure takes precedence over normal terminal evidence.
        control = TerminalOutcomeAdapter(
            ScriptedService(ticks=(10, 120), deadline=100),
            terminal_evidence(),
        )
        deadline_result = control.request()
        self.assertEqual(deadline_result, {'status': 'held_completion_deadline'})

        # Candidate interruption preserves held_interrupted with normal terminal evidence.
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
        )
        cand_interrupted = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
            candidate_interrupt=True,
        )
        self.assertEqual(cand_interrupted['decision'], 'hold')
        self.assertEqual(cand_interrupted['reason'],
                         'candidate_request_held:held_interrupted')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assertFalse(candidate.operator_recheck())

    def test_choose_control_first_also_honors_terminal_outcome_gate(self):
        # Normal finish succeeds.
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=terminal_evidence(),
        )
        paired = choose_control_first(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(paired['decision'], 'paired')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)

        # Held control skips candidate dispatch.
        control, candidate = make_pair(
            control_terminal=terminal_evidence(
                outcome='limit_reached', reason='synthetic_limit_reached'),
            candidate_terminal=terminal_evidence(),
        )
        held_control = choose_control_first(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(held_control['decision'], 'hold')
        self.assertEqual(held_control['reason'],
                         'control_request_held:held_terminal_outcome')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)
        self.assertTrue(control.operator_recheck())

        # Held candidate prevents pair.
        control, candidate = make_pair(
            control_terminal=terminal_evidence(),
            candidate_terminal=None,
        )
        held_candidate = choose_control_first(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(held_candidate['decision'], 'hold')
        self.assertEqual(held_candidate['reason'],
                         'candidate_request_held:held_terminal_outcome')
        self.assertIsNone(held_candidate['paired_result'])
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assertTrue(candidate.operator_recheck())

    def test_baseline_only_when_candidate_unavailable_still_gates_control_outcome(self):
        control, candidate = make_pair(
            control_terminal=terminal_evidence(
                outcome='generation_failed', reason='synthetic_generation_failed'),
            candidate_terminal=terminal_evidence(),
            candidate_kwargs={'state': None},
        )
        outcome = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(outcome['reason'], 'control_request_held:held_terminal_outcome')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)

    def test_identity_model_and_resource_records_stay_pinned_across_outcomes(self):
        control, candidate = make_pair(
            control_terminal=terminal_evidence(
                outcome='cancelled', reason='synthetic_cancelled'),
            candidate_terminal=terminal_evidence(),
        )
        self.assertEqual(control.EXPECTED['identity'], CONTROL_IDENTITY)
        self.assertEqual(candidate.EXPECTED['identity'], CANDIDATE_IDENTITY)
        self.assertEqual(control.EXPECTED['model'], candidate.EXPECTED['model'])
        self.assertEqual(control.record['steady_state'], candidate.record['steady_state'])
        outcome = choose_baseline_only(
            control, candidate, SHARED_RAM_BUDGET,
            shared_accelerator_budget=SHARED_ACCELERATOR_BUDGET,
        )
        self.assertEqual(outcome['decision'], 'hold')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 0)


if __name__ == '__main__':
    unittest.main()
