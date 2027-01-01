"""Standalone synthetic tokenizer-identity fixture; never part of wire data.

Composes the existing in-memory ScriptedService fixture with expected and
independently observed tokenizer identities per lane. All tokenizer observations
live strictly outside the optional server resource record. No service discovery,
client code, or production wire changes occur here.
"""

from measurement.schema import Invalid
from measurement.tests.server_record import compare
from measurement.tests.test_server_recovery import (
    MAX_COUNTER,
    ScriptedService,
    observation_matches,
)


EXPECTED_TOKENIZER = 'tok-a'
OBSERVATION_POINTS = ('preflight', 'completion', 'operator')


def _valid_token(value):
    """Accept only non-empty exact str tokenizer identities without outer space."""
    return type(value) is str and bool(value) and value.strip() == value


class TokenizerLane:
    """Pairs one ScriptedService with independent in-memory tokenizer checks."""

    MISSING = object()
    INVALID = object()
    UNCHANGED = object()

    def __init__(self, service, *, expected_tokenizer=EXPECTED_TOKENIZER,
                 live_tokenizer=MISSING,
                 preflight_tokenizer=MISSING,
                 completion_tokenizer=MISSING,
                 operator_tokenizer=MISSING):
        self.service = service
        self.expected_tokenizer = expected_tokenizer
        self.live_tokenizer = (expected_tokenizer if live_tokenizer is self.MISSING
                               else live_tokenizer)
        self.observations = {
            'preflight': preflight_tokenizer,
            'completion': completion_tokenizer,
            'operator': operator_tokenizer,
        }
        self.drifted = False
        self.events = []

    @property
    def requests(self):
        return self.service.requests

    @property
    def history(self):
        return self.service.history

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
    def original_lost(self):
        return self.service.original_lost

    def record_drift(self):
        """Record intervening tokenizer drift without storing private labels."""
        self.drifted = True
        self.events.append('tokenizer_drift')

    def observe_tokenizer(self, point):
        """Return the independent tokenizer observation at one check point."""
        if point not in OBSERVATION_POINTS:
            raise ValueError('unknown tokenizer observation point')
        obs = self.observations[point]
        raw = self.live_tokenizer if obs is self.MISSING else obs
        if raw is None:
            return None
        if not _valid_token(raw):
            return self.INVALID
        return raw

    def _check_tokenizer(self, point):
        if not _valid_token(self.expected_tokenizer):
            return 'invalid_expected_tokenizer'
        obs = self.observe_tokenizer(point)
        if obs is None:
            return 'missing_tokenizer'
        if obs is self.INVALID:
            return 'invalid_tokenizer_evidence'
        if obs != self.expected_tokenizer:
            self.record_drift()
            return 'tokenizer_mismatch'
        if self.drifted:
            return 'tokenizer_drift_recorded'
        return None

    def preflight(self):
        """Check service state/resources/timing, then independent tokenizer state."""
        service_reason = self.service.preflight()
        if service_reason:
            return service_reason
        return self._check_tokenizer('preflight')

    def request(self, *, interrupt=False, restart_during=False, change_during=None,
                tokenizer_change_during=UNCHANGED, restore_tokenizer=False,
                intervening_drift=False):
        """Dispatch at most once when preflight and tokenizer checks pass."""
        tok_reason = self._check_tokenizer('preflight')
        if tok_reason:
            return {'status': 'hold', 'reason': tok_reason}
        service_result = self.service.request(
            interrupt=interrupt,
            restart_during=restart_during,
            change_during=change_during,
        )
        if service_result['status'] == 'hold':
            return dict(service_result)
        if intervening_drift:
            self.record_drift()
        if tokenizer_change_during is not self.UNCHANGED:
            self.live_tokenizer = tokenizer_change_during
            self.record_drift()
        if restore_tokenizer:
            self.live_tokenizer = self.expected_tokenizer
        if restart_during or change_during is not None:
            self.record_drift()
        if service_result['status'] != 'complete':
            return dict(service_result)
        tok_completion = self._check_tokenizer('completion')
        if tok_completion:
            return {'status': 'held_completion_tokenizer', 'reason': tok_completion}
        return {'status': 'complete'}

    def operator_recheck(self):
        """Confirm original idle instance and unchanged tokenizer after interruption."""
        if not self.service.operator_recheck():
            return False
        return self._check_tokenizer('operator') is None

    def current_role_binding(self):
        """Check live instance binding and tokenizer without consuming operator script."""
        if not self.service.current_role_binding():
            return False
        if self.drifted or not _valid_token(self.expected_tokenizer):
            return False
        return (_valid_token(self.live_tokenizer) and
                self.live_tokenizer == self.expected_tokenizer)


def _summary(history, decision, reason, paired_result, control, candidate):
    """Build a closed sanitized summary without tokenizer or private values."""
    return {
        'history': history,
        'decision': decision,
        'reason': reason,
        'paired_result': paired_result,
        'dispatches': {
            'control': control.requests,
            'candidate': candidate.requests,
        },
        'retries': 0,
    }


def run_tokenizer_pair(control, candidate, budget, *,
                       shared_accelerator_budget=None,
                       control_kwargs=None, candidate_kwargs=None):
    """Run a synthetic control/candidate pair with independent tokenizer checks."""
    ctrl_kw = {} if control_kwargs is None else dict(control_kwargs)
    cand_kw = {} if candidate_kwargs is None else dict(candidate_kwargs)

    def result(history, decision, reason, paired_result=None):
        return _summary(history, decision, reason, paired_result, control, candidate)

    if type(budget) is not int or not 0 <= budget <= MAX_COUNTER:
        return result([], 'hold', 'invalid_shared_ram_budget')
    if (shared_accelerator_budget is not None and
            (type(shared_accelerator_budget) is not int or
             not 0 <= shared_accelerator_budget <= MAX_COUNTER)):
        return result([], 'hold', 'invalid_shared_accelerator_budget')

    control_ready = control.preflight()
    if control_ready:
        return result([], 'hold', f'control_not_ready:{control_ready}')
    if control.record['fixture_id'] != 'synthetic-control':
        return result([], 'hold', 'control_fixture_id_mismatch')
    control_ram = control.record['steady_state']['server_ram_bytes']
    if type(control_ram) is not int:
        return result([], 'hold', 'missing_shared_ram_reading')
    if control_ram > budget:
        return result([], 'hold', 'control_shared_ram_exceeds_budget')

    control_accelerator = None
    if shared_accelerator_budget is not None:
        control_accelerator = control.record['steady_state']['accelerator_memory_bytes']
        if type(control_accelerator) is not int:
            return result([], 'hold', 'missing_shared_accelerator_reading')
        if control_accelerator > shared_accelerator_budget:
            return result([], 'hold', 'control_shared_accelerator_exceeds_budget')

    def run_control(decision, reason):
        ctrl_result = control.request(**ctrl_kw)
        history = [('control', ctrl_result)]
        if ctrl_result['status'] != 'complete':
            return result(history, 'hold',
                          f"control_request_held:{ctrl_result['status']}")
        return result(history, decision, reason)

    candidate_ready = candidate.preflight()
    if candidate_ready:
        return run_control('baseline_only', f'candidate_not_ready:{candidate_ready}')
    if candidate.record['fixture_id'] != 'synthetic-candidate':
        return run_control('baseline_only',
                           'candidate_not_ready:candidate_fixture_id_mismatch')

    candidate_ram = candidate.record['steady_state']['server_ram_bytes']
    if type(candidate_ram) is not int:
        return run_control('baseline_only',
                           'candidate_not_ready:missing_steady_state_server_ram_bytes')
    if control_ram + candidate_ram > budget:
        return run_control('baseline_only', 'combined_shared_ram_exceeds_budget')

    if shared_accelerator_budget is not None:
        candidate_accelerator = candidate.record['steady_state']['accelerator_memory_bytes']
        if type(candidate_accelerator) is not int:
            return run_control(
                'baseline_only',
                'candidate_not_ready:missing_steady_state_accelerator_memory_bytes')
        if control_accelerator + candidate_accelerator > shared_accelerator_budget:
            return run_control('baseline_only',
                               'combined_shared_accelerator_exceeds_budget')

    control_result = control.request(**ctrl_kw)
    history = [('control', control_result)]
    if control_result['status'] != 'complete':
        return result(history, 'hold',
                      f"control_request_held:{control_result['status']}")

    if not control.current_role_binding():
        return result(history, 'hold', 'control_role_binding_changed_after_control')
    if not candidate.current_role_binding():
        return result(history, 'hold', 'candidate_role_binding_changed_after_control')

    completed_control_ram = control.completion_record['steady_state']['server_ram_bytes']
    if type(completed_control_ram) is not int:
        return result(history, 'hold',
                      'missing_control_steady_state_server_ram_after_control')
    if candidate.record['fixture_id'] != 'synthetic-candidate':
        return result(history, 'hold', 'candidate_fixture_id_changed_after_control')
    current_candidate_ram = candidate.record['steady_state']['server_ram_bytes']
    if type(current_candidate_ram) is not int:
        return result(history, 'hold',
                      'missing_candidate_steady_state_server_ram_after_control')
    if completed_control_ram + current_candidate_ram > budget:
        return result(history, 'hold',
                      'combined_shared_ram_exceeds_budget_after_control')

    if shared_accelerator_budget is not None:
        completed_control_acc = (
            control.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(completed_control_acc) is not int:
            return result(
                history, 'hold',
                'missing_control_steady_state_accelerator_memory_after_control')
        current_candidate_acc = candidate.record['steady_state']['accelerator_memory_bytes']
        if type(current_candidate_acc) is not int:
            return result(
                history, 'hold',
                'missing_candidate_steady_state_accelerator_memory_after_control')
        if completed_control_acc + current_candidate_acc > shared_accelerator_budget:
            return result(history, 'hold',
                          'combined_shared_accelerator_exceeds_budget_after_control')

    candidate_result = candidate.request(**cand_kw)
    history.append(('candidate', candidate_result))
    if candidate_result['status'] != 'complete':
        return result(history, 'hold',
                      f"candidate_request_held:{candidate_result['status']}")

    final_control = control.service.observe('operator')
    if final_control is None:
        return result(history, 'hold', 'missing_control_status_after_candidate')
    if not observation_matches(final_control, control.service.EXPECTED):
        return result(history, 'hold', 'control_state_changed_after_candidate')
    final_tok = control._check_tokenizer('operator')
    if final_tok:
        return result(history, 'hold',
                      f'control_tokenizer_not_ready_after_candidate:{final_tok}')
    try:
        final_control_check = compare(control.completion_record, control.operator_limits)
    except Invalid:
        return result(history, 'hold', 'control_server_evidence_invalid_after_candidate')
    if final_control_check['status'] != 'ready':
        return result(
            history, 'hold',
            f"control_not_ready_after_candidate:{final_control_check['hold_reasons'][0]}")
    if final_control_check['fixture_id'] != 'synthetic-control':
        return result(history, 'hold', 'control_fixture_id_changed_after_candidate')

    final_control_ram = control.completion_record['steady_state']['server_ram_bytes']
    if type(final_control_ram) is not int:
        return result(history, 'hold',
                      'missing_control_steady_state_server_ram_after_candidate')
    final_candidate_ram = candidate.completion_record['steady_state']['server_ram_bytes']
    if type(final_candidate_ram) is not int:
        return result(history, 'hold',
                      'missing_candidate_steady_state_server_ram_after_candidate')
    if final_control_ram + final_candidate_ram > budget:
        return result(history, 'hold',
                      'combined_shared_ram_exceeds_budget_after_candidate')
    if shared_accelerator_budget is not None:
        final_control_acc = (
            control.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(final_control_acc) is not int:
            return result(
                history, 'hold',
                'missing_control_steady_state_accelerator_memory_after_candidate')
        final_candidate_acc = (
            candidate.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(final_candidate_acc) is not int:
            return result(
                history, 'hold',
                'missing_candidate_steady_state_accelerator_memory_after_candidate')
        if final_control_acc + final_candidate_acc > shared_accelerator_budget:
            return result(history, 'hold',
                          'combined_shared_accelerator_exceeds_budget_after_candidate')

    return result(history, 'paired', None,
                  tuple(item['status'] for _, item in history))
