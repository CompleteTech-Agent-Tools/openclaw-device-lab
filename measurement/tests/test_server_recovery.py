"""In-memory scripted service recovery cases; no service or host measurements."""

import unittest
from unittest.mock import patch

from measurement.schema import Invalid
from measurement.tests.server_record import compare


MAX_COUNTER = 2**64 - 1


class EqualString(str):
    """A string subclass that compares equal to a required status name."""


def server_record(*, memory=8_000_000_000, headroom=2_000_000_000,
                  fixture_id='synthetic-control'):
    """Synthetic record used only to supply operator limits to the script."""
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': fixture_id,
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {'duration_ms': 100, 'server_ram_bytes': memory,
                       'accelerator_memory_bytes': memory,
                       'available_headroom_bytes': headroom,
                       'storage_read_bytes': 0, 'storage_write_bytes': 0,
                       'throttling': False},
        'steady_state': {'server_ram_bytes': memory,
                         'accelerator_memory_bytes': memory,
                         'available_headroom_bytes': headroom,
                         'storage_read_bytes': 0, 'storage_write_bytes': 0,
                         'throttling': False},
    }


def limits():
    return {
        'max_cold_start_ms': 1000, 'max_cold_server_ram_bytes': 9_000_000_000,
        'max_cold_accelerator_memory_bytes': 9_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 1000, 'max_cold_storage_write_bytes': 1000,
        'max_steady_server_ram_bytes': 9_000_000_000,
        'max_steady_accelerator_memory_bytes': 9_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 1000, 'max_steady_storage_write_bytes': 1000,
        'allow_throttling': False, 'required_placement': 'accelerator',
    }


class Clock:
    def __init__(self, ticks=(10, 20, 30, 40, 50, 60, 70, 80)):
        self.ticks = iter(ticks)
        self.previous = None

    def now(self):
        try:
            tick = next(self.ticks)
        except (StopIteration, TypeError):
            return None
        if type(tick) is not int or tick < 0:
            return None
        if self.previous is not None and tick < self.previous:
            return None
        self.previous = tick
        return tick


def observation_matches(observation, expected):
    """Compare every required synthetic field without Python numeric coercion."""
    if type(observation) is not dict:
        return False
    if any(type(key) is not str for key in observation):
        return False
    if observation.keys() != expected.keys():
        return False
    return all(
        key in observation
        and type(observation[key]) is type(value)
        and observation[key] == value
        for key, value in expected.items()
    )


class ScriptedService:
    """Closed synthetic observation and dispatch protocol, not an upstream API."""
    EXPECTED = {'identity': 'fixture-service', 'version': 'v1', 'model': 'model-a',
                'context': 'ctx-a', 'start_generation': 1, 'loaded': True, 'idle': True}
    MISSING = object()
    INVALID = object()

    def __init__(self, *, state=MISSING, preflight_observation=MISSING,
                 completion_observation=MISSING, operator_observation=MISSING,
                 record=MISSING, completion_record=MISSING, operator_limits=MISSING,
                 memory=8_000_000_000,
                 deadline=100,
                 ticks=(10, 20, 30, 40, 50, 60, 70, 80)):
        self.state = dict(self.EXPECTED) if state is self.MISSING else state
        self.observations = {
            'preflight': preflight_observation,
            'completion': completion_observation,
            'operator': operator_observation,
        }
        self.memory = memory
        self.record = (server_record(memory=memory) if record is self.MISSING
                       else record)
        self.completion_record = (self.record if completion_record is self.MISSING
                                  else completion_record)
        self.operator_limits = limits() if operator_limits is self.MISSING else operator_limits
        self.deadline = deadline
        self.clock = Clock(ticks)
        self.requests = 0
        self.history = []
        self.original_lost = False

    def observe(self, point):
        observation = self.observations[point]
        if observation is not self.MISSING:
            if observation is None:
                return None
            if not observation_matches(observation, self.EXPECTED):
                return self.INVALID
            return dict(observation)
        if self.state is None:
            return None
        if not observation_matches(self.state, self.EXPECTED):
            return self.INVALID
        return dict(self.state)

    def preflight(self):
        obs = self.observe('preflight')
        if obs is None:
            return 'missing_status'
        if not observation_matches(obs, self.EXPECTED):
            return 'state_mismatch'
        try:
            resource_check = compare(self.record, self.operator_limits)
        except Invalid:
            return 'server_evidence_invalid'
        if resource_check['status'] != 'ready':
            return resource_check['hold_reasons'][0]
        if type(self.deadline) is not int or self.deadline < 0:
            return 'invalid_timing'
        tick = self.clock.now()
        if tick is None:
            return 'invalid_timing'
        if tick >= self.deadline:
            return 'deadline'
        return None

    def request(self, *, interrupt=False, restart_during=False, change_during=None):
        reason = self.preflight()
        if reason:
            return {'status': 'hold', 'reason': reason}
        self.requests += 1
        self.history.append('dispatch')
        restarted = False
        if restart_during and self.state is not None:
            self.state['start_generation'] += 1
            restarted = True
            self.original_lost = True
        if change_during is not None and self.state is not None:
            if change_during not in ('version', 'context'):
                raise ValueError('unknown scripted state change')
            self.state[change_during] = 'v2' if change_during == 'version' else 'ctx-b'
            restarted = True
            self.original_lost = True
        if interrupt:
            if self.state is not None:
                self.state['idle'] = False
            return {'status': 'held_interrupted'}
        tick = self.clock.now()
        if tick is None or type(self.deadline) is not int or self.deadline < 0:
            return {'status': 'held_completion_timing'}
        if tick >= self.deadline:
            return {'status': 'held_completion_deadline'}
        after = self.observe('completion')
        if restarted or not observation_matches(after, self.EXPECTED):
            return {'status': 'held_completion_state'}
        try:
            resource_check = compare(self.completion_record, self.operator_limits)
        except Invalid:
            return {'status': 'held_completion_resources',
                    'reason': 'server_evidence_invalid'}
        if resource_check['status'] != 'ready':
            return {'status': 'held_completion_resources',
                    'reason': resource_check['hold_reasons'][0]}
        if resource_check['fixture_id'] != self.record['fixture_id']:
            return {'status': 'held_completion_resources',
                    'reason': 'fixture_id_mismatch'}
        return {'status': 'complete'}

    def operator_recheck(self):
        if self.original_lost:
            return False
        observation = self.observe('operator')
        return observation_matches(observation, self.EXPECTED)

    def current_role_binding(self):
        """Inspect live fixture state without consuming the separate operator script."""
        return (not self.original_lost and
                observation_matches(self.state, self.EXPECTED))


def choose_baseline_only(control, candidate, budget, *, shared_accelerator_budget=None,
                         control_interrupt=False, candidate_interrupt=False):
    """Run an in-memory capacity decision using synthetic server records only."""
    if type(budget) is not int or not 0 <= budget <= MAX_COUNTER:
        return {'history': [], 'decision': 'hold', 'reason': 'invalid_shared_ram_budget',
                'paired_result': None}
    if (shared_accelerator_budget is not None and
            (type(shared_accelerator_budget) is not int or
             not 0 <= shared_accelerator_budget <= MAX_COUNTER)):
        return {'history': [], 'decision': 'hold',
                'reason': 'invalid_shared_accelerator_budget', 'paired_result': None}
    control_ready = control.preflight()
    if control_ready:
        return {'history': [], 'decision': 'hold',
                'reason': f'control_not_ready:{control_ready}', 'paired_result': None}
    if control.record['fixture_id'] != 'synthetic-control':
        return {'history': [], 'decision': 'hold', 'reason': 'control_fixture_id_mismatch',
                'paired_result': None}
    control_ram = control.record['steady_state']['server_ram_bytes']
    if type(control_ram) is not int:
        return {'history': [], 'decision': 'hold', 'reason': 'missing_shared_ram_reading',
                'paired_result': None}
    if control_ram > budget:
        return {'history': [], 'decision': 'hold',
                'reason': 'control_shared_ram_exceeds_budget', 'paired_result': None}

    control_accelerator = None
    if shared_accelerator_budget is not None:
        control_accelerator = control.record['steady_state']['accelerator_memory_bytes']
        if type(control_accelerator) is not int:
            return {'history': [], 'decision': 'hold',
                    'reason': 'missing_shared_accelerator_reading', 'paired_result': None}
        if control_accelerator > shared_accelerator_budget:
            return {'history': [], 'decision': 'hold',
                    'reason': 'control_shared_accelerator_exceeds_budget', 'paired_result': None}

    candidate_ready = candidate.preflight()

    def run_control(decision, reason):
        result = control.request(interrupt=control_interrupt)
        history = [('control', result)]
        if result['status'] != 'complete':
            return {'history': history, 'decision': 'hold',
                    'reason': f"control_request_held:{result['status']}",
                    'paired_result': None}
        return {'history': history, 'decision': decision, 'reason': reason,
                'paired_result': None}

    if candidate_ready:
        return run_control('baseline_only', f'candidate_not_ready:{candidate_ready}')

    if candidate.record['fixture_id'] != 'synthetic-candidate':
        return run_control('baseline_only', 'candidate_not_ready:candidate_fixture_id_mismatch')

    # Both records describe the same synthetic RAM domain while resident together.
    candidate_ram = candidate.record['steady_state']['server_ram_bytes']
    if type(candidate_ram) is not int:
        return run_control('baseline_only',
                           'candidate_not_ready:missing_steady_state_server_ram_bytes')
    if control_ram + candidate_ram > budget:
        return run_control('baseline_only', 'combined_shared_ram_exceeds_budget')

    if shared_accelerator_budget is not None:
        candidate_accelerator = candidate.record['steady_state']['accelerator_memory_bytes']
        if type(candidate_accelerator) is not int:
            return run_control('baseline_only',
                               'candidate_not_ready:missing_steady_state_accelerator_memory_bytes')
        if control_accelerator + candidate_accelerator > shared_accelerator_budget:
            return run_control('baseline_only', 'combined_shared_accelerator_exceeds_budget')

    control_result = control.request(interrupt=control_interrupt)
    history = [('control', control_result)]
    if control_result['status'] != 'complete':
        return {'history': history, 'decision': 'hold',
                'reason': f"control_request_held:{control_result['status']}",
                'paired_result': None}

    # Initial capacity approval can become stale while control runs. Recheck the
    # live synthetic role bindings and resident steady-state pair immediately
    # before dispatching the candidate.
    if not control.current_role_binding():
        return {'history': history, 'decision': 'hold',
                'reason': 'control_role_binding_changed_after_control',
                'paired_result': None}
    if not candidate.current_role_binding():
        return {'history': history, 'decision': 'hold',
                'reason': 'candidate_role_binding_changed_after_control',
                'paired_result': None}
    completed_control_ram = control.completion_record['steady_state']['server_ram_bytes']
    if type(completed_control_ram) is not int:
        return {'history': history, 'decision': 'hold',
                'reason': 'missing_control_steady_state_server_ram_after_control',
                'paired_result': None}
    if candidate.record['fixture_id'] != 'synthetic-candidate':
        return {'history': history, 'decision': 'hold',
                'reason': 'candidate_fixture_id_changed_after_control',
                'paired_result': None}
    current_candidate_ram = candidate.record['steady_state']['server_ram_bytes']
    if type(current_candidate_ram) is not int:
        return {'history': history, 'decision': 'hold',
                'reason': 'missing_candidate_steady_state_server_ram_after_control',
                'paired_result': None}
    if completed_control_ram + current_candidate_ram > budget:
        return {'history': history, 'decision': 'hold',
                'reason': 'combined_shared_ram_exceeds_budget_after_control',
                'paired_result': None}
    if shared_accelerator_budget is not None:
        completed_control_accelerator = (
            control.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(completed_control_accelerator) is not int:
            return {'history': history, 'decision': 'hold',
                    'reason': 'missing_control_steady_state_accelerator_memory_after_control',
                    'paired_result': None}
        current_candidate_accelerator = candidate.record['steady_state']['accelerator_memory_bytes']
        if type(current_candidate_accelerator) is not int:
            return {'history': history, 'decision': 'hold',
                    'reason': 'missing_candidate_steady_state_accelerator_memory_after_control',
                    'paired_result': None}
        if (completed_control_accelerator + current_candidate_accelerator >
                shared_accelerator_budget):
            return {'history': history, 'decision': 'hold',
                    'reason': 'combined_shared_accelerator_exceeds_budget_after_control',
                    'paired_result': None}
    candidate_result = candidate.request(interrupt=candidate_interrupt)
    history.append(('candidate', candidate_result))
    if candidate_result['status'] != 'complete':
        return {'history': history, 'decision': 'hold',
                'reason': f"candidate_request_held:{candidate_result['status']}",
                'paired_result': None}
    # The candidate may have changed the resident control while it ran. Take a
    # fresh scripted observation after both requests and use the final control
    # resource record for the shared-residency check.
    final_control = control.observe('operator')
    if final_control is None:
        return {'history': history, 'decision': 'hold',
                'reason': 'missing_control_status_after_candidate',
                'paired_result': None}
    if not observation_matches(final_control, control.EXPECTED):
        return {'history': history, 'decision': 'hold',
                'reason': 'control_state_changed_after_candidate',
                'paired_result': None}
    try:
        final_control_check = compare(control.completion_record, control.operator_limits)
    except Invalid:
        return {'history': history, 'decision': 'hold',
                'reason': 'control_server_evidence_invalid_after_candidate',
                'paired_result': None}
    if final_control_check['status'] != 'ready':
        return {'history': history, 'decision': 'hold',
                'reason': f"control_not_ready_after_candidate:{final_control_check['hold_reasons'][0]}",
                'paired_result': None}
    if final_control_check['fixture_id'] != 'synthetic-control':
        return {'history': history, 'decision': 'hold',
                'reason': 'control_fixture_id_changed_after_candidate',
                'paired_result': None}
    final_control_ram = control.completion_record['steady_state']['server_ram_bytes']
    if type(final_control_ram) is not int:
        return {'history': history, 'decision': 'hold',
                'reason': 'missing_control_steady_state_server_ram_after_candidate',
                'paired_result': None}
    final_candidate_ram = candidate.completion_record['steady_state']['server_ram_bytes']
    if type(final_candidate_ram) is not int:
        return {'history': history, 'decision': 'hold',
                'reason': 'missing_candidate_steady_state_server_ram_after_candidate',
                'paired_result': None}
    if final_control_ram + final_candidate_ram > budget:
        return {'history': history, 'decision': 'hold',
                'reason': 'combined_shared_ram_exceeds_budget_after_candidate',
                'paired_result': None}
    if shared_accelerator_budget is not None:
        final_control_accelerator = (
            control.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(final_control_accelerator) is not int:
            return {'history': history, 'decision': 'hold',
                    'reason': 'missing_control_steady_state_accelerator_memory_after_candidate',
                    'paired_result': None}
        final_candidate_accelerator = (
            candidate.completion_record['steady_state']['accelerator_memory_bytes'])
        if type(final_candidate_accelerator) is not int:
            return {'history': history, 'decision': 'hold',
                    'reason': 'missing_candidate_steady_state_accelerator_memory_after_candidate',
                    'paired_result': None}
        if final_control_accelerator + final_candidate_accelerator > shared_accelerator_budget:
            return {'history': history, 'decision': 'hold',
                    'reason': 'combined_shared_accelerator_exceeds_budget_after_candidate',
                    'paired_result': None}
    return {'history': history, 'decision': 'paired', 'reason': None,
            'paired_result': tuple(result['status'] for _, result in history)}


def choose_control_first(control, candidate, budget, *, shared_accelerator_budget=None):
    """Check synthetic startup peaks in order while keeping control resident."""
    if type(budget) is not int or not 0 <= budget <= MAX_COUNTER:
        return {'history': [], 'decision': 'hold', 'reason': 'invalid_shared_ram_budget',
                'paired_result': None}
    if (shared_accelerator_budget is not None and
            (type(shared_accelerator_budget) is not int or
             not 0 <= shared_accelerator_budget <= MAX_COUNTER)):
        return {'history': [], 'decision': 'hold',
                'reason': 'invalid_shared_accelerator_budget', 'paired_result': None}
    reason = control.preflight()
    if reason:
        return {'history': [], 'decision': 'hold',
                'reason': f'control_not_ready:{reason}', 'paired_result': None}
    if control.record['fixture_id'] != 'synthetic-control':
        return {'history': [], 'decision': 'hold', 'reason': 'control_fixture_id_mismatch',
                'paired_result': None}

    def reading(service, phase, resource):
        key = 'server_ram_bytes' if resource == 'ram' else 'accelerator_memory_bytes'
        return service.record[phase][key]

    def fits(values, ceiling):
        return all(type(value) is int and 0 <= value <= MAX_COUNTER for value in values) and sum(values) <= ceiling

    # Control must fit by itself during its own load and while resident at steady state.
    for phase, ceiling, label in (
            ('cold_start', budget, 'control_cold'),
            ('steady_state', budget, 'control_steady')):
        if not fits([reading(control, phase, 'ram')], ceiling):
            return {'history': [], 'decision': 'hold',
                    'reason': f'{label}_shared_ram_exceeds_budget', 'paired_result': None}
        if shared_accelerator_budget is not None and not fits(
                [reading(control, phase, 'accelerator')], shared_accelerator_budget):
            return {'history': [], 'decision': 'hold',
                    'reason': f'{label}_shared_accelerator_exceeds_budget',
                    'paired_result': None}

    candidate_reason = candidate.preflight()

    def baseline(reason):
        result = control.request()
        history = [('control', result)]
        if result['status'] != 'complete':
            return {'history': history, 'decision': 'hold',
                    'reason': f"control_request_held:{result['status']}", 'paired_result': None}
        return {'history': history, 'decision': 'baseline_only', 'reason': reason,
                'paired_result': None}

    if candidate_reason:
        return baseline(f'candidate_not_ready:{candidate_reason}')
    if candidate.record['fixture_id'] != 'synthetic-candidate':
        return baseline('candidate_not_ready:candidate_fixture_id_mismatch')

    # Startup order is control cold, then control steady with candidate cold, then both steady.
    for phase, candidate_phase, label in (
            ('steady_state', 'cold_start', 'candidate_cold'),
            ('steady_state', 'steady_state', 'both_steady')):
        if not fits([reading(control, phase, 'ram'),
                     reading(candidate, candidate_phase, 'ram')], budget):
            return baseline(f'{label}_shared_ram_exceeds_budget')
        if shared_accelerator_budget is not None and not fits(
                [reading(control, phase, 'accelerator'),
                 reading(candidate, candidate_phase, 'accelerator')],
                shared_accelerator_budget):
            return baseline(f'{label}_shared_accelerator_exceeds_budget')

    first = control.request()
    history = [('control', first)]
    if first['status'] != 'complete':
        return {'history': history, 'decision': 'hold',
                'reason': f"control_request_held:{first['status']}", 'paired_result': None}
    second = candidate.request()
    history.append(('candidate', second))
    if second['status'] != 'complete':
        return {'history': history, 'decision': 'hold',
                'reason': f"candidate_request_held:{second['status']}", 'paired_result': None}
    return {'history': history, 'decision': 'paired', 'reason': None,
            'paired_result': ('complete', 'complete')}


class ServerRecoveryTests(unittest.TestCase):
    @staticmethod
    def fault_observation(kind):
        observation = dict(ScriptedService.EXPECTED)
        if kind == 'busy':
            observation['idle'] = False
        elif kind == 'unloaded':
            observation['loaded'] = False
        elif kind == 'wrong_model':
            observation['model'] = 'model-b'
        else:
            raise AssertionError(f'unknown synthetic fault: {kind}')
        return observation

    @staticmethod
    def script_observations(service, scripts):
        """Install ordered per-point observations, healthy after each script ends."""
        queues = {point: list(values) for point, values in scripts.items()}
        service.observation_reads = {'preflight': 0, 'completion': 0, 'operator': 0}

        def observe(point):
            service.observation_reads[point] += 1
            values = queues.get(point, [])
            if values:
                value = values.pop(0)
            else:
                value = dict(ScriptedService.EXPECTED)
            if value is None:
                return None
            if not observation_matches(value, ScriptedService.EXPECTED):
                return ScriptedService.INVALID
            return dict(value)

        service.observe = observe

    @staticmethod
    def capacity_pair():
        """A fresh, comfortably fitting pair with role-specific evidence."""
        control = ScriptedService(record=server_record(
            memory=1_000_000_000, fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(
            memory=1_000_000_000, fixture_id='synthetic-candidate'))
        return control, candidate

    def failed_preflight(self, service, expected):
        self.assertEqual(service.request()['reason'], expected)
        self.assertEqual(service.requests, 0)
        self.assertEqual(service.history, [])

    def test_idle_control_dispatches_once_and_completes(self):
        service = ScriptedService()
        self.assertEqual(service.request(), {'status': 'complete'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_invalid_preflight_observations_do_not_dispatch(self):
        mutations = (
            ('identity', 'other-service'), ('version', 'v2'), ('model', 'model-b'),
            ('context', 'ctx-b'), ('start_generation', 2), ('loaded', False),
            ('idle', False), ('start_generation', True), ('loaded', 1), ('idle', 1),
        )
        for field, value in mutations:
            observation = dict(ScriptedService.EXPECTED)
            observation[field] = value
            with self.subTest(field=field, value=value):
                self.failed_preflight(
                    ScriptedService(preflight_observation=observation), 'state_mismatch')
        missing = dict(ScriptedService.EXPECTED)
        del missing['model']
        self.failed_preflight(
            ScriptedService(preflight_observation=missing), 'state_mismatch')
        self.failed_preflight(ScriptedService(preflight_observation=None), 'missing_status')
        self.failed_preflight(ScriptedService(state=None), 'missing_status')

    def test_malformed_preflight_observations_do_not_dispatch(self):
        equal_key = dict(ScriptedService.EXPECTED)
        equal_key[EqualString('identity')] = equal_key.pop('identity')
        malformed = (
            [('identity', 'fixture-service'), ('identity', 'fixture-service'),
             ('version', 'v1'), ('model', 'model-a'), ('context', 'ctx-a'),
             ('start_generation', 1), ('loaded', True), ('idle', True)],
            dict(ScriptedService.EXPECTED, extra='private supplied value'),
            equal_key,
            'not a status dictionary',
            [('identity', 'fixture-service'), ('broken pair',)],
        )
        for observation in malformed:
            with self.subTest(observation_type=type(observation).__name__):
                self.failed_preflight(
                    ScriptedService(preflight_observation=observation), 'state_mismatch')

    def test_state_field_must_match_at_completion_after_one_dispatch(self):
        for field, value in (('model', 'model-b'), ('start_generation', 2),
                             ('loaded', False), ('idle', False),
                             ('start_generation', True), ('loaded', 1)):
            observation = dict(ScriptedService.EXPECTED)
            observation[field] = value
            with self.subTest(field=field, value=value):
                service = ScriptedService(completion_observation=observation)
                self.assertEqual(service.request(), {'status': 'held_completion_state'})
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])
        missing = dict(ScriptedService.EXPECTED)
        del missing['context']
        service = ScriptedService(completion_observation=missing)
        self.assertEqual(service.request()['status'], 'held_completion_state')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        service = ScriptedService(completion_observation=None)
        self.assertEqual(service.request()['status'], 'held_completion_state')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_malformed_completion_observations_hold_one_dispatch(self):
        equal_key = dict(ScriptedService.EXPECTED)
        equal_key[EqualString('identity')] = equal_key.pop('identity')
        malformed = (
            [('identity', 'fixture-service'), ('identity', 'fixture-service'),
             ('version', 'v1'), ('model', 'model-a'), ('context', 'ctx-a'),
             ('start_generation', 1), ('loaded', True), ('idle', True)],
            dict(ScriptedService.EXPECTED, extra='private supplied value'),
            equal_key,
            17,
            [('identity', 'fixture-service'), ('broken pair',)],
        )
        for observation in malformed:
            with self.subTest(observation_type=type(observation).__name__):
                service = ScriptedService(completion_observation=observation)
                self.assertEqual(service.request(), {'status': 'held_completion_state'})
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])

    def test_restart_during_request_holds_without_retry_or_promotion(self):
        service = ScriptedService()
        result = service.request(restart_during=True)
        self.assertEqual(result['status'], 'held_completion_state')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertEqual(service.state['start_generation'], 2)
        self.assertFalse(service.operator_recheck())
        self.assertNotIn('promote', service.history)

    def test_restart_during_request_holds_with_stale_clean_completion(self):
        stale = dict(ScriptedService.EXPECTED)
        service = ScriptedService(completion_observation=stale,
                                  operator_observation=stale)
        result = service.request(restart_during=True)
        self.assertEqual(result['status'], 'held_completion_state')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertEqual(service.state['start_generation'], 2)
        self.assertFalse(service.operator_recheck())

    def test_version_and_context_changes_hold_all_completion_observations(self):
        for field, changed in (('version', 'v2'), ('context', 'ctx-b')):
            changed_completion = dict(ScriptedService.EXPECTED, **{field: changed})
            observations = (
                ('explicit clean', dict(ScriptedService.EXPECTED)),
                ('accurate changed', changed_completion),
                ('missing', None),
            )
            for label, completion in observations:
                with self.subTest(field=field, observation=label):
                    service = ScriptedService(
                        completion_observation=completion,
                        operator_observation=dict(ScriptedService.EXPECTED))
                    result = service.request(change_during=field)
                    self.assertEqual(result, {'status': 'held_completion_state'})
                    self.assertEqual(service.state[field], changed)
                    self.assertEqual(service.state['start_generation'], 1)
                    self.assertEqual(service.state['model'], 'model-a')
                    self.assertEqual(service.state['identity'], 'fixture-service')
                    self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                    self.assertFalse(service.operator_recheck())

    def test_version_and_context_change_hold_both_capacity_positions(self):
        for field, changed in (('version', 'v2'), ('context', 'ctx-b')):
            for side in ('control', 'candidate'):
                changed_completion = dict(ScriptedService.EXPECTED, **{field: changed})
                observations = (
                    ('explicit clean', dict(ScriptedService.EXPECTED)),
                    ('accurate changed', changed_completion),
                    ('missing', None),
                )
                for label, completion in observations:
                    with self.subTest(field=field, side=side, observation=label):
                        control = ScriptedService()
                        candidate = ScriptedService(record=server_record(
                            fixture_id='synthetic-candidate'))
                        target = control if side == 'control' else candidate
                        target.observations['completion'] = completion
                        target.observations['operator'] = dict(ScriptedService.EXPECTED)
                        target.request = lambda **kwargs: ScriptedService.request(
                            target, change_during=field, **kwargs)
                        choice = choose_baseline_only(control, candidate, 20_000_000_000)
                        self.assertEqual(choice['decision'], 'hold')
                        self.assertEqual(choice['paired_result'], None)
                        self.assertEqual(
                            choice['reason'],
                            'control_request_held:held_completion_state'
                            if side == 'control'
                            else 'candidate_request_held:held_completion_state')
                        self.assertEqual(target.state[field], changed)
                        self.assertEqual(target.state['start_generation'], 1)
                        self.assertEqual(target.state['model'], 'model-a')
                        self.assertEqual(target.state['identity'], 'fixture-service')
                        self.assertEqual((control.requests, candidate.requests),
                                         (1, 0) if side == 'control' else (1, 1))
                        self.assertEqual(control.history, ['dispatch'])
                        self.assertEqual(candidate.history,
                                         [] if side == 'control' else ['dispatch'])
                        self.assertFalse(target.operator_recheck())

    def test_explicit_clean_completion_control_and_restart_fault_precedence(self):
        clean = ScriptedService(completion_observation=dict(ScriptedService.EXPECTED))
        self.assertEqual(clean.request(), {'status': 'complete'})
        self.assertEqual((clean.requests, clean.history), (1, ['dispatch']))

        interrupted = ScriptedService(
            completion_observation=dict(ScriptedService.EXPECTED))
        self.assertEqual(interrupted.request(interrupt=True, restart_during=True),
                         {'status': 'held_interrupted'})
        self.assertEqual((interrupted.requests, interrupted.history), (1, ['dispatch']))

        expired = ScriptedService(deadline=15, ticks=(10, 15),
                                  completion_observation=dict(ScriptedService.EXPECTED))
        self.assertEqual(expired.request(restart_during=True),
                         {'status': 'held_completion_deadline'})
        self.assertEqual((expired.requests, expired.history), (1, ['dispatch']))

    def test_completion_resource_record_is_compared_against_preflight_limits(self):
        baseline = server_record()
        cases = (
            (None, 'server_record_missing'),
            (dict(server_record(), steady_state=dict(
                server_record()['steady_state'],
                available_headroom_bytes=999_999_999)),
             'insufficient_steady_state_available_headroom_bytes'),
            (dict(server_record(), steady_state=dict(
                server_record()['steady_state'], throttling=True)),
             'steady_state_throttled'),
            (dict(server_record(), steady_state=dict(
                server_record()['steady_state'],
                accelerator_memory_bytes=9_000_000_001)),
             'insufficient_steady_state_accelerator_memory_bytes'),
            (dict(server_record(), placement={'configured': 'full', 'observed': 'cpu'}),
             'contradictory_placement'),
            (server_record(fixture_id='synthetic-candidate'), 'fixture_id_mismatch'),
        )
        for completion_record, reason in cases:
            with self.subTest(reason=reason):
                service = ScriptedService(record=baseline,
                                          completion_record=completion_record)
                self.assertEqual(service.request(), {
                    'status': 'held_completion_resources', 'reason': reason})
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])

        unchanged = ScriptedService(record=baseline, completion_record=server_record())
        self.assertEqual(unchanged.request(), {'status': 'complete'})
        self.assertEqual((unchanged.requests, unchanged.history), (1, ['dispatch']))

    def test_completion_resource_hold_stops_control_lane_without_retry(self):
        control = ScriptedService(completion_record=None)
        candidate = ScriptedService(record=server_record(
            fixture_id='synthetic-candidate'))
        ticks = (10, 10, 10, 10, 10, 10)
        control.clock = Clock(ticks)
        candidate.clock = Clock(ticks)
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice, {
            'history': [('control', {'status': 'held_completion_resources',
                                     'reason': 'server_record_missing'})],
            'decision': 'hold',
            'reason': 'control_request_held:held_completion_resources',
            'paired_result': None,
        })
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_completion_resource_hold_in_candidate_lane_prevents_pair_without_retry(self):
        control = ScriptedService()
        candidate_record = server_record(fixture_id='synthetic-candidate')
        candidate = ScriptedService(
            record=candidate_record,
            completion_record=dict(server_record(fixture_id='synthetic-candidate'),
                                   steady_state=dict(
                                       server_record(fixture_id='synthetic-candidate')[
                                           'steady_state'],
                                       available_headroom_bytes=999_999_999)))
        ticks = (10, 10, 10, 10, 10, 10)
        control.clock = Clock(ticks)
        candidate.clock = Clock(ticks)
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice, {
            'history': [('control', {'status': 'complete'}),
                        ('candidate', {'status': 'held_completion_resources',
                                       'reason':
                                       'insufficient_steady_state_available_headroom_bytes'})],
            'decision': 'hold',
            'reason': 'candidate_request_held:held_completion_resources',
            'paired_result': None,
        })
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, ['dispatch'])

    def test_restart_with_stale_completion_holds_capacity_pair(self):
        control = ScriptedService(record=server_record(
            fixture_id='synthetic-control'))
        stale = dict(ScriptedService.EXPECTED)
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'),
            completion_observation=stale)
        candidate.request = lambda **kwargs: ScriptedService.request(
            candidate, restart_during=True, **kwargs)
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'candidate_request_held:held_completion_state')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))

    def test_operator_idle_replacement_cannot_establish_original_recovery(self):
        replacement = dict(ScriptedService.EXPECTED, identity='replacement-service')
        service = ScriptedService(operator_observation=replacement)
        result = service.request(interrupt=True)
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertFalse(service.operator_recheck())
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertEqual(result['status'], 'held_interrupted')

    def test_malformed_operator_observations_fail_recheck_after_interruption(self):
        equal_key = dict(ScriptedService.EXPECTED)
        equal_key[EqualString('identity')] = equal_key.pop('identity')
        malformed = (
            [('identity', 'fixture-service'), ('identity', 'fixture-service'),
             ('version', 'v1'), ('model', 'model-a'), ('context', 'ctx-a'),
             ('start_generation', 1), ('loaded', True), ('idle', True)],
            dict(ScriptedService.EXPECTED, extra='private supplied value'),
            equal_key,
            False,
            [('identity', 'fixture-service'), ('broken pair',)],
        )
        for observation in malformed:
            with self.subTest(observation_type=type(observation).__name__):
                service = ScriptedService(operator_observation=observation)
                result = service.request(interrupt=True)
                self.assertEqual(result['status'], 'held_interrupted')
                self.assertFalse(service.operator_recheck())
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])

    def test_state_derived_status_is_closed_at_each_observation_point(self):
        equal_key = dict(ScriptedService.EXPECTED)
        equal_key[EqualString('identity')] = equal_key.pop('identity')
        missing = dict(ScriptedService.EXPECTED)
        del missing['model']
        malformed_states = (
            dict(ScriptedService.EXPECTED, extra='private state detail'),
            equal_key,
            missing,
            dict(ScriptedService.EXPECTED, start_generation=True),
        )
        for state in malformed_states:
            with self.subTest(point='preflight', keys=tuple(state)):
                self.failed_preflight(ScriptedService(state=state), 'state_mismatch')

            with self.subTest(point='completion', keys=tuple(state)):
                service = ScriptedService()
                original_now = service.clock.now
                calls = 0

                def mutate_state_after_preflight():
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        service.state = state
                    return original_now()

                service.clock.now = mutate_state_after_preflight
                result = service.request()
                self.assertEqual(result, {'status': 'held_completion_state'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertNotIn('private state detail', repr(result))
                self.assertNotIn('private state detail', repr(service.history))

            with self.subTest(point='operator', keys=tuple(state)):
                service = ScriptedService(state=state)
                self.assertFalse(service.operator_recheck())

        private_text = 'private supplied status detail'
        malformed = dict(ScriptedService.EXPECTED, extra=private_text)
        control = ScriptedService()
        candidate = ScriptedService(preflight_observation=malformed)
        pair = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(pair['decision'], 'baseline_only')
        self.assertIsNone(pair['paired_result'])
        self.assertNotIn(private_text, repr(pair))
        self.assertNotIn(private_text, repr(control.history))
        self.assertNotIn(private_text, repr(candidate.history))

    def test_valid_reordered_observations_match_at_all_points(self):
        expected = ScriptedService.EXPECTED
        reordered = {key: expected[key] for key in reversed(tuple(expected))}
        self.assertTrue(observation_matches(reordered, expected))
        self.assertEqual(ScriptedService(preflight_observation=reordered).preflight(), None)
        completion = ScriptedService(completion_observation=reordered)
        self.assertEqual(completion.request(), {'status': 'complete'})
        operator = ScriptedService(operator_observation=reordered)
        self.assertTrue(operator.operator_recheck())

    def test_matching_idle_operator_observation_leaves_interruption_held(self):
        service = ScriptedService(
            operator_observation=dict(ScriptedService.EXPECTED))
        result = service.request(interrupt=True)
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertTrue(service.operator_recheck())
        self.assertTrue(service.operator_recheck())
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_interrupted_restart_cannot_be_recovered_by_cached_or_new_idle_status(self):
        old_idle = dict(ScriptedService.EXPECTED)
        service = ScriptedService(operator_observation=old_idle)
        result = service.request(interrupt=True, restart_during=True)
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(service.state['start_generation'], 2)
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

        # A cached idle observation for the original generation cannot erase
        # the known restart, even when checked repeatedly.
        self.assertFalse(service.operator_recheck())
        self.assertFalse(service.operator_recheck())

        new_idle = dict(old_idle, start_generation=2)
        service.observations['operator'] = new_idle
        self.assertFalse(service.operator_recheck())

        service.observations['operator'] = None
        self.assertFalse(service.operator_recheck())

        busy_replacement = dict(old_idle, identity='replacement-service', idle=False)
        service.observations['operator'] = busy_replacement
        self.assertFalse(service.operator_recheck())
        self.assertFalse(service.operator_recheck())
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_restart_before_request_and_deadline_do_not_dispatch(self):
        state = dict(ScriptedService.EXPECTED, start_generation=2)
        self.failed_preflight(ScriptedService(state=state), 'state_mismatch')
        self.failed_preflight(ScriptedService(deadline=10), 'deadline')

    def test_deadline_expiry_at_completion_holds_single_attempt(self):
        service = ScriptedService(deadline=15, ticks=(10, 20))
        self.assertEqual(service.request(), {'status': 'held_completion_deadline'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_invalid_or_absent_first_tick_holds_without_dispatch(self):
        for ticks in ((), (-1,), (True,), (1.5,), ('10',)):
            with self.subTest(ticks=ticks):
                service = ScriptedService(ticks=ticks)
                self.assertEqual(service.request(), {
                    'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))

    def test_invalid_deadlines_hold_without_dispatch(self):
        for deadline in (None, True, -1, 1.5):
            with self.subTest(deadline=deadline):
                service = ScriptedService(deadline=deadline)
                self.assertEqual(service.request(), {
                    'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))

    def test_missing_or_invalid_completion_tick_holds_after_one_dispatch(self):
        for ticks in ((10,), (10, True), (10, -1)):
            with self.subTest(ticks=ticks):
                service = ScriptedService(ticks=ticks)
                self.assertEqual(service.request(), {'status': 'held_completion_timing'})
                self.assertEqual(service.requests, 1)
                self.assertEqual(service.history, ['dispatch'])

    def test_regressing_completion_tick_holds_after_one_dispatch(self):
        service = ScriptedService(ticks=(10, 9))
        self.assertEqual(service.request(), {'status': 'held_completion_timing'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_repeated_ticks_are_valid_and_exact_deadline_holds(self):
        service = ScriptedService(ticks=(10, 10))
        self.assertEqual(service.request(), {'status': 'complete'})
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))
        service = ScriptedService(deadline=10, ticks=(10, 10))
        self.assertEqual(service.request(), {'status': 'hold', 'reason': 'deadline'})
        self.assertEqual((service.requests, service.history), (0, []))

    def test_exact_completion_deadline_holds_after_one_dispatch(self):
        service = ScriptedService(deadline=15, ticks=(10, 15))
        self.assertEqual(service.request(), {'status': 'held_completion_deadline'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_regressing_tick_between_pair_preflights_holds_without_dispatch(self):
        control = ScriptedService(ticks=(10, 9))
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (0, 0))
        self.assertEqual((control.history, candidate.history), ([], []))

    def test_candidate_timing_failure_keeps_independently_valid_control(self):
        control = ScriptedService(ticks=(10, 20, 30))
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'), ticks=(10, 9))
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'],
                         'candidate_request_held:hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_control_preflight_failure_blocks_candidate_and_leaves_it_unobserved(self):
        candidate_record = server_record(memory=10_000_000_000,
                                         fixture_id='synthetic-candidate')
        cases = (
            ('busy', dict(ScriptedService.EXPECTED, idle=False)),
            ('unloaded', dict(ScriptedService.EXPECTED, loaded=False)),
            ('restarted', dict(ScriptedService.EXPECTED, start_generation=2)),
            ('wrong model', dict(ScriptedService.EXPECTED, model='model-b')),
        )
        for label, control_state in cases:
            with self.subTest(control_failure=label):
                control = ScriptedService(state=control_state)
                candidate = ScriptedService(
                    record=candidate_record,
                    preflight_observation=dict(ScriptedService.EXPECTED),
                    ticks=(10, 20, 30))
                original_observations = dict(candidate.observations)
                choice = choose_baseline_only(control, candidate, MAX_COUNTER)

                self.assertEqual(choice['decision'], 'hold')
                self.assertTrue(choice['reason'].startswith('control_not_ready:'))
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (0, 0))
                self.assertEqual((control.history, candidate.history), ([], []))
                self.assertIsNone(candidate.clock.previous)
                self.assertEqual(candidate.observations, original_observations)

    def test_invalid_candidate_fallback_holds_if_control_fails_and_succeeds_otherwise(self):
        candidate_record = server_record(memory=10_000_000_000,
                                         fixture_id='synthetic-candidate')
        candidate_reasons = set(compare(candidate_record, limits())['hold_reasons'])

        def assert_candidate_resource_failure(choice):
            self.assertTrue(choice['reason'].startswith('candidate_not_ready:'))
            self.assertIn(choice['reason'].partition(':')[2], candidate_reasons)

        # Candidate independently requires baseline-only operation. The valid control
        # can complete that fallback, so no candidate request or paired result exists.
        control = ScriptedService()
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'baseline_only')
        assert_candidate_resource_failure(choice)
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # A control that expires after dispatch cannot complete fallback. The
        # candidate's invalid preflight remains a no-dispatch outcome.
        control = ScriptedService(deadline=25, ticks=(10, 20, 30))
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'],
                         'control_request_held:held_completion_deadline')
        self.assertEqual(choice['history'], [
            ('control', {'status': 'held_completion_deadline'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # Losing the control model at completion has the same held outcome.
        changed_model = dict(ScriptedService.EXPECTED, model='model-b')
        control = ScriptedService(completion_observation=changed_model)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'],
                         'control_request_held:held_completion_state')
        self.assertEqual(choice['history'], [
            ('control', {'status': 'held_completion_state'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_insufficient_memory_holds_without_dispatch(self):
        self.failed_preflight(
            ScriptedService(memory=10_000_000_000),
            'insufficient_cold_start_server_ram_bytes')

    def test_supplied_record_reasons_are_preserved(self):
        self.failed_preflight(ScriptedService(record=None), 'server_record_missing')
        unknown = server_record()
        unknown['steady_state']['available_headroom_bytes'] = None
        self.failed_preflight(
            ScriptedService(record=unknown), 'missing_steady_state_available_headroom_bytes')
        misplaced = server_record()
        misplaced['placement']['observed'] = 'cpu'
        self.failed_preflight(ScriptedService(record=misplaced), 'contradictory_placement')
        storage = server_record()
        storage['cold_start']['storage_read_bytes'] = 1001
        self.failed_preflight(
            ScriptedService(record=storage), 'insufficient_cold_start_storage_read_bytes')

    def test_malformed_server_evidence_is_sanitized_at_preflight(self):
        malformed = []
        bad_schema = server_record()
        bad_schema['schema'] = 'private-schema-supplied-by-operator'
        malformed.append(('bad schema', bad_schema, limits()))
        private_field = server_record()
        private_field['operator_note'] = 'private-field-supplied-by-operator'
        malformed.append(('unexpected field', private_field, limits()))
        invalid_placement = server_record()
        invalid_placement['placement']['observed'] = 'private-placement-supplied-by-operator'
        malformed.append(('invalid placement', invalid_placement, limits()))
        bad_limits = limits()
        bad_limits['allow_throttling'] = True  # valid boolean; make numeric limit boolean below
        bad_limits['max_cold_start_ms'] = True
        malformed.append(('boolean limit', server_record(), bad_limits))

        for label, record, operator_limits in malformed:
            with self.subTest(label=label):
                service = ScriptedService(record=record, operator_limits=operator_limits)
                result = service.request()
                self.assertEqual(result, {'status': 'hold', 'reason': 'server_evidence_invalid'})
                self.assertEqual((service.requests, service.history), (0, []))
                self.assertNotIn('private-', repr(result))

    def test_unrelated_compare_exception_is_not_swallowed(self):
        service = ScriptedService()
        with patch('measurement.tests.test_server_recovery.compare',
                   side_effect=RuntimeError('unexpected comparator failure')):
            with self.assertRaisesRegex(RuntimeError, 'unexpected comparator failure'):
                service.request()
        self.assertEqual((service.requests, service.history), (0, []))

    def test_malformed_evidence_on_each_capacity_side_has_no_pair_or_retry(self):
        malformed = []
        bad_schema = server_record(fixture_id='synthetic-control')
        bad_schema['schema'] = 'private-schema-supplied-by-operator'
        malformed.append(('bad schema', bad_schema, limits()))
        private_field = server_record(fixture_id='synthetic-control')
        private_field['private_note'] = 'private-field-supplied-by-operator'
        malformed.append(('unexpected field', private_field, limits()))
        invalid_placement = server_record(fixture_id='synthetic-control')
        invalid_placement['placement']['observed'] = 'private-placement-supplied-by-operator'
        malformed.append(('invalid placement', invalid_placement, limits()))
        bad_limits = limits()
        bad_limits['max_cold_start_ms'] = True
        malformed.append(('boolean limit', server_record(fixture_id='synthetic-control'),
                          bad_limits))

        for label, invalid_record, invalid_limits in malformed:
            with self.subTest(label=label, side='control'):
                control = ScriptedService(record=invalid_record,
                                          operator_limits=invalid_limits)
                candidate = ScriptedService(record=server_record(
                    fixture_id='synthetic-candidate'))
                choice = choose_baseline_only(control, candidate, MAX_COUNTER)
                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'], 'control_not_ready:server_evidence_invalid')
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (0, 0))
                self.assertEqual((control.history, candidate.history), ([], []))
                self.assertNotIn('private-', repr(choice))

            with self.subTest(label=label, side='candidate'):
                control = ScriptedService(record=server_record(
                    fixture_id='synthetic-control'))
                candidate = ScriptedService(record=dict(invalid_record,
                    fixture_id='synthetic-candidate'), operator_limits=invalid_limits)
                choice = choose_baseline_only(control, candidate, MAX_COUNTER)
                self.assertEqual(choice['decision'], 'baseline_only')
                self.assertEqual(choice['reason'],
                                 'candidate_not_ready:server_evidence_invalid')
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 0))
                self.assertEqual((control.history, candidate.history), (['dispatch'], []))
                self.assertNotIn('private-', repr(choice))

    def test_stricter_operator_limit_holds_same_record(self):
        sample = server_record()
        service = ScriptedService(record=sample)
        self.assertEqual(service.request(), {'status': 'complete'})
        stricter = limits()
        stricter['max_cold_server_ram_bytes'] = 7_000_000_000
        self.failed_preflight(
            ScriptedService(record=sample, operator_limits=stricter),
            'insufficient_cold_start_server_ram_bytes')

    def test_chooser_applies_each_lanes_own_headroom_limits(self):
        readings = server_record(memory=8_000_000_000,
                                 fixture_id='synthetic-candidate')
        readings['cold_start']['available_headroom_bytes'] = 111
        readings['steady_state']['available_headroom_bytes'] = 222
        control_limits = limits()
        control_limits['min_cold_headroom_bytes'] = 101
        control_limits['min_steady_headroom_bytes'] = 202
        candidate_limits = limits()
        candidate_limits['min_cold_headroom_bytes'] = 111
        candidate_limits['min_steady_headroom_bytes'] = 222

        # The same sample can qualify with its own threshold and fail a stricter one.
        for lane, field, threshold, reason in (
                ('cold', 'min_cold_headroom_bytes', 'cold_start',
                 'insufficient_cold_start_available_headroom_bytes'),
                ('steady', 'min_steady_headroom_bytes', 'steady_state',
                 'insufficient_steady_state_available_headroom_bytes')):
            with self.subTest(lane=lane, outcome='at minimum'):
                record = dict(readings)
                record[threshold] = dict(readings[threshold])
                record[threshold]['available_headroom_bytes'] = 111 if lane == 'cold' else 222
                passing_limits = dict(candidate_limits)
                passing_limits[field] = record[threshold]['available_headroom_bytes']
                control = ScriptedService(
                    record=server_record(fixture_id='synthetic-control'),
                    operator_limits=control_limits)
                candidate = ScriptedService(
                    record=record, operator_limits=passing_limits)
                choice = choose_baseline_only(control, candidate, MAX_COUNTER,
                                              shared_accelerator_budget=MAX_COUNTER)
                self.assertEqual(choice['decision'], 'paired')
                self.assertEqual(choice['reason'], None)
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual(choice['history'], [
                    ('control', {'status': 'complete'}),
                    ('candidate', {'status': 'complete'})])

            for value, expected_reason in (
                    ((111 if lane == 'cold' else 222) - 1, reason),
                    (None, f'missing_{threshold}_available_headroom_bytes')):
                with self.subTest(lane=lane, reading=value):
                    record = server_record(fixture_id='synthetic-candidate')
                    record[threshold]['available_headroom_bytes'] = value
                    control = ScriptedService(
                        record=server_record(fixture_id='synthetic-control'),
                        operator_limits=control_limits)
                    candidate = ScriptedService(
                        record=record, operator_limits=candidate_limits)
                    choice = choose_baseline_only(
                        control, candidate, MAX_COUNTER,
                        shared_accelerator_budget=MAX_COUNTER)
                    self.assertEqual(choice['decision'], 'baseline_only')
                    self.assertEqual(choice['reason'],
                                     f'candidate_not_ready:{expected_reason}')
                    self.assertIsNone(choice['paired_result'])
                    self.assertEqual(choice['history'], [
                        ('control', {'status': 'complete'})])
                    self.assertEqual((control.requests, candidate.requests), (1, 0))
                    self.assertEqual((control.history, candidate.history),
                                     (['dispatch'], []))

    def test_chooser_applies_each_lanes_own_cold_start_duration_limit(self):
        control_limits = limits()
        control_limits['max_cold_start_ms'] = 301
        candidate_limits = limits()
        candidate_limits['max_cold_start_ms'] = 300
        cases = (
            (300, candidate_limits, 'paired', None),
            (301, candidate_limits, 'baseline_only',
             'candidate_not_ready:insufficient_cold_start_duration_ms'),
            (None, candidate_limits,
             'baseline_only', 'candidate_not_ready:missing_cold_start_duration_ms'),
            (300, dict(candidate_limits, max_cold_start_ms=301), 'paired', None),
        )
        for duration, operator_limits, decision, reason in cases:
            with self.subTest(duration=duration, max=operator_limits['max_cold_start_ms']):
                candidate_record = server_record(fixture_id='synthetic-candidate')
                candidate_record['cold_start']['duration_ms'] = duration
                control = ScriptedService(
                    record=server_record(fixture_id='synthetic-control'),
                    operator_limits=control_limits)
                candidate = ScriptedService(record=candidate_record,
                                            operator_limits=operator_limits)
                choice = choose_baseline_only(control, candidate, MAX_COUNTER,
                                              shared_accelerator_budget=MAX_COUNTER)
                self.assertEqual(choice['decision'], decision)
                self.assertEqual(choice['reason'], reason)
                self.assertEqual((control.requests, candidate.requests),
                                 (1, 1) if decision == 'paired' else (1, 0))
                self.assertEqual(choice['history'], [
                    ('control', {'status': 'complete'})] +
                    ([('candidate', {'status': 'complete'})] if decision == 'paired' else []))
                if decision == 'baseline_only':
                    self.assertIsNone(choice['paired_result'])
                    self.assertEqual((control.history, candidate.history),
                                     (['dispatch'], []))

    def test_zero_headroom_qualifies_with_zero_minimum(self):
        for lane, phase, limit_name in (
                ('cold', 'cold_start', 'min_cold_headroom_bytes'),
                ('steady', 'steady_state', 'min_steady_headroom_bytes')):
            with self.subTest(lane=lane):
                candidate_record = server_record(fixture_id='synthetic-candidate')
                candidate_record[phase]['available_headroom_bytes'] = 0
                candidate_limits = limits()
                candidate_limits[limit_name] = 0
                control = ScriptedService(
                    record=server_record(fixture_id='synthetic-control'))
                candidate = ScriptedService(record=candidate_record,
                                            operator_limits=candidate_limits)
                choice = choose_baseline_only(control, candidate, MAX_COUNTER,
                                              shared_accelerator_budget=MAX_COUNTER)
                self.assertEqual(choice['decision'], 'paired')
                self.assertIsNone(choice['reason'])
                self.assertEqual(choice['history'], [
                    ('control', {'status': 'complete'}),
                    ('candidate', {'status': 'complete'})])
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual((control.history, candidate.history),
                                 (['dispatch'], ['dispatch']))
                self.assertEqual(choice['paired_result'], ('complete', 'complete'))

    def test_chooser_preserves_first_service_limit_failure_reason(self):
        candidate_record = server_record(fixture_id='synthetic-candidate')
        candidate_record['cold_start']['duration_ms'] = 301
        candidate_record['cold_start']['available_headroom_bytes'] = 100
        candidate_record['steady_state']['available_headroom_bytes'] = None
        candidate_limits = limits()
        candidate_limits['max_cold_start_ms'] = 300
        candidate_limits['min_cold_headroom_bytes'] = 101
        candidate_limits['min_steady_headroom_bytes'] = 222
        control = ScriptedService(record=server_record(fixture_id='synthetic-control'))
        candidate = ScriptedService(record=candidate_record,
                                    operator_limits=candidate_limits)
        choice = choose_baseline_only(control, candidate, MAX_COUNTER,
                                      shared_accelerator_budget=MAX_COUNTER)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'],
                         'candidate_not_ready:insufficient_cold_start_duration_ms')
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_baseline_only_when_two_variants_cannot_fit(self):
        memory_budget = 12_000_000_000
        control = ScriptedService(memory=7_000_000_000,
                                  record=server_record(memory=7_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(memory=7_000_000_000,
                                    record=server_record(memory=7_000_000_000,
                                                         fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, memory_budget)
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'], 'combined_shared_ram_exceeds_budget')
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertIsNone(choice['paired_result'])

    def test_exact_shared_ram_fit_dispatches_both(self):
        control = ScriptedService(memory=6_000_000_000,
                                  record=server_record(memory=6_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(memory=6_000_000_000,
                                    record=server_record(memory=6_000_000_000,
                                                         fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 12_000_000_000)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, ['dispatch'])
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

    def test_shared_fit_control_hold_prevents_candidate_dispatch(self):
        control = ScriptedService(deadline=15, ticks=(10, 10, 20))
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice, {
            'history': [('control', {'status': 'held_completion_deadline'})],
            'decision': 'hold', 'reason': 'control_request_held:held_completion_deadline',
            'paired_result': None,
        })
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_candidate_hold_after_complete_control_preserves_both_lanes(self):
        control = ScriptedService()
        changed = dict(ScriptedService.EXPECTED, identity='changed-service')
        candidate = ScriptedService(
            completion_observation=changed,
            record=server_record(fixture_id='synthetic-candidate'))
        ticks = (10, 10, 10, 10, 10, 10)
        control.clock = Clock(ticks)
        candidate.clock = Clock(ticks)
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice, {
            'history': [('control', {'status': 'complete'}),
                        ('candidate', {'status': 'held_completion_state'})],
            'decision': 'hold', 'reason': 'candidate_request_held:held_completion_state',
            'paired_result': None,
        })
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, ['dispatch'])

    def test_dispatch_expiry_holds_control_without_candidate_or_retry(self):
        control = ScriptedService(deadline=25, ticks=(10, 30, 40))
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['history'], [('control', {'status': 'hold', 'reason': 'deadline'})])
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (0, 0))
        self.assertEqual(control.history, [])
        self.assertEqual(candidate.history, [])

    def test_interruption_through_chooser_holds_without_candidate_dispatch(self):
        control = ScriptedService()
        candidate = ScriptedService(
            record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      control_interrupt=True)
        self.assertEqual(choice['history'], [('control', {'status': 'held_interrupted'})])
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:held_interrupted')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_candidate_interruption_after_control_stays_held_after_operator_recovery(self):
        control_record = server_record(memory=8_000_000_000,
                                       fixture_id='synthetic-control')
        candidate_record = server_record(memory=8_000_000_000,
                                         fixture_id='synthetic-candidate')
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(
            record=candidate_record,
            operator_observation=dict(ScriptedService.EXPECTED, idle=False))

        choice = choose_baseline_only(
            control, candidate, 16_000_000_000,
            shared_accelerator_budget=16_000_000_000,
            candidate_interrupt=True)

        self.assertEqual(choice['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'held_interrupted'}),
        ])
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'candidate_request_held:held_interrupted')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history),
                         (['dispatch'], ['dispatch']))

        self.assertFalse(candidate.operator_recheck())
        candidate.observations['operator'] = dict(ScriptedService.EXPECTED)
        self.assertTrue(candidate.operator_recheck())
        self.assertEqual(choice['history'][-1],
                         ('candidate', {'status': 'held_interrupted'}))
        self.assertEqual(choice['decision'], 'hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual(candidate.history, ['dispatch'])

    def test_candidate_operator_recheck_rejects_unloaded_model_and_generation_changes(self):
        mismatches = (
            dict(ScriptedService.EXPECTED, loaded=False),
            dict(ScriptedService.EXPECTED, model='model-b'),
            dict(ScriptedService.EXPECTED, start_generation=2),
        )
        for observation in mismatches:
            with self.subTest(observation=observation):
                control = ScriptedService(record=server_record(
                    memory=8_000_000_000, fixture_id='synthetic-control'))
                candidate = ScriptedService(
                    record=server_record(memory=8_000_000_000,
                                         fixture_id='synthetic-candidate'),
                    operator_observation=observation)
                choice = choose_baseline_only(
                    control, candidate, 16_000_000_000,
                    shared_accelerator_budget=16_000_000_000,
                    candidate_interrupt=True)
                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'],
                                 'candidate_request_held:held_interrupted')
                self.assertIsNone(choice['paired_result'])
                self.assertFalse(candidate.operator_recheck())
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual(candidate.history, ['dispatch'])

    def test_capacity_fallback_does_not_dispatch_interrupted_candidate(self):
        control = ScriptedService(record=server_record(
            memory=8_000_000_000, fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(
            memory=8_000_000_000, fixture_id='synthetic-candidate'))

        choice = choose_baseline_only(
            control, candidate, 15_999_999_999,
            shared_accelerator_budget=16_000_000_000,
            candidate_interrupt=True)

        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'], 'combined_shared_ram_exceeds_budget')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_baseline_only_paths_hold_when_control_fails(self):
        cases = (
            ('candidate not ready',
             ScriptedService(deadline=15, ticks=(10, 10, 20)),
             ScriptedService(state=None), 20_000_000_000),
            ('combined memory over budget',
             ScriptedService(deadline=25, ticks=(10, 30, 40)),
             ScriptedService(record=server_record(
                 fixture_id='synthetic-candidate')), 12_000_000_000),
        )
        for label, control, candidate, budget in cases:
            with self.subTest(label=label):
                choice = choose_baseline_only(control, candidate, budget)
                self.assertEqual(choice['decision'], 'hold')
                self.assertTrue(choice['reason'].startswith('control_request_held:'))
                self.assertIsNone(choice['paired_result'])
                self.assertEqual(control.requests, 1 if label == 'candidate not ready' else 0)
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(candidate.history, [])

    def test_one_byte_over_shared_ram_budget_runs_control_only(self):
        control = ScriptedService(record=server_record(memory=6_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(memory=6_000_000_001,
                                                         fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 12_000_000_000)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_control_alone_over_shared_ram_budget_holds_without_dispatch(self):
        control = ScriptedService(record=server_record(memory=8_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(memory=1,
                                                         fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 7_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_shared_ram_exceeds_budget')
        self.assertEqual(control.history, [])
        self.assertEqual(candidate.history, [])

    def test_missing_ram_reading_holds_without_dispatch(self):
        control = ScriptedService(record=server_record(fixture_id='synthetic-control'))
        candidate_record = server_record(fixture_id='synthetic-candidate')
        candidate_record['steady_state']['server_ram_bytes'] = None
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'],
                         'candidate_not_ready:missing_steady_state_server_ram_bytes')
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_control_failing_own_limits_holds_both_services(self):
        control = ScriptedService(memory=10_000_000_000,
                                  record=server_record(memory=10_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'],
                         'control_not_ready:insufficient_cold_start_server_ram_bytes')
        self.assertEqual(control.history, [])
        self.assertEqual(candidate.history, [])

    def test_interrupted_baseline_remains_held(self):
        control = ScriptedService(record=server_record(memory=7_000_000_000,
                                                       fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(memory=7_000_000_000,
                                                         fixture_id='synthetic-candidate'))
        result = control.request(interrupt=True)
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_chooser_requires_role_specific_fixture_ids_before_capacity_use(self):
        cases = (
            ('reversed control', 'synthetic-candidate', 'synthetic-control',
             'control_fixture_id_mismatch'),
            ('repeated control', 'synthetic-control', 'synthetic-control',
             'candidate_not_ready:candidate_fixture_id_mismatch'),
            ('repeated candidate', 'synthetic-candidate', 'synthetic-candidate',
             'control_fixture_id_mismatch'),
        )
        for label, control_id, candidate_id, expected_reason in cases:
            with self.subTest(label=label):
                control = ScriptedService(
                    record=server_record(fixture_id=control_id))
                candidate = ScriptedService(
                    record=server_record(fixture_id=candidate_id))
                choice = choose_baseline_only(control, candidate, MAX_COUNTER)
                self.assertEqual(choice['reason'], expected_reason)
                self.assertEqual(choice['decision'],
                                 'hold' if expected_reason.startswith('control_') else 'baseline_only')
                self.assertEqual(candidate.history, [])
                if expected_reason.startswith('control_'):
                    self.assertEqual(control.history, [])
                else:
                    self.assertEqual(control.history, ['dispatch'])

    def test_shared_budget_requires_nonnegative_integer_counter(self):
        for budget in (-1, MAX_COUNTER + 1, True, False, 0.0, 1.5, '10', None):
            with self.subTest(budget=budget):
                control = ScriptedService(record=server_record(
                    fixture_id='synthetic-control'))
                candidate = ScriptedService(record=server_record(
                    fixture_id='synthetic-candidate'))
                choice = choose_baseline_only(control, candidate, budget)
                self.assertEqual(choice, {
                    'history': [], 'decision': 'hold',
                    'reason': 'invalid_shared_ram_budget', 'paired_result': None,
                })
                self.assertEqual((control.history, candidate.history), ([], []))

    def test_zero_and_maximum_shared_budgets_are_valid_counters(self):
        control = ScriptedService(record=server_record(
            memory=0, fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(
            memory=0, fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 0)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

        control = ScriptedService(record=server_record(fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

    def test_maximum_shared_budgets_add_large_counters_without_wrapping(self):
        cases = (
            ('ram', MAX_COUNTER - 1, MAX_COUNTER - 2, 1,
             MAX_COUNTER, MAX_COUNTER - 1, 1,
             MAX_COUNTER + 1, MAX_COUNTER - 1, 2,
             'combined_shared_ram_exceeds_budget'),
            ('accelerator', MAX_COUNTER - 1, 1, MAX_COUNTER - 2,
             MAX_COUNTER, 1, MAX_COUNTER - 1,
             MAX_COUNTER + 1, 2, MAX_COUNTER - 1,
             'combined_shared_accelerator_exceeds_budget'),
        )
        for (resource, under_total, under_control, under_candidate,
             exact_total, exact_control, exact_candidate,
             over_total, over_control, over_candidate, overflow_reason) in cases:
            field = (f'{resource}_memory_bytes' if resource == 'accelerator'
                     else 'server_ram_bytes')
            limit_name = (f'max_{{phase}}_{resource}_memory_bytes'
                          if resource == 'accelerator'
                          else 'max_{phase}_server_ram_bytes')

            for total, control_value, candidate_value, overflow in (
                    (under_total, under_control, under_candidate, False),
                    (exact_total, exact_control, exact_candidate, False),
                    (over_total, over_control, over_candidate, True)):
                with self.subTest(resource=resource, total=total):
                    control_record = server_record(
                        memory=0, fixture_id='synthetic-control')
                    candidate_record = server_record(
                        memory=0, fixture_id='synthetic-candidate')
                    for phase in ('cold_start', 'steady_state'):
                        control_record[phase][field] = control_value
                        candidate_record[phase][field] = candidate_value
                    control_limits = limits()
                    candidate_limits = limits()
                    for phase in ('cold', 'steady'):
                        name = limit_name.format(phase=phase)
                        control_limits[name] = MAX_COUNTER
                        candidate_limits[name] = MAX_COUNTER
                    control = ScriptedService(record=control_record,
                                              operator_limits=control_limits)
                    candidate = ScriptedService(record=candidate_record,
                                                operator_limits=candidate_limits)

                    # Verify each large reading is independently admitted by its own limits.
                    self.assertIsNone(control.preflight())
                    self.assertIsNone(candidate.preflight())
                    self.assertEqual(control_value + candidate_value, total)
                    self.assertEqual(type(control_value + candidate_value), int)
                    choice = choose_baseline_only(
                        control, candidate, MAX_COUNTER,
                        shared_accelerator_budget=MAX_COUNTER)
                    if overflow:
                        self.assertEqual(choice['decision'], 'baseline_only')
                        self.assertEqual(choice['reason'], overflow_reason)
                        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
                        self.assertEqual((control.requests, candidate.requests), (1, 0))
                        self.assertEqual((control.history, candidate.history),
                                         (['dispatch'], []))
                        self.assertIsNone(choice['paired_result'])
                    else:
                        self.assertEqual(choice['decision'], 'paired')
                        self.assertIsNone(choice['reason'])
                        self.assertEqual(choice['history'], [
                            ('control', {'status': 'complete'}),
                            ('candidate', {'status': 'complete'})])
                        self.assertEqual((control.requests, candidate.requests), (1, 1))
                        self.assertEqual((control.history, candidate.history),
                                         (['dispatch'], ['dispatch']))
                        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

        control_record = server_record(memory=0, fixture_id='synthetic-control')
        candidate_record = server_record(memory=0, fixture_id='synthetic-candidate')
        for phase in ('cold_start', 'steady_state'):
            control_record[phase]['server_ram_bytes'] = MAX_COUNTER - 1
            candidate_record[phase]['server_ram_bytes'] = 2
        control_limits = limits()
        candidate_limits = limits()
        for operator_limits in (control_limits, candidate_limits):
            operator_limits['max_cold_server_ram_bytes'] = MAX_COUNTER
            operator_limits['max_steady_server_ram_bytes'] = MAX_COUNTER
        control = ScriptedService(record=control_record,
                                  operator_limits=control_limits)
        candidate = ScriptedService(record=candidate_record,
                                    operator_limits=candidate_limits)
        self.assertIsNone(control.preflight())
        self.assertIsNone(candidate.preflight())
        choice = choose_baseline_only(control, candidate, MAX_COUNTER,
                                      control_interrupt=True)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:held_interrupted')
        self.assertEqual(choice['history'], [('control', {'status': 'held_interrupted'})])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))
        self.assertIsNone(choice['paired_result'])

    def test_missing_candidate_record_preserves_control_only_fallback(self):
        control = ScriptedService(record=server_record(fixture_id='synthetic-control'))
        candidate = ScriptedService(record=None)
        choice = choose_baseline_only(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'], 'candidate_not_ready:server_record_missing')
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertEqual(control.history, ['dispatch'])
        self.assertEqual(candidate.history, [])

    def test_exact_shared_accelerator_fit_is_independent_of_system_ram(self):
        control_record = server_record(memory=1_000_000_000,
                                       fixture_id='synthetic-control')
        candidate_record = server_record(memory=1_000_000_000,
                                         fixture_id='synthetic-candidate')
        control_record['steady_state']['accelerator_memory_bytes'] = 6_000_000_000
        candidate_record['steady_state']['accelerator_memory_bytes'] = 6_000_000_000
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      shared_accelerator_budget=12_000_000_000)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

    def test_one_byte_over_shared_accelerator_budget_runs_control_only(self):
        control_record = server_record(memory=1_000_000_000,
                                       fixture_id='synthetic-control')
        candidate_record = server_record(memory=1_000_000_000,
                                         fixture_id='synthetic-candidate')
        control_record['steady_state']['accelerator_memory_bytes'] = 6_000_000_000
        candidate_record['steady_state']['accelerator_memory_bytes'] = 6_000_000_001
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      shared_accelerator_budget=12_000_000_000)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'], 'combined_shared_accelerator_exceeds_budget')
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))
        self.assertEqual(choice['paired_result'], None)

    def test_control_alone_over_shared_accelerator_budget_holds_without_dispatch(self):
        control_record = server_record(fixture_id='synthetic-control')
        control_record['steady_state']['accelerator_memory_bytes'] = 8
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      shared_accelerator_budget=7)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_shared_accelerator_exceeds_budget')
        self.assertEqual((control.history, candidate.history), ([], []))

    def test_unknown_shared_accelerator_usage_holds_or_falls_back_safely(self):
        unknown_control = server_record(fixture_id='synthetic-control')
        unknown_control['steady_state']['accelerator_memory_bytes'] = None
        control = ScriptedService(record=unknown_control)
        candidate = ScriptedService(record=server_record(fixture_id='synthetic-candidate'))
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      shared_accelerator_budget=10)
        self.assertEqual(choice['reason'],
                         'control_not_ready:missing_steady_state_accelerator_memory_bytes')
        self.assertEqual((control.history, candidate.history), ([], []))

        control = ScriptedService(record=server_record(fixture_id='synthetic-control'))
        unknown_candidate = server_record(fixture_id='synthetic-candidate')
        unknown_candidate['steady_state']['accelerator_memory_bytes'] = None
        candidate = ScriptedService(record=unknown_candidate)
        choice = choose_baseline_only(control, candidate, 20_000_000_000,
                                      shared_accelerator_budget=20_000_000_000)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual(choice['reason'],
                         'candidate_not_ready:missing_steady_state_accelerator_memory_bytes')
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))
        self.assertIsNone(choice['paired_result'])

    def test_zero_accelerator_usage_fits_zero_budget(self):
        control_record = server_record(memory=0, fixture_id='synthetic-control')
        candidate_record = server_record(memory=0, fixture_id='synthetic-candidate')
        control_record['steady_state']['accelerator_memory_bytes'] = 0
        candidate_record['steady_state']['accelerator_memory_bytes'] = 0
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_baseline_only(control, candidate, 0,
                                      shared_accelerator_budget=0)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))

    def test_invalid_shared_accelerator_budget_has_no_dispatch(self):
        for budget in (-1, MAX_COUNTER + 1, True, 0.0, '10', None):
            if budget is None:
                continue
            with self.subTest(budget=budget):
                control = ScriptedService(record=server_record(
                    fixture_id='synthetic-control'))
                candidate = ScriptedService(record=server_record(
                    fixture_id='synthetic-candidate'))
                choice = choose_baseline_only(
                    control, candidate, MAX_COUNTER,
                    shared_accelerator_budget=budget)
                self.assertEqual(choice['reason'], 'invalid_shared_accelerator_budget')
                self.assertEqual((control.history, candidate.history), ([], []))

    def test_capacity_pair_service_faults_at_each_selection_boundary(self):
        faults = ('busy', 'unloaded', 'wrong_model')
        for phase in ('initial', 'final_preflight', 'completion'):
            for lane in ('control', 'candidate'):
                for fault in faults:
                    with self.subTest(phase=phase, lane=lane, fault=fault):
                        control, candidate = self.capacity_pair()
                        target = control if lane == 'control' else candidate
                        bad = self.fault_observation(fault)
                        healthy = dict(ScriptedService.EXPECTED)
                        control_script = {'preflight': [healthy, healthy],
                                          'completion': [healthy]}
                        candidate_script = {'preflight': [healthy, healthy],
                                            'completion': [healthy]}

                        if phase == 'initial':
                            target_script = (control_script if lane == 'control'
                                             else candidate_script)
                            target_script['preflight'][0] = bad
                            # A subsequent read is healthy; it must not erase the first fault.
                            target_script['preflight'].append(healthy)
                        elif phase == 'final_preflight':
                            target_script = (control_script if lane == 'control'
                                             else candidate_script)
                            target_script['preflight'][1] = bad
                            target_script['preflight'].append(healthy)
                        else:
                            target_script = (control_script if lane == 'control'
                                             else candidate_script)
                            target_script['completion'][0] = bad
                            target_script['completion'].append(healthy)

                        self.script_observations(control, control_script)
                        self.script_observations(candidate, candidate_script)
                        choice = choose_baseline_only(control, candidate, 20_000_000_000)

                        self.assertIsNone(choice['paired_result'])
                        self.assertEqual(choice['decision'],
                                         'baseline_only' if phase == 'initial' and lane == 'candidate'
                                         else 'hold')
                        if phase == 'initial' and lane == 'control':
                            self.assertEqual(choice['reason'],
                                             'control_not_ready:state_mismatch')
                            self.assertEqual(choice['history'], [])
                            expected_counts = (0, 0)
                            expected_dispatches = (0, 0)
                            expected_reads = ((1, 0), (0, 0))
                        elif phase == 'initial':
                            self.assertEqual(choice['reason'],
                                             'candidate_not_ready:state_mismatch')
                            self.assertEqual(choice['history'],
                                             [('control', {'status': 'complete'})])
                            expected_counts = (1, 0)
                            expected_dispatches = (1, 0)
                            expected_reads = ((2, 1), (1, 0))
                        elif phase == 'final_preflight' and lane == 'control':
                            self.assertEqual(choice['reason'],
                                             'control_request_held:hold')
                            self.assertEqual(choice['history'],
                                             [('control', {'status': 'hold',
                                                           'reason': 'state_mismatch'})])
                            expected_counts = (0, 0)
                            expected_dispatches = (0, 0)
                            expected_reads = ((2, 1), (0, 0))
                        elif phase == 'final_preflight':
                            self.assertEqual(choice['reason'],
                                             'candidate_request_held:hold')
                            self.assertEqual(choice['history'], [
                                ('control', {'status': 'complete'}),
                                ('candidate', {'status': 'hold',
                                               'reason': 'state_mismatch'}),
                            ])
                            expected_counts = (1, 0)
                            expected_dispatches = (1, 0)
                            expected_reads = ((2, 2), (1, 0))
                        elif lane == 'control':
                            self.assertEqual(choice['reason'],
                                             'control_request_held:held_completion_state')
                            self.assertEqual(choice['history'], [
                                ('control', {'status': 'held_completion_state'})])
                            expected_counts = (1, 0)
                            expected_dispatches = (1, 0)
                            expected_reads = ((2, 1), (1, 0))
                        else:
                            self.assertEqual(choice['reason'],
                                             'candidate_request_held:held_completion_state')
                            self.assertEqual(choice['history'], [
                                ('control', {'status': 'complete'}),
                                ('candidate', {'status': 'held_completion_state'}),
                            ])
                            expected_counts = (1, 1)
                            expected_dispatches = (1, 1)
                            expected_reads = ((2, 2), (1, 1))

                        self.assertEqual((control.requests, candidate.requests),
                                         expected_counts)
                        self.assertEqual((len(control.history), len(candidate.history)),
                                         expected_dispatches)
                        self.assertEqual(control.history, ['dispatch'] * expected_dispatches[0])
                        self.assertEqual(candidate.history, ['dispatch'] * expected_dispatches[1])
                        self.assertEqual(
                            (control.observation_reads['preflight'],
                             candidate.observation_reads['preflight']), expected_reads[0])
                        self.assertEqual(
                            (control.observation_reads['completion'],
                             candidate.observation_reads['completion']), expected_reads[1])

    def test_candidate_initial_exclusion_keeps_control_baseline_but_late_fault_holds(self):
        # A failed candidate readiness check still allows a clean control baseline.
        control, candidate = self.capacity_pair()
        self.script_observations(control, {'preflight': [dict(ScriptedService.EXPECTED),
                                                         dict(ScriptedService.EXPECTED)],
                                           'completion': [dict(ScriptedService.EXPECTED)]})
        self.script_observations(candidate, {'preflight': [self.fault_observation('busy'),
                                                           dict(ScriptedService.EXPECTED)]})
        before_dispatch = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(before_dispatch['decision'], 'baseline_only')
        self.assertEqual(before_dispatch['history'], [('control', {'status': 'complete'})])
        self.assertIsNone(before_dispatch['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # If candidate becomes unavailable at completion, the completed control remains
        # in history, while the chooser holds and never creates a pair.
        control, candidate = self.capacity_pair()
        self.script_observations(control, {'preflight': [dict(ScriptedService.EXPECTED),
                                                         dict(ScriptedService.EXPECTED)],
                                           'completion': [dict(ScriptedService.EXPECTED)]})
        self.script_observations(candidate, {'preflight': [dict(ScriptedService.EXPECTED),
                                                           dict(ScriptedService.EXPECTED)],
                                             'completion': [self.fault_observation('unloaded'),
                                                            dict(ScriptedService.EXPECTED)]})
        after_control = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(after_control['decision'], 'hold')
        self.assertEqual(after_control['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'held_completion_state'}),
        ])
        self.assertIsNone(after_control['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))

    def test_all_ready_pair_is_not_retried_or_changed_by_later_healthy_observation(self):
        control, candidate = self.capacity_pair()
        healthy = dict(ScriptedService.EXPECTED)
        self.script_observations(control, {'preflight': [healthy, healthy],
                                           'completion': [healthy, healthy]})
        self.script_observations(candidate, {'preflight': [healthy, healthy],
                                             'completion': [healthy, healthy]})
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice, {
            'history': [('control', {'status': 'complete'}),
                        ('candidate', {'status': 'complete'})],
            'decision': 'paired', 'reason': None,
            'paired_result': ('complete', 'complete'),
        })
        choice_before = dict(choice)
        later = (control.observe('operator'), candidate.observe('operator'))
        self.assertEqual(later, (healthy, healthy))
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))
        self.assertEqual(choice, choice_before)
        self.assertEqual(control.observation_reads['operator'], 2)
        self.assertEqual(candidate.observation_reads['operator'], 1)

    def test_baseline_only_rechecks_live_pair_after_control_before_candidate(self):
        cases = (
            ('ram', 1_000_000_001, None, None,
             'combined_shared_ram_exceeds_budget_after_control'),
            ('accelerator', 1_000_000_000, 1_000_000_001, 2_000_000_000,
             'combined_shared_accelerator_exceeds_budget_after_control'),
            ('swapped_id', 1_000_000_000, None, None,
             'candidate_fixture_id_changed_after_control'),
            ('missing_ram', None, None, None,
             'missing_candidate_steady_state_server_ram_after_control'),
            ('missing_accelerator', 1_000_000_000, None, 2_000_000_000,
             'missing_candidate_steady_state_accelerator_memory_after_control'),
        )
        for case, ram, accelerator, budget_accelerator, reason in cases:
            with self.subTest(case=case):
                control, candidate = self.capacity_pair()
                # The replacement stays within the candidate's operator limits;
                # only the resident-pair check or role binding makes it unsafe.
                changed = server_record(memory=ram if ram is not None else 1,
                                        fixture_id=('synthetic-other' if case == 'swapped_id'
                                                    else 'synthetic-candidate'))
                if case == 'accelerator':
                    changed['steady_state']['server_ram_bytes'] = 1_000_000_000
                    changed['steady_state']['accelerator_memory_bytes'] = accelerator
                elif case == 'missing_accelerator':
                    changed['steady_state']['accelerator_memory_bytes'] = None
                elif case == 'missing_ram':
                    changed['steady_state']['server_ram_bytes'] = None

                original_request = control.request

                def complete_control_then_replace(*, interrupt=False):
                    result = original_request(interrupt=interrupt)
                    candidate.record = changed
                    return result

                with patch.object(control, 'request', side_effect=complete_control_then_replace):
                    choice = choose_baseline_only(
                        control, candidate, 2_000_000_000,
                        shared_accelerator_budget=budget_accelerator)
                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'], reason)
                self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 0))
                self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_baseline_only_post_control_recheck_allows_exact_fit(self):
        control, candidate = self.capacity_pair()
        changed = server_record(memory=1_000_000_000, fixture_id='synthetic-candidate')
        original_request = control.request

        def complete_control_then_replace(*, interrupt=False):
            result = original_request(interrupt=interrupt)
            candidate.record = changed
            return result

        with patch.object(control, 'request', side_effect=complete_control_then_replace):
            choice = choose_baseline_only(control, candidate, 2_000_000_000,
                                          shared_accelerator_budget=2_000_000_000)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(choice['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'complete'}),
        ])
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))

    def test_baseline_only_post_control_budget_uses_completed_control_readings(self):
        cases = (
            ('ram', 'server_ram_bytes', 2_000_000_000,
             'combined_shared_ram_exceeds_budget_after_control'),
            ('accelerator', 'accelerator_memory_bytes', 2_000_000_000,
             'combined_shared_accelerator_exceeds_budget_after_control'),
        )
        for resource, field, budget, reason in cases:
            with self.subTest(resource=resource):
                control, candidate = self.capacity_pair()
                completed_control = server_record(
                    memory=1_000_000_000, fixture_id='synthetic-control')
                completed_control['steady_state'][field] = 1_500_000_000
                control.completion_record = completed_control

                choice = choose_baseline_only(
                    control, candidate, budget,
                    shared_accelerator_budget=(budget if resource == 'accelerator' else None))

                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'], reason)
                self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 0))
                self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_baseline_only_post_control_role_binding_recheck_keeps_control(self):
        control, candidate = self.capacity_pair()
        original_request = control.request

        def complete_control_then_change_candidate(*, interrupt=False):
            result = original_request(interrupt=interrupt)
            candidate.state['loaded'] = False
            return result

        with patch.object(control, 'request', side_effect=complete_control_then_change_candidate):
            choice = choose_baseline_only(control, candidate, 2_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'candidate_role_binding_changed_after_control')
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        control, candidate = self.capacity_pair()
        original_request = control.request

        def complete_control_then_change_control(*, interrupt=False):
            result = original_request(interrupt=interrupt)
            control.state['loaded'] = False
            return result

        with patch.object(control, 'request', side_effect=complete_control_then_change_control):
            choice = choose_baseline_only(control, candidate, 2_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_role_binding_changed_after_control')
        self.assertEqual(choice['history'], [('control', {'status': 'complete'})])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))


    def test_baseline_only_final_control_observation_after_candidate(self):
        cases = (
            ('missing', None, 'missing_control_status_after_candidate'),
            ('busy', self.fault_observation('busy'), 'control_state_changed_after_candidate'),
            ('wrong_model', self.fault_observation('wrong_model'),
             'control_state_changed_after_candidate'),
        )
        for label, final_observation, reason in cases:
            with self.subTest(observation=label):
                control, candidate = self.capacity_pair()
                self.script_observations(control, {
                    'preflight': [dict(ScriptedService.EXPECTED),
                                  dict(ScriptedService.EXPECTED)],
                    'completion': [dict(ScriptedService.EXPECTED)],
                    'operator': [final_observation],
                })
                choice = choose_baseline_only(control, candidate, 2_000_000_000)
                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'], reason)
                self.assertEqual(choice['history'], [
                    ('control', {'status': 'complete'}),
                    ('candidate', {'status': 'complete'}),
                ])
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual((control.history, candidate.history),
                                 (['dispatch'], ['dispatch']))
                self.assertEqual(control.observation_reads['operator'], 1)

    def test_baseline_only_final_shared_readings_use_post_candidate_control(self):
        cases = (
            ('ram', 'server_ram_bytes', 2_000_000_001,
             'combined_shared_ram_exceeds_budget_after_candidate'),
            ('accelerator', 'accelerator_memory_bytes', 2_000_000_001,
             'combined_shared_accelerator_exceeds_budget_after_candidate'),
        )
        for resource, field, final_value, reason in cases:
            with self.subTest(resource=resource):
                control, candidate = self.capacity_pair()
                final_control = server_record(
                    memory=1_000_000_000, fixture_id='synthetic-control')
                final_control['steady_state'][field] = final_value
                original_request = candidate.request

                def candidate_then_change_control(*, interrupt=False):
                    result = original_request(interrupt=interrupt)
                    control.completion_record = final_control
                    return result

                with patch.object(candidate, 'request',
                                  side_effect=candidate_then_change_control):
                    choice = choose_baseline_only(
                        control, candidate, 2_000_000_000,
                        shared_accelerator_budget=(2_000_000_000
                                                   if resource == 'accelerator' else None))
                self.assertEqual(choice['decision'], 'hold')
                self.assertEqual(choice['reason'], reason)
                self.assertEqual(choice['history'], [
                    ('control', {'status': 'complete'}),
                    ('candidate', {'status': 'complete'}),
                ])
                self.assertIsNone(choice['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual((control.history, candidate.history),
                                 (['dispatch'], ['dispatch']))

    def test_baseline_only_missing_final_control_resource_evidence_holds_pair(self):
        control, candidate = self.capacity_pair()
        final_control = server_record(
            memory=1_000_000_000, fixture_id='synthetic-control')
        final_control['steady_state']['server_ram_bytes'] = None
        original_request = candidate.request

        def candidate_then_remove_control_reading(*, interrupt=False):
            result = original_request(interrupt=interrupt)
            control.completion_record = final_control
            return result

        with patch.object(candidate, 'request',
                          side_effect=candidate_then_remove_control_reading):
            choice = choose_baseline_only(control, candidate, 2_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'],
                         'control_not_ready_after_candidate:missing_steady_state_server_ram_bytes')
        self.assertEqual(choice['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'complete'}),
        ])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history),
                         (['dispatch'], ['dispatch']))

    def test_control_first_capacity_checks_each_startup_stage_and_exact_fit(self):
        control_record = server_record(memory=0, fixture_id='synthetic-control')
        candidate_record = server_record(memory=0, fixture_id='synthetic-candidate')
        # Shared ceilings are independent: RAM and accelerator each reach exact fit
        # during candidate cold loading, then remain within budget at both steady.
        for record, cold_ram, steady_ram, cold_accel, steady_accel in (
                (control_record, 4, 3, 6, 6),
                (candidate_record, 7, 5, 8, 6)):
            record['cold_start']['server_ram_bytes'] = cold_ram
            record['steady_state']['server_ram_bytes'] = steady_ram
            record['cold_start']['accelerator_memory_bytes'] = cold_accel
            record['steady_state']['accelerator_memory_bytes'] = steady_accel
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_control_first(control, candidate, 10,
                                      shared_accelerator_budget=14)
        self.assertEqual(choice['decision'], 'paired')
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))
        self.assertEqual((control.requests, candidate.requests), (1, 1))

    def test_control_first_one_byte_cold_peak_over_budget_falls_back_without_retry(self):
        control_record = server_record(memory=0, fixture_id='synthetic-control')
        candidate_record = server_record(memory=0, fixture_id='synthetic-candidate')
        control_record['cold_start']['server_ram_bytes'] = 4
        control_record['steady_state']['server_ram_bytes'] = 3
        candidate_record['cold_start']['server_ram_bytes'] = 8
        candidate_record['steady_state']['server_ram_bytes'] = 2
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=candidate_record)
        choice = choose_control_first(control, candidate, 10)
        self.assertEqual((choice['decision'], choice['reason']),
                         ('baseline_only', 'candidate_cold_shared_ram_exceeds_budget'))
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertIsNone(choice['paired_result'])

    def test_control_first_unknown_startup_evidence_holds_or_baselines_safely(self):
        control_record = server_record(memory=0, fixture_id='synthetic-control')
        control_record['cold_start']['server_ram_bytes'] = None
        control = ScriptedService(record=control_record)
        candidate = ScriptedService(record=server_record(
            memory=0, fixture_id='synthetic-candidate'))
        choice = choose_control_first(control, candidate, 10)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(control.requests, 0)
        self.assertEqual(candidate.requests, 0)

        control = ScriptedService(record=server_record(
            memory=0, fixture_id='synthetic-control'))
        candidate_record = server_record(memory=0, fixture_id='synthetic-candidate')
        candidate_record['cold_start']['accelerator_memory_bytes'] = None
        candidate = ScriptedService(record=candidate_record)
        choice = choose_control_first(control, candidate, 10,
                                      shared_accelerator_budget=10)
        self.assertEqual(choice['decision'], 'baseline_only')
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertIsNone(choice['paired_result'])

    def test_control_first_control_failure_holds_everything(self):
        control_record = server_record(memory=10_000_000_000,
                                       fixture_id='synthetic-control')
        candidate = ScriptedService(record=server_record(
            fixture_id='synthetic-candidate'))
        control = ScriptedService(record=control_record)
        choice = choose_control_first(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'hold')
        self.assertTrue(choice['reason'].startswith('control_not_ready:'))
        self.assertEqual((control.requests, candidate.requests), (0, 0))
        self.assertEqual((control.history, candidate.history), ([], []))

    def test_control_first_candidate_failure_has_no_pair_or_retry(self):
        control = ScriptedService(record=server_record(
            fixture_id='synthetic-control'))
        candidate = ScriptedService(record=server_record(
            fixture_id='synthetic-candidate'))
        # Synthetic dispatch failure is surfaced after a valid control baseline.
        def fail_candidate(*, interrupt=False, restart_during=False):
            candidate.requests += 1
            candidate.history.append('dispatch')
            return {'status': 'held_interrupted'}
        candidate.request = fail_candidate
        choice = choose_control_first(control, candidate, MAX_COUNTER)
        self.assertEqual(choice['decision'], 'hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))


STORAGE_FIELDS = frozenset((
    'identity', 'version', 'model', 'context', 'start_generation',
    'pending_write_bytes', 'completed_storage_write_bytes',
))


def storage_observation(*, pending_write_bytes=0, completed_storage_write_bytes=0,
                        **overrides):
    """Build an independent synthetic storage observation for one instance."""
    observation = {
        'identity': ScriptedService.EXPECTED['identity'],
        'version': ScriptedService.EXPECTED['version'],
        'model': ScriptedService.EXPECTED['model'],
        'context': ScriptedService.EXPECTED['context'],
        'start_generation': ScriptedService.EXPECTED['start_generation'],
        'pending_write_bytes': pending_write_bytes,
        'completed_storage_write_bytes': completed_storage_write_bytes,
    }
    observation.update(overrides)
    return observation


def _valid_storage_count(value):
    return value is None or (type(value) is int and 0 <= value <= MAX_COUNTER)


def assess_storage_closeout(service, observation, *, prior_completed_write_bytes=None,
                            record=ScriptedService.MISSING):
    """Evaluate synthetic post-interrupt closeout without retrying or promoting.

    Operator idle status, independent storage write clearance, and the existing
    resource comparison are reported separately. Unknown (None) readings are
    preserved, malformed counts are rejected, and completed-byte deltas never
    substitute for an explicit zero pending write count on the original instance.
    """
    operator_idle = service.operator_recheck()
    closeout_record = service.completion_record if record is ScriptedService.MISSING else record
    resource_status = 'ready'
    resource_reason = None
    try:
        resource_check = compare(closeout_record, service.operator_limits)
    except Invalid:
        resource_status = 'invalid'
        resource_reason = 'server_evidence_invalid'
    else:
        if resource_check['status'] != 'ready':
            resource_status = 'hold'
            resource_reason = resource_check['hold_reasons'][0]
        elif resource_check['fixture_id'] != service.record['fixture_id']:
            resource_status = 'hold'
            resource_reason = 'fixture_id_mismatch'

    def result(reason, *, storage_cleared=False, pending=None, completed=None, delta=None):
        return {
            'operator_idle': operator_idle,
            'storage_cleared': storage_cleared,
            'pending_write_bytes': pending,
            'completed_storage_write_bytes': completed,
            'completed_write_delta': delta,
            'resource_status': resource_status,
            'resource_reason': resource_reason,
            'decision': 'hold',
            'reason': reason,
            'retry': False,
            'promoted': False,
            'paired_result': None,
            'requests': service.requests,
        }

    if observation is None:
        return result('missing_storage_evidence')
    if (type(observation) is not dict or
            any(type(key) is not str for key in observation) or
            observation.keys() != STORAGE_FIELDS):
        return result('invalid_storage_observation')

    for field in ('identity', 'version', 'model', 'context'):
        if type(observation[field]) is not str:
            return result('invalid_storage_observation')
    if type(observation['start_generation']) is not int or observation['start_generation'] < 0:
        return result('invalid_storage_observation')

    pending = observation['pending_write_bytes']
    completed = observation['completed_storage_write_bytes']
    if (not _valid_storage_count(pending) or
            not _valid_storage_count(completed) or
            not _valid_storage_count(prior_completed_write_bytes)):
        return result('invalid_storage_count')

    delta = (None if prior_completed_write_bytes is None or completed is None
             else completed - prior_completed_write_bytes)

    binding_matches = all(
        observation[field] == ScriptedService.EXPECTED[field]
        for field in ('identity', 'version', 'model', 'context', 'start_generation')
    )
    if service.original_lost or not binding_matches:
        return result('replacement_instance', pending=pending,
                      completed=completed, delta=delta)
    if pending is None:
        return result('missing_pending_write_bytes', pending=None,
                      completed=completed, delta=delta)
    if pending > 0:
        return result('pending_writes_outstanding', pending=pending,
                      completed=completed, delta=delta)
    if completed is None:
        return result('missing_completed_storage_write_bytes', pending=0,
                      completed=None, delta=None)
    if resource_status != 'ready':
        return result(f'resource_check_failed:{resource_reason}', pending=0,
                      completed=completed, delta=delta)
    if not operator_idle:
        return result('operator_not_idle', pending=0,
                      completed=completed, delta=delta)
    return result('storage_cleared_no_retry', storage_cleared=True, pending=0,
                  completed=completed, delta=delta)


class StorageCloseoutTests(unittest.TestCase):
    """Scripted closeout when an interrupted slot returns idle with writes pending."""

    @staticmethod
    def _interrupted_service(fixture_id='synthetic-control'):
        service = ScriptedService(
            record=server_record(memory=1_000_000_000, fixture_id=fixture_id),
            operator_observation=dict(ScriptedService.EXPECTED),
        )
        return service

    def test_idle_slot_and_flat_completed_bytes_do_not_clear_pending_writes(self):
        service = self._interrupted_service()
        result = service.request(interrupt=True)
        self.assertEqual(result, {'status': 'held_interrupted'})
        self.assertFalse(service.state['idle'])

        # Operator observes the request slot returned to idle while storage
        # still reports positive pending write bytes and a flat completed count.
        first = assess_storage_closeout(
            service,
            storage_observation(pending_write_bytes=512,
                                completed_storage_write_bytes=4096),
            prior_completed_write_bytes=4096,
        )
        self.assertTrue(first['operator_idle'])
        self.assertFalse(first['storage_cleared'])
        self.assertEqual(first['reason'], 'pending_writes_outstanding')
        self.assertEqual(first['pending_write_bytes'], 512)
        self.assertEqual(first['completed_storage_write_bytes'], 4096)
        self.assertEqual(first['completed_write_delta'], 0)
        self.assertEqual(first['resource_status'], 'ready')
        self.assertEqual(first['decision'], 'hold')
        self.assertFalse(first['retry'])
        self.assertFalse(first['promoted'])
        self.assertIsNone(first['paired_result'])
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_progress_to_explicit_zero_clears_storage_without_retry_or_promotion(self):
        service = self._interrupted_service()
        self.assertEqual(service.request(interrupt=True), {'status': 'held_interrupted'})

        still_pending = assess_storage_closeout(
            service,
            storage_observation(pending_write_bytes=256,
                                completed_storage_write_bytes=4352),
            prior_completed_write_bytes=4096,
        )
        self.assertTrue(still_pending['operator_idle'])
        self.assertFalse(still_pending['storage_cleared'])
        self.assertEqual(still_pending['reason'], 'pending_writes_outstanding')
        self.assertEqual(still_pending['completed_write_delta'], 256)

        drained = assess_storage_closeout(
            service,
            storage_observation(pending_write_bytes=0,
                                completed_storage_write_bytes=4608),
            prior_completed_write_bytes=4352,
        )
        self.assertTrue(drained['operator_idle'])
        self.assertTrue(drained['storage_cleared'])
        self.assertEqual(drained['reason'], 'storage_cleared_no_retry')
        self.assertEqual(drained['pending_write_bytes'], 0)
        self.assertEqual(drained['completed_storage_write_bytes'], 4608)
        self.assertEqual(drained['completed_write_delta'], 256)
        self.assertEqual(drained['resource_status'], 'ready')
        self.assertIsNone(drained['resource_reason'])
        self.assertEqual(drained['decision'], 'hold')
        self.assertFalse(drained['retry'])
        self.assertFalse(drained['promoted'])
        self.assertIsNone(drained['paired_result'])
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_missing_storage_evidence_preserves_unknowns_and_holds(self):
        cases = (
            ('missing_observation', None, 'missing_storage_evidence', None, None, None),
            ('unknown_pending',
             storage_observation(pending_write_bytes=None,
                                 completed_storage_write_bytes=4096),
             'missing_pending_write_bytes', None, 4096, 0),
            ('unknown_completed',
             storage_observation(pending_write_bytes=0,
                                 completed_storage_write_bytes=None),
             'missing_completed_storage_write_bytes', 0, None, None),
        )
        for label, observation, reason, pending, completed, delta in cases:
            with self.subTest(case=label):
                service = self._interrupted_service()
                self.assertEqual(service.request(interrupt=True),
                                 {'status': 'held_interrupted'})
                closeout = assess_storage_closeout(
                    service, observation, prior_completed_write_bytes=4096)
                self.assertTrue(closeout['operator_idle'])
                self.assertFalse(closeout['storage_cleared'])
                self.assertEqual(closeout['reason'], reason)
                self.assertIs(closeout['pending_write_bytes'], pending)
                self.assertEqual(closeout['completed_storage_write_bytes'], completed)
                self.assertEqual(closeout['completed_write_delta'], delta)
                self.assertEqual(closeout['decision'], 'hold')
                self.assertFalse(closeout['retry'])
                self.assertFalse(closeout['promoted'])
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_malformed_storage_counts_and_observations_are_rejected(self):
        equal_key = storage_observation()
        equal_key[EqualString('pending_write_bytes')] = equal_key.pop('pending_write_bytes')
        bad_observations = (
            ('not_dict', 'pending=0', 'invalid_storage_observation'),
            ('extra_field', dict(storage_observation(), extra=1),
             'invalid_storage_observation'),
            ('missing_field', {k: v for k, v in storage_observation().items()
                               if k != 'pending_write_bytes'},
             'invalid_storage_observation'),
            ('equal_string_key', equal_key, 'invalid_storage_observation'),
            ('bool_generation', storage_observation(start_generation=True),
             'invalid_storage_observation'),
            ('bool_pending', storage_observation(pending_write_bytes=False),
             'invalid_storage_count'),
            ('float_pending', storage_observation(pending_write_bytes=0.0),
             'invalid_storage_count'),
            ('str_pending', storage_observation(pending_write_bytes='0'),
             'invalid_storage_count'),
            ('negative_pending', storage_observation(pending_write_bytes=-1),
             'invalid_storage_count'),
            ('overflow_pending', storage_observation(pending_write_bytes=MAX_COUNTER + 1),
             'invalid_storage_count'),
            ('bool_completed', storage_observation(completed_storage_write_bytes=True),
             'invalid_storage_count'),
            ('negative_completed', storage_observation(completed_storage_write_bytes=-5),
             'invalid_storage_count'),
            ('overflow_completed',
             storage_observation(completed_storage_write_bytes=MAX_COUNTER + 1),
             'invalid_storage_count'),
        )
        for label, observation, expected_reason in bad_observations:
            with self.subTest(case=label):
                service = self._interrupted_service()
                self.assertEqual(service.request(interrupt=True),
                                 {'status': 'held_interrupted'})
                closeout = assess_storage_closeout(service, observation)
                self.assertTrue(closeout['operator_idle'])
                self.assertFalse(closeout['storage_cleared'])
                self.assertEqual(closeout['reason'], expected_reason)
                self.assertEqual(closeout['decision'], 'hold')
                self.assertFalse(closeout['retry'])
                self.assertFalse(closeout['promoted'])
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))

        service = self._interrupted_service()
        self.assertEqual(service.request(interrupt=True), {'status': 'held_interrupted'})
        bad_prior = assess_storage_closeout(
            service, storage_observation(pending_write_bytes=0),
            prior_completed_write_bytes=True)
        self.assertFalse(bad_prior['storage_cleared'])
        self.assertEqual(bad_prior['reason'], 'invalid_storage_count')
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_zero_pending_with_failed_resource_check_stays_held(self):
        low_headroom = server_record(
            memory=1_000_000_000, fixture_id='synthetic-control')
        low_headroom['steady_state']['available_headroom_bytes'] = 999_999_999
        throttled = server_record(memory=1_000_000_000, fixture_id='synthetic-control')
        throttled['steady_state']['throttling'] = True
        wrong_fixture = server_record(
            memory=1_000_000_000, fixture_id='synthetic-candidate')
        cases = (
            ('missing_record', None, 'hold', 'server_record_missing'),
            ('low_headroom', low_headroom, 'hold',
             'insufficient_steady_state_available_headroom_bytes'),
            ('throttled', throttled, 'hold', 'steady_state_throttled'),
            ('fixture_mismatch', wrong_fixture, 'hold', 'fixture_id_mismatch'),
            ('invalid_record', {'schema': 'wrong'}, 'invalid', 'server_evidence_invalid'),
        )
        for label, bad_record, expected_status, expected_reason in cases:
            with self.subTest(case=label):
                service = self._interrupted_service()
                self.assertEqual(service.request(interrupt=True),
                                 {'status': 'held_interrupted'})
                closeout = assess_storage_closeout(
                    service,
                    storage_observation(pending_write_bytes=0,
                                        completed_storage_write_bytes=4096),
                    record=bad_record,
                )
                self.assertTrue(closeout['operator_idle'])
                self.assertFalse(closeout['storage_cleared'])
                self.assertEqual(closeout['pending_write_bytes'], 0)
                self.assertEqual(closeout['resource_status'], expected_status)
                self.assertEqual(closeout['resource_reason'], expected_reason)
                self.assertEqual(closeout['reason'],
                                 f'resource_check_failed:{expected_reason}')
                self.assertEqual(closeout['decision'], 'hold')
                self.assertFalse(closeout['retry'])
                self.assertFalse(closeout['promoted'])
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_replacement_instance_reporting_zero_cannot_clear_original(self):
        replacements = (
            ('new_generation', storage_observation(start_generation=2)),
            ('other_identity', storage_observation(identity='other-service')),
            ('other_version', storage_observation(version='v2')),
            ('other_model', storage_observation(model='model-b')),
            ('other_context', storage_observation(context='ctx-b')),
        )
        for label, observation in replacements:
            with self.subTest(case=label):
                service = self._interrupted_service()
                self.assertEqual(service.request(interrupt=True),
                                 {'status': 'held_interrupted'})
                closeout = assess_storage_closeout(service, observation)
                self.assertTrue(closeout['operator_idle'])
                self.assertFalse(closeout['storage_cleared'])
                self.assertEqual(closeout['reason'], 'replacement_instance')
                self.assertEqual(closeout['pending_write_bytes'], 0)
                self.assertEqual(closeout['decision'], 'hold')
                self.assertFalse(closeout['retry'])
                self.assertFalse(closeout['promoted'])
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))

        restarted = self._interrupted_service()
        self.assertEqual(restarted.request(interrupt=True, restart_during=True),
                         {'status': 'held_interrupted'})
        closeout = assess_storage_closeout(
            restarted, storage_observation(pending_write_bytes=0))
        self.assertFalse(closeout['operator_idle'])
        self.assertFalse(closeout['storage_cleared'])
        self.assertEqual(closeout['reason'], 'replacement_instance')
        self.assertEqual((restarted.requests, restarted.history), (1, ['dispatch']))

    def test_interrupted_control_and_candidate_closeout_never_retry_or_promote(self):
        # Interrupted control stops before dispatching candidate.
        control = self._interrupted_service('synthetic-control')
        candidate = self._interrupted_service('synthetic-candidate')
        choice = choose_baseline_only(
            control, candidate, 20_000_000_000, control_interrupt=True)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:held_interrupted')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        control_pending = assess_storage_closeout(
            control,
            storage_observation(pending_write_bytes=1024,
                                completed_storage_write_bytes=2048),
            prior_completed_write_bytes=2048,
        )
        self.assertTrue(control_pending['operator_idle'])
        self.assertFalse(control_pending['storage_cleared'])
        self.assertEqual(control_pending['reason'], 'pending_writes_outstanding')

        control_clean = assess_storage_closeout(
            control,
            storage_observation(pending_write_bytes=0,
                                completed_storage_write_bytes=3072),
            prior_completed_write_bytes=2048,
        )
        self.assertTrue(control_clean['operator_idle'])
        self.assertTrue(control_clean['storage_cleared'])
        self.assertEqual(control_clean['decision'], 'hold')
        self.assertFalse(control_clean['retry'])
        self.assertFalse(control_clean['promoted'])
        self.assertIsNone(control_clean['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # Interrupted candidate after a completed control keeps control in history
        # and prevents retry or paired promotion even after a clean closeout recheck.
        control = self._interrupted_service('synthetic-control')
        candidate = self._interrupted_service('synthetic-candidate')
        choice = choose_baseline_only(
            control, candidate, 20_000_000_000, candidate_interrupt=True)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'candidate_request_held:held_interrupted')
        self.assertEqual(choice['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'held_interrupted'}),
        ])
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))

        candidate_pending = assess_storage_closeout(
            candidate,
            storage_observation(pending_write_bytes=512,
                                completed_storage_write_bytes=8192),
            prior_completed_write_bytes=8192,
        )
        self.assertTrue(candidate_pending['operator_idle'])
        self.assertFalse(candidate_pending['storage_cleared'])
        self.assertEqual(candidate_pending['reason'], 'pending_writes_outstanding')

        candidate_clean = assess_storage_closeout(
            candidate,
            storage_observation(pending_write_bytes=0,
                                completed_storage_write_bytes=8704),
            prior_completed_write_bytes=8192,
        )
        self.assertTrue(candidate_clean['operator_idle'])
        self.assertTrue(candidate_clean['storage_cleared'])
        self.assertEqual(candidate_clean['decision'], 'hold')
        self.assertFalse(candidate_clean['retry'])
        self.assertFalse(candidate_clean['promoted'])
        self.assertIsNone(candidate_clean['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 1))
        self.assertEqual((control.history, candidate.history), (['dispatch'], ['dispatch']))
        self.assertNotIn('promote', choice['history'])


if __name__ == '__main__':
    unittest.main()
