"""In-memory scripted service recovery cases; no service or host measurements."""

import unittest

from measurement.tests.server_record import compare


def server_record(*, memory=8_000_000_000, headroom=2_000_000_000):
    """Synthetic record used only to supply operator limits to the script."""
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': 'synthetic-candidate',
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
        self.last = None

    def now(self):
        self.last = next(self.ticks)
        return self.last


class ScriptedService:
    """Closed synthetic observation and dispatch protocol, not an upstream API."""
    EXPECTED = {'identity': 'fixture-service', 'version': 'v1', 'model': 'model-a',
                'context': 'ctx-a', 'start_generation': 1, 'loaded': True, 'idle': True}
    MISSING = object()

    def __init__(self, *, state=MISSING, memory=8_000_000_000, deadline=100,
                 ticks=(10, 20, 30, 40, 50, 60, 70, 80)):
        self.state = dict(self.EXPECTED) if state is self.MISSING else state
        self.memory = memory
        self.deadline = deadline
        self.clock = Clock(ticks)
        self.requests = 0
        self.history = []

    def observe(self):
        if self.state is None:
            return None
        return dict(self.state)

    def preflight(self):
        obs = self.observe()
        if obs is None:
            return 'missing_status'
        if any(obs.get(k) != v for k, v in self.EXPECTED.items()):
            return 'state_mismatch'
        record = compare(server_record(memory=self.memory), limits())
        if record['status'] != 'ready':
            return 'insufficient_memory'
        if self.clock.now() >= self.deadline:
            return 'deadline'
        return None

    def request(self, *, interrupt=False, restart_during=False):
        reason = self.preflight()
        if reason:
            return {'status': 'hold', 'reason': reason}
        self.requests += 1
        self.history.append('dispatch')
        if restart_during:
            self.state['start_generation'] += 1
        if interrupt:
            self.state['idle'] = False
            return {'status': 'held_interrupted'}
        if self.clock.now() >= self.deadline:
            return {'status': 'held_completion_deadline'}
        # Completion is accepted only when every expected observation still agrees.
        after = self.observe()
        if after is None or any(after.get(k) != v for k, v in self.EXPECTED.items()):
            return {'status': 'held_completion_state'}
        self.state['idle'] = True
        return {'status': 'complete'}

    def operator_observe_idle(self):
        # A separate observation can establish present idleness; it does not
        # rewrite the earlier attempt's held disposition.
        return self.state is not None and self.state.get('idle') is True


class ServerRecoveryTests(unittest.TestCase):
    def failed_preflight(self, service, expected):
        self.assertEqual(service.request()['reason'], expected)
        self.assertEqual(service.requests, 0)

    def test_idle_control_dispatches_once_and_completes(self):
        service = ScriptedService()
        self.assertEqual(service.request(), {'status': 'complete'})
        self.assertEqual(service.requests, 1)

    def test_busy_unloaded_wrong_model_and_missing_status_do_not_dispatch(self):
        for field, value in (('identity', 'other-service'), ('version', 'v2'),
                             ('model', 'model-b'), ('context', 'ctx-b'),
                             ('start_generation', 2), ('loaded', False), ('idle', False)):
            state = dict(ScriptedService.EXPECTED)
            state[field] = value
            with self.subTest(field=field):
                self.failed_preflight(ScriptedService(state=state), 'state_mismatch')
        self.failed_preflight(ScriptedService(state=None), 'missing_status')

    def test_restart_before_request_and_deadline_do_not_dispatch(self):
        state = dict(ScriptedService.EXPECTED, start_generation=2)
        self.failed_preflight(ScriptedService(state=state), 'state_mismatch')
        self.failed_preflight(ScriptedService(deadline=10), 'deadline')

    def test_restart_during_request_holds_without_retry_or_promotion(self):
        service = ScriptedService()
        result = service.request(restart_during=True)
        self.assertEqual(result['status'], 'held_completion_state')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertNotEqual(result['status'], 'complete')
        self.assertNotIn('promote', service.history)

    def test_interruption_stays_held_even_after_operator_sees_idle(self):
        service = ScriptedService()
        result = service.request(interrupt=True)
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(service.requests, 1)
        service.state['idle'] = True  # independent later operator observation
        self.assertTrue(service.operator_observe_idle())
        self.assertEqual(result['status'], 'held_interrupted')
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertNotIn('promote', service.history)

    def test_deadline_expiry_at_completion_holds_single_attempt(self):
        service = ScriptedService(deadline=15, ticks=(10, 20))
        self.assertEqual(service.request(), {'status': 'held_completion_deadline'})
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])

    def test_insufficient_memory_holds_without_dispatch(self):
        self.failed_preflight(ScriptedService(memory=10_000_000_000), 'insufficient_memory')

    def test_baseline_only_when_two_variants_cannot_fit(self):
        memory_budget = 12_000_000_000
        baseline = 7_000_000_000
        candidate = 7_000_000_000
        self.assertLessEqual(baseline, memory_budget)
        self.assertGreater(baseline + candidate, memory_budget)
        service = ScriptedService(memory=baseline)
        self.assertEqual(service.request(), {'status': 'complete'})
        self.assertEqual(service.requests, 1)


if __name__ == '__main__':
    unittest.main()
