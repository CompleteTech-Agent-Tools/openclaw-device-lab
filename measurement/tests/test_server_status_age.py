"""In-memory observation-age tests around ScriptedService; no host clocks or sockets.

These test-only helpers attach synthetic observation ticks and an explicit
operator freshness bound on a single clock domain. They keep observation age
separate from ScriptedService's request deadline and identity checks, and make
no performance claims.
"""

import unittest

from measurement.tests.test_server_recovery import (
    EqualString,
    ScriptedService,
    observation_matches,
)


CLOCK_DOMAIN = 'synthetic-clock'
SAMPLE_FIELDS = frozenset(('observation', 'observed_tick', 'clock_domain'))


def make_sample(observation=ScriptedService.MISSING, *, observed_tick=10,
                clock_domain=CLOCK_DOMAIN):
    """Build a synthetic observation sample with an explicit tick and clock."""
    if observation is ScriptedService.MISSING:
        obs = dict(ScriptedService.EXPECTED)
    elif type(observation) is dict:
        obs = dict(observation)
    else:
        obs = observation
    return {
        'observation': obs,
        'observed_tick': observed_tick,
        'clock_domain': clock_domain,
    }


def _detach_sample(sample):
    if type(sample) is not dict:
        return sample
    copy = dict(sample)
    if type(copy.get('observation')) is dict:
        copy['observation'] = dict(copy['observation'])
    return copy


def check_sample_freshness(sample, *, now_tick, max_age, clock_domain=CLOCK_DOMAIN,
                           not_before_tick=None,
                           not_before_reason='observation_before_event'):
    """Return None when sample is valid and fresh on clock_domain, else a reason."""
    if type(max_age) is not int or max_age < 0:
        return 'invalid_max_age'
    if type(clock_domain) is not str or not clock_domain:
        return 'unknown_clock_domain'
    if type(now_tick) is not int or now_tick < 0:
        return 'invalid_clock_tick'
    if sample is None:
        return 'missing_observation_sample'
    if type(sample) is not dict or any(type(key) is not str for key in sample):
        return 'invalid_observation_sample'
    if sample.keys() != SAMPLE_FIELDS:
        return 'invalid_observation_sample'
    sample_clock = sample['clock_domain']
    if type(sample_clock) is not str or not sample_clock:
        return 'unknown_clock_domain'
    if sample_clock != clock_domain:
        return 'clock_domain_mismatch'
    observed_tick = sample['observed_tick']
    if type(observed_tick) is not int or observed_tick < 0:
        return 'invalid_observation_tick'
    if observed_tick > now_tick:
        return 'future_observation'
    if not_before_tick is not None and observed_tick < not_before_tick:
        return not_before_reason
    if now_tick - observed_tick > max_age:
        return 'stale_observation'
    return None


class AgeCheckedService:
    """Test-only wrapper adding synthetic observation-age checks to ScriptedService."""

    def __init__(self, service=None, *, max_age=10, clock_domain=CLOCK_DOMAIN,
                 preflight_sample=ScriptedService.MISSING,
                 completion_sample=ScriptedService.MISSING,
                 operator_sample=ScriptedService.MISSING):
        self.service = ScriptedService() if service is None else service
        self.max_age = max_age
        self.clock_domain = clock_domain
        self.preflight_sample = (make_sample() if preflight_sample is ScriptedService.MISSING
                                 else _detach_sample(preflight_sample))
        self.completion_sample = (make_sample() if completion_sample is ScriptedService.MISSING
                                  else _detach_sample(completion_sample))
        self.operator_sample = (make_sample() if operator_sample is ScriptedService.MISSING
                                else _detach_sample(operator_sample))
        self.preflight_initially_fresh = False
        self.last_hold_tick = None
        self.original_result = None
        self.last_recheck_reason = None
        self.promoted = False

    def request(self, *, preflight_tick=10, dispatch_tick=None, completion_tick=None,
                interrupt=False, interrupt_tick=None,
                restart_during=False, change_during=None):
        """Gate one ScriptedService request on observation age, separately from deadline."""
        if dispatch_tick is None:
            dispatch_tick = preflight_tick
        if completion_tick is None:
            completion_tick = dispatch_tick
        if interrupt_tick is None:
            interrupt_tick = dispatch_tick

        sample = _detach_sample(self.preflight_sample)
        reason = check_sample_freshness(
            sample, now_tick=preflight_tick, max_age=self.max_age,
            clock_domain=self.clock_domain)
        if reason is not None:
            self.preflight_initially_fresh = False
            return {'status': 'hold', 'reason': reason, 'promoted': False}
        self.preflight_initially_fresh = True

        # Re-check the same preflight sample at dispatch if time elapsed.
        if type(dispatch_tick) is not int or dispatch_tick < preflight_tick:
            return {'status': 'hold', 'reason': 'invalid_clock_tick', 'promoted': False}
        if dispatch_tick != preflight_tick:
            reason = check_sample_freshness(
                sample, now_tick=dispatch_tick, max_age=self.max_age,
                clock_domain=self.clock_domain)
            if reason is not None:
                return {'status': 'hold', 'reason': reason, 'promoted': False}

        if interrupt:
            if type(interrupt_tick) is not int or interrupt_tick < dispatch_tick:
                return {'status': 'hold', 'reason': 'invalid_clock_tick', 'promoted': False}
        elif type(completion_tick) is not int or completion_tick < dispatch_tick:
            return {'status': 'hold', 'reason': 'invalid_clock_tick', 'promoted': False}

        self.service.observations['preflight'] = sample['observation']
        comp_sample = _detach_sample(self.completion_sample)
        if type(comp_sample) is dict and 'observation' in comp_sample:
            self.service.observations['completion'] = comp_sample['observation']
        else:
            self.service.observations['completion'] = comp_sample

        raw = self.service.request(
            interrupt=interrupt,
            restart_during=restart_during,
            change_during=change_during,
        )
        if raw['status'] == 'hold':
            return {**raw, 'promoted': False}

        if interrupt:
            self.last_hold_tick = interrupt_tick
            self.original_result = {'status': 'held_interrupted', 'promoted': False}
            return dict(self.original_result)

        if raw['status'] != 'complete':
            self.last_hold_tick = completion_tick
            self.original_result = {**raw, 'promoted': False}
            return dict(self.original_result)

        comp_reason = check_sample_freshness(
            comp_sample, now_tick=completion_tick, max_age=self.max_age,
            clock_domain=self.clock_domain,
            not_before_tick=dispatch_tick,
            not_before_reason='observation_before_dispatch')
        if comp_reason is not None:
            self.last_hold_tick = completion_tick
            self.original_result = {
                'status': 'held_completion_status_age',
                'reason': comp_reason,
                'promoted': False,
            }
            return dict(self.original_result)

        self.original_result = {'status': 'complete', 'promoted': False}
        return dict(self.original_result)

    def operator_recheck(self, *, now_tick):
        """Confirm recovery using a fresh operator sample without changing original result."""
        sample = _detach_sample(self.operator_sample)
        reason = check_sample_freshness(
            sample, now_tick=now_tick, max_age=self.max_age,
            clock_domain=self.clock_domain,
            not_before_tick=self.last_hold_tick,
            not_before_reason='observation_before_interruption')
        if reason is not None:
            self.last_recheck_reason = reason
            return False
        self.service.observations['operator'] = sample['observation']
        if not self.service.operator_recheck():
            self.last_recheck_reason = 'state_mismatch'
            return False
        self.last_recheck_reason = None
        return True


class ServerStatusAgeTests(unittest.TestCase):
    def test_delayed_status_from_correct_start_generation_holds_before_dispatch(self):
        # Matching identity/generation and generous deadline cannot excuse a stale sample.
        delayed = make_sample(observed_tick=10)
        service = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper = AgeCheckedService(service, max_age=10, preflight_sample=delayed)

        result = wrapper.request(preflight_tick=25)

        self.assertEqual(result, {'status': 'hold', 'reason': 'stale_observation', 'promoted': False})
        self.assertTrue(observation_matches(delayed['observation'], ScriptedService.EXPECTED))
        self.assertEqual(delayed['observation']['start_generation'], 1)
        self.assertEqual(service.requests, 0)
        self.assertEqual(service.history, [])
        self.assertFalse(wrapper.promoted)

    def test_initially_fresh_idle_sample_that_expires_before_dispatch_does_not_dispatch(self):
        sample = make_sample(observed_tick=10)
        service = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper = AgeCheckedService(service, max_age=10, preflight_sample=sample)

        # Fresh at preflight tick 15 (age 5 <= 10), stale at dispatch tick 21 (age 11 > 10).
        self.assertIsNone(check_sample_freshness(sample, now_tick=15, max_age=10))
        result = wrapper.request(preflight_tick=15, dispatch_tick=21)

        self.assertTrue(wrapper.preflight_initially_fresh)
        self.assertEqual(result, {'status': 'hold', 'reason': 'stale_observation', 'promoted': False})
        self.assertEqual(service.requests, 0)
        self.assertEqual(service.history, [])
        self.assertFalse(wrapper.promoted)

    def test_completion_sample_taken_before_request_holds_with_single_dispatch(self):
        preflight = make_sample(observed_tick=10)
        # Observed before dispatch_tick=12, even though age 15-11=4 <= max_age=10.
        stale_completion = make_sample(observed_tick=11)
        service = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper = AgeCheckedService(
            service, max_age=10,
            preflight_sample=preflight,
            completion_sample=stale_completion,
        )

        result = wrapper.request(preflight_tick=10, dispatch_tick=12, completion_tick=15)

        self.assertEqual(result, {
            'status': 'held_completion_status_age',
            'reason': 'observation_before_dispatch',
            'promoted': False,
        })
        self.assertEqual(service.requests, 1)
        self.assertEqual(service.history, ['dispatch'])
        self.assertFalse(wrapper.promoted)

    def test_operator_idle_sample_taken_before_interruption_rejected_then_fresh_confirms(self):
        preflight = make_sample(observed_tick=10)
        before_interrupt = make_sample(observed_tick=14)
        service = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper = AgeCheckedService(
            service, max_age=10,
            preflight_sample=preflight,
            operator_sample=before_interrupt,
        )

        attempt = wrapper.request(
            preflight_tick=10, dispatch_tick=10, interrupt=True, interrupt_tick=15)
        self.assertEqual(attempt, {'status': 'held_interrupted', 'promoted': False})
        self.assertEqual(service.requests, 1)

        # Delivered at tick 20 (age 6 <= 10), but observed before interruption at tick 15.
        self.assertFalse(wrapper.operator_recheck(now_tick=20))
        self.assertEqual(wrapper.last_recheck_reason, 'observation_before_interruption')
        self.assertEqual(wrapper.original_result, {'status': 'held_interrupted', 'promoted': False})
        self.assertEqual(service.requests, 1)
        self.assertFalse(wrapper.promoted)

        # A fresh matching idle observation taken after interruption confirms recovery.
        wrapper.operator_sample = make_sample(observed_tick=20)
        self.assertTrue(wrapper.operator_recheck(now_tick=22))
        self.assertIsNone(wrapper.last_recheck_reason)
        # Recovery confirmation leaves original held result, dispatch count, and promotion intact.
        self.assertEqual(wrapper.original_result, {'status': 'held_interrupted', 'promoted': False})
        self.assertEqual(attempt, {'status': 'held_interrupted', 'promoted': False})
        self.assertEqual(service.requests, 1)
        self.assertFalse(wrapper.promoted)

    def test_exact_age_limits_at_preflight_completion_and_operator_recheck(self):
        # max_age = 10: age 10 allowed, age 11 rejected.
        service_ok = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper_ok = AgeCheckedService(
            service_ok, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            completion_sample=make_sample(observed_tick=20),
        )
        ok = wrapper_ok.request(preflight_tick=20, dispatch_tick=20, completion_tick=30)
        self.assertEqual(ok, {'status': 'complete', 'promoted': False})
        self.assertEqual(service_ok.requests, 1)

        service_stale = ScriptedService(deadline=1000, ticks=(10, 20, 30, 40))
        wrapper_stale = AgeCheckedService(
            service_stale, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
        )
        stale = wrapper_stale.request(preflight_tick=21)
        self.assertEqual(stale, {'status': 'hold', 'reason': 'stale_observation', 'promoted': False})
        self.assertEqual(service_stale.requests, 0)

        # max_age = 0: same-tick observation allowed, 1-tick-old rejected.
        zero_ok = ScriptedService(deadline=1000, ticks=(10, 20))
        wrapper_zero_ok = AgeCheckedService(
            zero_ok, max_age=0,
            preflight_sample=make_sample(observed_tick=10),
            completion_sample=make_sample(observed_tick=10),
        )
        self.assertEqual(wrapper_zero_ok.request(preflight_tick=10, dispatch_tick=10, completion_tick=10),
                         {'status': 'complete', 'promoted': False})
        self.assertEqual(zero_ok.requests, 1)

        zero_stale = ScriptedService(deadline=1000, ticks=(10, 20))
        wrapper_zero_stale = AgeCheckedService(
            zero_stale, max_age=0,
            preflight_sample=make_sample(observed_tick=10),
        )
        self.assertEqual(wrapper_zero_stale.request(preflight_tick=11),
                         {'status': 'hold', 'reason': 'stale_observation', 'promoted': False})
        self.assertEqual(zero_stale.requests, 0)

        # Operator recheck exact boundary: observed_tick == interrupt_tick and age == max_age allowed.
        interrupted = ScriptedService(deadline=1000, ticks=(10, 20))
        wrapper_op = AgeCheckedService(
            interrupted, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            operator_sample=make_sample(observed_tick=15),
        )
        wrapper_op.request(preflight_tick=10, dispatch_tick=10, interrupt=True, interrupt_tick=15)
        self.assertTrue(wrapper_op.operator_recheck(now_tick=25))
        wrapper_op.operator_sample = make_sample(observed_tick=15)
        self.assertFalse(wrapper_op.operator_recheck(now_tick=26))
        self.assertEqual(wrapper_op.last_recheck_reason, 'stale_observation')
        self.assertEqual(interrupted.requests, 1)

    def test_future_observations_rejected_at_every_phase(self):
        # Preflight future observation: zero dispatch.
        pre_svc = ScriptedService(deadline=1000, ticks=(10, 20))
        pre_wrap = AgeCheckedService(pre_svc, max_age=10, preflight_sample=make_sample(observed_tick=11))
        self.assertEqual(pre_wrap.request(preflight_tick=10),
                         {'status': 'hold', 'reason': 'future_observation', 'promoted': False})
        self.assertEqual(pre_svc.requests, 0)

        # Completion future observation: at most one dispatch, held.
        comp_svc = ScriptedService(deadline=1000, ticks=(10, 20))
        comp_wrap = AgeCheckedService(
            comp_svc, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            completion_sample=make_sample(observed_tick=21),
        )
        self.assertEqual(comp_wrap.request(preflight_tick=10, dispatch_tick=10, completion_tick=20),
                         {'status': 'held_completion_status_age', 'reason': 'future_observation',
                          'promoted': False})
        self.assertEqual(comp_svc.requests, 1)

        # Operator future observation: rejected, original result preserved.
        op_svc = ScriptedService(deadline=1000, ticks=(10, 20))
        op_wrap = AgeCheckedService(
            op_svc, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            operator_sample=make_sample(observed_tick=26),
        )
        op_wrap.request(preflight_tick=10, dispatch_tick=10, interrupt=True, interrupt_tick=15)
        self.assertFalse(op_wrap.operator_recheck(now_tick=25))
        self.assertEqual(op_wrap.last_recheck_reason, 'future_observation')
        self.assertEqual(op_wrap.original_result, {'status': 'held_interrupted', 'promoted': False})
        self.assertEqual(op_svc.requests, 1)

    def test_unknown_and_mismatched_clock_domains_hold(self):
        for bad_clock in (None, '', 'other-clock', EqualString(CLOCK_DOMAIN), 1):
            with self.subTest(clock_domain=bad_clock):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(
                    svc, max_age=10,
                    preflight_sample=make_sample(observed_tick=10, clock_domain=bad_clock),
                )
                result = wrap.request(preflight_tick=10)
                self.assertEqual(result['status'], 'hold')
                self.assertIn(result['reason'], ('unknown_clock_domain', 'clock_domain_mismatch'))
                self.assertEqual(svc.requests, 0)
                self.assertFalse(result['promoted'])

    def test_invalid_samples_ticks_and_max_age_rejected_without_numeric_coercion(self):
        for bad_tick in (None, -1, True, False, 10.0, '10'):
            with self.subTest(observed_tick=bad_tick):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(
                    svc, max_age=10,
                    preflight_sample=make_sample(observed_tick=bad_tick),
                )
                self.assertEqual(wrap.request(preflight_tick=10),
                                 {'status': 'hold', 'reason': 'invalid_observation_tick',
                                  'promoted': False})
                self.assertEqual(svc.requests, 0)

        for bad_max_age in (None, -1, True, False, 10.0, '10'):
            with self.subTest(max_age=bad_max_age):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(svc, max_age=bad_max_age)
                self.assertEqual(wrap.request(preflight_tick=10),
                                 {'status': 'hold', 'reason': 'invalid_max_age',
                                  'promoted': False})
                self.assertEqual(svc.requests, 0)

        missing_extra = [
            None,
            {'observation': dict(ScriptedService.EXPECTED), 'observed_tick': 10},
            dict(make_sample(), extra='unexpected'),
            {EqualString('observation'): dict(ScriptedService.EXPECTED),
             'observed_tick': 10, 'clock_domain': CLOCK_DOMAIN},
        ]
        for bad_sample in missing_extra:
            with self.subTest(sample=bad_sample):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(svc, max_age=10, preflight_sample=bad_sample)
                result = wrap.request(preflight_tick=10)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(svc.requests, 0)

    def test_fresh_busy_unloaded_and_wrong_model_controls_rejected(self):
        faults = {
            'busy': dict(ScriptedService.EXPECTED, idle=False),
            'unloaded': dict(ScriptedService.EXPECTED, loaded=False),
            'wrong_model': dict(ScriptedService.EXPECTED, model='model-b'),
        }
        for name, obs in faults.items():
            with self.subTest(phase='preflight', fault=name):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(
                    svc, max_age=10,
                    preflight_sample=make_sample(obs, observed_tick=10),
                )
                self.assertEqual(wrap.request(preflight_tick=10),
                                 {'status': 'hold', 'reason': 'state_mismatch', 'promoted': False})
                self.assertEqual(svc.requests, 0)

            with self.subTest(phase='completion', fault=name):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(
                    svc, max_age=10,
                    preflight_sample=make_sample(observed_tick=10),
                    completion_sample=make_sample(obs, observed_tick=10),
                )
                self.assertEqual(wrap.request(preflight_tick=10, dispatch_tick=10, completion_tick=10),
                                 {'status': 'held_completion_state', 'promoted': False})
                self.assertEqual(svc.requests, 1)

            with self.subTest(phase='operator', fault=name):
                svc = ScriptedService(deadline=1000, ticks=(10, 20))
                wrap = AgeCheckedService(
                    svc, max_age=10,
                    preflight_sample=make_sample(observed_tick=10),
                    operator_sample=make_sample(obs, observed_tick=20),
                )
                wrap.request(preflight_tick=10, dispatch_tick=10, interrupt=True, interrupt_tick=15)
                self.assertFalse(wrap.operator_recheck(now_tick=20))
                self.assertEqual(wrap.last_recheck_reason, 'state_mismatch')
                self.assertEqual(svc.requests, 1)

    def test_freshness_remains_separate_from_deadline_and_identity_checks(self):
        # Fresh observations do not bypass ScriptedService's request deadline.
        deadline_svc = ScriptedService(deadline=15, ticks=(10, 20))
        deadline_wrap = AgeCheckedService(
            deadline_svc, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            completion_sample=make_sample(observed_tick=10),
        )
        self.assertEqual(deadline_wrap.request(preflight_tick=10, dispatch_tick=10, completion_tick=10),
                         {'status': 'held_completion_deadline', 'promoted': False})
        self.assertEqual(deadline_svc.requests, 1)

        # Fresh observations do not bypass changed start_generation on restart.
        restart_svc = ScriptedService(deadline=1000, ticks=(10, 20))
        restart_wrap = AgeCheckedService(
            restart_svc, max_age=10,
            preflight_sample=make_sample(observed_tick=10),
            completion_sample=make_sample(observed_tick=10),
        )
        self.assertEqual(restart_wrap.request(preflight_tick=10, dispatch_tick=10,
                                              completion_tick=10, restart_during=True),
                         {'status': 'held_completion_state', 'promoted': False})
        self.assertEqual(restart_svc.requests, 1)

        # Fresh operator idle sample cannot confirm recovery after original instance is lost.
        restart_wrap.operator_sample = make_sample(observed_tick=20)
        self.assertFalse(restart_wrap.operator_recheck(now_tick=20))
        self.assertEqual(restart_wrap.original_result,
                         {'status': 'held_completion_state', 'promoted': False})
        self.assertEqual(restart_svc.requests, 1)
        self.assertFalse(restart_wrap.promoted)

    def test_caller_mutation_after_construction_cannot_bypass_age_check(self):
        sample = make_sample(observed_tick=10)
        svc = ScriptedService(deadline=1000, ticks=(10, 20))
        wrap = AgeCheckedService(svc, max_age=10, preflight_sample=sample)
        sample['observed_tick'] = 25
        sample['observation']['idle'] = False

        self.assertEqual(wrap.request(preflight_tick=25),
                         {'status': 'hold', 'reason': 'stale_observation', 'promoted': False})
        self.assertEqual(svc.requests, 0)


if __name__ == '__main__':
    unittest.main()
