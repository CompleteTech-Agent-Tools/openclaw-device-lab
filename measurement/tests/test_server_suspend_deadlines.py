"""In-memory suspend-aware deadline fixture tests; no waits, OS clocks, or suspend calls."""

import unittest
from unittest.mock import patch

from measurement.tests.test_server_recovery import (
    MAX_COUNTER,
    ScriptedService,
    choose_baseline_only,
    server_record,
)


REQUIRED_KEYS = frozenset({'origin', 'unit', 'active', 'suspended', 'total'})


def reading(active, suspended, *, total=None, origin='boot-1', unit='ms'):
    """Build one synthetic synchronized active/suspended duration reading."""
    return {
        'origin': origin,
        'unit': unit,
        'active': active,
        'suspended': suspended,
        'total': active + suspended if total is None else total,
    }


class SuspendAwareClock:
    """In-memory clock adapter summing synchronized active and suspended durations.

    Exposes ``now()`` and ``previous`` for ``ScriptedService``. Any missing,
    malformed, mismatched-origin, mismatched-unit, regressing, or incoherent
    reading latches invalidation so the elapsed budget cannot be reset.
    """

    def __init__(self, readings, *, origin='boot-1', unit='ms'):
        if type(origin) is not str or not origin:
            raise ValueError('origin must be a non-empty str')
        if type(unit) is not str or not unit:
            raise ValueError('unit must be a non-empty str')
        self.origin = origin
        self.unit = unit
        self._readings = iter(readings)
        self.previous = None
        self.previous_active = None
        self.previous_suspended = None
        self.invalidated = False
        self.history = []

    def _fail(self):
        self.invalidated = True
        return None

    def now(self):
        if self.invalidated:
            return None
        try:
            sample = next(self._readings)
        except (StopIteration, TypeError):
            return self._fail()
        if type(sample) is not dict:
            return self._fail()
        if any(type(key) is not str for key in sample):
            return self._fail()
        if sample.keys() != REQUIRED_KEYS:
            return self._fail()
        if type(sample['origin']) is not str or sample['origin'] != self.origin:
            return self._fail()
        if type(sample['unit']) is not str or sample['unit'] != self.unit:
            return self._fail()

        active = sample['active']
        suspended = sample['suspended']
        total = sample['total']
        for value in (active, suspended, total):
            if type(value) is not int or not 0 <= value <= MAX_COUNTER:
                return self._fail()
        if active + suspended != total:
            return self._fail()

        if self.previous is not None:
            if (active < self.previous_active or
                    suspended < self.previous_suspended or
                    total < self.previous):
                return self._fail()

        self.previous_active = active
        self.previous_suspended = suspended
        self.previous = total
        self.history.append((active, suspended, total))
        return total


def make_service(readings, *, deadline=100, origin='boot-1', unit='ms', **kwargs):
    """Attach a SuspendAwareClock to a fresh ScriptedService instance."""
    service = ScriptedService(deadline=deadline, **kwargs)
    service.clock = SuspendAwareClock(readings, origin=origin, unit=unit)
    return service


class ServerSuspendDeadlineTests(unittest.TestCase):
    """Deadlines include synthetic suspended time without OS clocks or waits."""

    def test_active_ticks_look_timely_while_pause_reaches_or_exceeds_deadline(self):
        cases = (
            ('exact_deadline', (reading(10, 0), reading(20, 80)), 100),
            ('exceeds_deadline', (reading(10, 0), reading(25, 90)), 115),
        )
        for label, samples, expected_total in cases:
            with self.subTest(case=label):
                service = make_service(samples, deadline=100)
                self.assertEqual(service.request(), {'status': 'held_completion_deadline'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertLess(max(a for a, _, _ in service.clock.history), service.deadline)
                self.assertEqual(service.clock.previous, expected_total)
                self.assertGreaterEqual(service.clock.previous, service.deadline)

    def test_prior_accumulated_sleep_counts_against_deadline(self):
        # Prior sleep already exhausted the deadline before preflight.
        expired = make_service((reading(10, 90),), deadline=100)
        self.assertEqual(expired.request(), {'status': 'hold', 'reason': 'deadline'})
        self.assertEqual((expired.requests, expired.history), (0, []))
        self.assertLess(expired.clock.previous_active, expired.deadline)
        self.assertEqual(expired.clock.previous, 100)

        # Prior sleep within budget allows completion when total stays below deadline.
        timely = make_service((reading(10, 70), reading(20, 70)), deadline=100)
        self.assertEqual(timely.request(), {'status': 'complete'})
        self.assertEqual((timely.requests, timely.history), (1, ['dispatch']))
        self.assertEqual(timely.clock.previous, 90)

        # Prior sleep plus a small active increment and extra sleep reaches deadline.
        tight = make_service((reading(10, 70), reading(25, 75)), deadline=100)
        self.assertEqual(tight.request(), {'status': 'held_completion_deadline'})
        self.assertEqual((tight.requests, tight.history), (1, ['dispatch']))
        self.assertLess(tight.clock.previous_active, tight.deadline)
        self.assertEqual(tight.clock.previous, 100)

    def test_pause_before_dispatch_holds_without_dispatching(self):
        # First preflight is timely; a pause before dispatch pushes total to deadline.
        service = make_service((reading(10, 0), reading(15, 85)), deadline=100)
        self.assertIsNone(service.preflight())
        self.assertEqual(service.request(), {'status': 'hold', 'reason': 'deadline'})
        self.assertEqual((service.requests, service.history), (0, []))
        self.assertLess(service.clock.previous_active, service.deadline)
        self.assertEqual(service.clock.previous, 100)

    def test_pause_during_request_holds_single_attempt(self):
        service = make_service((reading(10, 0), reading(18, 92)), deadline=100)
        self.assertEqual(service.request(), {'status': 'held_completion_deadline'})
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))
        self.assertEqual(service.clock.history, [(10, 0, 10), (18, 92, 110)])

    def test_several_short_pauses_accumulate_across_deadline(self):
        control = make_service(
            (reading(10, 20), reading(20, 45), reading(30, 70)),
            deadline=100,
        )
        candidate = make_service(
            (reading(5, 10), reading(10, 20)),
            deadline=100,
            record=server_record(fixture_id='synthetic-candidate'),
        )
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:held_completion_deadline')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))
        self.assertEqual(control.clock.history, [(10, 20, 30), (20, 45, 65), (30, 70, 100)])
        self.assertLess(max(a for a, _, _ in control.clock.history), control.deadline)

    def test_unchanged_counters_are_valid_and_respect_deadline(self):
        timely = make_service((reading(10, 30), reading(10, 30)), deadline=100)
        self.assertEqual(timely.request(), {'status': 'complete'})
        self.assertEqual((timely.requests, timely.history), (1, ['dispatch']))
        self.assertEqual(timely.clock.history, [(10, 30, 40), (10, 30, 40)])

        at_deadline = make_service((reading(10, 90), reading(10, 90)), deadline=100)
        self.assertEqual(at_deadline.request(), {'status': 'hold', 'reason': 'deadline'})
        self.assertEqual((at_deadline.requests, at_deadline.history), (0, []))

        control = make_service(
            (reading(10, 30), reading(10, 30), reading(10, 30)),
            deadline=100,
        )
        candidate = make_service(
            (reading(5, 10), reading(5, 10), reading(5, 10)),
            deadline=100,
            record=server_record(fixture_id='synthetic-candidate'),
        )
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'paired')
        self.assertIsNone(choice['reason'])
        self.assertEqual(choice['paired_result'], ('complete', 'complete'))
        self.assertEqual((control.requests, candidate.requests), (1, 1))

    def test_constructor_requires_non_empty_origin_and_unit_strings(self):
        for origin in ('', None, 1, True):
            with self.subTest(origin=origin):
                with self.assertRaises(ValueError):
                    SuspendAwareClock((), origin=origin)
        for unit in ('', None, 1, True):
            with self.subTest(unit=unit):
                with self.assertRaises(ValueError):
                    SuspendAwareClock((), unit=unit)

    def test_mismatched_origin_or_unit_holds_without_retry(self):
        bad_origins = ('boot-2', '', None, 1)
        for origin in bad_origins:
            with self.subTest(phase='preflight', origin=origin):
                service = make_service((reading(10, 0, origin=origin), reading(0, 0)))
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 0)

            with self.subTest(phase='completion', origin=origin):
                service = make_service(
                    (reading(10, 0), reading(20, 0, origin=origin), reading(0, 0)))
                self.assertEqual(service.request(), {'status': 'held_completion_timing'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 1)

        bad_units = ('ns', 'us', 's', '', None, 1)
        for unit in bad_units:
            with self.subTest(phase='preflight', unit=unit):
                service = make_service((reading(10, 0, unit=unit), reading(0, 0)))
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 0)

            with self.subTest(phase='completion', unit=unit):
                service = make_service(
                    (reading(10, 0), reading(20, 0, unit=unit), reading(0, 0)))
                self.assertEqual(service.request(), {'status': 'held_completion_timing'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 1)

    def test_missing_or_malformed_readings_hold_without_resetting_budget(self):
        exhausted = make_service((), deadline=100)
        self.assertEqual(exhausted.request(), {'status': 'hold', 'reason': 'invalid_timing'})
        self.assertEqual((exhausted.requests, exhausted.history), (0, []))
        self.assertTrue(exhausted.clock.invalidated)
        self.assertIsNone(exhausted.clock.previous)

        base = reading(10, 0)
        malformed_cases = (
            ('none', (None,)),
            ('non_dict', ((10, 0, 10),)),
            ('missing_active', ({k: v for k, v in base.items() if k != 'active'},)),
            ('missing_suspended', ({k: v for k, v in base.items() if k != 'suspended'},)),
            ('missing_total', ({k: v for k, v in base.items() if k != 'total'},)),
            ('missing_origin', ({k: v for k, v in base.items() if k != 'origin'},)),
            ('missing_unit', ({k: v for k, v in base.items() if k != 'unit'},)),
            ('extra_key', (dict(base, extra=1),)),
            ('bool_active', (reading(True, 0, total=1),)),
            ('bool_suspended', (reading(0, False, total=0),)),
            ('float_total', (reading(10, 0, total=10.0),)),
            ('str_active', (reading('10', 0, total=10),)),
            ('negative_active', (reading(-1, 10, total=9),)),
            ('negative_suspended', (reading(10, -1, total=9),)),
            ('over_max', (reading(MAX_COUNTER + 1, 0),)),
        )
        for label, bad_samples in malformed_cases:
            with self.subTest(case=label):
                trailing_reset = (reading(0, 0),)
                service = make_service(bad_samples + trailing_reset, deadline=100)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))
                self.assertTrue(service.clock.invalidated)
                self.assertIsNone(service.clock.previous)
                # Later zeroed reading must not clear invalidation or reset budget.
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))

    def test_regressing_readings_hold_without_resetting_budget(self):
        cases = (
            ('active_regresses_total_grows', reading(20, 10), reading(10, 30)),
            ('suspended_regresses_total_grows', reading(10, 40), reading(30, 30)),
            ('total_regresses', reading(10, 40), reading(10, 20)),
        )
        for label, first, second in cases:
            with self.subTest(case=label):
                service = make_service((first, second, reading(0, 0)), deadline=100)
                self.assertEqual(service.request(), {'status': 'held_completion_timing'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.clock.previous, first['total'])
                # Later timely zeroed reading cannot reset the clock or retry.
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))

    def test_incoherent_readings_hold_without_resetting_budget(self):
        cases = (
            ('total_below_sum', reading(20, 80, total=90)),
            ('total_above_sum', reading(20, 30, total=90)),
        )
        for label, incoherent in cases:
            with self.subTest(phase='preflight', case=label):
                service = make_service((incoherent, reading(0, 0)), deadline=100)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual((service.requests, service.history), (0, []))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 0)

            with self.subTest(phase='completion', case=label):
                service = make_service(
                    (reading(10, 10), incoherent, reading(0, 0)),
                    deadline=100,
                )
                self.assertEqual(service.request(), {'status': 'held_completion_timing'})
                self.assertEqual((service.requests, service.history), (1, ['dispatch']))
                self.assertTrue(service.clock.invalidated)
                self.assertEqual(service.clock.previous, 20)
                self.assertEqual(service.request(), {'status': 'hold', 'reason': 'invalid_timing'})
                self.assertEqual(service.requests, 1)

    def test_no_paired_success_after_expired_control(self):
        # Control expires before dispatch due to pause between preflight checks.
        control = make_service((reading(10, 10), reading(15, 85)), deadline=100)
        candidate = make_service(
            (reading(5, 0), reading(10, 0)),
            deadline=100,
            record=server_record(fixture_id='synthetic-candidate'),
        )
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:hold')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (0, 0))
        self.assertEqual((control.history, candidate.history), ([], []))

        # Control expires during execution; candidate is never dispatched.
        control = make_service(
            (reading(10, 0), reading(15, 10), reading(25, 80)),
            deadline=100,
        )
        candidate = make_service(
            (reading(5, 0), reading(10, 0)),
            deadline=100,
            record=server_record(fixture_id='synthetic-candidate'),
        )
        choice = choose_baseline_only(control, candidate, 20_000_000_000)
        self.assertEqual(choice['decision'], 'hold')
        self.assertEqual(choice['reason'], 'control_request_held:held_completion_deadline')
        self.assertIsNone(choice['paired_result'])
        self.assertEqual((control.requests, candidate.requests), (1, 0))
        self.assertEqual((control.history, candidate.history), (['dispatch'], []))

    def test_separate_operator_idle_recheck_after_interruption(self):
        expected = ScriptedService.EXPECTED
        service = make_service(
            (reading(10, 20),),
            deadline=100,
            operator_observation=dict(expected, idle=False),
        )
        attempt = service.request(interrupt=True)
        self.assertEqual(attempt, {'status': 'held_interrupted'})
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))
        recorded_clock_history = list(service.clock.history)

        # Still busy fails recheck.
        self.assertFalse(service.operator_recheck())
        # Idle replacement instance fails recheck.
        service.observations['operator'] = dict(expected, identity='replacement-service')
        self.assertFalse(service.operator_recheck())
        # Matching idle original instance passes recheck.
        service.observations['operator'] = dict(expected)
        self.assertTrue(service.operator_recheck())

        # Recheck neither consumes clock readings, retries, nor alters outcome.
        self.assertEqual(service.clock.history, recorded_clock_history)
        self.assertEqual((service.requests, service.history), (1, ['dispatch']))
        self.assertEqual(attempt, {'status': 'held_interrupted'})

    def test_no_real_waits_or_os_clocks_used(self):
        def forbid(*args, **kwargs):
            raise AssertionError('real wait or OS clock access is forbidden')

        with (
            patch('time.sleep', side_effect=forbid),
            patch('time.monotonic', side_effect=forbid),
            patch('time.monotonic_ns', side_effect=forbid),
            patch('time.perf_counter', side_effect=forbid),
            patch('time.perf_counter_ns', side_effect=forbid),
            patch('time.time', side_effect=forbid),
            patch('time.time_ns', side_effect=forbid),
        ):
            control = make_service(
                (reading(10, 0), reading(15, 25), reading(20, 80)),
                deadline=100,
            )
            candidate = make_service(
                (reading(5, 0), reading(10, 0)),
                deadline=100,
                record=server_record(fixture_id='synthetic-candidate'),
            )
            choice = choose_baseline_only(control, candidate, 20_000_000_000)
            self.assertEqual(choice['decision'], 'hold')
            self.assertEqual(choice['reason'], 'control_request_held:held_completion_deadline')
            self.assertEqual((control.requests, candidate.requests), (1, 0))


if __name__ == '__main__':
    unittest.main()
