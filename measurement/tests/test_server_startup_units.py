"""Fixture-only cold startup duration unit conversion tests.

Converts already established synthetic cold startup durations into whole
milliseconds for ``measurement.tests.server_record.compare`` and the scripted
dispatch fixtures in ``measurement.tests.test_server_recovery``. No clocks,
services, schema changes or performance measurements are involved.
"""

from copy import deepcopy
import math
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import MAX_COUNTER, compare
from measurement.tests.test_server_recovery import (
    CandidateService,
    Clock,
    ScriptedService,
    choose_baseline_only,
    choose_control_first,
    limits,
    server_record,
)


VALID_UNITS = frozenset(('s', 'ms', 'us', 'ns'))
UNIT_TO_MS_SCALE = {'s': 1000, 'ms': 1}
UNIT_TO_MS_DIVISOR = {'us': 1000, 'ns': 1_000_000}


class EqualString(str):
    """String subclass that compares equal to a valid unit name."""


class EqualInt(int):
    """Integer subclass outside the exact builtin integer contract."""


def convert_cold_start_duration_ms(value, unit):
    """Convert an exact nonnegative integer duration to whole ms, rounding up.

    Accepts explicit units ``'s'``, ``'ms'``, ``'us'`` and ``'ns'`` only.
    Preserves ``None`` as unavailable evidence (after validating ``unit``),
    retains ``0`` as ``0``, and raises ``Invalid`` for invalid units, booleans,
    non-integers, negative readings or results exceeding ``MAX_COUNTER``.
    """
    if type(unit) is not str or unit not in VALID_UNITS:
        raise Invalid('invalid_duration_unit')
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise Invalid('invalid_duration_value')
    if unit in UNIT_TO_MS_SCALE:
        converted = value * UNIT_TO_MS_SCALE[unit]
    else:
        divisor = UNIT_TO_MS_DIVISOR[unit]
        converted = (value + divisor - 1) // divisor
    if converted > MAX_COUNTER:
        raise Invalid('unrepresentable_duration_ms')
    return converted


def record_with_startup_duration(base_record, value, unit):
    """Return a copy of ``base_record`` with converted ``cold_start.duration_ms``."""
    duration_ms = convert_cold_start_duration_ms(value, unit)
    converted = deepcopy(base_record)
    converted['cold_start']['duration_ms'] = duration_ms
    return converted


def compare_with_startup_duration(base_record, value, unit, operator_limits):
    """Convert startup duration and run ``compare``; hold on conversion errors."""
    try:
        converted = record_with_startup_duration(base_record, value, unit)
    except Invalid as exc:
        return {
            'status': 'hold',
            'fixture_id': base_record['fixture_id'],
            'placement': None,
            'cold_start': None,
            'steady_state': None,
            'hold_reasons': [str(exc)],
        }
    return compare(converted, operator_limits)


class ServerStartupUnitsTests(unittest.TestCase):
    def test_exact_unit_conversions_and_zero_retention(self):
        cases = (
            (0, 's', 0),
            (0, 'ms', 0),
            (0, 'us', 0),
            (0, 'ns', 0),
            (2, 's', 2000),
            (150, 'ms', 150),
            (150_000, 'us', 150),
            (150_000_000, 'ns', 150),
        )
        for value, unit, expected_ms in cases:
            with self.subTest(value=value, unit=unit):
                self.assertEqual(convert_cold_start_duration_ms(value, unit), expected_ms)
                base = server_record()
                cap = limits()
                cap['max_cold_start_ms'] = max(expected_ms, 100)
                summary = compare_with_startup_duration(base, value, unit, cap)
                self.assertEqual(summary['status'], 'ready')
                self.assertEqual(summary['hold_reasons'], [])
                self.assertEqual(summary['cold_start']['duration_ms'], expected_ms)
                self.assertNotIn('duration_ms', summary['steady_state'])
                self.assertEqual(base, server_record())

    def test_positive_fractions_round_up_with_integer_arithmetic(self):
        cases = (
            (1, 'us', 1),
            (999, 'us', 1),
            (1000, 'us', 1),
            (1001, 'us', 2),
            (1, 'ns', 1),
            (999_999, 'ns', 1),
            (1_000_000, 'ns', 1),
            (1_000_001, 'ns', 2),
        )
        for value, unit, expected_ms in cases:
            with self.subTest(value=value, unit=unit):
                self.assertEqual(convert_cold_start_duration_ms(value, unit), expected_ms)
                cap = limits()
                cap['max_cold_start_ms'] = expected_ms
                ready = compare_with_startup_duration(server_record(), value, unit, cap)
                self.assertEqual(ready['status'], 'ready')
                self.assertEqual(ready['cold_start']['duration_ms'], expected_ms)

                cap['max_cold_start_ms'] = expected_ms - 1
                held = compare_with_startup_duration(server_record(), value, unit, cap)
                self.assertEqual(held['status'], 'hold')
                self.assertEqual(held['hold_reasons'], ['insufficient_cold_start_duration_ms'])
                self.assertEqual(held['cold_start']['duration_ms'], expected_ms)

    def test_unavailable_evidence_is_preserved_and_distinct_from_zero(self):
        for unit in ('s', 'ms', 'us', 'ns'):
            with self.subTest(unit=unit):
                self.assertIsNone(convert_cold_start_duration_ms(None, unit))
                summary = compare_with_startup_duration(server_record(), None, unit, limits())
                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['hold_reasons'], ['missing_cold_start_duration_ms'])
                self.assertIsNone(summary['cold_start']['duration_ms'])

        zero_summary = compare_with_startup_duration(server_record(), 0, 'ns', limits())
        self.assertEqual(zero_summary['status'], 'ready')
        self.assertEqual(zero_summary['cold_start']['duration_ms'], 0)

        service = ScriptedService(
            record=record_with_startup_duration(server_record(), None, 'ns'),
            operator_limits=limits(),
        )
        self.assertEqual(
            service.request(),
            {'status': 'hold', 'reason': 'missing_cold_start_duration_ms'},
        )
        self.assertEqual(service.requests, 0)
        self.assertEqual(service.history, [])

    def test_invalid_units_booleans_negative_and_non_integer_values_hold(self):
        invalid_units = (
            '', 'sec', 'seconds', 'MS', 'NS', 'ms ', 'ns\n', 'm', 'ps',
            None, 1, True, EqualString('ns'),
        )
        for bad_unit in invalid_units:
            for value in (0, 1000, None):
                with self.subTest(unit=bad_unit, value=value):
                    with self.assertRaises(Invalid) as raised:
                        convert_cold_start_duration_ms(value, bad_unit)
                    self.assertEqual(str(raised.exception), 'invalid_duration_unit')
                    summary = compare_with_startup_duration(server_record(), value, bad_unit, limits())
                    self.assertEqual(summary['status'], 'hold')
                    self.assertEqual(summary['hold_reasons'], ['invalid_duration_unit'])

        invalid_values = (
            True, False, -1, -1_000_000, 0.0, 1.5, '10', b'10', EqualInt(10),
        )
        for unit in ('s', 'ms', 'us', 'ns'):
            for bad_value in invalid_values:
                with self.subTest(unit=unit, value=bad_value):
                    with self.assertRaises(Invalid) as raised:
                        convert_cold_start_duration_ms(bad_value, unit)
                    self.assertEqual(str(raised.exception), 'invalid_duration_value')
                    summary = compare_with_startup_duration(server_record(), bad_value, unit, limits())
                    self.assertEqual(summary['status'], 'hold')
                    self.assertEqual(summary['hold_reasons'], ['invalid_duration_value'])

    def test_unrepresentable_converted_results_hold_and_max_counter_passes(self):
        max_seconds = MAX_COUNTER // 1000
        boundary_cases = (
            (max_seconds, 's', max_seconds * 1000, True),
            (max_seconds + 1, 's', None, False),
            (MAX_COUNTER, 'ms', MAX_COUNTER, True),
            (MAX_COUNTER + 1, 'ms', None, False),
            (MAX_COUNTER * 1000, 'us', MAX_COUNTER, True),
            (MAX_COUNTER * 1000 + 1, 'us', None, False),
            (MAX_COUNTER * 1_000_000, 'ns', MAX_COUNTER, True),
            (MAX_COUNTER * 1_000_000 + 1, 'ns', None, False),
        )
        for value, unit, expected_ms, representable in boundary_cases:
            with self.subTest(value=value, unit=unit, representable=representable):
                if representable:
                    self.assertEqual(convert_cold_start_duration_ms(value, unit), expected_ms)
                    cap = limits()
                    cap['max_cold_start_ms'] = MAX_COUNTER
                    summary = compare_with_startup_duration(server_record(), value, unit, cap)
                    self.assertEqual(summary['status'], 'ready')
                    self.assertEqual(summary['cold_start']['duration_ms'], expected_ms)
                else:
                    with self.assertRaises(Invalid) as raised:
                        convert_cold_start_duration_ms(value, unit)
                    self.assertEqual(str(raised.exception), 'unrepresentable_duration_ms')
                    cap = limits()
                    cap['max_cold_start_ms'] = MAX_COUNTER
                    summary = compare_with_startup_duration(server_record(), value, unit, cap)
                    self.assertEqual(summary['status'], 'hold')
                    self.assertEqual(summary['hold_reasons'], ['unrepresentable_duration_ms'])

    def test_exact_limit_and_one_nanosecond_on_either_side(self):
        limit_ms = 1000
        limit_ns = limit_ms * 1_000_000
        cap = limits()
        cap['max_cold_start_ms'] = limit_ms

        for label, duration_ns, expected_ms, expected_status, expected_reasons, expected_requests in (
            ('one_ns_below', limit_ns - 1, limit_ms, 'ready', [], 1),
            ('exact_limit', limit_ns, limit_ms, 'ready', [], 1),
            ('one_ns_above', limit_ns + 1, limit_ms + 1, 'hold', ['insufficient_cold_start_duration_ms'], 0),
        ):
            with self.subTest(case=label):
                converted = record_with_startup_duration(server_record(), duration_ns, 'ns')
                self.assertEqual(converted['cold_start']['duration_ms'], expected_ms)
                summary = compare(converted, cap)
                self.assertEqual(summary['status'], expected_status)
                self.assertEqual(summary['hold_reasons'], expected_reasons)

                service = ScriptedService(record=converted, operator_limits=cap)
                outcome = service.request()
                if expected_status == 'ready':
                    self.assertEqual(outcome, {'status': 'complete'})
                    self.assertEqual(service.history, ['dispatch'])
                else:
                    self.assertEqual(outcome, {'status': 'hold', 'reason': expected_reasons[0]})
                    self.assertEqual(service.history, [])
                self.assertEqual(service.requests, expected_requests)

    def test_large_values_beyond_floating_point_precision(self):
        limit_ms = 2**53
        limit_ns = limit_ms * 1_000_000
        # Confirm naive float division loses the +1 nanosecond breach.
        self.assertEqual(math.ceil((limit_ns + 1) / 1_000_000), limit_ms)
        self.assertEqual(convert_cold_start_duration_ms(limit_ns + 1, 'ns'), limit_ms + 1)

        cap = limits()
        cap['max_cold_start_ms'] = limit_ms
        for label, duration_ns, expected_ms, expected_status, expected_requests in (
            ('one_ns_below', limit_ns - 1, limit_ms, 'ready', 1),
            ('exact_limit', limit_ns, limit_ms, 'ready', 1),
            ('one_ns_above', limit_ns + 1, limit_ms + 1, 'hold', 0),
        ):
            with self.subTest(case=label):
                converted = record_with_startup_duration(server_record(), duration_ns, 'ns')
                self.assertEqual(converted['cold_start']['duration_ms'], expected_ms)
                summary = compare(converted, cap)
                self.assertEqual(summary['status'], expected_status)
                service = ScriptedService(record=converted, operator_limits=cap)
                result = service.request()
                if expected_status == 'ready':
                    self.assertEqual(result, {'status': 'complete'})
                else:
                    self.assertEqual(
                        result,
                        {'status': 'hold', 'reason': 'insufficient_cold_start_duration_ms'},
                    )
                self.assertEqual(service.requests, expected_requests)

        # Also check microseconds beyond 2**53 and odd ms values above 2**53.
        odd_limit_ms = 2**53 + 1
        self.assertEqual(
            convert_cold_start_duration_ms(odd_limit_ms * 1000 + 1, 'us'),
            odd_limit_ms + 1,
        )
        self.assertEqual(
            convert_cold_start_duration_ms(odd_limit_ms * 1_000_000 + 1, 'ns'),
            odd_limit_ms + 1,
        )

    def test_candidate_alone_exceeding_startup_limit_runs_baseline_only(self):
        cap = limits()
        cap['max_cold_start_ms'] = 1000
        control_record = record_with_startup_duration(
            server_record(memory=1_000_000_000, fixture_id='synthetic-control'),
            1_000_000_000, 'ns',
        )
        candidate_record = record_with_startup_duration(
            server_record(memory=1_000_000_000, fixture_id='synthetic-candidate'),
            1_000_000_001, 'ns',
        )
        for selector_name, selector in (
            ('choose_baseline_only', choose_baseline_only),
            ('choose_control_first', choose_control_first),
        ):
            with self.subTest(selector=selector_name):
                control = ScriptedService(record=control_record, operator_limits=cap)
                candidate = CandidateService(record=candidate_record, operator_limits=cap)
                decision = selector(control, candidate, 20_000_000_000)
                self.assertEqual(decision['decision'], 'baseline_only')
                self.assertEqual(
                    decision['reason'],
                    'candidate_not_ready:insufficient_cold_start_duration_ms',
                )
                self.assertIsNone(decision['paired_result'])
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(control.history, ['dispatch'])
                self.assertEqual(candidate.history, [])

        # Control exceeding its own limit holds before either service dispatches.
        for selector_name, selector in (
            ('choose_baseline_only', choose_baseline_only),
            ('choose_control_first', choose_control_first),
        ):
            with self.subTest(selector=selector_name, side='control'):
                control = ScriptedService(
                    record=record_with_startup_duration(
                        server_record(memory=1_000_000_000, fixture_id='synthetic-control'),
                        1_000_000_001, 'ns',
                    ),
                    operator_limits=cap,
                )
                candidate = CandidateService(record=candidate_record, operator_limits=cap)
                decision = selector(control, candidate, 20_000_000_000)
                self.assertEqual(decision['decision'], 'hold')
                self.assertEqual(
                    decision['reason'],
                    'control_not_ready:insufficient_cold_start_duration_ms',
                )
                self.assertIsNone(decision['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (0, 0))
                self.assertEqual((control.history, candidate.history), ([], []))

    def test_steady_readings_and_request_deadlines_remain_independent(self):
        cap = limits()
        cap['max_cold_start_ms'] = 1000
        base = server_record()
        base['steady_state']['available_headroom_bytes'] = cap['min_steady_headroom_bytes'] - 1
        expected_steady = deepcopy(base['steady_state'])

        # Passing cold duration does not clear a steady-state breach.
        steady_only = compare_with_startup_duration(base, 500_000_000, 'ns', cap)
        self.assertEqual(steady_only['status'], 'hold')
        self.assertEqual(
            steady_only['hold_reasons'],
            ['insufficient_steady_state_available_headroom_bytes'],
        )
        self.assertEqual(steady_only['cold_start']['duration_ms'], 500)
        self.assertEqual(steady_only['steady_state'], expected_steady)
        self.assertNotIn('duration_ms', steady_only['steady_state'])

        # Failing cold duration preserves an independent steady-state breach.
        both = compare_with_startup_duration(base, 1_000_000_001, 'ns', cap)
        self.assertEqual(both['status'], 'hold')
        self.assertEqual(
            both['hold_reasons'],
            [
                'insufficient_cold_start_duration_ms',
                'insufficient_steady_state_available_headroom_bytes',
            ],
        )
        self.assertEqual(both['cold_start']['duration_ms'], 1001)
        self.assertEqual(both['steady_state'], expected_steady)

        # Request deadline checks remain independent of cold startup duration.
        fast_cold = record_with_startup_duration(server_record(), 1, 'ns')
        expired_service = ScriptedService(
            record=fast_cold,
            operator_limits=cap,
            deadline=10,
            ticks=(10, 20),
        )
        self.assertEqual(expired_service.request(), {'status': 'hold', 'reason': 'deadline'})
        self.assertEqual(expired_service.requests, 0)

        # Completion deadline still holds after dispatch even with a valid cold duration.
        completion_expired = ScriptedService(
            record=fast_cold,
            operator_limits=cap,
            deadline=15,
            ticks=(10, 15),
        )
        self.assertEqual(completion_expired.request(), {'status': 'held_completion_deadline'})
        self.assertEqual(completion_expired.requests, 1)

        # Cold duration breach holds before consuming the request clock.
        clock = Clock((10, 20))
        slow_service = ScriptedService(
            record=record_with_startup_duration(server_record(), 1_000_000_001, 'ns'),
            operator_limits=cap,
            deadline=100,
        )
        slow_service.clock = clock
        self.assertEqual(
            slow_service.request(),
            {'status': 'hold', 'reason': 'insufficient_cold_start_duration_ms'},
        )
        self.assertIsNone(clock.previous)
        self.assertEqual(slow_service.requests, 0)


if __name__ == '__main__':
    unittest.main()
