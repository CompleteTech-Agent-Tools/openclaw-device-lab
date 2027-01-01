"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import compare

_MAX_COUNTER = 2**64 - 1
_PERIOD_FIELDS = frozenset(('start_ms', 'end_ms'))
_INTERVAL_FIELDS = frozenset(('phase', 'start_ms', 'end_ms', 'storage_write_bytes'))
_PHASES = frozenset(('cold_start', 'steady_state'))


def _require_exact_dict(value, expected_fields):
    if type(value) is not dict or not all(type(key) is str for key in value):
        raise Invalid('invalid_fields')
    if value.keys() != expected_fields:
        raise Invalid('invalid_fields')


def _require_counter(value, *, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not int or not (0 <= value <= _MAX_COUNTER):
        raise Invalid('invalid_counter')


def compare_cumulative_storage_writes(record, limit_map, *, period, intervals,
                                      max_total_storage_write_bytes):
    """Test-only cumulative storage write allowance check across one service lifecycle.

    Cross-checks the existing per-phase ``compare(record, limit_map)`` result so an
    aggregate pass never clears a phase hold. Counts explicit, non-overlapping
    interval deltas in order with one initial cold startup and continuous coverage
    of ``period``. Unknown deltas (``None``) stay distinct from measured zero.
    This check covers cumulative bytes only, not burst limits or operation counts.
    """
    _require_counter(max_total_storage_write_bytes)
    _require_exact_dict(period, _PERIOD_FIELDS)
    _require_counter(period['start_ms'])
    _require_counter(period['end_ms'])
    period_start, period_end = period['start_ms'], period['end_ms']
    if period_start >= period_end:
        raise Invalid('invalid_period')
    if type(intervals) not in (list, tuple) or not intervals:
        raise Invalid('missing_intervals')

    seen_spans = set()
    cold_seen = False
    prev_start = None
    prev_end = None
    known_total = 0
    unknown_count = 0
    measured_zero_count = 0

    for index, interval in enumerate(intervals):
        _require_exact_dict(interval, _INTERVAL_FIELDS)
        phase = interval['phase']
        if type(phase) is not str or phase not in _PHASES:
            raise Invalid('invalid_phase')
        start_ms = interval['start_ms']
        end_ms = interval['end_ms']
        _require_counter(start_ms)
        _require_counter(end_ms)
        if start_ms >= end_ms:
            raise Invalid('invalid_interval_bounds')
        delta = interval['storage_write_bytes']
        _require_counter(delta, nullable=True)

        span = (start_ms, end_ms)
        if span in seen_spans:
            raise Invalid('duplicate_interval')
        if prev_start is not None:
            if start_ms < prev_start:
                raise Invalid('reordered_interval')
            if start_ms < prev_end:
                raise Invalid('overlapping_interval')
            if start_ms > prev_end:
                raise Invalid('non_continuous_coverage')
        if start_ms < period_start or end_ms > period_end:
            raise Invalid('interval_out_of_period')

        if phase == 'cold_start':
            if cold_seen:
                raise Invalid('duplicate_cold_start')
            if index != 0:
                raise Invalid('reordered_phase')
            cold_seen = True

        seen_spans.add(span)
        prev_start, prev_end = start_ms, end_ms
        if delta is None:
            unknown_count += 1
        else:
            if delta == 0:
                measured_zero_count += 1
            known_total += delta

    if not cold_seen:
        raise Invalid('missing_cold_start')
    if intervals[0]['start_ms'] != period_start or prev_end != period_end:
        raise Invalid('non_continuous_coverage')

    phase_summary = compare(record, limit_map)
    allowance_reasons = []
    if unknown_count:
        allowance_reasons.append('missing_interval_storage_write_bytes')
    if known_total > max_total_storage_write_bytes:
        allowance_reasons.append('cumulative_storage_write_allowance_exceeded')

    combined_reasons = list(phase_summary['hold_reasons']) + allowance_reasons
    return {
        'status': 'hold' if combined_reasons else 'ready',
        'metric': 'cumulative_storage_write_bytes',
        'excludes': ['burst_limit', 'write_operation_count'],
        'period': {'start_ms': period_start, 'end_ms': period_end},
        'interval_count': len(intervals),
        'measured_zero_interval_count': measured_zero_count,
        'unknown_interval_count': unknown_count,
        'known_storage_write_bytes': known_total,
        'total_storage_write_bytes': None if unknown_count else known_total,
        'max_total_storage_write_bytes': max_total_storage_write_bytes,
        'allowance_status': 'hold' if allowance_reasons else 'ready',
        'allowance_hold_reasons': allowance_reasons,
        'phase_summary': phase_summary,
        'hold_reasons': combined_reasons,
    }


class EqualString(str):
    """String value that compares equal but is outside the wire contract."""


def record():
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': 90_000_000,
            'storage_write_bytes': 1_000_000,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def limits():
    return {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': 10_000_000_000,
        'max_cold_accelerator_memory_bytes': 8_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 100_000_000,
        'max_cold_storage_write_bytes': 2_000_000,
        'max_steady_server_ram_bytes': 9_000_000_000,
        'max_steady_accelerator_memory_bytes': 7_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 10_000_000,
        'max_steady_storage_write_bytes': 10_000_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


class ServerRecordTests(unittest.TestCase):
    def test_documented_server_record_example_matches_comparator(self):
        readme = Path(__file__).resolve().parents[1] / 'README.md'
        text = readme.read_text(encoding='utf-8')
        section = re.search(
            r'^## Complete synthetic server record and limits\s*\n(.*?)(?=^## |\Z)',
            text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(section, 'documented example section is missing')
        example = re.search(r'^```json\s*\n(.*?)^```\s*$', section.group(1),
                            re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(example, 'documented JSON example is missing')

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f'duplicate JSON key: {key}')
                result[key] = value
            return result

        with self.assertRaisesRegex(ValueError, 'duplicate JSON key: record'):
            json.loads('{"record":{},"record":{}}', object_pairs_hook=unique_object)

        document = json.loads(example.group(1), object_pairs_hook=unique_object)
        self.assertEqual(set(document), {'record', 'limits'})
        result = compare(document['record'], document['limits'])
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_storage_write_bytes',
            'contradictory_placement',
            'required_placement_mismatch',
        ])
        self.assertEqual(result['steady_state']['storage_read_bytes'], 0)
        self.assertIsNone(result['cold_start']['storage_write_bytes'])
        self.assertNotEqual(result['cold_start']['server_ram_bytes'],
                            result['steady_state']['server_ram_bytes'])

        ready_record = deepcopy(document['record'])
        ready_record['cold_start']['storage_write_bytes'] = 0
        ready_record['placement']['observed'] = 'accelerator'
        ready = compare(ready_record, document['limits'])
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['hold_reasons'], [])

    def test_omission_holds_without_fabricating_zeroes(self):
        result = compare(None, limits())
        self.assertEqual(result['status'], 'hold')
        self.assertIn('server_record_missing', result['hold_reasons'])
        self.assertIsNone(result['cold_start'])
        self.assertIsNone(result['steady_state'])

    def test_complete_fixture_is_deterministic_and_sanitized(self):
        source = record()
        first = compare(source, limits())
        second = compare(deepcopy(source), deepcopy(limits()))
        self.assertEqual(first, second)
        self.assertEqual(first['status'], 'ready')
        self.assertEqual(first['fixture_id'], 'synthetic-candidate')
        self.assertEqual(set(first), {'status', 'fixture_id', 'placement',
                                      'cold_start', 'steady_state', 'hold_reasons'})
        self.assertNotIn('worker_rss_bytes', str(first))
        self.assertEqual(first['cold_start']['duration_ms'], 1200)
        self.assertNotIn('duration_ms', first['steady_state'])
        self.assertEqual(source, record())  # comparison does not mutate caller data

    def test_partial_record_keeps_unknown_distinct_from_zero_and_holds(self):
        partial = record()
        partial['cold_start']['accelerator_memory_bytes'] = None
        partial['steady_state']['available_headroom_bytes'] = None
        partial['steady_state']['storage_read_bytes'] = 0
        result = compare(partial, limits())
        self.assertEqual(result['status'], 'hold')
        self.assertIsNone(result['cold_start']['accelerator_memory_bytes'])
        self.assertIsNone(result['steady_state']['available_headroom_bytes'])
        self.assertEqual(result['steady_state']['storage_read_bytes'], 0)
        self.assertTrue(any('accelerator_memory' in reason for reason in result['hold_reasons']))
        self.assertTrue(any('headroom' in reason for reason in result['hold_reasons']))

    def test_every_numeric_limit_boundary_breach_and_missing_reading(self):
        checks = (
            ('cold_start', 'duration_ms', 'max_cold_start_ms', 'max'),
            ('cold_start', 'server_ram_bytes', 'max_cold_server_ram_bytes', 'max'),
            ('cold_start', 'accelerator_memory_bytes', 'max_cold_accelerator_memory_bytes', 'max'),
            ('cold_start', 'available_headroom_bytes', 'min_cold_headroom_bytes', 'min'),
            ('cold_start', 'storage_read_bytes', 'max_cold_storage_read_bytes', 'max'),
            ('cold_start', 'storage_write_bytes', 'max_cold_storage_write_bytes', 'max'),
            ('steady_state', 'server_ram_bytes', 'max_steady_server_ram_bytes', 'max'),
            ('steady_state', 'accelerator_memory_bytes', 'max_steady_accelerator_memory_bytes', 'max'),
            ('steady_state', 'available_headroom_bytes', 'min_steady_headroom_bytes', 'min'),
            ('steady_state', 'storage_read_bytes', 'max_steady_storage_read_bytes', 'max'),
            ('steady_state', 'storage_write_bytes', 'max_steady_storage_write_bytes', 'max'),
        )
        for phase, field, limit_name, relation in checks:
            with self.subTest(phase=phase, field=field, case='equality'):
                sample, cap = record(), limits()
                cap[limit_name] = 137
                sample[phase][field] = 137
                result = compare(sample, cap)
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result[phase][field], 137)
            with self.subTest(phase=phase, field=field, case='breach'):
                sample, cap = record(), limits()
                cap[limit_name] = 137
                sample[phase][field] = 138 if relation == 'max' else 136
                result = compare(sample, cap)
                self.assertEqual(result['hold_reasons'], [f'insufficient_{phase}_{field}'])
                self.assertEqual(result[phase][field], sample[phase][field])
            with self.subTest(phase=phase, field=field, case='missing'):
                sample, cap = record(), limits()
                sample[phase][field] = None
                result = compare(sample, cap)
                self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])
                self.assertIsNone(result[phase][field])

    def test_simultaneous_cold_and_steady_failures_preserve_observations(self):
        sample, cap = record(), limits()
        sample['cold_start']['duration_ms'] = cap['max_cold_start_ms'] + 1
        sample['steady_state']['available_headroom_bytes'] = cap['min_steady_headroom_bytes'] - 1
        before = deepcopy(sample)
        result = compare(sample, cap)
        self.assertEqual(result['hold_reasons'], [
            'insufficient_cold_start_duration_ms',
            'insufficient_steady_state_available_headroom_bytes',
        ])
        self.assertEqual(result['cold_start']['duration_ms'], before['cold_start']['duration_ms'])
        self.assertEqual(result['steady_state'], before['steady_state'])
        self.assertEqual(sample, before)

    def test_relaxing_limits_cannot_clear_unknowns_or_contradictory_placement(self):
        maximum = 2**64 - 1
        for fixture_id in ('synthetic-control', 'synthetic-candidate'):
            with self.subTest(fixture_id=fixture_id):
                sample, cap = record(), limits()
                sample['fixture_id'] = fixture_id
                sample['cold_start']['duration_ms'] = cap['max_cold_start_ms'] + 1
                sample['cold_start']['server_ram_bytes'] = cap['max_cold_server_ram_bytes'] + 1
                sample['cold_start']['accelerator_memory_bytes'] = None
                sample['cold_start']['throttling'] = True
                sample['steady_state']['available_headroom_bytes'] = cap['min_steady_headroom_bytes'] - 1
                sample['steady_state']['storage_read_bytes'] = None
                sample['steady_state']['throttling'] = True
                sample['placement']['observed'] = 'cpu'

                summaries = []

                def observe(expected):
                    previous = deepcopy(summaries)
                    result = compare(sample, cap)
                    self.assertEqual(result['hold_reasons'], expected)
                    summaries.append(deepcopy(result))
                    self.assertEqual(summaries[:-1], previous)
                    return result

                observe([
                    'insufficient_cold_start_duration_ms',
                    'insufficient_cold_start_server_ram_bytes',
                    'missing_cold_start_accelerator_memory_bytes',
                    'cold_start_throttled',
                    'insufficient_steady_state_available_headroom_bytes',
                    'missing_steady_state_storage_read_bytes',
                    'steady_state_throttled',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

                cap['max_cold_server_ram_bytes'] = maximum
                observe([
                    'insufficient_cold_start_duration_ms',
                    'missing_cold_start_accelerator_memory_bytes',
                    'cold_start_throttled',
                    'insufficient_steady_state_available_headroom_bytes',
                    'missing_steady_state_storage_read_bytes',
                    'steady_state_throttled',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

                cap['min_steady_headroom_bytes'] = 0
                observe([
                    'insufficient_cold_start_duration_ms',
                    'missing_cold_start_accelerator_memory_bytes',
                    'cold_start_throttled',
                    'missing_steady_state_storage_read_bytes',
                    'steady_state_throttled',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

                cap['max_cold_start_ms'] = maximum
                observe([
                    'missing_cold_start_accelerator_memory_bytes',
                    'cold_start_throttled',
                    'missing_steady_state_storage_read_bytes',
                    'steady_state_throttled',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

                cap['allow_throttling'] = True
                observe([
                    'missing_cold_start_accelerator_memory_bytes',
                    'missing_steady_state_storage_read_bytes',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

                cap['required_placement'] = None
                observe([
                    'missing_cold_start_accelerator_memory_bytes',
                    'missing_steady_state_storage_read_bytes',
                    'contradictory_placement',
                ])

                sample['cold_start']['accelerator_memory_bytes'] = 6_000_000_000
                observe([
                    'missing_steady_state_storage_read_bytes',
                    'contradictory_placement',
                ])

                sample['steady_state']['storage_read_bytes'] = 0
                observe(['contradictory_placement'])

                sample['placement']['observed'] = 'accelerator'
                ready = observe([])
                self.assertEqual(ready['status'], 'ready')
                self.assertTrue(all(summary['status'] == 'hold' for summary in summaries[:-1]))
                self.assertEqual(summaries[0]['cold_start']['accelerator_memory_bytes'], None)
                self.assertEqual(summaries[0]['steady_state']['storage_read_bytes'], None)
                self.assertEqual(summaries[0]['placement']['observed'], 'cpu')
                self.assertEqual(summaries[0]['hold_reasons'][-2:], [
                    'contradictory_placement', 'required_placement_mismatch'])
                self.assertEqual(summaries[1]['hold_reasons'], [
                    'insufficient_cold_start_duration_ms',
                    'missing_cold_start_accelerator_memory_bytes',
                    'cold_start_throttled',
                    'insufficient_steady_state_available_headroom_bytes',
                    'missing_steady_state_storage_read_bytes',
                    'steady_state_throttled',
                    'contradictory_placement',
                    'required_placement_mismatch',
                ])

    def test_contradictory_placement_is_held_and_not_inferred(self):
        sample = record()
        sample['placement'] = {'configured': 'none', 'observed': 'accelerator'}
        result = compare(sample, limits())
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['placement'], sample['placement'])
        self.assertEqual(result['hold_reasons'], ['contradictory_placement'])

    def test_all_placement_combinations_with_and_without_required_placement(self):
        expected = {'none': 'cpu', 'partial': 'mixed', 'full': 'accelerator'}
        for configured, natural in expected.items():
            for observed in (None, 'cpu', 'accelerator', 'mixed'):
                for required in (None, 'cpu', 'accelerator', 'mixed'):
                    with self.subTest(configured=configured, observed=observed, required=required):
                        sample, cap = record(), limits()
                        sample['placement'] = {'configured': configured, 'observed': observed}
                        cap['required_placement'] = required
                        reasons = []
                        if observed is None:
                            reasons.append('missing_observed_placement')
                        elif observed != natural:
                            reasons.append('contradictory_placement')
                        if required is not None and observed is not None and observed != required:
                            reasons.append('required_placement_mismatch')
                        result = compare(sample, cap)
                        self.assertEqual(result['hold_reasons'], reasons)
                        self.assertEqual(result['placement'], sample['placement'])

    def test_cold_and_steady_throttling_follow_supplied_limit(self):
        sample, cap = record(), limits()
        sample['cold_start']['throttling'] = True
        sample['steady_state']['throttling'] = True
        self.assertEqual(compare(sample, cap)['hold_reasons'],
                         ['cold_start_throttled', 'steady_state_throttled'])
        cap['allow_throttling'] = True
        self.assertEqual(compare(sample, cap)['hold_reasons'], [])

    def test_unsigned_counter_maximum_is_valid_and_overflow_is_rejected(self):
        maximum = 2**64 - 1
        sample, cap = record(), limits()
        sample['cold_start']['duration_ms'] = maximum
        cap['max_cold_start_ms'] = maximum
        sample['steady_state']['storage_write_bytes'] = maximum
        cap['max_steady_storage_write_bytes'] = maximum
        self.assertEqual(compare(sample, cap)['hold_reasons'], [])

        too_large = record()
        too_large['cold_start']['duration_ms'] = maximum + 1
        with self.assertRaises(Invalid):
            compare(too_large, limits())
        too_large_limit = limits()
        too_large_limit['max_steady_storage_write_bytes'] = maximum + 1
        with self.assertRaises(Invalid):
            compare(record(), too_large_limit)

    def test_invalid_types_fields_and_identifiers_fail_closed(self):
        mutations = []
        item = record(); item['cold_start']['duration_ms'] = True; mutations.append(item)
        item = record(); item['steady_state']['throttling'] = 0; mutations.append(item)
        item = record(); item['placement']['observed'] = 'some-hostname'; mutations.append(item)
        item = record(); item['fixture_id'] = 'real-machine-serial'; mutations.append(item)
        item = record(); item['unexpected'] = 'field'; mutations.append(item)
        item = record(); del item['steady_state']['storage_write_bytes']; mutations.append(item)
        item = record(); item['cold_start']['server_ram_bytes'] = -1; mutations.append(item)
        for bad in mutations:
            with self.subTest(bad=bad), self.assertRaises(Invalid):
                compare(bad, limits())

    def test_limit_types_and_identifiers_fail_closed(self):
        bad_limits = []
        item = limits(); item['max_cold_start_ms'] = True; bad_limits.append(item)
        item = limits(); item['required_placement'] = 'server-abc'; bad_limits.append(item)
        item = limits(); item['unexpected'] = 1; bad_limits.append(item)
        item = limits(); del item['allow_throttling']; bad_limits.append(item)
        for bad in bad_limits:
            with self.subTest(bad=bad), self.assertRaises(Invalid):
                compare(record(), bad)

    def test_closed_fields_at_every_level_reject_private_fields(self):
        cases = (
            ('placement', lambda value: value['placement'].__setitem__('private_placement', 'sentinel-placement')),
            ('cold_start', lambda value: value['cold_start'].__setitem__('private_cold', 'sentinel-cold')),
            ('steady_state', lambda value: value['steady_state'].__setitem__('private_steady', 'sentinel-steady')),
        )
        for level, add_private in cases:
            with self.subTest(level=level):
                sample = record()
                add_private(sample)
                with self.assertRaises(Invalid) as raised:
                    compare(sample, limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn('sentinel-', str(raised.exception))

        cap = limits()
        cap['private_limits'] = 'sentinel-limits'
        with self.assertRaises(Invalid) as raised:
            compare(record(), cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')
        self.assertNotIn('sentinel-limits', str(raised.exception))

    def test_closed_fields_reject_wrong_nested_types_missing_fields_and_duration(self):
        objects = (
            ('record', lambda value: value, ('schema', 'fixture_id', 'placement', 'cold_start', 'steady_state')),
            ('placement', lambda value: value['placement'], ('configured', 'observed')),
            ('cold_start', lambda value: value['cold_start'],
             ('duration_ms', 'server_ram_bytes', 'accelerator_memory_bytes', 'available_headroom_bytes',
              'storage_read_bytes', 'storage_write_bytes', 'throttling')),
            ('steady_state', lambda value: value['steady_state'],
             ('server_ram_bytes', 'accelerator_memory_bytes', 'available_headroom_bytes',
              'storage_read_bytes', 'storage_write_bytes', 'throttling')),
        )
        for level, get_object, fields in objects:
            with self.subTest(level=level, case='pairs'):
                sample = record()
                target = get_object(sample)
                pairs = list(target.items())
                if level == 'record':
                    sample = pairs
                elif level == 'placement':
                    sample['placement'] = pairs
                else:
                    sample[level] = pairs
                with self.assertRaises(Invalid) as raised:
                    compare(sample, limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

            for field in fields:
                with self.subTest(level=level, field=field, case='missing'):
                    sample = record()
                    target = get_object(sample)
                    del target[field]
                    with self.assertRaises(Invalid) as raised:
                        compare(sample, limits())
                    self.assertEqual(str(raised.exception), 'invalid_fields')

        with self.assertRaises(Invalid) as raised:
            compare({'schema': 'lab/server-record/1.0.0', 'fixture_id': 'synthetic-candidate',
                     'placement': {'configured': 'full', 'observed': 'accelerator'},
                     'cold_start': record()['cold_start'],
                     'steady_state': {'duration_ms': 1200, **record()['steady_state']}}, limits())
        self.assertEqual(str(raised.exception), 'invalid_fields')

        limit_names = tuple(limits())
        for field in limit_names:
            with self.subTest(level='limits', field=field, case='missing'):
                cap = limits()
                del cap[field]
                with self.assertRaises(Invalid) as raised:
                    compare(record(), cap)
                self.assertEqual(str(raised.exception), 'invalid_fields')

        cap = list(limits().items())
        with self.assertRaises(Invalid) as raised:
            compare(record(), cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_nullable_readings_distinguish_omission_from_explicit_null(self):
        fields = (
            ('cold_start', 'duration_ms'), ('cold_start', 'server_ram_bytes'),
            ('cold_start', 'accelerator_memory_bytes'), ('cold_start', 'available_headroom_bytes'),
            ('cold_start', 'storage_read_bytes'), ('cold_start', 'storage_write_bytes'),
            ('cold_start', 'throttling'), ('steady_state', 'server_ram_bytes'),
            ('steady_state', 'accelerator_memory_bytes'), ('steady_state', 'available_headroom_bytes'),
            ('steady_state', 'storage_read_bytes'), ('steady_state', 'storage_write_bytes'),
            ('steady_state', 'throttling'),
        )
        for phase, field in fields:
            with self.subTest(phase=phase, field=field):
                sample = record()
                sample[phase][field] = None
                result = compare(sample, limits())
                self.assertIn(f'missing_{phase}_{field}', result['hold_reasons'])
                del sample[phase][field]
                with self.assertRaises(Invalid) as raised:
                    compare(sample, limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_missing_record_still_validates_operator_limits(self):
        for field, bad_value, reason in (
                ('max_cold_start_ms', True, 'invalid_counter'),
                ('allow_throttling', 0, 'invalid_throttling_limit'),
                ('required_placement', 'sentinel-private', 'invalid_required_placement')):
            with self.subTest(field=field):
                cap = limits()
                cap[field] = bad_value
                with self.assertRaises(Invalid) as raised:
                    compare(None, cap)
                self.assertEqual(str(raised.exception), reason)
                self.assertNotIn(str(bad_value), str(raised.exception))

    def test_schema_requires_an_exact_builtin_string(self):
        sample = record()
        sample['schema'] = EqualString('lab/server-record/1.0.0')
        with self.assertRaises(Invalid) as raised:
            compare(sample, limits())
        self.assertEqual(str(raised.exception), 'unsupported_schema')

        sample['schema'] = 7
        with self.assertRaises(Invalid) as raised:
            compare(sample, limits())
        self.assertEqual(str(raised.exception), 'unsupported_schema')

    def test_equal_string_subclass_field_names_are_rejected_at_each_level(self):
        cases = (
            ('record', lambda value: value, 'schema'),
            ('placement', lambda value: value['placement'], 'configured'),
            ('cold_start', lambda value: value['cold_start'], 'duration_ms'),
            ('steady_state', lambda value: value['steady_state'], 'storage_write_bytes'),
        )
        for level, get_object, field in cases:
            with self.subTest(level=level):
                sample = record()
                target = get_object(sample)
                target[EqualString(field)] = target.pop(field)
                with self.assertRaises(Invalid) as raised:
                    compare(sample, limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn(field, str(raised.exception))

        cap = limits()
        cap[EqualString('max_cold_start_ms')] = cap.pop('max_cold_start_ms')
        with self.assertRaises(Invalid) as raised:
            compare(None, cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')
        self.assertNotIn('max_cold_start_ms', str(raised.exception))

    def test_json_roundtrip_preserves_ready_and_held_unknowns_and_zeroes(self):
        held_sample = record()
        held_sample['cold_start']['storage_write_bytes'] = None
        ready_sample = record()
        ready_sample['cold_start']['storage_write_bytes'] = 0
        for sample, expected_status, expected_cold_write in (
                (held_sample, 'hold', None), (ready_sample, 'ready', 0)):
            with self.subTest(status=expected_status):
                summary = compare(sample, limits())
                restored = json.loads(json.dumps(summary))
                self.assertEqual(restored, summary)
                self.assertEqual(restored['status'], expected_status)
                self.assertEqual(restored['cold_start']['storage_write_bytes'], expected_cold_write)
                self.assertEqual(restored['steady_state']['storage_read_bytes'], 0)
                self.assertEqual(restored['steady_state']['storage_write_bytes'], 0)

    def test_returned_summary_mutation_does_not_change_inputs_or_comparisons(self):
        sample, cap = record(), limits()
        original_sample, original_cap = deepcopy(sample), deepcopy(cap)
        baseline = compare(sample, cap)
        expected = deepcopy(baseline)
        baseline['placement']['observed'] = 'cpu'
        baseline['cold_start']['duration_ms'] = 999
        baseline['steady_state']['storage_read_bytes'] = 999
        baseline['hold_reasons'].append('sentinel-summary')
        self.assertEqual(sample, original_sample)
        self.assertEqual(cap, original_cap)
        self.assertEqual(compare(sample, cap), expected)


class CumulativeStorageWriteTests(unittest.TestCase):
    def _sample(self):
        return (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 400},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 300},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 300},
        )

    def _period(self):
        return {'start_ms': 0, 'end_ms': 3000}

    def test_exact_allowance_and_one_byte_over(self):
        sample, cap = record(), limits()
        sample['cold_start']['storage_write_bytes'] = 400
        sample['steady_state']['storage_write_bytes'] = 300
        exact = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=self._sample(),
            max_total_storage_write_bytes=1000,
        )
        self.assertEqual(exact['status'], 'ready')
        self.assertEqual(exact['allowance_status'], 'ready')
        self.assertEqual(exact['total_storage_write_bytes'], 1000)
        self.assertEqual(exact['known_storage_write_bytes'], 1000)
        self.assertEqual(exact['unknown_interval_count'], 0)
        self.assertEqual(exact['hold_reasons'], [])
        self.assertEqual(exact['metric'], 'cumulative_storage_write_bytes')
        self.assertEqual(exact['excludes'], ['burst_limit', 'write_operation_count'])

        over = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=self._sample(),
            max_total_storage_write_bytes=999,
        )
        self.assertEqual(over['status'], 'hold')
        self.assertEqual(over['allowance_status'], 'hold')
        self.assertEqual(over['phase_summary']['status'], 'ready')
        self.assertEqual(over['total_storage_write_bytes'], 1000)
        self.assertEqual(over['hold_reasons'], ['cumulative_storage_write_allowance_exceeded'])

    def test_multiple_individually_small_writes_exceed_allowance_while_phase_checks_pass(self):
        sample, cap = record(), limits()
        cap['max_cold_storage_write_bytes'] = 100
        cap['max_steady_storage_write_bytes'] = 100
        sample['cold_start']['storage_write_bytes'] = 100
        sample['steady_state']['storage_write_bytes'] = 100
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        intervals = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 100},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 100},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 100},
            {'phase': 'steady_state', 'start_ms': 3000, 'end_ms': 4000, 'storage_write_bytes': 100},
            {'phase': 'steady_state', 'start_ms': 4000, 'end_ms': 5000, 'storage_write_bytes': 100},
        )
        result = compare_cumulative_storage_writes(
            sample, cap,
            period={'start_ms': 0, 'end_ms': 5000},
            intervals=intervals,
            max_total_storage_write_bytes=450,
        )
        self.assertEqual(result['phase_summary']['status'], 'ready')
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['total_storage_write_bytes'], 500)
        self.assertEqual(result['hold_reasons'], ['cumulative_storage_write_allowance_exceeded'])

    def test_excessive_startup_alone_holds_with_zero_steady_writes(self):
        sample, cap = record(), limits()
        cap['max_cold_storage_write_bytes'] = 2000
        sample['cold_start']['storage_write_bytes'] = 1001
        sample['steady_state']['storage_write_bytes'] = 0
        intervals = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 1001},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 0},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
        )
        result = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=intervals,
            max_total_storage_write_bytes=1000,
        )
        self.assertEqual(result['phase_summary']['status'], 'ready')
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['total_storage_write_bytes'], 1001)
        self.assertEqual(result['measured_zero_interval_count'], 2)
        self.assertEqual(result['unknown_interval_count'], 0)
        self.assertEqual(result['hold_reasons'], ['cumulative_storage_write_allowance_exceeded'])

    def test_missing_middle_reading_stays_distinct_from_measured_zero(self):
        sample, cap = record(), limits()
        sample['cold_start']['storage_write_bytes'] = 0
        sample['steady_state']['storage_write_bytes'] = 0

        all_zero = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 0},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 0},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
        )
        zero_result = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=all_zero,
            max_total_storage_write_bytes=0,
        )
        self.assertEqual(zero_result['status'], 'ready')
        self.assertEqual(zero_result['total_storage_write_bytes'], 0)
        self.assertEqual(zero_result['measured_zero_interval_count'], 3)
        self.assertEqual(zero_result['unknown_interval_count'], 0)

        missing_middle = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 0},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': None},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
        )
        missing_result = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=missing_middle,
            max_total_storage_write_bytes=100,
        )
        self.assertEqual(missing_result['status'], 'hold')
        self.assertIsNone(missing_result['total_storage_write_bytes'])
        self.assertEqual(missing_result['known_storage_write_bytes'], 0)
        self.assertEqual(missing_result['measured_zero_interval_count'], 2)
        self.assertEqual(missing_result['unknown_interval_count'], 1)
        self.assertEqual(missing_result['hold_reasons'], ['missing_interval_storage_write_bytes'])

        over_with_missing = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 60},
            {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': None},
            {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 50},
        )
        both_result = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=over_with_missing,
            max_total_storage_write_bytes=100,
        )
        self.assertIsNone(both_result['total_storage_write_bytes'])
        self.assertEqual(both_result['known_storage_write_bytes'], 110)
        self.assertEqual(both_result['hold_reasons'], [
            'missing_interval_storage_write_bytes',
            'cumulative_storage_write_allowance_exceeded',
        ])

    def test_large_counters_sum_without_overflow_or_wraparound(self):
        maximum = 2**64 - 1
        sample, cap = record(), limits()
        cap['max_cold_storage_write_bytes'] = maximum
        cap['max_steady_storage_write_bytes'] = maximum
        sample['cold_start']['storage_write_bytes'] = maximum
        sample['steady_state']['storage_write_bytes'] = 0

        exact_max = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=(
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': maximum},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 0},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
            ),
            max_total_storage_write_bytes=maximum,
        )
        self.assertEqual(exact_max['status'], 'ready')
        self.assertEqual(exact_max['total_storage_write_bytes'], maximum)

        over_max = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=(
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': maximum},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 1},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
            ),
            max_total_storage_write_bytes=maximum,
        )
        self.assertEqual(over_max['status'], 'hold')
        self.assertEqual(over_max['total_storage_write_bytes'], maximum + 1)
        self.assertEqual(over_max['hold_reasons'], ['cumulative_storage_write_allowance_exceeded'])

        double_max = compare_cumulative_storage_writes(
            sample, cap,
            period=self._period(),
            intervals=(
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': maximum},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': maximum},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 0},
            ),
            max_total_storage_write_bytes=maximum,
        )
        self.assertEqual(double_max['status'], 'hold')
        self.assertEqual(double_max['total_storage_write_bytes'], 2 * maximum)

    def test_rejects_duplicated_overlapping_missing_and_reordered_intervals(self):
        cases = (
            ('duplicate_interval', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'duplicate_interval'),
            ('overlapping_interval', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1500, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'overlapping_interval'),
            ('middle_gap', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'non_continuous_coverage'),
            ('leading_gap', self._period(), (
                {'phase': 'cold_start', 'start_ms': 100, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'non_continuous_coverage'),
            ('trailing_gap', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 2500, 'storage_write_bytes': 10},
            ), 'non_continuous_coverage'),
            ('reordered_interval', self._period(), (
                {'phase': 'cold_start', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'reordered_interval'),
            ('duplicate_cold_start', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'cold_start', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'duplicate_cold_start'),
            ('reordered_phase', self._period(), (
                {'phase': 'steady_state', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'cold_start', 'start_ms': 1000, 'end_ms': 2000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 2000, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'reordered_phase'),
            ('missing_cold_start', self._period(), (
                {'phase': 'steady_state', 'start_ms': 0, 'end_ms': 1500, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1500, 'end_ms': 3000, 'storage_write_bytes': 10},
            ), 'missing_cold_start'),
            ('out_of_period', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 10},
                {'phase': 'steady_state', 'start_ms': 1000, 'end_ms': 3001, 'storage_write_bytes': 10},
            ), 'interval_out_of_period'),
            ('empty_intervals', self._period(), (), 'missing_intervals'),
            ('invalid_period', {'start_ms': 1000, 'end_ms': 1000}, self._sample(), 'invalid_period'),
            ('zero_width_interval', self._period(), (
                {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 0, 'storage_write_bytes': 10},
            ), 'invalid_interval_bounds'),
        )
        for name, period, intervals, expected_reason in cases:
            with self.subTest(case=name), self.assertRaises(Invalid) as raised:
                compare_cumulative_storage_writes(
                    record(), limits(),
                    period=period,
                    intervals=intervals,
                    max_total_storage_write_bytes=1000,
                )
            self.assertEqual(str(raised.exception), expected_reason)

    def test_aggregate_pass_cannot_clear_individual_phase_hold(self):
        cases = (
            ('missing_record', None, ['server_record_missing']),
            ('placement_contradiction', lambda s: s['placement'].__setitem__('observed', 'cpu'),
             ['contradictory_placement', 'required_placement_mismatch']),
            ('cold_duration_breach', lambda s: s['cold_start'].__setitem__('duration_ms', 9999),
             ['insufficient_cold_start_duration_ms']),
            ('missing_memory_reading', lambda s: s['cold_start'].__setitem__('accelerator_memory_bytes', None),
             ['missing_cold_start_accelerator_memory_bytes']),
            ('steady_throttled', lambda s: s['steady_state'].__setitem__('throttling', True),
             ['steady_state_throttled']),
        )
        for name, mutate, expected_reasons in cases:
            with self.subTest(case=name):
                sample = None if mutate is None else record()
                if mutate is not None:
                    mutate(sample)
                result = compare_cumulative_storage_writes(
                    sample, limits(),
                    period=self._period(),
                    intervals=self._sample(),
                    max_total_storage_write_bytes=10_000,
                )
                self.assertEqual(result['allowance_status'], 'ready')
                self.assertEqual(result['allowance_hold_reasons'], [])
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['phase_summary']['status'], 'hold')
                self.assertEqual(result['hold_reasons'], expected_reasons)

    def test_distinguishes_total_bytes_from_burst_limits_and_operation_counts(self):
        many_small_ops = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 100, 'storage_write_bytes': 1},
            *(
                {'phase': 'steady_state', 'start_ms': t, 'end_ms': t + 100, 'storage_write_bytes': 1}
                for t in range(100, 1000, 100)
            ),
        )
        result = compare_cumulative_storage_writes(
            record(), limits(),
            period={'start_ms': 0, 'end_ms': 1000},
            intervals=many_small_ops,
            max_total_storage_write_bytes=10,
        )
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['interval_count'], 10)
        self.assertEqual(result['total_storage_write_bytes'], 10)
        self.assertEqual(result['metric'], 'cumulative_storage_write_bytes')
        self.assertEqual(result['excludes'], ['burst_limit', 'write_operation_count'])

        with_burst_field = (
            {'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000,
             'storage_write_bytes': 10, 'max_burst_storage_write_bytes': 5},
        )
        with self.assertRaises(Invalid) as raised:
            compare_cumulative_storage_writes(
                record(), limits(),
                period={'start_ms': 0, 'end_ms': 1000},
                intervals=with_burst_field,
                max_total_storage_write_bytes=100,
            )
        self.assertEqual(str(raised.exception), 'invalid_fields')

        with self.assertRaises(Invalid) as raised:
            compare_cumulative_storage_writes(
                record(), limits(),
                period={'start_ms': 0, 'end_ms': 1000, 'max_write_ops': 1},
                intervals=self._sample()[:1],
                max_total_storage_write_bytes=100,
            )
        self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_does_not_mutate_inputs_and_rejects_equal_string_keys_and_bools(self):
        sample, cap = record(), limits()
        period = self._period()
        intervals = list(self._sample())
        snapshot = deepcopy((sample, cap, period, intervals))
        summary = compare_cumulative_storage_writes(
            sample, cap,
            period=period,
            intervals=intervals,
            max_total_storage_write_bytes=1000,
        )
        summary['period']['end_ms'] = 999999
        summary['hold_reasons'].append('sentinel')
        self.assertEqual((sample, cap, period, intervals), snapshot)

        with self.assertRaises(Invalid):
            compare_cumulative_storage_writes(
                sample, cap,
                period={EqualString('start_ms'): 0, 'end_ms': 1000},
                intervals=({'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': 0},),
                max_total_storage_write_bytes=10,
            )
        with self.assertRaises(Invalid):
            compare_cumulative_storage_writes(
                sample, cap,
                period={'start_ms': 0, 'end_ms': 1000},
                intervals=({'phase': 'cold_start', 'start_ms': 0, 'end_ms': 1000, 'storage_write_bytes': True},),
                max_total_storage_write_bytes=10,
            )


if __name__ == '__main__':
    unittest.main()
