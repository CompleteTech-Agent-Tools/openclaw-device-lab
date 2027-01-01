"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid, require
from measurement.tests.server_record import compare


PHASES = ('cold_start', 'steady_state')
MAX_SYNTHETIC_COUNTER = 2**64 - 1


def _require_uint(value, reason='invalid_counter'):
    require(type(value) is int and 0 <= value <= MAX_SYNTHETIC_COUNTER, reason)


def _require_keys(value, expected_keys):
    require(type(value) is dict and all(type(key) is str for key in value),
            'invalid_fields')
    require(value.keys() == expected_keys, 'invalid_fields')


def _coverage_complete(start_tick, end_tick, intervals):
    """Return a hold reason suffix if half-open [start_tick, end_tick) has gaps."""
    if intervals is None:
        return 'missing'
    require(type(intervals) in (list, tuple), 'invalid_coverage')
    normalized = []
    for interval in intervals:
        require(type(interval) is tuple and len(interval) == 2, 'invalid_coverage')
        cov_start, cov_end = interval
        _require_uint(cov_start, 'invalid_coverage')
        _require_uint(cov_end, 'invalid_coverage')
        require(cov_end >= cov_start, 'reversed_coverage_interval')
        normalized.append((cov_start, cov_end))
    if start_tick == end_tick:
        return None
    if not normalized:
        return 'missing'
    covered_until = start_tick
    for cov_start, cov_end in sorted(normalized):
        if cov_end <= covered_until:
            continue
        if cov_start > covered_until:
            return 'incomplete'
        covered_until = cov_end
        if covered_until >= end_tick:
            return None
    return 'incomplete'


def _peak_rolling_window_bytes(tick_totals, window_ticks):
    """Compute max combined bytes over any half-open [t, t + window_ticks)."""
    peak = 0
    window_sum = 0
    left = 0
    for right, (tick, amount) in enumerate(tick_totals):
        window_sum += amount
        while tick - tick_totals[left][0] >= window_ticks:
            window_sum -= tick_totals[left][1]
            left += 1
        if window_sum > peak:
            peak = window_sum
    return peak


def compare_with_storage_bursts(record_data, limit_data, *, burst_limits=None,
                                phase_bounds=None, events=None, coverage=None):
    """Test-local helper combining compare() with optional rolling-window burst checks.

    Uses only synthetic ticks and byte counts. All phase bounds, coverage intervals,
    and rolling windows [t, t + window_ticks) are half-open. Record holds stay binding
    even when burst checks pass.
    """
    summary = compare(record_data, limit_data)
    if burst_limits is None:
        return {**summary, 'burst': None}

    _require_keys(burst_limits, frozenset((
        'window_ticks', 'max_cold_burst_bytes', 'max_steady_burst_bytes')))
    window_ticks = burst_limits['window_ticks']
    require(type(window_ticks) is int and 1 <= window_ticks <= MAX_SYNTHETIC_COUNTER,
            'invalid_window_ticks')
    phase_caps = {
        'cold_start': burst_limits['max_cold_burst_bytes'],
        'steady_state': burst_limits['max_steady_burst_bytes'],
    }
    for cap in phase_caps.values():
        require(cap is None or (type(cap) is int and 0 <= cap <= MAX_SYNTHETIC_COUNTER),
                'invalid_burst_limit')

    if record_data is None:
        return {**summary, 'burst': None}

    _require_keys(phase_bounds, frozenset(PHASES))
    bounds = {}
    for phase in PHASES:
        pair = phase_bounds[phase]
        require(type(pair) is tuple and len(pair) == 2, 'invalid_phase_bounds')
        start_tick, end_tick = pair
        _require_uint(start_tick, 'invalid_phase_bounds')
        _require_uint(end_tick, 'invalid_phase_bounds')
        require(end_tick >= start_tick, 'reversed_phase_bounds')
        bounds[phase] = (start_tick, end_tick)
    require(bounds['cold_start'][1] <= bounds['steady_state'][0],
            'overlapping_phases')

    _require_keys(coverage, frozenset(PHASES))
    require(type(events) in (list, tuple), 'invalid_events')

    prev_tick = None
    phase_reads = {phase: 0 for phase in PHASES}
    phase_writes = {phase: 0 for phase in PHASES}
    combined_by_tick = {phase: {} for phase in PHASES}

    for event in events:
        _require_keys(event, frozenset(('tick', 'phase', 'read_bytes', 'write_bytes')))
        tick = event['tick']
        phase = event['phase']
        read_bytes = event['read_bytes']
        write_bytes = event['write_bytes']
        _require_uint(tick, 'invalid_event_tick')
        require(type(phase) is str and phase in PHASES, 'invalid_event_phase')
        _require_uint(read_bytes, 'invalid_counter')
        _require_uint(write_bytes, 'invalid_counter')
        if prev_tick is not None:
            require(tick >= prev_tick, 'reversed_event_tick')
        prev_tick = tick
        start_tick, end_tick = bounds[phase]
        require(start_tick <= tick < end_tick, 'event_outside_phase')
        phase_reads[phase] += read_bytes
        phase_writes[phase] += write_bytes
        combined_by_tick[phase][tick] = (
            combined_by_tick[phase].get(tick, 0) + read_bytes + write_bytes)

    burst_reasons = []
    burst_summary = {}
    for phase in PHASES:
        start_tick, end_tick = bounds[phase]
        cov_issue = _coverage_complete(start_tick, end_tick, coverage[phase])
        if cov_issue == 'missing':
            burst_reasons.append(f'missing_{phase}_storage_coverage')
        elif cov_issue == 'incomplete':
            burst_reasons.append(f'incomplete_{phase}_storage_coverage')

        rec_read = record_data[phase]['storage_read_bytes']
        rec_write = record_data[phase]['storage_write_bytes']
        if rec_read is not None and phase_reads[phase] != rec_read:
            burst_reasons.append(f'{phase}_storage_read_mismatch')
        if rec_write is not None and phase_writes[phase] != rec_write:
            burst_reasons.append(f'{phase}_storage_write_mismatch')

        ordered_ticks = sorted(combined_by_tick[phase].items())
        peak = _peak_rolling_window_bytes(ordered_ticks, window_ticks)
        cap = phase_caps[phase]
        if cap is not None and peak > cap:
            burst_reasons.append(f'exceeded_{phase}_storage_burst_bytes')

        burst_summary[phase] = {
            'coverage_complete': cov_issue is None,
            'read_bytes_sum': phase_reads[phase],
            'write_bytes_sum': phase_writes[phase],
            'peak_window_bytes': peak,
        }

    hold_reasons = [*summary['hold_reasons'], *burst_reasons]
    return {
        **summary,
        'status': 'hold' if hold_reasons else 'ready',
        'hold_reasons': hold_reasons,
        'burst': {
            'window_ticks': window_ticks,
            'phases': burst_summary,
        },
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


class ServerStorageBurstTests(unittest.TestCase):
    @staticmethod
    def _base():
        sample = record()
        sample['cold_start']['storage_read_bytes'] = 100
        sample['cold_start']['storage_write_bytes'] = 20
        sample['steady_state']['storage_read_bytes'] = 0
        sample['steady_state']['storage_write_bytes'] = 0
        cap = limits()
        cap['max_cold_storage_read_bytes'] = 200
        cap['max_cold_storage_write_bytes'] = 100
        bounds = {'cold_start': (0, 30), 'steady_state': (30, 60)}
        cov = {'cold_start': [(0, 30)], 'steady_state': [(30, 60)]}
        burst = {
            'window_ticks': 10,
            'max_cold_burst_bytes': 60,
            'max_steady_burst_bytes': 10,
        }
        return sample, cap, bounds, cov, burst

    def test_optional_burst_limit_omitted_preserves_record_comparison(self):
        sample, cap, _, _, _ = self._base()
        expected = compare(sample, cap)
        result = compare_with_storage_bursts(sample, cap)
        self.assertEqual(result['status'], expected['status'])
        self.assertEqual(result['hold_reasons'], expected['hold_reasons'])
        self.assertIsNone(result['burst'])

    def test_identical_passing_totals_produce_different_burst_outcomes(self):
        sample, cap, bounds, cov, burst = self._base()
        # Both traces sum to cold_start read=100, write=20 (passing compare()).
        spread = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
        ]
        bursty = [
            {'tick': 9, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
        ]
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        spread_res = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=spread, coverage=cov)
        bursty_res = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=bursty, coverage=cov)

        self.assertEqual(spread_res['status'], 'ready')
        self.assertEqual(spread_res['hold_reasons'], [])
        self.assertEqual(spread_res['burst']['phases']['cold_start']['peak_window_bytes'], 60)

        self.assertEqual(bursty_res['status'], 'hold')
        self.assertEqual(bursty_res['hold_reasons'], ['exceeded_cold_start_storage_burst_bytes'])
        self.assertEqual(bursty_res['burst']['phases']['cold_start']['peak_window_bytes'], 120)
        self.assertEqual(
            spread_res['burst']['phases']['cold_start']['read_bytes_sum'],
            bursty_res['burst']['phases']['cold_start']['read_bytes_sum'])
        self.assertEqual(
            spread_res['burst']['phases']['cold_start']['write_bytes_sum'],
            bursty_res['burst']['phases']['cold_start']['write_bytes_sum'])

    def test_burst_straddling_adjacent_fixed_buckets_is_caught(self):
        sample, cap, bounds, cov, burst = self._base()
        # Fixed aligned buckets [0, 10) and [10, 20) each hold 60 bytes (<= 60),
        # but the rolling window [9, 19) holds 120 bytes (> 60).
        events = [
            {'tick': 9, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
        ]
        result = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=events, coverage=cov)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['exceeded_cold_start_storage_burst_bytes'])
        self.assertEqual(result['burst']['phases']['cold_start']['peak_window_bytes'], 120)

    def test_half_open_window_boundary_exact_limit_and_one_byte_over(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['cold_start']['storage_read_bytes'] = 100
        sample['cold_start']['storage_write_bytes'] = 0

        # Events at 0 and 10 are separated by exactly window_ticks=10: separate [0, 10) and [10, 20).
        separated = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 0},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 0},
        ]
        burst['max_cold_burst_bytes'] = 50
        res_exact = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=separated, coverage=cov)
        self.assertEqual(res_exact['status'], 'ready')
        self.assertEqual(res_exact['burst']['phases']['cold_start']['peak_window_bytes'], 50)

        # Events at 0 and 9 are 9 ticks apart (< 10): same half-open window [0, 10).
        together = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 0},
            {'tick': 9, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 0},
        ]
        burst['max_cold_burst_bytes'] = 100
        res_together_exact = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=together, coverage=cov)
        self.assertEqual(res_together_exact['status'], 'ready')
        self.assertEqual(res_together_exact['burst']['phases']['cold_start']['peak_window_bytes'], 100)

        burst['max_cold_burst_bytes'] = 99
        res_over = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=together, coverage=cov)
        self.assertEqual(res_over['status'], 'hold')
        self.assertEqual(res_over['hold_reasons'], ['exceeded_cold_start_storage_burst_bytes'])

    def test_simultaneous_transfers_are_combined(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['cold_start']['storage_read_bytes'] = 40
        sample['cold_start']['storage_write_bytes'] = 21
        events = [
            {'tick': 5, 'phase': 'cold_start', 'read_bytes': 20, 'write_bytes': 0},
            {'tick': 5, 'phase': 'cold_start', 'read_bytes': 20, 'write_bytes': 0},
            {'tick': 5, 'phase': 'cold_start', 'read_bytes': 0, 'write_bytes': 21},
        ]
        burst['max_cold_burst_bytes'] = 60
        result = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=events, coverage=cov)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['exceeded_cold_start_storage_burst_bytes'])
        self.assertEqual(result['burst']['phases']['cold_start']['peak_window_bytes'], 61)

    def test_independent_read_and_write_reconciliation_catches_mismatch_and_swap(self):
        sample, cap, bounds, cov, burst = self._base()
        # Same combined total (120) as record (read=100, write=20), but swapped/mismatched.
        swapped = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 20, 'write_bytes': 100},
        ]
        burst['max_cold_burst_bytes'] = 200
        result = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=swapped, coverage=cov)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'cold_start_storage_read_mismatch',
            'cold_start_storage_write_mismatch',
        ])

    def test_zero_activity_passes_with_complete_coverage_and_holds_when_missing(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['cold_start']['storage_read_bytes'] = 0
        sample['cold_start']['storage_write_bytes'] = 0
        burst['max_cold_burst_bytes'] = 0
        burst['max_steady_burst_bytes'] = 0

        ok = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=[], coverage=cov)
        self.assertEqual(ok['status'], 'ready')
        self.assertEqual(ok['burst']['phases']['cold_start']['peak_window_bytes'], 0)
        self.assertEqual(ok['burst']['phases']['steady_state']['peak_window_bytes'], 0)

        missing_cov = {'cold_start': None, 'steady_state': [(30, 60)]}
        missing = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=[], coverage=missing_cov)
        self.assertEqual(missing['status'], 'hold')
        self.assertEqual(missing['hold_reasons'], ['missing_cold_start_storage_coverage'])

        gapped_cov = {'cold_start': [(0, 10), (11, 30)], 'steady_state': [(30, 60)]}
        gapped = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=[], coverage=gapped_cov)
        self.assertEqual(gapped['status'], 'hold')
        self.assertEqual(gapped['hold_reasons'], ['incomplete_cold_start_storage_coverage'])

    def test_reversed_times_and_overlapping_phases_fail_closed(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['cold_start']['storage_read_bytes'] = 0
        sample['cold_start']['storage_write_bytes'] = 0

        with self.assertRaisesRegex(Invalid, 'reversed_phase_bounds'):
            compare_with_storage_bursts(
                sample, cap, burst_limits=burst,
                phase_bounds={'cold_start': (10, 5), 'steady_state': (10, 20)},
                events=[], coverage=cov)

        with self.assertRaisesRegex(Invalid, 'overlapping_phases'):
            compare_with_storage_bursts(
                sample, cap, burst_limits=burst,
                phase_bounds={'cold_start': (0, 31), 'steady_state': (30, 60)},
                events=[], coverage=cov)

        with self.assertRaisesRegex(Invalid, 'reversed_coverage_interval'):
            compare_with_storage_bursts(
                sample, cap, burst_limits=burst, phase_bounds=bounds,
                events=[], coverage={'cold_start': [(20, 10)], 'steady_state': [(30, 60)]})

        with self.assertRaisesRegex(Invalid, 'reversed_event_tick'):
            compare_with_storage_bursts(
                sample, cap, burst_limits=burst, phase_bounds=bounds,
                events=[
                    {'tick': 10, 'phase': 'cold_start', 'read_bytes': 0, 'write_bytes': 0},
                    {'tick': 9, 'phase': 'cold_start', 'read_bytes': 0, 'write_bytes': 0},
                ],
                coverage=cov)

    def test_cold_vs_steady_phase_attribution_and_half_open_boundary(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['cold_start']['storage_read_bytes'] = 0
        sample['cold_start']['storage_write_bytes'] = 0
        sample['steady_state']['storage_read_bytes'] = 11
        sample['steady_state']['storage_write_bytes'] = 0

        # Tick 30 is cold_start's exclusive end and steady_state's inclusive start.
        with self.assertRaisesRegex(Invalid, 'event_outside_phase'):
            compare_with_storage_bursts(
                sample, cap, burst_limits=burst, phase_bounds=bounds,
                events=[{'tick': 30, 'phase': 'cold_start', 'read_bytes': 11, 'write_bytes': 0}],
                coverage=cov)

        res = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=[{'tick': 30, 'phase': 'steady_state', 'read_bytes': 11, 'write_bytes': 0}],
            coverage=cov)
        self.assertEqual(res['status'], 'hold')
        self.assertEqual(res['hold_reasons'], ['exceeded_steady_state_storage_burst_bytes'])
        self.assertEqual(res['burst']['phases']['cold_start']['peak_window_bytes'], 0)
        self.assertEqual(res['burst']['phases']['steady_state']['peak_window_bytes'], 11)

    def test_existing_record_hold_stays_binding_when_burst_passes(self):
        sample, cap, bounds, cov, burst = self._base()
        sample['placement']['observed'] = 'cpu'  # contradictory + required mismatch
        events = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
        ]
        res = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=events, coverage=cov)
        self.assertEqual(res['status'], 'hold')
        self.assertEqual(res['hold_reasons'], [
            'contradictory_placement',
            'required_placement_mismatch',
        ])
        self.assertEqual(res['burst']['phases']['cold_start']['peak_window_bytes'], 60)

        missing_res = compare_with_storage_bursts(
            None, cap, burst_limits=burst, phase_bounds=bounds,
            events=events, coverage=cov)
        self.assertEqual(missing_res['status'], 'hold')
        self.assertEqual(missing_res['hold_reasons'], ['server_record_missing'])
        self.assertIsNone(missing_res['burst'])

    def test_inputs_are_not_mutated_by_burst_check(self):
        sample, cap, bounds, cov, burst = self._base()
        events = [
            {'tick': 0, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
            {'tick': 10, 'phase': 'cold_start', 'read_bytes': 50, 'write_bytes': 10},
        ]
        before = deepcopy((sample, cap, bounds, cov, burst, events))
        res = compare_with_storage_bursts(
            sample, cap, burst_limits=burst, phase_bounds=bounds,
            events=events, coverage=cov)
        self.assertEqual(res['status'], 'ready')
        self.assertEqual((sample, cap, bounds, cov, burst, events), before)


if __name__ == '__main__':
    unittest.main()
