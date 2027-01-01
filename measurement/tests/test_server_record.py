"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import MAX_COUNTER, compare


MEMORY_UNITS = {
    'B': 1,
    'KB': 1000,
    'MB': 1000**2,
    'GB': 1000**3,
    'KiB': 1024,
    'MiB': 1024**2,
    'GiB': 1024**3,
}

MEMORY_FIELD_CHECKS = (
    ('cold_start', 'server_ram_bytes', 'max_cold_server_ram_bytes', 'upper'),
    ('cold_start', 'accelerator_memory_bytes', 'max_cold_accelerator_memory_bytes', 'upper'),
    ('cold_start', 'available_headroom_bytes', 'min_cold_headroom_bytes', 'lower'),
    ('steady_state', 'server_ram_bytes', 'max_steady_server_ram_bytes', 'upper'),
    ('steady_state', 'accelerator_memory_bytes', 'max_steady_accelerator_memory_bytes', 'upper'),
    ('steady_state', 'available_headroom_bytes', 'min_steady_headroom_bytes', 'lower'),
)


def whole_unit_bounds(value, unit, rounding):
    """Return exact (lower, upper) byte bounds for one whole-unit reading.

    Supports explicitly defined decimal and binary units with 'exact' or
    'truncated' rounding. Missing values, missing or unknown units, unknown
    rounding conventions, or non-integer/negative readings return None.
    """
    if (type(value) is not int or value < 0 or
            type(unit) is not str or unit not in MEMORY_UNITS or
            type(rounding) is not str or rounding not in ('exact', 'truncated')):
        return None
    scale = MEMORY_UNITS[unit]
    lower = value * scale
    upper = lower if rounding == 'exact' else (value + 1) * scale - 1
    return (lower, upper)


def conservative_bound(value, unit, rounding, side):
    """Select the conservative representable byte bound, or None if unknown."""
    if side not in ('lower', 'upper'):
        return None
    bounds = whole_unit_bounds(value, unit, rounding)
    if bounds is None:
        return None
    chosen = bounds[0] if side == 'lower' else bounds[1]
    if not (0 <= chosen <= MAX_COUNTER):
        return None
    return chosen


def apply_whole_unit_readings(base_record, readings):
    """Return a copy of base_record with whole-unit memory readings converted."""
    converted = deepcopy(base_record)
    sides = {
        (phase, field): side
        for phase, field, _, side in MEMORY_FIELD_CHECKS
    }
    for phase, fields in readings.items():
        for field, (value, unit, rounding) in fields.items():
            converted[phase][field] = conservative_bound(
                value, unit, rounding, sides[(phase, field)])
    return converted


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


class ServerRecordWholeUnitTests(unittest.TestCase):
    def test_limit_inside_truncated_interval_holds_conservatively_and_rejects_optimistic_ready(self):
        for phase, field, limit_name, side in MEMORY_FIELD_CHECKS:
            with self.subTest(phase=phase, field=field):
                lower, upper = whole_unit_bounds(10, 'MiB', 'truncated')
                self.assertEqual((lower, upper), (10 * 1024**2, 11 * 1024**2 - 1))
                midpoint = (lower + upper) // 2
                self.assertTrue(lower < midpoint < upper)

                cap = limits()
                cap[limit_name] = midpoint
                base = record()
                readings = {phase: {field: (10, 'MiB', 'truncated')}}
                conservative = apply_whole_unit_readings(base, readings)
                self.assertEqual(conservative[phase][field], upper if side == 'upper' else lower)
                held = compare(conservative, cap)
                self.assertEqual(held['status'], 'hold')
                self.assertEqual(held['hold_reasons'], [f'insufficient_{phase}_{field}'])

                optimistic = deepcopy(base)
                optimistic[phase][field] = lower if side == 'upper' else upper
                self.assertEqual(compare(optimistic, cap)['status'], 'ready')

    def test_exact_inclusive_endpoints_for_peak_use_and_headroom(self):
        for phase, field, limit_name, side in MEMORY_FIELD_CHECKS:
            with self.subTest(phase=phase, field=field, rounding='truncated'):
                lower, upper = whole_unit_bounds(4, 'GiB', 'truncated')
                endpoint = upper if side == 'upper' else lower
                breach = endpoint - 1 if side == 'upper' else endpoint + 1
                readings = {phase: {field: (4, 'GiB', 'truncated')}}
                sample = apply_whole_unit_readings(record(), readings)

                cap = limits()
                cap[limit_name] = endpoint
                self.assertEqual(compare(sample, cap)['status'], 'ready')
                self.assertEqual(compare(sample, cap)['hold_reasons'], [])

                cap[limit_name] = breach
                result = compare(sample, cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_{phase}_{field}'])

            with self.subTest(phase=phase, field=field, rounding='exact'):
                exact = 4 * 1024**3
                self.assertEqual(whole_unit_bounds(4, 'GiB', 'exact'), (exact, exact))
                sample = apply_whole_unit_readings(record(), {phase: {field: (4, 'GiB', 'exact')}})
                cap = limits()
                cap[limit_name] = exact
                self.assertEqual(compare(sample, cap)['status'], 'ready')
                cap[limit_name] = exact - 1 if side == 'upper' else exact + 1
                self.assertEqual(compare(sample, cap)['hold_reasons'], [f'insufficient_{phase}_{field}'])

    def test_truncated_zero_is_conservative_for_peak_use_and_headroom(self):
        self.assertEqual(whole_unit_bounds(0, 'MiB', 'truncated'), (0, 1024**2 - 1))
        for phase, field, limit_name, side in MEMORY_FIELD_CHECKS:
            with self.subTest(phase=phase, field=field):
                sample = apply_whole_unit_readings(record(), {phase: {field: (0, 'MiB', 'truncated')}})
                cap = limits()
                if side == 'upper':
                    self.assertEqual(sample[phase][field], 1024**2 - 1)
                    cap[limit_name] = 0
                    held = compare(sample, cap)
                    self.assertEqual(held['status'], 'hold')
                    self.assertEqual(held['hold_reasons'], [f'insufficient_{phase}_{field}'])
                    cap[limit_name] = 1024**2 - 2
                    self.assertEqual(compare(sample, cap)['hold_reasons'], [f'insufficient_{phase}_{field}'])
                    cap[limit_name] = 1024**2 - 1
                    self.assertEqual(compare(sample, cap)['status'], 'ready')

                    optimistic = deepcopy(record())
                    optimistic[phase][field] = 0
                    cap[limit_name] = 0
                    self.assertEqual(compare(optimistic, cap)['status'], 'ready')
                else:
                    self.assertEqual(sample[phase][field], 0)
                    cap[limit_name] = 0
                    self.assertEqual(compare(sample, cap)['status'], 'ready')
                    cap[limit_name] = 1
                    held = compare(sample, cap)
                    self.assertEqual(held['status'], 'hold')
                    self.assertEqual(held['hold_reasons'], [f'insufficient_{phase}_{field}'])

                    optimistic = deepcopy(record())
                    optimistic[phase][field] = 1024**2 - 1
                    cap[limit_name] = 1
                    self.assertEqual(compare(optimistic, cap)['status'], 'ready')

    def test_decimal_and_binary_units_are_distinguished_exactly(self):
        unit_pairs = (
            ('KB', 'KiB', 1000, 1024),
            ('MB', 'MiB', 1000**2, 1024**2),
            ('GB', 'GiB', 1000**3, 1024**3),
        )
        for decimal_unit, binary_unit, decimal_bytes, binary_bytes in unit_pairs:
            with self.subTest(decimal=decimal_unit, binary=binary_unit):
                self.assertLess(decimal_bytes, binary_bytes)
                self.assertEqual(whole_unit_bounds(1, decimal_unit, 'exact'), (decimal_bytes, decimal_bytes))
                self.assertEqual(whole_unit_bounds(1, binary_unit, 'exact'), (binary_bytes, binary_bytes))
                self.assertEqual(whole_unit_bounds(1, decimal_unit, 'truncated'), (decimal_bytes, 2 * decimal_bytes - 1))
                self.assertEqual(whole_unit_bounds(1, binary_unit, 'truncated'), (binary_bytes, 2 * binary_bytes - 1))

                cap = limits()
                cap['max_cold_server_ram_bytes'] = decimal_bytes
                dec_peak = apply_whole_unit_readings(record(), {'cold_start': {'server_ram_bytes': (1, decimal_unit, 'exact')}})
                bin_peak = apply_whole_unit_readings(record(), {'cold_start': {'server_ram_bytes': (1, binary_unit, 'exact')}})
                self.assertEqual(compare(dec_peak, cap)['status'], 'ready')
                self.assertEqual(compare(bin_peak, cap)['hold_reasons'], ['insufficient_cold_start_server_ram_bytes'])

                cap = limits()
                cap['min_steady_headroom_bytes'] = binary_bytes
                dec_headroom = apply_whole_unit_readings(record(), {'steady_state': {'available_headroom_bytes': (1, decimal_unit, 'exact')}})
                bin_headroom = apply_whole_unit_readings(record(), {'steady_state': {'available_headroom_bytes': (1, binary_unit, 'exact')}})
                self.assertEqual(compare(dec_headroom, cap)['hold_reasons'], ['insufficient_steady_state_available_headroom_bytes'])
                self.assertEqual(compare(bin_headroom, cap)['status'], 'ready')

    def test_values_above_floating_point_precision_stay_exact(self):
        above_fp = 2**53 + 1
        self.assertEqual(float(above_fp), float(2**53))
        cap = limits()
        cap['max_cold_server_ram_bytes'] = 2**53
        sample = apply_whole_unit_readings(record(), {'cold_start': {'server_ram_bytes': (above_fp, 'B', 'exact')}})
        self.assertEqual(sample['cold_start']['server_ram_bytes'], above_fp)
        self.assertEqual(compare(sample, cap)['hold_reasons'], ['insufficient_cold_start_server_ram_bytes'])
        cap['max_cold_server_ram_bytes'] = above_fp
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        # Truncated MiB reading above 2**63 where float64 loses the bottom bits.
        mib_value = 2**43
        lower, upper = whole_unit_bounds(mib_value, 'MiB', 'truncated')
        self.assertEqual(lower, 2**63)
        self.assertEqual(upper, 2**63 + 2**20 - 1)
        self.assertLessEqual(upper, MAX_COUNTER)
        self.assertEqual(float(upper), float(upper - 1))

        peak = apply_whole_unit_readings(record(), {'steady_state': {'accelerator_memory_bytes': (mib_value, 'MiB', 'truncated')}})
        cap = limits()
        cap['max_steady_accelerator_memory_bytes'] = upper - 1
        self.assertEqual(compare(peak, cap)['hold_reasons'], ['insufficient_steady_state_accelerator_memory_bytes'])
        cap['max_steady_accelerator_memory_bytes'] = upper
        self.assertEqual(compare(peak, cap)['status'], 'ready')

        headroom = apply_whole_unit_readings(record(), {'steady_state': {'available_headroom_bytes': (mib_value, 'MiB', 'truncated')}})
        cap = limits()
        cap['min_steady_headroom_bytes'] = lower + 1
        self.assertEqual(compare(headroom, cap)['hold_reasons'], ['insufficient_steady_state_available_headroom_bytes'])
        cap['min_steady_headroom_bytes'] = lower
        self.assertEqual(compare(headroom, cap)['status'], 'ready')

    def test_missing_unit_unknown_rounding_and_unrepresentable_bounds_stay_unknown(self):
        # For MAX_COUNTER // 1000 in truncated KB, lower is representable while upper overflows.
        edge_kb = MAX_COUNTER // 1000
        edge_lower, edge_upper = whole_unit_bounds(edge_kb, 'KB', 'truncated')
        self.assertLessEqual(edge_lower, MAX_COUNTER)
        self.assertGreater(edge_upper, MAX_COUNTER)

        cases = (
            ('missing_unit_none', (10, None, 'exact'), 'upper'),
            ('missing_unit_empty', (10, '', 'truncated'), 'lower'),
            ('unknown_unit', (10, 'TB', 'exact'), 'upper'),
            ('subclass_unit', (10, EqualString('MiB'), 'exact'), 'upper'),
            ('missing_rounding', (10, 'MiB', None), 'upper'),
            ('unknown_rounding', (10, 'MiB', 'nearest'), 'lower'),
            ('subclass_rounding', (10, 'MiB', EqualString('truncated')), 'upper'),
            ('bool_value', (True, 'MiB', 'exact'), 'upper'),
            ('negative_value', (-1, 'MiB', 'exact'), 'lower'),
            ('overflow_exact_gib', ((MAX_COUNTER // 1024**3) + 1, 'GiB', 'exact'), 'lower'),
            ('overflow_truncated_upper_kb', (edge_kb, 'KB', 'truncated'), 'upper'),
        )
        for label, reading, side in cases:
            with self.subTest(case=label):
                phase, field = ('cold_start', 'server_ram_bytes') if side == 'upper' else ('steady_state', 'available_headroom_bytes')
                sample = apply_whole_unit_readings(record(), {phase: {field: reading}})
                self.assertIsNone(sample[phase][field])
                result = compare(sample, limits())
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])

        # The same truncated KB reading still yields a valid lower bound for headroom.
        sample = apply_whole_unit_readings(record(), {'cold_start': {'available_headroom_bytes': (edge_kb, 'KB', 'truncated')}})
        self.assertEqual(sample['cold_start']['available_headroom_bytes'], edge_lower)
        self.assertEqual(compare(sample, limits())['status'], 'ready')

    def test_independent_hold_reasons_survive_together_and_inputs_stay_unchanged(self):
        edge_kb = MAX_COUNTER // 1000
        base = record()
        base['placement']['observed'] = 'cpu'
        readings = {
            'cold_start': {
                'server_ram_bytes': (10, 'GiB', 'truncated'),
                'accelerator_memory_bytes': (4, None, 'truncated'),
                'available_headroom_bytes': (2, 'GiB', 'nearest'),
            },
            'steady_state': {
                'server_ram_bytes': (0, 'MiB', 'truncated'),
                'accelerator_memory_bytes': (edge_kb, 'KB', 'truncated'),
                'available_headroom_bytes': (500, 'MiB', 'truncated'),
            },
        }
        cap = limits()
        cap['max_cold_server_ram_bytes'] = 10 * 1024**3 + 1
        cap['max_steady_server_ram_bytes'] = 0
        cap['min_steady_headroom_bytes'] = 500 * 1024**2 + 1

        base_before = deepcopy(base)
        readings_before = deepcopy(readings)
        cap_before = deepcopy(cap)

        converted = apply_whole_unit_readings(base, readings)
        converted_before = deepcopy(converted)
        result = compare(converted, cap)

        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'missing_cold_start_accelerator_memory_bytes',
            'missing_cold_start_available_headroom_bytes',
            'insufficient_steady_state_server_ram_bytes',
            'missing_steady_state_accelerator_memory_bytes',
            'insufficient_steady_state_available_headroom_bytes',
            'contradictory_placement',
            'required_placement_mismatch',
        ])
        self.assertEqual(base, base_before)
        self.assertEqual(readings, readings_before)
        self.assertEqual(cap, cap_before)
        self.assertEqual(converted, converted_before)


if __name__ == '__main__':
    unittest.main()
