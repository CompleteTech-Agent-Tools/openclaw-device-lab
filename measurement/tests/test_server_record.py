"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid, require
from measurement.tests.server_record import MAX_COUNTER, compare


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


_PINNED_PHASES = ('cold_start', 'steady_state')
_PINNED_PHASE_FIELDS = frozenset(('pinned_host_bytes', 'covered_by_server_ram'))
_PINNED_LIMIT_FIELDS = frozenset(('max_cold_pinned_host_bytes', 'max_steady_pinned_host_bytes'))
_PINNED_COVERAGE = frozenset(('included', 'disjoint', 'unknown'))
_PINNED_LIMIT_KEYS = {
    'cold_start': ('max_cold_pinned_host_bytes', 'max_cold_server_ram_bytes'),
    'steady_state': ('max_steady_pinned_host_bytes', 'max_steady_server_ram_bytes'),
}


def _exact_fields(value, fields):
    require(type(value) is dict and all(type(name) is str for name in value), 'invalid_fields')
    require(value.keys() == fields, 'invalid_fields')


def _pinned_counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER), 'invalid_counter')


def pinned_readings(cold_bytes=256_000_000, cold_coverage='included',
                    steady_bytes=0, steady_coverage='included'):
    return {
        'cold_start': {
            'pinned_host_bytes': cold_bytes,
            'covered_by_server_ram': cold_coverage,
        },
        'steady_state': {
            'pinned_host_bytes': steady_bytes,
            'covered_by_server_ram': steady_coverage,
        },
    }


def pinned_limits(max_cold=512_000_000, max_steady=128_000_000):
    return {
        'max_cold_pinned_host_bytes': max_cold,
        'max_steady_pinned_host_bytes': max_steady,
    }


def _validate_pinned_limits(cap):
    _exact_fields(cap, _PINNED_LIMIT_FIELDS)
    for name in _PINNED_LIMIT_FIELDS:
        _pinned_counter(cap[name], nullable=False)


def _validate_pinned_readings(readings):
    _exact_fields(readings, frozenset(_PINNED_PHASES))
    for phase in _PINNED_PHASES:
        entry = readings[phase]
        _exact_fields(entry, _PINNED_PHASE_FIELDS)
        _pinned_counter(entry['pinned_host_bytes'], nullable=True)
        coverage = entry['covered_by_server_ram']
        require(coverage is None or (type(coverage) is str and coverage in _PINNED_COVERAGE),
                'invalid_pinned_coverage')


def compare_with_pinned(base_record, base_limits, pinned, pin_limits):
    """Fixture-only comparison adding page-locked host buffer accounting.

    Uses server_record.compare for existing checks, preserves all of its holds,
    and keeps pinned-host evidence strictly local to tests.
    """
    _validate_pinned_limits(pin_limits)
    summary = compare(base_record, base_limits)
    reasons = list(summary['hold_reasons'])
    if pinned is None:
        reasons.append('missing_pinned_host_readings')
        return {
            'status': 'hold',
            'server_record': summary,
            'pinned_host': None,
            'hold_reasons': reasons,
        }
    _validate_pinned_readings(pinned)
    pinned_summary = {}
    for phase in _PINNED_PHASES:
        pin_limit_key, ram_limit_key = _PINNED_LIMIT_KEYS[phase]
        pin_limit = pin_limits[pin_limit_key]
        ram_limit = base_limits[ram_limit_key]
        reading = pinned[phase]
        pinned_bytes = reading['pinned_host_bytes']
        coverage = reading['covered_by_server_ram']
        phase_base = summary[phase]
        ram_bytes = None if phase_base is None else phase_base['server_ram_bytes']

        if pinned_bytes is None:
            reasons.append(f'missing_{phase}_pinned_host_bytes')
        elif pinned_bytes > pin_limit:
            reasons.append(f'insufficient_{phase}_pinned_host_bytes')

        effective_ram = None
        if coverage is None:
            reasons.append(f'missing_{phase}_pinned_host_coverage')
        elif coverage == 'unknown':
            reasons.append(f'unresolved_{phase}_pinned_host_overlap')
        elif pinned_bytes is not None and ram_bytes is not None:
            if coverage == 'included':
                effective_ram = ram_bytes
            else:
                effective_ram = ram_bytes + pinned_bytes
                if effective_ram > ram_limit:
                    reasons.append(f'insufficient_{phase}_combined_ram_bytes')

        pinned_summary[phase] = {
            'pinned_host_bytes': pinned_bytes,
            'covered_by_server_ram': coverage,
            'effective_server_ram_bytes': effective_ram,
        }

    return {
        'status': 'hold' if reasons else 'ready',
        'server_record': summary,
        'pinned_host': pinned_summary,
        'hold_reasons': reasons,
    }


def compare_shared_pinned(entries, shared_limit):
    """Compare simultaneous staging of multiple fixtures against a shared pinned limit."""
    _pinned_counter(shared_limit, nullable=False)
    results = [compare_with_pinned(rec, base_cap, pin, pin_cap)
               for rec, base_cap, pin, pin_cap in entries]
    reasons = []
    totals = {}
    for result in results:
        for reason in result['hold_reasons']:
            if reason not in reasons:
                reasons.append(reason)
    for phase in _PINNED_PHASES:
        total = 0
        missing = False
        for result in results:
            phase_pin = None if result['pinned_host'] is None else result['pinned_host'][phase]
            if phase_pin is None or phase_pin['pinned_host_bytes'] is None:
                missing = True
            else:
                total += phase_pin['pinned_host_bytes']
        if missing:
            totals[phase] = None
            reasons.append(f'missing_shared_{phase}_pinned_host_bytes')
        else:
            totals[phase] = total
            if total > shared_limit:
                reasons.append(f'insufficient_shared_{phase}_pinned_host_bytes')
    return {
        'status': 'hold' if reasons else 'ready',
        'total_pinned_host_bytes': totals,
        'entries': results,
        'hold_reasons': reasons,
    }


class PinnedHostBufferTests(unittest.TestCase):
    def test_exhausting_pinned_limit_holds_while_base_record_is_ready(self):
        sample, cap = record(), limits()
        pin = pinned_readings(cold_bytes=600_000_000, cold_coverage='included',
                              steady_bytes=0, steady_coverage='included')
        pin_cap = pinned_limits(max_cold=512_000_000, max_steady=128_000_000)

        base = compare(sample, cap)
        self.assertEqual(base['status'], 'ready')
        self.assertEqual(base['hold_reasons'], [])

        result = compare_with_pinned(sample, cap, pin, pin_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['server_record'], base)
        self.assertEqual(result['hold_reasons'], ['insufficient_cold_start_pinned_host_bytes'])
        self.assertEqual(result['pinned_host']['cold_start']['effective_server_ram_bytes'],
                         sample['cold_start']['server_ram_bytes'])

    def test_included_coverage_counts_pinned_bytes_once(self):
        sample, cap = record(), limits()
        sample['cold_start']['server_ram_bytes'] = 9_000_000_000
        cap['max_cold_server_ram_bytes'] = 10_000_000_000
        # 9e9 + 4e9 would exceed 10e9 if double-counted, but pinned bytes are already in RAM.
        pin = pinned_readings(cold_bytes=4_000_000_000, cold_coverage='included',
                              steady_bytes=0, steady_coverage='included')
        pin_cap = pinned_limits(max_cold=4_000_000_000, max_steady=0)

        result = compare_with_pinned(sample, cap, pin, pin_cap)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        self.assertEqual(result['pinned_host']['cold_start']['effective_server_ram_bytes'],
                         9_000_000_000)

    def test_disjoint_coverage_adds_pinned_bytes_before_ram_ceiling(self):
        sample, cap = record(), limits()
        sample['cold_start']['server_ram_bytes'] = 8_000_000_000
        cap['max_cold_server_ram_bytes'] = 10_000_000_000
        pin_cap = pinned_limits(max_cold=3_000_000_000, max_steady=0)

        exact = pinned_readings(cold_bytes=2_000_000_000, cold_coverage='disjoint',
                                steady_bytes=0, steady_coverage='disjoint')
        ok = compare_with_pinned(sample, cap, exact, pin_cap)
        self.assertEqual(ok['status'], 'ready')
        self.assertEqual(ok['hold_reasons'], [])
        self.assertEqual(ok['pinned_host']['cold_start']['effective_server_ram_bytes'],
                         10_000_000_000)

        over = pinned_readings(cold_bytes=2_000_000_001, cold_coverage='disjoint',
                               steady_bytes=0, steady_coverage='disjoint')
        held = compare_with_pinned(sample, cap, over, pin_cap)
        self.assertEqual(held['status'], 'hold')
        self.assertEqual(held['server_record']['status'], 'ready')
        self.assertEqual(held['hold_reasons'], ['insufficient_cold_start_combined_ram_bytes'])
        self.assertEqual(held['pinned_host']['cold_start']['effective_server_ram_bytes'],
                         10_000_000_001)

    def test_cold_staging_released_and_persistent_steady_buffers(self):
        sample, cap = record(), limits()
        pin_cap = pinned_limits(max_cold=2_000_000_000, max_steady=500_000_000)

        staged_then_released = pinned_readings(
            cold_bytes=2_000_000_000, cold_coverage='included',
            steady_bytes=0, steady_coverage='included')
        released = compare_with_pinned(sample, cap, staged_then_released, pin_cap)
        self.assertEqual(released['status'], 'ready')
        self.assertEqual(released['pinned_host']['cold_start']['pinned_host_bytes'], 2_000_000_000)
        self.assertEqual(released['pinned_host']['steady_state']['pinned_host_bytes'], 0)

        persistent_ok = pinned_readings(
            cold_bytes=500_000_000, cold_coverage='disjoint',
            steady_bytes=500_000_000, steady_coverage='disjoint')
        self.assertEqual(compare_with_pinned(sample, cap, persistent_ok, pin_cap)['status'], 'ready')

        persistent_over_pinned = pinned_readings(
            cold_bytes=500_000_000, cold_coverage='included',
            steady_bytes=500_000_001, steady_coverage='included')
        held_steady = compare_with_pinned(sample, cap, persistent_over_pinned, pin_cap)
        self.assertEqual(held_steady['status'], 'hold')
        self.assertEqual(held_steady['hold_reasons'], ['insufficient_steady_state_pinned_host_bytes'])

        sample_tight, cap_tight = record(), limits()
        sample_tight['steady_state']['server_ram_bytes'] = 8_800_000_000
        cap_tight['max_steady_server_ram_bytes'] = 9_000_000_000
        persistent_over_ram = pinned_readings(
            cold_bytes=0, cold_coverage='disjoint',
            steady_bytes=250_000_000, steady_coverage='disjoint')
        held_ram = compare_with_pinned(sample_tight, cap_tight, persistent_over_ram, pin_cap)
        self.assertEqual(held_ram['status'], 'hold')
        self.assertEqual(held_ram['hold_reasons'], ['insufficient_steady_state_combined_ram_bytes'])
        self.assertEqual(held_ram['pinned_host']['steady_state']['effective_server_ram_bytes'],
                         9_050_000_000)

    def test_unresolved_overlap_and_missing_readings_hold(self):
        sample, cap = record(), limits()
        pin_cap = pinned_limits(max_cold=1_000_000_000, max_steady=1_000_000_000)

        for coverage, expected_reason in (
                ('unknown', 'unresolved_cold_start_pinned_host_overlap'),
                (None, 'missing_cold_start_pinned_host_coverage')):
            with self.subTest(coverage=coverage):
                pin = pinned_readings(cold_bytes=0, cold_coverage=coverage,
                                      steady_bytes=0, steady_coverage='included')
                result = compare_with_pinned(sample, cap, pin, pin_cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [expected_reason])
                self.assertIsNone(result['pinned_host']['cold_start']['effective_server_ram_bytes'])

        missing_bytes = pinned_readings(cold_bytes=None, cold_coverage='included',
                                        steady_bytes=None, steady_coverage='disjoint')
        result = compare_with_pinned(sample, cap, missing_bytes, pin_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_pinned_host_bytes',
            'missing_steady_state_pinned_host_bytes',
        ])
        self.assertIsNone(result['pinned_host']['cold_start']['pinned_host_bytes'])
        self.assertIsNone(result['pinned_host']['steady_state']['pinned_host_bytes'])
        self.assertIsNone(result['pinned_host']['cold_start']['effective_server_ram_bytes'])
        self.assertIsNone(result['pinned_host']['steady_state']['effective_server_ram_bytes'])

        missing_all = compare_with_pinned(sample, cap, None, pin_cap)
        self.assertEqual(missing_all['status'], 'hold')
        self.assertEqual(missing_all['hold_reasons'], ['missing_pinned_host_readings'])
        self.assertIsNone(missing_all['pinned_host'])

    def test_zero_and_exact_inclusive_limits_including_counter_max(self):
        sample, cap = record(), limits()
        for coverage in ('included', 'disjoint'):
            with self.subTest(case='zero', coverage=coverage):
                pin = pinned_readings(cold_bytes=0, cold_coverage=coverage,
                                      steady_bytes=0, steady_coverage=coverage)
                result = compare_with_pinned(sample, cap, pin, pinned_limits(max_cold=0, max_steady=0))
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['pinned_host']['cold_start']['pinned_host_bytes'], 0)
                self.assertEqual(result['pinned_host']['steady_state']['pinned_host_bytes'], 0)

        sample['cold_start']['server_ram_bytes'] = MAX_COUNTER
        cap['max_cold_server_ram_bytes'] = MAX_COUNTER
        pin_max = pinned_readings(cold_bytes=MAX_COUNTER, cold_coverage='included',
                                  steady_bytes=0, steady_coverage='included')
        ok_max = compare_with_pinned(
            sample, cap, pin_max, pinned_limits(max_cold=MAX_COUNTER, max_steady=0))
        self.assertEqual(ok_max['status'], 'ready')
        self.assertEqual(ok_max['pinned_host']['cold_start']['pinned_host_bytes'], MAX_COUNTER)

        # Disjoint MAX_COUNTER + MAX_COUNTER must not overflow; it holds against the RAM ceiling.
        pin_disjoint = pinned_readings(cold_bytes=MAX_COUNTER, cold_coverage='disjoint',
                                       steady_bytes=0, steady_coverage='included')
        held_disjoint = compare_with_pinned(
            sample, cap, pin_disjoint, pinned_limits(max_cold=MAX_COUNTER, max_steady=0))
        self.assertEqual(held_disjoint['status'], 'hold')
        self.assertEqual(held_disjoint['hold_reasons'], ['insufficient_cold_start_combined_ram_bytes'])
        self.assertEqual(held_disjoint['pinned_host']['cold_start']['effective_server_ram_bytes'],
                         MAX_COUNTER + MAX_COUNTER)

    def test_preserves_existing_server_record_holds(self):
        sample, cap = record(), limits()
        sample['placement']['observed'] = 'cpu'
        sample['cold_start']['storage_write_bytes'] = None
        pin = pinned_readings(cold_bytes=128_000_000, cold_coverage='included',
                              steady_bytes=64_000_000, steady_coverage='included')
        pin_cap = pinned_limits(max_cold=256_000_000, max_steady=128_000_000)

        base = compare(sample, cap)
        self.assertEqual(base['status'], 'hold')

        result = compare_with_pinned(sample, cap, pin, pin_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], base['hold_reasons'])

        missing_base = compare_with_pinned(None, cap, pin, pin_cap)
        self.assertEqual(missing_base['status'], 'hold')
        self.assertEqual(missing_base['hold_reasons'], ['server_record_missing'])
        self.assertIsNone(missing_base['pinned_host']['cold_start']['effective_server_ram_bytes'])

        # Combine base holds with pinned holds without dropping either.
        over_pin = pinned_readings(cold_bytes=300_000_000, cold_coverage='unknown',
                                   steady_bytes=64_000_000, steady_coverage='included')
        combined = compare_with_pinned(sample, cap, over_pin, pin_cap)
        self.assertEqual(combined['hold_reasons'], base['hold_reasons'] + [
            'insufficient_cold_start_pinned_host_bytes',
            'unresolved_cold_start_pinned_host_overlap',
        ])

    def test_malformed_counters_coverage_and_closed_fields_fail_closed(self):
        sample, cap = record(), limits()
        good_pin, good_cap = pinned_readings(), pinned_limits()

        for bad_value in (True, False, -1, 1.5, '10', MAX_COUNTER + 1):
            with self.subTest(bad_counter=bad_value):
                bad_pin = deepcopy(good_pin)
                bad_pin['cold_start']['pinned_host_bytes'] = bad_value
                with self.assertRaises(Invalid):
                    compare_with_pinned(sample, cap, bad_pin, good_cap)

                bad_limit = deepcopy(good_cap)
                bad_limit['max_steady_pinned_host_bytes'] = bad_value
                with self.assertRaises(Invalid):
                    compare_with_pinned(sample, cap, good_pin, bad_limit)

        for bad_coverage in ('partial', EqualString('included'), True, 0):
            with self.subTest(bad_coverage=bad_coverage):
                bad_pin = deepcopy(good_pin)
                bad_pin['steady_state']['covered_by_server_ram'] = bad_coverage
                with self.assertRaises(Invalid) as raised:
                    compare_with_pinned(sample, cap, bad_pin, good_cap)
                self.assertEqual(str(raised.exception), 'invalid_pinned_coverage')

        # Extra/private fields and EqualString keys fail closed without leaking sentinels.
        private_pin = deepcopy(good_pin)
        private_pin['cold_start']['private_pinned'] = 'sentinel-pinned'
        with self.assertRaises(Invalid) as raised:
            compare_with_pinned(sample, cap, private_pin, good_cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')
        self.assertNotIn('sentinel-', str(raised.exception))

        subclass_limit = dict(good_cap)
        subclass_limit[EqualString('max_cold_pinned_host_bytes')] = subclass_limit.pop(
            'max_cold_pinned_host_bytes')
        with self.assertRaises(Invalid) as raised:
            compare_with_pinned(sample, cap, good_pin, subclass_limit)
        self.assertEqual(str(raised.exception), 'invalid_fields')

        # Missing pinned readings still validates operator limits.
        bad_limit = deepcopy(good_cap)
        bad_limit['max_cold_pinned_host_bytes'] = None
        with self.assertRaises(Invalid):
            compare_with_pinned(sample, cap, None, bad_limit)

    def test_control_fits_alone_but_simultaneous_staging_exceeds_shared_limit(self):
        cap = limits()
        shared_limit = 1_000_000_000

        control = record()
        control['fixture_id'] = 'synthetic-control'
        control_pin = pinned_readings(cold_bytes=600_000_000, cold_coverage='included',
                                      steady_bytes=0, steady_coverage='included')
        control_cap = pinned_limits(max_cold=shared_limit, max_steady=shared_limit)

        candidate = record()
        candidate['fixture_id'] = 'synthetic-candidate'
        candidate_pin = pinned_readings(cold_bytes=600_000_000, cold_coverage='disjoint',
                                        steady_bytes=200_000_000, steady_coverage='disjoint')
        candidate_cap = pinned_limits(max_cold=shared_limit, max_steady=shared_limit)

        # Each fixture fits alone within the shared limit.
        control_alone = compare_shared_pinned(
            [(control, cap, control_pin, control_cap)], shared_limit)
        candidate_alone = compare_shared_pinned(
            [(candidate, cap, candidate_pin, candidate_cap)], shared_limit)
        self.assertEqual(control_alone['status'], 'ready')
        self.assertEqual(candidate_alone['status'], 'ready')

        # Simultaneous cold staging exceeds the shared limit while steady state fits.
        both = compare_shared_pinned(
            [(control, cap, control_pin, control_cap),
             (candidate, cap, candidate_pin, candidate_cap)],
            shared_limit)
        self.assertEqual(both['status'], 'hold')
        self.assertEqual(both['total_pinned_host_bytes'], {
            'cold_start': 1_200_000_000,
            'steady_state': 200_000_000,
        })
        self.assertEqual(both['hold_reasons'], ['insufficient_shared_cold_start_pinned_host_bytes'])

        # Missing pinned reading in one entry holds the shared check instead of treating it as zero.
        unknown_candidate_pin = pinned_readings(
            cold_bytes=None, cold_coverage='included',
            steady_bytes=200_000_000, steady_coverage='disjoint')
        with_missing = compare_shared_pinned(
            [(control, cap, control_pin, control_cap),
             (candidate, cap, unknown_candidate_pin, candidate_cap)],
            shared_limit)
        self.assertEqual(with_missing['status'], 'hold')
        self.assertIsNone(with_missing['total_pinned_host_bytes']['cold_start'])
        self.assertIn('missing_cold_start_pinned_host_bytes', with_missing['hold_reasons'])
        self.assertIn('missing_shared_cold_start_pinned_host_bytes', with_missing['hold_reasons'])

    def test_pinned_comparison_is_deterministic_and_does_not_mutate_inputs(self):
        sample, cap = record(), limits()
        pin, pin_cap = pinned_readings(), pinned_limits()
        before = (deepcopy(sample), deepcopy(cap), deepcopy(pin), deepcopy(pin_cap))

        first = compare_with_pinned(sample, cap, pin, pin_cap)
        second = compare_with_pinned(deepcopy(sample), deepcopy(cap), deepcopy(pin), deepcopy(pin_cap))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual((sample, cap, pin, pin_cap), before)


if __name__ == '__main__':
    unittest.main()
