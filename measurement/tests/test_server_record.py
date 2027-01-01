"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid, require
from measurement.tests.server_record import compare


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


MAX_STORAGE_OP_COUNTER = 2**64 - 1
STORAGE_OP_PHASES = ('cold_start', 'steady_state')
STORAGE_OP_FIELDS = frozenset(('storage_read_ops', 'storage_write_ops'))
STORAGE_OP_LIMIT_FIELDS = frozenset((
    'max_cold_storage_read_ops',
    'max_cold_storage_write_ops',
    'max_steady_storage_read_ops',
    'max_steady_storage_write_ops',
))
SHARED_OP_LIMIT_FIELDS = frozenset((
    'max_shared_storage_read_ops',
    'max_shared_storage_write_ops',
))


def _check_op_fields(value, expected_fields):
    require(type(value) is dict and all(type(name) is str for name in value),
            'invalid_fields')
    require(value.keys() == expected_fields, 'invalid_fields')


def _check_op_counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_STORAGE_OP_COUNTER),
            'invalid_counter')


def _validate_op_limits(op_limits):
    _check_op_fields(op_limits, STORAGE_OP_LIMIT_FIELDS)
    for name in STORAGE_OP_LIMIT_FIELDS:
        _check_op_counter(op_limits[name], nullable=False)


def _validate_op_counts(op_counts):
    _check_op_fields(op_counts, frozenset(STORAGE_OP_PHASES))
    for phase in STORAGE_OP_PHASES:
        _check_op_fields(op_counts[phase], STORAGE_OP_FIELDS)
        for field in STORAGE_OP_FIELDS:
            _check_op_counter(op_counts[phase][field], nullable=True)


def evaluate_storage_ops(summary, op_counts, op_limits):
    """Optional in-memory policy checking read/write operation counts alongside bytes.

    Extends an existing compare() summary without modifying server_record.py,
    collecting host data, calling services, or making throughput claims.
    """
    _validate_op_limits(op_limits)
    reasons = list(summary['hold_reasons'])
    if op_counts is None:
        reasons.append('storage_op_counts_missing')
        storage_ops = None
    else:
        _validate_op_counts(op_counts)
        checks = (
            ('cold_start', 'storage_read_ops', 'max_cold_storage_read_ops'),
            ('cold_start', 'storage_write_ops', 'max_cold_storage_write_ops'),
            ('steady_state', 'storage_read_ops', 'max_steady_storage_read_ops'),
            ('steady_state', 'storage_write_ops', 'max_steady_storage_write_ops'),
        )
        for phase, field, limit_name in checks:
            value = op_counts[phase][field]
            if value is None:
                reasons.append(f'missing_{phase}_{field}')
            elif value > op_limits[limit_name]:
                reasons.append(f'insufficient_{phase}_{field}')
        storage_ops = {
            phase: {field: op_counts[phase][field] for field in sorted(STORAGE_OP_FIELDS)}
            for phase in STORAGE_OP_PHASES
        }
    return {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': summary['fixture_id'],
        'placement': deepcopy(summary['placement']),
        'cold_start': deepcopy(summary['cold_start']),
        'steady_state': deepcopy(summary['steady_state']),
        'storage_ops': storage_ops,
        'hold_reasons': reasons,
    }


def evaluate_shared_storage_ops(member_results, shared_limits, *, interval_ms):
    """Check combined steady-state read/write operation counts over one declared interval."""
    require(type(interval_ms) is int and 1 <= interval_ms <= MAX_STORAGE_OP_COUNTER,
            'invalid_interval')
    _check_op_fields(shared_limits, SHARED_OP_LIMIT_FIELDS)
    for name in SHARED_OP_LIMIT_FIELDS:
        _check_op_counter(shared_limits[name], nullable=False)
    require(type(member_results) in (list, tuple) and len(member_results) >= 1,
            'invalid_members')

    reasons = []
    for member in member_results:
        reasons.extend(member['hold_reasons'])

    totals = {}
    for field, limit_name in (
        ('storage_read_ops', 'max_shared_storage_read_ops'),
        ('storage_write_ops', 'max_shared_storage_write_ops'),
    ):
        values = []
        missing = False
        for member in member_results:
            ops = member['storage_ops']
            if ops is None or ops['steady_state'][field] is None:
                missing = True
                break
            values.append(ops['steady_state'][field])
        if missing:
            totals[field] = None
            reasons.append(f'missing_shared_steady_state_{field}')
        else:
            total = sum(values)
            totals[field] = total
            if total > shared_limits[limit_name]:
                reasons.append(f'insufficient_shared_steady_state_{field}')

    return {
        'status': 'hold' if reasons else 'ready',
        'interval_ms': interval_ms,
        'fixture_ids': [member['fixture_id'] for member in member_results],
        'shared_steady_state_ops': totals,
        'hold_reasons': reasons,
    }


def op_counts(cold_read=16, cold_write=4, steady_read=8, steady_write=2):
    return {
        'cold_start': {
            'storage_read_ops': cold_read,
            'storage_write_ops': cold_write,
        },
        'steady_state': {
            'storage_read_ops': steady_read,
            'storage_write_ops': steady_write,
        },
    }


def op_limits(cold_read=64, cold_write=16, steady_read=32, steady_write=8):
    return {
        'max_cold_storage_read_ops': cold_read,
        'max_cold_storage_write_ops': cold_write,
        'max_steady_storage_read_ops': steady_read,
        'max_steady_storage_write_ops': steady_write,
    }


class StorageOperationBudgetTests(unittest.TestCase):
    def _equal_byte_record(self, fixture_id):
        sample = record()
        sample['fixture_id'] = fixture_id
        sample['cold_start']['storage_read_bytes'] = 16_777_216
        sample['cold_start']['storage_write_bytes'] = 1_048_576
        sample['steady_state']['storage_read_bytes'] = 8_388_608
        sample['steady_state']['storage_write_bytes'] = 2_097_152
        return sample

    def test_identical_byte_totals_with_different_op_counts_hold_many_small_ops(self):
        few_large_rec = self._equal_byte_record('synthetic-control')
        many_small_rec = self._equal_byte_record('synthetic-candidate')
        for phase in STORAGE_OP_PHASES:
            for field in ('storage_read_bytes', 'storage_write_bytes'):
                self.assertEqual(few_large_rec[phase][field], many_small_rec[phase][field])

        byte_cap = limits()
        few_summary = compare(few_large_rec, byte_cap)
        many_summary = compare(many_small_rec, byte_cap)
        self.assertEqual(few_summary['status'], 'ready')
        self.assertEqual(few_summary['hold_reasons'], [])
        self.assertEqual(many_summary['status'], 'ready')
        self.assertEqual(many_summary['hold_reasons'], [])

        cap = op_limits(cold_read=64, cold_write=16, steady_read=32, steady_write=8)
        few_ops = op_counts(cold_read=16, cold_write=4, steady_read=8, steady_write=2)
        many_ops = op_counts(cold_read=4096, cold_write=1024, steady_read=2048, steady_write=512)
        before = (deepcopy(few_summary), deepcopy(many_summary), deepcopy(few_ops),
                  deepcopy(many_ops), deepcopy(cap))

        few_result = evaluate_storage_ops(few_summary, few_ops, cap)
        many_result = evaluate_storage_ops(many_summary, many_ops, cap)

        self.assertEqual(few_result['status'], 'ready')
        self.assertEqual(few_result['hold_reasons'], [])
        self.assertEqual(few_result['storage_ops'], few_ops)
        self.assertEqual(many_result['status'], 'hold')
        self.assertEqual(many_result['hold_reasons'], [
            'insufficient_cold_start_storage_read_ops',
            'insufficient_cold_start_storage_write_ops',
            'insufficient_steady_state_storage_read_ops',
            'insufficient_steady_state_storage_write_ops',
        ])
        self.assertEqual(many_result['storage_ops'], many_ops)
        self.assertEqual((few_summary, many_summary, few_ops, many_ops, cap), before)

    def test_storage_op_count_equality_one_over_zero_and_missing(self):
        base_summary = compare(record(), limits())
        checks = (
            ('cold_start', 'storage_read_ops', 'max_cold_storage_read_ops'),
            ('cold_start', 'storage_write_ops', 'max_cold_storage_write_ops'),
            ('steady_state', 'storage_read_ops', 'max_steady_storage_read_ops'),
            ('steady_state', 'storage_write_ops', 'max_steady_storage_write_ops'),
        )
        for phase, field, limit_name in checks:
            with self.subTest(phase=phase, field=field, case='equality'):
                counts, cap = op_counts(), op_limits()
                cap[limit_name] = 137
                counts[phase][field] = 137
                result = evaluate_storage_ops(base_summary, counts, cap)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result['storage_ops'][phase][field], 137)

            with self.subTest(phase=phase, field=field, case='one_over'):
                counts, cap = op_counts(), op_limits()
                cap[limit_name] = 137
                counts[phase][field] = 138
                result = evaluate_storage_ops(base_summary, counts, cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_{phase}_{field}'])
                self.assertEqual(result['storage_ops'][phase][field], 138)

            with self.subTest(phase=phase, field=field, case='observed_zero'):
                counts, cap = op_counts(), op_limits()
                cap[limit_name] = 0
                counts[phase][field] = 0
                result = evaluate_storage_ops(base_summary, counts, cap)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result['storage_ops'][phase][field], 0)
                self.assertIsNotNone(result['storage_ops'][phase][field])

            with self.subTest(phase=phase, field=field, case='missing'):
                counts, cap = op_counts(), op_limits()
                cap[limit_name] = 0
                counts[phase][field] = None
                result = evaluate_storage_ops(base_summary, counts, cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])
                self.assertIsNone(result['storage_ops'][phase][field])

        omitted = evaluate_storage_ops(base_summary, None, op_limits())
        self.assertEqual(omitted['status'], 'hold')
        self.assertEqual(omitted['hold_reasons'], ['storage_op_counts_missing'])
        self.assertIsNone(omitted['storage_ops'])

    def test_independent_failures_preserve_existing_hold_reasons(self):
        sample = record()
        sample['cold_start']['storage_write_bytes'] = None
        sample['placement']['observed'] = 'cpu'
        existing_summary = compare(sample, limits())
        expected_existing = [
            'missing_cold_start_storage_write_bytes',
            'contradictory_placement',
            'required_placement_mismatch',
        ]
        self.assertEqual(existing_summary['hold_reasons'], expected_existing)

        counts = op_counts(cold_read=None, cold_write=0, steady_read=33, steady_write=8)
        cap = op_limits(cold_read=64, cold_write=16, steady_read=32, steady_write=8)
        result = evaluate_storage_ops(existing_summary, counts, cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], expected_existing + [
            'missing_cold_start_storage_read_ops',
            'insufficient_steady_state_storage_read_ops',
        ])
        self.assertIsNone(result['storage_ops']['cold_start']['storage_read_ops'])
        self.assertEqual(result['storage_ops']['cold_start']['storage_write_ops'], 0)
        self.assertEqual(result['storage_ops']['steady_state']['storage_read_ops'], 33)
        self.assertEqual(result['storage_ops']['steady_state']['storage_write_ops'], 8)
        self.assertEqual(existing_summary['hold_reasons'], expected_existing)

    def test_malformed_storage_op_counts_and_limits_fail_closed(self):
        base_summary = compare(record(), limits())
        maximum = MAX_STORAGE_OP_COUNTER

        # Boundary max uint64 is accepted.
        max_counts = op_counts(maximum, maximum, maximum, maximum)
        max_caps = op_limits(maximum, maximum, maximum, maximum)
        self.assertEqual(evaluate_storage_ops(base_summary, max_counts, max_caps)['status'], 'ready')

        bad_values = (-1, True, False, 1.5, '10', maximum + 1)
        for bad in bad_values:
            with self.subTest(target='counts', value=bad):
                counts = op_counts()
                counts['cold_start']['storage_read_ops'] = bad
                with self.assertRaises(Invalid):
                    evaluate_storage_ops(base_summary, counts, op_limits())
            with self.subTest(target='limits', value=bad):
                cap = op_limits()
                cap['max_steady_storage_write_ops'] = bad
                with self.assertRaises(Invalid):
                    evaluate_storage_ops(base_summary, op_counts(), cap)

        # Limits cannot be None.
        cap = op_limits()
        cap['max_cold_storage_read_ops'] = None
        with self.assertRaises(Invalid):
            evaluate_storage_ops(base_summary, op_counts(), cap)

        # Structural / EqualString failures.
        bad_counts_containers = [
            [],
            {'cold_start': op_counts()['cold_start']},
            {**op_counts(), 'extra': {}},
            {**op_counts(), 'cold_start': {'storage_read_ops': 1}},
            {**op_counts(), 'steady_state': {**op_counts()['steady_state'], 'extra': 0}},
            {EqualString('cold_start'): op_counts()['cold_start'],
             'steady_state': op_counts()['steady_state']},
            {'cold_start': {EqualString('storage_read_ops'): 1, 'storage_write_ops': 1},
             'steady_state': op_counts()['steady_state']},
        ]
        for bad in bad_counts_containers:
            with self.subTest(target='counts_structure', bad=bad):
                with self.assertRaises(Invalid):
                    evaluate_storage_ops(base_summary, bad, op_limits())

        bad_limit_containers = [
            [],
            {k: v for k, v in op_limits().items() if k != 'max_cold_storage_write_ops'},
            {**op_limits(), 'extra': 1},
            {**{k: v for k, v in op_limits().items() if k != 'max_cold_storage_read_ops'},
             EqualString('max_cold_storage_read_ops'): 10},
        ]
        for bad in bad_limit_containers:
            with self.subTest(target='limits_structure', bad=bad):
                with self.assertRaises(Invalid):
                    evaluate_storage_ops(base_summary, op_counts(), bad)

        with self.assertRaises(Invalid):
            evaluate_storage_ops(base_summary, None, bad_limit_containers[1])

    def test_shared_operation_allowance_control_fits_resident_pair_exhausts(self):
        interval_ms = 60_000
        control_rec = self._equal_byte_record('synthetic-control')
        candidate_rec = self._equal_byte_record('synthetic-candidate')
        control_summary = compare(control_rec, limits())
        candidate_summary = compare(candidate_rec, limits())

        # Both pass individually under their own per-record budgets.
        per_record_cap = op_limits(cold_read=64, cold_write=16, steady_read=40, steady_write=20)
        control_eval = evaluate_storage_ops(
            control_summary, op_counts(cold_read=16, cold_write=4, steady_read=30, steady_write=12),
            per_record_cap)
        candidate_eval = evaluate_storage_ops(
            candidate_summary, op_counts(cold_read=16, cold_write=4, steady_read=25, steady_write=11),
            per_record_cap)
        self.assertEqual(control_eval['status'], 'ready')
        self.assertEqual(candidate_eval['status'], 'ready')

        # Control alone fits shared allowance; resident pair exhausts both directions.
        shared_cap = {
            'max_shared_storage_read_ops': 54,   # 30 <= 54, 30 + 25 = 55 > 54
            'max_shared_storage_write_ops': 22,  # 12 <= 22, 12 + 11 = 23 > 22
        }
        alone = evaluate_shared_storage_ops([control_eval], shared_cap, interval_ms=interval_ms)
        self.assertEqual(alone['status'], 'ready')
        self.assertEqual(alone['interval_ms'], interval_ms)
        self.assertEqual(alone['shared_steady_state_ops'], {
            'storage_read_ops': 30,
            'storage_write_ops': 12,
        })
        self.assertEqual(alone['hold_reasons'], [])

        pair = evaluate_shared_storage_ops([control_eval, candidate_eval], shared_cap,
                                           interval_ms=interval_ms)
        self.assertEqual(pair['status'], 'hold')
        self.assertEqual(pair['interval_ms'], interval_ms)
        self.assertEqual(pair['fixture_ids'], ['synthetic-control', 'synthetic-candidate'])
        self.assertEqual(pair['shared_steady_state_ops'], {
            'storage_read_ops': 55,
            'storage_write_ops': 23,
        })
        self.assertEqual(pair['hold_reasons'], [
            'insufficient_shared_steady_state_storage_read_ops',
            'insufficient_shared_steady_state_storage_write_ops',
        ])

        # Exact shared equality fits.
        exact_cap = {'max_shared_storage_read_ops': 55, 'max_shared_storage_write_ops': 23}
        exact = evaluate_shared_storage_ops([control_eval, candidate_eval], exact_cap,
                                            interval_ms=interval_ms)
        self.assertEqual(exact['status'], 'ready')
        self.assertEqual(exact['hold_reasons'], [])

        # Unknown count in one member stays None and holds instead of counting as zero.
        unknown_candidate = evaluate_storage_ops(
            candidate_summary, op_counts(cold_read=16, cold_write=4, steady_read=None, steady_write=0),
            per_record_cap)
        self.assertEqual(unknown_candidate['hold_reasons'], ['missing_steady_state_storage_read_ops'])
        pair_unknown = evaluate_shared_storage_ops(
            [control_eval, unknown_candidate], exact_cap, interval_ms=interval_ms)
        self.assertEqual(pair_unknown['status'], 'hold')
        self.assertIsNone(pair_unknown['shared_steady_state_ops']['storage_read_ops'])
        self.assertEqual(pair_unknown['shared_steady_state_ops']['storage_write_ops'], 12)
        self.assertEqual(pair_unknown['hold_reasons'], [
            'missing_steady_state_storage_read_ops',
            'missing_shared_steady_state_storage_read_ops',
        ])

        # Invalid interval or shared limits fail closed.
        for bad_interval in (0, -1, True, 60.0):
            with self.subTest(bad_interval=bad_interval), self.assertRaises(Invalid):
                evaluate_shared_storage_ops([control_eval], shared_cap, interval_ms=bad_interval)
        for bad_cap in ({}, {'max_shared_storage_read_ops': True, 'max_shared_storage_write_ops': 1}):
            with self.subTest(bad_cap=bad_cap), self.assertRaises(Invalid):
                evaluate_shared_storage_ops([control_eval], bad_cap, interval_ms=interval_ms)


if __name__ == '__main__':
    unittest.main()
