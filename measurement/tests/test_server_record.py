"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import compare, compare_shared_storage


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


def control_record():
    sample = record()
    sample['fixture_id'] = 'synthetic-control'
    sample['cold_start']['storage_read_bytes'] = 60_000_000
    sample['cold_start']['storage_write_bytes'] = 500_000
    sample['steady_state']['storage_read_bytes'] = 3_000_000
    sample['steady_state']['storage_write_bytes'] = 2_000_000
    return sample


def candidate_record():
    sample = record()
    sample['fixture_id'] = 'synthetic-candidate'
    sample['cold_start']['storage_read_bytes'] = 90_000_000
    sample['cold_start']['storage_write_bytes'] = 1_000_000
    sample['steady_state']['storage_read_bytes'] = 4_000_000
    sample['steady_state']['storage_write_bytes'] = 5_000_000
    return sample


def shared_storage_limits():
    return {
        'max_cold_storage_read_bytes': 150_000_000,
        'max_cold_storage_write_bytes': 1_500_000,
        'max_steady_storage_read_bytes': 7_000_000,
        'max_steady_storage_write_bytes': 7_000_000,
    }


SHARED_STORAGE_CHECKS = (
    ('cold_start', 'storage_read_bytes', 'max_cold_storage_read_bytes'),
    ('cold_start', 'storage_write_bytes', 'max_cold_storage_write_bytes'),
    ('steady_state', 'storage_read_bytes', 'max_steady_storage_read_bytes'),
    ('steady_state', 'storage_write_bytes', 'max_steady_storage_write_bytes'),
)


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


class SharedStorageComparisonTests(unittest.TestCase):
    def test_exact_fits_preserve_individual_summaries_and_closed_sanitized_output(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()

        result = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        self.assertEqual(set(result), {'status', 'records', 'shared_storage', 'hold_reasons'})
        self.assertEqual(set(result['records']), {'synthetic-control', 'synthetic-candidate'})
        self.assertEqual(result['records']['synthetic-control'], compare(control, cap))
        self.assertEqual(result['records']['synthetic-candidate'], compare(candidate, cap))
        self.assertEqual(set(result['shared_storage']), {'cold_start', 'steady_state'})
        self.assertEqual(result['shared_storage'], {
            'cold_start': {
                'storage_read_bytes': 150_000_000,
                'storage_write_bytes': 1_500_000,
            },
            'steady_state': {
                'storage_read_bytes': 7_000_000,
                'storage_write_bytes': 7_000_000,
            },
        })
        self.assertNotIn('promote', str(result).lower())
        self.assertNotIn('worker_rss_bytes', str(result))

        zero_control, zero_candidate = control_record(), candidate_record()
        zero_shared = shared_storage_limits()
        for phase, field, limit_name in SHARED_STORAGE_CHECKS:
            zero_control[phase][field] = 0
            zero_candidate[phase][field] = 0
            zero_shared[limit_name] = 0

        zero_result = compare_shared_storage(zero_control, zero_candidate, cap, zero_shared)
        self.assertEqual(zero_result['status'], 'ready')
        self.assertEqual(zero_result['hold_reasons'], [])
        for phase, field, _ in SHARED_STORAGE_CHECKS:
            total = zero_result['shared_storage'][phase][field]
            self.assertIs(type(total), int)
            self.assertEqual(total, 0)

    def test_one_byte_excess_in_each_phase_and_direction_stays_separate(self):
        expected_baseline = {
            'cold_start': {
                'storage_read_bytes': 150_000_000,
                'storage_write_bytes': 1_500_000,
            },
            'steady_state': {
                'storage_read_bytes': 7_000_000,
                'storage_write_bytes': 7_000_000,
            },
        }
        for phase, field, limit_name in SHARED_STORAGE_CHECKS:
            for bumped_role in ('control', 'candidate'):
                with self.subTest(phase=phase, field=field, bumped_role=bumped_role):
                    control, candidate = control_record(), candidate_record()
                    cap, shared = limits(), shared_storage_limits()
                    target = control if bumped_role == 'control' else candidate
                    target[phase][field] += 1

                    result = compare_shared_storage(control, candidate, cap, shared)
                    self.assertEqual(result['records']['synthetic-control']['status'], 'ready')
                    self.assertEqual(result['records']['synthetic-control']['hold_reasons'], [])
                    self.assertEqual(result['records']['synthetic-candidate']['status'], 'ready')
                    self.assertEqual(result['records']['synthetic-candidate']['hold_reasons'], [])
                    self.assertEqual(result['status'], 'hold')
                    self.assertEqual(result['hold_reasons'], [f'insufficient_shared_{phase}_{field}'])
                    for other_phase, other_field, _ in SHARED_STORAGE_CHECKS:
                        expected_total = expected_baseline[other_phase][other_field]
                        if (other_phase, other_field) == (phase, field):
                            expected_total = shared[limit_name] + 1
                        self.assertEqual(result['shared_storage'][other_phase][other_field], expected_total)

    def test_simultaneous_breaches_across_multiple_phases_and_directions(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()
        control['cold_start']['storage_read_bytes'] += 1
        candidate['steady_state']['storage_write_bytes'] += 1
        partial = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(partial['status'], 'hold')
        self.assertEqual(partial['records']['synthetic-control']['status'], 'ready')
        self.assertEqual(partial['records']['synthetic-candidate']['status'], 'ready')
        self.assertEqual(partial['hold_reasons'], [
            'insufficient_shared_cold_start_storage_read_bytes',
            'insufficient_shared_steady_state_storage_write_bytes',
        ])
        self.assertEqual(partial['shared_storage'], {
            'cold_start': {
                'storage_read_bytes': 150_000_001,
                'storage_write_bytes': 1_500_000,
            },
            'steady_state': {
                'storage_read_bytes': 7_000_000,
                'storage_write_bytes': 7_000_001,
            },
        })

        control, candidate = control_record(), candidate_record()
        for phase, field, _ in SHARED_STORAGE_CHECKS:
            control[phase][field] += 1
        all_four = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(all_four['status'], 'hold')
        self.assertEqual(all_four['records']['synthetic-control']['status'], 'ready')
        self.assertEqual(all_four['records']['synthetic-candidate']['status'], 'ready')
        self.assertEqual(all_four['hold_reasons'], [
            'insufficient_shared_cold_start_storage_read_bytes',
            'insufficient_shared_cold_start_storage_write_bytes',
            'insufficient_shared_steady_state_storage_read_bytes',
            'insufficient_shared_steady_state_storage_write_bytes',
        ])
        self.assertEqual(all_four['shared_storage'], {
            'cold_start': {
                'storage_read_bytes': 150_000_001,
                'storage_write_bytes': 1_500_001,
            },
            'steady_state': {
                'storage_read_bytes': 7_000_001,
                'storage_write_bytes': 7_000_001,
            },
        })

    def test_zero_versus_missing_keeps_unknown_separate_and_cannot_be_relaxed(self):
        maximum = 2**64 - 1
        expected_baseline = {
            'cold_start': {
                'storage_read_bytes': 150_000_000,
                'storage_write_bytes': 1_500_000,
            },
            'steady_state': {
                'storage_read_bytes': 7_000_000,
                'storage_write_bytes': 7_000_000,
            },
        }
        missing_cases = (
            (0, None, ['candidate_record_held']),
            (None, 0, ['control_record_held']),
            (1234, None, ['candidate_record_held']),
            (None, 1234, ['control_record_held']),
            (None, None, ['control_record_held', 'candidate_record_held']),
        )
        for phase, field, limit_name in SHARED_STORAGE_CHECKS:
            with self.subTest(phase=phase, field=field, case='zero_plus_zero'):
                control, candidate = control_record(), candidate_record()
                cap, shared = limits(), shared_storage_limits()
                control[phase][field] = 0
                candidate[phase][field] = 0
                shared[limit_name] = 0
                result = compare_shared_storage(control, candidate, cap, shared)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertIs(type(result['shared_storage'][phase][field]), int)
                self.assertEqual(result['shared_storage'][phase][field], 0)

            for control_value, candidate_value, lane_reasons in missing_cases:
                for relaxed in (False, True):
                    with self.subTest(phase=phase, field=field, control_value=control_value,
                                      candidate_value=candidate_value, relaxed=relaxed):
                        control, candidate = control_record(), candidate_record()
                        cap, shared = limits(), shared_storage_limits()
                        control[phase][field] = control_value
                        candidate[phase][field] = candidate_value
                        if relaxed:
                            shared[limit_name] = maximum
                            cap[limit_name] = maximum
                        result = compare_shared_storage(control, candidate, cap, shared)
                        self.assertEqual(result['status'], 'hold')
                        self.assertIsNone(result['shared_storage'][phase][field])
                        self.assertEqual(result['hold_reasons'],
                                         [f'missing_shared_{phase}_{field}', *lane_reasons])
                        self.assertEqual(
                            result['records']['synthetic-control'][phase][field],
                            control_value)
                        self.assertEqual(
                            result['records']['synthetic-candidate'][phase][field],
                            candidate_value)
                        for other_phase, other_field, _ in SHARED_STORAGE_CHECKS:
                            if (other_phase, other_field) != (phase, field):
                                self.assertEqual(
                                    result['shared_storage'][other_phase][other_field],
                                    expected_baseline[other_phase][other_field])

    def test_sums_at_and_beyond_single_counter_maximum(self):
        maximum = 2**64 - 1
        for phase, field, limit_name in SHARED_STORAGE_CHECKS:
            with self.subTest(phase=phase, field=field, case='exact_max'):
                control, candidate = control_record(), candidate_record()
                cap, shared = limits(), shared_storage_limits()
                cap[limit_name] = maximum
                shared[limit_name] = maximum
                control[phase][field] = maximum - 1
                candidate[phase][field] = 1
                result = compare_shared_storage(control, candidate, cap, shared)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result['records']['synthetic-control']['status'], 'ready')
                self.assertEqual(result['records']['synthetic-candidate']['status'], 'ready')
                self.assertEqual(result['shared_storage'][phase][field], maximum)

            with self.subTest(phase=phase, field=field, case='one_over_max'):
                control, candidate = control_record(), candidate_record()
                cap, shared = limits(), shared_storage_limits()
                cap[limit_name] = maximum
                shared[limit_name] = maximum
                control[phase][field] = maximum - 1
                candidate[phase][field] = 2
                result = compare_shared_storage(control, candidate, cap, shared)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_shared_{phase}_{field}'])
                self.assertEqual(result['records']['synthetic-control']['status'], 'ready')
                self.assertEqual(result['records']['synthetic-candidate']['status'], 'ready')
                self.assertEqual(result['shared_storage'][phase][field], 2**64)

            with self.subTest(phase=phase, field=field, case='double_max'):
                control, candidate = control_record(), candidate_record()
                cap, shared = limits(), shared_storage_limits()
                cap[limit_name] = maximum
                shared[limit_name] = maximum
                control[phase][field] = maximum
                candidate[phase][field] = maximum
                result = compare_shared_storage(control, candidate, cap, shared)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_shared_{phase}_{field}'])
                self.assertEqual(result['records']['synthetic-control']['status'], 'ready')
                self.assertEqual(result['records']['synthetic-candidate']['status'], 'ready')
                self.assertEqual(result['shared_storage'][phase][field], 2 * maximum)
                self.assertEqual(json.loads(json.dumps(result)), result)

    def test_invalid_shared_storage_limits_fail_closed(self):
        maximum = 2**64 - 1
        bad_counters = (-1, maximum + 1, True, False, None, 0.0, '10')
        for _, _, limit_name in SHARED_STORAGE_CHECKS:
            for bad_value in bad_counters:
                with self.subTest(limit_name=limit_name, bad_value=bad_value):
                    shared = shared_storage_limits()
                    shared[limit_name] = bad_value
                    with self.assertRaises(Invalid) as raised:
                        compare_shared_storage(control_record(), candidate_record(), limits(), shared)
                    self.assertEqual(str(raised.exception), 'invalid_counter')
                    self.assertNotIn(limit_name, str(raised.exception))

            with self.subTest(limit_name=limit_name, case='missing'):
                shared = shared_storage_limits()
                del shared[limit_name]
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(control_record(), candidate_record(), limits(), shared)
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn(limit_name, str(raised.exception))

            with self.subTest(limit_name=limit_name, case='equal_string_key'):
                shared = shared_storage_limits()
                shared[EqualString(limit_name)] = shared.pop(limit_name)
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(control_record(), candidate_record(), limits(), shared)
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn(limit_name, str(raised.exception))

        shared = shared_storage_limits()
        shared['private_shared'] = 'sentinel-shared'
        with self.assertRaises(Invalid) as raised:
            compare_shared_storage(control_record(), candidate_record(), limits(), shared)
        self.assertEqual(str(raised.exception), 'invalid_fields')
        self.assertNotIn('sentinel-shared', str(raised.exception))
        self.assertNotIn('private_shared', str(raised.exception))

        for bad_shared in (None, list(shared_storage_limits().items())):
            with self.subTest(bad_shared=type(bad_shared).__name__):
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(control_record(), candidate_record(), limits(), bad_shared)
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_invalid_per_record_limits_fail_closed_before_records_and_shared_limits(self):
        record_pairs = (
            ('valid_pair', control_record, candidate_record),
            ('missing_records', lambda: None, lambda: None),
            ('duplicate_roles', control_record, control_record),
        )
        for pair_name, make_first, make_second in record_pairs:
            with self.subTest(pair=pair_name, case='bad_counter'):
                cap = limits()
                cap['max_cold_start_ms'] = True
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(make_first(), make_second(), cap, None)
                self.assertEqual(str(raised.exception), 'invalid_counter')

            with self.subTest(pair=pair_name, case='extra_field'):
                cap = limits()
                cap['private_limits'] = 'sentinel-limits'
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(make_first(), make_second(), cap, None)
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn('sentinel-limits', str(raised.exception))

            with self.subTest(pair=pair_name, case='equal_string_key'):
                cap = limits()
                cap[EqualString('max_cold_start_ms')] = cap.pop('max_cold_start_ms')
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(make_first(), make_second(), cap, None)
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn('max_cold_start_ms', str(raised.exception))

        bad_shared = shared_storage_limits()
        bad_shared['max_cold_storage_read_bytes'] = -1
        with self.assertRaises(Invalid) as raised:
            compare_shared_storage(None, None, limits(), bad_shared)
        self.assertEqual(str(raised.exception), 'invalid_counter')

    def test_missing_duplicate_and_malformed_records_fail_closed(self):
        for name, first, second in (
                ('first_missing', None, candidate_record()),
                ('second_missing', control_record(), None),
                ('both_missing', None, None)):
            with self.subTest(case=name):
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(first, second, limits(), shared_storage_limits())
                self.assertEqual(str(raised.exception), 'server_record_missing')

        for name, first, second in (
                ('duplicate_control', control_record(), control_record()),
                ('duplicate_candidate', candidate_record(), candidate_record())):
            with self.subTest(case=name):
                with self.assertRaises(Invalid) as raised:
                    compare_shared_storage(first, second, limits(), shared_storage_limits())
                self.assertEqual(str(raised.exception), 'distinct_fixture_roles_required')

        def with_private_field(sample):
            sample['private_field'] = 'sentinel-record'
            return sample

        def with_bad_schema(sample):
            sample['schema'] = 'lab/server-record/sentinel-schema'
            return sample

        def with_unexpected_fixture(sample):
            sample['fixture_id'] = 'sentinel-host-id'
            return sample

        malformed_cases = (
            ('private_field', with_private_field, 'invalid_fields', 'sentinel-record'),
            ('bad_schema', with_bad_schema, 'unsupported_schema', 'sentinel-schema'),
            ('unexpected_fixture', with_unexpected_fixture, 'unexpected_fixture_id', 'sentinel-host-id'),
        )
        for case_name, mutate, expected_reason, sentinel in malformed_cases:
            for position in ('first', 'second'):
                with self.subTest(case=case_name, position=position):
                    control, candidate = control_record(), candidate_record()
                    if position == 'first':
                        first, second = mutate(control), candidate
                    else:
                        first, second = control, mutate(candidate)
                    with self.assertRaises(Invalid) as raised:
                        compare_shared_storage(first, second, limits(), shared_storage_limits())
                    self.assertEqual(str(raised.exception), expected_reason)
                    self.assertNotIn(sentinel, str(raised.exception))

    def test_reversed_input_order_produces_identical_results(self):
        scenarios = []

        scenarios.append(('ready', control_record(), candidate_record(),
                          limits(), shared_storage_limits()))

        c_over, k_over = control_record(), candidate_record()
        c_over['cold_start']['storage_read_bytes'] += 1
        k_over['steady_state']['storage_write_bytes'] += 1
        scenarios.append(('shared_exceeded', c_over, k_over, limits(), shared_storage_limits()))

        c_unk, k_unk = control_record(), candidate_record()
        k_unk['cold_start']['storage_write_bytes'] = None
        scenarios.append(('unknown_one_lane', c_unk, k_unk, limits(), shared_storage_limits()))

        c_held, k_ok = control_record(), candidate_record()
        c_held['steady_state']['throttling'] = True
        scenarios.append(('control_individually_held', c_held, k_ok,
                          limits(), shared_storage_limits()))

        c_ok, k_held = control_record(), candidate_record()
        cap_k, shared_k = limits(), shared_storage_limits()
        k_held['cold_start']['storage_read_bytes'] = cap_k['max_cold_storage_read_bytes'] + 1
        shared_k['max_cold_storage_read_bytes'] = 300_000_000
        scenarios.append(('candidate_individually_held', c_ok, k_held, cap_k, shared_k))

        for name, control, candidate, cap, shared in scenarios:
            with self.subTest(scenario=name):
                forward = compare_shared_storage(control, candidate, cap, shared)
                reversed_result = compare_shared_storage(candidate, control, cap, shared)
                self.assertEqual(forward, reversed_result)

    def test_individually_held_control_holds_shared_comparison_while_preserving_totals(self):
        cases = (
            ('throttled', lambda sample: sample['steady_state'].__setitem__('throttling', True),
             ['steady_state_throttled']),
            ('contradictory_placement',
             lambda sample: sample.__setitem__('placement', {'configured': 'none', 'observed': 'accelerator'}),
             ['contradictory_placement']),
        )
        for name, mutate, expected_control_reasons in cases:
            with self.subTest(case=name):
                control, candidate = control_record(), candidate_record()
                cap, shared = limits(), shared_storage_limits()
                mutate(control)
                result = compare_shared_storage(control, candidate, cap, shared)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], ['control_record_held'])
                self.assertEqual(result['records']['synthetic-control'], compare(control, cap))
                self.assertEqual(result['records']['synthetic-control']['status'], 'hold')
                self.assertEqual(result['records']['synthetic-control']['hold_reasons'],
                                 expected_control_reasons)
                self.assertEqual(result['records']['synthetic-candidate'], compare(candidate, cap))
                self.assertEqual(result['records']['synthetic-candidate']['status'], 'ready')
                self.assertEqual(result['shared_storage'], {
                    'cold_start': {
                        'storage_read_bytes': 150_000_000,
                        'storage_write_bytes': 1_500_000,
                    },
                    'steady_state': {
                        'storage_read_bytes': 7_000_000,
                        'storage_write_bytes': 7_000_000,
                    },
                })

    def test_individually_held_candidate_for_storage_limit_holds_even_when_shared_fits(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()
        control['cold_start']['storage_read_bytes'] = 10_000_000
        candidate['cold_start']['storage_read_bytes'] = cap['max_cold_storage_read_bytes'] + 1
        shared['max_cold_storage_read_bytes'] = 200_000_000

        result = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['candidate_record_held'])
        self.assertEqual(result['records']['synthetic-control']['status'], 'ready')
        self.assertEqual(result['records']['synthetic-candidate']['status'], 'hold')
        self.assertEqual(result['records']['synthetic-candidate']['hold_reasons'],
                         ['insufficient_cold_start_storage_read_bytes'])
        self.assertEqual(result['shared_storage']['cold_start']['storage_read_bytes'],
                         110_000_001)

    def test_both_lanes_individually_held_and_shared_breach_reason_order(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()
        control['cold_start']['throttling'] = True
        candidate['steady_state']['throttling'] = True
        both_held = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(both_held['status'], 'hold')
        self.assertEqual(both_held['hold_reasons'], [
            'control_record_held',
            'candidate_record_held',
        ])

        control['cold_start']['storage_read_bytes'] += 1
        candidate['steady_state']['storage_read_bytes'] = None
        combined = compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual(combined['status'], 'hold')
        self.assertEqual(combined['hold_reasons'], [
            'insufficient_shared_cold_start_storage_read_bytes',
            'missing_shared_steady_state_storage_read_bytes',
            'control_record_held',
            'candidate_record_held',
        ])
        self.assertEqual(combined['shared_storage']['cold_start']['storage_read_bytes'], 150_000_001)
        self.assertIsNone(combined['shared_storage']['steady_state']['storage_read_bytes'])

    def test_inputs_unchanged_across_ready_held_and_invalid_calls(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()
        orig = (deepcopy(control), deepcopy(candidate), deepcopy(cap), deepcopy(shared))
        compare_shared_storage(control, candidate, cap, shared)
        self.assertEqual((control, candidate, cap, shared), orig)

        control_held, candidate_held = control_record(), candidate_record()
        control_held['cold_start']['storage_read_bytes'] += 1
        candidate_held['steady_state']['throttling'] = True
        orig_held = (deepcopy(control_held), deepcopy(candidate_held), deepcopy(cap), deepcopy(shared))
        compare_shared_storage(control_held, candidate_held, cap, shared)
        self.assertEqual((control_held, candidate_held, cap, shared), orig_held)

        bad_shared = shared_storage_limits()
        bad_shared['max_cold_storage_read_bytes'] = -1
        orig_bad_shared = (deepcopy(control), deepcopy(candidate), deepcopy(cap), deepcopy(bad_shared))
        with self.assertRaises(Invalid):
            compare_shared_storage(control, candidate, cap, bad_shared)
        self.assertEqual((control, candidate, cap, bad_shared), orig_bad_shared)

        dup_first, dup_second = control_record(), control_record()
        orig_dup = (deepcopy(dup_first), deepcopy(dup_second), deepcopy(cap), deepcopy(shared))
        with self.assertRaises(Invalid):
            compare_shared_storage(dup_first, dup_second, cap, shared)
        self.assertEqual((dup_first, dup_second, cap, shared), orig_dup)

    def test_returned_summary_mutation_does_not_change_inputs_or_comparisons(self):
        control, candidate = control_record(), candidate_record()
        cap, shared = limits(), shared_storage_limits()
        orig = (deepcopy(control), deepcopy(candidate), deepcopy(cap), deepcopy(shared))

        baseline = compare_shared_storage(control, candidate, cap, shared)
        expected = deepcopy(baseline)

        baseline['records']['synthetic-control']['placement']['observed'] = 'cpu'
        baseline['records']['synthetic-control']['cold_start']['storage_read_bytes'] = 999
        baseline['records']['synthetic-control']['steady_state']['storage_write_bytes'] = 999
        baseline['records']['synthetic-control']['hold_reasons'].append('sentinel-control')
        baseline['records']['synthetic-candidate']['cold_start']['duration_ms'] = 999
        baseline['records']['synthetic-candidate']['hold_reasons'].append('sentinel-candidate')
        baseline['shared_storage']['cold_start']['storage_read_bytes'] = 999
        baseline['shared_storage']['steady_state']['storage_write_bytes'] = 999
        baseline['hold_reasons'].append('sentinel-shared')

        self.assertEqual((control, candidate, cap, shared), orig)
        self.assertEqual(compare_shared_storage(control, candidate, cap, shared), expected)

    def test_json_roundtrip_preserves_ready_held_unknown_zero_and_large_totals(self):
        maximum = 2**64 - 1

        c_zero, k_zero = control_record(), candidate_record()
        shared_zero = shared_storage_limits()
        for phase, field, limit_name in SHARED_STORAGE_CHECKS:
            c_zero[phase][field] = 0
            k_zero[phase][field] = 0
            shared_zero[limit_name] = 0

        c_held, k_held = control_record(), candidate_record()
        c_held['cold_start']['storage_read_bytes'] += 1

        c_unk, k_unk = control_record(), candidate_record()
        k_unk['steady_state']['storage_write_bytes'] = None

        c_big, k_big = control_record(), candidate_record()
        cap_big, shared_big = limits(), shared_storage_limits()
        cap_big['max_cold_storage_read_bytes'] = maximum
        shared_big['max_cold_storage_read_bytes'] = maximum
        c_big['cold_start']['storage_read_bytes'] = maximum
        k_big['cold_start']['storage_read_bytes'] = maximum

        cases = (
            ('ready', control_record(), candidate_record(), limits(), shared_storage_limits()),
            ('zero', c_zero, k_zero, limits(), shared_zero),
            ('held', c_held, k_held, limits(), shared_storage_limits()),
            ('unknown', c_unk, k_unk, limits(), shared_storage_limits()),
            ('beyond_max_counter', c_big, k_big, cap_big, shared_big),
        )
        for name, control, candidate, cap, shared in cases:
            with self.subTest(case=name):
                summary = compare_shared_storage(control, candidate, cap, shared)
                restored = json.loads(json.dumps(summary))
                self.assertEqual(restored, summary)


if __name__ == '__main__':
    unittest.main()
