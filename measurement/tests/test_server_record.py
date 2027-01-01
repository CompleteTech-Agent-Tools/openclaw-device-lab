"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import check_swap_residency, compare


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


def swap_residency(cold_bytes=0, steady_bytes=0):
    return {
        'cold_start': {'peak_swap_bytes': cold_bytes},
        'steady_state': {'peak_swap_bytes': steady_bytes},
    }


def swap_limits(max_cold=0, max_steady=0):
    return {
        'max_cold_peak_swap_bytes': max_cold,
        'max_steady_peak_swap_bytes': max_steady,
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


class SwapResidencyTests(unittest.TestCase):
    def test_callers_without_swap_policy_remain_unchanged(self):
        result = compare(record(), limits())
        self.assertEqual(set(result), {'status', 'fixture_id', 'placement',
                                       'cold_start', 'steady_state', 'hold_reasons'})
        self.assertEqual(result['status'], 'ready')

        sample = record()
        sample['swap_residency'] = swap_residency()
        with self.assertRaises(Invalid) as raised:
            compare(sample, limits())
        self.assertEqual(str(raised.exception), 'invalid_fields')

        cap = limits()
        cap['max_cold_peak_swap_bytes'] = 0
        with self.assertRaises(Invalid) as raised:
            compare(record(), cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_swap_zero_tolerance_exact_fit_and_one_byte_over(self):
        cases = (
            ('zero_tolerance_pass', 0, 0, 0, 0, 'ready', []),
            ('zero_tolerance_cold_over', 1, 0, 0, 0, 'hold',
             ['insufficient_cold_start_peak_swap_bytes']),
            ('zero_tolerance_steady_over', 0, 1, 0, 0, 'hold',
             ['insufficient_steady_state_peak_swap_bytes']),
            ('exact_fit_separate_ceilings', 4096, 8192, 4096, 8192, 'ready', []),
            ('cold_one_byte_over', 4097, 8192, 4096, 8192, 'hold',
             ['insufficient_cold_start_peak_swap_bytes']),
            ('steady_one_byte_over', 4096, 8193, 4096, 8192, 'hold',
             ['insufficient_steady_state_peak_swap_bytes']),
            ('both_one_byte_over', 4097, 8193, 4096, 8192, 'hold',
             ['insufficient_cold_start_peak_swap_bytes',
              'insufficient_steady_state_peak_swap_bytes']),
        )
        for name, cold, steady, max_cold, max_steady, status, reasons in cases:
            with self.subTest(case=name):
                swap = swap_residency(cold, steady)
                caps = swap_limits(max_cold, max_steady)
                standalone = check_swap_residency(swap, caps)
                self.assertEqual(standalone['status'], status)
                self.assertEqual(standalone['hold_reasons'], reasons)
                self.assertEqual(standalone['cold_start']['peak_swap_bytes'], cold)
                self.assertEqual(standalone['steady_state']['peak_swap_bytes'], steady)

                combined = compare(record(), limits(), swap_residency=swap, swap_limits=caps)
                self.assertEqual(combined['status'], status)
                self.assertEqual(combined['hold_reasons'], reasons)
                self.assertEqual(combined['swap_residency'], standalone)

    def test_swap_missing_evidence_preserves_unknowns(self):
        caps = swap_limits(0, 0)
        missing = check_swap_residency(None, caps)
        self.assertEqual(missing, {
            'status': 'hold',
            'cold_start': None,
            'steady_state': None,
            'hold_reasons': ['swap_residency_missing'],
        })

        cold_missing = compare(record(), limits(),
                               swap_residency=swap_residency(None, 0),
                               swap_limits=caps)
        self.assertEqual(cold_missing['status'], 'hold')
        self.assertEqual(cold_missing['hold_reasons'], ['missing_cold_start_peak_swap_bytes'])
        self.assertIsNone(cold_missing['swap_residency']['cold_start']['peak_swap_bytes'])
        self.assertEqual(cold_missing['swap_residency']['steady_state']['peak_swap_bytes'], 0)

        steady_missing = compare(record(), limits(),
                                 swap_residency=swap_residency(0, None),
                                 swap_limits=caps)
        self.assertEqual(steady_missing['status'], 'hold')
        self.assertEqual(steady_missing['hold_reasons'], ['missing_steady_state_peak_swap_bytes'])
        self.assertEqual(steady_missing['swap_residency']['cold_start']['peak_swap_bytes'], 0)
        self.assertIsNone(steady_missing['swap_residency']['steady_state']['peak_swap_bytes'])

        both_missing = compare(record(), limits(),
                               swap_residency=swap_residency(None, None),
                               swap_limits=caps)
        self.assertEqual(both_missing['status'], 'hold')
        self.assertEqual(both_missing['hold_reasons'], [
            'missing_cold_start_peak_swap_bytes',
            'missing_steady_state_peak_swap_bytes',
        ])
        self.assertIsNone(both_missing['swap_residency']['cold_start']['peak_swap_bytes'])
        self.assertIsNone(both_missing['swap_residency']['steady_state']['peak_swap_bytes'])

        with self.assertRaises(Invalid) as raised:
            compare(record(), limits(), swap_residency=swap_residency(0, 0))
        self.assertEqual(str(raised.exception), 'missing_swap_limits')

    def test_identical_zero_io_records_differ_only_by_swap_occupancy(self):
        base = record()
        base['cold_start']['storage_read_bytes'] = 0
        base['cold_start']['storage_write_bytes'] = 0
        base['steady_state']['storage_read_bytes'] = 0
        base['steady_state']['storage_write_bytes'] = 0
        twin = deepcopy(base)
        self.assertEqual(base, twin)

        caps = swap_limits(0, 0)
        clean = compare(base, limits(), swap_residency=swap_residency(0, 0), swap_limits=caps)
        swapped = compare(twin, limits(), swap_residency=swap_residency(0, 4096), swap_limits=caps)

        self.assertEqual(clean['status'], 'ready')
        self.assertEqual(clean['hold_reasons'], [])
        self.assertEqual(swapped['status'], 'hold')
        self.assertEqual(swapped['hold_reasons'], ['insufficient_steady_state_peak_swap_bytes'])
        self.assertEqual(clean['cold_start'], swapped['cold_start'])
        self.assertEqual(clean['steady_state'], swapped['steady_state'])
        self.assertEqual(swapped['steady_state']['storage_read_bytes'], 0)
        self.assertEqual(swapped['steady_state']['storage_write_bytes'], 0)
        self.assertEqual(swapped['swap_residency']['steady_state']['peak_swap_bytes'], 4096)

    def test_passing_swap_never_clears_existing_hold(self):
        held = record()
        held['cold_start']['storage_write_bytes'] = None
        held['placement']['observed'] = 'cpu'
        caps = swap_limits(0, 0)
        combined = compare(held, limits(), swap_residency=swap_residency(0, 0), swap_limits=caps)
        self.assertEqual(combined['status'], 'hold')
        self.assertEqual(combined['hold_reasons'], [
            'missing_cold_start_storage_write_bytes',
            'contradictory_placement',
            'required_placement_mismatch',
        ])
        self.assertEqual(combined['swap_residency']['status'], 'ready')
        self.assertEqual(combined['swap_residency']['hold_reasons'], [])

        missing_record_pass_swap = compare(None, limits(),
                                           swap_residency=swap_residency(0, 0),
                                           swap_limits=caps)
        self.assertEqual(missing_record_pass_swap['status'], 'hold')
        self.assertEqual(missing_record_pass_swap['hold_reasons'], ['server_record_missing'])
        self.assertEqual(missing_record_pass_swap['swap_residency']['status'], 'ready')

        missing_both = compare(None, limits(), swap_residency=None, swap_limits=caps)
        self.assertEqual(missing_both['status'], 'hold')
        self.assertEqual(missing_both['hold_reasons'], [
            'server_record_missing',
            'swap_residency_missing',
        ])
        self.assertEqual(missing_both['swap_residency']['status'], 'hold')

    def test_simultaneous_ram_and_swap_breaches_preserve_observations(self):
        sample, cap = record(), limits()
        sample['cold_start']['server_ram_bytes'] = cap['max_cold_server_ram_bytes'] + 1
        sample['steady_state']['server_ram_bytes'] = cap['max_steady_server_ram_bytes'] + 1
        swap = swap_residency(1025, 2049)
        swap_cap = swap_limits(1024, 2048)
        before_sample, before_swap = deepcopy(sample), deepcopy(swap)

        result = compare(sample, cap, swap_residency=swap, swap_limits=swap_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
            'insufficient_cold_start_peak_swap_bytes',
            'insufficient_steady_state_peak_swap_bytes',
        ])
        self.assertEqual(result['cold_start']['server_ram_bytes'],
                         before_sample['cold_start']['server_ram_bytes'])
        self.assertEqual(result['steady_state']['server_ram_bytes'],
                         before_sample['steady_state']['server_ram_bytes'])
        self.assertEqual(result['swap_residency']['cold_start']['peak_swap_bytes'], 1025)
        self.assertEqual(result['swap_residency']['steady_state']['peak_swap_bytes'], 2049)
        self.assertEqual(sample, before_sample)
        self.assertEqual(swap, before_swap)

    def test_swap_malformed_counters_and_closed_fields_fail_closed(self):
        maximum = 2**64 - 1
        self.assertEqual(
            check_swap_residency(swap_residency(maximum, maximum),
                                 swap_limits(maximum, maximum))['status'],
            'ready')

        for bad_value in (True, False, -1, 1.5, '0', maximum + 1):
            with self.subTest(kind='reading', value=bad_value), self.assertRaises(Invalid) as raised:
                check_swap_residency(swap_residency(bad_value, 0), swap_limits())
            self.assertEqual(str(raised.exception), 'invalid_counter')

            with self.subTest(kind='limit', value=bad_value), self.assertRaises(Invalid) as raised:
                check_swap_residency(swap_residency(0, 0), swap_limits(bad_value, 0))
            self.assertEqual(str(raised.exception), 'invalid_counter')

        with self.assertRaises(Invalid) as raised:
            check_swap_residency(swap_residency(0, 0), swap_limits(None, 0))
        self.assertEqual(str(raised.exception), 'invalid_counter')

        extra_top = {**swap_residency(), 'private': 'sentinel-swap'}
        extra_phase = {'cold_start': {'peak_swap_bytes': 0, 'private': 'sentinel-phase'},
                       'steady_state': {'peak_swap_bytes': 0}}
        extra_limit = {**swap_limits(), 'private': 'sentinel-limit'}
        for swap, caps in ((extra_top, swap_limits()),
                           (extra_phase, swap_limits()),
                           (swap_residency(), extra_limit)):
            with self.subTest(swap=swap, caps=caps), self.assertRaises(Invalid) as raised:
                check_swap_residency(swap, caps)
            self.assertEqual(str(raised.exception), 'invalid_fields')
            self.assertNotIn('sentinel-', str(raised.exception))

        eq_top = {EqualString('cold_start'): {'peak_swap_bytes': 0},
                  'steady_state': {'peak_swap_bytes': 0}}
        eq_phase = {'cold_start': {EqualString('peak_swap_bytes'): 0},
                    'steady_state': {'peak_swap_bytes': 0}}
        eq_limit = {EqualString('max_cold_peak_swap_bytes'): 0,
                    'max_steady_peak_swap_bytes': 0}
        for swap, caps in ((eq_top, swap_limits()),
                           (eq_phase, swap_limits()),
                           (swap_residency(), eq_limit),
                           (list(swap_residency().items()), swap_limits()),
                           (swap_residency(), list(swap_limits().items()))):
            with self.subTest(swap=swap, caps=caps), self.assertRaises(Invalid) as raised:
                check_swap_residency(swap, caps)
            self.assertEqual(str(raised.exception), 'invalid_fields')

        with self.assertRaises(Invalid) as raised:
            check_swap_residency({'cold_start': {'peak_swap_bytes': 0}}, swap_limits())
        self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_swap_summary_is_sanitized_roundtrippable_and_isolated(self):
        swap = swap_residency(None, 0)
        caps = swap_limits(0, 0)
        summary = compare(record(), limits(), swap_residency=swap, swap_limits=caps)
        restored = json.loads(json.dumps(summary))
        self.assertEqual(restored, summary)
        self.assertEqual(set(summary['swap_residency']), {
            'status', 'cold_start', 'steady_state', 'hold_reasons'})
        self.assertNotIn('worker_rss_bytes', str(summary))
        expected = deepcopy(summary)
        summary['swap_residency']['cold_start']['peak_swap_bytes'] = 999
        summary['swap_residency']['hold_reasons'].append('sentinel')
        self.assertEqual(swap, swap_residency(None, 0))
        self.assertEqual(compare(record(), limits(), swap_residency=swap, swap_limits=caps),
                         expected)


if __name__ == '__main__':
    unittest.main()
