"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import compare, compare_with_huge_pages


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


TWO_MIB = 2 * 1024 * 1024
ONE_GIB = 1024 * 1024 * 1024


def huge_pages(page_size=TWO_MIB, free_pages=4, committed_other=0, reserved_for_server=0,
               cold_pools=None, steady_pools=None):
    default_pool = {
        'page_size_bytes': page_size,
        'free_pages': free_pages,
        'committed_other_pages': committed_other,
        'reserved_for_server_pages': reserved_for_server,
    }
    return {
        'schema': 'lab/huge-pages/1.0.0',
        'cold_start': {'pools': [deepcopy(default_pool)] if cold_pools is None else cold_pools},
        'steady_state': {'pools': [deepcopy(default_pool)] if steady_pools is None else steady_pools},
    }


def huge_page_limits(page_size=TWO_MIB, required_bytes=4 * TWO_MIB,
                     min_cold_free=0, min_steady_free=0):
    return {
        'required_page_size_bytes': page_size,
        'required_bytes': required_bytes,
        'min_cold_free_pages': min_cold_free,
        'min_steady_free_pages': min_steady_free,
    }


class ServerHugePageTests(unittest.TestCase):
    def test_exact_fit_is_ready_and_one_extra_byte_rounds_up_to_hold(self):
        base = compare(record(), limits())
        self.assertEqual(base['status'], 'ready')

        exact = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=4),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(exact['status'], 'ready')
        self.assertEqual(exact['hold_reasons'], [])
        self.assertEqual(exact['huge_pages']['requirement'], 'required')
        self.assertEqual(exact['huge_pages']['required_pages'], 4)
        self.assertEqual(exact['huge_pages']['cold_start']['remaining_free_pages'], 0)
        self.assertEqual(exact['huge_pages']['steady_state']['remaining_free_pages'], 0)

        extra_byte = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=4),
            huge_page_limits(required_bytes=4 * TWO_MIB + 1))
        self.assertEqual(extra_byte['status'], 'hold')
        self.assertEqual(extra_byte['huge_pages']['required_pages'], 5)
        self.assertEqual(extra_byte['hold_reasons'], [
            'insufficient_cold_start_huge_pages',
            'insufficient_steady_state_huge_pages',
        ])
        self.assertEqual(extra_byte['huge_pages']['cold_start']['remaining_free_pages'], -1)
        self.assertEqual(extra_byte['huge_pages']['steady_state']['remaining_free_pages'], -1)

    def test_zero_required_bytes_requires_zero_pages(self):
        result = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=0, committed_other=0, reserved_for_server=0),
            huge_page_limits(required_bytes=0))
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['huge_pages']['required_pages'], 0)
        self.assertEqual(result['huge_pages']['cold_start']['remaining_free_pages'], 0)

    def test_ready_ram_total_can_coexist_with_insufficient_huge_pages(self):
        sample, cap = record(), limits()
        sample['cold_start']['server_ram_bytes'] = 100
        sample['cold_start']['available_headroom_bytes'] = 10**12
        sample['steady_state']['server_ram_bytes'] = 100
        sample['steady_state']['available_headroom_bytes'] = 10**12
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        held = compare_with_huge_pages(
            sample, cap,
            huge_pages(free_pages=3),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(held['status'], 'hold')
        self.assertEqual(held['hold_reasons'], [
            'insufficient_cold_start_huge_pages',
            'insufficient_steady_state_huge_pages',
        ])

    def test_pages_committed_to_other_users_reduce_available_pool(self):
        fit = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=6, committed_other=2),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(fit['status'], 'ready')
        self.assertEqual(fit['huge_pages']['cold_start']['remaining_free_pages'], 0)

        short = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=6, committed_other=3),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(short['status'], 'hold')
        self.assertEqual(short['huge_pages']['cold_start']['remaining_free_pages'], -1)
        self.assertEqual(short['hold_reasons'], [
            'insufficient_cold_start_huge_pages',
            'insufficient_steady_state_huge_pages',
        ])

        overcommitted = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=2, committed_other=5, reserved_for_server=4),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(overcommitted['status'], 'hold')
        self.assertEqual(overcommitted['huge_pages']['cold_start']['additional_required_pages'], 0)
        self.assertEqual(overcommitted['huge_pages']['cold_start']['remaining_free_pages'], -3)

    def test_does_not_pool_different_page_sizes(self):
        pools_with_large_pool = [
            {'page_size_bytes': ONE_GIB, 'free_pages': 100,
             'committed_other_pages': 0, 'reserved_for_server_pages': 0},
            {'page_size_bytes': TWO_MIB, 'free_pages': 3,
             'committed_other_pages': 0, 'reserved_for_server_pages': 0},
        ]
        result = compare_with_huge_pages(
            record(), limits(),
            huge_pages(cold_pools=pools_with_large_pool, steady_pools=deepcopy(pools_with_large_pool)),
            huge_page_limits(page_size=TWO_MIB, required_bytes=4 * TWO_MIB))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'insufficient_cold_start_huge_pages',
            'insufficient_steady_state_huge_pages',
        ])

        only_large_pool = [
            {'page_size_bytes': ONE_GIB, 'free_pages': 100,
             'committed_other_pages': 0, 'reserved_for_server_pages': 0},
        ]
        missing = compare_with_huge_pages(
            record(), limits(),
            huge_pages(cold_pools=only_large_pool, steady_pools=deepcopy(only_large_pool)),
            huge_page_limits(page_size=TWO_MIB, required_bytes=4 * TWO_MIB))
        self.assertEqual(missing['status'], 'hold')
        self.assertEqual(missing['hold_reasons'], [
            'missing_cold_start_huge_page_pool',
            'missing_steady_state_huge_page_pool',
        ])

    def test_server_reservation_is_not_deducted_twice(self):
        partial = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=2, committed_other=0, reserved_for_server=2),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(partial['status'], 'ready')
        self.assertEqual(partial['huge_pages']['cold_start']['additional_required_pages'], 2)
        self.assertEqual(partial['huge_pages']['cold_start']['remaining_free_pages'], 0)

        full = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=0, committed_other=0, reserved_for_server=4),
            huge_page_limits(required_bytes=4 * TWO_MIB))
        self.assertEqual(full['status'], 'ready')
        self.assertEqual(full['huge_pages']['cold_start']['additional_required_pages'], 0)
        self.assertEqual(full['huge_pages']['cold_start']['remaining_free_pages'], 0)

        excess_reserved = compare_with_huge_pages(
            record(), limits(),
            huge_pages(free_pages=1, committed_other=0, reserved_for_server=10),
            huge_page_limits(required_bytes=4 * TWO_MIB, min_cold_free=2, min_steady_free=1))
        self.assertEqual(excess_reserved['status'], 'hold')
        self.assertEqual(excess_reserved['huge_pages']['cold_start']['additional_required_pages'], 0)
        self.assertEqual(excess_reserved['huge_pages']['cold_start']['remaining_free_pages'], 1)
        self.assertEqual(excess_reserved['hold_reasons'], ['insufficient_cold_start_huge_pages'])

    def test_cold_failure_followed_by_healthy_steady_sample_and_independent_limits(self):
        obs = huge_pages(
            cold_pools=[{'page_size_bytes': TWO_MIB, 'free_pages': 3,
                         'committed_other_pages': 0, 'reserved_for_server_pages': 0}],
            steady_pools=[{'page_size_bytes': TWO_MIB, 'free_pages': 6,
                           'committed_other_pages': 1, 'reserved_for_server_pages': 0}],
        )
        result = compare_with_huge_pages(
            record(), limits(), obs,
            huge_page_limits(required_bytes=4 * TWO_MIB, min_cold_free=0, min_steady_free=1))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['insufficient_cold_start_huge_pages'])
        self.assertEqual(result['huge_pages']['cold_start']['remaining_free_pages'], -1)
        self.assertEqual(result['huge_pages']['steady_state']['remaining_free_pages'], 1)

    def test_distinguishes_undeclared_requirement_from_required_unknown_capacity(self):
        undeclared_none = compare_with_huge_pages(record(), limits(), None, None)
        self.assertEqual(undeclared_none['status'], 'ready')
        self.assertEqual(undeclared_none['hold_reasons'], [])
        self.assertEqual(undeclared_none['huge_pages']['requirement'], 'undeclared')

        undeclared_explicit = compare_with_huge_pages(
            record(), limits(), None,
            huge_page_limits(page_size=None, required_bytes=None))
        self.assertEqual(undeclared_explicit['status'], 'ready')
        self.assertEqual(undeclared_explicit['hold_reasons'], [])
        self.assertEqual(undeclared_explicit['huge_pages']['requirement'], 'undeclared')

        required_missing = compare_with_huge_pages(
            record(), limits(), None,
            huge_page_limits(page_size=TWO_MIB, required_bytes=4 * TWO_MIB))
        self.assertEqual(required_missing['status'], 'hold')
        self.assertEqual(required_missing['huge_pages']['requirement'], 'required')
        self.assertEqual(required_missing['hold_reasons'], ['missing_huge_pages_record'])

    def test_missing_phase_pools_and_counts_hold_and_preserve_null(self):
        no_phases = {
            'schema': 'lab/huge-pages/1.0.0',
            'cold_start': None,
            'steady_state': {'pools': None},
        }
        result = compare_with_huge_pages(
            record(), limits(), no_phases, huge_page_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_huge_pages',
            'missing_steady_state_huge_pages',
        ])

        null_counts = huge_pages(
            cold_pools=[{'page_size_bytes': TWO_MIB, 'free_pages': None,
                         'committed_other_pages': 0, 'reserved_for_server_pages': 0}],
            steady_pools=[{'page_size_bytes': TWO_MIB, 'free_pages': 4,
                           'committed_other_pages': None, 'reserved_for_server_pages': None}],
        )
        result = compare_with_huge_pages(
            record(), limits(), null_counts, huge_page_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_huge_page_free_pages',
            'missing_steady_state_huge_page_committed_other_pages',
            'missing_steady_state_huge_page_reserved_for_server_pages',
        ])
        self.assertIsNone(result['huge_pages']['cold_start']['free_pages'])
        self.assertEqual(result['huge_pages']['cold_start']['committed_other_pages'], 0)
        self.assertIsNone(result['huge_pages']['cold_start']['remaining_free_pages'])

    def test_cannot_erase_existing_hold_reasons(self):
        held_sample = record()
        held_sample['cold_start']['storage_write_bytes'] = None
        held_sample['placement']['observed'] = 'cpu'
        base_reasons = compare(held_sample, limits())['hold_reasons']
        self.assertEqual(base_reasons, [
            'missing_cold_start_storage_write_bytes',
            'contradictory_placement',
            'required_placement_mismatch',
        ])

        healthy_hp = compare_with_huge_pages(
            held_sample, limits(),
            huge_pages(free_pages=100), huge_page_limits())
        self.assertEqual(healthy_hp['status'], 'hold')
        self.assertEqual(healthy_hp['hold_reasons'], base_reasons)

        failing_hp = compare_with_huge_pages(
            held_sample, limits(),
            huge_pages(free_pages=1), huge_page_limits())
        self.assertEqual(failing_hp['status'], 'hold')
        self.assertEqual(failing_hp['hold_reasons'], base_reasons + [
            'insufficient_cold_start_huge_pages',
            'insufficient_steady_state_huge_pages',
        ])

    def test_malformed_huge_page_inputs_fail_closed(self):
        maximum = 2**64 - 1
        bad_obs = []

        item = huge_pages(); item['schema'] = EqualString('lab/huge-pages/1.0.0'); bad_obs.append((item, 'unsupported_huge_page_schema'))
        item = huge_pages(); item['extra'] = 1; bad_obs.append((item, 'invalid_fields'))
        item = huge_pages(); item['cold_start']['pools'] = {}; bad_obs.append((item, 'invalid_huge_page_pools'))
        item = huge_pages(); item['cold_start']['pools'][0]['page_size_bytes'] = 0; bad_obs.append((item, 'invalid_page_size'))
        item = huge_pages(); item['cold_start']['pools'][0]['page_size_bytes'] = True; bad_obs.append((item, 'invalid_page_size'))
        item = huge_pages(); item['cold_start']['pools'][0]['page_size_bytes'] = None; bad_obs.append((item, 'invalid_page_size'))
        item = huge_pages(); item['cold_start']['pools'][0]['free_pages'] = -1; bad_obs.append((item, 'invalid_counter'))
        item = huge_pages(); item['cold_start']['pools'][0]['free_pages'] = True; bad_obs.append((item, 'invalid_counter'))
        item = huge_pages(); item['steady_state']['pools'][0]['committed_other_pages'] = maximum + 1; bad_obs.append((item, 'invalid_counter'))
        item = huge_pages(); item['steady_state']['pools'][0]['reserved_for_server_pages'] = '4'; bad_obs.append((item, 'invalid_counter'))
        item = huge_pages(cold_pools=[
            {'page_size_bytes': TWO_MIB, 'free_pages': 4, 'committed_other_pages': 0, 'reserved_for_server_pages': 0},
            {'page_size_bytes': TWO_MIB, 'free_pages': 8, 'committed_other_pages': 0, 'reserved_for_server_pages': 0},
        ]); bad_obs.append((item, 'duplicate_huge_page_size'))
        item = huge_pages(); item['cold_start']['pools'][0][EqualString('free_pages')] = item['cold_start']['pools'][0].pop('free_pages'); bad_obs.append((item, 'invalid_fields'))

        for obs, expected_reason in bad_obs:
            with self.subTest(obs=obs), self.assertRaises(Invalid) as raised:
                compare_with_huge_pages(record(), limits(), obs, huge_page_limits())
            self.assertEqual(str(raised.exception), expected_reason)

        # Malformed observations are rejected even when no requirement is declared.
        bad = huge_pages()
        bad['cold_start']['pools'][0]['free_pages'] = -1
        with self.assertRaises(Invalid) as raised:
            compare_with_huge_pages(record(), limits(), bad, None)
        self.assertEqual(str(raised.exception), 'invalid_counter')

        bad_limits = [
            (huge_page_limits(page_size=0), 'invalid_page_size'),
            (huge_page_limits(page_size=None, required_bytes=TWO_MIB), 'unexpected_huge_page_requirement'),
            (huge_page_limits(page_size=TWO_MIB, required_bytes=None), 'invalid_counter'),
            (huge_page_limits(min_cold_free=-1), 'invalid_counter'),
            (huge_page_limits(min_steady_free=True), 'invalid_counter'),
            ({**huge_page_limits(), 'extra': 1}, 'invalid_fields'),
        ]
        for cap, expected_reason in bad_limits:
            with self.subTest(cap=cap), self.assertRaises(Invalid) as raised:
                compare_with_huge_pages(record(), limits(), huge_pages(), cap)
            self.assertEqual(str(raised.exception), expected_reason)

    def test_huge_page_comparison_does_not_mutate_inputs_and_roundtrips_json(self):
        sample, cap = record(), limits()
        obs, hp_cap = huge_pages(free_pages=6, committed_other=1, reserved_for_server=1), huge_page_limits()
        before = (deepcopy(sample), deepcopy(cap), deepcopy(obs), deepcopy(hp_cap))
        summary = compare_with_huge_pages(sample, cap, obs, hp_cap)
        restored = json.loads(json.dumps(summary))
        self.assertEqual(restored, summary)
        summary['huge_pages']['cold_start']['remaining_free_pages'] = 999
        summary['hold_reasons'].append('sentinel')
        self.assertEqual((sample, cap, obs, hp_cap), before)


if __name__ == '__main__':
    unittest.main()
