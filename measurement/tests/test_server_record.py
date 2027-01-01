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


OOM_CHECKPOINTS = ('startup', 'readiness', 'steady_completion')
OOM_SNAPSHOT_FIELDS = frozenset(('group', 'oom_kill'))


def _validate_oom_checkpoint(value):
    if value is None:
        return None
    require(type(value) is dict and all(type(key) is str for key in value),
            'invalid_fields')
    require(value.keys() == OOM_SNAPSHOT_FIELDS, 'invalid_fields')
    group = value['group']
    require(type(group) is str and bool(group.strip()), 'invalid_group')
    count = value['oom_kill']
    require(count is None or (type(count) is int and 0 <= count <= MAX_COUNTER),
            'invalid_counter')
    return {'group': group, 'oom_kill': count}


def _validate_oom_snapshots(snapshots):
    if snapshots is None:
        return None
    require(type(snapshots) is dict and all(type(key) is str for key in snapshots),
            'invalid_fields')
    require(snapshots.keys() == set(OOM_CHECKPOINTS), 'invalid_fields')
    return {name: _validate_oom_checkpoint(snapshots[name]) for name in OOM_CHECKPOINTS}


def _review_oom_phase(phase_name, start, end, expected_group):
    if start is None or end is None:
        return {'status': 'missing', 'delta': None}, [f'unknown_{phase_name}_oom_kills']
    if start['group'] != end['group']:
        return {'status': 'incomparable', 'delta': None}, [f'unknown_{phase_name}_oom_kills']
    if expected_group is not None and start['group'] != expected_group:
        return {'status': 'incomparable', 'delta': None}, [f'unknown_{phase_name}_oom_kills']
    if start['oom_kill'] is None or end['oom_kill'] is None:
        return {'status': 'missing', 'delta': None}, [f'unknown_{phase_name}_oom_kills']
    if end['oom_kill'] < start['oom_kill']:
        return {'status': 'reset', 'delta': None}, [f'unknown_{phase_name}_oom_kills']
    delta = end['oom_kill'] - start['oom_kill']
    if delta > 0:
        return {'status': 'increased', 'delta': delta}, [f'{phase_name}_oom_kill']
    return {'status': 'ok', 'delta': 0}, []


def review_with_oom_kills(sample, cap, oom_snapshots, *, expected_group=None):
    """Test-local review layering cumulative group OOM kill checks over compare().

    Raw server group labels are validated locally and never emitted in results
    or error messages. Missing, reset, and incomparable counters remain unknown
    (delta=None) and hold the affected phase.
    """
    if expected_group is not None:
        require(type(expected_group) is str and bool(expected_group.strip()),
                'invalid_group')
    base = compare(sample, cap)
    validated = _validate_oom_snapshots(oom_snapshots)
    if validated is None:
        cold = {'status': 'missing', 'delta': None}
        steady = {'status': 'missing', 'delta': None}
        oom_reasons = ['unknown_cold_start_oom_kills', 'unknown_steady_state_oom_kills']
    else:
        anchor = expected_group
        if anchor is None and validated['startup'] is not None:
            anchor = validated['startup']['group']
        cold, cold_reasons = _review_oom_phase(
            'cold_start', validated['startup'], validated['readiness'], anchor)
        steady, steady_reasons = _review_oom_phase(
            'steady_state', validated['readiness'], validated['steady_completion'], anchor)
        oom_reasons = cold_reasons + steady_reasons
    hold_reasons = list(base['hold_reasons']) + oom_reasons
    return {
        'status': 'hold' if hold_reasons else 'ready',
        'fixture_id': base['fixture_id'],
        'placement': deepcopy(base['placement']),
        'cold_start': deepcopy(base['cold_start']),
        'steady_state': deepcopy(base['steady_state']),
        'oom_kills': {
            'cold_start': cold,
            'steady_state': steady,
        },
        'hold_reasons': hold_reasons,
    }


def decide_pair(control_review, candidate_review):
    """Test-local decision gate: a held candidate cannot win or trigger a retry."""
    if control_review['status'] != 'ready' or candidate_review['status'] != 'ready':
        return {'outcome': 'hold', 'winner': None, 'retry': False}
    return {'outcome': 'candidate_eligible', 'winner': 'candidate', 'retry': False}


def oom_snapshot(group, count):
    return {'group': group, 'oom_kill': count}


def oom_series(group, startup, readiness, steady_completion):
    return {
        'startup': oom_snapshot(group, startup),
        'readiness': oom_snapshot(group, readiness),
        'steady_completion': oom_snapshot(group, steady_completion),
    }


class SyntheticWorkerGroup:
    """In-memory worker group modeling OOM kill release before endpoint sampling."""

    def __init__(self, group, initial_oom_kills=0, initial_worker='worker-1'):
        self.group = group
        self.oom_kill = initial_oom_kills
        self.active_worker = initial_worker
        self.allocated_bytes = 0
        self.killed_workers = []

    def allocate(self, nbytes):
        self.allocated_bytes += nbytes

    def oom_kill_and_replace(self, replacement_worker):
        # Worker dies from insufficient memory and releases its allocation
        # before the next endpoint reading.
        self.oom_kill += 1
        self.killed_workers.append(self.active_worker)
        self.allocated_bytes = 0
        self.active_worker = replacement_worker

    def snapshot(self):
        return oom_snapshot(self.group, self.oom_kill)


class ServerMemoryKillTests(unittest.TestCase):
    CONTROL_GROUP = 'private-cgroup-alpha-sentinel'
    UNRELATED_GROUP = 'private-cgroup-beta-sentinel'

    def assert_no_private_labels(self, payload):
        text = payload if type(payload) is str else json.dumps(payload)
        self.assertNotIn(self.CONTROL_GROUP, text)
        self.assertNotIn(self.UNRELATED_GROUP, text)

    def test_nonzero_predating_count_without_increase_keeps_control_ready(self):
        sample, cap = record(), limits()
        sample['fixture_id'] = 'synthetic-control'
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        snapshots = oom_series(self.CONTROL_GROUP, 5, 5, 5)
        before = deepcopy(snapshots)
        result = review_with_oom_kills(
            sample, cap, snapshots, expected_group=self.CONTROL_GROUP)

        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        self.assertEqual(result['oom_kills'], {
            'cold_start': {'status': 'ok', 'delta': 0},
            'steady_state': {'status': 'ok', 'delta': 0},
        })
        self.assertEqual(snapshots, before)
        self.assert_no_private_labels(result)

    def test_cold_start_oom_kill_hidden_by_replacement_worker_holds(self):
        sample, cap = record(), limits()
        # Endpoint record alone passes compare with clean final headroom.
        sample['cold_start']['available_headroom_bytes'] = 3_000_000_000
        sample['steady_state']['available_headroom_bytes'] = 4_000_000_000
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        group = SyntheticWorkerGroup(self.CONTROL_GROUP, initial_oom_kills=2)
        startup = group.snapshot()
        group.allocate(12_000_000_000)
        group.oom_kill_and_replace('worker-2')
        readiness = group.snapshot()
        steady_completion = group.snapshot()

        self.assertEqual(group.allocated_bytes, 0)
        self.assertEqual(group.active_worker, 'worker-2')
        self.assertEqual(group.killed_workers, ['worker-1'])

        result = review_with_oom_kills(
            sample, cap,
            {'startup': startup, 'readiness': readiness, 'steady_completion': steady_completion},
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['cold_start_oom_kill'])
        self.assertEqual(result['oom_kills'], {
            'cold_start': {'status': 'increased', 'delta': 1},
            'steady_state': {'status': 'ok', 'delta': 0},
        })
        self.assertEqual(result['steady_state']['available_headroom_bytes'], 4_000_000_000)
        self.assert_no_private_labels(result)

    def test_steady_state_oom_kill_hidden_by_replacement_worker_holds(self):
        sample, cap = record(), limits()
        sample['steady_state']['available_headroom_bytes'] = 4_500_000_000
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        group = SyntheticWorkerGroup(self.CONTROL_GROUP, initial_oom_kills=0)
        startup = group.snapshot()
        readiness = group.snapshot()
        group.allocate(10_000_000_000)
        group.oom_kill_and_replace('worker-2')
        steady_completion = group.snapshot()

        self.assertEqual(group.allocated_bytes, 0)
        result = review_with_oom_kills(
            sample, cap,
            {'startup': startup, 'readiness': readiness, 'steady_completion': steady_completion},
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['steady_state_oom_kill'])
        self.assertEqual(result['oom_kills'], {
            'cold_start': {'status': 'ok', 'delta': 0},
            'steady_state': {'status': 'increased', 'delta': 1},
        })
        self.assertEqual(result['steady_state']['available_headroom_bytes'], 4_500_000_000)
        self.assert_no_private_labels(result)

    def test_both_phases_attribute_separate_oom_kill_increases(self):
        sample, cap = record(), limits()
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        result = review_with_oom_kills(
            sample, cap, oom_series(self.CONTROL_GROUP, 1, 2, 5),
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'cold_start_oom_kill',
            'steady_state_oom_kill',
        ])
        self.assertEqual(result['oom_kills'], {
            'cold_start': {'status': 'increased', 'delta': 1},
            'steady_state': {'status': 'increased', 'delta': 3},
        })
        self.assert_no_private_labels(result)

    def test_missing_snapshots_and_null_counters_stay_unknown_and_hold(self):
        sample, cap = record(), limits()
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        missing_all = review_with_oom_kills(
            sample, cap, None, expected_group=self.CONTROL_GROUP)
        self.assertEqual(missing_all['status'], 'hold')
        self.assertEqual(missing_all['hold_reasons'], [
            'unknown_cold_start_oom_kills',
            'unknown_steady_state_oom_kills',
        ])
        self.assertIsNone(missing_all['oom_kills']['cold_start']['delta'])
        self.assertIsNone(missing_all['oom_kills']['steady_state']['delta'])
        self.assert_no_private_labels(missing_all)

        cases = (
            (
                'missing_startup',
                {'startup': None, 'readiness': oom_snapshot(self.CONTROL_GROUP, 1),
                 'steady_completion': oom_snapshot(self.CONTROL_GROUP, 1)},
                {'status': 'missing', 'delta': None},
                {'status': 'ok', 'delta': 0},
                ['unknown_cold_start_oom_kills'],
            ),
            (
                'missing_readiness',
                {'startup': oom_snapshot(self.CONTROL_GROUP, 1), 'readiness': None,
                 'steady_completion': oom_snapshot(self.CONTROL_GROUP, 2)},
                {'status': 'missing', 'delta': None},
                {'status': 'missing', 'delta': None},
                ['unknown_cold_start_oom_kills', 'unknown_steady_state_oom_kills'],
            ),
            (
                'missing_steady_completion',
                {'startup': oom_snapshot(self.CONTROL_GROUP, 1),
                 'readiness': oom_snapshot(self.CONTROL_GROUP, 2),
                 'steady_completion': None},
                {'status': 'increased', 'delta': 1},
                {'status': 'missing', 'delta': None},
                ['cold_start_oom_kill', 'unknown_steady_state_oom_kills'],
            ),
            (
                'null_readiness_counter',
                oom_series(self.CONTROL_GROUP, 1, None, 2),
                {'status': 'missing', 'delta': None},
                {'status': 'missing', 'delta': None},
                ['unknown_cold_start_oom_kills', 'unknown_steady_state_oom_kills'],
            ),
        )
        for label, snapshots, expected_cold, expected_steady, expected_reasons in cases:
            with self.subTest(case=label):
                result = review_with_oom_kills(
                    sample, cap, snapshots, expected_group=self.CONTROL_GROUP)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['oom_kills']['cold_start'], expected_cold)
                self.assertEqual(result['oom_kills']['steady_state'], expected_steady)
                self.assertEqual(result['hold_reasons'], expected_reasons)
                self.assert_no_private_labels(result)

    def test_counter_reset_is_preserved_as_unknown_and_holds(self):
        sample, cap = record(), limits()
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        cold_reset = review_with_oom_kills(
            sample, cap, oom_series(self.CONTROL_GROUP, 3, 1, 1),
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(cold_reset['status'], 'hold')
        self.assertEqual(cold_reset['oom_kills'], {
            'cold_start': {'status': 'reset', 'delta': None},
            'steady_state': {'status': 'ok', 'delta': 0},
        })
        self.assertEqual(cold_reset['hold_reasons'], ['unknown_cold_start_oom_kills'])
        self.assert_no_private_labels(cold_reset)

        steady_reset = review_with_oom_kills(
            sample, cap, oom_series(self.CONTROL_GROUP, 2, 2, 0),
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(steady_reset['status'], 'hold')
        self.assertEqual(steady_reset['oom_kills'], {
            'cold_start': {'status': 'ok', 'delta': 0},
            'steady_state': {'status': 'reset', 'delta': None},
        })
        self.assertEqual(steady_reset['hold_reasons'], ['unknown_steady_state_oom_kills'])
        self.assert_no_private_labels(steady_reset)

    def test_unrelated_group_kills_do_not_block_target_and_mixed_groups_hold(self):
        sample, cap = record(), limits()
        sample['fixture_id'] = 'synthetic-control'
        self.assertEqual(compare(sample, cap)['status'], 'ready')

        # Unrelated sibling group experiences OOM kills while target group stays flat.
        unrelated = oom_series(self.UNRELATED_GROUP, 0, 2, 5)
        target = oom_series(self.CONTROL_GROUP, 3, 3, 3)
        self.assertGreater(unrelated['steady_completion']['oom_kill'],
                           unrelated['startup']['oom_kill'])
        target_review = review_with_oom_kills(
            sample, cap, target, expected_group=self.CONTROL_GROUP)
        self.assertEqual(target_review['status'], 'ready')
        self.assertEqual(target_review['hold_reasons'], [])
        self.assert_no_private_labels(target_review)

        # Mixing an unrelated group into target checkpoints makes evidence incomparable.
        mixed = {
            'startup': oom_snapshot(self.CONTROL_GROUP, 3),
            'readiness': oom_snapshot(self.UNRELATED_GROUP, 3),
            'steady_completion': oom_snapshot(self.CONTROL_GROUP, 3),
        }
        mixed_review = review_with_oom_kills(
            sample, cap, mixed, expected_group=self.CONTROL_GROUP)
        self.assertEqual(mixed_review['status'], 'hold')
        self.assertEqual(mixed_review['oom_kills'], {
            'cold_start': {'status': 'incomparable', 'delta': None},
            'steady_state': {'status': 'incomparable', 'delta': None},
        })
        self.assertEqual(mixed_review['hold_reasons'], [
            'unknown_cold_start_oom_kills',
            'unknown_steady_state_oom_kills',
        ])
        self.assert_no_private_labels(mixed_review)

        # Entire series from an unrelated group when expected_group is set is incomparable.
        wrong_group = review_with_oom_kills(
            sample, cap, unrelated, expected_group=self.CONTROL_GROUP)
        self.assertEqual(wrong_group['status'], 'hold')
        self.assertEqual(wrong_group['oom_kills'], {
            'cold_start': {'status': 'incomparable', 'delta': None},
            'steady_state': {'status': 'incomparable', 'delta': None},
        })
        self.assertEqual(wrong_group['hold_reasons'], [
            'unknown_cold_start_oom_kills',
            'unknown_steady_state_oom_kills',
        ])
        self.assert_no_private_labels(wrong_group)

    def test_invalid_counters_and_shapes_fail_closed_without_leaking_group_labels(self):
        sample, cap = record(), limits()

        for bad_count in (True, False, -1, MAX_COUNTER + 1, 1.5, '1'):
            with self.subTest(bad_count=bad_count):
                snapshots = oom_series(self.CONTROL_GROUP, 0, bad_count, 0)
                with self.assertRaises(Invalid) as raised:
                    review_with_oom_kills(
                        sample, cap, snapshots, expected_group=self.CONTROL_GROUP)
                self.assertEqual(str(raised.exception), 'invalid_counter')
                self.assert_no_private_labels(str(raised.exception))

        subclass_key = oom_series(self.CONTROL_GROUP, 0, 0, 0)
        subclass_key[EqualString('startup')] = subclass_key.pop('startup')
        bad_snapshots = (
            ([], 'invalid_fields'),
            ({'startup': oom_snapshot(self.CONTROL_GROUP, 0)}, 'invalid_fields'),
            ({**oom_series(self.CONTROL_GROUP, 0, 0, 0), 'extra': None}, 'invalid_fields'),
            (subclass_key, 'invalid_fields'),
            ({'startup': {'group': self.CONTROL_GROUP, 'oom_kill': 0, 'private': 'x'},
              'readiness': oom_snapshot(self.CONTROL_GROUP, 0),
              'steady_completion': oom_snapshot(self.CONTROL_GROUP, 0)}, 'invalid_fields'),
            ({'startup': {'group': '', 'oom_kill': 0},
              'readiness': oom_snapshot(self.CONTROL_GROUP, 0),
              'steady_completion': oom_snapshot(self.CONTROL_GROUP, 0)}, 'invalid_group'),
            ({'startup': {'group': EqualString(self.CONTROL_GROUP), 'oom_kill': 0},
              'readiness': oom_snapshot(self.CONTROL_GROUP, 0),
              'steady_completion': oom_snapshot(self.CONTROL_GROUP, 0)}, 'invalid_group'),
        )
        for snapshots, expected_error in bad_snapshots:
            with self.subTest(expected_error=expected_error, snapshots=type(snapshots).__name__):
                with self.assertRaises(Invalid) as raised:
                    review_with_oom_kills(
                        sample, cap, snapshots, expected_group=self.CONTROL_GROUP)
                self.assertEqual(str(raised.exception), expected_error)
                self.assert_no_private_labels(str(raised.exception))

    def test_simultaneous_ordinary_resource_breach_and_oom_kill_are_both_reported(self):
        sample, cap = record(), limits()
        sample['steady_state']['available_headroom_bytes'] = cap['min_steady_headroom_bytes'] - 1
        self.assertEqual(compare(sample, cap)['hold_reasons'],
                         ['insufficient_steady_state_available_headroom_bytes'])

        result = review_with_oom_kills(
            sample, cap, oom_series(self.CONTROL_GROUP, 0, 1, 1),
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'insufficient_steady_state_available_headroom_bytes',
            'cold_start_oom_kill',
        ])
        self.assertEqual(result['oom_kills'], {
            'cold_start': {'status': 'increased', 'delta': 1},
            'steady_state': {'status': 'ok', 'delta': 0},
        })
        self.assert_no_private_labels(result)

    def test_held_candidate_with_clean_final_headroom_cannot_win_or_retry(self):
        cap = limits()
        control = record()
        control['fixture_id'] = 'synthetic-control'
        control_review = review_with_oom_kills(
            control, cap, oom_series(self.CONTROL_GROUP, 4, 4, 4),
            expected_group=self.CONTROL_GROUP,
        )
        self.assertEqual(control_review['status'], 'ready')

        # Candidate looks faster and has cleaner final headroom, yet lost a worker to OOM.
        candidate = record()
        candidate['fixture_id'] = 'synthetic-candidate'
        candidate['cold_start']['duration_ms'] = 800
        candidate['steady_state']['available_headroom_bytes'] = 5_000_000_000
        self.assertEqual(compare(candidate, cap)['status'], 'ready')

        attempts = 1
        candidate_review = review_with_oom_kills(
            candidate, cap, oom_series(self.CONTROL_GROUP, 4, 4, 5),
            expected_group=self.CONTROL_GROUP,
        )
        decision = decide_pair(control_review, candidate_review)
        if decision['retry']:
            attempts += 1

        self.assertEqual(candidate_review['status'], 'hold')
        self.assertEqual(candidate_review['hold_reasons'], ['steady_state_oom_kill'])
        self.assertEqual(decision, {'outcome': 'hold', 'winner': None, 'retry': False})
        self.assertEqual(attempts, 1)
        self.assert_no_private_labels(candidate_review)


if __name__ == '__main__':
    unittest.main()
