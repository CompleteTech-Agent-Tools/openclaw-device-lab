"""Synthetic server resource fixtures; no service or host measurements."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from measurement.schema import Invalid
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


_MAX_COUNTER = 2**64 - 1
_DEVICE_ID_RE = re.compile(r'^synthetic-accel-[0-9]+$')
_GENERATION_RE = re.compile(r'^gen-[0-9]+$')
_MEMORY_POLICY_FIELDS = frozenset(('participating_devices', 'require_evidence'))
_MEMORY_EVIDENCE_FIELDS = frozenset(('before_load', 'after_load', 'after_steady'))
_MEMORY_READING_FIELDS = frozenset(('device_id', 'generation', 'uncorrectable_errors'))
_IDLE_SNAPSHOT_FIELDS = frozenset(('service_state', 'readings'))
_SERVICE_STATES = frozenset(('idle', 'busy', 'unknown'))


def _exact_fields(value, fields):
    if type(value) is not dict or not all(type(name) is str for name in value):
        raise Invalid('invalid_fields')
    if value.keys() != fields:
        raise Invalid('invalid_fields')


def _synthetic_token(value, pattern, reason):
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise Invalid(reason)


def _optional_counter(value):
    if value is not None and not (type(value) is int and 0 <= value <= _MAX_COUNTER):
        raise Invalid('invalid_counter')


def _validate_memory_policy(policy):
    _exact_fields(policy, _MEMORY_POLICY_FIELDS)
    if type(policy['require_evidence']) is not bool:
        raise Invalid('invalid_memory_policy')
    devices = policy['participating_devices']
    if type(devices) not in (tuple, list):
        raise Invalid('invalid_memory_policy')
    seen = set()
    validated = []
    for device_id in devices:
        _synthetic_token(device_id, _DEVICE_ID_RE, 'invalid_device_id')
        if device_id in seen:
            raise Invalid('duplicate_device_id')
        seen.add(device_id)
        validated.append(device_id)
    if policy['require_evidence'] and not validated:
        raise Invalid('invalid_memory_policy')
    return tuple(sorted(validated)), policy['require_evidence']


def _validate_snapshot(snapshot):
    if snapshot is None:
        return None
    if type(snapshot) not in (tuple, list):
        raise Invalid('invalid_memory_snapshot')
    by_device = {}
    for entry in snapshot:
        _exact_fields(entry, _MEMORY_READING_FIELDS)
        _synthetic_token(entry['device_id'], _DEVICE_ID_RE, 'invalid_device_id')
        _synthetic_token(entry['generation'], _GENERATION_RE, 'invalid_counter_generation')
        _optional_counter(entry['uncorrectable_errors'])
        device_id = entry['device_id']
        if device_id in by_device:
            raise Invalid('duplicate_device_id')
        by_device[device_id] = {
            'device_id': device_id,
            'generation': entry['generation'],
            'uncorrectable_errors': entry['uncorrectable_errors'],
        }
    return by_device


def _validate_idle_snapshot(snapshot):
    if snapshot is None:
        return None
    _exact_fields(snapshot, _IDLE_SNAPSHOT_FIELDS)
    if type(snapshot['service_state']) is not str or snapshot['service_state'] not in _SERVICE_STATES:
        raise Invalid('invalid_service_state')
    return {
        'service_state': snapshot['service_state'],
        'readings': _validate_snapshot(snapshot['readings']),
    }


def _classify_transition(start, end):
    if start is None or end is None:
        return 'missing_coverage', None
    if start['generation'] != end['generation']:
        return 'reset', None
    start_count = start['uncorrectable_errors']
    end_count = end['uncorrectable_errors']
    if start_count is None or end_count is None:
        return 'missing_coverage', None
    if end_count > start_count:
        return 'new_error', end_count - start_count
    if end_count < start_count:
        return 'decreasing', None
    return 'unchanged', 0


def _evaluate_memory_health(policy, evidence, idle_snapshot=None):
    devices, require_evidence = _validate_memory_policy(policy)
    idle = _validate_idle_snapshot(idle_snapshot)
    if not require_evidence:
        if evidence is not None:
            _exact_fields(evidence, _MEMORY_EVIDENCE_FIELDS)
            for phase in ('before_load', 'after_load', 'after_steady'):
                _validate_snapshot(evidence[phase])
        return None
    if evidence is None:
        snapshots = {'before_load': None, 'after_load': None, 'after_steady': None}
    else:
        _exact_fields(evidence, _MEMORY_EVIDENCE_FIELDS)
        snapshots = {
            phase: _validate_snapshot(evidence[phase])
            for phase in ('before_load', 'after_load', 'after_steady')
        }
    reason_prefix = {
        'new_error': 'memory_uncorrectable_error',
        'missing_coverage': 'memory_coverage_missing',
        'decreasing': 'memory_counter_decreased',
        'reset': 'memory_counter_reset',
    }
    reasons = []
    transitions = []
    for phase, start_key, end_key in (
            ('load', 'before_load', 'after_load'),
            ('steady', 'after_load', 'after_steady')):
        start_map = snapshots[start_key]
        end_map = snapshots[end_key]
        for device_id in devices:
            start = None if start_map is None else start_map.get(device_id)
            end = None if end_map is None else end_map.get(device_id)
            outcome, delta = _classify_transition(start, end)
            transitions.append({
                'phase': phase,
                'device_id': device_id,
                'outcome': outcome,
                'delta': delta,
                'start_generation': None if start is None else start['generation'],
                'end_generation': None if end is None else end['generation'],
                'start_count': None if start is None else start['uncorrectable_errors'],
                'end_count': None if end is None else end['uncorrectable_errors'],
            })
            if outcome != 'unchanged':
                reasons.append(f'{reason_prefix[outcome]}_{phase}_{device_id}')
    return {
        'status': 'hold' if reasons else 'ready',
        'devices': list(devices),
        'transitions': transitions,
        'hold_reasons': reasons,
        'later_idle_observed': bool(idle is not None and idle['service_state'] == 'idle'),
    }


def _compare_with_memory_health(record, limits, memory_policy=None,
                                memory_evidence=None, idle_snapshot=None):
    base = compare(record, limits)
    if memory_policy is None:
        if memory_evidence is not None or idle_snapshot is not None:
            raise Invalid('missing_memory_policy')
        return base
    health = _evaluate_memory_health(memory_policy, memory_evidence, idle_snapshot=idle_snapshot)
    if health is None:
        return base
    hold_reasons = list(base['hold_reasons']) + list(health['hold_reasons'])
    status = 'hold' if hold_reasons else 'ready'
    result = deepcopy(base)
    result['status'] = status
    result['hold_reasons'] = hold_reasons
    result['memory_health'] = health
    result['retry_allowed'] = (status == 'ready')
    return result


def _memory_policy(devices=('synthetic-accel-0',), require_evidence=True):
    return {'participating_devices': list(devices), 'require_evidence': require_evidence}


def _memory_reading(device_id, count, generation='gen-1'):
    return {
        'device_id': device_id,
        'generation': generation,
        'uncorrectable_errors': count,
    }


def _memory_evidence(before_load, after_load, after_steady):
    return {
        'before_load': before_load,
        'after_load': after_load,
        'after_steady': after_steady,
    }


class AcceleratorMemoryHealthTests(unittest.TestCase):
    def test_adequate_capacity_and_idle_coexist_with_load_error(self):
        evidence = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 1)],
            after_steady=[_memory_reading('synthetic-accel-0', 1)],
        )
        idle = {
            'service_state': 'idle',
            'readings': [_memory_reading('synthetic-accel-0', 1)],
        }
        base = compare(record(), limits())
        self.assertEqual(base['status'], 'ready')
        self.assertEqual(base['hold_reasons'], [])

        result = _compare_with_memory_health(
            record(), limits(), _memory_policy(), evidence, idle_snapshot=idle)
        self.assertEqual(result['status'], 'hold')
        self.assertFalse(result['retry_allowed'])
        self.assertTrue(result['memory_health']['later_idle_observed'])
        self.assertEqual(result['hold_reasons'], [
            'memory_uncorrectable_error_load_synthetic-accel-0',
        ])
        by_phase = {item['phase']: item for item in result['memory_health']['transitions']}
        self.assertEqual(by_phase['load']['outcome'], 'new_error')
        self.assertEqual(by_phase['load']['delta'], 1)
        self.assertEqual(by_phase['steady']['outcome'], 'unchanged')
        self.assertEqual(by_phase['steady']['delta'], 0)

    def test_adequate_capacity_and_idle_coexist_with_steady_error(self):
        evidence = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 0)],
            after_steady=[_memory_reading('synthetic-accel-0', 2)],
        )
        idle = {
            'service_state': 'idle',
            'readings': [_memory_reading('synthetic-accel-0', 2)],
        }
        result = _compare_with_memory_health(
            record(), limits(), _memory_policy(), evidence, idle_snapshot=idle)
        self.assertEqual(result['status'], 'hold')
        self.assertFalse(result['retry_allowed'])
        self.assertTrue(result['memory_health']['later_idle_observed'])
        self.assertEqual(result['hold_reasons'], [
            'memory_uncorrectable_error_steady_synthetic-accel-0',
        ])
        by_phase = {item['phase']: item for item in result['memory_health']['transitions']}
        self.assertEqual(by_phase['load']['outcome'], 'unchanged')
        self.assertEqual(by_phase['load']['delta'], 0)
        self.assertEqual(by_phase['steady']['outcome'], 'new_error')
        self.assertEqual(by_phase['steady']['delta'], 2)

    def test_unchanged_historical_count_is_distinct_from_new_error(self):
        historical = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 5)],
            after_load=[_memory_reading('synthetic-accel-0', 5)],
            after_steady=[_memory_reading('synthetic-accel-0', 5)],
        )
        ready = _compare_with_memory_health(
            record(), limits(), _memory_policy(), historical)
        self.assertEqual(ready['status'], 'ready')
        self.assertTrue(ready['retry_allowed'])
        self.assertEqual(ready['hold_reasons'], [])
        self.assertEqual(
            [t['outcome'] for t in ready['memory_health']['transitions']],
            ['unchanged', 'unchanged'],
        )
        self.assertEqual(
            [t['delta'] for t in ready['memory_health']['transitions']],
            [0, 0],
        )

        new_error = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 5)],
            after_load=[_memory_reading('synthetic-accel-0', 6)],
            after_steady=[_memory_reading('synthetic-accel-0', 6)],
        )
        held = _compare_with_memory_health(
            record(), limits(), _memory_policy(), new_error)
        self.assertEqual(held['status'], 'hold')
        self.assertFalse(held['retry_allowed'])
        self.assertEqual(held['hold_reasons'], [
            'memory_uncorrectable_error_load_synthetic-accel-0',
        ])
        self.assertEqual(
            [(t['phase'], t['outcome'], t['delta']) for t in held['memory_health']['transitions']],
            [('load', 'new_error', 1), ('steady', 'unchanged', 0)],
        )

    def test_zero_and_maximum_counters_and_overflow(self):
        zero_ev = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 0)],
            after_steady=[_memory_reading('synthetic-accel-0', 0)],
        )
        self.assertEqual(
            _compare_with_memory_health(record(), limits(), _memory_policy(), zero_ev)['status'],
            'ready',
        )

        max_ev = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', _MAX_COUNTER)],
            after_load=[_memory_reading('synthetic-accel-0', _MAX_COUNTER)],
            after_steady=[_memory_reading('synthetic-accel-0', _MAX_COUNTER)],
        )
        max_ready = _compare_with_memory_health(record(), limits(), _memory_policy(), max_ev)
        self.assertEqual(max_ready['status'], 'ready')
        self.assertTrue(max_ready['retry_allowed'])

        hit_max = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', _MAX_COUNTER - 1)],
            after_load=[_memory_reading('synthetic-accel-0', _MAX_COUNTER)],
            after_steady=[_memory_reading('synthetic-accel-0', _MAX_COUNTER)],
        )
        held = _compare_with_memory_health(record(), limits(), _memory_policy(), hit_max)
        self.assertEqual(held['status'], 'hold')
        self.assertFalse(held['retry_allowed'])
        self.assertEqual(held['memory_health']['transitions'][0]['delta'], 1)

        for bad_count in (-1, _MAX_COUNTER + 1):
            with self.subTest(bad_count=bad_count):
                bad_ev = _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', bad_count)],
                    after_load=[_memory_reading('synthetic-accel-0', 0)],
                    after_steady=[_memory_reading('synthetic-accel-0', 0)],
                )
                with self.assertRaises(Invalid) as raised:
                    _compare_with_memory_health(record(), limits(), _memory_policy(), bad_ev)
                self.assertEqual(str(raised.exception), 'invalid_counter')

    def test_missing_coverage_decreasing_counts_and_reset_are_distinct(self):
        cases = (
            (
                'missing_evidence_object',
                None,
                ['memory_coverage_missing_load_synthetic-accel-0',
                 'memory_coverage_missing_steady_synthetic-accel-0'],
                ['missing_coverage', 'missing_coverage'],
            ),
            (
                'missing_device_after_load',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 0)],
                    after_load=[],
                    after_steady=[_memory_reading('synthetic-accel-0', 0)],
                ),
                ['memory_coverage_missing_load_synthetic-accel-0',
                 'memory_coverage_missing_steady_synthetic-accel-0'],
                ['missing_coverage', 'missing_coverage'],
            ),
            (
                'null_count_after_steady',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 0)],
                    after_load=[_memory_reading('synthetic-accel-0', 0)],
                    after_steady=[_memory_reading('synthetic-accel-0', None)],
                ),
                ['memory_coverage_missing_steady_synthetic-accel-0'],
                ['unchanged', 'missing_coverage'],
            ),
            (
                'decreasing_count_same_generation',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 4)],
                    after_load=[_memory_reading('synthetic-accel-0', 3)],
                    after_steady=[_memory_reading('synthetic-accel-0', 3)],
                ),
                ['memory_counter_decreased_load_synthetic-accel-0'],
                ['decreasing', 'unchanged'],
            ),
            (
                'reset_with_equal_zero_counts',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 0, generation='gen-1')],
                    after_load=[_memory_reading('synthetic-accel-0', 0, generation='gen-2')],
                    after_steady=[_memory_reading('synthetic-accel-0', 0, generation='gen-2')],
                ),
                ['memory_counter_reset_load_synthetic-accel-0'],
                ['reset', 'unchanged'],
            ),
            (
                'reset_with_equal_historical_counts',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 5, generation='gen-1')],
                    after_load=[_memory_reading('synthetic-accel-0', 5, generation='gen-2')],
                    after_steady=[_memory_reading('synthetic-accel-0', 5, generation='gen-2')],
                ),
                ['memory_counter_reset_load_synthetic-accel-0'],
                ['reset', 'unchanged'],
            ),
            (
                'reset_with_lower_count_not_confused_with_decrease',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 7, generation='gen-1')],
                    after_load=[_memory_reading('synthetic-accel-0', 0, generation='gen-2')],
                    after_steady=[_memory_reading('synthetic-accel-0', 0, generation='gen-2')],
                ),
                ['memory_counter_reset_load_synthetic-accel-0'],
                ['reset', 'unchanged'],
            ),
            (
                'reset_with_higher_count_not_subtracted_across_generations',
                _memory_evidence(
                    before_load=[_memory_reading('synthetic-accel-0', 1, generation='gen-1')],
                    after_load=[_memory_reading('synthetic-accel-0', 9, generation='gen-2')],
                    after_steady=[_memory_reading('synthetic-accel-0', 9, generation='gen-2')],
                ),
                ['memory_counter_reset_load_synthetic-accel-0'],
                ['reset', 'unchanged'],
            ),
        )
        for name, evidence, expected_reasons, expected_outcomes in cases:
            with self.subTest(case=name):
                result = _compare_with_memory_health(
                    record(), limits(), _memory_policy(), evidence)
                self.assertEqual(result['status'], 'hold')
                self.assertFalse(result['retry_allowed'])
                self.assertEqual(result['hold_reasons'], expected_reasons)
                self.assertEqual(
                    [t['outcome'] for t in result['memory_health']['transitions']],
                    expected_outcomes,
                )
                for transition in result['memory_health']['transitions']:
                    if transition['outcome'] == 'reset':
                        self.assertIsNone(transition['delta'])

    def test_device_reordering_is_deterministic_and_non_mutating(self):
        policy = _memory_policy(('synthetic-accel-1', 'synthetic-accel-0'))
        ordered = _memory_evidence(
            before_load=[
                _memory_reading('synthetic-accel-0', 1),
                _memory_reading('synthetic-accel-1', 0),
            ],
            after_load=[
                _memory_reading('synthetic-accel-0', 1),
                _memory_reading('synthetic-accel-1', 0),
            ],
            after_steady=[
                _memory_reading('synthetic-accel-0', 1),
                _memory_reading('synthetic-accel-1', 0),
            ],
        )
        reordered = _memory_evidence(
            before_load=[
                _memory_reading('synthetic-accel-1', 0),
                _memory_reading('synthetic-accel-0', 1),
            ],
            after_load=[
                _memory_reading('synthetic-accel-0', 1),
                _memory_reading('synthetic-accel-1', 0),
            ],
            after_steady=[
                _memory_reading('synthetic-accel-1', 0),
                _memory_reading('synthetic-accel-0', 1),
            ],
        )
        before_policy, before_reordered = deepcopy(policy), deepcopy(reordered)
        first = _compare_with_memory_health(record(), limits(), policy, ordered)
        second = _compare_with_memory_health(record(), limits(), policy, reordered)
        self.assertEqual(first, second)
        self.assertEqual(first['status'], 'ready')
        self.assertEqual(policy, before_policy)
        self.assertEqual(reordered, before_reordered)

    def test_one_affected_device_among_two(self):
        policy = _memory_policy(('synthetic-accel-0', 'synthetic-accel-1'))
        evidence = _memory_evidence(
            before_load=[
                _memory_reading('synthetic-accel-0', 0),
                _memory_reading('synthetic-accel-1', 0),
            ],
            after_load=[
                _memory_reading('synthetic-accel-1', 0),
                _memory_reading('synthetic-accel-0', 0),
            ],
            after_steady=[
                _memory_reading('synthetic-accel-0', 0),
                _memory_reading('synthetic-accel-1', 2),
            ],
        )
        result = _compare_with_memory_health(record(), limits(), policy, evidence)
        self.assertEqual(result['status'], 'hold')
        self.assertFalse(result['retry_allowed'])
        self.assertEqual(result['hold_reasons'], [
            'memory_uncorrectable_error_steady_synthetic-accel-1',
        ])
        by_key = {
            (t['phase'], t['device_id']): (t['outcome'], t['delta'])
            for t in result['memory_health']['transitions']
        }
        self.assertEqual(by_key[('load', 'synthetic-accel-0')], ('unchanged', 0))
        self.assertEqual(by_key[('load', 'synthetic-accel-1')], ('unchanged', 0))
        self.assertEqual(by_key[('steady', 'synthetic-accel-0')], ('unchanged', 0))
        self.assertEqual(by_key[('steady', 'synthetic-accel-1')], ('new_error', 2))

    def test_clean_readings_and_later_idle_cannot_clear_fault_or_trigger_retry(self):
        evidence = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0, generation='gen-1')],
            after_load=[_memory_reading('synthetic-accel-0', 1, generation='gen-1')],
            after_steady=[_memory_reading('synthetic-accel-0', 1, generation='gen-1')],
        )
        for label, idle in (
                ('same_gen_clean', {'service_state': 'idle', 'readings': [_memory_reading('synthetic-accel-0', 1, generation='gen-1')]}),
                ('new_gen_zero', {'service_state': 'idle', 'readings': [_memory_reading('synthetic-accel-0', 0, generation='gen-2')]}),
                ('missing_idle_readings', {'service_state': 'idle', 'readings': None}),
        ):
            with self.subTest(idle_case=label):
                result = _compare_with_memory_health(
                    record(), limits(), _memory_policy(), evidence, idle_snapshot=idle)
                self.assertEqual(result['status'], 'hold')
                self.assertFalse(result['retry_allowed'])
                self.assertTrue(result['memory_health']['later_idle_observed'])
                self.assertEqual(result['hold_reasons'], [
                    'memory_uncorrectable_error_load_synthetic-accel-0',
                ])

    def test_resource_holds_survive_with_clean_and_faulted_memory_health(self):
        held_record = record()
        held_record['steady_state']['available_headroom_bytes'] = limits()['min_steady_headroom_bytes'] - 1
        clean_ev = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 0)],
            after_steady=[_memory_reading('synthetic-accel-0', 0)],
        )
        result = _compare_with_memory_health(
            held_record, limits(), _memory_policy(), clean_ev)
        self.assertEqual(result['status'], 'hold')
        self.assertFalse(result['retry_allowed'])
        self.assertEqual(result['memory_health']['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [
            'insufficient_steady_state_available_headroom_bytes',
        ])

        fault_ev = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 1)],
            after_steady=[_memory_reading('synthetic-accel-0', 1)],
        )
        combined = _compare_with_memory_health(
            held_record, limits(), _memory_policy(), fault_ev)
        self.assertEqual(combined['status'], 'hold')
        self.assertFalse(combined['retry_allowed'])
        self.assertEqual(combined['hold_reasons'], [
            'insufficient_steady_state_available_headroom_bytes',
            'memory_uncorrectable_error_load_synthetic-accel-0',
        ])

        missing_rec = _compare_with_memory_health(
            None, limits(), _memory_policy(), clean_ev)
        self.assertEqual(missing_rec['status'], 'hold')
        self.assertFalse(missing_rec['retry_allowed'])
        self.assertEqual(missing_rec['hold_reasons'], ['server_record_missing'])

    def test_ordinary_cpu_case_remains_unchanged(self):
        cpu_record = record()
        cpu_record['placement'] = {'configured': 'none', 'observed': 'cpu'}
        cpu_limits = limits()
        cpu_limits['required_placement'] = 'cpu'
        expected = compare(cpu_record, cpu_limits)
        self.assertEqual(expected['status'], 'ready')
        self.assertEqual(_compare_with_memory_health(cpu_record, cpu_limits), expected)
        self.assertEqual(
            _compare_with_memory_health(
                cpu_record, cpu_limits,
                memory_policy=_memory_policy(devices=(), require_evidence=False),
            ),
            expected,
        )

    def test_malformed_values_and_types_fail_closed(self):
        good_ev = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 0)],
            after_steady=[_memory_reading('synthetic-accel-0', 0)],
        )
        bad_cases = (
            ('bool_count', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', True)], [], []), None, 'invalid_counter'),
            ('float_count', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', 0.0)], [], []), None, 'invalid_counter'),
            ('str_count', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', '0')], [], []), None, 'invalid_counter'),
            ('bad_device_id', _memory_policy(), _memory_evidence([_memory_reading('real-gpu-host', 0)], [], []), None, 'invalid_device_id'),
            ('equal_str_device', _memory_policy(), _memory_evidence([_memory_reading(EqualString('synthetic-accel-0'), 0)], [], []), None, 'invalid_device_id'),
            ('bad_generation', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', 0, generation='boot-uuid')], [], []), None, 'invalid_counter_generation'),
            ('equal_str_generation', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', 0, generation=EqualString('gen-1'))], [], []), None, 'invalid_counter_generation'),
            ('duplicate_device_in_snapshot', _memory_policy(), _memory_evidence([_memory_reading('synthetic-accel-0', 0), _memory_reading('synthetic-accel-0', 0)], [], []), None, 'duplicate_device_id'),
            ('extra_reading_field', _memory_policy(), _memory_evidence([{**_memory_reading('synthetic-accel-0', 0), 'private': 'sentinel'}], [], []), None, 'invalid_fields'),
            ('equal_str_reading_key', _memory_policy(), _memory_evidence([{EqualString('device_id'): 'synthetic-accel-0', 'generation': 'gen-1', 'uncorrectable_errors': 0}], [], []), None, 'invalid_fields'),
            ('snapshot_dict_not_list', _memory_policy(), _memory_evidence({'synthetic-accel-0': 0}, [], []), None, 'invalid_memory_snapshot'),
            ('empty_devices_required', _memory_policy(devices=(), require_evidence=True), good_ev, None, 'invalid_memory_policy'),
            ('duplicate_policy_device', _memory_policy(devices=('synthetic-accel-0', 'synthetic-accel-0')), good_ev, None, 'duplicate_device_id'),
            ('non_bool_require_evidence', _memory_policy(require_evidence=1), good_ev, None, 'invalid_memory_policy'),
            ('bad_idle_state', _memory_policy(), good_ev, {'service_state': 'restarting', 'readings': []}, 'invalid_service_state'),
            ('evidence_without_policy', None, good_ev, None, 'missing_memory_policy'),
            ('idle_without_policy', None, None, {'service_state': 'idle', 'readings': []}, 'missing_memory_policy'),
        )
        for name, policy, evidence, idle, expected_reason in bad_cases:
            with self.subTest(case=name):
                with self.assertRaises(Invalid) as raised:
                    _compare_with_memory_health(
                        record(), limits(), policy, evidence, idle_snapshot=idle)
                self.assertEqual(str(raised.exception), expected_reason)
                self.assertNotIn('sentinel', str(raised.exception))
                self.assertNotIn('real-gpu-host', str(raised.exception))
                self.assertNotIn('boot-uuid', str(raised.exception))

    def test_json_roundtrip_and_summary_mutation_isolation(self):
        sample, cap = record(), limits()
        policy = _memory_policy(('synthetic-accel-0', 'synthetic-accel-1'))
        evidence = _memory_evidence(
            before_load=[_memory_reading('synthetic-accel-0', 0), _memory_reading('synthetic-accel-1', 0)],
            after_load=[_memory_reading('synthetic-accel-0', 0), _memory_reading('synthetic-accel-1', 1)],
            after_steady=[_memory_reading('synthetic-accel-0', 0), _memory_reading('synthetic-accel-1', 1)],
        )
        original_inputs = deepcopy((sample, cap, policy, evidence))
        summary = _compare_with_memory_health(sample, cap, policy, evidence)
        expected = deepcopy(summary)
        restored = json.loads(json.dumps(summary))
        self.assertEqual(restored, expected)

        summary['hold_reasons'].append('sentinel')
        summary['memory_health']['devices'].append('synthetic-accel-99')
        summary['memory_health']['transitions'][0]['delta'] = 999
        self.assertEqual((sample, cap, policy, evidence), original_inputs)
        self.assertEqual(_compare_with_memory_health(sample, cap, policy, evidence), expected)


if __name__ == '__main__':
    unittest.main()
