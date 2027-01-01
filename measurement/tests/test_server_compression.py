"""Standalone synthetic compression-pool accounting exercise.

Demonstrates how a server RAM budget can be misjudged when logical compressed
contents are charged as physical RAM or when an already-included compression
pool is added a second time. All fixtures and limits are synthetic and local to
tests; no wire fields, OS probes, client RSS estimates or performance claims
are introduced.
"""

from copy import deepcopy
import json
import unittest

from measurement.schema import Invalid, require
from measurement.tests.server_record import (
    CONFIGURED,
    FIXTURES,
    MAX_COUNTER,
    OBSERVED,
    PHASE_FIELDS,
    SCHEMA,
    STEADY_FIELDS,
    compare,
)


SCOPES = frozenset(('server_exclusive', 'shared_pool'))
INCLUSIONS = frozenset(('included_in_reported', 'excluded_from_reported'))

OBS_COMMON_FIELDS = frozenset((
    'scope',
    'inclusion',
    'reported_server_ram_bytes',
    'logical_compressed_bytes',
    'physical_pool_bytes',
    'attributed_pool_bytes',
    'accelerator_memory_bytes',
    'available_headroom_bytes',
    'storage_read_bytes',
    'storage_write_bytes',
    'throttling',
))
COLD_OBS_FIELDS = OBS_COMMON_FIELDS | {'duration_ms'}
STEADY_OBS_FIELDS = OBS_COMMON_FIELDS
TOP_FIELDS = frozenset(('schema', 'fixture_id', 'placement', 'cold_start', 'steady_state'))


def _check_fields(value, expected):
    require(type(value) is dict and all(type(name) is str for name in value),
            'invalid_fields')
    require(value.keys() == expected, 'invalid_fields')


def _check_counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER),
            'invalid_counter')


def _validate_observation(obs, fields):
    _check_fields(obs, fields)
    require(type(obs['scope']) is str and obs['scope'] in SCOPES,
            'invalid_scope')
    require(type(obs['inclusion']) is str and obs['inclusion'] in INCLUSIONS,
            'invalid_inclusion')
    for name in fields - {'scope', 'inclusion', 'throttling'}:
        _check_counter(obs[name])
    require(obs['throttling'] is None or type(obs['throttling']) is bool,
            'invalid_throttling')


def _validate_fixture(fixture):
    _check_fields(fixture, TOP_FIELDS)
    require(type(fixture['schema']) is str and fixture['schema'] == SCHEMA,
            'unsupported_schema')
    require(type(fixture['fixture_id']) is str and fixture['fixture_id'] in FIXTURES,
            'unexpected_fixture_id')
    place = fixture['placement']
    _check_fields(place, {'configured', 'observed'})
    require(type(place['configured']) is str and place['configured'] in CONFIGURED,
            'invalid_configured_placement')
    require(place['observed'] is None or
            (type(place['observed']) is str and place['observed'] in OBSERVED),
            'invalid_observed_placement')
    _validate_observation(fixture['cold_start'], COLD_OBS_FIELDS)
    _validate_observation(fixture['steady_state'], STEADY_OBS_FIELDS)


def reconcile_phase(phase_name, obs):
    """Reconcile reported server RAM and compression-pool physical cost.

    Returns ``(reconciled_server_ram_bytes, reasons)``. Logical compressed
    bytes are never charged as physical RAM. Unknowns and contradictions return
    ``None`` with a sanitized hold reason rather than fabricating a total.
    """
    fields = COLD_OBS_FIELDS if phase_name == 'cold_start' else STEADY_OBS_FIELDS
    _validate_observation(obs, fields)
    scope = obs['scope']
    inclusion = obs['inclusion']
    reported = obs['reported_server_ram_bytes']
    physical = obs['physical_pool_bytes']
    attributed = obs['attributed_pool_bytes']
    reasons = []

    if physical is None:
        reasons.append(f'missing_{phase_name}_physical_pool_bytes')
    if reported is None:
        reasons.append(f'missing_{phase_name}_reported_server_ram_bytes')

    if scope == 'shared_pool':
        if attributed is None:
            reasons.append(f'unknown_{phase_name}_shared_pool_attribution')
        elif physical is not None and attributed > physical:
            reasons.append(f'contradictory_{phase_name}_pool_attribution')
        if reasons:
            return None, reasons
        if inclusion == 'included_in_reported':
            if reported < attributed:
                return None, [f'contradictory_{phase_name}_reported_total']
            return reported, []
        total = reported + attributed
        if total > MAX_COUNTER:
            return None, [f'overflow_{phase_name}_server_ram_bytes']
        return total, []

    # scope == 'server_exclusive'
    if attributed is not None and physical is not None and attributed != physical:
        reasons.append(f'contradictory_{phase_name}_pool_attribution')
    if reasons:
        return None, reasons
    if inclusion == 'included_in_reported':
        if reported < physical:
            return None, [f'contradictory_{phase_name}_reported_total']
        return reported, []
    total = reported + physical
    if total > MAX_COUNTER:
        return None, [f'overflow_{phase_name}_server_ram_bytes']
    return total, []


def _to_server_record(fixture, cold_ram, steady_ram):
    """Build a standard server_record dict with no extra wire fields."""
    cold_obs = fixture['cold_start']
    steady_obs = fixture['steady_state']
    cold = {key: (cold_ram if key == 'server_ram_bytes' else cold_obs[key])
            for key in PHASE_FIELDS}
    steady = {key: (steady_ram if key == 'server_ram_bytes' else steady_obs[key])
              for key in STEADY_FIELDS}
    return {
        'schema': fixture['schema'],
        'fixture_id': fixture['fixture_id'],
        'placement': {
            'configured': fixture['placement']['configured'],
            'observed': fixture['placement']['observed'],
        },
        'cold_start': cold,
        'steady_state': steady,
    }


def evaluate_compression_fixture(fixture, limits):
    """Reconcile compression observations and compare via server_record.compare."""
    _validate_fixture(fixture)
    cold_ram, cold_reasons = reconcile_phase('cold_start', fixture['cold_start'])
    steady_ram, steady_reasons = reconcile_phase('steady_state', fixture['steady_state'])
    record = _to_server_record(fixture, cold_ram, steady_ram)
    summary = compare(record, limits)
    accounting_reasons = cold_reasons + steady_reasons
    if accounting_reasons:
        summary['status'] = 'hold'
        summary['hold_reasons'] = accounting_reasons + summary['hold_reasons']
    return summary


def base_observation(*, duration=None, scope='server_exclusive',
                     inclusion='included_in_reported',
                     reported=8_000_000_000, logical=4_000_000_000,
                     physical=1_500_000_000, attributed=1_500_000_000,
                     accelerator=6_000_000_000, headroom=2_000_000_000,
                     read_bytes=0, write_bytes=0, throttling=False):
    obs = {
        'scope': scope,
        'inclusion': inclusion,
        'reported_server_ram_bytes': reported,
        'logical_compressed_bytes': logical,
        'physical_pool_bytes': physical,
        'attributed_pool_bytes': attributed,
        'accelerator_memory_bytes': accelerator,
        'available_headroom_bytes': headroom,
        'storage_read_bytes': read_bytes,
        'storage_write_bytes': write_bytes,
        'throttling': throttling,
    }
    if duration is not None:
        obs['duration_ms'] = duration
    return obs


def make_fixture(*, cold=None, steady=None, fixture_id='synthetic-candidate'):
    return {
        'schema': SCHEMA,
        'fixture_id': fixture_id,
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': cold if cold is not None else base_observation(
            duration=1200,
            reported=8_000_000_000,
            logical=4_000_000_000,
            physical=1_500_000_000,
            attributed=1_500_000_000,
            accelerator=6_000_000_000,
            headroom=2_000_000_000,
            read_bytes=90_000_000,
            write_bytes=1_000_000,
        ),
        'steady_state': steady if steady is not None else base_observation(
            reported=7_500_000_000,
            logical=4_000_000_000,
            physical=1_200_000_000,
            attributed=1_200_000_000,
            accelerator=5_500_000_000,
            headroom=2_500_000_000,
            read_bytes=0,
            write_bytes=0,
        ),
    }


def make_limits(**overrides):
    caps = {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': 8_000_000_000,
        'max_cold_accelerator_memory_bytes': 8_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 100_000_000,
        'max_cold_storage_write_bytes': 2_000_000,
        'max_steady_server_ram_bytes': 7_500_000_000,
        'max_steady_accelerator_memory_bytes': 7_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 10_000_000,
        'max_steady_storage_write_bytes': 10_000_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }
    caps.update(overrides)
    return caps


class EqualString(str):
    """String subclass equal to builtin str but outside the closed contract."""


class ServerCompressionTests(unittest.TestCase):
    def test_inclusive_and_exclusive_equivalent_observations_match(self):
        inclusive = make_fixture(
            cold=base_observation(
                duration=1200,
                scope='server_exclusive',
                inclusion='included_in_reported',
                reported=8_000_000_000,
                logical=4_000_000_000,
                physical=1_500_000_000,
                attributed=1_500_000_000,
                headroom=2_000_000_000,
            ),
            steady=base_observation(
                scope='server_exclusive',
                inclusion='included_in_reported',
                reported=7_500_000_000,
                logical=4_000_000_000,
                physical=1_200_000_000,
                attributed=1_200_000_000,
                headroom=2_500_000_000,
            ),
        )
        exclusive = make_fixture(
            cold=base_observation(
                duration=1200,
                scope='server_exclusive',
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                logical=4_000_000_000,
                physical=1_500_000_000,
                attributed=1_500_000_000,
                headroom=2_000_000_000,
            ),
            steady=base_observation(
                scope='server_exclusive',
                inclusion='excluded_from_reported',
                reported=6_300_000_000,
                logical=4_000_000_000,
                physical=1_200_000_000,
                attributed=1_200_000_000,
                headroom=2_500_000_000,
            ),
        )
        caps = make_limits()
        inc_result = evaluate_compression_fixture(inclusive, caps)
        exc_result = evaluate_compression_fixture(exclusive, caps)
        self.assertEqual(inc_result, exc_result)
        self.assertEqual(inc_result['status'], 'ready')
        self.assertEqual(inc_result['cold_start']['server_ram_bytes'], 8_000_000_000)
        self.assertEqual(inc_result['steady_state']['server_ram_bytes'], 7_500_000_000)
        self.assertEqual(inc_result['cold_start']['available_headroom_bytes'], 2_000_000_000)
        self.assertEqual(inc_result['steady_state']['available_headroom_bytes'], 2_500_000_000)

    def test_charging_logical_bytes_misjudges_server_ram_budget(self):
        # Case A: logical exceeds physical (overcharge causes false hold).
        overcharge_fixture = make_fixture(
            cold=base_observation(
                duration=1200,
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                logical=4_000_000_000,
                physical=1_500_000_000,
                attributed=1_500_000_000,
            ),
            steady=base_observation(
                inclusion='excluded_from_reported',
                reported=6_300_000_000,
                logical=4_000_000_000,
                physical=1_200_000_000,
                attributed=1_200_000_000,
            ),
        )
        caps = make_limits()
        reconciled = evaluate_compression_fixture(overcharge_fixture, caps)
        self.assertEqual(reconciled['status'], 'ready')

        naive_over_record = _to_server_record(
            overcharge_fixture,
            overcharge_fixture['cold_start']['reported_server_ram_bytes']
            + overcharge_fixture['cold_start']['logical_compressed_bytes'],
            overcharge_fixture['steady_state']['reported_server_ram_bytes']
            + overcharge_fixture['steady_state']['logical_compressed_bytes'],
        )
        naive_over = compare(naive_over_record, caps)
        self.assertEqual(naive_over['status'], 'hold')
        self.assertEqual(naive_over['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
        ])

        # Case B: incompressible pool where physical exceeds logical (undercharge causes false ready).
        undercharge_fixture = make_fixture(
            cold=base_observation(
                duration=1200,
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                logical=1_000_000_000,
                physical=2_000_000_000,
                attributed=2_000_000_000,
            ),
            steady=base_observation(
                inclusion='excluded_from_reported',
                reported=6_300_000_000,
                logical=1_000_000_000,
                physical=1_500_000_000,
                attributed=1_500_000_000,
            ),
        )
        reconciled_under = evaluate_compression_fixture(undercharge_fixture, caps)
        self.assertEqual(reconciled_under['status'], 'hold')
        self.assertEqual(reconciled_under['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
        ])
        naive_under_record = _to_server_record(
            undercharge_fixture,
            undercharge_fixture['cold_start']['reported_server_ram_bytes']
            + undercharge_fixture['cold_start']['logical_compressed_bytes'],
            undercharge_fixture['steady_state']['reported_server_ram_bytes']
            + undercharge_fixture['steady_state']['logical_compressed_bytes'],
        )
        self.assertEqual(compare(naive_under_record, caps)['status'], 'ready')

    def test_double_counting_included_pool_causes_false_hold(self):
        fixture = make_fixture()
        caps = make_limits()
        reconciled = evaluate_compression_fixture(fixture, caps)
        self.assertEqual(reconciled['status'], 'ready')

        double_counted = _to_server_record(
            fixture,
            fixture['cold_start']['reported_server_ram_bytes']
            + fixture['cold_start']['physical_pool_bytes'],
            fixture['steady_state']['reported_server_ram_bytes']
            + fixture['steady_state']['physical_pool_bytes'],
        )
        wrong = compare(double_counted, caps)
        self.assertEqual(wrong['status'], 'hold')
        self.assertEqual(wrong['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
        ])

    def test_equal_logical_size_with_different_physical_costs(self):
        caps = make_limits(
            max_cold_server_ram_bytes=8_000_000_000,
            max_steady_server_ram_bytes=7_500_000_000,
        )
        compressible = make_fixture(
            cold=base_observation(
                duration=1200,
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                logical=4_000_000_000,
                physical=1_000_000_000,
                attributed=1_000_000_000,
            ),
            steady=base_observation(
                inclusion='excluded_from_reported',
                reported=6_000_000_000,
                logical=4_000_000_000,
                physical=1_000_000_000,
                attributed=1_000_000_000,
            ),
        )
        incompressible = make_fixture(
            cold=base_observation(
                duration=1200,
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                logical=4_000_000_000,
                physical=2_500_000_000,
                attributed=2_500_000_000,
            ),
            steady=base_observation(
                inclusion='excluded_from_reported',
                reported=6_000_000_000,
                logical=4_000_000_000,
                physical=2_500_000_000,
                attributed=2_500_000_000,
            ),
        )
        self.assertEqual(
            compressible['cold_start']['logical_compressed_bytes'],
            incompressible['cold_start']['logical_compressed_bytes'],
        )
        self.assertEqual(
            compressible['steady_state']['logical_compressed_bytes'],
            incompressible['steady_state']['logical_compressed_bytes'],
        )
        self.assertEqual(evaluate_compression_fixture(compressible, caps)['status'], 'ready')
        held = evaluate_compression_fixture(incompressible, caps)
        self.assertEqual(held['status'], 'hold')
        self.assertEqual(held['cold_start']['server_ram_bytes'], 9_000_000_000)
        self.assertEqual(held['steady_state']['server_ram_bytes'], 8_500_000_000)
        self.assertEqual(held['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
        ])

    def test_exact_limits_and_one_byte_excess(self):
        caps = make_limits(
            max_cold_server_ram_bytes=8_000_000_000,
            max_steady_server_ram_bytes=7_500_000_000,
        )
        exact = make_fixture(
            cold=base_observation(
                duration=1200,
                inclusion='excluded_from_reported',
                reported=6_500_000_000,
                physical=1_500_000_000,
                attributed=1_500_000_000,
            ),
            steady=base_observation(
                inclusion='excluded_from_reported',
                reported=6_300_000_000,
                physical=1_200_000_000,
                attributed=1_200_000_000,
            ),
        )
        self.assertEqual(evaluate_compression_fixture(exact, caps)['status'], 'ready')

        for phase, field, expected_reason in (
            ('cold_start', 'physical_pool_bytes', 'insufficient_cold_start_server_ram_bytes'),
            ('steady_state', 'physical_pool_bytes', 'insufficient_steady_state_server_ram_bytes'),
        ):
            with self.subTest(phase=phase):
                over = deepcopy(exact)
                over[phase][field] += 1
                over[phase]['attributed_pool_bytes'] += 1
                result = evaluate_compression_fixture(over, caps)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [expected_reason])

    def test_shared_pool_unknown_attribution_preserves_unknown_and_holds(self):
        caps = make_limits(
            max_cold_server_ram_bytes=MAX_COUNTER,
            max_steady_server_ram_bytes=MAX_COUNTER,
        )
        for inclusion in ('included_in_reported', 'excluded_from_reported'):
            with self.subTest(inclusion=inclusion):
                fixture = make_fixture(
                    cold=base_observation(
                        duration=1200,
                        scope='shared_pool',
                        inclusion=inclusion,
                        reported=7_000_000_000,
                        physical=2_000_000_000,
                        attributed=None,
                    ),
                    steady=base_observation(
                        scope='shared_pool',
                        inclusion=inclusion,
                        reported=6_500_000_000,
                        physical=2_000_000_000,
                        attributed=None,
                    ),
                )
                result = evaluate_compression_fixture(fixture, caps)
                self.assertEqual(result['status'], 'hold')
                self.assertIsNone(result['cold_start']['server_ram_bytes'])
                self.assertIsNone(result['steady_state']['server_ram_bytes'])
                self.assertIn('unknown_cold_start_shared_pool_attribution', result['hold_reasons'])
                self.assertIn('unknown_steady_state_shared_pool_attribution', result['hold_reasons'])
                self.assertIn('missing_cold_start_server_ram_bytes', result['hold_reasons'])
                self.assertIn('missing_steady_state_server_ram_bytes', result['hold_reasons'])

    def test_shared_pool_known_attribution_reconciles_correctly(self):
        caps = make_limits(
            max_cold_server_ram_bytes=8_000_000_000,
            max_steady_server_ram_bytes=7_500_000_000,
        )
        inclusive = make_fixture(
            cold=base_observation(
                duration=1200,
                scope='shared_pool',
                inclusion='included_in_reported',
                reported=8_000_000_000,
                physical=3_000_000_000,
                attributed=1_000_000_000,
            ),
            steady=base_observation(
                scope='shared_pool',
                inclusion='included_in_reported',
                reported=7_500_000_000,
                physical=3_000_000_000,
                attributed=900_000_000,
            ),
        )
        exclusive = make_fixture(
            cold=base_observation(
                duration=1200,
                scope='shared_pool',
                inclusion='excluded_from_reported',
                reported=7_000_000_000,
                physical=3_000_000_000,
                attributed=1_000_000_000,
            ),
            steady=base_observation(
                scope='shared_pool',
                inclusion='excluded_from_reported',
                reported=6_600_000_000,
                physical=3_000_000_000,
                attributed=900_000_000,
            ),
        )
        self.assertEqual(
            evaluate_compression_fixture(inclusive, caps),
            evaluate_compression_fixture(exclusive, caps),
        )
        self.assertEqual(evaluate_compression_fixture(inclusive, caps)['status'], 'ready')

    def test_contradictory_totals_and_attribution_preserve_unknown_and_hold(self):
        caps = make_limits(
            max_cold_server_ram_bytes=MAX_COUNTER,
            max_steady_server_ram_bytes=MAX_COUNTER,
        )
        cases = (
            (
                'exclusive_reported_below_included_pool',
                base_observation(
                    duration=1200,
                    scope='server_exclusive',
                    inclusion='included_in_reported',
                    reported=1_000_000_000,
                    physical=2_000_000_000,
                    attributed=2_000_000_000,
                ),
                'contradictory_cold_start_reported_total',
            ),
            (
                'exclusive_attribution_mismatch',
                base_observation(
                    duration=1200,
                    scope='server_exclusive',
                    inclusion='included_in_reported',
                    reported=8_000_000_000,
                    physical=2_000_000_000,
                    attributed=1_000_000_000,
                ),
                'contradictory_cold_start_pool_attribution',
            ),
            (
                'shared_attribution_exceeds_pool',
                base_observation(
                    duration=1200,
                    scope='shared_pool',
                    inclusion='excluded_from_reported',
                    reported=5_000_000_000,
                    physical=1_000_000_000,
                    attributed=2_000_000_000,
                ),
                'contradictory_cold_start_pool_attribution',
            ),
            (
                'shared_reported_below_attributed',
                base_observation(
                    duration=1200,
                    scope='shared_pool',
                    inclusion='included_in_reported',
                    reported=500_000_000,
                    physical=2_000_000_000,
                    attributed=1_000_000_000,
                ),
                'contradictory_cold_start_reported_total',
            ),
        )
        for name, cold_obs, expected_reason in cases:
            with self.subTest(case=name):
                fixture = make_fixture(cold=cold_obs)
                result = evaluate_compression_fixture(fixture, caps)
                self.assertEqual(result['status'], 'hold')
                self.assertIsNone(result['cold_start']['server_ram_bytes'])
                self.assertIn(expected_reason, result['hold_reasons'])
                self.assertIn('missing_cold_start_server_ram_bytes', result['hold_reasons'])

    def test_missing_physical_reading_differs_from_zero_and_holds(self):
        caps = make_limits()
        missing = make_fixture(
            cold=base_observation(duration=1200, physical=None, attributed=None),
            steady=base_observation(reported=7_500_000_000, physical=0, attributed=0),
        )
        result = evaluate_compression_fixture(missing, caps)
        self.assertEqual(result['status'], 'hold')
        self.assertIsNone(result['cold_start']['server_ram_bytes'])
        self.assertEqual(result['steady_state']['server_ram_bytes'], 7_500_000_000)
        self.assertIn('missing_cold_start_physical_pool_bytes', result['hold_reasons'])
        self.assertIn('missing_cold_start_server_ram_bytes', result['hold_reasons'])

        zero_pool = make_fixture(
            cold=base_observation(duration=1200, physical=0, attributed=0),
            steady=base_observation(reported=7_500_000_000, physical=0, attributed=0),
        )
        ready = evaluate_compression_fixture(zero_pool, caps)
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['cold_start']['server_ram_bytes'], 8_000_000_000)

    def test_exclusive_counter_overflow_preserves_unknown_and_holds(self):
        caps = make_limits(max_cold_server_ram_bytes=MAX_COUNTER)
        fixture = make_fixture(
            cold=base_observation(
                duration=1200,
                scope='server_exclusive',
                inclusion='excluded_from_reported',
                reported=MAX_COUNTER,
                physical=1,
                attributed=1,
            ),
        )
        result = evaluate_compression_fixture(fixture, caps)
        self.assertEqual(result['status'], 'hold')
        self.assertIsNone(result['cold_start']['server_ram_bytes'])
        self.assertIn('overflow_cold_start_server_ram_bytes', result['hold_reasons'])
        self.assertIn('missing_cold_start_server_ram_bytes', result['hold_reasons'])

    def test_sanitized_output_json_roundtrip_and_unchanged_inputs(self):
        fixture = make_fixture(
            cold=base_observation(duration=1200, physical=None, attributed=None),
            steady=base_observation(
                reported=7_500_000_000, physical=0, attributed=0, read_bytes=0, write_bytes=0),
        )
        caps = make_limits()
        original_fixture = deepcopy(fixture)
        original_caps = deepcopy(caps)

        summary = evaluate_compression_fixture(fixture, caps)
        self.assertEqual(fixture, original_fixture)
        self.assertEqual(caps, original_caps)
        self.assertEqual(set(summary), {
            'status', 'fixture_id', 'placement', 'cold_start', 'steady_state', 'hold_reasons'
        })
        self.assertEqual(set(summary['cold_start']), set(PHASE_FIELDS))
        self.assertEqual(set(summary['steady_state']), set(STEADY_FIELDS))
        rendered = json.dumps(summary)
        for forbidden in (
            'logical_compressed_bytes',
            'attributed_pool_bytes',
            'scope',
            'inclusion',
            'worker_rss_bytes',
        ):
            self.assertNotIn(forbidden, rendered)
        # No extra compression fields appear as keys in the server_record summary.
        self.assertNotIn('physical_pool_bytes', summary['cold_start'])
        self.assertNotIn('physical_pool_bytes', summary['steady_state'])
        self.assertIn('missing_cold_start_physical_pool_bytes', summary['hold_reasons'])

        restored = json.loads(rendered)
        self.assertEqual(restored, summary)
        self.assertIsNone(restored['cold_start']['server_ram_bytes'])
        self.assertEqual(restored['steady_state']['server_ram_bytes'], 7_500_000_000)
        self.assertEqual(restored['steady_state']['storage_read_bytes'], 0)

        # Mutating returned summary must not alter caller inputs or future evaluations.
        summary['cold_start']['server_ram_bytes'] = 123
        summary['hold_reasons'].append('sentinel')
        self.assertEqual(fixture, original_fixture)
        self.assertEqual(caps, original_caps)
        self.assertEqual(evaluate_compression_fixture(fixture, caps), restored)

    def test_invalid_declarations_and_types_fail_closed_without_leaking_values(self):
        bad_cases = (
            ('bad_scope', lambda f: f['cold_start'].__setitem__('scope', 'sentinel-scope'), 'invalid_scope'),
            ('subclass_scope', lambda f: f['cold_start'].__setitem__('scope', EqualString('shared_pool')), 'invalid_scope'),
            ('bad_inclusion', lambda f: f['steady_state'].__setitem__('inclusion', 'sentinel-inc'), 'invalid_inclusion'),
            ('bool_physical', lambda f: f['cold_start'].__setitem__('physical_pool_bytes', True), 'invalid_counter'),
            ('negative_logical', lambda f: f['steady_state'].__setitem__('logical_compressed_bytes', -1), 'invalid_counter'),
            ('overflow_physical', lambda f: f['cold_start'].__setitem__('physical_pool_bytes', MAX_COUNTER + 1), 'invalid_counter'),
            ('extra_field', lambda f: f['cold_start'].__setitem__('private', 'sentinel-private'), 'invalid_fields'),
            ('subclass_key', lambda f: f['steady_state'].__setitem__(EqualString('scope'), f['steady_state'].pop('scope')), 'invalid_fields'),
        )
        for name, mutate, expected_code in bad_cases:
            with self.subTest(case=name):
                fixture = make_fixture()
                mutate(fixture)
                with self.assertRaises(Invalid) as raised:
                    evaluate_compression_fixture(fixture, make_limits())
                self.assertEqual(str(raised.exception), expected_code)
                self.assertNotIn('sentinel-', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
