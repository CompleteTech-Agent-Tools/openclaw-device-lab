"""Tests for synthetic storage accounting layer reconciliation before compare."""

from copy import deepcopy
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import compare
from measurement.tests.server_storage_layers import (
    MAX_COUNTER,
    apply_storage_layer,
    duplicate_transfer_two_layers_fixture,
    logical_reads_zero_device_fixture,
    read_amplification_fixture,
    select_phase_totals,
)


class EqualString(str):
    """String subclass equal to a valid token but outside the exact-type contract."""


def base_record():
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': None,
            'storage_write_bytes': None,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': None,
            'storage_write_bytes': None,
            'throttling': False,
        },
    }


def base_limits():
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
        'max_steady_storage_read_bytes': 100_000_000,
        'max_steady_storage_write_bytes': 2_000_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


class ServerStorageLayersTests(unittest.TestCase):
    def test_logical_reads_with_zero_device_reads_through_compare(self):
        obs = logical_reads_zero_device_fixture()
        device_record = apply_storage_layer(base_record(), obs, 'device')
        cap = base_limits()
        cap['max_cold_storage_read_bytes'] = 0
        cap['max_steady_storage_read_bytes'] = 0
        result = compare(device_record, cap)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        self.assertEqual(result['cold_start']['storage_read_bytes'], 0)
        self.assertEqual(result['steady_state']['storage_read_bytes'], 0)
        self.assertEqual(result['cold_start']['storage_write_bytes'], 0)
        self.assertEqual(result['steady_state']['storage_write_bytes'], 0)

        logical_record = apply_storage_layer(base_record(), obs, 'server_request')
        logical_result = compare(logical_record, cap)
        self.assertEqual(logical_result['status'], 'hold')
        self.assertEqual(logical_result['hold_reasons'], [
            'insufficient_cold_start_storage_read_bytes',
            'insufficient_steady_state_storage_read_bytes',
        ])
        self.assertEqual(logical_result['cold_start']['storage_read_bytes'], 67_108_864)
        self.assertEqual(logical_result['steady_state']['storage_read_bytes'], 16_777_216)

        cache_record = apply_storage_layer(base_record(), obs, 'filesystem_cache')
        cache_totals = select_phase_totals(obs, 'filesystem_cache')
        self.assertEqual(cache_totals['cold_start']['storage_read_bytes'], 67_108_864)
        self.assertEqual(cache_totals['steady_state']['storage_read_bytes'], 16_777_216)
        self.assertEqual(cache_record['cold_start']['storage_read_bytes'], 67_108_864)

    def test_read_amplification_uses_only_selected_layer_and_exact_limits(self):
        obs = read_amplification_fixture()
        logical_totals = select_phase_totals(obs, 'server_request')
        device_totals = select_phase_totals(obs, 'device')
        self.assertEqual(logical_totals['cold_start']['storage_read_bytes'], 4_096)
        self.assertEqual(logical_totals['steady_state']['storage_read_bytes'], 1_024)
        self.assertEqual(device_totals['cold_start']['storage_read_bytes'], 65_536)
        self.assertEqual(device_totals['steady_state']['storage_read_bytes'], 8_192)

        # Exact limit passes for device layer
        cap = base_limits()
        cap['max_cold_storage_read_bytes'] = 65_536
        cap['max_steady_storage_read_bytes'] = 8_192
        exact = compare(apply_storage_layer(base_record(), obs, 'device'), cap)
        self.assertEqual(exact['status'], 'ready')
        self.assertEqual(exact['hold_reasons'], [])

        # One byte over holds for device layer (cold and steady independently)
        over_cold = base_limits()
        over_cold['max_cold_storage_read_bytes'] = 65_535
        over_cold['max_steady_storage_read_bytes'] = 8_192
        cold_result = compare(apply_storage_layer(base_record(), obs, 'device'), over_cold)
        self.assertEqual(cold_result['hold_reasons'], ['insufficient_cold_start_storage_read_bytes'])
        self.assertEqual(cold_result['cold_start']['storage_read_bytes'], 65_536)
        self.assertEqual(cold_result['steady_state']['storage_read_bytes'], 8_192)

        over_steady = base_limits()
        over_steady['max_cold_storage_read_bytes'] = 65_536
        over_steady['max_steady_storage_read_bytes'] = 8_191
        steady_result = compare(apply_storage_layer(base_record(), obs, 'device'), over_steady)
        self.assertEqual(steady_result['hold_reasons'], ['insufficient_steady_state_storage_read_bytes'])

        # Same tighter limit passes if operator explicitly chose server_request
        tight = base_limits()
        tight['max_cold_storage_read_bytes'] = 4_096
        tight['max_steady_storage_read_bytes'] = 1_024
        self.assertEqual(compare(apply_storage_layer(base_record(), obs, 'server_request'), tight)['status'], 'ready')

    def test_same_transfer_reported_at_two_layers_is_never_summed(self):
        obs = duplicate_transfer_two_layers_fixture()
        for layer in ('server_request', 'device'):
            with self.subTest(layer=layer):
                rec = apply_storage_layer(base_record(), obs, layer)
                cap = base_limits()
                cap['max_cold_storage_read_bytes'] = 8_192
                cap['max_steady_storage_read_bytes'] = 4_096
                result = compare(rec, cap)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['cold_start']['storage_read_bytes'], 8_192)
                self.assertEqual(result['steady_state']['storage_read_bytes'], 4_096)

        # Unselected layer (filesystem_cache) preserves unknown, never sums other layers
        missing = compare(apply_storage_layer(base_record(), obs, 'filesystem_cache'), base_limits())
        self.assertEqual(missing['status'], 'hold')
        self.assertEqual(missing['hold_reasons'], [
            'missing_cold_start_storage_read_bytes',
            'missing_cold_start_storage_write_bytes',
            'missing_steady_state_storage_read_bytes',
            'missing_steady_state_storage_write_bytes',
        ])

    def test_whole_device_total_is_never_substituted_or_added(self):
        obs = [
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
             'scope': 'whole_device', 'bytes': 500_000_000},
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
             'scope': 'whole_device', 'bytes': 200_000_000},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 2_048},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
             'scope': 'whole_device', 'bytes': 999_999_999},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 0},
        ]
        result = compare(apply_storage_layer(base_record(), obs, 'device'), base_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertIsNone(result['cold_start']['storage_read_bytes'])
        self.assertIsNone(result['cold_start']['storage_write_bytes'])
        self.assertEqual(result['steady_state']['storage_read_bytes'], 2_048)
        self.assertEqual(result['steady_state']['storage_write_bytes'], 0)
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_storage_read_bytes',
            'missing_cold_start_storage_write_bytes',
        ])

    def test_cold_and_steady_stay_separate_and_missing_write_holds(self):
        obs = [
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 10_000},
            # cold_start write intentionally missing
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 0},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 0},
        ]
        result = compare(apply_storage_layer(base_record(), obs, 'device'), base_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['cold_start']['storage_read_bytes'], 10_000)
        self.assertIsNone(result['cold_start']['storage_write_bytes'])
        self.assertEqual(result['steady_state']['storage_read_bytes'], 0)
        self.assertEqual(result['steady_state']['storage_write_bytes'], 0)
        self.assertEqual(result['hold_reasons'], ['missing_cold_start_storage_write_bytes'])

    def test_ambiguous_duplicate_observations_preserve_unknown(self):
        obs = [
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 4_096},
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 8_192},
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 0},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 512},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 128},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 128},
        ]
        result = compare(apply_storage_layer(base_record(), obs, 'device'), base_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertIsNone(result['cold_start']['storage_read_bytes'])
        self.assertEqual(result['cold_start']['storage_write_bytes'], 0)
        self.assertEqual(result['steady_state']['storage_read_bytes'], 512)
        self.assertIsNone(result['steady_state']['storage_write_bytes'])
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_storage_read_bytes',
            'missing_steady_state_storage_write_bytes',
        ])

    def test_missing_record_returns_none_after_validating_inputs(self):
        obs = logical_reads_zero_device_fixture()
        self.assertIsNone(apply_storage_layer(None, obs, 'device'))
        held = compare(apply_storage_layer(None, obs, 'device'), base_limits())
        self.assertEqual(held['status'], 'hold')
        self.assertEqual(held['hold_reasons'], ['server_record_missing'])

        bad_obs = deepcopy(obs)
        bad_obs[0]['bytes'] = -1
        with self.assertRaises(Invalid):
            apply_storage_layer(None, bad_obs, 'device')

    def test_inputs_are_not_mutated(self):
        obs = read_amplification_fixture()
        obs_before = deepcopy(obs)
        rec = base_record()
        rec_before = deepcopy(rec)
        cap = base_limits()
        cap_before = deepcopy(cap)

        updated = apply_storage_layer(rec, obs, 'device')
        result = compare(updated, cap)
        updated['cold_start']['storage_read_bytes'] = 123

        self.assertEqual(obs, obs_before)
        self.assertEqual(rec, rec_before)
        self.assertEqual(cap, cap_before)
        self.assertEqual(result['cold_start']['storage_read_bytes'], 65_536)

    def test_explicit_null_and_max_counter_boundaries(self):
        obs = [
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': None},
            {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': MAX_COUNTER},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
             'scope': 'synthetic_server', 'bytes': 0},
            {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
             'scope': 'synthetic_server', 'bytes': 0},
        ]
        cap = base_limits()
        cap['max_cold_storage_write_bytes'] = MAX_COUNTER
        result = compare(apply_storage_layer(base_record(), obs, 'device'), cap)
        self.assertEqual(result['hold_reasons'], ['missing_cold_start_storage_read_bytes'])
        self.assertIsNone(result['cold_start']['storage_read_bytes'])
        self.assertEqual(result['cold_start']['storage_write_bytes'], MAX_COUNTER)

    def test_malformed_observations_and_layer_fail_closed(self):
        valid = {
            'phase': 'cold_start',
            'layer': 'device',
            'direction': 'read',
            'scope': 'synthetic_server',
            'bytes': 1024,
        }
        for bad_layer in (None, 1, True, 'block', EqualString('device')):
            with self.subTest(bad_layer=bad_layer), self.assertRaises(Invalid) as raised:
                select_phase_totals([valid], bad_layer)
            self.assertEqual(str(raised.exception), 'invalid_accounting_layer')

        for bad_obs in (None, {}, (valid,), 'not-a-list'):
            with self.subTest(bad_obs=type(bad_obs).__name__), self.assertRaises(Invalid) as raised:
                select_phase_totals(bad_obs, 'device')
            self.assertEqual(str(raised.exception), 'invalid_observations')

        mutations = [
            ('bool_counter', {**valid, 'bytes': True}, 'invalid_counter'),
            ('negative_counter', {**valid, 'bytes': -1}, 'invalid_counter'),
            ('float_counter', {**valid, 'bytes': 1.5}, 'invalid_counter'),
            ('str_counter', {**valid, 'bytes': '1024'}, 'invalid_counter'),
            ('overflow_counter', {**valid, 'bytes': MAX_COUNTER + 1}, 'invalid_counter'),
            ('bad_phase', {**valid, 'phase': 'warmup'}, 'invalid_phase'),
            ('subclass_phase', {**valid, 'phase': EqualString('cold_start')}, 'invalid_phase'),
            ('bad_layer', {**valid, 'layer': 'sentinel-layer'}, 'invalid_accounting_layer'),
            ('bad_direction', {**valid, 'direction': 'both'}, 'invalid_direction'),
            ('bad_scope', {**valid, 'scope': 'sentinel-host'}, 'invalid_scope'),
            ('extra_field', {**valid, 'extra': 'sentinel-secret'}, 'invalid_fields'),
            ('missing_field', {'phase': 'cold_start', 'layer': 'device',
                               'direction': 'read', 'scope': 'synthetic_server'}, 'invalid_fields'),
            ('subclass_key', {EqualString('bytes'): 1, 'phase': 'cold_start', 'layer': 'device',
                              'direction': 'read', 'scope': 'synthetic_server'}, 'invalid_fields'),
            ('non_dict_entry', ['not', 'a', 'dict'], 'invalid_fields'),
        ]
        for label, entry, expected_reason in mutations:
            with self.subTest(case=label):
                # Even when selecting a different layer, malformed entries fail closed.
                with self.assertRaises(Invalid) as raised:
                    select_phase_totals([entry], 'server_request')
                self.assertEqual(str(raised.exception), expected_reason)
                self.assertNotIn('sentinel-', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
