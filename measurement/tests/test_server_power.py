"""Synthetic server power-limiting fixtures; no sensors, tuning, or host data."""

from copy import deepcopy
import json
import unittest

from measurement.schema import Invalid
from measurement.tests.server_power import MAX_COUNTER, SCHEMA, compare
from measurement.tests.test_server_record import EqualString, limits as server_limits, record as server_record


def power_record(fixture_id='synthetic-candidate'):
    return {
        'schema': SCHEMA,
        'fixture_id': fixture_id,
        'cold_start': {
            'configured_ceiling_mw': 120_000,
            'observed_average_mw': 70_000,
            'observed_peak_mw': 105_000,
            'power_throttled': False,
        },
        'steady_state': {
            'configured_ceiling_mw': 95_000,
            'observed_average_mw': 55_000,
            'observed_peak_mw': 80_000,
            'power_throttled': False,
        },
    }


def power_limits():
    return {
        'max_cold_power_mw': 110_000,
        'max_steady_power_mw': 90_000,
    }


class ServerPowerTests(unittest.TestCase):
    def test_complete_fixture_is_deterministic_sanitized_and_json_roundtrips(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        first = compare(srv, srv_cap, pwr, pwr_cap)
        second = compare(deepcopy(srv), deepcopy(srv_cap), deepcopy(pwr), deepcopy(pwr_cap))
        self.assertEqual(first, second)
        self.assertEqual(first['status'], 'ready')
        self.assertEqual(first['hold_reasons'], [])
        self.assertEqual(set(first), {
            'status', 'fixture_id', 'placement', 'cold_start', 'steady_state',
            'power', 'throttling_causes', 'hold_reasons',
        })
        self.assertEqual(first['power']['fixture_id'], 'synthetic-candidate')
        self.assertEqual(first['power']['cold_start']['observed_peak_mw'], 105_000)
        self.assertEqual(first['power']['steady_state']['observed_peak_mw'], 80_000)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(srv, server_record())
        self.assertEqual(pwr, power_record())

    def test_low_average_can_conceal_a_peak_exceeding_phase_limit(self):
        for phase, limit_key in (('cold_start', 'max_cold_power_mw'),
                                 ('steady_state', 'max_steady_power_mw')):
            with self.subTest(phase=phase):
                srv, srv_cap = server_record(), server_limits()
                pwr, pwr_cap = power_record(), power_limits()
                limit = pwr_cap[limit_key]
                pwr[phase]['observed_average_mw'] = 20_000
                pwr[phase]['observed_peak_mw'] = limit + 1
                pwr[phase]['configured_ceiling_mw'] = limit + 50_000
                pwr[phase]['power_throttled'] = False

                result = compare(srv, srv_cap, pwr, pwr_cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_{phase}_observed_peak_mw'])
                self.assertEqual(result['power'][phase]['observed_average_mw'], 20_000)
                self.assertEqual(result['power'][phase]['observed_peak_mw'], limit + 1)
                self.assertFalse(result['power'][phase]['power_throttled'])

    def test_operating_at_configured_ceiling_alone_does_not_establish_throttle(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        pwr['cold_start']['configured_ceiling_mw'] = 100_000
        pwr['cold_start']['observed_average_mw'] = 100_000
        pwr['cold_start']['observed_peak_mw'] = 100_000
        pwr['cold_start']['power_throttled'] = False
        pwr['steady_state']['configured_ceiling_mw'] = 85_000
        pwr['steady_state']['observed_average_mw'] = 85_000
        pwr['steady_state']['observed_peak_mw'] = 85_000
        pwr['steady_state']['power_throttled'] = False

        at_ceiling_clear = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(at_ceiling_clear['status'], 'ready')
        self.assertEqual(at_ceiling_clear['hold_reasons'], [])
        self.assertFalse(at_ceiling_clear['cold_start']['throttling'])
        self.assertFalse(at_ceiling_clear['steady_state']['throttling'])

        pwr['steady_state']['power_throttled'] = None
        at_ceiling_unknown = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(at_ceiling_unknown['status'], 'hold')
        self.assertEqual(at_ceiling_unknown['hold_reasons'], ['missing_steady_state_power_throttled'])
        self.assertNotIn('steady_state_throttled', at_ceiling_unknown['hold_reasons'])
        self.assertIsNone(at_ceiling_unknown['power']['steady_state']['power_throttled'])
        self.assertIsNone(at_ceiling_unknown['throttling_causes']['steady_state']['power'])

    def test_peak_equality_and_one_unit_excess_in_both_phases(self):
        for phase, limit_key in (('cold_start', 'max_cold_power_mw'),
                                 ('steady_state', 'max_steady_power_mw')):
            with self.subTest(phase=phase, case='equality'):
                srv, srv_cap = server_record(), server_limits()
                pwr, pwr_cap = power_record(), power_limits()
                pwr_cap[limit_key] = 50_000
                pwr[phase]['observed_average_mw'] = 40_000
                pwr[phase]['observed_peak_mw'] = 50_000
                result = compare(srv, srv_cap, pwr, pwr_cap)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result['power'][phase]['observed_peak_mw'], 50_000)

            with self.subTest(phase=phase, case='one_unit_excess'):
                srv, srv_cap = server_record(), server_limits()
                pwr, pwr_cap = power_record(), power_limits()
                pwr_cap[limit_key] = 50_000
                pwr[phase]['observed_average_mw'] = 40_000
                pwr[phase]['observed_peak_mw'] = 50_001
                result = compare(srv, srv_cap, pwr, pwr_cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'insufficient_{phase}_observed_peak_mw'])
                self.assertEqual(result['power'][phase]['observed_peak_mw'], 50_001)

    def test_zero_is_distinct_from_missing_and_valid_at_zero_limit(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        pwr_cap['max_cold_power_mw'] = 0
        pwr_cap['max_steady_power_mw'] = 0
        for phase in ('cold_start', 'steady_state'):
            pwr[phase]['configured_ceiling_mw'] = 0
            pwr[phase]['observed_average_mw'] = 0
            pwr[phase]['observed_peak_mw'] = 0
            pwr[phase]['power_throttled'] = False

        zero_ready = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(zero_ready['status'], 'ready')
        self.assertEqual(zero_ready['hold_reasons'], [])
        for phase in ('cold_start', 'steady_state'):
            self.assertEqual(zero_ready['power'][phase]['configured_ceiling_mw'], 0)
            self.assertEqual(zero_ready['power'][phase]['observed_average_mw'], 0)
            self.assertEqual(zero_ready['power'][phase]['observed_peak_mw'], 0)

        pwr['steady_state']['observed_peak_mw'] = 1
        one_over_zero = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(one_over_zero['hold_reasons'], ['insufficient_steady_state_observed_peak_mw'])

    def test_missing_observations_in_either_phase_hold_and_stay_null(self):
        fields = (
            'configured_ceiling_mw',
            'observed_average_mw',
            'observed_peak_mw',
            'power_throttled',
        )
        for phase in ('cold_start', 'steady_state'):
            for field in fields:
                with self.subTest(phase=phase, field=field):
                    srv, srv_cap = server_record(), server_limits()
                    pwr, pwr_cap = power_record(), power_limits()
                    pwr[phase][field] = None
                    result = compare(srv, srv_cap, pwr, pwr_cap)
                    self.assertEqual(result['status'], 'hold')
                    self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])
                    self.assertIsNone(result['power'][phase][field])

    def test_missing_records_hold_and_preserve_present_evidence(self):
        both_missing = compare(None, server_limits(), None, power_limits())
        self.assertEqual(both_missing['status'], 'hold')
        self.assertEqual(both_missing['hold_reasons'], ['server_record_missing', 'power_record_missing'])
        self.assertIsNone(both_missing['power'])
        self.assertIsNone(both_missing['throttling_causes'])

        pwr_only = power_record()
        pwr_only['cold_start']['power_throttled'] = True
        missing_srv = compare(None, server_limits(), pwr_only, power_limits())
        self.assertEqual(missing_srv['status'], 'hold')
        self.assertEqual(missing_srv['hold_reasons'], ['server_record_missing', 'cold_start_throttled'])
        self.assertIsNone(missing_srv['cold_start'])
        self.assertEqual(missing_srv['throttling_causes']['cold_start'], {'server': None, 'power': True})

        srv_only = server_record()
        srv_only['steady_state']['throttling'] = True
        missing_pwr = compare(srv_only, server_limits(), None, power_limits())
        self.assertEqual(missing_pwr['status'], 'hold')
        self.assertEqual(missing_pwr['hold_reasons'], ['steady_state_throttled', 'power_record_missing'])
        self.assertIsNone(missing_pwr['power'])
        self.assertEqual(missing_pwr['throttling_causes']['steady_state'], {'server': True, 'power': None})

    def test_throttling_matrix_preserves_other_causes_and_unknowns(self):
        values = (False, True, None)
        for phase in ('cold_start', 'steady_state'):
            for allow in (False, True):
                for server_val in values:
                    for power_val in values:
                        with self.subTest(phase=phase, allow=allow,
                                          server=server_val, power=power_val):
                            srv, srv_cap = server_record(), server_limits()
                            pwr, pwr_cap = power_record(), power_limits()
                            srv_cap['allow_throttling'] = allow
                            srv[phase]['throttling'] = server_val
                            pwr[phase]['power_throttled'] = power_val

                            expected = []
                            if (server_val is True or power_val is True) and not allow:
                                expected.append(f'{phase}_throttled')
                            if server_val is None:
                                expected.append(f'missing_{phase}_throttling')
                            if power_val is None:
                                expected.append(f'missing_{phase}_power_throttled')

                            result = compare(srv, srv_cap, pwr, pwr_cap)
                            self.assertEqual(result['hold_reasons'], expected)
                            self.assertEqual(result['status'], 'hold' if expected else 'ready')
                            self.assertEqual(result['throttling_causes'][phase], {
                                'server': server_val,
                                'power': power_val,
                            })
                            expected_combined = (
                                True if (server_val is True or power_val is True)
                                else (False if server_val is False else None)
                            )
                            self.assertEqual(result[phase]['throttling'], expected_combined)

    def test_mismatched_fixture_roles_hold_without_discarding_either_id(self):
        for srv_id, pwr_id in (('synthetic-control', 'synthetic-candidate'),
                               ('synthetic-candidate', 'synthetic-control')):
            with self.subTest(srv_id=srv_id, pwr_id=pwr_id):
                srv, srv_cap = server_record(), server_limits()
                pwr, pwr_cap = power_record(fixture_id=pwr_id), power_limits()
                srv['fixture_id'] = srv_id

                result = compare(srv, srv_cap, pwr, pwr_cap)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], ['power_fixture_mismatch'])
                self.assertEqual(result['fixture_id'], srv_id)
                self.assertEqual(result['power']['fixture_id'], pwr_id)

    def test_existing_server_holds_and_unknowns_are_preserved(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        srv['placement']['observed'] = 'cpu'
        srv['cold_start']['storage_write_bytes'] = None
        srv['steady_state']['throttling'] = True
        pwr['cold_start']['power_throttled'] = True
        pwr['steady_state']['observed_peak_mw'] = pwr_cap['max_steady_power_mw'] + 1

        result = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'missing_cold_start_storage_write_bytes',
            'cold_start_throttled',
            'steady_state_throttled',
            'contradictory_placement',
            'required_placement_mismatch',
            'insufficient_steady_state_observed_peak_mw',
        ])
        self.assertIsNone(result['cold_start']['storage_write_bytes'])
        self.assertEqual(result['throttling_causes']['cold_start'], {'server': False, 'power': True})
        self.assertEqual(result['throttling_causes']['steady_state'], {'server': True, 'power': False})

    def test_contradictory_average_above_peak_holds(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        pwr['cold_start']['observed_average_mw'] = 90_000
        pwr['cold_start']['observed_peak_mw'] = 89_999
        result = compare(srv, srv_cap, pwr, pwr_cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['contradictory_cold_start_power_average'])

    def test_unsigned_counter_maximum_valid_and_invalid_counters_rejected(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        pwr_cap['max_cold_power_mw'] = MAX_COUNTER
        pwr_cap['max_steady_power_mw'] = MAX_COUNTER
        for phase in ('cold_start', 'steady_state'):
            for field in ('configured_ceiling_mw', 'observed_average_mw', 'observed_peak_mw'):
                pwr[phase][field] = MAX_COUNTER
        self.assertEqual(compare(srv, srv_cap, pwr, pwr_cap)['status'], 'ready')

        bad_values = (-1, MAX_COUNTER + 1, True, False, 1.5, '100', {})
        for value in bad_values:
            with self.subTest(target='power_reading', value=value):
                bad = power_record()
                bad['cold_start']['observed_peak_mw'] = value
                with self.assertRaises(Invalid) as raised:
                    compare(server_record(), server_limits(), bad, power_limits())
                self.assertEqual(str(raised.exception), 'invalid_counter')
            with self.subTest(target='power_limit', value=value):
                bad_lim = power_limits()
                bad_lim['max_steady_power_mw'] = value
                with self.assertRaises(Invalid) as raised:
                    compare(server_record(), server_limits(), power_record(), bad_lim)
                self.assertEqual(str(raised.exception), 'invalid_counter')

    def test_invalid_schema_fields_identifiers_and_missing_record_limit_checks(self):
        cases = (
            ('bad_schema', lambda p: p.__setitem__('schema', EqualString(SCHEMA)), 'unsupported_schema'),
            ('bad_fixture', lambda p: p.__setitem__('fixture_id', 'host-serial'), 'unexpected_fixture_id'),
            ('bad_throttle_int', lambda p: p['cold_start'].__setitem__('power_throttled', 1), 'invalid_power_throttled'),
            ('extra_top_field', lambda p: p.__setitem__('extra', 1), 'invalid_fields'),
            ('extra_phase_field', lambda p: p['steady_state'].__setitem__('sensor', 'x'), 'invalid_fields'),
            ('missing_phase_field', lambda p: p['cold_start'].pop('observed_peak_mw'), 'invalid_fields'),
            ('subclass_key', lambda p: p['cold_start'].__setitem__(
                EqualString('observed_peak_mw'), p['cold_start'].pop('observed_peak_mw')), 'invalid_fields'),
        )
        for name, mutate, reason in cases:
            with self.subTest(case=name):
                bad = power_record()
                mutate(bad)
                with self.assertRaises(Invalid) as raised:
                    compare(server_record(), server_limits(), bad, power_limits())
                self.assertEqual(str(raised.exception), reason)

        bad_lim = power_limits()
        bad_lim['max_cold_power_mw'] = None
        with self.assertRaises(Invalid) as raised:
            compare(None, server_limits(), None, bad_lim)
        self.assertEqual(str(raised.exception), 'invalid_counter')

        bad_srv_lim = server_limits()
        bad_srv_lim['allow_throttling'] = 0
        with self.assertRaises(Invalid) as raised:
            compare(None, bad_srv_lim, None, power_limits())
        self.assertEqual(str(raised.exception), 'invalid_throttling_limit')

    def test_summary_mutation_does_not_affect_inputs_or_later_calls(self):
        srv, srv_cap = server_record(), server_limits()
        pwr, pwr_cap = power_record(), power_limits()
        orig_srv, orig_pwr = deepcopy(srv), deepcopy(pwr)
        result = compare(srv, srv_cap, pwr, pwr_cap)
        expected = deepcopy(result)
        result['power']['cold_start']['observed_peak_mw'] = 999_999
        result['throttling_causes']['steady_state']['power'] = True
        result['hold_reasons'].append('mutated')
        self.assertEqual(srv, orig_srv)
        self.assertEqual(pwr, orig_pwr)
        self.assertEqual(compare(srv, srv_cap, pwr, pwr_cap), expected)


if __name__ == '__main__':
    unittest.main()
