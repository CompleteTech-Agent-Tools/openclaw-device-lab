"""Synthetic server paging/swap fixtures; no service or host measurements."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest

from measurement.schema import Invalid
from measurement.tests import server_paging, server_record
from measurement.tests.server_paging import (
    FIXTURES,
    LIMIT_FIELDS,
    MAX_COUNTER,
    PAIR_ENTRY_FIELDS,
    PHASE_FIELDS,
    PHASE_ORDER,
    SCHEMA,
    compare_paging,
    compare_with_paging,
    evaluate_pair,
)


class EqualString(str):
    """String value that compares equal but is outside the wire contract."""


PHASE_LIMIT_CHECKS = (
    ('cold_start', 'resident_bytes', 'max_cold_resident_bytes'),
    ('cold_start', 'swapped_bytes', 'max_cold_swapped_bytes'),
    ('cold_start', 'swap_in_bytes', 'max_cold_swap_in_bytes'),
    ('cold_start', 'swap_out_bytes', 'max_cold_swap_out_bytes'),
    ('cold_start', 'major_page_faults', 'max_cold_major_page_faults'),
    ('steady_state', 'resident_bytes', 'max_steady_resident_bytes'),
    ('steady_state', 'swapped_bytes', 'max_steady_swapped_bytes'),
    ('steady_state', 'swap_in_bytes', 'max_steady_swap_in_bytes'),
    ('steady_state', 'swap_out_bytes', 'max_steady_swap_out_bytes'),
    ('steady_state', 'major_page_faults', 'max_steady_major_page_faults'),
)


def base_record(fixture_id='synthetic-candidate'):
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': fixture_id,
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
        'max_steady_storage_read_bytes': 10_000_000,
        'max_steady_storage_write_bytes': 10_000_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


def paging_record(fixture_id='synthetic-candidate'):
    return {
        'schema': SCHEMA,
        'fixture_id': fixture_id,
        'cold_start': {
            'resident_bytes': 4_000_000_000,
            'swapped_bytes': 0,
            'swap_in_bytes': 0,
            'swap_out_bytes': 0,
            'major_page_faults': 0,
        },
        'steady_state': {
            'resident_bytes': 3_500_000_000,
            'swapped_bytes': 0,
            'swap_in_bytes': 0,
            'swap_out_bytes': 0,
            'major_page_faults': 0,
        },
    }


def paging_limits():
    return {
        'max_cold_resident_bytes': 10_000_000_000,
        'max_cold_swapped_bytes': 0,
        'max_cold_swap_in_bytes': 0,
        'max_cold_swap_out_bytes': 0,
        'max_cold_major_page_faults': 0,
        'max_steady_resident_bytes': 9_000_000_000,
        'max_steady_swapped_bytes': 0,
        'max_steady_swap_in_bytes': 0,
        'max_steady_swap_out_bytes': 0,
        'max_steady_major_page_faults': 0,
    }


def pair_entry(fixture_id):
    return {
        'record': base_record(fixture_id),
        'limits': base_limits(),
        'paging_record': paging_record(fixture_id),
        'paging_limits': paging_limits(),
    }


class ServerPagingTests(unittest.TestCase):
    def test_constants_and_server_record_wire_format_unchanged(self):
        self.assertEqual(SCHEMA, 'lab/server-paging/1.0.0')
        self.assertEqual(FIXTURES, frozenset(('synthetic-control', 'synthetic-candidate')))
        self.assertEqual(PHASE_ORDER, (
            'resident_bytes',
            'swapped_bytes',
            'swap_in_bytes',
            'swap_out_bytes',
            'major_page_faults',
        ))
        self.assertEqual(PHASE_FIELDS, frozenset(PHASE_ORDER))
        self.assertEqual(LIMIT_FIELDS, frozenset((
            'max_cold_resident_bytes',
            'max_cold_swapped_bytes',
            'max_cold_swap_in_bytes',
            'max_cold_swap_out_bytes',
            'max_cold_major_page_faults',
            'max_steady_resident_bytes',
            'max_steady_swapped_bytes',
            'max_steady_swap_in_bytes',
            'max_steady_swap_out_bytes',
            'max_steady_major_page_faults',
        )))
        self.assertEqual(
            PAIR_ENTRY_FIELDS,
            frozenset(('record', 'limits', 'paging_record', 'paging_limits')),
        )
        self.assertEqual(MAX_COUNTER, 2**64 - 1)

        self.assertEqual(server_record.SCHEMA, 'lab/server-record/1.0.0')
        self.assertEqual(server_record.PHASE_FIELDS, frozenset((
            'duration_ms',
            'server_ram_bytes',
            'accelerator_memory_bytes',
            'available_headroom_bytes',
            'storage_read_bytes',
            'storage_write_bytes',
            'throttling',
        )))
        self.assertEqual(
            server_record.STEADY_FIELDS,
            server_record.PHASE_FIELDS - {'duration_ms'},
        )
        self.assertEqual(server_record.LIMIT_FIELDS, frozenset((
            'max_cold_start_ms',
            'max_cold_server_ram_bytes',
            'max_cold_accelerator_memory_bytes',
            'min_cold_headroom_bytes',
            'max_cold_storage_read_bytes',
            'max_cold_storage_write_bytes',
            'max_steady_server_ram_bytes',
            'max_steady_accelerator_memory_bytes',
            'min_steady_headroom_bytes',
            'max_steady_storage_read_bytes',
            'max_steady_storage_write_bytes',
            'allow_throttling',
            'required_placement',
        )))
        self.assertTrue(server_record.PHASE_FIELDS.isdisjoint(PHASE_FIELDS))
        self.assertTrue(server_record.LIMIT_FIELDS.isdisjoint(LIMIT_FIELDS))

        for field in PHASE_ORDER:
            for phase in ('cold_start', 'steady_state'):
                with self.subTest(target=phase, field=field):
                    rec = base_record()
                    rec[phase][field] = 0
                    with self.assertRaises(Invalid) as raised:
                        server_record.compare(rec, base_limits())
                    self.assertEqual(str(raised.exception), 'invalid_fields')

        rec = base_record()
        rec['paging'] = paging_record()
        with self.assertRaises(Invalid) as raised:
            server_record.compare(rec, base_limits())
        self.assertEqual(str(raised.exception), 'invalid_fields')

        for limit_field in sorted(LIMIT_FIELDS):
            with self.subTest(target='limits', field=limit_field):
                lim = base_limits()
                lim[limit_field] = 0
                with self.assertRaises(Invalid) as raised:
                    server_record.compare(base_record(), lim)
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_server_appears_to_fit_because_memory_is_paged_out(self):
        rec, lim = base_record(), base_limits()
        rec['cold_start']['server_ram_bytes'] = 2_000_000_000
        rec['cold_start']['available_headroom_bytes'] = 8_000_000_000
        rec['cold_start']['storage_read_bytes'] = 0
        rec['cold_start']['storage_write_bytes'] = 0
        rec['steady_state']['server_ram_bytes'] = 1_500_000_000
        rec['steady_state']['available_headroom_bytes'] = 8_500_000_000
        rec['steady_state']['storage_read_bytes'] = 0
        rec['steady_state']['storage_write_bytes'] = 0

        base_only = server_record.compare(rec, lim)
        self.assertEqual(base_only['status'], 'ready')
        self.assertEqual(base_only['hold_reasons'], [])

        prec, plim = paging_record(), paging_limits()
        prec['cold_start']['resident_bytes'] = 1_500_000_000
        prec['cold_start']['swapped_bytes'] = 4_000_000_000
        prec['cold_start']['swap_out_bytes'] = 4_000_000_000
        prec['steady_state']['resident_bytes'] = 1_200_000_000
        prec['steady_state']['swapped_bytes'] = 4_000_000_000
        prec['steady_state']['swap_out_bytes'] = 512_000_000

        combined = compare_with_paging(rec, lim, prec, plim)
        self.assertEqual(combined['status'], 'hold')
        self.assertEqual(combined['fixture_id'], 'synthetic-candidate')
        self.assertEqual(combined['server_record'], base_only)
        self.assertEqual(combined['server_record']['status'], 'ready')
        self.assertEqual(combined['paging']['status'], 'hold')
        self.assertEqual(combined['paging']['cold_start']['resident_bytes'], 1_500_000_000)
        self.assertEqual(combined['paging']['steady_state']['resident_bytes'], 1_200_000_000)
        self.assertEqual(combined['hold_reasons'], [
            'exceeded_cold_start_swapped_bytes',
            'exceeded_cold_start_swap_out_bytes',
            'exceeded_steady_state_swapped_bytes',
            'exceeded_steady_state_swap_out_bytes',
        ])
        self.assertEqual(combined['paging']['hold_reasons'], combined['hold_reasons'])

    def test_paging_stays_separate_from_ram_peak_storage_totals_and_rss(self):
        rec, lim = base_record(), base_limits()
        prec, plim = paging_record(), paging_limits()
        rec['cold_start']['server_ram_bytes'] = 8_111_000_000
        rec['cold_start']['storage_read_bytes'] = 77_000_000
        rec['cold_start']['storage_write_bytes'] = 500_000
        rec['steady_state']['server_ram_bytes'] = 7_222_000_000
        rec['steady_state']['storage_read_bytes'] = 4_000_000
        rec['steady_state']['storage_write_bytes'] = 1_000_000
        prec['cold_start']['resident_bytes'] = 3_333_000_000
        prec['steady_state']['resident_bytes'] = 2_444_000_000

        combined = compare_with_paging(rec, lim, prec, plim)
        self.assertEqual(
            set(combined),
            {'status', 'fixture_id', 'server_record', 'paging', 'hold_reasons'},
        )
        self.assertEqual(combined['status'], 'ready')
        self.assertEqual(combined['server_record'], server_record.compare(rec, lim))
        self.assertEqual(combined['paging'], compare_paging(prec, plim))
        self.assertEqual(
            set(combined['paging']),
            {'status', 'fixture_id', 'cold_start', 'steady_state', 'hold_reasons'},
        )
        self.assertEqual(set(combined['paging']['cold_start']), PHASE_FIELDS)
        self.assertEqual(set(combined['paging']['steady_state']), PHASE_FIELDS)
        self.assertTrue(
            set(combined['server_record']['cold_start']).isdisjoint(PHASE_FIELDS)
        )
        self.assertTrue(
            set(combined['server_record']['steady_state']).isdisjoint(PHASE_FIELDS)
        )
        self.assertEqual(
            combined['server_record']['cold_start']['server_ram_bytes'],
            8_111_000_000,
        )
        self.assertEqual(
            combined['paging']['cold_start']['resident_bytes'],
            3_333_000_000,
        )
        self.assertEqual(
            combined['server_record']['steady_state']['storage_read_bytes'],
            4_000_000,
        )
        serialized = json.dumps(combined)
        for forbidden in (
            'worker_rss_bytes',
            'client_rss_bytes',
            'tokens_per_second',
            'throughput',
            'speedup',
            'latency',
        ):
            self.assertNotIn(forbidden, serialized)

    def test_negative_inference_low_or_zero_resident_bytes_cannot_clear_paging(self):
        for resident in (0, 1024):
            with self.subTest(resident=resident, case='exceeded'):
                prec, plim = paging_record(), paging_limits()
                prec['cold_start']['resident_bytes'] = resident
                prec['steady_state']['resident_bytes'] = resident
                prec['steady_state']['swap_in_bytes'] = 4096
                prec['steady_state']['major_page_faults'] = 1
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['cold_start']['resident_bytes'], resident)
                self.assertEqual(result['steady_state']['resident_bytes'], resident)
                self.assertEqual(result['hold_reasons'], [
                    'exceeded_steady_state_swap_in_bytes',
                    'exceeded_steady_state_major_page_faults',
                ])

            with self.subTest(resident=resident, case='missing'):
                prec, plim = paging_record(), paging_limits()
                prec['cold_start']['resident_bytes'] = resident
                prec['steady_state']['resident_bytes'] = resident
                prec['cold_start']['swapped_bytes'] = None
                prec['steady_state']['swap_out_bytes'] = None
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [
                    'missing_cold_start_swapped_bytes',
                    'missing_steady_state_swap_out_bytes',
                ])

    def test_negative_inference_ordinary_file_reads_versus_paging(self):
        for cold_read, steady_read in ((95_000_000, 9_000_000), (0, 0)):
            with self.subTest(cold_read=cold_read, steady_read=steady_read, case='missing_paging'):
                rec, lim = base_record(), base_limits()
                rec['cold_start']['storage_read_bytes'] = cold_read
                rec['steady_state']['storage_read_bytes'] = steady_read
                prec, plim = paging_record(), paging_limits()
                prec['cold_start']['swap_in_bytes'] = None
                prec['steady_state']['major_page_faults'] = None
                result = compare_with_paging(rec, lim, prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['server_record']['status'], 'ready')
                self.assertEqual(result['paging']['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [
                    'missing_cold_start_swap_in_bytes',
                    'missing_steady_state_major_page_faults',
                ])

            with self.subTest(cold_read=cold_read, steady_read=steady_read, case='exceeded_paging'):
                rec, lim = base_record(), base_limits()
                rec['cold_start']['storage_read_bytes'] = cold_read
                rec['steady_state']['storage_read_bytes'] = steady_read
                prec, plim = paging_record(), paging_limits()
                prec['steady_state']['swap_in_bytes'] = 8192
                result = compare_with_paging(rec, lim, prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['server_record']['status'], 'ready')
                self.assertEqual(result['paging']['status'], 'hold')
                self.assertEqual(result['hold_reasons'], ['exceeded_steady_state_swap_in_bytes'])

        rec, lim = base_record(), base_limits()
        rec['cold_start']['storage_read_bytes'] = lim['max_cold_storage_read_bytes']
        rec['steady_state']['storage_read_bytes'] = lim['max_steady_storage_read_bytes']
        ready = compare_with_paging(rec, lim, paging_record(), paging_limits())
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['server_record']['status'], 'ready')
        self.assertEqual(ready['paging']['status'], 'ready')
        self.assertEqual(ready['hold_reasons'], [])

    def test_negative_inference_unchanged_swap_occupancy_cannot_hide_churn_or_missing(self):
        for occupancy in (0, 64_000_000):
            with self.subTest(occupancy=occupancy, case='steady_churn'):
                prec, plim = paging_record(), paging_limits()
                plim['max_cold_swapped_bytes'] = occupancy
                plim['max_steady_swapped_bytes'] = occupancy
                prec['cold_start']['swapped_bytes'] = occupancy
                prec['steady_state']['swapped_bytes'] = occupancy
                prec['steady_state']['swap_in_bytes'] = 16_384
                prec['steady_state']['swap_out_bytes'] = 16_384
                prec['steady_state']['major_page_faults'] = 4
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['cold_start']['swapped_bytes'], occupancy)
                self.assertEqual(result['steady_state']['swapped_bytes'], occupancy)
                self.assertEqual(result['hold_reasons'], [
                    'exceeded_steady_state_swap_in_bytes',
                    'exceeded_steady_state_swap_out_bytes',
                    'exceeded_steady_state_major_page_faults',
                ])

            with self.subTest(occupancy=occupancy, case='missing_steady_activity'):
                prec, plim = paging_record(), paging_limits()
                plim['max_cold_swapped_bytes'] = occupancy
                plim['max_steady_swapped_bytes'] = occupancy
                prec['cold_start']['swapped_bytes'] = occupancy
                prec['steady_state']['swapped_bytes'] = occupancy
                prec['steady_state']['swap_in_bytes'] = None
                prec['steady_state']['swap_out_bytes'] = None
                prec['steady_state']['major_page_faults'] = None
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [
                    'missing_steady_state_swap_in_bytes',
                    'missing_steady_state_swap_out_bytes',
                    'missing_steady_state_major_page_faults',
                ])

    def test_cold_only_pressure_holds_with_only_cold_reasons_and_preserves_phases(self):
        rec, lim = base_record(), base_limits()
        prec, plim = paging_record(), paging_limits()
        prec['cold_start']['swapped_bytes'] = 256_000_000
        prec['cold_start']['swap_in_bytes'] = 32_000_000
        prec['cold_start']['swap_out_bytes'] = 256_000_000
        prec['cold_start']['major_page_faults'] = 128

        paging_only = compare_paging(prec, plim)
        self.assertEqual(paging_only['status'], 'hold')
        self.assertEqual(paging_only['hold_reasons'], [
            'exceeded_cold_start_swapped_bytes',
            'exceeded_cold_start_swap_in_bytes',
            'exceeded_cold_start_swap_out_bytes',
            'exceeded_cold_start_major_page_faults',
        ])
        self.assertEqual(paging_only['cold_start']['swapped_bytes'], 256_000_000)
        self.assertEqual(paging_only['steady_state']['swapped_bytes'], 0)
        self.assertEqual(paging_only['steady_state']['swap_in_bytes'], 0)
        self.assertEqual(paging_only['steady_state']['swap_out_bytes'], 0)
        self.assertEqual(paging_only['steady_state']['major_page_faults'], 0)

        combined = compare_with_paging(rec, lim, prec, plim)
        self.assertEqual(combined['status'], 'hold')
        self.assertEqual(combined['server_record']['status'], 'ready')
        self.assertEqual(combined['paging'], paging_only)
        self.assertEqual(combined['hold_reasons'], paging_only['hold_reasons'])

    def test_asymmetric_limits_allow_bounded_cold_pressure_with_zero_steady(self):
        prec, plim = paging_record(), paging_limits()
        plim['max_cold_swapped_bytes'] = 128_000_000
        plim['max_cold_swap_in_bytes'] = 16_000_000
        plim['max_cold_swap_out_bytes'] = 128_000_000
        plim['max_cold_major_page_faults'] = 200
        prec['cold_start']['swapped_bytes'] = 128_000_000
        prec['cold_start']['swap_in_bytes'] = 16_000_000
        prec['cold_start']['swap_out_bytes'] = 128_000_000
        prec['cold_start']['major_page_faults'] = 200

        ready = compare_paging(prec, plim)
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['hold_reasons'], [])

        steady_breach = deepcopy(prec)
        steady_breach['steady_state']['major_page_faults'] = 1
        held_steady = compare_paging(steady_breach, plim)
        self.assertEqual(held_steady['status'], 'hold')
        self.assertEqual(held_steady['hold_reasons'], ['exceeded_steady_state_major_page_faults'])

        cold_breach = deepcopy(prec)
        cold_breach['cold_start']['swapped_bytes'] = 128_000_001
        held_cold = compare_paging(cold_breach, plim)
        self.assertEqual(held_cold['status'], 'hold')
        self.assertEqual(held_cold['hold_reasons'], ['exceeded_cold_start_swapped_bytes'])

    def test_steady_churn_with_unchanged_occupancy_holds_in_combined_check(self):
        for occupancy in (0, 256_000_000):
            with self.subTest(occupancy=occupancy):
                rec, lim = base_record(), base_limits()
                prec, plim = paging_record(), paging_limits()
                plim['max_cold_swapped_bytes'] = occupancy
                plim['max_steady_swapped_bytes'] = occupancy
                prec['cold_start']['swapped_bytes'] = occupancy
                prec['steady_state']['swapped_bytes'] = occupancy
                prec['steady_state']['swap_in_bytes'] = 65_536
                prec['steady_state']['swap_out_bytes'] = 65_536
                prec['steady_state']['major_page_faults'] = 16

                combined = compare_with_paging(rec, lim, prec, plim)
                self.assertEqual(combined['status'], 'hold')
                self.assertEqual(combined['server_record']['status'], 'ready')
                self.assertEqual(combined['paging']['status'], 'hold')
                self.assertEqual(combined['paging']['cold_start']['swapped_bytes'], occupancy)
                self.assertEqual(combined['paging']['steady_state']['swapped_bytes'], occupancy)
                self.assertEqual(combined['hold_reasons'], [
                    'exceeded_steady_state_swap_in_bytes',
                    'exceeded_steady_state_swap_out_bytes',
                    'exceeded_steady_state_major_page_faults',
                ])

    def test_nonzero_permitted_allowance_at_and_above_every_boundary(self):
        for phase, field, limit_name in PHASE_LIMIT_CHECKS:
            with self.subTest(phase=phase, field=field, case='at_limit'):
                prec, plim = paging_record(), paging_limits()
                plim[limit_name] = 4096
                prec[phase][field] = 4096
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result[phase][field], 4096)

            with self.subTest(phase=phase, field=field, case='above_limit'):
                prec, plim = paging_record(), paging_limits()
                plim[limit_name] = 4096
                prec[phase][field] = 4097
                result = compare_paging(prec, plim)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'exceeded_{phase}_{field}'])
                self.assertEqual(result[phase][field], 4097)

        prec, plim = paging_record(), paging_limits()
        for index, (phase, field, limit_name) in enumerate(PHASE_LIMIT_CHECKS, start=1):
            allowance = index * 1024
            plim[limit_name] = allowance
            prec[phase][field] = allowance
        ready = compare_paging(prec, plim)
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['hold_reasons'], [])

        for index, (phase, field, limit_name) in enumerate(PHASE_LIMIT_CHECKS, start=1):
            prec[phase][field] = index * 1024 + 1
        held = compare_paging(prec, plim)
        self.assertEqual(held['status'], 'hold')
        self.assertEqual(
            held['hold_reasons'],
            [f'exceeded_{phase}_{field}' for phase, field, _ in PHASE_LIMIT_CHECKS],
        )

    def test_missing_readings_hold_distinct_from_zero_and_ignore_max_limits(self):
        max_limits = {name: MAX_COUNTER for name in LIMIT_FIELDS}
        for phase, field, _ in PHASE_LIMIT_CHECKS:
            with self.subTest(phase=phase, field=field, case='normal_limits'):
                prec = paging_record()
                prec[phase][field] = None
                result = compare_paging(prec, paging_limits())
                self.assertEqual(result['status'], 'hold')
                self.assertIsNone(result[phase][field])
                self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])

            with self.subTest(phase=phase, field=field, case='zero_observed'):
                prec = paging_record()
                prec[phase][field] = 0
                result = compare_paging(prec, paging_limits())
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result[phase][field], 0)
                self.assertEqual(result['hold_reasons'], [])

            with self.subTest(phase=phase, field=field, case='max_counter_limits'):
                prec = paging_record()
                prec[phase][field] = None
                result = compare_paging(prec, max_limits)
                self.assertEqual(result['status'], 'hold')
                self.assertIsNone(result[phase][field])
                self.assertEqual(result['hold_reasons'], [f'missing_{phase}_{field}'])

        all_missing = paging_record()
        for phase, field, _ in PHASE_LIMIT_CHECKS:
            all_missing[phase][field] = None
        result = compare_paging(all_missing, max_limits)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(
            result['hold_reasons'],
            [f'missing_{phase}_{field}' for phase, field, _ in PHASE_LIMIT_CHECKS],
        )

    def test_missing_whole_records_and_explicit_null_vs_omitted_key(self):
        missing_paging = compare_paging(None, paging_limits())
        self.assertEqual(missing_paging, {
            'status': 'hold',
            'fixture_id': None,
            'cold_start': None,
            'steady_state': None,
            'hold_reasons': ['server_paging_missing'],
        })

        bad_limits = paging_limits()
        bad_limits['max_cold_swapped_bytes'] = True
        with self.assertRaises(Invalid) as raised:
            compare_paging(None, bad_limits)
        self.assertEqual(str(raised.exception), 'invalid_counter')

        with self.assertRaises(Invalid) as raised:
            compare_with_paging(base_record(), base_limits(), None, bad_limits)
        self.assertEqual(str(raised.exception), 'invalid_counter')

        combined_missing_paging = compare_with_paging(
            base_record(), base_limits(), None, paging_limits(),
        )
        self.assertEqual(combined_missing_paging['status'], 'hold')
        self.assertEqual(combined_missing_paging['server_record']['status'], 'ready')
        self.assertEqual(combined_missing_paging['paging'], missing_paging)
        self.assertEqual(combined_missing_paging['hold_reasons'], ['server_paging_missing'])

        combined_missing_base = compare_with_paging(
            None, base_limits(), paging_record(), paging_limits(),
        )
        self.assertEqual(combined_missing_base['status'], 'hold')
        self.assertIsNone(combined_missing_base['fixture_id'])
        self.assertEqual(combined_missing_base['server_record']['status'], 'hold')
        self.assertEqual(
            combined_missing_base['server_record']['hold_reasons'],
            ['server_record_missing'],
        )
        self.assertEqual(combined_missing_base['paging']['status'], 'ready')
        self.assertEqual(combined_missing_base['hold_reasons'], ['server_record_missing'])

        combined_both_missing = compare_with_paging(None, base_limits(), None, paging_limits())
        self.assertEqual(combined_both_missing['status'], 'hold')
        self.assertIsNone(combined_both_missing['fixture_id'])
        self.assertEqual(
            combined_both_missing['hold_reasons'],
            ['server_record_missing', 'server_paging_missing'],
        )

        for phase, field, _ in PHASE_LIMIT_CHECKS:
            with self.subTest(phase=phase, field=field):
                prec = paging_record()
                prec[phase][field] = None
                held = compare_paging(prec, paging_limits())
                self.assertEqual(held['status'], 'hold')
                self.assertEqual(held['hold_reasons'], [f'missing_{phase}_{field}'])

                del prec[phase][field]
                with self.assertRaises(Invalid) as raised:
                    compare_paging(prec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_evaluate_pair_candidate_exceeds_paging_while_control_qualifies(self):
        control = pair_entry('synthetic-control')
        control['paging_limits']['max_cold_swapped_bytes'] = 32_000_000
        control['paging_limits']['max_cold_swap_out_bytes'] = 32_000_000
        control['paging_limits']['max_cold_major_page_faults'] = 10
        control['paging_record']['cold_start']['swapped_bytes'] = 32_000_000
        control['paging_record']['cold_start']['swap_out_bytes'] = 32_000_000
        control['paging_record']['cold_start']['major_page_faults'] = 10

        candidate = pair_entry('synthetic-candidate')
        candidate['paging_record']['cold_start']['swapped_bytes'] = 64_000_000
        candidate['paging_record']['steady_state']['swap_out_bytes'] = 4_096

        result = evaluate_pair(control, candidate)
        self.assertEqual(
            set(result),
            {'decision', 'control_qualified', 'candidate_qualified',
             'control', 'candidate', 'hold_reasons'},
        )
        self.assertEqual(result['decision'], 'control_only')
        self.assertIs(result['control_qualified'], True)
        self.assertIs(result['candidate_qualified'], False)
        self.assertEqual(result['control']['status'], 'ready')
        self.assertEqual(result['control']['hold_reasons'], [])
        self.assertEqual(result['candidate']['status'], 'hold')
        self.assertEqual(result['candidate']['server_record']['status'], 'ready')
        self.assertEqual(result['candidate']['paging']['status'], 'hold')
        self.assertEqual(result['candidate']['hold_reasons'], [
            'exceeded_cold_start_swapped_bytes',
            'exceeded_steady_state_swap_out_bytes',
        ])
        self.assertEqual(result['hold_reasons'], [
            'candidate:exceeded_cold_start_swapped_bytes',
            'candidate:exceeded_steady_state_swap_out_bytes',
        ])

    def test_evaluate_pair_ready_when_both_control_and_candidate_qualify(self):
        control = pair_entry('synthetic-control')
        candidate = pair_entry('synthetic-candidate')
        result = evaluate_pair(control, candidate)
        self.assertEqual(result['decision'], 'pair_ready')
        self.assertIs(result['control_qualified'], True)
        self.assertIs(result['candidate_qualified'], True)
        self.assertEqual(result['control']['status'], 'ready')
        self.assertEqual(result['candidate']['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])

        control['paging_limits']['max_steady_swapped_bytes'] = 16_384
        control['paging_record']['steady_state']['swapped_bytes'] = 16_384
        candidate['paging_limits']['max_cold_major_page_faults'] = 5
        candidate['paging_record']['cold_start']['major_page_faults'] = 5
        bounded = evaluate_pair(control, candidate)
        self.assertEqual(bounded['decision'], 'pair_ready')
        self.assertIs(bounded['control_qualified'], True)
        self.assertIs(bounded['candidate_qualified'], True)
        self.assertEqual(bounded['hold_reasons'], [])

    def test_held_control_cannot_qualify_through_ready_paging_check(self):
        def make_missing_record(entry):
            entry['record'] = None

        def make_ram_breach(entry):
            entry['record']['cold_start']['server_ram_bytes'] = (
                entry['limits']['max_cold_server_ram_bytes'] + 1
            )

        def make_headroom_shortfall(entry):
            entry['record']['steady_state']['available_headroom_bytes'] = (
                entry['limits']['min_steady_headroom_bytes'] - 1
            )

        def make_storage_breach(entry):
            entry['record']['cold_start']['storage_read_bytes'] = (
                entry['limits']['max_cold_storage_read_bytes'] + 1
            )

        def make_throttled(entry):
            entry['record']['steady_state']['throttling'] = True

        def make_contradictory_placement(entry):
            entry['record']['placement'] = {'configured': 'full', 'observed': 'cpu'}
            entry['limits']['required_placement'] = None

        def make_required_placement_mismatch(entry):
            entry['record']['placement'] = {'configured': 'none', 'observed': 'cpu'}
            entry['limits']['required_placement'] = 'accelerator'

        cases = (
            ('missing_server_record', make_missing_record, 'server_record_missing'),
            ('ram_breach', make_ram_breach, 'insufficient_cold_start_server_ram_bytes'),
            ('headroom_shortfall', make_headroom_shortfall,
             'insufficient_steady_state_available_headroom_bytes'),
            ('storage_breach', make_storage_breach, 'insufficient_cold_start_storage_read_bytes'),
            ('throttling', make_throttled, 'steady_state_throttled'),
            ('contradictory_placement', make_contradictory_placement, 'contradictory_placement'),
            ('required_placement_mismatch', make_required_placement_mismatch,
             'required_placement_mismatch'),
        )
        for name, mutate, expected_reason in cases:
            with self.subTest(failure_mode=name):
                control = pair_entry('synthetic-control')
                mutate(control)
                candidate = pair_entry('synthetic-candidate')

                combined = compare_with_paging(
                    control['record'],
                    control['limits'],
                    control['paging_record'],
                    control['paging_limits'],
                )
                self.assertEqual(combined['status'], 'hold')
                self.assertEqual(combined['server_record']['status'], 'hold')
                self.assertEqual(combined['paging']['status'], 'ready')
                self.assertEqual(combined['hold_reasons'], [expected_reason])

                pair = evaluate_pair(control, candidate)
                self.assertEqual(pair['decision'], 'hold')
                self.assertIs(pair['control_qualified'], False)
                self.assertIs(pair['candidate_qualified'], False)
                self.assertEqual(pair['control']['status'], 'hold')
                self.assertEqual(pair['control']['paging']['status'], 'ready')
                self.assertEqual(pair['candidate']['status'], 'ready')
                self.assertEqual(pair['hold_reasons'], [f'control:{expected_reason}'])

    def test_held_control_by_paging_holds_pair_and_prefixes_both_sides(self):
        control = pair_entry('synthetic-control')
        control['paging_record']['steady_state']['major_page_faults'] = 3
        candidate = pair_entry('synthetic-candidate')

        only_control_held = evaluate_pair(control, candidate)
        self.assertEqual(only_control_held['decision'], 'hold')
        self.assertIs(only_control_held['control_qualified'], False)
        self.assertIs(only_control_held['candidate_qualified'], False)
        self.assertEqual(only_control_held['control']['server_record']['status'], 'ready')
        self.assertEqual(only_control_held['control']['paging']['status'], 'hold')
        self.assertEqual(only_control_held['candidate']['status'], 'ready')
        self.assertEqual(
            only_control_held['hold_reasons'],
            ['control:exceeded_steady_state_major_page_faults'],
        )

        candidate['paging_record']['cold_start']['swapped_bytes'] = 4096
        both_held = evaluate_pair(control, candidate)
        self.assertEqual(both_held['decision'], 'hold')
        self.assertIs(both_held['control_qualified'], False)
        self.assertIs(both_held['candidate_qualified'], False)
        self.assertEqual(both_held['hold_reasons'], [
            'control:exceeded_steady_state_major_page_faults',
            'candidate:exceeded_cold_start_swapped_bytes',
        ])

    def test_fixture_id_mismatch_and_pair_role_binding(self):
        for base_id, paging_id in (
            ('synthetic-control', 'synthetic-candidate'),
            ('synthetic-candidate', 'synthetic-control'),
        ):
            with self.subTest(base_id=base_id, paging_id=paging_id):
                result = compare_with_paging(
                    base_record(base_id),
                    base_limits(),
                    paging_record(paging_id),
                    paging_limits(),
                )
                self.assertEqual(result['status'], 'hold')
                self.assertIsNone(result['fixture_id'])
                self.assertEqual(result['server_record']['status'], 'ready')
                self.assertEqual(result['paging']['status'], 'ready')
                self.assertEqual(result['hold_reasons'], ['paging_fixture_id_mismatch'])

        wrong_control = evaluate_pair(
            pair_entry('synthetic-candidate'),
            pair_entry('synthetic-candidate'),
        )
        self.assertEqual(wrong_control['decision'], 'hold')
        self.assertIs(wrong_control['control_qualified'], False)
        self.assertIs(wrong_control['candidate_qualified'], False)
        self.assertEqual(
            wrong_control['hold_reasons'],
            ['control:control_fixture_id_mismatch'],
        )

        wrong_candidate = evaluate_pair(
            pair_entry('synthetic-control'),
            pair_entry('synthetic-control'),
        )
        self.assertEqual(wrong_candidate['decision'], 'control_only')
        self.assertIs(wrong_candidate['control_qualified'], True)
        self.assertIs(wrong_candidate['candidate_qualified'], False)
        self.assertEqual(
            wrong_candidate['hold_reasons'],
            ['candidate:candidate_fixture_id_mismatch'],
        )

        swapped = evaluate_pair(
            pair_entry('synthetic-candidate'),
            pair_entry('synthetic-control'),
        )
        self.assertEqual(swapped['decision'], 'hold')
        self.assertIs(swapped['control_qualified'], False)
        self.assertIs(swapped['candidate_qualified'], False)
        self.assertEqual(swapped['hold_reasons'], [
            'control:control_fixture_id_mismatch',
            'candidate:candidate_fixture_id_mismatch',
        ])

        mixed_control = pair_entry('synthetic-control')
        mixed_control['paging_record'] = paging_record('synthetic-candidate')
        mixed_result = evaluate_pair(mixed_control, pair_entry('synthetic-candidate'))
        self.assertEqual(mixed_result['decision'], 'hold')
        self.assertIs(mixed_result['control_qualified'], False)
        self.assertIs(mixed_result['candidate_qualified'], False)
        self.assertIsNone(mixed_result['control']['fixture_id'])
        self.assertEqual(mixed_result['hold_reasons'], [
            'control:paging_fixture_id_mismatch',
            'control:control_fixture_id_mismatch',
        ])

        missing_base_wrong_paging = pair_entry('synthetic-control')
        missing_base_wrong_paging['record'] = None
        missing_base_wrong_paging['paging_record'] = paging_record('synthetic-candidate')
        missing_base_result = evaluate_pair(
            missing_base_wrong_paging, pair_entry('synthetic-candidate'),
        )
        self.assertEqual(missing_base_result['decision'], 'hold')
        self.assertIs(missing_base_result['control_qualified'], False)
        self.assertIs(missing_base_result['candidate_qualified'], False)
        self.assertEqual(missing_base_result['hold_reasons'], [
            'control:server_record_missing',
            'control:control_fixture_id_mismatch',
        ])

        held_control = pair_entry('synthetic-control')
        held_control['record'] = None
        malformed_candidate = pair_entry('synthetic-candidate')
        malformed_candidate['paging_limits']['max_steady_swapped_bytes'] = -1
        with self.assertRaises(Invalid) as raised:
            evaluate_pair(held_control, malformed_candidate)
        self.assertEqual(str(raised.exception), 'invalid_counter')

    def test_equal_string_subclasses_rejected_for_keys_schema_and_fixture_id(self):
        bad_schema = paging_record()
        bad_schema['schema'] = EqualString(SCHEMA)
        with self.assertRaises(Invalid) as raised:
            compare_paging(bad_schema, paging_limits())
        self.assertEqual(str(raised.exception), 'unsupported_schema')

        for value in ('lab/server-paging/2.0.0', 7, None):
            with self.subTest(bad_schema=value):
                rec = paging_record()
                rec['schema'] = value
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'unsupported_schema')

        bad_fixture = paging_record()
        bad_fixture['fixture_id'] = EqualString('synthetic-candidate')
        with self.assertRaises(Invalid) as raised:
            compare_paging(bad_fixture, paging_limits())
        self.assertEqual(str(raised.exception), 'unexpected_fixture_id')

        for value in ('sentinel-host-01', 123, None):
            with self.subTest(bad_fixture=value):
                rec = paging_record()
                rec['fixture_id'] = value
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'unexpected_fixture_id')
                self.assertNotIn('sentinel-', str(raised.exception))

        key_levels = (
            ('record', lambda value: value, 'schema'),
            ('cold_start', lambda value: value['cold_start'], 'resident_bytes'),
            ('steady_state', lambda value: value['steady_state'], 'major_page_faults'),
        )
        for level, get_obj, field in key_levels:
            with self.subTest(level=level, field=field):
                rec = paging_record()
                target = get_obj(rec)
                target[EqualString(field)] = target.pop(field)
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

        cap = paging_limits()
        cap[EqualString('max_cold_swapped_bytes')] = cap.pop('max_cold_swapped_bytes')
        with self.assertRaises(Invalid) as raised:
            compare_paging(None, cap)
        self.assertEqual(str(raised.exception), 'invalid_fields')

        for role in ('control', 'candidate'):
            with self.subTest(pair_role=role):
                control = pair_entry('synthetic-control')
                candidate = pair_entry('synthetic-candidate')
                target = control if role == 'control' else candidate
                target[EqualString('paging_record')] = target.pop('paging_record')
                with self.assertRaises(Invalid) as raised:
                    evaluate_pair(control, candidate)
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_counter_validation_accepts_max_and_rejects_bad_types_and_bounds(self):
        prec, plim = paging_record(), paging_limits()
        for phase, field, limit_name in PHASE_LIMIT_CHECKS:
            prec[phase][field] = MAX_COUNTER
            plim[limit_name] = MAX_COUNTER
        ready = compare_paging(prec, plim)
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['hold_reasons'], [])

        class EqualInt(int):
            """Integer subclass outside the exact builtin wire contract."""

        bad_values = (True, False, EqualInt(0), 0.0, 1.5, -1, MAX_COUNTER + 1, '0', b'0')
        for bad in bad_values:
            with self.subTest(target='cold_start', bad=bad):
                rec = paging_record()
                rec['cold_start']['swapped_bytes'] = bad
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_counter')

            with self.subTest(target='steady_state', bad=bad):
                rec = paging_record()
                rec['steady_state']['major_page_faults'] = bad
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_counter')

            with self.subTest(target='limits', bad=bad):
                lim = paging_limits()
                lim['max_steady_swap_in_bytes'] = bad
                with self.assertRaises(Invalid) as raised:
                    compare_paging(paging_record(), lim)
                self.assertEqual(str(raised.exception), 'invalid_counter')

        null_limit = paging_limits()
        null_limit['max_cold_resident_bytes'] = None
        with self.assertRaises(Invalid) as raised:
            compare_paging(paging_record(), null_limit)
        self.assertEqual(str(raised.exception), 'invalid_counter')

    def test_closed_fields_reject_private_extras_missing_keys_and_non_dicts(self):
        extra_cases = (
            ('record', lambda value: value.__setitem__('private_record', 'sentinel-record')),
            ('cold_start', lambda value: value['cold_start'].__setitem__('private_cold', 'sentinel-cold')),
            ('steady_state', lambda value: value['steady_state'].__setitem__('private_steady', 'sentinel-steady')),
        )
        for level, mutate in extra_cases:
            with self.subTest(extra_level=level):
                rec = paging_record()
                mutate(rec)
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn('sentinel-', str(raised.exception))

        extra_limit = paging_limits()
        extra_limit['private_limit'] = 'sentinel-limit'
        with self.assertRaises(Invalid) as raised:
            compare_paging(paging_record(), extra_limit)
        self.assertEqual(str(raised.exception), 'invalid_fields')
        self.assertNotIn('sentinel-', str(raised.exception))

        for role in ('control', 'candidate'):
            with self.subTest(extra_pair_role=role):
                control = pair_entry('synthetic-control')
                candidate = pair_entry('synthetic-candidate')
                target = control if role == 'control' else candidate
                target['private_pair'] = 'sentinel-pair'
                with self.assertRaises(Invalid) as raised:
                    evaluate_pair(control, candidate)
                self.assertEqual(str(raised.exception), 'invalid_fields')
                self.assertNotIn('sentinel-', str(raised.exception))

        for field in ('schema', 'fixture_id', 'cold_start', 'steady_state'):
            with self.subTest(missing_record_field=field):
                rec = paging_record()
                del rec[field]
                with self.assertRaises(Invalid) as raised:
                    compare_paging(rec, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

        for field in sorted(LIMIT_FIELDS):
            with self.subTest(missing_limit_field=field):
                lim = paging_limits()
                del lim[field]
                with self.assertRaises(Invalid) as raised:
                    compare_paging(paging_record(), lim)
                self.assertEqual(str(raised.exception), 'invalid_fields')

        for field in sorted(PAIR_ENTRY_FIELDS):
            with self.subTest(missing_pair_field=field):
                control = pair_entry('synthetic-control')
                del control[field]
                with self.assertRaises(Invalid) as raised:
                    evaluate_pair(control, pair_entry('synthetic-candidate'))
                self.assertEqual(str(raised.exception), 'invalid_fields')

        for bad_container in (list(paging_record().items()), [], 'not-a-dict', 42):
            with self.subTest(bad_record_container=type(bad_container).__name__):
                with self.assertRaises(Invalid) as raised:
                    compare_paging(bad_container, paging_limits())
                self.assertEqual(str(raised.exception), 'invalid_fields')

        for phase in ('cold_start', 'steady_state'):
            for bad_phase in (None, list(paging_record()[phase].items()), []):
                with self.subTest(phase=phase, bad_phase=type(bad_phase).__name__):
                    rec = paging_record()
                    rec[phase] = bad_phase
                    with self.assertRaises(Invalid) as raised:
                        compare_paging(rec, paging_limits())
                    self.assertEqual(str(raised.exception), 'invalid_fields')

        for bad_limits in (None, list(paging_limits().items()), 'limits'):
            with self.subTest(bad_limits=type(bad_limits).__name__):
                with self.assertRaises(Invalid) as raised:
                    compare_paging(paging_record(), bad_limits)
                self.assertEqual(str(raised.exception), 'invalid_fields')

        for bad_entry in (None, list(pair_entry('synthetic-control').items()), 'entry'):
            with self.subTest(bad_pair_entry=type(bad_entry).__name__):
                with self.assertRaises(Invalid) as raised:
                    evaluate_pair(bad_entry, pair_entry('synthetic-candidate'))
                self.assertEqual(str(raised.exception), 'invalid_fields')
                with self.assertRaises(Invalid) as raised:
                    evaluate_pair(pair_entry('synthetic-control'), bad_entry)
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_determinism_immutability_isolation_and_json_roundtrip(self):
        control = pair_entry('synthetic-control')
        candidate = pair_entry('synthetic-candidate')
        candidate['paging_record']['cold_start']['swapped_bytes'] = None
        candidate['paging_record']['steady_state']['swapped_bytes'] = 0

        control_before = deepcopy(control)
        candidate_before = deepcopy(candidate)

        p1 = compare_paging(candidate['paging_record'], candidate['paging_limits'])
        p2 = compare_paging(
            deepcopy(candidate['paging_record']),
            deepcopy(candidate['paging_limits']),
        )
        self.assertEqual(p1, p2)

        c1 = compare_with_paging(
            candidate['record'],
            candidate['limits'],
            candidate['paging_record'],
            candidate['paging_limits'],
        )
        c2 = compare_with_paging(
            deepcopy(candidate['record']),
            deepcopy(candidate['limits']),
            deepcopy(candidate['paging_record']),
            deepcopy(candidate['paging_limits']),
        )
        self.assertEqual(c1, c2)

        e1 = evaluate_pair(control, candidate)
        e2 = evaluate_pair(deepcopy(control), deepcopy(candidate))
        self.assertEqual(e1, e2)
        self.assertEqual(control, control_before)
        self.assertEqual(candidate, candidate_before)

        for label, summary in (('paging', p1), ('combined', c1), ('pair', e1)):
            with self.subTest(roundtrip=label):
                restored = json.loads(json.dumps(summary))
                self.assertEqual(restored, summary)

        restored_paging = json.loads(json.dumps(p1))
        self.assertIsNone(restored_paging['cold_start']['swapped_bytes'])
        self.assertEqual(restored_paging['steady_state']['swapped_bytes'], 0)
        self.assertIs(type(restored_paging['steady_state']['swapped_bytes']), int)

        baseline_pair = deepcopy(e1)
        e1['hold_reasons'].append('sentinel-pair')
        e1['control']['hold_reasons'].append('sentinel-control')
        e1['control']['paging']['cold_start']['resident_bytes'] = 999
        e1['candidate']['server_record']['cold_start']['duration_ms'] = 999
        e1['candidate']['paging']['steady_state']['swapped_bytes'] = 999
        self.assertEqual(control, control_before)
        self.assertEqual(candidate, candidate_before)
        self.assertEqual(evaluate_pair(control, candidate), baseline_pair)

    def test_server_paging_module_uses_pure_integers_and_no_system_imports(self):
        source_path = Path(server_paging.__file__)
        tree = ast.parse(source_path.read_text(encoding='utf-8'), filename=str(source_path))
        forbidden_modules = frozenset((
            'os',
            'subprocess',
            'resource',
            'ctypes',
            'pathlib',
            'shutil',
            'socket',
            'psutil',
            'mmap',
            'fcntl',
            'platform',
        ))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
            elif isinstance(node, ast.Constant):
                self.assertNotIsInstance(node.value, float)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {'open', 'float', 'eval', 'exec', '__import__'})

        self.assertTrue(
            imported.isdisjoint(forbidden_modules),
            f'unexpected system imports in server_paging.py: {sorted(imported & forbidden_modules)}',
        )

        sample = paging_record()
        sample['cold_start']['swap_in_bytes'] = None
        summary = compare_paging(sample, paging_limits())
        for phase in ('cold_start', 'steady_state'):
            for value in summary[phase].values():
                self.assertTrue(value is None or type(value) is int)
        for reason in summary['hold_reasons']:
            self.assertIs(type(reason), str)


if __name__ == '__main__':
    unittest.main()
