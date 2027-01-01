"""Tests for pre-comparison server memory unit normalization (synthetic only)."""

from copy import deepcopy
import unittest

from measurement.schema import Invalid
from measurement.tests.server_memory_units import (
    MEMORY_FIELDS,
    compare_with_units,
    normalize_reading,
    normalize_record,
)
from measurement.tests.server_record import MAX_COUNTER, SCHEMA, compare


HOST_PAGE = 4096
ACCEL_PAGE = 65536


class EqualString(str):
    """String subclass that compares equal but is outside the closed contract."""


def bytes_reading(value):
    return {'value': value, 'unit': 'bytes', 'page_size_bytes': None}


def pages_reading(count, page_size_bytes):
    return {'value': count, 'unit': 'pages', 'page_size_bytes': page_size_bytes}


def base_limits():
    return {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': 1_000 * HOST_PAGE,
        'max_cold_accelerator_memory_bytes': 100 * ACCEL_PAGE,
        'min_cold_headroom_bytes': 50 * HOST_PAGE,
        'max_cold_storage_read_bytes': 100_000,
        'max_cold_storage_write_bytes': 10_000,
        'max_steady_server_ram_bytes': 900 * HOST_PAGE,
        'max_steady_accelerator_memory_bytes': 90 * ACCEL_PAGE,
        'min_steady_headroom_bytes': 60 * HOST_PAGE,
        'max_steady_storage_read_bytes': 10_000,
        'max_steady_storage_write_bytes': 10_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


def byte_record():
    return {
        'schema': SCHEMA,
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 1_000 * HOST_PAGE,
            'accelerator_memory_bytes': 100 * ACCEL_PAGE,
            'available_headroom_bytes': 50 * HOST_PAGE,
            'storage_read_bytes': 80_000,
            'storage_write_bytes': 0,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 900 * HOST_PAGE,
            'accelerator_memory_bytes': 90 * ACCEL_PAGE,
            'available_headroom_bytes': 60 * HOST_PAGE,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def unit_record():
    return {
        'schema': SCHEMA,
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': pages_reading(1_000, HOST_PAGE),
            'accelerator_memory_bytes': pages_reading(100, ACCEL_PAGE),
            'available_headroom_bytes': pages_reading(50, HOST_PAGE),
            'storage_read_bytes': 80_000,
            'storage_write_bytes': 0,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': pages_reading(900, HOST_PAGE),
            'accelerator_memory_bytes': pages_reading(90, ACCEL_PAGE),
            'available_headroom_bytes': pages_reading(60, HOST_PAGE),
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def wrapped_bytes_record():
    wrapped = byte_record()
    for phase in ('cold_start', 'steady_state'):
        for field in MEMORY_FIELDS:
            wrapped[phase][field] = bytes_reading(wrapped[phase][field])
    return wrapped


class ServerMemoryUnitsTests(unittest.TestCase):
    def test_equivalent_byte_and_page_representations_match_compare_summary(self):
        cap = base_limits()
        direct = compare(byte_record(), cap)
        from_bytes = compare(normalize_record(wrapped_bytes_record()), cap)
        from_pages = compare(normalize_record(unit_record()), cap)
        via_helper = compare_with_units(unit_record(), cap)

        self.assertEqual(direct['status'], 'ready')
        self.assertEqual(direct['hold_reasons'], [])
        self.assertEqual(from_bytes, direct)
        self.assertEqual(from_pages, direct)
        self.assertEqual(via_helper, direct)

    def test_mixed_units_and_distinct_host_and_accelerator_page_sizes(self):
        cap = base_limits()
        sample = unit_record()
        # Cold RAM in bytes, cold accelerator in 64 KiB pages, cold headroom in 4 KiB pages.
        sample['cold_start']['server_ram_bytes'] = bytes_reading(1_000 * HOST_PAGE)
        sample['cold_start']['accelerator_memory_bytes'] = pages_reading(100, ACCEL_PAGE)
        sample['cold_start']['available_headroom_bytes'] = pages_reading(50, HOST_PAGE)
        # Steady RAM in 16 KiB pages, steady accelerator in 64 KiB pages, steady headroom in bytes.
        sample['steady_state']['server_ram_bytes'] = pages_reading(225, 16384)
        sample['steady_state']['accelerator_memory_bytes'] = pages_reading(90, ACCEL_PAGE)
        sample['steady_state']['available_headroom_bytes'] = bytes_reading(60 * HOST_PAGE)

        result = compare_with_units(sample, cap)
        self.assertEqual(result, compare(byte_record(), cap))
        self.assertEqual(result['status'], 'ready')

    def test_one_page_excess_holds_with_insufficient_reason(self):
        cap = base_limits()
        sample = unit_record()
        sample['cold_start']['accelerator_memory_bytes'] = pages_reading(101, ACCEL_PAGE)

        result = compare_with_units(sample, cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['insufficient_cold_start_accelerator_memory_bytes'])
        self.assertEqual(result['cold_start']['accelerator_memory_bytes'], 101 * ACCEL_PAGE)

    def test_one_page_reserve_shortfall_holds(self):
        cap = base_limits()
        sample = unit_record()
        sample['steady_state']['available_headroom_bytes'] = pages_reading(59, HOST_PAGE)

        result = compare_with_units(sample, cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['insufficient_steady_state_available_headroom_bytes'])
        self.assertEqual(result['steady_state']['available_headroom_bytes'], 59 * HOST_PAGE)

    def test_unknown_steady_reading_after_complete_startup_holds(self):
        cap = base_limits()
        sample = unit_record()
        sample['steady_state']['available_headroom_bytes'] = {
            'value': None,
            'unit': 'pages',
            'page_size_bytes': HOST_PAGE,
        }

        result = compare_with_units(sample, cap)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['missing_steady_state_available_headroom_bytes'])
        self.assertEqual(result['cold_start']['available_headroom_bytes'], 50 * HOST_PAGE)
        self.assertIsNone(result['steady_state']['available_headroom_bytes'])

    def test_reusing_host_factor_would_incorrectly_pass_accelerator_limit(self):
        cap = base_limits()
        # 120 accelerator pages: 120 * 65536 = 7_864_320 > 100 * 65536 (6_553_600) -> HOLD
        # If wrongly multiplied by HOST_PAGE (4096): 120 * 4096 = 491_520 <= 6_553_600 -> false READY
        accel_pages = 120
        cap['max_cold_accelerator_memory_bytes'] = 100 * ACCEL_PAGE

        wrong = unit_record()
        wrong['cold_start']['accelerator_memory_bytes'] = pages_reading(accel_pages, HOST_PAGE)
        wrong_result = compare_with_units(wrong, cap)
        self.assertEqual(wrong_result['status'], 'ready')
        self.assertEqual(wrong_result['cold_start']['accelerator_memory_bytes'], accel_pages * HOST_PAGE)

        right = unit_record()
        right['cold_start']['accelerator_memory_bytes'] = pages_reading(accel_pages, ACCEL_PAGE)
        right_result = compare_with_units(right, cap)
        self.assertEqual(right_result['status'], 'hold')
        self.assertEqual(
            right_result['hold_reasons'],
            ['insufficient_cold_start_accelerator_memory_bytes'],
        )
        self.assertEqual(right_result['cold_start']['accelerator_memory_bytes'], accel_pages * ACCEL_PAGE)

    def test_measured_zero_is_preserved_in_bytes_and_pages(self):
        self.assertEqual(normalize_reading(bytes_reading(0)), 0)
        self.assertEqual(normalize_reading(pages_reading(0, HOST_PAGE)), 0)
        self.assertEqual(normalize_reading(pages_reading(0, ACCEL_PAGE)), 0)

        cap = base_limits()
        cap['min_cold_headroom_bytes'] = 0
        cap['min_steady_headroom_bytes'] = 0
        sample = unit_record()
        sample['cold_start']['available_headroom_bytes'] = pages_reading(0, HOST_PAGE)
        sample['steady_state']['available_headroom_bytes'] = bytes_reading(0)
        sample['steady_state']['accelerator_memory_bytes'] = pages_reading(0, ACCEL_PAGE)

        result = compare_with_units(sample, cap)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['cold_start']['available_headroom_bytes'], 0)
        self.assertEqual(result['steady_state']['available_headroom_bytes'], 0)
        self.assertEqual(result['steady_state']['accelerator_memory_bytes'], 0)

    def test_missing_reading_unit_or_factor_holds_even_for_zero(self):
        cases = (
            ('whole_reading_none', None),
            ('unknown_value_with_bytes', {'value': None, 'unit': 'bytes', 'page_size_bytes': None}),
            ('unknown_value_with_pages', {'value': None, 'unit': 'pages', 'page_size_bytes': HOST_PAGE}),
            ('missing_unit_nonzero', {'value': 10, 'unit': None, 'page_size_bytes': None}),
            ('missing_unit_zero', {'value': 0, 'unit': None, 'page_size_bytes': None}),
            ('missing_unit_with_factor', {'value': 10, 'unit': None, 'page_size_bytes': HOST_PAGE}),
            ('missing_factor_nonzero', {'value': 10, 'unit': 'pages', 'page_size_bytes': None}),
            ('missing_factor_zero', {'value': 0, 'unit': 'pages', 'page_size_bytes': None}),
        )
        for label, reading in cases:
            with self.subTest(case=label):
                self.assertIsNone(normalize_reading(reading))
                sample = unit_record()
                sample['steady_state']['server_ram_bytes'] = reading
                result = compare_with_units(sample, base_limits())
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], ['missing_steady_state_server_ram_bytes'])
                self.assertIsNone(result['steady_state']['server_ram_bytes'])

    def test_malformed_counts_booleans_page_sizes_and_units_are_rejected(self):
        bad_readings = (
            ('bare_int', 4096),
            ('bare_str', '4096'),
            ('missing_key', {'value': 1, 'unit': 'bytes'}),
            ('extra_key', {'value': 1, 'unit': 'bytes', 'page_size_bytes': None, 'extra': 1}),
            ('subclass_key', {EqualString('value'): 1, 'unit': 'bytes', 'page_size_bytes': None}),
            ('bool_value', {'value': True, 'unit': 'bytes', 'page_size_bytes': None}),
            ('bool_false_value', {'value': False, 'unit': 'pages', 'page_size_bytes': HOST_PAGE}),
            ('float_value', {'value': 1.0, 'unit': 'bytes', 'page_size_bytes': None}),
            ('str_value', {'value': '10', 'unit': 'bytes', 'page_size_bytes': None}),
            ('negative_value', {'value': -1, 'unit': 'bytes', 'page_size_bytes': None}),
            ('value_above_max', {'value': MAX_COUNTER + 1, 'unit': 'bytes', 'page_size_bytes': None}),
            ('unknown_unit', {'value': 1, 'unit': 'kib', 'page_size_bytes': None}),
            ('subclass_unit', {'value': 1, 'unit': EqualString('bytes'), 'page_size_bytes': None}),
            ('zero_page_size', {'value': 1, 'unit': 'pages', 'page_size_bytes': 0}),
            ('negative_page_size', {'value': 1, 'unit': 'pages', 'page_size_bytes': -4096}),
            ('bool_page_size', {'value': 1, 'unit': 'pages', 'page_size_bytes': True}),
            ('float_page_size', {'value': 1, 'unit': 'pages', 'page_size_bytes': 4096.0}),
            ('page_size_above_max', {'value': 0, 'unit': 'pages', 'page_size_bytes': MAX_COUNTER + 1}),
            ('zero_page_size_with_null_value', {'value': None, 'unit': 'pages', 'page_size_bytes': 0}),
            ('page_size_with_bytes_unit', {'value': 4096, 'unit': 'bytes', 'page_size_bytes': 4096}),
            ('bad_unit_with_null_value', {'value': None, 'unit': 'mib', 'page_size_bytes': None}),
        )
        for label, bad in bad_readings:
            with self.subTest(case=label), self.assertRaises(Invalid):
                normalize_reading(bad)

    def test_counter_range_maximum_and_product_overflow(self):
        self.assertEqual(normalize_reading(bytes_reading(MAX_COUNTER)), MAX_COUNTER)
        self.assertEqual(normalize_reading(pages_reading(1, MAX_COUNTER)), MAX_COUNTER)

        max_pages = MAX_COUNTER // HOST_PAGE
        self.assertEqual(
            normalize_reading(pages_reading(max_pages, HOST_PAGE)),
            max_pages * HOST_PAGE,
        )

        with self.assertRaises(Invalid):
            normalize_reading(pages_reading(max_pages + 1, HOST_PAGE))
        with self.assertRaises(Invalid):
            normalize_reading(pages_reading(2, MAX_COUNTER))

    def test_none_record_holds_and_still_validates_limits(self):
        self.assertIsNone(normalize_record(None))
        result = compare_with_units(None, base_limits())
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['server_record_missing'])

        bad_limits = base_limits()
        bad_limits['max_cold_start_ms'] = True
        with self.assertRaises(Invalid):
            compare_with_units(None, bad_limits)

    def test_normalization_does_not_mutate_inputs_and_preserves_schema(self):
        sample = unit_record()
        before = deepcopy(sample)
        normalized = normalize_record(sample)

        self.assertEqual(sample, before)
        self.assertEqual(normalized['schema'], SCHEMA)
        self.assertEqual(set(normalized), set(byte_record()))
        self.assertEqual(set(normalized['cold_start']), set(byte_record()['cold_start']))
        self.assertEqual(set(normalized['steady_state']), set(byte_record()['steady_state']))
        self.assertEqual(normalized, byte_record())


if __name__ == '__main__':
    unittest.main()
