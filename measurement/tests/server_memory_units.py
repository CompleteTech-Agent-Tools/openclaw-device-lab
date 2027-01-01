"""Test-only pre-comparison normalization for synthetic server memory readings.

Translates synthetic server RAM, accelerator memory, and available headroom
readings supplied as bytes or counts of pages with an explicit per-reading byte
size into byte counts before passing the record to server_record.compare. No
device queries, client RSS estimates, or real measurements occur here.
"""
from measurement.schema import require
from measurement.tests.server_record import (
    MAX_COUNTER,
    PHASE_FIELDS,
    STEADY_FIELDS,
    compare,
)


MEMORY_FIELDS = frozenset((
    'server_ram_bytes',
    'accelerator_memory_bytes',
    'available_headroom_bytes',
))
READING_FIELDS = frozenset(('value', 'unit', 'page_size_bytes'))
UNITS = frozenset(('bytes', 'pages'))
RECORD_FIELDS = frozenset(('schema', 'fixture_id', 'placement', 'cold_start', 'steady_state'))
PLACEMENT_FIELDS = frozenset(('configured', 'observed'))


def _fields(value, expected, reason='invalid_fields'):
    require(type(value) is dict and all(type(name) is str for name in value), reason)
    require(value.keys() == expected, reason)


def normalize_reading(reading):
    """Translate one synthetic memory reading into an exact byte count or None.

    A None reading, a None value, a missing unit, or a page count without a
    conversion factor yields None so server_record.compare holds. Measured zero
    remains 0 when the unit and any required conversion factor are supplied.
    """
    if reading is None:
        return None
    _fields(reading, READING_FIELDS, 'invalid_reading_fields')
    value = reading['value']
    unit = reading['unit']
    page_size = reading['page_size_bytes']

    require(value is None or (type(value) is int and 0 <= value <= MAX_COUNTER),
            'invalid_count')
    require(unit is None or (type(unit) is str and unit in UNITS),
            'invalid_unit')
    require(page_size is None or (type(page_size) is int and 1 <= page_size <= MAX_COUNTER),
            'invalid_page_size')
    if unit == 'bytes':
        require(page_size is None, 'unexpected_page_size')

    if value is None or unit is None:
        return None
    if unit == 'bytes':
        return value
    if page_size is None:
        return None
    total = value * page_size
    require(0 <= total <= MAX_COUNTER, 'counter_overflow')
    return total


def _normalize_phase(phase, expected_fields):
    _fields(phase, expected_fields)
    normalized = {}
    for name in expected_fields:
        if name in MEMORY_FIELDS:
            normalized[name] = normalize_reading(phase[name])
        else:
            normalized[name] = phase[name]
    return normalized


def normalize_record(record):
    """Return a copy of a synthetic record with memory readings normalized to bytes."""
    if record is None:
        return None
    _fields(record, RECORD_FIELDS)
    _fields(record['placement'], PLACEMENT_FIELDS)
    return {
        'schema': record['schema'],
        'fixture_id': record['fixture_id'],
        'placement': {
            'configured': record['placement']['configured'],
            'observed': record['placement']['observed'],
        },
        'cold_start': _normalize_phase(record['cold_start'], PHASE_FIELDS),
        'steady_state': _normalize_phase(record['steady_state'], STEADY_FIELDS),
    }


def compare_with_units(record, limits):
    """Normalize synthetic memory readings and pass the record to server_record.compare."""
    return compare(normalize_record(record), limits)
