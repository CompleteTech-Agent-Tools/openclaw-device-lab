"""Standalone synthetic server-resource fixture; never part of measurement wire data.

The closed records here compare operator-supplied synthetic limits only. They do
not collect data, make performance claims, or infer server use from worker RSS.
"""
from measurement.schema import Invalid, require


SCHEMA = 'lab/server-record/1.0.0'
FIXTURES = frozenset(('synthetic-control', 'synthetic-candidate'))
CONFIGURED = frozenset(('none', 'partial', 'full'))
OBSERVED = frozenset(('cpu', 'accelerator', 'mixed'))
PHASE_FIELDS = frozenset(('duration_ms', 'server_ram_bytes', 'accelerator_memory_bytes',
                          'available_headroom_bytes', 'storage_read_bytes',
                          'storage_write_bytes', 'throttling'))
STEADY_FIELDS = PHASE_FIELDS - {'duration_ms'}
LIMIT_FIELDS = frozenset((
    'max_cold_start_ms', 'max_cold_server_ram_bytes',
    'max_cold_accelerator_memory_bytes', 'min_cold_headroom_bytes',
    'max_cold_storage_read_bytes', 'max_cold_storage_write_bytes',
    'max_steady_server_ram_bytes', 'max_steady_accelerator_memory_bytes',
    'min_steady_headroom_bytes', 'max_steady_storage_read_bytes',
    'max_steady_storage_write_bytes', 'allow_throttling', 'required_placement'))
MAX_COUNTER = 2**64 - 1
SHARED_STORAGE_LIMIT_FIELDS = frozenset((
    'max_cold_storage_read_bytes', 'max_cold_storage_write_bytes',
    'max_steady_storage_read_bytes', 'max_steady_storage_write_bytes'))
_SHARED_STORAGE_CHECKS = (
    ('cold_start', (
        ('storage_read_bytes', 'max_cold_storage_read_bytes'),
        ('storage_write_bytes', 'max_cold_storage_write_bytes'))),
    ('steady_state', (
        ('storage_read_bytes', 'max_steady_storage_read_bytes'),
        ('storage_write_bytes', 'max_steady_storage_write_bytes'))))


def _fields(value, fields):
    require(type(value) is dict and all(type(name) is str for name in value),
            'invalid_fields')
    require(value.keys() == fields, 'invalid_fields')


def _counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER), 'invalid_counter')


def _record(record):
    _fields(record, {'schema', 'fixture_id', 'placement', 'cold_start', 'steady_state'})
    require(type(record['schema']) is str and record['schema'] == SCHEMA,
            'unsupported_schema')
    require(type(record['fixture_id']) is str and record['fixture_id'] in FIXTURES,
            'unexpected_fixture_id')
    place = record['placement']
    _fields(place, {'configured', 'observed'})
    require(type(place['configured']) is str and place['configured'] in CONFIGURED,
            'invalid_configured_placement')
    require(place['observed'] is None or
            (type(place['observed']) is str and place['observed'] in OBSERVED),
            'invalid_observed_placement')
    cold, steady = record['cold_start'], record['steady_state']
    _fields(cold, PHASE_FIELDS)
    _fields(steady, STEADY_FIELDS)
    for phase, fields in ((cold, PHASE_FIELDS), (steady, STEADY_FIELDS)):
        for name in fields - {'throttling'}:
            _counter(phase[name])
        require(phase['throttling'] is None or type(phase['throttling']) is bool,
                'invalid_throttling')


def _limits(limits):
    _fields(limits, LIMIT_FIELDS)
    for name in LIMIT_FIELDS - {'allow_throttling', 'required_placement'}:
        _counter(limits[name], nullable=False)
    require(type(limits['allow_throttling']) is bool, 'invalid_throttling_limit')
    required = limits['required_placement']
    require(required is None or (type(required) is str and required in OBSERVED),
            'invalid_required_placement')


def _shared_storage_limits(shared_limits):
    _fields(shared_limits, SHARED_STORAGE_LIMIT_FIELDS)
    for name in SHARED_STORAGE_LIMIT_FIELDS:
        _counter(shared_limits[name], nullable=False)


def _phase_reasons(name, readings, checks, allow_throttling):
    reasons = []
    for field, limit, relation in checks:
        value = readings[field]
        if value is None:
            reasons.append(f'missing_{name}_{field}')
        elif (relation == 'max' and value > limit) or (relation == 'min' and value < limit):
            reasons.append(f'insufficient_{name}_{field}')
    if readings['throttling'] is None:
        reasons.append(f'missing_{name}_throttling')
    elif readings['throttling'] and not allow_throttling:
        reasons.append(f'{name}_throttled')
    return reasons


def compare(record, limits):
    """Validate and compare one synthetic record; return a deterministic summary.

    A missing record is a hold. Null values are missing evidence; zero remains an
    observed zero. No machine discovery or collection occurs here.
    """
    _limits(limits)
    if record is None:
        return {'status': 'hold', 'fixture_id': None, 'placement': None,
                'cold_start': None, 'steady_state': None,
                'hold_reasons': ['server_record_missing']}
    _record(record)
    cold, steady = record['cold_start'], record['steady_state']
    reasons = _phase_reasons('cold_start', cold, (
        ('duration_ms', limits['max_cold_start_ms'], 'max'),
        ('server_ram_bytes', limits['max_cold_server_ram_bytes'], 'max'),
        ('accelerator_memory_bytes', limits['max_cold_accelerator_memory_bytes'], 'max'),
        ('available_headroom_bytes', limits['min_cold_headroom_bytes'], 'min'),
        ('storage_read_bytes', limits['max_cold_storage_read_bytes'], 'max'),
        ('storage_write_bytes', limits['max_cold_storage_write_bytes'], 'max')),
        limits['allow_throttling'])
    reasons.extend(_phase_reasons('steady_state', steady, (
        ('server_ram_bytes', limits['max_steady_server_ram_bytes'], 'max'),
        ('accelerator_memory_bytes', limits['max_steady_accelerator_memory_bytes'], 'max'),
        ('available_headroom_bytes', limits['min_steady_headroom_bytes'], 'min'),
        ('storage_read_bytes', limits['max_steady_storage_read_bytes'], 'max'),
        ('storage_write_bytes', limits['max_steady_storage_write_bytes'], 'max')),
        limits['allow_throttling']))
    expected = {'none': 'cpu', 'partial': 'mixed', 'full': 'accelerator'}[record['placement']['configured']]
    observed = record['placement']['observed']
    if observed is None:
        reasons.append('missing_observed_placement')
    elif observed != expected:
        reasons.append('contradictory_placement')
    required = limits['required_placement']
    if required is not None:
        if observed is None:
            pass
        elif observed != required:
            reasons.append('required_placement_mismatch')
    result = {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': record['fixture_id'],
        'placement': {'configured': record['placement']['configured'], 'observed': observed},
        'cold_start': {key: cold[key] for key in sorted(PHASE_FIELDS)},
        'steady_state': {key: steady[key] for key in sorted(STEADY_FIELDS)},
        'hold_reasons': reasons,
    }
    return result


def compare_shared_storage(first, second, limits, shared_limits):
    """Compare two attributed, nonoverlapping synthetic records against shared storage limits.

    Fixture-only comparison for two records sharing an operator's storage activity
    allowance over a common review interval. Uses existing phase storage counts
    directly and keeps cold-start and steady-state read/write allowances separate.
    Requires distinct control and candidate roles, preserves each record's own
    compare result, keeps unknown contributions unknown, returns sanitized phase
    hold reasons, and never grants promotion or performs storage sampling,
    cumulative counter conversion, or service dispatch.
    """
    _limits(limits)
    _shared_storage_limits(shared_limits)
    require(first is not None and second is not None, 'server_record_missing')
    first_summary = compare(first, limits)
    second_summary = compare(second, limits)
    require(first_summary['fixture_id'] != second_summary['fixture_id'],
            'distinct_fixture_roles_required')
    by_role = {
        first_summary['fixture_id']: first_summary,
        second_summary['fixture_id']: second_summary,
    }
    control = by_role['synthetic-control']
    candidate = by_role['synthetic-candidate']
    shared_storage = {}
    reasons = []
    for phase, checks in _SHARED_STORAGE_CHECKS:
        totals = {}
        for field, limit_name in checks:
            control_value = control[phase][field]
            candidate_value = candidate[phase][field]
            if control_value is None or candidate_value is None:
                totals[field] = None
                reasons.append(f'missing_shared_{phase}_{field}')
            else:
                total = control_value + candidate_value
                totals[field] = total
                if total > shared_limits[limit_name]:
                    reasons.append(f'insufficient_shared_{phase}_{field}')
        shared_storage[phase] = totals
    if control['status'] != 'ready':
        reasons.append('control_record_held')
    if candidate['status'] != 'ready':
        reasons.append('candidate_record_held')
    return {
        'status': 'hold' if reasons else 'ready',
        'records': {
            'synthetic-control': control,
            'synthetic-candidate': candidate,
        },
        'shared_storage': shared_storage,
        'hold_reasons': reasons,
    }
