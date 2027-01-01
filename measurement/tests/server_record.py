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
SWAP_PHASE_FIELDS = frozenset(('peak_swap_bytes',))
SWAP_LIMIT_FIELDS = frozenset(('max_cold_peak_swap_bytes', 'max_steady_peak_swap_bytes'))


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


def _swap_residency(swap_residency):
    _fields(swap_residency, {'cold_start', 'steady_state'})
    for name in ('cold_start', 'steady_state'):
        phase = swap_residency[name]
        _fields(phase, SWAP_PHASE_FIELDS)
        _counter(phase['peak_swap_bytes'])


def _swap_limits(swap_limits):
    _fields(swap_limits, SWAP_LIMIT_FIELDS)
    for name in SWAP_LIMIT_FIELDS:
        _counter(swap_limits[name], nullable=False)


def check_swap_residency(swap_residency, swap_limits):
    """Validate and compare synthetic peak swap occupancy outside the v1 record.

    Accepts independently supplied peak swap bytes for cold start and steady
    state against separate operator ceilings. Never infers occupancy from
    storage I/O, client RSS, or free RAM, and never inspects any machine.
    """
    _swap_limits(swap_limits)
    if swap_residency is None:
        return {
            'status': 'hold',
            'cold_start': None,
            'steady_state': None,
            'hold_reasons': ['swap_residency_missing'],
        }
    _swap_residency(swap_residency)
    reasons = []
    for name, limit_name in (
            ('cold_start', 'max_cold_peak_swap_bytes'),
            ('steady_state', 'max_steady_peak_swap_bytes')):
        value = swap_residency[name]['peak_swap_bytes']
        if value is None:
            reasons.append(f'missing_{name}_peak_swap_bytes')
        elif value > swap_limits[limit_name]:
            reasons.append(f'insufficient_{name}_peak_swap_bytes')
    return {
        'status': 'hold' if reasons else 'ready',
        'cold_start': {'peak_swap_bytes': swap_residency['cold_start']['peak_swap_bytes']},
        'steady_state': {'peak_swap_bytes': swap_residency['steady_state']['peak_swap_bytes']},
        'hold_reasons': reasons,
    }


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


def compare(record, limits, *, swap_residency=None, swap_limits=None):
    """Validate and compare one synthetic record; return a deterministic summary.

    A missing record is a hold. Null values are missing evidence; zero remains an
    observed zero. Optional companion swap-residency checking runs only when
    ``swap_limits`` is supplied. No machine discovery or collection occurs here.
    """
    _limits(limits)
    swap_summary = None
    if swap_residency is not None or swap_limits is not None:
        require(swap_limits is not None, 'missing_swap_limits')
        swap_summary = check_swap_residency(swap_residency, swap_limits)
    if record is None:
        result = {'status': 'hold', 'fixture_id': None, 'placement': None,
                  'cold_start': None, 'steady_state': None,
                  'hold_reasons': ['server_record_missing']}
        if swap_summary is not None:
            result['hold_reasons'].extend(swap_summary['hold_reasons'])
            result['swap_residency'] = swap_summary
        return result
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
    if swap_summary is not None:
        reasons.extend(swap_summary['hold_reasons'])
    result = {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': record['fixture_id'],
        'placement': {'configured': record['placement']['configured'], 'observed': observed},
        'cold_start': {key: cold[key] for key in sorted(PHASE_FIELDS)},
        'steady_state': {key: steady[key] for key in sorted(STEADY_FIELDS)},
        'hold_reasons': reasons,
    }
    if swap_summary is not None:
        result['swap_residency'] = swap_summary
    return result
