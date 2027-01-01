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


def _summary(summary):
    """Validate the closed, sanitized result returned by ``compare``."""
    _fields(summary, {'status', 'fixture_id', 'placement', 'cold_start',
                      'steady_state', 'hold_reasons'})
    require(type(summary['status']) is str and summary['status'] in ('ready', 'hold'),
            'invalid_comparison_status')
    fixture_id = summary['fixture_id']
    require(fixture_id is None or
            (type(fixture_id) is str and fixture_id in FIXTURES),
            'invalid_comparison_fixture_id')
    placement = summary['placement']
    if placement is None:
        require(fixture_id is None, 'invalid_comparison_placement')
    else:
        _fields(placement, {'configured', 'observed'})
        require(type(placement['configured']) is str and
                placement['configured'] in CONFIGURED, 'invalid_comparison_placement')
        require(placement['observed'] is None or
                (type(placement['observed']) is str and
                 placement['observed'] in OBSERVED), 'invalid_comparison_placement')
    for name, fields in (('cold_start', PHASE_FIELDS), ('steady_state', STEADY_FIELDS)):
        phase = summary[name]
        if phase is None:
            require(fixture_id is None, 'invalid_comparison_phase')
            continue
        _fields(phase, fields)
        for field in fields - {'throttling'}:
            _counter(phase[field])
        require(phase['throttling'] is None or type(phase['throttling']) is bool,
                'invalid_comparison_throttling')
    reasons = summary['hold_reasons']
    require(type(reasons) is list and all(type(reason) is str for reason in reasons),
            'invalid_comparison_reasons')
    allowed_reasons = {'server_record_missing', 'missing_observed_placement',
                       'contradictory_placement', 'required_placement_mismatch'}
    for phase, fields in (('cold_start', PHASE_FIELDS), ('steady_state', STEADY_FIELDS)):
        allowed_reasons.update(f'missing_{phase}_{field}' for field in fields)
        allowed_reasons.update(f'insufficient_{phase}_{field}' for field in fields
                               if field != 'throttling')
        allowed_reasons.add(f'{phase}_throttled')
    require(all(reason in allowed_reasons for reason in reasons),
            'invalid_comparison_reasons')
    require((summary['status'] == 'ready') == (not reasons),
            'invalid_comparison_status')


def compare_shared_pool(comparison, pool_budget_bytes, overlap_bytes):
    """Compare a validated server summary against one synthetic memory pool.

    ``overlap_bytes`` independently supplies the verified RAM/accelerator overlap
    for ``cold_start`` and ``steady_state``. Unknown overlap or memory evidence
    holds that phase. The returned summary retains all original fields and reasons
    and adds a ``shared_pool`` object with per-phase overlap, use, and fit.
    """
    _summary(comparison)
    _counter(pool_budget_bytes, nullable=False)
    _fields(overlap_bytes, {'cold_start', 'steady_state'})
    for overlap in overlap_bytes.values():
        _counter(overlap)

    shared = {}
    new_reasons = []
    for name in ('cold_start', 'steady_state'):
        phase_reasons = []
        phase = comparison[name]
        overlap = overlap_bytes[name]
        use = None
        fits = None
        if phase is None:
            phase_reasons.append(f'missing_{name}_shared_pool_evidence')
        else:
            ram = phase['server_ram_bytes']
            accelerator = phase['accelerator_memory_bytes']
            if ram is None or accelerator is None:
                phase_reasons.append(f'missing_{name}_shared_pool_memory')
            if overlap is None:
                phase_reasons.append(f'missing_{name}_shared_pool_overlap')
            if (ram is not None and accelerator is not None and overlap is not None):
                if overlap > min(ram, accelerator):
                    phase_reasons.append(f'impossible_{name}_shared_pool_overlap')
                else:
                    use = ram + accelerator - overlap
                    fits = use <= pool_budget_bytes
                    if not fits:
                        phase_reasons.append(f'insufficient_{name}_shared_pool_bytes')
        shared[name] = {'overlap_bytes': overlap, 'use_bytes': use, 'fits': fits}
        new_reasons.extend(phase_reasons)

    reasons = list(comparison['hold_reasons']) + new_reasons
    result = dict(comparison)
    result['status'] = 'ready' if not reasons else 'hold'
    result['hold_reasons'] = reasons
    result['shared_pool'] = {
        'pool_budget_bytes': pool_budget_bytes,
        'cold_start': shared['cold_start'],
        'steady_state': shared['steady_state'],
    }
    return result
