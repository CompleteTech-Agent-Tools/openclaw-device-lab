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


HUGE_PAGE_SCHEMA = 'lab/huge-pages/1.0.0'
HUGE_PAGE_RECORD_FIELDS = frozenset(('schema', 'cold_start', 'steady_state'))
HUGE_PAGE_PHASE_FIELDS = frozenset(('pools',))
HUGE_PAGE_POOL_FIELDS = frozenset((
    'page_size_bytes', 'free_pages', 'committed_other_pages',
    'reserved_for_server_pages'))
HUGE_PAGE_LIMIT_FIELDS = frozenset((
    'required_page_size_bytes', 'required_bytes',
    'min_cold_free_pages', 'min_steady_free_pages'))


def _page_size(value, nullable=False):
    require((nullable and value is None) or
            (type(value) is int and 1 <= value <= MAX_COUNTER), 'invalid_page_size')


def _huge_page_limits(huge_page_limits):
    if huge_page_limits is None:
        return None
    _fields(huge_page_limits, HUGE_PAGE_LIMIT_FIELDS)
    _page_size(huge_page_limits['required_page_size_bytes'], nullable=True)
    if huge_page_limits['required_page_size_bytes'] is None:
        require(huge_page_limits['required_bytes'] is None,
                'unexpected_huge_page_requirement')
    else:
        _counter(huge_page_limits['required_bytes'], nullable=False)
    _counter(huge_page_limits['min_cold_free_pages'], nullable=False)
    _counter(huge_page_limits['min_steady_free_pages'], nullable=False)
    return huge_page_limits


def _huge_pages(huge_pages):
    if huge_pages is None:
        return None
    _fields(huge_pages, HUGE_PAGE_RECORD_FIELDS)
    require(type(huge_pages['schema']) is str and huge_pages['schema'] == HUGE_PAGE_SCHEMA,
            'unsupported_huge_page_schema')
    for phase_name in ('cold_start', 'steady_state'):
        phase = huge_pages[phase_name]
        if phase is None:
            continue
        _fields(phase, HUGE_PAGE_PHASE_FIELDS)
        pools = phase['pools']
        if pools is None:
            continue
        require(type(pools) is list, 'invalid_huge_page_pools')
        seen_sizes = set()
        for pool in pools:
            _fields(pool, HUGE_PAGE_POOL_FIELDS)
            _page_size(pool['page_size_bytes'], nullable=False)
            size = pool['page_size_bytes']
            require(size not in seen_sizes, 'duplicate_huge_page_size')
            seen_sizes.add(size)
            _counter(pool['free_pages'], nullable=True)
            _counter(pool['committed_other_pages'], nullable=True)
            _counter(pool['reserved_for_server_pages'], nullable=True)
    return huge_pages


def _evaluate_huge_page_phase(phase_name, phase, required_size, required_pages, min_free_pages):
    reasons = []
    if phase is None or phase['pools'] is None:
        reasons.append(f'missing_{phase_name}_huge_pages')
        return reasons, None
    pool = None
    for candidate in phase['pools']:
        if candidate['page_size_bytes'] == required_size:
            pool = candidate
            break
    if pool is None:
        reasons.append(f'missing_{phase_name}_huge_page_pool')
        return reasons, {
            'page_size_bytes': required_size,
            'free_pages': None,
            'committed_other_pages': None,
            'reserved_for_server_pages': None,
            'additional_required_pages': None,
            'remaining_free_pages': None,
        }
    free_pages = pool['free_pages']
    committed = pool['committed_other_pages']
    reserved = pool['reserved_for_server_pages']
    if free_pages is None:
        reasons.append(f'missing_{phase_name}_huge_page_free_pages')
    if committed is None:
        reasons.append(f'missing_{phase_name}_huge_page_committed_other_pages')
    if reserved is None:
        reasons.append(f'missing_{phase_name}_huge_page_reserved_for_server_pages')
    additional_required = None
    remaining = None
    if free_pages is not None and committed is not None and reserved is not None:
        additional_required = max(0, required_pages - reserved)
        remaining = free_pages - committed - additional_required
        if remaining < min_free_pages:
            reasons.append(f'insufficient_{phase_name}_huge_pages')
    return reasons, {
        'page_size_bytes': required_size,
        'free_pages': free_pages,
        'committed_other_pages': committed,
        'reserved_for_server_pages': reserved,
        'additional_required_pages': additional_required,
        'remaining_free_pages': remaining,
    }


def compare_with_huge_pages(record, limits, huge_pages=None, huge_page_limits=None):
    """Compare a server record and optional explicit huge-page pool readings.

    Leaves compare() and its record/limits schema unchanged. Distinguishes an
    undeclared huge-page requirement from a required pool with unknown capacity.
    Never pools different page sizes, deducts a server reservation twice, or
    infers huge-page availability from ordinary RAM or client RSS.
    """
    _huge_page_limits(huge_page_limits)
    _huge_pages(huge_pages)
    result = compare(record, limits)
    if huge_page_limits is None or huge_page_limits['required_page_size_bytes'] is None:
        result['huge_pages'] = {
            'requirement': 'undeclared',
            'required_page_size_bytes': None,
            'required_bytes': None,
            'required_pages': None,
            'cold_start': None,
            'steady_state': None,
        }
        return result

    required_size = huge_page_limits['required_page_size_bytes']
    required_bytes = huge_page_limits['required_bytes']
    required_pages = (required_bytes + required_size - 1) // required_size
    reasons = []
    if huge_pages is None:
        reasons.append('missing_huge_pages_record')
        cold_summary = None
        steady_summary = None
    else:
        cold_reasons, cold_summary = _evaluate_huge_page_phase(
            'cold_start', huge_pages['cold_start'], required_size, required_pages,
            huge_page_limits['min_cold_free_pages'])
        steady_reasons, steady_summary = _evaluate_huge_page_phase(
            'steady_state', huge_pages['steady_state'], required_size, required_pages,
            huge_page_limits['min_steady_free_pages'])
        reasons.extend(cold_reasons)
        reasons.extend(steady_reasons)

    result['hold_reasons'].extend(reasons)
    result['status'] = 'hold' if result['hold_reasons'] else 'ready'
    result['huge_pages'] = {
        'requirement': 'required',
        'required_page_size_bytes': required_size,
        'required_bytes': required_bytes,
        'required_pages': required_pages,
        'cold_start': cold_summary,
        'steady_state': steady_summary,
    }
    return result
