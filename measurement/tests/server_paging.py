"""Standalone synthetic server-paging fixture; never part of measurement wire data.

The closed records here compare operator-supplied synthetic paging limits only.
They do not read system state, touch swap controls, infer paging from resident
bytes or client RSS, or make performance conclusions.
"""
from measurement.schema import Invalid, require
from measurement.tests.server_record import (
    FIXTURES, MAX_COUNTER, compare as compare_server_record,
)


SCHEMA = 'lab/server-paging/1.0.0'
PHASE_ORDER = (
    'resident_bytes', 'swapped_bytes', 'swap_in_bytes',
    'swap_out_bytes', 'major_page_faults',
)
PHASE_FIELDS = frozenset(PHASE_ORDER)
LIMIT_FIELDS = frozenset((
    'max_cold_resident_bytes', 'max_cold_swapped_bytes',
    'max_cold_swap_in_bytes', 'max_cold_swap_out_bytes',
    'max_cold_major_page_faults', 'max_steady_resident_bytes',
    'max_steady_swapped_bytes', 'max_steady_swap_in_bytes',
    'max_steady_swap_out_bytes', 'max_steady_major_page_faults',
))
PAIR_ENTRY_FIELDS = frozenset(('record', 'limits', 'paging_record', 'paging_limits'))


def _fields(value, fields):
    require(type(value) is dict and all(type(name) is str for name in value),
            'invalid_fields')
    require(value.keys() == fields, 'invalid_fields')


def _counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER), 'invalid_counter')


def _record(record):
    _fields(record, {'schema', 'fixture_id', 'cold_start', 'steady_state'})
    require(type(record['schema']) is str and record['schema'] == SCHEMA,
            'unsupported_schema')
    require(type(record['fixture_id']) is str and record['fixture_id'] in FIXTURES,
            'unexpected_fixture_id')
    cold, steady = record['cold_start'], record['steady_state']
    _fields(cold, PHASE_FIELDS)
    _fields(steady, PHASE_FIELDS)
    for phase in (cold, steady):
        for name in PHASE_ORDER:
            _counter(phase[name])


def _limits(limits):
    _fields(limits, LIMIT_FIELDS)
    for name in LIMIT_FIELDS:
        _counter(limits[name], nullable=False)


def _phase_reasons(phase, readings, limits, prefix):
    reasons = []
    for field in PHASE_ORDER:
        value = readings[field]
        limit = limits[f'{prefix}{field}']
        if value is None:
            reasons.append(f'missing_{phase}_{field}')
        elif value > limit:
            reasons.append(f'exceeded_{phase}_{field}')
    return reasons


def compare_paging(record, limits):
    """Validate and compare one synthetic paging record; return a deterministic summary.

    A missing record is a hold. Null values are missing evidence; zero remains an
    observed zero. Low resident bytes, ordinary file reads, or unchanged swap
    occupancy never imply zero paging.
    """
    _limits(limits)
    if record is None:
        return {'status': 'hold', 'fixture_id': None,
                'cold_start': None, 'steady_state': None,
                'hold_reasons': ['server_paging_missing']}
    _record(record)
    cold, steady = record['cold_start'], record['steady_state']
    reasons = _phase_reasons('cold_start', cold, limits, 'max_cold_')
    reasons.extend(_phase_reasons('steady_state', steady, limits, 'max_steady_'))
    return {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': record['fixture_id'],
        'cold_start': {key: cold[key] for key in sorted(PHASE_FIELDS)},
        'steady_state': {key: steady[key] for key in sorted(PHASE_FIELDS)},
        'hold_reasons': reasons,
    }


def compare_with_paging(record, limits, paging_record, paging_limits):
    """Compare server-record and paging summaries side by side without merging fields.

    Server RAM peak and storage totals stay under ``server_record``; resident,
    swapped, and paging activity counters stay under ``paging``.
    """
    server_summary = compare_server_record(record, limits)
    paging_summary = compare_paging(paging_record, paging_limits)
    reasons = list(server_summary['hold_reasons']) + list(paging_summary['hold_reasons'])
    server_fixture = server_summary['fixture_id']
    paging_fixture = paging_summary['fixture_id']
    if (server_fixture is not None and paging_fixture is not None
            and server_fixture != paging_fixture):
        reasons.append('paging_fixture_id_mismatch')
        fixture_id = None
    else:
        fixture_id = server_fixture
    return {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': fixture_id,
        'server_record': server_summary,
        'paging': paging_summary,
        'hold_reasons': reasons,
    }


def _evaluate_role(entry, role, expected_fixture_id):
    summary = compare_with_paging(
        entry['record'], entry['limits'],
        entry['paging_record'], entry['paging_limits'],
    )
    server_fixture = summary['server_record']['fixture_id']
    paging_fixture = summary['paging']['fixture_id']
    if ((server_fixture is not None and server_fixture != expected_fixture_id) or
            (paging_fixture is not None and paging_fixture != expected_fixture_id)):
        reasons = list(summary['hold_reasons'])
        reasons.append(f'{role}_fixture_id_mismatch')
        return {
            'status': 'hold',
            'fixture_id': None,
            'server_record': summary['server_record'],
            'paging': summary['paging'],
            'hold_reasons': reasons,
        }
    return summary


def evaluate_pair(control, candidate):
    """Evaluate synthetic control and candidate entries for pair qualification.

    Control qualification gates pair qualification; candidate qualification
    requires both control and candidate to be ready with matching fixture IDs.
    """
    _fields(control, PAIR_ENTRY_FIELDS)
    _fields(candidate, PAIR_ENTRY_FIELDS)
    control_summary = _evaluate_role(control, 'control', 'synthetic-control')
    candidate_summary = _evaluate_role(candidate, 'candidate', 'synthetic-candidate')
    control_qualified = control_summary['status'] == 'ready'
    candidate_qualified = control_qualified and candidate_summary['status'] == 'ready'
    if not control_qualified:
        decision = 'hold'
        hold_reasons = (
            [f'control:{reason}' for reason in control_summary['hold_reasons']] +
            [f'candidate:{reason}' for reason in candidate_summary['hold_reasons']]
        )
    elif not candidate_qualified:
        decision = 'control_only'
        hold_reasons = [f'candidate:{reason}' for reason in candidate_summary['hold_reasons']]
    else:
        decision = 'pair_ready'
        hold_reasons = []
    return {
        'decision': decision,
        'control_qualified': control_qualified,
        'candidate_qualified': candidate_qualified,
        'control': control_summary,
        'candidate': candidate_summary,
        'hold_reasons': hold_reasons,
    }
