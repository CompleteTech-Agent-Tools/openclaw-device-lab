"""Standalone synthetic partial-offload fixture; never part of measurement wire data.

Compares declared ordered model block assignments against independent processor
observations in memory. Summaries are sanitized counts and closed reason codes
only; private block names are never emitted. No telemetry, device discovery,
or speed assumptions occur here.
"""

from measurement.schema import Invalid, require
from measurement.tests import server_record


SCHEMA = 'lab/server-offload/1.0.0'
PROCESSORS = ('cpu', 'accelerator')
CATEGORIES = frozenset(('cpu', 'mixed', 'accelerator'))
CONFIGURED_BY_CATEGORY = {'cpu': 'none', 'mixed': 'partial', 'accelerator': 'full'}
PHASES = ('cold_start', 'steady_state')
MAX_BLOCKS = 1024


def _exact_dict(value, keys):
    require(type(value) is dict and all(type(k) is str for k in value),
            'invalid_fields')
    require(value.keys() == keys, 'invalid_fields')


def _block_sequence(value):
    require(type(value) in (list, tuple), 'invalid_block_list')
    require(len(value) <= MAX_BLOCKS, 'too_many_blocks')
    seen = set()
    for item in value:
        require(type(item) is str and len(item) > 0, 'invalid_block_name')
        require(item not in seen, 'duplicate_block_entry')
        seen.add(item)
    return tuple(value)


def _classify(cpu_count, accel_count):
    if accel_count == 0 and cpu_count > 0:
        return 'cpu'
    if cpu_count == 0 and accel_count > 0:
        return 'accelerator'
    if cpu_count > 0 and accel_count > 0:
        return 'mixed'
    return None


def _validate_plan(plan):
    _exact_dict(plan, {'schema', 'blocks', 'assigned'})
    require(type(plan['schema']) is str and plan['schema'] == SCHEMA,
            'unsupported_schema')
    blocks = _block_sequence(plan['blocks'])
    require(len(blocks) > 0, 'empty_block_plan')
    block_set = set(blocks)

    assigned = plan['assigned']
    _exact_dict(assigned, {'cpu', 'accelerator'})
    cpu_declared = set(_block_sequence(assigned['cpu']))
    accel_declared = set(_block_sequence(assigned['accelerator']))

    require(cpu_declared.isdisjoint(accel_declared), 'overlapping_declared_assignment')
    require((cpu_declared | accel_declared) == block_set, 'incomplete_declared_assignment')

    category = _classify(len(cpu_declared), len(accel_declared))
    return blocks, block_set, cpu_declared, accel_declared, category


def _validate_observation(observation):
    _exact_dict(observation, {'cpu', 'accelerator'})
    cpu_obs = set(_block_sequence(observation['cpu']))
    accel_obs = set(_block_sequence(observation['accelerator']))
    return cpu_obs, accel_obs


def compare_placement(plan, observation):
    """Compare one declared block plan against one independent processor observation.

    Returns a deterministic, sanitized summary omitting all block names.
    Missing coverage, unexpected blocks, contradictory observations, category
    mismatches, count mismatches, and same-count set mismatches all hold.
    """
    blocks, block_set, cpu_declared, accel_declared, configured_category = _validate_plan(plan)
    cpu_obs, accel_obs = _validate_observation(observation)

    contradictory = cpu_obs & accel_obs
    observed_all = cpu_obs | accel_obs
    missing = block_set - observed_all
    unexpected = observed_all - block_set

    reasons = []
    if missing:
        reasons.append('missing_coverage')
    if unexpected:
        reasons.append('unexpected_block')
    if contradictory:
        reasons.append('contradictory_observation')

    if missing or unexpected or contradictory:
        observed_category = None
    else:
        observed_category = _classify(len(cpu_obs), len(accel_obs))

    if observed_category is not None and observed_category != configured_category:
        reasons.append('category_mismatch')

    if len(cpu_obs) != len(cpu_declared) or len(accel_obs) != len(accel_declared):
        reasons.append('assignment_count_mismatch')

    # Declared blocks cleanly observed on the wrong processor only.
    clean_cpu = cpu_obs - contradictory
    clean_accel = accel_obs - contradictory
    mismatched_blocks = (cpu_declared & clean_accel) | (accel_declared & clean_cpu)
    if mismatched_blocks or (cpu_obs != cpu_declared or accel_obs != accel_declared):
        if mismatched_blocks:
            reasons.append('assignment_set_mismatch')

    return {
        'status': 'hold' if reasons else 'ready',
        'block_count': len(blocks),
        'configured_category': configured_category,
        'observed_category': observed_category,
        'declared_counts': {
            'cpu': len(cpu_declared),
            'accelerator': len(accel_declared),
        },
        'observed_counts': {
            'cpu': len(cpu_obs),
            'accelerator': len(accel_obs),
        },
        'missing_count': len(missing),
        'unexpected_count': len(unexpected),
        'contradictory_count': len(contradictory),
        'set_mismatch_count': len(mismatched_blocks),
        'hold_reasons': reasons,
    }


def compare_phases(plan, phases):
    """Compare one declared plan against cold_start and steady_state observations.

    Holds if either phase holds, or if the category or exact block assignment
    changes between startup and steady state (even when both stay mixed).
    """
    _validate_plan(plan)
    _exact_dict(phases, {'cold_start', 'steady_state'})

    cold_cpu, cold_accel = _validate_observation(phases['cold_start'])
    steady_cpu, steady_accel = _validate_observation(phases['steady_state'])

    cold = compare_placement(plan, phases['cold_start'])
    steady = compare_placement(plan, phases['steady_state'])

    reasons = []
    if cold['status'] == 'hold':
        for reason in cold['hold_reasons']:
            code = f'cold_start_{reason}'
            if code not in reasons:
                reasons.append(code)
    if steady['status'] == 'hold':
        for reason in steady['hold_reasons']:
            code = f'steady_state_{reason}'
            if code not in reasons:
                reasons.append(code)

    if cold['observed_category'] != steady['observed_category']:
        reasons.append('phase_category_change')
    if cold_cpu != steady_cpu or cold_accel != steady_accel:
        reasons.append('phase_assignment_change')

    return {
        'status': 'hold' if reasons else 'ready',
        'configured_category': cold['configured_category'],
        'cold_start': cold,
        'steady_state': steady,
        'hold_reasons': reasons,
    }


def compare_with_record(plan, phases, record, limits):
    """Evaluate block placement alongside server_record.compare without changing it.

    Agreement on block placement or broad category cannot clear a server resource
    hold, and a passing resource record cannot clear a partial-offload hold.
    """
    offload = compare_phases(plan, phases)
    resource = server_record.compare(record, limits)

    reasons = list(resource['hold_reasons'])
    for reason in offload['hold_reasons']:
        if reason not in reasons:
            reasons.append(reason)

    return {
        'status': 'hold' if reasons else 'ready',
        'offload': offload,
        'server_record': resource,
        'hold_reasons': reasons,
    }
